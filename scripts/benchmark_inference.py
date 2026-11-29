"""Latency and agreement benchmark for the shipped inference path.

Measures per-image latency (p50 / p95) for several configurations of the 3-model ensemble, and checks that the
faster ones give the same answers as the original one (same top class, same risk flag) on ISIC 2018 images.

    python scripts/benchmark_inference.py [--n-latency 60] [--n-agree 400] [--cpu]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skinlesion.config import CLASS_CODES
from skinlesion.data import load_metadata
from skinlesion.predict import Predictor, dihedral_views
from skinlesion.triage import HIGH_RISK_MASS, LOW_CONFIDENCE, MALIGNANT_OR_PRECANCEROUS

CKPTS = ["models/convnextv2_combined/best.pt", "models/effnetv2s_combined/best.pt", "models/maxvit_combined/best.pt"]
BAD = [CLASS_CODES.index(c) for c in MALIGNANT_OR_PRECANCEROUS]


@torch.no_grad()
def raw_probs(pred: Predictor, image, mode: str) -> np.ndarray:
    """Ensemble probabilities. mode: 'legacy' (8 batch-of-1 passes, fp32), 'batched', 'batched-fp16', 'single-fp16'."""
    out = []
    for model, tf, _ in pred.members:
        x = tf(image).unsqueeze(0).to(pred.device)
        if mode == "legacy":
            p = torch.stack([torch.softmax(model(v).float(), 1) for v in dihedral_views(x)]).mean(0)
        else:
            views = [x] if mode == "single-fp16" else dihedral_views(x)
            with torch.autocast("cuda", dtype=torch.float16, enabled=mode.endswith("fp16") and pred.device.type == "cuda"):
                logits = model(torch.cat(views))
            p = torch.softmax(logits.float(), 1).mean(0, keepdim=True)
        out.append(p[0].cpu().numpy())
    return np.mean(out, axis=0)


def flag(p):
    if int(np.argmax(p)) in BAD or p[BAD].sum() >= HIGH_RISK_MASS:
        return "high"
    return "elevated" if p.max() < LOW_CONFIDENCE else "low"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-latency", type=int, default=60)
    ap.add_argument("--n-agree", type=int, default=400)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--ckpts", nargs="+", default=CKPTS)
    ap.add_argument("--out", help="default logs/benchmark_<device>.json")
    a = ap.parse_args()
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    pred = Predictor([str(ROOT / c) for c in a.ckpts], device=dev)
    df = load_metadata(ROOT / "data/ISIC2018", "ISIC2018_Task3_Test_GroundTruth.csv").sample(max(a.n_latency, a.n_agree), random_state=0)
    images = [Image.open(p).convert("RGB") for p in df.path]
    modes = ["legacy", "batched", "batched-fp16", "single-fp16"] if dev == "cuda" else ["legacy", "batched", "single-fp16"]
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)

    report = {"device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "latency_ms": {}, "agreement_vs_legacy": {}}
    for mode in modes:
        for im in images[:5]:
            raw_probs(pred, im, mode)  # warm-up
        times = []
        for im in images[:a.n_latency]:
            sync(); t = time.perf_counter(); raw_probs(pred, im, mode); sync()
            times.append((time.perf_counter() - t) * 1000)
        report["latency_ms"][mode] = {"p50": round(float(np.percentile(times, 50)), 1),
                                      "p95": round(float(np.percentile(times, 95)), 1)}
        print(f"{mode:13s} p50 {report['latency_ms'][mode]['p50']:7.1f} ms   p95 {report['latency_ms'][mode]['p95']:7.1f} ms", flush=True)

    legacy = [raw_probs(pred, im, "legacy") for im in images[:a.n_agree]]
    for mode in modes[1:]:
        other = [raw_probs(pred, im, mode) for im in images[:a.n_agree]]
        same_top = np.mean([np.argmax(x) == np.argmax(y) for x, y in zip(legacy, other)])
        same_flag = np.mean([flag(x) == flag(y) for x, y in zip(legacy, other)])
        max_diff = float(max(np.abs(x - y).max() for x, y in zip(legacy, other)))
        report["agreement_vs_legacy"][mode] = {"same_top_class": round(float(same_top), 4),
                                               "same_risk_flag": round(float(same_flag), 4),
                                               "max_prob_diff": round(max_diff, 5), "n": a.n_agree}
        print(f"{mode:13s} vs legacy: same class {same_top:.2%}, same flag {same_flag:.2%}, max prob diff {max_diff:.5f}", flush=True)
    out = ROOT / (a.out or f"logs/benchmark_{dev}.json")
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
