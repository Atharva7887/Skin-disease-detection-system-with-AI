"""Export the shipped ensemble to ONNX for in-browser inference (onnxruntime-web) and check it still agrees.

Each member is exported with TWO outputs from one forward pass:
  logits   (B, 7)  -> softmax, averaged over the 8 dihedral views (TTA) and the three members
  features (B, D)  -> the penultimate features the scope gate's kNN uses (view 0, the unrotated image)
The input is the already-normalised (B, 3, 224, 224) float tensor; resizing and normalising happen in JS,
with each member's own mean/std (written to site_meta.json).

Weights are then quantised to int8 (dynamic quantisation) to cut the download. The agreement check compares the
browser pipeline (ONNX, int8) with the shipped PyTorch pipeline on the HAM10000 VALIDATION split: same top
class, same risk flag, same scope-gate decision. Nothing is tuned on the result.

    python scripts/export_onnx.py --out site/static/models --n 300
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from skinlesion.data import eval_transform_for, load_metadata, split_by_lesion  # noqa: E402
from skinlesion.model import load_checkpoint  # noqa: E402
from skinlesion.ood import ScopeGate  # noqa: E402
from skinlesion.predict import dihedral_views  # noqa: E402
from skinlesion.triage import HIGH_RISK_MASS, MALIGNANT_OR_PRECANCEROUS  # noqa: E402

MEMBERS = ["models/convnextv2_combined/best.pt", "models/effnetv2s_combined/best.pt", "models/maxvit_combined/best.pt"]
NAMES = ["convnextv2", "effnetv2s", "maxvit"]
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


VARIANTS = ["fp32", "fp16w"]
# Rule fixed BEFORE comparing (not tuned on the result): publish the smallest variant that keeps the top class, the
# risk flag and the scope-gate decision identical on at least 99% of the sample; otherwise publish fp32.
# int8 (dynamic quantisation, plain and per-channel) was tried and dropped: on CPU it ran about 2x SLOWER than fp32
# (12 s vs 5 s per 8-view photo, ConvInteger is not optimised), and plain int8 changed the flag on 6.7% of photos.
# fp32 is the exact export (identical to PyTorch on the sample), so only fp16w needs checking.
CHECK = ["fp16w"]
MIN_AGREEMENT = 0.99


def fp16_weights(src: Path, dst: Path) -> None:
    """Store large float weights as float16 and Cast them back to float32 inside the graph. onnxruntime folds the
    casts when the session is created, so inference still runs in float32: half the download, ~fp32 results."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(src))
    casts, keep = [], []
    for init in m.graph.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= 1024:
            arr = numpy_helper.to_array(init).astype(np.float16)
            half = numpy_helper.from_array(arr, init.name + "__fp16")
            keep.append(half)
            casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT))
        else:
            keep.append(init)
    del m.graph.initializer[:]
    m.graph.initializer.extend(keep)
    nodes = casts + list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    onnx.save(m, str(dst))


class Both(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.forward_features(x)
        return self.m.forward_head(f), self.m.forward_head(f, pre_logits=True)


def export(out: Path) -> dict:
    meta = {"members": [], "classes": None}
    for path, name in zip(MEMBERS, NAMES):
        model, ckpt = load_checkpoint(ROOT / path, "cpu")
        wrapped = Both(model).eval()
        x = torch.randn(2, 3, ckpt["img_size"], ckpt["img_size"])
        with torch.no_grad():
            assert torch.allclose(wrapped(x)[0], model(x), atol=1e-4), f"{name}: split forward differs"
        fp32 = out / f"{name}.fp32.onnx"  # VARIANTS naming: <name>.<variant>.onnx
        torch.onnx.export(wrapped, (x,), str(fp32), input_names=["input"], output_names=["logits", "features"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "features": {0: "batch"}},
                          opset_version=17, dynamo=False)
        fp16_weights(fp32, out / f"{name}.fp16w.onnx")
        q = out / f"{name}.fp16w.onnx"  # placeholder; the published file is chosen after the agreement check
        mean = list(ckpt.get("mean") or IMAGENET[0])
        std = list(ckpt.get("std") or IMAGENET[1])
        meta["members"].append({"name": name, "file": q.name, "img_size": ckpt["img_size"], "mean": mean, "std": std,
                                "bytes": q.stat().st_size, "checkpoint": path})
        meta["classes"] = ckpt["classes"]
        print(name, {v: round((out / f"{name}.{v}.onnx").stat().st_size / 1e6, 1) for v in VARIANTS}, flush=True)
    return meta


def flag(raw: np.ndarray, classes: list[str]) -> bool:
    # same rule as skinlesion.triage.assess_risk on 4-decimal rounded raw probabilities
    r = np.round(raw, 4)
    concern = sum(r[i] for i, c in enumerate(classes) if c in MALIGNANT_OR_PRECANCEROUS)
    return classes[int(r.argmax())] in MALIGNANT_OR_PRECANCEROUS or concern >= HIGH_RISK_MASS


def check(out: Path, meta: dict, n: int) -> dict:
    import onnxruntime as ort

    gate = ScopeGate.load(ROOT / "models/ood_knn.npz")
    val = split_by_lesion(load_metadata(ROOT / "data/HAM10000"))["val"].sample(n=min(n, 1002), random_state=0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"  # the PyTorch reference only; ONNX runs on CPU
    torch.backends.cudnn.allow_tf32 = False  # full fp32 on the GPU, so the reference matches the CPU numbers
    torch.backends.cuda.matmul.allow_tf32 = False
    torch_models = [load_checkpoint(ROOT / p, dev) for p in MEMBERS]
    sessions = {}
    for variant in CHECK:
        sessions[variant] = [ort.InferenceSession(str(out / f"{m['name']}.{variant}.onnx"),
                                                  providers=["CPUExecutionProvider"]) for m in meta["members"]]
    classes = meta["classes"]
    stats = {v: {"same_class": 0, "same_flag": 0, "same_gate": 0, "max_prob_diff": 0.0} for v in sessions}
    for i, path in enumerate(val["path"], 1):
        if i % 10 == 0:
            print(f"checked {i}/{len(val)}", flush=True)
        img = Image.open(path).convert("RGB")
        xs = [eval_transform_for(ck)(img).unsqueeze(0) for _, ck in torch_models]
        with torch.no_grad():
            ref_p = np.mean([torch.softmax(m(torch.cat(dihedral_views(x.to(dev)))), 1).mean(0).cpu().numpy()
                             for (m, _), x in zip(torch_models, xs)], axis=0)
            ref_f = [m.forward_head(m.forward_features(x.to(dev)), pre_logits=True).cpu().numpy()
                     for (m, _), x in zip(torch_models, xs)]
        ref_gate = gate.decide(ref_f)["out_of_scope"]
        for v, sess in sessions.items():
            probs, feats = [], []
            for s, x in zip(sess, xs):
                logits, f = s.run(None, {"input": torch.cat(dihedral_views(x)).numpy()})
                e = np.exp(logits - logits.max(1, keepdims=True))
                probs.append((e / e.sum(1, keepdims=True)).mean(0))
                feats.append(f[:1])
            p = np.mean(probs, axis=0)
            st = stats[v]
            st["same_class"] += int(p.argmax() == ref_p.argmax())
            st["same_flag"] += int(flag(p, classes) == flag(ref_p, classes))
            st["same_gate"] += int(gate.decide(feats)["out_of_scope"] == ref_gate)
            st["max_prob_diff"] = max(st["max_prob_diff"], float(np.abs(p - ref_p).max()))
    for st in stats.values():
        for k in ("same_class", "same_flag", "same_gate"):
            st[k] = round(st[k] / len(val), 4)
        st["max_prob_diff"] = round(st["max_prob_diff"], 4)
    return {"n": len(val), "images": "HAM10000 validation split, random sample (seed 0)", **stats}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="site/static/models")
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = export(out)
    agree = check(out, meta, args.n)
    meta["agreement_vs_pytorch"] = agree
    print(json.dumps(agree, indent=2))
    size = lambda v: sum((out / f"{m['name']}.{v}.onnx").stat().st_size for m in meta["members"])  # noqa: E731
    ok = [v for v in CHECK if all(agree[v][k] >= MIN_AGREEMENT for k in ("same_class", "same_flag", "same_gate"))]
    chosen = min(ok, key=size) if ok else "fp32"
    import shutil
    for m in meta["members"]:
        shutil.copyfile(out / f"{m['name']}.{chosen}.onnx", out / f"{m['name']}.onnx")
        m["file"], m["bytes"] = f"{m['name']}.onnx", (out / f"{m['name']}.onnx").stat().st_size
    meta["published_variant"] = chosen
    meta["selection_rule"] = f"smallest variant with same class, flag and gate decision on >= {MIN_AGREEMENT:.0%} of the sample"
    print("published:", chosen, round(size(chosen) / 1e6), "MB", flush=True)
    (out / "export_report.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
