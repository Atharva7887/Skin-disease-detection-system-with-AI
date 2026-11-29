"""Fit the out-of-scope gate (kNN on penultimate features of every ensemble member) and evaluate it.

Same procedure as the comparison in scripts/ood_study.py, where this detector was chosen:
  * feature bank: 3,000 images from the HAM10000 training split (seed 0), one bank per model;
  * each model's kNN distance is standardised with HAM10000 *validation* statistics and the three are averaged;
  * threshold: 95th percentile of the validation scores (accept 95% of validation lesions).
No ISIC 2018 label is used to fit anything; ISIC 2018 is only reported.

Writes models/ood_knn.npz (next to the weights, git-ignored) and webapp/ood_eval.json (numbers for the UI).

    python scripts/fit_ood.py CKPT [CKPT ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skinlesion.config import CLASS_CODES
from skinlesion.data import eval_transform_for, load_metadata, split_by_lesion
from skinlesion.model import load_checkpoint, penultimate_features
from skinlesion.ood import ScopeGate, knn_score


@torch.no_grad()
def features(model, tf, paths, dev, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]).to(dev)
        out.append(penultimate_features(model, x).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="+")
    ap.add_argument("--bank-size", type=int, default=3000)
    ap.add_argument("--accept", type=float, default=95.0, help="percent of validation lesions to accept")
    ap.add_argument("--out", default="models/ood_knn.npz")
    ap.add_argument("--eval-out", default="webapp/ood_eval.json")
    ap.add_argument("--study", default="logs/ood_study.json", help="scripts/ood_study.py output for these checkpoints")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ham = load_metadata(ROOT / "data/HAM10000")
    splits = split_by_lesion(ham)
    train = [str(p) for p in splits["train"].sample(a.bank_size, random_state=0).path]
    val = [str(p) for p in splits["val"].path]
    isic = load_metadata(ROOT / "data/ISIC2018", "ISIC2018_Task3_Test_GroundTruth.csv")

    banks, mus, sds, isic_parts, val_parts = [], [], [], [], []
    for path in a.checkpoint:
        model, ck = load_checkpoint(ROOT / path, dev)
        tf = eval_transform_for(ck)
        bank = features(model, tf, train, dev)
        v = knn_score(features(model, tf, val, dev), bank)
        banks.append(bank)
        mus.append(float(v.mean()))
        sds.append(float(v.std() + 1e-9))
        val_parts.append(v)
        isic_parts.append(knn_score(features(model, tf, [str(p) for p in isic.path], dev), bank))
        print("done", path, flush=True)
        del model
        torch.cuda.empty_cache()

    combine = lambda parts: np.mean([(s - m) / d for s, m, d in zip(parts, mus, sds)], axis=0)  # noqa: E731
    threshold = float(np.percentile(combine(val_parts), a.accept))
    gate = ScopeGate(banks=banks, mus=mus, sds=sds, threshold=threshold, members=a.checkpoint)
    gate.save(ROOT / a.out)

    isic_scores = combine(isic_parts)
    mel = isic["label"].to_numpy() == CLASS_CODES.index("mel")
    study = json.load(open(ROOT / a.study)).get("knn-all3", {}) if (ROOT / a.study).is_file() else {}
    ev = {
        "method": "kNN distance (k=10, cosine) on the penultimate features of all three models, averaged after "
                  "standardising each with validation statistics",
        "threshold_rule": f"accepts {a.accept:.0f}% of HAM10000 validation lesions",
        "isic2018_lesions_refused": round(float((isic_scores > threshold).mean()), 4),
        "isic2018_melanomas_refused": round(float((isic_scores[mel] > threshold).mean()), 4),
        "n_isic2018": int(len(isic_scores)),
        "detection_on_test_sets": study.get("detect", {}),
        "note": "Out-of-scope test sets were generated locally (noise, flat colours, UI screenshots, lesion-free "
                "skin patches cut from dermoscopy images, degraded lesion photos). The detector was chosen by "
                "comparing methods on these same sets, so its detection rates are slightly optimistic. No "
                "everyday phone photos were available.",
    }
    (ROOT / a.eval_out).write_text(json.dumps(ev, indent=2))
    print(json.dumps(ev, indent=2))


if __name__ == "__main__":
    main()
