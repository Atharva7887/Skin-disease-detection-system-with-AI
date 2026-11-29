"""Save each checkpoint's 8-view TTA probabilities for ensemble selection.

Writes <out>/<name>.val.npz (HAM10000 lesion-level validation split, seed 42, as in train.py) and, separately,
<out>/<name>.isic2018.npz. Ensemble selection reads only the .val files; the ISIC 2018 file is opened once,
for the ensemble already chosen (scripts/select_ensemble.py).

    python scripts/dump_probs.py --ham /root/data/HAM10000 --isic2018 /root/data/ISIC2018 --out probs CKPT [CKPT ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skinlesion.data import LesionDataset, eval_transform_for, load_metadata, split_by_lesion  # noqa: E402
from skinlesion.model import load_checkpoint  # noqa: E402
from skinlesion.predict import model_probs  # noqa: E402


def run(model, ckpt, df, dev, bs, workers):
    loader = DataLoader(LesionDataset(df, eval_transform_for(ckpt)), batch_size=bs, num_workers=workers)
    probs, ys = [], []
    for x, y in loader:
        probs.append(model_probs(model, x.to(dev, non_blocking=True), tta=True).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--ham", required=True)
    ap.add_argument("--isic2018", required=True)
    ap.add_argument("--out", default="probs")
    ap.add_argument("--batch-size", type=int, default=16, help="images per batch (x8 views)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = {"val": split_by_lesion(load_metadata(a.ham), seed=42)["val"],
            "isic2018": load_metadata(a.isic2018, "ISIC2018_Task3_Test_GroundTruth.csv")}
    for path in a.checkpoints:
        name = Path(path).parent.name
        model, ckpt = load_checkpoint(path, dev)
        model.eval()
        for split, df in sets.items():
            f = out / f"{name}.{split}.npz"
            if f.exists():
                print(f"skip {f}", flush=True)
                continue
            p, y = run(model, ckpt, df, dev, a.batch_size, a.workers)
            np.savez(f, probs=p, y=y, image_id=df["image_id"].to_numpy())
            print(f"{name} {split}: {len(y)} images, saved {f}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
