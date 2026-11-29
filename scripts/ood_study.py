"""How does the app treat images that are not lesions, and which detector separates them best?

Protocol: detectors are fitted on training features; the acceptance threshold is the 95th percentile of the
HAM10000 *validation* scores; results are reported on the independent ISIC 2018 set (in-distribution test) and
on several out-of-distribution sets generated locally. No threshold is chosen using ISIC 2018 or the OOD sets.

    python scripts/ood_study.py                                   # shipped (v2) ensemble -> logs/ood_study.json
    python scripts/ood_study.py --ckpts A B C --calibration webapp/calibration_r3.json --out logs/ood_study_r3.json
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skinlesion.config import CLASS_CODES
from skinlesion.data import eval_transform_for, load_metadata, split_by_lesion
from skinlesion.model import load_checkpoint
from skinlesion.ood import energy_score, fit_mahalanobis, knn_score, mahalanobis_score, msp_score
from skinlesion.triage import HIGH_RISK_MASS, LOW_CONFIDENCE, MALIGNANT_OR_PRECANCEROUS

_ap = argparse.ArgumentParser()
_ap.add_argument("--ckpts", nargs="+",
                 default=["models/convnextv2_combined/best.pt", "models/effnetv2s_combined/best.pt", "models/maxvit_combined/best.pt"])
_ap.add_argument("--calibration", default="webapp/calibration.json")
_ap.add_argument("--out", default="logs/ood_study.json")
ARGS = _ap.parse_args()
CKPTS = ARGS.ckpts
# short per-model tags for the result keys ("knn-convnext", ...); the "-all3" keys average all members
TAGS = [Path(c).parent.name.replace("_combined", "").replace("convnextv2", "convnext").replace("effnetv2s", "effnetv2") for c in CKPTS]
TEMPERATURE = json.load(open(ROOT / ARGS.calibration))["temperature"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rng = np.random.default_rng(0)


class ListDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        im = Image.open(it).convert("RGB") if isinstance(it, (str, Path)) else it
        return self.tf(im)


@torch.no_grad()
def extract(model, tf, items, workers):
    dl = DataLoader(ListDS(items, tf), batch_size=64, num_workers=workers)
    L, F = [], []
    for x in dl:
        fm = model.forward_features(x.to(dev))
        F.append(model.forward_head(fm, pre_logits=True).float().cpu())
        L.append(model.forward_head(fm).float().cpu())
    return torch.cat(L).numpy(), torch.cat(F).numpy()


# ------------------------------------------------------------------ data
ham = load_metadata(ROOT / "data/HAM10000")
splits = split_by_lesion(ham)
train_df = splits["train"].sample(3000, random_state=0)
val_df = splits["val"]
isic = load_metadata(ROOT / "data/ISIC2018", "ISIC2018_Task3_Test_GroundTruth.csv")

ID_SETS = {"train": [str(p) for p in train_df.path], "val": [str(p) for p in val_df.path], "isic": [str(p) for p in isic.path]}
train_labels, isic_labels = train_df["label"].to_numpy(), isic["label"].to_numpy()


def make_ood():
    sets = {}
    sets["noise (uniform/gaussian)"] = [Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)) for _ in range(75)] + \
        [Image.fromarray(np.clip(rng.normal(128, 50, (256, 256, 3)), 0, 255).astype(np.uint8)) for _ in range(75)]
    flat = [Image.new("RGB", (256, 256), tuple(int(v) for v in rng.integers(0, 256, 3))) for _ in range(60)]
    grads = []
    for _ in range(60):
        a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        t = np.linspace(0, 1, 256)[None, :, None]
        grads.append(Image.fromarray((a[None, None] * (1 - t) + b[None, None] * t).repeat(256, 0).astype(np.uint8)))
    sets["flat colours / gradients"] = flat + grads
    ui = [Image.open(p).convert("RGB") for pat in ("screenshots/*.png", "screenshots/*.jpg", "DT/*.png", "DT/*.webp")
          for p in sorted(glob.glob(str(ROOT / pat)))]
    sets["UI screenshots / diagrams"] = ui
    # lesion-free skin patches cut from the corners of HAM10000 validation images (proxy for "normal skin")
    patches = []
    for p in val_df.path.sample(frac=1, random_state=1):
        im = Image.open(p).convert("RGB"); w, h = im.size; s = int(0.3 * min(w, h))
        for box in ((0, 0), (w - s, 0), (0, h - s), (w - s, h - s)):
            c = im.crop((box[0], box[1], box[0] + s, box[1] + s)); a = np.asarray(c, dtype=np.float32)
            lum = a.mean(2)
            if 90 < lum.mean() < 225 and lum.std() < 14 and np.percentile(lum, 5) > 60 and a[..., 0].mean() > a[..., 1].mean() > a[..., 2].mean():
                patches.append(c.resize((224, 224))); break
        if len(patches) >= 250:
            break
    sets["healthy-skin patches (proxy)"] = patches
    base = [Image.open(p).convert("RGB") for p in val_df.path.sample(120, random_state=2)]
    sets["lesion photo, heavy blur"] = [im.filter(ImageFilter.GaussianBlur(10)) for im in base]
    sets["lesion photo, grayscale"] = [ImageOps.grayscale(im).convert("RGB") for im in base]
    sets["lesion photo, colour-inverted"] = [ImageOps.invert(im) for im in base]
    far = []
    for im in base:
        bg = tuple(int(v) for v in np.median(np.asarray(im).reshape(-1, 3), axis=0))
        canvas = Image.new("RGB", im.size, bg); small = im.resize((im.width // 4, im.height // 4))
        canvas.paste(small, ((im.width - small.width) // 2, (im.height - small.height) // 2)); far.append(canvas)
    sets["lesion far away in frame"] = far
    return sets


OOD_SETS = make_ood()
print({k: len(v) for k, v in OOD_SETS.items()}, flush=True)

# ------------------------------------------------------------------ extraction
out = {name: {} for name in list(ID_SETS) + list(OOD_SETS)}   # set -> model idx -> (logits, feats)
for mi, path in enumerate(CKPTS):
    model, ck = load_checkpoint(ROOT / path, dev); tf = eval_transform_for(ck)
    for name, items in {**ID_SETS, **OOD_SETS}.items():
        out[name][mi] = extract(model, tf, items, workers=0)  # workers>0 re-runs this unguarded script on Windows
    del model; torch.cuda.empty_cache(); print("extracted", path, flush=True)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def ensemble_probs(name):
    return np.mean([softmax(out[name][m][0]) for m in range(len(CKPTS))], axis=0)


# ------------------------------------------------------------------ 1) what the app does TODAY
print("\n=== What the app does today with images that are NOT lesions (shipped ensemble, calibrated) ===")
print(f"{'set':32s} {'n':>4s} {'>=90% shown':>12s} {'flag high':>10s} {'elevated':>9s} {'low':>5s}")
bad = [CLASS_CODES.index(c) for c in MALIGNANT_OR_PRECANCEROUS]
def today(name):
    p = ensemble_probs(name); q = p ** (1 / TEMPERATURE); q /= q.sum(1, keepdims=True)
    high = np.isin(p.argmax(1), bad) | (p[:, bad].sum(1) >= HIGH_RISK_MASS)
    elev = ~high & (p.max(1) < LOW_CONFIDENCE)
    return len(p), (q.max(1) >= 0.9).mean(), high.mean(), elev.mean(), (~high & ~elev).mean()
for name in ["val", "isic"] + list(OOD_SETS):
    n, c90, hi, el, lo = today(name)
    print(f"{('ID: ' + name) if name in ID_SETS else name:32s} {n:4d} {c90:12.0%} {hi:10.0%} {el:9.0%} {lo:5.0%}")

# ------------------------------------------------------------------ 2) detectors
def scores(name):
    """dict method -> score array (higher = more OOD) for a set."""
    d = {"max-softmax": msp_score(ensemble_probs(name)),
         "energy": energy_score(np.mean([out[name][m][0] for m in range(len(CKPTS))], axis=0))}
    for mi, tag in enumerate(TAGS):
        d[f"mahalanobis-{tag}"] = mahalanobis_score(out[name][mi][1], MAH[mi])
        d[f"knn-{tag}"] = knn_score(out[name][mi][1], out["train"][mi][1])
    return d

MAH = [fit_mahalanobis(out["train"][mi][1], train_labels) for mi in range(len(CKPTS))]
S = {name: scores(name) for name in out}
# combine the three models' distance scores after standardising each with validation statistics
for fam in ("mahalanobis", "knn"):
    keys = [f"{fam}-{t}" for t in TAGS]
    mu = {k: S["val"][k].mean() for k in keys}; sd = {k: S["val"][k].std() + 1e-9 for k in keys}
    for name in S:
        S[name][f"{fam}-all3"] = np.mean([(S[name][k] - mu[k]) / sd[k] for k in keys], axis=0)

methods = list(S["val"])
print("\n=== Detectors: threshold = 95th percentile of VALIDATION scores (accepts 95% of validation lesions) ===")
print("detection rate = share of the OOD set rejected; ISIC rejected = lesion photos wrongly rejected (independent set)")
head = f"{'method':20s} {'ISIC rej':>8s} {'ISIC mel rej':>12s} | " + " ".join(f"{k[:11]:>11s}" for k in OOD_SETS)
print(head)
mel = isic_labels == CLASS_CODES.index("mel")
results = {}
for m in methods:
    thr = np.percentile(S["val"][m], 95)
    rej_isic = (S["isic"][m] > thr).mean(); rej_mel = (S["isic"][m][mel] > thr).mean()
    det = {k: float((S[k][m] > thr).mean()) for k in OOD_SETS}
    auc = {k: float(roc_auc_score(np.r_[np.zeros(len(S['isic'][m])), np.ones(len(S[k][m]))], np.r_[S['isic'][m], S[k][m]])) for k in OOD_SETS}
    results[m] = {"threshold": float(thr), "isic_rejected": float(rej_isic), "isic_mel_rejected": float(rej_mel), "detect": det, "auroc": auc}
    print(f"{m:20s} {rej_isic:8.1%} {rej_mel:12.1%} | " + " ".join(f"{det[k]:11.0%}" for k in OOD_SETS))
print("\nAUROC (ISIC 2018 lesions vs each OOD set; 0.5 = chance, 1.0 = perfect):")
print(f"{'method':20s} " + " ".join(f"{k[:11]:>11s}" for k in OOD_SETS) + "   mean")
for m in methods:
    a = results[m]["auroc"]; print(f"{m:20s} " + " ".join(f"{a[k]:11.3f}" for k in OOD_SETS) + f"   {np.mean(list(a.values())):.3f}")
json.dump(results, open(ROOT / ARGS.out, "w"), indent=2)
