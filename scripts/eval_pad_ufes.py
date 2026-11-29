"""Phone-photo gap: run the app's pipeline, unchanged, on PAD-UFES-20 (test only; nothing is fitted or tuned here).

PAD-UFES-20 (Pacheco et al. 2020, CC BY 4.0, data.mendeley.com/datasets/zr7vgbcyr2) has 2,298 smartphone photos
of six lesion types. Mapping to our seven classes: ACK -> akiec, BCC -> bcc, MEL -> mel, NEV -> nv, SEK -> bkl.
SCC (with Bowen's disease) has no class of its own here; it counts only in the flag numbers (it should be flagged).

For each ensemble profile it reports, with the app's own code paths (Predictor.check_scope, Predictor.predict on raw
probabilities, the written HIGH rule):
  * scope gate: share of real lesion photos refused (per class), since the gate's banks are dermoscopy-only
  * accuracy and balanced accuracy on the five mapped classes, over all photos (as if the gate were off)
  * flag rates: melanomas, all skin cancers (BCC, MEL, SCC), SCC, actinic keratoses; false alarms on nevi and SEK
  * the same flag rates restricted to photos the gate accepts, and by Fitzpatrick skin type where recorded
Results: results/pad_ufes20.json; per-image raw probabilities: results/pad_ufes20_<profile>.npz.

    python scripts/eval_pad_ufes.py --data data/PAD-UFES-20 --profiles v2 r3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skinlesion.config import CLASS_CODES  # noqa: E402
from skinlesion.predict import Predictor  # noqa: E402
from skinlesion.triage import HIGH_RISK_MASS, MALIGNANT_OR_PRECANCEROUS  # noqa: E402
from webapp.app import PROFILES, load_calibration, profile_files  # noqa: E402

TO_HAM = {"ACK": "akiec", "BCC": "bcc", "MEL": "mel", "NEV": "nv", "SEK": "bkl"}
BAD = [CLASS_CODES.index(c) for c in MALIGNANT_OR_PRECANCEROUS]


def find_images(data: Path) -> dict[str, Path]:
    return {p.name: p for p in data.rglob("*.png")}


def rate(mask: np.ndarray, sel: np.ndarray) -> dict:
    n = int(sel.sum())
    return {"rate": round(float(mask[sel].mean()), 4) if n else None, "n": n}


def summarise(df: pd.DataFrame, probs: np.ndarray, refused: np.ndarray) -> dict:
    pred = probs.argmax(1)
    conc = np.round(probs[:, BAD].sum(1), 4)
    flag = np.isin(pred, BAD) | (conc >= HIGH_RISK_MASS)
    dx = df["diagnostic"].to_numpy()
    mapped = df["diagnostic"].isin(TO_HAM).to_numpy()
    y = np.array([CLASS_CODES.index(TO_HAM[d]) if d in TO_HAM else -1 for d in dx])
    recalls = {d: round(float((pred[dx == d] == CLASS_CODES.index(TO_HAM[d])).mean()), 4) for d in TO_HAM}
    cancer = np.isin(dx, ["BCC", "MEL", "SCC"])

    def flags(sel_base):
        return {"melanoma_flagged": rate(flag, sel_base & (dx == "MEL")),
                "skin_cancer_flagged": rate(flag, sel_base & cancer),
                "scc_flagged": rate(flag, sel_base & (dx == "SCC")),
                "bcc_flagged": rate(flag, sel_base & (dx == "BCC")),
                "ack_flagged": rate(flag, sel_base & (dx == "ACK")),
                "nevus_false_alarms": rate(flag, sel_base & (dx == "NEV")),
                "sek_false_alarms": rate(flag, sel_base & (dx == "SEK"))}

    everyone = np.ones(len(df), bool)
    fitz = df["fitspatrick"].to_numpy()
    by_fitz = {}
    for f in sorted(set(fitz[~pd.isna(fitz)])):
        sel = fitz == f
        by_fitz[f"type_{int(f)}"] = {"n": int(sel.sum()), "accuracy_mapped": rate(pred == y, sel & mapped),
                                     **{k: v for k, v in flags(sel).items() if k in ("skin_cancer_flagged", "nevus_false_alarms")}}
    return {
        "n_images": int(len(df)),
        "scope_gate_refused": {"all": rate(refused, everyone),
                               **{d: rate(refused, dx == d) for d in sorted(set(dx))}},
        "accuracy_mapped_classes": round(float((pred[mapped] == y[mapped]).mean()), 4),
        "balanced_accuracy_mapped_classes": round(float(np.mean(list(recalls.values()))), 4),
        "recall_by_class": recalls,
        "predicted_class_counts": {c: int((pred == i).sum()) for i, c in enumerate(CLASS_CODES)},
        "flags_all_photos": flags(everyone),
        "flags_gate_accepted": flags(~refused),
        "by_fitzpatrick": by_fitz,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/PAD-UFES-20")
    ap.add_argument("--profiles", nargs="+", default=["v2", "r3"])
    ap.add_argument("--out", default="results/pad_ufes20.json")
    ap.add_argument("--limit", type=int, default=0, help="first N photos only (smoke test)")
    a = ap.parse_args()
    data = ROOT / a.data
    df = pd.read_csv(data / "metadata.csv")
    imgs = find_images(data)
    missing = [i for i in df["img_id"] if i not in imgs]
    if missing:
        sys.exit(f"{len(missing)} images missing under {data} (unzip imgs_part_*.zip), e.g. {missing[:3]}")
    if a.limit:
        df = df.head(a.limit)
    out_path = ROOT / a.out
    report = json.loads(out_path.read_text()) if out_path.is_file() and not a.limit else {}
    report["dataset"] = ("PAD-UFES-20 (Pacheco et al. 2020), 2,298 smartphone photos, CC BY 4.0; test only. "
                         "Mapping ACK->akiec, BCC->bcc, MEL->mel, NEV->nv, SEK->bkl; SCC has no class and counts only in flag rates.")
    for prof in a.profiles:
        members = PROFILES[prof]["members"]
        files = profile_files(prof)
        cal = load_calibration(members, files["calibration"])
        pred = Predictor(members, tta=True, temperature=cal["temperature"] if cal else 1.0, scope_gate=files["gate"])
        assert pred.scope_gate is not None, f"no scope gate fitted for {prof} ({files['gate']})"
        idx = {c: i for i, c in enumerate(pred.classes)}
        assert pred.classes == CLASS_CODES
        probs, refused, t0 = np.zeros((len(df), len(CLASS_CODES)), np.float32), np.zeros(len(df), bool), time.time()
        for n, img_id in enumerate(df["img_id"]):
            im = ImageOps.exif_transpose(Image.open(imgs[img_id])).convert("RGB")
            refused[n] = pred.check_scope(im)["out_of_scope"]
            for r in pred.predict(im, top_k=len(CLASS_CODES)):
                probs[n, idx[r["code"]]] = r["raw_probability"]
            if n % 200 == 0:
                print(f"{prof}: {n}/{len(df)} ({time.time() - t0:.0f}s)", flush=True)
        np.savez(ROOT / f"results/pad_ufes20_{prof}.npz", probs=probs, refused=refused, img_id=df["img_id"].to_numpy().astype(str),
                 diagnostic=df["diagnostic"].to_numpy().astype(str))
        report[prof] = {"members": members, **summarise(df, probs, refused)}
        s = report[prof]
        print(f"{prof}: acc {s['accuracy_mapped_classes']:.3f} bal {s['balanced_accuracy_mapped_classes']:.3f} | "
              f"gate refused {s['scope_gate_refused']['all']['rate']:.1%} | "
              f"mel flagged {s['flags_all_photos']['melanoma_flagged']['rate']} cancer flagged "
              f"{s['flags_all_photos']['skin_cancer_flagged']['rate']} nevus alarms {s['flags_all_photos']['nevus_false_alarms']['rate']}",
              flush=True)
        del pred
    if not a.limit:
        out_path.write_text(json.dumps(report, indent=1))
        print("wrote", out_path)


if __name__ == "__main__":
    main()
