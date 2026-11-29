"""Pick the ensemble on the validation split, then test that one ensemble once on ISIC 2018.

Reads <probs>/<name>.val.npz from scripts/dump_probs.py and scores every subset of members (equal-weight
average of TTA probabilities). Pre-registered rule (fixed before any ISIC 2018 number was seen): a subset is
eligible only if, on validation, it is no worse than the shipped ensemble on
  * melanoma flag rate (the app's HIGH rule: top class mel/bcc/akiec OR their mass >= 0.20),
  * balanced accuracy (mean per-class recall, so accuracy cannot be bought with nevi at the cost of rare classes),
  * nevus false-alarm rate (+0.02 slack for the 1-2 image noise of a 1,002-image split);
among eligible subsets the highest validation accuracy wins. Ties go to fewer members (smaller download). Only then is <name>.isic2018.npz opened,
for the chosen subset and for the shipped one (the baseline), and the result is written to --out.

    python scripts/select_ensemble.py --probs probs --baseline convnextv2_combined,effnetv2s_combined,maxvit_combined
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skinlesion.config import CLASS_CODES  # noqa: E402
from skinlesion.triage import HIGH_RISK_MASS  # noqa: E402

BAD = [CLASS_CODES.index(c) for c in ("mel", "bcc", "akiec")]
MEL = CLASS_CODES.index("mel")


def load(probs_dir: Path, name: str, split: str):
    # allow_pickle only for the image_id string column; these files are written by our own dump_probs.py
    d = np.load(probs_dir / f"{name}.{split}.npz", allow_pickle=True)
    return d["probs"], d["y"], d["image_id"]


def score(p: np.ndarray, y: np.ndarray) -> dict:
    pred = p.argmax(1)
    conc = np.round(p[:, BAD].sum(1), 4)
    flag = np.isin(pred, BAD) | (conc >= HIGH_RISK_MASS)
    return {"accuracy": float((pred == y).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "melanoma_recall": float((pred[y == MEL] == MEL).mean()),
            "melanoma_flagged": float(flag[y == MEL].mean()),
            "malignant_flagged": float(flag[np.isin(y, BAD)].mean()),
            "nevus_false_alarms": float(flag[y == CLASS_CODES.index("nv")].mean())}


def ensemble(probs_dir, names, split):
    ps, y, ids = [], None, None
    for n in names:
        p, yy, ii = load(probs_dir, n, split)
        if ids is None:
            y, ids = yy, ii
        assert (ii == ids).all(), f"{n}: image order differs"
        ps.append(p)
    return np.mean(ps, 0), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default="probs")
    ap.add_argument("--baseline", required=True, help="comma-separated member names of the shipped ensemble")
    ap.add_argument("--max-members", type=int, default=4)
    ap.add_argument("--out", default="results/ensemble_selection.json")
    a = ap.parse_args()
    d = Path(a.probs)
    names = sorted(f.name[:-len(".val.npz")] for f in d.glob("*.val.npz"))
    base = a.baseline.split(",")
    base_val = score(*ensemble(d, base, "val"))
    rows = []
    for k in range(1, min(a.max_members, len(names)) + 1):
        for combo in itertools.combinations(names, k):
            rows.append({"members": list(combo), **score(*ensemble(d, combo, "val"))})
    rows.sort(key=lambda r: (-r["accuracy"], len(r["members"])))
    print(f"validation, {len(rows)} subsets; baseline {base}: acc {base_val['accuracy']:.3f} "
          f"mel-flagged {base_val['melanoma_flagged']:.3f}")
    for r in rows[:15]:
        print(f"  acc {r['accuracy']:.3f} bal {r['balanced_accuracy']:.3f} F1 {r['macro_f1']:.3f} "
              f"mel-flag {r['melanoma_flagged']:.3f} nv-alarm {r['nevus_false_alarms']:.3f}  {'+'.join(r['members'])}")
    ok = [r for r in rows if r["melanoma_flagged"] >= base_val["melanoma_flagged"]
          and r["balanced_accuracy"] >= base_val["balanced_accuracy"]
          and r["nevus_false_alarms"] <= base_val["nevus_false_alarms"] + 0.02]
    print(f"{len(ok)} subsets meet the melanoma-flag, balanced-accuracy and nevus-false-alarm constraints")
    chosen = ok[0] if ok else None
    if chosen is None:
        print("no subset meets the constraints; keeping the shipped ensemble")
        chosen = {"members": base, **base_val}
    print("chosen on validation:", "+".join(chosen["members"]))
    # the one look at ISIC 2018
    test = {"chosen": score(*ensemble(d, chosen["members"], "isic2018")),
            "baseline": score(*ensemble(d, base, "isic2018"))}
    for k, m in test.items():
        print(f"ISIC 2018 {k:8s}: acc {m['accuracy']:.3f} bal {m['balanced_accuracy']:.3f} F1 {m['macro_f1']:.3f} "
              f"mel-flagged {m['melanoma_flagged']:.3f} nevus false alarms {m['nevus_false_alarms']:.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"rule": __doc__.split("\n\n")[1], "baseline_members": base,
                                       "validation_baseline": base_val, "chosen": chosen,
                                       "validation_top": rows[:20], "isic2018": test}, indent=1))


if __name__ == "__main__":
    main()
