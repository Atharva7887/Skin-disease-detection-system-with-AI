"""Patient metadata (age, sex, body site) as model inputs.

HAM10000 / ISIC 2018 and ISIC 2019 name body sites differently; both are mapped onto one coarse vocabulary.
Every field may be unknown: the app's quick analyser collects none of them, so a model trained with metadata
must also work with an all-unknown vector (training randomly hides the metadata, see ``meta_dropout``).

Vector layout (12 values): [age/100, age_missing, sex one-hot (male, female, unknown), site one-hot (7)].
"""
from __future__ import annotations

import math

import numpy as np
import torch

SITES = ["head_neck", "trunk", "upper_extremity", "lower_extremity", "palms_soles", "oral_genital", "unknown"]
SEXES = ["male", "female", "unknown"]
META_DIM = 2 + len(SEXES) + len(SITES)

_SITE_MAP = {
    # HAM10000 / ISIC 2018 "localization"
    "scalp": "head_neck", "face": "head_neck", "ear": "head_neck", "neck": "head_neck",
    "back": "trunk", "chest": "trunk", "abdomen": "trunk", "trunk": "trunk",
    "upper extremity": "upper_extremity", "hand": "upper_extremity",
    "lower extremity": "lower_extremity", "foot": "lower_extremity",
    "acral": "palms_soles", "genital": "oral_genital",
    # ISIC 2019 "anatom_site_general"
    "head/neck": "head_neck", "anterior torso": "trunk", "posterior torso": "trunk", "lateral torso": "trunk",
    "palms/soles": "palms_soles", "oral/genital": "oral_genital",
    # assistant intake answers
    "arm": "upper_extremity", "leg": "lower_extremity",
}


def site_group(raw) -> str:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return "unknown"
    return _SITE_MAP.get(str(raw).strip().lower(), "unknown")


def encode(age=None, sex=None, site=None) -> np.ndarray:
    v = np.zeros(META_DIM, dtype=np.float32)
    if age is None or (isinstance(age, float) and math.isnan(age)):
        v[1] = 1.0
    else:
        v[0] = float(np.clip(age, 0, 100)) / 100.0
    s = str(sex).strip().lower() if sex is not None and not (isinstance(sex, float) and math.isnan(sex)) else "unknown"
    v[2 + (SEXES.index(s) if s in SEXES else 2)] = 1.0
    v[2 + len(SEXES) + SITES.index(site_group(site))] = 1.0
    return v


UNKNOWN = encode()


def encode_frame(df) -> np.ndarray:
    """Encode a metadata DataFrame that has (some of) the columns age, sex, site / localization."""
    site_col = "site" if "site" in df else ("localization" if "localization" in df else None)
    return np.stack([encode(r.get("age"), r.get("sex"), r.get(site_col) if site_col else None)
                     for r in df.to_dict("records")]) if len(df) else np.zeros((0, META_DIM), np.float32)


def unknown_batch(n: int, device=None) -> torch.Tensor:
    return torch.from_numpy(UNKNOWN).to(device).expand(n, -1)
