"""Build the free static site (Netlify) where the models run in the visitor's browser.

Renders every page with the Flask app (static_site=True: the photo check uses static/browser/screen.js instead of
/api/predict, and the server-only features, the guided check and the question box, are left out), copies
webapp/static, and writes the browser-side inputs to site/static/models:
  convnextv2.onnx, effnetv2s.onnx, maxvit.onnx   fp16-weight models from scripts/export_onnx.py (run that first)
  gate_<i>.bin                                    the scope gate's feature banks (float16 unit rows)
  site_meta.json                                  preprocessing, classes, calibration, gate statistics, texts

    python scripts/export_onnx.py      # once per model change: writes site/static/models/*.onnx + export_report.json
    python scripts/build_static_site.py
Netlify publishes site/ as it is (netlify.toml); nothing is built on Netlify.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SITE = ROOT / "site"
MODELS = SITE / "static" / "models"
PAGES = {"/": "index.html", "/learn": "learn/index.html", "/technical": "technical/index.html",
         "/build": "build/index.html", "/contact": "contact/index.html", "/test": "test/index.html"}


def short_hash(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()[:10]


def webgpu_check() -> dict:
    f = ROOT / "results/webgpu_check.json"
    return json.loads(f.read_text()) if f.is_file() else {}


def site_meta() -> dict:
    from skinlesion.config import CLASS_NAMES, DISCLAIMER, OUT_OF_SCOPE_MESSAGE
    from skinlesion.info import CLASS_INFO
    from skinlesion.ood import ScopeGate
    from skinlesion.triage import _template_explanation

    report = json.loads((MODELS / "export_report.json").read_text())
    cal = json.loads((ROOT / "webapp/calibration.json").read_text())
    members = [m["checkpoint"] for m in report["members"]]
    assert cal["members"] == members, "calibration was fitted for other checkpoints"
    gate = ScopeGate.load(ROOT / "models/ood_knn.npz")
    assert list(gate.members) == members, "scope gate banks are not in member order"
    banks = []
    for i, b in enumerate(gate.banks):  # in member order
        f = MODELS / f"gate_{i}.bin"
        b.astype("<f2").tofile(f)
        banks.append({"file": f.name, "bytes": f.stat().st_size, "dim": int(b.shape[1]), "rows": int(b.shape[0]), "v": short_hash(f)})

    def explain(risk: str) -> str:
        s = _template_explanation({"predictions": [{"name": "X", "probability": 0.5}], "risk": risk})
        return s.split(").", 1)[1].strip()  # drop the first sentence (built in JS)

    return {
        "members": [{**{k: m[k] for k in ("name", "file", "img_size", "mean", "std", "bytes")}, "v": short_hash(MODELS / m["file"])}
                    for m in report["members"]],
        "classes": report["classes"],
        "class_names": CLASS_NAMES,
        "class_info": CLASS_INFO,
        "temperature": cal["temperature"],
        "gate": {"mus": gate.mus, "sds": gate.sds, "threshold": gate.threshold, "k": gate.k, "banks": banks},
        "texts": {"out_of_scope": OUT_OF_SCOPE_MESSAGE, "disclaimer": DISCLAIMER,
                  "explain_high": explain("high"), "explain_elevated": explain("elevated"), "explain_low": explain("low")},
        "agreement_vs_pytorch": report.get("agreement_vs_pytorch"),
        # GPU mode only if the WebGPU run passed the agreement check against the Python app (results/webgpu_check.json)
        "webgpu": webgpu_check().get("passed", False),
        "webgpu_check": webgpu_check(),
    }


def main() -> None:
    if not (MODELS / "export_report.json").is_file():
        sys.exit("Run scripts/export_onnx.py first (no site/static/models/export_report.json).")
    os.environ.pop("ANTHROPIC_API_KEY", None)  # the question box needs a server; keep it out of the static pages
    os.environ.pop("MODEL_PATH", None)
    from webapp.app import create_app

    # the browser runs the first (v2) ensemble: its ONNX files, calibration, scope gate and model card
    app = create_app(profile="v2")
    app.jinja_env.globals["static_site"] = True

    # pages
    for route, out in PAGES.items():
        r = app.test_client().get(route)
        assert r.status_code == 200, f"{route}: HTTP {r.status_code}"
        dest = SITE / out
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.data)

    # static files (keep site/static/models, which export_onnx.py owns)
    static = SITE / "static"
    for item in (ROOT / "webapp/static").iterdir():
        if item.name in (".taste-skill",):
            continue
        dest = static / item.name
        if dest.is_dir():
            shutil.rmtree(dest)
        if item.is_dir():
            shutil.copytree(item, dest, ignore=shutil.ignore_patterns(".taste-skill", "__pycache__"))
        else:
            shutil.copy2(item, dest)

    meta = site_meta()
    (MODELS / "site_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(m["bytes"] for m in meta["members"]) + sum(b["bytes"] for b in meta["gate"]["banks"])
    print(f"built {SITE}: {len(PAGES)} pages; browser download {total / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
