"""Flask app: web UI at / and JSON API at /api/predict.

    set MODEL_PATH=a.pt,b.pt,c.pt   (default: the 3-model ensemble in DEFAULT_MODEL_PATH)
    python -m webapp.app
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path

from flask import Flask, jsonify, render_template, request, url_for
from PIL import Image, UnidentifiedImageError

from langgraph.types import Command
from skinlesion.assistant.graph import build_assistant_graph
from skinlesion.assistant.prompts import CONSENT_CHIPS, CONSENT_MESSAGE
from skinlesion.assistant.render import render_report_html, render_report_markdown
from skinlesion.assistant.sessions import SessionManager
from skinlesion.config import DISCLAIMER, OUT_OF_SCOPE_MESSAGE, PERFORMANCE_NOTE
from skinlesion.info import CLASS_INFO, PRECAUTIONS
from skinlesion.llm import build_chat_graph, get_llm, known_codes, make_explainer
from skinlesion.triage import build_graph, run_triage

# Ensemble profiles. Each has its own calibration, model card, scope-gate evaluation, speed benchmark and scope
# gate (files carry the profile suffix), so both can be served and the numbers on the pages always belong to the
# models that are loaded. ConvNeXt-V2 tiny goes FIRST in both: the Grad-CAM heatmap is drawn from the first model.
#   v2: the first ensemble (224 px). The free static site runs it in the browser (ONNX, ~158 MB).
#   r3: round 3, selected on validation (scripts/select_ensemble.py): ConvNeXt-V2 tiny + EfficientNetV2-M 448
#       + EVA-02 Base 448. Too large for the browser; opt-in for the Python app (ENSEMBLE=r3).
# Default is v2: r3 is better on dermoscopy (ISIC 2018) but flags fewer melanomas on smartphone photos
# (PAD-UFES-20: 38 vs 44 of 52; results/pad_ufes20.json), which is what most users upload.
PROFILES = {
    "v2": {"suffix": "", "members": [
        "models/convnextv2_combined/best.pt",
        "models/effnetv2s_combined/best.pt",
        "models/maxvit_combined/best.pt",
    ]},
    "r3": {"suffix": "_r3", "members": [
        "models/convnextv2_combined/best.pt",
        "models/r3_effv2m_448/best.pt",
        "models/r3_eva02_b448/best.pt",
    ]},
}
DEFAULT_PROFILE = "v2"
DEFAULT_MODEL_PATH = ",".join(PROFILES[DEFAULT_PROFILE]["members"])
WEBAPP = Path(__file__).parent


def profile_files(profile: str) -> dict[str, Path]:
    sfx = PROFILES[profile]["suffix"]
    return {"calibration": WEBAPP / f"calibration{sfx}.json", "card": WEBAPP / f"model_card{sfx}.json",
            "ood": WEBAPP / f"ood_eval{sfx}.json", "bench": WEBAPP / f"benchmark{sfx}.json",
            "gate": WEBAPP.parent / f"models/ood_knn{sfx}.npz"}


def resolve_profile(profile: str | None) -> str:
    """ENSEMBLE env var or argument (default v2); r3 falls back to v2 when its checkpoints are not on disk."""
    name = profile or os.getenv("ENSEMBLE", DEFAULT_PROFILE)
    if name not in PROFILES:
        raise ValueError(f"unknown ENSEMBLE {name!r}; choose from {sorted(PROFILES)}")
    if name != "v2" and not all((WEBAPP.parent / m).is_file() for m in PROFILES[name]["members"]):
        return "v2"
    return name


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


ARCH_NAMES = [("convnextv2_tiny", "ConvNeXt-V2"), ("tf_efficientnetv2_s", "EfficientNetV2-S"),
              ("tf_efficientnetv2_m", "EfficientNetV2-M"), ("maxvit_tiny", "MaxViT"), ("eva02_base", "EVA-02"),
              ("convnextv2_base", "ConvNeXt-V2 Base")]


def model_names(card: dict | None) -> list[str]:
    """Display names of the loaded ensemble's models, in member order (falls back to the v2 names)."""
    if not card:
        return ["ConvNeXt-V2", "EfficientNetV2-S", "MaxViT"]
    return [next((n for k, n in ARCH_NAMES if m["arch"].startswith(k)), m["arch"]) for m in card["models"]]


def load_card(profile: str = "v2") -> dict | None:
    return load_json(profile_files(profile)["card"])


PHONE_FILE = WEBAPP.parent / "results/pad_ufes20.json"


def load_phone(profile: str | None) -> dict | None:
    """Measured phone-photo results for this ensemble (scripts/eval_pad_ufes.py on PAD-UFES-20), shaped for the pages."""
    pad = load_json(PHONE_FILE)
    r = (pad or {}).get(profile or "")
    if not r:
        return None
    acc = r["flags_gate_accepted"]["melanoma_flagged"]
    return {"n": r["n_images"], "accuracy": r["accuracy_mapped_classes"], "refused": r["scope_gate_refused"]["all"]["rate"],
            "mel_accepted_n": acc["n"], "mel_accepted_missed": round(acc["n"] * (1 - acc["rate"]))}


def phone_sentence(phone: dict | None) -> str:
    if not phone:
        return ""
    return (f" It is built for photos taken through a skin lens (dermoscopy): on {phone['n']:,} ordinary phone photos it "
            f"was right only {round(phone['accuracy'] * 100)}% of the time, refused {round(phone['refused'] * 100)}% as out of "
            f"scope, and gave no flag for {phone['mel_accepted_missed']} of the {phone['mel_accepted_n']} melanomas it accepted.")


def performance_note(card: dict | None, phone: dict | None = None) -> str:
    """Miss / false-alarm rates quoted in the UI, read from the generated model card (single source of truth)."""
    if not card:
        return PERFORMANCE_NOTE
    r, n = card["ensemble"]["risk_flag"], card["ensemble"]["isic2018"]["n_images"]
    return (f"In testing on {n:,} dermoscopy images, this tool did not flag about {round((1 - r['melanoma_flagged']) * 100)}% "
            f"of melanomas, and flagged about {round(r['nevus_flagged'] * 100)}% of ordinary moles. "
            "A result that is not flagged is not a reassurance." + phone_sentence(phone))


def load_calibration(paths: list[str], path: Path | None = None) -> dict | None:
    """Temperature fitted by scripts/fit_calibration.py, used only if it was fitted for these exact checkpoints."""
    cal = load_json(path or profile_files(DEFAULT_PROFILE)["calibration"])
    return cal if cal and set(cal.get("members", [])) == set(paths) else None


ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
Image.MAX_IMAGE_PIXELS = 50_000_000  # guard against decompression bombs


CHAT_LIMIT, CHAT_WINDOW = 10, 60  # requests per client per window (seconds)


def create_app(predict=None, model_path: str | None = None, llm=None,
               explainer=None, chat_graph=None, heatmap_fn=None, scope_fn=None,
               assistant_graph=None, session_manager=None, profile: str | None = None) -> Flask:
    """``predict`` (callable(image, top_k) -> list[dict]), ``explainer`` and ``chat_graph``
    are injectable for tests. Without them the LLM features use ANTHROPIC_API_KEY if set.

    ``profile`` (or the ENSEMBLE env var) picks the ensemble and its numbers: "v2" (default) or "r3". An explicit
    ``model_path`` / MODEL_PATH wins; the profile files are then used only if its members match one profile."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

    @app.template_global()
    def static_v(filename: str) -> str:
        """Static URL with a content hash (?v=...), so a changed script never runs from a stale browser cache."""
        f = Path(app.static_folder) / filename
        v = hashlib.sha256(f.read_bytes()).hexdigest()[:10] if f.is_file() else "0"
        return url_for("static", filename=filename, v=v)

    graph = None
    load_error = None
    explicit = model_path or os.getenv("MODEL_PATH")
    if explicit:
        paths = [x.strip() for x in explicit.split(",") if x.strip()]
        profile = next((n for n, pr in PROFILES.items() if set(pr["members"]) == set(paths)), None)
    else:
        profile = resolve_profile(profile)
        paths = PROFILES[profile]["members"]
    files = profile_files(profile) if profile else {}
    if predict is None:
        path = ",".join(paths)
        if paths and all(os.path.isfile(x) for x in paths):
            import torch
            from skinlesion.predict import Predictor
            cal = load_calibration(paths, files.get("calibration", WEBAPP / "_none.json"))
            use_tta = os.getenv("TTA", "1") == "1"  # 8-view averaging, ~8x compute; the documented numbers assume it
            predictor = Predictor(path, tta=use_tta, temperature=cal["temperature"] if cal else 1.0,
                                  scope_gate=os.getenv("OOD_GATE") or files.get("gate"))
            app.logger.info("ensemble %s: %d model(s); TTA=%s; temperature=%s", profile or "custom", len(paths), use_tta,
                            predictor.temperature)
            predict, heatmap_fn = predictor.predict, predictor.heatmap
            if predictor.scope_gate is not None:
                scope_fn = predictor.check_scope
            app.logger.info("out-of-scope gate: %s", "on" if scope_fn else "off (no gate file fitted for these models)")
        else:
            load_error = f"Model file not found at '{path}'. Train one with train.py or set MODEL_PATH."
    def profile_card() -> dict | None:
        return load_card(profile) if profile else None

    def ood_and_bench() -> dict:
        return {"ood": load_json(files["ood"]) if files else None, "bench": load_json(files["bench"]) if files else None}

    card = profile_card()
    phone = load_phone(profile)
    note = performance_note(card, phone)
    llm = llm or get_llm()
    explainer = explainer or make_explainer(llm)
    chat_graph = chat_graph or build_chat_graph(llm)
    if predict is not None:
        graph = build_graph(predict, explainer=explainer)
        if assistant_graph is None:
            assistant_graph = build_assistant_graph(
                predict_fn=predict,
                heatmap_fn=heatmap_fn,
                scope_fn=scope_fn,
                performance_note=note,
            )
    def _wipe_session_data(sid: str) -> None:
        """Delete everything stored for a finished/expired session: graph state (the patient's answers) and any cached photo."""
        from skinlesion.assistant.nodes import _IMAGE_STORE

        _IMAGE_STORE.pop(sid, None)
        saver = getattr(assistant_graph, "checkpointer", None)
        if saver is not None and hasattr(saver, "delete_thread"):
            saver.delete_thread(sid)

    session_mgr = session_manager or SessionManager(on_expire=_wipe_session_data)
    app.extensions["session_manager"] = session_mgr
    app.extensions["assistant_graph"] = assistant_graph
    hits = defaultdict(deque)

    def page(template, **ctx):
        return render_template(template, disclaimer=DISCLAIMER, performance_note=note, ready=graph is not None,
                               precautions=PRECAUTIONS, info=CLASS_INFO,
                               chat_enabled=chat_graph is not None, profile=profile, phone=phone,
                               card_v2=load_json(profile_files("v2")["card"]), model_names=model_names(card), **ctx)

    @app.get("/")
    def home():
        return page("home.html", card=profile_card(), **ood_and_bench(), out_of_scope=OUT_OF_SCOPE_MESSAGE)

    @app.get("/build")
    def build():
        # the build page documents how the first (v2) ensemble was made, step by step; round 3 is its last entry
        v2 = profile_files("v2")
        return page("build.html", card=load_card("v2"), ood=load_json(v2["ood"]), bench=load_json(v2["bench"]),
                    card_now=profile_card() if profile == "r3" else None)

    @app.get("/test")
    def take_test():
        samples = sorted(p.name for p in (Path(app.static_folder) / "samples").glob("*.jpg"))
        return page("test.html", samples=samples)

    @app.get("/learn")
    def learn():
        return page("learn.html", card=profile_card())

    @app.get("/technical")
    def technical():
        return page("technical.html", card=profile_card())

    @app.get("/contact")
    def contact():
        return page("contact.html")

    @app.get("/health")
    def health():
        return jsonify(status="ok" if graph else "model_unavailable", detail=load_error)

    @app.post("/api/predict")
    def api_predict():
        if graph is None:
            return jsonify(error=load_error or "Model unavailable."), 503
        file = request.files.get("image")
        if file is None or file.filename == "":
            return jsonify(error="Send an image in the 'image' form field."), 400
        try:
            img = Image.open(io.BytesIO(file.read()))
            if img.format not in ALLOWED_FORMATS:
                return jsonify(error="Only JPEG, PNG or WEBP images are accepted."), 415
            img.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            return jsonify(error="File is not a valid image."), 400

        if scope_fn is not None:
            verdict = scope_fn(img.convert("RGB"))
            if verdict and verdict.get("out_of_scope"):
                return jsonify(error=OUT_OF_SCOPE_MESSAGE, reason="out_of_scope", disclaimer=DISCLAIMER), 422
        result = run_triage(graph, img.convert("RGB"))
        if not result.get("quality_ok", False):
            return jsonify(error=result.get("quality_message", "Unusable image."),
                           disclaimer=DISCLAIMER), 422
        top = result["predictions"][0]["code"]
        result["info"] = CLASS_INFO.get(top)
        if heatmap_fn is not None:
            try:
                result["heatmap"] = heatmap_fn(img.convert("RGB"), top)
            except Exception:  # explanation is optional: never fail the prediction because of it
                app.logger.exception("Grad-CAM failed")
        return jsonify(result)

    @app.post("/api/chat")
    def api_chat():
        if chat_graph is None:
            return jsonify(error="The question assistant is not configured (set ANTHROPIC_API_KEY)."), 503
        now, q = time.monotonic(), hits[request.remote_addr]
        while q and now - q[0] > CHAT_WINDOW:
            q.popleft()
        if len(q) >= CHAT_LIMIT:
            return jsonify(error="Too many questions; please wait a minute."), 429
        q.append(now)
        body = request.get_json(silent=True) or {}
        out = chat_graph.invoke({"question": body.get("question"), "codes": known_codes(body.get("codes"))})
        if out.get("error"):
            return jsonify(error=out["error"]), 400 if "limited" in out["error"] or "enter" in out["error"] else 502
        return jsonify(answer=out["answer"], disclaimer=DISCLAIMER)

    # -----------------------------------------------------------------------
    # Clinical Screening Assistant session endpoints
    # -----------------------------------------------------------------------

    @app.post("/api/session")
    def api_session_create():
        if assistant_graph is None:
            return jsonify(error="Screening assistant unavailable (models not loaded)."), 503
        entry, why = session_mgr.create_checked(request.remote_addr)
        if entry is None:
            if why == "rate_limited":
                resp = jsonify(error="That was a lot of requests in a short time. Please wait about a minute and try again.",
                               reason=why)
                resp.headers["Retry-After"] = str(session_mgr.rate_window)
            else:
                resp = jsonify(error="Too many assessments are open from this connection. Close other assessment tabs, "
                                     "or wait: unused sessions are removed automatically after 30 minutes.", reason=why)
            return resp, 429

        out = assistant_graph.invoke({}, config=entry.thread_config)
        int_val = out["__interrupt__"][0].value if "__interrupt__" in out and out["__interrupt__"] else {}
        return jsonify({
            "session_id": entry.session_id,
            "type": int_val.get("type", "consent"),
            "message": int_val.get("message", CONSENT_MESSAGE),
            "chips": int_val.get("chips", CONSENT_CHIPS),
        })

    @app.post("/api/session/<sid>/end")
    def api_session_end(sid: str):
        """End a session now (called when the page is closed or a new assessment is started) and delete its data."""
        session_mgr.remove(sid)
        return "", 204

    @app.post("/api/session/<sid>/message")
    def api_session_message(sid: str):
        if assistant_graph is None:
            return jsonify(error="Assistant unavailable."), 503
        entry = session_mgr.get(sid)
        if entry is None:
            return jsonify(error="Session expired or not found. Please start a new session."), 404
        if not session_mgr.check_rate(request.remote_addr):
            return jsonify(error="Rate limit exceeded. Please wait a moment."), 429

        body = request.get_json(silent=True) or {}
        text = str(body.get("text", "")).strip()
        if not text:
            return jsonify(error="Missing 'text' in request body."), 400

        out = assistant_graph.invoke(Command(resume=text), config=entry.thread_config)
        snapshot = assistant_graph.get_state(entry.thread_config)

        if "__interrupt__" in out and out["__interrupt__"]:
            int_val = out["__interrupt__"][0].value
            return jsonify({
                "status": "in_progress",
                "type": int_val.get("type"),
                "message": int_val.get("message"),
                "chips": int_val.get("chips", []),
                "field": int_val.get("field"),
                "retry": int_val.get("retry", False),
            })
        else:
            rep = snapshot.values.get("report")
            consent_given = snapshot.values.get("consent_given", False)
            return jsonify({
                "status": "complete" if rep else ("declined" if not consent_given else "ended"),
                "consent_given": consent_given,
                "report_ready": rep is not None,
                "message": "Screening complete." if rep else "Session ended.",
            })

    @app.post("/api/session/<sid>/image")
    def api_session_image(sid: str):
        if assistant_graph is None:
            return jsonify(error="Assistant unavailable."), 503
        entry = session_mgr.get(sid)
        if entry is None:
            return jsonify(error="Session expired or not found. Please start a new session."), 404
        if not session_mgr.check_rate(request.remote_addr):
            return jsonify(error="Rate limit exceeded. Please wait a moment."), 429

        file = request.files.get("image")
        if file is None or file.filename == "":
            return jsonify(error="Send an image in the 'image' form field."), 400

        try:
            img_bytes = file.read()
            probe = Image.open(io.BytesIO(img_bytes))
            if probe.format not in ALLOWED_FORMATS:
                return jsonify(error="Only JPEG, PNG or WEBP images are accepted."), 415
            probe.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            return jsonify(error="File is not a valid image."), 400

        out = assistant_graph.invoke(Command(resume=img_bytes), config=entry.thread_config)
        snapshot = assistant_graph.get_state(entry.thread_config)

        if "__interrupt__" in out and out["__interrupt__"]:
            int_val = out["__interrupt__"][0].value
            return jsonify({
                "status": "in_progress",
                "type": int_val.get("type"),
                "message": int_val.get("message"),
                "retry": int_val.get("retry", False),
            })
        else:
            rep = snapshot.values.get("report")
            return jsonify({
                "status": "complete" if rep else "ended",
                "report_ready": rep is not None,
                "final_risk": snapshot.values.get("final_risk"),
            })

    @app.get("/api/session/<sid>/report")
    def api_session_report(sid: str):
        if assistant_graph is None:
            return jsonify(error="Assistant unavailable."), 503
        entry = session_mgr.get(sid)
        if entry is None:
            return jsonify(error="Session expired or not found."), 404

        snapshot = assistant_graph.get_state(entry.thread_config)
        rep = snapshot.values.get("report")
        if not rep:
            return jsonify(error="Report is not ready yet."), 404

        md = render_report_markdown(rep)
        return jsonify({
            "report": rep,
            "markdown": md,
            "html_url": f"/api/session/{sid}/report/html",
        })

    @app.get("/api/session/<sid>/report/html")
    def api_session_report_html(sid: str):
        if assistant_graph is None:
            return jsonify(error="Assistant unavailable."), 503
        entry = session_mgr.get(sid)
        if entry is None:
            return "Session expired or not found.", 404

        snapshot = assistant_graph.get_state(entry.thread_config)
        rep = snapshot.values.get("report")
        if not rep:
            return "Report is not ready yet.", 404

        html_content = render_report_html(rep)
        return html_content, 200, {"Content-Type": "text/html; charset=utf-8"}

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="Image exceeds the 8 MB limit."), 413

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)  # the session manager starts its own expiry timer
