import io

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from skinlesion.config import CLASS_CODES
from skinlesion.data import class_weights, split_by_lesion
from skinlesion.evaluate import compute_metrics
from skinlesion.model import build_model, load_checkpoint, save_checkpoint
from skinlesion.triage import build_graph, run_triage
from webapp.app import create_app


def fake_predict(top_code, top_p):
    def predict(image, top_k=3):
        rest = (1 - top_p) / (len(CLASS_CODES) - 1)
        rows = [{"code": c, "name": c, "probability": top_p if c == top_code else rest} for c in CLASS_CODES]
        return sorted(rows, key=lambda r: -r["probability"])[:top_k]
    return predict


def noisy_image(size=128):
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8))


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_split_has_no_lesion_leakage():
    rng = np.random.default_rng(1)
    n = 600
    df = pd.DataFrame({"lesion_id": [f"L{i // 3}" for i in range(n)],
                       "label": rng.integers(0, 7, n // 3).repeat(3)})
    s = split_by_lesion(df)
    ids = {k: set(v["lesion_id"]) for k, v in s.items()}
    assert not ids["train"] & ids["val"] and not ids["train"] & ids["test"] and not ids["val"] & ids["test"]
    assert sum(len(v) for v in s.values()) == n


def test_class_weights_favour_rare_classes():
    w = class_weights(np.array([0] * 90 + [1] * 10), num_classes=2)
    assert w[1] > w[0]


def test_metrics_melanoma_recall():
    mel = CLASS_CODES.index("mel")
    probs = np.eye(7)[[mel, 0, mel]]
    targets = np.array([mel, mel, mel])
    assert compute_metrics(probs, targets)["melanoma_recall"] == pytest.approx(2 / 3)


def test_checkpoint_roundtrip(tmp_path):
    model = build_model("mobilenet_v3_large", pretrained=False)
    save_checkpoint(tmp_path / "m.pt", model, "mobilenet_v3_large", 224, {})
    loaded, ckpt = load_checkpoint(tmp_path / "m.pt")
    x = torch.zeros(1, 3, 224, 224)
    assert torch.allclose(model.eval()(x), loaded(x), atol=1e-5)
    assert ckpt["classes"] == CLASS_CODES


def test_timm_backbone_builds():
    pytest.importorskip("timm")
    model = build_model("timm/resnet18", pretrained=False)
    assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 7)


def test_triage_flags_melanoma_high_risk():
    out = run_triage(build_graph(fake_predict("mel", 0.8)), noisy_image())
    assert out["risk"] == "high" and out["needs_review"]
    assert "dermatologist" in out["explanation"].lower()


def test_triage_low_risk_benign():
    out = run_triage(build_graph(fake_predict("nv", 0.9)), noisy_image())
    assert out["risk"] == "low" and not out["needs_review"]


def test_triage_rejects_blank_image():
    out = run_triage(build_graph(fake_predict("nv", 0.9)), Image.new("RGB", (128, 128), "white"))
    assert out["quality_ok"] is False and "predictions" not in out


@pytest.fixture
def client():
    return create_app(predict=fake_predict("nv", 0.9)).test_client()


def test_api_happy_path(client):
    r = client.post("/api/predict", data={"image": (io.BytesIO(png_bytes(noisy_image())), "x.png")})
    assert r.status_code == 200
    body = r.get_json()
    assert body["predictions"][0]["code"] == "nv" and "disclaimer" in body


def test_api_rejects_non_image(client):
    r = client.post("/api/predict", data={"image": (io.BytesIO(b"not an image"), "x.png")})
    assert r.status_code == 400


def test_api_rejects_missing_file(client):
    assert client.post("/api/predict").status_code == 400


def test_api_503_without_model(tmp_path):
    c = create_app(model_path=str(tmp_path / "missing.pt")).test_client()
    assert c.post("/api/predict").status_code == 503
    assert c.get("/health").get_json()["status"] == "model_unavailable"


@pytest.mark.parametrize("path", ["/", "/test", "/learn", "/contact"])
def test_pages_render(client, path):
    r = client.get(path)
    assert r.status_code == 200 and b"not a medical device" in r.data.lower()


def test_api_includes_class_info(client):
    r = client.post("/api/predict", data={"image": (io.BytesIO(png_bytes(noisy_image())), "x.png")})
    assert r.get_json()["info"]["title"] == "Melanocytic Nevi"


def test_soft_class_weights_are_milder():
    labels = np.array([0] * 90 + [1] * 10)
    full = class_weights(labels, 2, power=1.0)
    soft = class_weights(labels, 2, power=0.5)
    assert soft[1] / soft[0] < full[1] / full[0]
    assert torch.allclose(class_weights(labels, 2, power=0.0), torch.ones(2))


def test_predictor_ensembles_checkpoints(tmp_path):
    from skinlesion.predict import Predictor
    for i in range(2):
        m = build_model("mobilenet_v3_large", pretrained=False)
        save_checkpoint(tmp_path / f"m{i}.pt", m, "mobilenet_v3_large", 64, {})
    single = Predictor(str(tmp_path / "m0.pt"), device="cpu").predict(noisy_image(), top_k=7)
    both = Predictor(f"{tmp_path / 'm0.pt'},{tmp_path / 'm1.pt'}", device="cpu").predict(noisy_image(), top_k=7)
    assert len(both) == 7 and abs(sum(r["probability"] for r in both) - 1) < 0.01
    assert [r["code"] for r in single] != [] and len(Predictor(str(tmp_path / "m0.pt"), device="cpu").members) == 1


# ---------- LangChain / LangGraph LLM features (with fake chains: no network, no API key) ----------
from langchain_core.runnables import RunnableLambda

from skinlesion.llm import Explanation, build_chat_graph, known_codes, make_explainer


def test_structured_explainer_feeds_triage():
    chain = RunnableLambda(lambda x: Explanation(summary="Short summary.", next_steps=["See a dermatologist."]))
    graph = build_graph(fake_predict("mel", 0.8), explainer=make_explainer(chain=chain))
    out = run_triage(graph, noisy_image())
    assert out["explanation"] == "Short summary. 1. See a dermatologist."


def test_explainer_failure_falls_back_to_template():
    def boom(_):
        raise RuntimeError("quota")
    graph = build_graph(fake_predict("mel", 0.8), explainer=make_explainer(chain=RunnableLambda(boom)))
    assert "dermatologist" in run_triage(graph, noisy_image())["explanation"].lower()


def test_chat_graph_grounds_and_guards():
    seen = {}
    def fake(x):
        seen.update(x)
        return " grounded answer "
    g = build_chat_graph(chain=RunnableLambda(fake))
    ok = g.invoke({"question": "What is this?", "codes": ["mel", "<script>"]})
    assert ok["answer"] == "grounded answer" and "Melanoma" in seen["context"] and "<script>" not in seen["context"]
    assert "limited" in g.invoke({"question": "x" * 501, "codes": []})["error"]
    assert "enter" in g.invoke({"question": "  ", "codes": []})["error"]
    assert build_chat_graph() is None and known_codes(["nv", "zzz", 5]) == ["nv"]


def test_chat_endpoint_and_rate_limit():
    chat = build_chat_graph(chain=RunnableLambda(lambda x: "fine"))
    c = create_app(predict=fake_predict("nv", 0.9), chat_graph=chat).test_client()
    assert c.post("/api/chat", json={"question": "hi", "codes": ["nv"]}).get_json()["answer"] == "fine"
    assert c.post("/api/chat", json={"question": ""}).status_code == 400
    codes = [c.post("/api/chat", json={"question": "hi"}).status_code for _ in range(12)]
    assert 429 in codes


def test_chat_disabled_without_llm(client):
    assert client.post("/api/chat", json={"question": "hi"}).status_code == 503


def test_normalization_resolved_per_backbone_and_saved(tmp_path):
    pytest.importorskip("timm")
    from skinlesion.data import eval_transform_for
    from skinlesion.model import normalization_for
    m = build_model("timm/tf_efficientnetv2_s.in21k_ft_in1k", pretrained=False)
    mean, std = normalization_for(m, "timm/tf_efficientnetv2_s.in21k_ft_in1k")
    assert mean == (0.5, 0.5, 0.5) and std == (0.5, 0.5, 0.5)
    save_checkpoint(tmp_path / "e.pt", m, "timm/tf_efficientnetv2_s.in21k_ft_in1k", 64, {}, mean, std)
    _, ckpt = load_checkpoint(tmp_path / "e.pt")
    assert tuple(ckpt["mean"]) == (0.5, 0.5, 0.5)
    t = eval_transform_for(ckpt)
    assert abs(float(t(Image.new("RGB", (80, 80), (255, 255, 255))).max()) - 1.0) < 1e-5  # white -> +1 with 0.5/0.5


def test_old_checkpoint_without_stats_defaults_to_imagenet(tmp_path):
    from skinlesion.data import eval_transform_for
    m = build_model("mobilenet_v3_large", pretrained=False)
    save_checkpoint(tmp_path / "o.pt", m, "mobilenet_v3_large", 64, {})
    ck = torch.load(tmp_path / "o.pt", weights_only=True)
    ck.pop("mean"); ck.pop("std")  # emulate a checkpoint saved before this change
    assert eval_transform_for(ck)(Image.new("RGB", (80, 80))).shape == (3, 64, 64)


# ---------- Grad-CAM ----------
from skinlesion.gradcam import grad_cam, overlay, target_layer, to_data_url


@pytest.mark.parametrize("arch", [
    "mobilenet_v3_large",
    "timm/convnextv2_tiny.fcmae_ft_in22k_in1k",
    "timm/tf_efficientnetv2_s.in21k_ft_in1k",
    "timm/maxvit_tiny_tf_224.in1k",
])
def test_gradcam_works_for_every_shipped_architecture(arch):
    pytest.importorskip("timm")
    model = build_model(arch, pretrained=False)
    cam = grad_cam(model, arch, torch.rand(1, 3, 224, 224), class_idx=4)
    assert cam.shape == (224, 224) and 0.0 <= cam.min() and cam.max() <= 1.0 + 1e-6
    assert np.isfinite(cam).all()


def test_gradcam_responds_to_the_class_and_overlay_roundtrips():
    model = build_model("mobilenet_v3_large", pretrained=False)
    x = torch.rand(1, 3, 224, 224)
    a, b = grad_cam(model, "mobilenet_v3_large", x, 0), grad_cam(model, "mobilenet_v3_large", x, 5)
    assert not np.allclose(a, b)
    img = overlay(noisy_image(200), a)
    assert img.size[0] == 384 and to_data_url(img).startswith("data:image/jpeg;base64,")


def test_gradcam_unknown_architecture_is_a_clear_error():
    with pytest.raises(ValueError):
        target_layer(torch.nn.Linear(2, 2), "mystery")


def test_api_includes_heatmap_and_survives_its_failure():
    ok = create_app(predict=fake_predict("nv", 0.9), heatmap_fn=lambda img, code: "data:image/jpeg;base64,AAA")
    r = ok.test_client().post("/api/predict", data={"image": (io.BytesIO(png_bytes(noisy_image())), "x.png")})
    assert r.get_json()["heatmap"].startswith("data:image/jpeg")
    def boom(*a): raise RuntimeError("cam failed")
    bad = create_app(predict=fake_predict("nv", 0.9), heatmap_fn=boom)
    r = bad.test_client().post("/api/predict", data={"image": (io.BytesIO(png_bytes(noisy_image())), "x.png")})
    assert r.status_code == 200 and "heatmap" not in r.get_json()


def test_predictor_heatmap_uses_only_the_chosen_member(tmp_path):
    from skinlesion.predict import Predictor
    for i in range(2):
        save_checkpoint(tmp_path / f"m{i}.pt", build_model("mobilenet_v3_large", pretrained=False),
                        "mobilenet_v3_large", 96, {})
    pred = Predictor(f"{tmp_path / 'm0.pt'},{tmp_path / 'm1.pt'}", device="cpu", cam_member=1)
    assert pred.heatmap(noisy_image(120), "mel").startswith("data:image/jpeg;base64,")
    assert pred.cam_member == 1 and len(pred.members) == 2


def test_low_risk_text_never_reassures():
    for code, p in (("nv", 0.95), ("df", 0.9)):
        out = run_triage(build_graph(fake_predict(code, p)), noisy_image())
        text = out["explanation"].lower()
        assert out["risk"] == "low"
        assert "benign" not in text and "harmless" not in text and "safe" not in text
        assert "not reassurance" in text


def test_pages_state_measured_miss_rate(client):
    from webapp.app import load_card, performance_note
    note = performance_note(load_card())
    assert "did not flag about" in note and "not a reassurance" in note
    assert note.encode() in client.get("/test").data.replace(b"&#39;", b"'")


# ---------- technical details page ----------
def test_technical_page_without_card_explains_how_to_generate(client, tmp_path, monkeypatch):
    from pathlib import Path as P
    monkeypatch.setattr(P, "is_file", lambda self: False if self.name == "model_card.json" else P.exists(self))
    r = client.get("/technical")
    assert r.status_code == 200 and b"make_model_card" in r.data


def test_technical_page_renders_a_card(client):
    import json as j
    from pathlib import Path as P
    card_path = P(__file__).resolve().parents[1] / "webapp" / "model_card.json"
    if not card_path.exists():
        pytest.skip("model_card.json not generated")
    card = j.loads(card_path.read_text(encoding="utf-8"))
    html = client.get("/technical").get_data(as_text=True)
    e = card["ensemble"]["isic2018"]
    assert f"{e['accuracy'] * 100:.1f}%" in html and f"{e['macro_f1']:.3f}" in html
    assert card["hardware"]["gpu"].split(" ")[0] in html
    assert "Confusion matrix" in html and "not a diagnosis" in html.lower()


# ---------- calibration + TTA ----------
from skinlesion.predict import Predictor, apply_temperature, dihedral_views


def test_temperature_sharpens_without_changing_the_ranking():
    p = torch.tensor([[0.5, 0.3, 0.2]])
    sharp, soft = apply_temperature(p, 0.5), apply_temperature(p, 2.0)
    assert sharp.argmax() == soft.argmax() == p.argmax()
    assert sharp.max() > p.max() > soft.max()
    assert abs(float(sharp.sum()) - 1) < 1e-6 and torch.equal(apply_temperature(p, 1.0), p)


def test_dihedral_views_are_eight_distinct_symmetries():
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).view(2, 3, 4, 4)
    views = dihedral_views(x)
    assert len(views) == 8 and all(v.shape == x.shape for v in views)
    assert len({tuple(v.flatten().tolist()) for v in views}) == 8


def test_predictor_calibrates_display_but_keeps_raw(tmp_path):
    save_checkpoint(tmp_path / "m.pt", build_model("mobilenet_v3_large", pretrained=False), "mobilenet_v3_large", 64, {})
    plain = Predictor(str(tmp_path / "m.pt"), device="cpu")
    sharp = Predictor(str(tmp_path / "m.pt"), device="cpu", temperature=0.5, tta=True)
    img = noisy_image(96)
    a, b = plain.predict(img, 7), sharp.predict(img, 7)
    assert a[0]["code"] == b[0]["code"]                      # ranking unchanged
    assert b[0]["probability"] > b[0]["raw_probability"]     # displayed value is sharper than the raw one
    assert abs(a[0]["probability"] - a[0]["raw_probability"]) < 1e-9


def test_risk_flag_uses_raw_probabilities_not_the_displayed_ones():
    def predict(image, top_k=3):  # calibration inflated the top class; raw says 'nv' is only 45% likely
        return [{"code": "nv", "name": "nv", "probability": 0.92, "raw_probability": 0.45},
                {"code": "mel", "name": "mel", "probability": 0.05, "raw_probability": 0.22}]
    out = run_triage(build_graph(predict), noisy_image())
    assert out["risk"] == "high"            # 22% raw melanoma mass crosses the 20% rule
    assert out["concern_probability"] == 0.22


def test_calibration_only_applies_to_the_matching_ensemble(tmp_path, monkeypatch):
    import json as j
    import webapp.app as appmod
    f = tmp_path / "cal.json"
    f.write_text(j.dumps({"temperature": 0.5, "members": ["a.pt", "b.pt"]}))
    monkeypatch.setattr(appmod, "CALIBRATION_FILE", f)
    assert appmod.load_calibration(["b.pt", "a.pt"])["temperature"] == 0.5
    assert appmod.load_calibration(["a.pt", "c.pt"]) is None


def test_technical_page_states_that_high_confidence_is_not_safety(client):
    import json as j
    from pathlib import Path as P
    card_path = P(__file__).resolve().parents[1] / "webapp" / "model_card.json"
    card = j.loads(card_path.read_text(encoding="utf-8"))
    html = client.get("/technical").get_data(as_text=True)
    assert "A high percentage is not safety" in html
    assert str(card["ensemble"]["confident_nevus"]["n_melanoma"]) in html



# ---------- training losses ----------
from skinlesion.losses import FocalLoss, WeightedSoftTargetCE


def test_focal_loss_with_gamma_zero_is_weighted_cross_entropy():
    torch.manual_seed(0)
    logits, target = torch.randn(16, 7), torch.randint(0, 7, (16,))
    w = torch.rand(7) + 0.5
    ce = torch.nn.functional.cross_entropy(logits, target, weight=w)
    assert torch.allclose(FocalLoss(0.0, w)(logits, target), ce, atol=1e-5)
    assert FocalLoss(2.0, w)(logits, target) < FocalLoss(0.0, w)(logits, target)  # easy examples down-weighted


def test_soft_target_ce_matches_ce_for_one_hot_targets():
    torch.manual_seed(1)
    logits, target = torch.randn(16, 7), torch.randint(0, 7, (16,))
    w = torch.rand(7) + 0.5
    one_hot = torch.nn.functional.one_hot(target, 7).float()
    ce = torch.nn.functional.cross_entropy(logits, target, weight=w)
    assert torch.allclose(WeightedSoftTargetCE(w)(logits, one_hot), ce, atol=1e-5)



# ---------- patient metadata fusion ----------
from skinlesion import metadata as md
from skinlesion.model import MetaFusion, build_fusion_model, penultimate_features


def test_metadata_encoding_maps_both_vocabularies():
    assert md.site_group("posterior torso") == md.site_group("back") == "trunk"
    assert md.site_group("head/neck") == md.site_group("scalp") == "head_neck"
    assert md.site_group(None) == md.site_group(float("nan")) == md.site_group("mars") == "unknown"
    v = md.encode(age=45, sex="female", site="palms/soles")
    assert v.shape == (md.META_DIM,) and abs(v[0] - 0.45) < 1e-6 and v[1] == 0
    assert md.encode()[1] == 1 and np.allclose(md.encode(), md.UNKNOWN)


def test_fusion_model_works_with_and_without_metadata(tmp_path):
    m = build_fusion_model("mobilenet_v3_large", pretrained=False).eval()
    x = torch.rand(2, 3, 64, 64)
    meta = torch.from_numpy(np.stack([md.encode(70, "male", "back"), md.encode(20, "female", "face")]))
    with torch.no_grad():
        a, b = m(x, meta), m(x)
    assert a.shape == b.shape == (2, 7) and not torch.allclose(a, b)
    assert torch.allclose(b, m(x, md.unknown_batch(2)), atol=1e-6)        # None == all unknown
    assert penultimate_features(m, x).shape[0] == 2
    save_checkpoint(tmp_path / "f.pt", m, "mobilenet_v3_large", 64, {})
    loaded, ck = load_checkpoint(tmp_path / "f.pt")
    assert isinstance(loaded, MetaFusion) and ck["meta_dim"] == md.META_DIM
    with torch.no_grad():
        assert torch.allclose(loaded(x, meta), a, atol=1e-5)


def test_dataset_meta_dropout_hides_metadata(tmp_path):
    from skinlesion.data import LesionDataset, build_transforms
    p = tmp_path / "i.jpg"; noisy_image(64).save(p)
    df = pd.DataFrame({"path": [str(p)] * 4, "label": [0, 1, 2, 3], "age": [30, 40, 50, 60], "sex": ["male"] * 4,
                       "localization": ["back"] * 4})
    tf = build_transforms(False, 64)
    x, m, y = LesionDataset(df, tf, metadata=True)[1]
    assert m[1] == 0 and y == 1
    _, m_hidden, _ = LesionDataset(df, tf, metadata=True, meta_dropout=1.0)[1]
    assert np.allclose(m_hidden.numpy(), md.UNKNOWN)
    assert len(LesionDataset(df, tf)[0]) == 2


def test_gradcam_works_on_a_fusion_model():
    m = build_fusion_model("mobilenet_v3_large", pretrained=False)
    cam = grad_cam(m, "mobilenet_v3_large", torch.rand(1, 3, 96, 96), class_idx=4)
    assert cam.shape == (96, 96) and np.isfinite(cam).all()
