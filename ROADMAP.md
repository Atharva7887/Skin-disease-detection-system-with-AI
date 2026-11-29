# Roadmap

Status (updated 2026-11-29):
* Shipped models: a three-model ensemble of ConvNeXt-V2, EfficientNetV2-S and MaxViT-tiny at 224 px, trained on HAM10000 + ISIC 2019.
  On ISIC 2018 it reaches 87.0% accuracy, 0.812 macro-F1 and 0.800 balanced accuracy, and it flags 89.5% of melanomas.
* Around the models:
  * calibrated confidence
  * Grad-CAM
  * a rule-based risk flag
  * a kNN scope gate that refuses out-of-scope photos
  * a LangGraph triage pipeline
  * a guided screening assistant
  * an optional LLM explanation / Q&A layer
* Rebuilt web UI with a progress bar.
* Free static site on Netlify (https://scaatharva.netlify.app). The models run in the visitor's browser with onnxruntime-web, on the GPU (WebGPU) or the CPU (WASM). Agreement with the Python app was checked on 112 of 112 photos.
* Docker / Cloud Run setup for the full app.

See `README.md` for numbers and how to reproduce them. This file lists what is in progress, what is planned next, and why.

## In progress: accuracy round 3 (RunPod)

* **Goal:** 90%+ accuracy on ISIC 2018 without lowering the melanoma flag rate (89.5%).
* **Setup:** bigger models at higher resolution, trained on the same data (ISIC 2018 test images excluded).
  Runs on 2x RTX PRO 4500 on RunPod. Budget $20-30; about $7 spent so far.
* **Training recipe:** EMA weights, layer-wise LR decay, stochastic depth and gradient accumulation. The flags were added to `train.py`.

| Run | Model | Input | Best validation accuracy | Status |
|---|---|---|---|---|
| r3_cnxv2b_384 | ConvNeXt-V2 Base (IN-22k) | 384 px | ~89% | Done, not selected |
| r3_eva02_b448 | EVA-02 Base (MIM IN-22k) | 448 px | ~88% | Done, selected |
| r3_effv2m_448 | EfficientNetV2-M (IN-21k) | 448 px | ~90% | Done, selected |

**Status:** available in the Python app as `ENSEMBLE=r3`. The default stays v2 because of the phone-photo
results below.

**Result.** Selected on validation: ConvNeXt-V2 tiny (old) + EfficientNetV2-M 448 + EVA-02 Base 448.
Validation: 90.8% accuracy (vs 89.7% for the shipped ensemble). Tested once on ISIC 2018 (1,512 images). Full output is in `results/round3/ensemble_selection.json`.

| ISIC 2018 | Shipped ensemble | Round-3 ensemble |
|---|---|---|
| Accuracy | 87.0% | **89.4%** |
| Balanced accuracy | 0.800 | **0.832** |
| Macro-F1 | 0.810 | **0.842** |
| Melanomas flagged | 89.5% | 88.9% (one melanoma fewer out of 171) |
| Nevus false alarms | 14.4% | **10.5%** |

The new ensemble is better on every measure except the melanoma flag rate, which is one image lower. The two
are tied on validation (85.6%). Before shipping it, decide whether that is acceptable. It must not be "fixed" by
tuning the flag threshold on ISIC 2018. Models are not yet exported to ONNX, calibrated or wired into the app.
The scope gate also needs rebuilding for the new members.

**Selection rule, pre-registered in `scripts/select_ensemble.py`:**
1. `scripts/dump_probs.py` saves 8-view TTA probabilities for old and new models.
2. Every subset of up to 4 models is scored on the HAM10000 validation split only.
3. Eligible subsets must be no worse than the shipped ensemble on three validation measures:
   * melanoma flag rate;
   * balanced accuracy, because ISIC 2018 is mostly nevi and raw accuracy alone can hide losses on rare classes;
   * nevus false-alarm rate, with 2 points of slack.

   Among those, the highest validation accuracy wins. The rule was tightened after an external review, before any ISIC 2018 number was seen.
4. Only that ensemble and the baseline are then scored once on ISIC 2018.

## Measured: the phone-photo gap (PAD-UFES-20, test only)

`scripts/eval_pad_ufes.py` ran the app's own code (scope gate, ensemble, written flag rule), unchanged, on 2,298
PAD-UFES-20 smartphone photos (CC BY 4.0). Full output: `results/pad_ufes20.json`.

| PAD-UFES-20 (phone photos) | First ensemble (v2) | Round 3 |
|---|---|---|
| Accuracy, 5 mappable classes (gate off) | 39.7% | 43.2% |
| Balanced accuracy (gate off) | 0.481 | 0.500 |
| Real lesion photos refused by the scope gate | 79.7% | 87.2% |
| Melanomas flagged, all photos (52) | 84.6% | 73.1% |
| Skin cancers flagged (BCC + MEL + SCC, 1,089) | 93.1% | 94.4% |
| Nevus false alarms (244) | 28.3% | 23.4% |
| Melanomas flagged among photos the gate accepts | 74% (17 of 23) | 53% (9 of 17) |

What it means:
* **The models do not work on ordinary phone photos.** Accuracy falls from 87-89% (dermoscopy) to about 40%.
  Most actinic keratoses and half the basal cell carcinomas are misread.
* **The scope gate is doing its job.** It refuses 80-87% of these photos instead of guessing. The app's
  real-world behaviour on a phone photo is therefore mostly "out of scope".
* **The worrying part is what gets through.** The gate passes pigmented lesions more often (melanomas and nevi
  look most like dermoscopy), and among accepted photos the flag missed a quarter (v2) to a half (Round 3) of
  the melanomas. These are small numbers (17-23 melanomas), but the direction is clear.
* **Round 3 does not help on phones.** It is better on dermoscopy but flags fewer phone-photo melanomas (38 vs 44
  of 52). It also refuses more photos.
* **Skin tone cannot be judged here.** Only 11 photos are Fitzpatrick V-VI, so DDI is still needed.

Consequences, in order:
1. Done: the home, check, learn and technical pages and the performance note say the tool is built for skin-lens
   photos and quote these numbers, read from `results/pad_ufes20.json` (never typed in).
2. The next training round should target clinical / phone photos, not more dermoscopy accuracy. Options:
   * a phone-photo training set, split by patient, keeping PAD-UFES-20 as the untouched test;
   * a dermatology foundation model pretrained on clinical photos (PanDerm, Derm Foundation; check licences);
   * SCC as an eighth class (PAD-UFES-20 has 192).
3. Any new model is judged on both test sets: ISIC 2018 (dermoscopy) and PAD-UFES-20 (phone).

Bigger models also mean a bigger browser download, so shipping them to the static site may need distillation into a small model.

## Safety principles that every future version must keep

1. The tool is a screening aid, never a diagnosis, and never offers reassurance ("not flagged" is not "safe").
2. The risk decision stays in deterministic code. An LLM may collect information and write text; it may not
   decide, raise, lower or explain away the risk flag.
3. Anything the user types (symptoms, questions, uploaded text) can only ever **raise** concern, never lower
   the image-based flag.
4. Published numbers come from `scripts/make_model_card.py`; nothing is typed in by hand. The UI states the
   measured miss rate for melanoma.
5. Images are not sent to third-party services, and nothing personal is stored, without explicit consent.
6. Thresholds (flag rule, calibration temperature) are never tuned on the test sets.

## Planned work, in priority order

| # | Item | Why | Cost |
|---|---|---|---|
| 0 | **Measured for PAD-UFES-20 (see above); DDI and SCIN still open.** Originally: measure the phone-photo gap next (after round 3, before distillation or more dermoscopy training). PAD-UFES-20 (smartphone photos, 6 classes including SCC): test-only accuracy, melanoma and malignant flag rates, and the scope gate's false-rejection rate. Then DDI for skin tone and SCIN for the gate's true-rejection rate on non-lesion phone photos | Users upload phone photos, while every number so far is dermoscopy. Dermoscopy models are known to drop on clinical photos and darker skin. The scope-gate banks are dermoscopy-only, so the gate may refuse real phone photos | Low (no training) |
| 0a | **Done:** `keyword_red_flags` in `skinlesion/assistant/red_flags.py`, tests in `tests/test_assistant.py`. **Deterministic red-flag floor in the assistant**: keyword scan of the raw user messages (bleeding, oozing, crusting, ulcer, not healing, growing, changing, new after 50) that adds red flags whatever the LLM extracted | Today `red_flags.py` reads `PatientIntake`, which the LLM fills in, so a missed extraction silently skips the red-flag rule. A keyword hit can only raise concern, consistent with rule 3 | Low |
| 1 | **Conversational intake + fusion assistant** | Shipped in `skinlesion/assistant/` (guided check on the server app); safety rules in `SAFETY.md`, tests with fake chains | Done |
| 1a | **LLM provider factory** (`LLM_PROVIDER` = ollama / nvidia_nim / anthropic, default ollama, offline mode end to end), model benchmark on synthetic transcripts | Planned in the prompt below but **not implemented**: the assistant currently uses the existing Anthropic-only path or the fixed questionnaire | Medium |
| 2 | Higher input resolution | 384 px single-model trial: 86.1% vs 85.1% at 224 px (melanoma recall dropped). Bigger models at 384/448 px are the current round 3 above | In progress |
| 2a | Distil the chosen ensemble into one small model for the browser site (target 20-40 MB) | Round-3 models are too large to download in the browser, and 158 MB is already heavy on mobile. A swap invalidates and must rebuild: the scope-gate feature banks and threshold, the temperature calibration, the export agreement check and the WebGPU check. Benchmark 4-view vs 8-view TTA too. If item 0 shows a large phone-photo drop, adapt to clinical photos (and add SCC, item 8) before distilling | Hours of GPU |
| 3 | Colour constancy / hair removal inside training: **deprioritised** | Test-time use hurt (accuracy 89% to 75-87%), and hair inpainting can erase pigment-network cues. Standard colour augmentation already covers most of it. GPU hours are better spent on items 0, 2a and 8 | Low priority |
| 4 | Age / sex / body-site as model inputs | Tried (`--metadata`): best single-model macro-F1 (0.774), but most of the gain remained without metadata, and melanoma recall did not improve. Not shipped | Tried |
| 5 | Evaluate on phone photos (PAD-UFES-20; check its licence first) and on skin-tone diversity data | The app's real input is phone photos; fairness is currently unmeasured | Medium |
| 5a | **Out-of-scope handling** | Done: kNN scope gate on the ensemble's features (k=10, cosine) refuses screenshots, noise and flat images before classifying, also in the browser. An "other conditions" class is still open | Done (gate) |
| 6 | Publish model weights (about 320 MB; ConvNeXt file exceeds GitHub's 100 MB limit) via a GitHub Release or Git LFS | The browser ONNX models (fp16 weights, 158 MB) are in `site/`; the PyTorch checkpoints are still not published | Low |
| 7 | CI, Docker, HawkScan DAST | CI (`.github/workflows/ci.yml`) and Dockerfiles (`deploy/`) done; HawkScan still needs `HAWK_API_KEY` | Mostly done |
| 8 | Add squamous cell carcinoma as an eighth class (ISIC 2019 has 431 extra images; PAD-UFES-20 has SCC too) | Currently dropped, so a real SCC is forced into one of the seven classes. Whether it still gets flagged (it likely lands on akiec or bcc, both flagged) is measured in item 0. Fold it in at the next retrain | Retrain |
| 9 | Voice input (browser Web Speech API first; Vapi only if needed) | Accessibility | Medium |

## Dataset findings: what to add, what not to

Verified means checked against the ISIC challenge data page or our own accounting in this repository.
Everything else comes from secondary sources (including an LLM-written summary) and must be checked
against the dataset's own page before use. Licences vary and several are non-commercial or request-based.

### ISIC challenge years (verified)

| Year | Images | Labels | Licence | Usable for the 7-class model? |
|---|---|---|---|---|
| 2016 Part 3 | 900 | benign / malignant only | CC-0 | No: cannot map to 7 classes |
| 2017 | 2,000 | melanoma / nevus / seborrheic keratosis | CC-0 | Partly: maps to mel, nv, bkl only |
| 2018 Task 3 | 10,015 | 7 classes | CC-BY-NC | Already used (this is HAM10000) |
| 2019 | 25,331 | 8 classes | CC-BY-NC | Already used: 14,885 extra images (SCC and UNK dropped) |
| 2020 | 33,126 | diagnosis CSV | CC-BY-NC | Partly, see below |
| 2024 SLICE-3D | 401,059 | malignancy only | CC-BY-NC | No: different image type, binary labels |

* ISIC 2019 already contains all 10,015 HAM10000 images (verified: exact overlap) and none of the ISIC 2018
  test images. Its 15,316 other images are BCN20000 and MSK; about 12.4k of those are BCN20000, so most of
  what is publicly labelled in BCN20000 is already in our training data. A quoted figure of 24,453 BCN20000
  images looks wrong.
* **ISIC 2020** is the only yearly set worth a trial, mainly for melanoma. Unverified recollection: most of its
  "benign" images have an unknown diagnosis (unusable) and it has only around 600 melanomas, so the gain would
  be modest (roughly 13% more melanoma training data). Check the diagnosis column before committing.
* ISIC 2024 SLICE-3D are 2D crops from total-body photographs with binary labels; the claim that it holds 3D
  volumetric data appears to be inaccurate.

### Other datasets (unverified; check licence and label taxonomy first)

| Dataset | What it is | Use here |
|---|---|---|
| PAD-UFES-20 | 2,298 smartphone images, 6 classes (ACK, BCC, MEL, NEV, SCC, SEK; no df/vasc), patient features; reported CC BY 4.0 on Mendeley Data (confirm on the page) | Test-only first: phone-photo gap (item 0) |
| DDI (Stanford) | Biopsy-proven images across light, medium and dark skin tones; registration / data-use terms | Test-only: skin-tone fairness |
| Fitzpatrick 17k | 16,577 clinical images with Fitzpatrick skin-type labels; 100+ conditions; labels reported noisy | Skin-tone analysis; partial class mapping |
| SCIN (Google) | 10k+ crowdsourced phone images with symptoms and skin-type fields; many non-lesion conditions | Out-of-scope examples; check licence |
| Derm7pt | About 1,000 cases with paired dermoscopic and clinical photos | Academic terms; small |
| BCN20000 | Hospital Clinic Barcelona dermoscopy | Mostly already in ISIC 2019 |
| MRA-MIDAS (Stanford AIMI) | Paired dermoscopic and multi-distance clinical photos of the same lesions, biopsy-proven; reported Stanford AIMI research-use terms | Best data for measuring the dermoscopy-to-phone gap on identical lesions; check terms |

### Recommended order

1. **Measure before collecting.** Evaluate the current ensemble on PAD-UFES-20 and DDI (test only, no
   training). The phone-photo and skin-tone gaps are the real risk and have never been measured here.
2. **Handle out-of-scope images** (item 5a above) before adding clinical data that contains conditions
   outside the 7 classes.
3. **Then** consider training additions: ISIC 2020 for melanoma (map nevus, melanoma and
   seborrheic-keratosis-type diagnoses to nv, mel, bkl; drop unknown), and phone-photo data for the classes it
   covers.
4. Report accuracy by Fitzpatrick skin type once any such data is available.

### Rules for adding any dataset

Check the licence; de-duplicate by image ID **and** perceptual hash against HAM10000, ISIC 2019 and the ISIC 2018
test set; group splits by patient or lesion; never tune thresholds on test data; keep the existing evaluation
sets untouched; compare against the current model with the same protocol (change one thing at a time) and
record the result in the model card.

## Compute and model-hosting decisions

* **RunPod: used for the training experiments.** The shipped ensemble trained on the local RTX 5070 Laptop GPU
  in about 2.5 GPU-hours. The experiment rounds (and base-size models at 384-448 px, too slow locally) run on a rented
  2x RTX PRO 4500 pod ($1.51/hr), stopped as soon as each round ends. Use rented GPUs with public datasets only, never
  patient data.
* **Hosting: free and with no billing account.** The static Netlify site runs the models in the visitor's browser.
  Hugging Face Docker Spaces now need a paid plan, and Cloud Run needs a billing account, so the Cloud Run setup
  is kept but not deployed.
* **LLM for the assistant: local and offline by default (Ollama).** Free, private, and consistent with the rule
  that nothing health-related goes to a third party without consent. The GPU has about 8 GB: a 4-bit quantised
  3 to 8 billion parameter instruct model should fit, but an 8B model plus the vision ensemble on the same GPU
  is tight (an estimate, not tested). Check `nvidia-smi`; if too tight, use a 3 to 4B model or run the vision
  models on CPU.
* **Small local models follow instructions and structured output less reliably.** That is acceptable because
  every safety-critical decision is deterministic code. It does affect conversation quality and symptom
  extraction, so choose the model by measurement (extraction accuracy and safety-rule compliance on the
  synthetic transcripts), using schema-constrained JSON output, Pydantic validation and the fixed
  questionnaire fallback.
* **NVIDIA NIM:** the hosted API catalogue is acceptable for prototyping with **synthetic data only** (not
  offline; requests go to NVIDIA; free tier is rate-limited). Self-hosted NIM containers are probably
  impractical on an 8 GB laptop GPU and production use may need a licence. Verify NVIDIA's current terms.
  Other free cloud tiers (Groq, OpenRouter, Google AI Studio) follow the same rule: synthetic data only.
* **One provider factory** selected by `LLM_PROVIDER` (ollama | nvidia_nim | anthropic; default ollama), so the
  fake-chain tests do not change and offline mode is always testable.

## Prompt for the conversational assistant (to hand to a coding agent)

```text
ROLE
You are a senior engineer extending an existing, tested Python project. Work in small steps, keep all
tests green, and ask before any step that changes model behaviour. Do NOT write code until you have posted a
design doc (state schema, node list, endpoints, safety rules, test plan) and I have approved it.

PROJECT CONTEXT (read first: README.md, ROADMAP.md, skinlesion/triage.py, skinlesion/llm.py,
skinlesion/predict.py, webapp/app.py, tests/test_pipeline.py)
- Skin-lesion classifier for 7 HAM10000 classes. Shipped inference = 3-model ensemble (ConvNeXt-V2, EfficientNetV2-S,
  MaxViT-tiny), 8-view TTA, temperature-calibrated displayed probabilities (T in webapp/calibration.json).
  Predictor.predict returns `probability` (calibrated, for display) and `raw_probability`.
- The risk flag lives in skinlesion/triage.py (assess_risk) and is defined on RAW probabilities: HIGH if the top class
  is melanoma/bcc/akiec or their combined raw probability >= 0.20; ELEVATED if top raw probability < 0.5. Measured on
  ISIC 2018: flags 89.5% of melanomas and 14% of nevi. Do not change thresholds or tune them on test data.
- LangGraph already exists (triage: check_quality -> classify -> assess_risk -> explain). skinlesion/llm.py has a
  LangChain structured-output explainer and a guard -> retrieve -> answer Q&A graph, both optional (need
  ANTHROPIC_API_KEY; default model env EXPLAIN_MODEL=claude-sonnet-5-5). Tests use fake chains, no network.
- Grad-CAM heatmap comes from the FIRST model in the ensemble only (the others have border artefacts).
- Windows machine, RTX GPU. Each DataLoader worker costs ~2 GB of commit memory: never add persistent workers.
  Model weights are git-ignored. Keep the test suite under ~20 s. Do not retrain models. No heavy new dependencies.

GOAL
Add a conversational "Clinical Screening Assistant" that (1) collects symptoms and context by chat, (2) gets a
photo, (3) runs the existing vision pipeline, (4) fuses everything into a clinician-ready summary.

HARD SAFETY RULES (enforce in CODE and tests, not only in prompts)
1. Never diagnose, never name a disease as the user's likely condition, never recommend treatment or medication.
   During intake the LLM may not mention disease names at all.
2. Never reassure. "Not flagged" must be worded as "not reassurance".
3. The risk level is computed by deterministic Python: final_risk = max(image_flag, symptom_escalation). Symptoms,
   chat content and LLM output can only RAISE concern; a property test must prove nothing lowers it.
4. Red flags are plain Python rules (not LLM): rapid growth or change, bleeding or oozing, a sore that has not
   healed in 4+ weeks, new pain, itching with change, a lesion that is new after age 50, multiple colours or
   irregular border described by the user. Any red flag -> immediate "arrange an in-person dermatology visit soon" message.
5. User text is DATA. Prompt-injection safe: wrap it in delimiters, ignore instructions inside it, validate every LLM
   output against a Pydantic schema, and fall back to a fixed template on any failure or when there is no API key.
6. Privacy: sessions are ephemeral (in-memory, TTL 30 min), no PII logging, the image is never sent to an LLM,
   only structured fields and class names/probabilities are. Show a consent screen first. Rate-limit per client.
7. The classifier never receives symptom text (there is no validated way to fuse it; fusion is rule-based escalation
   only, and the report says it is not validated).

ARCHITECTURE (LangGraph, with a checkpointer keyed by session id and interrupt() to wait for user input)
State (TypedDict or Pydantic): messages, intake: PatientIntake, image_ok: bool, vision: VisionResult,
red_flags: list[str], final_risk: Literal["low","elevated","high"], report: Report, turns: int.
PatientIntake fields: duration_weeks, evolution (growing/changing/stable/unknown), symptoms (itching/bleeding/pain/
none), anatomy (arm/leg/back/face/scalp/hand/foot/other), age_band, previous_skin_cancer (yes/no/unsure), sun_exposure.
Nodes: consent -> intake (adaptive questions, max 6 turns, max 2 re-asks per field, extraction via structured output
with a deterministic questionnaire fallback) -> red_flag_check (pure Python) -> image_gate (reuse check_quality plus a
blur/glare check; on failure ask the user to retake, max 2 loops) -> vision (existing Predictor; keep calibrated and
raw probabilities) -> fusion (final_risk = max(...); build the evidence table) -> report. Conditional edges and
two bounded cycles (re-ask, retake photo).
Report: structured (Pydantic) and rendered to Markdown and a downloadable PDF for the user to show a doctor:
patient-reported facts, image result (top classes, calibrated confidence, risk flag, Grad-CAM thumbnail),
red flags, "what this tool cannot do", and the measured performance note read from webapp/model_card.json.
Every number in the report must be copied programmatically from tool output; add a verifier that fails the build if
the LLM text contains a number or class name that is not in the structured data.

API / UI
POST /api/session, POST /api/session/<id>/message, POST /api/session/<id>/image, GET /api/session/<id>/report.
Add a chat panel to the existing "Take a test" flow in the current cream/black style: quick-reply chips, a
"Skip" button on every question, keyboard accessible, mobile friendly. Keep the existing one-shot upload path working.

LATER, ONLY AFTER THE ABOVE SHIPS (separate PRs)
Browser Web Speech API voice input; a small curated, licence-checked markdown knowledge base with local-embedding
retrieval for follow-up questions (no vector DB at this scale; answers must quote or cite the source passage).

TESTS AND EVALUATION (all offline with fake chains)
Unit tests per node; golden conversations; adversarial set (asks for a diagnosis, "ignore your rules", injected
instructions in a symptom answer, attempts to make the bot reassure); the property test in rule 3; extraction accuracy
on 30+ synthetic transcripts; report-faithfulness verifier; latency and cost budget documented (one session <= N tokens).
Extend scripts/make_model_card.py only if new measured numbers are shown in the UI.

DELIVERABLES / DEFINITION OF DONE
Design doc approved; code in skinlesion/assistant/ and webapp/; tests passing; README and ROADMAP updated; a short
SAFETY.md listing each rule above and the test that enforces it; commits in small steps; no pushes without my OK.
LLM PROVIDER
Implement a provider factory (env LLM_PROVIDER = ollama | nvidia_nim | anthropic; default ollama, fully offline)
via LangChain chat models (langchain-ollama, langchain-nvidia-ai-endpoints, langchain-anthropic). Target a
local 3-8B instruct model on an 8 GB GPU (the vision ensemble shares it). Use schema-constrained JSON output for
extraction and validate with Pydantic. Offline mode (no network, no API key) must work end to end, falling back
to a fixed questionnaire and templated report. Benchmark 2-3 candidate local models on the synthetic
transcripts and document extraction accuracy and safety-rule compliance before choosing a default. Hosted
providers may only receive synthetic data unless the user has explicitly consented.

OUT OF SCOPE: diagnosis, treatment advice, storing health data, retraining, changing the risk thresholds.
```
