# Deployment guide

This is a research prototype and not a medical device (see `SAFETY.md`). Do not expose it to the public internet
without reading the "Required app changes" section below.

## Run locally

Windows, from the repo root:

```powershell
python -m venv .venv; .venv\Scripts\activate
# CPU:   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
# CUDA:  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-lock.txt          # pinned set (torch is installed separately, see header of that file)
python -m webapp.app                          # http://127.0.0.1:5000
python -m pytest -q                           # ~25 s on CPU, needs no weights or data
```

`requirements.txt` (loose ranges) still works for development, but it omits direct imports (see change 7).
The app starts without weights: `/health` reports `model_unavailable` and the prediction endpoints return 503.

## Run in Docker (CPU)

Weights live outside the image (about 1.8 GB in `models/`, git-ignored). The image expects them at `/app/models`.

```sh
docker build -t skinlesion .
docker run --rm -p 8000:8000 -v "$PWD/models:/app/models:ro" skinlesion
curl http://127.0.0.1:8000/health            # {"status":"ok",...} once the models are loaded
```

Notes:
- Server: `waitress-serve --threads=4 --call webapp.app:create_app` (one process; sessions and photos are held in
  process memory, so do not add worker processes).
- Runs as non-root user `app` (uid 10001); the volume can be read-only.
- Keep `MODEL_PATH` as the default relative paths (`models/.../best.pt`). `webapp/calibration.json` is applied only
  when its `members` list equals the `MODEL_PATH` entries as strings; an absolute path such as `/models/x/best.pt`
  silently disables calibration (temperature 1.0), which changes every displayed percentage.
- To use different weights: `-e MODEL_PATH=models/a/best.pt` (comma-separated for an ensemble); expect no calibration.
- Mount `models/ood_knn.npz` with the weights: it is the out-of-scope gate (`OOD_GATE` overrides the path). Like
  calibration it is used only when it was fitted for exactly the `MODEL_PATH` checkpoints; without it the gate is
  off and every image gets a 7-class answer. Refit with `python scripts/fit_ood.py <checkpoints>`.
- LLM text: add `-e ANTHROPIC_API_KEY=...` (pass it from your secret store, not in the image).
- CPU cost: `TTA=1` (default; the documented numbers assume it) is 8 forward passes per model, 3 models. Expect
  seconds per image on a few cores. `-e TTA=0` is faster but is not the evaluated configuration.
- The Dockerfile was written but could not be built on the authoring machine (Docker daemon not running).

## Environment variables read by the code

| Variable | Read in | Default | Meaning |
|---|---|---|---|
| `MODEL_PATH` | `webapp/app.py` | 3-model ensemble under `models/` (`DEFAULT_MODEL_PATH`) | Comma-separated checkpoint paths. All must exist or the app serves 503. |
| `TTA` | `webapp/app.py` | `1` | `1` = 8-view test-time augmentation; anything else disables it. |
| `ANTHROPIC_API_KEY` | `skinlesion/llm.py` | unset | If unset, `get_llm()` returns None and explanations/chat fall back to deterministic text; `/api/chat` returns 503. |
| `EXPLAIN_MODEL` | `skinlesion/llm.py` | `claude-sonnet-5-5` | Claude model name for explanations and chat. Read once at import time. |

Set by the Docker image, not read by project code: `HF_HUB_OFFLINE=1` (stops timm/huggingface_hub network access) and
`PYTHONUNBUFFERED`. Device selection is automatic (`torch.cuda.is_available()`), so the CPU image uses CPU.
With a key set, class names and probabilities (not images) are sent to the Anthropic API; see the consent text in the
assistant and `SAFETY.md`.

## Required app changes (patch description for the app owner)

Not applied: `webapp/` and `skinlesion/` were being edited elsewhere. Line references are to the current files.

1. ~~Start the session sweeper under a WSGI server.~~ **Done:** the session manager now starts its own expiry
   timer the first time a session is created, so it also runs under waitress (`skinlesion/assistant/sessions.py`).
2. **Bind address and port from the environment.** `_app.run(host="127.0.0.1", port=5000, debug=False)` uses Flask's
   development server and is unreachable from outside a container. Read `HOST` (default `127.0.0.1`) and `PORT`
   (default `5000`). Keep `app.run` for local development only; production uses waitress (already in the Dockerfile).
3. **Trust the proxy for client IPs.** Rate limits (`CHAT_LIMIT`, `SessionManager.check_rate`, `MAX_SESSIONS_PER_IP`)
   key on `request.remote_addr`. Behind nginx or a cloud load balancer every user shares the proxy's IP, so limits
   trip globally. Wrap with `werkzeug.middleware.proxy_fix.ProxyFix(app.wsgi_app, x_for=1)` only when an env flag such
   as `TRUST_PROXY=1` is set (never by default: a client could then spoof `X-Forwarded-For`).
4. **Make `/health` reflect readiness.** It returns HTTP 200 with `status: "model_unavailable"` when weights are
   missing. Return 503 in that case (keep the JSON body) so load balancers stop routing; optionally add `/livez`
   that always returns 200. The Docker HEALTHCHECK already compensates by parsing the JSON.
5. **Normalise `MODEL_PATH` before comparing to `calibration.json`.** `load_calibration` compares raw strings.
   Compare resolved paths (or store checkpoint basenames/hashes in `calibration.json`) so absolute mount paths do not
   silently drop calibration.
6. **Fail loudly in production when weights are missing.** Optionally add `REQUIRE_MODEL=1` that raises at startup
   instead of serving 503, so a bad volume mount fails the rollout.
7. **Complete `requirements.txt`.** Code imports `cv2` (`skinlesion/imageproc.py`), `langchain_core` and `pydantic`
   (`skinlesion/llm.py`, assistant), and `langchain_anthropic` (lazily), none of which are listed. Add
   `opencv-python-headless`, `langchain-core`, `langchain-anthropic`, `pydantic`, and `waitress` for deployment.
   (`requirements-lock.txt` already contains them, taken from the dev environment.)
8. **HTTP hardening before public exposure:** terminate TLS in front of the app, add security headers (CSP,
   `X-Content-Type-Options`), and keep waitress `--max-request-body-size` consistent with the 8 MB `MAX_CONTENT_LENGTH`.
   There is no authentication and no persistent store by design.
9. **Add tests** for the production factory/sweeper and for the real model-loading path with no weights
   (the current suite injects fakes and never exercises it).

## CI

`.github/workflows/ci.yml` runs `python -m pytest` on ubuntu-latest, Python 3.12, CPU torch wheels, with the pip cache
keyed on `requirements-lock.txt`. A local run with `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, `ANTHROPIC_API_KEY=""`
gave 93 passed. The tests need no `models/` or `data/`: they build networks with `pretrained=False`, inject fake
predictors, and read only tracked files (`webapp/static/samples/*.jpg`, `webapp/model_card.json`,
`webapp/calibration.json`). Run them from the repo root (they use relative paths such as `webapp/static/samples`).
