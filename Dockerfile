# syntax=docker/dockerfile:1
# CPU-only image. Model weights are NOT baked in: mount them at /app/models (see docs/DEPLOY.md).
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build
# Torch first, from the CPU index (the lock file intentionally omits torch/torchvision).
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-lock.txt .
RUN pip install -r requirements-lock.txt

FROM python:3.12-slim
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Same relative paths as webapp/app.py DEFAULT_MODEL_PATH. Keep them identical: webapp/calibration.json
    # is applied only if its "members" equal these strings exactly, otherwise temperature silently falls back to 1.0.
    MODEL_PATH="models/convnextv2_combined/best.pt,models/effnetv2s_combined/best.pt,models/maxvit_combined/best.pt" \
    TTA=1 \
    HF_HUB_OFFLINE=1
RUN useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin app
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=app:app skinlesion ./skinlesion
COPY --chown=app:app webapp ./webapp
RUN mkdir -p /app/models && chown app:app /app/models
USER app
VOLUME ["/app/models"]
EXPOSE 8000

# /health returns HTTP 200 even when the model is missing, so check the JSON status too.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
  CMD python -c "import json,sys,urllib.request; r=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=5)); sys.exit(0 if r.get('status')=='ok' else 1)"

# waitress: pure-Python, no fork. The app keeps sessions and photos in process memory, so it must be ONE process
# (gunicorn would need --workers 1 --threads N to be safe, which is the same thing with more moving parts).
CMD ["waitress-serve", "--host=0.0.0.0", "--port=8000", "--threads=4", "--call", "webapp.app:create_app"]
