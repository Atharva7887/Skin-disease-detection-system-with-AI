# syntax=docker/dockerfile:1
# Google Cloud Run image. Same app as the root Dockerfile, with the three checkpoints and the scope-gate file
# baked in (no volume on Cloud Run), listening on $PORT (Cloud Run sets 8080).
# Deploy with --max-instances 1: sessions and photos live in process memory, so a second instance would not
# see the first one's guided-check sessions (and one instance also caps the cost).
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-lock.txt .
RUN pip install -r requirements-lock.txt

FROM python:3.12-slim
RUN useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin app
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Must match webapp/calibration.json "members" exactly, or temperature scaling silently falls back to 1.0.
    MODEL_PATH="models/convnextv2_combined/best.pt,models/effnetv2s_combined/best.pt,models/maxvit_combined/best.pt" \
    OOD_GATE="models/ood_knn.npz" \
    TTA=1 \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=2 \
    PORT=8080
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=app:app skinlesion ./skinlesion
COPY --chown=app:app webapp ./webapp
COPY --chown=app:app models ./models
USER app
EXPOSE 8080
CMD exec waitress-serve --host=0.0.0.0 --port=${PORT} --threads=4 --call webapp.app:create_app
