# syntax=docker/dockerfile:1
# Hugging Face Space image (Docker SDK, free CPU tier). Same app as the root Dockerfile, but the three model
# checkpoints and the scope-gate file are baked in from the Space repo (Git LFS), and it listens on 7860.
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-lock.txt .
RUN pip install -r requirements-lock.txt

FROM python:3.12-slim
# Spaces run the container as uid 1000
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin user
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Must match webapp/calibration.json "members" exactly, or temperature scaling silently falls back to 1.0.
    MODEL_PATH="models/convnextv2_combined/best.pt,models/effnetv2s_combined/best.pt,models/maxvit_combined/best.pt" \
    OOD_GATE="models/ood_knn.npz" \
    TTA=1 \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=2
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=user:user skinlesion ./skinlesion
COPY --chown=user:user webapp ./webapp
COPY --chown=user:user models ./models
USER user
EXPOSE 7860
# One process: sessions and photos live in process memory (see the root Dockerfile).
CMD ["waitress-serve", "--host=0.0.0.0", "--port=7860", "--threads=4", "--call", "webapp.app:create_app"]
