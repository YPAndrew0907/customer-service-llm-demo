# syntax=docker/dockerfile:1

FROM node:22-bookworm-slim AS frontend-build
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim-bookworm AS python-base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    MALLOC_ARENA_MAX=2 \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home app

FROM python-base AS python-dependencies
WORKDIR /app
RUN python -m venv /opt/venv
COPY deploy/requirements.txt ./
# Production uses real NumPy inference; neither torch nor transformers is needed.
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && pip check \
    && python -c "import importlib.util; assert importlib.util.find_spec('torch') is None; assert importlib.util.find_spec('transformers') is None"

FROM python-dependencies AS model-build
COPY backend/llmdemo/lite_weights.py backend/llmdemo/lite_weights.py
COPY backend/scripts/prepare_lite_models.py backend/scripts/prepare_lite_models.py
# The exporter reads safetensors with NumPy, pins source revisions, and verifies
# SHA-256 manifests. Source checkpoints never enter the runtime image.
RUN python backend/scripts/prepare_lite_models.py --source-dir /tmp/checkpoint-cache --only lite-minilm \
    && python backend/scripts/prepare_lite_models.py --source-dir /tmp/checkpoint-cache \
      --only lite-smollm360 --quantization int4 --group-size 64 \
    && rm -rf /tmp/checkpoint-cache

FROM python-dependencies AS cache-build
ENV LLMDEMO_RUNTIME=lite
COPY --from=model-build /app/models/lite-minilm /app/models/lite-minilm
COPY --from=model-build /app/models/lite-smollm360 /app/models/lite-smollm360
COPY backend/llmdemo/ backend/llmdemo/
COPY backend/scripts/build_faq_cache.py backend/scripts/build_faq_cache.py
COPY data/ data/
# Cache construction belongs in the build, before Render's startup deadline.
RUN HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
      python backend/scripts/build_faq_cache.py

FROM python-dependencies AS runtime
WORKDIR /app
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/tmp/huggingface \
    LLMDEMO_RUNTIME=lite \
    LLMDEMO_NUM_THREADS=1 \
    LLMDEMO_MATCH_THRESHOLD=0.85 \
    LLMDEMO_LOCAL_GENERATOR=0 \
    LLMDEMO_PRELOAD_GENERATOR=0 \
    LLMDEMO_REQUIRE_GENERATOR=0 \
    LLMDEMO_TEACH=1 \
    LLMDEMO_TEACH_MAX=100 \
    PORT=10000
COPY --from=cache-build /app/models /app/models
COPY --from=cache-build /app/data /app/data
COPY backend/llmdemo/ /app/backend/llmdemo/
COPY fixtures/ /app/fixtures/
COPY --from=frontend-build /build/frontend/dist /app/frontend/dist
COPY --chmod=755 deploy/start.sh /app/deploy/start.sh
USER app
EXPOSE 10000
CMD ["/app/deploy/start.sh"]
