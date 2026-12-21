# syntax=docker/dockerfile:1

ARG CUDA_IMAGE=nvidia/cuda:12.8.2-base-ubuntu22.04
FROM ${CUDA_IMAGE}
USER root
LABEL org.opencontainers.image.title="Segmenteer"

RUN apt-get update && apt-get install -y --no-install-recommends \
        bash ca-certificates curl git coreutils libopenslide0 libvips42 \
        openjdk-17-jre-headless libgl1 libglib2.0-0 libgomp1 libstdc++6 \
        libgfortran5 libsm6 libxext6 libxrender1 libjpeg-turbo8 \
        build-essential pkg-config cmake ninja-build openjdk-17-jdk-headless \
        libopenslide-dev libvips-dev libffi-dev libssl-dev libjpeg-dev \
        libtiff-dev libpng-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /mnt/model-export
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /uvx /usr/local/bin/
# ONNX Runtime 1.32.0 from PyPI needs CUDA 13. Keep these libraries out of
# the global linker path and use them only for ONNX-based methods.
COPY --from=nvidia/cuda:13.0.3-cudnn-runtime-ubuntu22.04 /usr/local/cuda-13.0/targets/x86_64-linux/lib/ /opt/segmenteer-ort-cuda13/lib/
COPY --from=nvidia/cuda:13.0.3-cudnn-runtime-ubuntu22.04 /usr/lib/x86_64-linux-gnu/libcudnn*.so* /opt/segmenteer-ort-cuda13/lib/
ARG ACCELERATOR=cuda
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    SEGMENTEER_MODELS_DIR=/weights \
    TORCH_HOME=/weights/torch HF_HOME=/weights/huggingface \
    XDG_CACHE_HOME=/weights/.cache MPLCONFIGDIR=/weights/.cache/matplotlib \
    JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
    UV_LINK_MODE=copy UV_CACHE_DIR=/root/.cache/uv UV_NO_DEV=1 \
    UV_PYTHON_INSTALL_DIR=/app/.python UV_PROJECT_ENVIRONMENT=/app/.venv UV_MANAGED_PYTHON=1 \
    UV_COMPILE_BYTECODE=1 UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=5 UV_CONCURRENT_DOWNLOADS=4
WORKDIR /app

# Install locked dependencies independently of application source.
COPY pyproject.toml uv.lock .python-version LICENSE /app/
RUN test -e /opt/segmenteer-ort-cuda13/lib/libcudart.so.13 \
    && test -e /opt/segmenteer-ort-cuda13/lib/libcudnn.so.9
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    set -eu; \
    git config --global http.version HTTP/1.1; \
    uv python install 3.12; \
    for attempt in 1 2 3; do \
        if uv sync --locked --extra all --no-install-project; then exit 0; fi; \
        if [ "$attempt" -eq 3 ]; then exit 1; fi; \
        echo "Dependency installation failed (attempt $attempt/3); retrying." >&2; \
        sleep "$((attempt * 15))"; \
    done

# Install the isolated method environments.
COPY scripts/prepare_install.py scripts/upstream-sources.json /app/scripts/
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    /app/.venv/bin/python /app/scripts/prepare_install.py --runtimes-only --accelerator "$ACCELERATOR"

COPY run.py CITATION.cff /app/
COPY LICENSES/ /app/LICENSES/
COPY segmenteer/ /app/segmenteer/
COPY scripts/ /app/scripts/
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv sync --locked --extra all

# Cache prepared assets at a stable path for editable upstream installations.
ARG EMBED_MODELS=1
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    --mount=type=cache,id=segmenteer-preparation-v1,target=/var/cache/segmenteer,sharing=locked \
    --mount=type=bind,source=.,target=/build-context,readonly \
    set -eu; \
    case "$EMBED_MODELS" in \
      1) asset_key="$(sha256sum scripts/upstream-sources.json | cut -d ' ' -f 1)"; \
         asset_cache="/var/cache/segmenteer/assets/$asset_key"; \
         mkdir -p "$asset_cache" /weights; \
         cp -a --reflink=auto --no-clobber "$asset_cache/." /weights/; \
         rm -rf /weights/cpg; \
         if [ -f /build-context/models/cpg/cpg.onnx ]; then \
           mkdir -p /weights/cpg; \
           install -m 0644 /build-context/models/cpg/cpg.onnx /weights/cpg/cpg.onnx; \
         fi; \
         uv run --no-sync segmenteer prepare --accelerator "$ACCELERATOR" --assets-only; \
         for item in /weights/* /weights/.[!.]*; do \
           [ -e "$item" ] || continue; \
           [ "$(basename "$item")" != cpg ] || continue; \
           cp -a --reflink=auto --update "$item" "$asset_cache/"; \
         done ;; \
      0) : ;; \
      *) echo 'EMBED_MODELS must be 0 or 1' >&2; exit 2 ;; \
    esac; \
    /app/.venv/bin/python -c 'from importlib.metadata import version; expected={"torch":"2.11.0+cu128","torchvision":"0.26.0+cu128","tensorflow":"2.21.0"}; actual={name:version(name) for name in expected}; assert actual==expected, (actual,expected); print("Locked framework versions:", actual)'; \
    /app/.venv/bin/python -c 'import torch; assert torch.version.cuda=="12.8", torch.version.cuda'; \
    mkdir -p /weights/.home /weights/.cache/matplotlib; \
    touch /app/.container-runtime; \
    chmod -R a+rX /app /weights

COPY evaluation/ /app/evaluation/
ENV PATH=/app/.venv/bin:${PATH} \
    SEGMENTEER_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HOME=/weights/.home
RUN cd /app/evaluation \
    && /app/.venv/bin/python -c 'import generic_eval, generic_report, compact_store, compact_report' \
    && bash /app/scripts/check_container_runtime.sh --imports-only \
    && segmenteer inference --help \
    && segmenteer evaluate --help \
    && segmenteer report --help
ENTRYPOINT ["/bin/bash", "/app/scripts/container_entrypoint.sh"]
CMD ["report"]
