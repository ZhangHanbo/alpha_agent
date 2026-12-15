# Testing & training image for MiMo-V2.6-Distill-Qwen-9B on the QZ (Inspire) platform.
# Keeps weights, datasets, and checkpoints outside the image (mount from /inspire/... at runtime).
#
# External build example:
#   docker build -f deploy/qz/Dockerfile -t alpha-agent-mimo-v26:v1 .
#
# QZ internal-mirror build example (see InspireSkill/references/internal-sources.md):
#   docker build -f deploy/qz/Dockerfile \
#     --build-arg PIP_INDEX_URL=http://nexus.sii.shaipower.online/repository/pypi/simple/ \
#     --build-arg PIP_TRUSTED_HOST=nexus.sii.shaipower.online \
#     --build-arg TORCH_INDEX_URL=http://nexus.sii.shaipower.online/repository/pytorch/whl/cu126 \
#     -t alpha-agent-mimo-v26:v1 .

ARG BASE_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu22.04
FROM ${BASE_IMAGE}

ARG PYTHON_VERSION=3.11
ARG PIP_INDEX_URL=""
ARG PIP_TRUSTED_HOST=""
ARG TORCH_INDEX_URL=""
ARG INSTALL_FLA=0

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1 \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl

RUN apt-get update && apt-get install -y --no-install-recommends \
      software-properties-common \
      build-essential \
      ca-certificates \
      curl \
      git \
      libegl1 \
      libgl1 \
      libglib2.0-0 \
      libosmesa6 \
      libsm6 \
      libxext6 \
      libxrender1 \
      ninja-build \
      pkg-config \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
      python${PYTHON_VERSION} \
      python${PYTHON_VERSION}-dev \
      python${PYTHON_VERSION}-venv \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python3 \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python \
    && python -m ensurepip --upgrade \
    && rm -rf /var/lib/apt/lists/*

RUN if [ -n "${PIP_INDEX_URL}" ]; then \
      pip config set global.index-url "${PIP_INDEX_URL}"; \
    fi && \
    if [ -n "${PIP_TRUSTED_HOST}" ]; then \
      pip config set global.trusted-host "${PIP_TRUSTED_HOST}"; \
    fi

WORKDIR /opt/alpha_agent
COPY pyproject.toml README.md LICENSE ./
COPY alpha_agent ./alpha_agent
COPY tests ./tests
COPY deploy/qz ./deploy/qz

RUN if [ -n "${TORCH_INDEX_URL}" ]; then \
      pip install torch torchvision --index-url "${TORCH_INDEX_URL}" \
        $( [ -n "${PIP_TRUSTED_HOST}" ] && printf -- "--trusted-host %s" "${PIP_TRUSTED_HOST}" ); \
    fi && \
    pip install -e ".[train]" pytest accelerate && \
    if [ "${INSTALL_FLA}" = "1" ]; then \
      pip install --no-build-isolation causal-conv1d flash-linear-attention; \
    fi && \
    pip cache purge || true && \
    rm -rf /tmp/* /root/.cache

# Default offline-friendly flags for QZ 分布式训练空间 (override when staging online).
ENV HF_HUB_DISABLE_TELEMETRY=1

CMD ["/bin/bash"]
