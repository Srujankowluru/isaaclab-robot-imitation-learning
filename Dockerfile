# CPU image for the OFFLINE pipeline only (dataset conversion, validation, ACT training and evaluation,
# unit tests). The Isaac Sim / Isaac Lab simulator is NOT in this image: it needs an NVIDIA GPU and
# NVIDIA's own installer (see INSTALLATION.md). Data and outputs are mounted, not baked in.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends make \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU wheels first, so the resolver does not pull the CUDA build and its nvidia-* packages.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY configs ./configs
COPY dataset ./dataset
COPY policy ./policy
COPY simulation ./simulation
COPY tests ./tests
COPY scripts ./scripts
COPY Makefile ./
RUN pip install -e ".[dev]"

CMD ["make", "all"]
