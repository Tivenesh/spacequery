# SpaceQuery pipeline image. Blackwell (sm_120) needs CUDA >= 12.8 and torch built for it.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0" \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/work/.cache/hf \
    TORCH_HOME=/work/.cache/torch

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg git ninja-build build-essential libgl1 libglib2.0-0 unzip ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY pipeline/requirements.txt /tmp/requirements.txt
RUN pip install --retries 10 --timeout 60 -r /tmp/requirements.txt

# gsplat 1.5.3 JIT-compiles its CUDA ops on first import (nvcc, TORCH_CUDA_ARCH_LIST above). A build-time precompile
# killed the 3.8 GB Docker VM (nvcc parallel jobs OOM), so compile at first run with few jobs; cache is on the
# mounted work dir and survives container restarts.
ENV MAX_JOBS=2 TORCH_EXTENSIONS_DIR=/work/.cache/torch_extensions

WORKDIR /work
