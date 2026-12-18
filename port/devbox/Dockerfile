# Compile-check image for the basalt fork: NVIDIA's CUDA 13 toolkit (no GPU needed to compile) plus the build tools.
FROM nvidia/cuda:13.4.3-devel-ubuntu24.04
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates cmake ninja-build git python3 \
    && rm -rf /var/lib/apt/lists/*
