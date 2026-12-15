# SPDX-License-Identifier: Apache-2.0
# Context: build.sh's pinned Glitter core checkout (engine/), out-of-tree
# SparkScore Sparkle (sparkle/), install/, and tools/.
# Pure C++20 + CUDA 13.0 SM121 build (no Rust, no Cargo, no CUTLASS): compiles
# in ~30 seconds on one DGX Spark.
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d AS builder
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    ca-certificates build-essential cmake ninja-build \
    zlib1g-dev libjpeg-turbo8-dev libwebp-dev && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY engine/ /build/engine/
COPY sparkle/ /build/sparkle/
ARG BUILD_JOBS=8
# 1. Build & install model-agnostic Glitter core runtime + CMake SDK.
RUN cmake -S /build/engine -B /build/core-out -GNinja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DCMAKE_INSTALL_LIBDIR=lib \
      -DGLITTER_CUDA=ON \
      -DGLITTER_CUDA_ARCH=sm_121a \
      -DGLITTER_SPARKLES=NONE \
      -DGLITTER_BUILD_TESTS=OFF && \
    cmake --build /build/core-out -j "$BUILD_JOBS" && \
    cmake --install /build/core-out
# 2. Build & install the out-of-tree SparkScore Sparkle against Glitter::runtime.
RUN cmake -S /build/sparkle -B /build/sparkle-out -GNinja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=/usr/local \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DCMAKE_INSTALL_LIBDIR=lib && \
    cmake --build /build/sparkle-out -j "$BUILD_JOBS" && \
    cmake --install /build/sparkle-out

FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04@sha256:95318efecfd68ab3d109da5277863257b06137c84f34a87f38de970d5cd035d3
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    python3 python3-venv python3-numpy ca-certificates curl \
    zlib1g libjpeg-turbo8 libwebp7 && \
    rm -rf /var/lib/apt/lists/*
# Optional benchmark / tools venv (tokenizer + chat template only; no torch).
# The serving hot path is 100% native C++/CUDA via `glitter serve-sparkscore`.
COPY tools/sparkscore/requirements.txt /tmp/requirements.txt
RUN python3 -m venv --system-site-packages /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir -q -r /tmp/requirements.txt
COPY --from=builder /usr/local/bin/glitter /usr/local/bin/glitter
COPY --from=builder /usr/local/lib/libglitter_runtime.so /usr/local/lib/libglitter_runtime.so
COPY --from=builder /usr/local/lib/glitter/sparkles/libglitter_sparkle_sparkscore.so /usr/local/lib/glitter/sparkles/libglitter_sparkle_sparkscore.so
COPY --from=builder /build/engine/LICENSE /opt/sparkscore/notices/GLITTER-LICENSE
COPY sparkle/pack_sparkscore.py sparkle/pack_nemotron.py /opt/sparkscore/
COPY tools/ /opt/sparkscore/tools/
COPY install/serve.py install/checkpoints.json /opt/sparkscore/
COPY install/glitter-source.json /opt/sparkscore/glitter-source.json
COPY LICENSE NOTICE /opt/sparkscore/
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/lib
ENV GLITTER_SPARKLE_PATH=/usr/local/lib/glitter/sparkles
ENV PYTHONDONTWRITEBYTECODE=1
EXPOSE 8015
HEALTHCHECK --interval=10s --timeout=3s --start-period=300s CMD curl -sf http://127.0.0.1:8015/health || exit 1
# The image's identity is the git trees of install/, sparkle/, and tools/ (its tag).
ARG SOURCE_TREE
RUN test -n "$SOURCE_TREE"
LABEL org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/Enntity/sparkscore" \
      io.enntity.sparkscore.source-tree="$SOURCE_TREE"
WORKDIR /opt/sparkscore
ENTRYPOINT ["/opt/venv/bin/python", "/opt/sparkscore/serve.py"]
