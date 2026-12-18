#!/bin/bash
# Usage: build.sh "<models; list>" [ninja targets...]
# Configures and builds the fork inside the CUDA toolkit container. Build tree lives in a docker volume (fast),
# sources are the Mac checkout mounted read-write (the build writes bin/ there).
set -euo pipefail
REPO="/Users/nitishcs/Library/Application Support/Claude/scratch-workspaces/42253e62-42d4-481f-8333-fad97bc8ad89/18d5ab42-6a29-43f3-9245-891b61bf9ac9/scratch-2026-12-17-0b7142/basalt-omni"
MODELS="${1:-gemma4}"; shift || true
TARGETS="$*"
docker run --rm -v "$REPO":/src -v basalt-build:/build -w /src basalt-dev bash -lc "
  set -e
  git config --global --add safe.directory /src
  cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS='$MODELS' -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF -DWERROR=ON 2>&1 | tail -15
  cmake --build /build -j 8 ${TARGETS:+--target $TARGETS} 2>&1 | tail -60
"
