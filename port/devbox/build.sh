#!/bin/bash
# Usage: build.sh "<models; list>" [ninja targets...]
# Configures and builds the fork inside the CUDA toolkit container. Build tree lives in a docker volume (fast),
# sources are this checkout mounted read-write (the build writes Linux binaries into bin/ there).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
MODELS="${1:-gemma4}"; shift || true
TARGETS="$*"
docker run --rm -v "$REPO":/src -v basalt-build:/build -w /src basalt-dev bash -lc "
  set -e
  git config --global --add safe.directory /src
  cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS='$MODELS' -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF -DWERROR=ON 2>&1 | tail -15
  cmake --build /build -j 8 ${TARGETS:+--target $TARGETS} 2>&1 | tail -60
"
