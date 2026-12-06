#!/bin/bash
# Mirror the working tree to the Mini (~/src/glasswork). Linux is the source of truth;
# Mini-only artefacts (build outputs, generated project) are excluded so they survive.
# The Core ML models under Resources/Models (gitignored) are copied.
set -euo pipefail
HOST=${MINI:-mini}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ssh "$HOST" mkdir -p src/glasswork
rsync -a --delete \
  --exclude '.git/' --exclude '.build*/' --exclude '.swiftpm/' --exclude '.venv*/' --exclude '__pycache__/' \
  --exclude '*.xcodeproj/' --exclude 'build/' --exclude 'DerivedData/' --exclude 'node_modules/' \
  --exclude 'Tools/optics/out/' --exclude 'App/Info.plist' \
  "$ROOT/" "$HOST:src/glasswork/"
