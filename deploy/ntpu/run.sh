#!/bin/sh
# Replace the running server with the image from build.sh.
set -e
cd "$(dirname "$0")"

docker rm -f muse-inference 2>/dev/null || true

docker run -d \
  --name muse-inference \
  --ipc=host \
  --restart unless-stopped \
  --gpus '"device=1"' \
  -p 8003:8000 \
  -e XDG_DATA_HOME=/models/data \
  -e HF_HOME=/models/huggingface \
  -e XDG_CACHE_HOME=/models/cache \
  -v /home/data/muse_data/models:/models \
  -v "$PWD/config.toml:/app/config.toml:ro" \
  muse-inference:rainjay-patch \
  serve --config /app/config.toml
