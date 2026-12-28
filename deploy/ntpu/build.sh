#!/bin/sh
# Build the image from this checkout. The running server is not touched.
set -e
cd "$(dirname "$0")/../.."
docker build -f deploy/ntpu/Dockerfile -t muse-inference:rainjay-patch .
