#!/bin/sh
# Build the Linux AppImage of this machine's architecture inside Docker (from the repo root).
# On Windows: docker run --rm -v "${PWD}:/src:ro" -v "${PWD}/build:/out" python:3.13-slim sh /src/packaging/linux_inner.sh
set -e
mkdir -p build
docker run --rm -v "$PWD":/src:ro -v "$PWD/build":/out python:3.13-slim sh /src/packaging/linux_inner.sh
