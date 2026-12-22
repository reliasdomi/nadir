#!/bin/sh
# Runs inside a python:3.13-slim container with the repo at /src (read-only) and /out for the result.
set -e
apt-get update -qq && apt-get install -y -qq --no-install-recommends libexpat1 binutils file curl ca-certificates git >/dev/null
pip install -q uv
cp -r /src /work && cd /work && rm -rf .venv build
uv sync -q
arch=$(uname -m)
# appimagetool from its official releases (github.com/AppImage/appimagetool, MIT)
curl -fsSL -o /usr/local/bin/appimagetool "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$arch.AppImage"
chmod +x /usr/local/bin/appimagetool
uv run python packaging/build.py
cp build/*.AppImage /out/
