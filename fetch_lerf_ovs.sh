#!/bin/bash
# Official LangSplat README link ("Expanded LERF Dataset and COLMAP Data"), Google Drive id below.
# Resumable (curl -C -), bounded retries.
set -u
ID=1QF1Po5p5DwTjFHu6tnTeYs_G0egMVmHt
OUT="$(dirname "$0")/data/_download/lerf_ovs.zip"
URL="https://drive.usercontent.google.com/download?id=${ID}&export=download&confirm=t"
SIZE=745585683
for i in $(seq 1 40); do
  curl -sSL -C - --retry 3 -o "$OUT" "$URL" || true
  [ "$(stat -c %s "$OUT" 2>/dev/null || echo 0)" -ge "$SIZE" ] && { echo "done attempt $i"; sha256sum "$OUT"; exit 0; }
  sleep 5
done
echo "FAILED"; exit 1
