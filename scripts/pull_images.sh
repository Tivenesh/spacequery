#!/bin/bash
# Pull the compose images with retry (Docker Hub / CloudFront drops large layers on this network; layers resume between attempts).
# Usage: scripts/pull_images.sh [image ...]   default: the images deploy/compose.yaml needs from a registry
imgs=("$@"); [ ${#imgs[@]} -eq 0 ] && imgs=(pgvector/pgvector:pg17 jaegertracing/all-in-one:1.76.0)
for img in "${imgs[@]}"; do
  if docker image inspect "$img" >/dev/null 2>&1; then echo "have $img"; continue; fi
  for i in 1 2 3 4 5 6 7 8; do
    docker pull "$img" && break
    echo "pull $img failed (attempt $i), retrying in $((i*10)) s"; sleep $((i*10))
  done
  docker image inspect "$img" >/dev/null 2>&1 || { echo "GIVING UP on $img"; exit 1; }
done
