#!/bin/bash
# Re-embed with multi-level context crops and re-run the benchmark: ./run_variant.sh <scene>
cd "$(dirname "$0")"; s=$1
./run.sh python pipeline/sq.py embed $s --variant ctx > logs/${s}_embed_ctx.log 2>&1 &&
./run.sh python pipeline/sq.py bench $s --models siglip2_ctx,clip_ctx > logs/${s}_bench_ctx.log 2>&1
echo "$s ctx finished rc=$?" >> logs/all_scenes.log
