#!/bin/bash
# Full pipeline on one scene: ./run_scene.sh <scene>   (stages 3-7 + benchmark, siglip2 and clip)
cd "$(dirname "$0")"; s=$1; mkdir -p logs
./run.sh python pipeline/sq.py splat $s --steps 10000 > logs/${s}_splat.log 2>&1 &&
./run.sh python pipeline/sq.py masks $s --sam small --max-kf 100 > logs/${s}_masks.log 2>&1 &&
./run.sh python pipeline/sq.py lift $s > logs/${s}_lift.log 2>&1 &&
./run.sh python pipeline/sq.py embed $s > logs/${s}_embed.log 2>&1 &&
./run.sh python pipeline/sq.py export $s > logs/${s}_export.log 2>&1 &&
./run.sh python pipeline/sq.py bench $s > logs/${s}_bench.log 2>&1
echo "$s finished rc=$?" >> logs/all_scenes.log
