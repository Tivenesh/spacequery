#!/usr/bin/env python
"""SpaceQuery CLI. Usage: python pipeline/sq.py <stage> <scene> [options]
Stages: ingest poses splat masks lift embed export query bench all"""
import argparse, json, sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
from sq.common import scene_dir, src_dir, stage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage"); ap.add_argument("scene")
    ap.add_argument("--video"); ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--factor", type=int, default=1); ap.add_argument("--sam", default="small")
    ap.add_argument("--max-kf", type=int, default=100); ap.add_argument("--model", default="siglip2")
    ap.add_argument("--models", default="siglip2,clip"); ap.add_argument("--variant", default=""); ap.add_argument("--text"); ap.add_argument("--tau", type=float, default=0.25)
    a = ap.parse_args()
    s = a.stage
    if s == "ingest":
        from sq.ingest import run; run(a.scene, a.video)
    elif s == "poses":
        from sq.ingest import poses; poses(a.scene)
    elif s == "splat":
        from sq.splat import train; train(a.scene, a.steps, a.factor)
    elif s == "masks":
        from sq.masks import run; run(a.scene, a.sam, a.max_kf)
    elif s == "lift":
        from sq.lift import run; run(a.scene, tau=a.tau)
    elif s == "embed":
        from sq.embed import run
        for m in a.models.split(","): run(a.scene, m, variant=a.variant)
    elif s == "export":
        from sq.export import run; run(a.scene, a.model)
    elif s == "query":
        from sq.query import Index
        print(Index(a.scene, a.model).query(a.text))
    elif s == "diagnose":
        from sq.diagnose import run; run(a.scene, a.model)
    elif s == "bench":
        from sq.bench import run, summarize
        res = {}
        for m in a.models.split(","):
            rows = run(a.scene, m); res[m] = dict(summary=summarize(rows), rows=rows)
            print(m, res[m]["summary"], flush=True)
        out = scene_dir(a.scene) / ("bench.json" if a.models == "siglip2,clip" else f"bench_{a.models.replace(',', '+')}.json"); out.write_text(json.dumps(res, indent=1))
    else:
        sys.exit(f"unknown stage {s}")


if __name__ == "__main__":
    main()
