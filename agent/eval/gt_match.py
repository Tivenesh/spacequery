"""Ground-truth object matching for citation precision (GPU, run in the phase 1 image).
For every object, render its Gaussians into each LERF-OVS GT test view and measure which fraction of the object's pixels
lies inside the GT mask of each GT category (union of that category's polygons). Keep the max over views where the
object covers >= MIN_PX pixels. Output: benchmarks/agent-gt-match.json  {scene: {obj_id: {category: max_fraction}}}.
An object 'matches' category c if the fraction is >= 0.5 (object-centric precision; independent of any question)."""
import json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "pipeline")); sys.path.insert(0, str(HERE))
from sq.bench import load_gt
from sq.common import src_dir, load_colmap
from sq.render import load_splat, render_values
from agent.scene import MIN_GAUSSIANS, MIN_VIEWS

MIN_PX = 300


def run(scene):
    sd = HERE / "data" / scene
    o = json.load(open(sd / "objects.json"))["objects"]
    inst = np.load(sd / "instances.npz")
    sp = load_splat(sd / "splat.pt", "cuda")
    cams, _, _ = load_colmap(src_dir(scene)); byname = {c["name"]: c for c in cams}
    gt = load_gt(scene)
    out = {}
    objs = [x for x in o if x["n_gaussians"] >= MIN_GAUSSIANS and x["n_views"] >= MIN_VIEWS]
    for x in objs:
        g = torch.from_numpy(inst[f"g{x['id']}"]).long().cuda()
        v = torch.zeros((len(sp["means"]), 1), device="cuda"); v[g] = 1
        best = {}
        for fname, ann in gt.items():
            c = byname[fname]
            w2c = torch.tensor(c["w2c"], dtype=torch.float32, device="cuda"); K = torch.tensor(c["K"], dtype=torch.float32, device="cuda")
            r, _ = render_values(sp, v, w2c, K, c["W"], c["H"])
            m = (r[..., 0] > 0.5).cpu().numpy()
            area = int(m.sum())
            if area < MIN_PX: continue
            for cat, a in ann.items():
                f = float((m & (a["mask"] > 0)).sum() / area)
                best[cat] = max(best.get(cat, 0.0), round(f, 3))
        out[str(x["id"])] = best
    return out


if __name__ == "__main__":
    res = {s: run(s) for s in ["teatime", "ramen", "figurines", "waldo_kitchen"]}
    json.dump(res, open(HERE / "benchmarks" / "agent-gt-match.json", "w"))
    print({s: len(v) for s, v in res.items()})
