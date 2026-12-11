"""Stage 7: objects.json + object_gaussians.npz + splat.ply already in data/<scene>/, plus timing/VRAM report."""
import base64, json, numpy as np, torch
from .common import scene_dir


def run(scene, model="siglip2"):
    sd = scene_dir(scene)
    sp = torch.load(sd / "splat.pt", map_location="cpu")
    means = sp["means"].numpy()
    inst = np.load(sd / "instances.npz")
    e = np.load(sd / f"embeddings_{model}.npz")
    nodes = json.load(open(sd / "instance_nodes.json"))
    objs = []
    for iid, emb in zip(e["ids"], e["emb"]):
        g = inst[f"g{int(iid)}"]
        p = means[g]
        lo, hi = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)   # robust box
        views = sorted({n["view"] for n in nodes if n["inst"] == int(iid)})
        objs.append(dict(id=int(iid), n_gaussians=int(len(g)), box_min=lo.tolist(), box_max=hi.tolist(),
                         center=((lo + hi) / 2).tolist(), n_views=len(views),
                         embedding_model=model, embedding_b64=base64.b64encode(emb.astype(np.float16).tobytes()).decode(),
                         crops=[f"crops/inst{int(iid):04d}_{j}.jpg" for j in range(3)]))
    json.dump(dict(scene=scene, splat="splat.ply", gaussians_file="instances.npz (arrays g<id>)", objects=objs),
              open(sd / "objects.json", "w"))
    print(f"exported {len(objs)} objects")
