"""Failure diagnosis (uses GT only to analyse, never to tune): per query, the best raw IoU over all lifted instances
(oracle) vs the IoU of the instance ranked first by text relevancy, and the rank of the oracle instance."""
import json, numpy as np, torch
from .common import src_dir, load_colmap, scene_dir
from .bench import load_gt
from .query import Index
from .render import render_values


def run(scene, model="siglip2"):
    cams, _, _ = load_colmap(src_dir(scene)); byname = {c["name"]: c for c in cams}
    gt = load_gt(scene); idx = Index(scene, model); sp = idx._sp()
    rows = []
    for fname, ann in gt.items():
        c = byname[fname]; W, H = c["W"], c["H"]
        w2c = torch.tensor(c["w2c"], dtype=torch.float32, device="cuda"); K = torch.tensor(c["K"], dtype=torch.float32, device="cuda")
        masks = []
        for iid in idx.ids:
            masks.append(idx.object_mask(int(iid), w2c, K, W, H))
        M = torch.from_numpy(np.stack(masks)).cuda()
        labels = list(ann.keys()); rel = idx.relevancy(labels).cpu().numpy()
        for k, lab in enumerate(labels):
            g = torch.from_numpy(ann[lab]["mask"].astype(bool)).cuda()
            inter = (M & g).flatten(1).sum(1).float(); uni = (M | g).flatten(1).sum(1).float()
            iou = (inter / uni.clamp(min=1)).cpu().numpy()
            order = np.argsort(-rel[:, k]); top = order[0]
            best = int(iou.argmax()); rank = int(np.where(order == best)[0][0])
            rows.append(dict(frame=fname, query=lab, oracle_iou=float(iou[best]), top_iou=float(iou[top]), oracle_rank=rank,
                             oracle_area=float(masks[best].mean()), gt_area=float(ann[lab]["mask"].mean())))
    d = lambda f: float(np.mean([f(r) for r in rows]))
    s = dict(scene=scene, n=len(rows), mean_oracle_iou=d(lambda r: r["oracle_iou"]), mean_top_iou=d(lambda r: r["top_iou"]),
             frac_oracle_iou_lt_0_3=d(lambda r: r["oracle_iou"] < 0.3), frac_oracle_rank0=d(lambda r: r["oracle_rank"] == 0),
             frac_oracle_rank_lt5=d(lambda r: r["oracle_rank"] < 5))
    print(json.dumps(s, indent=1))
    (scene_dir(scene) / f"diagnose_{model}.json").write_text(json.dumps(dict(summary=s, rows=rows), indent=1))
