"""Stage 5: lift 2D masks to Gaussians (training-free).

For each keyframe: render depth, project every Gaussian centre, keep Gaussians whose camera depth agrees with
the rendered (expected) depth at that pixel (visible, tolerance 5% of depth + 2% of scene scale). For each 2D
mask (eroded 2px) the visible Gaussians whose centre falls inside it form a candidate set S. Candidates are
merged across views greedily in view order: S joins the existing instance with the highest IoU between S and the
instance's Gaussian set (instance set = Gaussians with >=1 vote... evaluated on the support = votes >= 2 once the
instance has 2+ views) if IoU > tau; otherwise it opens a new instance. Final instance membership =
Gaussians with votes >= max(1, 0.3 * max_votes). Limits: centre-only projection (large flat Gaussians bleed),
view-order dependence of greedy merging, SAM granularity (parts vs wholes become separate instances), and
objects seen in a single view are kept but weak.
"""
import json, numpy as np, torch, torch.nn.functional as F
from .common import src_dir, scene_dir, load_colmap, stage
from .render import load_splat, render_rgb_depth
from .masks import load_masks


def project(means, w2c, K):
    pc = means @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    uv = pc[:, :2] / z.clamp(min=1e-6)[:, None]
    u = uv[:, 0] * K[0, 0] + K[0, 2]; v = uv[:, 1] * K[1, 1] + K[1, 2]
    return u, v, z


def run(scene, tau=0.25, min_gauss=30, erode=2, max_inst=1500):
    dev = "cuda"
    src = src_dir(scene); sd = scene_dir(scene)
    cams, _, _ = load_colmap(src)
    sp = load_splat(sd / "splat.pt", dev)
    N = len(sp["means"])
    kf = [int(x) for x in (sd / "keyframes.txt").read_text().split()]
    votes = torch.zeros((max_inst, N), dtype=torch.uint8, device=dev)  # 1.5k x N bytes (N~1M -> 1.5GB)
    nview = torch.zeros(max_inst, dtype=torch.int32, device=dev)
    sizes = torch.zeros(max_inst, dtype=torch.int64, device=dev)
    K_inst = 0
    nodes = []  # (instance, view, mask_idx, score, area_px, bbox)
    with stage(scene, "lift"):
        for n, i in enumerate(kf):
            c = cams[i]
            W, H = c["W"], c["H"]
            w2c = torch.tensor(c["w2c"], dtype=torch.float32, device=dev); K = torch.tensor(c["K"], dtype=torch.float32, device=dev)
            _, depth, alpha = render_rgb_depth(sp, w2c, K, W, H)
            u, v, z = project(sp["means"], w2c, K)
            ui, vi = u.round().long(), v.round().long()
            inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (z > 0.01)
            d_at = torch.zeros_like(z)
            d_at[inb] = depth[vi[inb], ui[inb]]
            a_at = torch.zeros_like(z); a_at[inb] = alpha[vi[inb], ui[inb]]
            tol = 0.05 * d_at + 0.02 * sp["scene_scale"]
            vis = inb & (a_at > 0.5) & ((z - d_at).abs() < tol)
            # only reasonably opaque Gaussians vote
            vis &= sp["opacities"].sigmoid() > 0.2
            seg, score = load_masks(sd / "masks" / f"{i:05d}.npz")
            seg_t = torch.from_numpy(seg).to(dev)
            if erode > 0 and len(seg_t):
                k = 2 * erode + 1
                seg_t = (-F.max_pool2d(-seg_t.float()[:, None], k, 1, erode)[:, 0]) > 0.5
            gid = torch.nonzero(vis)[:, 0]
            gu, gv = ui[gid], vi[gid]
            for m in range(len(seg_t)):
                S = gid[seg_t[m][gv, gu]]
                if len(S) < min_gauss: continue
                if K_inst > 0:
                    cnt = (votes[:K_inst][:, S] > 0).sum(1).float()   # |S ∩ inst|
                    union = sizes[:K_inst].float() + len(S) - cnt
                    iou = cnt / union.clamp(min=1)
                    best = int(iou.argmax())
                    if iou[best] > tau:
                        old = votes[best, S]
                        sizes[best] += int((old == 0).sum())
                        votes[best, S] = (old + 1).clamp(max=255)
                        nview[best] += 1
                        nodes.append((best, i, m, float(score[m]), int(seg[m].sum()), None)); continue
                if K_inst >= max_inst: continue
                votes[K_inst, S] = 1; sizes[K_inst] = len(S); nview[K_inst] = 1
                nodes.append((K_inst, i, m, float(score[m]), int(seg[m].sum()), None)); K_inst += 1
            if n % 10 == 0: print(f"lift view {n+1}/{len(kf)}: {K_inst} instances", flush=True)
        # finalize: threshold votes, drop weak instances
        keep, members = [], []
        for k in range(K_inst):
            mx = int(votes[k].max())
            sel = torch.nonzero(votes[k] >= max(1, int(0.3 * mx)))[:, 0]
            if len(sel) >= min_gauss and int(nview[k]) >= 2:
                keep.append(k); members.append(sel.cpu().numpy().astype(np.int32))
    print(f"instances kept {len(keep)} / {K_inst}", flush=True)
    remap = {k: j for j, k in enumerate(keep)}
    nodes = [(remap[a], *rest) for (a, *rest) in nodes if a in remap]
    np.savez_compressed(sd / "instances.npz", n=len(keep), **{f"g{j}": m for j, m in enumerate(members)})
    json.dump([dict(inst=a, view=v, mask=m, score=s, area=ar) for (a, v, m, s, ar, _) in nodes],
              open(sd / "instance_nodes.json", "w"))
