"""Stage 6: per-instance embeddings = mean of normalized embeddings of masked crops from the top views."""
import json, numpy as np, torch
from PIL import Image
from .common import src_dir, scene_dir, load_colmap, stage
from .masks import load_masks
from .encoders import Encoder


def crop_masked(img, mask, margin=0.1, size_min=24):
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = int((y1 - y0) * margin) + 2, int((x1 - x0) * margin) + 2
    y0, y1, x0, x1 = max(0, y0 - my), min(img.shape[0], y1 + my), max(0, x0 - mx), min(img.shape[1], x1 + mx)
    c = img[y0:y1, x0:x1].copy(); m = mask[y0:y1, x0:x1]
    c[~m] = (np.array([0.5, 0.5, 0.5]) * 255).astype(np.uint8)        # neutral grey background
    h, w = c.shape[:2]; s = max(h, w)
    sq = np.full((s, s, 3), 127, np.uint8); sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = c
    return Image.fromarray(sq)


def crop_context(img, mask, margin):
    """Unmasked box crop around the mask, expanded by `margin` x box size per side (OpenMask3D-style context level)."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = int((y1 - y0) * margin) + 2, int((x1 - x0) * margin) + 2
    c = img[max(0, y0 - my):min(img.shape[0], y1 + my), max(0, x0 - mx):min(img.shape[1], x1 + mx)]
    h, w = c.shape[:2]; s = max(h, w)
    sq = np.full((s, s, 3), 127, np.uint8); sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = c
    return Image.fromarray(sq)


def run(scene, model="siglip2", topk=5, save_crops=True, variant=""):
    """variant "" = one masked crop per view. variant "ctx" = mean of 3 fixed levels per view:
    masked tight crop, unmasked crop with +50% context, unmasked crop with +100% context (levels fixed a priori)."""
    sd = scene_dir(scene); src = src_dir(scene)
    cams, _, _ = load_colmap(src)
    nodes = json.load(open(sd / "instance_nodes.json"))
    by = {}
    for nd in nodes: by.setdefault(nd["inst"], []).append(nd)
    enc = Encoder(model)
    cache = {}
    emb = {}
    crops_dir = sd / "crops"; crops_dir.mkdir(exist_ok=True)
    with stage(scene, f"embed_{model}{variant and '_' + variant}"):
        # top-k nodes per instance by score * sqrt(area)
        pick = {k: sorted(v, key=lambda n: -n["score"] * np.sqrt(n["area"]))[:topk] for k, v in by.items()}
        views = sorted({n["view"] for v in pick.values() for n in v})
        acc = {}
        for vi in views:                                   # encode per view so crops never pile up in RAM
            seg, _ = load_masks(sd / "masks" / f"{vi:05d}.npz")
            img = np.asarray(Image.open(src / "images" / cams[vi]["name"]).convert("RGB"))
            ks, crops = [], []
            for k, v in pick.items():
                for n in v:
                    if n["view"] != vi: continue
                    mk = seg[n["mask"]]
                    cs = [crop_masked(img, mk)]
                    if variant == "ctx":
                        cs += [crop_context(img, mk, 0.5), crop_context(img, mk, 1.0)]
                    if save_crops and model == "siglip2" and not variant and sum(1 for q in ks if q == k) == 0 and len(acc.get(k, [])) < 3:
                        cs[0].save(crops_dir / f"inst{k:04d}_{len(acc.get(k, []))}.jpg", quality=90)
                    ks += [k] * len(cs); crops += cs
            if crops:
                f = enc.images(crops)
                for k, e in zip(ks, f): acc.setdefault(k, []).append(e)
            del seg, crops
        for k, es in acc.items():
            f = torch.stack(es).mean(0)
            emb[k] = (f / f.norm()).cpu().numpy()
    ids = sorted(emb)
    np.savez(sd / f"embeddings_{model}{variant and '_' + variant}.npz", ids=np.array(ids), emb=np.stack([emb[k] for k in ids]).astype(np.float32))
    print(f"embedded {len(ids)} instances with {model}")
