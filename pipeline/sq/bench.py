"""LERF-OVS benchmark, mirroring LangSplat eval/evaluate_iou_loc.py (commit d70edb86, vendored in
vendor/langsplat_eval/). Differences (documented in benchmarks/results.md): the relevancy map comes from rendering
per-object relevancy through the splat (single level, n_head=1) instead of 3 decoded CLIP feature levels.
Everything after the relevancy map (30x30 mean filter + 0.5 blend, min-max norm, thresh 0.4, 7x7 majority smooth,
IoU against GT polygons; localization = argmax of smoothed map inside any GT bbox) is the same arithmetic."""
import glob, json, os, time
from collections import defaultdict
import cv2, numpy as np, torch
from .common import LERF, src_dir, scene_dir, load_colmap, stage, WORK
from .query import Index


def polygon_to_mask(img_shape, points_list):                 # utils.py polygon_to_mask
    mask = np.zeros(img_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(points_list, dtype=np.int32)], 1)
    return mask


def stack_mask(a, b):                                        # utils.py stack_mask
    m = a.copy(); m[b != 0] = 1; return m


def smooth(mask):
    """Vectorised utils.py smooth(): 7x7 majority vote with LangSplat's exact window bounds
    rows [max(0,i-3), min(i+4,h-1)), cols likewise; ties -> 0 (np.argmax(np.bincount))."""
    h, w = mask.shape
    m = mask.astype(np.int64)
    ii = np.pad(m, ((1, 0), (1, 0))).cumsum(0).cumsum(1)    # integral image
    out = np.zeros_like(mask)
    r0 = np.maximum(0, np.arange(h) - 3); r1 = np.minimum(np.arange(h) + 4, h - 1)
    c0 = np.maximum(0, np.arange(w) - 3); c1 = np.minimum(np.arange(w) + 4, w - 1)
    ones = ii[r1][:, c1] - ii[r0][:, c1] - ii[r1][:, c0] + ii[r0][:, c0]
    area = (r1 - r0)[:, None] * (c1 - c0)[None, :]
    return (ones > (area - ones)).astype(mask.dtype)         # count1 > count0


def smooth_reference(mask):                                   # verbatim LangSplat (slow), for the unit check
    h, w = mask.shape[:2]; im = mask.copy(); s = 3
    for i in range(h):
        for j in range(w):
            sq = mask[max(0, i - s):min(i + s + 1, h - 1), max(0, j - s):min(j + s + 1, w - 1)]
            im[i, j] = np.argmax(np.bincount(sq.reshape(-1)))
    return im


def load_gt(scene):
    """eval_gt_lerfdata: per frame, per label -> {'bboxes', 'mask'}."""
    gt = {}
    for js in sorted(glob.glob(str(LERF / "label" / scene / "frame_*.json"))):
        d = json.load(open(js)); h, w = d["info"]["height"], d["info"]["width"]
        ann = defaultdict(dict)
        for o in d["objects"]:
            lab = o["category"]; box = np.asarray(o["bbox"]).reshape(-1)
            mask = polygon_to_mask((h, w), o["segmentation"])
            if ann[lab].get("mask") is not None:
                mask = stack_mask(ann[lab]["mask"], mask)
                ann[lab]["bboxes"] = np.concatenate([ann[lab]["bboxes"].reshape(-1, 4), box.reshape(-1, 4)], 0)
            else:
                ann[lab]["bboxes"] = box
            ann[lab]["mask"] = mask
        gt[d["info"]["name"]] = dict(ann)
    return gt


KERNEL = np.ones((30, 30)) / 900.0


def iou_one(rel, mask_gt, thresh):
    """activate_stream() for one head: blend with 30x30 mean filter, min-max, trunc, smooth, IoU."""
    avg = cv2.filter2D(rel, -1, KERNEL)
    v = 0.5 * (avg + rel)
    out = v - v.min(); out = out / (out.max() + 1e-9); out = out * 2.0 - 1.0; out = np.clip(out, 0, 1)
    pred = smooth((out > thresh).astype(np.uint8))
    inter = np.sum(np.logical_and(mask_gt, pred)); union = np.sum(np.logical_or(mask_gt, pred))
    return inter / union, pred, v


def loc_one(rel, boxes):
    """lerf_localization() for one head: argmax of the smoothed map inside any GT box."""
    avg = cv2.filter2D(rel, -1, KERNEL)
    ys, xs = np.nonzero(avg == avg.max())
    for (x1, y1, x2, y2) in boxes.reshape(-1, 4):
        xmin, xmax, ymin, ymax = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
        if np.any((xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax)):
            return 1, (xs[0], ys[0])
    return 0, (xs[0], ys[0])


def run(scene, model="siglip2", thresh=0.4, vis=True, tag=None):
    tag = tag or model
    src = src_dir(scene)
    cams, _, _ = load_colmap(src)
    byname = {c["name"]: c for c in cams}
    gt = load_gt(scene)
    idx = Index(scene, model)
    rows = []
    outdir = WORK / "benchmarks" / "renders" / scene / tag
    outdir.mkdir(parents=True, exist_ok=True)
    with stage(scene, f"bench_{tag}"):
        for fname, ann in gt.items():
            c = byname[fname]; W, H = c["W"], c["H"]
            h, w = next(iter(ann.values()))["mask"].shape
            assert (h, w) == (H, W), (fname, (h, w), (H, W))
            labels = list(ann.keys())
            w2c = torch.tensor(c["w2c"], dtype=torch.float32, device="cuda"); K = torch.tensor(c["K"], dtype=torch.float32, device="cuda")
            maps = idx.relevancy_maps(labels, w2c, K, W, H).cpu().numpy().astype(np.float32)
            rgb = None
            for k, lab in enumerate(labels):
                rel = maps[k]
                iou, pred, v = iou_one(rel, ann[lab]["mask"], thresh)
                hit, pt = loc_one(rel, ann[lab]["bboxes"])
                top, ranked = idx.query(lab)
                rows.append(dict(scene=scene, frame=fname, query=lab, iou=float(iou), loc=int(hit),
                                 top_obj=top, top_rel=ranked[0][1]))
                if vis:
                    if rgb is None:
                        import PIL.Image as I
                        rgb = np.asarray(I.open(src / "images" / fname).convert("RGB"))
                    save_vis(outdir / f"{fname[:-4]}_{lab.replace(' ', '_')}.jpg", rgb, ann[lab], pred, v, pt, iou, hit, lab)
    return rows


def save_vis(path, rgb, ann, pred, v, pt, iou, hit, lab):
    gtm = ann["mask"].astype(bool)
    a = rgb.copy(); cnt, _ = cv2.findContours(gtm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(a, cnt, -1, (0, 255, 0), 3)                       # GT = green outline
    b = rgb.copy().astype(np.float32); b[pred > 0] = 0.5 * b[pred > 0] + 0.5 * np.array([255, 0, 0])   # pred = red
    b = b.astype(np.uint8); cv2.drawContours(b, cnt, -1, (0, 255, 0), 2)
    n = (v - v.min()) / (v.max() - v.min() + 1e-9)
    hm = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1].copy()
    cv2.circle(hm, (int(pt[0]), int(pt[1])), 10, (255, 255, 255), 3)
    for im, t in ((a, f"GT: {lab}"), (hm, f"relevancy  loc={'HIT' if hit else 'miss'}"), (b, f"pred (red) IoU={iou:.2f}")):
        cv2.putText(im, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.imwrite(str(path), np.concatenate([a, hm, b], 1)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


def summarize(rows):
    out = {}
    for s in sorted({r["scene"] for r in rows}):
        rs = [r for r in rows if r["scene"] == s]
        out[s] = dict(n_queries=len(rs), miou=100 * float(np.mean([r["iou"] for r in rs])),
                      loc_acc=100 * float(np.mean([r["loc"] for r in rs])))
    return out
