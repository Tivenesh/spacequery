"""Stage 4: SAM 2.1 automatic masks on keyframes (image mode). Instance consistency across views is
established in stage 5 by Gaussian overlap, not by video propagation (documented limitation)."""
import numpy as np, torch
from PIL import Image
from .common import src_dir, scene_dir, load_colmap, stage
from .models import hf_file

SAM = {"small": ("facebook/sam2.1-hiera-small", "sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
       "base_plus": ("facebook/sam2.1-hiera-base-plus", "sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml")}


def keyframes(n, max_kf):
    stride = max(1, int(np.ceil(n / max_kf)))
    return list(range(0, n, stride))


def run(scene, size="small", max_kf=100, extra=()):
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    src = src_dir(scene); out = scene_dir(scene) / "masks"; out.mkdir(exist_ok=True)
    cams, _, _ = load_colmap(src)
    kf = sorted(set(keyframes(len(cams), max_kf)) | set(extra))
    repo, ck, cfg = SAM[size]
    ckpt = hf_file(repo, ck)
    model = build_sam2(cfg, ckpt, device="cuda", apply_postprocessing=False)
    gen = SAM2AutomaticMaskGenerator(model, points_per_side=32, points_per_batch=64, pred_iou_thresh=0.80,
                                     stability_score_thresh=0.92, box_nms_thresh=0.7, min_mask_region_area=200,
                                     multimask_output=True)
    with stage(scene, "masks"):
        for n, i in enumerate(kf):
            f = out / f"{i:05d}.npz"
            if f.exists(): continue
            img = np.asarray(Image.open(src / "images" / cams[i]["name"]).convert("RGB"))
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                ms = gen.generate(img)
            ms = [m for m in ms if m["area"] < 0.85 * img.shape[0] * img.shape[1]]
            seg = np.stack([m["segmentation"] for m in ms]) if ms else np.zeros((0,) + img.shape[:2], bool)
            np.savez_compressed(f, packed=np.packbits(seg.reshape(len(ms), -1), axis=1), shape=np.array(img.shape[:2]),
                                score=np.array([m["predicted_iou"] * m["stability_score"] for m in ms], np.float32))
            if n % 10 == 0: print(f"masks {n+1}/{len(kf)} view {i}: {len(ms)} masks", flush=True)
    (scene_dir(scene) / "keyframes.txt").write_text("\n".join(map(str, kf)))


def load_masks(path):
    d = np.load(path)
    H, W = d["shape"]
    n = d["packed"].shape[0]
    seg = np.unpackbits(d["packed"], axis=1, count=H * W).reshape(n, H, W).astype(bool)
    return seg, d["score"]
