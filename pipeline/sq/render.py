"""Load a trained splat and render RGB/depth/arbitrary per-Gaussian values with gsplat."""
import numpy as np, torch
from gsplat import rasterization


def load_splat(path, device="cuda"):
    d = torch.load(path, map_location=device)
    return d  # means, quats, scales(log), opacities(logit), sh0, shN, sh_degree, scene_scale


def _cam(w2c, K, device):
    return (torch.as_tensor(w2c, dtype=torch.float32, device=device)[None],
            torch.as_tensor(K, dtype=torch.float32, device=device)[None])


@torch.no_grad()
def render_rgb_depth(sp, w2c, K, W, H):
    v, k = _cam(w2c, K, sp["means"].device)
    colors = torch.cat([sp["sh0"], sp["shN"]], 1)
    out, alpha, _ = rasterization(sp["means"], sp["quats"], sp["scales"].exp(), sp["opacities"].sigmoid(),
                                  colors, v, k, W, H, sh_degree=sp["sh_degree"], render_mode="RGB+ED", packed=False)
    rgb = out[0, ..., :3].clamp(0, 1)
    depth = out[0, ..., 3]
    return rgb, depth, alpha[0, ..., 0]


@torch.no_grad()
def render_values(sp, vals, w2c, K, W, H):
    """vals: (N,C) per-Gaussian values. Returns premultiplied blend (H,W,C) and alpha (H,W)."""
    v, k = _cam(w2c, K, sp["means"].device)
    out, alpha, _ = rasterization(sp["means"], sp["quats"], sp["scales"].exp(), sp["opacities"].sigmoid(),
                                  vals.float(), v, k, W, H, sh_degree=None, render_mode="RGB", packed=False)
    return out[0], alpha[0, ..., 0]
