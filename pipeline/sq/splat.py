"""Stage 3: train a 3D Gaussian splat with gsplat (pinned) from COLMAP poses. Own compact trainer
modeled on gsplat's examples/simple_trainer.py (DefaultStrategy, L1+SSIM, SH degree 3)."""
import math, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
from plyfile import PlyData, PlyElement
from .common import src_dir, scene_dir, load_colmap, scaled_K, stage

C0 = 0.28209479177387814


def _ssim(a, b, win=11, sigma=1.5):
    # a,b: (1,3,H,W)
    g = torch.arange(win, device=a.device, dtype=a.dtype) - win // 2
    g = torch.exp(-g ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    k = (g[:, None] * g[None, :]).expand(3, 1, win, win)
    f = lambda x: F.conv2d(x, k, padding=win // 2, groups=3)
    mu1, mu2 = f(a), f(b)
    s11, s22, s12 = f(a * a) - mu1 ** 2, f(b * b) - mu2 ** 2, f(a * b) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))).mean()


def train(scene, steps=10000, factor=1, sh_degree=3, seed=0):
    dev = "cuda"
    torch.manual_seed(seed); np.random.seed(seed)
    src = src_dir(scene); out = scene_dir(scene)
    cams, pts, col = load_colmap(src)
    imgs = []
    for c in cams:
        im = Image.open(src / "images" / c["name"]).convert("RGB")
        if factor > 1:
            im = im.resize((c["W"] // factor, c["H"] // factor), Image.LANCZOS)
        imgs.append(torch.from_numpy(np.asarray(im).copy()))  # uint8 HWC on CPU
    H, W = imgs[0].shape[:2]
    Ks = [torch.tensor(scaled_K(c["K"], 1.0 / factor) * 1.0, dtype=torch.float32) for c in cams]
    for K in Ks: K[2, 2] = 1.0
    Ks = torch.stack(Ks)
    V = torch.tensor(np.stack([c["w2c"] for c in cams]), dtype=torch.float32)
    centers = (-V[:, :3, :3].transpose(1, 2) @ V[:, :3, 3:4])[..., 0].numpy()
    scene_scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)
    print(f"{len(cams)} views {W}x{H}, {len(pts)} init points, scene_scale {scene_scale:.3f}", flush=True)

    dist = cKDTree(pts).query(pts, k=4)[0][:, 1:].mean(1)
    scales = torch.log(torch.from_numpy(np.maximum(dist, 1e-7)).float())[:, None].repeat(1, 3)
    n = len(pts)
    nsh = (sh_degree + 1) ** 2 - 1
    sh0 = ((torch.from_numpy(col).float() / 255 - 0.5) / C0)[:, None, :]
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.from_numpy(pts).float()),
        "scales": torch.nn.Parameter(scales),
        "quats": torch.nn.Parameter(F.normalize(torch.randn(n, 4), dim=-1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), 0.1))),
        "sh0": torch.nn.Parameter(sh0),
        "shN": torch.nn.Parameter(torch.zeros(n, nsh, 3)),
    }).to(dev)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in lrs}
    sc = steps / 30000.0
    strat = DefaultStrategy(verbose=False, refine_start_iter=int(500 * sc * 3), refine_stop_iter=int(15000 * sc),
                            reset_every=int(3000 * sc), refine_every=100)
    strat.check_sanity(params, opts)
    state = strat.initialize_state(scene_scale=scene_scale)
    with stage(scene, "splat"):
        for step in range(steps):
            i = np.random.randint(len(cams))
            gt = imgs[i].to(dev).float()[None] / 255.0
            for g in opts["means"].param_groups:
                g["lr"] = lrs["means"] * (0.01 ** (step / steps))
            sh_d = min(step // 1000, sh_degree)
            colors = torch.cat([params["sh0"], params["shN"]], 1)
            rend, alpha, info = rasterization(params["means"], F.normalize(params["quats"], dim=-1),
                                              params["scales"].exp(), params["opacities"].sigmoid(), colors,
                                              V[i:i + 1].to(dev), Ks[i:i + 1].to(dev), W, H,
                                              sh_degree=sh_d, packed=False, absgrad=False)
            strat.step_pre_backward(params, opts, state, step, info)
            rend = rend.clamp(0, 1)
            l1 = (rend - gt).abs().mean()
            ssim = _ssim(rend.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2))
            loss = 0.8 * l1 + 0.2 * (1 - ssim)
            loss.backward()
            for o in opts.values(): o.step(); o.zero_grad(set_to_none=True)
            strat.step_post_backward(params, opts, state, step, info, packed=False)
            if step % 500 == 0 or step == steps - 1:
                psnr = -10 * math.log10(max(((rend - gt) ** 2).mean().item(), 1e-10))
                print(f"step {step} loss {loss.item():.4f} psnr {psnr:.2f} n={len(params['means'])}", flush=True)
    sd = {k: v.detach() for k, v in params.items()}
    sd["quats"] = F.normalize(sd["quats"], dim=-1)
    sd["sh_degree"] = sh_degree; sd["scene_scale"] = scene_scale
    torch.save(sd, out / "splat.pt")
    # held-out-free sanity: mean PSNR over 20 training views
    ps = []
    with torch.no_grad():
        for i in range(0, len(cams), max(1, len(cams) // 20)):
            rend, _, _ = rasterization(sd["means"], sd["quats"], sd["scales"].exp(), sd["opacities"].sigmoid(),
                                       torch.cat([sd["sh0"], sd["shN"]], 1), V[i:i + 1].to(dev), Ks[i:i + 1].to(dev),
                                       W, H, sh_degree=sh_degree)
            gt = imgs[i].to(dev).float()[None] / 255.0
            ps.append(-10 * math.log10(((rend.clamp(0, 1) - gt) ** 2).mean().item()))
    print(f"train-view PSNR (20 views): {np.mean(ps):.2f}  gaussians: {len(sd['means'])}")
    (out / "splat_metrics.txt").write_text(f"train_psnr_20views {np.mean(ps):.2f}\ngaussians {len(sd['means'])}\nsteps {steps}\nfactor {factor}\n")
    save_ply(sd, out / "splat.ply")


def save_ply(sd, path):
    m = sd["means"].cpu().numpy(); n = len(m)
    f_dc = sd["sh0"].cpu().numpy().reshape(n, 3)
    f_rest = sd["shN"].cpu().transpose(1, 2).reshape(n, -1).numpy()  # 3DGS layout: channel-major
    op = sd["opacities"].cpu().numpy()[:, None]
    sc = sd["scales"].cpu().numpy(); q = sd["quats"].cpu().numpy()
    names = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + \
            [f"f_rest_{i}" for i in range(f_rest.shape[1])] + ["opacity"] + [f"scale_{i}" for i in range(3)] + \
            [f"rot_{i}" for i in range(4)]
    arr = np.concatenate([m, np.zeros_like(m), f_dc, f_rest, op, sc, q], 1).astype(np.float32)
    el = np.empty(n, dtype=[(k, "f4") for k in names])
    for j, k in enumerate(names): el[k] = arr[:, j]
    PlyData([PlyElement.describe(el, "vertex")]).write(str(path))
