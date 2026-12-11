"""Shared helpers: paths, stage timing/VRAM report, COLMAP loading."""
import json, os, time, contextlib
from pathlib import Path
import numpy as np

WORK = Path(os.environ.get("SQ_WORK", "/work"))          # = spacequery/ mounted in the container
DATA = WORK / "data"
LERF = DATA / "lerf_ovs"


def scene_dir(scene: str) -> Path:
    d = DATA / scene
    d.mkdir(parents=True, exist_ok=True)
    return d


def src_dir(scene: str) -> Path:
    """Dataset folder holding images/ and sparse/0 (LERF-OVS layout) or ingest output."""
    p = LERF / scene
    return p if p.exists() else scene_dir(scene) / "src"


@contextlib.contextmanager
def stage(scene: str, name: str):
    """Record wall time and peak VRAM (torch allocator + nvidia-smi-free) for a stage into report.json."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.time()
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**20
            peak_res = torch.cuda.max_memory_reserved() / 2**20
        else:
            peak = peak_res = 0.0
        rp = scene_dir(scene) / "report.json"
        rep = json.loads(rp.read_text()) if rp.exists() else {}
        rep[name] = {"wall_s": round(time.time() - t0, 1), "peak_vram_alloc_mib": round(peak),
                     "peak_vram_reserved_mib": round(peak_res)}
        rp.write_text(json.dumps(rep, indent=1))
        print(f"[stage {name}] {rep[name]}", flush=True)


def load_colmap(src: Path, factor: int = 1):
    """Return list of dict(name, K[3,3], w2c[4,4], W, H) and points (N,3), colors (N,3 uint8).
    Requires undistorted PINHOLE/SIMPLE_PINHOLE cameras (LERF-OVS ships these)."""
    import pycolmap
    rec = pycolmap.Reconstruction(str(src / "sparse" / "0"))
    cams = []
    for im in sorted(rec.images.values(), key=lambda i: i.name):
        c = rec.cameras[im.camera_id]
        model = c.model.name if hasattr(c.model, "name") else str(c.model)
        p = c.params
        if model == "PINHOLE":
            fx, fy, cx, cy = p
        elif model == "SIMPLE_PINHOLE":
            fx = fy = p[0]; cx, cy = p[1], p[2]
        else:
            raise RuntimeError(f"camera model {model} is distorted; undistort first")
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
        pose = im.cam_from_world() if callable(getattr(im, "cam_from_world", None)) else im.cam_from_world
        M = np.eye(4); M[:3] = pose.matrix()
        cams.append(dict(name=im.name, K=K, w2c=M, W=int(c.width), H=int(c.height)))
    pts = np.array([q.xyz for q in rec.points3D.values()], np.float32)
    col = np.array([q.color for q in rec.points3D.values()], np.uint8)
    return cams, pts, col


def scaled_K(K, s):
    K = K.copy(); K[:2] *= s; return K
