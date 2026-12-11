"""A good first camera for the web viewer, taken from the capture itself: the registered COLMAP camera closest to the centroid
of all camera centres (a typical, central vantage), looking along its own optical axis at the median depth of the objects.
Pure numpy: parses COLMAP's images.bin directly (no pycolmap needed in the API/worker image)."""
import struct
from pathlib import Path
import numpy as np


def read_images_bin(path):
    out = []
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            _id, qw, qx, qy, qz, tx, ty, tz, _cam = struct.unpack("<I4d3dI", f.read(64))
            while f.read(1) != b"\x00":
                pass                                         # image name
            (n2d,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * n2d, 1)                              # skip 2D points
            out.append((np.array([qw, qx, qy, qz]), np.array([tx, ty, tz])))
    return out


def _R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def home_camera(sparse_dir: Path, centers: np.ndarray):
    """Returns {position, target, up} in the splat's (COLMAP) coordinates, or None if no usable poses."""
    p = Path(sparse_dir) / "images.bin"
    if not p.exists():
        return None
    ims = read_images_bin(p)
    if not ims:
        return None
    Rs = [_R(q) for q, _ in ims]
    C = np.stack([-R.T @ t for R, (_, t) in zip(Rs, ims)])
    i = int(np.argmin(np.linalg.norm(C - C.mean(0), axis=1)))
    R, c = Rs[i], C[i]
    fwd, up = R.T @ np.array([0, 0, 1.0]), -(R.T @ np.array([0, 1.0, 0]))
    depth = (np.asarray(centers) - c) @ fwd
    d = float(np.median(depth[depth > 0.05])) if (depth > 0.05).any() else 1.0
    return {"position": c.tolist(), "target": (c + fwd * d).tolist(), "up": up.tolist(), "from_camera": i}
