"""Scene index loader + geometry helpers. numpy only (no torch), so it unit-tests on the host.

Reads phase 1 outputs:  data/<scene>/objects.json  (boxes, centers, fp16 SigLIP 2 embeddings, crop paths)
and the camera poses (COLMAP images.bin, shipped with LERF-OVS) to estimate the up axis and a reference view.
"""
import base64, json, struct
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
MIN_GAUSSIANS = 100     # noise floor (a priori): objects below this are SAM fragments; hidden from every tool
MIN_VIEWS = 2


def _qvec_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_colmap_cameras(path):
    """COLMAP images.bin -> list of (name, R_w2c (3x3), t_w2c (3,)). Binary layout from the COLMAP docs."""
    out = []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4)
            q = np.array(struct.unpack("<4d", f.read(32)))
            t = np.array(struct.unpack("<3d", f.read(24)))
            f.read(4)
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            npts = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * npts, 1)
            out.append((name.decode(), _qvec_to_R(q), t))
    return out


def up_and_reference_view(cams):
    """up = mean over cameras of the world direction of the camera's -y axis (COLMAP/OpenCV camera: +y is down).
    Reference view = the camera with the lexicographically first image name; its forward (+z) projected onto the
    horizontal plane defines 'left/right/front/behind'. Returns (up, forward_h, right, ref_name)."""
    ups = np.array([-R.T[:, 1] for _, R, _ in cams])
    up = ups.mean(0); up /= np.linalg.norm(up)
    name, R, _ = min(cams, key=lambda c: c[0])
    fwd = R.T[:, 2]
    fh = fwd - fwd.dot(up) * up
    fh /= np.linalg.norm(fh)
    right = np.cross(fh, up)             # facing fh with up = up: right = fh x up
    return up, fh, right, name


class Scene:
    def __init__(self, name, ids, emb, bmin, bmax, ngauss, nviews, crops, up, fwd, right, ref_name, root=None):
        self.name, self.ids = name, np.asarray(ids)
        self.emb = np.asarray(emb, dtype=np.float32)
        self.bmin, self.bmax = np.asarray(bmin, float), np.asarray(bmax, float)
        self.center = (self.bmin + self.bmax) / 2
        self.ngauss, self.nviews, self.crops = np.asarray(ngauss), np.asarray(nviews), crops
        self.up, self.fwd, self.right, self.ref_name = up, fwd, right, ref_name
        self.root = Path(root) if root else None
        self.index = {int(i): k for k, i in enumerate(self.ids)}
        # scene diameter from the central 90% of object centers (a few stray Gaussians would blow up min/max)
        lo, hi = np.percentile(self.center, 5, axis=0), np.percentile(self.center, 95, axis=0)
        self.diameter = float(np.linalg.norm(hi - lo))
        self.valid = (self.ngauss >= MIN_GAUSSIANS) & (self.nviews >= MIN_VIEWS)

    @classmethod
    def load(cls, name, data=DATA, poses=None):
        """poses: path of COLMAP images.bin. Default: the LERF-OVS layout (data/lerf_ovs/<name>/sparse/0), else the scene's own
        COLMAP output written by the poses stage (data/<name>/src/sparse/0)."""
        root = Path(data) / name
        o = json.load(open(root / "objects.json"))["objects"]
        if poses is None:
            poses = next((p for p in (Path(data) / "lerf_ovs" / name / "sparse/0/images.bin", root / "src/sparse/0/images.bin") if p.exists()), None)
            if poses is None:
                raise FileNotFoundError(f"no COLMAP poses for scene {name!r}")
        emb = np.stack([np.frombuffer(base64.b64decode(x["embedding_b64"]), dtype=np.float16) for x in o]).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        up, fwd, right, ref = up_and_reference_view(read_colmap_cameras(poses))
        return cls(name, [x["id"] for x in o], emb, [x["box_min"] for x in o], [x["box_max"] for x in o],
                   [x["n_gaussians"] for x in o], [x["n_views"] for x in o], [x["crops"] for x in o], up, fwd, right, ref, root)

    # ---- geometry -------------------------------------------------------------------------------------------
    def k(self, oid):
        return self.index[int(oid)]

    def size(self, k):
        return self.bmax[k] - self.bmin[k]

    def vertical(self, k):
        """(bottom, top) of box k along the up axis (box corners projected)."""
        c = np.array([[x, y, z] for x in (self.bmin[k][0], self.bmax[k][0]) for y in (self.bmin[k][1], self.bmax[k][1])
                      for z in (self.bmin[k][2], self.bmax[k][2])]) @ self.up
        return float(c.min()), float(c.max())

    def box_gap(self, a, b):
        """Euclidean distance between the two axis-aligned boxes (0 if they touch/overlap)."""
        d = np.maximum(0, np.maximum(self.bmin[a] - self.bmax[b], self.bmin[b] - self.bmax[a]))
        return float(np.linalg.norm(d))

    def inter_vol(self, a, b):
        d = np.minimum(self.bmax[a], self.bmax[b]) - np.maximum(self.bmin[a], self.bmin[b])
        return float(np.prod(np.maximum(0, d)))

    def vol(self, k):
        return float(np.prod(np.maximum(1e-9, self.size(k))))
