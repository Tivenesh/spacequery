"""Keep N Gaussians of a standard 3DGS binary PLY by opacity-weighted random thinning (PLY stores opacity as a logit, scales as
logs; seeded, so reruns are identical). Survivors get their scales nudged up so thinning leaves fewer holes.
Pure numpy + memmap: no GPU, flat memory (the 283 MB teatime file is never fully loaded)."""
import numpy as np

_T = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}


def _header(path):
    props, n, off = [], 0, 0
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            off += len(line)
            tok = line.decode("ascii", "replace").split()
            if tok[:1] == ["element"] and tok[1] == "vertex":
                n = int(tok[2])
            elif tok[:1] == ["property"]:
                props.append((tok[2], _T[tok[1]]))
            elif tok[:1] == ["end_header"]:
                f.seek(0)
                return f.read(off), n, np.dtype(props), off


def decimate_ply(src, dst, n_max):
    head, n, dt, off = _header(src)
    v = np.memmap(src, dtype=dt, mode="r", offset=off, shape=(n,))
    if n <= n_max:
        keep = np.arange(n)
    else:
        op = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
        # opacity-weighted random thinning: a deterministic "biggest first" pick keeps the floaters and drops the fine detail
        keep = np.sort(np.argpartition(-(op * np.random.default_rng(0).random(n)), n_max)[:n_max])
    out = np.array(v[keep])
    if len(keep) < n:
        boost = np.float32(np.log(n / len(keep)) / 6.0)     # grow each scale by (n/m)^(1/6): partial area compensation
        for k in ("scale_0", "scale_1", "scale_2"):
            out[k] += boost
    new_head = head.replace(f"element vertex {n}".encode(), f"element vertex {len(keep)}".encode())
    with open(dst, "wb") as f:
        f.write(new_head)
        out.tofile(f)
    return n, len(keep)
