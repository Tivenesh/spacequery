"""Precompute everything the static demo needs from phase-1 outputs (no GPU, no LLM at runtime).
Usage: .venv/Scripts/python scripts/build_demo_data.py            -> app/public/demo/<scene>/{scene.json,crops/,splat_web.ply} + vocab embeddings
The PLY -> SPZ step is done by scripts/ply_to_spz.mjs (Spark's own writer, run in headless Chromium).
Query embeddings come from the same pinned SigLIP 2 text tower the API uses (sqapi.textenc), so browser relevancy == API relevancy."""
import base64, glob, json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for p in ("common", "api", "worker", "."):
    sys.path.insert(0, str(ROOT / p))
from sqcommon import config
from sqcommon.camera import home_camera
from sqapi.textenc import TextEncoder
from sqworker.plydecimate import decimate_ply
from agent.tools import TAG_VOCAB

OUT = ROOT / "app" / "public" / "demo"
SCENES = [("teatime", "Teatime", 300_000), ("figurines", "Figurines", 300_000)]
EXTRA = ["apple", "cookies", "tea cup", "stuffed bear", "sheep", "plate", "paper napkin", "glass of tea", "bag of cookies", "sugar packet",
         "rubber duck", "pink ice cream", "red toy chair", "rubik's cube", "toy elephant", "pirate hat", "green apple", "red apple", "pig doll", "porcelain hand"]
MIN_G, MIN_V = 100, 2          # same noise floor as the agent (agent/scene.py)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float16).tobytes()).decode()


def labels(scene):
    out = set()
    for f in glob.glob(str(ROOT / "data" / "lerf_ovs" / "label" / scene / "*.json")):
        out |= {o["category"].strip().lower() for o in json.load(open(f))["objects"]}
    return out


def main():
    s = config.get()
    enc = TextEncoder(s.text_model_dir, s.text_model_revision)
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for scene, title, n_max in SCENES:
        src, dst = ROOT / "data" / scene, OUT / scene
        (dst / "crops").mkdir(parents=True, exist_ok=True)
        objs = json.load(open(src / "objects.json"))["objects"]
        objs = [o for o in objs if o["n_gaussians"] >= MIN_G and o["n_views"] >= MIN_V]
        emb = np.stack([np.frombuffer(base64.b64decode(o["embedding_b64"]), dtype=np.float16) for o in objs]).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        centers = np.array([o["center"] for o in objs])
        for o in objs:                                                 # first crop only, 112 px, JPEG q80
            im = Image.open(src / o["crops"][0]).convert("RGB"); im.thumbnail((112, 112))
            im.save(dst / "crops" / f"{o['id']}.jpg", quality=80, optimize=True)
        n_in, n_out = decimate_ply(src / "splat.ply", ROOT / ".cache" / f"demo_{scene}.ply", n_max)
        vocab = sorted(set(TAG_VOCAB) | set(EXTRA) | labels(scene))
        v = enc.encode(vocab)
        lo, hi = np.percentile(centers, 2, axis=0), np.percentile(centers, 98, axis=0)
        home = home_camera(ROOT / "data" / "lerf_ovs" / scene / "sparse" / "0", centers)
        meta = {"id": scene, "name": title, "status": "ready", "n_objects": len(objs), "splat_url": f"/demo/{scene}/splat.spz",
                "bounds": {"min": lo.tolist(), "max": hi.tolist()}, "home": home, "gaussians": {"source": n_in, "shown": n_out},
                "temp": enc.temp, "neg": b64(enc.neg), "emb": b64(emb), "dim": int(emb.shape[1]),
                "objects": [{"obj_id": o["id"], "n_gaussians": o["n_gaussians"], "n_views": o["n_views"], "box_min": o["box_min"],
                             "box_max": o["box_max"], "center": o["center"], "crop": f"/demo/{scene}/crops/{o['id']}.jpg"} for o in objs],
                "vocab": vocab, "vocab_emb": b64(v), "revision": enc.revision}
        (dst / "scene.json").write_text(json.dumps(meta, separators=(",", ":")))
        index.append({"id": scene, "name": title, "n_objects": len(objs), "status": "ready"})
        print(scene, "objects", len(objs), "vocab", len(vocab), "gaussians", n_in, "->", n_out, flush=True)
    (OUT / "index.json").write_text(json.dumps(index))


if __name__ == "__main__":
    main()
