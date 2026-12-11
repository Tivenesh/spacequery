"""Stage 1 (video -> sharp frames) and stage 2 (COLMAP via pycolmap, sequential matching). LERF-OVS ships poses, so
for it both stages are skipped (src_dir() points at the dataset). Not exercised by the benchmark."""
import subprocess, numpy as np, cv2
from pathlib import Path
from .common import scene_dir


def run(scene, video, target=200):
    out = scene_dir(scene) / "src" / "images"; out.mkdir(parents=True, exist_ok=True)
    tmp = scene_dir(scene) / "_all"; tmp.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-i", video, "-vf", "fps=10,scale=-2:min(ih\\,1080)", "-q:v", "2", str(tmp / "%05d.jpg")], check=True)
    fs = sorted(tmp.glob("*.jpg"))
    sharp = [cv2.Laplacian(cv2.imread(str(f), 0), cv2.CV_64F).var() for f in fs]
    stride = max(1, len(fs) // target)
    keep = []
    for i in range(0, len(fs), stride):                      # best of each window of `stride` frames
        w = range(i, min(i + stride, len(fs)))
        keep.append(max(w, key=lambda j: sharp[j]))
    for n, j in enumerate(keep):
        (out / f"frame_{n+1:05d}.jpg").write_bytes(fs[j].read_bytes())
    print(f"ingest: {len(fs)} decoded -> {len(keep)} sharp frames")


def poses(scene):
    import pycolmap
    d = scene_dir(scene) / "src"; db = d / "database.db"
    pycolmap.extract_features(db, d / "images", camera_mode=pycolmap.CameraMode.SINGLE)
    pycolmap.match_sequential(db)
    (d / "sparse").mkdir(exist_ok=True)
    recs = pycolmap.incremental_mapping(db, d / "images", d / "sparse")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    (d / "sparse" / "0").mkdir(exist_ok=True)
    rec.write(str(d / "sparse" / "0"))
    print("poses: registered", rec.num_reg_images())
