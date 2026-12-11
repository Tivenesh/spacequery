"""Stage 2 for user uploads (new file, phase-1 stage logic untouched): COLMAP via pycolmap, then UNDISTORT so the output has the
layout the rest of the pipeline expects (src/images + src/sparse/0 with PINHOLE cameras, as LERF-OVS ships).

sq.ingest.poses() stops after mapping, which leaves a SIMPLE_RADIAL camera that sq.common.load_colmap rejects. This module
adds the missing undistortion and picks the best of the reconstructions.

Usage: python -m sq.poses_colmap <scene>      (SQ_WORK/data/<scene>/src/images must exist; cwd or PYTHONPATH = pipeline/)
CPU only (SIFT on CPU, so it also runs where the GPU is busy). Cached: skipped when src/sparse/0/cameras.bin exists.
Not exercised against a phone video yet; see the phase-2 log for what was and was not run.
"""
import shutil, sys
from pathlib import Path
from .common import scene_dir

BAD_CAPTURE = 3        # exit code the worker maps to a non-retryable 'bad input' failure


def run(scene: str, sequential: bool = True, max_image_size: int = 1600, exhaustive_max: int = 250):
    """Features once, then matching strategies in order of cost: sequential (video frames overlap with their neighbours),
    and when that registers < 50% of the frames (fragmented models) an exhaustive pass over the same database (skips pairs already
    matched). Work dir _colmap/ is kept between attempts so a retry or a restart resumes instead of re-extracting."""
    import pycolmap
    src = scene_dir(scene) / "src"
    if (src / "sparse" / "0" / "cameras.bin").exists():
        print("poses: cached"); return
    imgs = src / "images"
    if not imgs.exists() and (src / "images_raw").exists():           # a previous run died between the two renames below
        (src / "images_raw").rename(imgs)
    work = scene_dir(scene) / "_colmap"
    work.mkdir(exist_ok=True)
    db = work / "database.db"
    n_in = len(list(imgs.glob("*")))
    if not (work / "features.done").exists():
        db.unlink(missing_ok=True)
        opts = pycolmap.SiftExtractionOptions(); opts.max_image_size = max_image_size
        pycolmap.extract_features(str(db), str(imgs), camera_mode=pycolmap.CameraMode.SINGLE, sift_options=opts, device=pycolmap.Device.cpu)
        (work / "features.done").write_text("ok")
    strategies = (["sequential"] if sequential else []) + (["exhaustive"] if n_in <= exhaustive_max else [])
    rec = None
    for strat in strategies:
        print(f"poses: matching ({strat})", flush=True)
        if strat == "sequential":
            pycolmap.match_sequential(str(db), device=pycolmap.Device.cpu)
        else:
            pycolmap.match_exhaustive(str(db), device=pycolmap.Device.cpu)
        sparse = work / f"sparse_{strat}"
        shutil.rmtree(sparse, ignore_errors=True); sparse.mkdir()
        recs = pycolmap.incremental_mapping(str(db), str(imgs), str(sparse))
        cand = max(recs.values(), key=lambda r: r.num_reg_images()) if recs else None
        print(f"poses: {strat}: {len(recs)} model(s), best registered {cand.num_reg_images() if cand else 0} / {n_in} images", flush=True)
        if cand and (rec is None or cand.num_reg_images() > rec.num_reg_images()):
            rec = cand
        if rec and rec.num_reg_images() >= max(3, 0.5 * n_in):
            break
    if not rec:
        print("poses: COLMAP could not reconstruct this capture (try more overlap / slower camera motion)"); raise SystemExit(BAD_CAPTURE)
    print(f"poses: registered {rec.num_reg_images()} / {n_in} images, {len(rec.points3D)} points")
    if rec.num_reg_images() < max(3, 0.5 * n_in):
        print(f"poses: only {rec.num_reg_images()} of {n_in} frames registered; capture is not reconstructable (try more overlap / slower camera motion)"); raise SystemExit(BAD_CAPTURE)
    sparse = work / "sparse_best"; sparse.mkdir(exist_ok=True)
    best = sparse / "best"; shutil.rmtree(best, ignore_errors=True); best.mkdir()
    shutil.rmtree(work / "undistorted", ignore_errors=True)
    rec.write(str(best))
    und = work / "undistorted"
    pycolmap.undistort_images(str(und), str(best), str(imgs))
    # COLMAP's undistorter writes sparse/*.bin directly; the pipeline wants sparse/0
    usp = und / "sparse"
    if (usp / "cameras.bin").exists():
        (usp / "0").mkdir(exist_ok=True)
        for f in list(usp.glob("*.bin")):
            shutil.move(str(f), str(usp / "0" / f.name))
    shutil.rmtree(src / "images_raw", ignore_errors=True)
    imgs.rename(src / "images_raw")
    shutil.move(str(und / "images"), str(src / "images"))
    shutil.rmtree(src / "sparse", ignore_errors=True)
    shutil.move(str(usp), str(src / "sparse"))
    shutil.rmtree(work, ignore_errors=True)
    print("poses: done (undistorted PINHOLE, src/sparse/0)")


if __name__ == "__main__":
    run(sys.argv[1])
