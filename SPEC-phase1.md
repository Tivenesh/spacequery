# SpaceQuery, phase 1: video or images in, searchable 3D objects out, benchmarked

Product goal: phone video of a room goes in. Out come a 3D Gaussian splat plus a list of 3D objects, each with an id, Gaussian membership, 3D box, open-vocabulary embedding and source-photo crops. Later phases add the queue, the agent and the UI on top. Phase 1 must produce **measured accuracy on a public benchmark**, compared with published numbers. That is what makes this senior work.

## Hard constraints
- Everything runs in a **Linux CUDA Docker image**: `spacequery/pipeline/Dockerfile`. The same image runs locally (Docker Desktop with `--gpus all`; already verified: the RTX 5060 Laptop, sm_120, 8 GB VRAM, is visible) and later on Modal. Build for `TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0"`, which covers A10G, L4 and the local GPU. Base on an official PyTorch/CUDA ≥ 12.8 devel image (Blackwell needs CUDA 12.8+).
- The local Docker VM has about **3.8 GB RAM and 4 CPUs**, with 8 GB VRAM. Design for it: downscale images (e.g. a 1/2 or 1/4 factor as the LERF-OVS configs use), stream frames, and avoid holding all images in RAM. If RAM truly blocks a step, stop and report the exact need. Do NOT edit `.wslconfig` or any system settings.
- Work only under `C:\BuildUrWeb\SuperSplat-AI\spacequery\`. No paid services, no cloud accounts, no deploy, no git push.
- Pin every dependency version and model revision. Reproducible single commands.
- The network to Hugging Face and Docker Hub is flaky (connection resets). Use bounded retries, and resume downloads where possible.

## Pipeline stages (each a CLI step with cached outputs under `spacequery/data/<scene>/`)
1. **ingest**: video → frames (ffmpeg, sharpness-filtered, about 150–300 frames), or an image folder as-is.
2. **poses**: COLMAP via `pycolmap` (sequential matching for video). Skip if the dataset ships poses (LERF-OVS does).
3. **splat**: `gsplat` training (pinned version, its simple_trainer or equivalent), about 7k–15k steps, fitting 8 GB.
4. **masks**: SAM 2 (pinned checkpoint, small/base-plus to fit VRAM) on keyframes. Prefer SAM 2 video propagation, so instance ids stay consistent across frames.
5. **lift**: assign Gaussians to 2D instances. A training-free method you can explain in one paragraph: for each view, project Gaussian centers, check visibility against the rendered depth, and vote mask ids. Then merge instances across views by Gaussian overlap. Document the method and its limits.
6. **embed**: SigLIP 2 (pinned; for example `google/siglip2-base-patch16-224` or so400m if VRAM allows) image embeddings of each object's masked crops from its top views, averaged. Text embeddings come from the same model. Keep CLIP ViT-B/16 as a switchable baseline for ablation.
7. **export**: `objects.json` (id, gaussian indices or a mask file, box min/max/center, embedding b64, top crops) plus the trained splat `.ply`, and a per-stage timing and VRAM report.

## Query
Rank objects by text–image similarity (with a LERF-style canonical-phrase relevancy as an option). Return the top object, or "none" below a threshold. Also produce a **render of the selected object's Gaussians as a 2D mask** in any camera. The benchmark needs that.

## Benchmark (the core deliverable)
- **LERF-OVS** (released with LangSplat: figurines, ramen, teatime, waldo_kitchen; images + COLMAP + GT masks for text queries on test views). Find the official download from the LangSplat GitHub README and record its URL and checksum.
- Metrics, as in LangSplat: **mIoU** of the predicted 2D mask vs GT per query per test view, and **localization accuracy** (the predicted object's highest-relevancy point falls inside the GT mask). Implement exactly as their eval code does, reading it from their repo, and cite the file.
- Report a table: ours (SigLIP 2) vs ours (CLIP ablation) vs the published LERF, LangSplat and others numbers, quoted from the papers with citations. Do not fabricate baselines; if unsure, mark them unverified.
- Also report wall time per stage and peak VRAM.
- Start with ONE scene end to end (figurines or teatime), show the numbers, and then extend to all four.

## Evidence
`spacequery/benchmarks/results.md` + `.json`, renders of predicted vs GT masks for a few queries (LOOK at them), and logs. Be honest about failures.

## Out of scope for phase 1
The web UI, queue, agent and Modal. Mention anything that blocks you instead of working around it unsafely.
