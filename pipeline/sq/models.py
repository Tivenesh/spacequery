"""Pinned model revisions + retrying download helpers (flaky network)."""
import time
from huggingface_hub import hf_hub_download, snapshot_download

REV = {
    "facebook/sam2.1-hiera-small": "ee5bba1d82bb8749febdf90f45e84b687142ba03",
    "facebook/sam2.1-hiera-base-plus": "b7320756a13354e7530a63935656d35b2f91a290",
    "google/siglip2-base-patch16-224": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
    "google/siglip2-so400m-patch14-384": "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
    "laion/CLIP-ViT-B-16-laion2B-s34B-b88K": "7288da5a0d6f0b51c4a2b27c624837a9236d0112",
}


def retry(fn, tries=12, wait=5):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # network resets
            print(f"retry {i+1}/{tries}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(wait)
    raise RuntimeError("download failed after retries")


def hf_file(repo, filename):
    return retry(lambda: hf_hub_download(repo, filename, revision=REV[repo]))


def hf_snapshot(repo, **kw):
    return retry(lambda: snapshot_download(repo, revision=REV[repo], **kw))
