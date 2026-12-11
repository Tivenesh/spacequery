#!/bin/bash
# Copies the pinned SigLIP 2 snapshot out of the phase-1 HF cache (Linux symlinks, unreadable from Windows) into a plain dir.
# CPU-only container, no GPU. Revision must equal pipeline/sq/models.py REV.
cd "$(dirname "$0")/.."
REV=75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W):/work" --entrypoint bash spacequery:phase1 -c "
  S=/work/.cache/hf/hub/models--google--siglip2-base-patch16-224/snapshots/$REV
  D=/work/storage/models/siglip2-base-patch16-224
  mkdir -p \$D && for f in config.json preprocessor_config.json special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json model.safetensors; do cp -L \$S/\$f \$D/\$f; done
  echo $REV > \$D/REVISION"
