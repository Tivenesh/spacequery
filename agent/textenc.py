"""SigLIP 2 text tower (same pinned model/revision as phase 1), CPU by default so the GPU stays free for the LLM.
Only the text weights are loaded (Siglip2TextModel); temperature = exp(logit_scale) read from the checkpoint."""
import sys
from pathlib import Path
import numpy as np

REPO = "google/siglip2-base-patch16-224"


class TextEncoder:
    def __init__(self, device="cpu"):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
        import torch
        from sq.models import hf_snapshot          # pinned revision + retrying download
        from transformers import AutoProcessor, Siglip2TextModel
        from safetensors import safe_open
        path = hf_snapshot(REPO, allow_patterns=["*.json", "*.safetensors", "*.model"])
        self.torch, self.dev = torch, device
        self.model = Siglip2TextModel.from_pretrained(path, torch_dtype=torch.float32).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(path)
        with safe_open(str(next(Path(path).glob("*.safetensors"))), "pt") as f:
            self.temp = float(f.get_tensor("logit_scale").exp())
        self._cache = {}

    def texts(self, strs):
        miss = [s for s in dict.fromkeys(strs) if s not in self._cache]
        if miss:
            with self.torch.no_grad():
                t = self.proc(text=[s.lower() for s in miss], padding="max_length", max_length=64, return_tensors="pt").to(self.dev)
                f = self.model(input_ids=t["input_ids"]).pooler_output
                f = self.torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()
            self._cache.update(zip(miss, f))
        return np.stack([self._cache[s] for s in strs])
