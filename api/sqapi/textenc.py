"""SigLIP 2 text tower on CPU. Same checkpoint + revision as phase 1 (pipeline/sq/models.py REV), same preprocessing as
pipeline/sq/encoders.py: lowercase, pad to max_length 64, L2-normalise. Only the text weights are instantiated
(Siglip2TextModel, 282 M params), the vision tower is never loaded."""
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

NEGATIVES = ("object", "things", "stuff", "texture")      # LERF canonical phrases, as in pipeline/sq/query.py


class TextEncoder:
    def __init__(self, model_dir: Path, expected_revision: str):
        try:
            import pyarrow  # noqa: F401  Windows: importing pyarrow after torch can access-violate (pandas pulls it in via transformers)
        except ImportError:
            pass
        import torch
        from safetensors import safe_open
        from transformers import AutoTokenizer, Siglip2TextModel
        rev_file = Path(model_dir) / "REVISION"
        rev = rev_file.read_text().strip() if rev_file.exists() else None
        if rev != expected_revision:
            raise RuntimeError(f"text model revision {rev!r} != pinned {expected_revision!r} (see scripts/export_text_model.sh)")
        self.torch = torch
        torch.set_num_threads(2)
        self.revision = rev
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = Siglip2TextModel.from_pretrained(str(model_dir), torch_dtype=torch.float32).eval()
        with safe_open(str(Path(model_dir) / "model.safetensors"), "pt") as f:
            self.temp = float(f.get_tensor("logit_scale").exp())        # model's learned scale: the relevancy temperature
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.neg = self.encode(list(NEGATIVES))

    def _encode_uncached(self, strs):
        t = self.tok([s.lower() for s in strs], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        with self._lock, self.torch.no_grad():
            f = self.model(input_ids=t["input_ids"]).pooler_output
        return self.torch.nn.functional.normalize(f.float(), dim=-1).numpy()

    def encode(self, strs):
        out, todo = {}, []
        for s in strs:
            k = s.strip().lower()
            if k in self._cache:
                self._cache.move_to_end(k); out[k] = self._cache[k]
            elif k not in todo:
                todo.append(k)
        if todo:
            for k, v in zip(todo, self._encode_uncached(todo)):
                out[k] = v; self._cache[k] = v
            while len(self._cache) > 512:
                self._cache.popitem(last=False)
        return np.stack([out[s.strip().lower()] for s in strs])


def relevancy(pos_cos: float, neg_cos, temp: float) -> float:
    """LERF relevancy: min over canonical negatives of softmax(T*[pos, neg])[0]; computed in float64 (no saturation to 1.0)."""
    d = temp * (np.asarray(neg_cos, np.float64) - pos_cos)
    return float((1.0 / (1.0 + np.exp(np.clip(d, -700, 700)))).min())
