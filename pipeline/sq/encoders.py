"""Image/text encoders: SigLIP 2 (default) and OpenCLIP ViT-B/16 laion2b (LangSplat's CLIP, ablation)."""
import numpy as np, torch
from PIL import Image
from .models import REV, hf_snapshot, hf_file

SIGLIP = {"siglip2": "google/siglip2-base-patch16-224", "siglip2-so400m": "google/siglip2-so400m-patch14-384"}


class Encoder:
    def __init__(self, name="siglip2", device="cuda"):
        self.name, self.dev = name, device
        if name in SIGLIP:
            from transformers import AutoModel, AutoProcessor
            path = hf_snapshot(SIGLIP[name], allow_patterns=["*.json", "*.safetensors", "*.model"])
            self.model = AutoModel.from_pretrained(path, torch_dtype=torch.float16).to(device).eval()
            self.proc = AutoProcessor.from_pretrained(path)
            self.temp = float(self.model.logit_scale.exp())      # a-priori: model's own learned scale
            self.kind = "siglip"
        elif name == "clip":
            import open_clip
            ck = hf_file("laion/CLIP-ViT-B-16-laion2B-s34B-b88K", "open_clip_pytorch_model.bin")
            self.model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=ck, precision="fp16")
            self.model = self.model.to(device).eval()
            self.tok = open_clip.get_tokenizer("ViT-B-16")
            self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
            self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
            self.temp = 10.0                                       # LERF/LangSplat relevancy temperature
            self.kind = "clip"
        else:
            raise ValueError(name)

    @torch.no_grad()
    def images(self, pil_list, bs=32):
        out = []
        for i in range(0, len(pil_list), bs):
            b = pil_list[i:i + bs]
            if self.kind == "siglip":
                x = self.proc(images=b, return_tensors="pt")["pixel_values"].to(self.dev, torch.float16)
                f = self.model.get_image_features(pixel_values=x)
            else:
                x = torch.stack([torch.from_numpy(np.asarray(im.resize((224, 224), Image.BICUBIC))) for im in b]).to(self.dev)
                x = ((x.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std).half()
                f = self.model.encode_image(x)
            out.append(torch.nn.functional.normalize(f.float(), dim=-1))
        return torch.cat(out)

    @torch.no_grad()
    def texts(self, strs):
        if self.kind == "siglip":
            t = self.proc(text=[s.lower() for s in strs], padding="max_length", max_length=64, return_tensors="pt").to(self.dev)
            f = self.model.get_text_features(input_ids=t["input_ids"])
        else:
            f = self.model.encode_text(self.tok(strs).to(self.dev))
        return torch.nn.functional.normalize(f.float(), dim=-1)
