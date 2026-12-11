"""Query: text -> ranked objects (LERF canonical-phrase relevancy), selected-object 2D mask render, relevancy maps."""
import numpy as np, torch
from .common import scene_dir
from .render import load_splat, render_values

NEGATIVES = ("object", "things", "stuff", "texture")  # LERF canonical phrases (same as LangSplat openclip_encoder.py)


class Index:
    def __init__(self, scene, model="siglip2", encoder=None, device="cuda"):
        sd = scene_dir(scene)
        self.sd, self.dev = sd, device
        d = np.load(sd / "instances.npz")
        self.members = {j: d[f"g{j}"] for j in range(int(d["n"]))}
        e = np.load(sd / f"embeddings_{model}.npz")
        self.ids = e["ids"]; self.emb = torch.from_numpy(e["emb"]).to(device)
        from .encoders import Encoder
        self.enc = encoder or Encoder(model.split("_")[0])
        self.neg = self.enc.texts(list(NEGATIVES))
        self.sp = None

    def relevancy(self, phrases):
        """(n_obj, n_phrase) LERF relevancy: min over negatives of softmax(T*[pos,neg])[0]."""
        t = self.enc.texts(phrases)
        pos = self.emb @ t.T                                  # (n_obj, n_phr)
        neg = self.emb @ self.neg.T                           # (n_obj, n_neg)
        T = self.enc.temp
        p = pos[:, :, None]; n = neg[:, None, :]
        prob = torch.exp(T * p) / (torch.exp(T * p) + torch.exp(T * n))   # softmax pos-vs-neg
        return prob.min(-1).values

    def query(self, text, thresh=0.5):
        r = self.relevancy([text])[:, 0].cpu().numpy()
        order = np.argsort(-r)
        top = int(self.ids[order[0]]) if r[order[0]] >= thresh else None
        return top, [(int(self.ids[i]), float(r[i])) for i in order[:5]]

    def _sp(self):
        if self.sp is None: self.sp = load_splat(self.sd / "splat.pt", self.dev)
        return self.sp

    def gaussian_values(self, rel):
        """rel: (n_obj, k) -> per-Gaussian (N,k) = max relevancy over objects containing the Gaussian."""
        sp = self._sp(); N = len(sp["means"]); k = rel.shape[1]
        vals = torch.zeros((N, k), device=self.dev)
        for oi, iid in enumerate(self.ids):
            g = torch.from_numpy(self.members[int(iid)]).long().to(self.dev)
            vals[g] = torch.maximum(vals[g], rel[oi][None].expand(len(g), k))
        return vals

    def relevancy_maps(self, phrases, w2c, K, W, H):
        rel = self.relevancy(phrases)
        out, _ = render_values(self._sp(), self.gaussian_values(rel), w2c, K, W, H)
        return out.permute(2, 0, 1)                            # (k,H,W)

    def object_mask(self, inst_id, w2c, K, W, H):
        sp = self._sp(); v = torch.zeros((len(sp["means"]), 1), device=self.dev)
        v[torch.from_numpy(self.members[inst_id]).long().to(self.dev)] = 1
        out, alpha = render_values(sp, v, w2c, K, W, H)
        return (out[..., 0] > 0.5).cpu().numpy()
