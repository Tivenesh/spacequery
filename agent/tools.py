"""Deterministic scene tools. Pure numpy; the only model dependency is `enc.texts(list[str]) -> (n,d) unit rows`
and `enc.temp` (SigLIP 2 text tower, injected so unit tests can use a fake).

Everything an answer may state must come from these tools' return values.
"""
import numpy as np
from .scene import Scene

NEGATIVES = ("object", "things", "stuff", "texture")   # LERF canonical phrases, same as phase 1 query.py
THRESH = 0.5            # default: overwritten by calibrate (agent/calibrate.py -> agent/threshold.json)
COUNT_MARGIN = 0.25     # count(): only objects within this much of the best score (a priori, not tuned)
DEDUP_OVERLAP = 0.3     # two boxes whose intersection / smaller volume exceeds this are the same physical thing
CONTACT_FRAC = 0.15    # relation 'on': box gap <= this * the smaller object's box diagonal
NEAR_FRAC = 0.5         # relation 'near': box gap < NEAR_FRAC * larger object's box diagonal

TAG_VOCAB = ("apple,banana,orange,lemon,cup,mug,glass,bottle,bowl,plate,spoon,fork,knife,chopsticks,pot,pan,kettle,"
             "napkin,towel,bag,box,book,paper,pen,phone,laptop,keyboard,remote,clock,lamp,chair,stool,table,desk,sofa,"
             "shelf,cabinet,drawer,sink,faucet,refrigerator,oven,toaster,microwave,window,door,wall,floor,ceiling,rug,"
             "pillow,plant,flower,vase,candle,toy,doll,stuffed animal,teddy bear,sheep,duck,cat,dog,figurine,statue,"
             "camera,hat,shoe,jacket,egg,noodles,meat,vegetables,corn,seaweed,soup,cookie,cake,bread,tea,coffee,"
             "juice,water,wine,sauce,sugar packet,tray,basket,container,jar,can,ladle,spatula,cutting board,hand,"
             "person,sign,poster,picture,tag,cube,ball,chair toy,ice cream,pumpkin,cushion,wire,cable,light").split(",")


def _round(x, n=2):
    return [round(float(v), n) for v in x]


class Tools:
    def __init__(self, scene: Scene, enc, thresh=THRESH, tag_vocab=TAG_VOCAB):
        self.s, self.enc, self.T = scene, enc, float(thresh)
        self._neg = enc.texts(list(NEGATIVES))
        self._tags, self._tagscore = list(tag_vocab), None
        self.valid_ids = [int(i) for i in scene.ids[scene.valid]]

    # ---- relevancy ------------------------------------------------------------------------------------------
    def _relevancy(self, texts):
        """(n_obj, n_text) LERF relevancy: min over canonical negatives of softmax(T*[pos,neg])[pos]. Invalid -> 0."""
        t = self.enc.texts(list(texts)); T = self.enc.temp
        pos = self.s.emb @ t.T
        neg = self.s.emb @ self._neg.T
        z = T * (neg[:, None, :] - pos[:, :, None])            # softmax pos vs each neg == sigmoid(-z)
        r = (1.0 / (1.0 + np.exp(np.clip(z, -50, 50)))).min(-1)
        r[~self.s.valid] = 0.0
        return r

    def _dedup(self, ks):
        """Greedy: keep boxes in order unless they overlap an already-kept one by > DEDUP_OVERLAP of the smaller volume."""
        keep = []
        for k in ks:
            if all(self.s.inter_vol(k, j) / min(self.s.vol(k), self.s.vol(j)) <= DEDUP_OVERLAP for j in keep):
                keep.append(k)
        return keep

    def _tag(self, k):
        if self._tagscore is None:
            self._tagscore = self._relevancy(self._tags)
        row = self._tagscore[k]
        j = np.argsort(-row)[:2]
        return [{"label": self._tags[i], "score": round(float(row[i]), 2)} for i in j]

    def _brief(self, k, score=None):
        d = {"id": int(self.s.ids[k]), "center": _round(self.s.center[k]), "size": _round(self.s.size(k)),
             "n_views": int(self.s.nviews[k])}
        if score is not None:
            d["score"] = round(float(score), 3); d["confident"] = bool(score >= self.T)
        return d

    # ---- validation -----------------------------------------------------------------------------------------
    def _oid(self, v):
        try:
            i = int(v)
        except (TypeError, ValueError):
            raise ValueError(f"object id must be an integer, got {v!r}")
        if i not in self.s.index or not self.s.valid[self.s.index[i]]:
            raise ValueError(f"no object with id {i}; ids come from find/nearby results")
        return self.s.index[i]

    # ---- tools ----------------------------------------------------------------------------------------------
    def find(self, query, k=5):
        """Rank objects by similarity to a text query. 'confident' = relevancy >= threshold."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        k = max(1, min(int(k), 10))
        r = self._relevancy([query])[:, 0]
        order = self._dedup([int(i) for i in np.argsort(-r)[:60]])[:k]
        res = []
        for i in order:
            d = self._brief(i, r[i]); d["likely_labels"] = self._tag(i); res.append(d)
        return {"query": query, "threshold": self.T, "found": bool(res and res[0]["confident"]), "results": res}

    def count(self, query):
        """Number of distinct objects matching the query: relevancy >= threshold and within COUNT_MARGIN of the best."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        r = self._relevancy([query])[:, 0]
        top = float(r.max())
        cut = max(self.T, top - COUNT_MARGIN)
        cand = [int(i) for i in np.argsort(-r) if r[i] >= cut]
        kept = self._dedup(cand)
        return {"query": query, "count": len(kept), "threshold": round(cut, 3),
                "objects": [self._brief(i, r[i]) for i in kept[:12]],
                "note": "count is of distinct 3D object instances above the relevancy cut; open-vocabulary matching can over- or under-count"}

    def distance(self, a, b):
        ia, ib = self._oid(a), self._oid(b)
        cd = float(np.linalg.norm(self.s.center[ia] - self.s.center[ib]))
        return {"a": int(a), "b": int(b), "center_distance": round(cd, 3), "box_gap": round(self.s.box_gap(ia, ib), 3),
                "fraction_of_scene_diameter": round(cd / self.s.diameter, 3),
                "note": "scene units are arbitrary (COLMAP scale, not metres) unless calibrated"}

    def relation(self, a, b):
        """Spatial relations of a with respect to b. Axes: up = mean camera up (from poses); left/right/front/behind
        are as seen from the reference photo (first image) projected on the horizontal plane."""
        ia, ib = self._oid(a), self._oid(b)
        s = self.s
        (a0, a1), (b0, b1) = s.vertical(ia), s.vertical(ib)
        def span(k, ax):
            c = np.array([[x, y, z] for x in (s.bmin[k][0], s.bmax[k][0]) for y in (s.bmin[k][1], s.bmax[k][1])
                          for z in (s.bmin[k][2], s.bmax[k][2])]) @ ax
            return float(c.min()), float(c.max())
        def ov(ax):
            (p0, p1), (q0, q1) = span(ia, ax), span(ib, ax)
            return max(0.0, min(p1, q1) - max(p0, q0)), min(p1 - p0, q1 - q0)
        ox, mx = ov(s.right); oy, my = ov(s.fwd)
        foot = (ox * oy) / max(mx * my, 1e-9)               # horizontal overlap area / smaller footprint
        gap = s.box_gap(ia, ib)
        da, db = float(np.linalg.norm(s.size(ia))), float(np.linalg.norm(s.size(ib)))
        contact = gap <= CONTACT_FRAC * min(da, db)         # boxes touch or overlap (boxes are noisy 2-98 percentile boxes)
        dz = float((s.center[ia] - s.center[ib]) @ s.up)
        rels = []
        if foot >= 0.25 and contact and dz > 0 and a0 >= b0:
            rels.append("on")                                 # touching, footprints overlap, a's centre above b's centre
        elif foot >= 0.25 and contact and dz < 0:
            rels.append("under")
        elif foot >= 0.25 and a0 >= b1:
            rels.append("above")
        elif foot >= 0.25 and a1 <= b0:
            rels.append("below")
        if "on" not in rels and "under" not in rels and gap <= NEAR_FRAC * max(da, db):
            rels.append("near")
        dx = float((s.center[ia] - s.center[ib]) @ s.right)
        df = float((s.center[ia] - s.center[ib]) @ s.fwd)
        wx = 0.25 * (span(ia, s.right)[1] - span(ia, s.right)[0] + span(ib, s.right)[1] - span(ib, s.right)[0])
        wf = 0.25 * (span(ia, s.fwd)[1] - span(ia, s.fwd)[0] + span(ib, s.fwd)[1] - span(ib, s.fwd)[0])
        if abs(dx) > wx:
            rels.append("right-of" if dx > 0 else "left-of")
        if abs(df) > wf:
            rels.append("behind" if df > 0 else "in-front-of")
        return {"a": int(a), "b": int(b), "a_relative_to_b": rels or ["no clear relation"],
                "vertical_offset_a_above_b": round(float((s.center[ia] - s.center[ib]) @ s.up), 3),
                "box_gap": round(gap, 3),
                "note": f"left/right/behind are as seen from reference photo {s.ref_name}; 'on' = a touches b and sits higher (a rests on b)"}

    def describe(self, object_id):
        k = self._oid(object_id)
        return {**self._brief(k), "n_gaussians": int(self.s.ngauss[k]), "likely_labels": self._tag(k),
                "crops": self.photos(object_id)["photos"],
                "note": "likely_labels are zero-shot guesses from a fixed generic vocabulary; use find() for anything specific"}

    def photos(self, object_id):
        k = self._oid(object_id)
        root = self.s.root
        have = [c for c in self.s.crops[k] if root is None or (root / c).exists()]
        return {"id": int(object_id), "photos": [f"data/{self.s.name}/{c}" for c in have]}

    def nearby(self, object_id, k=5):
        """Objects closest to the given one (box gap), each with its likely label. For 'what is next to X?'."""
        i = self._oid(object_id)
        k = max(1, min(int(k), 10))
        s = self.s
        cand = [j for j in np.argsort([s.box_gap(i, j) for j in range(len(s.ids))]) if s.valid[j] and j != i]
        cand = [j for j in cand if s.inter_vol(i, j) / min(s.vol(i), s.vol(j)) <= DEDUP_OVERLAP][:60]
        out = []
        for j in self._dedup(cand)[:k]:
            d = self._brief(j); d["likely_labels"] = self._tag(j); d["box_gap"] = round(s.box_gap(i, j), 3)
            out.append(d)
        return {"id": int(object_id), "nearby": out}


def _t(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


Q = {"query": {"type": "string", "description": "short noun phrase, e.g. 'red apple'"}}
OID = {"type": "integer", "description": "object id returned by another tool"}
SCHEMAS = [
    _t("find", "Search the scene for objects matching a text query. Returns ranked objects with ids, relevancy scores and "
       "'confident' flags. If found is false, the scene has no confident match.", {**Q, "k": {"type": "integer"}}, ["query"]),
    _t("count", "Count distinct objects matching a text query (e.g. 'rubber duck').", Q, ["query"]),
    _t("distance", "Distance between two objects in scene units (arbitrary scale).", {"a": OID, "b": OID}, ["a", "b"]),
    _t("relation", "Spatial relation of object a with respect to b: on / under / above / below / near / left-of / right-of / behind / in-front-of.",
       {"a": OID, "b": OID}, ["a", "b"]),
    _t("describe", "Describe one object: size, position, likely labels, crop photos.", {"object_id": OID}, ["object_id"]),
    _t("photos", "Source-photo crops of one object.", {"object_id": OID}, ["object_id"]),
    _t("nearby", "Objects closest to a given object, with likely labels. Use for 'what is next to X?'.",
       {"object_id": OID, "k": {"type": "integer"}}, ["object_id"]),
]
SUBMIT = _t("submit_answer", "Give the final answer. Call exactly once, when done.",
            {"answer": {"type": "string", "description": "short answer grounded in tool results; say 'not found' if the scene has no match"},
             "citations": {"type": "array", "items": {"type": "integer"}, "description": "object ids supporting the answer (empty if none)"}},
            ["answer", "citations"])
