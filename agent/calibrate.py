"""Pick the 'confident' relevancy threshold once, on data DISJOINT from the frozen eval questions.
present = every LERF-OVS GT label of a scene (59+71+56+22 phrases; each exists in its scene)
absent  = GT labels of the OTHER scenes that share no word (>3 letters) with this scene's labels and are not generic
          overlaps (plate/cup/bowl/knife/spoon/napkin/pot/glass).
Statistic = max relevancy over the scene's valid objects. T = argmax balanced accuracy over a grid. Writes threshold.json."""
import glob, json, re
from pathlib import Path
import numpy as np
from .scene import Scene, DATA
from .tools import Tools

SCENES = ["teatime", "ramen", "figurines", "waldo_kitchen"]
GENERIC = {"plate", "cup", "bowl", "knife", "spoon", "napkin", "glass", "chopsticks", "apple", "toy", "red", "green"}


def labels(scene):
    out = set()
    for f in glob.glob(str(DATA / "lerf_ovs" / "label" / scene / "frame_*.json")):
        out |= {o["category"] for o in json.load(open(f))["objects"]}
    return sorted(out)


def words(l):
    return {w for w in re.findall(r"[a-z]+", l.lower()) if len(w) > 3} | ({l.lower()} if len(l) <= 3 else set())


def main(enc):
    L = {s: labels(s) for s in SCENES}
    pos, neg = [], []
    for s in SCENES:
        t = Tools(Scene.load(s), enc)
        mine = {w for l in L[s] for w in words(l)} | GENERIC
        absent = [l for o in SCENES if o != s for l in L[o] if not (words(l) & mine) and not (words(l) & GENERIC)]
        for lab, bucket in [(l, pos) for l in L[s]] + [(l, neg) for l in absent]:
            bucket.append((s, lab, float(t._relevancy([lab]).max())))
    grid = np.linspace(0.05, 0.99, 95)
    P, N = np.array([x[2] for x in pos]), np.array([x[2] for x in neg])
    bal = [((P >= g).mean() + (N < g).mean()) / 2 for g in grid]
    T = float(grid[int(np.argmax(bal))])
    res = {"thresh": round(T, 3), "balanced_acc": round(max(bal), 3), "tpr": round(float((P >= T).mean()), 3),
           "tnr": round(float((N < T).mean()), 3), "n_present": len(P), "n_absent": len(N),
           "present_pctl_10_50_90": np.percentile(P, [10, 50, 90]).round(3).tolist(),
           "absent_pctl_10_50_90": np.percentile(N, [10, 50, 90]).round(3).tolist(),
           "temp": enc.temp, "absent_examples": sorted(set(x[1] for x in neg))[:30]}
    (Path(__file__).with_name("threshold.json")).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    from .textenc import TextEncoder
    main(TextEncoder())
