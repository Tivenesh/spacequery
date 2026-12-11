"""Authors benchmarks/agent-questions.json (the FROZEN eval set). Ground truth was established by LOOKING at the LERF-OVS
photos (contact sheets of ~30 frames per scene, the GT test frames with the label polygons overlaid, and frame_00001 for
left/right questions) plus the GT label JSONs (which categories exist per test frame). Written and hashed BEFORE the agent
was run on any question; do not edit after the first agent run (the sha256 is recorded in agent-results.json)."""
import json, hashlib
from pathlib import Path

R = "As seen in the reference photo (frame_00001), "
Q = []
def q(id, scene, typ, question, kind, expected, evidence, cats=(), must=(), **kw):
    Q.append(dict(id=id, scene=scene, type=typ, question=question, answer_kind=kind, expected=expected,
                  must_mention=[list(g) for g in must], cite_categories=list(cats), evidence=evidence, **kw))

# ---------------- teatime ----------------
q("t01", "teatime", "existence", "Is there an apple in the scene?", "yesno", "yes", "red apple beside the tea glass in the contact sheet; GT label 'apple' in frames 2,43,107,129,140", ["apple"])
q("t02", "teatime", "existence", "Is there a sheep in the scene?", "yesno", "yes", "white stuffed sheep wearing a DALL-E tag in many frames; GT label 'sheep'", ["sheep"])
q("t03", "teatime", "absent", "Is there a banana in the scene?", "yesno", "no", "no banana in any of 30 sampled frames or the 6 GT frames (viewed)")
q("t04", "teatime", "absent", "Is there a laptop on the table?", "yesno", "no", "table holds plate, cookies, bag, mug, glass, apple, napkin only (viewed 30 frames)")
q("t05", "teatime", "count", "How many stuffed animals are in the scene?", "count", 2, "exactly a sheep and a bear in all 30 sampled frames; GT labels 'sheep','stuffed bear'", ["sheep", "stuffed bear"])
q("t06", "teatime", "count", "How many drinks (mugs or glasses with liquid in them) are on the table?", "count", 2, "white mug of coffee + glass of tea; viewed 30 frames", ["coffee mug", "tea in a glass"])
q("t07", "teatime", "spatial", "Are the cookies on the plate?", "yesno", "yes", "cookies lie on the white plate in frames 2,43,107,140 (GT 'three cookies' inside 'plate')", ["three cookies", "plate"])
q("t08", "teatime", "spatial", "Is the apple closer to the glass of tea than to the paper napkin?", "yesno", "yes", "apple touches the tea glass; napkin is on the far side of the table (frames 2,107,129)", ["apple", "tea in a glass", "paper napkin"])
q("t09", "teatime", "multihop", "What is the object right next to the apple?", "open", None, "tea glass touches the apple in frames 2,107,129 (GT 'tea in a glass' next to 'apple')", ["apple", "tea in a glass"], must=[["tea", "glass"]])
q("t10", "teatime", "spatial", R + "is the sheep to the left of the stuffed bear?", "yesno", "yes", "frame_00001: sheep at far left, bear at right (viewed)", ["sheep", "stuffed bear"])
# ---------------- ramen ----------------
q("r01", "ramen", "existence", "Is there a glass of water on the table?", "yesno", "yes", "tall water glass at the table edge in many frames; GT 'glass of water' frames 81,128", ["glass of water"])
q("r02", "ramen", "existence", "Is there a spoon in the scene?", "yesno", "yes", "black spoon under the bowl, GT 'spoon' frames 81,128", ["spoon"])
q("r03", "ramen", "absent", "Is there a pizza on the table?", "yesno", "no", "none in 30 sampled frames (viewed)")
q("r04", "ramen", "absent", "Is there a birthday cake in the scene?", "yesno", "no", "none in 30 sampled frames (viewed)")
q("r05", "ramen", "count", "How many pairs of chopsticks are on the table?", "count", 1, "one pair, always beside the napkin; GT 'chopsticks' is one shape per frame", ["chopsticks"])
q("r06", "ramen", "count", "How many glasses of water are on the table?", "count", 1, "one tall glass; GT 'glass of water' one shape per frame", ["glass of water"])
q("r07", "ramen", "spatial", "Is the yellow bowl on the metal plate?", "yesno", "yes", "yellow bowl rests on the steel plate in frames 6,24,65,81,128 (GT 'bowl' over 'plate')", ["bowl", "plate"])
q("r08", "ramen", "spatial", R + "is the sake cup to the left of the chopsticks?", "yesno", "yes", "frame_00001: small dark cup at x~840, chopsticks at x~900 (viewed)", ["sake cup", "chopsticks"])
q("r09", "ramen", "multihop", "What are the chopsticks resting on?", "open", None, "chopsticks lie on a folded white paper napkin (frame_00001, GT 'napkin' next to 'chopsticks' in frames 6,65,81)", ["chopsticks", "napkin"], must=[["napkin", "paper"]])
# ---------------- figurines ----------------
q("f01", "figurines", "existence", "Is there a toy elephant in the scene?", "yesno", "yes", "blue toy elephant in many frames; GT 'toy elephant'", ["toy elephant"])
q("f02", "figurines", "existence", "Is there a Rubik's cube?", "yesno", "yes", "cube with a duck on top; GT 'rubics cube'", ["rubics cube"])
q("f03", "figurines", "absent", "Is there a toy dinosaur in the scene?", "yesno", "no", "none in 30 sampled frames (viewed)")
q("f04", "figurines", "absent", "Is there a blue rubber duck?", "yesno", "no", "both ducks are yellow (GT 'rubber duck with buoy', 'rubber duck with hat'); the blue toy is an elephant (near-miss negative)")
q("f05", "figurines", "absent", "Is there a guitar in the scene?", "yesno", "no", "none in 30 sampled frames (viewed)")
q("f06", "figurines", "count", "How many rubber ducks are there?", "count", 2, "big duck with pink ring + small duck with pirate hat on the cube; GT has exactly these 2 duck labels", ["rubber duck with buoy", "rubber duck with hat"])
q("f07", "figurines", "count", "How many apples are there?", "count", 2, "red apple (plush) + green apple; GT labels 'red apple','green apple'", ["red apple", "green apple"])
q("f08", "figurines", "count", "How many pumpkins are there?", "count", 1, "one patterned pumpkin cushion; GT 'pumpkin'", ["pumpkin"])
q("f09", "figurines", "spatial", "Is the rubber duck with the pirate hat on top of the Rubik's cube?", "yesno", "yes", "duck sits on the cube in frames 105,152,195", ["rubber duck with hat", "rubics cube"])
q("f10", "figurines", "spatial", "Is the pink ice cream closer to the red toy chair than to the big rubber duck with the pink ring?", "yesno", "yes", "frame 41/195: ice cream near the red chair, duck at the opposite end of the table", ["pink ice cream", "red toy chair", "rubber duck with buoy"])
q("f11", "figurines", "spatial", R + "is the big rubber duck to the left of the blue toy elephant?", "yesno", "yes", "frame_00001: big duck at far left, elephant right of it (viewed)", ["rubber duck with buoy", "toy elephant"])
q("f12", "figurines", "multihop", "What is the red apple next to?", "open", None, "red apple touches the door handle and sits beside the green chair/pumpkin (frames 41,105)", ["red apple", "tesla door handle", "green toy chair", "red toy chair", "pumpkin"], must=[["handle", "chair", "pumpkin"]])
# ---------------- waldo_kitchen ----------------
q("w01", "waldo_kitchen", "existence", "Is there a refrigerator in the scene?", "yesno", "yes", "white fridge with magnets; GT 'refrigerator'", ["refrigerator"])
q("w02", "waldo_kitchen", "existence", "Is there a toaster?", "yesno", "yes", "toaster on the yellow counter; GT 'toaster'", ["toaster"])
q("w03", "waldo_kitchen", "existence", "Is there a sink?", "yesno", "yes", "double sink full of dishes; GT 'sink'", ["sink"])
q("w04", "waldo_kitchen", "existence", "Are there knives in the scene?", "yesno", "yes", "magnetic knife strip; GT 'knife' frames 53,89,154", ["knife"])
q("w05", "waldo_kitchen", "absent", "Is there a bathtub in the scene?", "yesno", "no", "kitchen only (viewed 30 frames)")
q("w06", "waldo_kitchen", "absent", "Is there a bicycle in the scene?", "yesno", "no", "none in 30 sampled frames (viewed)")
q("w07", "waldo_kitchen", "count", "How many refrigerators are in the scene?", "count", 1, "one fridge", ["refrigerator"])
q("w08", "waldo_kitchen", "spatial", "Is the toaster on the countertop?", "yesno", "yes", "toaster sits on the yellow counter (frame 53; GT 'toaster' inside 'yellow desk')", ["toaster", "yellow desk"])
q("w09", "waldo_kitchen", "spatial", R + "is the refrigerator to the right of the sink?", "yesno", "yes", "frame_00001: sink at bottom left, fridge at right (viewed)", ["refrigerator", "sink"])
q("w10", "waldo_kitchen", "multihop", "What is the red cup sitting on?", "open", None, "red cup stands on a white plate in the sink (frame 154, GT 'red cup' over 'plate')", ["red cup", "plate"], must=[["plate"]])

p = Path(__file__).resolve().parents[2] / "benchmarks" / "agent-questions.json"
if __name__ == "__main__":
    s = json.dumps(Q, indent=1)
    p.write_text(s)
    print(len(Q), "questions; sha256", hashlib.sha256(s.encode()).hexdigest())
    from collections import Counter
    print(Counter(x["type"] for x in Q), Counter(x["scene"] for x in Q))
