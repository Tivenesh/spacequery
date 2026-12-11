import json, sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent.scene import Scene, read_colmap_cameras, up_and_reference_view, DATA
from agent.tools import Tools
from agent import loop, llm

E = np.eye(8, dtype=np.float32)
VEC = {"cup": E[0], "apple": E[1], "table": E[2], "plate": E[4], "object": E[3], "things": E[3], "stuff": E[3], "texture": E[3]}


class FakeEnc:
    temp = 20.0
    def texts(self, strs):
        return np.stack([VEC.get(s.lower(), E[7]) for s in strs])


def make_scene():
    # up = +z, reference view looks along +y, so right = +x.  ids: 10 table, 11 cup on table, 12 apple left of cup (far),
    # 13 duplicate fragment of the cup, 14 second cup far away, 15 plate, 16 tiny fragment (invalid)
    boxes = {10: ([-5, -5, 0], [5, 5, 1]), 11: ([0, 0, 1], [0.5, 0.5, 1.6]), 12: ([-3, 0, 1], [-2.5, 0.5, 1.5]),
             13: ([0.05, 0.05, 1.0], [0.45, 0.45, 1.5]), 14: ([3, 3, 1], [3.5, 3.5, 1.6]), 15: ([-0.2, -0.2, 1], [0.7, 0.7, 1.05]),
             16: ([0, 0, 1], [0.1, 0.1, 1.1])}
    labels = {10: "table", 11: "cup", 12: "apple", 13: "cup", 14: "cup", 15: "plate", 16: "cup"}
    ids = list(boxes)
    return Scene("fake", ids, np.stack([VEC[labels[i]] for i in ids]), [boxes[i][0] for i in ids], [boxes[i][1] for i in ids],
                 [5000, 800, 600, 400, 700, 900, 20], [8, 5, 5, 3, 4, 4, 5], [[f"crops/inst{i:04d}_0.jpg"] for i in ids],
                 up=np.array([0, 0, 1.0]), fwd=np.array([0, 1.0, 0]), right=np.array([1.0, 0, 0]), ref_name="frame_00001.jpg")


@pytest.fixture
def tools():
    return Tools(make_scene(), FakeEnc(), thresh=0.6, tag_vocab=["cup", "apple", "table", "plate"])


def test_find_confident_and_absent(tools):
    r = tools.find("cup", k=3)
    assert r["found"] and r["results"][0]["id"] in (11, 13, 14)
    assert tools.find("banana")["found"] is False
    assert all(x["id"] != 16 for x in tools.find("cup", k=10)["results"])        # fragment hidden


def test_count_dedups_overlapping_boxes(tools):
    c = tools.count("cup")
    assert c["count"] == 2                      # 11 and 13 overlap (one cup), 14 is separate, 16 is below the noise floor
    assert tools.count("banana")["count"] == 0


def test_distance(tools):
    d = tools.distance(11, 14)
    assert d["center_distance"] == pytest.approx(np.sqrt(3.0**2 + 3.0**2), abs=1e-3)
    assert d["box_gap"] > 0 and "arbitrary" in d["note"]


def test_relation_on_near_left(tools):
    assert "on" in tools.relation(11, 10)["a_relative_to_b"]            # cup rests on table
    assert "on" in tools.relation(11, 15)["a_relative_to_b"]            # cup on plate (bottom at plate top)
    assert "above" not in tools.relation(11, 10)["a_relative_to_b"]
    r = tools.relation(12, 11)["a_relative_to_b"]
    assert "left-of" in r and "right-of" not in r                       # apple at x=-3, cup at x=0, viewer facing +y
    assert "under" in tools.relation(15, 11)["a_relative_to_b"] and "under" in tools.relation(10, 11)["a_relative_to_b"]
    assert "near" not in tools.relation(14, 12)["a_relative_to_b"]


def test_invalid_ids_and_args(tools):
    with pytest.raises(ValueError): tools.distance(999, 10)
    with pytest.raises(ValueError): tools.describe("abc")
    ok, res = loop._call(tools, "distance", {"a": 999, "b": 10}); assert not ok and "error" in res
    ok, res = loop._call(tools, "nope", {}); assert not ok
    ok, res = loop._call(tools, "find", {"query": "cup", "bogus": 1}); assert not ok
    ok, res = loop._call(tools, "find", '{"query": "cup"}'); assert ok


def test_nearby_and_describe(tools):
    n = tools.nearby(11, k=3)["nearby"]
    assert n and all(x["id"] not in (11, 13, 16) for x in n)            # not itself, not its own fragment
    assert tools.describe(11)["likely_labels"][0]["label"] == "cup"


def test_loop_trace_and_citation_grounding(tools, monkeypatch):
    script = iter([
        {"message": {"role": "assistant", "tool_calls": [{"function": {"name": "find", "arguments": {"query": "cup"}}}]}, "prompt_eval_count": 10, "eval_count": 3},
        {"message": {"role": "assistant", "tool_calls": [{"function": {"name": "distance", "arguments": {"a": 999, "b": 1}}}]}, "prompt_eval_count": 10, "eval_count": 3},
        {"message": {"role": "assistant", "tool_calls": [{"function": {"name": "submit_answer", "arguments": {"answer": "yes, a cup", "citations": [11, 4242]}}}]}, "prompt_eval_count": 10, "eval_count": 3},
    ])
    monkeypatch.setattr(llm, "chat", lambda *a, **k: next(script))
    out = loop.answer("fake", "is there a cup?", tools=tools)
    assert out["status"] == "ok" and out["answer"] == "yes, a cup"
    assert out["citations"] == [11] and out["ungrounded_citations"] == [4242]
    assert [t["valid"] for t in out["tool_trace"]] == [True, False, True]
    assert out["usage"]["prompt_tokens"] == 30


def test_loop_step_limit_forces_submit(tools, monkeypatch):
    calls = []
    def fake(msgs, tl, **k):
        calls.append([t["function"]["name"] for t in tl])
        if len(tl) == 1: return {"message": {"role": "assistant", "tool_calls": [{"function": {"name": "submit_answer", "arguments": {"answer": "not found", "citations": []}}}]}}
        return {"message": {"role": "assistant", "tool_calls": [{"function": {"name": "find", "arguments": {"query": "x"}}}]}}
    monkeypatch.setattr(llm, "chat", fake)
    out = loop.answer("fake", "q", tools=tools, max_steps=2)
    assert out["status"] == "ok" and len(calls) == 3 and calls[-1] == ["submit_answer"]


@pytest.mark.skipif(not (DATA / "teatime" / "objects.json").exists(), reason="phase 1 outputs not present")
def test_real_scene_loads_and_up_axis_is_unit():
    s = Scene.load("teatime")
    assert s.emb.shape == (len(s.ids), 768) and np.allclose(np.linalg.norm(s.emb, axis=1), 1, atol=1e-3)
    assert abs(np.linalg.norm(s.up) - 1) < 1e-6 and abs(s.up @ s.fwd) < 1e-6 and abs(s.right @ s.up) < 1e-6
    assert s.valid.sum() > 20 and s.diameter > 0
