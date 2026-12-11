"""POST /scenes/{id}/ask: SSE stream with a fake LLM (agent.llm.chat patched) over the real teatime index + real text tower."""
import json
import pytest
from fastapi.testclient import TestClient
from sqcommon import config, queue as Q
from sqcommon.indexer import index_scene
from sqapi.main import create_app
from sqapi.llm_ctl import LlmCtl

TEATIME = config.ROOT / "data" / "teatime"


class FakeCtl(LlmCtl):
    def __init__(self, up=True, ok=True):
        super().__init__(url="http://x", container="", model="fake")
        self._up, self._ok = up, ok
    def up(self, timeout=2.0): return self._up
    def has_model(self): return True
    def ensure(self, wait_s=60.0): return (self._up, "up" if self._up else "The language model server at http://x is not reachable. Start Ollama and try again.")


@pytest.fixture(scope="module")
def encoder():
    from sqapi.textenc import TextEncoder
    s = config.get()
    if not (s.text_model_dir / "REVISION").exists():
        pytest.skip("text model not exported")
    return TextEncoder(s.text_model_dir, s.text_model_revision)


def mk(dsn, tmp_path, encoder, ctl):
    s = config.get()
    s.database_url, s.storage = dsn, tmp_path
    s.rate_limit_uploads, s.rate_limit_asks = 50, 50
    return TestClient(create_app(s, encoder=encoder, llm_ctl=ctl), base_url="http://testserver")


@pytest.fixture()
def ready(dsn, tmp_path, encoder, conn):
    sid = Q.create_scene(conn, "teatime-ask", "images", 3, 3, {})
    index_scene(conn, sid, TEATIME)
    sd = tmp_path / "scenes" / str(sid)
    sd.mkdir(parents=True)
    (sd / "objects.json").write_bytes((TEATIME / "objects.json").read_bytes())
    jid = Q.enqueue(conn, sid)
    Q.claim(conn, "t"); Q.complete(conn, jid, "t")
    return str(sid)


def sse(resp):
    out, ev = [], None
    for line in resp.text.splitlines():
        if line.startswith("event: "): ev = line[7:]
        elif line.startswith("data: ") and ev: out.append((ev, json.loads(line[6:]))); ev = None
    return out


def scripted(replies):
    it = iter(replies)
    def chat(msgs, tools=None, **kw):
        return {"message": next(it), "prompt_eval_count": 10, "eval_count": 5}
    return chat


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def test_ask_streams_steps_then_answer_with_citations(dsn, tmp_path, encoder, ready, monkeypatch):
    from agent import llm
    # reply 2 needs the apple id: take it from the real search, which is what the model would read from find()
    with mk(dsn, tmp_path, encoder, FakeCtl()) as c:
        r0 = c.post(f"/scenes/{ready}/search", json={"query": "apple", "top_k": 1})
        apple = r0.json()["results"][0]["obj_id"]
        monkeypatch.setattr(llm, "chat", scripted([call("find", query="apple"), call("submit_answer", answer=f"Yes, an apple (object {apple}).", citations=[apple])]))
        r = c.post(f"/scenes/{ready}/ask", json={"question": "is there an apple?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    ev = sse(r)
    kinds = [k for k, _ in ev]
    assert kinds[-1] == "answer" and "step" in kinds and kinds.index("step") < kinds.index("answer")
    steps = [d for k, d in ev if k == "step"]
    assert steps[0]["tool"] == "find" and steps[0]["result"]["found"] is True
    ans = ev[-1][1]
    assert ans["citations"] == [apple] and ans["objects"][0]["obj_id"] == apple and len(ans["objects"][0]["box_min"]) == 3
    assert ans["estimated"] == [] and ans["status"] == "ok"


def test_count_answer_is_tagged_estimated(dsn, tmp_path, encoder, ready, monkeypatch):
    from agent import llm
    monkeypatch.setattr(llm, "chat", scripted([call("count", query="cookie"), call("submit_answer", answer="3 cookies.", citations=[])]))
    with mk(dsn, tmp_path, encoder, FakeCtl()) as c:
        ev = sse(c.post(f"/scenes/{ready}/ask", json={"question": "how many cookies?"}))
    assert [f["kind"] for f in ev[-1][1]["estimated"]] == ["count"]


def test_llm_down_is_a_clear_error_event(dsn, tmp_path, encoder, ready):
    with mk(dsn, tmp_path, encoder, FakeCtl(up=False)) as c:
        ev = sse(c.post(f"/scenes/{ready}/ask", json={"question": "is there an apple?"}))
    assert ev[-1][0] == "error" and ev[-1][1]["kind"] == "llm_down" and "not reachable" in ev[-1][1]["message"]


def test_ask_validation_and_unready(dsn, tmp_path, encoder, ready, conn):
    other = Q.create_scene(conn, "queued", "video", 1, 1, {})
    with mk(dsn, tmp_path, encoder, FakeCtl()) as c:
        assert c.post(f"/scenes/{ready}/ask", json={"question": ""}).status_code == 422
        assert c.post(f"/scenes/{ready}/ask", json={"question": "x" * 301}).status_code == 422
        assert c.post(f"/scenes/{other}/ask", json={"question": "hello"}).status_code == 409
        assert c.post("/scenes/00000000-0000-0000-0000-000000000000/ask", json={"question": "hello"}).status_code == 404
