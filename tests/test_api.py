"""API: upload validation, rate limit, CORS, SSE, file serving safety, ops, and search over the fake-indexed teatime objects."""
import json
import pytest
from fastapi.testclient import TestClient
from sqcommon import config, queue as Q
from sqcommon.indexer import index_scene
from sqapi.main import create_app

TEATIME = config.ROOT / "data" / "teatime"
MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x01" * 2048
JPG = b"\xff\xd8\xff\xe0" + b"\x00" * 64
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
ORIGIN = "http://localhost:3100"


@pytest.fixture(scope="module")
def encoder():
    from sqapi.textenc import TextEncoder
    s = config.get()
    if not (s.text_model_dir / "REVISION").exists():
        pytest.skip("text model not exported (scripts/export_text_model.sh)")
    return TextEncoder(s.text_model_dir, s.text_model_revision)


@pytest.fixture()
def client(dsn, tmp_path, encoder, conn):
    s = config.get()
    s.database_url, s.storage = dsn, tmp_path
    s.max_video_mb, s.rate_limit_uploads, s.rate_limit_window_s = 1, 50, 60
    s.web_origins = [ORIGIN]
    with TestClient(create_app(s, encoder=encoder), base_url="http://testserver") as c:
        c.s = s
        yield c


def up(client, files, **kw):
    return client.post("/scenes", files=files, data={"name": "t"}, **kw)


# ---- upload validation ---------------------------------------------------------------------------------------------
def test_upload_video_ok_creates_scene_and_queued_job(client, conn):
    r = up(client, [("files", ("a.mp4", MP4, "video/mp4"))])
    assert r.status_code == 201, r.text
    b = r.json()
    j = client.get(f"/jobs/{b['job_id']}").json()
    assert j["status"] == "queued" and j["scene_id"] == b["scene_id"]
    stored = list((client.s.uploads_dir / b["scene_id"]).iterdir())
    assert [p.name for p in stored] == ["00000.mp4"]                       # server-chosen name
    assert client.get(f"/scenes/{b['scene_id']}").json()["status"] == "queued"
    assert len(b["trace_id"]) == 32 and r.headers["x-trace-id"] == b["trace_id"]    # request span id is stored on the job


def test_upload_images_ok(client):
    r = up(client, [("files", (f"{i}.jpg", JPG, "image/jpeg")) for i in range(3)])
    assert r.status_code == 201


@pytest.mark.parametrize("files,code", [
    ([], 400),                                                                    # nothing
    ([("files", ("a.exe", b"MZ" + b"\0" * 100, "application/octet-stream"))], 415),   # type not allowed
    ([("files", ("a.mp4", b"not a video at all, long enough bytes", "video/mp4"))], 415),   # magic bytes disagree
    ([("files", ("a.mp4", b"", "video/mp4"))], 400),                              # empty
    ([("files", ("a.mp4", MP4 + b"\0" * (2 * 2**20), "video/mp4"))], 413),        # > 1 MB cap set by the fixture
    ([("files", ("a.mp4", MP4, "video/mp4")), ("files", ("b.mp4", MP4, "video/mp4"))], 400),   # two videos
    ([("files", ("a.mp4", MP4, "video/mp4")), ("files", ("b.jpg", JPG, "image/jpeg"))], 400),  # mixed
    ([("files", ("a.jpg", JPG, "image/jpeg")), ("files", ("b.png", PNG, "image/png"))], 400),  # too few images
    ([("files", ("../../etc/passwd.jpg", PNG, "image/jpeg"))] * 3, 415),          # png bytes under .jpg
])
def test_upload_rejects(client, files, code):
    r = up(client, files) if files else client.post("/scenes", files={"name": (None, "x")})
    assert r.status_code == code, r.text


def test_upload_requires_multipart(client):
    assert client.post("/scenes", json={"a": 1}).status_code == 415


def test_hostile_filename_never_reaches_the_filesystem(client):
    r = up(client, [("files", ("..\\..\\evil.mp4", MP4, "video/mp4"))])
    assert r.status_code == 201
    sid = r.json()["scene_id"]
    assert [p.name for p in (client.s.uploads_dir / sid).iterdir()] == ["00000.mp4"]
    assert not (client.s.storage / "evil.mp4").exists()


def test_upload_rate_limit(client):
    client.app.state.settings.rate_limit_uploads = 2
    # the limiter is built at app creation: make a fresh app with a tiny budget
    s = client.s
    s.rate_limit_uploads = 2
    with TestClient(create_app(s, encoder=None)) as c2:
        codes = [up(c2, [("files", ("a.mp4", MP4, "video/mp4"))]).status_code for _ in range(3)]
        assert codes == [201, 201, 429]
        r = up(c2, [("files", ("a.mp4", MP4, "video/mp4"))])
        assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


# ---- CORS ----------------------------------------------------------------------------------------------------------------
def test_cors_only_for_web_origin(client):
    ok = client.options("/scenes", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == ORIGIN
    bad = client.options("/scenes", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


# ---- ids and files -------------------------------------------------------------------------------------------------------
def test_unknown_and_malformed_ids(client):
    assert client.get("/scenes/not-a-uuid").status_code == 404
    assert client.get("/scenes/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.get("/jobs/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.get("/jobs/00000000-0000-0000-0000-000000000000/events").status_code == 404


def test_file_routes_only_serve_the_allow_list(client):
    sid = "00000000-0000-0000-0000-000000000000"
    for p in (f"/files/{sid}/crops/..%2f..%2fsplat.ply", f"/files/{sid}/crops/passwd", f"/files/..%2f/splat.ply", f"/files/{sid}/instances.npz"):
        assert client.get(p).status_code == 404


def test_healthz(client):
    h = client.get("/healthz").json()
    assert h["ok"] and h["text_model"]


# ---- search over fake-indexed teatime ----------------------------------------------------------------------------------
@pytest.fixture()
def teatime_scene(client, conn):
    if not (TEATIME / "objects.json").exists():
        pytest.skip("needs data/teatime")
    sid = Q.create_scene(conn, "teatime", "video")
    index_scene(conn, sid, TEATIME)
    sd = client.s.scenes_dir / str(sid)
    (sd / "crops").mkdir(parents=True)
    (sd / "crops" / "inst0110_0.jpg").write_bytes(b"\xff\xd8\xff" + b"x" * 10)
    jid = Q.enqueue(conn, sid)
    Q.claim(conn, "t"); Q.complete(conn, jid, "t")
    return str(sid)


def search(client, sid, q, **kw):
    r = client.post(f"/scenes/{sid}/search", json={"query": q, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def test_search_apple_returns_the_apple(client, teatime_scene):
    r = search(client, teatime_scene, "apple", top_k=3)
    assert r["results"][0]["obj_id"] == 110                      # crop inst0110 is a red apple (checked by eye)
    assert r["results"][0]["relevancy"] > 0.9 and r["results"][0]["crops"][0] == f"/files/{teatime_scene}/crops/inst0110_0.jpg"
    assert len(r["results"][0]["box_min"]) == 3 and len(r["results"][0]["center"]) == 3
    assert r["revision"] == client.s.text_model_revision


def test_search_cookies_returns_cookie_objects(client, teatime_scene):
    ids = [x["obj_id"] for x in search(client, teatime_scene, "cookies", top_k=3)["results"]]
    assert ids[0] in (2, 12)                                    # 2 = the cookie bag, 12 = a single cookie


def test_search_threshold_drops_weak_matches(client, teatime_scene):
    assert search(client, teatime_scene, "xylophone", threshold=0.9)["results"] == []
    assert len(search(client, teatime_scene, "apple", threshold=0.0, top_k=7)["results"]) == 7


def test_search_ranked_by_relevancy_and_k_respected(client, teatime_scene):
    r = search(client, teatime_scene, "tea cup", top_k=4, threshold=0.0)["results"]
    rel = [x["relevancy"] for x in r]
    assert len(r) == 4 and rel == sorted(rel, reverse=True)


def test_search_validation(client, teatime_scene):
    assert client.post(f"/scenes/{teatime_scene}/search", json={"query": ""}).status_code == 422
    assert client.post(f"/scenes/{teatime_scene}/search", json={"query": "x" * 201}).status_code == 422
    assert client.post(f"/scenes/{teatime_scene}/search", json={"query": "a", "top_k": 99}).status_code == 422
    assert client.post("/scenes/00000000-0000-0000-0000-000000000000/search", json={"query": "a"}).status_code == 404


def test_search_unready_scene_is_409(client, conn):
    sid = up(client, [("files", ("a.mp4", MP4, "video/mp4"))]).json()["scene_id"]
    assert client.post(f"/scenes/{sid}/search", json={"query": "apple"}).status_code == 409


def test_scene_detail_exposes_splat_url_and_bounds(client, teatime_scene):
    d = client.get(f"/scenes/{teatime_scene}").json()
    assert d["status"] == "ready" and d["n_objects"] == 265
    assert d["splat_url"] == f"/files/{teatime_scene}/splat.ply"
    assert len(d["bounds"]["min"]) == 3


# ---- SSE + cancel + ops ----------------------------------------------------------------------------------------------------
def test_events_stream_and_resume(client, conn):
    from sqworker.runner import Worker
    s = client.s
    s.fake_time_scale, s.fake_min_s, s.backoff_base_s = 0.0, 0.02, 0.0
    b = up(client, [("files", ("a.mp4", MP4, "video/mp4"))]).json()
    Worker(s).run_once()
    with client.stream("GET", f"/jobs/{b['job_id']}/events") as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        text = "".join(r.iter_text())
    blocks = [x for x in text.split("\n\n") if x.strip()]
    events = [(x.split("event: ")[1].split("\n")[0], json.loads(x.split("data: ", 1)[1])) for x in blocks if "event:" in x]
    kinds = [k for k, _ in events]
    assert kinds[0] == "job" and kinds[-1] == "end" and events[-1][1]["status"] == "succeeded"
    assert [d["stage"] for k, d in events if k == "stage_finished"] == Q.STAGES
    ids = [d["id"] for k, d in events if k != "end"]
    assert ids == sorted(ids)
    with client.stream("GET", f"/jobs/{b['job_id']}/events?after={ids[-3]}") as r:         # resume
        resumed = "".join(r.iter_text())
    assert resumed.count("\nevent:") + resumed.startswith("event:") == 3        # last two events + end


def test_cancel_endpoint(client):
    b = up(client, [("files", ("a.mp4", MP4, "video/mp4"))]).json()
    assert client.post(f"/jobs/{b['job_id']}/cancel").json()["state"] == "cancelled"
    assert client.get(f"/scenes/{b['scene_id']}").json()["status"] == "cancelled"
    assert client.post(f"/scenes/{b['scene_id']}/retry").status_code == 201
    assert client.post(f"/scenes/{b['scene_id']}/retry").status_code == 409        # latest job is queued again


def test_ops_summary_shapes(client, conn):
    from sqworker.runner import Worker
    s = client.s
    s.fake_time_scale, s.fake_min_s, s.backoff_base_s = 0.0, 0.02, 0.0
    up(client, [("files", ("a.mp4", MP4, "video/mp4"))])
    Worker(s, fail_plan={"splat": 1}).run_once()                 # one retry (failure reason), then success
    Worker(s).run_once()
    o = client.get("/ops/summary").json()
    assert o["totals"]["succeeded"] == 1
    assert {r["stage"] for r in o["stage_percentiles"]} >= {"splat", "masks", "index"}
    splat = [r for r in o["stage_percentiles"] if r["stage"] == "splat"][0]
    assert splat["mode"] == "fake" and splat["gpu_p50"] == pytest.approx(747.1, abs=0.1)     # replayed from the phase-1 report
    assert o["failure_reasons"][0]["kind"] == "injected"
    assert o["failed_stages"][0] == {"stage": "splat", "n": 1}
    assert o["cost"]["is_estimate"] and o["cost"]["est_usd_per_scan"] == pytest.approx((747.1 + 237.3 + 6.4 + 13.9) / 3600 * s.l4_usd_per_hour, rel=1e-3)
