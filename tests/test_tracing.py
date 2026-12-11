"""One trace from the upload request through the worker's job and stage spans; ids appear in the JSON logs."""
import json, logging
import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqcommon import config, logs, tracing
from sqcommon.logs import JsonFormatter
from sqapi.main import create_app
from sqworker.runner import Worker

MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x01" * 512


@pytest.fixture()
def spans():
    tracing.setup("sq-test")
    exp = InMemorySpanExporter()
    proc = SimpleSpanProcessor(exp)
    trace.get_tracer_provider().add_span_processor(proc)
    yield exp
    proc.shutdown()


def test_request_and_job_share_one_trace(dsn, tmp_path, conn, spans):
    s = config.get()
    s.database_url, s.storage, s.fake_time_scale, s.fake_min_s = dsn, tmp_path, 0.0, 0.02
    with TestClient(create_app(s, encoder=object())) as c:
        r = c.post("/scenes", files=[("files", ("a.mp4", MP4, "video/mp4"))])
    tid = r.json()["trace_id"]
    assert r.headers["x-trace-id"] == tid
    assert Worker(s).run_once() == "ok"
    done = spans.get_finished_spans()
    by_name = {sp.name: sp for sp in done}
    fmt = lambda sp: format(sp.context.trace_id, "032x")
    assert fmt(by_name["POST /scenes"]) == tid
    assert fmt(by_name["job.run"]) == tid                                 # worker span continues the API request's trace
    stages = [sp for sp in done if sp.name.startswith("stage.")]
    assert len(stages) == 9 and all(fmt(sp) == tid for sp in stages)
    assert all(sp.parent.span_id == by_name["job.run"].context.span_id for sp in stages)
    splat = by_name["stage.splat"]
    assert splat.attributes["gpu_seconds"] == pytest.approx(747.1, abs=0.1) and splat.attributes["peak_vram_mib"] == 1949


def test_json_log_carries_trace_and_fields():
    tracing.setup("sq-test")
    rec = logging.LogRecord("sq.x", logging.INFO, __file__, 1, "hello %s", ("w",), None)
    rec.extra_fields = {"job_id": "j1"}
    with tracing.tracer().start_as_current_span("s") as sp:
        out = json.loads(JsonFormatter().format(rec))
    assert out["msg"] == "hello w" and out["job_id"] == "j1" and out["level"] == "info"
    assert out["trace_id"] == format(sp.get_span_context().trace_id, "032x")
