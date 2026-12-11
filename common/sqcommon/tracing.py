"""OpenTelemetry setup. Spans always exist (so logs get trace ids); they are exported only when
OTEL_EXPORTER_OTLP_ENDPOINT is set (Jaeger all-in-one in compose, OTLP/HTTP on :4318)."""
from opentelemetry import trace
from opentelemetry.propagate import inject, extract
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

_done = False


def setup(service_name: str, endpoint: str = ""):
    global _done
    if _done:
        return
    prov = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        prov.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")))
    trace.set_tracer_provider(prov)
    _done = True


def tracer(name="spacequery"):
    return trace.get_tracer(name)


def current_traceparent():
    """(traceparent header, trace id hex) of the active span, to store on a job row."""
    h = {}
    inject(h)
    ctx = trace.get_current_span().get_span_context()
    return h.get("traceparent"), (format(ctx.trace_id, "032x") if ctx.is_valid else None)


def context_from_traceparent(tp):
    return extract({"traceparent": tp}) if tp else None
