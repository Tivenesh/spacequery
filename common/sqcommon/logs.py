"""Structured JSON logs, one object per line, with trace_id/span_id from the active OpenTelemetry span."""
import json, logging, sys, time


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        d = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(r.created)) + f".{int(r.msecs):03d}Z",
             "level": r.levelname.lower(), "logger": r.name, "msg": r.getMessage()}
        try:
            from opentelemetry import trace
            ctx = trace.get_current_span().get_span_context()
            if ctx.is_valid:
                d["trace_id"] = format(ctx.trace_id, "032x"); d["span_id"] = format(ctx.span_id, "016x")
        except Exception:
            pass
        for k, v in getattr(r, "extra_fields", {}).items():
            d[k] = v
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return json.dumps(d, default=str)


def setup(level="INFO"):
    h = logging.StreamHandler(sys.stdout); h.setFormatter(JsonFormatter())
    root = logging.getLogger(); root.handlers[:] = [h]; root.setLevel(level)
    logging.getLogger("uvicorn.access").disabled = True      # our request span middleware logs the request line
    logging.getLogger("httpx").setLevel("WARNING")


def log(logger, msg, **fields):
    logger.info(msg, extra={"extra_fields": fields})
