"""All settings come from env vars (12-factor); defaults suit local dev against `deploy/compose.yaml`."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # spacequery/


def _i(name, default):
    return int(os.environ.get(name, default))


def _f(name, default):
    return float(os.environ.get(name, default))


class Settings:
    def __init__(self):
        e = os.environ.get
        self.database_url = e("SQ_DATABASE_URL", "postgresql://sq:sq@127.0.0.1:55432/sq")
        self.storage = Path(e("SQ_STORAGE", str(ROOT / "storage")))
        self.web_origins = [o.strip() for o in e("SQ_WEB_ORIGINS", "http://localhost:3100,http://127.0.0.1:3100").split(",") if o.strip()]
        # upload limits
        self.max_video_mb = _i("SQ_MAX_VIDEO_MB", 512)
        self.max_image_mb = _i("SQ_MAX_IMAGE_MB", 25)
        self.max_images = _i("SQ_MAX_IMAGES", 400)
        self.min_images = _i("SQ_MIN_IMAGES", 3)
        self.max_total_mb = _i("SQ_MAX_TOTAL_MB", 1024)
        self.rate_limit_uploads = _i("SQ_RATE_UPLOADS", 6)          # uploads per window per client
        self.rate_limit_asks = _i("SQ_RATE_ASKS", 30)              # questions per window per client
        self.rate_limit_window_s = _i("SQ_RATE_WINDOW_S", 600)
        # queue
        self.lease_s = _f("SQ_LEASE_S", 30)
        self.max_attempts = _i("SQ_MAX_ATTEMPTS", 3)
        self.backoff_base_s = _f("SQ_BACKOFF_BASE_S", 5)
        self.backoff_cap_s = _f("SQ_BACKOFF_CAP_S", 300)
        # model (text tower on CPU in the API; same model + revision as pipeline/sq/models.py)
        self.text_model_dir = Path(e("SQ_TEXT_MODEL_DIR", str(ROOT / "storage" / "models" / "siglip2-base-patch16-224")))
        self.text_model_revision = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
        self.embed_dim = 768
        # worker
        self.fake = e("SQ_WORKER_MODE", "fake") == "fake"
        self.fake_source = Path(e("SQ_FAKE_SOURCE", str(ROOT / "data" / "teatime")))
        self.fake_time_scale = _f("SQ_FAKE_TIME_SCALE", 0.012)      # fake sleep = phase-1 wall seconds * scale
        self.fake_min_s = _f("SQ_FAKE_MIN_S", 0.4)                  # floor per stage so the UI timeline is watchable
        self.fake_colmap = Path(e("SQ_FAKE_COLMAP", str(ROOT / "data" / "lerf_ovs" / self.fake_source.name / "sparse" / "0")))
        self.pipeline_dir = Path(e("SQ_PIPELINE_DIR", str(ROOT / "pipeline")))
        self.preview_max = _i("SQ_PREVIEW_MAX_GAUSSIANS", 300000)    # browser preview splat size cap
        # observability
        self.otlp_endpoint = e("OTEL_EXPORTER_OTLP_ENDPOINT", "")
        self.service_name = e("OTEL_SERVICE_NAME", "spacequery")
        self.l4_usd_per_hour = _f("SQ_L4_USD_PER_HOUR", 0.74)       # Modal list price $0.000206/s x 3600 (modal.com/pricing, read 2026-12-11); estimate only

    @property
    def scenes_dir(self) -> Path:
        return self.storage / "scenes"

    @property
    def uploads_dir(self) -> Path:
        return self.storage / "uploads"


def get() -> Settings:
    return Settings()
