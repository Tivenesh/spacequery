CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS scenes (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  name        text NOT NULL,
  source_kind text NOT NULL CHECK (source_kind IN ('video','images')),
  status      text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued','processing','ready','failed','cancelled')),
  n_inputs    int  NOT NULL DEFAULT 0,
  input_bytes bigint NOT NULL DEFAULT 0,
  n_objects   int  NOT NULL DEFAULT 0,
  splat_file  text,
  meta        jsonb NOT NULL DEFAULT '{}',
  created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS jobs (
  id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  scene_id         uuid NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
  status           text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued','running','succeeded','failed','cancelled')),
  current_stage    text,
  attempts         int NOT NULL DEFAULT 0,
  max_attempts     int NOT NULL DEFAULT 3,
  run_after        timestamptz NOT NULL DEFAULT now(),
  lease_expires_at timestamptz,
  locked_by        text,
  cancel_requested boolean NOT NULL DEFAULT false,
  error            text,
  error_kind       text,
  traceparent      text,
  trace_id         text,
  created_at       timestamptz NOT NULL DEFAULT now(),
  started_at       timestamptz,
  finished_at      timestamptz
);
CREATE INDEX IF NOT EXISTS jobs_claimable ON jobs (run_after) WHERE status IN ('queued','running');
CREATE INDEX IF NOT EXISTS jobs_scene ON jobs (scene_id, created_at DESC);

CREATE TABLE IF NOT EXISTS job_events (
  id      bigserial PRIMARY KEY,
  job_id  uuid NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
  ts      timestamptz NOT NULL DEFAULT now(),
  kind    text NOT NULL,
  stage   text,
  message text,
  data    jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS job_events_job ON job_events (job_id, id);

CREATE TABLE IF NOT EXISTS objects (
  id          bigserial PRIMARY KEY,
  scene_id    uuid NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
  obj_id      int  NOT NULL,
  n_gaussians int  NOT NULL,
  n_views     int  NOT NULL DEFAULT 0,
  box_min     double precision[] NOT NULL,
  box_max     double precision[] NOT NULL,
  center      double precision[] NOT NULL,
  embedding   vector(768) NOT NULL,
  crops       text[] NOT NULL DEFAULT '{}',
  UNIQUE (scene_id, obj_id)
);
CREATE INDEX IF NOT EXISTS objects_scene ON objects (scene_id);
CREATE INDEX IF NOT EXISTS objects_embedding_hnsw ON objects USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS stage_metrics (
  id            bigserial PRIMARY KEY,
  job_id        uuid NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
  scene_id      uuid NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
  stage         text NOT NULL,
  outcome       text NOT NULL CHECK (outcome IN ('done','skipped','failed','cancelled')),
  attempt       int  NOT NULL,
  mode          text NOT NULL,                 -- 'real' or 'fake'
  started_at    timestamptz NOT NULL DEFAULT now(),
  duration_s    double precision NOT NULL,     -- wall time of this attempt (fake mode: the replay delay)
  gpu_seconds   double precision NOT NULL DEFAULT 0, -- real: measured wall of a GPU stage; fake: replayed from the phase-1 report
  peak_vram_mib int NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS stage_metrics_stage ON stage_metrics (stage, started_at);
