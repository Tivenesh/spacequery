# Worker = the phase-1 GPU image plus the queue client. Build context = spacequery/.
FROM spacequery:phase1
RUN pip install --no-cache-dir "psycopg[binary]==3.3.6" opentelemetry-api==1.44.0 opentelemetry-sdk==1.44.0 opentelemetry-exporter-otlp-proto-http==1.44.0
COPY common /app/common
COPY worker /app/worker
ENV PYTHONPATH=/app/common:/app/worker
WORKDIR /app
CMD ["python", "-m", "sqworker"]
