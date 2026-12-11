# SpaceQuery API (CPU). Build context = spacequery/ :  docker compose -f deploy/compose.yaml --profile full build api
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
COPY api/requirements.txt /tmp/requirements.txt
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt
COPY common /app/common
COPY api /app/api
COPY agent /app/agent
ENV PYTHONPATH=/app/common:/app/api:/app
WORKDIR /app
EXPOSE 8100
CMD ["uvicorn", "sqapi.asgi:app", "--host", "0.0.0.0", "--port", "8100"]
