"""Minimal Ollama /api/chat client (stdlib only)."""
import json, os, time, urllib.request, urllib.error

URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("SQ_MODEL", "qwen3:8b")


def chat(messages, tools=None, model=None, fmt=None, think=False, num_ctx=8192, timeout=600, tries=3):
    body = {"model": model or MODEL, "messages": messages, "stream": False, "think": think,
            "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx}}
    if tools: body["tools"] = tools
    if fmt: body["format"] = fmt
    req = urllib.request.Request(URL + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if i == tries - 1: raise
            time.sleep(3)
