"""Local LLM (Ollama) lifecycle for the Ask panel. The GPU is shared: Ollama and the scan pipeline must never run together, so
the LLM is started on demand, refused while a real-mode job holds the GPU, and stopped again after SQ_LLM_IDLE_S idle seconds."""
import json, logging, os, subprocess, threading, time, urllib.request

L = logging.getLogger("sq.llm")


class LlmCtl:
    def __init__(self, url=None, container=None, model=None, idle_s=None):
        self.url = (url or os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.container = os.environ.get("SQ_OLLAMA_CONTAINER", "sq-ollama") if container is None else container   # "" = never manage a container
        self.model = model or os.environ.get("SQ_MODEL", "qwen3:8b")
        self.idle_s = float(os.environ.get("SQ_LLM_IDLE_S", "600")) if idle_s is None else idle_s
        self.last_used = time.time()
        self.started_by_us = False
        self._lock = threading.Lock()
        self._t = None

    def up(self, timeout=2.0) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/api/tags", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def has_model(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/api/tags", timeout=3) as r:
                names = [m["name"] for m in json.loads(r.read()).get("models", [])]
            return self.model in names
        except Exception:
            return False

    def touch(self):
        self.last_used = time.time()

    def ensure(self, wait_s=60.0) -> tuple[bool, str]:
        """-> (ok, message). Starts the container when Ollama is down and a container name is configured."""
        if self.up():
            return True, "up"
        if not self.container:
            return False, f"The language model server at {self.url} is not reachable. Start Ollama and try again."
        with self._lock:
            if not self.up():
                try:
                    p = subprocess.run(["docker", "start", self.container], capture_output=True, text=True, timeout=60)
                except Exception as e:
                    return False, f"Could not start the LLM container ({type(e).__name__}). Is Docker running?"
                if p.returncode != 0:
                    return False, f"Could not start container '{self.container}': {(p.stderr or p.stdout).strip()[:160]}"
                self.started_by_us = True
                t0 = time.time()
                while time.time() - t0 < wait_s and not self.up():
                    time.sleep(1)
                if not self.up():
                    return False, f"The LLM container started but did not answer within {int(wait_s)} s."
        self.touch()
        self._ensure_idle_thread()
        return True, "started"

    def stop(self):
        if self.container:
            subprocess.run(["docker", "stop", self.container], capture_output=True, timeout=60)
            self.started_by_us = False

    def _ensure_idle_thread(self):
        if self._t or not self.started_by_us or self.idle_s <= 0:
            return
        def loop():
            while True:
                time.sleep(15)
                if self.started_by_us and time.time() - self.last_used > self.idle_s:
                    L.info("stopping idle LLM container"); self.stop()
                    self._t = None
                    return
        self._t = threading.Thread(target=loop, daemon=True); self._t.start()
