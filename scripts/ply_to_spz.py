"""PLY -> SPZ with Spark's own writer (transcodeSpz), run in headless Chromium so the demo ships a ~10x smaller splat.
Usage: python scripts/ply_to_spz.py <in.ply> <out.spz> [maxSh=1] [fractionalBits=12]   (needs app/node_modules from `npm ci`)"""
import base64, http.server, shutil, sys, threading
from functools import partial
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
NM = ROOT / "app" / "node_modules"
HTML = """<!doctype html><script type="importmap">{"imports":{"three":"/three.module.js","three/addons/":"/addons/"}}</script>
<script type="module">
import { transcodeSpz, SplatFileType } from "/spark.module.js";
window.run = async (url, maxSh, fb) => {
  const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
  const r = await transcodeSpz({ inputs: [{ fileBytes: bytes, fileType: SplatFileType.PLY }], maxSh, fractionalBits: fb });
  let s = ""; const b = r.fileBytes; for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode.apply(null, b.subarray(i, i + 0x8000));
  return btoa(s);
};
window.ready = true;
</script>"""


def main(src, dst, max_sh=1, fb=12):
    d = ROOT / ".cache" / "spz"; d.mkdir(parents=True, exist_ok=True)
    shutil.copy(NM / "@sparkjsdev/spark/dist/spark.module.js", d / "spark.module.js")
    shutil.copy(NM / "three/build/three.module.js", d / "three.module.js")
    for f in (NM / "three/build").glob("three.core*.js"):
        shutil.copy(f, d / f.name)
    shutil.copy(src, d / "in.ply")
    (d / "index.html").write_text(HTML)
    class H(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path):                          # /addons/* -> three/examples/jsm/*
            if path.startswith("/addons/"):
                return str(NM / "three" / "examples" / "jsm" / path[len("/addons/"):].split("?")[0])
            return super().translate_path(path)
        def log_message(self, *a): pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(H, directory=str(d)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_page()
        pg.on("console", lambda m: print("console:", m.text[:200]))
        pg.on("pageerror", lambda e: print("pageerror:", str(e)[:300]))
        pg.goto(f"http://127.0.0.1:{port}/index.html")
        pg.wait_for_function("window.ready === true", timeout=60000)
        out = pg.evaluate("([u, s, f]) => window.run(u, s, f)", ["/in.ply", int(max_sh), int(fb)])
        Path(dst).write_bytes(base64.b64decode(out))
        b.close()
    srv.shutdown()
    print(f"{src} ({Path(src).stat().st_size/2**20:.1f} MB) -> {dst} ({Path(dst).stat().st_size/2**20:.1f} MB)")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], *(a[3:5]))
