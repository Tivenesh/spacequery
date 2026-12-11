"""Verifies the built static demo (app/out) in desktop Chromium and an iPhone-size WebKit viewport. No API, no DB, no worker: a plain file server.
Build first:  cd app && npm.cmd run build:demo      Run:  pytest tests/e2e/test_demo.py -s
Screenshots: .evidence/phase4/demo-*.png"""
import functools, http.server, os, threading
from pathlib import Path
import pytest
from PIL import Image
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "app" / "out"
EV = ROOT / ".evidence" / "phase4"
pytestmark = pytest.mark.skipif(not (OUT / "index.html").exists(), reason="build the demo first: cd app && npm run build:demo")


@pytest.fixture(scope="module")
def site():
    EV.mkdir(parents=True, exist_ok=True)

    class H(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory=str(OUT)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def distinct(path, box):
    return len(set(Image.open(path).convert("RGB").crop(box).resize((100, 80)).getdata()))


def run_flow(pg, site, tag, mobile):
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    failed = []
    pg.on("requestfailed", lambda r: failed.append(r.url))
    bad = []                                  # any 4xx/5xx (demo links are plain <a>, so no RSC segment fetches that a file server would 404)
    pg.on("response", lambda r: bad.append(r.url) if r.status >= 400 and "favicon" not in r.url else None)
    pg.set_default_timeout(120000)
    pg.goto(site + "/")
    pg.wait_for_function('document.documentElement.dataset.preload === "done"', timeout=30000)
    expect(pg.locator("[data-testid=demo-card]")).to_be_visible()
    assert pg.locator("[data-testid=upload-card]").count() == 0
    pg.screenshot(path=str(EV / f"demo-{tag}-1-home.png"))
    pg.locator("[data-testid=scene-list] a").first.click()
    pg.wait_for_url("**/scenes/**")
    pg.wait_for_selector('canvas[data-ready="true"]', timeout=180000)
    pg.wait_for_timeout(2500)
    pg.screenshot(path=str(EV / f"demo-{tag}-2-scene.png"))
    box = (0, 60, 360, 420) if mobile else (0, 80, 1000, 880)
    assert distinct(EV / f"demo-{tag}-2-scene.png", box) > 400, "splat canvas looks blank"
    # search (in-browser, precomputed query embedding): apple -> object 110 on teatime
    pg.fill("[data-testid=search-input]", "apple")
    pg.click("[data-testid=search-submit]")
    pg.wait_for_selector("[data-testid=hit]")
    assert pg.locator("[data-testid=hit]").first.get_attribute("data-obj") == "110"
    pg.wait_for_timeout(3500)
    pg.screenshot(path=str(EV / f"demo-{tag}-3-search-apple.png"))
    # a phrase outside the vocabulary: honest message, no crash
    pg.fill("[data-testid=search-input]", "quantum flux capacitor")
    pg.click("[data-testid=search-submit]")
    expect(pg.locator("[data-testid=search-error]")).to_contain_text("fixed vocabulary", timeout=20000)
    # ask: replay of a recorded real run
    pg.click("[data-testid=tab-ask]")
    expect(pg.locator("[data-testid=ask-banner]")).to_contain_text("Recorded run, qwen3:8b on RTX 5060")
    pg.locator("[data-testid=recorded-q]", has_text="Are the cookies on the plate?").click()
    pg.wait_for_selector("[data-testid=ask-answer]")
    expect(pg.locator("[data-testid=ask-answer]")).to_contain_text("cookies are on the plate")
    assert pg.locator("[data-testid=trace-step]").count() >= 3
    assert pg.locator("[data-testid=cite]").count() >= 1
    pg.wait_for_timeout(3500)
    pg.screenshot(path=str(EV / f"demo-{tag}-4-ask-replay.png"), full_page=mobile)
    pg.locator("[data-testid=recorded-q]", has_text="How many stuffed animals").click()
    pg.wait_for_function("document.querySelectorAll('[data-testid=ask-answer]').length >= 2")
    expect(pg.locator("[data-testid=estimated-tag]").first).to_be_visible()
    pg.screenshot(path=str(EV / f"demo-{tag}-5-ask-estimated.png"), full_page=mobile)
    real = [e for e in errors if "favicon" not in e and "DevTools" not in e and "status of 404" not in e]
    assert not bad, bad[:5]
    assert not real, real[:5]
    assert not [u for u in failed if "/demo/" in u], failed[:5]


@pytest.mark.timeout(600)
def test_desktop_chromium(site):
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        run_flow(b.new_page(viewport={"width": 1440, "height": 900}), site, "desktop", False)
        b.close()


@pytest.mark.timeout(600)
def test_iphone_webkit(site):
    with sync_playwright() as p:
        b = p.webkit.launch()
        ctx = b.new_context(**p.devices["iPhone 13"])
        run_flow(ctx.new_page(), site, "iphone", True)
        b.close()
