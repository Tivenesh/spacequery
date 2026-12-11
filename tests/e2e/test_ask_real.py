"""Ask panel against the REAL LLM (qwen3:8b on Ollama, started on demand by the API) on a scene produced by the real worker.
Run manually (needs the GPU free of scans):  SQ_ASK_SCENE=<scene id> pytest tests/e2e/test_ask_real.py -s
Screenshots: .evidence/phase4/ask-*.png"""
import os, re
import httpx, pytest
from playwright.sync_api import sync_playwright, expect

WEB, API = "http://localhost:3100", "http://127.0.0.1:8100"
OUT = os.path.join(os.path.dirname(__file__), "..", "..", ".evidence", "phase4")


def scene_id():
    if os.environ.get("SQ_ASK_SCENE"):
        return os.environ["SQ_ASK_SCENE"]
    rows = httpx.get(API + "/scenes").json()
    real = [r for r in rows if r["status"] == "ready" and "real" in r["name"].lower()]
    if not real:
        pytest.skip("no ready scene named *real*; set SQ_ASK_SCENE")
    return real[0]["id"]


@pytest.fixture(scope="module")
def page():
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport={"width": 1440, "height": 900})
        pg.set_default_timeout(240000)
        yield pg
        b.close()


def test_two_real_questions(page):
    sid = scene_id()
    page.goto(f"{WEB}/scenes/{sid}")
    page.wait_for_selector('canvas[data-ready="true"]', timeout=180000)
    page.click("[data-testid=tab-ask]")
    page.screenshot(path=f"{OUT}/ask-0-panel.png")
    for i, q in enumerate(["Is there an apple in the scene?", "How many cookies are there?"], 1):
        page.fill("[data-testid=ask-input]", q)
        page.click("[data-testid=ask-submit]")
        try:                                                               # the live trace is open only while the model works (2-15 s)
            page.locator("[data-testid=turn]").nth(i - 1).locator("[data-testid=trace-step]").first.wait_for(state="visible", timeout=20000)
            page.screenshot(path=f"{OUT}/ask-{i}a-trace-live.png")
        except Exception:
            print(f"Q{i}: answer came back before a live-trace frame could be captured")
        page.wait_for_function(f"document.querySelectorAll('[data-testid=ask-answer]').length >= {i}", timeout=240000)
        expect(page.locator("[data-testid=ask-answer]").nth(i - 1)).to_be_visible()
        turn = page.locator("[data-testid=turn]").nth(i - 1)
        turn.locator("summary").click()                                     # expand the collapsed trace
        assert turn.locator("[data-testid=trace-step]").count() >= 1
        page.wait_for_timeout(3500)                                        # camera fly-to under software WebGL
        page.screenshot(path=f"{OUT}/ask-{i}b-answer.png")
        print(f"Q{i}:", page.locator("[data-testid=ask-answer]").nth(i - 1).inner_text()[:300].replace("\n", " | "))
    # the count question carries the "estimated" tag
    expect(page.locator("[data-testid=estimated-tag]").first).to_be_visible()
    assert page.locator("[data-testid=cite]").count() >= 1
