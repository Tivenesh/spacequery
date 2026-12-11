"""upload -> queue -> fake worker -> live progress -> scene viewer renders -> search highlights an object -> ops page.
Software WebGL (SwiftShader), so no GPU is touched. Screenshots land in .evidence/phase2/."""
import re
import pytest
from playwright.sync_api import sync_playwright, expect
from PIL import Image

WEB = "http://localhost:3100"
MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x01" * 4096
LIME = (223, 255, 0)


@pytest.fixture(scope="module")
def page(stack):
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport={"width": 1440, "height": 900})
        pg.errors = []
        pg.on("pageerror", lambda e: pg.errors.append(str(e)))
        pg.on("console", lambda m: pg.errors.append(m.text) if m.type == "error" else None)
        pg.set_default_timeout(60000)
        yield pg
        b.close()


def settled(pg):
    pg.wait_for_function('document.documentElement.dataset.preload === "done"', timeout=20000)
    pg.wait_for_timeout(400)


def lime_pixels(path, box):
    im = Image.open(path).convert("RGB").crop(box)
    px = im.getdata()
    return sum(1 for r, g, b in px if abs(r - LIME[0]) < 25 and g > 225 and b < 60)


def test_home_and_bad_upload(page, evidence, tmp_path):
    page.goto(WEB + "/")
    settled(page)
    page.screenshot(path=str(evidence / "01-home.png"))
    bad = tmp_path / "notes.txt"
    bad.write_bytes(b"hello")
    page.set_input_files("[data-testid=file-input]", str(bad))
    page.click("[data-testid=upload-submit]")
    expect(page.locator("[data-testid=upload-error]")).to_contain_text("unsupported file type")
    page.screenshot(path=str(evidence / "02-upload-rejected.png"))


def test_full_flow(page, evidence, tmp_path):
    page.errors.clear()                     # the previous test provoked a 415 on purpose
    f = tmp_path / "teatime-walkaround.mp4"
    f.write_bytes(MP4)
    page.goto(WEB + "/")
    settled(page)
    page.set_input_files("[data-testid=file-input]", str(f))
    page.fill("#scene-name", "e2e teatime")
    expect(page.locator("[data-testid=picked]")).to_have_text("teatime-walkaround.mp4")
    page.screenshot(path=str(evidence / "03-upload-picked.png"))
    page.click("[data-testid=upload-submit]")

    # live progress over SSE
    page.wait_for_url(re.compile(r"/jobs/[0-9a-f-]{36}$"))
    page.wait_for_selector("li[data-status=running]")
    page.wait_for_selector("li[data-stage=splat][data-status=running], li[data-stage=masks][data-status=running]")
    settled(page)
    page.screenshot(path=str(evidence / "04-job-progress.png"))
    expect(page.locator("[data-testid=job-status]")).to_have_text("Scene ready", timeout=90000)
    done = page.locator("li[data-status=done]").count()
    assert done == 9, f"all 9 stages done, got {done}"
    page.locator("details summary").click()
    page.screenshot(path=str(evidence / "05-job-done.png"), full_page=True)

    # scene viewer
    page.get_by_role("link", name=re.compile("open scene", re.I)).click()
    page.wait_for_url(re.compile(r"/scenes/[0-9a-f-]{36}$"))
    page.wait_for_selector('canvas[data-ready="true"]', timeout=120000)
    settled(page)
    page.wait_for_timeout(2500)
    shot = evidence / "06-scene.png"
    page.screenshot(path=str(shot))
    # the canvas is not blank: lots of distinct colours in the viewport area
    im = Image.open(shot).convert("RGB").crop((0, 80, 1000, 880)).resize((100, 80))
    assert len(set(im.getdata())) > 1500, "splat canvas looks blank"

    # search "apple": top hit is the apple object, box + label in lime
    page.fill("[data-testid=search-input]", "apple")
    page.click("[data-testid=search-submit]")
    page.wait_for_selector("[data-testid=hit]")
    assert page.locator("[data-testid=hit]").first.get_attribute("data-obj") == "110"
    expect(page.locator("[data-testid=pin-label]")).to_contain_text("apple")
    page.wait_for_timeout(3500)                                # camera fly-to
    shot = evidence / "07-search-apple.png"
    page.screenshot(path=str(shot))
    assert lime_pixels(shot, (0, 80, 1050, 890)) > 200, "no lime box/label drawn over the splat"
    expect(page.locator("[data-testid=pin-label]")).to_have_css("opacity", "1")

    # chip: cookies
    page.get_by_role("button", name="cookies", exact=True).click()
    page.wait_for_function("document.querySelector('[data-testid=result-meta]')?.textContent.includes('match')")
    page.wait_for_function("['2','12'].includes(document.querySelector('[data-testid=hit]')?.dataset.obj)")
    page.wait_for_timeout(6500)                                # software WebGL: the fly-to tween needs a few frames
    page.screenshot(path=str(evidence / "08-search-cookies.png"))

    # a query the scene cannot answer
    page.fill("[data-testid=search-input]", "grand piano")
    page.click("[data-testid=search-submit]")
    page.wait_for_timeout(1500)
    page.screenshot(path=str(evidence / "09-search-weak.png"))

    # home lists the new scene as ready
    page.goto(WEB + "/")
    settled(page)
    expect(page.locator("[data-testid=scene-list]")).to_contain_text("e2e teatime")
    page.screenshot(path=str(evidence / "10-home-with-scenes.png"))
    real_errors = [e for e in page.errors if "favicon" not in e and "DevTools" not in e]
    assert not real_errors, real_errors[:5]


def test_ops_page(page, evidence):
    page.goto(WEB + "/ops")
    settled(page)
    expect(page.locator("[data-testid=stage-table]")).to_contain_text("splat")
    expect(page.locator("[data-testid=fake-banner]")).to_be_visible()
    expect(page.locator("[data-testid=kpi-est-cost-per-scan]")).to_contain_text("$")
    page.wait_for_timeout(500)
    page.screenshot(path=str(evidence / "11-ops.png"), full_page=True)
