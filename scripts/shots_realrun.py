"""Screenshots of the real-run scene in the live app (dev server :3100 + API :8100): scene, apple, cookies. Software WebGL."""
import sys
from playwright.sync_api import sync_playwright
sid = sys.argv[1]
OUT = "C:/BuildUrWeb/SuperSplat-AI/spacequery/.evidence/phase4"
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    pg.set_default_timeout(180000)
    pg.goto(f"http://localhost:3100/scenes/{sid}")
    pg.wait_for_selector('canvas[data-ready="true"]')
    pg.wait_for_timeout(3000)
    pg.screenshot(path=f"{OUT}/real-1-scene.png")
    for name in ("apple", "cookies"):
        pg.fill("[data-testid=search-input]", name)
        pg.click("[data-testid=search-submit]")
        pg.wait_for_selector("[data-testid=hit]")
        pg.wait_for_timeout(6000)
        pg.screenshot(path=f"{OUT}/real-2-search-{name}.png")
        print(name, [h.get_attribute("data-obj") for h in pg.locator("[data-testid=hit]").all()])
    b.close()
