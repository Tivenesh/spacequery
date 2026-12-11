import sys
from playwright.sync_api import sync_playwright
OUT = "C:/BuildUrWeb/SuperSplat-AI/spacequery/.evidence/phase4"
sid = sys.argv[1]
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": 1440, "height": 1000}); pg.set_default_timeout(180000)
    pg.goto("http://localhost:3100/ops"); pg.wait_for_function('document.documentElement.dataset.preload === "done"'); pg.wait_for_selector("[data-testid=stage-table]"); pg.wait_for_timeout(800)
    pg.screenshot(path=f"{OUT}/real-3-ops.png", full_page=True)
    pg.goto(f"http://localhost:3100/scenes/{sid}"); pg.wait_for_selector('canvas[data-ready="true"]'); pg.wait_for_timeout(1500)
    pg.fill("[data-testid=search-input]", "apple"); pg.click("[data-testid=search-submit]"); pg.wait_for_selector("[data-testid=hit]"); pg.wait_for_timeout(14000)
    pg.screenshot(path=f"{OUT}/real-2-search-apple.png")
    b.close()
