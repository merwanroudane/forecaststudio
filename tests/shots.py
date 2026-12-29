"""Pictures of pages. Usage: python tests/shots.py FOLDER address[:tab,tab] ...   (the app must run on port 8642). home and data are addresses too."""
import os, sys
from playwright.sync_api import sync_playwright
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="msedge"); err = []
    for spec in sys.argv[2:]:
        u, _, tabs = spec.partition(":")
        g = b.new_page(viewport=dict(width=1360, height=1000))
        g.on("pageerror", lambda e: err.append(str(e)[:200]))
        g.goto("http://localhost:8642/" + ("" if u == "home" else u)); g.locator(".pv-head, .pv-hero").first.wait_for(timeout=60000); g.wait_for_timeout(1500)
        e = g.get_by_role("button", name="Load the example").first
        if u != "home" and e.count():
            e.click(); g.wait_for_timeout(2500)
        r = g.locator("[class*=st-key-btn_res] button")
        if r.count():
            r.first.click(); g.get_by_text("Computed in").wait_for(timeout=110000); g.wait_for_timeout(1500)
        T = g.locator("[data-testid=stMain] [role=tab]")
        for i in ([int(k) for k in tabs.split(",")] if tabs else [0]):
            if T.count() > i:
                T.nth(i).click(); g.wait_for_timeout(1200)
            h = g.evaluate("document.querySelector('[data-testid=stMain] .block-container, [data-testid=stMainBlockContainer]').scrollHeight")
            g.set_viewport_size(dict(width=1360, height=min(int(h) + 80, 5200))); g.wait_for_timeout(1500)
            g.screenshot(path=f"{out}/{u}_{i}.png")
        x = g.locator("[data-testid=stException]")
        print(u, "tabs", T.count(), "exceptions", x.count(), [x.nth(k).inner_text()[:300] for k in range(x.count())], flush=True)
        g.close()
    print("page errors", err); b.close()
