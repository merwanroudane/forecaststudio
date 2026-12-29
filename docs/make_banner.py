"""Draws the banner: the quantiles of a series that moves in waves, meets a break, and spreads out when volatility rises.
Usage: python docs/make_banner.py (needs playwright and Microsoft Edge). Writes docs/images/banner.png and ui/paths.svg."""
import math
from pathlib import Path

HERE = Path(__file__).parent
COLORS = ["#5B3FA8", "#3F5BD0", "#1E86DE", "#10A5C9", "#12B09A", "#4DBB5F", "#A9CB3A", "#FFC928", "#FFA51F", "#FF7F32", "#F9594B", "#EC3F72", "#B93A95"]
W, H, X0 = 1600, 560, 700


def paths(steps=260):
    """One ribbon for each quantile, the highest at the top; the ribbons are drawn from the outside to the centre."""
    n, out = len(COLORS), []
    L = W - X0 + 40
    for i in sorted(range(n), key=lambda i: -abs(i - (n - 1) / 2)):
        q = (i - (n - 1) / 2) / ((n - 1) / 2)                     # -1 .. 1
        P = []
        for k in range(steps + 1):
            u = k / steps
            x = X0 + u * L
            wave = 62 * math.sin(2 * math.pi * (1.55 * u + .08)) + 20 * math.sin(2 * math.pi * 4.1 * u + 1)
            shift = -74 / (1 + math.exp(-(u - .56) / .018)) + 40
            vol = 58 + 112 * math.exp(-((u - .30) / .11) ** 2) + 132 * math.exp(-((u - .82) / .12) ** 2)
            y = H / 2 + wave + shift + q * vol + 9 * q * math.sin(2 * math.pi * 3 * u)
            P.append(f"{x:.1f} {y:.1f}")
        out.append(f'<polyline points="{" ".join(P)}" fill="none" stroke="#fff" stroke-width="14" stroke-linejoin="round" stroke-linecap="round"/>')
        out.append(f'<polyline points="{" ".join(P)}" fill="none" stroke="{COLORS[i]}" stroke-width="9.5" stroke-linejoin="round" stroke-linecap="round"/>')
    return "".join(out)


BACK = "linear-gradient(100deg,#FFF9E6 0%,#FFF0BF 48%,#FFDFA0 78%,#FFCFA0 100%)"
PAGE = f"""<!doctype html><meta charset=utf-8><style>
*{{margin:0;box-sizing:border-box}}body{{width:{W}px;height:{H}px;background:{BACK};font-family:'Segoe UI',sans-serif;color:#3B2300;position:relative;overflow:hidden}}
svg{{position:absolute;inset:0}}.t{{position:absolute;left:72px;top:104px;width:600px}}
h1{{font-size:88px;line-height:.98;letter-spacing:-.03em;font-weight:800}}p{{font-size:29px;line-height:1.36;margin-top:26px;color:#5A3C12;max-width:560px}}
.b{{margin-top:34px;font-size:27px;font-weight:600;color:#A33C00}}</style>
<svg viewBox="0 0 {W} {H}">{paths()}</svg>
<div class=t><h1>Forecast<br>Studio</h1><p>Econometric models, machine learning, networks, hybrids, nowcasting and foresight, from the first look at a series to the long view.</p><div class=b>Dr Merwan Roudane</div></div>"""

if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    (HERE.parent / "ui" / "paths.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{X0 - 20} 0 {W - X0 + 20} {H}">{paths(130)}</svg>', encoding="utf8")
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge")
        g = b.new_page(viewport=dict(width=W, height=H), device_scale_factor=2)
        g.set_content(PAGE)
        g.screenshot(path=str(HERE / "images" / "banner.png"))
        b.close()
