"""Runs pages without a browser and draws all their figures. Usage: python tests/calc.py key[@example][:opt=val;...] ...   FAM:lin1 for a family. -w warnings, -t tables"""
import os, re, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf8", errors="replace")
import logging; logging.disable(logging.CRITICAL)
import views.registry  # noqa: E402,F401  (an error here must be seen)
sys.stderr = open(os.devnull, "w")
from streamlit.testing.v1 import AppTest


def script(key, example):
    import streamlit as st
    from views import page as pg
    from views.registry import ALLPAGES
    from streamlit.delta_generator import DeltaGenerator
    st.page_link = lambda *a, **k: None
    DeltaGenerator.page_link = lambda *a, **k: None
    s = st.session_state

    class _D(dict):
        def __missing__(self, k): return k
        def __contains__(self, k): return True
    s["pages"] = _D()
    if "panel" not in s:
        pg.load_example(example)
    ALLPAGES[key][1]()


def test(spec):
    from views.registry import ALLPAGES
    key, _, o = spec.partition(":")
    ex = None
    if "@" in key:
        key, ex = key.split("@")
    t0 = time.time()
    at = AppTest.from_function(script, args=(key, ex or getattr(ALLPAGES[key][1], "example", None) or "sales"), default_timeout=170)
    at.run()
    er = lambda w: [f"{w}: {e.message[:300]}\n{''.join(e.stack_trace[-6:])[-1100:]}" for e in at.exception]
    msg = er("open")
    W = lambda: {w.key: w for g in ("selectbox", "multiselect", "number_input", "toggle", "text_input", "checkbox", "button_group", "slider") for w in at.get(g) if getattr(w, "key", None)}
    for a in filter(None, o.split(";")) if not msg else []:
        k, v = a.split("=", 1)
        m = [w for n, w in W().items() if re.fullmatch(rf"{key}_(m_{key}_[a-z]+_)?{k}_(\d+|own)", n)]
        if not m:
            msg.append(f"no option {k}; have {list(W())}"); break
        try:
            m[0].set_value(eval(v) if v[:1] in ".[('\"-0123456789TF" else v); at.run()
        except Exception as e:
            msg.append(f"set {a}: {type(e).__name__} {e}")
        msg += er("after " + a)
    if not msg:
        b = [b for b in at.button if b.key and b.key.startswith("btn_res")]
        if b:
            b[0].click(); at.run()
        msg += er("run")
    h = [str(getattr(q, "proto", q)) for q in at.get("html")]
    tabs = sum("<table" in q for q in h) + len(at.get("arrow_data_frame"))
    figs = len(at.get("plotly_chart"))
    e = [q.value[:250] for q in at.error]
    if e:
        e += [q.value[:300] for q in at.caption if q.value.startswith("Technical")]
    skip = [q.value[:230] for q in at.info if "could not be computed" in q.value]
    warn = [q.value[:220] for q in at.warning]
    print(("FAIL " if msg or e or not tabs else "ok   ") + f"{spec} {time.time() - t0:.1f}s tables {tabs} figures {figs}" + "".join("\n   " + q for q in msg + e) + "".join("\n   part: " + q for q in skip) + ("\n   warn: " + " | ".join(warn) if warn and "-w" in sys.argv else ""), flush=True)
    if "-t" in sys.argv:
        print("   " + " || ".join(q.value[:500] for q in at.success))
        for q in h:
            if "<table" in q:
                q = re.sub(r"</t[hd]>", " | ", q); q = re.sub(r"</tr>", "\n", q)
                print(re.sub(r"<[^>]+>", "", q)[:int(os.environ.get("CH", 1500))])


if __name__ == "__main__":
    for s in [a for a in sys.argv[1:] if not a.startswith("-")]:
        if s.startswith("FAM:"):
            from engine.fc import METHODS
            from views.registry import ALLPAGES
            for k, m in METHODS.items():
                if m.fam in s[4:].split(",") and k in ALLPAGES:
                    test(k)
        else:
            test(s)
