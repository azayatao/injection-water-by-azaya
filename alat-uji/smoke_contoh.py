# Uji asap contoh bawaan dengan three.js TIRUAN (three_mock.js). Bukan uji tampilan 3D asli.
import re, sys, shutil, subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright
W = Path(__file__).resolve().parent.parent; AU = W / "alat-uji"
THREE = (AU / "three_mock.js").read_text(); ORBIT = (AU / "orbit_mock.js").read_text()
sys.path.insert(0, str(W)); import export_viewer as ev, numpy as np
fails = []
def check(n, c, x=""):
    print(("PASS " if c else "FAIL ") + n + (f"  [{x}]" if x else "")); c or fails.append(n)
def route(pg):
    def h(r):
        u = r.request.url
        if u.endswith("three.module.js"): r.fulfill(body=THREE, content_type="text/javascript")
        elif "OrbitControls" in u: r.fulfill(body=ORBIT, content_type="text/javascript")
        else: r.abort()
    pg.route("https://unpkg.com/**", h)
num = lambda s: float(re.sub(r"[^\d,\-]", "", s.replace(".", "").replace("−", "-")).replace(",", "."))
with sync_playwright() as p:
    b = p.chromium.launch()
    for f in sorted((W / "contoh").glob("*.html")):
        ctx = b.new_context(viewport={"width": 1280, "height": 800}, locale="id-ID")
        ctx.add_init_script("localStorage.setItem('rv:tour','1');localStorage.setItem('rv:mode','full')")
        pg = ctx.new_page(); errs = []
        pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        route(pg); pg.goto(f.as_uri()); pg.wait_for_timeout(800)
        check(f"{f.name}: tanpa galat JS", not errs, str(errs[:2]))
        if f.name == "index.html":
            check("index: 4 kartu", pg.locator("a.card").count() == 4)
            check("index: catatan simulator mini", "bukan OPM Flow" in pg.inner_text("body"))
            continue
        check(f"{f.name}: catatan 'bukan OPM Flow' tampil", "bukan OPM Flow" in pg.inner_text("#note"))
        if "_vs_" in f.name:
            check(f"{f.name}: mode tebak terkunci", pg.is_visible("#predict") and not pg.is_visible("#sheet"))
            pg.click("#skip"); pg.wait_for_timeout(200)
        pg.evaluate("() => { const s = document.getElementById('slider'); s.value = s.max; s.dispatchEvent(new Event('input')); }")
        pg.wait_for_timeout(100)
        rf = num(pg.inner_text("#kv-RF").split("\n")[0].replace("%", ""))
        # rujukan numpy dari file biner B (atau A kalau tunggal)
        name = f.stem.replace("dasar_vs_", "")
        base = (W / "lab/_contoh" / name / "WATERFLOOD") if "_vs_" in f.name else next((W / "lab/_dasar").glob("*")) / "WATERFLOOD"
        s = ev.load_summary(f"{base}.SMSPEC", f"{base}.UNSMRY")["series"]
        exp = s["FOPT"][-1] / s["FOIP"][0] * 100
        check(f"{f.name}: RF akhir cocok numpy", abs(rf - exp) < 0.06, f"{rf} vs {exp:.2f}")
        pg.screenshot(path=f"/home/claude/scratch/shot_{f.stem}.png")
        ctx.close()
    b.close()
print("GAGAL:", fails or "tidak ada")
