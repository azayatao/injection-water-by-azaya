#!/usr/bin/env python3
"""Ukur performa viewer dengan grid sintetis TIRUAN (mockflow) dan three.js TIRUAN.
Pemakaian: python3 perf.py <folder-kode> <ukuran...>     mis. perf.py ~/work 25x25x10 50x50x20 100x100x50
Variabel: MOCK_STEPS (bawaan 20). Waktu browser = kerja CPU JavaScript (parse, geometri, pewarnaan);
GPU tidak ikut terukur karena three.js tiruan tidak menggambar apa pun."""
import importlib.util, os, re, subprocess, sys, time
from pathlib import Path

code = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("evm", code / "export_viewer.py"); ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
sys.path.insert(0, str(code)); import lab
ROOT = Path("/home/claude/perf"); ROOT.mkdir(exist_ok=True)
deck0 = (code / "WATERFLOOD.DATA").read_text(encoding="latin-1")
steps = os.environ.get("MOCK_STEPS", "20")
THREE = (HERE / "three_mock.js").read_text(); ORBIT = (HERE / "orbit_mock.js").read_text()

def case(size):
    nx, ny, nz = map(int, size.split("x"))
    d = ROOT / f"{size}_{steps}"
    if not (d / "WATERFLOOD.UNRST").exists():
        d.mkdir(exist_ok=True)
        txt = re.sub(r"DIMENS\s*\n\s*10 10 3 /", f"DIMENS\n  {nx} {ny} {nz} /", deck0)
        txt = txt.replace("PROD  G1  10  10", f"PROD  G1  {nx}  {ny}").replace("PROD  10  10  1  3", f"PROD  {nx}  {ny}  1  {nz}")
        (d / "WATERFLOOD.DATA").write_text(lab.add_outputs(txt)[0], encoding="latin-1")
        subprocess.run([sys.executable, str(HERE / "mockflow.py"), "WATERFLOOD.DATA"], cwd=d, check=True,
                       env={**os.environ, "MOCK_STEPS": steps, "PYTHONPATH": str(code)}, stdout=subprocess.DEVNULL)
    return d / "WATERFLOOD"

from playwright.sync_api import sync_playwright
rows = []
with sync_playwright() as p:
    br = p.chromium.launch(args=["--enable-precise-memory-info", "--js-flags=--max-old-space-size=8192"])
    for size in sys.argv[2:]:
        base = case(size); out = base.parent / f"viewer_{code.name}.html"
        t0 = time.time()
        try:
            ev.make_viewer(base, None, out)
        except MemoryError:
            rows.append((size, "MemoryError", "", "", "", "")); continue
        tpy = time.time() - t0; mb = out.stat().st_size / 1e6
        pg = br.new_page(viewport={"width": 1280, "height": 800})
        pg.add_init_script("localStorage.setItem('rv:tour','1');localStorage.setItem('rv:mode','full')")
        def h(r):
            u = r.request.url
            r.fulfill(body=THREE if u.endswith("three.module.js") else ORBIT, content_type="text/javascript")
        pg.route("https://unpkg.com/**", h)
        errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
        t0 = time.time()
        try:
            pg.goto(out.as_uri(), timeout=600000)
            pg.wait_for_function("window.__renders >= 1", timeout=600000, polling=100)
            tload = time.time() - t0
            mem = pg.evaluate("performance.memory ? performance.memory.usedJSHeapSize / 1e6 : -1")
            tris = pg.evaluate("window.__draw.reduce((a, d) => a + d.tris, 0)")
            tstep = pg.evaluate("""() => { const s = document.getElementById('slider'), t = performance.now(); for (let i = 1; i <= 5; i++) { s.value = i; s.dispatchEvent(new Event('input')); } return (performance.now() - t) / 5; }""")
            tthr = pg.evaluate("""() => { const c = document.getElementById('swThr'), t = performance.now(); c.checked = true; c.dispatchEvent(new Event('change')); const s = document.getElementById('slider'); s.value = 3; s.dispatchEvent(new Event('input')); return performance.now() - t; }""")
            rows.append((size, f"{tpy:.1f}", f"{mb:.1f}", f"{tload:.1f}", f"{mem:.0f}", f"{tstep:.0f}", f"{tthr:.0f}", f"{tris:.0f}", "; ".join(errs[:1])))
        except Exception as e:
            rows.append((size, f"{tpy:.1f}", f"{mb:.1f}", "GAGAL", str(e)[:80]))
        pg.close()
print("ukuran | python s | HTML MB | muat browser s | heap MB | ganti langkah ms | filter ambang ms | segitiga | galat")
for r in rows: print(" | ".join(map(str, r)))
