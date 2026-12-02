# Uji panel "Lab konsep" pada contoh/ dengan three.js TIRUAN (three_mock.js).
# Menguji: tanpa galat JS, angka Buckley-Leverett = hitungan numpy dari tabel yang sama,
# mode tebak terkunci menyembunyikan angka simulasi, dan angka simulasi muncul setelah dibuka.
import re, json, html, sys
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
W = Path(__file__).resolve().parent.parent; AU = W / "alat-uji"
THREE = (AU / "three_mock.js").read_text(); ORBIT = (AU / "orbit_mock.js").read_text()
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
num = lambda s: float(s.replace(".", "").replace(",", "."))

def data_of(f):
    t = f.read_text()
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', t, re.S)
    return json.loads(m.group(1))

def bl_ref(pr, P0, swi, mmul=1.0):
    T = np.array(pr["swof"]); sw, krw, kro = T[:, 0], T[:, 1], T[:, 2]
    iend = int(np.argmax(kro <= 0)) if (kro <= 0).any() else len(sw) - 1
    swmax = sw[iend]
    pv = np.array(pr["pvdo"]); muo = np.interp(P0, pv[:, 0], pv[:, 2]) * mmul
    pw, bw, cw, muw, cvw = pr["pvtw"]; X = cw * (P0 - pw); Y = (cw - cvw) * (P0 - pw)
    Bw = bw / (1 + X + X * X / 2); muw = bw * muw / (1 + Y + Y * Y / 2) / Bw
    def fw(s):
        w, o = np.interp(s, sw, krw), np.interp(s, sw, kro)
        return np.where(w <= 0, 0.0, 1 / (1 + (o / muo) * (muw / np.maximum(w, 1e-300))))
    fwi = float(fw(swi)); s = swi + (swmax - swi) * np.arange(1, 1501) / 1500
    m = (fw(s) - fwi) / (s - swi); k = int(np.argmax(m)); swf, slope = s[k], m[k]
    swbar = swf + (1 - float(fw(swf))) / slope
    return {"swf": swf, "pvibt": 1 / slope, "swbar": swbar, "Bw": Bw}

def outs(pg):
    return {d.split("\n")[0]: d.split("\n")[1] for d in pg.locator("#lkbody .out div").all_inner_texts()}

with sync_playwright() as p:
    b = p.chromium.launch()
    f = W / "contoh" / "dasar_vs_visko_x3.html"; D = data_of(f); B = D["compare"]
    check("props B ada dan μo PVDO ×3 dari deck", B["props"] and abs(B["props"]["pvdo"][0][2] / D["props"]["pvdo"][0][2] - 3) < 1e-9)
    for vw, name in (((1280, 800), "desktop"), ((390, 844), "HP")):
        ctx = b.new_context(viewport={"width": vw[0], "height": vw[1]}, locale="id-ID", color_scheme="dark" if name == "HP" else "light")
        ctx.add_init_script("localStorage.setItem('rv:tour','1');localStorage.setItem('rv:mode','simple');localStorage.removeItem('rv:lkTab')")
        pg = ctx.new_page(); errs = []
        pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        route(pg); pg.goto(f.as_uri()); pg.wait_for_timeout(800)
        check(f"{name}: tombol Lab terlihat saat terkunci", pg.is_visible("#btnLab") and pg.is_visible("#predict"))
        pg.click("#btnLab"); pg.wait_for_timeout(150)
        check(f"{name}: modal terbuka, pilihan A/B ada", pg.is_visible("#lk") and pg.locator("#lkcase button").count() == 2)
        check(f"{name}: tab kr menampilkan Swc/Sor", "Swc (air tak bergerak)" in outs(pg))
        pg.screenshot(path=f"/tmp/lab_{name}_kr.png")
        pg.locator("#lktabs button", has_text="Aliran fraksional").click(); pg.wait_for_timeout(150)
        o = outs(pg); txt = pg.inner_text("#lkbody")
        check(f"{name}: terkunci → tidak ada breakthrough simulasi", "Breakthrough simulasi" not in o and "terkunci" in txt, list(o))
        check(f"{name}: terkunci → perkiraan 1D tetap ada", "Breakthrough 1D (kasar)" in o)
        mt = re.search(r"Swi ([\d,]+) dan tekanan awal ([\d.,]+)", txt)
        swi, P0 = num(mt.group(1)), num(mt.group(2))
        # angka di layar dibulatkan; bandingkan dengan toleransi pembulatan
        r = bl_ref(B["props"], P0, swi)
        check(f"{name}: Sw front = numpy", abs(num(o["Sw di front"]) - r["swf"]) < 0.006, f'{o["Sw di front"]} vs {r["swf"]:.4f}')
        check(f"{name}: PVI breakthrough = numpy", abs(num(o["PVI saat breakthrough"]) - r["pvibt"]) < 0.006, f'{o["PVI saat breakthrough"]} vs {r["pvibt"]:.4f}')
        check(f"{name}: Sw rata-rata = numpy", abs(num(o["Sw rata-rata (Welge)"]) - r["swbar"]) < 0.006)
        # pengali μo: slider 1 (= ×2) harus sama dengan numpy μo ×2 dan menurunkan Sw front
        pg.evaluate("() => { const s = document.getElementById('lkmu'); s.value = 1; s.dispatchEvent(new Event('input')); }"); pg.wait_for_timeout(80)
        o2 = outs(pg); r2 = bl_ref(B["props"], P0, swi, 2.0)
        check(f"{name}: μo ×2 → Sw front = numpy dan lebih rendah", abs(num(o2["Sw di front"]) - r2["swf"]) < 0.006 and r2["swf"] < r["swf"])
        pg.screenshot(path=f"/tmp/lab_{name}_bl.png")
        pg.locator("#lktabs button", has_text="PVT").click(); pg.wait_for_timeout(150)
        check(f"{name}: PVT terkunci menyebut tekanan sekarang disembunyikan", "disembunyikan" in pg.inner_text("#lkbody"))
        pg.screenshot(path=f"/tmp/lab_{name}_pvt.png")
        check(f"{name}: Escape menutup", (pg.keyboard.press("Escape"), pg.wait_for_timeout(50), not pg.is_visible("#lk"))[2])
        # buka hasil: breakthrough simulasi muncul dan sama dengan FWCT > 1% dari data
        pg.click("#skip"); pg.wait_for_timeout(200)
        pg.click("#btnLab"); pg.locator("#lktabs button", has_text="Aliran fraksional").click(); pg.wait_for_timeout(150)
        o3 = outs(pg); sm = B["smry"]; i = next(k for k, v in enumerate(sm["series"]["FWCT"]) if v > 0.01)
        check(f"{name}: terbuka → breakthrough simulasi = data", o3.get("Breakthrough simulasi", "").replace("hari ", "") == f'{round(sm["time"][i]):,}'.replace(",", "."), o3.get("Breakthrough simulasi"))
        check(f"{name}: modal muat di layar", pg.evaluate("() => { const r = document.getElementById('lkcard').getBoundingClientRect(); return r.left >= 0 && r.right <= innerWidth; }"))
        check(f"{name}: tanpa galat JS", not errs, str(errs[:3]))
        ctx.close()
    # kasus tanpa SWOF: panel tidak error
    ctx = b.new_context(); ctx.add_init_script("localStorage.setItem('rv:tour','1')"); pg = ctx.new_page(); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    route(pg)
    t = f.read_text().replace('"props":{', '"props_x":{')
    tmp = Path("/tmp/noprops.html"); tmp.write_text(t); pg.goto(tmp.as_uri()); pg.wait_for_timeout(800)
    pg.click("#btnLab"); pg.wait_for_timeout(100)
    check("tanpa props: pesan SWOF tidak ditemukan, tanpa galat", "SWOF tidak ditemukan" in pg.inner_text("#lkbody") and not errs, str(errs[:2]))
    b.close()
print("GAGAL:", fails or "tidak ada")
sys.exit(1 if fails else 0)
