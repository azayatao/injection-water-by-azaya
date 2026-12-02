"""Uji antarmuka viewer dengan Playwright + three.js TIRUAN (three_mock.js, orbit_mock.js) + hasil Flow TIRUAN (mockflow).
Siapkan dulu:  python3 buat_fixture.py <folder-kode> <deck.DATA>      lalu:  python3 ui_test.py <folder-kode>
Lulus di sini TIDAK menjamin three.js asli dan OPM Flow asli berperilaku sama."""
import os, re, shutil, sys, tempfile
import numpy as np
from pathlib import Path
from playwright.sync_api import sync_playwright

CODE = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/work").resolve()
sys.path.insert(0, str(CODE))
import export_viewer as ev

HERE = Path(__file__).resolve().parent
T = Path("/home/claude/test")
THREE = (HERE / "three_mock.js").read_text(); ORBIT = (HERE / "orbit_mock.js").read_text()
num = lambda s: float(re.sub(r"[^\d,\-]", "", s.replace(".", "").replace("−", "-")).replace(",", "."))
fails = []
def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""))
    if not cond: fails.append(name)

def route(page, offline=False):
    if offline:  # semua jaringan diblokir: viewer harus berjalan dari file saja
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(("file:", "data:", "blob:")) else r.abort())
        return
    def h(r):
        u = r.request.url
        if u.endswith("three.module.js"): r.fulfill(body=THREE, content_type="text/javascript")
        elif "OrbitControls" in u: r.fulfill(body=ORBIT, content_type="text/javascript")
        else: r.abort()
    page.route("https://unpkg.com/**", h)

def open_page(p, f, mobile=False, fresh=False, offline=False, block_cdn=False, wait=700):
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": 390, "height": 844} if mobile else {"width": 1280, "height": 800}, locale="id-ID", has_touch=mobile)
    if not fresh:  # pengguna lama: tur sudah dilihat, mode lengkap
        ctx.add_init_script("localStorage.setItem('rv:tour','1');localStorage.setItem('rv:mode','full')")
    pg = ctx.new_page(); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    if block_cdn: pg.route("https://unpkg.com/**", lambda r: r.abort())
    else: route(pg, offline)
    pg.goto((T / f).as_uri()); pg.wait_for_timeout(wait)
    return b, pg, errs

def set_time(pg, i):
    pg.evaluate("i => { const s = document.getElementById('slider'); s.value = i; s.dispatchEvent(new Event('input')); }", i)
def kpi(pg, k): return num(pg.inner_text(f"#kv-{k}").split("\n")[0].replace("%", ""))
def info_text(pg):
    pg.evaluate("() => document.querySelectorAll('#infobody details').forEach(d => d.open = true)")
    return pg.inner_text("#info")

# ---------- rujukan numpy independen (dibaca langsung dari file biner, bukan dari HTML)
def ref(base):
    nx, ny, nz, corners, act = ev.load_grid(f"{base}.EGRID")
    raw = ev.load_restart(f"{base}.UNRST", act)
    pv = ev.load_init(ev.find(base, "INIT"), act) if ev.find(base, "INIT") else None
    return dict(dims=(nx, ny, nz), corners=corners, act=act, sw=[r["SWAT"] for r in raw], pv=pv)

def faces(vis, dims):
    """jumlah muka luar dari himpunan sel tampak (hitung ulang secara independen dengan numpy)"""
    nx, ny, nz = dims; v = vis.reshape(nz, ny, nx); n = 0
    for ax in range(3):
        pad = np.pad(v, [(1, 1) if a == ax else (0, 0) for a in range(3)])
        lo = np.take(pad, range(0, pad.shape[ax] - 2), axis=ax); hi = np.take(pad, range(2, pad.shape[ax]), axis=ax)
        n += int((v & ~lo).sum() + (v & ~hi).sum())
    return n

with sync_playwright() as p:
    # ------------------------------------------------------------ 1. satu skenario, data lengkap
    base = next((T / "labcase/lab/_dasar").glob("*")) / "WATERFLOOD"
    d, _ = ev.build(base); R = ref(base)
    b, pg, errs = open_page(p, "single.html")
    check("tanpa galat JS (single)", not errs, str(errs[:3]))
    ser = d["smry"]["series"]; act = R["act"]; sw = R["sw"]; pv = np.nan_to_num(R["pv"])
    ok = act
    for i in (10, 60, 100):
        set_time(pg, i); pg.wait_for_timeout(60)
        rf_exp = ser["FOPT"][i] / ser["FOIP"][0] * 100
        vrrc_exp = ser["FVIT"][i] / ser["FVPT"][i]
        sweep_exp = (pv[ok] * ((sw[i][ok] - sw[0][ok]) >= 0.05 - 1e-9)).sum() / pv[ok].sum() * 100
        check(f"RF langkah {i}", abs(kpi(pg, "RF") - rf_exp) < 0.06, f"{kpi(pg,'RF')} vs {rf_exp:.2f}")
        check(f"VRR kumulatif langkah {i}", abs(kpi(pg, "VRRC") - vrrc_exp) < 0.006, f"{kpi(pg,'VRRC')} vs {vrrc_exp:.3f}")
        check(f"sapuan langkah {i}", abs(kpi(pg, "SWEEP") - sweep_exp) < 0.06, f"{kpi(pg,'SWEEP')} vs {sweep_exp:.2f}")
    set_time(pg, 5); pg.wait_for_timeout(60)
    for thr in (0.05, 0.20):
        pg.evaluate("v => { const s = document.getElementById('sweepthr'); s.value = v; s.dispatchEvent(new Event('input')); }", int(thr * 100))
        e = (pv[ok] * ((sw[5][ok] - sw[0][ok]) >= thr - 1e-9)).sum() / pv[ok].sum() * 100
        check(f"ambang {thr:.2f} pada langkah 5 (sapuan belum penuh)", abs(kpi(pg, "SWEEP") - e) < 0.06, f"{kpi(pg,'SWEEP')} vs {e:.2f}")
    pg.evaluate("() => { const s = document.getElementById('sweepthr'); s.value = 5; s.dispatchEvent(new Event('input')); }")
    st = sw[100]; so0 = (pv[ok] * (1 - sw[0][ok])).sum(); so1 = (pv[ok] * (1 - st[ok])).sum()
    check("RF FOPT/FOIP ≈ RF dari So restart", abs((1 - so1 / so0) * 100 - ser["FOPT"][100] / ser["FOIP"][0] * 100) < 0.2)
    names = pg.inner_text("#propseg")
    check("tombol properti", all(x in names for x in ["Tekanan", "Sw", "So", "ΔSw", "ΔP"]), names.replace("\n", "|"))
    pg.click("#propseg >> text=ΔSw"); pg.wait_for_timeout(60)
    check("legenda ΔSw dimulai 0", pg.inner_text("#lmin").strip() in ("0,000", "0", "-0,000"), pg.inner_text("#lmin"))
    pg.click("#propseg >> text=ΔP"); pg.wait_for_timeout(60)
    lmin, lmax = num(pg.inner_text("#lmin")), num(pg.inner_text("#lmax"))
    check("legenda ΔP simetris", abs(lmin + lmax) < 1e-6 and lmax > 0, f"{lmin}..{lmax}")
    # peta 2D
    pg.click("#grab") if "collapsed" in pg.get_attribute("#sheet", "class") else None
    pg.click("#viewseg >> text=Peta 2D"); pg.wait_for_timeout(150)
    check("peta 2D tampil", pg.is_visible("#mapbox") and not pg.is_visible("#chartwrap"))
    px = pg.evaluate("""() => { const c = document.querySelector('#maps canvas'); const g = c.getContext('2d'); const d = g.getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i+3] > 0 && (d[i] !== d[i+1] || d[i+1] !== d[i+2])) n++; return n; }""")
    check("kanvas peta berisi warna", px > 500, str(px))
    box = pg.eval_on_selector("#maps canvas", "e => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }")
    pg.mouse.move(box[0] + box[2] / 2, box[1] + box[3] / 2); pg.wait_for_timeout(60)
    check("info hover peta", "Sel [" in pg.inner_text("#mapinfo"), pg.inner_text("#mapinfo"))
    pg.click("#mapmode >> text=Irisan i"); pg.evaluate("() => { const s = document.getElementById('mapidx'); s.value = 3; s.dispatchEvent(new Event('input')); }")
    pg.wait_for_timeout(100)
    check("irisan i=3", "kolom i = 3" in pg.inner_text("#mapidxv"), pg.inner_text("#mapidxv"))
    # sorot di 3D + tooltip memakai indeks sel
    nx, ny, nz = R["dims"]
    allc = R["corners"][act].reshape(-1, 3); ctr = (allc.min(0) + allc.max(0)) / 2; span = (allc.max(0) - allc.min(0))[:2].max()
    def tip_at(i, j):
        cc = R["corners"][(j - 1) * nx + (i - 1)].mean(0)
        pg.evaluate("r => window.__ray = r", {"o": [(cc[0] - ctr[0]) / span, 50, (cc[1] - ctr[1]) / span], "d": [0, -1, 0]})
        pg.mouse.move(600 + (i % 2), 150 + (j % 2)); pg.mouse.move(640, 160 + (i + j) % 3); pg.wait_for_timeout(80)
        return pg.inner_text("#tip") if pg.is_visible("#tip") else ""
    def drawn(): return pg.evaluate("window.__draw")[0]
    K = np.arange(nx * ny * nz) // (nx * ny) + 1; I = np.arange(nx * ny * nz) % nx + 1
    pg.click("#mapmode >> text=Peta (lapisan)")
    t = tip_at(5, 5); check("tooltip tanpa filter menunjuk lapisan teratas", re.search(r"Sel \[5, 5, 1\]", t) is not None, t.split("\n")[0])
    pg.evaluate("() => { const s = document.getElementById('mapidx'); s.value = 2; s.dispatchEvent(new Event('input')); }")
    pg.check("#maphl"); pg.wait_for_timeout(100)
    t = tip_at(4, 5); check("sorot lapisan 2: tooltip menunjuk k=2", re.search(r"Sel \[4, 5, 2\]", t) is not None, t.split("\n")[0])
    t = tip_at(5, 5); check("sel tidak aktif [5,5,2] tidak digambar (sinar menembus)", t == "", repr(t[:30]))
    exp = faces(act & (K == 2), R["dims"])
    check("lapisan 2: hanya muka luar digambar", drawn()["tris"] == 2 * exp and not drawn()["indexed"], f"{drawn()} vs {2*exp}")
    pg.click("#mapmode >> text=Irisan i"); pg.evaluate("() => { const s = document.getElementById('mapidx'); s.value = 4; s.dispatchEvent(new Event('input')); }"); pg.wait_for_timeout(100)
    t = tip_at(4, 7); check("irisan i=4: kolom i=4 kena", re.search(r"Sel \[4, 7, 1\]", t) is not None, t.split("\n")[0])
    t = tip_at(6, 7); check("irisan i=4: kolom i=6 tidak kena", t == "", repr(t[:30]))
    check("irisan i=4: jumlah muka", drawn()["tris"] == 2 * faces(act & (I == 4), R["dims"]), str(drawn()))
    pg.uncheck("#maphl"); pg.wait_for_timeout(80)
    full = faces(act, R["dims"])
    check("sorot dimatikan: muka luar seluruh grid", drawn()["tris"] == 2 * full, f"{drawn()} vs {2*full} (dulu {12*nx*ny*nz})")
    # filter ambang pada Sw
    pg.evaluate("() => document.querySelectorAll('#propseg button')[1].click()")
    set_time(pg, 30); pg.evaluate("v => { const c = document.getElementById('swThr'); c.checked = v; c.dispatchEvent(new Event('change')); }", True)
    pg.evaluate("() => { const s = document.getElementById('thr'); s.value = 50; s.dispatchEvent(new Event('input')); }"); pg.wait_for_timeout(100)
    lo = min(np.nanmin(x) for x in sw); hi = max(np.nanmax(x) for x in sw); cut = lo + 0.5 * (hi - lo)
    vis = act & (np.nan_to_num(sw[30], nan=-1) >= cut)
    check("filter Sw ≥ ambang: jumlah muka", drawn()["tris"] == 2 * faces(vis, R["dims"]), f"{drawn()['tris']/2} vs {faces(vis, R['dims'])}, {vis.sum()} sel")
    t = tip_at(1, 1); hit_ok = (t == "") == (not vis[0 + 0] and not vis[nx * ny] and not vis[2 * nx * ny])
    check("filter: tooltip konsisten dengan sel tampak", hit_ok or "Sel [1, 1," in t, t.split("\n")[0])
    pg.evaluate("v => { const c = document.getElementById('swThr'); c.checked = v; c.dispatchEvent(new Event('change')); }", False)
    # panel belajar
    pg.keyboard.press("Escape"); pg.click("#btnInfo"); pg.wait_for_timeout(100)
    check("panel belajar berlapis: detail tertutup awalnya", pg.evaluate("[...document.querySelectorAll('#infobody details')].every(d => !d.open)"))
    info = info_text(pg)
    check("panel belajar memuat analisis", all(x in info for x in ["Faktor perolehan (RF)", "Efisiensi sapuan", "VRR", "FOPT ÷ FOIP awal", "PORV dari file .INIT", "Glosarium"]))
    set_time(pg, 31); pg.wait_for_timeout(80)
    check("detail yang dibuka tetap terbuka saat waktu berubah", pg.evaluate("[...document.querySelectorAll('#infobody details')].every(d => d.open)"))
    pg.screenshot(path="shot_single.png")
    pg.keyboard.press("Escape")
    # glosarium di KPI
    pg.hover("#kpis .term >> nth=0"); pg.wait_for_timeout(60)
    check("glosarium muncul saat istilah KPI diarahkan", pg.is_visible("#gloss") and len(pg.inner_text("#gloss")) > 30, pg.inner_text("#gloss")[:60])
    b.close()

    # ------------------------------------------------------------ 2. A/B
    b, pg, errs = open_page(p, "ab.html")
    check("tanpa galat JS (A/B)", not errs, str(errs[:3]))
    set_time(pg, 80); pg.wait_for_timeout(80)
    check("KPI selisih A/B muncul", "selisih" in pg.inner_text("#kb-RF"), pg.inner_text("#kb-RF"))
    check("A/B: dua mesh digambar", len(pg.evaluate("window.__draw")) == 2)
    pg.click("#grab") if "collapsed" in pg.get_attribute("#sheet", "class") else None
    pg.click("#viewseg >> text=Peta 2D"); pg.wait_for_timeout(150)
    check("dua kanvas peta (A dan B)", pg.locator("#maps canvas").count() == 2)
    pg.evaluate("() => document.querySelectorAll('#propseg button')[4].click()"); pg.wait_for_timeout(100)
    pg.screenshot(path="shot_ab.png")
    b.close()

    # ------------------------------------------------------------ 3. tebak terkunci
    b, pg, errs = open_page(p, "tebak.html")
    check("tanpa galat JS (tebak)", not errs, str(errs[:3]))
    check("sheet tersembunyi saat terkunci", not pg.is_visible("#sheet"))
    pg.evaluate("() => document.querySelectorAll('#propseg button')[3].click()"); pg.wait_for_timeout(100)
    check("rentang ΔSw disembunyikan saat terkunci", pg.inner_text("#lmax").strip() == "–", pg.inner_text("#lmax"))
    pg.click("#btnInfo"); pg.wait_for_timeout(100); info = info_text(pg)
    check("info terkunci: ada definisi, tanpa VRR sesaat", "Efisiensi sapuan" in info and "VRR sesaat" not in info)
    check("info terkunci: tanpa nilai RF/sapuan/VRR saat ini", not re.search(r"faktor perolehan \d|sapuan \d|VRR sesaat \d", info))
    leaked = re.findall(r"(?i)tembus pada|breakthrough[^.]*hari", info); check("info terkunci tidak menyebut waktu breakthrough", not leaked, str(leaked))
    pg.keyboard.press("Escape")
    pg.keyboard.press("ArrowRight"); pg.wait_for_timeout(60)
    check("panah kanan tidak menggeser waktu saat terkunci", pg.eval_on_selector("#slider", "e => +e.value") == 0)
    b.close()

    # ------------------------------------------------------------ 4. tur pertama kali + mode sederhana
    b, pg, errs = open_page(p, "single.html", fresh=True)
    check("tanpa galat JS (pengguna baru)", not errs, str(errs[:3]))
    check("tur muncul saat pertama dibuka", pg.is_visible("#tourcard"))
    n = int(re.search(r"dari (\d+)", pg.inner_text("#tourn")).group(1)); check("tur 3 sampai 6 langkah", 3 <= n <= 6, str(n))
    titles = []
    for _ in range(n):
        titles.append(pg.inner_text("#tourtitle")); pg.click("#tournext"); pg.wait_for_timeout(40)
    check("tur selesai dan tertutup", not pg.is_visible("#tourcard"), "|".join(titles))
    check("mode sederhana bawaan untuk pengguna baru", "simple" in (pg.get_attribute("body", "class") or ""))
    vis_kpi = pg.evaluate("[...document.querySelectorAll('.kpi')].filter(e => e.offsetParent).length")
    check("mode sederhana: tepat 3 angka utama", vis_kpi == 3, str(vis_kpi))
    check("mode sederhana: grafik dan chip tersembunyi", not pg.is_visible("#chartwrap") and not pg.is_visible("#chips"))
    vprops = pg.evaluate("[...document.querySelectorAll('#propseg button')].filter(e => e.offsetParent).map(e => e.textContent)")
    check("mode sederhana: properti Tekanan dan Sw saja", vprops == ["Tekanan", "Sw"], str(vprops))
    pg.click("#btnSet"); pg.click("#modeseg >> text=Lengkap"); pg.wait_for_timeout(80)
    check("pindah ke mode lengkap: grafik tampil", pg.is_visible("#chartwrap") and pg.locator("#propseg button:visible").count() == 5)
    pg.reload(); pg.wait_for_timeout(700)
    check("muat ulang: tur tidak muncul lagi, mode lengkap diingat", not pg.is_visible("#tourcard") and "simple" not in (pg.get_attribute("body", "class") or ""))
    pg.click("#btnSet"); pg.click("#tourbtn"); pg.wait_for_timeout(80)
    check("tur bisa diulang dari Pengaturan", pg.is_visible("#tourcard")); pg.keyboard.press("Escape")
    check("Esc menutup tur", not pg.is_visible("#tourcard"))
    b.close()

    b, pg, errs = open_page(p, "tebak.html", fresh=True)
    check("tanpa galat JS (pengguna baru + tebak)", not errs, str(errs[:3]))
    seen = []
    while pg.is_visible("#tourcard"):
        seen.append(pg.inner_text("#tourtitle") + ": " + pg.inner_text("#tourtext")); pg.click("#tournext"); pg.wait_for_timeout(40)
        if len(seen) > 6: break
    alltxt = " ".join(seen)
    check("tur saat terkunci: menyebut tebakan, tidak menyorot waktu/angka", "Tebak dulu" in alltxt and "Putar waktu" not in alltxt and "Angka utama" not in alltxt, " | ".join(s.split(":")[0] for s in seen))
    check("tur saat terkunci: tanpa angka hasil", not re.search(r"\d(?!D)", alltxt), alltxt[:80])
    check("setelah tur: masih terkunci", not pg.is_visible("#sheet") and pg.is_visible("#predict"))
    b.close()

    # ------------------------------------------------------------ 5. jalur cadangan (tanpa INIT/FOIP/FV)
    b, pg, errs = open_page(p, "plain.html")
    check("tanpa galat JS (plain)", not errs, str(errs[:3]))
    pg.click("#btnInfo"); pg.wait_for_timeout(80); info = info_text(pg)
    check("plain: perkiraan dijelaskan", "PERKIRAAN" in info and "volume geometri sel" in info)
    pg.keyboard.press("Escape"); set_time(pg, 100); pg.wait_for_timeout(80)
    check("plain: RF dari So tersedia", kpi(pg, "RF") > 1, str(kpi(pg, "RF")))
    check("plain: VRR tidak ada", pg.locator("#kv-VRRC").count() == 0)
    b.close()

    # ------------------------------------------------------------ 6. tanpa file summary: peta 2D tetap ada
    b, pg, errs = open_page(p, "nosmry.html")
    check("tanpa galat JS (tanpa summary)", not errs, str(errs[:3]))
    pg.click("#grab") if "collapsed" in pg.get_attribute("#sheet", "class") else None
    check("tanpa summary: peta 2D tampil, grafik tidak", pg.is_visible("#mapbox") and not pg.is_visible("#chartwrap"))
    b.close()

    # ------------------------------------------------------------ 7. offline: three.js disisipkan, semua jaringan diblokir
    b, pg, errs = open_page(p, "offline.html", offline=True)
    check("offline: tanpa galat JS", not errs, str(errs[:3]))
    check("offline: model digambar tanpa jaringan", pg.evaluate("(window.__renders || 0) > 0"))
    b.close()
    b, pg, errs = open_page(p, "single.html", block_cdn=True)
    check("tanpa internet & tanpa vendor: pesan ramah", "Model 3D gagal dimuat" in pg.inner_text("body"))
    b.close()

    # ------------------------------------------------------------ 8. HP
    for f in ("ab.html", "single.html"):
        b, pg, errs = open_page(p, f, mobile=True, fresh=(f == "single.html"))
        check(f"tanpa galat JS (HP, {f})", not errs, str(errs[:3]))
        ov = pg.evaluate("() => [document.documentElement.scrollWidth, innerWidth, document.getElementById('propwrap').getBoundingClientRect().right]")
        check(f"HP: tidak ada overflow horizontal ({f})", ov[0] <= ov[1] + 1 and ov[2] <= ov[1], str(ov))
        if f == "single.html":
            r = pg.eval_on_selector("#tourcard", "e => { const r = e.getBoundingClientRect(); return [r.left, r.right, r.top, r.bottom, innerWidth, innerHeight]; }")
            check("HP: kartu tur di dalam layar", r[0] >= 0 and r[1] <= r[4] and r[2] >= 0 and r[3] <= r[5], str(r))
            pg.screenshot(path="shot_mobile_tour.png")
        else:
            pg.screenshot(path="shot_mobile.png")
        b.close()

    # ------------------------------------------------------------ 9. keyboard
    b, pg, errs = open_page(p, "single.html")
    for _ in range(4): pg.keyboard.press("Tab")
    foc = pg.evaluate("document.activeElement && document.activeElement.tagName")
    outline = pg.evaluate("getComputedStyle(document.activeElement).outlineStyle")
    check("Tab memindahkan fokus ke tombol, dengan penanda fokus", foc in ("BUTTON", "INPUT", "SPAN") and outline != "none", f"{foc} {outline}")
    b.close()
print("\nGAGAL:", fails if fails else "tidak ada")
