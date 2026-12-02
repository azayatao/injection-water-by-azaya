import re, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
W = Path(__file__).resolve().parent.parent; AU = W / "alat-uji"
THREE = (AU / "three_mock.js").read_text(); ORBIT = (AU / "orbit_mock.js").read_text()
fails = []
def check(n, c, x=""):
    print(("PASS " if c else "FAIL ") + n + (f"  [{x}]" if x else "")); c or fails.append(n)
def route(pg):
    pg.route("https://unpkg.com/**", lambda r: r.fulfill(body=THREE if r.request.url.endswith("three.module.js") else ORBIT, content_type="text/javascript"))
with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(accept_downloads=True); ctx.add_init_script("localStorage.setItem('rv:tour','1')")
    pg = ctx.new_page(); errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
    route(pg); pg.goto((W / "contoh/dasar_vs_visko_x3.html").as_uri()); pg.wait_for_timeout(700)
    # terkunci: ekspor ditolak
    pg.click("#btnInfo"); pg.wait_for_timeout(100)
    pg.fill("#mynote", "Front air lebih cepat karena minyak kental"); pg.click("#mdbtn"); pg.wait_for_timeout(200)
    check("terkunci: ekspor ditolak", "Kunci atau lewati" in pg.inner_text("#mdhint"))
    pg.keyboard.press("Escape")
    pg.evaluate("() => { const g = document.getElementById('guess'); g.value = 2000; g.dispatchEvent(new Event('input')); }")
    pg.fill("#why", "minyak lebih kental"); pg.click("#lock"); pg.wait_for_timeout(200); pg.click("#rclose")
    pg.click("#btnInfo"); pg.wait_for_timeout(100)
    check("catatan tetap ada setelah dibuka lagi", pg.input_value("#mynote").startswith("Front air"))
    with pg.expect_download() as dl: pg.click("#mdbtn")
    md = Path(dl.value.path()).read_text()
    print(md[:900])
    check("md: frontmatter + tag", md.startswith("---\n") and "tags: [reservoir" in md)
    check("md: tabel A/B dengan RF", re.search(r"\| Faktor perolehan \| 56,6 % \| 41,2 % \|", md) is not None)
    check("md: tebakan & alasan", "Tebakanku: hari 2.000" in md and "Alasanku: minyak lebih kental" in md)
    check("md: catatan & tautan konsep", "Front air lebih cepat" in md and "[[Breakthrough]]" in md)
    check("md: peringatan simulator mini", "[!warning]" in md)
    check("nama file", dl.value.suggested_filename.endswith(".md"), dl.value.suggested_filename)
    check("tanpa galat JS", not errs, str(errs))
    b.close()
print("GAGAL:", fails or "tidak ada")
