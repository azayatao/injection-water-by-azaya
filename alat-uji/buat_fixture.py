#!/usr/bin/env python3
"""Siapkan data uji TIRUAN untuk ui_test.py di /home/claude/test (pakai mockflow.py, bukan Flow asli).
Pemakaian: python3 buat_fixture.py <folder-kode> <deck.DATA>"""
import os, re, shutil, subprocess, sys
from pathlib import Path

code = Path(sys.argv[1]).resolve(); deck = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(code))
import lab, export_viewer as ev

T = Path("/home/claude/test")
shutil.rmtree(T, ignore_errors=True); T.mkdir(parents=True)
MOCK = Path(__file__).resolve().parent / "mockflow.py"

def run(folder, text, env=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "WATERFLOOD.DATA").write_text(text, encoding="latin-1")
    subprocess.run([sys.executable, str(MOCK), "WATERFLOOD.DATA"], cwd=folder, check=True,
                   env={**os.environ, **(env or {}), "PYTHONPATH": str(code)}, stdout=subprocess.DEVNULL)
    return folder / "WATERFLOOD"

base = lab.load_deck(deck)
A = run(T / "labcase/lab/_dasar/abc123", lab.add_outputs(base)[0])
btext, _, label = lab.make_scenario(base, {"kperm": 2, "kdirs": "x"})
B = run(T / "labcase/lab/b1", lab.add_outputs(btext)[0])
ev.make_viewer(A, None, T / "single.html")
ev.make_viewer(A, B, T / "ab.html", "Dasar", label)
ev.make_viewer(A, B, T / "tebak.html", "Dasar", label, predict=True)
# kasus polos: tanpa INIT, tanpa FOIP/FOPT/FV/FWIR
plain = "\n".join(l for l in base.splitlines() if lab.code_part(l).strip() != "INIT")
a, b = lab.section_bounds(plain, "SUMMARY")
plain = plain[:a] + "\nFOPR\nFWPR\nFWCT\nFPR\n\n" + plain[b:]
P = run(T / "case1", plain)
ev.make_viewer(P, None, T / "plain.html")
print("fixture siap di", T)
# tanpa summary
NS = T / "nosmry"; NS.mkdir()
for f in A.parent.glob("WATERFLOOD.*"):
    if f.suffix not in (".SMSPEC", ".UNSMRY"): shutil.copy(f, NS / f.name)
ev.make_viewer(NS / "WATERFLOOD", None, T / "nosmry.html")
# offline: three.js TIRUAN disisipkan lewat folder vendor
V = T / "vendor"; V.mkdir()
shutil.copy(Path(__file__).parent / "three_mock.js", V / "three.module.min.js")
shutil.copy(Path(__file__).parent / "orbit_mock.js", V / "OrbitControls.js")
os.environ["VIEWER_VENDOR"] = str(V)
_, dd = ev.make_viewer(A, None, T / "offline.html")
assert dd["offline"]
print("fixture tambahan siap")
