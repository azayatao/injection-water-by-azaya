#!/usr/bin/env python3
"""Flow TIRUAN untuk pengujian: baca .DATA (lewat parser lab.py), tulis hasil biner Eclipse.
Bukan simulator fisika; hanya menghasilkan medan Sw/tekanan dan deret summary yang konsisten,
dan menghormati keyword yang benar-benar ada di deck (INIT, SUMMARY).
Opsi lewat variabel lingkungan: MOCK_NOFV=1 (FV* diabaikan), MOCK_FAILFV=1 (gagal bila FV* ada)."""
import os, re, struct, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))  # lab.py harus satu folder dengan file ini
sys.path.insert(0, str(Path.cwd()))
import lab

T = {"INTE": (">i4", 1000), "REAL": (">f4", 1000), "DOUB": (">f8", 1000), "LOGI": (">i4", 1000), "CHAR": ("S8", 105)}

def block(f, kw, typ, arr):
    arr = np.asarray(arr)
    dt, per = T[typ]
    if typ == "CHAR":
        arr = np.array([str(x).ljust(8)[:8].encode() for x in arr], dtype="S8")
    else:
        arr = arr.astype(dt)
    n = len(arr)
    f.write(struct.pack(">i", 16) + kw.ljust(8).encode() + struct.pack(">i", n) + typ.encode() + struct.pack(">i", 16))
    for s in range(0, n, per):
        ch = arr[s:s + per].tobytes()
        f.write(struct.pack(">i", len(ch)) + ch + struct.pack(">i", len(ch)))

def main():
    datafile = Path(sys.argv[-1])
    stem = datafile.with_suffix("")
    text = lab.load_deck(datafile)
    nx, ny, nz = lab.grid_dims(text)
    heads = lab.well_heads(text)
    inj = next((h for h in heads.values() if h["phase"] == "WATER"), None) or list(heads.values())[0]
    prod = next(h for h in heads.values() if h is not inj)
    qinj = (lab.injector_info(text) or [{"rate": 100}])[0]["rate"] or 100
    muo = (lab.viscosity_tokens(text) or [(1.0,)])[0][0]
    kmult = 1.0
    for tokens, _ in lab.keyword_records(text, "MULTIPLY", stop_on_empty=True):
        it = lab.expand(tokens)
        if len(it) >= 2 and lab.unq(it[0]) == "PERMX":
            kmult *= lab.num(it[1])
    sm_a, sm_b = lab.section_bounds(text, "SUMMARY")
    smry_kw = set(re.findall(r"[A-Z][A-Z0-9]{2,7}", "\n".join(lab.code_part(l) for l in text[sm_a:sm_b].splitlines())))
    has_init = bool(lab.find_keyword(text, "INIT"))
    fv = {"FVIR", "FVPR", "FVIT", "FVPT"}
    if os.environ.get("MOCK_FAILFV") and smry_kw & fv:
        print("ERROR: unknown summary keyword FV*", file=sys.stderr); sys.exit(1)
    if os.environ.get("MOCK_NOFV"):
        smry_kw -= fv

    dx = dy = 50.0; dz = 5.0
    nact = nx * ny * nz
    act = np.ones((nz, ny, nx), bool); act[0, 0, 0] = False; act[min(1, nz - 1), min(4, ny - 1), min(4, nx - 1)] = False   # dua sel mati
    actf = act.ravel()
    poro = np.resize([0.20, 0.15, 0.25], nz)[:, None, None] * np.ones((nz, ny, nx))
    pv = (dx * dy * dz * poro)
    # --- grid
    pil = np.zeros((ny + 1, nx + 1, 6))
    for j in range(ny + 1):
        for i in range(nx + 1):
            pil[j, i] = [i * dx, j * dy, 1900.0, i * dx, j * dy, 2100.0]
    zc = np.zeros((nz, 2, ny, 2, nx, 2))
    for k in range(nz):
        for ck in range(2):
            for i in range(nx):
                for ci in range(2):
                    zc[k, ck, :, :, i, ci] = 2000.0 + 4.0 * (i + ci) + (k + ck) * dz
    with open(f"{stem}.EGRID", "wb") as f:
        gh = np.zeros(100, int); gh[0] = 1; gh[1:4] = [nx, ny, nz]
        block(f, "FILEHEAD", "INTE", np.zeros(100, int))
        block(f, "GRIDHEAD", "INTE", gh)
        block(f, "COORD", "REAL", pil.ravel())
        block(f, "ZCORN", "REAL", zc.ravel())
        block(f, "ACTNUM", "INTE", actf.astype(int))
        block(f, "ENDGRID", "INTE", [])
    if has_init:
        with open(f"{stem}.INIT", "wb") as f:
            block(f, "INTEHEAD", "INTE", np.zeros(10, int))
            block(f, "PORV", "REAL", pv.ravel()[actf])
            block(f, "PORO", "REAL", poro.ravel()[actf])
    # --- medan
    Swc, Sor, Bo, Bw, P0 = 0.2, 0.2, 1.2, 1.0, 250.0
    kz = np.resize([1.0, 0.5, 1.8], nz)
    I, J = np.meshgrid(np.arange(1, nx + 1), np.arange(1, ny + 1))
    dI = np.hypot(I - inj["i"], J - inj["j"]); dP = np.hypot(I - prod["i"], J - prod["j"])
    times = np.linspace(0, 4000, int(os.environ["MOCK_STEPS"])) if os.environ.get("MOCK_STEPS") else np.arange(0, 4001, 40.0)
    def f0(k, r):
        return 0.5 * (1 - np.tanh((dI + 2.0 - r) / 0.8))
    sw_steps, p_steps = [], []
    for t in times:
        sw = np.zeros((nz, ny, nx))
        for k in range(nz):
            r = 0.25 * np.sqrt(kz[k] * kmult * qinj / 100.0 / muo * t)
            fr = np.maximum(0, f0(k, r) - f0(k, 0.0)) / (1 - f0(k, 0.0))
            sw[k] = Swc + (1 - Swc - Sor) * fr
        sw_steps.append(sw)
        s = 25 * (1 - np.exp(-t / 300.0))
        p = P0 + s * (np.exp(-dI ** 2 / (2 * 2.5 ** 2)) - np.exp(-dP ** 2 / (2 * 2.5 ** 2)))
        p_steps.append(np.broadcast_to(p, (nz, ny, nx)).copy())
    # --- deret summary
    n = len(times)
    dsw = [(s - Swc) for s in sw_steps]
    fopt = np.array([float((pv * d)[act].sum() / Bo) for d in dsw])
    fopr = np.zeros(n); fopr[1:] = np.diff(fopt) / np.diff(times)
    fwres = np.zeros(n)
    for q, sw in enumerate(sw_steps):
        sp = np.clip((sw[:, prod["j"] - 1, prod["i"] - 1] - Swc) / (1 - Swc - Sor), 0, 1)
        fw = sp ** 2 / (sp ** 2 + (1 - sp) ** 2 * muo)
        fwres[q] = float((kz * fw).sum() / kz.sum())
    qres = np.where(fopr > 0, fopr * Bo / np.maximum(1 - fwres, 1e-6), 0.0)
    fwpr = qres * fwres / Bw
    fvir = np.full(n, qinj * Bw); fvir[0] = 0.0
    fvpr = qres
    cum = lambda q: np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(times))])
    fwit, fwpt, fvit, fvpt = cum(np.where(times > 0, qinj, 0.0)), cum(fwpr), cum(fvir), cum(fvpr)
    foip0 = float((pv * (1 - Swc))[act].sum() / Bo)
    fpr = np.array([float((pv * p)[act].sum() / pv[act].sum()) for p in p_steps])
    cols = {  # keyword: (nama, satuan, data)
        "FOPR": ("", "SM3/DAY", fopr), "FOPT": ("", "SM3", fopt), "FWPR": ("", "SM3/DAY", fwpr), "FWPT": ("", "SM3", fwpt),
        "FWIR": ("", "SM3/DAY", fvir / Bw), "FWIT": ("", "SM3", fwit), "FPR": ("", "BARSA", fpr),
        "FWCT": ("", "", np.where(fopr + fwpr > 0, fwpr / np.maximum(fopr + fwpr, 1e-12), 0.0)),
        "FOIP": ("", "SM3", foip0 - fopt), "FVIR": ("", "RM3/DAY", fvir), "FVPR": ("", "RM3/DAY", fvpr),
        "FVIT": ("", "RM3", fvit), "FVPT": ("", "RM3", fvpt),
    }
    rows = [("TIME", "", "DAYS", times)]
    for kw, (nm, un, arr) in cols.items():
        if kw in smry_kw:
            rows.append((kw, ":+:+:+:+", un, arr))
    if "WBHP" in smry_kw:
        for h in heads:
            rows.append(("WBHP", h, "BARSA", fpr + (20 if heads[h]["phase"] == "WATER" else -20)))
    with open(f"{stem}.SMSPEC", "wb") as f:
        block(f, "DIMENS", "INTE", [len(rows), nx, ny, nz, 0, -1])
        block(f, "KEYWORDS", "CHAR", [r[0] for r in rows])
        block(f, "WGNAMES", "CHAR", [r[1] for r in rows])
        block(f, "NUMS", "INTE", [0] * len(rows))
        block(f, "UNITS", "CHAR", [r[2] for r in rows])
        block(f, "STARTDAT", "INTE", [1, 1, 2020, 0, 0, 0])
    with open(f"{stem}.UNSMRY", "wb") as f:
        for q in range(n):
            block(f, "MINISTEP", "INTE", [q])
            block(f, "PARAMS", "REAL", [r[3][q] for r in rows])
    with open(f"{stem}.UNRST", "wb") as f:
        for q in range(n):
            block(f, "SEQNUM", "INTE", [q])
            block(f, "INTEHEAD", "INTE", np.zeros(10, int))
            block(f, "DOUBHEAD", "DOUB", [times[q]] + [0.0] * 4)
            block(f, "PRESSURE", "REAL", p_steps[q].ravel()[actf])
            block(f, "SWAT", "REAL", sw_steps[q].ravel()[actf])
    print(f"mockflow selesai: {n} langkah, INIT={has_init}, summary={[r[0] for r in rows[1:]]}")

if __name__ == "__main__":
    main()
