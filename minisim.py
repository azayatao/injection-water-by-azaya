#!/usr/bin/env python3
"""minisim.py - simulator mini minyak-air untuk BELAJAR, bukan pengganti OPM Flow.

Dipakai untuk membuat contoh bawaan, dan bisa menggantikan Flow di lab.py saat Docker belum siap:
    python3 minisim.py WATERFLOOD.DATA
    python3 lab.py WATERFLOOD --flow-cmd "python3 minisim.py"

Hasilnya file biner Eclipse (.EGRID, .INIT, .UNRST, .SMSPEC, .UNSMRY), jadi export_viewer.py
membacanya sama seperti hasil Flow.

Fisika (sengaja sederhana supaya kodenya bisa dibaca):
  - dua fasa minyak-air, grid kartesian (DX/DY/DZ/TOPS), satuan METRIC
  - IMPES: tekanan implisit (dengan kompresibilitas batuan dan fluida), saturasi eksplisit upwind
  - gravitasi ikut dihitung, tekanan kapiler diabaikan
  - sumur Peaceman, kontrol laju dengan batas BHP (produser ORAT/LRAT/BHP, injektor RATE/BHP)
  - Bo, Bw, viskositas dari PVDO/PVCDO/PVTW; kurva kr dari SWOF
Batasan: tanpa gas, tanpa sumur horizontal/miring, grid kecil (<= 20 000 sel; solver matriks penuh).
Angka hasilnya masuk akal secara fisika, tapi TIDAK akan sama persis dengan OPM Flow.
"""
import datetime as dt
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # parser .DATA (lab.py harus satu folder dengan file ini)

G = 9.80665
CDARCY = 0.00852702          # mD·m²/m/cP -> sm³/hari/bar (satuan METRIC)
MAX_CELLS = 20000
MONTHS = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
MONTHS["JLY"] = 7


class SimError(Exception):
    pass


# ----------------------------------------------------------------------------
# 1. Membaca deck: setiap keyword dibaca berurutan per bagian
# ----------------------------------------------------------------------------
def walk(text):
    """(keyword, record) berurutan. record = list item (string) yang sudah diekspansi (3* -> 1* 1* 1*)."""
    for pos, line in lab.lines_with_pos(text):
        code = lab.code_part(line)
        if lab.is_keyword(code):
            recs = lab.read_records(text, pos + len(line), False)
            yield code.strip(), [lab.expand(toks) for toks, _ in recs]


def section(text, name, required=True):
    try:
        a, b = lab.section_bounds(text, name)
        return text[a:b]
    except lab.LabError:
        if required:
            raise SimError(f"Bagian {name} tidak ada di .DATA")
        return ""


def nums(items, n=None, what=""):
    v = [lab.num(x) for x in items]
    if any(x is None for x in v):
        raise SimError(f"{what}: ada nilai yang bukan angka (atau default 1*) yang belum didukung")
    if n is not None and len(v) != n:
        raise SimError(f"{what}: butuh {n} nilai, ada {len(v)}")
    return np.array(v, float)


def opt(items, k, default):
    if k >= len(items) or items[k] == "1*":
        return default
    v = lab.num(items[k])
    return default if v is None else v


class Deck:
    def __init__(self, path):
        text = lab.load_deck(path)
        self.text = text
        rs = section(text, "RUNSPEC")
        kws = {lab.code_part(l).strip() for l in rs.splitlines()}
        if "GAS" in kws:
            raise SimError("minisim hanya mendukung dua fasa minyak-air (GAS ada di RUNSPEC).")
        if "FIELD" in kws or "LAB" in kws:
            raise SimError("minisim hanya mendukung satuan METRIC.")
        self.nx, self.ny, self.nz = lab.grid_dims(text)
        self.n = self.nx * self.ny * self.nz
        if self.n > MAX_CELLS:
            raise SimError(f"Grid {self.n} sel terlalu besar untuk minisim (maks {MAX_CELLS}). Pakai OPM Flow.")
        self.start = dt.date(2000, 1, 1)
        for toks, _ in lab.keyword_records(rs, "START"):
            it = lab.expand(toks)
            self.start = dt.date(int(it[2]), MONTHS[lab.unq(it[1])], int(it[0]))
        self.read_grid(section(text, "GRID"))
        self.read_props(section(text, "PROPS"))
        self.read_solution(section(text, "SOLUTION"))
        self.read_summary(section(text, "SUMMARY", required=False))
        self.read_schedule(section(text, "SCHEDULE"))

    # ---------------- GRID ----------------
    def read_grid(self, txt):
        n, nx, ny, nz = self.n, self.nx, self.ny, self.nz
        arr = {}
        for kw, recs in walk(txt):
            if kw in ("DX", "DY", "DZ", "PORO", "PERMX", "PERMY", "PERMZ", "NTG", "ACTNUM"):
                arr[kw] = nums(recs[0] if recs else [], n, kw)
            elif kw == "TOPS":
                v = nums(recs[0] if recs else [], None, kw)
                if len(v) not in (nx * ny, n):
                    raise SimError(f"TOPS: butuh {nx * ny} atau {n} nilai, ada {len(v)}")
                arr[kw] = v
            elif kw == "MULTIPLY":
                for r in recs:
                    if not r:
                        break
                    if len(r) > 2 and any(x != "1*" for x in r[2:]):
                        raise SimError("MULTIPLY dengan BOX belum didukung minisim.")
                    name, f = lab.unq(r[0]), lab.num(r[1])
                    if name not in arr:
                        raise SimError(f"MULTIPLY {name} sebelum {name} didefinisikan.")
                    arr[name] = arr[name] * f
            elif kw in ("INIT", "ENDBOX", "NEWTRAN", "GRIDFILE"):
                pass
            else:
                raise SimError(f"Keyword GRID '{kw}' belum didukung minisim.")
        for k in ("DX", "DY", "DZ", "TOPS", "PORO", "PERMX"):
            if k not in arr:
                raise SimError(f"{k} tidak ada di bagian GRID (minisim butuh grid kartesian DX/DY/DZ/TOPS).")
        shp = (nz, ny, nx)
        self.dx, self.dy, self.dz = (arr[k].reshape(shp) for k in ("DX", "DY", "DZ"))
        tops = arr["TOPS"]
        if len(tops) == nx * ny:  # hanya lapisan atas: lapisan bawah = atas + DZ
            t = np.empty(shp)
            t[0] = tops.reshape(ny, nx)
            for k in range(1, nz):
                t[k] = t[k - 1] + self.dz[k - 1]
            tops = t
        self.top = tops.reshape(shp)
        self.depth = self.top + self.dz / 2
        self.poro = arr["PORO"].reshape(shp)
        self.kx = arr["PERMX"].reshape(shp)
        self.ky = arr.get("PERMY", arr["PERMX"]).reshape(shp)
        self.kz = arr.get("PERMZ", arr["PERMX"]).reshape(shp)
        self.ntg = arr.get("NTG", np.ones(n)).reshape(shp)
        self.act = (arr.get("ACTNUM", np.ones(n)).reshape(shp) != 0) & (self.poro > 0)

    # ---------------- PROPS ----------------
    def read_props(self, txt):
        self.swof = self.pvdo = self.pvcdo = self.pvtw = None
        self.rock, self.dens = (250.0, 0.0), (850.0, 1000.0)
        for kw, recs in walk(txt):
            rec = recs[0] if recs else []
            if kw == "SWOF":
                self.swof = nums(rec, None, kw).reshape(-1, 4)
            elif kw == "PVDO":
                self.pvdo = nums(rec, None, kw).reshape(-1, 3)
            elif kw == "PVCDO":
                self.pvcdo = [opt(rec, k, d) for k, d in enumerate((250, 1.0, 0.0, 1.0, 0.0))]
            elif kw == "PVTW":
                self.pvtw = [opt(rec, k, d) for k, d in enumerate((250, 1.0, 4e-5, 0.5, 0.0))]
            elif kw == "ROCK":
                self.rock = (opt(rec, 0, 250.0), opt(rec, 1, 0.0))
            elif kw == "DENSITY":
                self.dens = (opt(rec, 0, 850.0), opt(rec, 1, 1000.0))
            elif kw in ("SGOF", "PVTO", "PVDG", "PVTG"):
                raise SimError(f"{kw} (gas atau minyak hidup) belum didukung minisim.")
        if self.swof is None or (self.pvdo is None and self.pvcdo is None) or self.pvtw is None:
            raise SimError("minisim butuh SWOF, PVTW, dan PVDO atau PVCDO di bagian PROPS.")

    # ---------------- SOLUTION ----------------
    def read_solution(self, txt):
        self.equil, self.p_init, self.sw_init = None, None, None
        for kw, recs in walk(txt):
            if kw == "EQUIL" and recs:
                r = recs[0]
                self.equil = (opt(r, 0, 0.0), opt(r, 1, 1.0), opt(r, 2, 1e9))
            elif kw == "PRESSURE" and recs:
                self.p_init = nums(recs[0], self.n, kw)
            elif kw == "SWAT" and recs:
                self.sw_init = nums(recs[0], self.n, kw)
        if self.equil is None and self.p_init is None:
            raise SimError("SOLUTION butuh EQUIL (atau PRESSURE + SWAT).")

    # ---------------- SUMMARY ----------------
    def read_summary(self, txt):
        self.smry = []  # (keyword, sumur atau None)
        for kw, recs in walk(txt):
            if kw.startswith("W"):
                names = [x.strip("'\"") for x in (recs[0] if recs else [])]
                self.smry.append((kw, names or None))
            elif kw == "ALL":
                self.smry += [(k, None) for k in ("FOPR", "FOPT", "FWPR", "FWPT", "FWIR", "FWIT", "FWCT", "FPR")]
            else:
                self.smry.append((kw, None))

    # ---------------- SCHEDULE ----------------
    def read_schedule(self, txt):
        """Daftar event berurutan: ('well', ...), ('step', hari)."""
        self.events = []
        t_now = 0.0
        for kw, recs in walk(txt):
            recs = [r for r in recs if r]
            if kw == "WELSPECS":
                for r in recs:
                    self.events.append(("spec", r[0].strip("'\""), int(lab.num(r[2])), int(lab.num(r[3])),
                                        opt(r, 4, None), lab.unq(r[5]) if len(r) > 5 else ""))
            elif kw == "COMPDAT":
                for r in recs:
                    name = r[0].strip("'\"")
                    if "*" in name or "?" in name:
                        raise SimError("COMPDAT dengan pola nama belum didukung minisim.")
                    self.events.append(("comp", name, int(opt(r, 1, 0)), int(opt(r, 2, 0)), int(lab.num(r[3])),
                                        int(lab.num(r[4])), lab.unq(r[5]) if len(r) > 5 and r[5] != "1*" else "OPEN",
                                        opt(r, 7, None), opt(r, 8, 0.2), opt(r, 10, 0.0)))
            elif kw == "WCONPROD":
                for r in recs:
                    mode = lab.unq(r[2]) if len(r) > 2 else "BHP"
                    if mode not in ("ORAT", "LRAT", "BHP"):
                        raise SimError(f"WCONPROD mode {mode} belum didukung minisim (ORAT, LRAT, BHP).")
                    self.events.append(("prod", r[0].strip("'\""), lab.unq(r[1]), mode,
                                        opt(r, 3, 0.0), opt(r, 6, 0.0), opt(r, 8, 1.01325)))
            elif kw == "WCONINJE":
                for r in recs:
                    if lab.unq(r[1]) not in ("WATER", "WAT"):
                        raise SimError("minisim hanya mendukung injeksi air.")
                    mode = lab.unq(r[3])
                    if mode not in ("RATE", "BHP"):
                        raise SimError(f"WCONINJE mode {mode} belum didukung minisim (RATE, BHP).")
                    self.events.append(("inj", r[0].strip("'\""), lab.unq(r[2]), mode, opt(r, 4, 0.0), opt(r, 6, 6895.0)))
            elif kw == "TSTEP":
                for r in recs:
                    for d in nums(r, None, "TSTEP"):
                        self.events.append(("step", float(d)))
                        t_now += d
            elif kw == "DATES":
                for r in recs:
                    day = dt.date(int(lab.num(r[2])), MONTHS[lab.unq(r[1])], int(lab.num(r[0])))
                    d = (day - self.start).days - t_now
                    if d > 0:
                        self.events.append(("step", float(d)))
                        t_now += d
            elif kw in ("END", "RPTSCHED", "RPTRST", "TUNING"):
                pass
            else:
                raise SimError(f"Keyword SCHEDULE '{kw}' belum didukung minisim.")


# ----------------------------------------------------------------------------
# 2. Sifat fluida dan batuan
# ----------------------------------------------------------------------------
class Fluid:
    def __init__(self, d):
        self.d = d
        s = d.swof
        self.sw_tab, self.krw_tab, self.kro_tab = s[:, 0], s[:, 1], s[:, 2]
        self.swc = s[0, 0]
        self.pw = d.pvtw
        self.cr = d.rock[1]
        self.pref_r = d.rock[0]

    def kr(self, sw):
        return np.interp(sw, self.sw_tab, self.krw_tab), np.interp(sw, self.sw_tab, self.kro_tab)

    def oil(self, p):
        """Bo, viskositas minyak, kompresibilitas minyak (1/bar)."""
        if self.d.pvdo is not None:
            t = self.d.pvdo
            bo = np.interp(p, t[:, 0], t[:, 1])
            mu = np.interp(p, t[:, 0], t[:, 2])
            slope = np.gradient(t[:, 1], t[:, 0]) if len(t) > 1 else np.zeros(1)
            co = -np.interp(p, t[:, 0], slope) / bo
            return bo, mu, np.maximum(co, 0.0)
        pref, bref, c, mref, cv = self.d.pvcdo
        x = c * (p - pref)
        bo = bref / (1 + x + x * x / 2)
        mu = mref * np.exp(cv * (p - pref))
        return bo, mu, np.full_like(p, c)

    def water(self, p):
        pref, bref, c, mref, cv = self.pw
        x = c * (p - pref)
        bw = bref / (1 + x + x * x / 2)
        mu = mref * np.exp(cv * (p - pref)) if cv else np.full_like(p, mref)
        return bw, mu, c

    def pv(self, pv0, p):
        return pv0 * (1 + self.cr * (p - self.pref_r))


# ----------------------------------------------------------------------------
# 3. Simulasi
# ----------------------------------------------------------------------------
class Well:
    def __init__(self, name, i, j, zref, phase):
        self.name, self.i, self.j, self.zref, self.phase = name, i, j, zref, phase
        self.perfs = []          # (sel aktif, WI)
        self.kind, self.status, self.mode = None, "SHUT", "BHP"
        self.orat = self.lrat = self.rate = 0.0
        self.bhp_lim = 1.01325
        self.bhp = 0.0
        self.q = {"o": 0.0, "w": 0.0, "wi": 0.0, "vres_p": 0.0, "vres_i": 0.0}


def run(datafile):
    datafile = Path(datafile)
    d = Deck(datafile)
    fl = Fluid(d)
    nx, ny, nz = d.nx, d.ny, d.nz
    act = d.act.ravel()
    idx = -np.ones(d.n, int)
    idx[act] = np.arange(act.sum())
    na = int(act.sum())
    dep = d.depth.ravel()[act]
    pv0 = (d.dx * d.dy * d.dz * d.ntg * d.poro).ravel()[act]

    # transmisibilitas antar sel aktif (harmonik), arah x, y, z
    con_a, con_b, con_t = [], [], []
    def link(axis, kk, length, area):
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    o = [k, j, i]
                    o[axis] += 1
                    if o[axis] >= (nz, ny, nx)[axis]:
                        continue
                    a, b = idx[(k * ny + j) * nx + i], idx[(o[0] * ny + o[1]) * nx + o[2]]
                    if a < 0 or b < 0:
                        continue
                    ha = length[k, j, i] / 2 / (kk[k, j, i] * area[k, j, i])
                    hb = length[o[0], o[1], o[2]] / 2 / (kk[o[0], o[1], o[2]] * area[o[0], o[1], o[2]])
                    con_a.append(a); con_b.append(b); con_t.append(CDARCY / (ha + hb) if ha + hb > 0 else 0.0)
    with np.errstate(divide="ignore"):
        link(2, d.kx, d.dx, d.dy * d.dz * d.ntg)
        link(1, d.ky, d.dy, d.dx * d.dz * d.ntg)
        link(0, d.kz, d.dz, d.dx * d.dy)
    ca, cb, ct = np.array(con_a, int), np.array(con_b, int), np.array(con_t)
    dzc = dep[ca] - dep[cb]

    # kondisi awal
    if d.p_init is not None:
        p = d.p_init[act].copy()
    else:
        zd, pd, owc = d.equil
        bo0 = fl.oil(np.array([pd]))[0][0]
        p = pd + d.dens[0] / bo0 * G / 1e5 * (dep - zd)
        below = dep > owc
        if below.any():  # di bawah kontak minyak-air: kolom air
            bw0 = fl.water(np.array([pd]))[0][0]
            pw_owc = pd + d.dens[0] / bo0 * G / 1e5 * (owc - zd)
            p[below] = pw_owc + d.dens[1] / bw0 * G / 1e5 * (dep[below] - owc)
    sw = d.sw_init[act].copy() if d.sw_init is not None else np.where(dep > d.equil[2], 1.0, fl.swc)
    sw = np.clip(sw, fl.swc, 1.0)

    wells, order = {}, []
    def wi_of(c3, diam, skin):
        k, j, i = c3
        kx, ky = d.kx[k, j, i], d.ky[k, j, i]
        dx, dy, h = d.dx[k, j, i], d.dy[k, j, i], d.dz[k, j, i] * d.ntg[k, j, i]
        re = 0.28 * np.sqrt(np.sqrt(ky / kx) * dx ** 2 + np.sqrt(kx / ky) * dy ** 2) / ((ky / kx) ** .25 + (kx / ky) ** .25)
        return CDARCY * 2 * np.pi * np.sqrt(kx * ky) * h / (np.log(re / (diam / 2)) + skin)

    # ---- keluaran
    times, rows, restarts = [0.0], [], []
    cum = dict(fopt=0.0, fwpt=0.0, fwit=0.0, fvpt=0.0, fvit=0.0)

    def foip(p, sw):
        bo = fl.oil(p)[0]
        return float(np.sum(fl.pv(pv0, p) * (1 - sw) / bo))

    def snapshot(t):
        wl = list(wells.values())
        fopr = sum(w.q["o"] for w in wl); fwpr = sum(w.q["w"] for w in wl); fwir = sum(w.q["wi"] for w in wl)
        pvn = fl.pv(pv0, p)
        r = dict(TIME=t, FOPR=fopr, FWPR=fwpr, FWIR=fwir, FOPT=cum["fopt"], FWPT=cum["fwpt"], FWIT=cum["fwit"],
                 FWCT=fwpr / (fopr + fwpr) if fopr + fwpr > 1e-12 else 0.0,
                 FPR=float(np.sum(pvn * p) / np.sum(pvn)), FOIP=foip(p, sw),
                 FVPR=sum(w.q["vres_p"] for w in wl), FVIR=sum(w.q["vres_i"] for w in wl),
                 FVPT=cum["fvpt"], FVIT=cum["fvit"], FLPR=fopr + fwpr)
        for w in wl:
            lq = w.q["o"] + w.q["w"]
            r[("WBHP", w.name)] = w.bhp
            r[("WOPR", w.name)] = w.q["o"]; r[("WWPR", w.name)] = w.q["w"]; r[("WWIR", w.name)] = w.q["wi"]
            r[("WWCT", w.name)] = w.q["w"] / lq if lq > 1e-12 else 0.0
            r[("WLPR", w.name)] = lq
        rows.append(r)
        restarts.append((t, p.copy(), sw.copy()))

    for w in wells.values():
        w.bhp = 0.0
    t = 0.0
    snapshot(0.0)
    dtp_max = 10.0
    for ev in d.events:
        kind = ev[0]
        if kind == "spec":
            _, name, i, j, zref, ph = ev
            if name not in wells:
                wells[name] = Well(name, i, j, zref, ph); order.append(name)
            else:
                wells[name].i, wells[name].j = i, j
            continue
        if kind == "comp":
            _, name, i, j, k1, k2, st, cf, diam, skin = ev
            w = wells.get(name)
            if w is None:
                raise SimError(f"COMPDAT untuk sumur {name} sebelum WELSPECS.")
            i, j = i or w.i, j or w.j
            for k in range(k1, k2 + 1):
                c = idx[((k - 1) * ny + (j - 1)) * nx + (i - 1)]
                if c < 0:
                    continue
                w.perfs = [x for x in w.perfs if x[0] != c]
                if st == "OPEN":
                    w.perfs.append((c, cf if cf else wi_of((k - 1, j - 1, i - 1), diam, skin)))
            if w.zref is None and w.perfs:
                w.zref = dep[w.perfs[0][0]]
            continue
        if kind == "prod":
            _, name, st, mode, orat, lrat, bhp = ev
            w = wells[name]
            w.kind, w.status, w.mode, w.orat, w.lrat, w.bhp_lim = "prod", st, mode, orat, lrat, bhp
            continue
        if kind == "inj":
            _, name, st, mode, rate, bhp = ev
            w = wells[name]
            w.kind, w.status, w.mode, w.rate, w.bhp_lim = "inj", st, mode, rate, bhp
            continue
        # ---- satu report step: beberapa langkah tekanan, tiap langkah tekanan beberapa langkah saturasi
        t_end = t + ev[1]
        while t < t_end - 1e-9:
            dtp = min(dtp_max, t_end - t)
            p, sw = pressure_and_transport(d, fl, p, sw, pv0, dep, ca, cb, ct, dzc, wells, dtp, cum)
            t += dtp
        times.append(t_end)
        snapshot(t_end)
    write_results(datafile.with_suffix(""), d, act, rows, restarts)
    return rows


def pressure_and_transport(d, fl, p, sw, pv0, dep, ca, cb, ct, dzc, wells, dtp, cum):
    na = len(p)
    bo, muo, co = fl.oil(p)
    bw, muw, cw = fl.water(p)
    krw, kro = fl.kr(sw)
    lw, lo = krw / muw, kro / muo
    gw, go = d.dens[1] / bw * G / 1e5, d.dens[0] / bo * G / 1e5     # bar/m
    pvn = fl.pv(pv0, p)
    ctot = fl.cr + sw * cw + (1 - sw) * co

    # mobilitas upwind per fasa (arah dari potensial lama)
    gwc, goc = (gw[ca] + gw[cb]) / 2, (go[ca] + go[cb]) / 2
    dphw = p[ca] - p[cb] - gwc * dzc
    dpho = p[ca] - p[cb] - goc * dzc
    lwu = np.where(dphw >= 0, lw[ca], lw[cb])
    lou = np.where(dpho >= 0, lo[ca], lo[cb])
    tl = ct * (lwu + lou)
    tg = ct * (lwu * gwc + lou * goc) * dzc          # suku gravitasi

    act_w = [w for w in wells.values() if w.kind and w.status == "OPEN" and w.perfs]
    nw = len(act_w)
    lt = lw + lo

    def solve(fixed):
        A = np.zeros((na + nw, na + nw))
        rhs = np.zeros(na + nw)
        rhs[:na] = pvn * ctot / dtp * p
        A[np.arange(na), np.arange(na)] = pvn * ctot / dtp
        np.add.at(A, (ca, ca), tl); np.add.at(A, (cb, cb), tl)
        np.add.at(A, (ca, cb), -tl); np.add.at(A, (cb, ca), -tl)
        np.add.at(rhs, ca, tg); np.add.at(rhs, cb, -tg)
        for m, w in enumerate(act_w):
            r = na + m
            gwell = (gw if w.kind == "inj" else go)[[c for c, _ in w.perfs]].mean()
            for c, wi in w.perfs:
                hz = gwell * (dep[c] - w.zref)
                a = wi * lt[c]
                A[c, c] += a
                if fixed.get(w.name) is not None:
                    rhs[c] += a * (fixed[w.name] + hz)
                else:
                    A[c, r] -= a
                    rhs[c] += a * hz
                    # baris kontrol laju: sum a_sel * (bhp + hz - p_sel) = target
                    if w.kind == "inj":
                        s = a
                    elif w.mode == "ORAT":
                        s = wi * lo[c] / bo[c]
                    else:  # LRAT
                        s = wi * (lo[c] / bo[c] + lw[c] / bw[c])
                    A[r, r] += s; A[r, c] -= s; rhs[r] -= s * hz
            if fixed.get(w.name) is not None:
                A[r, r] = 1.0; rhs[r] = fixed[w.name]
            else:
                rhs[r] += w.rate * bw[[c for c, _ in w.perfs]].mean() if w.kind == "inj" else -(w.orat if w.mode == "ORAT" else w.lrat)
        x = np.linalg.solve(A, rhs)
        return x[:na], x[na:]

    fixed = {w.name: (w.bhp_lim if w.mode == "BHP" else None) for w in act_w}
    for _ in range(3):  # kontrol laju; kalau BHP melewati batas, pindah ke kontrol BHP
        pn, bh = solve(fixed)
        changed = False
        for m, w in enumerate(act_w):
            if fixed[w.name] is None:
                if (w.kind == "prod" and bh[m] < w.bhp_lim) or (w.kind == "inj" and bh[m] > w.bhp_lim):
                    fixed[w.name] = w.bhp_lim; changed = True
        if not changed:
            break
    for m, w in enumerate(act_w):
        w.bhp = float(bh[m])
    for w in wells.values():
        if w not in act_w:
            w.q = {k: 0.0 for k in w.q}

    # fluks total antar sel dari tekanan baru; laju sumur per perforasi (rm3/hari, positif = masuk reservoir)
    ft = tl * (pn[ca] - pn[cb]) - tg
    qcell = np.zeros(na)
    wq = []
    for w in act_w:
        gwell = (gw if w.kind == "inj" else go)[[c for c, _ in w.perfs]].mean()
        qs = [(c, wi * lt[c] * (w.bhp + gwell * (dep[c] - w.zref) - pn[c])) for c, wi in w.perfs]
        if w.kind == "prod":
            qs = [(c, min(q, 0.0)) for c, q in qs]   # tanpa aliran balik
        else:
            qs = [(c, max(q, 0.0)) for c, q in qs]
        for c, q in qs:
            qcell[c] += q
        wq.append((w, qs))

    # transport saturasi air, eksplisit, dengan sub-langkah CFL
    t_s = 0.0
    acc = {w.name: dict(o=0.0, w=0.0, wi=0.0, vp=0.0, vi=0.0) for w in act_w}
    bo_n, _, _ = fl.oil(pn)
    bw_n, _, _ = fl.water(pn)
    pv_n = fl.pv(pv0, pn)
    swg = np.linspace(fl.swc, 1, 200)
    k1, k2 = fl.kr(swg)
    fwg = (k1 / muw.mean()) / (k1 / muw.mean() + k2 / muo.mean() + 1e-30)
    dfmax = max(np.max(np.abs(np.diff(fwg) / np.diff(swg))), 1.0)
    while t_s < dtp - 1e-9:
        krw, kro = fl.kr(sw)
        lw, lo = krw / muw, kro / muo
        lwu = np.where(dphw >= 0, lw[ca], lw[cb])
        lou = np.where(dpho >= 0, lo[ca], lo[cb])
        fwu = lwu / np.maximum(lwu + lou, 1e-30)
        fw_ = fwu * (ft - ct * lou * (gwc - goc) * dzc)     # fluks air (total + segregasi gravitasi)
        fwc = lw / np.maximum(lw + lo, 1e-30)
        qw = np.where(qcell > 0, qcell, qcell * fwc)       # injeksi: air murni; produksi: menurut fw sel
        out = np.zeros(len(sw))
        np.add.at(out, ca, np.abs(ft)); np.add.at(out, cb, np.abs(ft))
        out += np.abs(qcell)
        dts = min(dtp - t_s, 0.4 * float(np.min(pv_n / np.maximum(out * dfmax, 1e-30))))
        div = np.zeros(len(sw))
        np.add.at(div, ca, fw_); np.add.at(div, cb, -fw_)
        sw = np.clip(sw + dts * (qw - div) / pv_n, fl.swc, 1.0)
        for w, qs in wq:
            a = acc[w.name]
            for c, q in qs:
                if q < 0:
                    a["o"] += -q * (1 - fwc[c]) / bo_n[c] * dts; a["w"] += -q * fwc[c] / bw_n[c] * dts; a["vp"] += -q * dts
                else:
                    a["wi"] += q / bw_n[c] * dts; a["vi"] += q * dts
        t_s += dts
    for w in act_w:
        a = acc[w.name]
        w.q = {"o": a["o"] / dtp, "w": a["w"] / dtp, "wi": a["wi"] / dtp, "vres_p": a["vp"] / dtp, "vres_i": a["vi"] / dtp}
        cum["fopt"] += a["o"]; cum["fwpt"] += a["w"]; cum["fwit"] += a["wi"]; cum["fvpt"] += a["vp"]; cum["fvit"] += a["vi"]
    return pn, sw


# ----------------------------------------------------------------------------
# 4. Menulis file biner Eclipse
# ----------------------------------------------------------------------------
TYP = {"INTE": (">i4", 1000), "REAL": (">f4", 1000), "DOUB": (">f8", 1000), "CHAR": ("S8", 105)}


def block(f, kw, typ, arr):
    dt_, per = TYP[typ]
    if typ == "CHAR":
        arr = np.array([str(x).ljust(8)[:8].encode() for x in arr], dtype="S8")
    else:
        arr = np.asarray(arr).astype(dt_)
    f.write(struct.pack(">i", 16) + kw.ljust(8).encode() + struct.pack(">i", len(arr)) + typ.encode() + struct.pack(">i", 16))
    for s in range(0, len(arr), per):
        ch = arr[s:s + per].tobytes()
        f.write(struct.pack(">i", len(ch)) + ch + struct.pack(">i", len(ch)))


UNITS = {"FOPR": "SM3/DAY", "FWPR": "SM3/DAY", "FWIR": "SM3/DAY", "FLPR": "SM3/DAY", "FOPT": "SM3", "FWPT": "SM3",
         "FWIT": "SM3", "FOIP": "SM3", "FPR": "BARSA", "FWCT": "", "FVPR": "RM3/DAY", "FVIR": "RM3/DAY",
         "FVPT": "RM3", "FVIT": "RM3", "WBHP": "BARSA", "WOPR": "SM3/DAY", "WWPR": "SM3/DAY", "WWIR": "SM3/DAY",
         "WLPR": "SM3/DAY", "WWCT": ""}


def write_results(stem, d, act, rows, restarts):
    nx, ny, nz = d.nx, d.ny, d.nz
    xs = np.concatenate([[0], np.cumsum(d.dx[0, 0, :])])
    ys = np.concatenate([[0], np.cumsum(d.dy[0, :, 0])])
    ztop, zbot = float(d.top.min()), float((d.top + d.dz).max())
    coord = np.array([[x, y, ztop, x, y, zbot] for y in ys for x in xs])
    zc = np.zeros((nz, 2, ny, 2, nx, 2))
    for ck, z in ((0, d.top), (1, d.top + d.dz)):
        for cj in (0, 1):
            for ci in (0, 1):
                zc[:, ck, :, cj, :, ci] = z
    with open(f"{stem}.EGRID", "wb") as f:
        gh = np.zeros(100, int); gh[0] = 1; gh[1:4] = [nx, ny, nz]
        block(f, "FILEHEAD", "INTE", np.zeros(100, int))
        block(f, "GRIDHEAD", "INTE", gh)
        block(f, "COORD", "REAL", coord.ravel())
        block(f, "ZCORN", "REAL", zc.ravel())
        block(f, "ACTNUM", "INTE", act.astype(int))
        block(f, "ENDGRID", "INTE", [])
    pv0 = (d.dx * d.dy * d.dz * d.ntg * d.poro).ravel()
    with open(f"{stem}.INIT", "wb") as f:
        block(f, "INTEHEAD", "INTE", np.zeros(10, int))
        block(f, "PORV", "REAL", np.where(act, pv0, 0.0))
        for kw, a in (("PORO", d.poro), ("PERMX", d.kx), ("PERMY", d.ky), ("PERMZ", d.kz), ("DEPTH", d.depth)):
            block(f, kw, "REAL", a.ravel()[act])
    with open(f"{stem}.UNRST", "wb") as f:
        for q, (t, p, sw) in enumerate(restarts):
            block(f, "SEQNUM", "INTE", [q])
            block(f, "INTEHEAD", "INTE", np.zeros(10, int))
            block(f, "DOUBHEAD", "DOUB", [t] + [0.0] * 4)
            block(f, "PRESSURE", "REAL", p)
            block(f, "SWAT", "REAL", sw)
    cols = [("TIME", ":+:+:+:+", "DAYS", lambda r: r["TIME"])]
    keys = rows[-1]
    wells = [k[1] for k in keys if isinstance(k, tuple) and k[0] == "WBHP"]
    for kw, names in d.smry:
        if kw.startswith("W"):
            for w in (names or wells):
                if (kw, w) in keys:
                    cols.append((kw, w, UNITS.get(kw, ""), lambda r, k=(kw, w): r.get(k, 0.0)))
        elif kw in keys:
            cols.append((kw, ":+:+:+:+", UNITS.get(kw, ""), lambda r, k=kw: r[k]))
    with open(f"{stem}.SMSPEC", "wb") as f:
        block(f, "DIMENS", "INTE", [len(cols), nx, ny, nz, 0, -1])
        block(f, "KEYWORDS", "CHAR", [c[0] for c in cols])
        block(f, "WGNAMES", "CHAR", [c[1] for c in cols])
        block(f, "NUMS", "INTE", [0] * len(cols))
        block(f, "UNITS", "CHAR", [c[2] for c in cols])
        block(f, "STARTDAT", "INTE", [d.start.day, d.start.month, d.start.year, 0, 0, 0])
    with open(f"{stem}.UNSMRY", "wb") as f:
        for q, r in enumerate(rows):
            block(f, "SEQHDR", "INTE", [q])
            block(f, "MINISTEP", "INTE", [q])
            block(f, "PARAMS", "REAL", [c[3](r) for c in cols])


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    try:
        rows = run(sys.argv[-1])
    except (SimError, lab.LabError) as e:
        sys.exit(f"minisim: {e}")
    last = rows[-1]
    print(f"minisim selesai: {len(rows) - 1} report step, {last['TIME']:g} hari, "
          f"minyak kumulatif {last['FOPT']:.0f} sm3, water cut akhir {last['FWCT'] * 100:.1f}%")


if __name__ == "__main__":
    main()
