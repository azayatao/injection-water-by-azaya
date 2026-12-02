#!/usr/bin/env python3
"""export_viewer.py - ubah hasil simulasi OPM Flow jadi satu file HTML interaktif.

Isi viewer: grid 3D berwarna (tekanan, Sw, So, serta selisih dari kondisi awal),
slider waktu + tombol play, grafik produksi (FOPR, FWCT, dst.), analisis ala
reservoir engineer (faktor perolehan, efisiensi sapuan, VRR), peta 2D berkontur,
irisan penampang, dan filter ambang.

Pemakaian (di folder yang berisi hasil simulasi):
    python3 export_viewer.py WATERFLOOD                  # satu skenario
    python3 export_viewer.py WATERFLOOD --tebak          # tebak breakthrough dulu
    python3 export_viewer.py DASAR/WATERFLOOD UJI/WATERFLOOD --label-b "PERMX x2" --tebak
                                                         # bandingkan A (dasar) vs B
Hasil: *_viewer.html  (buka di browser)
three.js: kalau folder vendor/ (di sebelah script ini) berisi three.module.min.js dan
OrbitControls.js, keduanya disisipkan ke HTML sehingga viewer jalan TANPA internet.
Kalau tidak ada, viewer memuat three.js dari internet (unpkg). run.sh mengunduhnya otomatis.
Untuk membuat skenario B secara otomatis, pakai lab.py.

Butuh: python3-numpy   ->   sudo apt-get install -y python3-numpy
File yang dibaca: BASE.EGRID, BASE.UNRST, BASE.SMSPEC, BASE.UNSMRY,
                  BASE.DATA (opsional, untuk sumur dan Bo/Bw), BASE.INIT (opsional, volume pori PORV)

Analisis paling akurat kalau hasil simulasi memuat INIT (bagian GRID) dan keyword SUMMARY
FOIP, FOPT, FVIR, FVPR, FVIT, FVPT. lab.py menambahkannya otomatis ke salinan .DATA.
Kalau tidak ada, viewer memakai perkiraan dan menjelaskannya di panel belajar.
"""
import argparse
import base64
import html
import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# 1. Pembaca format biner Eclipse (dipakai EGRID, UNRST, SMSPEC, UNSMRY)
#    Tiap blok: [header: keyword(8) jumlah(int) tipe(4)] lalu data dalam potongan.
#    Semua big-endian dan dibungkus penanda panjang record (Fortran).
# ----------------------------------------------------------------------------
DTYPES = {
    b"INTE": np.dtype(">i4"),
    b"REAL": np.dtype(">f4"),
    b"DOUB": np.dtype(">f8"),
    b"LOGI": np.dtype(">i4"),
    b"CHAR": np.dtype("S8"),
}


def read_ecl(path):
    """Hasilkan (keyword, array numpy) untuk tiap blok di file Eclipse biner."""
    buf = Path(path).read_bytes()
    pos = 0
    while pos < len(buf):
        hdr_len = struct.unpack_from(">i", buf, pos)[0]
        if hdr_len != 16:
            raise ValueError(f"{path}: header blok tidak valid di byte {pos} (file mungkin bukan biner Eclipse)")
        kw = buf[pos + 4:pos + 12].decode("ascii").strip()
        cnt = struct.unpack_from(">i", buf, pos + 12)[0]
        typ = buf[pos + 16:pos + 20]
        pos += hdr_len + 8
        if typ == b"MESS":
            yield kw, None
            continue
        if typ not in DTYPES:
            raise ValueError(f"{path}: tipe data {typ!r} pada keyword {kw} belum didukung")
        dt = DTYPES[typ]
        chunks, got = [], 0
        while got < cnt:
            rec = struct.unpack_from(">i", buf, pos)[0]
            n = rec // dt.itemsize
            chunks.append(np.frombuffer(buf, dtype=dt, count=n, offset=pos + 4))
            got += n
            pos += rec + 8
        yield kw, (np.concatenate(chunks) if chunks else np.array([], dtype=dt))


def find(base, ext):
    for e in (ext.upper(), ext.lower()):
        p = Path(f"{base}.{e}")
        if p.exists():
            return p
    return None


# ----------------------------------------------------------------------------
# 2. Grid: pojok-pojok sel dari COORD (pilar) dan ZCORN (kedalaman)
# ----------------------------------------------------------------------------
def load_grid_raw(path):
    g = {}
    for kw, a in read_ecl(path):
        g.setdefault(kw, a)  # ambil kemunculan pertama (grid utama)
    nx, ny, nz = (int(v) for v in g["GRIDHEAD"][1:4])
    act = (g["ACTNUM"] != 0) if "ACTNUM" in g else np.ones(nx * ny * nz, bool)
    return nx, ny, nz, g["COORD"].astype(float), g["ZCORN"].astype(float), act


def load_grid(path):
    nx, ny, nz, coord, zcorn, act = load_grid_raw(path)
    return nx, ny, nz, corners_from(nx, ny, nz, coord, zcorn), act


def corners_from(nx, ny, nz, coord, zcorn):
    coord = coord.reshape(ny + 1, nx + 1, 6)
    zc = zcorn.reshape(nz, 2, ny, 2, nx, 2)  # k, ck, j, cj, i, ci

    pts = np.empty((nz, 2, ny, 2, nx, 2, 3))
    for cj in (0, 1):
        for ci in (0, 1):
            pil = coord[cj:cj + ny, ci:ci + nx]            # (ny, nx, 6)
            x1, y1, z1, x2, y2, z2 = (pil[..., m] for m in range(6))
            z = zc[:, :, :, cj, :, ci]                     # (nz, 2, ny, nx)
            dz = z2 - z1
            t = np.where(dz != 0, (z - z1) / np.where(dz != 0, dz, 1), 0.0)
            pts[:, :, :, cj, :, ci, 0] = x1 + t * (x2 - x1)
            pts[:, :, :, cj, :, ci, 1] = y1 + t * (y2 - y1)
            pts[:, :, :, cj, :, ci, 2] = z
    # urutan sel: k, j, i ; urutan pojok: ck*4 + cj*2 + ci
    return pts.transpose(0, 2, 4, 1, 3, 5, 6).reshape(-1, 8, 3)


# ----------------------------------------------------------------------------
# 3. Hasil per timestep (restart): tekanan dan saturasi
# ----------------------------------------------------------------------------
def load_restart(path, act):
    steps, cur = [], None
    for kw, a in read_ecl(path):
        if kw == "SEQNUM":
            cur = {}
            steps.append(cur)
        elif cur is None or a is None:
            continue
        elif kw == "DOUBHEAD":
            cur["t"] = float(a[0])                          # waktu (hari)
        elif kw in ("PRESSURE", "SWAT", "SGAS"):
            full = np.full(act.size, np.nan)
            full[act] = a
            cur[kw] = full
    return [s for s in steps if "PRESSURE" in s and "t" in s]


# ----------------------------------------------------------------------------
# 4. Data produksi (summary)
# ----------------------------------------------------------------------------
SKIP = {"TIME", "YEARS", "DAY", "MONTH", "YEAR"}


def load_summary(spec_path, data_path):
    spec = {}
    for kw, a in read_ecl(spec_path):
        spec.setdefault(kw, a)

    def txt(a):
        return [x.decode("latin-1").strip() for x in a]

    kws = txt(spec["KEYWORDS"])
    names = txt(spec["WGNAMES"]) if "WGNAMES" in spec else [""] * len(kws)
    units = txt(spec["UNITS"]) if "UNITS" in spec else [""] * len(kws)
    rows = [a for kw, a in read_ecl(data_path) if kw == "PARAMS"]
    if not rows:
        return None
    m = np.array(rows, dtype=float)
    n = min(m.shape[1], len(kws))
    if "TIME" not in kws[:n]:
        return None
    time = m[:, kws.index("TIME")]
    series, unit_of = {}, {}
    for c in range(n):
        if kws[c] in SKIP:
            continue
        nm = names[c]
        label = kws[c] if nm in ("", ":+:+:+:+") else f"{kws[c]}:{nm}"
        series[label] = [round(float(v), 4) for v in m[:, c]]
        unit_of[label] = units[c]
    start = [int(v) for v in spec["STARTDAT"][:3]] if "STARTDAT" in spec else [1, 1, 2000]
    return {"time": [round(float(v), 4) for v in time], "series": series, "units": unit_of, "start": start}


# ----------------------------------------------------------------------------
# 5. Sumur dari blok WELSPECS di file .DATA (sederhana; kalau gagal, sumur tidak ditampilkan)
# ----------------------------------------------------------------------------
def load_wells(path):
    if path is None:
        return []
    txt = re.sub(r"--.*", "", path.read_text(errors="ignore"))
    m = re.search(r"^\s*WELSPECS\s*$(.*?)^\s*/\s*$", txt, re.S | re.M)
    wells = []
    if m:
        for line in m.group(1).splitlines():
            tok = line.split("/")[0].split()
            if len(tok) >= 6:
                try:
                    wells.append({"name": tok[0].strip("'"), "i": int(tok[2]), "j": int(tok[3]),
                                  "phase": tok[5].strip("'").upper()})
                except ValueError:
                    pass
    return wells


# ----------------------------------------------------------------------------
# 5b. Bahan analisis: volume pori (.INIT), volume sel (cadangan), Bo/Bw (.DATA)
# ----------------------------------------------------------------------------
def load_init(path, act):
    """PORV (volume pori, per sel) dari .INIT; None kalau tidak ada atau tidak terbaca."""
    if path is None:
        return None
    try:
        for kw, a in read_ecl(path):
            if kw != "PORV" or a is None:
                continue
            if a.size == int(act.sum()):
                full = np.full(act.size, np.nan)
                full[act] = a
                return full
            if a.size == act.size:
                return np.where(act, a.astype(float), np.nan)
            return None
    except (ValueError, struct.error, IndexError):
        return None
    return None


# 12 segitiga permukaan sel (urutan pojok: ck*4 + cj*2 + ci)
_TRI = [(0, 1, 3), (0, 3, 2), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 3, 7), (1, 7, 5)]


def cell_volumes(corners):
    """Volume bulk tiap sel: jumlah tetrahedron dari pusat sel ke permukaannya (sel cembung)."""
    ctr = corners.mean(axis=1)
    vol = np.zeros(len(corners))
    for a, b, d in _TRI:
        pa, pb, pd = (corners[:, m, :] - ctr for m in (a, b, d))
        vol += np.abs(np.einsum("ij,ij->i", pa, np.cross(pb, pd))) / 6.0
    return vol


def _nums(block):
    try:
        return [float(t.replace("D", "E").replace("d", "e")) for t in block.split()]
    except ValueError:
        return None


def load_pvt(path):
    """Bo (PVCDO, atau PVDO diinterpolasi di tekanan EQUIL) dan Bw (PVTW), kalau ada di .DATA utama (bukan INCLUDE)."""
    out = {"bo": None, "bw": None, "boSrc": None}
    if path is None:
        return out
    txt = re.sub(r"--.*", "", path.read_text(errors="ignore"))
    blk = lambda kw: (m.group(1) if (m := re.search(rf"^\s*{kw}\s*$(.*?)/", txt, re.S | re.M)) else None)
    for kw, key in (("PVCDO", "bo"), ("PVTW", "bw")):
        v = _nums(blk(kw) or "")
        if v and len(v) > 1:
            out[key] = v[1]
            if key == "bo":
                out["boSrc"] = "PVCDO"
    if out["bo"] is None and (v := _nums(blk("PVDO") or "")) and len(v) >= 3 and len(v) % 3 == 0:
        pr, bo = np.array(v[0::3]), np.array(v[1::3])
        eq = _nums(blk("EQUIL") or "")
        p0 = eq[1] if eq and len(eq) > 1 else pr[0]
        out["bo"] = round(float(np.interp(p0, pr, bo)), 4)
        out["boSrc"] = f"PVDO di {p0:g} (tekanan EQUIL)" if eq and len(eq) > 1 else "PVDO baris pertama"
    return out


def load_props(path):
    """Tabel SWOF, PVDO/PVCDO, PVTW, DENSITY untuk panel Lab konsep. INCLUDE ikut dibaca lewat lab.py kalau ada.
    Hanya tabel pertama tiap keyword; tabel dengan N* dilewati. Hasil None kalau SWOF tidak ditemukan."""
    if path is None:
        return None
    try:
        import lab  # lab.py satu folder; dipakai hanya untuk menempelkan INCLUDE
        txt = lab.load_deck(path)
    except Exception:
        txt = path.read_text(errors="ignore")
    txt = re.sub(r"--.*", "", txt)
    def table(kw, width):
        m = re.search(rf"^\s*{kw}\s*$(.*?)/", txt, re.S | re.M)
        v = _nums(m.group(1)) if m else None
        return [v[i:i + width] for i in range(0, len(v), width)] if v and len(v) % width == 0 else None
    def record(kw, defaults):
        m = re.search(rf"^\s*{kw}\s*$(.*?)/", txt, re.S | re.M)
        if not m:
            return None
        out, toks = list(defaults), []
        for t in m.group(1).split():
            r = re.fullmatch(r"(\d+)\*", t)
            toks += [None] * int(r.group(1)) if r else [t]
        for i, t in enumerate(toks[:len(out)]):
            if t is not None:
                try:
                    out[i] = float(t.replace("D", "E").replace("d", "e"))
                except ValueError:
                    return None
        return out
    def qinj():
        # jumlah target RATE injektor air di blok WCONINJE pertama (sm3/hari, kondisi permukaan)
        m = re.search(r"^\s*WCONINJE\s*$(.*?)^\s*/", txt, re.S | re.M)
        if not m:
            return None
        tot = 0.0
        for rec in m.group(1).split("/"):
            toks = []
            for t in rec.split():
                r = re.fullmatch(r"(\d+)\*", t)
                toks += [None] * int(r.group(1)) if r else [t.strip("'")]
            if len(toks) >= 5 and (toks[1] or "").upper().startswith("WAT") and (toks[3] or "").upper() == "RATE" and toks[4]:
                try:
                    tot += float(toks[4])
                except ValueError:
                    pass
        return tot or None
    swof = table("SWOF", 4)
    if not swof:
        return None
    return {"qinj": qinj(), "swof": swof, "pvdo": table("PVDO", 3), "pvcdo": record("PVCDO", (250, 1.0, 0.0, 1.0, 0.0)),
            "pvtw": record("PVTW", (250, 1.0, 4e-5, 0.5, 0.0)), "dens": record("DENSITY", (850, 1000, 1))}


# ----------------------------------------------------------------------------
# 6. Rakit data + template HTML
# ----------------------------------------------------------------------------
def b64(arr, dtype):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode("ascii")


def quantize(stack):
    """Deret (langkah, sel) -> Uint16 base64; 65535 = sel tidak aktif. Galat maksimum (hi-lo)/131068."""
    fin = np.isfinite(stack)
    lo, hi = (float(stack[fin].min()), float(stack[fin].max())) if fin.any() else (0.0, 1.0)
    q = np.full(stack.shape, 65535, dtype="<u2")
    q[fin] = np.round((stack[fin] - lo) / ((hi - lo) or 1.0) * 65534)
    return {"lo": lo, "hi": hi, "q": b64(q, "<u2")}


def _range(a):
    fin = np.isfinite(a)
    return [float(a[fin].min()), float(a[fin].max())] if fin.any() else [0.0, 1.0]


def build(base, every=1):
    base = Path(base)
    if base.suffix.upper() in (".DATA", ".EGRID", ".UNRST", ".UNSMRY", ".SMSPEC"):
        base = base.with_suffix("")
    files = {e: find(base, e) for e in ("EGRID", "UNRST", "SMSPEC", "UNSMRY", "DATA", "INIT")}
    missing = [e for e in ("EGRID", "UNRST") if files[e] is None]
    if missing:
        sys.exit(f"File hasil tidak ditemukan: {', '.join(f'{base}.{e}' for e in missing)}\n"
                 f"Jalankan simulasinya dulu dan pastikan UNIFOUT + RPTRST ada di file .DATA, "
                 f"serta jalankan script ini di folder yang sama dengan hasilnya.")

    nx, ny, nz, coord, zcorn, act = load_grid_raw(files["EGRID"])
    raw = load_restart(files["UNRST"], act)
    if not raw:
        sys.exit("Tidak ada data tekanan/saturasi di file .UNRST. Pastikan ada 'RPTRST BASIC=2 /' di bagian SOLUTION.")
    if every > 1:  # ambil tiap langkah ke-n, langkah terakhir selalu ikut
        raw = raw[::every] + ([raw[-1]] if (len(raw) - 1) % every else [])
    P = np.array([s["PRESSURE"] for s in raw])
    fields, ranges = {"p": quantize(P)}, {"p": _range(P), "dp": _range(P - P[0])}
    if all("SWAT" in s for s in raw):
        SW = np.array([s["SWAT"] for s in raw])
        fields["sw"] = quantize(SW)
        ranges.update(sw=_range(SW), dsw=_range(SW - SW[0]))
    if all("SGAS" in s for s in raw):
        SG = np.array([s["SGAS"] for s in raw])
        fields["sg"] = quantize(SG)
    if "sw" in fields or "sg" in fields:
        so = 1.0 - (SW if "sw" in fields else 0.0) - (SG if "sg" in fields else 0.0)
        ranges["so"] = _range(so)

    # bobot volume pori untuk analisis: PORV asli dari .INIT, kalau tidak ada pakai volume geometri sel
    porv = load_init(files["INIT"], act)
    if porv is not None and np.isfinite(porv[act]).all() and porv[act].sum() > 0:
        pv, pv_src = porv, "INIT"
    else:
        pv, pv_src = np.where(act, cell_volumes(corners_from(nx, ny, nz, coord, zcorn)), np.nan), "bulk"
    smry = load_summary(files["SMSPEC"], files["UNSMRY"]) if files["SMSPEC"] and files["UNSMRY"] else None

    return {
        "title": base.name,
        "dims": [nx, ny, nz],
        # geometri dikirim mentah (COORD + ZCORN), pojok sel dihitung di browser
        "grid": {"coord": b64(coord, "<f4"), "zcorn": b64(zcorn, "<f4"), "act": b64(act, "u1")},
        "steps": [{"t": round(s["t"], 4)} for s in raw],
        "fields": fields,
        "ranges": ranges,
        "smry": smry,
        "wells": load_wells(files["DATA"]),
        "pv": b64(pv, "<f4"),
        "pvSrc": pv_src,
        "pvt": load_pvt(files["DATA"]),
        "props": load_props(files["DATA"]),
    }, base


VENDOR_FILES = (("three.module.min.js", "three.module.js"), ("OrbitControls.js",))


def vendor_dir():
    return Path(os.environ.get("VIEWER_VENDOR") or Path(__file__).resolve().parent / "vendor")


def vendor_libs():
    """(three, orbit) dalam base64 kalau ada di vendor/, selain itu (None, None)."""
    found = []
    for names in VENDOR_FILES:
        f = next((vendor_dir() / n for n in names if (vendor_dir() / n).is_file()), None)
        if f is None or f.stat().st_size < 200:
            return None, None
        found.append(f.read_bytes())
    if b"OrbitControls" not in found[1]:
        return None, None
    return tuple(base64.b64encode(b).decode("ascii") for b in found)


def make_viewer(base_a, base_b=None, out=None, label_a=None, label_b=None, predict=False, every=1, note=None):
    """Tulis file viewer. Kalau base_b diisi, hasilnya perbandingan A vs B. note: catatan yang tampil di kartu judul."""
    data, base = build(base_a, every)
    data["note"] = note
    data["label"] = label_a or ("Dasar" if base_b else data["title"])
    if base_b:
        other, b = build(base_b, every)
        other["label"] = label_b or (b.name if b.name != base.name else (b.parent.name or "Skenario B"))
        data["compare"] = other
        default = f"{base}_banding_viewer.html" if b.name == base.name else f"{base}_vs_{b.name}_viewer.html"
    else:
        default = f"{base}_viewer.html"
    data["predict"] = bool(predict)
    out = Path(out) if out else Path(default)
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    three, orbit = vendor_libs()
    data["offline"] = three is not None
    page = (HTML.replace("__TITLE__", html.escape(data["title"])).replace("__THREE__", three or "")
            .replace("__ORBIT__", orbit or "").replace("__DATA__", blob))
    out.write_text(page, encoding="utf-8")
    return out, data


def embed_three(paths):
    """Sisipkan three.js dari vendor/ ke viewer yang sudah jadi (dibuat versi ini), supaya jalan tanpa internet."""
    three, orbit = vendor_libs()
    if three is None:
        sys.exit(f"three.js belum ada di {vendor_dir()}. Jalankan dulu: ./run.sh unduh-three")
    done = 0
    for p in map(Path, paths):
        try:
            t = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for tag, lib in (("lib-three", three), ("lib-orbit", orbit)):
            t, n = re.subn(rf'(<script id="{tag}" type="text/plain">)[^<]*(</script>)', lambda m: m.group(1) + lib + m.group(2), t, count=1)
            if not n:
                break
        else:
            p.write_text(t, encoding="utf-8")
            done += 1
            print(f"  three.js disisipkan: {p}")
            continue
        if p.suffix == ".html" and "Viewer Reservoir" in t:
            print(f"  dilewati (viewer versi lama, buat ulang dengan export_viewer.py): {p}")
    return done


def analysis_notes(d):
    """Daftar kalimat: data apa yang dipakai untuk RF, sapuan, VRR, dan apa yang kurang."""
    keys = set(d["smry"]["series"]) if d["smry"] else set()
    notes, missing = [], []
    notes.append("bobot pori: PORV dari .INIT" if d["pvSrc"] == "INIT"
                 else "bobot pori: volume geometri sel (porositas dianggap seragam; tambahkan INIT di GRID untuk PORV asli)")
    if {"FOPT", "FOIP"} <= keys:
        notes.append("faktor perolehan: FOPT / FOIP awal")
    elif "FOIP" in keys:
        notes.append("faktor perolehan: 1 - FOIP / FOIP awal")
    else:
        notes.append("faktor perolehan: PERKIRAAN dari So restart (mengabaikan perubahan Bo)")
    missing += [k for k in ("FOIP", "FOPT") if k not in keys]
    if {"FVIR", "FVPR"} <= keys:
        notes.append("VRR: FVIR / FVPR" + (" dan FVIT / FVPT" if {"FVIT", "FVPT"} <= keys else " (kumulatif dari integrasi laju)"))
    elif {"FWIR", "FOPR", "FWPR"} <= keys:
        bo, bw = d["pvt"]["bo"], d["pvt"]["bw"]
        notes.append(f"VRR: PERKIRAAN dari laju permukaan x Bo/Bw (Bo={bo if bo else 1.0}"
                     f"{' dari ' + d['pvt']['boSrc'] if d['pvt'].get('boSrc') else ''}, Bw={bw if bw else 1.0}; bisa diubah di viewer)")
    else:
        notes.append("VRR: tidak tersedia (butuh FVIR+FVPR, atau FWIR+FOPR+FWPR)")
    missing += [k for k in ("FVIR", "FVPR", "FVIT", "FVPT") if k not in keys]
    if missing:
        notes.append("keyword SUMMARY yang belum ada: " + " ".join(missing)
                     + "  (lab.py menambahkannya otomatis ke salinan .DATA)")
    return notes


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--sisip-three":
        n = embed_three(sys.argv[2:])
        print(f"{n} viewer sekarang bisa dibuka tanpa internet.")
        return
    ap = argparse.ArgumentParser(description="Ubah hasil OPM Flow jadi viewer HTML interaktif.",
                                 epilog="Viewer yang sudah jadi bisa diberi three.js offline: python3 export_viewer.py --sisip-three FILE.html ...")
    ap.add_argument("base", help="nama dasar hasil simulasi (skenario A), mis. WATERFLOOD")
    ap.add_argument("base_b", nargs="?", help="skenario B untuk dibandingkan (opsional)")
    ap.add_argument("-o", "--out", help="nama file keluaran")
    ap.add_argument("--label-a", help="nama skenario A di viewer")
    ap.add_argument("--label-b", help="nama skenario B di viewer")
    ap.add_argument("--tebak", action="store_true", help="mode prediksi: tebak breakthrough sebelum hasil dibuka")
    ap.add_argument("--setiap", type=int, default=1, metavar="N",
                    help="ambil tiap langkah restart ke-N saja (untuk grid besar; langkah terakhir selalu ikut)")
    a = ap.parse_args()
    out, data = make_viewer(a.base, a.base_b, a.out, a.label_a, a.label_b, a.tebak, max(1, a.setiap))
    for tag, d in (("A", data), ("B", data.get("compare"))):
        if d is None:
            continue
        nx, ny, nz = d["dims"]
        print(f"OK {tag if a.base_b else ''} grid {nx}x{ny}x{nz}, {len(d['steps'])} langkah waktu, "
              f"{len(d['smry']['series']) if d['smry'] else 0} deret produksi, {len(d['wells'])} sumur")
    for tag, d in (("A", data), ("B", data.get("compare"))):
        if d is not None:
            print(f"Analisis{' ' + tag if a.base_b else ''}: " + "; ".join(analysis_notes(d)))
    mb = out.stat().st_size / 1e6
    print("three.js: " + ("disisipkan dari vendor/ (viewer jalan tanpa internet)" if data["offline"] else
                          f"dimuat dari internet (unpkg); taruh file di {vendor_dir()} untuk mode offline"))
    print(f"Viewer: {out.resolve()}  ({mb:.1f} MB)")
    if mb > 80:
        print(f"Catatan: file besar. Coba --setiap 2 atau --setiap 5 untuk mengurangi langkah waktu.")


HTML = r"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light dark">
<title>__TITLE__ · Viewer Reservoir</title>
<style>
:root {
  --font: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Segoe UI Variable Text", "Segoe UI", system-ui, Roboto, sans-serif;
  --blue: #007aff; --green: #34c759; --orange: #ff9500; --red: #ff3b30;
  --fg: #1c1c1e; --sec: rgba(60,60,67,.78); --ter: rgba(60,60,67,.42);
  --glass: rgba(255,255,255,.74); --hair: rgba(60,60,67,.16); --fill: rgba(120,120,128,.14);
  --seg-on: #ffffff; --shadow: 0 10px 40px rgba(0,0,0,.14);
  --bg1: #f4f6fa; --bg2: #d6dce8; --overlay: rgba(0,0,0,.28);
}
html[data-theme="dark"] {
  --blue: #0a84ff; --green: #30d158; --orange: #ff9f0a; --red: #ff453a;
  --fg: #ffffff; --sec: rgba(235,235,245,.62); --ter: rgba(235,235,245,.3);
  --glass: rgba(28,28,30,.72); --hair: rgba(84,84,88,.55); --fill: rgba(118,118,128,.26);
  --seg-on: #636366; --shadow: 0 10px 40px rgba(0,0,0,.5);
  --bg1: #0b0e13; --bg2: #1a202b; --overlay: rgba(0,0,0,.5);
}
* { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
html, body { margin: 0; height: 100%; overflow: hidden; font-family: var(--font); color: var(--fg);
  background: linear-gradient(180deg, var(--bg1), var(--bg2)); -webkit-font-smoothing: antialiased; }
.hidden { display: none !important; }
button { font: inherit; color: inherit; border: 0; background: none; cursor: pointer; padding: 0; }
.glass { background: var(--glass); -webkit-backdrop-filter: blur(28px) saturate(180%); backdrop-filter: blur(28px) saturate(180%);
  border: .5px solid var(--hair); box-shadow: var(--shadow); }

#stage { position: fixed; inset: 0; }
#stage canvas { display: block; width: 100%; height: 100%; touch-action: none; }
#labels { position: fixed; inset: 0; pointer-events: none; overflow: hidden; }
/* menyeret model tidak boleh ikut menyeleksi teks; teks belajar dan kolom isian tetap bisa diseleksi */
body { -webkit-user-select: none; user-select: none; -webkit-touch-callout: none; }
input, textarea, #infocard, #lkcard .lktext { -webkit-user-select: text; user-select: text; }
.wlabel { position: absolute; transform: translate(-50%, -100%); padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600;
  color: #fff; background: var(--c); box-shadow: 0 2px 8px rgba(0,0,0,.3); white-space: nowrap; }

/* ---------- bar atas ---------- */
#top { position: fixed; z-index: 5; left: 12px; right: 12px; top: max(12px, env(safe-area-inset-top));
  display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-start; pointer-events: none; }
#top > * { pointer-events: auto; }
#titlecard { border-radius: 20px; padding: 12px 16px 12px; min-width: 210px; }
#title { font-size: 22px; font-weight: 700; letter-spacing: -.02em; line-height: 1.15; }
#meta { font-size: 13px; color: var(--sec); margin-top: 2px; }
#note { font-size: 12.5px; font-weight: 600; color: #b25000; margin-top: 6px; max-width: 300px; line-height: 1.35; }
html[data-theme="dark"] #note { color: #ffb340; }
#legend { margin-top: 10px; }
#ltitle { font-size: 12px; color: var(--sec); margin-bottom: 5px; }
#grad { height: 8px; border-radius: 4px; }
#lrange { display: flex; justify-content: space-between; font-size: 11px; color: var(--sec); margin-top: 3px; font-variant-numeric: tabular-nums; }
#propwrap { margin: 0 auto; border-radius: 14px; padding: 4px; }
.seg { display: inline-flex; background: var(--fill); border-radius: 10px; padding: 2px; gap: 2px; }
.seg button { font-size: 13px; font-weight: 500; padding: 6px 14px; border-radius: 8px; white-space: nowrap; transition: background .15s; }
.seg button.on { background: var(--seg-on); font-weight: 600; box-shadow: 0 1px 3px rgba(0,0,0,.18), 0 0 0 .5px rgba(0,0,0,.04); }
#actions { display: flex; gap: 8px; }
.rbtn { width: 44px; height: 44px; border-radius: 50%; display: grid; place-items: center; color: var(--blue); transition: transform .12s; }
.rbtn:active, .chip:active, #play:active { transform: scale(.94); }
.rbtn svg { width: 22px; height: 22px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }

/* ---------- sheet bawah ---------- */
#sheet { position: fixed; z-index: 5; left: 50%; transform: translateX(-50%); bottom: max(12px, env(safe-area-inset-bottom));
  width: min(940px, calc(100% - 24px)); border-radius: 26px; padding: 6px 18px 16px; }
#grab { display: block; width: 64px; height: 22px; margin: 0 auto 4px; position: relative; cursor: pointer; }
#grab::before { content: ""; position: absolute; left: 13px; right: 13px; top: 8px; height: 5px; border-radius: 3px; background: var(--ter); }
#transport { display: grid; grid-template-columns: 46px 1fr auto; gap: 14px; align-items: center; }
#play { width: 46px; height: 46px; border-radius: 50%; background: var(--blue); color: #fff; display: grid; place-items: center; transition: transform .12s; }
#play svg { width: 20px; height: 20px; fill: currentColor; }
#timebox { text-align: right; min-width: 150px; }
#tmain { font-size: 17px; font-weight: 600; font-variant-numeric: tabular-nums; }
#tsub { font-size: 12px; color: var(--sec); }
input[type=range].ios { -webkit-appearance: none; appearance: none; width: 100%; height: 28px; background: transparent; margin: 0; --p: 0%; cursor: pointer; }
input[type=range].ios:focus { outline: none; }
input[type=range].ios::-webkit-slider-runnable-track { height: 4px; border-radius: 2px; background: linear-gradient(to right, var(--blue) var(--p), var(--fill) var(--p)); }
input[type=range].ios::-webkit-slider-thumb { -webkit-appearance: none; width: 26px; height: 26px; margin-top: -11px; border-radius: 50%; background: #fff;
  box-shadow: 0 1px 5px rgba(0,0,0,.32), 0 0 0 .5px rgba(0,0,0,.1); }
input[type=range].ios::-moz-range-track { height: 4px; border-radius: 2px; background: var(--fill); }
input[type=range].ios::-moz-range-progress { height: 4px; border-radius: 2px; background: var(--blue); }
input[type=range].ios::-moz-range-thumb { width: 26px; height: 26px; border: 0; border-radius: 50%; background: #fff; box-shadow: 0 1px 5px rgba(0,0,0,.32); }
#more { margin-top: 12px; }
#sheet.collapsed #more { display: none; }
#kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); gap: 8px; margin-bottom: 12px; }
.kpi { background: var(--fill); border-radius: 14px; padding: 9px 12px; }
.kpi .l { font-size: 12px; color: var(--sec); }
.kpi .v { font-size: 21px; font-weight: 600; letter-spacing: -.01em; font-variant-numeric: tabular-nums; }
.kpi .u { font-size: 12px; font-weight: 500; color: var(--sec); margin-left: 3px; }
#chips { display: flex; gap: 6px; overflow-x: auto; padding-bottom: 8px; scrollbar-width: none; }
#chips::-webkit-scrollbar { display: none; }
.chip { flex: none; background: var(--fill); border-radius: 999px; padding: 5px 13px; font-size: 13px; font-weight: 500; white-space: nowrap; transition: transform .12s; }
.chip.on { background: var(--blue); color: #fff; }
#chartwrap { position: relative; height: 160px; }
#chart { position: absolute; inset: 0; width: 100%; height: 100%; touch-action: none; cursor: crosshair; }

/* ---------- tooltip ---------- */
#tip { position: fixed; z-index: 8; pointer-events: none; border-radius: 12px; padding: 8px 11px; font-size: 12px; line-height: 1.5;
  font-variant-numeric: tabular-nums; white-space: pre; display: none; }

/* ---------- pengaturan ---------- */
#settings { position: fixed; z-index: 9; top: calc(max(12px, env(safe-area-inset-top)) + 58px); right: 12px; width: 320px; max-width: calc(100% - 24px);
  max-height: calc(100dvh - 90px); overflow: auto; border-radius: 22px; padding: 6px 14px 14px; }
#settings h3 { margin: 12px 4px 2px; font-size: 13px; font-weight: 600; color: var(--sec); text-transform: uppercase; letter-spacing: .03em; }
.group { background: var(--fill); border-radius: 13px; margin: 6px 0 4px; }
.row { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 9px 13px; min-height: 44px; font-size: 15px; }
.row + .row { border-top: .5px solid var(--hair); }
.row.col { flex-direction: column; align-items: stretch; gap: 4px; }
.row .val { color: var(--sec); font-size: 14px; font-variant-numeric: tabular-nums; }
.sw { position: relative; width: 51px; height: 31px; flex: none; }
.sw input { position: absolute; opacity: 0; inset: 0; width: 100%; height: 100%; margin: 0; cursor: pointer; z-index: 1; }
.sw span { position: absolute; inset: 0; border-radius: 16px; background: var(--fill); transition: background .2s; }
html[data-theme="light"] .sw span { background: rgba(120,120,128,.3); }
.sw span::after { content: ""; position: absolute; top: 2px; left: 2px; width: 27px; height: 27px; border-radius: 50%; background: #fff;
  box-shadow: 0 2px 5px rgba(0,0,0,.3); transition: transform .2s; }
.sw input:checked + span { background: var(--green); }
.sw input:checked + span::after { transform: translateX(20px); }
.row .seg { max-width: 100%; }
.row .seg button { padding: 5px 10px; font-size: 13px; }
#layers { display: flex; flex-wrap: wrap; gap: 6px; }

/* ---------- modal info ---------- */
#info { position: fixed; z-index: 20; inset: 0; background: var(--overlay); -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px);
  display: grid; place-items: center; padding: 16px; }
#infocard { width: min(560px, 100%); max-height: calc(100dvh - 32px); overflow: auto; border-radius: 26px; padding: 18px 22px 22px; }
#infohead { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }
#infohead h2 { margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -.02em; }
#infoclose { color: var(--blue); font-size: 17px; font-weight: 600; }
#infocard h4 { margin: 18px 0 6px; font-size: 13px; font-weight: 600; color: var(--sec); text-transform: uppercase; letter-spacing: .03em; }
#infocard p, #infocard li { font-size: 15px; line-height: 1.5; margin: 0 0 8px; }
#infocard ol, #infocard ul { margin: 0; padding-left: 20px; }
#infocard .stat { background: var(--fill); border-radius: 13px; padding: 10px 14px; font-size: 14px; font-variant-numeric: tabular-nums; }
#infocard dt { font-weight: 600; font-size: 15px; }
#infocard dd { margin: 0 0 8px; font-size: 14px; color: var(--sec); line-height: 1.45; }
#notebox textarea { width: 100%; min-height: 84px; resize: vertical; border: 0; border-radius: 12px; padding: 9px 12px; background: var(--fill); color: var(--fg); font: inherit; font-size: 14px; }
#mdhint { font-size: 13px; color: var(--sec); margin: 6px 0 0; }
#infocard code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; background: var(--fill); padding: 1px 6px; border-radius: 5px; }

/* ---------- lab konsep ---------- */
#lk { position: fixed; z-index: 20; inset: 0; background: var(--overlay); -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px);
  display: grid; place-items: center; padding: 16px; }
#lkcard { width: min(640px, 100%); max-height: calc(100dvh - 32px); overflow: auto; border-radius: 26px; padding: 18px 22px 22px; }
.mhead { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
.mhead h2 { margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -.02em; }
.mclose { color: var(--blue); font-size: 17px; font-weight: 600; }
#lkbar { display: flex; flex-wrap: wrap; gap: 8px; justify-content: space-between; margin-bottom: 10px; }
#lkcase:empty { display: none; }
#lkbody canvas { display: block; width: 100%; height: 260px; border-radius: 14px; background: var(--fill); }
#lkbody .lkkey { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12.5px; color: var(--sec); margin: 6px 2px 2px; }
#lkbody .lkkey i { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 5px; }
#lkbody .lkkey i.dash { background: repeating-linear-gradient(90deg, currentColor 0 4px, transparent 4px 7px) !important; }
#lkbody .ctl { display: grid; grid-template-columns: 1fr auto; gap: 2px 10px; align-items: center; font-size: 14px; margin: 10px 2px 0; }
#lkbody .ctl input[type=range] { grid-column: 1 / -1; }
#lkbody .ctl .val { font-variant-numeric: tabular-nums; color: var(--sec); }
#lkbody .out { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 8px; margin-top: 12px; }
#lkbody .out div { background: var(--fill); border-radius: 13px; padding: 8px 12px; font-size: 12.5px; color: var(--sec); }
#lkbody .out b { display: block; font-size: 17px; color: var(--fg); font-variant-numeric: tabular-nums; }
#lkbody .lktext { font-size: 14.5px; line-height: 1.55; margin-top: 12px; }
#lkbody .lktext p { margin: 0 0 8px; }
#lkbody .chk2 { font-size: 14px; display: inline-flex; gap: 6px; align-items: center; margin-top: 8px; }
#lkbody .lock { font-size: 13px; color: var(--sec); background: var(--fill); border-radius: 12px; padding: 8px 12px; margin-top: 10px; }
@media (max-width: 680px) { #lkbody canvas { height: 210px; } #lkcard { padding: 14px 14px 18px; } }

/* ---------- perbandingan & tebakan ---------- */
.clabel { border-radius: 999px; }
.kpi .b { font-size: 12px; color: var(--sec); margin-top: 1px; font-variant-numeric: tabular-nums; }
#key { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 12px; color: var(--sec); margin-bottom: 8px; }
#key i { display: inline-block; width: 18px; border-top: 3px solid var(--blue); margin-right: 6px; vertical-align: middle; }
#key i.kb { border-top: 3px dashed var(--orange); }
#predict, #result { position: fixed; z-index: 6; left: 50%; transform: translateX(-50%); bottom: max(12px, env(safe-area-inset-bottom));
  width: min(620px, calc(100% - 24px)); max-height: 62dvh; overflow: auto; border-radius: 26px; padding: 16px 20px 18px; }
#predict h2 { margin: 0 0 4px; font-size: 20px; letter-spacing: -.02em; }
#predict p, #result p { margin: 4px 0 10px; font-size: 14px; line-height: 1.45; color: var(--sec); }
#guessv { font-size: 26px; font-weight: 700; font-variant-numeric: tabular-nums; }
#predict textarea { width: 100%; min-height: 52px; resize: vertical; border: 0; border-radius: 12px; padding: 9px 12px; background: var(--fill); color: var(--fg); font: inherit; font-size: 14px; }
#predict label.chk { display: flex; gap: 8px; align-items: center; font-size: 14px; margin: 2px 0 10px; }
.btns { display: flex; gap: 8px; justify-content: flex-end; margin-top: 12px; }
.btn { padding: 10px 18px; border-radius: 13px; background: var(--fill); font-weight: 600; font-size: 15px; }
.btn.primary { background: var(--blue); color: #fff; }
#result { bottom: auto; top: 50%; transform: translate(-50%, -50%); z-index: 12; }
#result .big { font-size: 20px; font-weight: 700; margin-bottom: 6px; }
#result .stat { background: var(--fill); border-radius: 13px; padding: 10px 14px; font-size: 14px; line-height: 1.7; font-variant-numeric: tabular-nums; }
body.locked #sheet { display: none; }

/* ---------- analisis: peta 2D, irisan, filter ---------- */
#viewwrap { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
#viewwrap .seg button { padding: 5px 12px; }
#mapctl { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; margin-bottom: 8px; font-size: 13px; }
#mapctl .seg button { padding: 5px 10px; font-size: 12.5px; }
#mapidxbox { display: flex; align-items: center; gap: 8px; flex: 1 1 190px; min-width: 150px; }
#mapidxbox input[type=range] { flex: 1; min-width: 90px; }
#mapidxv { font-size: 12px; color: var(--sec); white-space: nowrap; font-variant-numeric: tabular-nums; }
#mapctl label.chk2 { display: inline-flex; gap: 6px; align-items: center; white-space: nowrap; }
#maps { display: flex; gap: 10px; }
.mapcell { flex: 1 1 0; min-width: 0; }
.mapcell .mt { font-size: 12px; color: var(--sec); margin-bottom: 3px; }
.mapcell canvas { display: block; width: 100%; height: 190px; border-radius: 12px; background: var(--fill); cursor: crosshair; }
#mapinfo { font-size: 12px; color: var(--sec); min-height: 16px; margin-top: 6px; font-variant-numeric: tabular-nums; }
#mapnote { font-size: 11px; color: var(--sec); margin-top: 2px; }
.row input[type=number] { width: 72px; font: inherit; color: var(--fg); background: var(--fill); border: 0; border-radius: 9px; padding: 5px 8px; }
@media (max-width: 680px) { #maps { flex-direction: column; } .mapcell canvas { height: 150px; } }

/* ---------- aksesibilitas, mode sederhana, tur, glosarium ---------- */
:focus-visible { outline: 2.5px solid var(--blue); outline-offset: 2px; border-radius: 8px; }
@media (pointer: coarse) { .chip, .seg button { min-height: 40px; } .seg button { padding-top: 8px; padding-bottom: 8px; } }
body.simple .full-only { display: none !important; }
.term { border-bottom: 1.5px dotted currentColor; cursor: help; }
#gloss { position: fixed; z-index: 40; max-width: 290px; border-radius: 14px; padding: 10px 13px; font-size: 13px; line-height: 1.45; display: none; }
#gloss b { display: block; margin-bottom: 2px; }
#tourring { position: fixed; z-index: 29; border-radius: 18px; pointer-events: none; box-shadow: 0 0 0 4px var(--blue), 0 0 0 9999px rgba(0,0,0,.38);
  transition: all .25s ease; }
#tourring.center { left: 50% !important; top: 50% !important; width: 0 !important; height: 0 !important; box-shadow: 0 0 0 9999px rgba(0,0,0,.38); }
#tourcard { position: fixed; z-index: 30; width: min(360px, calc(100% - 24px)); border-radius: 20px; padding: 14px 18px 14px; }
#tourcard h3 { margin: 2px 0 4px; font-size: 18px; letter-spacing: -.01em; }
#tourcard p { margin: 0; font-size: 14px; line-height: 1.5; color: var(--sec); }
#tourn { font-size: 12px; color: var(--sec); }
#tourcard .btns { margin-top: 12px; } #tourcard .btn { padding: 9px 14px; }
#tourskip { margin-right: auto; }
#infocard details { border-top: .5px solid var(--hair); padding: 2px 0; }
#infocard summary { cursor: pointer; padding: 10px 0; font-size: 15px; font-weight: 600; list-style-position: outside; }
#infocard .lead { font-size: 16px; }
.linkbtn { color: var(--blue); font-weight: 600; font-size: 15px; padding: 10px 0; }

@media (max-width: 680px) {
  #titlecard { flex: 1 1 100%; }
  #propwrap { margin: 0; flex: 1 1 auto; }
  #propwrap .seg { display: flex; } #propwrap .seg button { flex: 1; padding: 6px 6px; }
  #actions { margin-left: auto; }
  #transport { grid-template-columns: 46px 1fr; } #timebox { grid-column: 1 / -1; text-align: left; display: flex; justify-content: space-between; align-items: baseline; }
  #chartwrap { height: 130px; }
  #sheet { max-height: calc(100dvh - 210px); overflow-y: auto; }
  .kpi { padding: 6px 10px; } .kpi .v { font-size: 17px; } .kpi .b { font-size: 11px; }
  #kpis { grid-template-columns: repeat(2, 1fr); }
}
</style>
</head>
<body>
<div id="stage"></div>
<div id="labels"></div>

<div id="top">
  <div id="titlecard" class="glass">
    <div id="title"></div>
    <div id="meta"></div>
    <div id="note" class="hidden"></div>
    <div id="legend"><div id="ltitle"></div><div id="grad"></div><div id="lrange"><span id="lmin"></span><span id="lmax"></span></div></div>
  </div>
  <div id="propwrap" class="glass"><div class="seg" id="propseg"></div></div>
  <div id="actions">
    <button class="rbtn glass" id="btnInfo" aria-label="Pelajari"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v6"/><circle cx="12" cy="7.6" r=".7" fill="currentColor"/></svg></button>
    <button class="rbtn glass" id="btnLab" aria-label="Lab konsep" title="Lab konsep"><svg viewBox="0 0 24 24"><path d="M9.5 3.5h5M10.5 3.5v5.2L5.2 18a1.6 1.6 0 0 0 1.4 2.5h10.8a1.6 1.6 0 0 0 1.4-2.5l-5.3-9.3V3.5"/><path d="M7.6 14.5h8.8"/></svg></button>
    <button class="rbtn glass" id="btnSet" aria-label="Pengaturan"><svg viewBox="0 0 24 24"><path d="M4 7h9M19 7h1M4 17h1M11 17h9"/><circle cx="16" cy="7" r="2.4"/><circle cx="8" cy="17" r="2.4"/></svg></button>
    <button class="rbtn glass" id="btnShot" aria-label="Simpan gambar"><svg viewBox="0 0 24 24"><path d="M4 8.5h3l1.5-2h7l1.5 2h3a1 1 0 0 1 1 1v8.5a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9.5a1 1 0 0 1 1-1z"/><circle cx="12" cy="13.5" r="3.4"/></svg></button>
  </div>
</div>

<div id="tip" class="glass"></div>
<div id="gloss" class="glass" role="tooltip"></div>
<div id="tourring" class="hidden"></div>
<div id="tourcard" class="glass hidden" role="dialog" aria-labelledby="tourtitle">
  <div id="tourn"></div><h3 id="tourtitle"></h3><p id="tourtext"></p>
  <div class="btns"><button class="btn" id="tourskip">Lewati</button><button class="btn" id="tourprev">Kembali</button><button class="btn primary" id="tournext">Lanjut</button></div>
</div>

<div id="predict" class="glass hidden">
  <h2>Tebak dulu</h2>
  <p id="pq"></p>
  <div id="guessv"></div>
  <input id="guess" class="ios" type="range" min="0" step="1" aria-label="Tebakan hari breakthrough">
  <label class="chk"><input type="checkbox" id="never"> Menurutku air tidak tembus selama simulasi</label>
  <textarea id="why" placeholder="Alasanmu (opsional): kenapa lebih cepat atau lebih lambat?"></textarea>
  <div class="btns"><button class="btn" id="skip">Lewati</button><button class="btn primary" id="lock" disabled>Kunci tebakan</button></div>
</div>

<div id="result" class="glass hidden"><div id="resultbody"></div>
  <div class="btns"><button class="btn" id="retry">Tebak ulang</button><button class="btn" id="rclose">Lihat grafik</button><button class="btn primary" id="rplay">Putar animasi</button></div>
</div>

<section id="sheet" class="glass">
  <button id="grab" title="Ciutkan / bentangkan" aria-label="Ciutkan atau bentangkan panel"></button>
  <div id="transport">
    <button id="play" aria-label="Play"></button>
    <input id="slider" class="ios" type="range" min="0" value="0" step="1" aria-label="Waktu">
    <div id="timebox"><div id="tmain"></div><div id="tsub"></div></div>
  </div>
  <div id="more">
    <div id="kpis"></div>
    <div id="viewwrap" class="full-only"><div class="seg" id="viewseg"></div></div>
    <div id="chips" class="full-only"></div>
    <div id="key" class="hidden full-only"></div>
    <div id="chartwrap" class="full-only"><canvas id="chart" aria-label="Grafik produksi; klik untuk loncat ke waktu itu"></canvas></div>
    <div id="mapbox" class="hidden full-only">
      <div id="mapctl">
        <div class="seg" id="mapmode"></div>
        <div id="mapidxbox"><input id="mapidx" class="ios" type="range" min="1" max="1" value="1" step="1" aria-label="Indeks irisan"><span id="mapidxv"></span></div>
        <label class="chk2"><input type="checkbox" id="mapcontour" checked> Kontur</label>
        <label class="chk2"><input type="checkbox" id="maphl"> Sorot di 3D</label>
      </div>
      <div id="maps"></div>
      <div id="mapinfo"></div>
      <div id="mapnote">Sumbu adalah indeks sel, bukan koordinat sebenarnya. Kontur diinterpolasi antar pusat sel dan skala warnanya sama dengan model 3D.</div>
    </div>
  </div>
</section>

<div id="settings" class="glass hidden">
  <h3>Mode</h3>
  <div class="group"><div class="row"><div class="seg" id="modeseg" style="width:100%"></div></div>
    <div class="row" style="font-size:13px;color:var(--sec)">Sederhana: model 3D, waktu, dan 3 angka utama. Lengkap: semua properti, grafik, peta 2D, analisis, dan filter.</div></div>
  <h3>Tampilan</h3>
  <div class="group">
    <div class="row"><span>Garis sel</span><label class="sw"><input type="checkbox" id="swEdges" checked><span></span></label></div>
    <div class="row"><span>Label sumur</span><label class="sw"><input type="checkbox" id="swLabels" checked><span></span></label></div>
    <div class="row"><span>Putar otomatis</span><label class="sw"><input type="checkbox" id="swRotate"><span></span></label></div>
    <div class="row col"><div style="display:flex;justify-content:space-between"><span>Skala vertikal</span><span class="val" id="exagv"></span></div>
      <input id="exag" class="ios" type="range" min="1" max="30" value="6" step="1"></div>
  </div>
  <h3 class="full-only">Lapisan</h3>
  <div class="group full-only"><div class="row col" id="layerrow"><div id="layers"></div></div></div>
  <h3 class="full-only">Analisis</h3>
  <div class="group full-only">
    <div class="row col"><div style="display:flex;justify-content:space-between"><span>Ambang “tersapu” (ΔSw ≥)</span><span class="val" id="sweepv"></span></div>
      <input id="sweepthr" class="ios" type="range" min="1" max="30" value="5" step="1"></div>
    <div class="row col hidden" id="vrrfb"><span style="font-size:13px;color:var(--sec)">VRR diperkirakan dari laju permukaan. Atur faktor volume formasi (konstan):</span>
      <div style="display:flex;gap:10px;align-items:center"><span>Bo</span><input id="bo" type="number" step="0.01" min="0.5" max="3"><span>Bw</span><input id="bw" type="number" step="0.01" min="0.5" max="3"></div></div>
  </div>
  <h3 class="full-only">Filter sel</h3>
  <div class="group full-only">
    <div class="row"><span>Sembunyikan sel di bawah ambang</span><label class="sw"><input type="checkbox" id="swThr"><span></span></label></div>
    <div class="row col"><div style="display:flex;justify-content:space-between"><span id="thrname">Ambang</span><span class="val" id="thrv"></span></div>
      <input id="thr" class="ios" type="range" min="0" max="100" value="50" step="1"></div>
  </div>
  <h3>Kamera</h3>
  <div class="group"><div class="row"><div class="seg" id="camseg" style="width:100%"></div></div></div>
  <h3>Kecepatan animasi</h3>
  <div class="group"><div class="row"><div class="seg" id="speedseg" style="width:100%"></div></div></div>
  <h3>Tema</h3>
  <div class="group"><div class="row"><div class="seg" id="themeseg" style="width:100%"></div></div></div>
  <div class="group"><div class="row"><button class="linkbtn" id="tourbtn">Ulangi tur singkat</button></div></div>
</div>

<div id="lk" class="hidden" role="dialog" aria-labelledby="lktitle">
  <div id="lkcard" class="glass">
    <div class="mhead"><h2 id="lktitle">Lab konsep</h2><button id="lkclose" class="mclose">Selesai</button></div>
    <div id="lkbar"><div class="seg" id="lktabs"></div><div class="seg" id="lkcase"></div></div>
    <div id="lkbody"></div>
  </div>
</div>
<div id="info" class="hidden" role="dialog" aria-labelledby="infotitle">
  <div id="infocard" class="glass">
    <div id="infohead"><h2 id="infotitle">Cara membaca model ini</h2><button id="infoclose">Selesai</button></div>
    <div id="infobody"></div>
    <div id="notebox">
      <h4>Catatan eksperimen untuk Obsidian</h4>
      <textarea id="mynote" aria-label="Catatanmu" placeholder="Apa yang kamu amati? Kenapa hasilnya begitu? Apa yang ingin dicoba berikutnya?"></textarea>
      <div class="btns"><button class="btn primary" id="mdbtn">Unduh catatan .md</button></div>
      <p id="mdhint"></p>
    </div>
  </div>
</div>

<script id="data" type="application/json">__DATA__</script>
<script id="lib-three" type="text/plain">__THREE__</script>
<script id="lib-orbit" type="text/plain">__ORBIT__</script>
<script type="importmap">
{ "imports": {
  "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
  "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
} }
</script>
<script type="module">
// three.js: dari salinan yang disisipkan (offline) kalau ada, kalau tidak dari internet
const unb64 = s => Uint8Array.from(atob(s), ch => ch.charCodeAt(0));
async function loadLibs() {
  const t = document.getElementById('lib-three').textContent.trim();
  if (!t || t.startsWith('__')) return [await import('three'), await import('three/addons/controls/OrbitControls.js')];
  const js = b => URL.createObjectURL(new Blob([b], { type: 'text/javascript' }));
  const threeURL = js(unb64(t));
  const orbit = new TextDecoder().decode(unb64(document.getElementById('lib-orbit').textContent.trim()))
    .replace(/from\s*['"]three['"]/g, `from '${threeURL}'`);
  return [await import(threeURL), await import(js(orbit))];
}
let THREE, OrbitControls;
try { const [t, o] = await loadLibs(); THREE = t; OrbitControls = o.OrbitControls; }
catch (err) {
  document.body.innerHTML = `<div style="max-width:560px;margin:60px auto;padding:0 20px;font:16px/1.5 system-ui,sans-serif">
    <h2>Model 3D gagal dimuat</h2><p>Viewer ini memuat three.js dari internet, dan sepertinya tidak ada koneksi.</p>
    <p>Supaya bisa dibuka tanpa internet, jalankan di Ubuntu: <code>./run.sh --unduh-three</code>, lalu buat ulang viewernya.</p>
    <p style="color:#888;font-size:13px">${String(err).replace(/</g, '&lt;')}</p></div>`;
  throw err;
}

const $ = id => document.getElementById(id);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const D = JSON.parse($('data').textContent);
const CASES = D.compare ? [D, D.compare] : [D];
const CMP = CASES.length > 1;
const TAG = ['A', 'B'];
const [nx, ny, nz] = D.dims;
const S = D.smry;
if (CASES.some(k => !k.steps.length)) { document.body.innerHTML = '<p style="padding:30px">Tidak ada data langkah waktu.</p>'; throw new Error('no steps'); }
// ---- data biner: base64 -> typed array (NaN / 65535 = sel tidak aktif)
async function bytes(b) {
  try { return new Uint8Array(await (await fetch('data:application/octet-stream;base64,' + b)).arrayBuffer()); }
  catch { return unb64(b); }
}
const f32 = async b => new Float32Array((await bytes(b)).buffer);
for (const k of CASES) {
  k.times = k.steps.map(s => s.t);
  k.ncell = k.dims[0] * k.dims[1] * k.dims[2];
  k.coord = await f32(k.grid.coord); k.zcorn = await f32(k.grid.zcorn); k.act = await bytes(k.grid.act);
  k.pv = await f32(k.pv);
  for (const f of Object.values(k.fields)) { f.q = new Uint16Array((await bytes(f.q)).buffer); f.sc = (f.hi - f.lo) / 65534; }
  k.cache = new Map();
}
// nilai satu properti pada satu langkah, sebagai Float32Array (NaN = tidak aktif); disimpan di cache kecil
function V(kase, prop, si) {
  const key = prop + ':' + si, hit = kase.cache.get(key);
  if (hit) return hit;
  const n = kase.ncell, out = new Float32Array(n), F_ = kase.fields;
  const raw = (f, s, c) => { const q = f.q[s * n + c]; return q === 65535 ? NaN : f.lo + q * f.sc; };
  if (F_[prop]) for (let c = 0; c < n; c++) out[c] = raw(F_[prop], si, c);
  else if (prop === 'so') for (let c = 0; c < n; c++) out[c] = 1 - (F_.sw ? raw(F_.sw, si, c) : 0) - (F_.sg ? raw(F_.sg, si, c) : 0);
  else if (prop === 'dsw' || prop === 'dp') {
    const f = F_[prop === 'dsw' ? 'sw' : 'p'];
    for (let c = 0; c < n; c++) out[c] = raw(f, si, c) - raw(f, 0, c);
  } else return null;
  kase.cache.set(key, out);
  if (kase.cache.size > 12) kase.cache.delete(kase.cache.keys().next().value);
  return out;
}
const fin = v => v === v;
// garis waktu gabungan, supaya A dan B selalu dibandingkan pada hari yang sama
const TIMES = [...new Set(CASES.flatMap(k => k.times))].sort((a, b) => a - b);
const esc = x => String(x).replace(/[&<>"]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));

// ======================= format & istilah =======================
const nf = (v, d = 1) => (v == null || !isFinite(v)) ? '–' : v.toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
const UNIT = { 'SM3/DAY': 'sm³/hari', 'SM3': 'sm³', 'BARSA': 'bar', 'DAYS': 'hari', 'STB/DAY': 'stb/hari', 'STB': 'stb', 'PSIA': 'psi' };
const unitOf = u => (UNIT[u] !== undefined ? UNIT[u] : (u || '').toLowerCase());
const NAMES = { FOPR: 'Laju minyak', FOPT: 'Minyak kumulatif', FWPR: 'Laju air', FWPT: 'Air kumulatif', FWCT: 'Water cut',
  FWIR: 'Laju injeksi air', FWIT: 'Injeksi kumulatif', FPR: 'Tekanan rata-rata', WBHP: 'BHP', WOPR: 'Laju minyak',
  WWCT: 'Water cut', WWIR: 'Laju injeksi', WWPR: 'Laju air' };
// glosarium: definisi umum saja (tanpa angka hasil), jadi aman ditampilkan saat mode tebak terkunci
const GLOSS = {
  'water cut': ['Water cut', 'Persentase air dalam cairan yang diproduksi sumur: Qw ÷ (Qo + Qw). Naik tajam setelah air tembus.'],
  'breakthrough': ['Breakthrough', 'Saat air injeksi pertama kali sampai di produser. Di viewer ini: saat water cut pertama kali melewati 1%.'],
  'VRR': ['VRR (voidage replacement ratio)', 'Volume yang diinjeksikan dibagi volume yang diproduksi, keduanya di kondisi reservoir. Sama dengan 1 berarti seimbang; di bawah 1 tekanan cenderung turun.'],
  'ΔSw': ['ΔSw', 'Kenaikan saturasi air sejak awal simulasi: Sw sekarang − Sw awal. Nol berarti sel itu belum dijangkau air.'],
  'RF': ['Faktor perolehan (RF)', 'Recovery factor: minyak yang sudah diproduksi dibagi minyak awal di tempat (OOIP), dalam persen.'],
  'sapuan': ['Efisiensi sapuan', 'Persentase volume pori yang sudah dijangkau air (ΔSw di atas ambang). Tersapu belum tentu berarti minyaknya sudah terdesak semua.'],
  'front air': ['Front air', 'Batas antara zona yang sudah dimasuki air injeksi dan zona yang masih berisi minyak.'],
  'Sw': ['Sw (saturasi air)', 'Bagian ruang pori yang terisi air, dari 0 sampai 1.'],
  'So': ['So (saturasi minyak)', 'Bagian ruang pori yang terisi minyak. Di model minyak-air, So = 1 − Sw.'],
  'OOIP': ['OOIP', 'Original oil in place: jumlah minyak awal di reservoir, diukur di kondisi permukaan.'],
  'BHP': ['BHP', 'Bottom-hole pressure, tekanan di dasar sumur. Produser dibatasi BHP minimum, injektor BHP maksimum.'],
  'kumulatif': ['Minyak kumulatif (FOPT)', 'Total minyak yang sudah diproduksi sejak awal simulasi.'],
  'kr': ['Permeabilitas relatif (kr)', 'Seberapa mudah satu fasa mengalir saat pori juga berisi fasa lain, 0 sampai 1. krw untuk air, kro untuk minyak; keduanya berubah dengan Sw.'],
  'fw': ['Aliran fraksional (fw)', 'Bagian air dari total aliran di satu titik: fw = 1 ÷ (1 + (kro/μo)·(μw/krw)). Di sumur produksi, fw sama dengan water cut di kondisi reservoir.'],
  'Buckley-Leverett': ['Buckley-Leverett', 'Teori 1D untuk front air: saturasi tinggi bergerak lebih lambat daripada saturasi rendah, sehingga terbentuk front tajam (shock). Tangen Welge menentukan Sw di front.'],
  'mobilitas': ['Rasio mobilitas (M)', '(krw/μw) di belakang front dibagi (kro/μo) di depan front. M > 1 berarti air lebih lincah daripada minyak, jadi front cenderung menjari dan breakthrough lebih cepat.'],
  'Bo': ['Bo (faktor volume formasi minyak)', 'Volume minyak di reservoir per volume di permukaan (rm³/sm³). Di atas tekanan gelembung, Bo turun sedikit kalau tekanan naik karena minyak tertekan.'],
  'skala vertikal': ['Skala vertikal', 'Reservoir jauh lebih tipis daripada lebarnya, jadi tampilan 3D diperbesar ke arah kedalaman supaya lapisannya terlihat.'],
};
const term = (key, text) => `<span class="term" tabindex="0" data-term="${esc(key)}">${esc(text ?? key)}</span>`;
const isFrac = key => /WCT$/.test(key.split(':')[0]);
const nice = key => { const [k, w] = key.split(':'); const n = NAMES[k] || k; return w ? `${n} · ${w}` : n; };
const unitFor = key => isFrac(key) ? '%' : unitOf((S && S.units[key]) || '');
const val = (key, i, sm = S) => sm.series[key][i] * (isFrac(key) ? 100 : 1);
const siAt = (k, t = TIMES[cur]) => idxAt(k.times, t);   // indeks langkah restart pada waktu t
const valsAt = (k, p = prop) => V(k, p, siAt(k));
function idxAt(arr, t) { // indeks terakhir dengan arr[i] <= t
  let lo = 0, hi = arr.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (arr[m] <= t) lo = m; else hi = m - 1; }
  return lo;
}
const fmtDate = days => {
  const [d, m, y] = S ? S.start : [1, 1, 2000];
  return new Date(Date.UTC(y, m - 1, d + Math.round(days))).toLocaleDateString('id-ID', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
};

// ======================= properti & warna =======================
const PROPS = {
  p:   { short: 'Tekanan', label: 'Tekanan (bar)',                         dec: 1 },
  sw:  { short: 'Sw',      label: 'Saturasi air (Sw)',                     dec: 3 },
  so:  { short: 'So',      label: 'Saturasi minyak (So)',                  dec: 3 },
  dsw: { short: 'ΔSw',     label: 'Kenaikan Sw dari awal (ΔSw)',           dec: 3, delta: true },
  dp:  { short: 'ΔP',      label: 'Perubahan tekanan dari awal (ΔP, bar)', dec: 1, delta: true, div: true },
};
// properti selisih (ΔSw, ΔP) = nilai sekarang dikurangi nilai di langkah restart pertama; rentang dihitung di Python
const avail = Object.keys(PROPS).filter(p => CASES.every(k => k.ranges[p]));
const ranges = {};
for (const k of avail) ranges[k] = [Math.min(...CASES.map(c => c.ranges[k][0])), Math.max(...CASES.map(c => c.ranges[k][1]))];
for (const k of avail) { // properti selisih: skala simetris (ΔP) atau mulai dari nol (ΔSw)
  if (PROPS[k].div) { const m = Math.max(Math.abs(ranges[k][0]), Math.abs(ranges[k][1])) || 1; ranges[k] = [-m, m]; }
  else if (PROPS[k].delta) ranges[k][0] = Math.min(0, ranges[k][0]);
}
let prop = avail[0], cur = 0, playing = false, last = 0, speed = 14, themePref = 'auto';
let locked = false, guess = null; // mode prediksi

const STOPS = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]]; // viridis kasar
function cmap(t) {
  t = Math.min(1, Math.max(0, t)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(t)), f = t - i;
  return [0, 1, 2].map(c => (STOPS[i][c] + (STOPS[i + 1][c] - STOPS[i][c]) * f) / 255);
}
const DIVS = [[49,54,149],[116,173,209],[245,245,245],[244,109,67],[165,0,38]]; // biru (turun), putih, merah (naik)
function cmapDiv(t) {
  t = Math.min(1, Math.max(0, t)) * (DIVS.length - 1);
  const i = Math.min(DIVS.length - 2, Math.floor(t)), f = t - i;
  return [0, 1, 2].map(c => (DIVS[i][c] + (DIVS[i + 1][c] - DIVS[i][c]) * f) / 255);
}
const gradCss = st => 'linear-gradient(to right,' + st.map((c, i) => `rgb(${c}) ${i * 100 / (st.length - 1)}%`).join(',') + ')';
$('grad').style.background = gradCss(STOPS);

// ======================= analisis reservoir =======================
// AN.sweep: ambang "tersapu" = kenaikan Sw minimal dari nilai awal. AN.bo dan AN.bw dipakai hanya untuk perkiraan VRR.
const AN = { sweep: 0.05, bo: null, bw: null };
const DEC = { RF: 1, SWEEP: 1, VRR: 2, VRRC: 2 };
const ANKEYS = new Set(['RF', 'SWEEP', 'VRR', 'VRRC']);
Object.assign(NAMES, { RF: 'Faktor perolehan', SWEEP: 'Efisiensi sapuan', VRR: 'VRR sesaat', VRRC: 'VRR kumulatif', FOIP: 'Minyak di tempat (FOIP)' });
const pvOf = (kase, c) => { const v = kase.pv[c]; return fin(v) ? v : 0; };
function oilOfStep(kase, si) { // jumlah PV x So: volume pori yang terisi minyak
  const so = V(kase, 'so', si);
  if (!so || !kase.ranges.so) return null;
  let a = 0;
  for (let c = 0; c < so.length; c++) if (fin(so[c])) a += pvOf(kase, c) * so[c];
  return a;
}
function sweepOfStep(kase, si) { // bagian reservoir (volume pori dan jumlah sel) dengan ΔSw >= ambang
  const d = kase.fields.sw ? V(kase, 'dsw', si) : null;
  if (!d) return null;
  let vol = 0, tot = 0, cnt = 0, n = 0;
  for (let c = 0; c < d.length; c++) {
    if (!fin(d[c])) continue;
    const w = pvOf(kase, c);
    tot += w; n++;
    if (d[c] >= AN.sweep - 1e-9) { vol += w; cnt++; }
  }
  return { vol: tot ? vol / tot : 0, cnt: n ? cnt / n : 0 };
}
function cumulate(T, q) { // integral laju terhadap waktu, aturan trapesium, mulai dari nol
  const out = [0];
  for (let i = 1; i < T.length; i++) out.push(out[i - 1] + 0.5 * (q[i] + q[i - 1]) * (T[i] - T[i - 1]));
  return out;
}
function buildDerived(kase) { // tambahkan deret RF, SWEEP, VRR, VRRC ke summary tiap skenario
  const sm = kase.smry;
  if (!sm) return;
  const T = sm.time, ser = sm.series, src = kase.src = {};
  const put = (key, arr, unit) => { ser[key] = arr; sm.units[key] = unit; };
  const si = T.map(t => idxAt(kase.times, t)); // langkah restart terakhir pada tiap waktu summary
  if (!kase.oilStep) kase.oilStep = kase.steps.map((_, i) => oilOfStep(kase, i)); // tidak bergantung pengaturan
  kase.so0 = kase.oilStep[0];
  kase.sweepStep = kase.steps.map((_, i) => sweepOfStep(kase, i));
  delete ser.SWEEP; delete ser.RF; delete ser.VRR; delete ser.VRRC;
  kase.ooip = null; kase.vrrFallback = false;
  if (kase.sweepStep[0]) { put('SWEEP', si.map(i => kase.sweepStep[i].vol * 100), '%'); src.SWEEP = 'ΔSw per sel dari restart, dibobot volume pori'; }
  const fopt = ser.FOPT, foip = ser.FOIP;
  if (fopt && foip && foip[0] > 0) { put('RF', fopt.map(v => v / foip[0] * 100), '%'); src.RF = 'FOPT ÷ FOIP awal'; kase.ooip = { v: foip[0], u: sm.units.FOIP || '' }; }
  else if (foip && foip[0] > 0) { put('RF', foip.map(v => (1 - v / foip[0]) * 100), '%'); src.RF = '1 − FOIP ÷ FOIP awal'; kase.ooip = { v: foip[0], u: sm.units.FOIP || '' }; }
  else if (kase.so0 > 0) { put('RF', si.map(i => (1 - kase.oilStep[i] / kase.so0) * 100), '%'); src.RF = 'PERKIRAAN dari So restart tanpa Bo (tambahkan FOIP dan FOPT ke SUMMARY untuk nilai pasti)'; }
  let inj = null, prod = null;
  if (ser.FVIR && ser.FVPR) { inj = ser.FVIR; prod = ser.FVPR; src.VRR = 'FVIR ÷ FVPR'; }
  else if (ser.FWIR && ser.FOPR && ser.FWPR) {
    const bo = AN.bo ?? (kase.pvt && kase.pvt.bo) ?? 1, bw = AN.bw ?? (kase.pvt && kase.pvt.bw) ?? 1;
    inj = ser.FWIR.map(v => v * bw); prod = T.map((_, i) => ser.FOPR[i] * bo + ser.FWPR[i] * bw);
    kase.vrrFallback = true; kase.bob = [bo, bw];
    src.VRR = `PERKIRAAN FWIR·Bw ÷ (FOPR·Bo + FWPR·Bw), Bo=${nf(bo, 2)}, Bw=${nf(bw, 2)} (konstan, gas diabaikan)`;
  }
  if (inj) {
    put('VRR', inj.map((q, i) => prod[i] > 1e-9 ? q / prod[i] : NaN), '');
    let ci, cp;
    if (!kase.vrrFallback && ser.FVIT && ser.FVPT) { ci = ser.FVIT; cp = ser.FVPT; src.VRRC = 'FVIT ÷ FVPT'; }
    else { ci = cumulate(T, inj); cp = cumulate(T, prod); src.VRRC = kase.vrrFallback ? src.VRR + '; kumulatif dari integrasi laju' : 'integrasi laju FVIR dan FVPR (aturan trapesium)'; }
    put('VRRC', ci.map((v, i) => cp[i] > 1e-9 ? v / cp[i] : NaN), '');
  }
}
for (const k of CASES) buildDerived(k);
function rebuildAnalysis() { for (const k of CASES) buildDerived(k); refresh(); }

// ======================= geometri =======================
// pojok sel dari COORD (pilar) dan ZCORN; urutan pojok ck*4 + cj*2 + ci, sama dengan Python
function cornerFn(kase) {
  const [gx, gy] = kase.dims, C = kase.coord, Z = kase.zcorn;
  return (c, m, out) => {
    const i = c % gx, j = Math.floor(c / gx) % gy, k = Math.floor(c / (gx * gy));
    const ci = m & 1, cj = (m >> 1) & 1, ck = m >> 2;
    const z = Z[((((k * 2 + ck) * gy + j) * 2 + cj) * gx + i) * 2 + ci];
    const b = ((j + cj) * (gx + 1) + (i + ci)) * 6, dz = C[b + 5] - C[b + 2], t = dz ? (z - C[b + 2]) / dz : 0;
    out[0] = C[b] + t * (C[b + 3] - C[b]); out[1] = C[b + 1] + t * (C[b + 4] - C[b + 1]); out[2] = z;
    return out;
  };
}
const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
for (const kase of CASES) {
  const corner = cornerFn(kase), q = [0, 0, 0];
  for (let c = 0; c < kase.ncell; c++) {
    if (!kase.act[c]) continue;
    for (let m = 0; m < 8; m++) { corner(c, m, q); for (let a = 0; a < 3; a++) { if (q[a] < mn[a]) mn[a] = q[a]; if (q[a] > mx[a]) mx[a] = q[a]; } }
  }
}
const ctr = mn.map((v, a) => (v + mx[a]) / 2);
const span = Math.max(mx[0] - mn[0], mx[1] - mn[1], 1e-6);
// koordinat viewer: x = X, y = -Z (kedalaman ke bawah), z = Y; dinormalkan dengan span
const toV = (X, Y, Z) => [(X - ctr[0]) / span, -(Z - ctr[2]) / span, (Y - ctr[1]) / span];

// muka sel (pojok, berurutan melingkar) dan tetangganya: atas (k-1), bawah (k+1), j-1, j+1, i-1, i+1
const FACES = [[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]];
const EDGES = [[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]];
const EPC = EDGES.length * 2, GREY = [0.4, 0.4, 0.4];
const hoverGeom = new THREE.BufferGeometry();
hoverGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(EPC * 3), 3));
const hoverLines = new THREE.LineSegments(hoverGeom, new THREE.LineBasicMaterial({ color: 0xffffff }));
hoverLines.visible = false;
const wellObjs = [], caseLabels = [], WELL_H = 0.12;
function addLabel(text, color, cls) {
  const el = document.createElement('div');
  el.className = 'wlabel ' + (cls || ''); el.style.setProperty('--c', color); el.textContent = text;
  $('labels').appendChild(el);
  return el;
}

const VIEWS = CASES.map((kase, n) => {
  const [vx, vy, vz] = kase.dims, count = kase.ncell, corner = cornerFn(kase), tmp = [0, 0, 0];
  const cv = (c, k) => { corner(c, k, tmp); return toV(tmp[0], tmp[1], tmp[2]); };
  const mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide }));
  const lines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.3 }));
  const group = new THREE.Group();
  group.add(mesh, lines);
  const width = (mx[0] - mn[0]) / span;
  group.position.x = CMP ? (n ? 1 : -1) * (width / 2 + 0.1) : 0;

  // ---- sumur ----
  for (const w of kase.wells) {
    if (w.i < 1 || w.i > vx || w.j < 1 || w.j > vy) continue;
    const c = (w.j - 1) * vx + (w.i - 1); // lapisan paling atas
    let cx = 0, cy = 0, cz = 0;
    for (let k = 0; k < 4; k++) { const p = cv(c, k); cx += p[0] / 4; cy += p[1] / 4; cz += p[2] / 4; }
    // tinggi batang tetap (WELL_H di layar dunia), tidak ikut skala vertikal; lihat setExag
    const inj = w.phase === 'WATER', hex = inj ? '#0a84ff' : '#ff453a';
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, WELL_H, 10), new THREE.MeshBasicMaterial({ color: inj ? 0x0a84ff : 0xff453a }));
    m.position.set(cx, cy + WELL_H / 2, cz);
    group.add(m);
    const el = addLabel(CMP ? w.name : `${w.name} · ${inj ? 'injektor' : 'produser'}`, hex);
    wellObjs.push({ el, group, m, cy, anchor: new THREE.Vector3(cx, cy + WELL_H, cz) });
  }
  if (CMP) {
    const el = addLabel(`${TAG[n]} · ${kase.label}`, n ? '#c96a00' : '#0060c9', 'clabel');
    caseLabels.push({ el, group, anchor: new THREE.Vector3(0, 0, (mx[1] - mn[1]) / span / 2 + 0.12) });
  }
  return { kase, n, cv, count, dims: kase.dims, mesh, lines, group, vis: new Uint8Array(count), faceCell: new Int32Array(0), col: null, geom: null };
});
// Hanya muka yang terlihat yang digambar: muka sel tampak yang tidak bersentuhan dengan sel tampak lain.
// Grid 100x100x50 penuh turun dari 3 juta muka menjadi sekitar 40 ribu.
function rebuildFaces(v) {
  const [vx, vy, vz] = v.dims, per = vx * vy, vis = v.vis;
  const open = (c, i, j, k, f) => {
    const m = f === 0 ? (k > 0 ? c - per : -1) : f === 1 ? (k < vz - 1 ? c + per : -1) : f === 2 ? (j > 0 ? c - vx : -1)
      : f === 3 ? (j < vy - 1 ? c + vx : -1) : f === 4 ? (i > 0 ? c - 1 : -1) : (i < vx - 1 ? c + 1 : -1);
    return m < 0 || !vis[m];
  };
  let total = 0;
  for (let c = 0; c < v.count; c++) if (vis[c]) {
    const i = c % vx, j = Math.floor(c / vx) % vy, k = Math.floor(c / per);
    for (let f = 0; f < 6; f++) if (open(c, i, j, k, f)) total++;
  }
  const fc = new Int32Array(total), pos = new Float32Array(total * 18), epos = new Float32Array(total * 24);
  let q = 0, o = 0, eo = 0;
  for (let c = 0; c < v.count; c++) if (vis[c]) {
    const i = c % vx, j = Math.floor(c / vx) % vy, k = Math.floor(c / per);
    for (let f = 0; f < 6; f++) {
      if (!open(c, i, j, k, f)) continue;
      const P = FACES[f].map(m => v.cv(c, m));
      fc[q++] = c;
      for (const t of [0, 1, 2, 0, 2, 3]) { pos[o++] = P[t][0]; pos[o++] = P[t][1]; pos[o++] = P[t][2]; }
      for (const t of [0, 1, 1, 2, 2, 3, 3, 0]) { epos[eo++] = P[t][0]; epos[eo++] = P[t][1]; epos[eo++] = P[t][2]; }
    }
  }
  const geom = new THREE.BufferGeometry(), eg = new THREE.BufferGeometry();
  v.col = new Float32Array(total * 18);
  geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geom.setAttribute('color', new THREE.BufferAttribute(v.col, 3));
  geom.computeVertexNormals();
  eg.setAttribute('position', new THREE.BufferAttribute(epos, 3));
  v.mesh.geometry.dispose(); v.lines.geometry.dispose();
  v.mesh.geometry = geom; v.lines.geometry = eg; v.geom = geom; v.faceCell = fc;
}

// ======================= scene =======================
const stage = $('stage');
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(0x000000, 0);
stage.appendChild(renderer.domElement);
const scene = new THREE.Scene();
for (const v of VIEWS) scene.add(v.group);
scene.add(new THREE.AmbientLight(0xffffff, 0.8));
const sun = new THREE.DirectionalLight(0xffffff, 0.85); sun.position.set(1, 2, 1.5); scene.add(sun);
const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
// layar sempit atau mode bandingkan butuh jarak kamera lebih jauh
const camScale = () => CMP ? 1.45 * Math.max(1, 1.5 / ((innerWidth / innerHeight) || 1.5)) : 1;
camera.position.set(0.9, 0.8, 1.3).multiplyScalar(camScale());
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.autoRotateSpeed = 1.2;

// ---- zoom: halus dan dibatasi, supaya model tidak terpental jauh ----
const MIN_DIST = 0.35, maxDist = () => 3.4 * camScale(), MAX_PAN = CMP ? 1.4 : 0.8;
controls.minDistance = MIN_DIST; // juga berlaku untuk cubit di layar sentuh
controls.maxDistance = maxDist();
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
let zoomTo = null;
// roda mouse/touchpad ditangani sendiri: ditangkap di #stage sebelum sampai ke OrbitControls
stage.addEventListener('wheel', e => {
  e.preventDefault(); e.stopPropagation();
  let d = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 100 : 1);
  if (e.ctrlKey) d *= 5; // cubit di touchpad mengirim delta kecil
  d = clamp(d, -60, 60);  // satu kejadian maksimal sekitar 9%
  tween = null;
  const dist = camera.position.distanceTo(controls.target);
  // target tidak boleh jauh mendahului kamera, jadi geseran beruntun tidak menumpuk
  zoomTo = clamp(clamp((zoomTo ?? dist) * Math.exp(d * 0.0015), dist / 1.35, dist * 1.35), MIN_DIST, maxDist());
}, { capture: true, passive: false });
function stepZoom() {
  if (zoomTo == null) return;
  const dist = camera.position.distanceTo(controls.target);
  const done = Math.abs(zoomTo - dist) < 0.002, next = done ? zoomTo : dist + (zoomTo - dist) * 0.22;
  camera.position.sub(controls.target).setLength(next).add(controls.target);
  if (done) zoomTo = null;
}
function limitPan() { // geser (klik kanan) juga dibatasi
  const len = controls.target.length();
  if (len <= MAX_PAN) return;
  const extra = controls.target.clone().setLength(len - MAX_PAN);
  controls.target.sub(extra); camera.position.sub(extra);
}
renderer.domElement.addEventListener('pointerdown', () => { zoomTo = null; });
renderer.domElement.addEventListener('dblclick', () => goCam('iso')); // klik ganda: kembalikan tampilan
function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  renderer.setSize(w, h); controls.maxDistance = maxDist(); camera.aspect = w / h; camera.updateProjectionMatrix(); drawChart(); drawMap();
}
addEventListener('resize', resize);

// ======================= pewarnaan & tampilan =======================
function paint() {
  const [lo, hi] = ranges[prop], rng = (hi - lo) || 1, cm = PROPS[prop].div ? cmapDiv : cmap;
  for (const view of VIEWS) {
    if (!view.col) continue;
    const vals = valsAt(view.kase), col = view.col, fc = view.faceCell;
    for (let q = 0; q < fc.length; q++) {
      const v = vals[fc[q]], rgb = fin(v) ? cm((v - lo) / rng) : GREY;
      for (let k = 0, b = q * 18; k < 6; k++, b += 3) { col[b] = rgb[0]; col[b + 1] = rgb[1]; col[b + 2] = rgb[2]; }
    }
    view.geom.attributes.color.needsUpdate = true;
  }
}
function setRange(el) { el.style.setProperty('--p', ((el.value - el.min) / ((el.max - el.min) || 1) * 100) + '%'); }

// ---- KPI ----
const KPI_KEYS = ['FOPR', 'FWCT', 'FPR', 'FOPT', 'RF', 'SWEEP', 'VRRC'].filter(k => CASES.every(c => c.smry && c.smry.series[k]));
const SIMPLE_KPI = ['RF', 'FWCT', 'FPR', 'FOPR', 'SWEEP', 'FOPT', 'VRRC'].filter(k => KPI_KEYS.includes(k)).slice(0, 3);
const KPI_TERM = { RF: 'RF', FWCT: 'water cut', SWEEP: 'sapuan', VRRC: 'VRR', FOPT: 'kumulatif' };
$('kpis').innerHTML = KPI_KEYS.map(k => `<div class="kpi${SIMPLE_KPI.includes(k) ? '' : ' full-only'}"><div class="l">${KPI_TERM[k] ? term(KPI_TERM[k], NAMES[k]) : NAMES[k]}${CMP ? ' (B)' : ''}</div><div class="v" id="kv-${k}">–</div><div class="b" id="kb-${k}"></div></div>`).join('');
if (!KPI_KEYS.length) $('kpis').style.display = 'none';
const fmtV = (k, v) => Math.abs(v) >= 1e6 && DEC[k] == null ? nf(v / 1e6, 2) + ' jt' // juta: supaya angka besar muat di kartu
  : nf(v, DEC[k] ?? (isFrac(k) ? 1 : (Math.abs(v) >= 1000 ? 0 : 1)));
function updateKpis() {
  for (const k of KPI_KEYS) {
    const vs = CASES.map(c => val(k, idxAt(c.smry.time, TIMES[cur]), c.smry));
    $('kv-' + k).innerHTML = `${fmtV(k, vs[vs.length - 1])}<span class="u">${unitFor(k)}</span>`;
    if (CMP) { const d = vs[1] - vs[0]; $('kb-' + k).textContent = `A ${fmtV(k, vs[0])} · selisih ${d > 0 ? '+' : ''}${fmtV(k, d)}`; }
  }
}

// ---- refresh utama ----
function refresh() {
  if (F.thr) applyVisibility(); else paint();
  const t = TIMES[cur];
  $('tmain').textContent = `${nf(t, 0)} hari`;
  $('tsub').textContent = `${fmtDate(t)} · ${nf(t / 365.25, 2)} tahun`;
  $('slider').value = cur; setRange($('slider'));
  const [lo, hi] = ranges[prop], d = PROPS[prop].dec, hideRange = locked && PROPS[prop].delta; // skala selisih menyingkap hasil
  $('ltitle').textContent = PROPS[prop].label;
  $('lmin').textContent = hideRange ? '–' : nf(lo, d); $('lmax').textContent = hideRange ? '–' : nf(hi, d);
  $('grad').style.background = gradCss(PROPS[prop].div ? DIVS : STOPS);
  updateThr(); updateKpis(); drawChart(); drawMap();
  if (!$('info').classList.contains('hidden')) renderInfo();
}
function setPlaying(p) {
  playing = p;
  $('play').innerHTML = p
    ? '<svg viewBox="0 0 24 24"><rect x="5.5" y="4.5" width="4.5" height="15" rx="1.4"/><rect x="14" y="4.5" width="4.5" height="15" rx="1.4"/></svg>'
    : '<svg viewBox="0 0 24 24"><path d="M7.5 4.8v14.4a1 1 0 0 0 1.5.86l11.6-7.2a1 1 0 0 0 0-1.72L9 3.94a1 1 0 0 0-1.5.86z"/></svg>';
  $('play').setAttribute('aria-label', p ? 'Pause' : 'Play');
}

// ======================= kontrol UI =======================
function seg(host, items, active, onPick, cls) {
  host.innerHTML = '';
  for (const [label, v] of items) {
    const b = document.createElement('button');
    b.textContent = label; if (cls) b.className = cls; if (v === active) b.classList.add('on');
    b.onclick = () => { for (const x of host.children) x.classList.remove('on'); b.classList.add('on'); onPick(v); };
    host.appendChild(b);
  }
}
seg($('propseg'), avail.map(k => [PROPS[k].short, k]), prop, v => { prop = v; refresh(); });
const SIMPLE_PROPS = ['p', 'sw'].filter(k => avail.includes(k));
[...$('propseg').children].forEach((b, n) => { if (!SIMPLE_PROPS.includes(avail[n])) b.classList.add('full-only'); });
const syncProp = () => [...$('propseg').children].forEach((b, n) => b.classList.toggle('on', avail[n] === prop));
seg($('speedseg'), [['Pelan', 6], ['Sedang', 14], ['Cepat', 30]], speed, v => { speed = v; });
seg($('themeseg'), [['Otomatis', 'auto'], ['Terang', 'light'], ['Gelap', 'dark']], themePref, v => { themePref = v; applyTheme(); });

$('slider').max = TIMES.length - 1;
$('slider').oninput = e => { cur = +e.target.value; refresh(); };
$('play').onclick = () => { if (locked) return; if (!playing && cur >= TIMES.length - 1) cur = 0; setPlaying(!playing); };
$('grab').onclick = () => { $('sheet').classList.toggle('collapsed'); setTimeout(() => { drawChart(); drawMap(); }, 0); };

const setExag = y => {
  for (const v of VIEWS) v.group.scale.y = y;
  // batang sumur dikompensasi 1/y supaya tingginya di layar tetap, label tidak terlempar keluar layar
  for (const wl of wellObjs) { wl.m.scale.y = 1 / y; wl.m.position.y = wl.cy + WELL_H / 2 / y; wl.anchor.y = wl.cy + WELL_H / y; }
};
$('exag').oninput = e => { setExag(+e.target.value); $('exagv').textContent = `${e.target.value}×`; setRange(e.target); };
setExag(+$('exag').value); $('exagv').textContent = `${$('exag').value}×`; setRange($('exag'));
$('swEdges').onchange = e => { for (const v of VIEWS) v.lines.visible = e.target.checked; };
$('swLabels').onchange = e => { $('labels').style.display = e.target.checked ? '' : 'none'; };
$('swRotate').onchange = e => { controls.autoRotate = e.target.checked; };

// ---- lapisan ----
function setLayer(k) { // 0 = semua
  F.k = k; if (hlAxis === 'k') hlAxis = null;
  applyVisibility();
}
const minNz = Math.min(...CASES.map(c => c.dims[2]));
if (minNz <= 8 && minNz > 1) {
  seg($('layers'), [['Semua', 0], ...Array.from({ length: minNz }, (_, i) => [`${i + 1}`, i + 1])], 0, setLayer, 'chip');
} else {
  $('layerrow').parentElement.previousElementSibling.style.display = 'none';
  $('layerrow').parentElement.style.display = 'none';
}

// ======================= filter, irisan, dan peta 2D =======================
const F = { k: 0, i: 0, j: 0, thr: false, f: 0.5 }; // lapisan, kolom, baris yang tampil (0 = semua) dan filter ambang
let hlAxis = null; // sumbu irisan yang sedang disorot dari panel peta 2D
const thrCut = () => { const [lo, hi] = ranges[prop]; return lo + F.f * (hi - lo); };
function updateThr() {
  const hide = locked && PROPS[prop].delta; // skala selisih menyingkap hasil, jadi disembunyikan saat tebakan terkunci
  $('thrname').textContent = `Tampilkan sel dengan ${PROPS[prop].short} ≥`;
  $('thrv').textContent = hide ? '–' : nf(thrCut(), PROPS[prop].dec);
}
function applyVisibility() { // sel tampak = aktif, lolos pilihan lapisan/kolom/baris, dan lolos filter ambang
  const cut = thrCut();
  for (const v of VIEWS) {
    const [vx, vy] = v.dims, per = vx * vy, vals = F.thr ? valsAt(v.kase) : null, act = v.kase.act, vis = v.vis;
    for (let c = 0; c < v.count; c++) {
      let ok = act[c] !== 0;
      if (ok && (F.k || F.i || F.j)) {
        const k = Math.floor(c / per) + 1, j = Math.floor((c % per) / vx) + 1, i = (c % vx) + 1;
        ok = !((F.k && k !== F.k) || (F.i && i !== F.i) || (F.j && j !== F.j));
      }
      if (ok && F.thr) ok = fin(vals[c]) && vals[c] >= cut;
      vis[c] = ok ? 1 : 0;
    }
    rebuildFaces(v); // faceCell memetakan hasil raycast ke sel
  }
  paint();
}
$('swThr').onchange = e => { F.thr = e.target.checked; applyVisibility(); updateThr(); };
$('thr').oninput = e => { F.f = e.target.value / 100; setRange(e.target); updateThr(); if (F.thr) applyVisibility(); };
setRange($('thr'));
$('sweepthr').oninput = e => { AN.sweep = e.target.value / 100; setRange(e.target); $('sweepv').textContent = nf(AN.sweep, 2); rebuildAnalysis(); };
$('sweepv').textContent = nf(AN.sweep, 2); setRange($('sweepthr'));
if (CASES.some(k => k.vrrFallback)) {
  $('vrrfb').classList.remove('hidden');
  const k0 = CASES.find(k => k.vrrFallback);
  $('bo').value = k0.bob[0]; $('bw').value = k0.bob[1];
  for (const id of ['bo', 'bw']) $(id).onchange = () => {
    const v = parseFloat($(id).value);
    AN[id] = v >= 0.5 && v <= 3 ? v : null;
    rebuildAnalysis();
  };
}

// ---- peta 2D dan irisan (di panel bawah, ikut slider waktu) ----
const MAP = { mode: 'k', idx: 1, contour: true, hl: false, view: 'chart' };
const MAPS = [];
const AXN = { k: 'lapisan k', i: 'kolom i', j: 'baris j' };
const mapMax = () => Math.min(...CASES.map(c => c.dims[MAP.mode === 'k' ? 2 : MAP.mode === 'i' ? 0 : 1]));
// k: peta atas (a = i, b = j); i: irisan kolom (a = j, b = k); j: irisan baris (a = i, b = k)
function mapGrid(kase, vals, mode, idx) {
  const [vx, vy, vz] = kase.dims, per = vx * vy;
  if (mode === 'k') return { w: vx, h: vy, at: (a, b) => vals[(idx - 1) * per + b * vx + a] };
  if (mode === 'i') return { w: vy, h: vz, at: (a, b) => vals[b * per + a * vx + (idx - 1)] };
  return { w: vx, h: vz, at: (a, b) => vals[b * per + (idx - 1) * vx + a] };
}
const mapCell = (mode, idx, a, b) => mode === 'k' ? [a + 1, b + 1, idx] : mode === 'i' ? [idx, a + 1, b + 1] : [a + 1, idx, b + 1];
const niceStep = raw => { const e = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / e; return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * e; };
function contourSegs(grid, L) { // marching squares pada nilai di pusat sel; hasil: ruas [x1, y1, x2, y2] dalam indeks sel
  const out = [], { w, h, at } = grid;
  for (let b = 0; b < h - 1; b++) for (let a = 0; a < w - 1; a++) {
    const v = [at(a, b), at(a + 1, b), at(a + 1, b + 1), at(a, b + 1)];
    if (v.some(x => !fin(x))) continue;
    const P = [[a, b], [a + 1, b], [a + 1, b + 1], [a, b + 1]], pts = [];
    for (let e = 0; e < 4; e++) {
      const p = v[e], q = v[(e + 1) % 4], Q = P[(e + 1) % 4];
      if ((p < L) !== (q < L)) { const t = (L - p) / (q - p); pts[e] = [P[e][0] + t * (Q[0] - P[e][0]), P[e][1] + t * (Q[1] - P[e][1])]; }
    }
    const ce = [0, 1, 2, 3].filter(e => pts[e]);
    if (ce.length === 2) out.push([...pts[ce[0]], ...pts[ce[1]]]);
    else if (ce.length === 4) { // titik pelana: tentukan sambungan dari nilai tengah
      const hiC = (v[0] + v[1] + v[2] + v[3]) / 4 >= L;
      for (const [s, t] of (hiC === (v[0] >= L) ? [[0, 1], [2, 3]] : [[3, 0], [1, 2]])) out.push([...pts[s], ...pts[t]]);
    }
  }
  return out;
}
CASES.forEach((kase, n) => {
  const box = document.createElement('div');
  box.className = 'mapcell';
  box.innerHTML = `${CMP ? `<div class="mt">${TAG[n]} · ${esc(kase.label)}</div>` : ''}<canvas aria-label="Peta 2D"></canvas>`;
  $('maps').appendChild(box);
  MAPS.push({ kase, n, cv: box.querySelector('canvas'), geo: null });
});
function drawMap() {
  if (MAP.view !== 'map' || locked || $('sheet').classList.contains('collapsed')) return;
  const [lo, hi] = ranges[prop], rng = (hi - lo) || 1, cm = PROPS[prop].div ? cmapDiv : cmap, dec = PROPS[prop].dec;
  const fg = css('--fg'), bg1 = css('--bg1'), dpr = devicePixelRatio || 1;
  const step = niceStep(rng / 6), levels = [];
  for (let q = Math.ceil(lo / step - 1e-9); q * step <= hi + 1e-9; q++) levels.push(+(q * step).toPrecision(10));
  for (const m of MAPS) {
    const cv = m.cv, W = cv.clientWidth, H = cv.clientHeight;
    if (!W || !H) continue;
    cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const grid = mapGrid(m.kase, valsAt(m.kase), MAP.mode, MAP.idx), pad = 6;
    const cw0 = (W - 2 * pad) / grid.w, ch0 = (H - 2 * pad) / grid.h;
    let cw = cw0, ch = ch0;
    if (MAP.mode === 'k') cw = ch = Math.min(cw0, ch0); else ch = Math.min(ch0, cw0 * 2.2);
    const x0 = (W - cw * grid.w) / 2, y0 = (H - ch * grid.h) / 2;
    m.geo = { x0, y0, cw, ch, w: grid.w, h: grid.h };
    for (let b = 0; b < grid.h; b++) for (let a = 0; a < grid.w; a++) {
      const v = grid.at(a, b), rgb = fin(v) ? cm((v - lo) / rng) : GREY;
      g.fillStyle = `rgb(${rgb.map(x => Math.round(x * 255)).join(',')})`;
      g.fillRect(x0 + a * cw, y0 + b * ch, cw + 0.5, ch + 0.5);
    }
    g.strokeStyle = 'rgba(128,128,128,.28)'; g.lineWidth = 1; g.beginPath();
    for (let a = 0; a <= grid.w; a++) { g.moveTo(x0 + a * cw, y0); g.lineTo(x0 + a * cw, y0 + grid.h * ch); }
    for (let b = 0; b <= grid.h; b++) { g.moveTo(x0, y0 + b * ch); g.lineTo(x0 + grid.w * cw, y0 + b * ch); }
    g.stroke();
    if (MAP.contour) {
      const X = a => x0 + (a + 0.5) * cw, Y = b => y0 + (b + 0.5) * ch;
      g.font = '10px ' + css('--font'); g.textAlign = 'center'; g.textBaseline = 'middle'; g.lineJoin = 'round';
      for (const L of levels) {
        const segs = contourSegs(grid, L);
        if (!segs.length) continue;
        g.strokeStyle = fg; g.globalAlpha = 0.6; g.lineWidth = 1.3; g.beginPath();
        for (const s of segs) { g.moveTo(X(s[0]), Y(s[1])); g.lineTo(X(s[2]), Y(s[3])); }
        g.stroke();
        const cx = grid.w / 2 - 0.5, cy = grid.h / 2 - 0.5;
        let best = null, bd = Infinity; // satu label per level, di ruas terdekat ke pusat peta
        for (const s of segs) { const mx = (s[0] + s[2]) / 2, my = (s[1] + s[3]) / 2, d = (mx - cx) ** 2 + (my - cy) ** 2; if (d < bd) { bd = d; best = [mx, my]; } }
        const t = nf(L, dec);
        g.globalAlpha = 1; g.lineWidth = 3; g.strokeStyle = bg1; g.strokeText(t, X(best[0]), Y(best[1]));
        g.fillStyle = fg; g.fillText(t, X(best[0]), Y(best[1]));
      }
      g.globalAlpha = 1;
    }
    g.textBaseline = 'alphabetic';
    for (const w of m.kase.wells) { // posisi sumur (i, j); pada irisan, garis vertikal di kolom/baris sumur
      let a = null;
      if (MAP.mode === 'k') { if (w.i <= grid.w && w.j <= grid.h) a = [w.i - 1, w.j - 1]; }
      else if (MAP.mode === 'i') { if (w.i === MAP.idx) a = [w.j - 1, 0]; }
      else if (w.j === MAP.idx) a = [w.i - 1, 0];
      if (!a) continue;
      const px = x0 + (a[0] + 0.5) * cw, py = y0 + (a[1] + 0.5) * ch, col = w.phase === 'WATER' ? '#0a84ff' : '#ff453a';
      if (MAP.mode !== 'k') { g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); g.moveTo(px, y0); g.lineTo(px, y0 + grid.h * ch); g.stroke(); }
      g.fillStyle = col; g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.beginPath(); g.arc(px, py, 5, 0, 7); g.fill(); g.stroke();
      g.font = '600 10px ' + css('--font'); g.textAlign = 'left'; g.lineWidth = 3; g.strokeStyle = bg1; g.strokeText(w.name, px + 7, py - 6);
      g.fillStyle = fg; g.fillText(w.name, px + 7, py - 6);
    }
  }
}
for (const m of MAPS) {
  m.cv.addEventListener('pointermove', ev => {
    if (!m.geo) return;
    const r = m.cv.getBoundingClientRect(), { x0, y0, cw, ch, w, h } = m.geo;
    const a = Math.floor((ev.clientX - r.left - x0) / cw), b = Math.floor((ev.clientY - r.top - y0) / ch);
    if (a < 0 || b < 0 || a >= w || b >= h) { $('mapinfo').textContent = ''; return; }
    const [i, j, k] = mapCell(MAP.mode, MAP.idx, a, b), vals = MAPS.map(x => {
      const gr = mapGrid(x.kase, valsAt(x.kase), MAP.mode, MAP.idx);
      return a < gr.w && b < gr.h ? `${CMP ? TAG[x.n] + ' ' : ''}${nf(gr.at(a, b), PROPS[prop].dec)}` : null;
    }).filter(Boolean);
    $('mapinfo').textContent = `Sel [${i}, ${j}, ${k}] · ${PROPS[prop].short}: ${vals.join(' · ')}`;
  });
  m.cv.addEventListener('pointerleave', () => { $('mapinfo').textContent = ''; });
}
function applyHighlight() { // "Sorot di 3D": tampilkan hanya irisan yang sedang dilihat di peta 2D
  if (hlAxis) { F[hlAxis] = 0; if (hlAxis === 'k') syncChips(0); }
  hlAxis = null;
  if (MAP.hl && MAP.view === 'map') { hlAxis = MAP.mode; F[hlAxis] = MAP.idx; if (hlAxis === 'k') syncChips(MAP.idx); }
  applyVisibility();
}
function syncChips(k) { [...$('layers').children].forEach((b, n) => b.classList.toggle('on', n === k)); }
function syncMapIdx() {
  const max = mapMax(), el = $('mapidx');
  MAP.idx = clamp(MAP.idx, 1, max);
  el.max = max; el.value = MAP.idx; setRange(el);
  $('mapidxv').textContent = `${AXN[MAP.mode]} = ${MAP.idx} / ${max}`;
}
seg($('mapmode'), [['Peta (lapisan)', 'k'], ['Irisan i', 'i'], ['Irisan j', 'j']], 'k', v => { MAP.mode = v; syncMapIdx(); applyHighlight(); drawMap(); });
$('mapidx').oninput = e => { MAP.idx = +e.target.value; syncMapIdx(); if (MAP.hl) applyHighlight(); drawMap(); };
$('mapcontour').onchange = e => { MAP.contour = e.target.checked; drawMap(); };
$('maphl').onchange = e => { MAP.hl = e.target.checked; applyHighlight(); };
function setView(v) {
  MAP.view = v;
  const isMap = v === 'map';
  $('chartwrap').classList.toggle('hidden', isMap); $('chips').classList.toggle('hidden', isMap);
  $('key').style.display = isMap ? 'none' : '';
  $('mapbox').classList.toggle('hidden', !isMap);
  applyHighlight(); drawChart(); drawMap();
}
seg($('viewseg'), [['Grafik', 'chart'], ['Peta 2D', 'map']], 'chart', setView);
syncMapIdx();

// ---- panel belajar: analisis reservoir ----
function analysisInfo() {
  const lab = n => CMP ? `<b>${TAG[n]} · ${esc(CASES[n].label)}</b>: ` : '';
  const srcs = CASES.map((k, n) => {
    const s = k.src || {};
    return `<li>${lab(n)}faktor perolehan: ${esc(s.RF || 'tidak tersedia')}; VRR: ${esc(s.VRRC || 'tidak tersedia')}; bobot pori: ${k.pvSrc === 'INIT' ? 'PORV dari file .INIT' : 'volume geometri sel (porositas dianggap seragam)'}.</li>`;
  }).join('');
  const ooip = CASES.map((k, n) => k.ooip ? `${lab(n)}${nf(k.ooip.v, 0)} ${esc(unitOf(k.ooip.u))}` : null).filter(Boolean);
  let now = '';
  if (!locked && S) { // angka hasil hanya ditampilkan setelah tebakan dibuka
    now = CASES.map((k, n) => {
      const sm = k.smry, i = idxAt(sm.time, TIMES[cur]), g = key => sm.series[key] ? val(key, i, sm) : null;
      const st = k.sweepStep && k.sweepStep[idxAt(k.times, TIMES[cur])], bits = [];
      if (g('RF') != null) bits.push(`faktor perolehan <b>${nf(g('RF'), 1)}%</b>`);
      if (st) bits.push(`sapuan <b>${nf(st.vol * 100, 1)}%</b> volume pori (${nf(st.cnt * 100, 1)}% jumlah sel)`);
      if (g('VRR') != null) bits.push(`VRR sesaat <b>${nf(g('VRR'), 2)}</b>, kumulatif <b>${nf(g('VRRC'), 2)}</b>`);
      return `<div class="stat" style="margin-bottom:6px">${CMP ? `<b>${TAG[n]} · ${esc(k.label)}</b><br>` : ''}Hari ${nf(TIMES[cur], 0)}: ${bits.join(' · ') || 'tidak ada data analisis'}</div>`;
    }).join('');
  }
  return `<dl>
      <dt>Faktor perolehan (RF)</dt><dd>Minyak yang sudah diproduksi dibagi minyak awal di tempat (OOIP), dalam persen. Keduanya di kondisi standar (sm³): RF = FOPT ÷ FOIP awal × 100. Tanpa FOIP, RF diperkirakan dari saturasi: 1 − ΣPV·So ÷ ΣPV·So awal, yang mengabaikan perubahan Bo.</dd>
      <dt>Efisiensi sapuan</dt><dd>Persentase volume pori yang sudah tersapu air. Sel dianggap tersapu bila ΔSw = Sw − Sw awal ≥ <b>${nf(AN.sweep, 2)}</b> (ubah di Pengaturan › Analisis). Tiap sel dibobot volume porinya. Sw awal diambil dari langkah restart pertama (hari ${nf(CASES[0].times[0], 0)}). Sapuan hanya mengukur seberapa luas air menjangkau reservoir; minyak yang terdesak juga bergantung pada efisiensi pendesakan, sehingga RF ≈ efisiensi sapuan × efisiensi pendesakan.</dd>
      <dt>VRR (voidage replacement ratio)</dt><dd>Volume reservoir yang diinjeksikan dibagi volume reservoir yang diproduksi, tanpa satuan. Sesaat: FVIR ÷ FVPR. Kumulatif: FVIT ÷ FVPT. VRR = 1 berarti pengisian seimbang dan tekanan cenderung bertahan; kurang dari 1 tekanan turun; lebih dari 1 tekanan naik. Tanpa FVIR dan FVPR, viewer memperkirakan FWIR·Bw ÷ (FOPR·Bo + FWPR·Bw) dengan Bo dan Bw tetap, dan mengabaikan gas.</dd>
    </dl>
    <p style="color:var(--sec);font-size:13px">Satuan: RF dan sapuan dalam %, VRR tanpa satuan. Volume dan laju mengikuti satuan file .DATA.</p>
    <p style="margin-bottom:4px">Data yang dipakai:</p><ul>${srcs}</ul>
    ${ooip.length ? `<p style="margin-top:8px">OOIP (FOIP awal): ${ooip.join('; ')}</p>` : ''}
    ${now}`;
}

// ---- mode sederhana / lengkap ----
const LS = { get: k => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch {} } };
let mode = LS.get('rv:mode') === 'full' ? 'full' : 'simple'; // pertama kali dibuka: sederhana
function applyMode(m) {
  mode = m; LS.set('rv:mode', m);
  document.body.classList.toggle('simple', m === 'simple');
  [...$('modeseg').children].forEach((b, n) => b.classList.toggle('on', (n ? 'full' : 'simple') === m));
  if (m === 'simple') { // matikan fitur lanjutan yang sedang aktif, supaya tidak ada yang tersembunyi tapi tetap berlaku
    F.thr = false; $('swThr').checked = false;
    if (S && MAP.view !== 'chart') setView('chart');
    if (F.k) { F.k = 0; syncChips(0); }
    if (!SIMPLE_PROPS.includes(prop)) { prop = SIMPLE_PROPS.includes('sw') ? 'sw' : SIMPLE_PROPS[0]; syncProp(); }
    applyVisibility();
  }
  refresh();
}
seg($('modeseg'), [['Sederhana', 'simple'], ['Lengkap', 'full']], mode, applyMode);

// ---- popover glosarium ----
const gl = $('gloss');
function showGloss(el) {
  const g = GLOSS[el.dataset.term];
  if (!g) return;
  gl.innerHTML = `<b>${esc(g[0])}</b>${esc(g[1])}`; gl.style.display = 'block';
  const r = el.getBoundingClientRect(), w = gl.offsetWidth, h = gl.offsetHeight;
  gl.style.left = clamp(r.left + r.width / 2 - w / 2, 8, innerWidth - w - 8) + 'px';
  gl.style.top = (r.bottom + 8 + h > innerHeight ? r.top - h - 8 : r.bottom + 8) + 'px';
}
const hideGloss = () => { gl.style.display = 'none'; };
const termOf = e => e.target.closest ? e.target.closest('.term') : null;
document.addEventListener('pointerover', e => { const t = termOf(e); if (t) showGloss(t); });
document.addEventListener('pointerout', e => { if (termOf(e)) hideGloss(); });
document.addEventListener('focusin', e => { const t = termOf(e); if (t) showGloss(t); });
document.addEventListener('focusout', e => { if (termOf(e)) hideGloss(); });
document.addEventListener('click', e => { const t = termOf(e); t ? showGloss(t) : hideGloss(); });

// ---- tur singkat (tidak pernah memuat angka hasil, jadi aman saat mode tebak terkunci) ----
const TOUR = [
  { t: 'Selamat datang', x: 'Ini reservoir hasil simulasi waterflood: air disuntik lewat injektor (biru) untuk mendorong minyak ke produser (merah). Seret untuk memutar, roda mouse atau cubit untuk zoom, klik ganda untuk kembali.' },
  { el: 'propwrap', t: 'Pilih yang diwarnai', x: 'Sw adalah bagian pori yang terisi air; Tekanan adalah dorongan yang membuat fluida mengalir. Skala warnanya ada di kartu judul.' },
  { el: 'transport', t: 'Putar waktu', x: 'Geser slider atau tekan Play untuk melihat front air bergerak dari injektor ke produser.' },
  { el: 'predict', t: 'Tebak dulu', x: 'Sebelum hasil dibuka, tebak kapan air mulai tembus ke produser. Waktu, grafik, dan angka dibuka setelah kamu mengunci tebakan.' },
  { el: 'kpis', t: 'Angka utama', x: 'Angka-angka ini mengikuti waktu yang dipilih. Arahkan kursor (atau ketuk) istilah bergaris titik untuk melihat definisinya.' },
  { el: 'btnLab', t: 'Lab konsep', x: 'Coba teorinya langsung dari deck-mu: kurva kr, aliran fraksional + Buckley-Leverett (perkiraan breakthrough 1D), dan PVT. Boleh dipakai sebagai bekal sebelum menebak.' },
  { el: 'btnInfo', t: 'Belajar konsepnya', x: 'Tombol ini menjelaskan apa yang sedang kamu lihat. Ikon di sebelahnya membuka Pengaturan, tempat mode Lengkap (grafik, peta 2D, ΔSw, analisis, filter) dan tombol untuk mengulang tur ini.' },
];
const shown = el => { if (!el) return false; const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
let tourSteps = null, tourI = 0;
function startTour() {
  settings.classList.add('hidden'); $('info').classList.add('hidden'); $('lk').classList.add('hidden');
  tourSteps = TOUR.filter(st => !st.el || shown($(st.el))).slice(0, 6); tourI = 0; showTour();
}
function showTour() {
  const st = tourSteps[tourI], ring = $('tourring'), card = $('tourcard');
  ring.classList.remove('hidden'); card.classList.remove('hidden');
  $('tourn').textContent = `Langkah ${tourI + 1} dari ${tourSteps.length}`;
  $('tourtitle').textContent = st.t; $('tourtext').textContent = st.x;
  $('tourprev').disabled = tourI === 0;
  $('tournext').textContent = tourI === tourSteps.length - 1 ? 'Selesai' : 'Lanjut';
  const el = st.el && $(st.el), cw = card.offsetWidth, ch = card.offsetHeight;
  if (shown(el)) {
    const r = el.getBoundingClientRect(), m = 6;
    ring.classList.remove('center');
    Object.assign(ring.style, { left: r.left - m + 'px', top: r.top - m + 'px', width: r.width + 2 * m + 'px', height: r.height + 2 * m + 'px' });
    let top = r.bottom + 14;
    if (top + ch > innerHeight - 8) top = r.top - ch - 14;
    card.style.top = clamp(top, 8, innerHeight - ch - 8) + 'px';
    card.style.left = clamp(r.left + r.width / 2 - cw / 2, 8, innerWidth - cw - 8) + 'px';
  } else {
    ring.classList.add('center');
    card.style.left = (innerWidth - cw) / 2 + 'px'; card.style.top = (innerHeight - ch) / 2 + 'px';
  }
  $('tournext').focus();
}
function endTour() { tourSteps = null; $('tourring').classList.add('hidden'); $('tourcard').classList.add('hidden'); LS.set('rv:tour', '1'); }
$('tournext').onclick = () => { if (++tourI >= tourSteps.length) endTour(); else showTour(); };
$('tourprev').onclick = () => { if (tourI > 0) { tourI--; showTour(); } };
$('tourskip').onclick = endTour;
$('tourbtn').onclick = startTour;
addEventListener('resize', () => { if (tourSteps) showTour(); });

// ---- kamera ----
const PRESETS = { iso: [0.9, 0.8, 1.3], top: [0, 1.9, 0.001], side: [0, 0.12, 1.9] };
let tween = null;
function goCam(name) {
  zoomTo = null;
  tween = { t0: performance.now(), from: camera.position.clone(), to: new THREE.Vector3(...PRESETS[name]).multiplyScalar(camScale()) };
}
seg($('camseg'), [['Isometrik', 'iso'], ['Atas', 'top'], ['Samping', 'side']], null, goCam);
function stepTween(now) {
  if (!tween) return;
  const k = Math.min(1, (now - tween.t0) / 450), e = 1 - Math.pow(1 - k, 3);
  camera.position.lerpVectors(tween.from, tween.to, e);
  controls.target.set(0, 0, 0);
  if (k >= 1) tween = null;
}

// ---- panel pengaturan & info ----
const settings = $('settings');
$('btnSet').onclick = e => { e.stopPropagation(); settings.classList.toggle('hidden'); $('btnSet').setAttribute('aria-expanded', !settings.classList.contains('hidden')); };
addEventListener('pointerdown', e => {
  if (!settings.classList.contains('hidden') && !settings.contains(e.target) && !$('btnSet').contains(e.target)) settings.classList.add('hidden');
});
$('btnInfo').onclick = () => { renderInfo(); $('info').classList.remove('hidden'); };
$('infoclose').onclick = () => $('info').classList.add('hidden');
$('info').onclick = e => { if (e.target === $('info')) $('info').classList.add('hidden'); };
addEventListener('keydown', e => {
  if (e.key === 'Escape') { $('info').classList.add('hidden'); $('lk').classList.add('hidden'); settings.classList.add('hidden'); hideGloss(); if (tourSteps) endTour(); return; }
  if (tourSteps) return;
  if (locked || ['INPUT', 'BUTTON', 'TEXTAREA'].includes(e.target.tagName)) return;
  if (e.code === 'Space') { e.preventDefault(); $('play').click(); }
  else if (e.key === 'ArrowRight') { cur = Math.min(TIMES.length - 1, cur + 1); refresh(); }
  else if (e.key === 'ArrowLeft') { cur = Math.max(0, cur - 1); refresh(); }
});

// ---- tema ----
const mq = matchMedia('(prefers-color-scheme: dark)');
function applyTheme() {
  const dark = themePref === 'dark' || (themePref === 'auto' && mq.matches);
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  for (const { lines } of VIEWS) {
    lines.material.color.set(dark ? 0xffffff : 0x000000);
    lines.material.opacity = dark ? 0.2 : 0.3;
  }
  drawChart(); drawMap();
}
mq.addEventListener('change', applyTheme);

// ---- simpan gambar ----
$('btnShot').onclick = () => {
  renderer.render(scene, camera);
  const src = renderer.domElement, c = document.createElement('canvas');
  c.width = src.width; c.height = src.height;
  const g = c.getContext('2d'), bg = g.createLinearGradient(0, 0, 0, c.height);
  bg.addColorStop(0, css('--bg1')); bg.addColorStop(1, css('--bg2'));
  g.fillStyle = bg; g.fillRect(0, 0, c.width, c.height); g.drawImage(src, 0, 0);
  c.toBlob(b => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(b); a.download = `${D.title}${CMP ? '_AvsB' : ''}_${prop}_hari${Math.round(TIMES[cur])}.png`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  });
};

// ======================= mode prediksi =======================
const target = CASES[CASES.length - 1];  // yang ditebak: B kalau membandingkan
const fw = target.smry && target.smry.series.FWCT;
const canPredict = !!fw && fw[0] <= 0.01;
const T_END = Math.floor(target.smry ? target.smry.time[target.smry.time.length - 1] : 0);
// kunci mencakup isi hasil, jadi simulasi yang berubah akan ditanyakan lagi
const STORE = 'tebak:' + D.title + ':' + CASES.map(c => c.label + ':' + breakthrough(c) + ':' + c.smry?.time.length).join('|');
const store = {
  get() { try { return JSON.parse(localStorage.getItem(STORE)); } catch { return null; } },
  set(v) { try { v ? localStorage.setItem(STORE, JSON.stringify(v)) : localStorage.removeItem(STORE); } catch {} },
};
function setLocked(on) {
  locked = on;
  document.body.classList.toggle('locked', on);
  $('predict').classList.toggle('hidden', !on);
}
function askGuess() {
  setPlaying(false); setLocked(true); guess = null; cur = 0;
  $('result').classList.add('hidden');
  const ref = CMP ? ` Sebagai patokan, A (${D.label}) tembus: ${btText(breakthrough(CASES[0]))}.` : '';
  $('pq').textContent = `Pada hari ke berapa air mulai menembus produser (water cut > 1%) di ${CMP ? 'skenario B: ' + target.label : 'model ini'}?${ref} Model 3D menunjukkan kondisi awal.`;
  $('guess').max = T_END; $('guess').value = Math.round(T_END / 2); setRange($('guess'));
  $('guess').disabled = false; $('never').checked = false; $('why').value = ''; $('lock').disabled = true;
  $('guessv').textContent = 'Geser untuk menebak';
  refresh();
}
function showResult(why) {
  const real = breakthrough(target), said = guess === 'never' ? null : guess;
  let head, note = '';
  if (said == null || real == null) head = said == null && real == null ? 'Tepat: air memang tidak tembus' : 'Belum tepat';
  else {
    const err = Math.abs(said - real) / real * 100;
    head = err <= 5 ? 'Sangat dekat!' : err <= 15 ? 'Cukup dekat' : err <= 35 ? 'Lumayan, masih meleset' : 'Meleset jauh, dan itu bahan belajar';
    note = `Selisih ${nf(Math.abs(said - real), 0)} hari (${nf(err, 1)}%). Tebakanmu terlalu ${said < real ? 'cepat' : 'lambat'}.`;
    if (Math.abs(said - real) < 0.5) note = 'Tepat di hari yang sama.';
  }
  $('resultbody').innerHTML = `<div class="big">${head}</div>
    <div class="stat">Tebakanmu: <b>${btText(said)}</b><br>Simulasi: <b>${btText(real)}</b>${CMP ? `<br>Patokan A: ${btText(breakthrough(CASES[0]))}` : ''}</div>
    <p style="margin-top:10px">${note} ${CMP ? btDiff() : ''}</p>
    ${why ? `<p>Alasanmu: “${esc(why)}”. Apakah kurva dan front air mendukung alasan itu?</p>` : ''}`;
  $('result').classList.remove('hidden');
}
function reveal() {
  setLocked(false);
  if (S && S.series.FWCT && CASES.every(c => c.smry && c.smry.series.FWCT)) {
    series = 'FWCT';
    [...$('chips').children].forEach(b => b.classList.toggle('on', b.textContent === nice('FWCT')));
  }
  $('sheet').classList.remove('collapsed');
  refresh();
}
$('guess').oninput = e => { setRange(e.target); $('guessv').textContent = `Hari ${nf(+e.target.value, 0)} · ${nf(e.target.value / 365.25, 2)} tahun`; $('lock').disabled = false; };
$('never').onchange = e => {
  $('guess').disabled = e.target.checked;
  if (e.target.checked) { $('guessv').textContent = 'Tidak tembus'; $('lock').disabled = false; }
  else { $('guessv').textContent = 'Geser untuk menebak'; $('lock').disabled = true; }
};
$('lock').onclick = () => {
  guess = $('never').checked ? 'never' : +$('guess').value;
  const why = $('why').value.trim();
  store.set({ guess, why }); reveal(); showResult(why);
};
$('skip').onclick = reveal;
$('retry').onclick = () => { store.set(null); askGuess(); };
$('rclose').onclick = () => $('result').classList.add('hidden');
$('rplay').onclick = () => { $('result').classList.add('hidden'); cur = 0; refresh(); setPlaying(true); };

// ======================= catatan eksperimen (Markdown untuk Obsidian) =======================
// Teksnya disimpan di browser (per viewer). Ekspor memuat angka hasil, jadi ditolak selama tebakan terkunci.
const NOTEKEY = 'catatan:' + STORE;
try { $('mynote').value = localStorage.getItem(NOTEKEY) || ''; } catch {}
$('mynote').addEventListener('input', () => { try { localStorage.setItem(NOTEKEY, $('mynote').value); } catch {} });
$('mynote').addEventListener('keydown', e => e.stopPropagation()); // spasi dan panah untuk mengetik, bukan play/waktu
const localDate = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`; };
function noteMarkdown() {
  const lastOf = c => c.smry ? c.smry.time.length - 1 : -1;
  const KEYS = [['RF', 'Faktor perolehan'], ['FWCT', 'Water cut'], ['FPR', 'Tekanan rata-rata'], ['FOPT', 'Minyak kumulatif'], ['SWEEP', 'Efisiensi sapuan'], ['VRRC', 'VRR kumulatif']]
    .filter(([k]) => CASES.every(c => c.smry && c.smry.series[k]));
  const cell = (c, k) => { const v = val(k, lastOf(c), c.smry); return `${fmtV(k, v)} ${unitFor(k)}`.trim(); };
  const head = CMP ? `| Metrik | A · ${D.label} | B · ${D.compare.label} |\n|---|---|---|` : '| Metrik | Nilai |\n|---|---|';
  const rows = KEYS.map(([k, n]) => `| ${n} | ${CASES.map(c => cell(c, k)).join(' | ')} |`);
  rows.push(`| Breakthrough (water cut > 1%) | ${CASES.map(c => btText(breakthrough(c))).join(' | ')} |`);
  const tEnd = Math.max(...CASES.map(c => c.smry ? c.smry.time[lastOf(c)] : c.times[c.times.length - 1]));
  const today = localDate();
  const src = CASES.map((k, n) => `- ${CMP ? `${TAG[n]} · ${k.label}: ` : ''}faktor perolehan dari ${(k.src && k.src.RF) || 'tidak tersedia'}; VRR dari ${(k.src && k.src.VRRC) || 'tidak tersedia'}; bobot pori ${k.pvSrc === 'INIT' ? 'PORV (.INIT)' : 'volume geometri sel'}`).join('\n');
  let tb = '';
  if (guess != null) tb = `\n## Tebakan\n- Tebakanku: ${btText(guess === 'never' ? null : guess)}\n- Simulasi: ${btText(breakthrough(target))}\n` + (store.get()?.why ? `- Alasanku: ${store.get().why}\n` : '');
  const q = s => '"' + String(s).replace(/"/g, "'") + '"';
  return `---
judul: ${q(D.title + (CMP ? ` · ${D.label} vs ${D.compare.label}` : ''))}
tanggal: ${today}
kasus: ${q(D.title)}
skenario: ${q(CMP ? `A: ${D.label}; B: ${D.compare.label}` : D.label)}
sumber: ${q(D.note || 'OPM Flow')}
tags: [reservoir, waterflood, eksperimen]
---

# ${D.title}${CMP ? ` · ${D.label} vs ${D.compare.label}` : ''}

Grid ${D.dims.join(' × ')} · akhir simulasi hari ${nf(tEnd, 0)} (${nf(tEnd / 365.25, 1)} tahun)${D.note ? `\n\n> [!warning] ${D.note}` : ''}

## Hasil di akhir simulasi
${head}
${rows.join('\n')}
${tb}
## Catatanku
${$('mynote').value.trim() || '_(belum ada catatan)_'}

## Konsep terkait
[[Faktor perolehan]] · [[Efisiensi sapuan]] · [[VRR]] · [[Breakthrough]] · [[Water cut]]

## Sumber data
${src}
`;
}
$('mdbtn').onclick = () => {
  if (locked) { $('mdhint').textContent = 'Kunci atau lewati tebakan dulu: catatan berisi angka hasil.'; return; }
  const blob = new Blob([noteMarkdown()], { type: 'text/markdown' }), a = document.createElement('a');
  const safe = s => String(s).replace(/[^\w\-.×]+/g, '_').replace(/_+/g, '_');
  a.href = URL.createObjectURL(blob);
  a.download = `${safe(D.title)}${CMP ? '_' + safe(D.compare.label) : ''}_${localDate()}.md`;
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  $('mdhint').textContent = `Tersimpan sebagai ${a.download}. Pindahkan ke vault Obsidian-mu.`;
};

// ======================= info & belajar =======================
const LEAD = { // lapisan pertama: satu atau dua kalimat
  p: 'Tekanan pori dalam bar. Fluida mengalir dari tekanan tinggi ke rendah: tekanan naik di sekitar injektor dan turun di sekitar produser.',
  sw: `Bagian ruang pori yang terisi air (0 sampai 1). Daerah yang berubah warna sudah dimasuki air injeksi; batasnya disebut ${term('front air')}.`,
  so: `Bagian ruang pori yang terisi minyak. Di model minyak-air, So = 1 − ${term('Sw')}.`,
  dsw: `Kenaikan Sw sejak awal. Nol berarti sel belum dijangkau air. Dipakai untuk menghitung ${term('sapuan', 'efisiensi sapuan')}.`,
  dp: 'Perubahan tekanan sejak awal. Biru berarti turun (biasanya dekat produser), merah berarti naik (dekat injektor).',
};
const infoOpen = new Set();
$('infobody').addEventListener('toggle', e => { const k = e.target.dataset && e.target.dataset.k; if (k) e.target.open ? infoOpen.add(k) : infoOpen.delete(k); }, true);
const det = (k, title, body) => `<details data-k="${k}"${infoOpen.has(k) ? ' open' : ''}><summary>${title}</summary>${body}</details>`;
const DESC = {
  p: 'Tekanan reservoir (bar) adalah "dorongan" yang membuat fluida mengalir. Di sekitar produser tekanan turun karena fluida diambil; di sekitar injektor tekanan naik karena air disuntikkan. Aliran selalu menuju tekanan yang lebih rendah, dengan laju sebanding permeabilitas dan selisih tekanan (Hukum Darcy).',
  sw: 'Sw adalah bagian ruang pori yang terisi air (0 sampai 1). Awalnya hanya air terikat (connate water). Saat air injeksi menyapu reservoir, Sw naik; batas depan area biru-ke-kuning itu disebut front air.',
  so: 'So adalah bagian ruang pori yang terisi minyak. Di model dua fasa ini So = 1 − Sw. Warna terang yang bertahan berarti minyak belum tersapu; minyak yang tertinggal di belakang front disebut minyak sisa (residual oil).',
  dsw: 'ΔSw adalah Sw sekarang dikurangi Sw di langkah restart pertama. Sel yang berubah warna sudah dijangkau air injeksi; nilai nol berarti belum tersapu. Ambang "tersapu" bisa diatur di Pengaturan › Analisis, dan dipakai untuk menghitung efisiensi sapuan.',
  dp: 'ΔP adalah tekanan sekarang dikurangi tekanan awal (bar). Biru: tekanan turun, biasanya di sekitar produser yang mengambil fluida. Merah: tekanan naik, biasanya di sekitar injektor. Kalau injeksi lebih kecil daripada produksi (VRR di bawah 1), tekanan rata-rata cenderung turun.',
};
function breakthrough(kase = D) {
  const sm = kase.smry;
  if (!sm || !sm.series.FWCT) return null;
  const i = sm.series.FWCT.findIndex(v => v > 0.01);
  return i <= 0 ? null : sm.time[i]; // i = 0 berarti sudah ada air sejak awal, bukan breakthrough
}
const btText = t => t == null ? 'tidak tembus selama simulasi' : `hari ${nf(t, 0)} (${nf(t / 365.25, 2)} tahun)`;
function btDiff() {
  const a = breakthrough(CASES[0]), b = breakthrough(CASES[1]);
  if (a == null || b == null) return '';
  const d = b - a;
  return Math.abs(d) < 0.5 ? 'A dan B tembus hampir bersamaan.' : `B tembus ${nf(Math.abs(d), 0)} hari lebih ${d < 0 ? 'cepat' : 'lambat'} daripada A (${d > 0 ? '+' : '−'}${nf(Math.abs(d) / a * 100, 1)}%).`;
}
function renderInfo() {
  const d = PROPS[prop].dec;
  const stats = CASES.map((kase, n) => {
    const a = valsAt(kase); let sum = 0, cnt = 0, lo = Infinity, hi = -Infinity;
    for (const v of a) if (fin(v)) { sum += v; cnt++; if (v < lo) lo = v; if (v > hi) hi = v; }
    return `<div class="stat" style="margin-bottom:6px">${CMP ? `<b>${TAG[n]} · ${esc(kase.label)}</b><br>` : ''}Hari ${nf(TIMES[cur], 0)}: rata-rata <b>${nf(sum / (cnt || 1), d)}</b>, terendah ${nf(lo, d)}, tertinggi ${nf(hi, d)}</div>`;
  }).join('');
  let bt = '';
  if (!locked && CMP) bt = `<p style="margin-top:10px"><i>Breakthrough</i> (water cut &gt; 1%): A ${btText(breakthrough(CASES[0]))}; B ${btText(breakthrough(CASES[1]))}. ${btDiff()}</p>`;
  else if (!locked && breakthrough() != null) bt = `<p style="margin-top:10px">Air mulai menembus produser (water cut &gt; 1%) sekitar <b>${btText(breakthrough())}</b>. Momen ini disebut ${term('breakthrough')}.</p>`;
  const L = mode === 'simple' ? ' <span style="color:var(--sec);font-weight:400">(mode Lengkap)</span>' : '';
  $('infobody').innerHTML = `
    <h4>${PROPS[prop].label}</h4>
    <p class="lead">${LEAD[prop]}</p>
    ${stats}
    ${bt}
    ${det('prop', 'Penjelasan lebih dalam', `<p>${DESC[prop]}</p>`)}
    ${det('an', 'Analisis reservoir: RF, sapuan, VRR', analysisInfo())}
    ${det('try', 'Coba ini', `<ol>
      <li>Pilih <b>Sw</b>, tekan <b>Play</b>, dan ikuti front air dari injektor ke produser.</li>
      <li>Pilih grafik <b>Water cut</b>${L} dan cari kapan kurvanya mulai naik.</li>
      <li>Jalankan <code>./run.sh lab</code>, gandakan permeabilitas, tebak breakthrough, lalu bandingkan A dan B.</li>
      <li>Pilih <b>Lapisan</b> satu per satu${L}. Apakah penyapuannya sama di semua lapisan?</li>
      <li>Bandingkan grafik <b>Efisiensi sapuan</b> dengan <b>Faktor perolehan</b>${L}. Apakah sapuan luas selalu berarti minyak lebih banyak?</li>
      <li>Buka <b>Peta 2D</b>${L}, pilih Tekanan dengan Kontur, lalu bandingkan dengan grafik <b>VRR</b>.</li>
    </ol>`)}
    ${det('gl', 'Glosarium', `<dl>${Object.values(GLOSS).map(([t, d]) => `<dt>${esc(t)}</dt><dd>${esc(d)}</dd>`).join('')}</dl>`)}
    ${det('keys', 'Pintasan', `<p style="color:var(--sec)">Spasi: play/pause · ← →: maju/mundur satu langkah · Tab: pindah antar tombol · Esc: tutup panel · klik grafik: loncat ke waktu itu · arahkan kursor ke sel: lihat nilainya · klik ganda pada model: kembalikan tampilan.</p>`)}
    <button class="linkbtn" id="infotour">Ulangi tur singkat</button>`;
  $('infotour').onclick = () => { $('info').classList.add('hidden'); startTour(); };
}

// ======================= tooltip sel =======================
function sweptNote(view, c) { // apakah sel ini sudah tersapu menurut ambang yang berlaku
  const d = avail.includes('dsw') ? valsAt(view.kase, 'dsw') : null;
  return d && fin(d[c]) ? `\nTersapu (ΔSw ≥ ${nf(AN.sweep, 2)}): ${d[c] >= AN.sweep - 1e-9 ? 'ya' : 'belum'}` : '';
}
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2(), tip = $('tip');
renderer.domElement.addEventListener('pointermove', ev => {
  if (ev.buttons) { tip.style.display = 'none'; hoverLines.visible = false; return; }
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const hit = ray.intersectObjects(VIEWS.map(v => v.mesh))[0];
  if (!hit) { tip.style.display = 'none'; hoverLines.visible = false; return; }
  const view = VIEWS.find(v => v.mesh === hit.object), [vx, vy] = view.dims;
  const c = view.faceCell[Math.floor(hit.faceIndex / 2)];
  if (c == null) { tip.style.display = 'none'; hoverLines.visible = false; return; }
  const i = c % vx, j = Math.floor(c / vx) % vy, k = Math.floor(c / (vx * vy));
  const f = (a, n) => (a ? nf(a[c], n) : '–');
  const sameGrid = CMP && CASES[0].dims.join() === CASES[1].dims.join();
  const A = (x, key) => avail.includes(key) ? valsAt(x, key) : null;
  const row = (name, key, n, unit) => `${name}  ` + (sameGrid ? CASES.map((x, q) => `${TAG[q]} ${f(A(x, key), n)}`).join('  ·  ') : f(A(view.kase, key), n)) + unit;
  tip.textContent = `${CMP && !sameGrid ? TAG[view.n] + ' · ' : ''}Sel [${i + 1}, ${j + 1}, ${k + 1}]\n${row('Tekanan', 'p', 1, ' bar')}\n${row('Sw', 'sw', 3, '')}\n${row('So', 'so', 3, '')}\n${row('ΔSw', 'dsw', 3, '')}\n${row('ΔP', 'dp', 1, ' bar')}${sweptNote(view, c)}`;
  tip.style.display = 'block';
  tip.style.left = Math.max(8, Math.min(ev.clientX + 16, innerWidth - tip.offsetWidth - 8)) + 'px';
  tip.style.top = (ev.clientY + 16) + 'px';
  const hp = hoverGeom.attributes.position.array; let q = 0;
  for (const e of EDGES) for (const m of e) { const p = view.cv(c, m); hp[q++] = p[0]; hp[q++] = p[1]; hp[q++] = p[2]; }
  hoverGeom.attributes.position.needsUpdate = true; view.group.add(hoverLines); hoverLines.visible = true;
});
renderer.domElement.addEventListener('pointerleave', () => { tip.style.display = 'none'; hoverLines.visible = false; });

// ======================= grafik produksi =======================
const chart = $('chart');
let series = null, chartAxis = null;
if (S) {
  const keys = Object.keys(S.series).filter(k => CASES.every(c => c.smry && c.smry.series[k])).sort((a, b) => (ANKEYS.has(b) - ANKEYS.has(a)) || (a.includes(':') - b.includes(':')) || a.localeCompare(b));
  series = ['FOPR', 'FWCT', 'FPR'].find(k => keys.includes(k)) || keys[0];
  seg($('chips'), keys.map(k => [nice(k), k]), series, v => { series = v; drawChart(); }, 'chip');
} else { // tanpa file summary: grafik dan KPI tidak ada, peta 2D tetap bisa dipakai
  for (const id of ['kpis', 'chips', 'chartwrap', 'key', 'viewwrap']) $(id).classList.add('hidden');
  setView('map');
}

function drawChart() {
  if (!S || !series || $('sheet').classList.contains('collapsed')) return;
  const dpr = devicePixelRatio || 1, W = chart.clientWidth, H = chart.clientHeight;
  if (!W || !H) return;
  chart.width = W * dpr; chart.height = H * dpr;
  const g = chart.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const lines = CASES.map(c => { // titik tak terdefinisi (mis. VRR saat belum ada produksi) dilewati
    const xs = [], ys = [];
    c.smry.time.forEach((t, i) => { const y = val(series, i, c.smry); if (isFinite(y)) { xs.push(t); ys.push(y); } });
    return { xs, ys };
  });
  if (lines.some(l => !l.xs.length)) {
    g.font = '13px ' + css('--font'); g.fillStyle = css('--sec'); g.textAlign = 'center';
    g.fillText('Tidak ada nilai yang bisa dihitung untuk grafik ini.', W / 2, H / 2); chartAxis = null; return;
  }
  const L = 46, R = 10, T = 26, B = 20;
  const x0 = Math.min(...lines.map(l => l.xs[0])), x1 = Math.max(...lines.map(l => l.xs[l.xs.length - 1])) || 1;
  const all = lines.flatMap(l => l.ys);
  let y0 = Math.min(...all), y1 = Math.max(...all);
  if (isFrac(series)) { y0 = 0; y1 = 100; }
  else {
    if (y0 === y1) { y0 -= 1; y1 += 1; }
    const pad = (y1 - y0) * 0.1; y1 += pad; y0 = y0 >= 0 ? Math.max(y0 - pad, 0) : y0 - pad;
  }
  chartAxis = { x0, x1 };
  const X = x => L + (x - x0) / ((x1 - x0) || 1) * (W - L - R);
  const Y = y => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  const blue = css('--blue'), sec = css('--sec'), hair = css('--hair'), orange = css('--orange');
  const yd = v => DEC[series] ?? (Math.abs(v) >= 100 ? 0 : 1);
  g.font = '11px ' + css('--font'); g.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const yv = y0 + (y1 - y0) * i / 3, yy = Math.round(Y(yv)) + .5;
    g.strokeStyle = hair; g.beginPath(); g.moveTo(L, yy); g.lineTo(W - R, yy); g.stroke();
    g.fillStyle = sec; g.textAlign = 'right'; g.fillText(nf(yv, yd(yv)), L - 7, yy + 4);
  }
  g.fillStyle = sec;
  for (let i = 0; i <= 4; i++) {
    const xv = x0 + (x1 - x0) * i / 4;
    g.textAlign = i === 0 ? 'left' : (i === 4 ? 'right' : 'center');
    g.fillText(nf(xv / 365.25, 1) + ' th', X(xv), H - 4);
  }
  if (/^VRR/.test(series) && y0 < 1 && y1 > 1) { // VRR = 1: injeksi menggantikan produksi
    const yy = Math.round(Y(1)) + .5, gc = css('--green');
    g.setLineDash([5, 4]); g.strokeStyle = gc; g.lineWidth = 1.2; g.beginPath(); g.moveTo(L, yy); g.lineTo(W - R, yy); g.stroke(); g.setLineDash([]);
    g.fillStyle = gc; g.textAlign = 'right'; g.fillText('VRR = 1', W - R - 2, yy - 4);
  }
  // area (hanya satu skenario) + garis
  const colors = [blue, orange];
  const trace = l => { g.beginPath(); l.xs.forEach((x, i) => i ? g.lineTo(X(x), Y(l.ys[i])) : g.moveTo(X(x), Y(l.ys[i]))); };
  if (!CMP) {
    const l = lines[0], grad = g.createLinearGradient(0, T, 0, H - B);
    grad.addColorStop(0, blue + '55'); grad.addColorStop(1, blue + '00');
    trace(l); g.lineTo(X(l.xs[l.xs.length - 1]), H - B); g.lineTo(X(l.xs[0]), H - B); g.closePath(); g.fillStyle = grad; g.fill();
  }
  lines.forEach((l, n) => {
    trace(l); g.setLineDash(n ? [7, 5] : []); g.strokeStyle = colors[n]; g.lineWidth = 2.5; g.lineJoin = 'round'; g.lineCap = n ? 'butt' : 'round'; g.stroke();
  });
  g.setLineDash([]);
  // penanda breakthrough dan tebakan
  if (/^(FW|WWCT)/.test(series)) {
    const marker = (x, color, text, row, dash) => {
      const px = X(x), right = px > W - 110;
      g.setLineDash(dash); g.strokeStyle = color; g.lineWidth = 1.3; g.beginPath(); g.moveTo(px, T - 4); g.lineTo(px, H - B); g.stroke(); g.setLineDash([]);
      g.fillStyle = color; g.textAlign = right ? 'right' : 'left'; g.fillText(text, px + (right ? -4 : 4), T + 4 + row * 13);
    };
    CASES.forEach((c, n) => { const bt = breakthrough(c); if (bt != null) marker(bt, CMP ? colors[n] : orange, CMP ? `${TAG[n]} tembus` : 'air tembus', n, [4, 4]); });
    if (guess != null && guess !== 'never') marker(guess, css('--green'), 'tebakanmu', CASES.length, [2, 3]);
  }
  // kursor waktu
  const t = Math.min(Math.max(TIMES[cur], x0), x1), cx = X(t);
  g.strokeStyle = sec; g.lineWidth = 1; g.beginPath(); g.moveTo(cx + .5, T - 4); g.lineTo(cx + .5, H - B); g.stroke();
  const now = lines.map(l => l.ys[idxAt(l.xs, t)]);
  now.forEach((y, n) => { g.beginPath(); g.arc(cx, Y(y), 5.5, 0, 7); g.fillStyle = colors[n]; g.fill(); g.lineWidth = 2.5; g.strokeStyle = '#fff'; g.stroke(); });
  const label = now.map((y, n) => `${CMP ? TAG[n] + ' ' : ''}${nf(y, yd(y))}`).join(' · ') + ` ${unitFor(series)}`, tw = g.measureText(label).width + 16;
  const bx = Math.min(Math.max(cx - tw / 2, L), W - R - tw);
  g.fillStyle = css('--fg'); g.globalAlpha = .9; g.beginPath(); g.roundRect(bx, 1, tw, 20, 10); g.fill(); g.globalAlpha = 1;
  g.fillStyle = css('--bg1'); g.textAlign = 'center'; g.fillText(label, bx + tw / 2, 15);
}
function scrubTo(ev) {
  if (!S || !chartAxis) return;
  const r = chart.getBoundingClientRect(), L = 46, R = 10;
  const f = Math.min(1, Math.max(0, (ev.clientX - r.left - L) / (r.width - L - R)));
  cur = idxAt(TIMES, chartAxis.x0 + f * (chartAxis.x1 - chartAxis.x0)); refresh();
}
chart.addEventListener('pointerdown', ev => { setPlaying(false); chart.setPointerCapture(ev.pointerId); scrubTo(ev); });
chart.addEventListener('pointermove', ev => { if (ev.buttons) scrubTo(ev); });

// ======================= animasi =======================
const proj = new THREE.Vector3();
function placeLabels() {
  const w = stage.clientWidth, h = stage.clientHeight;
  for (const v of VIEWS) v.group.updateMatrixWorld(true);
  for (const wl of [...wellObjs, ...caseLabels]) {
    proj.copy(wl.anchor); wl.group.localToWorld(proj); proj.project(camera);
    wl.el.style.display = proj.z < 1 ? '' : 'none';
    wl.el.style.left = ((proj.x * .5 + .5) * w) + 'px';
    wl.el.style.top = ((-proj.y * .5 + .5) * h - 6) + 'px';
  }
}
// geser model ke ruang kosong: ke atas sebesar setengah panel bawah yang terlihat, ke kiri saat Pengaturan terbuka
const vo = { x: 0, y: 0 };
function stepOffset() {
  const w = innerWidth, h = innerHeight;
  let tx = 0, ty = 0;
  const bottomEl = !$('predict').classList.contains('hidden') ? $('predict') : (!document.body.classList.contains('locked') ? $('sheet') : null);
  if (bottomEl) { const r = bottomEl.getBoundingClientRect(); if (r.height) ty = Math.min(Math.max(0, h - r.top) / 2, h * 0.3); }
  if (!settings.classList.contains('hidden') && w > 680) { const r = settings.getBoundingClientRect(); tx = Math.min(r.width / 2, w * 0.25); }
  vo.x += (tx - vo.x) * 0.18; vo.y += (ty - vo.y) * 0.18;
  if (Math.abs(vo.x - tx) < 0.5) vo.x = tx;
  if (Math.abs(vo.y - ty) < 0.5) vo.y = ty;
  const key = `${w}|${h}|${vo.x.toFixed(1)}|${vo.y.toFixed(1)}`;
  if (key === vo.key) return; // hanya hitung ulang proyeksi kalau berubah
  vo.key = key;
  if (vo.x || vo.y) camera.setViewOffset(w, h, vo.x, vo.y, w, h); else camera.clearViewOffset();
}
function loop(now) {
  requestAnimationFrame(loop);
  if (playing && now - last > 1000 / speed) {
    last = now;
    if (cur < TIMES.length - 1) { cur++; refresh(); } else setPlaying(false);
  }
  stepTween(now);
  stepZoom();
  stepOffset();
  controls.update();
  limitPan();
  renderer.render(scene, camera);
  placeLabels();
}
// ======================= Lab konsep: kr, aliran fraksional + Buckley-Leverett, PVT =======================
// Semua kurva dihitung dari tabel deck (SWOF, PVDO/PVCDO, PVTW) dan kondisi awal. Angka hasil simulasi
// (breakthrough simulasi, tekanan sekarang) hanya ditampilkan kalau tebakan tidak sedang terkunci.
const LK = { tab: LS.get('lkTab') || 'kr', ci: CASES.length - 1, nw: 2, no: 2, corey: false, mmul: 1, pvi: 0.2 };
const lerp1 = (xs, ys, x) => { // interpolasi linear, dijepit di ujung tabel
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) { const t = (x - xs[i - 1]) / ((xs[i] - xs[i - 1]) || 1); return ys[i - 1] + t * (ys[i] - ys[i - 1]); }
  return ys[ys.length - 1];
};
const fmtN = (v, d = 2) => isFinite(v) ? v.toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }) : '–';
function pvAvg(kase, f, si = 0) { // rata-rata berbobot volume pori dari satu medan pada langkah si
  if (!kase.fields[f]) return NaN;
  const a = V(kase, f, si); let s = 0, w = 0;
  for (let c = 0; c < kase.ncell; c++) { const v = a[c], p = pvOf(kase, c); if (fin(v) && p) { s += v * p; w += p; } }
  return w ? s / w : NaN;
}
function pvtAt(pr, P) { // Bo, μo, Bw, μw pada tekanan P
  const o = {};
  if (pr.pvdo) { const t = pr.pvdo; o.Bo = lerp1(t.map(r => r[0]), t.map(r => r[1]), P); o.muo = lerp1(t.map(r => r[0]), t.map(r => r[2]), P); }
  else if (pr.pvcdo) { const [pref, bo, co, mu, cv] = pr.pvcdo, X = co * (P - pref), Y = (co - cv) * (P - pref);
    o.Bo = bo / (1 + X + X * X / 2); o.muo = bo * mu / (1 + Y + Y * Y / 2) / o.Bo; }
  else { o.Bo = 1; o.muo = 1; }
  const [pw, bw, cw, muw, cvw] = pr.pvtw || [P, 1, 0, 0.5, 0], X = cw * (P - pw), Y = (cw - cvw) * (P - pw);
  o.Bw = bw / (1 + X + X * X / 2); o.muw = bw * muw / (1 + Y + Y * Y / 2) / o.Bw;
  return o;
}
// model satu kasus: kurva kr, titik ujung, kondisi awal
function lkModel(kase) {
  const pr = kase.props; if (!pr || !pr.swof) return null;
  const T = pr.swof, sw = T.map(r => r[0]), krwT = T.map(r => r[1]), kroT = T.map(r => r[2]);
  const swc = sw[0];
  let iEnd = kroT.findIndex(v => v <= 0); if (iEnd < 0) iEnd = sw.length - 1;
  const swmax = sw[iEnd], sor = 1 - swmax, krwE = lerp1(sw, krwT, swmax), kroE = kroT[0];
  const p0 = pvAvg(kase, 'p', 0), P0 = isFinite(p0) ? p0 : (pr.pvtw ? pr.pvtw[0] : 250);
  const s0 = pvAvg(kase, 'sw', 0), swi = isFinite(s0) ? Math.max(swc, s0) : swc;
  const corey = sv => { const n = clamp((sv - swc) / ((swmax - swc) || 1), 0, 1); return [krwE * n ** LK.nw, kroE * (1 - n) ** LK.no]; };
  const kr = sv => LK.corey ? corey(sv) : [lerp1(sw, krwT, sv), lerp1(sw, kroT, sv)];
  return { pr, sw, krwT, kroT, swc, swmax, sor, krwE, kroE, P0, swi, kr, corey, pv: kase.pv.reduce((a, v) => a + (fin(v) ? v : 0), 0) };
}
// Buckley-Leverett: fw(Sw), tangen Welge dari (Swi, fw(Swi)), profil Sw pada PVI tertentu
function lkBL(M) {
  const f = pvtAt(M.pr, M.P0), muo = f.muo * LK.mmul, muw = f.muw;
  const fw = sv => { const [w, o] = M.kr(sv); return w <= 0 ? 0 : 1 / (1 + (o / muo) * (muw / w)); };
  const fwi = fw(M.swi), N = 1500;
  let best = -1, swf = M.swmax;
  for (let i = 1; i <= N; i++) { const s = M.swi + (M.swmax - M.swi) * i / N, m = (fw(s) - fwi) / (s - M.swi); if (m > best) { best = m; swf = s; } }
  const fwf = fw(swf), slope = best, pvibt = 1 / slope;
  const swbar = swf + (1 - fwf) / slope;
  const ed = (swbar - M.swi) / (1 - M.swi);
  const mob = (M.krwE / muw) / (M.kroE / muo);
  const dfw = s => { const h = 1e-4 * (M.swmax - M.swc || 1); return (fw(Math.min(s + h, M.swmax)) - fw(Math.max(s - h, M.swc))) / (Math.min(s + h, M.swmax) - Math.max(s - h, M.swc)); };
  return { muo, muw, Bw: f.Bw, fw, fwi, swf, fwf, slope, pvibt, swbar, ed, mob, dfw };
}
// ---- penggambar kurva kecil di kanvas, warna dari variabel CSS ----
function lkPlot(cv, o) {
  const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (!W || !H) return;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const sec = css('--sec'), hair = css('--hair'), font = css('--font');
  const panels = o.panels || [o], ph = H / panels.length;
  panels.forEach((p, pi) => {
    const L = 46, R = 12, T = pi * ph + 16, B = 30, h = ph - 16 - B;
    const X = x => L + (x - p.xr[0]) / ((p.xr[1] - p.xr[0]) || 1) * (W - L - R);
    const Y = y => T + (1 - (y - p.yr[0]) / ((p.yr[1] - p.yr[0]) || 1)) * h;
    g.font = '11px ' + font; g.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const yv = p.yr[0] + (p.yr[1] - p.yr[0]) * i / 4, y = Y(yv);
      g.strokeStyle = hair; g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke();
      g.fillStyle = sec; g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillText(fmtN(yv, p.yd ?? 2), L - 6, y);
      const xv = p.xr[0] + (p.xr[1] - p.xr[0]) * i / 4;
      g.textAlign = 'center'; g.textBaseline = 'top'; g.fillText(fmtN(xv, p.xd ?? 2), X(xv), T + h + 5);
    }
    if (p.xl) { g.textAlign = 'right'; g.textBaseline = 'top'; g.fillText(p.xl, W - R, T + h + 17); }
    if (p.yl) { g.textAlign = 'left'; g.textBaseline = 'bottom'; g.fillText(p.yl, L, T - 3); }
    g.save(); g.beginPath(); g.rect(L, T - 2, W - L - R, h + 4); g.clip();
    for (const m of p.marks || []) { // garis bantu vertikal
      g.strokeStyle = m.color || sec; g.setLineDash([3, 4]); g.lineWidth = 1;
      g.beginPath(); g.moveTo(X(m.x), T); g.lineTo(X(m.x), T + h); g.stroke(); g.setLineDash([]);
    }
    for (const sr of p.series) {
      g.strokeStyle = sr.color; g.lineWidth = sr.w || 2.2; g.setLineDash(sr.dash ? [6, 4] : []);
      g.beginPath(); sr.xs.forEach((x, i) => { const px = X(x), py = Y(sr.ys[i]); i ? g.lineTo(px, py) : g.moveTo(px, py); }); g.stroke();
    }
    g.setLineDash([]);
    for (const d of p.dots || []) { g.fillStyle = d.color; g.beginPath(); g.arc(X(d.x), Y(d.y), 4.5, 0, 7); g.fill(); }
    g.restore();
    g.textBaseline = 'top'; g.textAlign = 'left';
    for (const m of p.marks || []) if (m.label) { g.fillStyle = m.color || sec; g.fillText(m.label, Math.min(X(m.x) + 4, W - R - g.measureText(m.label).width), T + 2 + (m.row || 0) * 13); }
  });
}
const lkKey = items => `<div class="lkkey">${items.map(([c, t, d]) => `<span style="color:${c}"><i class="${d ? 'dash' : ''}" style="background:${c}"></i><span style="color:var(--sec)">${t}</span></span>`).join('')}</div>`;
const lkSlider = (id, label, min, max, step, v) => `<label class="ctl"><span>${label}</span><span class="val" id="${id}v"></span><input id="${id}" class="ios" type="range" min="${min}" max="${max}" step="${step}" value="${v}"></label>`;
const lkOut = items => `<div class="out">${items.map(([t, v]) => `<div>${t}<b>${v}</b></div>`).join('')}</div>`;
const grid = (a, b, n = 200) => Array.from({ length: n + 1 }, (_, i) => a + (b - a) * i / n);
// mmul memakai skala log: slider -2..2 → 0,25..4 (basis 2)
const mmulOf = v => 2 ** +v;

function renderLab() {
  const kase = CASES[LK.ci], M = lkModel(kase), body = $('lkbody');
  if (!M) { body.innerHTML = '<p class="lktext">Tabel SWOF tidak ditemukan di deck ini, jadi Lab konsep belum bisa dihitung. Buat ulang viewer dari deck yang punya SWOF (dan PVDO/PVCDO + PVTW).</p>'; return; }
  const blue = css('--blue'), red = css('--red'), orange = css('--orange'), green = css('--green'), sec = css('--sec');
  if (LK.tab === 'kr') {
    body.innerHTML = `<canvas id="lkcv"></canvas>${lkKey([[blue, 'krw (tabel)'], [red, 'kro (tabel)'], ...(LK.showCorey ? [[blue, 'krw Corey', 1], [red, 'kro Corey', 1]] : [])])}
      <label class="chk2"><input type="checkbox" id="lkcshow" ${LK.showCorey ? 'checked' : ''}> Tampilkan kurva Corey pembanding</label>
      <div id="lkcorey" class="${LK.showCorey ? '' : 'hidden'}">${lkSlider('lknw', 'Eksponen air nw', 1, 6, 0.1, LK.nw)}${lkSlider('lkno', 'Eksponen minyak no', 1, 6, 0.1, LK.no)}
      <label class="chk2"><input type="checkbox" id="lkcuse" ${LK.corey ? 'checked' : ''}> Pakai kurva Corey ini di tab Aliran fraksional</label></div>
      ${lkOut([['Swc (air tak bergerak)', fmtN(M.swc)], ['Sor (minyak sisa)', fmtN(M.sor)], ['krw di 1 − Sor', fmtN(M.krwE)], ['kro di Swc', fmtN(M.kroE)]])}
      <div class="lktext"><p>${term('kr', 'Permeabilitas relatif')} menunjukkan seberapa mudah tiap fasa mengalir. Di Sw = Swc air belum bisa bergerak; di Sw = 1 − Sor minyak berhenti mengalir, jadi minyak sebanyak Sor tertinggal walaupun sudah tersapu.</p>
      <p>Kurva Corey adalah bentuk sederhana krw = krw<sub>maks</sub>·Sn<sup>nw</sup>. Eksponen besar membuat kurva melengkung, artinya fasa itu baru lancar mengalir pada saturasi tinggi. Ini yang menentukan bentuk front di tab berikutnya.</p></div>`;
    const xs = grid(M.swc, M.swmax);
    const draw = () => lkPlot($('lkcv'), { xr: [0, 1], yr: [0, 1], xl: 'Sw', yl: 'kr', series: [
      { xs: M.sw, ys: M.krwT, color: blue }, { xs: M.sw, ys: M.kroT, color: red },
      ...(LK.showCorey ? [{ xs, ys: xs.map(M.corey).map(r => r[0]), color: blue, dash: 1, w: 1.6 }, { xs, ys: xs.map(M.corey).map(r => r[1]), color: red, dash: 1, w: 1.6 }] : [])],
      marks: [{ x: M.swc, label: 'Swc' }, { x: M.swmax, label: '1 − Sor' }] });
    draw();
    const upd = () => { $('lknwv').textContent = fmtN(LK.nw, 1); $('lknov').textContent = fmtN(LK.no, 1); setRange($('lknw')); setRange($('lkno')); draw(); };
    $('lknw').oninput = e => { LK.nw = +e.target.value; upd(); };
    $('lkno').oninput = e => { LK.no = +e.target.value; upd(); };
    $('lkcshow').onchange = e => { LK.showCorey = e.target.checked; if (!LK.showCorey) LK.corey = false; renderLab(); };
    $('lkcuse').onchange = e => { LK.corey = e.target.checked; };
    upd();
    return;
  }
  if (LK.tab === 'bl') {
    const pr = M.pr, q = pr.qinj;
    body.innerHTML = `<canvas id="lkcv"></canvas><div id="lkkey"></div>
      ${lkSlider('lkmu', 'Pengali viskositas minyak μo', -2, 2, 0.05, Math.log2(LK.mmul))}
      ${lkSlider('lkpvi', 'Profil pada PVI (volume pori terinjeksi)', 0.02, 1.5, 0.01, LK.pvi)}
      <div id="lkres"></div>
      <div class="lktext"><p>${term('fw')} adalah bagian air dalam aliran pada saturasi tertentu. Teori ${term('Buckley-Leverett')} memakai kurva ini untuk menghitung front air pada aliran 1D: garis singgung dari titik awal (tangen Welge) menyentuh kurva di Sw front.</p>
      <p>Naikkan μo dan lihat kurvanya bergeser ke kiri: ${term('mobilitas', 'rasio mobilitas')} naik, Sw front turun, dan air tembus lebih cepat dengan minyak lebih banyak tertinggal. Angka hari di sini kasar karena teorinya 1D: tidak memperhitungkan sapuan areal, lapisan, dan gravitasi, jadi di model 3D air biasanya tembus lebih cepat.</p>
      ${LK.corey ? '<p><b>Catatan:</b> sedang memakai kurva Corey dari tab Kurva kr, bukan tabel SWOF.</p>' : ''}</div>`;
    const draw = () => {
      const B = lkBL(M), xs = grid(M.swc, M.swmax, 300);
      // profil Sw(xD) pada PVI: xD = PVI·f'(Sw) untuk Sw ≥ Swf, lalu lompat (shock) ke Swi
      const px = [], py = [];
      // x dipaksa naik terus (maks berjalan): tabel kr linear per potong membuat f' bergerigi
      let xm = 0;
      for (let i = 0; i <= 200; i++) { const s = M.swmax - (M.swmax - B.swf) * i / 200; xm = Math.max(xm, LK.pvi * B.dfw(s)); if (xm > 1) break; px.push(xm); py.push(s); }
      const xf = LK.pvi * B.slope;
      if (xf <= 1) { px.push(xf, xf, 1); py.push(B.swf, M.swi, M.swi); } // front tajam lalu zona minyak di depannya
      if (!px.length || px[0] > 0) { px.unshift(0); py.unshift(M.swmax); }
      lkPlot($('lkcv'), { panels: [
        { xr: [0, 1], yr: [0, 1], xl: 'Sw', yl: 'fw', series: [{ xs, ys: xs.map(B.fw), color: blue },
          { xs: [M.swi, Math.min(1, M.swi + (1 - B.fwi) / B.slope)], ys: [B.fwi, 1], color: orange, w: 1.6, dash: 1 }],
          dots: [{ x: B.swf, y: B.fwf, color: orange }], marks: [{ x: B.swf, label: 'Sw front', color: orange }, { x: B.swbar, label: 'Sw rata-rata', color: green, row: 1 }] },
        { xr: [0, 1], yr: [0, 1], xl: 'jarak dari injektor (x/L)', yl: `Sw pada PVI ${fmtN(LK.pvi)}`, series: [{ xs: px, ys: py, color: blue }] }] });
      $('lkkey').innerHTML = lkKey([[blue, 'fw(Sw) dan profil Sw'], [orange, 'tangen Welge', 1], [green, 'Sw rata-rata di belakang front', 1]]);
      $('lkmuv').textContent = `×${fmtN(LK.mmul)} → μo ${fmtN(B.muo)} cP`; $('lkpviv').textContent = fmtN(LK.pvi);
      const qres = q ? q * B.Bw : NaN, tbt = B.pvibt * M.pv / qres;
      const bt = locked ? undefined : breakthrough(kase);
      const outs = [['Sw di front', fmtN(B.swf)], ['fw di front', fmtN(B.fwf)], ['Sw rata-rata (Welge)', fmtN(B.swbar)],
        ['Efisiensi desak saat BT', fmtN(B.ed * 100, 0) + '%'], ['PVI saat breakthrough', fmtN(B.pvibt)], ['Rasio mobilitas M', fmtN(B.mob)]];
      if (isFinite(tbt)) outs.push(['Breakthrough 1D (kasar)', `hari ${fmtN(tbt, 0)}`]);
      if (bt !== undefined) outs.push(['Breakthrough simulasi', bt == null ? 'belum tembus' : `hari ${fmtN(bt, 0)}`]);
      $('lkres').innerHTML = lkOut(outs) + `<div class="lktext" style="font-size:13px;color:var(--sec)"><p>μw ${fmtN(B.muw)} cP, Swi ${fmtN(M.swi)} dan tekanan awal ${fmtN(M.P0, 1)} dari kondisi awal model.${isFinite(tbt) ? ` Hari breakthrough = PVI × volume pori total (${fmtV("", M.pv)} rm³) ÷ laju injeksi reservoir (${fmtN(q, 0)} sm³/hari × Bw ${fmtN(B.Bw, 3)}).` : ' Laju injeksi RATE tidak ditemukan di WCONINJE, jadi hari breakthrough tidak dihitung.'}</p></div>`
        + (locked ? '<div class="lock">Tebakan sedang terkunci: angka simulasi disembunyikan. Angka di atas murni teori dari deck, boleh dipakai untuk menebak.</div>' : '');
      setRange($('lkmu')); setRange($('lkpvi'));
    };
    $('lkmu').oninput = e => { LK.mmul = mmulOf(e.target.value); draw(); };
    $('lkpvi').oninput = e => { LK.pvi = +e.target.value; draw(); };
    draw();
    return;
  }
  // ---- PVT ----
  const pr = M.pr, ps = pr.pvdo ? pr.pvdo.map(r => r[0]) : [];
  let p0 = Math.min(M.P0 - 100, ...ps), p1 = Math.max(M.P0 + 100, ...ps);
  p0 = Math.max(1, p0);
  const xs = grid(p0, p1, 120), v = xs.map(P => pvtAt(pr, P));
  const sm = kase.smry, pnow = locked || !sm || !sm.series.FPR ? NaN : sm.series.FPR[idxAt(sm.time, TIMES[cur])];
  const marks = [{ x: M.P0, label: 'P awal' }, ...(isFinite(pnow) ? [{ x: pnow, label: 'P sekarang', color: orange, row: 1 }] : [])];
  const rng = a => { let lo = Math.min(...a), hi = Math.max(...a); const pad = (hi - lo) * 0.15 || 0.05 * Math.abs(hi) || 0.1; return [Math.max(0, lo - pad), hi + pad]; }; // B dan μ tidak pernah negatif
  const B0 = pvtAt(pr, M.P0);
  body.innerHTML = `<canvas id="lkcv" style="height:320px"></canvas>${lkKey([[blue, 'Bo / μo minyak'], [green, 'Bw / μw air', 1]])}
    ${lkOut([['Bo di P awal', fmtN(B0.Bo, 3)], ['μo di P awal', fmtN(B0.muo) + ' cP'], ['Bw di P awal', fmtN(B0.Bw, 3)], ['μw di P awal', fmtN(B0.muw) + ' cP']])}
    <div class="lktext"><p>${term('Bo')} mengubah volume permukaan menjadi volume reservoir: 1 sm³ minyak di tangki menempati Bo rm³ di bawah tanah. Model ini minyak mati (${pr.pvdo ? 'tabel PVDO' : pr.pvcdo ? 'rumus PVCDO' : 'nilai bawaan'}), tanpa gas terlarut, jadi Bo hanya sedikit berubah karena minyak tertekan.</p>
    <p>Viskositas menentukan rasio mobilitas: μo yang lebih besar membuat air lebih mudah menyalip minyak. Coba lihat efeknya di tab Aliran fraksional.${locked ? ' Garis tekanan sekarang disembunyikan selama tebakan terkunci.' : ''}</p></div>`;
  lkPlot($('lkcv'), { panels: [
    { xr: [p0, p1], xd: 0, yr: rng([...v.map(o => o.Bo), ...v.map(o => o.Bw)]), yd: 3, yl: 'B (rm³/sm³)', xl: 'tekanan', marks,
      series: [{ xs, ys: v.map(o => o.Bo), color: blue }, { xs, ys: v.map(o => o.Bw), color: green, dash: 1 }] },
    { xr: [p0, p1], xd: 0, yr: rng([...v.map(o => o.muo), ...v.map(o => o.muw)]), yl: 'μ (cP)', xl: 'tekanan', marks,
      series: [{ xs, ys: v.map(o => o.muo), color: blue }, { xs, ys: v.map(o => o.muw), color: green, dash: 1 }] }] });
}
function openLab() {
  seg($('lktabs'), [['Kurva kr', 'kr'], ['Aliran fraksional', 'bl'], ['PVT', 'pvt']], LK.tab, t => { LK.tab = t; LS.set('lkTab', t); renderLab(); });
  if (CMP) seg($('lkcase'), CASES.map((k, n) => [`${TAG[n]} · ${k.label}`, n]), LK.ci, n => { LK.ci = n; renderLab(); });
  $('lk').classList.remove('hidden'); renderLab();
}
$('btnLab').onclick = openLab;
$('lkclose').onclick = () => $('lk').classList.add('hidden');
$('lk').onclick = e => { if (e.target === $('lk')) $('lk').classList.add('hidden'); };
addEventListener('resize', () => { if (!$('lk').classList.contains('hidden')) renderLab(); });
$('title').textContent = D.title;
$('meta').textContent = CMP ? `A: ${D.label} · B: ${D.compare.label}` : `${nx} × ${ny} × ${nz} sel · ${TIMES.length} langkah waktu`;
if (D.note) { $('note').textContent = D.note; $('note').classList.remove('hidden'); }
if (CMP) { $('key').classList.remove('hidden'); $('key').innerHTML = `<span><i></i>A · ${esc(D.label)}</span><span><i class="kb"></i>B · ${esc(D.compare.label)}</span>`; }
if (!wellObjs.length) $('swLabels').closest('.row').style.display = 'none';
if (innerWidth < 680) $('sheet').classList.add('collapsed'); // layar kecil: model 3D dulu, panel bisa dibuka lewat pegangan
setPlaying(false); applyVisibility(); applyTheme(); resize(); applyMode(mode); requestAnimationFrame(loop);
if (D.predict && canPredict) {
  const old = store.get();
  if (old && old.guess != null) { guess = old.guess; reveal(); showResult(old.why); } else askGuess();
}
if (!LS.get('rv:tour')) setTimeout(startTour, 350); // tur singkat hanya otomatis saat pertama dibuka
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
