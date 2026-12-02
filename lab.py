#!/usr/bin/env python3
"""lab.py - lab eksperimen reservoir di browser.

Geser parameter di halaman, lalu script ini menulis .DATA baru, menjalankan
OPM Flow (lokal atau lewat Docker), dan membuat viewer perbandingan A/B.

Pemakaian (export_viewer.py harus ada di folder yang sama):
    cd ~/proyek
    python3 lab.py WATERFLOOD
Lalu buka http://localhost:8765  (Ctrl+C untuk berhenti)

Tanpa server (dipakai run.sh):
    python3 lab.py WATERFLOOD --cek          periksa .DATA dan Flow yang akan dipakai
    python3 lab.py WATERFLOOD --sekali       jalankan skenario dasar sekali, buat lab/dasar_viewer.html
    python3 lab.py WATERFLOOD --buat-contoh  dasar + 2 variasi, simpan viewer di contoh/

Pilihan:
    --image NAMA          image Docker OPM yang dipakai
    --flow-cmd "PERINTAH" perintah Flow sendiri; nama file .DATA ditambahkan di belakang
    --mini                pakai simulator mini Python (minisim.py), tanpa Flow/Docker; hasil perkiraan
    --port 8765
    --timeout 1800        batas waktu satu simulasi (detik)

File .DATA aslimu tidak pernah diubah. Semua hasil disimpan di folder lab/.

Salinan .DATA untuk skenario A dan B diberi keluaran tambahan supaya viewer bisa menghitung
faktor perolehan, efisiensi sapuan, dan VRR: INIT (volume pori PORV) di bagian GRID, serta
keyword SUMMARY yang belum ada (FOIP, FOPT, FVIR, FVPR, FVIT, FVPT, dst.). Kalau Flow gagal
dalam waktu singkat dengan tambahan itu, lab mencoba lagi tanpa tambahan dan memberi tahu.
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import export_viewer as ev
except ImportError as e:
    sys.exit(f"Gagal memuat export_viewer.py (harus satu folder dengan lab.py): {e}")

DEFAULT_IMAGE = "openporousmedia/opmreleases:latest"
LIMITS = {"kperm": (0.1, 10.0), "qinj": (0.25, 4.0), "muo": (0.25, 10.0)}
KDIRS = {"xyz": ("PERMX", "PERMY", "PERMZ"), "xy": ("PERMX", "PERMY"), "x": ("PERMX",)}
RESULT_EXT = ("EGRID", "UNRST", "SMSPEC", "UNSMRY")
# keyword SUMMARY yang dibutuhkan analisis viewer; "ALL" sudah mencakup sebagian
EXTRA_SUMMARY = ("FOPR", "FWPR", "FWIR", "FOPT", "FWPT", "FWIT", "FOIP", "FVPR", "FVIR", "FVPT", "FVIT")
ALL_COVERS = {"FOPR", "FWPR", "FWIR", "FOPT", "FWPT", "FWIT"}


class LabError(Exception):
    pass


# ----------------------------------------------------------------------------
# 1. Membaca dan mengubah file .DATA
#    Token disimpan beserta posisinya, jadi hanya angka yang diubah yang diganti.
# ----------------------------------------------------------------------------
KW_LINE = re.compile(r"^[A-Z][A-Z0-9+_-]{0,7}\s*$")
TOKEN = re.compile(r"'[^'\n]*'|\"[^\"\n]*\"|/|(?:\d+\*(?:'[^'\n]*')?)?[^\s/'\"]*[^\s/'\"]|\d+\*")


def code_part(line):
    """Baris tanpa komentar '--' (tanda di dalam tanda kutip diabaikan)."""
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif line.startswith("--", i):
            return line[:i]
    return line.rstrip("\r\n")


def lines_with_pos(text):
    pos = 0
    for line in text.splitlines(keepends=True):
        yield pos, line
        pos += len(line)


def is_keyword(code):
    return bool(KW_LINE.match(code))


def find_keyword(text, name):
    """Posisi (awal, akhir_baris) semua kemunculan keyword."""
    return [(p, p + len(l)) for p, l in lines_with_pos(text)
            if is_keyword(code_part(l)) and code_part(l).strip() == name]


def read_records(text, start, stop_on_empty):
    """Baca record setelah keyword. Record = list token (teks, awal, akhir)."""
    records, cur = [], []
    for pos, line in lines_with_pos(text[start:]):
        code = code_part(line)
        if not cur and is_keyword(code):
            break
        for m in TOKEN.finditer(code):
            if m.group() == "/":
                records.append((cur, start + pos + m.end()))
                empty, cur = not cur, []
                if empty and stop_on_empty:
                    return records
                break  # teks setelah '/' dianggap komentar
            cur.append((m.group(), start + pos + m.start(), start + pos + m.end()))
    return records


def keyword_records(text, name, stop_on_empty=False):
    for _, end in find_keyword(text, name):
        yield from read_records(text, end, stop_on_empty)


def expand(tokens):
    """'3*' -> tiga nilai default, '2*5' -> '5', '5'."""
    out = []
    for tok, *_ in tokens:
        m = re.fullmatch(r"(\d+)\*(.*)", tok)
        if m:
            out.extend([m.group(2) or "1*"] * int(m.group(1)))
        else:
            out.append(tok)
    return out


def num(s):
    try:
        return float(s.replace("D", "E").replace("d", "e"))
    except ValueError:
        return None


def fmt(v):
    return f"{v:.10g}"


def unq(s):
    return s.strip("'\"").upper()


def rewrite(tokens, items):
    return (tokens[0][1], tokens[-1][2], " ".join(items))


def apply_edits(text, edits):
    for a, b, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[b:]
    return text


def load_deck(path, root=None, depth=0):
    """Baca .DATA dan tempelkan isi semua INCLUDE, supaya salinannya berdiri sendiri."""
    path = Path(path)
    root = root or path.parent
    if depth > 10:
        raise LabError("INCLUDE terlalu dalam (mungkin saling memanggil).")
    text = path.read_text(encoding="latin-1")
    for bad in ("PATHS", "GDFILE", "IMPORT", "RESTART"):
        if find_keyword(text, bad):
            raise LabError(f"Keyword {bad} di {path.name} belum didukung oleh lab.")
    edits = []
    for kw_start, kw_end in find_keyword(text, "INCLUDE"):
        recs = read_records(text, kw_end, False)
        if not recs or not recs[0][0]:
            raise LabError(f"INCLUDE tanpa nama file di {path.name}")
        tokens, end = recs[0]
        # nama file boleh tanpa kutip dan mengandung '/', jadi dibaca dari teks mentah
        first = tokens[0]
        if first[0][0] in "'\"":
            name = first[0].strip("'\"")
        else:
            m = re.match(r"\S+", text[first[1]:])
            name = m.group().rstrip("/")
            end = first[1] + len(m.group())
            tail = re.match(r"\s*/", text[end:])
            if tail and not m.group().endswith("/"):
                end += tail.end()
        child = root / name.replace("\\", "/")
        if not child.is_file():
            raise LabError(f"File INCLUDE tidak ditemukan: {child}")
        body = load_deck(child, root, depth + 1)
        edits.append((kw_start, end, f"-- isi {name}\n{body}\n"))
    return apply_edits(text, edits)


def section_bounds(text, name):
    order = ["RUNSPEC", "GRID", "EDIT", "PROPS", "REGIONS", "SOLUTION", "SUMMARY", "SCHEDULE"]
    start = find_keyword(text, name)
    if not start:
        raise LabError(f"Bagian {name} tidak ditemukan di file .DATA")
    later = [p for s in order[order.index(name) + 1:] for p, _ in find_keyword(text, s)]
    return start[0][1], min([p for p in later if p > start[0][0]], default=len(text))


def scale_perm(text, factor, arrays):
    """Tambahkan MULTIPLY di akhir bagian GRID; berlaku untuk semua cara PERM didefinisikan."""
    a, b = section_bounds(text, "GRID")
    grid = "\n".join(code_part(l) for l in text[a:b].splitlines())
    present = [p for p in arrays if re.search(rf"\b{p}\b", grid)]
    if "PERMX" not in present:
        raise LabError("PERMX tidak ditemukan di bagian GRID.")
    block = ("\n-- [lab] pengali permeabilitas\nENDBOX\n\nMULTIPLY\n"
             + "".join(f"  '{p}' {fmt(factor)} /\n" for p in present) + "/\n\n")
    return text[:b] + block + text[b:], present


def viscosity_tokens(text):
    """Semua token viskositas minyak dari PVCDO, PVDO, dan PVTO: [(nilai, token, record)]."""
    found = []
    for kw in ("PVCDO", "PVDO", "PVTO"):
        for tokens, _ in keyword_records(text, kw):
            if not tokens:
                continue
            if any("*" in t[0] for t in tokens):
                raise LabError(f"Format pengulangan (N*) di {kw} belum didukung untuk mengubah viskositas.")
            if kw == "PVCDO":      # Pref Bo Co mu Cv
                picks = tokens[3:4]
            elif kw == "PVDO":     # (P Bo mu) ...
                picks = tokens[2::3]
            else:                  # Rs, lalu (P Bo mu) ...
                picks = tokens[1:][2::3]
            found += [(num(t[0]), t, kw) for t in picks if num(t[0]) is not None]
    return found


def scale_viscosity(text, factor):
    found = viscosity_tokens(text)
    if not found:
        raise LabError("Tidak ada PVCDO/PVDO/PVTO untuk diubah viskositasnya.")
    return apply_edits(text, [(t[1], t[2], fmt(v * factor)) for v, t, _ in found])


def injector_records(text):
    """Record WCONINJE untuk injektor air: (token, item)."""
    for tokens, _ in keyword_records(text, "WCONINJE", stop_on_empty=True):
        items = expand(tokens)
        if len(items) >= 5 and unq(items[1]) in ("WATER", "WAT"):
            yield tokens, items


def injector_info(text):
    return [{"name": it[0].strip("'\""), "mode": unq(it[3]), "rate": num(it[4]),
             "bhp": num(it[6]) if len(it) > 6 else None} for _, it in injector_records(text)]


def scale_injection(text, factor):
    edits = []
    for tokens, items in injector_records(text):
        changed = False
        for k in (4, 5):  # laju permukaan dan laju reservoir
            if k < len(items) and num(items[k]) is not None:
                items[k] = fmt(num(items[k]) * factor)
                changed = True
        if changed:
            edits.append(rewrite(tokens, items))
    if not edits:
        raise LabError("Tidak ada laju injeksi air (WCONINJE) yang bisa diubah.")
    return apply_edits(text, edits)


def well_heads(text):
    heads = {}
    for tokens, _ in keyword_records(text, "WELSPECS", stop_on_empty=True):
        items = expand(tokens)
        if len(items) >= 4 and num(items[2]) and num(items[3]):
            heads.setdefault(items[0].strip("'\""), {
                "i": int(num(items[2])), "j": int(num(items[3])),
                "phase": unq(items[5]) if len(items) > 5 else ""})
    return heads


def grid_dims(text):
    for kw in ("DIMENS", "SPECGRID"):
        for tokens, _ in keyword_records(text, kw):
            v = [num(x) for x in expand(tokens)[:3]]
            if len(v) == 3 and all(v):
                return [int(x) for x in v]
    raise LabError("DIMENS tidak ditemukan.")


def move_wells(text, moves):
    heads = well_heads(text)
    edits = []
    for tokens, _ in keyword_records(text, "WELSPECS", stop_on_empty=True):
        items = expand(tokens)
        name = items[0].strip("'\"") if items else None
        if name in moves:
            items[2], items[3] = (str(v) for v in moves[name])
            edits.append(rewrite(tokens, items))
    for tokens, _ in keyword_records(text, "COMPDAT", stop_on_empty=True):
        items = expand(tokens)
        if len(items) < 3:
            continue
        name = items[0].strip("'\"")
        if "*" in name or "?" in name:
            pattern = re.escape(name).replace(r"\*", ".*").replace(r"\?", ".")
            if any(re.fullmatch(pattern, m) for m in moves):
                raise LabError(f"COMPDAT memakai pola nama '{name}'; posisi sumur itu belum bisa dipindah.")
        if name not in moves:
            continue
        for k, axis in ((1, "i"), (2, "j")):
            old = num(items[k])
            if old not in (None, 0) and int(old) != heads[name][axis]:
                raise LabError(f"Sumur {name} punya perforasi di kolom berbeda (sumur miring); belum bisa dipindah.")
        for k, new in zip((1, 2), moves[name]):
            if num(items[k]) not in (None, 0):
                items[k] = str(new)
        edits.append(rewrite(tokens, items))
    return apply_edits(text, edits)


def add_outputs(text):
    """Tambahkan INIT dan keyword SUMMARY untuk analisis. Hasil: (teks baru, daftar yang ditambahkan)."""
    added = []
    try:
        a, b = section_bounds(text, "SUMMARY")
        body = "\n".join(code_part(l) for l in text[a:b].splitlines())
        has_all = re.search(r"^\s*ALL\s*$", body, re.M) is not None
        want = [k for k in EXTRA_SUMMARY
                if not re.search(rf"\b{k}\b", body) and not (has_all and k in ALL_COVERS)]
        if want:  # a = akhir baris 'SUMMARY'
            text = text[:a] + "\n-- [lab] keluaran tambahan untuk analisis di viewer\n" + "\n".join(want) + "\n" + text[a:]
            added += want
    except LabError:
        pass  # tanpa bagian SUMMARY; viewer tetap berjalan dengan perkiraan
    if not find_keyword(text, "INIT"):
        try:
            _, b = section_bounds(text, "GRID")
            text = text[:b] + "\n-- [lab] tulis file .INIT (volume pori PORV)\nINIT\n\n" + text[b:]
            added.append("INIT")
        except LabError:
            pass
    return text, added


def make_scenario(base_text, p):
    """Validasi parameter, hasilkan (teks .DATA baru, daftar perubahan, label)."""
    if not isinstance(p, dict):
        raise LabError("Parameter tidak valid.")
    values = {}
    for key, (lo, hi) in LIMITS.items():
        try:
            v = float(p.get(key, 1))
        except (TypeError, ValueError):
            raise LabError(f"Nilai {key} harus angka.")
        if not lo <= v <= hi:
            raise LabError(f"Nilai {key} harus di antara {lo} dan {hi}.")
        values[key] = v

    text, notes, short = base_text, [], []
    if values["kperm"] != 1:
        arrays = KDIRS.get(p.get("kdirs", "xyz"))
        if not arrays:
            raise LabError("Arah permeabilitas tidak dikenal.")
        text, used = scale_perm(text, values["kperm"], arrays)
        notes.append(f"{', '.join(used)} x{fmt(values['kperm'])}")
        short.append(f"{'PERMX' if used == ['PERMX'] else 'PERM'} x{fmt(values['kperm'])}")
    if values["muo"] != 1:
        text = scale_viscosity(text, values["muo"])
        notes.append(f"viskositas minyak x{fmt(values['muo'])}")
        short.append(f"visko x{fmt(values['muo'])}")
    if values["qinj"] != 1:
        text = scale_injection(text, values["qinj"])
        notes.append(f"laju injeksi x{fmt(values['qinj'])}")
        short.append(f"injeksi x{fmt(values['qinj'])}")

    heads, dims = well_heads(base_text), grid_dims(base_text)
    wanted = p.get("wells") or {}
    if not isinstance(wanted, dict):
        raise LabError("Posisi sumur tidak valid.")
    moves = {}
    for name, ij in wanted.items():
        if name not in heads:
            raise LabError(f"Sumur {name} tidak dikenal.")
        if not (isinstance(ij, list) and len(ij) == 2 and all(type(v) is int for v in ij)):
            raise LabError(f"Posisi {name} harus dua bilangan bulat.")
        i, j = ij
        if not (1 <= i <= dims[0] and 1 <= j <= dims[1]):
            raise LabError(f"Posisi {name} di luar grid ({dims[0]} x {dims[1]}).")
        if (i, j) != (heads[name]["i"], heads[name]["j"]):
            moves[name] = (i, j)
    if moves:
        final = [moves.get(n, (h["i"], h["j"])) for n, h in heads.items()]
        if len(set(final)) < len(final):
            raise LabError("Dua sumur tidak boleh berada di sel (i, j) yang sama.")
        text = move_wells(text, moves)
        for name, (i, j) in moves.items():
            notes.append(f"{name} pindah ke ({i}, {j})")
            short.append(f"{name} ({i},{j})")
    if not notes:
        raise LabError("Belum ada parameter yang diubah. B akan sama persis dengan A.")
    return text, notes, ", ".join(short)


# ----------------------------------------------------------------------------
# 2. Menjalankan Flow
# ----------------------------------------------------------------------------
def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return subprocess.CompletedProcess(cmd, 1, "", str(e))


MINI_NOTE = "Hasil simulator mini Python (minisim.py), bukan OPM Flow: polanya masuk akal, angkanya tidak sama persis."


def detect_runner(flow_cmd, image, mini=False):
    """Hasilkan dict {kind, desc, ...}. Urutan: --mini, --flow-cmd, --image, flow lokal, Docker."""
    if mini:
        sim = Path(__file__).resolve().parent / "minisim.py"
        if not sim.is_file():
            raise LabError(f"minisim.py tidak ada di {sim.parent}.")
        return {"kind": "cmd", "cmd": [sys.executable, str(sim)], "desc": "simulator mini (minisim.py, bukan OPM Flow)", "note": MINI_NOTE}
    if flow_cmd:
        return {"kind": "cmd", "cmd": shlex.split(flow_cmd), "desc": f"perintah: {flow_cmd}"}
    if not image and shutil.which("flow"):
        return {"kind": "cmd", "cmd": [shutil.which("flow")], "desc": f"Flow lokal: {shutil.which('flow')}"}
    if not shutil.which("docker"):
        raise LabError("Perintah 'flow' dan 'docker' tidak ditemukan.\n"
                       "    Pasang Docker + image OPM, atau pakai --flow-cmd \"PERINTAH\".\n"
                       "    Untuk mencoba dulu tanpa Flow: tambahkan --mini (simulator mini Python, hasil perkiraan).")
    info = sh(["docker", "info"])
    if info.returncode:
        msg = (info.stderr or info.stdout).strip()
        if "permission denied" in msg.lower():
            raise LabError("Docker menolak akses (permission denied). Jalankan sekali:\n"
                           "    sudo usermod -aG docker $USER\n"
                           "lalu tutup semua terminal Ubuntu, jalankan 'wsl --shutdown' di PowerShell,\n"
                           "buka Ubuntu lagi, dan tes dengan:  docker info")
        raise LabError(f"Docker belum siap (daemon mati?). Coba: sudo service docker start\n{msg[-400:]}\n"
                       "Untuk mencoba dulu tanpa Flow: tambahkan --mini (simulator mini Python, hasil perkiraan).")
    if not image:
        local = sh(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"]).stdout.split()
        opm = [i for i in local if "opm" in i.lower() and "<none>" not in i]
        image = opm[0] if opm else DEFAULT_IMAGE
        if len(opm) > 1:
            print(f"Ada beberapa image OPM: {', '.join(opm)}. Dipakai {image} (ganti dengan --image).")
    return {"kind": "docker", "image": image, "desc": f"Docker: {image}"}


def run_flow(runner, folder, datafile, log_path, timeout):
    container = None
    if runner["kind"] == "docker":
        container = f"opmlab-{secrets.token_hex(4)}"
        cmd = ["docker", "run", "--rm", "--name", container]
        if hasattr(os, "getuid"):  # supaya file hasil bukan milik root
            cmd += ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
        cmd += ["-v", f"{folder.resolve()}:/work", "-w", "/work", runner["image"], "flow", datafile]
    else:
        cmd = runner["cmd"] + [datafile]
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
        log.flush()
        try:
            code = subprocess.run(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            if container:
                sh(["docker", "kill", container])
            raise LabError(f"Simulasi melewati batas waktu {timeout} detik.")
        except OSError as e:
            raise LabError(f"Gagal menjalankan Flow: {e}")
    stem = folder / Path(datafile).stem
    missing = [e for e in RESULT_EXT if ev.find(stem, e) is None]
    if code or missing:
        extra = f"; file tidak terbentuk: {', '.join(missing)}" if missing else ""
        raise LabError(f"Flow gagal (kode {code}{extra}). Lihat log di bawah atau di {log_path}")


# ----------------------------------------------------------------------------
# 3. Eksperimen
# ----------------------------------------------------------------------------
class Lab:
    def __init__(self, base, runner, timeout):
        self.base = Path(base).resolve()
        if self.base.suffix.upper() == ".DATA":
            self.base = self.base.with_suffix("")
        self.data = ev.find(self.base, "DATA")
        if self.data is None:
            raise LabError(f"File {self.base}.DATA tidak ditemukan.")
        self.case = self.base.name
        self.root = self.base.parent / "lab"
        self.runner, self.timeout = runner, timeout
        self.lock = threading.Lock()
        self.job = {"state": "idle", "message": "", "run": None}
        self.log_path = None
        self.cli = False  # mode baris perintah: pesan kemajuan dicetak ke terminal

    def info(self):
        text = load_deck(self.data)
        visc = viscosity_tokens(text)
        perm = []
        try:
            _, perm = scale_perm(text, 1.0, KDIRS["xyz"])
        except LabError:
            pass
        return {"case": self.case, "runner": self.runner["desc"], "dims": grid_dims(text),
                "wells": well_heads(text), "injectors": injector_info(text),
                "muo": visc[0][0] if visc else None, "muoSource": visc[0][2] if visc else None,
                "perm": perm}

    def runs(self):
        out = []
        for f in sorted(self.root.glob("*/params.json"), reverse=True):
            if (f.parent / "viewer.html").exists():
                try:
                    meta = json.loads(f.read_text())
                    out.append({"id": f.parent.name, "label": meta["label"], "notes": meta["notes"]})
                except (ValueError, KeyError, OSError):
                    pass
        return out

    def _set(self, **kw):
        with self.lock:
            self.job.update(kw)
        if self.cli and kw.get("message"):
            print("  " + kw["message"], flush=True)

    def status(self):
        with self.lock:
            job = dict(self.job)
        log = ""
        if self.log_path and self.log_path.exists():
            with open(self.log_path, "rb") as f:
                f.seek(max(0, self.log_path.stat().st_size - 6000))
                log = f.read().decode("utf-8", "replace")
        job["log"] = log
        return job

    def start(self, params):
        text = load_deck(self.data)
        new_text, notes, label = make_scenario(text, params)  # gagal cepat sebelum simulasi
        decks = {"A": (add_outputs(text)[0], text), "B": (add_outputs(new_text)[0], new_text)}  # (dengan tambahan, polos)
        added = add_outputs(text)[1]
        predict = bool(params.get("predict", True))
        with self.lock:
            if self.job["state"] == "running":
                raise LabError("Masih ada simulasi yang berjalan.")
            self.job = {"state": "running", "message": "Menyiapkan...", "run": None}
            self.log_path = None
        threading.Thread(target=self._work, args=(decks, added, notes, label, params, predict),
                         daemon=True).start()

    def _simulate(self, folder, deck, what):
        """Jalankan Flow. deck = (teks dengan keluaran tambahan, teks polos). Hasil: True kalau terpaksa memakai teks polos."""
        text, plain = deck
        folder.mkdir(parents=True, exist_ok=True)
        datafile = f"{self.case}.DATA"
        (folder / datafile).write_text(text, encoding="latin-1")
        self.log_path = folder / "flow.log"
        self._set(message=f"Menjalankan Flow: {what}...")
        t0 = time.time()
        try:
            run_flow(self.runner, folder, datafile, self.log_path, self.timeout)
            return False
        except LabError as e:
            # galat parse biasanya muncul cepat; kalau begitu coba lagi tanpa keluaran tambahan
            if plain == text or time.time() - t0 > 60 or "batas waktu" in str(e):
                raise
        self._set(message=f"Flow gagal cepat dengan keluaran tambahan, mencoba lagi tanpa itu: {what}...")
        first = folder / "flow-percobaan1.log"
        shutil.copyfile(self.log_path, first)
        for f in folder.glob(f"{self.case}.*"):
            if f.name != datafile:
                f.unlink()
        (folder / datafile).write_text(plain, encoding="latin-1")
        run_flow(self.runner, folder, datafile, self.log_path, self.timeout)
        return True

    def base_run(self, deck):
        """Skenario A (dasar): dijalankan sekali per isi .DATA + Flow, lalu disimpan (cache). Hasil: (folder, fallback)."""
        digest = hashlib.sha1((self.runner["desc"] + deck[0]).encode("latin-1", "replace")).hexdigest()[:10]
        base_dir = self.root / "_dasar" / digest
        if not (base_dir / "SELESAI").exists():
            fb = self._simulate(base_dir, deck, "skenario A (dasar, cukup sekali)")
            (base_dir / "SELESAI").touch()
            (base_dir / "keluaran.json").write_text(json.dumps({"fallback": fb}))
            return base_dir, fb
        self._set(message="Skenario A sudah pernah dijalankan; memakai hasil tersimpan.")
        try:
            return base_dir, bool(json.loads((base_dir / "keluaran.json").read_text())["fallback"])
        except (OSError, ValueError, KeyError):
            return base_dir, False

    def _work(self, decks, added, notes, label, params, predict):
        try:
            base_dir, fb_a = self.base_run(decks["A"])
            fallback = {"A": fb_a}
            stamp = time.strftime("%Y%m%d-%H%M%S")
            run_id, n = stamp, 1
            while (self.root / run_id).exists():
                n += 1
                run_id = f"{stamp}-{n}"
            folder = self.root / run_id
            fallback["B"] = self._simulate(folder, decks["B"], f"skenario B ({label})")
            self._set(message="Membuat viewer...")
            try:
                ev.make_viewer(base_dir / self.case, folder / self.case, out=folder / "viewer.html",
                               label_a="Dasar", label_b=label, predict=predict,
                               note=self.runner.get("note"))
            except SystemExit as e:  # export_viewer memakai sys.exit untuk pesan kesalahan
                raise LabError(str(e))
            (folder / "params.json").write_text(json.dumps(
                {"label": label, "notes": notes, "params": params,
                 "outputs_added": added, "outputs_fallback": fallback}, indent=2))
            msg = "Selesai."
            if any(fallback.values()):
                msg += (" Catatan: Flow menolak keluaran tambahan untuk skenario "
                        + " dan ".join(k for k, v in fallback.items() if v)
                        + ", jadi dijalankan tanpa itu; analisis memakai perkiraan.")
            self._set(state="done", message=msg, run=run_id)
        except LabError as e:
            self._set(state="error", message=str(e))
        except Exception as e:  # tampilkan di halaman, jangan biarkan status macet
            self._set(state="error", message=f"{type(e).__name__}: {e}")


# ----------------------------------------------------------------------------
# 4. Server lokal + halaman lab
# ----------------------------------------------------------------------------
FALLBACK_NOTE = "Flow menolak keluaran tambahan, jadi dijalankan tanpa itu; analisis memakai perkiraan."


def cli_fail(lab, e):
    msg = f"\n✗ {e}"
    if lab.log_path and lab.log_path.exists():
        tail = lab.log_path.read_text(errors="replace").splitlines()[-25:]
        msg += f"\n--- 25 baris terakhir {lab.log_path} ---\n" + "\n".join(tail)
    sys.exit(msg)


def cli_once(lab, note=None):
    """Jalankan skenario dasar (pakai cache) dan buat lab/dasar_viewer.html."""
    text = load_deck(lab.data)
    base_dir, fb = lab.base_run((add_outputs(text)[0], text))
    out = lab.root / "dasar_viewer.html"
    ev.make_viewer(base_dir / lab.case, out=out, label_a="Dasar", note=note or lab.runner.get("note") or (FALLBACK_NOTE if fb else None))
    print(f"Hasil Flow: {base_dir}")
    if fb:
        print("Catatan: " + FALLBACK_NOTE)
    return out


SAMPLES = [  # (nama file, parameter B, judul, apa yang dipelajari)
    ("perm_x2", {"kperm": 2, "kdirs": "xyz"}, "Permeabilitas ×2",
     "Batuan lebih mudah dialiri. Tebak dulu: air tembus lebih cepat atau lebih lambat? Bandingkan juga tekanan di sekitar sumur."),
    ("injeksi_x0.5", {"qinj": 0.5}, "Laju injeksi ×0,5",
     "Air yang disuntikkan lebih sedikit. Perhatikan VRR dan tekanan rata-rata: apakah injeksi masih menggantikan fluida yang diproduksi?"),
    ("visko_x3", {"muo": 3}, "Viskositas minyak ×3",
     "Minyak lebih kental, jadi air lebih mudah menyalip minyak (rasio mobilitas naik). Tebak: air tembus lebih cepat atau lebih lambat? Lalu bandingkan faktor perolehannya."),
]


def cli_samples(lab, folder, note=None):
    """Jalankan dasar + variasi SAMPLES, tulis viewer dan index.html ke folder contoh."""
    note = note or lab.runner.get("note")
    folder.mkdir(parents=True, exist_ok=True)
    text = load_deck(lab.data)
    base_dir, fb = lab.base_run((add_outputs(text)[0], text))
    fbs = {"Dasar": fb}
    ev.make_viewer(base_dir / lab.case, out=folder / "dasar.html", label_a="Dasar", note=note)
    cards = [("dasar.html", "Dasar", "Model awal: satu injektor dan satu produser. Mulai di sini: tekan Play dan ikuti front air.")]
    for name, params, title, learn in SAMPLES:
        try:
            new_text, notes, label = make_scenario(text, params)
        except LabError as e:
            print(f"  Variasi {title} dilewati: {e}")
            continue
        run_dir = lab.root / "_contoh" / name
        fbs[title] = lab._simulate(run_dir, (add_outputs(new_text)[0], new_text), f"contoh {title}")
        ev.make_viewer(base_dir / lab.case, run_dir / lab.case, out=folder / f"dasar_vs_{name}.html",
                       label_a="Dasar", label_b=label, predict=True, note=note)
        cards.append((f"dasar_vs_{name}.html", f"Dasar vs {title}", learn + " (mode tebak aktif)"))
    if any(fbs.values()):
        print("Catatan: " + FALLBACK_NOTE + " (" + ", ".join(k for k, v in fbs.items() if v) + ")")
    esc = lambda x: x.replace("&", "&amp;").replace("<", "&lt;")
    items = "".join(f'<a class="card" href="{f}"><b>{esc(t)}</b><span>{esc(d)}</span></a>' for f, t, d in cards)
    (folder / "index.html").write_text(SAMPLE_INDEX.replace("__NOTE__", f'<p class="note">{esc(note)}</p>' if note else "")
                                       .replace("__CASE__", esc(lab.case)).replace("__ITEMS__", items), encoding="utf-8")
    return folder / "index.html"


SAMPLE_INDEX = """<!doctype html><html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light dark">
<title>Contoh viewer reservoir</title><style>
:root{--bg:#eef1f6;--card:#fff;--fg:#1c1c1e;--sec:#5b5b63;--blue:#0060df;--warn:#b25000}
@media (prefers-color-scheme:dark){:root{--bg:#0b0e13;--card:#1c1c1e;--fg:#fff;--sec:#b3b3bb;--blue:#4da3ff;--warn:#ffb340}}
body{margin:0;padding:24px 16px;background:var(--bg);color:var(--fg);font:16px/1.5 -apple-system,"Segoe UI",system-ui,sans-serif}
main{max-width:620px;margin:0 auto}h1{font-size:28px;margin:0 0 4px;letter-spacing:-.02em}
p{color:var(--sec)}.note{color:var(--warn);font-weight:600}
.card{display:block;background:var(--card);border-radius:18px;padding:16px 18px;margin:10px 0;text-decoration:none;color:inherit}
.card:focus-visible{outline:3px solid var(--blue)}.card b{display:block;color:var(--blue);font-size:18px}.card span{color:var(--sec);font-size:15px}
</style></head><body><main><h1>Contoh: __CASE__</h1>
<p>Hasil yang sudah jadi, bisa dibuka tanpa menjalankan Flow. Urutan yang disarankan: dasar dulu, lalu perbandingannya.</p>
__NOTE____ITEMS__
<p style="font-size:14px">Buat eksperimenmu sendiri: <code>./run.sh lab</code></p></main></body></html>"""


def make_handler(lab, token, port):
    allowed_hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype="application/json"):
            if not isinstance(body, bytes):
                body = (json.dumps(body) if ctype == "application/json" else body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def host_ok(self):  # cegah situs lain menjangkau server ini (DNS rebinding)
            if self.headers.get("Host") in allowed_hosts:
                return True
            self.send(403, {"error": "Host ditolak"})
            return False

        def do_GET(self):
            if not self.host_ok():
                return
            path = self.path.split("?")[0]
            try:
                if path == "/":
                    return self.send(200, PAGE.replace("__TOKEN__", token), "text/html")
                if path == "/api/info":
                    return self.send(200, lab.info())
                if path == "/api/job":
                    return self.send(200, lab.status())
                if path == "/api/runs":
                    return self.send(200, lab.runs())
                m = re.fullmatch(r"/viewer/(\d{8}-\d{6}(?:-\d+)?)", path)
                if m and (lab.root / m.group(1) / "viewer.html").is_file():
                    return self.send(200, (lab.root / m.group(1) / "viewer.html").read_bytes(), "text/html")
                self.send(404, {"error": "Tidak ditemukan"})
            except LabError as e:
                self.send(400, {"error": str(e)})

        def do_POST(self):
            if not self.host_ok():
                return
            if self.path != "/api/run":
                return self.send(404, {"error": "Tidak ditemukan"})
            if not secrets.compare_digest(self.headers.get("X-Lab-Token", "").encode(), token.encode()):
                return self.send(403, {"error": "Token salah. Muat ulang halaman."})
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 20000:
                    raise LabError("Permintaan tidak valid.")
                lab.start(json.loads(self.rfile.read(length)))
                self.send(200, {"ok": True})
            except (LabError, ValueError) as e:
                self.send(400, {"error": str(e)})

    return Handler


PAGE = r"""<!doctype html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Lab Reservoir</title>
<style>
:root { --bg:#eef1f6; --card:#fff; --fg:#1c1c1e; --sec:#6b6b73; --fill:rgba(120,120,128,.13); --blue:#007aff; --red:#d70015; }
@media (prefers-color-scheme: dark) { :root { --bg:#0b0e13; --card:#1c1c1e; --fg:#fff; --sec:#a1a1aa; --fill:rgba(118,118,128,.26); --blue:#0a84ff; --red:#ff6961; } }
* { box-sizing:border-box; }
body { margin:0; padding:20px 16px 40px; background:var(--bg); color:var(--fg); font:15px/1.45 -apple-system,"Segoe UI",system-ui,Roboto,sans-serif; }
main { max-width:640px; margin:0 auto; }
h1 { margin:0; font-size:28px; letter-spacing:-.02em; }
h2 { font-size:13px; color:var(--sec); text-transform:uppercase; letter-spacing:.03em; margin:22px 4px 6px; }
.sub { color:var(--sec); font-size:13px; overflow-wrap:anywhere; }
.card { background:var(--card); border-radius:18px; padding:14px 16px; margin-bottom:8px; }
.head { display:flex; justify-content:space-between; gap:10px; font-weight:600; }
.head span + span { font-variant-numeric:tabular-nums; color:var(--blue); }
input[type=range] { width:100%; accent-color:var(--blue); margin:10px 0 4px; }
select, input[type=number] { font:inherit; color:var(--fg); background:var(--fill); border:0; border-radius:9px; padding:6px 10px; }
input[type=number] { width:70px; }
option { background:var(--card); }
.well { display:flex; align-items:center; gap:10px; flex-wrap:wrap; padding:5px 0; }
.well b { min-width:90px; }
button { font:inherit; font-weight:600; border:0; border-radius:13px; padding:12px 18px; background:var(--fill); color:var(--fg); cursor:pointer; }
button.primary { background:var(--blue); color:#fff; width:100%; margin-top:10px; }
button:disabled { opacity:.45; cursor:default; }
label.chk { display:flex; gap:8px; align-items:center; margin:14px 4px 0; }
pre { background:var(--fill); border-radius:12px; padding:10px; font-size:12px; max-height:220px; overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; }
#msg { white-space:pre-wrap; font-weight:600; }
#msg.err { color:var(--red); }
a { color:var(--blue); font-weight:600; text-decoration:none; }
.hidden { display:none !important; }
</style></head>
<body><main>
<h1>Lab Reservoir</h1>
<div class="sub" id="meta">Memuat...</div>
<div class="sub" style="margin-top:4px">Salinan .DATA diberi INIT dan keyword SUMMARY tambahan (FOIP, FVIR, FVPR, dst.) agar viewer bisa menghitung faktor perolehan, sapuan, dan VRR. File aslimu tidak berubah. Pertama kali dijalankan, skenario A diulang sekali karena keluarannya berubah.</div>

<h2>Ubah parameter (skenario B)</h2>
<div id="sliders"></div>
<div class="card" id="wellcard"><div class="head"><span>Posisi sumur (i, j)</span></div><div id="wells"></div></div>
<label class="chk"><input type="checkbox" id="predict" checked> Mode tebak: prediksi breakthrough sebelum hasil dibuka</label>
<button class="primary" id="run" disabled>Jalankan simulasi</button>
<button id="reset" style="width:100%;margin-top:8px">Kembalikan ke dasar</button>

<div id="jobbox" class="card hidden" style="margin-top:12px">
  <div id="msg"></div>
  <p id="open" class="hidden"><a id="openlink" target="_blank" rel="noopener">Buka viewer A/B &rarr;</a></p>
  <details id="logbox"><summary class="sub">Log Flow</summary><pre id="log"></pre></details>
</div>

<h2>Eksperimen tersimpan</h2>
<div id="runs"></div>
</main>
<script>
const TOKEN = '__TOKEN__';
const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const show = v => Number(v.toPrecision(4)).toLocaleString('id-ID', { maximumFractionDigits: 4 });
let info, timer;
const sliders = {};

// slider memakai skala logaritma supaya x0,5 dan x2 sama jauhnya dari x1
function addSlider(key, title, lo, hi, describe, extra) {
  const steps = [lo, 0.1, 0.2, 0.25, 0.33, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3, 4, 5, 8, 10].filter((v, i, a) => v >= lo && v <= hi && a.indexOf(v) === i).sort((a, b) => a - b);
  const out = el('span'), note = el('div', { className: 'sub' });
  const input = el('input', { type: 'range', min: 0, max: steps.length - 1, step: 1, value: steps.indexOf(1) });
  input.setAttribute('aria-label', title);
  const update = () => { const v = steps[+input.value]; out.textContent = '×' + show(v); note.textContent = describe(v); };
  input.oninput = update;
  $('sliders').append(el('div', { className: 'card' }, el('div', { className: 'head' }, el('span', { textContent: title }), out), input, note, ...(extra ? [extra] : [])));
  sliders[key] = { value: () => steps[+input.value], reset: () => { input.value = steps.indexOf(1); update(); } };
  update();
}

async function api(path, options) {
  const r = await fetch(path, options), j = await r.json();
  if (!r.ok) throw new Error(j.error || r.status);
  return j;
}
function message(text, isError) {
  $('jobbox').classList.remove('hidden'); $('msg').textContent = text; $('msg').className = isError ? 'err' : '';
}

async function loadRuns() {
  const runs = await api('/api/runs');
  $('runs').replaceChildren(...(runs.length ? runs.map(r => el('div', { className: 'card' },
    el('a', { href: '/viewer/' + r.id, target: '_blank', rel: 'noopener', textContent: r.label }),
    el('div', { className: 'sub', textContent: `${r.id} · ${r.notes.join(' · ')}` })))
    : [el('div', { className: 'sub', textContent: 'Belum ada.' })]));
}

async function poll() {
  clearTimeout(timer);
  let j;
  try { j = await api('/api/job'); } catch { message('Server lab tidak merespons.', true); timer = setTimeout(poll, 3000); return; }
  if (j.state === 'idle') return;
  message(j.message, j.state === 'error');
  $('log').textContent = j.log || '';
  $('run').disabled = j.state === 'running';
  $('open').classList.toggle('hidden', j.state !== 'done');
  if (j.state === 'error') $('logbox').open = !!j.log;
  if (j.state === 'done') { $('openlink').href = '/viewer/' + j.run; loadRuns(); }
  if (j.state === 'running') timer = setTimeout(poll, 1000);
}

async function init() {
  info = await api('/api/info');
  $('meta').textContent = `${info.case} · grid ${info.dims.join(' × ')} · ${info.runner}`;
  if (info.perm.length) {
    const dirs = el('select', {}, el('option', { value: 'xyz', textContent: 'Semua arah (X, Y, Z)' }),
      el('option', { value: 'xy', textContent: 'Horizontal saja (X, Y)' }), el('option', { value: 'x', textContent: 'PERMX saja' }));
    dirs.setAttribute('aria-label', 'Arah permeabilitas');
    sliders.kdirs = { value: () => dirs.value, reset: () => { dirs.value = 'xyz'; } };
    addSlider('kperm', 'Permeabilitas', 0.1, 10, () => `Pengali untuk array yang ada: ${info.perm.join(', ')}`, dirs);
  }
  const inj = info.injectors.filter(w => w.rate != null);
  if (inj.length) addSlider('qinj', 'Laju injeksi air', 0.25, 4, v => inj.map(w =>
    `${w.name}: ${show(w.rate)} → ${show(w.rate * v)} (satuan .DATA), kontrol ${w.mode}` +
    (w.mode !== 'RATE' && w.mode !== 'RESV' ? ' · bukan kontrol laju, efeknya mungkin tidak ada' : '') +
    (w.bhp ? `, batas BHP ${show(w.bhp)}` : '')).join('; ') + '. Kalau BHP mencapai batas, laju target tidak tercapai.');
  if (info.muo != null) addSlider('muo', 'Viskositas minyak', 0.25, 10, v => `Nilai pertama ${info.muoSource}: ${show(info.muo)} → ${show(info.muo * v)} cP. Semua baris tabel dikalikan.`);
  const names = Object.keys(info.wells);
  if (!names.length) $('wellcard').classList.add('hidden');
  for (const n of names) {
    const w = info.wells[n];
    const mk = (axis, max) => { const e = el('input', { type: 'number', min: 1, max, step: 1, value: w[axis] }); e.setAttribute('aria-label', `${n} ${axis}`); return e; };
    const i = mk('i', info.dims[0]), j = mk('j', info.dims[1]);
    $('wells').append(el('div', { className: 'well' }, el('b', { textContent: n }), el('span', { textContent: 'i' }), i, el('span', { textContent: 'j' }), j));
    sliders['well:' + n] = { value: () => [Number(i.value), Number(j.value)], reset: () => { i.value = w.i; j.value = w.j; } };
  }
  $('run').disabled = false;
}

$('reset').onclick = () => Object.values(sliders).forEach(s => s.reset());
$('run').onclick = async () => {
  const body = { wells: {}, predict: $('predict').checked };
  for (const [k, s] of Object.entries(sliders)) k.startsWith('well:') ? body.wells[k.slice(5)] = s.value() : body[k] = s.value();
  $('run').disabled = true; $('open').classList.add('hidden'); $('log').textContent = '';
  try {
    await api('/api/run', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Lab-Token': TOKEN }, body: JSON.stringify(body) });
    poll();
  } catch (e) { message(e.message, true); $('run').disabled = false; }
};
init().then(poll).catch(e => { $('meta').textContent = ''; message(e.message, true); });
loadRuns();
</script>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser(description="Lab eksperimen reservoir (OPM Flow) di browser.")
    ap.add_argument("base", help="nama dasar kasus, mis. WATERFLOOD")
    ap.add_argument("--image", help="image Docker OPM Flow")
    ap.add_argument("--flow-cmd", help="perintah Flow sendiri (nama file .DATA ditambahkan di belakang)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--mini", action="store_true", help="pakai simulator mini Python (minisim.py) alih-alih OPM Flow")
    ap.add_argument("--cek", action="store_true", help="periksa .DATA dan Flow, lalu keluar")
    ap.add_argument("--sekali", action="store_true", help="jalankan skenario dasar, buat lab/dasar_viewer.html, lalu keluar")
    ap.add_argument("--buat-contoh", nargs="?", const="contoh", metavar="FOLDER", help="dasar + 2 variasi ke folder contoh, lalu keluar")
    ap.add_argument("--catatan", help="catatan yang ditampilkan di viewer (mis. untuk hasil tiruan)")
    a = ap.parse_args()
    try:
        lab = Lab(a.base, detect_runner(a.flow_cmd, a.image, a.mini), a.timeout)
        meta = lab.info()  # periksa .DATA sejak awal
    except LabError as e:
        sys.exit(f"✗ {e}")
    if a.cek or a.sekali or a.buat_contoh:
        lab.cli = True
        print(f"Kasus   : {meta['case']} · grid {' x '.join(map(str, meta['dims']))} · sumur {', '.join(meta['wells']) or '-'}")
        print(f"Flow    : {lab.runner['desc']}")
        try:
            if a.sekali:
                print(f"Viewer  : {cli_once(lab, a.catatan)}")
            elif a.buat_contoh:
                print(f"Contoh  : {cli_samples(lab, lab.base.parent / a.buat_contoh, a.catatan)}")
        except LabError as e:
            cli_fail(lab, e)
        except SystemExit as e:  # export_viewer memakai sys.exit untuk pesan kesalahan
            cli_fail(lab, e.code)
        return
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(lab, secrets.token_urlsafe(24), a.port))
    except OSError as e:
        sys.exit(f"Port {a.port} tidak bisa dipakai ({e}). Coba --port 8766")
    url = f"http://localhost:{a.port}"
    print(f"Lab siap: {url}\nFlow    : {lab.runner['desc']}\nHasil   : {lab.root}\nCtrl+C untuk berhenti.")
    if not a.no_browser:
        opener = shutil.which("explorer.exe") or shutil.which("xdg-open")  # explorer.exe = WSL
        if opener:
            subprocess.Popen([opener, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nLab ditutup.")


if __name__ == "__main__":
    main()
