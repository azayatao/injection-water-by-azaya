#!/usr/bin/env bash
# run.sh - satu perintah untuk viewer dan lab reservoir. Jalankan di Ubuntu (WSL), di folder proyek.
#
#   ./run.sh                 cek lingkungan, jalankan Flow untuk WATERFLOOD (sekali, lalu disimpan),
#                            buat viewer, dan buka di browser
#   ./run.sh contoh          buka contoh yang sudah jadi (tanpa Flow)
#   ./run.sh lab             buka lab eksperimen di browser (http://localhost:8765)
#   ./run.sh viewer [NAMA]   buat viewer dari hasil simulasi yang sudah ada (bawaan: WATERFLOOD)
#   ./run.sh buat-contoh     jalankan Flow untuk dasar + 2 variasi, simpan di folder contoh/
#   ./run.sh cek             hanya memeriksa lingkungan
#   ./run.sh unduh-three     unduh three.js ke vendor/ supaya viewer jalan tanpa internet
#
#   ./run.sh --mini          seperti ./run.sh, tapi memakai simulator mini Python (tanpa Flow/Docker;
#                            hasil perkiraan untuk belajar). Juga bisa: ./run.sh lab --mini
# Ganti kasus: KASUS=NAMA ./run.sh     Opsi lain diteruskan ke lab.py, mis.: ./run.sh --image NAMA_IMAGE
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1
KASUS="${KASUS:-WATERFLOOD}"
PROYEK_DISTRO="Ubuntu-24.04"
THREE_URL="https://unpkg.com/three@0.160.0"

hijau()  { printf '\033[32m%s\033[0m\n' "$*"; }
kuning() { printf '\033[33m%s\033[0m\n' "$*"; }
gagal()  { printf '\033[31m✗ %s\033[0m\n' "$1"; shift; for l in "$@"; do echo "    $l"; done; exit 1; }

cek_distro() {
  if [ -n "${WSL_DISTRO_NAME:-}" ] && [ "$WSL_DISTRO_NAME" != "$PROYEK_DISTRO" ] && [ -z "${BOLEH_DISTRO_LAIN:-}" ]; then
    gagal "Kamu sedang di distro '$WSL_DISTRO_NAME', bukan $PROYEK_DISTRO." \
      "Proyek, Docker, dan numpy ada di $PROYEK_DISTRO. Ketik 'exit', lalu di PowerShell:" \
      "    wsl -d $PROYEK_DISTRO" \
      "    cd ~/proyek && ./run.sh" \
      "(Kalau memang sengaja memakai distro ini: BOLEH_DISTRO_LAIN=1 ./run.sh)"
  fi
  hijau "✓ distro: ${WSL_DISTRO_NAME:-(bukan WSL)} · folder: $PWD"
}

cek_python() {
  command -v python3 >/dev/null || gagal "python3 tidak ditemukan." "sudo apt update && sudo apt install -y python3"
  python3 -c "import numpy" 2>/dev/null || gagal "numpy belum terpasang di distro ini." \
    "sudo apt install -y python3-numpy" "(pakai apt, bukan pip; pip diblokir di Ubuntu 24.04)"
  for f in export_viewer.py lab.py; do
    [ -f "$f" ] || gagal "$f tidak ada di $PWD." "Taruh run.sh satu folder dengan export_viewer.py dan lab.py."
  done
  hijau "✓ python3 + numpy $(python3 -c 'import numpy; print(numpy.__version__)')"
}

ada_three() { [ -s vendor/three.module.min.js ] && grep -q OrbitControls vendor/OrbitControls.js 2>/dev/null; }

unduh_three() {
  mkdir -p vendor
  ambil() {
    if command -v curl >/dev/null; then curl -fsSL --max-time 90 -o "$2.tmp" "$1"
    elif command -v wget >/dev/null; then wget -q -T 90 -O "$2.tmp" "$1"
    else return 1; fi && mv "$2.tmp" "$2"
  }
  if ambil "$THREE_URL/build/three.module.min.js" vendor/three.module.min.js &&
     ambil "$THREE_URL/examples/jsm/controls/OrbitControls.js" vendor/OrbitControls.js && ada_three; then
    hijau "✓ three.js 0.160.0 tersimpan di vendor/ ($(du -ch vendor/*.js | tail -1 | cut -f1)); viewer baru jalan tanpa internet"
    # viewer yang sudah ada (contoh, lab) ikut disisipi
    shopt -s nullglob; local lama=(contoh/*.html lab/*.html lab/*/viewer.html); shopt -u nullglob
    [ ${#lama[@]} -gt 0 ] && python3 export_viewer.py --sisip-three "${lama[@]}"
  else
    rm -f vendor/*.tmp
    kuning "! three.js gagal diunduh (tidak ada internet?). Viewer tetap bisa dibuat, tapi butuh internet saat dibuka."
    return 1
  fi
}

cek_three() {
  if ada_three; then hijau "✓ three.js offline: vendor/"; else kuning "… three.js belum ada di vendor/, mencoba mengunduh"; unduh_three; fi
}

buka() {
  local f="$1" win=""
  command -v wslpath >/dev/null && win="$(wslpath -w "$f" 2>/dev/null)"
  if command -v wslview >/dev/null; then wslview "$f" >/dev/null 2>&1 &
  elif command -v explorer.exe >/dev/null && [ -n "$win" ]; then explorer.exe "$win" >/dev/null 2>&1
  elif command -v xdg-open >/dev/null; then xdg-open "$f" >/dev/null 2>&1 &
  fi
  echo "Kalau browser tidak terbuka sendiri, buka file ini:"
  echo "    ${win:-$(readlink -f "$f")}"
}

perlu_data() {
  [ -f "$KASUS.DATA" ] || gagal "$KASUS.DATA tidak ada di $PWD." "Cek nama kasus (KASUS=NAMA ./run.sh), atau coba contoh dulu: ./run.sh contoh"
}

cmd="${1:-semua}"; [ $# -gt 0 ] && shift
case "$cmd" in
  -h|--help|bantuan)
    awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0" ;;
  cek)
    cek_distro; cek_python
    if ada_three; then hijau "✓ three.js offline: vendor/"; else kuning "! three.js belum di vendor/ (jalankan: ./run.sh unduh-three)"; fi
    perlu_data
    python3 lab.py "$KASUS" --cek "$@" || exit 1
    hijau "Semua siap. Jalankan: ./run.sh" ;;
  unduh-three|--unduh-three)
    unduh_three ;;
  contoh)
    if [ -f contoh/index.html ]; then buka contoh/index.html
    else gagal "Folder contoh/ belum ada." "Salin folder contoh dari paket, atau buat dengan Flow: ./run.sh buat-contoh"; fi ;;
  buat-contoh)
    cek_distro; cek_python; cek_three; perlu_data
    python3 lab.py "$KASUS" --buat-contoh contoh "$@" || exit 1
    buka contoh/index.html ;;
  lab)
    cek_distro; cek_python; cek_three; perlu_data
    exec python3 lab.py "$KASUS" "$@" ;;
  viewer)
    cek_python; cek_three
    base="${1:-$KASUS}"; [ $# -gt 0 ] && shift
    out="$(python3 export_viewer.py "$base" "$@" | tee /dev/stderr | sed -n 's/^Viewer: \(.*\.html\).*/\1/p')"
    [ -n "$out" ] || exit 1
    buka "$out" ;;
  semua|-*)
    [ "$cmd" = "semua" ] || set -- "$cmd" "$@"   # ./run.sh --image X  ->  opsi untuk lab.py
    cek_distro; cek_python; cek_three; perlu_data
    echo "Menjalankan simulasi (pertama kali bisa beberapa menit; berikutnya memakai hasil tersimpan)..."
    python3 lab.py "$KASUS" --sekali "$@" || exit 1
    buka lab/dasar_viewer.html
    echo "Langkah berikutnya: ./run.sh lab  (ubah parameter dan bandingkan A vs B)" ;;
  *)
    gagal "Perintah '$cmd' tidak dikenal." "Lihat daftar perintah: ./run.sh --help" ;;
esac
