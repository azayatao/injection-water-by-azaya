# Injection Water by Azaya

Viewer dan lab interaktif untuk belajar waterflooding minyak-air dari hasil OPM Flow. Proyek ini membantu menjelajahi model reservoir 3D, perubahan saturasi terhadap waktu, kurva produksi, dan pengaruh perubahan parameter injeksi pada skenario pembanding.

- **Penulis:** Azayatao
- **Tujuan:** edukasi dan eksperimen; bukan alat desain atau prediksi reservoir lapangan.

## Mulai cepat (Ubuntu-24.04 di WSL)

```bash
cd ~/proyek
chmod +x run.sh
./run.sh unduh-three              # sekali saja: three.js ke vendor/, viewer jadi jalan tanpa internet
./run.sh                          # cek lingkungan, jalankan Flow untuk WATERFLOOD, buka viewer
./run.sh lab                      # lab A/B di browser (http://localhost:8765)
./run.sh --help                   # semua perintah
```

Belum punya Docker/Flow? Tambahkan `--mini` (`./run.sh --mini`, `./run.sh lab --mini`). Ini memakai `minisim.py`, simulator mini dua fasa di Python. Polanya masuk akal secara fisika, tetapi hasilnya tidak sama dengan OPM Flow dan viewer menandainya sebagai hasil perkiraan.

Untuk membuat contoh pembanding mandiri tanpa OPM Flow, jalankan `./run.sh buat-contoh --mini`, lalu `./run.sh contoh`. Viewer dibuat sebagai HTML tunggal dan hasil kerja disimpan di `lab/` atau `contoh/`.

## Isi

| File | Fungsi |
|---|---|
| `WATERFLOOD.DATA` | deck contoh edukasi: grid 10 × 10 × 3, satu injektor air dan satu produser |
| `run.sh` | pemeriksaan lingkungan, unduhan Three.js opsional, simulasi, pembuatan viewer, dan pembukaan browser |
| `export_viewer.py` | membaca berkas hasil Eclipse/OPM Flow dan mengekspor viewer 3D interaktif HTML tunggal |
| `lab.py` | membuat dan menjalankan skenario A/B, membuka lab di browser, mengekspor contoh, dan menghitung ringkasan |
| `minisim.py` | simulator mini minyak-air untuk belajar saat OPM Flow/Docker tidak tersedia |
| `alat-uji/` | fixture dan tes pengembangan dengan Flow/Three.js tiruan; bukan jaminan hasil OPM Flow asli |

## Fungsi utama

### Viewer reservoir

- Model grid 3D dengan pemilihan properti seperti tekanan, saturasi air/minyak, dan perubahan dari kondisi awal.
- Slider waktu dan kontrol putar/jeda untuk mengikuti front air.
- Kurva produksi, peta kontur 2D, penampang, serta filter ambang.
- Ringkasan faktor perolehan (RF), efisiensi sapuan, rasio penggantian volume (VRR), dan breakthrough; panel belajar memberi konteks saat data untuk hitungan belum tersedia.
- Mode Sederhana untuk pengenalan dan mode Lengkap untuk properti, grafik, analisis, serta filter lebih lanjut.
- Tur singkat, glosarium istilah (water cut, breakthrough, VRR, ΔSw, RF, dan sapuan), serta panel belajar berlapis. Mode tebak dapat menyembunyikan angka sampai jawaban dibuka.
- Lab konsep untuk kurva permeabilitas relatif (termasuk Corey), aliran fraksional/Buckley–Leverett, dan PVT dari tabel deck.
- Catatan eksperimen A/B dapat diekspor sebagai Markdown untuk Obsidian.

### Lab eksperimen A/B

Ubah permeabilitas, laju injeksi, atau viskositas minyak untuk membandingkan skenario dasar dengan skenario variasi. Lab membuat salinan deck untuk simulasi dan menyimpan hasil di `lab/`; deck sumber tidak diubah. OPM Flow dapat dijalankan lokal atau melalui Docker. Bendera `--cek`, `--sekali`, `--buat-contoh`, dan `--mini` mengatur pemeriksaan, simulasi sekali, pembuatan contoh, atau penggunaan simulator mini.

### Simulator mini

`minisim.py` menerapkan model dua fasa minyak-air sederhana: tekanan IMPES, saturasi eksplisit upwind, gravitasi, sumur Peaceman, dan tabel PVT/rel-perm dari deck. Batasnya: tanpa gas, sumur horizontal/miring, atau grid di atas 20.000 sel; hasilnya bersifat edukatif dan tidak identik dengan OPM Flow.

## Persyaratan

- Ubuntu 24.04 di WSL (sesuai konfigurasi bawaan `run.sh`), Python 3, dan NumPy.
- OPM Flow lokal atau Docker untuk menjalankan Flow penuh.
- Three.js 0.160.0 diunduh oleh `./run.sh unduh-three` untuk viewer offline; tanpa salinan lokal, viewer dapat memuatnya dari internet.
- Browser modern untuk membuka viewer dan lab.

## Ukuran file
- three.js 0.160.0 tersisip sekitar 0,9 MB per viewer (base64), jadi viewer tidak butuh internet.
- Data grid disimpan biner (Uint16 terkuantisasi, galat ≤ rentang/131 068). Untuk grid besar, pakai `python3 export_viewer.py KASUS --setiap 5` supaya langkah waktunya lebih sedikit.

## Berkas yang tidak masuk repo

Hasil simulasi biner, viewer hasil ekspor, folder cadangan, cache Python, serta Three.js yang diunduh dikecualikan melalui `.gitignore`. Buat ulang hasil tersebut secara lokal dari `WATERFLOOD.DATA` atau deck milikmu.

## Kredit dan lisensi

Hak cipta kode proyek: **Azayatao**. Kode proyek dilisensikan dengan MIT; lihat [LICENSE](./LICENSE). Three.js/OrbitControls yang diunduh atau disisipkan ke viewer memiliki lisensi pihak ketiga tersendiri; lihat [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
