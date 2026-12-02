Alat uji (hanya untuk pengembangan; tidak dipakai pengguna akhir). Semua TIRUAN:
lulus di sini tidak menjamin OPM Flow dan three.js asli berperilaku sama.

- mockflow.py        : Flow TIRUAN (medan buatan, bukan fisika). MOCK_NOFV=1 / MOCK_FAILFV=1 menguji jalur cadangan.
- three_mock.js, orbit_mock.js : three.js TIRUAN (indeks, drawRange, raycast) untuk Playwright.
- cekjs.py           : python3 cekjs.py ..            -> node --check skrip modul viewer
- buat_fixture.py    : python3 buat_fixture.py .. ../WATERFLOOD.DATA   -> data uji di /home/claude/test
- ui_test.py         : python3 ui_test.py ..          -> ~70 uji antarmuka (butuh fixture di atas)
- smoke_contoh.py    : uji contoh/ (tanpa galat JS, RF akhir = numpy, mode tebak terkunci)
- lab_test.py        : uji panel Lab konsep (angka Buckley-Leverett = numpy, terkunci tidak membocorkan angka simulasi)
- md_test.py         : uji ekspor catatan .md (ditolak saat terkunci, isi tabel/tebakan/catatan)
- perf.py            : python3 perf.py .. 25x25x10 50x50x20 100x100x50   -> ukur performa (grid tiruan)
Butuh: python3, numpy, playwright + chromium, node. Jalur /home/claude/... di beberapa skrip perlu disesuaikan.
