#### Tata cara penggunaan
1. jalankan `pip install -r requirements.txt`
2. Jalankan `python SongApiV3.py`

#### Deteksi lirik (opsional)
Tanpa langkah ini fingerprint tetap berjalan, hanya deteksi lirik dan "Remove dialogue" yang tidak aktif.
1. Jalankan `pip install -r requirements-lyrics.txt` (unduhan sekitar 3,5 GB untuk versi GPU NVIDIA)
2. Jalankan ulang `python SongApiV3.py`

Pemakaian pertama mengunduh model secara otomatis: Whisper small (±0,5 GB) dan model pembuang dialog (54 MB).

Server tanpa GPU NVIDIA: pasang PyTorch versi CPU dulu, lihat catatan di `requirements-lyrics.txt`.

#### Pengaturan
Semua pengaturan ada di `.env`; lihat `.env.example` untuk daftar lengkap dan nilai bawaannya.
- `API_HOST` / `API_PORT`: bawaan `127.0.0.1:5000`, jadi API hanya bisa dipanggil dari server itu sendiri. API tidak memakai kata sandi, jadi jangan buka port ini ke luar.
- `FINGERPRINT_PROCESSES`: jumlah proses fingerprint per video (bawaan 4). Jumlah queue worker dikali angka ini sebaiknya tidak melebihi jumlah vCPU.
- `MAX_AUDIO_MB`: ukuran audio terbesar yang diterima (bawaan 500 MB, sekitar 6 jam).
- `LYRICS_DEVICE` (auto/cuda/cpu), `LYRICS_MODEL` (bawaan small), `LYRICS_CPU_THREADS` (bawaan 4).

Jalankan API sebagai satu proses saja (`python SongApiV3.py`), bukan beberapa worker Gunicorn: setiap proses memuat model Whisper sendiri.
