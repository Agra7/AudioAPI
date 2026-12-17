#### Tata cara penggunaan
1. jalankan `pip install -r requirements.txt`
2. Jalankan `python SongApiV3.py`

#### Deteksi lirik (opsional)
Tanpa langkah ini fingerprint tetap berjalan, hanya deteksi lirik yang tidak aktif.
1. Jalankan `pip install -r requirements-lyrics.txt` (unduhan sekitar 3,5 GB untuk versi GPU NVIDIA)
2. Jalankan ulang `python SongApiV3.py`

Pemakaian pertama mengunduh model Whisper small secara otomatis (±0,5 GB).

Pengaturan opsional di `.env`: `LYRICS_DEVICE` (auto/cuda/cpu), `LYRICS_MODEL` (default small), `LYRICS_CPU_THREADS` (default 4).
