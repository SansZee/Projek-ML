# Panduan Deploy & Menjalankan Emotion Lens Web

Panduan ringkas ini menjelaskan cara menjalankan aplikasi web **Emotion Lens** dari repositori GitHub di komputer lokal. Karena hasil build frontend sudah tersedia di `webapp/static/`, **Node.js tidak wajib** kecuali Anda ingin mengubah atau membuild ulang tampilan UI.

## 1. Prasyarat

Pastikan alat berikut sudah terpasang dan tersedia di `PATH`:

- **Git** — untuk meng-clone repositori.
- **`uv`** — pengelola environment & dependency Python (`>=3.11,<3.13`, otomatis mengunduh Python jika belum ada).
- **`ffmpeg`** — wajib untuk memotong audio WAV `16 kHz` dan mengekstrak `16` frame wajah.
- **Node.js >= 20** *(opsional)* — hanya dibutuhkan jika ingin menjalankan `npm start` atau `npm run dev`.

## 2. Clone Repositori

```bash
git clone https://github.com/SansZee/Projek-ML.git
cd Projek-ML
```

## 3. Unduh Model Fusi dari Google Drive

File bobot model tidak disimpan di GitHub. Unduh kedua file berikut dari Google Drive:

- Tautan folder: <https://drive.google.com/drive/folders/1lHFmVlGACkXi_0TucMhSzXgI3kiMC0GX>
- File yang diunduh:
  - `FUS_F5_gated.pt`
  - `BEST_FUSION.json`

Buat folder `training/runs/checkpoints/` (jika belum ada) lalu taruh kedua file tersebut di dalamnya:

```text
Projek-ML/
└── training/
    └── runs/
        └── checkpoints/
            ├── FUS_F5_gated.pt
            └── BEST_FUSION.json
```

> Tanpa kedua file tersebut, UI tetap bisa merekam, memotong klip, dan menjalankan transkrip ASR, tetapi panel prediksi akan menampilkan pesan untuk mengunduh checkpoint.

## 4. Pasang Dependency Python

Masuk ke folder `webapp`, lalu sinkronkan environment:

```bash
cd webapp
uv sync
```

### Khusus Windows dengan GPU NVIDIA (CUDA 12.6)

Jika memakai GPU NVIDIA di Windows, ganti paket PyTorch CPU bawaan PyPI dengan wheel `cu126`:

```bash
uv pip install --index-url https://download.pytorch.org/whl/cu126 torch torchaudio torchvision
```

*(Jika ingin sekaligus memasang dependency frontend untuk development, jalankan `npm run setup` atau `npm run setup:cuda`.)*

## 5. Jalankan Server

Dari dalam folder `webapp`:

```bash
uv run --no-sync python server.py
```

Pakai `--no-sync` agar overlay PyTorch `cu126` (jika dipasang) tidak tertimpa kembali oleh wheel CPU.

### Opsi untuk CPU tanpa GPU

Default ASR memakai model `large-v3-turbo`. Jika komputer tidak memiliki GPU NVIDIA dan transkrip terasa lambat/berat, gunakan model `small`:

- **Windows (PowerShell):**

  ```powershell
  $env:WHISPER_MODEL="small"; uv run --no-sync python server.py
  ```

- **macOS / Linux:**

  ```bash
  WHISPER_MODEL=small uv run --no-sync python server.py
  ```

### Opsi Build / Pengembangan Frontend (butuh Node.js >= 20)

- Build ulang UI lalu jalankan server di `:8765`: `npm start`
- Hot-reload frontend (`:5173`) + backend (`:8765`): `npm run dev`

## 6. Buka Aplikasi di Browser

Buka:

```text
http://127.0.0.1:8765
```

> Browser hanya mengizinkan akses kamera & mikrofon di `http://127.0.0.1`, `http://localhost`, atau `https` (bukan `file://` atau IP LAN HTTP biasa).

Catatan pemakaian pertama:

- Pada pemakaian pertama, backend akan mengunduh bobot Whisper (`faster-whisper`), 3 encoder (`ViT-B-16`, `wavlm-base-plus`, `bert_uncased_L-6_H-768_A-12`), dan detektor wajah InsightFace ke cache lokal sehingga membutuhkan koneksi internet dan sedikit waktu tunggu awal.
- Riwayat rekaman dan prediksi tersimpan otomatis di `webapp/sessions/`.

## Variabel Lingkungan Opsional

| Variabel | Default | Fungsi |
|---|---|---|
| `PORT` | `8765` | Ganti port server HTTP |
| `WHISPER_MODEL` | `large-v3-turbo` | Ukuran model ASR (`tiny`, `base`, `small`, `large-v3`, `large-v3-turbo`) |
| `WHISPER_LANGUAGE` | `en` | Bahasa awal transkrip (`en`, `id`, `auto`) |
| `WHISPER_VAD` | `0` | `1` mengaktifkan Silero VAD |
| `FUSION_CHECKPOINT` | *(otomatis dari `training/runs/checkpoints/`)* | Override path checkpoint `.pt` |
| `EMOTION_LENS_SESSIONS` | `webapp/sessions` | Lokasi folder penyimpanan sesi |
