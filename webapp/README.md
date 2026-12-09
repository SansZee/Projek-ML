# Emotion Lens — UI Studio Rekam Live

UI desktop bergaya monitor studio untuk alur rekam → transkrip realtime → auto-clipping → prediksi emosi multimodal.

- **Frontend:** Vite + JavaScript/CSS biasa (hasil build di `webapp/static/` ikut tersimpan di repo).
- **Backend:** Starlette + uvicorn, dikelola mandiri lewat `webapp/pyproject.toml` dan `webapp/uv.lock`.

## Setup

Butuh `uv` dan `ffmpeg` di `PATH` (Node ≥ 20 hanya wajib bila ingin membuild ulang atau mengubah UI).

1. Unduh bobot fusi (`FUS_F5_gated.pt` dan `BEST_FUSION.json`) dari Google Drive:
   <https://drive.google.com/drive/folders/1lHFmVlGACkXi_0TucMhSzXgI3kiMC0GX>
   lalu simpan di `training/runs/checkpoints/`.
2. Pasang dependency Python:

```bash
cd webapp
uv sync
```

Untuk mesin Windows dengan GPU NVIDIA CUDA 12.6, ganti PyTorch CPU bawaan dengan build CUDA:

```bash
uv pip install --index-url https://download.pytorch.org/whl/cu126 torch torchaudio torchvision
```

Jika ingin membuild/mengembangkan frontend juga, jalankan `npm run setup` (atau `npm run setup:cuda` di Windows NVIDIA).

## Menjalankan

Langsung jalankan backend (memakai `webapp/static/` bawaan, buka <http://127.0.0.1:8765>):

```bash
cd webapp
uv run --no-sync python server.py
```

Atau via `npm` (build ulang lalu jalankan server):

```bash
npm start
```

Mode pengembangan (hot reload UI di <http://127.0.0.1:5173>, API di :8765):

```bash
npm run dev
```

| Script | Fungsi |
|---|---|
| `npm run setup` | `uv sync && npm ci` |
| `npm run setup:cuda` | `uv sync`, timpa PyTorch dengan `cu126`, lalu `npm ci` |
| `npm start` | `vite build` lalu jalankan server Python di :8765 |
| `npm run dev` | Vite :5173 (proxy `/api` + `/sessions`) + server Python :8765 |
| `npm run build` | Build UI ke `webapp/static/` (dilayani server) |
| `npm test` | Jalankan seluruh pytest webapp |

Browser hanya mengizinkan kamera/mikrofon pada `http://127.0.0.1`, `http://localhost`,
atau `https` — bukan `file://`.

Variabel lingkungan untuk backend:

| Variabel | Default | Fungsi |
|---|---|---|
| `WHISPER_MODEL` | `large-v3-turbo` | Ukuran faster-whisper (`tiny`/`base`/`small`/`large-v3`/`large-v3-turbo`). Unduhan pertama ~75–300 MB. |
| `WHISPER_VAD` | `0` | `1` mengaktifkan Silero VAD; default `0` memakai *RMS silence gate* + *word timestamps* agar ucapan singkat tidak ikut terbuang. |
| `WHISPER_LANGUAGE` | `en` | Bahasa awal transkrip (`en`/`id`/`auto`; juga bisa diubah langsung di UI). |
| `PORT` | `8765` | Port server. |

Default sudah `large-v3-turbo`; pakai `WHISPER_MODEL=small` untuk CPU lambat. Bila GPU +
libcuBLAS lengkap, model besar tetap jalan; tanpa CUDA server otomatis jatuh ke CPU `int8`.

## Prediksi emosi

Panel prediksi membaca `training/runs/checkpoints/BEST_FUSION.json` (atau `FUS_F5_gated.pt`,
bisa di-override lewat `FUSION_CHECKPOINT`). Tanpa checkpoint atau paket inferensi
(`torch`, `torchaudio`, `transformers`, `open-clip-torch`, `soundfile`), UI tetap bisa
merekam, transkrip, dan memotong klip; panel prediksi menampilkan alasan kekurangan tersebut,
bukan angka palsu.

Checkpoint `FUS_F5_gated.pt` (`kind: F5_gated`) memakai 3 encoder beku:
`V1_clip` (`openclip` `ViT-B-16` / `openai`, 16 frame wajah `224x224`),
`A1_wavlm` (`microsoft/wavlm-base-plus`), dan `T3_bert6l` (`google/bert_uncased_L-6_H-768_A-12`).
Unduh `FUS_F5_gated.pt` & `BEST_FUSION.json` dari <https://drive.google.com/drive/folders/1lHFmVlGACkXi_0TucMhSzXgI3kiMC0GX>.
Script `npm start` / `npm test` memakai `uv run --no-sync` agar overlay wheel CUDA (`cu126`) di `.venv`
tidak tertimpa kembali saat server dijalankan.

## Struktur

```
webapp/
├── pyproject.toml      # dependency Python standalone webapp
├── uv.lock             # lockfile uv lintas platform
├── index.html          # entry Vite
├── src/main.js         # logika monitor, streaming chunk, linimasa, waveform WAV, & prediksi
├── src/styles.css      # tema graphite studio & palet 6 kelas emosi
├── static/             # hasil build UI siap saji
├── vite.config.mjs     # base /static, proxy dev
├── package.json        # npm scripts + devDependencies
├── server.py           # API + penyaji hasil build
├── predictor.py        # ffmpeg + muat checkpoint fusi
└── tests/
    ├── test_media.py
    ├── test_predictor.py
    └── test_realtime_asr.py
```

## Endpoint

`GET /api/health` · `POST /api/session/start` ·
`POST /api/session/{media_id}/chunk` · `POST /api/session/{media_id}/process` ·
`POST /api/session/{media_id}/finalize` · `POST /api/transcribe` (multipart `media`) ·
`POST /api/clip` (JSON `media_id,start,end`) ·
`POST /api/predict` (JSON `media_id,start,end,text,enabled`)
