# Emotion Lens — UI Studio Rekam Live

UI desktop bergaya monitor studio untuk alur rekam → transkrip realtime → auto-clipping → prediksi emosi multimodal.

- **Frontend:** Vite + JavaScript/CSS biasa (tanpa framework), `npm` sebagai pintu masuk.
- **Backend:** Starlette + uvicorn (sudah ada di venv `dataset-maker`), `uv` mengunci versi Python.

## Setup

Butuh Node ≥ 20 dan `uv`.

```bash
cd webapp
npm ci
```

`npm ci` memakai `package-lock.json`, jadi versi paket frontend identik di setiap mesin.
Dependency Python tetap dari `dataset-maker/uv.lock` lewat `uv run`, tidak perlu `pip install`.

## Menjalankan

Mode produksi (build lalu satu server di <http://127.0.0.1:8765>):

```bash
npm start
```

Mode pengembangan (hot reload UI di <http://127.0.0.1:5173>, API di :8765):

```bash
npm run dev
```

| Script | Fungsi |
|---|---|
| `npm start` | `vite build` lalu jalankan server Python di :8765 |
| `npm run dev` | Vite :5173 (proxy `/api` + `/sessions`) + server Python :8765 |
| `npm run build` | Build UI ke `webapp/static/` (dilayani server) |
| `npm test` | Tes ffmpeg (potong audio + ekstraksi frame) |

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
Script `npm start` / `npm test` memakai `uv run --no-sync` agar paket tambahan di `.venv`
(seperti `torch` CUDA dan `onnxruntime-gpu`) tidak tertimpa saat server dijalankan.

## Struktur

```
webapp/
├── index.html          # entry Vite
├── src/main.js         # logika monitor, streaming chunk, linimasa, waveform WAV, & prediksi
├── src/styles.css      # tema graphite studio & palet 6 kelas emosi
├── vite.config.mjs     # base /static, proxy dev
├── package.json        # npm scripts + devDependencies
├── server.py           # API + penyaji hasil build
├── predictor.py        # ffmpeg + muat checkpoint fusi
└── tests/
    ├── test_media.py
    └── test_realtime_asr.py
```

## Endpoint

`GET /api/health` · `POST /api/session/start` ·
`POST /api/session/{media_id}/chunk` · `POST /api/session/{media_id}/process` ·
`POST /api/session/{media_id}/finalize` · `POST /api/transcribe` (multipart `media`) ·
`POST /api/clip` (JSON `media_id,start,end`) ·
`POST /api/predict` (JSON `media_id,start,end,text,enabled`)
