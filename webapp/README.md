# Emotion Lens — UI rekam live

UI desktop untuk alur rekam → transkrip → potong klip → prediksi emosi.
Tampilan mengikuti konsep Figma "CineScope" (gelap, aksen sky `#6AA9FF`, panel kaca).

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
| `WHISPER_VAD` | `1` | `0` mematikan potong-senyap Silero (pakai bila bisikan ikut terbuang). |
| `WHISPER_LANGUAGE` | `en` | Bahasa transkrip (dataset berbahasa Inggris). |
| `PORT` | `8765` | Port server. |

Default sudah `large-v3-turbo`; pakai `WHISPER_MODEL=small` untuk CPU lambat. Bila GPU +
libcuBLAS lengkap, model besar tetap jalan; tanpa CUDA server otomatis jatuh ke CPU `int8`.

## Prediksi emosi

Panel prediksi butuh checkpoint fusi di `training/runs/checkpoints/*.pt`
(keluaran `training/train_experiments.py`). Tanpa checkpoint, UI tetap bisa merekam,
transkrip, dan memotong klip; panel prediksi menampilkan alasan kekurangan tersebut,
bukan angka palsu.

Encoder yang dipakai mengikuti jalur "hemat" di `training/app_streamlit.py`:
`text_deberta_base`, `audio_wavlm_base`, `visual_emotieff_b0`. Bila checkpoint dilatih
dengan encoder lain, ubah `BACKBONES` di `predictor.py`.

## Struktur

```
webapp/
├── index.html          # entry Vite
├── src/main.js         # logika rekam, transkrip, klip, prediksi
├── src/styles.css      # tema CineScope (glass)
├── vite.config.mjs     # base /static, proxy dev
├── package.json        # npm scripts + devDependencies
├── server.py           # API + penyaji hasil build
├── predictor.py        # ffmpeg + muat checkpoint fusi
└── tests/test_media.py
```

## Endpoint

`GET /api/health` · `POST /api/transcribe` (multipart `media`) ·
`POST /api/clip` (JSON `media_id,start,end`) ·
`POST /api/predict` (JSON `media_id,start,end,text,enabled`)
