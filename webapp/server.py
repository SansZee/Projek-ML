"""Server UI live capture Emotion Lens (Starlette + faster-whisper + ffmpeg).

Jalankan:
    uv run --project dataset-maker python webapp/server.py
lalu buka http://127.0.0.1:8765

Model emosi butuh checkpoint fusi di ``training/runs/checkpoints/*.pt``; tanpa itu
UI tetap berjalan (rekam + transkrip + potong klip) dan panel prediksi menampilkan
alasannya.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
TRAINING_ROOT = REPO_ROOT / "training"
sys.path.insert(0, str(TRAINING_ROOT))

from predictor import EmotionPredictor, cut_audio, extract_frames, new_workdir  # noqa: E402

STATIC_DIR = APP_DIR / "static"
SESSION_ROOT = new_workdir()
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "en")
# VAD memotong senyap/musik. Matikan dengan WHISPER_VAD=0 (mis. untuk bisikan).
WHISPER_VAD = os.environ.get("WHISPER_VAD", "1").lower() not in ("0", "false", "no")

_predictor = EmotionPredictor()
_asr: Any = None
_asr_device: str | None = None
_asr_error: str | None = None


def _classes() -> list[str]:
    """Kelas mengikuti protokol utama enam kelas (lihat prepared/label_map.json)."""
    label_map = TRAINING_ROOT / "prepared" / "label_map.json"
    try:
        return list(json.loads(label_map.read_text(encoding="utf-8"))["primary_6"])
    except Exception:  # noqa: BLE001 - UI tetap jalan tanpa label_map
        return ["senang", "sedih", "marah", "takut", "netral", "terkejut"]


def _cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001
        return False


def _load_asr(force_cpu: bool = False) -> Any:
    """Muat faster-whisper sekali; error disimpan supaya tidak diulang tiap request."""
    global _asr, _asr_device, _asr_error
    wanted = "cpu" if force_cpu else ("cuda" if _cuda_available() else "cpu")
    if _asr is not None and _asr_device == wanted:
        return _asr
    if _asr_error and wanted == "cpu":
        raise RuntimeError(_asr_error)
    try:
        from faster_whisper import WhisperModel

        compute = "int8_float16" if wanted == "cuda" else "int8"
        _asr = WhisperModel(WHISPER_MODEL, device=wanted, compute_type=compute)
        _asr_device = wanted
        _asr_error = None
        print(f"[asr] model '{WHISPER_MODEL}' di {wanted} ({compute})")
        return _asr
    except Exception as exc:  # noqa: BLE001 - alasan ditampilkan ke pengguna
        _asr, _asr_device = None, None
        _asr_error = f"Gagal memuat model ASR '{WHISPER_MODEL}': {type(exc).__name__}: {exc}"
        raise RuntimeError(_asr_error) from exc


def _transcribe_segments(audio: Path, force_cpu: bool = False) -> list[dict[str, Any]]:
    model = _load_asr(force_cpu)

    def run(use_vad: bool) -> list[dict[str, Any]]:
        segments_iter, _info = model.transcribe(
            str(audio),
            language=WHISPER_LANGUAGE,
            beam_size=5,
            word_timestamps=False,
            vad_filter=use_vad,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200} if use_vad else None,
            condition_on_previous_text=False,
        )
        return [
            {"id": f"s{i}", "start": round(float(s.start), 2), "end": round(float(s.end), 2), "text": s.text.strip()}
            for i, s in enumerate(segments_iter)
            if s.text.strip()
        ]

    if not WHISPER_VAD:
        return run(False)
    try:
        return run(True)
    except Exception:  # noqa: BLE001 - Silero VAD butuh onnxruntime, bisa tidak terpasang
        return run(False)


def _run_ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def _session_dir(media_id: str) -> Path:
    path = SESSION_ROOT / media_id
    if not path.is_dir():
        raise FileNotFoundError(media_id)
    return path


async def index(request: Request) -> FileResponse | JSONResponse:
    built = STATIC_DIR / "index.html"
    if not built.is_file():
        return JSONResponse(
            {"error": "UI belum di-build. Jalankan `npm install && npm run build` di folder webapp/."},
            status_code=503,
        )
    return FileResponse(built)


def _health() -> dict[str, Any]:
    from predictor import checkpoint_status

    model = checkpoint_status()
    return {
        "classes": _classes(),
        "asr": {
            "ready": _asr is not None,
            "model": WHISPER_MODEL,
            "language": WHISPER_LANGUAGE,
            "vad": WHISPER_VAD,
            "error": _asr_error,
        },
        "model": model,
    }


async def health(_: Request) -> JSONResponse:
    return JSONResponse(_health())


async def transcribe(request: Request) -> JSONResponse:
    try:
        form = await request.form()
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"Form tidak valid: {exc}"}, status_code=400)

    upload = form.get("media")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Berkas rekaman tidak ditemukan."}, status_code=400)

    media_id = uuid.uuid4().hex[:12]
    workdir = SESSION_ROOT / media_id
    workdir.mkdir(parents=True, exist_ok=True)
    suffix = Path(getattr(upload, "filename", "") or "rekaman.webm").suffix or ".webm"
    source = workdir / f"source{suffix}"
    source.write_bytes(await upload.read())

    audio = workdir / "audio.wav"
    try:
        _run_ffmpeg("-i", str(source), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio))
    except subprocess.CalledProcessError as exc:
        return JSONResponse({"error": f"Audio tidak bisa dibaca: {exc}"}, status_code=422)

    duration = _duration(audio)
    try:
        segments = _transcribe_segments(audio)
    except Exception as exc:  # noqa: BLE001
        if _asr_device == "cuda" or _cuda_available():
            # GPU terdeteksi tapi runtime CUDA tidak lengkap: ulang sekali di CPU.
            try:
                segments = _transcribe_segments(audio, force_cpu=True)
            except Exception as cpu_exc:  # noqa: BLE001
                return JSONResponse({"error": str(cpu_exc)}, status_code=503)
        else:
            return JSONResponse({"error": str(exc)}, status_code=503)

    return JSONResponse({
        "media_id": media_id,
        "duration": round(duration, 2),
        "audio_url": f"/sessions/{media_id}/audio.wav",
        "segments": segments,
    })


def _duration(path: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return float(out)
    except Exception:  # noqa: BLE001
        return 0.0


async def clip(request: Request) -> JSONResponse:
    data = await request.json()
    try:
        workdir = _session_dir(str(data["media_id"]))
    except FileNotFoundError:
        return JSONResponse({"error": "Sesi rekaman tidak ditemukan."}, status_code=404)

    start = max(0.0, float(data.get("start", 0.0)) - 0.15)
    end = float(data["end"]) + 0.15
    if end <= start:
        return JSONResponse({"error": "Rentang klip tidak valid."}, status_code=400)

    tag = f"{start:.2f}-{end:.2f}"
    audio = workdir / f"clip_{tag}.wav"
    video = workdir / f"clip_{tag}.mp4"
    source = next(p for p in workdir.glob("source.*"))
    try:
        cut_audio(source, audio, start, end)
        _run_ffmpeg("-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(source),
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-movflags", "+faststart", str(video))
    except subprocess.CalledProcessError as exc:
        return JSONResponse({"error": f"Gagal memotong klip: {exc}"}, status_code=422)

    return JSONResponse({
        "audio_url": f"/sessions/{workdir.name}/{audio.name}",
        "video_url": f"/sessions/{workdir.name}/{video.name}",
        "start": start,
        "end": end,
    })


async def predict(request: Request) -> JSONResponse:
    data = await request.json()
    from predictor import checkpoint_status

    status = checkpoint_status()
    if not status["ready"]:
        return JSONResponse({"status": "unavailable", "reason": status["reason"]})

    try:
        workdir = _session_dir(str(data["media_id"]))
    except FileNotFoundError:
        return JSONResponse({"error": "Sesi rekaman tidak ditemukan."}, status_code=404)

    classes = _classes()
    start = max(0.0, float(data["start"]))
    end = float(data["end"])
    enabled = data.get("enabled") or {"text": True, "audio": True, "visual": True}
    source = next(p for p in workdir.glob("source.*"))

    audio_path = None
    if enabled.get("audio", True):
        audio_path = workdir / f"pred_{start:.2f}-{end:.2f}.wav"
        cut_audio(source, audio_path, start, end)
    frames: list[Path] = []
    if enabled.get("visual", True):
        frames = extract_frames(source, workdir / f"frames_{start:.2f}-{end:.2f}", start, end)

    try:
        result = _predictor.predict(
            audio_path=audio_path,
            frames=frames,
            text=str(data.get("text") or ""),
            enabled=enabled,
        )
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"status": "error", "reason": f"{type(exc).__name__}: {exc}"}, status_code=500)

    result.setdefault("classes", classes)
    return JSONResponse(result)


routes = [
    Route("/", index),
    Route("/api/health", health),
    Route("/api/transcribe", transcribe, methods=["POST"]),
    Route("/api/clip", clip, methods=["POST"]),
    Route("/api/predict", predict, methods=["POST"]),
    Mount("/sessions", app=StaticFiles(directory=SESSION_ROOT), name="sessions"),
    Mount("/static", app=StaticFiles(directory=STATIC_DIR), name="static"),
]

app = Starlette(routes=routes)


if __name__ == "__main__":
    import uvicorn

    print(f"Sesi media: {SESSION_ROOT}")
    print(f"ASR: faster-whisper '{WHISPER_MODEL}' ({WHISPER_LANGUAGE})")
    print(json.dumps(_health()["model"], ensure_ascii=False))
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8765")))
