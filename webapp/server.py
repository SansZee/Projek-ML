"""Server UI live capture Emotion Lens (Starlette + faster-whisper + ffmpeg).

Jalankan:
    uv run --project dataset-maker python webapp/server.py
lalu buka http://127.0.0.1:8765

Mendukung:
1. Streaming rekaman live -> transkripsi incremental -> auto-clipping (.mp4 + .wav)
   secara realtime saat pengguna berbicara & menjeda kalimat.
2. Fallback rekam-lalu-transkrip (/api/transcribe & /api/clip).
3. Prediksi emosi multimodal (/api/predict) bila checkpoint fusi tersedia.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
TRAINING_ROOT = REPO_ROOT / "training"
sys.path.insert(0, str(TRAINING_ROOT))

from predictor import EmotionPredictor, cut_audio, extract_frames  # noqa: E402

STATIC_DIR = APP_DIR / "static"
SESSION_ROOT = Path(os.environ.get("EMOTION_LENS_SESSIONS", str(APP_DIR / "sessions"))).resolve()
SESSION_ROOT.mkdir(parents=True, exist_ok=True)
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_META_LOCK = threading.Lock()
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "en")
# Silero VAD opsional; secara default memakai energy+word_timestamps agar ucapan singkat tidak terbuang.
WHISPER_VAD = os.environ.get("WHISPER_VAD", "0").lower() in ("1", "true", "yes")

AVAILABLE_WHISPER_MODELS = ["large-v3-turbo", "small", "base", "tiny.en", "tiny"]
AVAILABLE_LANGUAGES = [
    {"code": "en", "label": "English (en)"},
    {"code": "id", "label": "Indonesia (id)"},
    {"code": "auto", "label": "Auto-detect"},
]
PHANTOM_PHRASES = {
    "you",
    "thank you",
    "thanks",
    "thanks for watching",
    "thank you for watching",
    "bye",
    "bye bye",
    "subtitles by",
    "amara org",
    "terima kasih",
}
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$")
_CUDA_PRELOADED = False

_predictor = EmotionPredictor()
_asr_lock = threading.Lock()
_asr_models: dict[tuple[str, str], Any] = {}
_asr_active_model: str = WHISPER_MODEL
_asr_device: str | None = None
_asr_error: str | None = None

_sessions_lock = threading.Lock()
_sessions: dict[str, LiveSession] = {}


@dataclass
class LiveSession:
    """Status sesi perekaman live dan kursor pemotongan klip realtime."""

    media_id: str
    workdir: Path
    source_path: Path
    language: str
    model_name: str
    committed_end: float = 0.0
    next_index: int = 0
    chunks_received: int = 0
    committed_segments: list[dict[str, Any]] = field(default_factory=list)
    finalized: bool = False
    io_lock: threading.Lock = field(default_factory=threading.Lock)
    proc_lock: threading.Lock = field(default_factory=threading.Lock)


def _preload_cuda_libs() -> list[str]:
    """Muat cuBLAS/cuDNN dari site-packages ``nvidia/*`` agar ctranslate2 CUDA jalan di Windows/Linux."""
    global _CUDA_PRELOADED
    if _CUDA_PRELOADED:
        return []
    _CUDA_PRELOADED = True

    import ctypes
    import sysconfig

    root = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    if not root.exists():
        return []

    if sys.platform == "win32":
        libraries = sorted(root.glob("*/bin/*.dll"))
    else:
        libraries = sorted(root.glob("cublas/lib/lib*.so*")) + sorted(root.glob("cudnn/lib/lib*.so*"))
    loaded: list[str] = []
    for library in libraries:
        try:
            if sys.platform == "win32":
                os.add_dll_directory(str(library.parent))
                if str(library.parent) not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = str(library.parent) + os.pathsep + os.environ.get("PATH", "")
            else:
                ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
            loaded.append(library.name)
        except OSError:
            continue
    return loaded


def _classes() -> list[str]:
    """Kelas mengikuti protokol utama enam kelas (lihat prepared/label_map.json)."""
    label_map = TRAINING_ROOT / "prepared" / "label_map.json"
    try:
        return list(json.loads(label_map.read_text(encoding="utf-8"))["primary_6"])
    except Exception:  # noqa: BLE001 - UI tetap jalan tanpa label_map
        return ["senang", "sedih", "marah", "takut", "netral", "terkejut"]


def _cuda_available() -> bool:
    _preload_cuda_libs()
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001
        return False


def _normalize_language(lang: str | None) -> str | None:
    if lang is None:
        return None
    val = str(lang).strip().lower()
    if val in ("", "auto", "none"):
        return None
    return val


def _resolve_model_name(name: str | None) -> str:
    candidate = str(name or WHISPER_MODEL).strip()
    if candidate in AVAILABLE_WHISPER_MODELS or candidate == WHISPER_MODEL:
        return candidate
    return WHISPER_MODEL


def _load_asr(model_name: str | None = None, force_cpu: bool = False) -> Any:
    """Muat faster-whisper sekali per (model, device); fallback aman bila CUDA tidak lengkap."""
    global _asr_active_model, _asr_device, _asr_error
    chosen = _resolve_model_name(model_name)
    wanted = "cpu" if force_cpu else ("cuda" if _cuda_available() else "cpu")
    key = (chosen, wanted)

    with _asr_lock:
        if key in _asr_models:
            _asr_active_model = chosen
            _asr_device = wanted
            return _asr_models[key]
        try:
            from faster_whisper import WhisperModel

            compute = "int8_float16" if wanted == "cuda" else "int8"
            model = WhisperModel(chosen, device=wanted, compute_type=compute)
            _asr_models[key] = model
            _asr_active_model = chosen
            _asr_device = wanted
            _asr_error = None
            print(f"[asr] model '{chosen}' di {wanted} ({compute})")
            return model
        except Exception as exc:  # noqa: BLE001 - alasan ditampilkan ke pengguna
            _asr_error = f"Gagal memuat model ASR '{chosen}' ({wanted}): {type(exc).__name__}: {exc}"
            raise RuntimeError(_asr_error) from exc


def _run_ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def _read_wav_mono_float(wav_path: Path) -> tuple[np.ndarray, int]:
    """Baca WAV PCM 16-bit mono ke array float32 [-1, 1] beserta sample rate."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32), sr
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    return arr, sr


def _write_wav_mono_float(wav_path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _prepare_asr_wav(raw_wav: Path, out_wav: Path, *, start_s: float = 0.0, end_s: float | None = None) -> tuple[np.ndarray, float]:
    """Siapkan potongan WAV terfilter untuk ASR dan kembalikan array PCM raw slice + durasi."""
    samples, sr = _read_wav_mono_float(raw_wav)
    i0 = max(0, min(len(samples), int(round(start_s * sr))))
    i1 = len(samples) if end_s is None else max(i0, min(len(samples), int(round(end_s * sr))))
    seg_samples = samples[i0:i1]
    if len(seg_samples) == 0:
        return seg_samples, 0.0

    # Naikkan gain perlahan jika sinyal mikrofon laptop sangat pelan (tanpa meledakkan noise hening).
    peak = float(np.max(np.abs(seg_samples)))
    boosted = seg_samples
    if 0.006 <= peak < 0.25:
        gain = min(4.0, 0.45 / peak)
        boosted = seg_samples * gain

    tmp_slice = out_wav.with_name(out_wav.stem + "_slice.wav")
    _write_wav_mono_float(tmp_slice, boosted, sr)
    _run_ffmpeg(
        "-i", str(tmp_slice),
        "-vn", "-ac", "1", "-ar", str(sr),
        "-af", "highpass=f=80,lowpass=f=7600",
        "-c:a", "pcm_s16le", str(out_wav),
    )
    tmp_slice.unlink(missing_ok=True)
    return seg_samples, float(len(seg_samples) / sr)


def _slice_rms(samples: np.ndarray, start_local: float, end_local: float, sr: int = 16000) -> float:
    if len(samples) == 0:
        return 0.0
    i0 = max(0, min(len(samples), int(round(start_local * sr))))
    i1 = max(i0 + 1, min(len(samples), int(round(end_local * sr))))
    chunk = samples[i0:i1]
    if len(chunk) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(chunk))))


def _peak_frame_rms(samples: np.ndarray, sr: int = 16000, frame_ms: int = 200) -> float:
    if len(samples) == 0:
        return 0.0
    step = max(1, int(sr * frame_ms / 1000))
    peaks = [float(np.sqrt(np.mean(np.square(samples[i : i + step])))) for i in range(0, len(samples), step)]
    return max(peaks) if peaks else 0.0


def _is_phantom_text(text: str, *, rms: float, avg_prob: float, no_speech_prob: float) -> bool:
    cleaned = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if not cleaned or _PUNCT_ONLY_RE.match(text.strip()):
        return True
    if rms < 0.0020:
        return True
    if cleaned in PHANTOM_PHRASES and (rms < 0.008 or avg_prob < 0.55 or no_speech_prob > 0.45):
        return True
    return False


def split_utterances_from_segments(
    segments: list[Any],
    samples: np.ndarray,
    *,
    sr: int = 16000,
    time_offset: float = 0.0,
    committed_end: float = 0.0,
    pause_split_s: float = 0.55,
    max_clip_s: float = 7.5,
) -> list[dict[str, Any]]:
    """Pecah segmen Whisper (ber-word_timestamps) menjadi potongan ujaran natural bebas halusinasi."""
    words: list[dict[str, Any]] = []
    for seg in segments:
        seg_text = (getattr(seg, "text", None) if not isinstance(seg, dict) else seg.get("text", "")) or ""
        seg_text = seg_text.strip()
        if not seg_text:
            continue
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) if not isinstance(seg, dict) else seg.get("no_speech_prob", 0.0) or 0.0)
        avg_logp = float(getattr(seg, "avg_logprob", 0.0) if not isinstance(seg, dict) else seg.get("avg_logprob", 0.0) or 0.0)
        comp_ratio = float(getattr(seg, "compression_ratio", 1.0) if not isinstance(seg, dict) else seg.get("compression_ratio", 1.0) or 1.0)

        if no_speech > 0.65 and avg_logp < -0.85:
            continue
        if comp_ratio > 2.4:
            continue

        seg_words = getattr(seg, "words", None) if not isinstance(seg, dict) else seg.get("words")
        if seg_words:
            for w in seg_words:
                w_txt = str(getattr(w, "word", None) if not isinstance(w, dict) else w.get("word", ""))
                w_start = getattr(w, "start", None) if not isinstance(w, dict) else w.get("start")
                w_end = getattr(w, "end", None) if not isinstance(w, dict) else w.get("end")
                w_prob = float(getattr(w, "probability", 0.5) if not isinstance(w, dict) else w.get("probability", 0.5) or 0.5)
                if w_start is None or w_end is None or not w_txt.strip():
                    continue
                gs = float(w_start) + time_offset
                ge = max(gs + 0.02, float(w_end) + time_offset)
                if committed_end > 0.0 and (gs + ge) * 0.5 <= committed_end + 0.05:
                    continue
                words.append({"word": w_txt, "start": gs, "end": ge, "prob": w_prob, "no_speech": no_speech})
        else:
            s0 = float(getattr(seg, "start", 0.0) if not isinstance(seg, dict) else seg.get("start", 0.0)) + time_offset
            s1 = max(s0 + 0.1, float(getattr(seg, "end", 0.0) if not isinstance(seg, dict) else seg.get("end", 0.0)) + time_offset)
            if committed_end > 0.0 and (s0 + s1) * 0.5 <= committed_end + 0.05:
                continue
            words.append({"word": " " + seg_text, "start": s0, "end": s1, "prob": 0.5, "no_speech": no_speech})

    if not words:
        return []

    groups: list[list[dict[str, Any]]] = [[words[0]]]
    for w in words[1:]:
        cur = groups[-1]
        prev = cur[-1]
        gap = w["start"] - prev["end"]
        cur_dur = prev["end"] - cur[0]["start"]
        ends_sentence = prev["word"].rstrip().endswith((".", "?", "!"))
        if gap >= pause_split_s or (ends_sentence and cur_dur >= 1.2 and gap >= 0.22) or (w["end"] - cur[0]["start"] >= max_clip_s):
            groups.append([w])
        else:
            cur.append(w)

    utterances: list[dict[str, Any]] = []
    for grp in groups:
        raw_text = "".join(item["word"] for item in grp)
        text = re.sub(r"\s+", " ", raw_text).strip()
        u_start = round(max(0.0, grp[0]["start"]), 2)
        u_end = round(max(u_start + 0.1, grp[-1]["end"]), 2)
        avg_prob = float(np.mean([item["prob"] for item in grp]))
        max_ns = float(max(item["no_speech"] for item in grp))
        rms = _slice_rms(samples, u_start - time_offset, u_end - time_offset, sr=sr)
        if _is_phantom_text(text, rms=rms, avg_prob=avg_prob, no_speech_prob=max_ns):
            continue
        utterances.append({"start": u_start, "end": u_end, "text": text, "avg_prob": round(avg_prob, 3)})
    return utterances


def _transcribe_audio_slice(
    asr_wav: Path,
    raw_samples: np.ndarray,
    *,
    time_offset: float = 0.0,
    committed_end: float = 0.0,
    language: str | None = None,
    model_name: str | None = None,
    force_cpu: bool = False,
) -> list[dict[str, Any]]:
    if _peak_frame_rms(raw_samples) < 0.0020:
        return []

    model = _load_asr(model_name, force_cpu=force_cpu)
    lang_arg = _normalize_language(language)

    def run(use_vad: bool) -> list[Any]:
        kwargs: dict[str, Any] = {
            "language": lang_arg,
            "beam_size": 5,
            "best_of": 5,
            "word_timestamps": True,
            "vad_filter": use_vad,
            "condition_on_previous_text": False,
            "compression_ratio_threshold": 2.2,
            "no_speech_threshold": 0.65,
            "temperature": [0.0, 0.2, 0.4],
            "repetition_penalty": 1.15,
            "no_repeat_ngram_size": 3,
        }
        if use_vad:
            kwargs["vad_parameters"] = {"threshold": 0.35, "min_silence_duration_ms": 400, "speech_pad_ms": 200}
            kwargs["hallucination_silence_threshold"] = 1.2
        segs_iter, _info = model.transcribe(str(asr_wav), **kwargs)
        return list(segs_iter)

    try:
        raw_segs = run(WHISPER_VAD)
    except Exception:
        if WHISPER_VAD:
            raw_segs = run(False)
        else:
            raise

    return split_utterances_from_segments(
        raw_segs,
        raw_samples,
        time_offset=time_offset,
        committed_end=committed_end,
    )


def _transcribe_with_cpu_fallback(
    asr_wav: Path,
    raw_samples: np.ndarray,
    *,
    time_offset: float = 0.0,
    committed_end: float = 0.0,
    language: str | None = None,
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    try:
        return _transcribe_audio_slice(
            asr_wav,
            raw_samples,
            time_offset=time_offset,
            committed_end=committed_end,
            language=language,
            model_name=model_name,
            force_cpu=False,
        )
    except Exception:  # noqa: BLE001
        if _asr_device == "cuda" or _cuda_available():
            return _transcribe_audio_slice(
                asr_wav,
                raw_samples,
                time_offset=time_offset,
                committed_end=committed_end,
                language=language,
                model_name=model_name,
                force_cpu=True,
            )
        raise


def _has_video_stream(media_path: Path) -> bool:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(media_path)],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _find_source(workdir: Path) -> Path | None:
    return next(iter(sorted(workdir.glob("source.*"))), None)


def _cut_media_clip(
    source: Path,
    workdir: Path,
    start: float,
    end: float,
    *,
    audio_full: Path | None = None,
    prefix: str = "clip",
) -> dict[str, Any]:
    """Potong pasangan WAV + MP4 + 16 frame crop wajah (224x224) per klip."""
    tag = f"{prefix}_{start:.2f}-{end:.2f}"
    audio = workdir / f"{tag}.wav"
    video = workdir / f"{tag}.mp4"
    frames_dir = workdir / f"{tag}_frames"
    audio_src = audio_full if (audio_full is not None and audio_full.is_file()) else source
    if not audio.is_file() or audio.stat().st_size == 0:
        cut_audio(audio_src, audio, start, end)

    has_video = video.is_file() and video.stat().st_size > 0
    if not has_video and _has_video_stream(source):
        _run_ffmpeg(
            "-i", str(source),
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(video),
        )
        has_video = video.is_file() and video.stat().st_size > 0

    frame_paths: list[Path] = []
    if has_video:
        existing_frames = sorted(frames_dir.glob("f_*.jpg")) if frames_dir.is_dir() else []
        frame_paths = existing_frames if existing_frames else extract_frames(video, frames_dir, 0.0, None, max_frames=16)

    return {
        "audio_url": f"/sessions/{workdir.name}/{audio.name}",
        "video_url": f"/sessions/{workdir.name}/{video.name}" if has_video else None,
        "frames": [f"/sessions/{workdir.name}/{frames_dir.name}/{p.name}" for p in frame_paths],
        "frame_count": len(frame_paths),
        "start": round(start, 2),
        "end": round(end, 2),
    }


def _process_live_session(session: LiveSession, *, final: bool = False) -> dict[str, Any]:
    """Sinkronkan audio stream terkini, jalankan ASR inkremental, dan potong klip selesai."""
    acquired = session.proc_lock.acquire(blocking=final)
    if not acquired:
        return {
            "media_id": session.media_id,
            "busy": True,
            "committed_segments": list(session.committed_segments),
            "newly_clipped": [],
            "partial": None,
            "finalized": session.finalized,
        }
    try:
        if session.finalized:
            return {
                "media_id": session.media_id,
                "busy": False,
                "committed_segments": list(session.committed_segments),
                "newly_clipped": [],
                "partial": None,
                "finalized": True,
            }

        snap = session.workdir / "snap.webm"
        with session.io_lock:
            if not session.source_path.is_file() or session.source_path.stat().st_size == 0:
                return {
                    "media_id": session.media_id,
                    "busy": False,
                    "duration": 0.0,
                    "committed_segments": list(session.committed_segments),
                    "newly_clipped": [],
                    "partial": None,
                    "finalized": final,
                }
            shutil.copy2(session.source_path, snap)

        audio_full = session.workdir / "audio_full.wav"
        _run_ffmpeg("-i", str(snap), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio_full))
        all_samples, sr = _read_wav_mono_float(audio_full)
        total_dur = float(len(all_samples) / sr)

        window_start = max(0.0, session.committed_end - 0.20)
        untranscribed = total_dur - session.committed_end
        if not final and untranscribed < 1.0:
            return {
                "media_id": session.media_id,
                "busy": False,
                "duration": round(total_dur, 2),
                "committed_segments": list(session.committed_segments),
                "newly_clipped": [],
                "partial": None,
                "finalized": False,
            }

        asr_slice = session.workdir / "asr_slice.wav"
        slice_samples, _ = _prepare_asr_wav(audio_full, asr_slice, start_s=window_start)
        utterances = _transcribe_with_cpu_fallback(
            asr_slice,
            slice_samples,
            time_offset=window_start,
            committed_end=session.committed_end,
            language=session.language,
            model_name=session.model_name,
        )

        newly_clipped: list[dict[str, Any]] = []
        partial: dict[str, Any] | None = None
        for utt in utterances:
            if utt["end"] <= session.committed_end + 0.12:
                continue
            utt_dur = utt["end"] - utt["start"]
            is_complete = final or (utt["end"] <= total_dur - 0.65) or (utt_dur >= 6.5)
            if not is_complete:
                partial = {
                    "start": round(utt["start"], 2),
                    "end": round(utt["end"], 2),
                    "text": utt["text"],
                }
                break

            seg_id = f"s{session.next_index}"
            session.next_index += 1
            c_start = max(0.0, utt["start"] - 0.15)
            c_end = min(total_dur, utt["end"] + 0.15)
            clip_info = _cut_media_clip(
                snap,
                session.workdir,
                c_start,
                c_end,
                audio_full=audio_full,
                prefix=f"live_{seg_id}",
            )
            seg_obj = {
                "id": seg_id,
                "start": round(utt["start"], 2),
                "end": round(utt["end"], 2),
                "text": utt["text"],
                "avg_prob": utt.get("avg_prob"),
                "clipped": True,
                "clip": clip_info,
            }
            session.committed_segments.append(seg_obj)
            newly_clipped.append(seg_obj)
            session.committed_end = max(session.committed_end, float(utt["end"]))

        if final:
            session.finalized = True

        result = {
            "media_id": session.media_id,
            "busy": False,
            "duration": round(total_dur, 2),
            "audio_url": f"/sessions/{session.media_id}/audio_full.wav",
            "committed_segments": list(session.committed_segments),
            "newly_clipped": newly_clipped,
            "partial": partial,
            "finalized": session.finalized,
            "asr_device": _asr_device or "cpu",
            "model": session.model_name,
        }
        if final:
            existing = _read_session_meta(session.workdir) or {}
            _save_session_meta(
                session.workdir,
                {
                    "media_id": session.media_id,
                    "title": existing.get("title") or f"Rekaman Live ({datetime.now().strftime('%H:%M')})",
                    "source": "live",
                    "created_at": existing.get("created_at") or datetime.now(timezone.utc).isoformat(),
                    "duration": result["duration"],
                    "audio_url": result["audio_url"],
                    "language": session.language,
                    "model": session.model_name,
                    "segments": result["committed_segments"],
                    "preds": existing.get("preds") or {},
                },
            )
        return result
    finally:
        session.proc_lock.release()


def _session_dir(media_id: str) -> Path:
    if not _SESSION_ID_RE.fullmatch(media_id):
        raise FileNotFoundError(media_id)
    root = SESSION_ROOT.resolve()
    path = (root / media_id).resolve()
    if path.parent != root or not path.is_dir():
        raise FileNotFoundError(media_id)
    return path


def _session_meta_path(workdir: Path) -> Path:
    return workdir / "session.json"


def _read_session_meta(workdir: Path) -> dict[str, Any] | None:
    meta_path = _session_meta_path(workdir)
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _save_session_meta(workdir: Path, data: dict[str, Any]) -> None:
    meta_path = _session_meta_path(workdir)
    tmp_path = workdir / f"session.{uuid.uuid4().hex[:6]}.tmp"
    with _META_LOCK:
        tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, meta_path)


def _duration(path: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return float(out)
    except Exception:  # noqa: BLE001
        return 0.0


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
            "ready": len(_asr_models) > 0,
            "model": _asr_active_model,
            "device": _asr_device or ("cuda" if _cuda_available() else "cpu"),
            "language": WHISPER_LANGUAGE,
            "vad": WHISPER_VAD,
            "models": AVAILABLE_WHISPER_MODELS,
            "languages": AVAILABLE_LANGUAGES,
            "error": _asr_error,
        },
        "model": model,
    }


async def health(_: Request) -> JSONResponse:
    return JSONResponse(_health())


async def session_start(request: Request) -> JSONResponse:
    try:
        data = await request.json()
    except Exception:  # noqa: BLE001
        data = {}
    media_id = uuid.uuid4().hex[:12]
    workdir = SESSION_ROOT / media_id
    workdir.mkdir(parents=True, exist_ok=True)
    source = workdir / "source.webm"
    session = LiveSession(
        media_id=media_id,
        workdir=workdir,
        source_path=source,
        language=str(data.get("language") or WHISPER_LANGUAGE),
        model_name=_resolve_model_name(data.get("model")),
    )
    with _sessions_lock:
        _sessions[media_id] = session
    return JSONResponse({
        "media_id": media_id,
        "language": session.language,
        "model": session.model_name,
    })


async def session_chunk(request: Request) -> JSONResponse:
    media_id = str(request.path_params["media_id"])
    with _sessions_lock:
        session = _sessions.get(media_id)
    if session is None:
        return JSONResponse({"error": "Sesi rekaman tidak ditemukan."}, status_code=404)

    try:
        form = await request.form()
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"Form chunk tidak valid: {exc}"}, status_code=400)
    upload = form.get("chunk")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Data chunk tidak ditemukan."}, status_code=400)

    payload = await upload.read()
    with session.io_lock:
        if payload:
            with session.source_path.open("ab") as handle:
                handle.write(payload)
            session.chunks_received += 1
        size = session.source_path.stat().st_size if session.source_path.is_file() else 0

    return JSONResponse({"media_id": media_id, "chunks": session.chunks_received, "bytes": size})


async def session_process(request: Request) -> JSONResponse:
    media_id = str(request.path_params["media_id"])
    with _sessions_lock:
        session = _sessions.get(media_id)
    if session is None:
        return JSONResponse({"error": "Sesi rekaman tidak ditemukan."}, status_code=404)

    try:
        data = await request.json()
    except Exception:  # noqa: BLE001
        data = {}
    final = bool(data.get("final", False))

    try:
        res = await asyncio.to_thread(_process_live_session, session, final=final)
        return JSONResponse(res)
    except subprocess.CalledProcessError as exc:
        return JSONResponse({"error": f"Gagal memproses media live: {exc}"}, status_code=422)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=503)


async def session_finalize(request: Request) -> JSONResponse:
    media_id = str(request.path_params["media_id"])
    with _sessions_lock:
        session = _sessions.get(media_id)
    if session is None:
        return JSONResponse({"error": "Sesi rekaman tidak ditemukan."}, status_code=404)

    try:
        res = await asyncio.to_thread(_process_live_session, session, final=True)
        return JSONResponse(res)
    except subprocess.CalledProcessError as exc:
        return JSONResponse({"error": f"Gagal memfinalisasi rekaman: {exc}"}, status_code=422)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=503)


async def transcribe(request: Request) -> JSONResponse:
    try:
        form = await request.form()
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"Form tidak valid: {exc}"}, status_code=400)

    upload = form.get("media")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Berkas rekaman tidak ditemukan."}, status_code=400)

    language = str(form.get("language") or WHISPER_LANGUAGE)
    model_name = _resolve_model_name(form.get("model"))

    media_id = uuid.uuid4().hex[:12]
    workdir = SESSION_ROOT / media_id
    workdir.mkdir(parents=True, exist_ok=True)
    suffix = Path(getattr(upload, "filename", "") or "rekaman.webm").suffix or ".webm"
    source = workdir / f"source{suffix}"
    source.write_bytes(await upload.read())

    audio = workdir / "audio_full.wav"
    asr_wav = workdir / "asr_clean.wav"

    def _prepare_upload() -> tuple[float, Any]:
        _run_ffmpeg("-i", str(source), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio))
        dur = _duration(audio)
        samples, _ = _prepare_asr_wav(audio, asr_wav)
        return dur, samples

    try:
        duration, raw_samples = await asyncio.to_thread(_prepare_upload)
    except subprocess.CalledProcessError as exc:
        return JSONResponse({"error": f"Audio tidak bisa dibaca: {exc}"}, status_code=422)
    try:
        utts = await asyncio.to_thread(
            _transcribe_with_cpu_fallback,
            asr_wav,
            raw_samples,
            language=language,
            model_name=model_name,
        )
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=503)

    autoclip = str(form.get("autoclip") or "").strip().lower() in ("1", "true", "yes")

    def build_segments() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i, u in enumerate(utts):
            seg_id = f"s{i}"
            seg: dict[str, Any] = {
                "id": seg_id,
                "start": u["start"],
                "end": u["end"],
                "text": u["text"],
                "avg_prob": u.get("avg_prob"),
            }
            if autoclip:
                c_start = max(0.0, float(u["start"]) - 0.15)
                c_end = min(duration, float(u["end"]) + 0.15)
                if c_end > c_start:
                    seg["clipped"] = True
                    seg["clip"] = _cut_media_clip(
                        source,
                        workdir,
                        c_start,
                        c_end,
                        audio_full=audio,
                        prefix=f"clip_{seg_id}",
                    )
            out.append(seg)
        return out

    segments = await asyncio.to_thread(build_segments)
    title = Path(getattr(upload, "filename", "") or "Video Unggahan").name
    meta_payload = {
        "media_id": media_id,
        "title": title,
        "source": "upload",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "duration": round(duration, 2),
        "audio_url": f"/sessions/{media_id}/{audio.name}",
        "language": language,
        "model": model_name,
        "segments": segments,
        "preds": {},
    }
    _save_session_meta(workdir, meta_payload)

    return JSONResponse({
        "media_id": media_id,
        "title": title,
        "duration": meta_payload["duration"],
        "audio_url": meta_payload["audio_url"],
        "segments": segments,
        "committed_segments": segments,
        "finalized": True,
        "asr_device": _asr_device or "cpu",
        "model": model_name,
    })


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

    source = _find_source(workdir)
    audio_full = workdir / "audio_full.wav"
    if not audio_full.is_file():
        audio_full = workdir / "audio.wav"
    if source is None and not audio_full.is_file():
        return JSONResponse({"error": "Berkas sumber rekaman tidak ditemukan."}, status_code=404)
    try:
        info = await asyncio.to_thread(
            _cut_media_clip,
            source or audio_full,
            workdir,
            start,
            end,
            audio_full=audio_full if audio_full.is_file() else None,
        )
    except subprocess.CalledProcessError as exc:
        return JSONResponse({"error": f"Gagal memotong klip: {exc}"}, status_code=422)

    return JSONResponse(info)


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
    start = max(0.0, float(data.get("start", 0.0)))
    end = float(data.get("end", start))
    enabled = data.get("enabled") or {"text": True, "audio": True, "visual": True}

    def _resolve_session_file(rel_url: Any) -> Path | None:
        if not isinstance(rel_url, str) or not rel_url.startswith(f"/sessions/{workdir.name}/"):
            return None
        candidate = (SESSION_ROOT / rel_url.removeprefix("/sessions/")).resolve()
        try:
            candidate.relative_to(workdir.resolve())
        except ValueError:
            return None
        return candidate if candidate.is_file() and candidate.stat().st_size > 0 else None

    audio_path = _resolve_session_file(data.get("audio_url")) if enabled.get("audio", True) else None
    raw_urls = data.get("frames") or []
    frames = [p for p in (_resolve_session_file(u) for u in raw_urls) if p is not None] if enabled.get("visual", True) else []

    need_audio = enabled.get("audio", True) and audio_path is None
    need_visual = enabled.get("visual", True) and not frames
    source = _find_source(workdir) if (need_audio or need_visual) else None
    audio_full = workdir / "audio_full.wav"
    audio_src = source or (audio_full if audio_full.is_file() else None)
    if (need_audio and audio_src is None) or (need_visual and source is None):
        return JSONResponse({"error": "Berkas sumber klip tidak ditemukan."}, status_code=404)

    def _run_predict() -> dict[str, Any]:
        cut_aud = audio_path
        cut_frames = frames
        if need_audio and audio_src is not None and end > start:
            cut_aud = workdir / f"pred_{start:.2f}-{end:.2f}.wav"
            cut_audio(audio_src, cut_aud, start, end)
        if need_visual and source is not None and end > start and _has_video_stream(source):
            cut_frames = extract_frames(source, workdir / f"frames_{start:.2f}-{end:.2f}", start, end)
        return _predictor.predict(
            audio_path=cut_aud,
            frames=cut_frames,
            text=str(data.get("text") or ""),
            enabled=enabled,
        )

    try:
        result = await asyncio.to_thread(_run_predict)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"status": "error", "reason": f"{type(exc).__name__}: {exc}"}, status_code=500)

    result.setdefault("classes", classes)
    seg_id = str(data.get("seg_id") or "").strip()
    if result.get("status") == "ok" and seg_id:
        meta = _read_session_meta(workdir)
        if meta is not None:
            preds = dict(meta.get("preds") or {})
            preds[seg_id] = {**result, "enabled": enabled}
            meta["preds"] = preds
            _save_session_meta(workdir, meta)
    return JSONResponse(result)


async def list_sessions(_: Request) -> JSONResponse:
    items: list[tuple[tuple[str, float], dict[str, Any]]] = []
    if SESSION_ROOT.is_dir():
        for entry in SESSION_ROOT.iterdir():
            if not entry.is_dir():
                continue
            meta = _read_session_meta(entry)
            if meta is None:
                continue
            segs = meta.get("segments") or []
            preds = meta.get("preds") or {}
            mtime = _session_meta_path(entry).stat().st_mtime
            created_at = str(meta.get("created_at") or "")
            items.append((
                (created_at, mtime),
                {
                    "media_id": str(meta.get("media_id") or entry.name),
                    "title": str(meta.get("title") or entry.name),
                    "source": str(meta.get("source") or "upload"),
                    "created_at": created_at,
                    "duration": float(meta.get("duration") or 0.0),
                    "segment_count": len(segs),
                    "pred_count": len(preds),
                },
            ))
    items.sort(key=lambda pair: pair[0], reverse=True)
    return JSONResponse({"sessions": [pair[1] for pair in items]})


async def get_session(request: Request) -> JSONResponse:
    media_id = str(request.path_params["media_id"])
    try:
        workdir = _session_dir(media_id)
    except FileNotFoundError:
        return JSONResponse({"error": "Sesi rekaman tidak ditemukan."}, status_code=404)
    meta = _read_session_meta(workdir)
    if meta is None:
        return JSONResponse({"error": "Metadata sesi belum tersedia."}, status_code=404)
    return JSONResponse(meta)


async def delete_session(request: Request) -> JSONResponse:
    media_id = str(request.path_params["media_id"])
    try:
        workdir = _session_dir(media_id)
    except FileNotFoundError:
        return JSONResponse({"error": "Sesi rekaman tidak ditemukan."}, status_code=404)
    with _sessions_lock:
        _sessions.pop(media_id, None)
    shutil.rmtree(workdir, ignore_errors=True)
    return JSONResponse({"deleted": media_id})


routes = [
    Route("/", index),
    Route("/api/health", health),
    Route("/api/sessions", list_sessions),
    Route("/api/sessions/{media_id}", get_session),
    Route("/api/sessions/{media_id}", delete_session, methods=["DELETE"]),
    Route("/api/session/start", session_start, methods=["POST"]),
    Route("/api/session/{media_id}/chunk", session_chunk, methods=["POST"]),
    Route("/api/session/{media_id}/process", session_process, methods=["POST"]),
    Route("/api/session/{media_id}/finalize", session_finalize, methods=["POST"]),
    Route("/api/transcribe", transcribe, methods=["POST"]),
    Route("/api/clip", clip, methods=["POST"]),
    Route("/api/predict", predict, methods=["POST"]),
    Mount("/sessions", app=StaticFiles(directory=SESSION_ROOT), name="sessions"),
    Mount("/static", app=StaticFiles(directory=STATIC_DIR, check_dir=False), name="static"),
]

app = Starlette(routes=routes)


if __name__ == "__main__":
    import uvicorn

    print(f"Sesi media: {SESSION_ROOT}")
    print(f"ASR: faster-whisper '{WHISPER_MODEL}' ({WHISPER_LANGUAGE}) | CUDA={_cuda_available()}")
    print(json.dumps(_health()["model"], ensure_ascii=False))
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8765")))
