"""Prediksi emosi multimodal dari media mentah (audio/video/teks) hasil rekaman live.

Semua import berat (torch/transformers/timm) dilakukan lazy supaya server UI tetap
bisa jalan walau environment model belum siap; pemanggil cukup membaca ``status``.
"""

from __future__ import annotations

import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

FACE_SIZE = 224
MAX_CLIP_FRAMES = 16
_FACE_MARGIN = 1.35
_FACE_SMOOTH_ALPHA = 0.65
_face_lock = threading.Lock()
_face_detector_state: tuple[str, Any] | None = None

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
TRAINING_ROOT = REPO_ROOT / "training"
CHECKPOINT_DIR = TRAINING_ROOT / "runs" / "checkpoints"

# Encoder yang dipakai checkpoint "hemat" di app_streamlit.py.
BACKBONES = {
    "text": "text_deberta_base",
    "audio": "audio_wavlm_base",
    "visual": "visual_emotieff_b0",
}
FUSION_ARCHS = {"early", "late", "gated_cross_attn", "mult"}


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def cut_audio(media_path: Path, out_path: Path, start: float, end: float) -> Path:
    """Potong audio 16 kHz mono dari berkas rekaman."""
    # Place -ss after -i so live/unfinalized WebM without Cues seeks accurately.
    _ffmpeg("-i", str(media_path), "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out_path))
    return out_path


def _face_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
    *,
    margin: float = _FACE_MARGIN,
) -> tuple[int, int, int, int]:
    """Square crop box around a face bbox, padded by ``margin`` inside image bounds."""
    width = max(2, int(width))
    height = max(2, int(height))
    cx = (float(x1) + float(x2)) / 2.0
    cy = (float(y1) + float(y2)) / 2.0
    side = max(float(x2) - float(x1), float(y2) - float(y1)) * float(margin)
    side = max(8.0, min(side, float(min(width, height))))
    left = max(0, min(int(round(cx - side / 2)), width - int(side)))
    top = max(0, min(int(round(cy - side / 2)), height - int(side)))
    return left, top, min(width, left + int(side)), min(height, top + int(side))


def _center_box(width: int, height: int, *, fraction: float = 0.6) -> tuple[int, int, int, int]:
    side = max(8.0, min(int(width), int(height)) * float(fraction))
    left = int((width - side) / 2)
    top = int((height - side) / 2)
    return left, top, left + int(side), top + int(side)


def _smooth_box(
    previous: tuple[float, float, float, float] | None,
    current: tuple[float, float, float, float],
    *,
    alpha: float = _FACE_SMOOTH_ALPHA,
) -> tuple[float, float, float, float]:
    if previous is None:
        return current
    w = min(1.0, max(0.0, float(alpha)))
    return tuple(w * float(o) + (1.0 - w) * float(n) for o, n in zip(previous, current, strict=True))


def _get_face_detector() -> tuple[str, Any]:
    """Lazy-load cached RetinaFace detector, with OpenCV Haar cascade fallback."""
    global _face_detector_state
    if _face_detector_state is not None:
        return _face_detector_state
    with _face_lock:
        if _face_detector_state is not None:
            return _face_detector_state
        det_onnx = Path.home() / ".insightface" / "models" / "buffalo_l" / "det_10g.onnx"
        if det_onnx.is_file():
            try:
                from insightface.app import FaceAnalysis

                app = FaceAnalysis(
                    name="buffalo_l",
                    allowed_modules=["detection"],
                    providers=["CPUExecutionProvider"],
                )
                app.prepare(ctx_id=-1, det_size=(320, 320), det_thresh=0.45)
                _face_detector_state = ("retinaface", app)
                return _face_detector_state
            except Exception:
                pass
        try:
            import cv2

            xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"
            if xml.is_file():
                cascade = cv2.CascadeClassifier(str(xml))
                if not cascade.empty():
                    _face_detector_state = ("haar", cascade)
                    return _face_detector_state
        except Exception:
            pass
        _face_detector_state = ("none", None)
        return _face_detector_state


def _detect_primary_face(kind: str, detector: Any, bgr: np.ndarray) -> tuple[float, float, float, float] | None:
    if kind == "retinaface":
        faces = detector.get(bgr)
        if not faces:
            return None
        best = max(
            faces,
            key=lambda f: max(1.0, float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1])) * float(getattr(f, "det_score", 1.0)),
        )
        x1, y1, x2, y2 = (float(v) for v in best.bbox)
        return (x1, y1, x2, y2)
    if kind == "haar":
        import cv2

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        if len(boxes) == 0:
            return None
        x, y, bw, bh = max(boxes, key=lambda b: int(b[2]) * int(b[3]))
        return (float(x), float(y), float(x + bw), float(y + bh))
    return None


def _read_video_range(media_path: Path, start: float, end: float | None) -> list[np.ndarray]:
    """Decode BGR frames for the clip; trim via ffmpeg when ``end`` is given."""
    import cv2

    def read_all(path: Path) -> list[np.ndarray]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return []
        out: list[np.ndarray] = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                out.append(frame)
        finally:
            cap.release()
        return out

    if end is None:
        return read_all(media_path)

    with tempfile.TemporaryDirectory(prefix="el_frames_") as tmp:
        trimmed = Path(tmp) / "seg.mp4"
        try:
            _ffmpeg(
                "-i",
                str(media_path),
                "-ss",
                f"{max(0.0, float(start)):.3f}",
                "-to",
                f"{float(end):.3f}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(trimmed),
            )
        except subprocess.CalledProcessError:
            return []
        return read_all(trimmed)


def extract_frames(
    media_path: Path,
    out_dir: Path,
    start: float = 0.0,
    end: float | None = None,
    *,
    max_frames: int = MAX_CLIP_FRAMES,
) -> list[Path]:
    """Ambil tepat ``max_frames`` crop wajah ``224x224`` merata dari klip video."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("f_*.jpg"):
        stale.unlink()

    raw_frames = _read_video_range(media_path, start, end)
    if not raw_frames:
        return []

    target_frames = max(1, int(max_frames))
    indices = np.linspace(0, len(raw_frames) - 1, num=target_frames, dtype=int)
    kind, detector = _get_face_detector()

    saved: list[Path] = []
    prev_box: tuple[float, float, float, float] | None = None
    last_raw_idx: int | None = None
    last_resized: np.ndarray | None = None
    for out_idx, raw_idx_val in enumerate(indices, start=1):
        raw_idx = int(raw_idx_val)
        if raw_idx == last_raw_idx and last_resized is not None:
            resized = last_resized
        else:
            bgr = raw_frames[raw_idx]
            h, w = bgr.shape[:2]
            detected = _detect_primary_face(kind, detector, bgr)
            if detected is not None:
                raw_box = _face_box(*detected, w, h)
                smoothed = _smooth_box(prev_box, tuple(float(v) for v in raw_box))
                prev_box = smoothed
                x1, y1, x2, y2 = (int(round(v)) for v in smoothed)
            elif prev_box is not None:
                x1, y1, x2, y2 = (int(round(v)) for v in prev_box)
            else:
                x1, y1, x2, y2 = _center_box(w, h)

            x1 = max(0, min(x1, w - 2))
            y1 = max(0, min(y1, h - 2))
            x2 = max(x1 + 2, min(x2, w))
            y2 = max(y1 + 2, min(y2, h))
            crop = bgr[y1:y2, x1:x2]
            resized = cv2.resize(crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
            last_raw_idx = raw_idx
            last_resized = resized
        out_path = out_dir / f"f_{out_idx:04d}.jpg"
        cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        saved.append(out_path)
    return saved


def checkpoint_status() -> dict[str, Any]:
    """Cek ketersediaan bobot tanpa memuat torch."""
    if not CHECKPOINT_DIR.is_dir():
        return {"ready": False, "reason": f"Folder checkpoint belum ada: {CHECKPOINT_DIR.relative_to(TRAINING_ROOT.parent)}"}
    checkpoints = sorted(CHECKPOINT_DIR.glob("*.pt"))
    if not checkpoints:
        return {"ready": False, "reason": "Belum ada checkpoint fusi di runs/checkpoints/. Jalankan training dulu."}
    try:
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - alasan ditampilkan ke pengguna
        return {"ready": False, "reason": f"PyTorch belum terpasang di environment ini ({type(exc).__name__})."}
    try:
        import timm  # noqa: F401
        import transformers  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return {"ready": False, "reason": f"Dependency model belum lengkap ({type(exc).__name__})."}
    return {"ready": True, "reason": "", "checkpoint": checkpoints[-1].name, "count": len(checkpoints)}


class EmotionPredictor:
    """Muat checkpoint fusi sekali, lalu prediksi per potongan klip."""

    def __init__(self) -> None:
        self._state: dict[str, Any] | None = None
        self._error: str | None = None

    def _load(self) -> dict[str, Any]:
        if self._state is not None:
            return self._state
        if self._error:
            raise RuntimeError(self._error)
        status = checkpoint_status()
        if not status["ready"]:
            self._error = status["reason"]
            raise RuntimeError(self._error)

        import torch
        from models import build_fusion_model

        path = CHECKPOINT_DIR / status["checkpoint"]
        payload = torch.load(path, map_location="cpu", weights_only=False)
        arch = payload["arch"]
        if arch not in FUSION_ARCHS:
            raise RuntimeError(f"Arsitektur fusi tidak dikenal di checkpoint: {arch}")
        params = payload.get("params", {})
        model = build_fusion_model(
            arch,
            payload["in_dims"],
            len(payload["classes"]),
            proj_dim=int(params.get("proj_dim", 256)),
            num_layers=int(params.get("num_layers", 1)),
            num_heads=int(params.get("num_heads", 4)),
            dropout=0.0,
            modality_dropout=0.0,
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()

        from backbones import MODEL_SPECS, UnimodalBackboneWrapper

        wrappers = {
            mod: UnimodalBackboneWrapper(MODEL_SPECS[key], len(payload["classes"]), for_finetune=False).eval()
            for mod, key in BACKBONES.items()
            if mod in payload["in_dims"]
        }
        self._state = {"model": model, "wrappers": wrappers, "payload": payload, "torch": torch}
        return self._state

    def predict(
        self,
        *,
        audio_path: Path | None,
        frames: list[Path],
        text: str,
        enabled: dict[str, bool],
    ) -> dict[str, Any]:
        """Kembalikan probabilitas enam kelas + bobot kontribusi per modalitas."""
        state = self._load()
        torch = state["torch"]
        payload = state["payload"]
        wrappers = state["wrappers"]
        classes = list(payload["classes"])

        inputs: dict[str, Any] = {}
        with torch.no_grad():
            if enabled.get("text") and text.strip() and "text" in wrappers:
                seq, mask = wrappers["text"].encode_sequence({"text": [text.strip()]}, torch.device("cpu"))
                inputs["text"] = (seq.float(), mask)
            if enabled.get("audio") and audio_path and "audio" in wrappers:
                import torchaudio

                wav, sr = torchaudio.load(str(audio_path))
                if wav.shape[0] > 1:
                    wav = wav.mean(dim=0, keepdim=True)
                if sr != 16000:
                    wav = torchaudio.functional.resample(wav, sr, 16000)
                seq, _ = wrappers["audio"].encode_sequence({"audio": wav.unsqueeze(0)}, torch.device("cpu"))
                inputs["audio"] = (seq.float(), None)
            if enabled.get("visual") and frames and "visual" in wrappers:
                from PIL import Image

                arr = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in frames])
                video = torch.as_tensor(arr).permute(0, 3, 1, 2).unsqueeze(0)  # [1, T, C, H, W]
                seq, _ = wrappers["visual"].encode_sequence({"video": video}, torch.device("cpu"))
                inputs["visual"] = (seq.float(), None)

        if not inputs:
            raise RuntimeError("Tidak ada modalitas yang aktif atau berhasil diekstrak.")

        seq_inputs = {m: v[0] for m, v in inputs.items()}
        masks = {m: v[1] for m, v in inputs.items() if v[1] is not None}
        with torch.no_grad():
            logits, details = state["model"](seq_inputs, masks, return_details=True)
        probs = torch.softmax(logits, dim=-1).squeeze(0).numpy().tolist()
        best = int(np.argmax(probs))

        result: dict[str, Any] = {
            "status": "ok",
            "classes": classes,
            "probs": probs,
            "prediction": classes[best],
            "confidence": probs[best],
            "modalities": sorted(inputs),
        }
        if details.get("weights"):
            result["weights"] = {m: float(w.reshape(-1)[0]) for m, w in details["weights"].items()}
        if details.get("per_modality_logits"):
            result["per_modality_probs"] = {
                m: torch.softmax(lg, dim=-1).squeeze(0).numpy().tolist()
                for m, lg in details["per_modality_logits"].items()
            }
        return result

    @staticmethod
    def unavailable_reason() -> str:
        return checkpoint_status()["reason"]


def new_workdir(prefix: str = "emotionlens-") -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))
