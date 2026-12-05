"""Prediksi emosi multimodal dari media mentah (audio/video/teks) hasil rekaman live.

Semua import berat (torch/transformers/timm) dilakukan lazy supaya server UI tetap
bisa jalan walau environment model belum siap; pemanggil cukup membaca ``status``.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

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


def extract_frames(media_path: Path, out_dir: Path, start: float, end: float, *, max_frames: int = 16) -> list[Path]:
    """Ambil ``max_frames`` crop frame merata dari potongan video."""
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = max(0.1, end - start)
    fps = min(8.0, max(1.0, max_frames / duration))
    _ffmpeg("-i", str(media_path), "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
            "-vf", f"fps={fps:.2f},scale=224:224", "-q:v", "3", str(out_dir / "f_%04d.jpg"))
    frames = sorted(out_dir.glob("f_*.jpg"))
    if len(frames) <= max_frames:
        return frames
    idx = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
    return [frames[int(i)] for i in idx]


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
