"""Prediksi emosi multimodal dari media mentah (audio/video/teks) hasil rekaman live.

Semua import berat (torch/transformers/open_clip/soundfile) dilakukan lazy supaya
server UI tetap bisa jalan walau environment model belum siap; pemanggil cukup
membaca ``checkpoint_status()``.
"""

from __future__ import annotations

import json
import os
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
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_MOD_TO_WEB = {"V": "visual", "A": "audio", "T": "text"}
_WEB_TO_MOD = {v: k for k, v in _MOD_TO_WEB.items()}
_face_lock = threading.Lock()
_face_detector_state: tuple[str, Any] | None = None

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
TRAINING_ROOT = REPO_ROOT / "training"
CHECKPOINT_DIR = TRAINING_ROOT / "runs" / "checkpoints"

FUSION_KINDS = {"F1_early", "F2_late", "F3_wlate", "F4_xattn", "F5_gated"}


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


def _resolve_checkpoint_path() -> tuple[Path | None, int]:
    """Pilih checkpoint terbaik: env override -> BEST_FUSION.json -> FUS_F5_gated.pt -> terbaru."""
    override = os.environ.get("FUSION_CHECKPOINT", "").strip()
    if override:
        cand = Path(override)
        if cand.is_file():
            return cand, 1
        return None, 0
    if not CHECKPOINT_DIR.is_dir():
        return None, 0
    checkpoints = sorted(CHECKPOINT_DIR.glob("*.pt"))
    if not checkpoints:
        return None, 0
    best_json = CHECKPOINT_DIR / "BEST_FUSION.json"
    if best_json.is_file():
        try:
            meta = json.loads(best_json.read_text(encoding="utf-8"))
            target = CHECKPOINT_DIR / str(meta.get("file", ""))
            if target.is_file():
                return target, len(checkpoints)
        except Exception:  # noqa: BLE001
            pass
    f5 = CHECKPOINT_DIR / "FUS_F5_gated.pt"
    if f5.is_file():
        return f5, len(checkpoints)
    return checkpoints[-1], len(checkpoints)


DRIVE_MODELS_URL = "https://drive.google.com/drive/folders/1lHFmVlGACkXi_0TucMhSzXgI3kiMC0GX"


def checkpoint_status() -> dict[str, Any]:
    """Cek ketersediaan bobot dan dependency inferensi."""
    override = os.environ.get("FUSION_CHECKPOINT", "").strip()
    if not override and not CHECKPOINT_DIR.is_dir():
        return {
            "ready": False,
            "reason": f"Folder checkpoint belum ada: {CHECKPOINT_DIR.relative_to(TRAINING_ROOT.parent)}. Unduh FUS_F5_gated.pt & BEST_FUSION.json dari {DRIVE_MODELS_URL}",
        }
    chosen, count = _resolve_checkpoint_path()
    if chosen is None:
        return {
            "ready": False,
            "reason": f"Belum ada checkpoint fusi di training/runs/checkpoints/. Unduh FUS_F5_gated.pt & BEST_FUSION.json dari {DRIVE_MODELS_URL}",
        }
    try:
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - alasan ditampilkan ke pengguna
        return {"ready": False, "reason": f"PyTorch belum terpasang di environment ini ({type(exc).__name__})."}
    try:
        import open_clip  # noqa: F401
        import soundfile  # noqa: F401
        import transformers  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return {"ready": False, "reason": f"Dependency model belum lengkap ({type(exc).__name__})."}
    return {"ready": True, "reason": "", "checkpoint": chosen.name, "path": str(chosen), "count": count}


def _build_fusion_network(payload: dict[str, Any], num_classes: int) -> Any:
    """Bangun modul Fusion identik dengan skrip ``run_fusion`` (c06_core.py)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ModProj(nn.Module):
        def __init__(self, din: int, d: int, drop: float, pool: str = "mean") -> None:
            super().__init__()
            self.pool = pool
            if pool == "attn":
                self.att = nn.Linear(din, 1)
            self.net = nn.Sequential(
                nn.LayerNorm(din),
                nn.Dropout(drop),
                nn.Linear(din, d),
                nn.GELU(),
                nn.Dropout(drop),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dim() == 3:
                if self.pool == "attn":
                    x = (torch.softmax(self.att(x), 1) * x).sum(1)
                else:
                    x = x.mean(1)
            return self.net(x)

    class Fusion(nn.Module):
        def __init__(self, kind: str, mods: list[str], dims: dict[str, int], hp: dict[str, Any]) -> None:
            super().__init__()
            self.kind = kind
            self.mods = list(mods)
            d = int(hp["d"])
            drop = float(hp.get("drop", 0.0))
            k = len(self.mods)
            self.proj = nn.ModuleDict(
                {m: ModProj(int(dims[m]), d, drop, str(hp.get("pool", "mean")) if m == "V" else "mean") for m in self.mods}
            )
            if kind == "F1_early":
                self.head = nn.Sequential(nn.Linear(k * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, num_classes))
            elif kind in ("F2_late", "F3_wlate"):
                self.heads = nn.ModuleDict({m: nn.Linear(d, num_classes) for m in self.mods})
                if kind == "F3_wlate":
                    self.wlogit = nn.Parameter(torch.zeros(k))
            elif kind == "F4_xattn":
                self.modemb = nn.Parameter(torch.randn(k, d) * 0.02)
                layer = nn.TransformerEncoderLayer(
                    d,
                    int(hp.get("heads", 4)),
                    dim_feedforward=d * int(hp.get("ff", 2)),
                    dropout=drop,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                self.enc = nn.TransformerEncoder(layer, int(hp.get("layers", 1)), enable_nested_tensor=False)
                self.norm = nn.LayerNorm(d)
                self.head = nn.Linear(k * d, num_classes)
            elif kind == "F5_gated":
                self.gate = nn.Linear(k * d, k * d)
                self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, num_classes))
            else:
                raise ValueError(f"Arsitektur fusion tidak dikenal: {kind}")

        def forward_with_details(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, Any]]:
            z = [self.proj[m](batch[m]) for m in self.mods]
            bsz = z[0].shape[0]
            k = len(z)
            if self.kind == "F1_early":
                lg = self.head(torch.cat(z, -1))
                return F.log_softmax(lg, -1), {}
            if self.kind in ("F2_late", "F3_wlate"):
                lgs = [self.heads[m](zi) for m, zi in zip(self.mods, z)]
                probs = torch.stack([F.softmax(lg, -1) for lg in lgs], 1)
                w = (
                    torch.softmax(self.wlogit, 0).view(1, k, 1)
                    if self.kind == "F3_wlate"
                    else torch.full((1, k, 1), 1.0 / k, device=probs.device)
                )
                logp = torch.log((probs * w).sum(1).clamp_min(1e-8))
                return logp, {
                    "weights": {m: w[0, i, 0] for i, m in enumerate(self.mods)},
                    "per_mod_logits": {m: lg for m, lg in zip(self.mods, lgs)},
                }
            if self.kind == "F4_xattn":
                tok = self.norm(self.enc(torch.stack(z, 1) + self.modemb))
                lg = self.head(tok.flatten(1))
                return F.log_softmax(lg, -1), {}
            g = torch.sigmoid(self.gate(torch.cat(z, -1))).view(bsz, k, -1)
            lg = self.head((g * torch.tanh(torch.stack(z, 1))).sum(1))
            return F.log_softmax(lg, -1), {"gate": g}

    kind = str(payload["kind"])
    if kind not in FUSION_KINDS:
        raise RuntimeError(f"Arsitektur fusi tidak dikenal di checkpoint: {kind}")
    return Fusion(kind, list(payload["mods"]), dict(payload["dims"]), dict(payload["hp"]))


class EmotionPredictor:
    """Muat checkpoint fusi dan encoder beku sekali, lalu prediksi per potongan klip."""

    def __init__(self) -> None:
        self._load_lock = threading.Lock()
        self._state: dict[str, Any] | None = None
        self._error: str | None = None

    def _load(self) -> dict[str, Any]:
        if self._state is not None:
            return self._state
        with self._load_lock:
            if self._state is not None:
                return self._state
            if self._error:
                raise RuntimeError(self._error)
            status = checkpoint_status()
            if not status["ready"]:
                self._error = status["reason"]
                raise RuntimeError(self._error)

            import open_clip
            import torch
            from transformers import AutoModel, AutoTokenizer

            path = Path(status["path"])
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if "kind" not in payload:
                raise RuntimeError(f"Format checkpoint tidak kompatibel (butuh field 'kind'): {path.name}")

            classes = list(payload["classes"])
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            use_bf16 = device.type == "cuda" and bool(torch.cuda.is_bf16_supported())

            model = _build_fusion_network(payload, len(classes))
            model.load_state_dict(payload["state_dict"], strict=True)
            model.to(device).eval()

            enc_specs = dict(payload["encoders"])
            mods = list(payload["mods"])
            encoders: dict[str, Any] = {}
            tokenizers: dict[str, Any] = {}
            for m in mods:
                spec = enc_specs[m]
                if spec["kind"] == "openclip":
                    clip_model = open_clip.create_model(spec["name"], pretrained=spec.get("pretrained") or "openai")
                    encoders[m] = clip_model.visual.to(device).eval()
                elif spec["kind"] == "hf_audio":
                    encoders[m] = AutoModel.from_pretrained(spec["name"]).to(device).eval()
                elif spec["kind"] == "hf_text":
                    tokenizers[m] = AutoTokenizer.from_pretrained(spec["name"])
                    encoders[m] = AutoModel.from_pretrained(spec["name"]).to(device).eval()
                else:
                    raise RuntimeError(f"Tipe encoder tidak dikenal: {spec['kind']}")

            mu = {m: payload["mu"][m].float().to(device) for m in mods}
            sd = {m: payload["sd"][m].float().clamp_min(1e-5).to(device) for m in mods}
            clip_mean = torch.tensor(_CLIP_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
            clip_std = torch.tensor(_CLIP_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

            self._state = {
                "model": model,
                "encoders": encoders,
                "tokenizers": tokenizers,
                "payload": payload,
                "mu": mu,
                "sd": sd,
                "clip_mean": clip_mean,
                "clip_std": clip_std,
                "device": device,
                "use_bf16": use_bf16,
                "torch": torch,
            }
            return self._state

    def _encode_visual(self, state: dict[str, Any], frames: list[Path], n_frames: int) -> Any:
        from PIL import Image

        torch = state["torch"]
        device = state["device"]
        indices = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
        arrays: list[np.ndarray] = []
        for idx in indices:
            with Image.open(frames[int(idx)]) as im:
                rgb = im.convert("RGB")
                if rgb.size != (FACE_SIZE, FACE_SIZE):
                    rgb = rgb.resize((FACE_SIZE, FACE_SIZE), Image.Resampling.BICUBIC)
                arrays.append(np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1))
        arr_u8 = np.stack(arrays)  # [T, 3, 224, 224]
        x = torch.from_numpy(np.ascontiguousarray(arr_u8)).to(device).float().div_(255.0)
        x = (x - state["clip_mean"]) / state["clip_std"]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=state["use_bf16"]):
            feats = state["encoders"]["V"](x)
        feats = feats.float().view(1, n_frames, -1)
        return (feats - state["mu"]["V"].view(1, 1, -1)) / state["sd"]["V"].view(1, 1, -1)

    def _encode_audio(self, state: dict[str, Any], audio_path: Path, sr_target: int, max_sec: float) -> Any | None:
        import soundfile as sf
        import torchaudio

        torch = state["torch"]
        device = state["device"]
        wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if len(wav) == 0:
            return None
        if int(sr) != int(sr_target):
            wav = torchaudio.functional.resample(torch.from_numpy(wav), int(sr), int(sr_target)).numpy()
        mx = int(float(max_sec) * int(sr_target))
        if mx > 0 and len(wav) > mx:
            s0 = (len(wav) - mx) // 2
            wav = wav[s0:s0 + mx]
        orig_len = len(wav)
        if orig_len < 400:
            wav = np.pad(wav, (0, 400 - orig_len))
        wav = (wav - wav.mean()) / (wav.std() + 1e-7)

        x = torch.from_numpy(wav.astype(np.float32)).unsqueeze(0).to(device)
        lens = torch.tensor([orig_len], dtype=torch.long, device=device)
        enc = state["encoders"]["A"]
        tm = x.shape[1]
        use_mask = getattr(enc.config, "feat_extract_norm", "group") == "layer"
        att = (torch.arange(tm, device=device)[None] < lens[:, None]).long() if use_mask else None
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=state["use_bf16"]):
            h = enc(x, attention_mask=att).last_hidden_state
        try:
            ol = enc._get_feat_extract_output_lengths(lens)
        except Exception:  # noqa: BLE001
            ol = (lens.float() / max(1, tm) * h.shape[1]).round().long()
        ol = ol.clamp(1, h.shape[1])
        mask = (torch.arange(h.shape[1], device=device)[None] < ol[:, None]).float().unsqueeze(-1)
        h = h.float()
        mean = (h * mask).sum(1) / mask.sum(1)
        var = (((h - mean[:, None]) ** 2) * mask).sum(1) / mask.sum(1)
        feats = torch.cat([mean, var.clamp_min(1e-6).sqrt()], dim=1)
        return (feats - state["mu"]["A"].view(1, -1)) / state["sd"]["A"].view(1, -1)

    def _encode_text(self, state: dict[str, Any], text: str, max_len: int) -> Any:
        torch = state["torch"]
        device = state["device"]
        tok = state["tokenizers"]["T"]
        enc = tok([text], padding=True, truncation=True, max_length=int(max_len), return_tensors="pt")
        ids = enc["input_ids"].to(device)
        att = enc["attention_mask"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=state["use_bf16"]):
            h = state["encoders"]["T"](input_ids=ids, attention_mask=att).last_hidden_state
        h = h.float()
        mask = att.unsqueeze(-1).float()
        feats = (h * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        return (feats - state["mu"]["T"].view(1, -1)) / state["sd"]["T"].view(1, -1)

    def predict(
        self,
        *,
        audio_path: Path | None,
        frames: list[Path],
        text: str,
        enabled: dict[str, bool],
    ) -> dict[str, Any]:
        """Kembalikan probabilitas enam kelas + kontribusi per modalitas."""
        state = self._load()
        torch = state["torch"]
        payload = state["payload"]
        classes = list(payload["classes"])
        mods = list(payload["mods"])
        dims = dict(payload["dims"])
        device = state["device"]
        n_frames = int(payload.get("n_frames", MAX_CLIP_FRAMES))
        audio_cfg = payload.get("audio") or {}
        sr_target = int(audio_cfg.get("sr", 16000))
        max_sec = float(audio_cfg.get("max_sec", 10.0))
        text_max_len = int(payload.get("text_max_len", 128))

        inputs: dict[str, Any] = {}
        active_mods: list[str] = []
        with torch.inference_mode():
            if "V" in mods:
                if enabled.get("visual") and frames:
                    inputs["V"] = self._encode_visual(state, frames, n_frames)
                    active_mods.append("V")
                else:
                    inputs["V"] = torch.zeros((1, n_frames, int(dims["V"])), dtype=torch.float32, device=device)

            if "A" in mods:
                if enabled.get("audio") and audio_path and audio_path.is_file():
                    aud_feat = self._encode_audio(state, audio_path, sr_target, max_sec)
                    if aud_feat is not None:
                        inputs["A"] = aud_feat
                        active_mods.append("A")
                if "A" not in inputs:
                    inputs["A"] = torch.zeros((1, int(dims["A"])), dtype=torch.float32, device=device)

            if "T" in mods:
                clean_text = (text or "").strip()
                if enabled.get("text") and clean_text:
                    inputs["T"] = self._encode_text(state, clean_text, text_max_len)
                    active_mods.append("T")
                else:
                    inputs["T"] = torch.zeros((1, int(dims["T"])), dtype=torch.float32, device=device)

            if not active_mods:
                raise RuntimeError("Tidak ada modalitas yang aktif atau berhasil diekstrak.")

            logp, details = state["model"].forward_with_details(inputs)
            probs = logp.exp().squeeze(0).detach().cpu().numpy().tolist()

            weights: dict[str, float] = {}
            per_modality_probs: dict[str, list[float]] = {}
            if "weights" in details:
                raw_w = {m: float(details["weights"][m].item()) for m in active_mods if m in details["weights"]}
                total_w = sum(raw_w.values())
                if total_w > 0:
                    weights = {_MOD_TO_WEB[m]: v / total_w for m, v in raw_w.items()}
            elif "gate" in details:
                gate = details["gate"]  # [1, k, d]
                raw_w = {m: float(gate[0, mods.index(m)].mean().item()) for m in active_mods}
                total_w = sum(raw_w.values())
                if total_w > 0:
                    weights = {_MOD_TO_WEB[m]: v / total_w for m, v in raw_w.items()}

            if "per_mod_logits" in details:
                for m in active_mods:
                    lg = details["per_mod_logits"][m]
                    per_modality_probs[_MOD_TO_WEB[m]] = torch.softmax(lg, -1).squeeze(0).detach().cpu().numpy().tolist()
            elif active_mods:
                # Evaluasi satu modalitas aktif per baris dengan modalitas lain nol (rata-rata train).
                bsz = len(active_mods)
                batch_only = {}
                for m in mods:
                    zeros = torch.zeros((bsz, *inputs[m].shape[1:]), dtype=torch.float32, device=device)
                    for row_idx, active_m in enumerate(active_mods):
                        if m == active_m:
                            zeros[row_idx] = inputs[m][0]
                    batch_only[m] = zeros
                only_logp, _ = state["model"].forward_with_details(batch_only)
                only_probs = only_logp.exp().detach().cpu().numpy()
                for row_idx, active_m in enumerate(active_mods):
                    per_modality_probs[_MOD_TO_WEB[active_m]] = only_probs[row_idx].tolist()

        best = int(np.argmax(probs))
        result: dict[str, Any] = {
            "status": "ok",
            "classes": classes,
            "probs": probs,
            "prediction": classes[best],
            "confidence": float(probs[best]),
            "modalities": sorted(_MOD_TO_WEB[m] for m in active_mods),
        }
        if weights:
            result["weights"] = weights
        if per_modality_probs:
            result["per_modality_probs"] = per_modality_probs
        return result

    @staticmethod
    def unavailable_reason() -> str:
        return checkpoint_status()["reason"]


def new_workdir(prefix: str = "emotionlens-") -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))
