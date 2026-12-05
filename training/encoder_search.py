"""Shared, leakage-aware runner used by the per-modality encoder notebooks."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.metadata
import json
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from training.data_pipeline import PRIMARY_CLASSES, read_audio, read_face_frames

LABEL_TO_INDEX = {label: index for index, label in enumerate(PRIMARY_CLASSES)}

MODEL_REGISTRY: dict[str, dict[str, dict[str, Any]]] = {
    "text": {
        "bert-base-uncased": {
            "repo": "google-bert/bert-base-uncased",
            "revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
            "pretrained_from": "BooksCorpus + English Wikipedia; BERT MLM+NSP",
            "params_m": 110.1,
            "gmac": None,
            "input_size": "128 tokens max",
        },
        "electra-base-discriminator": {
            "repo": "google/electra-base-discriminator",
            "revision": "1ae76a97c7e84a4e640876a07453fccd636f0667",
            "pretrained_from": "BooksCorpus + English Wikipedia; replaced-token detection",
            "params_m": 110.0,
            "gmac": None,
            "input_size": "128 tokens max",
        },
        "bert-base-uncased-emotion": {
            "repo": "bhadresh-savani/bert-base-uncased-emotion",
            "revision": "2239260e8af55d3ec50964756866c7ac0b0cc718",
            "pretrained_from": "BooksCorpus + English Wikipedia; emotion-pretrained (bhadresh-savani)",
            "params_m": 109.5,
            "gmac": None,
            "input_size": "128 tokens max",
        },
        "roberta-base-emotion": {
            "repo": "cardiffnlp/twitter-roberta-base-emotion-multilabel-latest",
            "revision": "30a56d88e47e493f08f93c786d49c526550b55b9",
            "pretrained_from": "Twitter RoBERTa; emotion-multilabel-pretrained (CardiffNLP)",
            "params_m": 124.6,
            "gmac": None,
            "input_size": "128 tokens max",
        },
    },
    "audio": {
        "wav2vec2-base": {
            "repo": "facebook/wav2vec2-base",
            "revision": "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8",
            "pretrained_from": "LibriSpeech 960 h; contrastive masked prediction",
            "params_m": 94.4,
            "gmac": None,
            "input_size": "16 kHz waveform; dynamic length",
        },
        "hubert-base-ls960": {
            "repo": "facebook/hubert-base-ls960",
            "revision": "dba3bb02fda4248b6e082697eee756de8fe8aa8a",
            "pretrained_from": "LibriSpeech 960 h; masked hidden-unit prediction",
            "params_m": 94.7,
            "gmac": None,
            "input_size": "16 kHz waveform; dynamic length",
        },
        "wav2vec2-base-superb-er": {
            "repo": "superb/wav2vec2-base-superb-er",
            "revision": "441a7599c3b22107314dcbd9166621c5c83f2cc5",
            "pretrained_from": "LibriSpeech 960h + IEMOCAP SER (SUPERB-ER)",
            "params_m": 94.4,
            "gmac": None,
            "input_size": "16 kHz waveform; dynamic length",
        },
        "hubert-base-superb-er": {
            "repo": "superb/hubert-base-superb-er",
            "revision": "bac0e14e92f7f9fd56671c5060e572e883cad667",
            "pretrained_from": "LibriSpeech 960h + IEMOCAP SER (SUPERB-ER)",
            "params_m": 94.4,
            "gmac": None,
            "input_size": "16 kHz waveform; dynamic length",
        },
        "wavlm-base": {
            "repo": "microsoft/wavlm-base",
            "revision": "efa81aae7ff777e464159e0f877d54eac5b84f81",
            "pretrained_from": "LibriSpeech 960 h; masked speech denoising + gated rel pos",
            "params_m": 94.7,
            "gmac": None,
            "input_size": "16 kHz waveform; dynamic length",
        },
        "unispeech-sat-base": {
            "repo": "microsoft/unispeech-sat-base",
            "revision": "ca010627e5d232d9179ebdcd615eaa02cea382ed",
            "pretrained_from": "LibriSpeech 960 h; speaker-aware contrastive prediction",
            "params_m": 94.7,
            "gmac": None,
            "input_size": "16 kHz waveform; dynamic length",
        },
        "wavlm-base-plus": {
            "repo": "microsoft/wavlm-base-plus",
            "revision": "4c66d4806a428f2e922ccfa1a962776e232d487b",
            "pretrained_from": "Mix 94k h (Libri-Light 60k + GigaSpeech 10k + VoxPopuli 24k); masked speech denoising + gated rel pos",
            "params_m": 94.7,
            "gmac": None,
            "input_size": "16 kHz waveform; dynamic length",
        },
    },
    "visual": {
        "convnext-tiny": {
            "repo": "timm/convnext_tiny.fb_in1k",
            "timm_name": "convnext_tiny.fb_in1k",
            "revision": "b43a6303c9fcf176d2d707478a128c2c91e93528",
            "pretrained_from": "ImageNet-1K",
            "params_m": 28.6,
            "gmac": 4.5,
            "input_size": "224x224; up to 16 face frames",
        },
        "swin-tiny": {
            "repo": "timm/swin_tiny_patch4_window7_224.ms_in1k",
            "timm_name": "swin_tiny_patch4_window7_224.ms_in1k",
            "revision": "4cc3a7275b50b53a7bec45f32c236ebe64227cff",
            "pretrained_from": "ImageNet-1K",
            "params_m": 28.5,
            "gmac": 4.5,
            "input_size": "224x224; up to 16 face frames",
        },
        "deit-small": {
            "repo": "timm/deit_small_patch16_224.fb_in1k",
            "timm_name": "deit_small_patch16_224.fb_in1k",
            "revision": "91327a9c99f98fe6b524cd4d397b7226b80e1365",
            "pretrained_from": "ImageNet-1K; non-distilled DeiT-Small",
            "params_m": 22.1,
            "gmac": 4.6,
            "input_size": "224x224; up to 16 face frames",
        },
        "enet-b0-vgaf": {
            "backend": "emotieff",
            "emotieff_model": "enet_b0_8_best_vgaf",
            "repo": "sb-ai-lab/EmotiEffLib",
            "timm_name": "tf_efficientnet_b0.ns_jft_in1k",
            "revision": "sha256:95aafb39b8bb87964f45e208b9ab31e276e3e5278678db4961d18e6a1b42a141",
            "pretrained_from": "AffectNet + VGAF (EmotiEffLib enet_b0_8_best_vgaf)",
            "params_m": 4.0,
            "gmac": None,
            "image_size": 224,
            "input_size": "224x224; up to 16 face frames",
        },
        "enet-b2-8": {
            "backend": "emotieff",
            "emotieff_model": "enet_b2_8",
            "repo": "sb-ai-lab/EmotiEffLib",
            "timm_name": "tf_efficientnet_b2.ns_jft_in1k",
            "revision": "sha256:20c8bb3ae6dace81b2ac51c8418bee508d86f14006566ecdfafdfd6d6acba14d",
            "pretrained_from": "AffectNet (EmotiEffLib enet_b2_8)",
            "params_m": 7.7,
            "gmac": None,
            "image_size": 260,
            "input_size": "260x260 (resized from 224x224); up to 16 face frames",
        },
        "farl-vit-b16": {
            "backend": "hf_clip_vision",
            "repo": "Green-Sky/FaRL-Base-Patch16-LAIONFace20M-ep64",
            "revision": "660bf20b4a48a1055aec17c9e07dbd26f5cc039f",
            "pretrained_from": "LAION-Face 20M (FaRL ViT-B/16 ep64)",
            "params_m": 85.8,
            "gmac": None,
            "image_size": 224,
            "input_size": "224x224; up to 16 face frames",
        },
        "clip-vit-b16": {
            "backend": "hf_clip_vision",
            "repo": "openai/clip-vit-base-patch16",
            "revision": "57c216476eefef5ab752ec549e440a49ae4ae5f3",
            "pretrained_from": "WIT 400M (OpenAI CLIP ViT-B/16)",
            "params_m": 85.8,
            "gmac": None,
            "image_size": 224,
            "input_size": "224x224; up to 16 face frames",
        },
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_prepared(manifest_path: Path, folds_path: Path, meta_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fail closed if this laptop does not have the canonical manifest/splits."""
    manifest_path, folds_path, meta_path = map(Path, (manifest_path, folds_path, meta_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_manifest_hash = sha256_file(manifest_path)
    actual_folds_hash = sha256_file(folds_path)
    if actual_manifest_hash != meta["manifest_sha256"]:
        raise ValueError("manifest.csv hash berbeda dari prepare_meta.json")
    if actual_folds_hash != meta["folds_sha256"]:
        raise ValueError("folds.csv hash berbeda dari prepare_meta.json")

    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    folds = pd.read_csv(folds_path, keep_default_na=False)
    if len(manifest) != int(meta["n_clips"]):
        raise ValueError("jumlah baris manifest tidak cocok dengan prepare_meta.json")
    if int(manifest["include_primary"].astype(str).str.lower().eq("true").sum()) != int(meta["n_primary_6"]):
        raise ValueError("jumlah klip primary_6 tidak cocok dengan prepare_meta.json")
    expected_fold_rows = len(manifest) * int(meta["outer_folds"])
    if len(folds) != expected_fold_rows:
        raise ValueError(f"folds.csv harus berisi {expected_fold_rows} baris")
    if folds.duplicated(["clip_id", "outer_fold"]).any():
        raise ValueError("clip_id/outer_fold duplikat di folds.csv")

    primary = manifest.loc[manifest["include_primary"].astype(str).str.lower().eq("true")].copy()
    primary["label_idx_6"] = primary["label"].map(LABEL_TO_INDEX)
    if primary["label_idx_6"].isna().any():
        raise ValueError("label primary tidak sesuai urutan enam kelas yang dikunci")
    all_rows = folds.merge(manifest[["clip_id", "film_id"]], on="clip_id", suffixes=("_fold", "_manifest"), validate="many_to_one")
    if not all_rows["film_id_fold"].eq(all_rows["film_id_manifest"]).all():
        raise ValueError("film_id folds.csv tidak cocok dengan manifest.csv")
    primary_rows = folds.merge(primary[["clip_id", "label"]], on="clip_id", validate="many_to_one")
    for fold_id, group in all_rows.groupby("outer_fold"):
        if group.groupby("film_id_manifest")["role"].nunique().max() != 1:
            raise ValueError(f"film leakage pada outer fold {fold_id}")
        for role in ("train", "validation", "test"):
            role_labels = primary_rows.loc[
                primary_rows["outer_fold"].eq(fold_id) & primary_rows["role"].eq(role), "label"
            ]
            if set(role_labels) != set(PRIMARY_CLASSES):
                raise ValueError(f"outer fold {fold_id} role {role} tidak punya semua kelas")
    return primary.reset_index(drop=True), folds, meta


def rank_from_validation(records: list[dict[str, Any]], *, metric: str = "val_macro_f1") -> list[str]:
    """Rank models by validation records only; test metrics are never an input."""
    frame = pd.DataFrame(records)
    if not {"candidate", metric} <= set(frame.columns):
        raise ValueError(f"records harus memiliki candidate dan {metric}")
    return (
        frame.groupby("candidate", sort=False)[metric]
        .mean()
        .sort_values(ascending=False, kind="stable")
        .index.astype(str)
        .tolist()
    )


def _resolve_modality_value(config: dict[str, Any], key: str, modality: str, default: Any = None) -> Any:
    value = config.get(key, default)
    if isinstance(value, dict):
        return value.get(modality, default)
    return value


def _attach_dialog_context(primary: pd.DataFrame, manifest_path: Path, window: int) -> pd.DataFrame:
    """Attach same-film, same-scene preceding utterance(s) without cross-film leakage."""
    window = int(window)
    if window <= 0:
        return primary
    full = pd.read_csv(manifest_path, keep_default_na=False)
    required = {"clip_id", "film_id", "scene_id", "start_s", "text"}
    missing = required - set(full.columns)
    if missing:
        raise ValueError(f"manifest.csv butuh kolom {sorted(missing)} untuk dialog_context_window={window}")
    ordered = full[["clip_id", "film_id", "scene_id", "start_s", "text"]].copy()
    ordered["clip_id"] = ordered["clip_id"].astype(str)
    ordered["_start_num"] = pd.to_numeric(ordered["start_s"], errors="raise")
    ordered = ordered.sort_values(["film_id", "scene_id", "_start_num", "clip_id"], kind="stable")
    grouped = ordered.groupby(["film_id", "scene_id"], sort=False)["text"]
    prev_parts = [grouped.shift(offset).fillna("").astype(str).tolist() for offset in range(window, 0, -1)]
    ordered["prev_text"] = [
        " ".join(part.strip() for part in parts if part.strip())
        for parts in zip(*prev_parts, strict=True)
    ]
    out = primary.copy()
    out["clip_id"] = out["clip_id"].astype(str)
    out = out.drop(columns=["prev_text"], errors="ignore").merge(
        ordered[["clip_id", "prev_text"]], on="clip_id", how="left", validate="one_to_one",
    )
    out["prev_text"] = out["prev_text"].fillna("").astype(str)
    return out


class ModalityDataset:
    """Decode only the selected modality; avoids loading all media for every run."""

    def __init__(self, frame: pd.DataFrame, dataset_dir: Path, modality: str, include_labels: bool = True) -> None:
        self.frame = frame.reset_index(drop=True)
        self.root = Path(dataset_dir).resolve()
        self.modality = modality
        self.include_labels = include_labels
        # Pre-extract plain Python lists so threaded prefetch is 100% thread-safe & fast.
        self._clip_ids: list[str] = self.frame["clip_id"].astype(str).tolist()
        self._labels: list[int] | None = (
            self.frame["label_idx_6"].astype(int).tolist() if include_labels else None
        )
        self._prev_texts: list[str] | None = (
            self.frame["prev_text"].astype(str).tolist()
            if modality == "text" and "prev_text" in self.frame.columns
            else None
        )
        if modality == "text":
            self._payloads: list[str] = self.frame["text"].astype(str).tolist()
        elif modality == "audio":
            self._payloads = self.frame["audio_path"].astype(str).tolist()
        elif modality == "visual":
            self._payloads = self.frame["face_path"].astype(str).tolist()
        else:
            raise ValueError(f"modalitas tidak dikenal: {modality}")

    def __len__(self) -> int:
        return len(self._clip_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        from training.data_pipeline import N_FACE_FRAMES

        sample: dict[str, Any] = {"clip_id": self._clip_ids[index]}
        if self._labels is not None:
            sample["label"] = self._labels[index]
        if self.modality == "text":
            sample["text"] = self._payloads[index]
            if self._prev_texts is not None:
                sample["prev_text"] = self._prev_texts[index]
        elif self.modality == "audio":
            sample["audio"] = read_audio(self._path(self._payloads[index]))
        elif self.modality == "visual":
            sample["frames"] = read_face_frames(self._path(self._payloads[index]), max_frames=N_FACE_FRAMES)
        else:
            raise ValueError(f"modalitas tidak dikenal: {self.modality}")
        return sample

    def _path(self, relative: str) -> Path:
        path = (self.root / str(relative)).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as error:
            raise ValueError(f"path media keluar dari dataset: {relative}") from error
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"media hilang/kosong: {path}")
        return path


def collate_samples(
    samples: list[dict[str, Any]],
    modality: str,
    processor: Any,
    *,
    max_audio_seconds: float | None = 20.0,
    max_text_length: int = 128,
) -> dict[str, Any]:
    import torch

    result: dict[str, Any] = {
        "clip_id": [sample["clip_id"] for sample in samples],
    }
    if "label" in samples[0]:
        result["labels"] = torch.tensor([sample["label"] for sample in samples], dtype=torch.long)
    if modality == "text":
        max_len = int(max_text_length)
        if any(str(sample.get("prev_text", "")).strip() for sample in samples):
            encoded = []
            for sample in samples:
                prev = str(sample.get("prev_text", "")).strip()
                text = str(sample["text"])
                item = None
                if prev:
                    try:
                        item = processor(prev, text, truncation="only_first", max_length=max_len)
                    except Exception:  # noqa: BLE001 - HF tokenizers raise base Exception when target alone exceeds max_len
                        item = None
                if item is None:
                    item = processor(text, truncation=True, max_length=max_len)
                encoded.append(item)
            result["inputs"] = dict(processor.pad(encoded, padding=True, return_tensors="pt"))
        else:
            result["inputs"] = dict(processor(
                [sample["text"] for sample in samples], padding=True, truncation=True,
                max_length=max_len, return_tensors="pt",
            ))
    elif modality == "audio":
        audio_kwargs: dict[str, Any] = {
            "sampling_rate": 16_000,
            "padding": True,
            "return_attention_mask": True,
            "return_tensors": "pt",
        }
        if max_audio_seconds is not None and max_audio_seconds > 0:
            audio_kwargs["truncation"] = True
            audio_kwargs["max_length"] = int(16_000 * max_audio_seconds)
        result["inputs"] = dict(processor(
            [sample["audio"] for sample in samples], **audio_kwargs,
        ))
    else:
        result["frames"] = [sample["frames"] for sample in samples]
    return result


def _cleanup_cuda(*objs: Any) -> None:
    """Release CUDA module/tensor references aggressively to prevent VRAM leaks."""
    import torch

    for obj in objs:
        if isinstance(obj, torch.nn.Module):
            with contextlib.suppress(RuntimeError):
                obj.to("cpu")
        elif isinstance(obj, torch.optim.Optimizer):
            obj.state.clear()
    del objs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def _compute_memory_fraction(total_vram_gib: float, vram_limit_gb: float | None) -> float | None:
    """Compute a safe CUDA per-process memory fraction for the requested GiB cap."""
    if vram_limit_gb is None or total_vram_gib <= 0:
        return None
    limit = float(vram_limit_gb)
    if limit <= 0:
        raise ValueError(f"vram_limit_gb harus > 0, diterima: {vram_limit_gb}")
    if limit >= total_vram_gib:
        return None
    return min(max(limit / total_vram_gib, 0.10), 0.97)


def _apply_vram_limit(
    device: Any,
    vram_limit_gb: float | None,
    vram_fraction: float | None = None,
) -> float | None:
    """Apply an explicit per-process VRAM ceiling and predictable cuDNN settings on CUDA."""
    import torch

    if device.type != "cuda":
        return None
    # Input lengths (frames/waveforms) vary per clip; disable cuDNN autotuner workspace bloat.
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    total_vram_gib = torch.cuda.get_device_properties(dev_idx).total_memory / 2**30
    fraction = _compute_memory_fraction(total_vram_gib, vram_limit_gb)
    if fraction is None and vram_fraction is not None:
        fraction = min(max(float(vram_fraction), 0.10), 0.97)
    if fraction is not None:
        torch.cuda.set_per_process_memory_fraction(fraction, device=dev_idx)
        capped_gib = total_vram_gib * fraction
        print(
            f"VRAM guard active: capped at {capped_gib:.2f} GiB "
            f"({fraction * 100:.1f}% of {total_vram_gib:.2f} GiB)"
        )
    return fraction


def _vram_stats_gib(device: Any) -> tuple[float, float, float]:
    """Return (current_allocated_gib, peak_allocated_gib, peak_reserved_gib)."""
    import torch

    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0, 0.0, 0.0
    gib = float(2**30)
    return (
        torch.cuda.memory_allocated(device) / gib,
        torch.cuda.max_memory_allocated(device) / gib,
        torch.cuda.max_memory_reserved(device) / gib,
    )


def _move_batch(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    moved = dict(batch)
    for key, value in moved.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device, non_blocking=True)
        elif key == "inputs" and isinstance(value, dict):
            moved[key] = {name: tensor.to(device, non_blocking=True) for name, tensor in value.items()}
    return moved


def _pool_mean_std(sequence: Any, mask: Any) -> Any:
    import torch

    weights = mask.to(dtype=sequence.dtype).unsqueeze(-1)
    count = weights.sum(dim=1).clamp_min(1.0)
    mean = (sequence * weights).sum(dim=1) / count
    variance = (((sequence - mean.unsqueeze(1)) ** 2) * weights).sum(dim=1) / count
    return torch.cat((mean, variance.clamp_min(1e-8).sqrt()), dim=-1)


def _build_attentive_pool(dim: int):
    import torch
    from torch import nn

    class AttentiveStatsPool(nn.Module):
        """Lightweight attention pooling over frame embeddings -> [weighted_mean; weighted_std]."""

        def __init__(self, feat_dim: int) -> None:
            super().__init__()
            hidden = max(32, feat_dim // 2)
            self.attn = nn.Sequential(
                nn.Linear(feat_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, 1),
            )
            nn.init.zeros_(self.attn[-1].weight)
            nn.init.zeros_(self.attn[-1].bias)

        def forward(self, sequence: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
            x = sequence.float()
            scores = self.attn(x).squeeze(-1)
            if pad_mask is not None:
                scores = scores.masked_fill(pad_mask, -1e4)
            weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
            mean = (x * weights).sum(dim=1)
            variance = (((x - mean.unsqueeze(1)) ** 2) * weights).sum(dim=1).clamp_min(1e-6)
            return torch.cat((mean, variance.sqrt()), dim=-1)

    return AttentiveStatsPool(dim)


def _build_hf_clip_vision_wrapper(vision_model: Any):
    from torch import nn

    class HFCLIPVisionWrapper(nn.Module):
        def __init__(self, model: Any) -> None:
            super().__init__()
            self.vision_model = model
            self.num_features = int(model.config.hidden_size)

        def forward(self, pixel_values: Any) -> Any:
            return self.vision_model(pixel_values=pixel_values).pooler_output

        def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
            if hasattr(self.vision_model, "gradient_checkpointing_enable"):
                self.vision_model.gradient_checkpointing_enable(**kwargs)

    return HFCLIPVisionWrapper(vision_model)


def _encode_visual_frames(
    encoder: Any,
    frames_list: list[Any],
    image_stats: tuple[Any, Any],
    *,
    frame_chunk: int = 8,
    image_size: int | None = None,
) -> tuple[Any, list[int]]:
    import torch

    mean, std = image_stats
    lengths = [len(frames) for frames in frames_list]
    if all(isinstance(frames, np.ndarray) for frames in frames_list):
        packed = np.concatenate([np.ascontiguousarray(frames) for frames in frames_list], axis=0)
        raw = torch.from_numpy(packed)
    else:
        raw = torch.cat([torch.as_tensor(frames) for frames in frames_list], dim=0)
    # Transfer compact uint8 across the batch in one copy, then resize/normalize on GPU.
    frame_tensor = raw.to(device=mean.device, non_blocking=True).to(dtype=torch.float32).div_(255.0)
    del raw
    if image_size is not None and (frame_tensor.shape[-2] != image_size or frame_tensor.shape[-1] != image_size):
        frame_tensor = torch.nn.functional.interpolate(
            frame_tensor,
            size=(int(image_size), int(image_size)),
            mode="bilinear",
            align_corners=False,
        )
    frame_tensor = (frame_tensor - mean) / std
    if len(frame_tensor) <= frame_chunk:
        all_embeddings = encoder(frame_tensor)
    else:
        chunks = [
            encoder(frame_tensor[start:start + frame_chunk])
            for start in range(0, len(frame_tensor), frame_chunk)
        ]
        all_embeddings = torch.cat(chunks, dim=0)
        del chunks
    del frame_tensor
    return all_embeddings, lengths


def _pool_visual_sequences(
    all_embeddings: Any,
    lengths: list[int],
    pool: Any = None,
) -> Any:
    import torch

    if pool is None:
        pooled: list[Any] = []
        for sequence in torch.split(all_embeddings, lengths, dim=0):
            mean_v = sequence.mean(dim=0)
            var_v = ((sequence - mean_v.unsqueeze(0)) ** 2).mean(dim=0)
            pooled.append(torch.cat((mean_v, var_v.clamp_min(1e-8).sqrt()), dim=-1))
        return torch.stack(pooled)

    max_len = max(lengths)
    feat_dim = all_embeddings.shape[-1]
    padded = all_embeddings.new_zeros((len(lengths), max_len, feat_dim))
    pad_mask = torch.ones((len(lengths), max_len), dtype=torch.bool, device=all_embeddings.device)
    for index, sequence in enumerate(torch.split(all_embeddings, lengths, dim=0)):
        seq_len = len(sequence)
        padded[index, :seq_len] = sequence
        pad_mask[index, :seq_len] = False
    return pool(padded, pad_mask)


def _encode_batch(
    encoder: Any,
    batch: dict[str, Any],
    modality: str,
    image_stats: tuple[Any, Any] | None = None,
    frame_chunk: int = 8,
    image_size: int | None = None,
    pool: Any = None,
) -> Any:
    import torch

    if modality == "text":
        model_inputs = batch["inputs"]
        output = encoder(**model_inputs).last_hidden_state
        mask = model_inputs.get("attention_mask")
        if mask is None:
            return output.mean(dim=1)
        weights = mask.to(dtype=output.dtype).unsqueeze(-1)
        return (output * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    if modality == "audio":
        model_inputs = batch["inputs"]
        output = encoder(**model_inputs).last_hidden_state
        input_mask = model_inputs.get("attention_mask")
        if input_mask is None:
            mask = torch.ones(output.shape[:2], dtype=torch.bool, device=output.device)
        else:
            mask = encoder._get_feature_vector_attention_mask(
                output.shape[1], input_mask.to(dtype=torch.long)
            ).to(dtype=torch.bool)
        return _pool_mean_std(output, mask)

    all_embeddings, lengths = _encode_visual_frames(
        encoder,
        batch["frames"],
        image_stats,  # type: ignore[arg-type]
        frame_chunk=frame_chunk,
        image_size=image_size,
    )
    pooled = _pool_visual_sequences(all_embeddings, lengths, pool=pool)
    del all_embeddings
    return pooled


def _load_encoder(modality: str, candidate: str, device: Any) -> tuple[Any, Any, tuple[Any, Any] | None, dict[str, Any]]:
    spec = MODEL_REGISTRY[modality][candidate]
    if modality in ("text", "audio"):
        from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer

        if modality == "text":
            processor = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
            encoder = AutoModel.from_pretrained(spec["repo"], revision=spec["revision"])
        else:
            processor = AutoFeatureExtractor.from_pretrained(spec["repo"], revision=spec["revision"])
            encoder = AutoModel.from_pretrained(spec["repo"], revision=spec["revision"])
        encoder.to(device)
        image_stats = None
    else:
        import timm
        import torch

        if spec.get("backend") == "hf_clip_vision":
            from transformers import CLIPVisionModel

            vision_model = CLIPVisionModel.from_pretrained(spec["repo"], revision=spec["revision"])
            encoder = _build_hf_clip_vision_wrapper(vision_model)
            # Standard OpenAI CLIP image normalization (also used by FaRL).
            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        elif spec.get("backend") == "emotieff":
            from emotiefflib.facial_analysis import (
                EmotiEffLibRecognizerTorch,
                get_model_path_torch,
            )

            model_name = str(spec["emotieff_model"])
            weight_path = Path(get_model_path_torch(model_name))
            actual_sha = sha256_file(weight_path)
            expected_rev = str(spec["revision"])
            if expected_rev.startswith("sha256:") and actual_sha != expected_rev.split(":", 1)[1]:
                raise ValueError(
                    f"SHA-256 bobot EmotiEffLib {model_name} tidak cocok: {actual_sha} != {expected_rev}"
                )
            rec = EmotiEffLibRecognizerTorch(model_name=model_name, device="cpu")
            encoder = timm.create_model(spec["timm_name"], pretrained=False, num_classes=0)
            missing, unexpected = encoder.load_state_dict(rec.model.state_dict(), strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"State dict EmotiEffLib {model_name} tidak cocok: missing={missing}, unexpected={unexpected}"
                )
            mean = torch.tensor(rec.mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(rec.std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            del rec
        else:
            encoder = timm.create_model(
                f"hf-hub:{spec['repo']}@{spec['revision']}", pretrained=True, num_classes=0,
            )
            data_config = timm.data.resolve_model_data_config(encoder)
            mean = torch.tensor(data_config["mean"], device=device).view(1, 3, 1, 1)
            std = torch.tensor(data_config["std"], device=device).view(1, 3, 1, 1)
        encoder.to(device)
        processor = None
        image_stats = (mean, std)
    encoder.eval()
    return encoder, processor, image_stats, spec


def _autocast(device: Any):
    import torch

    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


def _batch_size(modality: str, config: dict[str, Any]) -> int:
    return int(config["batch_size"][modality])


class _PrefetchLoader:
    """Deterministic threaded batch prefetcher (Windows/Jupyter-safe, zero pickling)."""

    def __init__(
        self,
        dataset: Any,
        *,
        batch_size: int,
        shuffle: bool,
        collate_fn: Any,
        num_workers: int = 4,
        prefetch_batches: int = 4,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.collate_fn = collate_fn
        self.num_workers = max(1, int(num_workers))
        self.prefetch_batches = max(1, int(prefetch_batches))

    def __len__(self) -> int:
        return math.ceil(len(self.dataset) / self.batch_size)

    def _load_batch(self, indices: list[int]) -> dict[str, Any]:
        return self.collate_fn([self.dataset[i] for i in indices])

    def __iter__(self):
        import torch

        n = len(self.dataset)
        order = torch.randperm(n).tolist() if self.shuffle else list(range(n))
        index_batches = [order[start:start + self.batch_size] for start in range(0, n, self.batch_size)]
        if not index_batches:
            return
        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            pending: deque[Any] = deque()
            batch_iter = iter(index_batches)
            for _ in range(min(self.prefetch_batches, len(index_batches))):
                pending.append(pool.submit(self._load_batch, next(batch_iter)))
            try:
                while pending:
                    future = pending.popleft()
                    nxt = next(batch_iter, None)
                    if nxt is not None:
                        pending.append(pool.submit(self._load_batch, nxt))
                    yield future.result()
            finally:
                for fut in pending:
                    fut.cancel()


def _loader(
    frame: pd.DataFrame, dataset_dir: Path, modality: str, processor: Any,
    config: dict[str, Any], *, shuffle: bool, include_labels: bool = True,
):
    import torch

    max_audio_seconds = _resolve_modality_value(config, "max_audio_seconds", modality, 20.0)
    max_text_length = int(_resolve_modality_value(config, "max_text_length", modality, 128))
    dataset = ModalityDataset(frame, dataset_dir, modality, include_labels=include_labels)
    collate_fn = lambda samples: collate_samples(
        samples,
        modality,
        processor,
        max_audio_seconds=max_audio_seconds,
        max_text_length=max_text_length,
    )
    prefetch_workers = int(config.get("prefetch_workers", 0))
    if prefetch_workers > 0 and modality != "text":
        return _PrefetchLoader(
            dataset,
            batch_size=_batch_size(modality, config),
            shuffle=shuffle,
            collate_fn=collate_fn,
            num_workers=prefetch_workers,
            prefetch_batches=int(config.get("prefetch_batches", max(4, prefetch_workers))),
        )
    return torch.utils.data.DataLoader(
        dataset, batch_size=_batch_size(modality, config), shuffle=shuffle, num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )


def _cache_path(result_dir: Path, candidate: str) -> Path:
    return result_dir / "features" / f"{candidate}.npz"


def _media_signature(primary: pd.DataFrame, dataset_dir: Path, modality: str) -> str:
    column = {"text": "text_path", "audio": "audio_path", "visual": "face_path"}[modality]
    root = Path(dataset_dir).resolve()
    digest = hashlib.sha256()
    for relative in primary[column].astype(str):
        path = (root / relative).resolve()
        path.relative_to(root)
        stat = path.stat()
        digest.update(f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _build_loss_fn(
    labels: np.ndarray,
    *,
    loss_type: str = "weighted_ce",
    focal_gamma: float = 2.0,
    device: Any,
) -> tuple[Any, Any]:
    import torch
    from torch import nn

    mode = str(loss_type).strip().lower()
    if mode not in {"weighted_ce", "smoothed_ce", "focal"}:
        raise ValueError(f"loss_type tidak didukung: {loss_type}")
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=len(PRIMARY_CLASSES)).astype(np.float32)
    raw = (len(labels) / (len(PRIMARY_CLASSES) * np.maximum(counts, 1))).astype(np.float32)
    if mode == "weighted_ce":
        weights_arr = raw
    else:
        sqrt_w = np.sqrt(raw)
        weights_arr = (sqrt_w / float(np.mean(sqrt_w))).astype(np.float32)
    weights = torch.as_tensor(weights_arr, dtype=torch.float32, device=device)
    if mode in {"weighted_ce", "smoothed_ce"}:
        return nn.CrossEntropyLoss(weight=weights), weights

    gamma = float(focal_gamma)

    class _FocalLoss(nn.Module):
        def __init__(self, alpha: torch.Tensor, gamma_val: float) -> None:
            super().__init__()
            self.register_buffer("alpha", alpha, persistent=False)
            self.gamma = float(gamma_val)

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            ce = torch.nn.functional.cross_entropy(logits.float(), targets, reduction="none")
            pt = torch.exp(-ce)
            focal = (1.0 - pt).pow(self.gamma) * ce
            if self.alpha is not None:
                focal = self.alpha[targets] * focal
            return focal.mean()

    return _FocalLoss(weights, gamma), weights


def _resolve_grad_ckpt(config: dict[str, Any], modality: str, device: Any) -> bool:
    import torch

    raw = _resolve_modality_value(config, "gradient_checkpointing", modality, True)
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        if device.type != "cuda" or not torch.cuda.is_available():
            return False
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        total_vram_gib = torch.cuda.get_device_properties(dev_idx).total_memory / 2**30
        return total_vram_gib < 7.0
    return bool(raw)


def _enable_grad_checkpointing(encoder: Any) -> None:
    target = getattr(encoder, "vision_model", encoder)
    if hasattr(encoder, "gradient_checkpointing_enable"):
        try:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            encoder.gradient_checkpointing_enable()
    elif hasattr(target, "gradient_checkpointing_enable"):
        try:
            target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            target.gradient_checkpointing_enable()
    if hasattr(encoder, "set_grad_checkpointing"):
        encoder.set_grad_checkpointing(enable=True)


def _find_encoder_blocks_and_norms(encoder: Any) -> tuple[list[Any], list[Any]]:
    """Locate sequential transformer/stage blocks and final normalization modules."""
    from torch import nn

    inner = getattr(encoder, "vision_model", encoder)
    clip_inner = getattr(inner, "vision_model", inner)

    blocks: list[Any] = []
    if hasattr(clip_inner, "encoder") and hasattr(clip_inner.encoder, "layers"):
        blocks = list(clip_inner.encoder.layers)
    elif hasattr(inner, "encoder") and hasattr(inner.encoder, "layers"):
        blocks = list(inner.encoder.layers)
    elif hasattr(inner, "encoder") and hasattr(inner.encoder, "layer"):
        blocks = list(inner.encoder.layer)
    elif hasattr(inner, "blocks"):
        blocks = list(inner.blocks)
    elif hasattr(inner, "stages"):
        blocks = list(inner.stages)
    elif hasattr(inner, "layers"):
        blocks = list(inner.layers)

    norms: list[Any] = []
    for owner in (clip_inner, inner, getattr(inner, "encoder", None), getattr(inner, "head", None)):
        if owner is None:
            continue
        for attr in ("post_layernorm", "norm", "fc_norm", "layer_norm", "conv_head", "bn2"):
            mod = getattr(owner, attr, None)
            if isinstance(mod, nn.Module) and mod not in norms:
                norms.append(mod)
    return blocks, norms


def _apply_partial_unfreeze(encoder: Any, unfreeze_last_n: int | None) -> tuple[int, int]:
    """Optionally freeze encoder backbone and unfreeze only the last N blocks + final norms."""
    total_params = sum(p.numel() for p in encoder.parameters())
    if unfreeze_last_n is None or int(unfreeze_last_n) < 0:
        for p in encoder.parameters():
            p.requires_grad_(True)
        trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
        return trainable, total_params

    n_keep = int(unfreeze_last_n)
    blocks, norms = _find_encoder_blocks_and_norms(encoder)
    if n_keep > 0 and not blocks:
        raise ValueError(f"tidak dapat menemukan block encoder untuk partial unfreeze ({type(encoder).__name__})")

    for p in encoder.parameters():
        p.requires_grad_(False)
    if n_keep > 0:
        for block in blocks[-n_keep:]:
            for p in block.parameters():
                p.requires_grad_(True)
    for norm_mod in norms:
        for p in norm_mod.parameters():
            p.requires_grad_(True)
    trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    return trainable, total_params


def _extract_features(
    primary: pd.DataFrame, dataset_dir: Path, modality: str, candidate: str,
    result_dir: Path, meta: dict[str, Any], config: dict[str, Any], device: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    import torch

    visual_pooling = (
        str(_resolve_modality_value(config, "visual_pooling", modality, "mean_std")).strip().lower()
        if modality == "visual"
        else "mean_std"
    )
    if visual_pooling not in {"mean_std", "attention"}:
        raise ValueError(f"visual_pooling tidak didukung: {visual_pooling}")
    dialog_ctx = int(_resolve_modality_value(config, "dialog_context_window", modality, 0)) if modality == "text" else 0
    max_text_length = int(_resolve_modality_value(config, "max_text_length", modality, 128))

    cache_path = _cache_path(result_dir, candidate)
    cache_meta_path = cache_path.with_suffix(".json")
    fingerprint: dict[str, Any] = {
        "manifest_sha256": meta["manifest_sha256"],
        "folds_sha256": meta["folds_sha256"],
        "media_signature": _media_signature(primary, dataset_dir, modality),
        "candidate": candidate,
        "revision": MODEL_REGISTRY[modality][candidate]["revision"],
        "modality": modality,
    }
    if visual_pooling != "mean_std":
        fingerprint["visual_pooling"] = visual_pooling
    if modality == "text" and dialog_ctx > 0:
        fingerprint["dialog_context_window"] = dialog_ctx
        fingerprint["max_text_length"] = max_text_length
    elif modality == "text" and max_text_length != 128:
        fingerprint["max_text_length"] = max_text_length

    if (
        cache_path.is_file()
        and cache_meta_path.is_file()
        and json.loads(cache_meta_path.read_text(encoding="utf-8")) == fingerprint
    ):
        with np.load(cache_path, allow_pickle=False) as cached:
            dtype = np.float16 if visual_pooling == "attention" else np.float32
            lengths = cached["lengths"].astype(np.int32) if "lengths" in cached else None
            return cached["clip_id"].astype(str), cached["features"].astype(dtype), lengths

    frame_chunk = int(config.get("visual_frame_chunk", 8))
    encoder = processor = image_stats = batch = feat_tensor = None
    all_ids: list[str] = []
    all_features: list[np.ndarray] = []
    all_lengths: list[int] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        from training.data_pipeline import N_FACE_FRAMES

        encoder, processor, image_stats, spec = _load_encoder(modality, candidate, device)
        image_size = spec.get("image_size")
        loader = _loader(primary, dataset_dir, modality, processor, config, shuffle=False, include_labels=False)
        with torch.inference_mode():
            for batch in loader:
                ids = batch["clip_id"]
                batch = _move_batch(batch, device)
                with _autocast(device):
                    if modality == "visual" and visual_pooling == "attention":
                        all_emb, lengths = _encode_visual_frames(
                            encoder,
                            batch["frames"],
                            image_stats,
                            frame_chunk=frame_chunk,
                            image_size=image_size,
                        )
                        feat_dim = int(all_emb.shape[-1])
                        padded = all_emb.new_zeros((len(lengths), N_FACE_FRAMES, feat_dim), dtype=torch.float16)
                        for row_idx, seq in enumerate(torch.split(all_emb, lengths, dim=0)):
                            use_len = min(len(seq), N_FACE_FRAMES)
                            padded[row_idx, :use_len] = seq[:use_len].to(dtype=torch.float16)
                        feat_tensor = padded
                        all_lengths.extend(lengths)
                        del all_emb
                    else:
                        feat_tensor = _encode_batch(
                            encoder,
                            batch,
                            modality,
                            image_stats,
                            frame_chunk=frame_chunk,
                            image_size=image_size,
                        )
                all_ids.extend(ids)
                out_dtype = np.float16 if (modality == "visual" and visual_pooling == "attention") else np.float32
                all_features.append(feat_tensor.cpu().numpy().astype(out_dtype, copy=False))
                del feat_tensor, batch
                feat_tensor = batch = None
        _, peak_alloc, peak_res = _vram_stats_gib(device)
    finally:
        _cleanup_cuda(encoder, image_stats, batch, feat_tensor)
        encoder = processor = image_stats = batch = feat_tensor = None
    if device.type == "cuda":
        cur_alloc, _, _ = _vram_stats_gib(device)
        print(
            f"  [VRAM extract {candidate}] peak_alloc={peak_alloc:.2f} GiB, "
            f"peak_reserved={peak_res:.2f} GiB, after_cleanup={cur_alloc * 1024:.1f} MiB"
        )
    out_dtype = np.float16 if (modality == "visual" and visual_pooling == "attention") else np.float32
    features = np.concatenate(all_features, axis=0).astype(out_dtype, copy=False)
    clip_ids = np.asarray(all_ids, dtype=str)
    lengths_arr = np.asarray(all_lengths, dtype=np.int32) if all_lengths else None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(".tmp")
    with temp_path.open("wb") as handle:
        if lengths_arr is not None:
            np.savez_compressed(handle, clip_id=clip_ids, features=features, lengths=lengths_arr)
        else:
            np.savez_compressed(handle, clip_id=clip_ids, features=features)
    temp_path.replace(cache_path)
    _write_text(cache_meta_path, json.dumps(fingerprint, indent=2) + "\n")
    return clip_ids, features, lengths_arr


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=np.arange(len(PRIMARY_CLASSES)), average="macro", zero_division=0))


def _fit_head(
    x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
    *, seed: int, lr: float, weight_decay: float, epochs: int, patience: int,
    device: Any, batch_size: int = 128, loss_type: str = "weighted_ce",
    focal_gamma: float = 2.0, len_train: np.ndarray | None = None,
    len_val: np.ndarray | None = None,
) -> dict[str, Any]:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    is_seq = x_train.ndim == 3
    xtr = torch.as_tensor(x_train, dtype=torch.float16 if is_seq else torch.float32)
    ytr = torch.as_tensor(y_train, dtype=torch.long)
    ltr = torch.as_tensor(np.maximum(len_train, 1), dtype=torch.long) if is_seq and len_train is not None else None
    xv = mv = pool = head = weights = loss_fn = optimizer = xb = mb = yb = loss = None
    best_f1, best_state, best_epoch, stale = -1.0, None, 0, 0
    try:
        xv = torch.as_tensor(x_val, dtype=torch.float32, device=device)
        if is_seq:
            base_dim = int(x_train.shape[-1])
            feat_dim = base_dim * 2
            max_t = int(x_train.shape[1])
            pool = _build_attentive_pool(base_dim).to(device)
            if len_val is not None:
                lv = torch.as_tensor(np.maximum(len_val, 1), dtype=torch.long, device=device)
                mv = torch.arange(max_t, device=device).unsqueeze(0) >= lv.unsqueeze(1)
            else:
                mv = None
        else:
            feat_dim = int(x_train.shape[1])
        head = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(0.15), nn.Linear(feat_dim, len(PRIMARY_CLASSES)),
        ).to(device)
        loss_fn, weights = _build_loss_fn(
            y_train, loss_type=loss_type, focal_gamma=focal_gamma, device=device,
        )
        params = (list(pool.parameters()) if pool is not None else []) + list(head.parameters())
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        for epoch in range(epochs):
            if pool is not None:
                pool.train()
            head.train()
            order = torch.randperm(len(xtr))
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                xb = xtr[indices].to(device=device, dtype=torch.float32)
                yb = ytr[indices].to(device)
                optimizer.zero_grad(set_to_none=True)
                if pool is not None:
                    if ltr is not None:
                        lb = ltr[indices].to(device)
                        mb = torch.arange(xb.shape[1], device=device).unsqueeze(0) >= lb.unsqueeze(1)
                    else:
                        mb = None
                    feat_vec = pool(xb, mb)
                else:
                    feat_vec = xb
                loss = loss_fn(head(feat_vec), yb)
                loss.backward()
                optimizer.step()
                del xb, mb, yb, loss
                xb = mb = yb = loss = None
            if pool is not None:
                pool.eval()
            head.eval()
            with torch.inference_mode():
                val_vec = pool(xv, mv) if pool is not None else xv
                pred = head(val_vec).argmax(dim=-1).cpu().numpy()
            score = _macro_f1(y_val, pred)
            if score > best_f1:
                best_f1, best_epoch, stale = score, epoch + 1, 0
                best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
                if pool is not None:
                    best_state["__pool__"] = {
                        key: value.detach().cpu().clone() for key, value in pool.state_dict().items()
                    }
            else:
                stale += 1
                if stale >= patience:
                    break
        head.to("cpu")
        if pool is not None:
            pool.to("cpu")
        if best_state is not None:
            pool_state = best_state.pop("__pool__", None)
            head.load_state_dict(best_state)
            if pool is not None and pool_state is not None:
                pool.load_state_dict(pool_state)
    finally:
        if optimizer is not None:
            optimizer.state.clear()
        del xv, mv, pool, loss_fn, weights, optimizer, xb, mb, yb, loss
    return {"head": head, "val_macro_f1": best_f1, "best_epoch": best_epoch}


def _predict_head(head: Any, features: np.ndarray, device: Any) -> np.ndarray:
    import torch

    head = head.to(device)
    head.eval()
    try:
        with torch.inference_mode():
            return head(torch.as_tensor(features, dtype=torch.float32, device=device)).softmax(dim=-1).cpu().numpy()
    finally:
        head.to("cpu")


def _make_classifier(
    encoder: Any,
    modality: str,
    image_stats: tuple[Any, Any] | None,
    feature_dim: int,
    device: Any,
    *,
    frame_chunk: int = 8,
    image_size: int | None = None,
    pool: Any = None,
):
    from torch import nn

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.pool = pool
            self.head = nn.Sequential(nn.LayerNorm(feature_dim), nn.Dropout(0.15), nn.Linear(feature_dim, len(PRIMARY_CLASSES)))
            self.frame_chunk = int(frame_chunk)
            self.image_size = int(image_size) if image_size is not None else None
            if image_stats is not None:
                self.register_buffer("image_mean", image_stats[0].detach().clone(), persistent=False)
                self.register_buffer("image_std", image_stats[1].detach().clone(), persistent=False)
            else:
                self.register_buffer("image_mean", None, persistent=False)
                self.register_buffer("image_std", None, persistent=False)

        def forward(self, batch):
            stats = (self.image_mean, self.image_std) if self.image_mean is not None else None
            pooled = _encode_batch(
                self.encoder, batch, modality, stats,
                frame_chunk=self.frame_chunk, image_size=self.image_size, pool=self.pool,
            )
            return self.head(pooled)

    return Classifier().to(device)


def _build_warmup_cosine_scheduler(optimizer: Any, total_steps: int, warmup_ratio: float = 0.1) -> Any:
    import torch

    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, round(total_steps * warmup_ratio)) if total_steps > 1 else 0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _finetune_fingerprint(
    *, meta: dict[str, Any], modality: str, candidate: str, outer_fold: int, seed: int,
    config: dict[str, Any], evaluate_test: bool,
) -> dict[str, Any]:
    spec = MODEL_REGISTRY[modality][candidate]
    loss_type = str(_resolve_modality_value(config, "loss_type", modality, "weighted_ce")).strip().lower()
    focal_gamma = float(_resolve_modality_value(config, "focal_gamma", modality, 2.0))
    visual_pooling = (
        str(_resolve_modality_value(config, "visual_pooling", modality, "mean_std")).strip().lower()
        if modality == "visual"
        else "mean_std"
    )
    unfreeze_last_n = _resolve_modality_value(config, "unfreeze_last_n_blocks", modality, None)
    finetune_wd = float(_resolve_modality_value(config, "finetune_weight_decay", modality, 0.01))
    dialog_ctx = int(_resolve_modality_value(config, "dialog_context_window", modality, 0)) if modality == "text" else 0
    max_text_length = int(_resolve_modality_value(config, "max_text_length", modality, 128))
    fp: dict[str, Any] = {
        "manifest_sha256": meta["manifest_sha256"],
        "folds_sha256": meta["folds_sha256"],
        "modality": modality,
        "candidate": candidate,
        "revision": spec["revision"],
        "outer_fold": int(outer_fold),
        "seed": int(seed),
        "finetune_epochs": int(config["finetune_epochs"]),
        "patience": int(config["patience"]),
        "finetune_lr": float(config["finetune_lr"][modality]),
        "batch_size": int(config["batch_size"][modality]),
        "grad_accumulation": int(config["grad_accumulation"][modality]),
        "warmup_ratio": float(config.get("warmup_ratio", 0.1)),
        "max_audio_seconds": float(_resolve_modality_value(config, "max_audio_seconds", modality, 20.0)) if modality == "audio" else None,
        "visual_frame_chunk": int(config.get("visual_frame_chunk", 8)) if modality == "visual" else None,
        "evaluate_test": bool(evaluate_test),
    }
    if spec.get("image_size") is not None:
        fp["image_size"] = int(spec["image_size"])
    if loss_type != "weighted_ce":
        fp["loss_type"] = loss_type
    if loss_type == "focal":
        fp["focal_gamma"] = focal_gamma
    if visual_pooling != "mean_std":
        fp["visual_pooling"] = visual_pooling
    if unfreeze_last_n is not None and int(unfreeze_last_n) >= 0:
        fp["unfreeze_last_n_blocks"] = int(unfreeze_last_n)
    if abs(finetune_wd - 0.01) > 1e-12:
        fp["finetune_weight_decay"] = finetune_wd
    if modality == "text" and dialog_ctx > 0:
        fp["dialog_context_window"] = dialog_ctx
    if modality == "text" and max_text_length != 128:
        fp["max_text_length"] = max_text_length
    return fp


def _load_cached_finetune(checkpoint_dir: Path, stem: str, fingerprint: dict[str, Any]) -> dict[str, Any] | None:
    meta_path = checkpoint_dir / f"{stem}_result.json"
    npz_path = checkpoint_dir / f"{stem}_result.npz"
    if not meta_path.is_file():
        return None
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    if payload.get("fingerprint") != fingerprint:
        return None
    result = dict(payload["result"])
    if fingerprint["evaluate_test"]:
        if not npz_path.is_file():
            return None
        with np.load(npz_path, allow_pickle=False) as cached:
            result["test_true"] = cached["test_true"].astype(np.int64)
            result["test_probs"] = cached["test_probs"].astype(np.float32)
            result["test_clip_ids"] = cached["test_clip_ids"].astype(str)
    return result


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _save_cached_finetune(checkpoint_dir: Path, stem: str, fingerprint: dict[str, Any], result: dict[str, Any]) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    meta_path = checkpoint_dir / f"{stem}_result.json"
    npz_path = checkpoint_dir / f"{stem}_result.npz"
    if "test_probs" in result:
        raw_clip_ids = result["test_clip_ids"]
        clip_id_list = raw_clip_ids.tolist() if isinstance(raw_clip_ids, np.ndarray) else list(raw_clip_ids)
        test_clip_ids = np.asarray([str(cid) for cid in clip_id_list], dtype=str)
        tmp_npz = npz_path.with_suffix(".tmp")
        with tmp_npz.open("wb") as handle:
            np.savez_compressed(
                handle,
                test_true=np.asarray(result["test_true"], dtype=np.int64),
                test_probs=np.asarray(result["test_probs"], dtype=np.float32),
                test_clip_ids=test_clip_ids,
            )
        tmp_npz.replace(npz_path)
    scalar_result = {k: v for k, v in result.items() if not k.startswith("test_")}
    payload = _json_safe({"fingerprint": fingerprint, "result": scalar_result})
    _write_text(
        meta_path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )


def _fine_tune(
    *, primary: pd.DataFrame, folds: pd.DataFrame, dataset_dir: Path, modality: str,
    candidate: str, outer_fold: int, seed: int, config: dict[str, Any], device: Any,
    result_dir: Path, evaluate_test: bool,
) -> dict[str, Any]:
    import torch

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    assignment = folds.loc[folds["outer_fold"].astype(int).eq(outer_fold), ["clip_id", "role"]]
    split = primary.merge(assignment, on="clip_id", validate="one_to_one")
    train_frame = split.loc[split["role"].eq("train")].reset_index(drop=True)
    val_frame = split.loc[split["role"].eq("validation")].reset_index(drop=True)
    test_frame = split.loc[split["role"].eq("test")].reset_index(drop=True)

    frame_chunk = int(config.get("visual_frame_chunk", 8))
    encoder = processor = image_stats = model = None
    weights = loss_fn = optimizer = scheduler = scaler = None
    batch = logits = loss = None

    try:
        encoder, processor, image_stats, spec = _load_encoder(modality, candidate, device)
        use_grad_ckpt = _resolve_grad_ckpt(config, modality, device)
        unfreeze_last_n = _resolve_modality_value(config, "unfreeze_last_n_blocks", modality, None)
        trainable_enc_params, total_enc_params = _apply_partial_unfreeze(encoder, unfreeze_last_n)
        if use_grad_ckpt:
            _enable_grad_checkpointing(encoder)
        base_dim = int(spec.get("feature_dim") or getattr(getattr(encoder, "config", None), "hidden_size", None) or encoder.num_features)
        feature_dim = base_dim if modality == "text" else base_dim * 2
        visual_pooling = (
            str(_resolve_modality_value(config, "visual_pooling", modality, "mean_std")).strip().lower()
            if modality == "visual"
            else "mean_std"
        )
        if visual_pooling not in {"mean_std", "attention"}:
            raise ValueError(f"visual_pooling tidak didukung: {visual_pooling}")
        pool_module = _build_attentive_pool(base_dim) if (modality == "visual" and visual_pooling == "attention") else None
        model = _make_classifier(
            encoder,
            modality,
            image_stats,
            feature_dim,
            device,
            frame_chunk=frame_chunk,
            image_size=spec.get("image_size"),
            pool=pool_module,
        )
        # Buffers are now owned by model; drop separate GPU references.
        image_stats = None
        train_loader = _loader(train_frame, dataset_dir, modality, processor, config, shuffle=True)
        val_loader = _loader(val_frame, dataset_dir, modality, processor, config, shuffle=False)
        loss_type = str(_resolve_modality_value(config, "loss_type", modality, "weighted_ce")).strip().lower()
        focal_gamma = float(_resolve_modality_value(config, "focal_gamma", modality, 2.0))
        loss_fn, weights = _build_loss_fn(
            train_frame["label_idx_6"].to_numpy(dtype=np.int64),
            loss_type=loss_type,
            focal_gamma=focal_gamma,
            device=device,
        )
        encoder_lr = float(config["finetune_lr"][modality])
        finetune_wd = float(_resolve_modality_value(config, "finetune_weight_decay", modality, 0.01))
        print(
            f"  [setup fold {outer_fold} {candidate} seed={seed}] "
            f"grad_ckpt={use_grad_ckpt} | trainable_enc={trainable_enc_params / 1e6:.2f}M/{total_enc_params / 1e6:.2f}M | "
            f"loss={loss_type} | wd={finetune_wd} | pooling={visual_pooling}",
            flush=True,
        )
        enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
        head_params = [p for p in model.head.parameters() if p.requires_grad]
        if model.pool is not None:
            head_params.extend(p for p in model.pool.parameters() if p.requires_grad)
        param_groups: list[dict[str, Any]] = []
        if enc_params:
            param_groups.append({"params": enc_params, "lr": encoder_lr})
        param_groups.append({"params": head_params, "lr": encoder_lr * 10})
        adamw_kwargs: dict[str, Any] = {"weight_decay": finetune_wd}
        if device.type == "cuda":
            adamw_kwargs["fused"] = True
        optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)
        accumulation = int(config["grad_accumulation"][modality])
        steps_per_epoch = max(1, math.ceil(len(train_loader) / accumulation))
        total_steps = steps_per_epoch * int(config["finetune_epochs"])
        scheduler = _build_warmup_cosine_scheduler(
            optimizer, total_steps=total_steps, warmup_ratio=float(config.get("warmup_ratio", 0.1)),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        checkpoint_dir = result_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = checkpoint_dir / f"fold{outer_fold}_{candidate}_seed{seed}.pt"
        best_f1, best_epoch, stale = -1.0, 0, 0
        started = time.perf_counter()

        for epoch in range(int(config["finetune_epochs"])):
            epoch_started = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(train_loader):
                batch = _move_batch(batch, device)
                group_start = (step // accumulation) * accumulation
                group_size = min(accumulation, len(train_loader) - group_start)
                with _autocast(device):
                    logits = model(batch)
                    loss = loss_fn(logits, batch["labels"]) / group_size
                scaler.scale(loss).backward()
                del logits, loss, batch
                logits = loss = batch = None
                if (step + 1) % accumulation == 0 or step + 1 == len(train_loader):
                    scaler.unscale_(optimizer)
                    trainable_all = [p for p in model.parameters() if p.requires_grad]
                    torch.nn.utils.clip_grad_norm_(trainable_all, 1.0)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if not scaler.is_enabled() or scaler.get_scale() >= scale_before:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            model.eval()
            val_true, val_pred = [], []
            with torch.inference_mode():
                for batch in val_loader:
                    labels = batch["labels"].numpy()
                    batch = _move_batch(batch, device)
                    with _autocast(device):
                        logits = model(batch)
                    val_true.extend(labels.tolist())
                    val_pred.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
                    del logits, batch
                    logits = batch = None
            score = _macro_f1(np.asarray(val_true), np.asarray(val_pred))
            _, peak_alloc, peak_res = _vram_stats_gib(device)
            vram_note = f" | peak_vram={peak_alloc:.2f}/{peak_res:.2f} GiB" if device.type == "cuda" else ""
            print(
                f"  fold {outer_fold} {candidate} seed={seed} ep {epoch + 1}/{config['finetune_epochs']}: "
                f"val_f1={score:.4f} ({time.perf_counter() - epoch_started:.0f}s{vram_note})",
                flush=True,
            )
            if score > best_f1:
                best_f1, best_epoch, stale = score, epoch + 1, 0
                cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                tmp_ckpt = checkpoint.with_suffix(".pt.tmp")
                torch.save(cpu_state, tmp_ckpt)
                tmp_ckpt.replace(checkpoint)
                del cpu_state
            else:
                stale += 1
                if stale >= int(config["patience"]):
                    break

        # Training finished: free optimizer/scaler/loss VRAM before loading best checkpoint & running test.
        _cleanup_cuda(optimizer, scheduler, scaler, loss_fn, weights)
        optimizer = scheduler = scaler = loss_fn = weights = None

        best_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(best_state)
        del best_state
        model.eval()
        result: dict[str, Any] = {
            "candidate": str(candidate),
            "seed": int(seed),
            "outer_fold": int(outer_fold),
            "val_macro_f1": float(best_f1),
            "best_epoch": int(best_epoch),
            "train_seconds": float(time.perf_counter() - started),
            "checkpoint": str(checkpoint),
            "params_m_actual": float(total_enc_params / 1e6),
            "encoder_trainable_m": float(trainable_enc_params / 1e6),
            "grad_checkpointing": bool(use_grad_ckpt),
            "pretrained_from": str(spec["pretrained_from"]),
        }
        if evaluate_test:
            test_loader = _loader(test_frame, dataset_dir, modality, processor, config, shuffle=False)
            test_true: list[int] = []
            test_probs: list[np.ndarray] = []
            with torch.inference_mode():
                for batch in test_loader:
                    labels = batch["labels"].numpy()
                    batch = _move_batch(batch, device)
                    with _autocast(device):
                        probabilities = model(batch).softmax(dim=-1).float().cpu().numpy()
                    test_true.extend(labels.tolist())
                    test_probs.extend(probabilities)
                    del batch
                    batch = None
            result["test_true"] = np.asarray(test_true, dtype=np.int64)
            result["test_probs"] = np.asarray(test_probs, dtype=np.float32)
            result["test_clip_ids"] = np.asarray(test_frame["clip_id"].astype(str).tolist(), dtype=str)
        return result
    finally:
        _cleanup_cuda(model, encoder, image_stats, optimizer, scheduler, scaler, loss_fn, weights, batch, logits, loss)
        model = encoder = image_stats = optimizer = scheduler = scaler = loss_fn = weights = batch = logits = loss = None


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def run_encoder_search(config: dict[str, Any]) -> dict[str, Any]:
    """Run frozen screening, finalist fine-tuning, and one nested outer-test pass."""
    import torch

    modality = str(config["modality"])
    candidates = list(config["candidates"])
    if modality not in MODEL_REGISTRY or not candidates:
        raise ValueError("CONFIG modality/candidates tidak valid")
    unknown = set(candidates) - set(MODEL_REGISTRY[modality])
    if unknown:
        raise ValueError(f"kandidat tidak terdaftar untuk {modality}: {sorted(unknown)}")
    primary, folds, meta = validate_prepared(config["manifest"], config["folds"], config["meta"])
    dataset_dir = Path(config["dataset_dir"]).resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"dataset-dir tidak ditemukan: {dataset_dir}")
    result_dir = Path(config["output_dir"]).resolve()
    if (result_dir / "run_meta.json").exists():
        raise FileExistsError(f"run sudah selesai; gunakan output_dir baru: {result_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("Run training memerlukan GPU CUDA; CPU fallback sengaja dinonaktifkan.")
    result_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}; modality={modality}; clips={len(primary)}; folds={meta['outer_folds']}")
    total_vram_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
    print(f"GPU={torch.cuda.get_device_name(device)}; VRAM={total_vram_gib:.1f} GiB")
    resolved_grad_ckpt = _resolve_grad_ckpt(config, modality, device)
    if total_vram_gib < 7.0:
        print(f"INFO: VRAM {total_vram_gib:.1f} GiB (< 7 GiB); gradient_checkpointing={resolved_grad_ckpt} aktif untuk efisiensi memori.")
    memory_fraction = _apply_vram_limit(device, config.get("vram_limit_gb"), config.get("vram_fraction"))

    dialog_ctx = int(_resolve_modality_value(config, "dialog_context_window", modality, 0)) if modality == "text" else 0
    if modality == "text" and dialog_ctx > 0:
        primary = _attach_dialog_context(primary, Path(config["manifest"]), dialog_ctx)
        non_empty_ctx = int(primary["prev_text"].astype(str).str.len().gt(0).sum())
        print(f"dialog context attached (window={dialog_ctx}): {non_empty_ctx}/{len(primary)} clips have preceding utterance")

    loss_type = str(_resolve_modality_value(config, "loss_type", modality, "weighted_ce")).strip().lower()
    focal_gamma = float(_resolve_modality_value(config, "focal_gamma", modality, 2.0))
    visual_pooling = (
        str(_resolve_modality_value(config, "visual_pooling", modality, "mean_std")).strip().lower()
        if modality == "visual"
        else "mean_std"
    )

    feature_by_candidate: dict[str, dict[str, np.ndarray]] = {}
    length_by_candidate: dict[str, dict[str, int] | None] = {}
    for candidate in candidates:
        ids, features, lengths = _extract_features(primary, dataset_dir, modality, candidate, result_dir, meta, config, device)
        feature_by_candidate[candidate] = {clip_id: features[index] for index, clip_id in enumerate(ids)}
        length_by_candidate[candidate] = (
            {clip_id: int(lengths[index]) for index, clip_id in enumerate(ids)}
            if lengths is not None
            else None
        )
        print(f"frozen embeddings ready: {candidate} ({features.shape})")

    outer_folds = [int(fold) for fold in sorted(folds["outer_fold"].astype(int).unique())]
    screen_rows: list[dict[str, Any]] = []
    selected_per_fold: dict[int, list[dict[str, Any]]] = {}
    grid = [(float(lr), float(wd)) for lr in config["screen_grid"]["lr"] for wd in config["screen_grid"]["weight_decay"]]
    for outer_fold in outer_folds:
        assignment = folds.loc[folds["outer_fold"].astype(int).eq(outer_fold), ["clip_id", "role"]]
        split = primary.merge(assignment, on="clip_id", validate="one_to_one")
        train_ids = split.loc[split["role"].eq("train"), "clip_id"].astype(str).tolist()
        val_ids = split.loc[split["role"].eq("validation"), "clip_id"].astype(str).tolist()
        train_labels = split.loc[split["role"].eq("train"), "label_idx_6"].to_numpy(dtype=np.int64)
        val_labels = split.loc[split["role"].eq("validation"), "label_idx_6"].to_numpy(dtype=np.int64)
        candidate_scores: list[dict[str, Any]] = []
        for candidate in candidates:
            by_id = feature_by_candidate[candidate]
            len_by_id = length_by_candidate[candidate]
            x_train = np.stack([by_id[clip_id] for clip_id in train_ids])
            x_val = np.stack([by_id[clip_id] for clip_id in val_ids])
            len_train = np.asarray([len_by_id[clip_id] for clip_id in train_ids], dtype=np.int32) if len_by_id is not None else None
            len_val = np.asarray([len_by_id[clip_id] for clip_id in val_ids], dtype=np.int32) if len_by_id is not None else None
            for lr, weight_decay in grid:
                seed_scores = []
                for seed in config["seeds"]:
                    fit = _fit_head(
                        x_train, train_labels, x_val, val_labels, seed=int(seed), lr=lr,
                        weight_decay=weight_decay, epochs=int(config["screen_epochs"]),
                        patience=int(config["patience"]), device=device,
                        loss_type=loss_type, focal_gamma=focal_gamma,
                        len_train=len_train, len_val=len_val,
                    )
                    record = {
                        "modality": modality, "candidate": candidate, "outer_fold": outer_fold,
                        "seed": int(seed), "lr": lr, "weight_decay": weight_decay,
                        "val_macro_f1": fit["val_macro_f1"], "best_epoch": fit["best_epoch"],
                    }
                    del fit
                    screen_rows.append(record)
                    seed_scores.append(record["val_macro_f1"])
                candidate_scores.append({
                    "candidate": candidate, "lr": lr, "weight_decay": weight_decay,
                    "val_macro_f1": float(np.mean(seed_scores)),
                })
            best_config = max(
                (record for record in candidate_scores if record["candidate"] == candidate),
                key=lambda record: record["val_macro_f1"],
            )
            print(f"fold {outer_fold} screen {candidate}: validation macro-F1={best_config['val_macro_f1']:.4f}")
            _cleanup_cuda()
        best_per_candidate = {
            candidate: max(
                (record for record in candidate_scores if record["candidate"] == candidate),
                key=lambda record: record["val_macro_f1"],
            )
            for candidate in candidates
        }
        ranking = rank_from_validation(list(best_per_candidate.values()))
        ranked = [best_per_candidate[candidate] for candidate in ranking]
        selected_per_fold[outer_fold] = ranked[: min(2, len(ranked))]

    # Stage A done: release cached embedding dicts and ensure clean VRAM before Stage B.
    del feature_by_candidate, length_by_candidate
    _cleanup_cuda()

    pd.DataFrame(screen_rows).to_csv(result_dir / "screen_metrics.csv", index=False)
    finetune_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    run_seeds = [int(seed) for seed in config["seeds"]]
    checkpoint_dir = result_dir / "checkpoints"

    for outer_fold in outer_folds:
        assignment = folds.loc[folds["outer_fold"].astype(int).eq(outer_fold), ["clip_id", "role"]]
        fold_split = primary.merge(assignment, on="clip_id", validate="one_to_one")
        split_counts = fold_split["role"].value_counts()

        for candidate in candidates:
            candidate_runs = []
            for seed in run_seeds:
                stem = f"fold{outer_fold}_{candidate}_seed{seed}"
                fp = _finetune_fingerprint(
                    meta=meta, modality=modality, candidate=candidate,
                    outer_fold=outer_fold, seed=seed, config=config, evaluate_test=True,
                )
                cached_run = _load_cached_finetune(checkpoint_dir, stem, fp)
                if cached_run is not None:
                    run = cached_run
                    print(f"fold {outer_fold} fine-tune {candidate} seed={seed}: [RESUMED] val macro-F1={run['val_macro_f1']:.4f}")
                else:
                    run = _fine_tune(
                        primary=primary, folds=folds, dataset_dir=dataset_dir, modality=modality,
                        candidate=candidate, outer_fold=outer_fold, seed=seed, config=config,
                        device=device, result_dir=result_dir, evaluate_test=True,
                    )
                    _save_cached_finetune(checkpoint_dir, stem, fp, run)
                    cur_alloc, _, _ = _vram_stats_gib(device)
                    print(
                        f"fold {outer_fold} fine-tune {candidate} seed={seed}: "
                        f"val macro-F1={run['val_macro_f1']:.4f} (post_cleanup_vram={cur_alloc * 1024:.1f} MiB)"
                    )
                candidate_runs.append(run)
                finetune_rows.append({key: value for key, value in run.items() if not key.startswith("test_") and key != "checkpoint"})

            test_ids = candidate_runs[0]["test_clip_ids"]
            test_true = candidate_runs[0]["test_true"]
            if any(not np.array_equal(run["test_clip_ids"], test_ids) for run in candidate_runs[1:]):
                raise AssertionError("urutan test OOF berubah antar seed")
            probabilities = np.mean([run["test_probs"] for run in candidate_runs], axis=0)
            predictions = probabilities.argmax(axis=1)
            fold_rows.append({
                "modality": modality, "model": candidate, "stage": "finetune_all_candidates",
                "outer_fold": outer_fold, "seed": ",".join(map(str, run_seeds)),
                "config_id": "fixed_finetune_lr;warmup_cosine",
                "macro_f1": _macro_f1(test_true, predictions),
                "accuracy": float(accuracy_score(test_true, predictions)),
                "n_train": int(split_counts.get("train", 0)),
                "n_val": int(split_counts.get("validation", 0)),
                "n_test": len(test_ids),
                "params_m": MODEL_REGISTRY[modality][candidate]["params_m"],
                "gmac": MODEL_REGISTRY[modality][candidate]["gmac"],
                "input_size": MODEL_REGISTRY[modality][candidate]["input_size"],
                "pretrained_from": MODEL_REGISTRY[modality][candidate]["pretrained_from"],
                "train_seconds": float(sum(run["train_seconds"] for run in candidate_runs)),
            })
            for index, clip_id in enumerate(test_ids):
                row = {
                    "clip_id": str(clip_id), "model": candidate, "outer_fold": outer_fold,
                    "seed": "mean_of_" + "_".join(map(str, run_seeds)),
                    **{f"prob_{class_index}": float(probabilities[index, class_index]) for class_index in range(len(PRIMARY_CLASSES))},
                    "pred": int(predictions[index]),
                }
                oof_rows.append(row)

    metrics = pd.DataFrame(fold_rows)
    finetune_df = pd.DataFrame(finetune_rows)
    oof = pd.DataFrame(oof_rows)
    if len(oof) != len(primary) * len(candidates) or oof.duplicated(["clip_id", "model"]).any():
        raise AssertionError("OOF harus mencakup setiap klip primary tepat satu kali per kandidat")
    stage_b_ranking = rank_from_validation(finetune_rows, metric="val_macro_f1")
    selected_encoder = stage_b_ranking[0]
    metrics.to_csv(result_dir / "fold_metrics.csv", index=False)
    finetune_df.to_csv(result_dir / "finetune_metrics.csv", index=False)
    oof.to_csv(result_dir / "oof_predictions.csv", index=False)
    run_meta = {
        "status": "completed",
        "modality": modality,
        "candidates": {candidate: MODEL_REGISTRY[modality][candidate] for candidate in candidates},
        "manifest_sha256": meta["manifest_sha256"],
        "folds_sha256": meta["folds_sha256"],
        "seeds": run_seeds,
        "selection_rule": "all candidates are fine-tuned across all outer folds; overall winner is selected by mean Stage B validation macro-F1 across folds and seeds; outer-test is never used for selection",
        "selected_encoder": selected_encoder,
        "stage_b_ranking": stage_b_ranking,
        "device": str(device),
        "vram_limit_gb": config.get("vram_limit_gb"),
        "vram_fraction": config.get("vram_fraction"),
        "vram_memory_fraction": memory_fraction,
        "resolved_settings": {
            "grad_checkpointing": resolved_grad_ckpt,
            "loss_type": loss_type,
            "focal_gamma": focal_gamma if loss_type == "focal" else None,
            "visual_pooling": visual_pooling if modality == "visual" else None,
            "unfreeze_last_n_blocks": _resolve_modality_value(config, "unfreeze_last_n_blocks", modality, None),
            "finetune_weight_decay": float(_resolve_modality_value(config, "finetune_weight_decay", modality, 0.01)),
            "dialog_context_window": dialog_ctx if modality == "text" else 0,
            "max_text_length": int(_resolve_modality_value(config, "max_text_length", modality, 128)) if modality == "text" else None,
        },
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "library_versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "timm", "numpy", "pandas", "scikit-learn")
        },
        "config": config,
        "stage_a_ranking_by_fold": {str(fold): [row["candidate"] for row in selected] for fold, selected in selected_per_fold.items()},
    }
    _write_text(result_dir / "run_meta.json", json.dumps(run_meta, indent=2, ensure_ascii=False, default=str) + "\n")
    summary = [
        f"# {modality.title()} encoder search results", "",
        f"Selected encoder (by mean Stage B validation macro-F1 across folds): **{selected_encoder}**.",
        "Outer-test metrics below are for reporting generalization per candidate; they were not used to rank candidates.", "",
        "| Outer fold | Candidate | Test macro-F1 | Test accuracy |",
        "|---:|---|---:|---:|",
    ]
    for row in fold_rows:
        summary.append(f"| {row['outer_fold']} | {row['model']} | {row['macro_f1']:.4f} | {row['accuracy']:.4f} |")
    summary.append("")
    for candidate in stage_b_ranking:
        cand_val = finetune_df.loc[finetune_df["candidate"].eq(candidate), "val_macro_f1"]
        cand_test = metrics.loc[metrics["model"].eq(candidate), "macro_f1"]
        summary.append(
            f"- **{candidate}**: Stage B val macro-F1 = {cand_val.mean():.4f} ± {cand_val.std(ddof=1):.4f}; "
            f"outer-test macro-F1 = {cand_test.mean():.4f} ± {cand_test.std(ddof=1):.4f}."
        )
    summary.append("")
    _write_text(result_dir / "summary.md", "\n".join(summary))
    print(f"results written: {result_dir} (selected_encoder={selected_encoder})")
    return {"result_dir": str(result_dir), "fold_metrics": metrics, "oof_predictions": oof, "run_meta": run_meta}
