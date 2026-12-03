"""Shared, leakage-aware runner used by the per-modality encoder notebooks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import time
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


class ModalityDataset:
    """Decode only the selected modality; avoids loading all media for every run."""

    def __init__(self, frame: pd.DataFrame, dataset_dir: Path, modality: str, include_labels: bool = True) -> None:
        self.frame = frame.reset_index(drop=True)
        self.root = Path(dataset_dir).resolve()
        self.modality = modality
        self.include_labels = include_labels

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        from training.data_pipeline import N_FACE_FRAMES

        row = self.frame.iloc[index]
        sample: dict[str, Any] = {"clip_id": str(row["clip_id"])}
        if self.include_labels:
            sample["label"] = int(row["label_idx_6"])
        if self.modality == "text":
            sample["text"] = str(row["text"])
        elif self.modality == "audio":
            sample["audio"] = read_audio(self._path(row["audio_path"]))
        elif self.modality == "visual":
            sample["frames"] = read_face_frames(self._path(row["face_path"]), max_frames=N_FACE_FRAMES)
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
) -> dict[str, Any]:
    import torch

    result: dict[str, Any] = {
        "clip_id": [sample["clip_id"] for sample in samples],
    }
    if "label" in samples[0]:
        result["labels"] = torch.tensor([sample["label"] for sample in samples], dtype=torch.long)
    if modality == "text":
        result["inputs"] = dict(processor(
            [sample["text"] for sample in samples], padding=True, truncation=True,
            max_length=128, return_tensors="pt",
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


def _encode_batch(encoder: Any, batch: dict[str, Any], modality: str, image_stats: tuple[Any, Any] | None = None, frame_chunk: int = 8) -> Any:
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

    mean, std = image_stats  # type: ignore[misc]
    pooled: list[Any] = []
    for frames in batch["frames"]:
        frame_tensor = torch.as_tensor(frames, device=mean.device, dtype=torch.float32).div_(255.0)
        frame_tensor = (frame_tensor - mean) / std
        embeddings = [encoder(frame_tensor[start:start + frame_chunk]) for start in range(0, len(frame_tensor), frame_chunk)]
        sequence = torch.cat(embeddings, dim=0)
        pooled.append(_pool_mean_std(sequence.unsqueeze(0), torch.ones((1, len(sequence)), device=sequence.device, dtype=torch.bool)).squeeze(0))
    return torch.stack(pooled)


def _load_encoder(modality: str, candidate: str, device: Any) -> tuple[Any, Any, tuple[Any, Any] | None, dict[str, Any]]:
    spec = MODEL_REGISTRY[modality][candidate]
    if modality in ("text", "audio"):
        from transformers import AutoModel, AutoProcessor, AutoTokenizer

        if modality == "text":
            processor = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
            encoder = AutoModel.from_pretrained(spec["repo"], revision=spec["revision"])
        else:
            processor = AutoProcessor.from_pretrained(spec["repo"], revision=spec["revision"])
            encoder = AutoModel.from_pretrained(spec["repo"], revision=spec["revision"])
        encoder.to(device)
        image_stats = None
    else:
        import timm
        import torch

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


def _loader(
    frame: pd.DataFrame, dataset_dir: Path, modality: str, processor: Any,
    config: dict[str, Any], *, shuffle: bool, include_labels: bool = True,
):
    import torch

    max_audio_seconds = config.get("max_audio_seconds", 20.0)
    dataset = ModalityDataset(frame, dataset_dir, modality, include_labels=include_labels)
    return torch.utils.data.DataLoader(
        dataset, batch_size=_batch_size(modality, config), shuffle=shuffle, num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=lambda samples: collate_samples(
            samples, modality, processor, max_audio_seconds=max_audio_seconds,
        ),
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


def _extract_features(
    primary: pd.DataFrame, dataset_dir: Path, modality: str, candidate: str,
    result_dir: Path, meta: dict[str, Any], config: dict[str, Any], device: Any,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    cache_path = _cache_path(result_dir, candidate)
    cache_meta_path = cache_path.with_suffix(".json")
    fingerprint = {
        "manifest_sha256": meta["manifest_sha256"],
        "folds_sha256": meta["folds_sha256"],
        "media_signature": _media_signature(primary, dataset_dir, modality),
        "candidate": candidate,
        "revision": MODEL_REGISTRY[modality][candidate]["revision"],
        "modality": modality,
    }
    if (
        cache_path.is_file()
        and cache_meta_path.is_file()
        and json.loads(cache_meta_path.read_text(encoding="utf-8")) == fingerprint
    ):
        cached = np.load(cache_path, allow_pickle=False)
        return cached["clip_id"].astype(str), cached["features"].astype(np.float32)

    encoder, processor, image_stats, _ = _load_encoder(modality, candidate, device)
    loader = _loader(primary, dataset_dir, modality, processor, config, shuffle=False, include_labels=False)
    all_ids: list[str] = []
    all_features: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            ids = batch["clip_id"]
            batch = _move_batch(batch, device)
            with _autocast(device):
                features = _encode_batch(encoder, batch, modality, image_stats)
            all_ids.extend(ids)
            all_features.append(features.float().cpu().numpy())
    features = np.concatenate(all_features, axis=0).astype(np.float32)
    clip_ids = np.asarray(all_ids, dtype=str)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(".tmp")
    with temp_path.open("wb") as handle:
        np.savez_compressed(handle, clip_id=clip_ids, features=features)
    temp_path.replace(cache_path)
    cache_meta_path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return clip_ids, features


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=np.arange(len(PRIMARY_CLASSES)), average="macro", zero_division=0))


def _fit_head(
    x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
    *, seed: int, lr: float, weight_decay: float, epochs: int, patience: int,
    device: Any, batch_size: int = 128,
) -> dict[str, Any]:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    xtr = torch.as_tensor(x_train, dtype=torch.float32)
    ytr = torch.as_tensor(y_train, dtype=torch.long)
    xv = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    head = nn.Sequential(nn.LayerNorm(x_train.shape[1]), nn.Dropout(0.15), nn.Linear(x_train.shape[1], len(PRIMARY_CLASSES))).to(device)
    counts = np.bincount(y_train, minlength=len(PRIMARY_CLASSES)).astype(np.float32)
    weights = (len(y_train) / (len(PRIMARY_CLASSES) * np.maximum(counts, 1))).astype(np.float32)
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, device=device))
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    best_f1, best_state, best_epoch, stale = -1.0, None, 0, 0
    for epoch in range(epochs):
        head.train()
        order = torch.randperm(len(xtr))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            xb, yb = xtr[indices].to(device), ytr[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(head(xb), yb)
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            pred = head(xv).argmax(dim=-1).cpu().numpy()
        score = _macro_f1(y_val, pred)
        if score > best_f1:
            best_f1, best_epoch, stale = score, epoch + 1, 0
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    head.load_state_dict(best_state)
    return {"head": head, "val_macro_f1": best_f1, "best_epoch": best_epoch}


def _predict_head(head: Any, features: np.ndarray, device: Any) -> np.ndarray:
    import torch

    head.eval()
    with torch.inference_mode():
        return head(torch.as_tensor(features, dtype=torch.float32, device=device)).softmax(dim=-1).cpu().numpy()


def _make_classifier(encoder: Any, modality: str, image_stats: tuple[Any, Any] | None, feature_dim: int, device: Any):
    from torch import nn

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.head = nn.Sequential(nn.LayerNorm(feature_dim), nn.Dropout(0.15), nn.Linear(feature_dim, len(PRIMARY_CLASSES)))

        def forward(self, batch):
            pooled = _encode_batch(self.encoder, batch, modality, image_stats)
            return self.head(pooled)

    return Classifier().to(device)


def _build_warmup_cosine_scheduler(optimizer: Any, total_steps: int, warmup_ratio: float = 0.1) -> Any:
    import torch

    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total_steps * warmup_ratio))) if total_steps > 1 else 0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _fine_tune(
    *, primary: pd.DataFrame, folds: pd.DataFrame, dataset_dir: Path, modality: str,
    candidate: str, outer_fold: int, seed: int, config: dict[str, Any], device: Any,
    result_dir: Path, evaluate_test: bool,
) -> dict[str, Any]:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    assignment = folds.loc[folds["outer_fold"].astype(int).eq(outer_fold), ["clip_id", "role"]]
    split = primary.merge(assignment, on="clip_id", validate="one_to_one")
    train_frame = split.loc[split["role"].eq("train")].reset_index(drop=True)
    val_frame = split.loc[split["role"].eq("validation")].reset_index(drop=True)
    test_frame = split.loc[split["role"].eq("test")].reset_index(drop=True)
    encoder, processor, image_stats, spec = _load_encoder(modality, candidate, device)
    if hasattr(encoder, "gradient_checkpointing_enable"):
        encoder.gradient_checkpointing_enable()
    if hasattr(encoder, "set_grad_checkpointing"):
        encoder.set_grad_checkpointing(enable=True)
    feature_dim = int(encoder.config.hidden_size) if modality == "text" else (
        int(encoder.config.hidden_size) * 2 if modality == "audio" else int(encoder.num_features) * 2
    )
    model = _make_classifier(encoder, modality, image_stats, feature_dim, device)
    train_loader = _loader(train_frame, dataset_dir, modality, processor, config, shuffle=True)
    val_loader = _loader(val_frame, dataset_dir, modality, processor, config, shuffle=False)
    counts = np.bincount(train_frame["label_idx_6"].to_numpy(dtype=np.int64), minlength=len(PRIMARY_CLASSES)).astype(np.float32)
    weights = torch.as_tensor(len(train_frame) / (len(PRIMARY_CLASSES) * np.maximum(counts, 1)), device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    encoder_lr = float(config["finetune_lr"][modality])
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": encoder_lr},
        {"params": model.head.parameters(), "lr": encoder_lr * 10},
    ], weight_decay=0.01)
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
            if (step + 1) % accumulation == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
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
        score = _macro_f1(np.asarray(val_true), np.asarray(val_pred))
        if score > best_f1:
            best_f1, best_epoch, stale = score, epoch + 1, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= int(config["patience"]):
                break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    result: dict[str, Any] = {
        "candidate": candidate,
        "seed": seed,
        "outer_fold": outer_fold,
        "val_macro_f1": best_f1,
        "best_epoch": best_epoch,
        "train_seconds": time.perf_counter() - started,
        "checkpoint": str(checkpoint),
        "params_m_actual": sum(parameter.numel() for parameter in model.encoder.parameters()) / 1e6,
        "pretrained_from": spec["pretrained_from"],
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
        result["test_true"] = np.asarray(test_true, dtype=np.int64)
        result["test_probs"] = np.asarray(test_probs, dtype=np.float32)
        result["test_clip_ids"] = test_frame["clip_id"].astype(str).to_numpy()
    del model, encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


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
    if total_vram_gib < 7.0:
        print("WARNING: VRAM di bawah target 8 GiB; visual fine-tuning berisiko OOM.")

    feature_by_candidate: dict[str, dict[str, np.ndarray]] = {}
    for candidate in candidates:
        ids, features = _extract_features(primary, dataset_dir, modality, candidate, result_dir, meta, config, device)
        feature_by_candidate[candidate] = {clip_id: features[index] for index, clip_id in enumerate(ids)}
        print(f"frozen embeddings ready: {candidate} ({features.shape})")

    screen_rows: list[dict[str, Any]] = []
    selected_per_fold: dict[int, list[dict[str, Any]]] = {}
    grid = [(float(lr), float(wd)) for lr in config["screen_grid"]["lr"] for wd in config["screen_grid"]["weight_decay"]]
    for outer_fold in sorted(folds["outer_fold"].astype(int).unique()):
        assignment = folds.loc[folds["outer_fold"].astype(int).eq(outer_fold), ["clip_id", "role"]]
        split = primary.merge(assignment, on="clip_id", validate="one_to_one")
        train_ids = split.loc[split["role"].eq("train"), "clip_id"].astype(str).tolist()
        val_ids = split.loc[split["role"].eq("validation"), "clip_id"].astype(str).tolist()
        train_labels = split.loc[split["role"].eq("train"), "label_idx_6"].to_numpy(dtype=np.int64)
        val_labels = split.loc[split["role"].eq("validation"), "label_idx_6"].to_numpy(dtype=np.int64)
        candidate_scores: list[dict[str, Any]] = []
        for candidate in candidates:
            by_id = feature_by_candidate[candidate]
            x_train = np.stack([by_id[clip_id] for clip_id in train_ids])
            x_val = np.stack([by_id[clip_id] for clip_id in val_ids])
            for lr, weight_decay in grid:
                seed_scores = []
                for seed in config["seeds"]:
                    fit = _fit_head(
                        x_train, train_labels, x_val, val_labels, seed=int(seed), lr=lr,
                        weight_decay=weight_decay, epochs=int(config["screen_epochs"]),
                        patience=int(config["patience"]), device=device,
                    )
                    record = {
                        "modality": modality, "candidate": candidate, "outer_fold": outer_fold,
                        "seed": int(seed), "lr": lr, "weight_decay": weight_decay,
                        "val_macro_f1": fit["val_macro_f1"], "best_epoch": fit["best_epoch"],
                    }
                    screen_rows.append(record)
                    seed_scores.append(fit["val_macro_f1"])
                candidate_scores.append({
                    "candidate": candidate, "lr": lr, "weight_decay": weight_decay,
                    "val_macro_f1": float(np.mean(seed_scores)),
                })
            best_config = max(
                (record for record in candidate_scores if record["candidate"] == candidate),
                key=lambda record: record["val_macro_f1"],
            )
            print(f"fold {outer_fold} screen {candidate}: validation macro-F1={best_config['val_macro_f1']:.4f}")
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

    pd.DataFrame(screen_rows).to_csv(result_dir / "screen_metrics.csv", index=False)
    finetune_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    run_seeds = [int(seed) for seed in config["seeds"]]

    for outer_fold in sorted(folds["outer_fold"].astype(int).unique()):
        assignment = folds.loc[folds["outer_fold"].astype(int).eq(outer_fold), ["clip_id", "role"]]
        fold_split = primary.merge(assignment, on="clip_id", validate="one_to_one")
        split_counts = fold_split["role"].value_counts()

        for candidate in candidates:
            candidate_runs = []
            for seed in run_seeds:
                run = _fine_tune(
                    primary=primary, folds=folds, dataset_dir=dataset_dir, modality=modality,
                    candidate=candidate, outer_fold=outer_fold, seed=seed, config=config,
                    device=device, result_dir=result_dir, evaluate_test=True,
                )
                candidate_runs.append(run)
                finetune_rows.append({key: value for key, value in run.items() if not key.startswith("test_") and key != "checkpoint"})
                print(f"fold {outer_fold} fine-tune {candidate} seed={seed}: val macro-F1={run['val_macro_f1']:.4f}")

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
