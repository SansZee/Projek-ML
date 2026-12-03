from __future__ import annotations

import json

import pandas as pd
import pytest

from training.data_pipeline import PRIMARY_CLASSES
from training.encoder_search import (
    _build_warmup_cosine_scheduler,
    _encode_batch,
    collate_samples,
    rank_from_validation,
    sha256_file,
    validate_prepared,
)


def test_validation_ranker_never_requires_test_metrics():
    rows = [
        {"candidate": "a", "val_macro_f1": 0.7, "test_macro_f1": 0.1},
        {"candidate": "a", "val_macro_f1": 0.8, "test_macro_f1": 1.0},
        {"candidate": "b", "val_macro_f1": 0.75, "test_macro_f1": 0.0},
    ]

    assert rank_from_validation(rows) == ["a", "b"]


def test_preflight_validates_hashes_and_film_groups(tmp_path):
    manifest_rows = []
    fold_rows = []
    for role, film in (("train", "F1"), ("validation", "F2"), ("test", "F3")):
        for index, label in enumerate(PRIMARY_CLASSES):
            clip_id = f"{film}-{index}"
            manifest_rows.append({
                "clip_id": clip_id,
                "film_id": film,
                "label": label,
                "include_primary": True,
                "label_idx_6": index,
            })
            fold_rows.append({"clip_id": clip_id, "film_id": film, "outer_fold": 0, "role": role})
    manifest_path = tmp_path / "manifest.csv"
    folds_path = tmp_path / "folds.csv"
    meta_path = tmp_path / "prepare_meta.json"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    pd.DataFrame(fold_rows).to_csv(folds_path, index=False)
    meta_path.write_text(json.dumps({
        "manifest_sha256": sha256_file(manifest_path),
        "folds_sha256": sha256_file(folds_path),
        "n_clips": len(manifest_rows),
        "n_primary_6": len(manifest_rows),
        "outer_folds": 1,
    }), encoding="utf-8")

    primary, folds, _ = validate_prepared(manifest_path, folds_path, meta_path)

    assert len(primary) == len(manifest_rows)
    assert len(folds) == len(fold_rows)


def test_preflight_fails_on_changed_split_hash(tmp_path):
    manifest_path = tmp_path / "manifest.csv"
    folds_path = tmp_path / "folds.csv"
    meta_path = tmp_path / "prepare_meta.json"
    manifest_path.write_text("clip_id\n1\n", encoding="utf-8")
    folds_path.write_text("clip_id\n1\n", encoding="utf-8")
    meta_path.write_text(json.dumps({"manifest_sha256": "wrong", "folds_sha256": "wrong"}), encoding="utf-8")

    try:
        validate_prepared(manifest_path, folds_path, meta_path)
    except ValueError as error:
        assert "manifest.csv hash" in str(error)
    else:
        raise AssertionError("preflight seharusnya menolak hash manifest yang salah")


def test_text_encode_batch_uses_attention_masked_mean_pooling():
    torch = pytest.importorskip("torch")

    class DummyOut:
        def __init__(self, last_hidden_state):
            self.last_hidden_state = last_hidden_state

    class DummyEncoder:
        def __call__(self, **kwargs):
            # Batch 1, 3 tokens, hidden dim 2; token 2 is padding and has huge value
            hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [999.0, 999.0]]])
            return DummyOut(hidden)

    batch = {
        "inputs": {
            "input_ids": torch.tensor([[10, 20, 0]]),
            "attention_mask": torch.tensor([[1, 1, 0]]),
        }
    }
    pooled = _encode_batch(DummyEncoder(), batch, "text")
    assert torch.allclose(pooled, torch.tensor([[2.0, 3.0]]))


def test_warmup_cosine_scheduler_ramps_and_decays():
    torch = pytest.importorskip("torch")

    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([param], lr=1e-3)
    sched = _build_warmup_cosine_scheduler(opt, total_steps=10, warmup_ratio=0.2)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    # Warmup (2 steps): 0.5e-3 -> 1.0e-3, then cosine decay down to 0
    assert abs(lrs[0] - 0.5e-3) < 1e-8
    assert abs(lrs[1] - 1.0e-3) < 1e-8
    assert lrs[-1] < lrs[2]


def test_audio_collate_applies_safety_max_length():
    import numpy as np
    torch = pytest.importorskip("torch")

    captured = {}

    def dummy_processor(audios, **kwargs):
        captured.update(kwargs)
        return {"input_values": torch.zeros((len(audios), 16))}

    samples = [{"clip_id": "c1", "audio": np.zeros(1600, dtype=np.float32)}]
    collate_samples(samples, "audio", dummy_processor, max_audio_seconds=20.0)
    assert captured["truncation"] is True
    assert captured["max_length"] == 320_000
