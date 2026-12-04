from __future__ import annotations

import json

import pandas as pd
import pytest

from training.data_pipeline import PRIMARY_CLASSES
from training.encoder_search import (
    _build_warmup_cosine_scheduler,
    _compute_memory_fraction,
    _encode_batch,
    _load_cached_finetune,
    _make_classifier,
    _pool_mean_std,
    _PrefetchLoader,
    _save_cached_finetune,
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


def test_compute_memory_fraction_bounds():
    assert _compute_memory_fraction(8.0, 7.2) == pytest.approx(0.90)
    assert _compute_memory_fraction(7.93, 7.6) == pytest.approx(7.6 / 7.93)
    assert _compute_memory_fraction(8.0, 7.95) == pytest.approx(0.97)
    assert _compute_memory_fraction(6.0, 7.6) is None
    assert _compute_memory_fraction(8.0, None) is None
    with pytest.raises(ValueError):
        _compute_memory_fraction(8.0, 0.0)


def test_visual_batched_encode_matches_per_clip_pooling():
    import numpy as np

    torch = pytest.importorskip("torch")
    from torch import nn

    torch.manual_seed(0)
    encoder = nn.Sequential(nn.Conv2d(3, 4, kernel_size=3, padding=1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    mean = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
    std = torch.tensor([0.25, 0.25, 0.25]).view(1, 3, 1, 1)
    clips = [
        np.random.default_rng(1).integers(0, 256, size=(5, 3, 8, 8), dtype=np.uint8),
        np.random.default_rng(2).integers(0, 256, size=(3, 3, 8, 8), dtype=np.uint8),
    ]
    batched = _encode_batch(encoder, {"frames": clips}, "visual", (mean, std), frame_chunk=32)

    ref = []
    for frames in clips:
        x = (torch.from_numpy(frames).float() / 255.0 - mean) / std
        seq = encoder(x)
        mask = torch.ones((1, len(seq)), dtype=torch.bool)
        ref.append(_pool_mean_std(seq.unsqueeze(0), mask).squeeze(0))
    assert torch.allclose(batched, torch.stack(ref), atol=1e-6)


def test_prefetch_loader_preserves_deterministic_shuffle():
    torch = pytest.importorskip("torch")

    dataset = [{"clip_id": f"c{i}", "val": i} for i in range(11)]
    collate = lambda items: [x["val"] for x in items]
    torch.manual_seed(42)
    expected_order = torch.randperm(len(dataset)).tolist()

    torch.manual_seed(42)
    loader = _PrefetchLoader(dataset, batch_size=3, shuffle=True, collate_fn=collate, num_workers=3, prefetch_batches=3)
    got = [v for batch in loader for v in batch]
    assert got == expected_order
    assert len(loader) == 4


def test_visual_resize_for_260_image_size():
    import numpy as np

    torch = pytest.importorskip("torch")
    from torch import nn

    seen_shapes = []

    class ShapeCheckingEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)

        def forward(self, x):
            seen_shapes.append(tuple(x.shape))
            return self.conv(x).mean(dim=(2, 3))

    encoder = ShapeCheckingEncoder()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    clf = _make_classifier(
        encoder, "visual", (mean, std), feature_dim=8, device=torch.device("cpu"),
        frame_chunk=32, image_size=260,
    )
    batch = {"frames": [np.zeros((3, 3, 224, 224), dtype=np.uint8)]}
    out = clf(batch)
    assert out.shape == (1, len(PRIMARY_CLASSES))
    assert seen_shapes == [(3, 3, 260, 260)]


def test_visual_classifier_buffers_and_backward_cpu():
    import numpy as np

    torch = pytest.importorskip("torch")
    from torch import nn

    class TinyVisualEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv2d(3, 4, kernel_size=3, padding=1)

        def forward(self, x):
            return self.proj(x).mean(dim=(2, 3))

    encoder = TinyVisualEncoder()
    mean = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
    std = torch.tensor([0.25, 0.25, 0.25]).view(1, 3, 1, 1)
    clf = _make_classifier(encoder, "visual", (mean, std), feature_dim=8, device=torch.device("cpu"), frame_chunk=3)
    assert "image_mean" not in clf.state_dict()
    assert "image_std" not in clf.state_dict()

    batch = {
        "frames": [
            np.full((5, 3, 8, 8), 128, dtype=np.uint8),
            np.full((2, 3, 8, 8), 64, dtype=np.uint8),
        ],
    }
    logits = clf(batch)
    assert logits.shape == (2, len(PRIMARY_CLASSES))
    logits.sum().backward()
    assert encoder.proj.weight.grad is not None


def test_finetune_cache_roundtrip_and_fingerprint_invalidation(tmp_path):
    import numpy as np

    fp = {"manifest_sha256": "abc", "candidate": "convnext-tiny", "seed": 42, "evaluate_test": True}
    run = {
        "candidate": "convnext-tiny",
        "seed": 42,
        "outer_fold": 0,
        "val_macro_f1": 0.6123,
        "best_epoch": 3,
        "train_seconds": 12.5,
        "checkpoint": str(tmp_path / "ckpt.pt"),
        "params_m_actual": 27.8,
        "pretrained_from": "ImageNet-1K",
        "test_true": np.array([0, 1, 2], dtype=np.int64),
        "test_probs": np.full((3, 6), 1.0 / 6.0, dtype=np.float32),
        "test_clip_ids": np.array(["c1", "c2", "c3"]),
    }
    _save_cached_finetune(tmp_path, "fold0_convnext-tiny_seed42", fp, run)
    loaded = _load_cached_finetune(tmp_path, "fold0_convnext-tiny_seed42", fp)
    assert loaded is not None
    assert loaded["val_macro_f1"] == pytest.approx(0.6123)
    assert np.array_equal(loaded["test_true"], run["test_true"])
    assert np.allclose(loaded["test_probs"], run["test_probs"])
    assert np.array_equal(loaded["test_clip_ids"], run["test_clip_ids"])

    # Mismatched fingerprint must not reuse cached run
    assert _load_cached_finetune(tmp_path, "fold0_convnext-tiny_seed42", {**fp, "seed": 123}) is None


def test_finetune_cache_handles_numpy_scalars_and_pandas_object_clip_ids(tmp_path):
    import numpy as np

    fp = {"manifest_sha256": "abc", "candidate": "convnext-tiny", "outer_fold": 0, "seed": 42, "evaluate_test": True}
    run = {
        "candidate": "convnext-tiny",
        "seed": np.int64(42),
        "outer_fold": np.int64(0),
        "val_macro_f1": np.float64(0.6123),
        "best_epoch": np.int64(3),
        "train_seconds": np.float64(12.5),
        "checkpoint": tmp_path / "ckpt.pt",
        "params_m_actual": np.float64(27.8),
        "pretrained_from": "ImageNet-1K",
        "test_true": np.array([0, 1, 2], dtype=np.int64),
        "test_probs": np.full((3, 6), 1.0 / 6.0, dtype=np.float32),
        "test_clip_ids": pd.Series(["c1", "c2", "c3"]).astype(str).to_numpy(),
    }
    assert run["test_clip_ids"].dtype == object
    _save_cached_finetune(tmp_path, "fold0_convnext-tiny_seed42", fp, run)
    loaded = _load_cached_finetune(tmp_path, "fold0_convnext-tiny_seed42", fp)
    assert loaded is not None
    assert loaded["outer_fold"] == 0 and isinstance(loaded["outer_fold"], int)
    assert loaded["val_macro_f1"] == pytest.approx(0.6123)
    assert np.array_equal(loaded["test_clip_ids"], np.array(["c1", "c2", "c3"], dtype=str))


def test_model_registry_includes_v2_a1_t1_models():
    from training.encoder_search import MODEL_REGISTRY

    assert {"farl-vit-b16", "clip-vit-b16"} <= set(MODEL_REGISTRY["visual"])
    assert {"wav2vec2-base-superb-er", "hubert-base-superb-er"} <= set(MODEL_REGISTRY["audio"])
    assert {"bert-base-uncased-emotion", "roberta-base-emotion"} <= set(MODEL_REGISTRY["text"])
    for mod in ("visual", "audio", "text"):
        for cand, spec in MODEL_REGISTRY[mod].items():
            assert spec.get("revision"), f"missing revision for {mod}/{cand}"


def test_attach_dialog_context_respects_film_and_scene_boundaries(tmp_path):
    from training.encoder_search import _attach_dialog_context

    manifest = pd.DataFrame([
        {"clip_id": "f1_s1_b", "film_id": "f1", "scene_id": "s1", "start_s": 5.0, "text": "Second in s1."},
        {"clip_id": "f1_s1_a", "film_id": "f1", "scene_id": "s1", "start_s": 1.0, "text": "First in s1."},
        {"clip_id": "f1_s2_a", "film_id": "f1", "scene_id": "s2", "start_s": 10.0, "text": "First in s2."},
        {"clip_id": "f2_s1_a", "film_id": "f2", "scene_id": "s1", "start_s": 0.5, "text": "First in f2."},
        {"clip_id": "extra_nonprimary", "film_id": "f1", "scene_id": "s1", "start_s": 8.0, "text": "Third non-primary."},
        {"clip_id": "f1_s1_c", "film_id": "f1", "scene_id": "s1", "start_s": 12.0, "text": "Fourth in s1."},
    ])
    manifest_path = tmp_path / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    primary = manifest[manifest["clip_id"] != "extra_nonprimary"].copy().reset_index(drop=True)
    out = _attach_dialog_context(primary, manifest_path, window=1)
    by_id = dict(zip(out["clip_id"], out["prev_text"]))
    assert by_id["f1_s1_a"] == ""
    assert by_id["f1_s1_b"] == "First in s1."
    assert by_id["f1_s1_c"] == "Third non-primary."
    assert by_id["f1_s2_a"] == ""
    assert by_id["f2_s1_a"] == ""


def test_collate_text_with_dialog_context_mock_and_real_tokenizers():
    from typing import Any

    from training.encoder_search import MODEL_REGISTRY

    captured_calls: list[tuple[Any, ...]] = []
    padded_calls: list[tuple[int, int]] = []

    class MockProcessor:
        def __call__(self, first, second=None, *, truncation=True, max_length=128):
            captured_calls.append((first, second, truncation, max_length))
            return {"input_ids": [1, 2, 3]}

        def pad(self, encoded, *, padding=True, return_tensors="pt"):
            padded_calls.append((len(encoded), int(padding)))
            return {"input_ids": [[1, 2, 3] for _ in encoded]}

    samples = [
        {"clip_id": "c1", "text": "target one", "prev_text": "prev one", "label": 0},
        {"clip_id": "c2", "text": "target two", "prev_text": "", "label": 1},
    ]
    out = collate_samples(samples, "text", MockProcessor(), max_text_length=160)
    assert out["inputs"] == {"input_ids": [[1, 2, 3], [1, 2, 3]]}
    assert captured_calls[0] == ("prev one", "target one", "only_first", 160)
    assert captured_calls[1] == ("target two", None, True, 160)
    assert padded_calls == [(2, 1)]

    transformers = pytest.importorskip("transformers")
    for cand in ("bert-base-uncased-emotion", "roberta-base-emotion"):
        spec = MODEL_REGISTRY["text"][cand]
        try:
            tok = transformers.AutoTokenizer.from_pretrained(
                spec["repo"], revision=spec["revision"], local_files_only=True,
            )
        except OSError:
            continue
        encoded = collate_samples(samples, "text", tok, max_text_length=160)
        ids_with_ctx = encoded["inputs"]["input_ids"][0].tolist()
        assert len(ids_with_ctx) <= 160
        assert tok.sep_token_id in ids_with_ctx

        # Long target (>160 tokens) must NOT crash with only_first TruncationError
        long_samples = [
            {"clip_id": "long1", "text": "word " * 250, "prev_text": "short prev", "label": 0},
            {"clip_id": "short1", "text": "ok", "prev_text": "prev", "label": 1},
        ]
        long_out = collate_samples(long_samples, "text", tok, max_text_length=160)
        assert long_out["inputs"]["input_ids"].shape == (2, 160)


def test_build_loss_fn_modes_and_fp16_focal_stability():
    import numpy as np
    torch = pytest.importorskip("torch")
    from training.encoder_search import _build_loss_fn

    labels = np.array([0] * 100 + [1] * 25 + [2] * 4 + [3] * 10 + [4] * 10 + [5] * 10, dtype=np.int64)
    _, w_ce = _build_loss_fn(labels, loss_type="weighted_ce", device=torch.device("cpu"))
    loss_sm, w_sm = _build_loss_fn(labels, loss_type="smoothed_ce", device=torch.device("cpu"))
    loss_foc, w_foc = _build_loss_fn(labels, loss_type="focal", focal_gamma=2.0, device=torch.device("cpu"))

    assert w_sm.mean().item() == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(w_sm, w_foc)
    assert (w_sm.max() / w_sm.min()).item() < (w_ce.max() / w_ce.min()).item()

    logits_fp16 = torch.randn(8, 6, dtype=torch.float16, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3, 4, 5, 0, 2], dtype=torch.long)
    val_sm = loss_sm(logits_fp16.float(), targets)
    val_foc = loss_foc(logits_fp16, targets)
    assert torch.isfinite(val_sm) and torch.isfinite(val_foc)
    val_foc.backward()
    assert logits_fp16.grad is not None and torch.isfinite(logits_fp16.grad).all()


@pytest.mark.parametrize("use_grad_ckpt", [False, True])
def test_partial_unfreeze_and_grad_ckpt_on_clip_bert_wav2vec(use_grad_ckpt):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from training.encoder_search import (
        _apply_partial_unfreeze,
        _build_hf_clip_vision_wrapper,
        _enable_grad_checkpointing,
    )

    clip_cfg = transformers.CLIPVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, image_size=32, patch_size=16,
    )
    clip_enc = _build_hf_clip_vision_wrapper(transformers.CLIPVisionModel(clip_cfg))
    trainable, total = _apply_partial_unfreeze(clip_enc, 2)
    assert 0 < trainable < total
    assert not any(p.requires_grad for p in clip_enc.vision_model.encoder.layers[0].parameters())
    assert all(p.requires_grad for p in clip_enc.vision_model.encoder.layers[2].parameters())
    assert all(p.requires_grad for p in clip_enc.vision_model.encoder.layers[3].parameters())
    assert all(p.requires_grad for p in clip_enc.vision_model.post_layernorm.parameters())
    if use_grad_ckpt:
        _enable_grad_checkpointing(clip_enc)
    out = clip_enc(torch.randn(2, 3, 32, 32))
    (out * torch.linspace(0.5, 1.5, out.shape[-1])).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in clip_enc.vision_model.encoder.layers[2].parameters() if p.ndim > 1)
    assert all(p.grad is None for p in clip_enc.vision_model.encoder.layers[0].parameters())

    bert_cfg = transformers.BertConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=4, num_attention_heads=4, intermediate_size=64,
    )
    bert_enc = transformers.BertModel(bert_cfg)
    t_b, tot_b = _apply_partial_unfreeze(bert_enc, 2)
    assert 0 < t_b < tot_b
    if use_grad_ckpt:
        _enable_grad_checkpointing(bert_enc)
    b_out = bert_enc(input_ids=torch.randint(0, 64, (2, 8)), attention_mask=torch.ones(2, 8, dtype=torch.long)).last_hidden_state
    (b_out * torch.linspace(0.5, 1.5, b_out.shape[-1])).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in bert_enc.encoder.layer[2].parameters() if p.ndim > 1)
    assert all(p.grad is None for p in bert_enc.encoder.layer[0].parameters())

    w2v_cfg = transformers.Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=4, intermediate_size=64,
        conv_dim=(16, 16, 16, 16, 16, 16, 16), conv_stride=(5, 2, 2, 2, 2, 2, 2), conv_kernel=(10, 3, 3, 3, 3, 2, 2),
    )
    w2v_enc = transformers.Wav2Vec2Model(w2v_cfg)
    t_w, tot_w = _apply_partial_unfreeze(w2v_enc, 2)
    assert 0 < t_w < tot_w
    if use_grad_ckpt:
        _enable_grad_checkpointing(w2v_enc)
    w_out = w2v_enc(input_values=torch.randn(2, 4800)).last_hidden_state
    (w_out * torch.linspace(0.5, 1.5, w_out.shape[-1])).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in w2v_enc.encoder.layers[2].parameters() if p.ndim > 1)
    assert all(p.grad is None for p in w2v_enc.encoder.layers[0].parameters())


def test_attentive_pooling_stage_a_and_stage_b_roundtrip():
    import numpy as np
    torch = pytest.importorskip("torch")
    from torch import nn

    from training.encoder_search import (
        _build_attentive_pool,
        _finetune_fingerprint,
        _fit_head,
    )

    rng = np.random.default_rng(7)
    x_tr = rng.normal(size=(24, 6, 8)).astype(np.float16)
    y_tr = np.tile(np.arange(len(PRIMARY_CLASSES)), 4).astype(np.int64)
    l_tr = rng.integers(2, 7, size=24, dtype=np.int32)
    x_va = rng.normal(size=(12, 6, 8)).astype(np.float16)
    y_va = np.tile(np.arange(len(PRIMARY_CLASSES)), 2).astype(np.int64)
    l_va = rng.integers(2, 7, size=12, dtype=np.int32)

    fit = _fit_head(
        x_tr, y_tr, x_va, y_va, seed=42, lr=1e-3, weight_decay=1e-2, epochs=2, patience=2,
        device=torch.device("cpu"), batch_size=8, loss_type="smoothed_ce", len_train=l_tr, len_val=l_va,
    )
    assert np.isfinite(fit["val_macro_f1"])

    class TinyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv2d(3, 8, kernel_size=3, padding=1)

        def forward(self, x):
            return self.proj(x).mean(dim=(2, 3))

    pool = _build_attentive_pool(8)
    clf = _make_classifier(
        TinyEncoder(), "visual",
        (torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)),
        feature_dim=16, device=torch.device("cpu"), frame_chunk=3, pool=pool,
    )
    logits = clf({"frames": [np.full((4, 3, 8, 8), 120, dtype=np.uint8), np.full((2, 3, 8, 8), 80, dtype=np.uint8)]})
    assert logits.shape == (2, len(PRIMARY_CLASSES))
    logits.sum().backward()
    assert any(p.grad is not None for p in clf.pool.parameters())

    base_cfg = {
        "finetune_epochs": 10, "patience": 4, "finetune_lr": {"visual": 5e-6},
        "batch_size": {"visual": 2}, "grad_accumulation": {"visual": 8},
    }
    meta = {"manifest_sha256": "m", "folds_sha256": "f"}
    fp_v1 = _finetune_fingerprint(meta=meta, modality="visual", candidate="convnext-tiny", outer_fold=0, seed=42, config=base_cfg, evaluate_test=True)
    fp_v2 = _finetune_fingerprint(
        meta=meta, modality="visual", candidate="convnext-tiny", outer_fold=0, seed=42,
        config={**base_cfg, "loss_type": "smoothed_ce", "visual_pooling": "attention", "unfreeze_last_n_blocks": 2, "finetune_weight_decay": 0.05},
        evaluate_test=True,
    )
    assert "loss_type" not in fp_v1 and "visual_pooling" not in fp_v1
    assert fp_v2["loss_type"] == "smoothed_ce" and fp_v2["visual_pooling"] == "attention"
    assert fp_v2["unfreeze_last_n_blocks"] == 2 and fp_v2["finetune_weight_decay"] == 0.05
    assert fp_v1 != fp_v2


def test_resolve_grad_ckpt_auto_mode(monkeypatch):
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    from training.encoder_search import _resolve_grad_ckpt

    cfg = {"gradient_checkpointing": "auto"}
    assert _resolve_grad_ckpt(cfg, "visual", torch.device("cpu")) is False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: SimpleNamespace(total_memory=int(6.0 * (2**30))))
    assert _resolve_grad_ckpt(cfg, "visual", torch.device("cuda")) is True

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: SimpleNamespace(total_memory=int(7.93 * (2**30))))
    assert _resolve_grad_ckpt(cfg, "visual", torch.device("cuda")) is False

