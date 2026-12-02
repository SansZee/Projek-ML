from __future__ import annotations

import wave

import numpy as np
import pandas as pd

from training.data_pipeline import (
    PRIMARY_CLASSES,
    RawMultimodalDataset,
    build_fold_assignments,
    collate_multimodal,
    read_audio,
    tokenize_text_batch,
)


def test_group_folds_keep_films_whole_and_have_all_primary_classes():
    rows = []
    for film in range(20):
        for label in PRIMARY_CLASSES:
            rows.append(
                {
                    "clip_id": f"F{film:02d}-{label}",
                    "film_id": f"F{film:02d}",
                    "label": label,
                    "include_primary": True,
                }
            )
        if film % 2 == 0:
            rows.append(
                {
                    "clip_id": f"F{film:02d}-jijik",
                    "film_id": f"F{film:02d}",
                    "label": "jijik",
                    "include_primary": False,
                }
            )
    frame = pd.DataFrame(rows)

    assignments = build_fold_assignments(frame, n_splits=5, split_seed=42)

    assert len(assignments) == len(frame) * 5
    for fold in range(5):
        assignment = assignments[assignments.outer_fold == fold]
        assert assignment.clip_id.is_unique
        roles = assignment.groupby("film_id").role.nunique()
        assert roles.max() == 1
        primary = frame[frame.include_primary].merge(
            assignment[["clip_id", "role"]], on="clip_id", validate="one_to_one"
        )
        for role in ("train", "validation", "test"):
            assert set(primary.loc[primary.role == role, "label"]) == set(PRIMARY_CLASSES)


def test_collate_uses_dynamic_padding_and_valid_masks():
    samples = [
        {
            "clip_id": "a", "film_id": "F1", "text": "hi", "audio": np.ones(3),
            "faces": np.ones((2, 3, 224, 224), dtype=np.uint8), "label": 0,
        },
        {
            "clip_id": "b", "film_id": "F2", "text": "hello there", "audio": np.ones(5),
            "faces": np.ones((1, 3, 224, 224), dtype=np.uint8), "label": 1,
        },
    ]

    batch = collate_multimodal(samples)

    assert batch["audio"].shape == (2, 5)
    assert batch["audio_attention_mask"].tolist() == [[True, True, True, False, False], [True] * 5]
    assert batch["faces"].shape == (2, 2, 3, 224, 224)
    assert batch["face_attention_mask"].tolist() == [[True, True], [True, False]]
    assert batch["text"] == ["hi", "hello there"]
    assert batch["label"].tolist() == [0, 1]


def test_class_protocol_filters_jijik_only_in_primary_dataset(tmp_path):
    frame = pd.DataFrame(
        [
            {"clip_id": "a", "include_primary": True, "label_idx_6": 0, "label_idx_7": 0},
            {"clip_id": "b", "include_primary": False, "label_idx_6": -1, "label_idx_7": 6},
        ]
    )

    primary = RawMultimodalDataset(frame, tmp_path, class_protocol="primary_6")
    all_classes = RawMultimodalDataset(frame, tmp_path, class_protocol="all_7")

    assert len(primary) == 1
    assert len(all_classes) == 2


def test_read_audio_preserves_waveform_length(tmp_path):
    path = tmp_path / "sample.wav"
    pcm = np.array([0, 16384, -16384], dtype="<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(pcm.tobytes())

    result = read_audio(path)

    assert result.shape == (3,)
    assert np.allclose(result, [0.0, 0.5, -0.5])


def test_text_tokenizer_gets_batch_padding_mask_and_limit():
    class FakeTokenizer:
        def __call__(self, texts, **kwargs):
            return {"texts": texts, **kwargs}

    result = tokenize_text_batch(["hello"], FakeTokenizer())

    assert result["padding"] is True
    assert result["truncation"] is True
    assert result["max_length"] == 128
    assert result["return_tensors"] == "np"
