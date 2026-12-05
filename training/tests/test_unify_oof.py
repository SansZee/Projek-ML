from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from training.tools.unify_oof import PROB_COLUMNS, check, unify_frames


def _rows(clip_id: str, fold: int, label: int, seed: int | None, shift: float = 0.0) -> dict:
    probabilities = np.full(6, 0.1)
    probabilities[label] += 0.2
    probabilities[label] += shift
    probabilities = probabilities / probabilities.sum()
    row = {"clip_id": clip_id, "outer_fold": fold, "true_label": label}
    row.update({column: float(value) for column, value in zip(PROB_COLUMNS, probabilities)})
    if seed is not None:
        row["seed"] = seed
    return row


def test_unify_averages_probabilities_across_seeds():
    frame = pd.DataFrame(
        [
            _rows("a", 0, 2, 42, shift=0.0),
            _rows("a", 0, 2, 123, shift=0.4),
            _rows("a", 0, 2, 2026, shift=0.2),
        ]
    )

    grouped = unify_frames(frame, seeds=[42, 123, 2026])

    assert len(grouped) == 1
    assert grouped["pred"].iloc[0] == 2
    assert grouped["seed_basis"].iloc[0] == "mean_of_42_123_2026"
    assert np.isclose(grouped[PROB_COLUMNS].to_numpy().sum(), 1.0)


def test_unify_rejects_incomplete_seed_coverage():
    frame = pd.DataFrame([_rows("a", 0, 1, 42), _rows("a", 0, 1, 123)])

    with pytest.raises(ValueError, match="seed lengkap"):
        unify_frames(frame, seeds=[42, 123, 2026])


def test_check_requires_every_class_in_every_fold():
    rows = [_rows(f"c{label}", 0, label, None) for label in range(6)]
    grouped = unify_frames(pd.DataFrame(rows), seeds=[42, 123, 2026])

    with pytest.raises(ValueError, match="outer_fold tidak lengkap"):
        check(grouped, expected_clips=6)
