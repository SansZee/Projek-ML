from __future__ import annotations

import pandas as pd

from emosi import select

CLASSES = ["senang", "sedih", "marah", "takut", "netral"]


def make_labels(
    *,
    films: int = 3,
    per_class: int = 20,
    classes: tuple[str, ...] = ("senang", "sedih"),
    confidence: int = 4,
) -> pd.DataFrame:
    rows = []
    for film in range(1, films + 1):
        film_id = f"F{film:03d}"
        for label in classes:
            for index in range(per_class):
                rows.append(
                    {
                        "utterance_id": f"{film_id}-{label}-{index:03d}",
                        "film_id": film_id,
                        "scene_id": f"{film_id}-S001",
                        "owner": "kesan",
                        "title": f"Film {film}",
                        "label": label,
                        "confidence": confidence,
                        "status": "sepakat",
                        "n_raters": 2,
                        "agreement": 1.0,
                        "start_s": 100.0 + index,
                        "end_s": 103.0 + index,
                        "duration_s": 3.0,
                        "actor_key": f"{film_id}-A01",
                        "emb_frames": 3,
                    }
                )
    return pd.DataFrame(rows)


def test_eligible_drops_non_classes_and_low_confidence():
    frame = make_labels(classes=("senang",))
    frame.loc[0, "label"] = "ambigu"
    frame.loc[1, "label"] = "tidak_layak"
    frame.loc[2, "confidence"] = 2
    kept, dropped = select.eligible(frame, classes=["senang"], min_conf=3)
    assert len(kept) == len(frame) - 3
    assert dropped["bukan_kelas"] == 2
    assert dropped["keyakinan_rendah"] == 1


def test_selection_keeps_every_eligible_row():
    frame = make_labels(films=3, per_class=20, classes=("senang", "sedih"))
    result = select.select_rows(frame, classes=["senang", "sedih"])
    assert len(result.rows) == len(frame)
    assert result.rows.groupby("film_id").size().tolist() == [40, 40, 40]


def test_missing_class_does_not_drop_other_rows():
    frame = make_labels(films=2, classes=("senang",))
    result = select.select_rows(frame, classes=["senang", "sedih"])
    assert set(result.rows["label"]) == {"senang"}
    assert len(result.rows) == len(frame)


def test_selection_is_deterministic():
    frame = make_labels(films=3, per_class=10)
    first = select.select_rows(frame, classes=list(CLASSES))
    second = select.select_rows(frame, classes=list(CLASSES))
    assert first.rows.equals(second.rows)


def test_clip_id_follows_utterance_id_and_columns_are_fixed():
    frame = make_labels(films=2, classes=("senang",))
    result = select.select_rows(frame, classes=["senang"])
    assert list(result.rows.columns) == select.SELECTED_COLUMNS
    assert (result.rows["clip_id"] == result.rows["utterance_id"]).all()


def test_class_counts_covers_every_class():
    frame = make_labels(films=2, classes=("senang", "sedih"))
    result = select.select_rows(frame, classes=list(CLASSES))
    counts = select.class_counts(result.rows, list(CLASSES))
    assert counts["senang"] == 40
    assert counts["sedih"] == 40
    assert counts["takut"] == 0


def test_per_film_matrix_totals_match():
    frame = make_labels(films=3, classes=("senang", "sedih"))
    result = select.select_rows(frame, classes=["senang", "sedih"])
    assert result.per_film["total"].sum() == len(result.rows)
