"""Seleksi label final (``09_select.py``).

Tidak ada kuota per kelas maupun batas kontribusi per film: semua label yang
lolos saringan dipakai, sehingga ukuran dataset mengikuti jumlah data yang
tersedia. Saringan hanya membuang label yang bukan kelas dan label yang
keyakinannya di bawah ``selection.min_label_conf``.

Hasilnya deterministik untuk data yang sama: urut kelas, film, lalu ujaran.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

AMBIGUOUS = "ambigu"
NOT_ELIGIBLE = "tidak_layak"

SELECTED_COLUMNS = [
    "clip_id",
    "utterance_id",
    "film_id",
    "scene_id",
    "owner",
    "title",
    "label",
    "confidence",
    "status",
    "n_raters",
    "agreement",
    "start_s",
    "end_s",
    "duration_s",
    "actor_key",
    "emb_frames",
]


@dataclass
class Selection:
    rows: pd.DataFrame
    per_film: pd.DataFrame = field(default_factory=pd.DataFrame)


def eligible(
    labels: pd.DataFrame,
    *,
    classes: list[str],
    min_conf: float,
) -> tuple[pd.DataFrame, pd.Series]:
    """Buang label yang tidak boleh masuk dataset, beserta alasannya."""
    frame = labels.copy()
    frame["label"] = frame["label"].astype(str)
    frame["confidence"] = pd.to_numeric(frame["confidence"], errors="coerce").fillna(0)

    known = frame["label"].isin(classes)
    reasons = pd.Series("", index=frame.index, dtype=object)
    reasons[~known] = "bukan_kelas"
    reasons[known & (frame["confidence"] < float(min_conf))] = "keyakinan_rendah"
    keep = reasons == ""
    return frame[keep].copy(), reasons[~keep].value_counts()


def select_rows(frame: pd.DataFrame, *, classes: list[str]) -> Selection:
    """Ambil semua label kelas tanpa kuota."""
    frame = frame.copy()
    frame["label"] = frame["label"].astype(str)
    selected = frame[frame["label"].isin(classes)].copy()
    if selected.empty:
        return Selection(rows=pd.DataFrame(columns=SELECTED_COLUMNS))

    selected["clip_id"] = selected["utterance_id"].astype(str)
    for column in SELECTED_COLUMNS:
        if column not in selected.columns:
            selected[column] = ""
    selected = selected[SELECTED_COLUMNS].sort_values(
        ["label", "film_id", "utterance_id"], kind="stable"
    ).reset_index(drop=True)

    counts = selected.groupby(["film_id", "label"]).size().unstack(fill_value=0)
    for label in classes:
        if label not in counts.columns:
            counts[label] = 0
    counts = counts[classes]
    counts["total"] = counts.sum(axis=1)
    counts = counts.reset_index().sort_values("film_id", kind="stable")

    return Selection(rows=selected, per_film=counts)


def class_counts(selected: pd.DataFrame, classes: list[str]) -> dict[str, int]:
    values = selected["label"].astype(str).value_counts().to_dict() if len(selected) else {}
    return {label: int(values.get(label, 0)) for label in classes}
