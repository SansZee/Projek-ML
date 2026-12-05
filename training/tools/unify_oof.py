"""Unify per-seed OOF predictions into the single artifact the fusion stage consumes.

Each modality owner runs this once, so the fusion stage receives one probability
row per clip instead of deciding the seed basis itself.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

N_CLASSES = 6
PROB_COLUMNS = [f"prob_{index}" for index in range(N_CLASSES)]
LABEL_CANDIDATES = ("true_label", "label", "y_true", "label_idx_6")


def read_oof(paths: Iterable[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        missing = {"clip_id", "outer_fold", *PROB_COLUMNS} - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: kolom wajib tidak ada: {sorted(missing)}")
        frame["source_file"] = Path(path).name
        frames.append(frame)
    if not frames:
        raise ValueError("tidak ada file OOF yang diberikan")
    return pd.concat(frames, ignore_index=True)


def unify_frames(frame: pd.DataFrame, seeds: list[int]) -> pd.DataFrame:
    """Average probabilities per clip across the expected seeds."""
    if "seed" in frame.columns:
        frame = frame.copy()
        frame["seed"] = frame["seed"].astype(int)
        unexpected = set(frame["seed"]) - set(seeds)
        if unexpected:
            raise ValueError(f"seed tidak dikenal: {sorted(unexpected)}")
        coverage = frame.groupby("clip_id")["seed"].nunique()
        incomplete = coverage[coverage != len(seeds)]
        if len(incomplete):
            raise ValueError(f"{len(incomplete)} klip tidak punya {len(seeds)} seed lengkap")
        grouped = frame.groupby("clip_id", as_index=False).agg(
            outer_fold=("outer_fold", "first"),
            **{column: (column, "mean") for column in PROB_COLUMNS},
        )
        seed_basis = "mean_of_" + "_".join(str(seed) for seed in seeds)
    else:
        grouped = frame.copy()
        if grouped["clip_id"].duplicated().any():
            raise ValueError("file tanpa kolom seed punya clip_id duplikat")
        seed_basis = str(frame["seed_basis"].iloc[0]) if "seed_basis" in frame else "preaggregated"

    label_column = next((column for column in LABEL_CANDIDATES if column in frame.columns), None)
    if label_column is not None:
        labels = frame.groupby("clip_id")[label_column].first()
        grouped[label_column] = grouped["clip_id"].map(labels).astype(int)
        grouped = grouped.rename(columns={label_column: "true_label"})

    total = grouped[PROB_COLUMNS].sum(axis=1)
    if not np.allclose(total, 1.0, atol=1e-3):
        raise ValueError("probabilitas tidak berjumlah 1; cek apakah prob_* = logits")
    grouped["pred"] = grouped[PROB_COLUMNS].to_numpy().argmax(axis=1)
    grouped["seed_basis"] = seed_basis
    grouped["outer_fold"] = grouped["outer_fold"].astype(int)
    return grouped.sort_values("clip_id").reset_index(drop=True)


def check(grouped: pd.DataFrame, *, expected_clips: int) -> dict[str, object]:
    if len(grouped) != expected_clips:
        raise ValueError(f"jumlah baris {len(grouped)}, seharusnya {expected_clips}")
    if grouped["clip_id"].duplicated().any():
        raise ValueError("clip_id duplikat setelah unifikasi")
    folds = sorted(grouped["outer_fold"].unique().tolist())
    if folds != [0, 1, 2, 3, 4]:
        raise ValueError(f"outer_fold tidak lengkap: {folds}")
    report: dict[str, object] = {"n_clips": len(grouped), "outer_folds": folds}
    if "true_label" in grouped:
        for fold, part in grouped.groupby("outer_fold"):
            present = set(part["true_label"])
            if present != set(range(N_CLASSES)):
                raise ValueError(f"fold {fold} tidak memuat semua kelas: {sorted(present)}")
        report.update(
            macro_f1=float(f1_score(grouped["true_label"], grouped["pred"], labels=range(N_CLASSES), average="macro", zero_division=0)),
            weighted_f1=float(f1_score(grouped["true_label"], grouped["pred"], labels=range(N_CLASSES), average="weighted", zero_division=0)),
            accuracy=float(accuracy_score(grouped["true_label"], grouped["pred"])),
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="CSV OOF, satu per seed atau satu agregat")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modality", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--expected-clips", type=int, default=4412)
    parser.add_argument("--expect-macro-f1", type=float, default=None, help="opsional; gagal jika beda > 0.005")
    args = parser.parse_args(argv)

    grouped = unify_frames(read_oof(args.inputs), args.seeds)
    report = check(grouped, expected_clips=args.expected_clips)
    report["modality"] = args.modality
    report["seed_basis"] = str(grouped["seed_basis"].iloc[0])
    if args.expect_macro_f1 is not None and "macro_f1" in report:
        delta = abs(float(report["macro_f1"]) - args.expect_macro_f1)
        if delta > 0.005:
            raise SystemExit(
                f"GAGAL: macro-F1 {report['macro_f1']:.4f} beda {delta:.4f} dari acuan "
                f"{args.expect_macro_f1:.4f}. Jangan kirim; laporkan ke pemilik modalitas."
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(args.output, index=False)
    (args.output.parent / "oof_unify_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"tulis: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
