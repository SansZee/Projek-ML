"""Training input prep for the local multimodal ``dataset-final`` dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PRIMARY_CLASSES = ("senang", "sedih", "marah", "takut", "netral", "terkejut")
ALL_CLASSES = (*PRIMARY_CLASSES, "jijik")
SAMPLE_RATE = 16_000
FACE_SIZE = 224
N_FACE_FRAMES = 16
TEXT_MAX_LENGTH = 128
METADATA_COLUMNS = {
    "clip_id", "utterance_id", "film_id", "label", "duration_s", "text",
    "video_path", "audio_path", "text_path",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_path(root: Path, relative: object, clip_id: str) -> Path:
    path = (root / str(relative)).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{clip_id}: path keluar dari dataset-final: {relative}") from error
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"{clip_id}: media hilang/kosong: {relative}")
    return path


def build_manifest(
    dataset_dir: Path,
    *,
    selected_path: Path | None = None,
    labels_path: Path | None = None,
) -> pd.DataFrame:
    """Validate media pairs and return one training row per clip."""
    dataset_dir = Path(dataset_dir).resolve()
    metadata_path = dataset_dir / "metadata" / "metadata.csv"
    frame = pd.read_csv(metadata_path, keep_default_na=False)
    missing_columns = METADATA_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(f"metadata.csv kehilangan kolom: {sorted(missing_columns)}")
    if frame["clip_id"].astype(str).duplicated().any():
        raise ValueError("metadata.csv memiliki clip_id duplikat")
    if frame["utterance_id"].astype(str).duplicated().any():
        raise ValueError("metadata.csv memiliki utterance_id duplikat")

    frame["clip_id"] = frame["clip_id"].astype(str)
    frame["utterance_id"] = frame["utterance_id"].astype(str)
    frame["film_id"] = frame["film_id"].astype(str)
    frame["label"] = frame["label"].astype(str)
    frame = frame.drop(columns=["split_A", "split_B", "split_C"], errors="ignore")
    frame["face_path"] = "faces/" + frame["clip_id"] + ".mp4"
    if "status" in frame:
        frame = frame.rename(columns={"status": "clip_status"})

    if selected_path and Path(selected_path).is_file():
        selected = pd.read_csv(selected_path, keep_default_na=False)
        columns = [
            column for column in
            ("clip_id", "owner", "scene_id", "start_s", "end_s", "actor_key", "emb_frames")
            if column in selected.columns
        ]
        if "clip_id" not in columns or selected["clip_id"].astype(str).duplicated().any():
            raise ValueError("selected.csv harus punya clip_id unik")
        selected = selected[columns].copy()
        selected["clip_id"] = selected["clip_id"].astype(str)
        frame = frame.merge(selected, on="clip_id", how="left", validate="one_to_one")

    if labels_path and Path(labels_path).is_file():
        labels = pd.read_csv(labels_path, keep_default_na=False)
        if labels["utterance_id"].astype(str).duplicated().any():
            raise ValueError("labels_final.csv memiliki utterance_id duplikat")
        columns = [c for c in ("utterance_id", "n_raters", "agreement", "status") if c in labels]
        labels = labels[columns].copy()
        labels["utterance_id"] = labels["utterance_id"].astype(str)
        labels = labels.rename(columns={"status": "annotation_status"})
        frame = frame.merge(labels, on="utterance_id", how="left", validate="one_to_one")

    actors_path = dataset_dir / "metadata" / "actors.csv"
    if "actor_key" in frame and actors_path.is_file():
        actors = pd.read_csv(actors_path, keep_default_na=False)
        if {"actor_key", "actor_label"} <= set(actors.columns):
            actor_labels = actors[["actor_key", "actor_label"]].drop_duplicates("actor_key")
            frame = frame.merge(actor_labels, on="actor_key", how="left", validate="many_to_one")

    for row in frame.itertuples(index=False):
        clip_id = str(row.clip_id)
        for column in ("video_path", "audio_path", "text_path", "face_path"):
            _check_path(dataset_dir, getattr(row, column), clip_id)
        text_path = dataset_dir / str(row.text_path)
        text_file = text_path.read_text(encoding="utf-8")
        if not text_file.strip():
            raise ValueError(f"{clip_id}: subtitle kosong")
        if text_file.strip() != str(row.text).strip():
            raise ValueError(f"{clip_id}: teks metadata dan file .txt berbeda")

    unknown = sorted(set(frame["label"]) - set(ALL_CLASSES))
    if unknown:
        raise ValueError(f"label di luar kelas yang dikenal: {unknown}")
    frame["include_primary"] = frame["label"].isin(PRIMARY_CLASSES)
    frame["label_idx_6"] = frame["label"].map(
        {label: index for index, label in enumerate(PRIMARY_CLASSES)}
    ).fillna(-1).astype("int64")
    frame["label_idx_7"] = frame["label"].map(
        {label: index for index, label in enumerate(ALL_CLASSES)}
    ).astype("int64")
    frame["text"] = frame["text"].astype(str)
    frame["n_words"] = frame["text"].str.split().str.len()
    return frame.sort_values("clip_id", kind="stable").reset_index(drop=True)


def build_fold_assignments(
    manifest: pd.DataFrame,
    *,
    n_splits: int = 5,
    split_seed: int = 42,
) -> pd.DataFrame:
    """Create one fixed outer group-CV assignment plus fixed inner validation groups."""
    primary = manifest.loc[manifest["include_primary"]].reset_index(drop=True)
    if primary["film_id"].nunique() < n_splits:
        raise ValueError("jumlah film lebih sedikit daripada jumlah outer fold")

    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    film_to_test_fold: dict[str, int] = {}
    for fold, (train_idx, test_idx) in enumerate(
        outer.split(primary, primary["label"], groups=primary["film_id"])
    ):
        train_films = set(primary.iloc[train_idx]["film_id"])
        test_films = set(primary.iloc[test_idx]["film_id"])
        if train_films & test_films:
            raise AssertionError(f"kebocoran film pada outer fold {fold}")
        for film_id in test_films:
            if film_id in film_to_test_fold:
                raise AssertionError(f"film {film_id} masuk lebih dari satu outer test fold")
            film_to_test_fold[film_id] = fold

    if set(film_to_test_fold) != set(manifest["film_id"]):
        raise ValueError("tidak semua film terwakili oleh outer fold")

    rows: list[dict[str, object]] = []
    for fold in range(n_splits):
        test_films = {film for film, test_fold in film_to_test_fold.items() if test_fold == fold}
        outer_train = primary.loc[~primary["film_id"].isin(test_films)].reset_index(drop=True)
        inner = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=split_seed + 1000 + fold
        )
        inner_train_idx, val_idx = next(
            inner.split(outer_train, outer_train["label"], groups=outer_train["film_id"])
        )
        inner_train_films = set(outer_train.iloc[inner_train_idx]["film_id"])
        val_films = set(outer_train.iloc[val_idx]["film_id"])
        if inner_train_films & val_films or val_films & test_films:
            raise AssertionError(f"kebocoran film pada inner split fold {fold}")

        role_by_film = {
            **{film: "test" for film in test_films},
            **{film: "validation" for film in val_films},
            **{film: "train" for film in inner_train_films},
        }
        if set(role_by_film) != set(manifest["film_id"]):
            raise AssertionError(f"assignment film tidak lengkap pada fold {fold}")
        role_labels = primary[["film_id", "label"]].copy()
        role_labels["role"] = role_labels["film_id"].map(role_by_film)
        for role in ("train", "validation", "test"):
            if set(role_labels.loc[role_labels["role"] == role, "label"]) != set(PRIMARY_CLASSES):
                raise ValueError(f"fold {fold} {role} tidak punya semua enam kelas")
        for row in manifest.itertuples(index=False):
            rows.append(
                {
                    "clip_id": str(row.clip_id),
                    "film_id": str(row.film_id),
                    "outer_fold": fold,
                    "role": role_by_film[str(row.film_id)],
                }
            )

    assignments = pd.DataFrame(rows)
    if assignments.duplicated(["clip_id", "outer_fold"]).any():
        raise AssertionError("clip mendapat lebih dari satu role dalam outer fold")
    return assignments


def read_audio(path: Path) -> np.ndarray:
    """Read the dataset's validated PCM16 mono WAV without truncation or padding."""
    with wave.open(str(path), "rb") as wav:
        if wav.getcomptype() != "NONE" or wav.getsampwidth() != 2:
            raise ValueError(f"format WAV harus PCM16: {path}")
        if wav.getnchannels() != 1 or wav.getframerate() != SAMPLE_RATE:
            raise ValueError(f"audio harus mono 16 kHz: {path}")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return samples.astype(np.float32) / 32768.0


def read_face_frames(path: Path, *, max_frames: int = N_FACE_FRAMES) -> np.ndarray:
    """Sample up to 16 evenly spaced RGB frames from the existing face-crop video."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"tidak bisa membuka video wajah: {path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[:2] != (FACE_SIZE, FACE_SIZE):
                rgb = cv2.resize(rgb, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
            frames.append(rgb)
    finally:
        capture.release()
    if not frames:
        raise OSError(f"video wajah tidak memiliki frame: {path}")
    indices = np.linspace(0, len(frames) - 1, num=min(max_frames, len(frames)), dtype=int)
    return np.stack([frames[index].transpose(2, 0, 1) for index in indices]).astype(np.uint8)


class RawMultimodalDataset:
    """Framework-neutral dataset; a PyTorch Dataset can wrap this interface directly."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        dataset_dir: Path,
        *,
        class_protocol: str,
    ) -> None:
        if class_protocol not in ("primary_6", "all_7"):
            raise ValueError("class_protocol harus 'primary_6' atau 'all_7'")
        self.class_protocol = class_protocol
        if class_protocol == "primary_6":
            manifest = manifest.loc[manifest["include_primary"]]
            self.label_column = "label_idx_6"
        else:
            self.label_column = "label_idx_7"
        self.manifest = manifest.reset_index(drop=True)
        self.dataset_dir = Path(dataset_dir).resolve()

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.manifest.iloc[index]
        root = self.dataset_dir
        return {
            "clip_id": str(row["clip_id"]),
            "film_id": str(row["film_id"]),
            "text": str(row["text"]),
            "audio": read_audio(root / str(row["audio_path"])),
            "faces": read_face_frames(root / str(row["face_path"])),
            "label": int(row[self.label_column]),
        }


def collate_multimodal(samples: list[dict[str, object]]) -> dict[str, object]:
    """Dynamic-pad audio and face sequences; keep text ready for a chosen tokenizer."""
    if not samples:
        raise ValueError("batch kosong")
    audio = [np.asarray(sample["audio"], dtype=np.float32) for sample in samples]
    max_audio = max(len(item) for item in audio)
    audio_batch = np.zeros((len(samples), max_audio), dtype=np.float32)
    audio_mask = np.zeros((len(samples), max_audio), dtype=np.bool_)
    for index, item in enumerate(audio):
        audio_batch[index, :len(item)] = item
        audio_mask[index, :len(item)] = True

    faces = [np.asarray(sample["faces"], dtype=np.uint8) for sample in samples]
    max_frames = max(item.shape[0] for item in faces)
    face_batch = np.zeros((len(samples), max_frames, 3, FACE_SIZE, FACE_SIZE), dtype=np.uint8)
    face_mask = np.zeros((len(samples), max_frames), dtype=np.bool_)
    for index, item in enumerate(faces):
        face_batch[index, :item.shape[0]] = item
        face_mask[index, :item.shape[0]] = True

    return {
        "clip_id": [str(sample["clip_id"]) for sample in samples],
        "film_id": [str(sample["film_id"]) for sample in samples],
        "text": [str(sample["text"]) for sample in samples],
        "audio": audio_batch,
        "audio_attention_mask": audio_mask,
        "faces": face_batch,
        "face_attention_mask": face_mask,
        "label": np.asarray([sample["label"] for sample in samples], dtype=np.int64),
    }


def tokenize_text_batch(texts: list[str], tokenizer, *, max_length: int = TEXT_MAX_LENGTH):
    """Tokenize texts with a selected Hugging Face tokenizer at batch time."""
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="np",
    )


def _fold_report(manifest: pd.DataFrame, assignments: pd.DataFrame) -> str:
    merged = manifest[["clip_id", "label", "include_primary"]].merge(
        assignments, on="clip_id", validate="one_to_many"
    )
    lines = ["# Training fold report", "", "5 outer folds by film; one fixed assignment.", ""]
    for fold in sorted(assignments["outer_fold"].unique()):
        subset = merged.loc[merged["outer_fold"] == fold]
        lines += [
            f"## Outer fold {fold}",
            "",
            "| Role | Films | Clips |",
            "|---|---:|---:|",
        ]
        for role in ("train", "validation", "test"):
            part = subset.loc[subset["role"] == role]
            lines.append(f"| {role} | {part['film_id'].nunique()} | {len(part)} |")
        counts = pd.crosstab(subset["label"], subset["role"])
        lines += ["", "| Kelas | Train | Validation | Test |", "|---|---:|---:|---:|"]
        for label in ALL_CLASSES:
            role_counts = [
                int(counts.loc[label, role])
                if label in counts.index and role in counts.columns
                else 0
                for role in ("train", "validation", "test")
            ]
            lines.append(f"| {label} | {role_counts[0]} | {role_counts[1]} | {role_counts[2]} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def prepare(
    dataset_dir: Path,
    output_dir: Path,
    *,
    selected_path: Path | None = None,
    labels_path: Path | None = None,
    n_splits: int = 5,
    split_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = build_manifest(
        dataset_dir, selected_path=selected_path, labels_path=labels_path
    )
    assignments = build_fold_assignments(
        manifest, n_splits=n_splits, split_seed=split_seed
    )
    smoke_test(manifest, dataset_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_dir / "manifest.csv", index=False)
    assignments.to_csv(output_dir / "folds.csv", index=False)
    (output_dir / "fold_report.md").write_text(
        _fold_report(manifest, assignments), encoding="utf-8"
    )
    (output_dir / "label_map.json").write_text(
        json.dumps(
            {"primary_6": PRIMARY_CLASSES, "secondary_7": ALL_CLASSES},
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    selected_sha = (
        _sha256(selected_path)
        if selected_path and Path(selected_path).is_file()
        else None
    )
    labels_sha = (
        _sha256(labels_path)
        if labels_path and Path(labels_path).is_file()
        else None
    )
    meta = {
        "dataset_metadata_sha256": _sha256(Path(dataset_dir) / "metadata" / "metadata.csv"),
        "selected_sha256": selected_sha,
        "labels_sha256": labels_sha,
        "manifest_sha256": _sha256(output_dir / "manifest.csv"),
        "folds_sha256": _sha256(output_dir / "folds.csv"),
        "n_clips": len(manifest),
        "n_primary_6": int(manifest["include_primary"].sum()),
        "n_films": int(manifest["film_id"].nunique()),
        "outer_folds": n_splits,
        "split_seed": split_seed,
        "inner_split_seeds": [split_seed + 1000 + fold for fold in range(n_splits)],
        "model_seeds": [42, 123, 2026],
        "text_max_length": TEXT_MAX_LENGTH,
        "audio_padding": "dynamic per batch; no truncation",
        "face_frames": N_FACE_FRAMES,
    }
    (output_dir / "prepare_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest, assignments


def smoke_test(manifest: pd.DataFrame, dataset_dir: Path) -> dict[str, object]:
    """Decode one sample per class through text, waveform, and face-frame paths."""
    first_per_class = manifest.groupby("label", sort=True).head(1)
    dataset = RawMultimodalDataset(first_per_class, dataset_dir, class_protocol="all_7")
    batch = collate_multimodal([dataset[index] for index in range(len(dataset))])
    if not batch["text"] or not all(text.strip() for text in batch["text"]):
        raise ValueError("smoke test menemukan teks kosong")
    if not batch["audio"].size or not np.isfinite(batch["audio"]).all():
        raise ValueError("smoke test audio gagal")
    if not batch["faces"].size or not batch["face_attention_mask"].all(axis=1).any():
        raise ValueError("smoke test video wajah gagal")
    return batch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[1]
    maker = repo / "dataset-maker"
    parser.add_argument("--dataset-dir", type=Path, default=maker / "dataset-final")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "prepared")
    parser.add_argument("--selected", type=Path, default=maker / "data" / "selected.csv")
    parser.add_argument("--labels", type=Path, default=maker / "data" / "labels_final.csv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args(argv)

    manifest, assignments = prepare(
        args.dataset_dir,
        args.output_dir,
        selected_path=args.selected,
        labels_path=args.labels,
        n_splits=args.folds,
        split_seed=args.split_seed,
    )
    print(
        f"siap: {len(manifest)} klip, {int(manifest['include_primary'].sum())} kelas-6, "
        f"{manifest['film_id'].nunique()} film, {assignments['outer_fold'].nunique()} outer folds"
    )
    print(f"smoke test → semua modalitas lolos ({manifest['label'].nunique()} kelas diuji)")
    print(f"manifest → {args.output_dir / 'manifest.csv'}")
    print(f"folds    → {args.output_dir / 'folds.csv'}")
    print(f"laporan  → {args.output_dir / 'fold_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
