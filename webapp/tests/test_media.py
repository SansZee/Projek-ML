"""Cek potong audio & ekstraksi frame memakai media dataset yang ada.

Tidak memuat torch: hanya memastikan ffmpeg menghasilkan berkas yang dipakai
``predictor.predict``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parent.parent  # webapp/
sys.path.insert(0, str(APP_DIR))

from predictor import cut_audio, extract_frames  # noqa: E402

DATASET = APP_DIR.parent / "dataset-maker" / "dataset-final"
CLIP = "ABT13-U00026"


@pytest.mark.skipif(not (DATASET / "video" / f"{CLIP}.mp4").is_file(), reason="media dataset tidak tersedia")
def test_cut_audio_and_frames(tmp_path: Path) -> None:
    video = DATASET / "video" / f"{CLIP}.mp4"

    audio = cut_audio(video, tmp_path / "a.wav", 0.0, 2.0)
    assert audio.stat().st_size > 1000

    frames = extract_frames(video, tmp_path / "frames", 0.0, 2.0, max_frames=8)
    assert 1 <= len(frames) <= 8
    assert all(f.stat().st_size > 0 for f in frames)

    from PIL import Image

    with Image.open(frames[0]) as im:
        assert im.size == (224, 224)


def test_short_clip_yields_exact_max_frames(tmp_path: Path) -> None:
    import subprocess

    from PIL import Image

    short_mp4 = tmp_path / "short.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=0.4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(short_mp4),
        ],
        check=True,
    )

    frames = extract_frames(short_mp4, tmp_path / "short_frames", 0.0, 0.4, max_frames=16)
    assert len(frames) == 16
    assert all(f.is_file() and f.stat().st_size > 0 for f in frames)
    with Image.open(frames[0]) as im0, Image.open(frames[-1]) as im1:
        assert im0.size == (224, 224)
        assert im1.size == (224, 224)
