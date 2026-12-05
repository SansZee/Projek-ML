"""Tes unit dan integrasi untuk transkripsi realtime & auto-clipping while-recording."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from starlette.testclient import TestClient

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

import server  # noqa: E402


def _make_word(word: str, start: float, end: float, prob: float = 0.92):
    return SimpleNamespace(word=word, start=start, end=end, probability=prob)


def _make_seg(text: str, words: list, *, start: float | None = None, end: float | None = None, no_speech_prob: float = 0.05, avg_logprob: float = -0.2, compression_ratio: float = 1.2):
    s0 = start if start is not None else words[0].start
    s1 = end if end is not None else words[-1].end
    return SimpleNamespace(
        text=text,
        start=s0,
        end=s1,
        words=words,
        no_speech_prob=no_speech_prob,
        avg_logprob=avg_logprob,
        compression_ratio=compression_ratio,
    )


def test_split_utterances_pause_cap_and_hallucination_guard() -> None:
    sr = 16000
    samples = np.full(sr * 15, 0.05, dtype=np.float32)
    # Buat zona hening di detik 12..14 untuk menguji penyaringan halusinasi senyap.
    samples[sr * 12 : sr * 14] = 0.0002

    seg_valid = _make_seg(
        "Hello there. How are you doing today?",
        [
            _make_word(" Hello", 0.5, 0.9),
            _make_word(" there.", 0.92, 1.3),
            # Jeda >= 0.55s memisahkan ujaran baru
            _make_word(" How", 2.0, 2.25),
            _make_word(" are", 2.27, 2.45),
            _make_word(" you", 2.47, 2.7),
            _make_word(" doing", 2.72, 3.05),
            _make_word(" today?", 3.07, 3.5),
        ],
    )
    seg_silent_halluc = _make_seg(
        "Thank you for watching.",
        [_make_word(" Thank", 12.2, 12.5, 0.4), _make_word(" you.", 12.55, 13.0, 0.4)],
        no_speech_prob=0.55,
        avg_logprob=-0.6,
    )
    seg_bad_prob = _make_seg(
        "Garbled loop",
        [_make_word(" Garbled", 5.0, 5.4)],
        no_speech_prob=0.85,
        avg_logprob=-1.2,
    )

    utts = server.split_utterances_from_segments(
        [seg_valid, seg_silent_halluc, seg_bad_prob],
        samples,
        sr=sr,
        time_offset=0.0,
        committed_end=0.0,
    )
    assert len(utts) == 2
    assert utts[0]["text"] == "Hello there."
    assert utts[1]["text"] == "How are you doing today?"

    # Uji deduplikasi lintas window (committed_end=1.3 tidak mengulang "Hello there.")
    utts_after = server.split_utterances_from_segments(
        [seg_valid],
        samples,
        sr=sr,
        time_offset=0.0,
        committed_end=1.3,
    )
    assert len(utts_after) == 1
    assert utts_after[0]["text"] == "How are you doing today?"


def test_realtime_session_streaming_chunks_and_clipping(tmp_path: Path, monkeypatch) -> None:
    # Arahkan SESSION_ROOT ke tmp_path agar tes terisolasi.
    monkeypatch.setattr(server, "SESSION_ROOT", tmp_path)
    server._sessions.clear()

    # Buat stream WebM berdurasi 6 detik (2 suara terpisah: [0.5..2.0] dan [3.8..5.5]).
    src_webm = tmp_path / "stream.webm"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=24:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=6",
            "-c:v", "libvpx", "-c:a", "libopus", "-live", "1", str(src_webm),
        ],
        check=True,
    )
    raw_bytes = src_webm.read_bytes()
    split_idx = int(len(raw_bytes) * 0.55)

    # Simulasi transkrip deterministik (mengembalikan segmen sesuai posisi time_offset).
    def fake_transcribe(asr_wav, raw_samples, *, time_offset=0.0, committed_end=0.0, **_kwargs):
        all_utts = [
            {"start": 0.4, "end": 1.6, "text": "First spoken clip.", "avg_prob": 0.95},
            {"start": 3.5, "end": 5.4, "text": "Second final clip.", "avg_prob": 0.93},
        ]
        return [u for u in all_utts if u["end"] > committed_end + 0.05]

    monkeypatch.setattr(server, "_transcribe_with_cpu_fallback", fake_transcribe)

    with TestClient(server.app) as client:
        h = client.get("/api/health").json()
        assert "models" in h["asr"] and "languages" in h["asr"]

        start_res = client.post("/api/session/start", json={"language": "en", "model": "tiny.en"})
        assert start_res.status_code == 200
        media_id = start_res.json()["media_id"]

        # Kirim paruh pertama stream (~3.3s) lalu panggil /process saat masih "merekam".
        r_c1 = client.post(f"/api/session/{media_id}/chunk", files={"chunk": ("c1.webm", raw_bytes[:split_idx], "video/webm")})
        assert r_c1.status_code == 200

        # Klip pertama sudah harus terpotong secara realtime SEBELUM /finalize dipanggil!
        r_p1 = client.post(f"/api/session/{media_id}/process", json={"final": False})
        assert r_p1.status_code == 200
        d1 = r_p1.json()
        assert d1["duration"] > 2.4
        assert len(d1["newly_clipped"]) == 1
        assert d1["newly_clipped"][0]["text"] == "First spoken clip."
        first_mp4 = Path(d1["newly_clipped"][0]["clip"]["video_url"]).name
        assert (tmp_path / media_id / first_mp4).stat().st_size > 1000

        # Kirim sisa stream lalu panggil /finalize.
        r_c2 = client.post(f"/api/session/{media_id}/chunk", files={"chunk": ("c2.webm", raw_bytes[split_idx:], "video/webm")})
        assert r_c2.status_code == 200
        r_fin = client.post(f"/api/session/{media_id}/finalize", json={})
        assert r_fin.status_code == 200
        df = r_fin.json()
        assert df["finalized"] is True
        segs = df["committed_segments"]
        assert [s["text"] for s in segs] == ["First spoken clip.", "Second final clip."]
        for s in segs:
            assert s["clipped"] is True
            mp4_name = Path(s["clip"]["video_url"]).name
            wav_name = Path(s["clip"]["audio_url"]).name
            assert (tmp_path / media_id / mp4_name).stat().st_size > 1000
            assert (tmp_path / media_id / wav_name).stat().st_size > 1000
