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
            frames = s["clip"]["frames"]
            assert len(frames) == 16
            assert s["clip"]["frame_count"] == 16
            assert (tmp_path / media_id / mp4_name).stat().st_size > 1000
            assert (tmp_path / media_id / wav_name).stat().st_size > 1000
            for f_url in frames:
                fpath = tmp_path / f_url.removeprefix("/sessions/")
                assert fpath.is_file() and fpath.stat().st_size > 200


def test_transcribe_upload_autoclip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(server, "SESSION_ROOT", tmp_path)
    src_mp4 = tmp_path / "dialog.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=24:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src_mp4),
        ],
        check=True,
    )
    monkeypatch.setattr(
        server,
        "_transcribe_with_cpu_fallback",
        lambda *_a, **_k: [{"start": 0.3, "end": 2.4, "text": "Happy New Year!", "avg_prob": 0.96}],
    )
    with TestClient(server.app) as client:
        with src_mp4.open("rb") as f:
            res = client.post(
                "/api/transcribe",
                files={"media": ("dialog.mp4", f, "video/mp4")},
                data={"language": "en", "model": "tiny.en", "autoclip": "1"},
            )
        assert res.status_code == 200
        body = res.json()
        assert len(body["committed_segments"]) == 1
        seg = body["committed_segments"][0]
        assert seg["clipped"] is True
        assert seg["clip"]["frame_count"] == 16
        assert len(seg["clip"]["frames"]) == 16


def test_transcribe_audio_only_autoclip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(server, "SESSION_ROOT", tmp_path)
    src_wav = tmp_path / "voice.wav"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
            "-c:a", "pcm_s16le", str(src_wav),
        ],
        check=True,
    )
    monkeypatch.setattr(
        server,
        "_transcribe_with_cpu_fallback",
        lambda *_a, **_k: [{"start": 0.2, "end": 1.6, "text": "Audio only check.", "avg_prob": 0.91}],
    )
    with TestClient(server.app) as client:
        with src_wav.open("rb") as f:
            res = client.post(
                "/api/transcribe",
                files={"media": ("voice.wav", f, "audio/wav")},
                data={"language": "en", "model": "tiny.en", "autoclip": "1"},
            )
        assert res.status_code == 200
        seg = res.json()["committed_segments"][0]
        assert seg["clipped"] is True
        assert seg["clip"]["video_url"] is None
        assert seg["clip"]["frames"] == []
        assert seg["clip"]["frame_count"] == 0
        wav_path = tmp_path / seg["clip"]["audio_url"].removeprefix("/sessions/")
        assert wav_path.is_file() and wav_path.stat().st_size > 1000


def test_clip_and_predict_missing_source_and_precut(tmp_path: Path, monkeypatch) -> None:
    import predictor

    monkeypatch.setattr(server, "SESSION_ROOT", tmp_path)
    sess_dir = tmp_path / "empty123"
    sess_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(
        predictor,
        "checkpoint_status",
        lambda: {"ready": True, "reason": "", "checkpoint": "dummy.pt", "count": 1},
    )
    monkeypatch.setattr(
        server._predictor,
        "predict",
        lambda **_k: {"status": "ok", "prediction": "netral", "confidence": 0.9, "probs": [0, 0, 0, 0, 1, 0]},
    )

    with TestClient(server.app) as client:
        r_clip = client.post("/api/clip", json={"media_id": "empty123", "start": 0.0, "end": 1.0})
        assert r_clip.status_code == 404

        r_pred_missing = client.post(
            "/api/predict",
            json={"media_id": "empty123", "start": 0.0, "end": 1.0, "text": "halo"},
        )
        assert r_pred_missing.status_code == 404

        precut_wav = sess_dir / "clip_s0.wav"
        precut_wav.write_bytes(b"RIFF0000WAVE")
        frame_dir = sess_dir / "clip_s0_frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        precut_jpg = frame_dir / "f_0001.jpg"
        precut_jpg.write_bytes(b"\xff\xd8\xff\xd9")

        r_pred_precut = client.post(
            "/api/predict",
            json={
                "media_id": "empty123",
                "text": "halo",
                "audio_url": "/sessions/empty123/clip_s0.wav",
                "frames": ["/sessions/empty123/clip_s0_frames/f_0001.jpg"],
            },
        )
        assert r_pred_precut.status_code == 200
        assert r_pred_precut.json()["status"] == "ok"


def test_session_persistence_list_get_delete_and_preds(tmp_path: Path, monkeypatch) -> None:
    import predictor

    monkeypatch.setattr(server, "SESSION_ROOT", tmp_path)
    src_wav = tmp_path / "clip.wav"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
            "-c:a", "pcm_s16le", str(src_wav),
        ],
        check=True,
    )
    monkeypatch.setattr(
        server,
        "_transcribe_with_cpu_fallback",
        lambda *_a, **_k: [{"start": 0.2, "end": 1.6, "text": "Saved clip.", "avg_prob": 0.94}],
    )
    monkeypatch.setattr(
        predictor,
        "checkpoint_status",
        lambda: {"ready": True, "reason": "", "checkpoint": "dummy.pt", "count": 1},
    )
    monkeypatch.setattr(
        server._predictor,
        "predict",
        lambda **_k: {"status": "ok", "prediction": "senang", "confidence": 0.88, "probs": [0.88, 0.02, 0.02, 0.02, 0.03, 0.03]},
    )

    with TestClient(server.app) as client:
        with src_wav.open("rb") as f:
            r1 = client.post("/api/transcribe", files={"media": ("vid1.wav", f, "audio/wav")}, data={"autoclip": "1"})
        with src_wav.open("rb") as f:
            r2 = client.post("/api/transcribe", files={"media": ("vid2.wav", f, "audio/wav")}, data={"autoclip": "1"})
        assert r1.status_code == 200 and r2.status_code == 200
        id1, id2 = r1.json()["media_id"], r2.json()["media_id"]
        seg1 = r1.json()["committed_segments"][0]

        rp = client.post(
            "/api/predict",
            json={
                "media_id": id1,
                "seg_id": seg1["id"],
                "start": seg1["start"],
                "end": seg1["end"],
                "text": seg1["text"],
                "audio_url": seg1["clip"]["audio_url"],
                "frames": [],
                "enabled": {"text": True, "audio": True, "visual": False},
            },
        )
        assert rp.status_code == 200 and rp.json()["status"] == "ok"

        ls = client.get("/api/sessions")
        assert ls.status_code == 200
        sessions = ls.json()["sessions"]
        assert [s["media_id"] for s in sessions] == [id2, id1]
        assert sessions[1]["title"] == "vid1.wav"
        assert sessions[1]["pred_count"] == 1

        detail = client.get(f"/api/sessions/{id1}")
        assert detail.status_code == 200
        assert detail.json()["preds"]["s0"]["prediction"] == "senang"

        bad = client.get("/api/sessions/nonexistent_id")
        assert bad.status_code == 404

        dl = client.delete(f"/api/sessions/{id1}")
        assert dl.status_code == 200
        assert not (tmp_path / id1).exists()
        assert [s["media_id"] for s in client.get("/api/sessions").json()["sessions"]] == [id2]
