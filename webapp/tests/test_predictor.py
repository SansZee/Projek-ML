"""Tes pemilihan checkpoint fusi dan inferensi end-to-end FUS_F5_gated."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

APP_DIR = Path(__file__).resolve().parent.parent  # webapp/
sys.path.insert(0, str(APP_DIR))

import predictor  # noqa: E402
import server  # noqa: E402

SAMPLE_VIDEO = APP_DIR.parent / "dataset-maker" / "dataset-final" / "video" / "ABT13-U00026.mp4"
REAL_CKPT = predictor.CHECKPOINT_DIR / "FUS_F5_gated.pt"


def test_resolve_checkpoint_prefers_best_json_and_env(tmp_path: Path, monkeypatch) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    f1 = ckpt_dir / "FUS_F1_early.pt"
    f5 = ckpt_dir / "FUS_F5_gated.pt"
    f1.write_bytes(b"f1")
    f5.write_bytes(b"f5")
    (ckpt_dir / "BEST_FUSION.json").write_text(json.dumps({"file": "FUS_F1_early.pt"}), encoding="utf-8")

    monkeypatch.setattr(predictor, "CHECKPOINT_DIR", ckpt_dir)
    monkeypatch.delenv("FUSION_CHECKPOINT", raising=False)
    chosen, count = predictor._resolve_checkpoint_path()
    assert chosen == f1
    assert count == 2

    monkeypatch.setenv("FUSION_CHECKPOINT", str(f5))
    chosen_env, count_env = predictor._resolve_checkpoint_path()
    assert chosen_env == f5
    assert count_env == 1


@pytest.mark.skipif(not (REAL_CKPT.is_file() and SAMPLE_VIDEO.is_file()), reason="checkpoint FUS_F5_gated.pt atau media sampel tidak tersedia")
def test_predict_real_checkpoint_endpoint_and_ablation(tmp_path: Path, monkeypatch) -> None:
    status = predictor.checkpoint_status()
    assert status["ready"] is True
    assert status["checkpoint"] == "FUS_F5_gated.pt"

    monkeypatch.setattr(server, "SESSION_ROOT", tmp_path)
    monkeypatch.setattr(
        server,
        "_transcribe_with_cpu_fallback",
        lambda *_a, **_k: [{"start": 0.2, "end": 2.2, "text": "I am glad it finally works!", "avg_prob": 0.95}],
    )

    with TestClient(server.app) as client:
        health = client.get("/api/health").json()
        assert health["model"]["ready"] is True
        assert health["model"]["checkpoint"] == "FUS_F5_gated.pt"

        with SAMPLE_VIDEO.open("rb") as f:
            tr = client.post(
                "/api/transcribe",
                files={"media": ("sample.mp4", f, "video/mp4")},
                data={"language": "en", "model": "tiny.en", "autoclip": "1"},
            )
        assert tr.status_code == 200
        seg = tr.json()["committed_segments"][0]
        assert seg["clip"]["frame_count"] == 16

        pr_all = client.post(
            "/api/predict",
            json={
                "media_id": tr.json()["media_id"],
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
                "audio_url": seg["clip"]["audio_url"],
                "frames": seg["clip"]["frames"],
                "enabled": {"text": True, "audio": True, "visual": True},
            },
        )
        assert pr_all.status_code == 200
        body = pr_all.json()
        assert body["status"] == "ok"
        assert body["prediction"] in body["classes"]
        assert abs(sum(body["probs"]) - 1.0) < 1e-4
        assert body["modalities"] == ["audio", "text", "visual"]
        assert abs(sum(body["weights"].values()) - 1.0) < 1e-4
        assert set(body["per_modality_probs"].keys()) == {"audio", "text", "visual"}

        pr_no_txt = client.post(
            "/api/predict",
            json={
                "media_id": tr.json()["media_id"],
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
                "audio_url": seg["clip"]["audio_url"],
                "frames": seg["clip"]["frames"],
                "enabled": {"text": False, "audio": True, "visual": True},
            },
        )
        assert pr_no_txt.status_code == 200
        b2 = pr_no_txt.json()
        assert b2["status"] == "ok"
        assert b2["modalities"] == ["audio", "visual"]
        assert abs(sum(b2["weights"].values()) - 1.0) < 1e-4
