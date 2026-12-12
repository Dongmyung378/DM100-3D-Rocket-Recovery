"""Milestone v8.0 Verification Suite (Batch 8.0-A Web 3D, 8.0-B Cloud Sim, 8.0-C UE5 Audio/4K60)."""

from __future__ import annotations

import importlib.util
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_mod(rel_path: str, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_batch_80a_web_3d_hud_and_zero_middle_dots() -> None:
    html = (REPO_ROOT / "docs" / "web" / "index.html").read_text(encoding="utf-8")
    css = (REPO_ROOT / "docs" / "web" / "styles.css").read_text(encoding="utf-8")
    js = (REPO_ROOT / "docs" / "web" / "app.js").read_text(encoding="utf-8")

    # v8.0 UI controls & Batch 8.0-A/B features present
    for token in (
        "v8.1.0",
        'data-tab="custom"',
        'id="btnPipToggle"',
        'id="btnMpcToggle"',
        'id="marginDrawer"',
        'id="btnRunCustomSim"',
    ):
        assert token in html, f"Missing {token!r} in docs/web/index.html"

    for token in (
        "slerpQuat",
        "hermiteP",
        "expandSoAFrames",
        "plotly_click",
        "srpBowShockMesh",
        "nozzlePivots",
        "mpcRibbonLine",
        "initCustomLab",
        "SRGBColorSpace",
    ):
        assert token in js, f"Missing {token!r} in docs/web/app.js"

    assert ".pip-frame" in css and ".margin-drawer" in css and ".custom-lab-body" in css

    # Workspace visual rule: zero middle dots
    for bad in ("·", "ㆍ", "・", "•"):
        assert bad not in html
        assert bad not in css
        assert bad not in js


def test_batch_80b_cloud_sim_dockerfile_and_request_validation() -> None:
    assert (REPO_ROOT / "cloud_sim" / "Dockerfile").is_file()
    assert (REPO_ROOT / "cloud_sim" / "README.md").is_file()
    dockerfile = (REPO_ROOT / "cloud_sim" / "Dockerfile").read_text(encoding="utf-8")
    assert "7860" in dockerfile and "cloud_sim.app:app" in dockerfile

    pytest.importorskip("fastapi")
    cloud_app = _load_mod("cloud_sim/app.py", "_dm100_cloud_app")
    h = cloud_app.health()
    assert h["status"] == "ok" and h["version"] in ("8.0.0", "8.1.0")

    pr = cloud_app.presets()
    assert "rtls_nominal" in pr["presets"] and "asds_ss4" in pr["presets"]

    # Bounds enforcement rejects unsafe wind / sea state inputs
    with pytest.raises(ValueError):
        cloud_app.CustomSimRequest(wind_ground_m_s=99.0)
    with pytest.raises(ValueError):
        cloud_app.CustomSimRequest(sea_state=9)


def test_batch_80c_ue5_niagara_4k60_manifest_and_stereo_audio(tmp_path: Path) -> None:
    pipe = _load_mod("ue5/scripts/v80_cinematics_pipeline.py", "_dm100_ue5_v80")
    manifest = pipe.build_v80_cinematics_manifest(hs_m=2.5, tp_s=10.0)
    assert len(manifest["niagara_systems"]) == 5
    assert manifest["rtx3060_4k60_mrq"]["resolution"] == [3840, 2160]
    assert manifest["rtx3060_4k60_mrq"]["fps"] == 60
    assert manifest["rtx3060_4k60_mrq"]["high_res_tile_count"] == 2
    assert "Cam_ASDS_Deck" in manifest["cameras"]
    assert "Cam_Onboard_Interstage" in manifest["cameras"]

    # Verify physics-driven stereo 48 kHz WAV audio synthesizer (L19.4)
    audio_mod = _load_mod("ue5/scripts/synthesize_flight_audio.py", "_dm100_audio_v80")
    synth_frames = [
        {"t": 0.0, "p": [0, 0, 120], "thr": 0.85, "eng": 7, "m": 0.9, "qd": 18.0, "ph": "ascent"},
        {"t": 0.5, "p": [0, 0, 220], "thr": 0.90, "eng": 7, "m": 1.15, "qd": 24.0, "ph": "ascent"},
        {
            "t": 1.0,
            "p": [0, 0, 10],
            "thr": 0.14,
            "eng": 1,
            "m": 0.1,
            "qd": 1.2,
            "ph": "landing_burn",
        },
        {
            "t": 1.5,
            "p": [0, 0, 0],
            "thr": 0.0,
            "eng": 0,
            "m": 0.0,
            "qd": 0.0,
            "ph": "touchdown_settle",
        },
    ]
    out_wav = tmp_path / "dm100_test.wav"
    audio_mod.synthesize_flight_wav(synth_frames, out_wav, sample_rate=48_000, asds_ocean=True)
    assert out_wav.is_file() and out_wav.stat().st_size > 100_000
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 48_000
        assert wf.getnframes() >= 60_000
