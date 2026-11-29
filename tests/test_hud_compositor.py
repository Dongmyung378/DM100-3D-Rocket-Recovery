"""Unit tests for the DM100 3D v2 SpaceX-style HUD video compositor (CDR §5.3)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
HUD_SCRIPT = REPO_ROOT / "scripts" / "compose_hud_video.py"


def _load_hud():
    spec = importlib.util.spec_from_file_location("compose_hud_video", HUD_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hud_frame_parsing_interpolation_and_cfr_ffmpeg_cmd(tmp_path: Path) -> None:
    mod = _load_hud()

    # Frame parsing & monotonic ordering across cut prefixes
    assert mod.parse_frame_number(Path("01_liftoff_000180.png")) == 180
    assert mod.parse_frame_number(Path("07_touchdown_settle_016890.png")) == 16890

    frames = [
        {
            "time_s": 0.0,
            "phase": "ascent",
            "pos_enu_m": [0.0, 0.0, 100.0],
            "vel_enu_m_s": [0.0, 0.0, 50.0],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "omega_body_rad_s": [0.0, 0.0, 0.0],
            "throttle": 0.80,
            "active_engines": 7,
            "gimbal_rad": [0.0, 0.0],
            "rcs_torque_nm": [0.0, 0.0, 0.0],
            "fin_extension": 0.0,
            "fin_deflection_rad": [0.0, 0.0, 0.0, 0.0],
            "gear_extension": 0.0,
            "leg_stroke_m": [0.0, 0.0, 0.0, 0.0],
            "dynamic_pressure_pa": 10_000.0,
            "mach": 0.50,
            "alpha_deg": 0.5,
            "main_propellant_kg": 60_000.0,
            "rcs_propellant_kg": 300.0,
            "upper_attached": True,
            "base_pos_enu_m": [0.0, 0.0, 86.0],
            "engine_throttles_7": [0.8, 0.8, 0.0, 0.8, 0.8, 0.8, 0.8],
            "flex_tip_deflection_m": [0.02, 0.0],
            "gps_blackout": False,
            "fdir_state": "ENGINE_OUT_RECONFIG",
            "mpc_solve_ms": 0.0,
            "ground_effect_force_n": 0.0,
        },
        {
            "time_s": 1.0,
            "phase": "landing_burn",
            "pos_enu_m": [2.0, -2.0, 200.0],
            "vel_enu_m_s": [0.0, 0.0, 70.0],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "omega_body_rad_s": [0.0, 0.0, 0.0],
            "throttle": 0.20,
            "active_engines": 1,
            "gimbal_rad": [0.0, 0.0],
            "rcs_torque_nm": [0.0, 0.0, 0.0],
            "fin_extension": 1.0,
            "fin_deflection_rad": [-0.14, 0.05, 0.05, -0.05],
            "gear_extension": 1.0,
            "leg_stroke_m": [0.2, 0.2, 0.2, 0.2],
            "dynamic_pressure_pa": 2_000.0,
            "mach": 0.10,
            "alpha_deg": 1.0,
            "main_propellant_kg": 1_000.0,
            "rcs_propellant_kg": 150.0,
            "upper_attached": False,
            "base_pos_enu_m": [2.0, -2.0, 190.0],
            "engine_throttles_7": [0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "flex_tip_deflection_m": [0.06, 0.04],
            "gps_blackout": True,
            "fdir_state": "FIN_JAM_CORRIDOR",
            "mpc_solve_ms": 4.2,
            "ground_effect_force_n": 6_000.0,
        },
    ]
    mid = mod.interpolate_frame_at_time(frames, [0.0, 1.0], 0.5)
    assert mid["pos_enu_m"][2] == pytest.approx(150.0)
    assert mid["throttle"] == pytest.approx(0.50)
    assert mid["flex_tip_deflection_m"][0] == pytest.approx(0.04)

    # Render single 1080p frame with blackout, EO, fin-jam, MPC, slope & flex active
    blank = Image.new("RGB", (1920, 1080), (14, 24, 42))
    meta = {
        "pad_slope_deg": 2.5,
        "fdir_metrics": {
            "engine_out_detected_time_s": 0.1,
            "engine_failed_7": [False, False, True, False, False, False, False],
            "fin_jam_detected_time_s": 0.1,
            "fin_jammed_4": [True, False, False, False],
        },
    }
    rendered = mod.render_hud_overlay(blank, frames[1], metadata=meta)
    assert rendered.size == (1920, 1080)
    assert rendered.mode == "RGB"
    # Verify non-trivial HUD pixels were drawn over the solid background
    arr = np.asarray(rendered)
    assert np.mean(np.abs(arr.astype(np.float32) - np.array([14, 24, 42]))) > 3.0

    # Verify exact 30 fps CFR ffmpeg pipe flags
    cmd = mod.build_ffmpeg_pipe_cmd(
        "ffmpeg", width=1920, height=1080, fps=30, output_mp4=tmp_path / "out.mp4"
    )
    assert "-fps_mode" in cmd and "cfr" in cmd
    assert "-r" in cmd and "30" in cmd
    assert "yuv420p" in cmd
