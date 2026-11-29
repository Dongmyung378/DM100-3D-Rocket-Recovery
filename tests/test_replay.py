"""Unit tests for dm100_replay_3d_v1 export/load/validation and 2D golden replay ingestion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dm100_3d.coords import enu_pos_m_to_ue5_cm, enu_quat_wxyz_to_ue5_quat_xyzw
from dm100_3d.interfaces import ReplayFrame3D
from dm100_3d.replay import (
    REPLAY_SCHEMA_VERSION,
    REPLAY_SCHEMA_VERSION_V2,
    SUPPORTED_SCHEMA_VERSIONS,
    build_nozzle_layout_spec,
    export_replay_json,
    load_replay_json,
    resolve_frame_base_pos_enu,
    validate_replay_payload,
)

DM100_2D_REPLAY_DIR = Path(r"d:\Projects\DM100-2D-Rocket-Recovery\docs\results\replays")


def test_replay_roundtrip_with_native_3d_fields(tmp_path: Path) -> None:
    frame0 = ReplayFrame3D(
        time_s=0.0,
        phase="ascent",
        pos_enu_m=(0.0, 0.0, 13.4926),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        vel_enu_m_s=(0.0, 0.0, 0.0),
        omega_body_rad_s=(0.0, 0.0, 0.0),
        throttle=1.0,
        active_engines=7,
        gimbal_rad=(0.0, 0.0),
        rcs_torque_nm=(0.0, 0.0, 0.0),
        fin_extension=0.0,
        fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
        gear_extension=0.0,
        leg_stroke_m=(0.0, 0.0, 0.0, 0.0),
        dynamic_pressure_pa=0.0,
        mach=0.0,
        alpha_deg=0.0,
        main_propellant_kg=69_500.0,
        rcs_propellant_kg=300.0,
        upper_attached=True,
        base_pos_enu_m=(0.0, 0.0, 0.2),
        cg_station_m=13.2926,
        heat_flux_w_m2=0.0,
    )
    out = export_replay_json([frame0], tmp_path / "sample.json", metadata={"scenario": "unit"})
    meta, loaded = load_replay_json(out)
    assert meta["_schema_version"] == REPLAY_SCHEMA_VERSION
    assert meta["scenario"] == "unit"
    assert len(loaded) == 1
    assert loaded[0] == frame0
    assert np.allclose(resolve_frame_base_pos_enu(loaded[0]), [0.0, 0.0, 0.2], atol=1e-12)


@pytest.mark.parametrize(
    ("filename", "pad_base_tol_m"),
    [
        ("calm_replay_50hz.json", 5e-3),
        # Legacy 2D weather replay includes hidden initial_mass_scale perturbation (~1 cm CG shift)
        ("example_weather_replay_50hz.json", 0.02),
    ],
)
def test_load_dm100_2d_golden_replays_and_resolve_hull_base(
    filename: str, pad_base_tol_m: float
) -> None:
    replay_path = DM100_2D_REPLAY_DIR / filename
    if not replay_path.exists():
        pytest.skip(f"2D golden replay not found at {replay_path}")

    meta, frames = load_replay_json(replay_path)
    assert meta["_schema_version"] == REPLAY_SCHEMA_VERSION
    assert meta["requirements_passed"] is True
    assert len(frames) > 10_000

    # Frame 0 is on the launchpad: hull base sits at z = -nozzle_station_m = +0.2 m
    base0 = resolve_frame_base_pos_enu(frames[0])
    assert np.isclose(base0[2], 0.2, atol=pad_base_tol_m)

    # Final settled frame: 4-leg upright rest should put hull base ~0.6-0.8 m above ground
    base_end = resolve_frame_base_pos_enu(frames[-1])
    assert 0.4 < base_end[2] < 1.0

    # Verify UE5 transform runs cleanly on first and last frames
    p_ue5_end = enu_pos_m_to_ue5_cm(base_end)
    q_ue5_end = enu_quat_wxyz_to_ue5_quat_xyzw(frames[-1].quat_wxyz)
    assert np.all(np.isfinite(p_ue5_end))
    assert np.isclose(np.linalg.norm(q_ue5_end), 1.0, atol=1e-12)


def test_replay_v2_auto_schema_gzip_and_sparse_mpc_roundtrip(tmp_path: Path) -> None:
    """v2 fields trigger dm100_replay_3d_v2, omit None keys, and roundtrip via .json.gz."""
    assert REPLAY_SCHEMA_VERSION in SUPPORTED_SCHEMA_VERSIONS
    assert REPLAY_SCHEMA_VERSION_V2 in SUPPORTED_SCHEMA_VERSIONS

    spec = build_nozzle_layout_spec()
    assert len(spec) == 7
    assert spec[0]["ring_radius_m"] == 0.0
    assert np.isclose(spec[1]["ring_radius_m"], 0.92)

    f0 = ReplayFrame3D(
        time_s=0.0,
        phase="ascent",
        pos_enu_m=(0.0, 0.0, 13.5),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        vel_enu_m_s=(0.0, 0.0, 0.0),
        omega_body_rad_s=(0.0, 0.0, 0.0),
        throttle=0.85,
        active_engines=7,
        gimbal_rad=(0.01, -0.02),
        rcs_torque_nm=(0.0, 0.0, 0.0),
        fin_extension=0.0,
        fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
        gear_extension=0.0,
        leg_stroke_m=(0.0, 0.0, 0.0, 0.0),
        dynamic_pressure_pa=1200.0,
        mach=0.2,
        alpha_deg=0.4,
        main_propellant_kg=69_000.0,
        rcs_propellant_kg=300.0,
        upper_attached=True,
        base_pos_enu_m=(0.0, 0.0, 0.2),
        cg_station_m=13.3,
        heat_flux_w_m2=100.0,
        engine_throttles_7=(0.85, 0.85, 0.0, 0.85, 0.85, 0.85, 0.85),
        flex_tip_deflection_m=(0.012, -0.008),
        gps_blackout=False,
        fdir_state="ENGINE_OUT_RECONFIG",
        mpc_solve_ms=0.0,
        ground_effect_force_n=0.0,
        mpc_predicted_traj_enu=None,
    )
    f1 = ReplayFrame3D(
        time_s=520.0,
        phase="landing_burn",
        pos_enu_m=(2.0, -1.0, 120.0),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        vel_enu_m_s=(-0.5, 0.2, -25.0),
        omega_body_rad_s=(0.0, 0.0, 0.0),
        throttle=0.14,
        active_engines=1,
        gimbal_rad=(0.02, 0.01),
        rcs_torque_nm=(100.0, -50.0, 10.0),
        fin_extension=1.0,
        fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
        gear_extension=1.0,
        leg_stroke_m=(0.0, 0.0, 0.0, 0.0),
        dynamic_pressure_pa=400.0,
        mach=0.08,
        alpha_deg=1.1,
        main_propellant_kg=800.0,
        rcs_propellant_kg=120.0,
        upper_attached=False,
        base_pos_enu_m=(2.0, -1.0, 111.0),
        cg_station_m=9.0,
        heat_flux_w_m2=0.0,
        engine_throttles_7=(0.98, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        flex_tip_deflection_m=(0.004, 0.002),
        gps_blackout=True,
        fdir_state="NOMINAL",
        mpc_solve_ms=3.45,
        ground_effect_force_n=1250.0,
        mpc_predicted_traj_enu=((2.0, -1.0, 120.0), (1.0, -0.5, 60.0), (0.0, 0.0, 30.0)),
    )
    assert "mpc_predicted_traj_enu" not in f0.to_dict()
    assert "mpc_predicted_traj_enu" in f1.to_dict()

    meta_in = {
        "scenario": "v2_unit",
        "pad_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "pad_normal_enu": [0.0, 0.0, 1.0],
        "pad_slope_deg": 0.0,
        "nozzle_layout_spec": spec,
    }
    gz_path = export_replay_json([f0, f1], tmp_path / "sample_v2.json.gz", metadata=meta_in)
    assert gz_path.exists()
    meta_out, frames_out = load_replay_json(gz_path)
    assert meta_out["_schema_version"] == REPLAY_SCHEMA_VERSION_V2
    assert meta_out["pad_slope_deg"] == 0.0
    assert len(meta_out["nozzle_layout_spec"]) == 7
    assert frames_out == [f0, f1]

    # Strict validation rejects bad engine_throttles_7 length
    bad_payload = {
        "schema_version": REPLAY_SCHEMA_VERSION_V2,
        "coordinate_frame": "ENU_right_handed_SI",
        "units": {"quaternion_order": "wxyz"},
        "frame_count": 1,
        "metadata": {},
        "frames": [{**f0.to_dict(), "engine_throttles_7": [0.5, 0.5]}],
    }
    with pytest.raises(ValueError, match="engine_throttles_7"):
        validate_replay_payload(bad_payload)
