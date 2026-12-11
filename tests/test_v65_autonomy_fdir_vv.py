"""Batch 6.5-C Verification Suite: Hardened FDIR (L10.3), Diverts (B08/B09) & V&V (L16/B10/B12).

Covers:
  - L10.3: Page's CUSUM slow gyro drift, 2-channel gyro parity, accelerometer analytical
           redundancy, pyro shock Q inflation, radar clamp isolation, 10-bit sensor_health_mask,
           and zero false positives on nominal DM100-R v6.5 flights (C++20 <-> Python parity).
  - B08:   Tier-1 Autonomous RTLS -> ASDS Divert at separation (C++20 <-> Python parity).
  - B09:   Tier-3 Terminal Wave-Off Divert on landing gear deploy failure & sustained deck tilt
           (C++20 <-> Python parity).
  - DM43:  UDP SIL binary wire round-trip of v6.5 autonomy/FDIR flags & 16-bit health mask.
  - L16.1: 64D RTLS & 38D Wet-ASDS Joint Cholesky LHS (`rho(Hs, mu_wet) = -0.55`).
  - L16.2: Continuous safety margins, 5-zone TPS gate, CMA-ES & Subset Simulation falsifiers.
  - B10/L16.3: 80-case compound multi-fault suite, 50 m/s winter jetstream & causal mode oracle.
  - B12:   Jansen Sobol GSA (Ishigami benchmark), POT GPD EVT tail-risk & Oxford Navy chart.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.stats import spearmanr

from dm100_3d._backend import backend_override
from dm100_3d.config import (
    DM100R_V60_ASDS_ANCHOR_XY_M,
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
)
from dm100_3d.gnc.guidance_3d import Guidance3DSettings, RtlsController3D
from dm100_3d.gnc.mekf import CausalEstimator3D, SensorConfig3D
from dm100_3d.interfaces import ActuatorCommand3D, GuidanceDiagnostics3D, TelemetryPacket3D
from dm100_3d.physics import Atmosphere3DSettings, AtmosphereLUT, Wind3DConfig, Wind3DLUT
from dm100_3d.sil_bridge import (
    ACTUATOR_ACK_STRUCT,
    INIT_REQ_STRUCT,
    decode_actuator_ack,
    decode_init_req,
    encode_actuator_ack,
    encode_init_req,
)
from dm100_3d.sim_3d import Disturbances3D, Scenario3D, SimConfig3D, run_flight_3d
from dm100_3d.validation_suites import (
    MC_V65_ASDS_38D_NAMES,
    MC_V65_RTLS_64D_NAMES,
    build_mc_v65_asds_wet_suite,
    build_mc_v65_rtls_suite,
    evaluate_causal_mode_oracle,
    get_validation_suite,
    sample_mc_v65_asds_38d_lhs,
    sample_mc_v65_rtls_64d_lhs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# 10-bit sensor_health_mask constants matching cpp/include/dm100/abi/wire_types.hpp
SH_GYRO_CUSUM_DRIFT = 1 << 3
SH_GYRO_2CH_LOSS = 1 << 4
SH_ACCEL_ANOMALY = 1 << 5
SH_RADAR_CLAMP_ISO = 1 << 7
SH_PYRO_SHOCK_ISO = 1 << 8


def _load_script_module(rel_path: str, module_name: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _nominal_rtls_scenario(
    name: str = "v65-nom-rtls",
    *,
    phys_overrides: dict[str, Any] | None = None,
    gnc_overrides: dict[str, Any] | None = None,
    seed: int = 6501,
) -> Scenario3D:
    pv2 = PhysicsV2Config.full_v32()
    if phys_overrides:
        pv2 = replace(pv2, **phys_overrides)
    gv2 = GncV2Config.dm100r_v65()
    if gnc_overrides:
        gv2 = replace(gv2, **gnc_overrides)
    return Scenario3D(
        name=name,
        atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
        wind=Wind3DConfig(),
        disturbances=Disturbances3D(),
        sensors=SensorConfig3D(
            position_noise_m=0.5,
            velocity_noise_m_s=0.15,
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.05,
            accel_noise_m_s2=0.05,
            dropout_rate=0.02,
            observation_delay_steps=1,
            action_delay_steps=0,
        ),
        seed=seed,
        physics_v2=pv2,
        gnc_v2=gv2,
        expected_mission_mode="RTLS",
    )


def _run_cpp(
    scen: Scenario3D,
    *,
    vehicle: DM100VehicleConfig | None = None,
) -> dict[str, Any]:
    veh = vehicle or DM100VehicleConfig.dm100_r()
    pv2 = scen.physics_v2 or PhysicsV2Config.full_v32()
    gv2 = scen.gnc_v2 or GncV2Config.dm100r_v65()
    cfg = SimConfig3D(
        record_replay=False,
        seed=scen.seed,
        sensor_seed=scen.seed + 1_000,
        physics_v2=pv2,
        gnc_v2=gv2,
        strict_fsw_isolation=True,
    )
    with backend_override("cpp_full"):
        s_cpp, _ = run_flight_3d(scen, vehicle=veh, sim_config=cfg)
    return s_cpp


def _run_pair(
    scen: Scenario3D,
    *,
    vehicle: DM100VehicleConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    veh = vehicle or DM100VehicleConfig.dm100_r()
    pv2 = scen.physics_v2 or PhysicsV2Config.full_v32()
    gv2 = scen.gnc_v2 or GncV2Config.dm100r_v65()
    cfg = SimConfig3D(
        record_replay=False,
        seed=scen.seed,
        sensor_seed=scen.seed + 1_000,
        physics_v2=pv2,
        gnc_v2=gv2,
        strict_fsw_isolation=True,
    )
    with backend_override("cpp_full"):
        s_cpp, _ = run_flight_3d(scen, vehicle=veh, sim_config=cfg)
    with backend_override("cpp_kernels"):
        s_py, _ = run_flight_3d(scen, vehicle=veh, sim_config=cfg)
    return s_cpp, s_py


def test_l103_nominal_zero_fp_5zone_tps_and_parity() -> None:
    """Nominal DM100-R v6.5 RTLS passes 5-zone TPS, 0 FP FDIR, positive margin & C++ parity."""
    scen = _nominal_rtls_scenario("v65-nom-parity", seed=6501)
    s_cpp, s_py = _run_pair(scen)

    for tag, s in (("cpp_full", s_cpp), ("cpp_kernels", s_py)):
        assert s["requirements_passed"], f"{tag} failed: {s['failed_criteria']}"
        assert s["outcome"] == "landed", tag
        assert s["criteria"]["sensor_fdir_no_fp"] is True, tag
        assert s["criteria"]["tps_5zone_thermal"] is True, tag
        assert s["min_safety_margin"] > 0.0, f"{tag} margin={s['min_safety_margin']}"
        assert s["sensor_fdir_metrics"]["false_positive"] is False, tag
        auton = s["v65_autonomy_metrics"]
        assert auton["rtls_to_asds_divert"] is False, tag
        assert auton["wave_off_divert"] is False, tag
        assert auton["cusum_gyro_detected"] is False, tag

    assert abs(s_cpp["position_error_m"] - s_py["position_error_m"]) < 0.02
    assert abs(s_cpp["min_safety_margin"] - s_py["min_safety_margin"]) < 0.01
    assert (
        s_cpp["v65_autonomy_metrics"]["sensor_health_mask"]
        == s_py["v65_autonomy_metrics"]["sensor_health_mask"]
    )


def test_l103_cusum_slow_gyro_ramp_closed_loop() -> None:
    """L10.3 Page's CUSUM catches slow 0.15 deg/s^2 gyro ramp in closed-loop DM100-R v6.5."""
    scen = _nominal_rtls_scenario(
        "v65-cusum-slow-ramp",
        phys_overrides={
            "sensor_fault_gyro_ramp_time_s": 55.0,
            "sensor_fault_gyro_ramp_axis": 0,
            "sensor_fault_gyro_ramp_deg_s2": 0.15,
        },
        seed=6502,
    )
    s = _run_cpp(scen)
    assert s["requirements_passed"], f"failed: {s['failed_criteria']}"
    assert s["sensor_fdir_metrics"]["gyro_fault_detected"] is True
    auton = s["v65_autonomy_metrics"]
    assert auton["cusum_gyro_detected"] is True
    assert (auton["sensor_health_mask"] & SH_GYRO_CUSUM_DRIFT) != 0


def test_l103_2ch_gyro_accel_pyro_and_radar_clamp_unit() -> None:
    """Unit-test 2-ch gyro parity, accel analytical redundancy, pyro Q inflation & radar clamp."""
    veh = DM100VehicleConfig.dm100_r()
    gv2 = GncV2Config.dm100r_v65()
    est = CausalEstimator3D(
        vehicle=veh,
        forecast_atmo=AtmosphereLUT(Atmosphere3DSettings()),
        forecast_wind=Wind3DLUT(Wind3DConfig()),
        sensor_config=SensorConfig3D(),
        gnc_v2=gv2,
    )
    dt = 0.02

    def _pkt(
        t: float,
        *,
        z: float = 100.0,
        g0: tuple[float, float, float] = (0.0, 0.0, 0.0),
        g1: tuple[float, float, float] = (0.0, 0.0, 0.0),
        g2: tuple[float, float, float] = (0.0, 0.0, 0.0),
        accel: tuple[float, float, float] = (0.0, 0.0, 9.80665),
        upper_attached: bool = False,
        throttle: float = 0.0,
        active_engines: int = 0,
        radar_valid: bool = False,
        radar_range: float = 0.0,
    ) -> TelemetryPacket3D:
        return TelemetryPacket3D(
            time_s=t,
            measurement_time_s=t,
            pos_enu_m=(0.0, 0.0, z),
            vel_enu_m_s=(0.0, 0.0, 0.0),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_body_rad_s=g0,
            accel_body_m_s2=accel,
            main_propellant_kg=10_000.0,
            rcs_propellant_kg=150.0,
            gear_extension=1.0,
            fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
            fin_extension=1.0,
            gimbal_rad=(0.0, 0.0),
            engine_throttle=throttle,
            upper_attached=upper_attached,
            on_pad=False,
            touchdown_detected=False,
            active_engines=active_engines,
            restarts_used=2,
            gps_valid=True,
            gps_pos_enu_m=(0.0, 0.0, z),
            gps_vel_enu_m_s=(0.0, 0.0, 0.0),
            radar_alt_valid=radar_valid,
            radar_range_m=radar_range,
            has_tmr_imu=True,
            gyro_ch2_body_rad_s=g1,
            gyro_ch3_body_rad_s=g2,
        )

    # Warm up 5 clean ticks (attached, so separation shock can be tested cleanly next)
    for k in range(5):
        est.observe(_pkt(k * dt, upper_attached=True))

    # 1) Pyro shock Q inflation right at stage separation (dt_sep <= 0.16 s & |a| > 85 m/s^2)
    p_trace_before = float(np.trace(est.P[3:9, 3:9]))
    est.observe(_pkt(5 * dt, upper_attached=False, accel=(0.0, 0.0, 120.0)))
    assert est.sensor_fdir_pyro_isolated is True
    assert (est.sensor_health_mask & SH_PYRO_SHOCK_ISO) != 0
    assert float(np.trace(est.P[3:9, 3:9])) > p_trace_before

    # Advance past 0.25 s separation window
    for k in range(6, 22):
        est.observe(_pkt(k * dt, upper_attached=False))

    # 2) Isolate ch 0 via fast TMR step, then corrupt ch 1 -> 2-channel parity isolates ch 1!
    for k in range(22, 28):
        est.observe(_pkt(k * dt, g0=(0.20, 0.0, 0.0)))
    assert est._gyro_fault_channel == 0
    for k in range(28, 35):
        est.observe(_pkt(k * dt, g0=(0.20, 0.0, 0.0), g1=(0.18, 0.0, 0.0)))
    assert est.sensor_fdir_gyro_2ch is True
    assert (est.sensor_health_mask & SH_GYRO_2CH_LOSS) != 0
    assert est._gyro_fault_channel2 == 1

    # 3) Accelerometer analytical redundancy (> 16 m/s^2 anomaly for >= 5 ticks outside sep window)
    for k in range(35, 42):
        est.observe(_pkt(k * dt, accel=(0.0, 0.0, 38.0)))
    assert est.sensor_fdir_accel_anomaly is True
    assert (est.sensor_health_mask & SH_ACCEL_ANOMALY) != 0

    # 4) Radar bias clamp (> 5 consecutive plume-zone ticks) isolates radar WITHOUT hardware FP.
    # Initialize fresh estimator in terminal flare (CoM z=15.0 -> base ~6 m < 12 m plume zone).
    est_rad = CausalEstimator3D(
        vehicle=veh,
        forecast_atmo=AtmosphereLUT(Atmosphere3DSettings()),
        forecast_wind=Wind3DLUT(Wind3DConfig()),
        sensor_config=SensorConfig3D(),
        gnc_v2=gv2,
    )
    for k in range(10):
        est_rad.observe(
            _pkt(
                k * dt,
                z=15.0,
                throttle=0.45,
                active_engines=1,
                radar_valid=True,
                radar_range=18.0 + 0.05 * k,  # Varying so not stuck, but >0.35 m clamped in plume!
            )
        )
    assert est_rad.sensor_fdir_radar_clamp_isolated is True
    assert (est_rad.sensor_health_mask & SH_RADAR_CLAMP_ISO) != 0
    assert est_rad.sensor_fdir_radar_fault is False


def test_b08_autonomous_rtls_to_asds_divert_closed_loop() -> None:
    """B08 Tier-1 autonomous RTLS -> ASDS divert lands cleanly on barge in closed-loop v6.5."""
    pv2 = replace(
        PhysicsV2Config.dm100r_asds_wet_v60(sea_state=3),
        asds_wave_seed=6508,
        asds_anchor_xy_m=DM100R_V60_ASDS_ANCHOR_XY_M,
    )
    gv2 = GncV2Config.dm100r_asds_wet_v65(
        auto_select=True,
        asds_rtls_min_prop_kg=13_800.0,
    )
    scen = Scenario3D(
        name="v65-b08-rtls2asds",
        atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
        wind=Wind3DConfig(),
        disturbances=Disturbances3D(),
        sensors=SensorConfig3D(
            position_noise_m=0.5,
            velocity_noise_m_s=0.15,
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.05,
            accel_noise_m_s2=0.05,
            dropout_rate=0.02,
            observation_delay_steps=1,
            action_delay_steps=0,
        ),
        seed=6508,
        physics_v2=pv2,
        gnc_v2=gv2,
        expected_mission_mode="ASDS",
    )
    s = _run_cpp(scen)
    assert s["mission_mode"] == "ASDS"
    assert s["outcome"] == "landed"
    assert s["requirements_passed"], f"failed: {s['failed_criteria']}"
    assert s["v65_autonomy_metrics"]["rtls_to_asds_divert"] is True
    assert evaluate_causal_mode_oracle(scen, s)["oracle_passed"] is True


def test_b09_terminal_waveoff_gear_fail_closed_loop() -> None:
    """B09 Tier-3 terminal wave-off detects stuck gear and diverts cleanly off-pad."""
    scen = _nominal_rtls_scenario(
        "v65-b09-gear-fail-waveoff",
        phys_overrides={"gear_deploy_fail": True},
        seed=6509,
    )
    scen = replace(scen, expected_mission_mode="WAVE_OFF")
    s = _run_cpp(scen)
    auton = s["v65_autonomy_metrics"]
    assert auton["wave_off_divert"] is True
    assert auton["wave_off_time_s"] is not None
    assert s["mission_mode"] == "DOWNRANGE_SPLASHDOWN_ABORT"
    oracle = evaluate_causal_mode_oracle(scen, s)
    assert oracle["oracle_passed"] is True, f"oracle={oracle}"
    assert oracle["pad_clearance_m"] >= 18.0


@pytest.mark.slow
def test_v65_c_cusum_b08_b09_full_cpp_python_parity() -> None:
    """Slow full C++20 <-> Python parity verification for CUSUM, B08 divert & B09 wave-off."""
    sc_cusum = _nominal_rtls_scenario(
        "v65-cusum-parity",
        phys_overrides={
            "sensor_fault_gyro_ramp_time_s": 55.0,
            "sensor_fault_gyro_ramp_axis": 0,
            "sensor_fault_gyro_ramp_deg_s2": 0.15,
        },
        seed=6502,
    )
    s_cpp, s_py = _run_pair(sc_cusum)
    assert s_cpp["v65_autonomy_metrics"]["cusum_gyro_detected"] is True
    assert s_py["v65_autonomy_metrics"]["cusum_gyro_detected"] is True
    assert abs(s_cpp["position_error_m"] - s_py["position_error_m"]) < 0.05

    sc_wo = replace(
        _nominal_rtls_scenario(
            "v65-wo-parity",
            phys_overrides={"gear_deploy_fail": True},
            seed=6509,
        ),
        expected_mission_mode="WAVE_OFF",
    )
    w_cpp, w_py = _run_pair(sc_wo)
    assert w_cpp["v65_autonomy_metrics"]["wave_off_divert"] is True
    assert w_py["v65_autonomy_metrics"]["wave_off_divert"] is True
    assert (
        abs(
            float(w_cpp["v65_autonomy_metrics"]["wave_off_time_s"])
            - float(w_py["v65_autonomy_metrics"]["wave_off_time_s"])
        )
        < 0.15
    )


def test_b09_waveoff_sustained_asds_deck_tilt_unit() -> None:
    """B09 terminal wave-off latches when ASDS deck tilt exceeds 5.2 deg for >= 1.2 s."""
    veh = DM100VehicleConfig.dm100_r()
    gv2 = GncV2Config.dm100r_asds_wet_v65()
    ctrl = RtlsController3D(vehicle=veh, gnc_v2=gv2)
    ctrl.phase = "landing_burn"
    ctrl.phase_start_s = 400.0
    ctrl._asds_mode_active = True
    ctrl.gear_deployed = True
    ctrl._gear_deploy_time_s = 398.0

    # Deck quaternion rotated 6.0 deg about Y axis
    half_ang = 0.5 * math.radians(6.0)
    deck_q = (math.cos(half_ang), 0.0, math.sin(half_ang), 0.0)
    dx, dy = float(DM100R_V60_ASDS_ANCHOR_XY_M[0]), float(DM100R_V60_ASDS_ANCHOR_XY_M[1])

    for k in range(75):  # 1.50 s at 50 Hz
        t = 401.0 + 0.02 * k
        pkt = TelemetryPacket3D(
            time_s=t,
            measurement_time_s=t,
            pos_enu_m=(dx, dy, 120.0 - 0.5 * k),
            vel_enu_m_s=(0.0, 0.0, -25.0),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_body_rad_s=(0.0, 0.0, 0.0),
            accel_body_m_s2=(0.0, 0.0, 15.0),
            main_propellant_kg=2_200.0,
            rcs_propellant_kg=80.0,
            gear_extension=1.0,
            fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
            fin_extension=1.0,
            gimbal_rad=(0.0, 0.0),
            engine_throttle=0.55,
            upper_attached=False,
            on_pad=False,
            touchdown_detected=False,
            active_engines=1,
            restarts_used=2,
            gps_valid=True,
            gps_pos_enu_m=(dx, dy, 120.0 - 0.5 * k),
            gps_vel_enu_m_s=(0.0, 0.0, -25.0),
            deck_datalink_valid=True,
            deck_datalink_time_s=t,
            deck_pos_enu_m=(dx, dy, 0.0),
            deck_vel_enu_m_s=(0.0, 0.0, 0.0),
            deck_quat_wxyz=deck_q,
            deck_omega_world_rad_s=(0.0, 0.0, 0.0),
        )
        ctrl.step(pkt)

    assert ctrl.wave_off_divert is True
    assert ctrl.wave_off_time_s is not None
    assert ctrl._effective_mission_mode() == "DOWNRANGE_SPLASHDOWN_ABORT"


def test_v65_udp_sil_wire_pack_unpack() -> None:
    """DM43 UDP SIL binary protocol preserves 816 B / 232 B sizes and v6.5 flag/mask round-trip."""
    veh = DM100VehicleConfig.dm100_r()
    gv2 = GncV2Config.dm100r_v65()
    init_bytes = encode_init_req(
        vehicle=veh,
        atmo=Atmosphere3DSettings(),
        wind=Wind3DConfig(),
        sensor_config=SensorConfig3D(),
        settings=Guidance3DSettings(),
        gnc_v2=gv2,
    )
    assert len(init_bytes) == INIT_REQ_STRUCT.size == 816
    _, _, _, _, _, gv2_dec = decode_init_req(init_bytes)
    assert gv2_dec.use_v65_autonomy_fdir is True
    assert gv2_dec.use_v65_smooth_gnc is True

    mask = SH_GYRO_CUSUM_DRIFT | SH_RADAR_CLAMP_ISO
    cmd_in = ActuatorCommand3D(phase="landing_burn", mission_mode="ASDS", throttle_cmd=0.5)
    diag_in = GuidanceDiagnostics3D(
        phase="landing_burn",
        extra={
            "rtls_to_asds_divert": True,
            "wave_off_divert": True,
            "sensor_health_mask": mask,
        },
    )
    ack_bytes = encode_actuator_ack(cmd_in, diag_in, fsw_exec_ms=0.12)
    assert len(ack_bytes) == ACTUATOR_ACK_STRUCT.size == 232
    _cmd_out, diag_out, _exec_ms = decode_actuator_ack(ack_bytes)
    assert diag_out.extra["rtls_to_asds_divert"] is True
    assert diag_out.extra["wave_off_divert"] is True
    assert diag_out.extra["sensor_health_mask"] == mask


def test_l161_cholesky_64d_rtls_and_38d_asds_lhs() -> None:
    """L16.1 Joint Cholesky 64D RTLS & 38D ASDS LHS enforce exact target rank correlations."""
    mat_rtls = sample_mc_v65_rtls_64d_lhs(n_replicates=4, per_replicate=100, root_seed=202665)
    assert mat_rtls.shape == (400, 64)
    assert len(MC_V65_RTLS_64D_NAMES) == 64

    rho_flex = float(spearmanr(mat_rtls[:, 24], mat_rtls[:, 25]).statistic)
    rho_mi = float(spearmanr(mat_rtls[:, 10], mat_rtls[:, 12]).statistic)
    rho_az = float(spearmanr(mat_rtls[:, 5], mat_rtls[:, 54]).statistic)
    assert 0.70 <= rho_flex <= 0.88, f"Expected flex rho ~0.80, got {rho_flex:.3f}"
    assert 0.58 <= rho_mi <= 0.82, f"Expected mass-inertia rho ~0.70, got {rho_mi:.3f}"
    assert abs(rho_az) < 0.15, f"Upper wind azimuth must be independent, got rho={rho_az:.3f}"

    rtls_cases = build_mc_v65_rtls_suite(n_replicates=1, per_replicate=4)
    assert len(rtls_cases) == 4
    assert len(rtls_cases[0].suite_metadata["x_disp"]) == 64

    mat_asds = sample_mc_v65_asds_38d_lhs(n_replicates=4, per_replicate=50, root_seed=202666)
    assert mat_asds.shape == (200, 38)
    assert len(MC_V65_ASDS_38D_NAMES) == 38

    rho_hs_mu = float(spearmanr(mat_asds[:, 0], mat_asds[:, 22]).statistic)
    rho_hs_w = float(spearmanr(mat_asds[:, 0], mat_asds[:, 1]).statistic)
    assert -0.65 <= rho_hs_mu <= -0.44, f"Expected rho(Hs, mu_wet) ~ -0.55, got {rho_hs_mu:.3f}"
    assert 0.58 <= rho_hs_w <= 0.80, f"Expected rho(Hs, wind) ~ +0.70, got {rho_hs_w:.3f}"

    asds_cases = build_mc_v65_asds_wet_suite(n_replicates=1, per_replicate=4)
    assert len(asds_cases) == 4
    assert len(asds_cases[0].suite_metadata["x_disp"]) == 38


def test_b10_l163_compound_80_suite_and_winter_jetstream_closed_loop() -> None:
    """B10 + L16.3 fault-compound-80 has 80 stratified cases and passes 50 m/s winter jetstream."""
    suite = get_validation_suite("fault-compound-80")
    assert len(suite) == 80
    strata = [str((c.suite_metadata or {}).get("stratum")) for c in suite]
    assert strata.count("S1-Compound-EO-FinJam") == 20
    assert strata.count("S2-Blackout-CUSUM-Radar") == 20
    assert strata.count("S3-WinterJetstream-50ms") == 20
    assert strata.count("S4a-B08-RTLS-to-ASDS-Divert") == 10
    assert strata.count("S4b-B09-TerminalWaveOff") == 10

    # Closed-loop 50.9 m/s winter jetstream case (S3 index 16 -> 50.9 m/s @ 10.5 km + CAT shear)
    jet_case = next(c for c in suite if c.name == "fc80-s3-winterjet-17")
    assert jet_case.physics_v2 is not None
    assert float((jet_case.suite_metadata or {})["jet_stream_peak_m_s"]) >= 50.0

    veh = DM100VehicleConfig.dm100_r()
    with backend_override("cpp_full"):
        summary, _ = run_flight_3d(
            jet_case,
            vehicle=veh,
            sim_config=SimConfig3D(
                record_replay=False,
                seed=jet_case.seed,
                sensor_seed=jet_case.seed + 1_000,
                physics_v2=jet_case.physics_v2,
                gnc_v2=jet_case.gnc_v2 or GncV2Config.dm100r_v65(),
                strict_fsw_isolation=True,
            ),
        )
    assert summary["requirements_passed"], f"Winter jetstream failed: {summary['failed_criteria']}"
    assert evaluate_causal_mode_oracle(jet_case, summary)["oracle_passed"] is True


def test_l162_cmaes_and_subset_falsifier_analytic_and_smoke() -> None:
    """L16.2 CMA-ES & Subset Simulation locate analytic failure regions and run DM100-R smoke."""
    mod = _load_script_module("scripts/falsify_worst_case.py", "falsify_worst_case")
    target = np.array([0.82, 0.18, 0.74, 0.27], dtype=np.float64)

    def _analytic_margin(u: np.ndarray) -> float:
        return float(np.sum((u - target) ** 2) - 0.015)

    cma = mod.CmaEsFalsifier(dim=4, seed=202665, failure_threshold=0.0)
    res_cma = cma.run(_analytic_margin, max_evals=220)
    assert res_cma.best_score < 0.0
    assert len(res_cma.counterexamples) >= 1

    sub = mod.SubsetSimulationFalsifier(dim=4, p0=0.25, seed=202665, failure_threshold=0.0)
    res_sub = sub.run(_analytic_margin, samples_per_level=60, max_levels=4)
    assert res_sub.best_score < 0.0
    assert res_sub.failure_prob_estimate is not None
    assert 0.0 < res_sub.failure_prob_estimate < 0.10

    # End-to-end 2-eval closed-loop DM100-R smoke test
    cma_smoke = mod.CmaEsFalsifier(dim=12, popsize=2, seed=65001)
    with backend_override("cpp_full"):
        res_smoke = cma_smoke.run(
            lambda u: mod.evaluate_dm100r_margin(u, mode="rtls", seed=65001),
            max_evals=2,
        )
    assert res_smoke.n_evals == 2
    assert math.isfinite(res_smoke.best_score)
    assert "worst_criterion" in res_smoke.best_metadata


def test_b12_sobol_ishigami_gpd_evt_and_oxford_navy_plot(tmp_path: Path) -> None:
    """B12 Jansen Sobol matches exact Ishigami indices, GPD EVT fits exponential tail & plots."""
    mod = _load_script_module("scripts/certify_tail_risk_sobol_evt.py", "certify_tail_risk")

    # 1) Exact Ishigami benchmark: f(x) = sin(x1) + 7 sin^2(x2) + 0.1 x3^4 sin(x1), x in [-pi, pi]
    mat_a, mat_b, ab_list = mod.generate_saltelli_matrices(n_base=2048, dim=3, seed=202665)

    def _ishigami(u: np.ndarray) -> np.ndarray:
        x = (2.0 * u - 1.0) * np.pi
        return (
            np.sin(x[:, 0])
            + 7.0 * (np.sin(x[:, 1]) ** 2)
            + 0.1 * (x[:, 2] ** 4) * np.sin(x[:, 0])
        )

    sobol = mod.compute_sobol_jansen(
        _ishigami(mat_a),
        _ishigami(mat_b),
        [_ishigami(ab) for ab in ab_list],
        ["x1", "x2", "x3"],
        n_boot=100,
        seed=202665,
    )
    by_name = {r.name: r for r in sobol.indices}
    assert abs(by_name["x1"].s1 - 0.3139) < 0.05
    assert abs(by_name["x2"].s1 - 0.4424) < 0.05
    assert abs(by_name["x3"].s1 - 0.0) < 0.05
    assert abs(by_name["x1"].st - 0.5576) < 0.05
    assert abs(by_name["x2"].st - 0.4424) < 0.05
    assert abs(by_name["x3"].st - 0.2437) < 0.05

    # 2) Clopper-Pearson exact 95% upper bound for 0/1000 failures
    cp = mod.clopper_pearson_upper(0, 1000, confidence=0.95)
    assert cp == pytest.approx(1.0 - 0.05 ** (1.0 / 1000.0), rel=1e-4)

    # 3) POT GPD EVT tail fit on Exponential(1) (exact RL(1e-6) = ln(1e6) = 13.8155)
    rng = np.random.default_rng(202665)
    exp_samples = rng.exponential(scale=1.0, size=2000)
    evt = mod.fit_gpd_evt_tail(
        exp_samples,
        spec_limit=10.0,
        metric_name="Position Error (m)",
        lower_tail=False,
        u_quantile=0.85,
        n_boot=100,
        seed=202665,
    )
    assert 9.5 <= evt.return_level_1e6 <= 20.0
    assert evt.gpd_fail_prob > 0.0
    assert evt.gpd_fail_prob_95_upper >= evt.gpd_fail_prob

    # Also verify lower-tail reflection for safety margins > 0
    margin_samples = 0.65 - 0.08 * exp_samples
    evt_low = mod.fit_gpd_evt_tail(
        margin_samples,
        spec_limit=0.0,
        metric_name="Min Safety Margin",
        lower_tail=True,
        u_quantile=0.85,
        n_boot=80,
        seed=202665,
    )
    assert evt_low.lower_tail is True
    assert evt_low.return_level_1e6 < evt_low.return_level_1e4

    # 4) Publication-grade Oxford Navy chart renders cleanly
    out_png = tmp_path / "sobol_evt_report.png"
    rendered = mod.plot_sobol_evt_report(
        evt,
        exp_samples,
        sobol_result=sobol,
        out_path=out_png,
    )
    assert rendered.exists()
    assert rendered.stat().st_size > 20_000
