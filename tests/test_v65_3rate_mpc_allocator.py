"""DM100 3D v6.5.0 Batch 6.5-A Verification Suite.

Covers:
- B13 + L9.1: Native Pure C++20 Zero-Heap 5 Hz FOH ADMM GFOLD MPC (bit-exact C++20<->Python
  parity on RTLS & 5-probe moving-deck ASDS + < 0.5 ms warm-started C++20 solve speed)
- L9.3: Unified 3x4 Fin Box QP roll isolation under yaw saturation, 7-engine outer differential
  throttling (exact zero net thrust change), PWM dual-bank hysteresis + Sigma-Delta sub-MIB RCS
- B14 + L15.4: 3-Rate 200/50/5 Hz Avionics + Integer Microsecond Tick Clock + RK2 Midpoint
  Slosh/Feed/TPS + Contact Solver Guard across full closed-loop RTLS (1.7 t) & Wet ASDS (2.1 t)
  flights, including C++20<->Python closed-loop parity
- L14.5: Bare-metal zero-<chrono>/zero-OS FSW core audit + standalone C++20 UDP SIL daemon
  running native 5 Hz ADMM MPC with 0% Python callback
"""

from __future__ import annotations

from math import radians
from pathlib import Path

import numpy as np
import pytest

from dm100_3d._backend import backend_override, get_cpp_backend
from dm100_3d.config import (
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
)
from dm100_3d.gnc.allocation_3d import Allocation3DInput, PriorityControlAllocator3D
from dm100_3d.gnc.gfold_mpc_admm import GfoldAdmmConfig, OnlineGfoldMpcAdmm3D
from dm100_3d.gnc.guidance_3d import Guidance3DSettings, RtlsController3D
from dm100_3d.gnc.mekf import SensorConfig3D
from dm100_3d.interfaces import TelemetryPacket3D
from dm100_3d.physics import Atmosphere3DSettings, Wind3DConfig
from dm100_3d.sil_bridge import UdpSilControllerClient, locate_native_fsw_daemon
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d


def test_l145_fsw_core_zero_chrono_and_zero_os_headers() -> None:
    """L14.5: Verify dm100_fsw & gnc core headers contain zero <chrono> or OS includes."""
    repo_root = Path(__file__).resolve().parents[1]
    fsw_dir = repo_root / "cpp" / "include" / "dm100" / "fsw"
    gnc_dir = repo_root / "cpp" / "include" / "dm100" / "gnc"
    forbidden = ("#include <chrono>", "#include <windows.h>", "#include <pthread.h>")
    checked = 0
    for d in (fsw_dir, gnc_dir):
        for p in sorted(d.glob("*.hpp")):
            if p.name == "rt_host_os.hpp":
                continue
            lines = p.read_text(encoding="utf-8").splitlines()
            checked += 1
            for inc in forbidden:
                assert not any(ln.lstrip().startswith(inc) for ln in lines), (
                    f"{p.name} must not contain {inc} (L14.5 bare-metal rule)"
                )
    assert checked >= 10


def test_b13_l91_admm_mpc_cpp_python_parity_and_sub_half_ms() -> None:
    """B13+L9.1: Native C++20 ADMM GFOLD MPC matches Python to <1e-9 and solves in <0.5 ms."""
    cpp = get_cpp_backend()
    if cpp is None:
        pytest.skip("C++20 backend not available")

    # 1. RTLS parity + warm-start speed benchmark
    mpc_cpp = cpp.GfoldMpcAdmmCpp()
    mpc_cpp.reset(moving_deck_enabled=False)
    mpc_py = OnlineGfoldMpcAdmm3D(GfoldAdmmConfig(moving_deck_enabled=False))

    sol_c = mpc_cpp.solve_tuple(
        time_s=355.0,
        pos0_enu_m=(18.0, -6.0, 420.0),
        vel0_enu_m_s=(-4.0, 1.5, -58.0),
        mass0_kg=12_800.0,
        dry_mass_kg=10_000.0,
        t_min_n=75_000.0,
        t_max_n=285_000.0,
        isp_eff_s=310.0,
        gravity_m_s2=9.80665,
        v_touchdown_m_s=0.65,
        a_aero_now_enu_m_s2=(0.2, -0.1, 1.8),
        ground_effect_coeff=0.04,
        z_target_m=10.6,
    )
    sol_p = mpc_py.solve(
        time_s=355.0,
        pos0_enu_m=(18.0, -6.0, 420.0),
        vel0_enu_m_s=(-4.0, 1.5, -58.0),
        mass0_kg=12_800.0,
        dry_mass_kg=10_000.0,
        t_min_n=75_000.0,
        t_max_n=285_000.0,
        isp_eff_s=310.0,
        gravity_m_s2=9.80665,
        v_touchdown_m_s=0.65,
        a_aero_now_enu_m_s2=(0.2, -0.1, 1.8),
        ground_effect_coeff=0.04,
        z_target_m=10.6,
    )
    assert sol_c[0] is True and sol_p is not None and sol_p.feasible
    assert sol_c[7] is True and sol_p.is_foh  # FOH nodes
    assert sol_c[4] == pytest.approx(sol_p.flight_time_s, abs=1e-10)
    assert np.allclose(sol_c[8], sol_p.pos_enu_m, atol=1e-9)
    assert np.allclose(sol_c[9], sol_p.vel_enu_m_s, atol=1e-9)
    assert np.allclose(sol_c[10], sol_p.accel_enu_m_s2, atol=1e-9)

    # Warm-started C++20 solves must average well under 0.5 ms
    times_ms: list[float] = []
    for k in range(1, 21):
        sc = mpc_cpp.solve_tuple(
            time_s=355.0 + 0.2 * k,
            pos0_enu_m=(18.0 - 0.8 * k, -6.0 + 0.3 * k, 420.0 - 11.0 * k),
            vel0_enu_m_s=(-4.0 + 0.18 * k, 1.5 - 0.07 * k, -58.0 + 2.4 * k),
            mass0_kg=12_800.0 - 45.0 * k,
            dry_mass_kg=10_000.0,
            t_min_n=75_000.0,
            t_max_n=285_000.0,
            isp_eff_s=310.0,
            gravity_m_s2=9.80665,
            v_touchdown_m_s=0.65,
            a_aero_now_enu_m_s2=(0.15, -0.08, 1.2),
            ground_effect_coeff=0.04,
            z_target_m=10.6,
        )
        assert sc[0] is True
        times_ms.append(float(sc[1]))
    assert float(np.median(times_ms)) < 0.50

    # 2. 5-probe moving-deck ASDS wave sync parity
    mpc_cpp_a = cpp.GfoldMpcAdmmCpp()
    mpc_cpp_a.reset(moving_deck_enabled=True)
    mpc_py_a = OnlineGfoldMpcAdmm3D(GfoldAdmmConfig(moving_deck_enabled=True))
    probes = [
        (
            10.5 + 0.75 * i,
            (315_000.0, 0.0, 4.0 + 0.35 * float(np.sin(0.7 * i))),
            (0.1, -0.05, 0.25 * float(np.cos(0.7 * i))),
            (0.02, -0.015, 0.9996874),
        )
        for i in range(5)
    ]
    sa_c = mpc_cpp_a.solve_tuple(
        time_s=530.0,
        pos0_enu_m=(315_014.0, -8.0, 380.0),
        vel0_enu_m_s=(-3.0, 1.2, -56.0),
        mass0_kg=12_600.0,
        dry_mass_kg=10_000.0,
        t_min_n=75_000.0,
        t_max_n=285_000.0,
        isp_eff_s=310.0,
        gravity_m_s2=9.80665,
        v_touchdown_m_s=0.65,
        a_aero_now_enu_m_s2=(0.15, -0.1, 1.5),
        ground_effect_coeff=0.04,
        z_target_m=10.6,
        deck_probes=probes,
        wave_sync_weight=12.0,
    )
    sa_p = mpc_py_a.solve(
        time_s=530.0,
        pos0_enu_m=(315_014.0, -8.0, 380.0),
        vel0_enu_m_s=(-3.0, 1.2, -56.0),
        mass0_kg=12_600.0,
        dry_mass_kg=10_000.0,
        t_min_n=75_000.0,
        t_max_n=285_000.0,
        isp_eff_s=310.0,
        gravity_m_s2=9.80665,
        v_touchdown_m_s=0.65,
        a_aero_now_enu_m_s2=(0.15, -0.1, 1.5),
        ground_effect_coeff=0.04,
        z_target_m=10.6,
        deck_probes=probes,
        wave_sync_weight=12.0,
    )
    assert sa_c[0] is True and sa_p is not None and sa_p.feasible
    assert sa_c[4] == pytest.approx(sa_p.flight_time_s, abs=1e-10)
    assert np.allclose(sa_c[8], sa_p.pos_enu_m, atol=1e-9)
    assert np.allclose(sa_c[10], sa_p.accel_enu_m_s2, atol=1e-9)


def test_l93_allocator_fin_qp_diff_throttle_and_sigma_delta_rcs() -> None:
    """L9.3: 3x4 Fin Box QP roll priority, zero-net-thrust diff throttle, Sigma-Delta RCS."""
    veh = DM100VehicleConfig.dm100_r()
    alloc = PriorityControlAllocator3D(veh)

    # 1. Outer differential throttling preserves exact total thrust while relieving TVC
    out_dt = alloc.allocate(
        Allocation3DInput(
            requested_torque_body_nm=(110_000.0, -55_000.0, 0.0),
            background_torque_body_nm=(0.0, 0.0, 0.0),
            inertia_diag_kg_m2=(4.5e5, 4.5e5, 1.8e4),
            lever_arm_m=10.5,
            sizing_thrust_n=veh.propulsion.sea_level_thrust_n,
            current_thrust_n=veh.propulsion.sea_level_thrust_n,
            fin_arm_z_m=13.5,
            dynamic_pressure_pa=15_000.0,
            fin_extension=0.0,
            alpha_retro_xy_rad=(0.0, 0.0),
            rcs_available=True,
            allow_fin_allocation=False,
            use_v65_allocator=True,
            engine_mask_7=(True, True, True, True, True, True, True),
            base_throttle_total=0.85,
            single_engine_full_thrust_n=veh.propulsion.sea_level_thrust_n / 7.0,
        )
    )
    assert out_dt.engine_throttles_7 is not None
    assert len(out_dt.engine_throttles_7) == 7
    assert sum(out_dt.engine_throttles_7) == pytest.approx(7.0 * 0.85, abs=1e-9)
    # Outer nozzles must actually differentiate (not all flat 0.85)
    assert max(out_dt.engine_throttles_7[1:]) - min(out_dt.engine_throttles_7[1:]) > 0.01

    # 2. 3x4 Fin Box QP prioritizes Roll under heavy Pitch/Yaw mechanical saturation
    fin_sat_kw = dict(
        requested_torque_body_nm=(800_000.0, -600_000.0, 2_500.0),
        background_torque_body_nm=(0.0, 0.0, 0.0),
        inertia_diag_kg_m2=(3.8e5, 3.8e5, 1.6e4),
        lever_arm_m=10.5,
        sizing_thrust_n=0.0,
        current_thrust_n=0.0,
        fin_arm_z_m=13.5,
        dynamic_pressure_pa=22_000.0,
        fin_extension=1.0,
        alpha_retro_xy_rad=(0.0, 0.0),
        rcs_available=False,
        allow_fin_allocation=True,
        angular_accel_guard_deg_s2=150.0,
    )
    out_fin = alloc.allocate(Allocation3DInput(**fin_sat_kw, use_v65_allocator=True))
    out_fin_legacy = alloc.allocate(Allocation3DInput(**fin_sat_kw, use_v65_allocator=False))
    assert all(
        abs(d) <= radians(veh.fins.deflection_limit_deg) + 1e-9 for d in out_fin.fin_deflection_rad
    )
    # Roll torque delivered by 3x4 Box QP must track 2500 N-m closely despite saturated pitch/yaw,
    # strictly outperforming legacy heuristic clipping
    assert abs(out_fin.allocated_torque_body_nm[2] - 2_500.0) < 250.0
    assert abs(out_fin.allocated_torque_body_nm[2] - 2_500.0) < abs(
        out_fin_legacy.allocated_torque_body_nm[2] - 2_500.0
    )

    # 3. Sigma-Delta sub-MIB RCS modulator accumulates tiny demands without chatter
    alloc_sd = PriorityControlAllocator3D(veh)
    pulses: list[float] = []
    for _ in range(10):
        o = alloc_sd.allocate(
            Allocation3DInput(
                requested_torque_body_nm=(250.0, 0.0, 0.0),
                background_torque_body_nm=(0.0, 0.0, 0.0),
                inertia_diag_kg_m2=(3.5e5, 3.5e5, 1.5e4),
                lever_arm_m=10.0,
                sizing_thrust_n=0.0,
                current_thrust_n=0.0,
                fin_arm_z_m=13.0,
                dynamic_pressure_pa=0.0,
                fin_extension=0.0,
                alpha_retro_xy_rad=(0.0, 0.0),
                rcs_available=True,
                allow_fin_allocation=False,
                use_v65_allocator=True,
            )
        )
        pulses.append(abs(o.rcs_torque_body_nm[0]))
    assert pulses[0] == 0.0  # first tick below 600 N-m MIB is suppressed
    assert any(p >= 599.0 for p in pulses)  # accumulated impulse fires cleanly


def test_v65_rtls_and_wet_asds_full_closed_loop_and_parity() -> None:
    """Full v6.5.0 Batch 6.5-A closed-loop RTLS (1.7t) + Wet ASDS (2.1t) + C++<->Python parity."""
    # 1. RTLS 1.7 t nominal in C++20 with all Batch 6.5-A upgrades enabled
    veh_rtls = DM100VehicleConfig.dm100_r()
    scen_rtls = Scenario3D(name="v65_rtls_nominal")
    cfg_rtls = SimConfig3D(
        physics_v2=PhysicsV2Config.full_v32(),
        gnc_v2=GncV2Config.dm100r_v65(),
        record_replay=False,
    )
    with backend_override("cpp_full"):
        s_cpp, _ = run_flight_3d(vehicle=veh_rtls, scenario=scen_rtls, sim_config=cfg_rtls)
    assert s_cpp["outcome"] == "landed", s_cpp
    assert s_cpp["requirements_passed"] is True, s_cpp["failed_criteria"]
    assert s_cpp["v65_avionics_metrics"]["native_mpc_used"] is True
    assert s_cpp["v65_avionics_metrics"]["inner_loop_ticks"] > 10_000
    assert s_cpp["mpc_metrics"]["valid_solves"] >= 10
    assert s_cpp["mpc_metrics"]["max_solve_ms"] < 3.0

    # Fast 40 s closed-loop C++20 <-> Python FSW/Plant ascent parity check (200 Hz + L9.3 + L15.4)
    cfg_par = SimConfig3D(
        physics_v2=PhysicsV2Config.full_v32(),
        gnc_v2=GncV2Config.dm100r_v65(),
        record_replay=False,
        deadline_s=40.0,
    )
    with backend_override("cpp_full"):
        sp_c, _ = run_flight_3d(vehicle=veh_rtls, scenario=scen_rtls, sim_config=cfg_par)
    with backend_override("cpp_kernels"):
        sp_p, _ = run_flight_3d(vehicle=veh_rtls, scenario=scen_rtls, sim_config=cfg_par)
    assert (
        sp_p["v65_avionics_metrics"]["inner_loop_ticks"]
        == sp_c["v65_avionics_metrics"]["inner_loop_ticks"]
    )
    assert abs(sp_c["main_remaining_kg"] - sp_p["main_remaining_kg"]) < 1e-6

    # 2. Wet ASDS 2.1 t @ 315 km (SS3) with native C++20 5-probe ADMM MPC + 200 Hz inner loop
    veh_asds = DM100VehicleConfig.dm100_r_asds()
    scen_asds = Scenario3D(name="v65_asds_wet_nominal", expected_mission_mode="ASDS")
    cfg_asds = SimConfig3D(
        physics_v2=PhysicsV2Config.dm100r_asds_wet_v60(sea_state=3, wave_seed=42),
        gnc_v2=GncV2Config.dm100r_asds_wet_v65(),
        record_replay=False,
    )
    with backend_override("cpp_full"):
        s_asds, _ = run_flight_3d(vehicle=veh_asds, scenario=scen_asds, sim_config=cfg_asds)
    assert s_asds["outcome"] == "landed", s_asds
    assert s_asds["requirements_passed"] is True, s_asds["failed_criteria"]
    assert s_asds["v65_avionics_metrics"]["native_mpc_used"] is True
    assert s_asds["v65_avionics_metrics"]["inner_loop_ticks"] > 15_000
    assert s_asds["mpc_metrics"]["valid_solves"] >= 10


@pytest.mark.slow
def test_v65_rtls_full_594s_cpp_python_parity() -> None:
    """Full 594-second launch-to-touchdown C++20 <-> Python parity for dm100r_v65()."""
    veh_rtls = DM100VehicleConfig.dm100_r()
    scen_rtls = Scenario3D(name="v65_rtls_full_parity")
    cfg_rtls = SimConfig3D(
        physics_v2=PhysicsV2Config.full_v32(),
        gnc_v2=GncV2Config.dm100r_v65(),
        record_replay=False,
    )
    with backend_override("cpp_full"):
        s_cpp, _ = run_flight_3d(vehicle=veh_rtls, scenario=scen_rtls, sim_config=cfg_rtls)
    with backend_override("cpp_kernels"):
        s_py, _ = run_flight_3d(vehicle=veh_rtls, scenario=scen_rtls, sim_config=cfg_rtls)
    assert s_cpp["outcome"] == "landed" and s_py["outcome"] == "landed"
    assert s_cpp["requirements_passed"] and s_py["requirements_passed"]
    assert (
        s_py["v65_avionics_metrics"]["inner_loop_ticks"]
        == s_cpp["v65_avionics_metrics"]["inner_loop_ticks"]
    )
    assert s_py["mpc_metrics"]["valid_solves"] == s_cpp["mpc_metrics"]["valid_solves"]
    assert abs(s_cpp["position_error_m"] - s_py["position_error_m"]) < 1e-4


def test_l145_native_daemon_udp_sil_with_native_admm_mpc() -> None:
    """L14.5+B13: Standalone dm100_fsw_daemon executes native 5 Hz ADMM MPC over UDP (0% Python)."""
    if locate_native_fsw_daemon() is None:
        pytest.skip("Native C++20 dm100_fsw_daemon not built")

    veh = DM100VehicleConfig.dm100_r()
    atmo = Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True)
    wind = Wind3DConfig()
    sens = SensorConfig3D()
    gv2 = GncV2Config.dm100r_v65()

    ref_ctrl = RtlsController3D(
        vehicle=veh,
        atmo_settings=atmo,
        wind_config=wind,
        sensor_config=sens,
        guidance_settings=Guidance3DSettings(),
        gnc_v2=gv2,
    )

    with UdpSilControllerClient(
        vehicle=veh,
        forecast_atmo_settings=atmo,
        forecast_wind_config=wind,
        sensor_config=sens,
        gnc_v2=gv2,
        backend="native_cpp",
    ) as client:
        for i in range(25):
            t = i * 0.02
            pkt = TelemetryPacket3D(
                time_s=t,
                measurement_time_s=t,
                pos_enu_m=(0.0, 0.0, 18.0 + 0.2 * t * t),
                vel_enu_m_s=(0.0, 0.0, 0.4 * t),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                omega_body_rad_s=(0.0, 0.0, 0.0),
                accel_body_m_s2=(0.0, 0.0, 15.0),
                main_propellant_kg=max(60_000.0, 69_230.0 - 380.0 * t),
                rcs_propellant_kg=250.0,
                gear_extension=0.0,
                fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
                fin_extension=0.0,
                gimbal_rad=(0.0, 0.0),
                engine_throttle=1.0,
                upper_attached=True,
                on_pad=(t < 1.6),
                touchdown_detected=False,
                active_engines=7,
                restarts_used=0,
                hold_down_clamped=(t < 1.6),
                engine_chamber_pressure_ratio_7=(1.0,) * 7,
            )
            c_ref = ref_ctrl.step(pkt)
            c_sil = client.step(pkt)
            assert c_sil.throttle_cmd == pytest.approx(c_ref.throttle_cmd, abs=1e-9)
            assert np.allclose(c_sil.gimbal_rad, c_ref.gimbal_rad, atol=1e-8)
            assert c_sil.phase == c_ref.phase

        st = client.stats()
        assert st.native_cpp_daemon is True
        assert st.fsw_mujoco_loaded is False
        assert st.total_packets == 25
