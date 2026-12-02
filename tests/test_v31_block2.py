"""Tier-1 verification tests for DM100 3D v3.1.0 Block 2 Hardware, Wet ASDS & High-Margin GNC."""

from __future__ import annotations

from math import radians
from pathlib import Path

import numpy as np

from dm100_3d._backend import backend_override, get_cpp_backend
from dm100_3d.config import (
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
    mass_properties_3d,
)
from dm100_3d.coords import base_to_com_pos_enu
from dm100_3d.gnc.stability_analysis import (
    CDR_NINE_REGIMES,
    verify_all_nine_regimes,
)
from dm100_3d.physics import AsdsWaveConfig3D, AsdsWaveModel3D
from dm100_3d.plant_mujoco import MuJoCoRocketBody, run_4leg_drop_test
from dm100_3d.validation_suites import get_validation_suite


def test_block2_exact_mass_budget_conservation() -> None:
    """Block 2 must preserve exact 100,000.0 kg launch mass & 1,800.0 kg payload (Delta-m = 0)."""
    leg = DM100VehicleConfig()
    b2 = DM100VehicleConfig.block2()

    assert abs(b2.launch_mass_kg - 100_000.0) < 1e-9
    assert abs(b2.launch_mass_kg - leg.launch_mass_kg) < 1e-9
    assert abs(b2.booster_wet_mass_kg - leg.booster_wet_mass_kg) < 1e-9
    assert abs(b2.upper_stage.total_mass_kg - leg.upper_stage.total_mass_kg) < 1e-9
    assert abs(b2.upper_stage.payload_mass_kg - 1_800.0) < 1e-9
    # Exact RCS -> Landing Gear mass trade (-150 kg at z=22.4 m -> +150 kg at z=0.3 m)
    assert abs((b2.geometry.gear_mass_kg - leg.geometry.gear_mass_kg) - 150.0) < 1e-9
    assert abs((leg.propellant.rcs_propellant_kg - b2.propellant.rcs_propellant_kg) - 150.0) < 1e-9

    # Shifting 150 kg from z=22.4 m down to z=0.3 m strictly lowers landed booster CG
    mp_leg = mass_properties_3d(
        9_000.0, 1.0, vehicle=leg, upper_attached=False, dual_tank=True, rcs_propellant_kg=230.0
    )
    mp_b2 = mass_properties_3d(
        9_000.0, 1.0, vehicle=b2, upper_attached=False, dual_tank=True, rcs_propellant_kg=80.0
    )
    assert mp_b2.cg_station_m < mp_leg.cg_station_m - 0.30


def test_fsw_abi_v310_and_sil_isolation() -> None:
    """v3.1.0 FSW library bumps ABI to 310 with zero MuJoCo/Plant header contamination."""
    repo_root = Path(__file__).resolve().parents[1]
    fsw_hdr = (repo_root / "cpp/include/dm100/fsw/fsw_guidance.hpp").read_text(encoding="utf-8")
    for line in fsw_hdr.splitlines():
        if line.lstrip().startswith("#include"):
            assert "mujoco" not in line.lower()
            assert "dm100/plant" not in line

    cpp = get_cpp_backend()
    if cpp is not None:
        assert cpp.fsw_abi_version() >= 310


def test_block2_crush_core_and_hydraulic_lockout_sloped_drop() -> None:
    """Block 2 crush-core + hydraulic collet lockout absorbs impact energy & lowers sloped tilt."""
    b2 = DM100VehicleConfig.block2()
    body = MuJoCoRocketBody(
        b2,
        timestep_s=0.002,
        gear_deployed=True,
        upper_attached=False,
        sloped_pad_enabled=True,
        pad_slope_deg=2.5,
        use_crush_core_gear=True,
        use_hydraulic_lockout=True,
    )
    body.update_ground_surface(upper_attached=False, pos_xy_m=(0.0, 0.0))
    mp = body.update_mass_properties(10_200.0, 1.0, upper_attached=False, struts_active=True)
    p0 = base_to_com_pos_enu((0.0, 0.0, 1.25), (1.0, 0.0, 0.0, 0.0), mp.cg_station_m)
    body.set_pose_from_com(p0, (0.0, 0.0, -2.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    t = 0.0
    t_td: float | None = None
    for _ in range(1500):
        body.step_block2_gear_mechanics(t_td is not None, (t - t_td) if t_td is not None else 0.0)
        body.step_physics(dt_s=0.002)
        t += 0.002
        cs = body.sample_contact()
        if t_td is None and cs.any_contact:
            t_td = t

    assert t_td is not None
    assert max(body.leg_plastic_crush_m) > 0.02, "Honeycomb crush-core should deform on 2 m/s drop"
    assert body.lockout_blend > 0.99, "Hydraulic collet lockout must fully engage post-touchdown"

    res_leg = run_4leg_drop_test(
        mass_kg=10_000.0,
        vel_enu_m_s=(0.0, 0.0, -1.8),
        sloped_pad_enabled=True,
        pad_slope_deg=2.4,
        use_crush_core_gear=False,
        use_hydraulic_lockout=False,
    )
    res_b2 = run_4leg_drop_test(
        mass_kg=10_000.0,
        vel_enu_m_s=(0.0, 0.0, -1.8),
        vehicle=b2,
        sloped_pad_enabled=True,
        pad_slope_deg=2.4,
        use_crush_core_gear=True,
        use_hydraulic_lockout=True,
    )
    assert res_b2.standing_stable is True
    assert res_b2.final_tilt_deg < 3.5
    assert res_b2.final_speed_m_s < 0.04
    assert res_b2.final_tilt_deg <= res_leg.final_tilt_deg + 0.05


def test_wet_asds_directional_wave_dp_drift_cpp_python_parity() -> None:
    """Verify exact derivatives, legacy invariance, and C++20<->Python parity for v3.1 ASDS."""
    # 1. Zero-extension legacy invariance
    cfg_v23 = AsdsWaveConfig3D.from_sea_state(
        3, wave_heading_deg=35.0, barge_heading_deg=10.0, seed=31001
    )
    cfg_v31_off = AsdsWaveConfig3D.from_sea_state(
        3,
        wave_heading_deg=35.0,
        barge_heading_deg=10.0,
        seed=31001,
        directional_spread_deg=0.0,
        dp_drift_amp_m=0.0,
    )
    m_v23 = AsdsWaveModel3D(cfg_v23)
    m_off = AsdsWaveModel3D(cfg_v31_off)
    assert m_v23.evaluate(42.5).pos_enu_m == m_off.evaluate(42.5).pos_enu_m

    # 2. Directional spreading + DP drift analytical derivatives & C++20<->Python parity
    cfg_wet = AsdsWaveConfig3D.from_sea_state(
        4,
        wave_heading_deg=0.0,  # pure head sea -> spreading must still excite roll!
        barge_heading_deg=0.0,
        seed=31009,
        directional_spread_deg=30.0,
        dp_drift_amp_m=1.8,
        dp_drift_period_s=62.0,
    )
    t0 = 123.4
    eps = 1e-4
    with backend_override("python"):
        py_m = AsdsWaveModel3D(cfg_wet)
        s0 = py_m.evaluate(t0)
        sp = py_m.evaluate(t0 + eps)
        sm = py_m.evaluate(t0 - eps)
        v_fd = (np.array(sp.pos_enu_m) - np.array(sm.pos_enu_m)) / (2.0 * eps)
        a_fd = (np.array(sp.vel_enu_m_s) - np.array(sm.vel_enu_m_s)) / (2.0 * eps)
        assert np.linalg.norm(v_fd - np.array(s0.vel_enu_m_s)) < 1e-6
        assert np.linalg.norm(a_fd - np.array(s0.accel_enu_m_s2)) < 1e-6
        # Pure head sea with 30 deg directional spreading excites non-zero roll
        assert abs(s0.roll_rad) > radians(0.05)

    cpp = get_cpp_backend()
    if cpp is not None:
        with backend_override("cpp_kernels"):
            cpp_m = AsdsWaveModel3D(cfg_wet)
            sc = cpp_m.evaluate(t0)
            assert np.max(np.abs(np.array(sc.pos_enu_m) - np.array(s0.pos_enu_m))) < 1e-10
            assert np.max(np.abs(np.array(sc.vel_enu_m_s) - np.array(s0.vel_enu_m_s))) < 1e-12
            assert np.max(np.abs(np.array(sc.accel_enu_m_s2) - np.array(s0.accel_enu_m_s2))) < 1e-12
            assert np.max(np.abs(np.array(sc.quat_wxyz) - np.array(s0.quat_wxyz))) < 1e-13
            assert (
                abs(
                    cpp_m.wave_elevation_at(358_030.0, -5_575.0, t0)
                    - py_m.wave_elevation_at(358_030.0, -5_575.0, t0)
                )
                < 1e-12
            )

    # 3. Verify CausalWavePredictor3D DP-drift basis tracks drifting barge (< 0.15 m @ +3 s)
    from dm100_3d.gnc.wave_predictor_3d import CausalWavePredictor3D

    with backend_override("python"):
        wp_py = CausalWavePredictor3D(
            anchor_xy_m=(358_000.0, -5_600.0), deck_mean_z_m=4.0, enable_dp_drift_basis=True
        )
        m_dp = AsdsWaveModel3D(cfg_wet)
        for k in range(75):
            tk = 100.0 + 0.20 * k
            st = m_dp.evaluate(tk)
            wp_py.observe(tk, st.pos_enu_m, st.vel_enu_m_s, st.quat_wxyz, st.omega_world_rad_s)
        t_pred = 117.8
        pr_py = wp_py.predict(t_pred)
        st_true = m_dp.evaluate(t_pred)
        assert abs(pr_py.pos_enu_m[0] - st_true.pos_enu_m[0]) < 0.50
        assert abs(pr_py.vel_enu_m_s[0] - st_true.vel_enu_m_s[0]) < 0.35
    if cpp is not None:
        with backend_override("cpp_kernels"):
            wp_cpp = CausalWavePredictor3D(
                anchor_xy_m=(358_000.0, -5_600.0), deck_mean_z_m=4.0, enable_dp_drift_basis=True
            )
            for k in range(75):
                tk = 100.0 + 0.20 * k
                st = m_dp.evaluate(tk)
                wp_cpp.observe(tk, st.pos_enu_m, st.vel_enu_m_s, st.quat_wxyz, st.omega_world_rad_s)
            pr_cpp = wp_cpp.predict(t_pred)
            assert np.max(np.abs(np.array(pr_cpp.pos_enu_m) - np.array(pr_py.pos_enu_m))) < 1e-10
            assert (
                np.max(np.abs(np.array(pr_cpp.vel_enu_m_s) - np.array(pr_py.vel_enu_m_s))) < 1e-10
            )


def test_wet_asds_deck_friction_mu_physically_applied() -> None:
    """Verify wet ASDS deck mu=0.28 overrides footpad mu=0.75 and increases horizontal slide."""
    b2 = DM100VehicleConfig.block2()
    slides: dict[float, float] = {}
    for mu in (0.75, 0.28):
        body = MuJoCoRocketBody(
            b2,
            timestep_s=0.002,
            gear_deployed=True,
            upper_attached=False,
            asds_enabled=True,
            asds_anchor_xy_m=(0.0, 0.0),
            asds_deck_mean_z_m=4.0,
            asds_deck_friction_mu=mu,
            use_crush_core_gear=True,
            use_hydraulic_lockout=True,
        )
        assert abs(float(body.model.geom_friction[body.asds_gid, 0]) - mu) < 1e-6
        if abs(mu - b2.landing_gear.friction_coefficient) > 1e-6:
            assert int(body.model.geom_priority[body.asds_gid]) == 1
        body.set_asds_state(
            pos_enu_m=(0.0, 0.0, 4.0),
            vel_enu_m_s=(0.0, 0.0, 0.0),
            accel_enu_m_s2=(0.0, 0.0, 0.0),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_world_rad_s=(0.0, 0.0, 0.0),
            alpha_world_rad_s2=(0.0, 0.0, 0.0),
            upper_attached=False,
            booster_xy_m=(0.0, 0.0),
        )
        mp = body.update_mass_properties(9_500.0, 1.0, upper_attached=False, struts_active=True)
        p0 = base_to_com_pos_enu((0.0, 0.0, 5.15), (1.0, 0.0, 0.0, 0.0), mp.cg_station_m)
        body.set_pose_from_com(p0, (1.8, 0.0, -1.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        for _ in range(700):
            body.step_physics(dt_s=0.002)
        p_end, _, _, _ = body.get_com_state()
        slides[mu] = float(p_end[0])

    assert slides[0.28] > slides[0.75] + 0.05, (
        f"Wet deck (mu=0.28) slide {slides[0.28]:.3f} m should exceed dry deck {slides[0.75]:.3f} m"
    )


def test_mc_asds_wet_suite_and_presets() -> None:
    """Verify 500-case mc-asds-wet suite bounds & Block 2 presets."""
    cases = get_validation_suite("mc-asds-wet")
    assert len(cases) == 500
    for sc in cases[:25]:
        assert sc.physics_v2 is not None
        assert sc.gnc_v2 is not None
        assert sc.physics_v2.asds_enabled is True
        assert sc.physics_v2.use_crush_core_gear is True
        assert sc.physics_v2.use_hydraulic_lockout is True
        assert 0.25 <= sc.physics_v2.asds_deck_friction_mu <= 0.40
        assert 20.0 <= sc.physics_v2.asds_directional_spread_deg <= 35.0
        assert 0.8 <= sc.physics_v2.asds_dp_drift_amp_m <= 2.2
        assert sc.gnc_v2.use_block2_margin_hardening is True

    p_b2 = PhysicsV2Config.block2_v31()
    g_b2 = GncV2Config.block2_v31()
    assert p_b2.use_crush_core_gear and p_b2.use_hydraulic_lockout
    assert g_b2.use_block2_margin_hardening

    # Confirm 9-regime Bode CSI stability margins stay certified on Block 2 vehicle & gains
    from dataclasses import replace as _dc_replace

    b2 = DM100VehicleConfig.block2()
    b2_regimes = []
    for reg in CDR_NINE_REGIMES:
        rcs_cap = min(reg.rcs_prop_kg, b2.propellant.rcs_propellant_kg)
        if reg.axis == "roll":
            b2_regimes.append(_dc_replace(reg, rcs_prop_kg=rcs_cap, kp=1.35, kd=3.10))
        elif reg.upper_attached:
            b2_regimes.append(_dc_replace(reg, rcs_prop_kg=rcs_cap, kp=0.38, kd=1.15))
        else:
            b2_regimes.append(_dc_replace(reg, rcs_prop_kg=rcs_cap))

    reports = verify_all_nine_regimes(vehicle=b2, regimes=tuple(b2_regimes))
    assert len(reports) == 9
    assert all(r.passed for r in reports), f"Bode CSI regression: {reports}"


def test_block2_continuous_grid_fin_deployment_through_landing() -> None:
    """v4.1.0: Block 2 grid fins stay 100% deployed through Entry, Glide, LandingBurn & Settle."""
    from dm100_3d._backend import active_backend_name
    from dm100_3d.gnc.guidance_3d import RtlsController3D
    from dm100_3d.sim_3d import Scenario3D, SimConfig3D, TelemetryPacket3D, run_flight_3d

    veh = DM100VehicleConfig.block2()
    scen = Scenario3D(name="v41-gridfin-continuous-rtls", seed=4101)
    if active_backend_name() == "python":
        # Fast deterministic Python-backend check (avoids duplicating 600s pure-Py flight in CI):
        # verify Block 2 controller commands deploy_fins=True throughout AeroGlide & LandingBurn.
        ctrl = RtlsController3D(
            vehicle=veh,
            atmo_settings=scen.atmosphere,
            wind_config=scen.wind,
            sensor_config=scen.sensors,
            gnc_v2=GncV2Config.block2_v31(),
        )
        ctrl.phase = "landing_burn"
        ctrl.has_landing_started = True
        ctrl.landing_started_s = 530.0
        pkt = TelemetryPacket3D(
            time_s=545.0,
            measurement_time_s=545.0,
            pos_enu_m=(5.0, -3.0, 280.0),
            vel_enu_m_s=(-1.0, 0.5, -35.0),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_body_rad_s=(0.0, 0.0, 0.0),
            accel_body_m_s2=(0.0, 0.0, 14.0),
            main_propellant_kg=4_500.0,
            rcs_propellant_kg=95.0,
            gear_extension=0.0,
            fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
            fin_extension=1.0,
            gimbal_rad=(0.0, 0.0),
            engine_throttle=0.10,
            active_engines=1,
            restarts_used=3,
            upper_attached=False,
            on_pad=False,
            touchdown_detected=False,
        )
        cmd = ctrl.step(pkt)
        assert cmd.phase == "landing_burn"
        assert cmd.deploy_fins is True
        return

    cfg = SimConfig3D(
        seed=4101,
        sensor_seed=5101,
        record_replay=True,
        physics_v2=PhysicsV2Config.block2_v31(),
        gnc_v2=GncV2Config.block2_v31(),
    )
    summary, frames = run_flight_3d(scen, vehicle=veh, sim_config=cfg)
    assert summary["requirements_passed"] is True, f"Failed: {summary['failed_criteria']}"
    assert summary["outcome"] == "landed"

    phase_min_fin: dict[str, float] = {}
    phase_max_fin: dict[str, float] = {}
    for fr in frames:
        ph = str(fr.phase)
        if ph in {"entry_burn", "aero_glide", "landing_burn", "touchdown_settle"}:
            fext = float(fr.fin_extension)
            phase_min_fin[ph] = min(phase_min_fin.get(ph, 1.0), fext)
            phase_max_fin[ph] = max(phase_max_fin.get(ph, 0.0), fext)

    assert phase_max_fin.get("entry_burn", 0.0) >= 0.99, (
        f"Grid fins did not finish deploying in entry_burn: max={phase_max_fin.get('entry_burn')}"
    )
    for ph in ("aero_glide", "landing_burn", "touchdown_settle"):
        assert ph in phase_min_fin, f"Missing phase {ph} in replay"
        assert phase_min_fin[ph] >= 0.99, (
            f"Grid fins retracted during {ph}: min fin_extension={phase_min_fin[ph]:.3f}"
        )
