"""Tests for sloped-pad 24-wedge collar, radar rate alignment, and Env v2.2 additive strata."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from dm100_3d.config import DM100VehicleConfig
from dm100_3d.physics.sensors_v2 import SensorSuiteV2, SensorV2Settings
from dm100_3d.plant_mujoco import MuJoCoRocketBody
from dm100_3d.validation_suites import (
    build_go_cert_v22_cape_polar_asds_200_suite,
    build_go_cert_v22_corridor_ext_400_suite,
    build_go_cert_v22_vsfb_asds_1000_suite,
    get_validation_suite,
)


def test_sloped_pad_collar_zero_void_zero_phantom_floor_single_stiffness() -> None:
    veh = DM100VehicleConfig.dm100_r_v100()
    body = MuJoCoRocketBody(
        veh,
        timestep_s=0.002,
        gear_deployed=True,
        upper_attached=False,
        sloped_pad_enabled=True,
        pad_slope_deg=2.5,
        pad_slope_azimuth_deg=0.0,
        pad_radius_m=15.0,
    )
    assert len(body.sloped_pad_collar_gids) == 24
    # World-space vertex check: zero intrusion inside r < 15.0 m and top face strictly at z = 0.0
    m = body.model
    for cgid in body.sloped_pad_collar_gids:
        mid = int(m.geom_dataid[cgid])
        vadr = int(m.mesh_vertadr[mid])
        vnum = int(m.mesh_vertnum[mid])
        gpos = body.data.geom_xpos[cgid]
        gmat = body.data.geom_xmat[cgid].reshape(3, 3)
        for vi in range(vadr, vadr + vnum):
            wv = gpos + gmat @ m.mesh_vert[vi]
            assert math.hypot(float(wv[0]), float(wv[1])) >= 15.0 - 1e-4
            assert float(wv[2]) <= 1e-5

    # Partition check: r < 21 m -> pad+collar ON, plane OFF; r >= 21 m -> plane ON, pad+collar OFF
    body.update_ground_surface(upper_attached=False, pos_xy_m=(12.0, 0.0))
    assert int(m.geom_contype[body.ground_gid]) == 8
    assert int(m.geom_contype[body.sloped_pad_gid]) == 1
    assert all(int(m.geom_contype[g]) == 1 for g in body.sloped_pad_collar_gids)

    body.update_ground_surface(upper_attached=False, pos_xy_m=(25.0, 0.0))
    assert int(m.geom_contype[body.ground_gid]) == 1
    assert int(m.geom_contype[body.sloped_pad_gid]) == 8
    assert all(int(m.geom_contype[g]) == 8 for g in body.sloped_pad_collar_gids)

    # Downhill edge-straddle drop test at r = 11 m: inner feet go below z=0 onto sloped pad,
    # outer feet stand on z=0 collar, zero hull collision, zero ground_plane contact.
    n_pad = body.pad_normal_enu
    ux, uy = float(n_pad[0]), float(n_pad[1])
    um = math.hypot(ux, uy)
    ux, uy = ux / um, uy / um
    rx, ry = 11.0 * ux, 11.0 * uy
    body.model.opt.gravity[2] = -9.80665
    body.update_ground_surface(upper_attached=False, pos_xy_m=(rx, ry))
    mp = body.update_mass_properties(
        total_mass_kg=10_000.0, gear_extension=1.0, upper_attached=False
    )
    body.set_pose_from_com(
        pos_com_enu_m=(rx, ry, mp.cg_station_m + 3.5),
        vel_com_enu_m_s=(0.0, 0.0, -0.8),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        omega_body_rad_s=(0.0, 0.0, 0.0),
    )
    collar_set = set(body.sloped_pad_collar_gids)
    touched_sloped = touched_collar = touched_plane = hull_coll = False
    min_foot_z = 1e9
    for _ in range(1500):
        body.update_ground_surface(upper_attached=False, pos_xy_m=(rx, ry))
        mujoco.mj_step(body.model, body.data)
        for ci in range(int(body.data.ncon)):
            g1, g2 = int(body.data.contact[ci].geom1), int(body.data.contact[ci].geom2)
            if g1 == body.sloped_pad_gid or g2 == body.sloped_pad_gid:
                touched_sloped = True
            if g1 in collar_set or g2 in collar_set:
                touched_collar = True
            if g1 == body.ground_gid or g2 == body.ground_gid:
                touched_plane = True
            if g1 in body.hull_gids or g2 in body.hull_gids:
                hull_coll = True
        for bid in body.leg_bids:
            min_foot_z = min(min_foot_z, float(body.data.xpos[bid, 2]))
    assert touched_sloped and touched_collar and (not touched_plane) and (not hull_coll)
    assert min_foot_z < -0.20


def test_slant_radar_range_rate_uses_flat_normal_outside_pad_radius() -> None:
    s = SensorV2Settings(pad_radius_m=15.0, radar_sigma_m=0.0, radar_alt_noise_scale=0.0)
    suite = SensorSuiteV2(sensor_seed=12345, settings=s)
    # Upright rocket at x = 25 m (outside r = 15 m pad), moving purely horizontally vx = +10 m/s
    # Over flat z = 0 terrain outside r = 15 m, true range_rate must be 0.0 (not tilted pad!).
    pad_n = np.array([math.sin(math.radians(2.5)), 0.0, math.cos(math.radians(2.5))])
    sample = suite.sample_50hz(
        time_s=500.0,
        pos_com_enu_m=np.array([25.0, 0.0, 50.0]),
        vel_com_enu_m_s=np.array([10.0, 0.0, 0.0]),
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        rot_wb=np.eye(3),
        cg_station_m=10.0,
        dynamic_pressure_pa=100.0,
        heat_flux_w_m2=0.0,
        thrust_n=100_000.0,
        upper_attached=False,
        on_pad=False,
        pad_normal_enu=pad_n,
        sloped_pad_enabled=True,
        true_fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
        true_main_prop_kg=1000.0,
        true_chamber_ratios_7=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        dt_ctrl_s=0.02,
    )
    assert sample["radar_alt_valid"]
    assert abs(float(sample["radar_range_rate_m_s"])) < 1e-9


def test_additive_v22_vsfb_asds_and_corridor_ext_suites() -> None:
    vsfb = build_go_cert_v22_vsfb_asds_1000_suite(seed_offset=605000)
    corr = build_go_cert_v22_corridor_ext_400_suite(seed_offset=605000)
    assert len(vsfb) == 1000 and len(corr) == 400
    assert len(get_validation_suite("go-cert-v22-vsfb-asds-1000")) == 1000
    assert len(get_validation_suite("go-cert-v22-corridor-ext-400")) == 400
    for sc in vsfb:
        assert abs(sc.atmosphere.latitude_deg - 34.7) < 1e-6
        assert sc.physics_v2 is not None
        assert 133.0 <= sc.physics_v2.launch_azimuth_deg <= 160.0
        assert 8.5 <= sc.physics_v2.asds_tp_s <= 13.5
    for sc in corr[:200]:
        assert abs(sc.atmosphere.latitude_deg - 34.7) < 1e-6
        assert sc.physics_v2 is not None and 133.0 <= sc.physics_v2.launch_azimuth_deg <= 160.0
    for sc in corr[200:]:
        assert abs(sc.atmosphere.latitude_deg - 28.5) < 1e-6
        assert sc.physics_v2 is not None and 170.0 <= sc.physics_v2.launch_azimuth_deg <= 185.0

    cape_asds = build_go_cert_v22_cape_polar_asds_200_suite(seed_offset=605000)
    assert len(cape_asds) == 200
    assert len(get_validation_suite("go-cert-v22-cape-polar-asds-200")) == 200
    for sc in cape_asds:
        assert abs(sc.atmosphere.latitude_deg - 28.5) < 1e-6
        assert sc.physics_v2 is not None
        assert sc.physics_v2.asds_enabled is True
        assert 170.0 <= sc.physics_v2.launch_azimuth_deg <= 185.0


def test_auditor_strict_pure_landing_classification() -> None:
    import sys
    from pathlib import Path

    scripts_kg = str(Path(__file__).resolve().parents[1] / "scripts" / "kaggle")
    if scripts_kg not in sys.path:
        sys.path.insert(0, scripts_kg)
    import compare_versions_v21 as cv

    # Mixed ascent + touchdown must NOT count as pure landing
    mixed = {"fc": ["touchdown", "fts_corridor"], "outcome": "landed"}
    assert cv.is_landing_any_fail(mixed) is True
    assert cv.is_pure_landing_fail(mixed) is False

    # Pure touchdown and structural/leg contact failures MUST count as pure landing
    pure_td = {"fc": ["touchdown"], "outcome": "landed"}
    pure_leg = {"fc": ["contact_load_g", "leg_stroke"], "outcome": "landed"}
    assert cv.is_pure_landing_fail(pure_td) is True
    assert cv.is_pure_landing_fail(pure_leg) is True

    # Pure ascent/transient failure must NOT count as landing
    pure_asc = {"fc": ["fts_corridor"], "outcome": "landed"}
    assert cv.is_landing_any_fail(pure_asc) is False
    assert cv.is_pure_landing_fail(pure_asc) is False
