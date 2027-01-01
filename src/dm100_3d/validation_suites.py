"""Deterministic 3D 6DOF validation suites (edge-3d, holdout-3d, full-3d) for Kaggle offload.

Covers the full 3D operating envelope:
  - East/West/North/South winds (+/-8 m/s ground, +/-20 m/s aloft)
  - 3D directional wind shear (orthogonal & opposing X/Y altitude profiles)
  - 3D directional gusts (ascent Max-Q, entry burn, aero glide, terminal landing)
  - External 3D roll torque disturbances (in coast & glide)
  - Hidden mass/thrust/drag/density/inertia dispersions
  - Equator (max Coriolis) and South Pole (zero Earth rotation boost)
  - Noisy 15-State MEKF + gyro/accel bias + delays + packet dropouts
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from math import cos, pi, radians, sin
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from dm100_3d.config import (
    DM100R_V60_ASDS_ANCHOR_XY_M,
    G0,
    GncV2Config,
    PhysicsV2Config,
)
from dm100_3d.gnc.mekf import SensorConfig3D
from dm100_3d.physics import Atmosphere3DSettings, Wind3DConfig
from dm100_3d.sim_3d import Disturbances3D, Scenario3D


def _prof(
    ground: float, aloft: float, err: float = 0.0
) -> tuple[
    tuple[tuple[float, float], ...],
    tuple[tuple[float, float], ...],
]:
    actual = ((0.0, ground), (50.0, ground), (10_000.0, aloft), (100_000.0, aloft))
    fc_g = max(-8.0, min(8.0, ground + err))
    fc_a = max(-20.0, min(20.0, aloft + err))
    forecast = ((0.0, fc_g), (50.0, fc_g), (10_000.0, fc_a), (100_000.0, fc_a))
    return actual, forecast


def _prof_unclipped(
    ground: float, aloft: float, err: float = 0.0
) -> tuple[
    tuple[tuple[float, float], ...],
    tuple[tuple[float, float], ...],
]:
    """Unclipped actual & forecast wind profile for untruncated Normal M4 campaigns."""
    actual = ((0.0, ground), (50.0, ground), (10_000.0, aloft), (100_000.0, aloft))
    forecast = (
        (0.0, ground + err),
        (50.0, ground + err),
        (10_000.0, aloft + err),
        (100_000.0, aloft + err),
    )
    return actual, forecast


def build_edge_3d_suite() -> list[Scenario3D]:
    """32 adversarial 3D boundary & combined worst-corner scenarios."""
    cases: list[Scenario3D] = []

    def add(
        name: str,
        *,
        gx: float = 0.0,
        ax: float = 0.0,
        ex: float = 0.0,
        gy: float = 0.0,
        ay: float = 0.0,
        ey: float = 0.0,
        wz: float = 0.0,
        gust_amp: float = 0.0,
        gust_az: float = 0.0,
        gust_start: float = 280.0,
        gust_alt: float = 8_000.0,
        lat: float = 37.0,
        rho_scale: float = 1.0,
        temp_k: float = 288.15,
        press_pa: float = 101_325.0,
        thrust_scale: float = 1.0,
        drag_scale: float = 1.0,
        mass_scale: float = 1.0,
        inertia_scale: float = 1.0,
        engine_lag: float = 0.0,
        roll_nm: float = 0.0,
        roll_start: float = 320.0,
        sensors: SensorConfig3D | None = None,
        seed: int = 378,
    ) -> None:
        wx_a, wx_f = _prof(gx, ax, ex)
        wy_a, wy_f = _prof(gy, ay, ey)
        cases.append(
            Scenario3D(
                name=name,
                atmosphere=Atmosphere3DSettings(
                    sea_level_temperature_k=temp_k,
                    sea_level_pressure_pa=press_pa,
                    latitude_deg=lat,
                    coriolis_enabled=True,
                    density_scale=rho_scale,
                ),
                wind=Wind3DConfig(
                    wind_x_profile=wx_a,
                    wind_y_profile=wy_a,
                    wind_z_profile=((0.0, wz), (100_000.0, wz)),
                    forecast_wind_x_profile=wx_f,
                    forecast_wind_y_profile=wy_f,
                    gust_amplitude_m_s=gust_amp,
                    gust_azimuth_rad=gust_az,
                    gust_start_s=gust_start,
                    gust_duration_s=100.0,
                    gust_altitude_center_m=gust_alt,
                    gust_altitude_half_width_m=4_000.0,
                ),
                disturbances=Disturbances3D(
                    thrust_scale=thrust_scale,
                    drag_scale=drag_scale,
                    initial_mass_scale=mass_scale,
                    inertia_scale=inertia_scale,
                    engine_lag_s=engine_lag,
                    roll_disturbance_torque_nm=roll_nm,
                    roll_disturbance_start_s=roll_start,
                    roll_disturbance_duration_s=4.5,
                ),
                sensors=sensors or SensorConfig3D(),
                seed=seed,
            )
        )

    nom_imu = SensorConfig3D(
        position_noise_m=0.5,
        velocity_noise_m_s=0.15,
        attitude_noise_deg=0.05,
        gyro_noise_deg_s=0.05,
        gyro_bias_deg_s=(0.02, -0.02, 0.02),
        dropout_rate=0.05,
    )
    harsh_imu = SensorConfig3D(
        position_noise_m=1.0,
        velocity_noise_m_s=0.25,
        attitude_noise_deg=0.08,
        gyro_noise_deg_s=0.06,
        gyro_bias_deg_s=(0.03, -0.03, 0.03),
        dropout_rate=0.08,
        observation_delay_steps=1,
        action_delay_steps=1,
    )

    # Hero & cardinal wind axes
    add("edge3d-01-calm-nominal")
    add("edge3d-02-max-east-wind", gx=8.0, ax=18.0)
    add("edge3d-03-max-west-wind", gx=-8.0, ax=-18.0)
    add("edge3d-04-max-north-crosswind", gy=8.0, ay=18.0)
    add("edge3d-05-max-south-crosswind", gy=-8.0, ay=-18.0)
    add("edge3d-06-diagonal-ne-wind", gx=6.0, ax=14.0, gy=6.0, ay=14.0)
    add("edge3d-07-diagonal-sw-wind", gx=-6.0, ax=-14.0, gy=-6.0, ay=-14.0)

    # 3D directional wind shears
    add("edge3d-08-shear-east-to-north", gx=7.0, ax=-12.0, gy=-6.0, ay=16.0)
    add("edge3d-09-shear-west-to-south", gx=-7.0, ax=12.0, gy=6.0, ay=-16.0)
    add("edge3d-10-opposing-cross-shear", gx=6.0, ax=-16.0, gy=-7.0, ay=16.0, ex=1.5, ey=-1.5)
    add("edge3d-11-updraft-crosswind", gx=4.0, ax=10.0, gy=5.0, ay=12.0, wz=2.5, ex=1.5, ey=1.5)
    add(
        "edge3d-12-downdraft-crosswind",
        gx=-4.0,
        ax=-10.0,
        gy=-5.0,
        ay=-12.0,
        wz=-2.5,
        ex=-1.5,
        ey=-1.5,
    )

    # 3D directional gusts across flight phases
    add(
        "edge3d-13-gust-ascent-maxq",
        gx=4.0,
        ax=10.0,
        gy=4.0,
        ay=10.0,
        gust_amp=4.5,
        gust_az=0.8,
        gust_start=30.0,
        gust_alt=10_000.0,
    )
    add(
        "edge3d-14-gust-entry-burn",
        gx=-4.0,
        ax=-12.0,
        gy=4.0,
        ay=12.0,
        gust_amp=4.5,
        gust_az=1.3,
        gust_start=390.0,
        gust_alt=22_000.0,
    )
    add(
        "edge3d-15-gust-aero-glide",
        gx=5.0,
        ax=12.0,
        gy=-5.0,
        ay=-12.0,
        gust_amp=4.5,
        gust_az=2.1,
        gust_start=450.0,
        gust_alt=8_000.0,
    )
    add(
        "edge3d-16-gust-terminal-pad",
        gx=-4.0,
        ax=-10.0,
        gy=4.0,
        ay=10.0,
        gust_amp=3.5,
        gust_az=1.57,
        gust_start=510.0,
        gust_alt=1_500.0,
    )

    # Roll disturbances (vacuum coast + high-q glide)
    add("edge3d-17-roll-pulse-coast-pos", roll_nm=2_500.0, roll_start=320.0)
    add("edge3d-18-roll-pulse-coast-neg", roll_nm=-2_500.0, roll_start=320.0)
    add("edge3d-19-roll-pulse-glide-pos", gy=5.0, ay=12.0, roll_nm=2_500.0, roll_start=465.0)
    add("edge3d-20-roll-pulse-glide-neg", gy=-5.0, ay=-12.0, roll_nm=-2_500.0, roll_start=465.0)

    # Propulsion, mass, drag, density, and latitude extremes
    add(
        "edge3d-21-heavy-low-thrust",
        mass_scale=1.008,
        thrust_scale=0.975,
        rho_scale=1.06,
        gy=4.0,
        ay=10.0,
    )
    add(
        "edge3d-22-light-high-thrust",
        mass_scale=0.992,
        thrust_scale=1.025,
        rho_scale=0.94,
        gy=-4.0,
        ay=-10.0,
    )
    add(
        "edge3d-23-maxq-cold-dense",
        temp_k=273.15,
        press_pa=104_500.0,
        rho_scale=1.08,
        drag_scale=0.90,
        gx=5.0,
        ax=14.0,
    )
    add(
        "edge3d-24-thin-hot-low-drag",
        temp_k=308.15,
        press_pa=96_000.0,
        rho_scale=0.92,
        drag_scale=0.88,
        gy=5.0,
        ay=12.0,
    )
    add("edge3d-25-equator-coriolis", lat=0.0, gx=5.0, ax=12.0, gy=5.0, ay=12.0)
    add("edge3d-26-south-pole-zero-rot", lat=-89.0, gx=-4.0, ax=-10.0, gy=4.0, ay=10.0)

    # Sensor noise, bias, dropout, and combined 3D nightmares
    add(
        "edge3d-27-noisy-mekf-dropouts",
        gx=4.0,
        ax=10.0,
        gy=-4.0,
        ay=-10.0,
        sensors=nom_imu,
        seed=401,
    )
    add(
        "edge3d-28-harsh-imu-delays",
        gx=-4.0,
        ax=-10.0,
        gy=4.0,
        ay=10.0,
        engine_lag=0.04,
        sensors=harsh_imu,
        seed=402,
    )
    add(
        "edge3d-29-combined-crosswind-roll-imu",
        gx=5.0,
        ax=12.0,
        ex=-1.0,
        gy=-4.0,
        ay=10.0,
        ey=1.0,
        gust_amp=3.0,
        gust_az=1.1,
        gust_start=280.0,
        rho_scale=1.03,
        thrust_scale=0.99,
        drag_scale=1.04,
        roll_nm=2_500.0,
        sensors=nom_imu,
        seed=403,
    )
    add(
        "edge3d-30-combined-heavy-shear-nightmare",
        gx=-6.0,
        ax=14.0,
        ex=1.2,
        gy=6.0,
        ay=-14.0,
        ey=-1.2,
        mass_scale=1.006,
        thrust_scale=0.98,
        inertia_scale=1.02,
        rho_scale=1.04,
        roll_nm=-2_000.0,
        sensors=nom_imu,
        seed=404,
    )
    add(
        "edge3d-31-combined-light-thin-nightmare",
        gx=6.0,
        ax=-14.0,
        ex=-1.2,
        gy=-6.0,
        ay=14.0,
        ey=1.2,
        mass_scale=0.994,
        thrust_scale=1.02,
        drag_scale=0.90,
        rho_scale=0.95,
        roll_nm=2_000.0,
        sensors=nom_imu,
        seed=405,
    )
    add(
        "edge3d-32-combined-pole-gust-roll",
        lat=-75.0,
        gx=5.0,
        ax=12.0,
        gy=-5.0,
        ay=-12.0,
        gust_amp=3.5,
        gust_az=2.4,
        gust_start=440.0,
        gust_alt=7_000.0,
        roll_nm=-2_200.0,
        roll_start=310.0,
        sensors=nom_imu,
        seed=406,
    )
    return cases


def build_holdout_3d_suite(count: int = 64, *, root_seed: int = 378) -> list[Scenario3D]:
    """Deterministic seeded 3D Monte Carlo holdout suite."""
    rng = np.random.default_rng(root_seed + 9_000)
    cases: list[Scenario3D] = []
    for idx in range(count):
        gx = float(rng.uniform(-6.5, 6.5))
        ax = float(rng.uniform(-16.0, 16.0))
        ex = float(rng.uniform(-1.5, 1.5))
        gy = float(rng.uniform(-6.5, 6.5))
        ay = float(rng.uniform(-16.0, 16.0))
        ey = float(rng.uniform(-1.5, 1.5))
        wz = float(rng.uniform(-2.0, 2.0))
        wx_a, wx_f = _prof(gx, ax, ex)
        wy_a, wy_f = _prof(gy, ay, ey)

        use_imu = idx % 2 == 1
        sensors = (
            SensorConfig3D(
                position_noise_m=float(rng.uniform(0.2, 0.8)),
                velocity_noise_m_s=float(rng.uniform(0.05, 0.22)),
                attitude_noise_deg=float(rng.uniform(0.02, 0.06)),
                gyro_noise_deg_s=float(rng.uniform(0.02, 0.05)),
                gyro_bias_deg_s=(
                    float(rng.uniform(-0.025, 0.025)),
                    float(rng.uniform(-0.025, 0.025)),
                    float(rng.uniform(-0.025, 0.025)),
                ),
                dropout_rate=float(rng.uniform(0.0, 0.06)),
                observation_delay_steps=int(rng.integers(0, 2)),
            )
            if use_imu
            else SensorConfig3D()
        )
        cases.append(
            Scenario3D(
                name=f"holdout3d-{idx + 1:03d}",
                atmosphere=Atmosphere3DSettings(
                    sea_level_temperature_k=float(rng.uniform(276.0, 305.0)),
                    sea_level_pressure_pa=float(rng.uniform(97_000.0, 104_000.0)),
                    latitude_deg=float(rng.uniform(-75.0, 75.0)),
                    coriolis_enabled=True,
                    density_scale=float(rng.uniform(0.94, 1.06)),
                ),
                wind=Wind3DConfig(
                    wind_x_profile=wx_a,
                    wind_y_profile=wy_a,
                    wind_z_profile=((0.0, wz), (100_000.0, wz)),
                    forecast_wind_x_profile=wx_f,
                    forecast_wind_y_profile=wy_f,
                    gust_amplitude_m_s=float(rng.uniform(0.0, 4.0)),
                    gust_azimuth_rad=float(rng.uniform(0.0, 2.0 * pi)),
                    gust_start_s=float(rng.uniform(25.0, 480.0)),
                    gust_duration_s=90.0,
                    gust_altitude_center_m=float(rng.uniform(2_000.0, 20_000.0)),
                ),
                disturbances=Disturbances3D(
                    thrust_scale=float(rng.uniform(0.98, 1.02)),
                    drag_scale=float(rng.uniform(0.90, 1.10)),
                    initial_mass_scale=float(rng.uniform(0.993, 1.007)),
                    inertia_scale=float(rng.uniform(0.98, 1.02)),
                    engine_lag_s=float(rng.uniform(0.0, 0.03)),
                    roll_disturbance_torque_nm=float(rng.uniform(-2_200.0, 2_200.0))
                    if (idx % 3 == 0)
                    else 0.0,
                    roll_disturbance_start_s=float(rng.uniform(260.0, 460.0)),
                    roll_disturbance_duration_s=4.0,
                ),
                sensors=sensors,
                seed=root_seed + 1_000 + idx,
            )
        )
    return cases


def build_edge_v2_suite() -> list[Scenario3D]:
    """48-case Tier-2 v2 boundary & fault suite: 32 v1 edge cases + 16 v2 extreme/fault cases."""
    cases = build_edge_3d_suite()
    base_v2 = PhysicsV2Config.full_v2()

    nom_imu = SensorConfig3D(
        position_noise_m=0.5,
        velocity_noise_m_s=0.15,
        attitude_noise_deg=0.05,
        gyro_noise_deg_s=0.05,
        gyro_bias_deg_s=(0.02, -0.02, 0.02),
        dropout_rate=0.05,
    )
    harsh_imu = SensorConfig3D(
        position_noise_m=1.0,
        velocity_noise_m_s=0.25,
        attitude_noise_deg=0.08,
        gyro_noise_deg_s=0.06,
        gyro_bias_deg_s=(0.03, -0.03, 0.03),
        dropout_rate=0.08,
        observation_delay_steps=1,
        action_delay_steps=1,
    )

    def add_v2(
        name: str,
        *,
        gx: float = 0.0,
        ax: float = 0.0,
        ex: float = 0.0,
        gy: float = 0.0,
        ay: float = 0.0,
        ey: float = 0.0,
        lat: float = 37.0,
        rho_scale: float = 1.0,
        temp_k: float = 288.15,
        press_pa: float = 101_325.0,
        thrust_scale: float = 1.0,
        drag_scale: float = 1.0,
        sensors: SensorConfig3D | None = None,
        seed: int = 500,
        expected_mission_mode: str = "RTLS",
        **pv2_overrides: object,
    ) -> None:
        wx_a, wx_f = _prof(gx, ax, ex)
        wy_a, wy_f = _prof(gy, ay, ey)
        pv2 = replace(base_v2, **pv2_overrides)  # type: ignore[arg-type]
        cases.append(
            Scenario3D(
                name=name,
                atmosphere=Atmosphere3DSettings(
                    sea_level_temperature_k=temp_k,
                    sea_level_pressure_pa=press_pa,
                    latitude_deg=lat,
                    coriolis_enabled=True,
                    density_scale=rho_scale,
                ),
                wind=Wind3DConfig(
                    wind_x_profile=wx_a,
                    wind_y_profile=wy_a,
                    wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                    forecast_wind_x_profile=wx_f,
                    forecast_wind_y_profile=wy_f,
                ),
                disturbances=Disturbances3D(
                    thrust_scale=thrust_scale,
                    drag_scale=drag_scale,
                ),
                sensors=sensors or nom_imu,
                seed=seed,
                physics_v2=pv2,
                expected_mission_mode=expected_mission_mode,
            )
        )

    # 8 extreme v2 environment/structure/sensor/pole cases
    add_v2(
        "edgev2-33-flex-minus10-maxq",
        gx=5.0,
        ax=14.0,
        gy=4.0,
        ay=10.0,
        temp_k=275.15,
        press_pa=104_000.0,
        rho_scale=1.06,
        flex_freq_mode1_scale=0.90,
        flex_freq_mode2_scale=0.90,
        seed=501,
    )
    add_v2(
        "edgev2-34-flex-plus10-dryden",
        gx=-5.0,
        ax=12.0,
        gy=5.0,
        ay=-12.0,
        flex_freq_mode1_scale=1.10,
        flex_freq_mode2_scale=1.10,
        dryden_sigma_m_s=2.5,
        seed=502,
    )
    add_v2(
        "edgev2-35-srp-max-shield-buffet",
        temp_k=305.15,
        press_pa=97_000.0,
        rho_scale=0.94,
        drag_scale=0.90,
        gy=5.0,
        ay=12.0,
        srp_shield_scale=1.15,
        srp_cm_rms_peak=0.0075,
        seed=503,
    )
    add_v2(
        "edgev2-36-blackout-30s-harsh",
        gx=4.0,
        ax=10.0,
        gy=5.0,
        ay=12.0,
        sensors=harsh_imu,
        gps_blackout_duration_s=30.0,
        seed=504,
    )
    add_v2(
        "edgev2-37-sloped-pad-2p5-east",
        gx=6.0,
        ax=14.0,
        pad_slope_deg=2.5,
        pad_slope_azimuth_deg=0.0,
        seed=505,
    )
    add_v2(
        "edgev2-38-sloped-pad-2p5-diag-legs",
        gx=-5.0,
        ax=-12.0,
        gy=5.0,
        ay=12.0,
        pad_slope_deg=2.5,
        pad_slope_azimuth_deg=135.0,
        leg_stiffness_scale_4=(0.95, 1.05, 0.96, 1.04),
        seed=506,
    )
    # CDR §2.6: mean 18 m/s jet reflected in forecast profile + 2.0 m/s unforecast residual +
    # 2.5 m/s continuous Dryden turbulence (20.0 m/s total true jet-stream peak at 10.5 km).
    wx39_a = ((0.0, 5.0), (5_000.0, 8.0), (10_500.0, 19.0), (16_000.0, 10.0), (100_000.0, 4.0))
    wx39_f = ((0.0, 5.0), (5_000.0, 8.0), (10_500.0, 19.0), (16_000.0, 10.0), (100_000.0, 4.0))
    wy39_a = ((0.0, -5.0), (5_000.0, -8.0), (10_500.0, 5.6), (16_000.0, -10.0), (100_000.0, -4.0))
    wy39_f = ((0.0, -5.0), (5_000.0, -8.0), (10_500.0, 5.6), (16_000.0, -10.0), (100_000.0, -4.0))
    cases.append(
        Scenario3D(
            name="edgev2-39-severe-dryden-jet-shear",
            atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
            wind=Wind3DConfig(
                wind_x_profile=wx39_a,
                wind_y_profile=wy39_a,
                wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                forecast_wind_x_profile=wx39_f,
                forecast_wind_y_profile=wy39_f,
            ),
            disturbances=Disturbances3D(),
            sensors=nom_imu,
            seed=507,
            physics_v2=replace(
                base_v2,
                dryden_sigma_m_s=2.5,
                jet_shear_peak_m_s=2.0,
                jet_shear_azimuth_deg=60.0,
            ),
            expected_mission_mode="RTLS",
        )
    )
    add_v2(
        "edgev2-40-north-pole-89deg-j2",
        lat=89.0,
        gx=4.0,
        ax=10.0,
        gy=-4.0,
        ay=-10.0,
        pad_slope_deg=1.5,
        pad_slope_azimuth_deg=45.0,
        seed=508,
    )

    # 4 Engine-Out FDIR cases (early Abort, late RTLS, entry burn, landing burn)
    add_v2(
        "edgev2-41-eo-ascent-early-abort",
        gx=3.0,
        ax=8.0,
        engine_out_index=1,
        engine_out_time_s=35.0,
        engine_out_spindown_tau_s=0.25,
        expected_mission_mode="DOWNRANGE_SPLASHDOWN_ABORT",
        seed=509,
    )
    add_v2(
        "edgev2-42-eo-ascent-late-rtls",
        gx=4.0,
        ax=10.0,
        gy=-3.0,
        ay=-8.0,
        engine_out_index=2,
        engine_out_time_s=92.0,
        engine_out_spindown_tau_s=0.25,
        expected_mission_mode="RTLS",
        seed=510,
    )
    add_v2(
        "edgev2-43-eo-entry-burn",
        gx=-4.0,
        ax=-10.0,
        gy=4.0,
        ay=10.0,
        engine_out_index=1,
        engine_out_phase="entry_burn",
        engine_out_phase_elapsed_s=4.0,
        engine_out_spindown_tau_s=0.25,
        seed=511,
    )
    add_v2(
        "edgev2-44-eo-landing-burn",
        gx=4.0,
        ax=10.0,
        gy=4.0,
        ay=10.0,
        engine_out_index=1,
        engine_out_phase="landing_burn",
        engine_out_phase_elapsed_s=1.0,
        engine_out_spindown_tau_s=0.25,
        seed=512,
    )

    # 4 Grid-Fin Jam FDIR cases (+/-6..10 deg across pitch/yaw fins during glide)
    add_v2(
        "edgev2-45-fin-jam-pos6-glide",
        gx=4.0,
        ax=10.0,
        fin_jam_index=2,
        fin_jam_phase="aero_glide",
        fin_jam_phase_elapsed_s=5.0,
        fin_jam_angle_deg=6.0,
        seed=513,
    )
    add_v2(
        "edgev2-46-fin-jam-neg8-glide",
        gy=5.0,
        ay=12.0,
        fin_jam_index=0,
        fin_jam_phase="aero_glide",
        fin_jam_phase_elapsed_s=5.0,
        fin_jam_angle_deg=-8.0,
        seed=514,
    )
    add_v2(
        "edgev2-47-fin-jam-pos10-glide",
        gx=-4.0,
        ax=-10.0,
        gy=4.0,
        ay=10.0,
        fin_jam_index=3,
        fin_jam_phase="aero_glide",
        fin_jam_phase_elapsed_s=6.0,
        fin_jam_angle_deg=10.0,
        seed=515,
    )
    add_v2(
        "edgev2-48-fin-jam-neg10-slope-bo",
        gx=4.0,
        ax=10.0,
        gy=-4.0,
        ay=-10.0,
        fin_jam_index=1,
        fin_jam_phase="aero_glide",
        fin_jam_phase_elapsed_s=6.0,
        fin_jam_angle_deg=-10.0,
        pad_slope_deg=2.0,
        pad_slope_azimuth_deg=90.0,
        gps_blackout_duration_s=20.0,
        seed=516,
    )
    return cases


# ---------------------------------------------------------------------------
# Phase 9 (M4) Suites: mc-1000 (54-scalar 10x100 Replicated LHS),
# fault-mc-160 (4x40 stratified FDIR), and envelope-boundary (4x5x5 = 100)
# ---------------------------------------------------------------------------

MC_1000_SCALAR_NAMES: tuple[str, ...] = (
    # 1-10: Weather / Atmosphere (10)
    "wind_ground",
    "wind_aloft_jet",
    "wind_forecast_err",
    "wind_vertical",
    "gust_amp",
    "wind_azimuth_deg",
    "dryden_sigma_m_s",
    "surface_temp_offset_k",
    "surface_pressure_offset_pa",
    "upper_air_density_scale",
    # 11-29: Vehicle / Propulsion / Structure / Fluid (19)
    "booster_dry_mass_scale",
    "propellant_load_scale",
    "inertia_lat_scale",
    "inertia_roll_scale",
    "engine_thrust_bias_0",
    "engine_thrust_bias_1",
    "engine_thrust_bias_2",
    "engine_thrust_bias_3",
    "engine_thrust_bias_4",
    "engine_thrust_bias_5",
    "engine_thrust_bias_6",
    "thrust_global_scale",
    "drag_scale",
    "engine_ignition_delay_s",
    "flex_freq_mode1_scale",
    "flex_freq_mode2_scale",
    "slosh_baffle_damping_scale",
    "srp_shield_scale",
    "ground_effect_scale",
    # 30-54: Navigation / Sensors / Comm / Pad / Legs (25)
    "gps_pos_noise_scale",
    "gps_vel_noise_scale",
    "radar_alt_noise_scale",
    "gyro_bias_x_deg_s",
    "gyro_bias_y_deg_s",
    "gyro_bias_z_deg_s",
    "accel_bias_x_mg",
    "accel_bias_y_mg",
    "accel_bias_z_mg",
    "gyro_arw_scale",
    "accel_vrw_scale",
    "gyro_scale_err_ppm",
    "accel_scale_err_ppm",
    "gyro_nonortho_deg",
    "accel_nonortho_deg",
    "packet_drop_prob",
    "comm_delay_steps",
    "gps_blackout_duration_s",
    "roll_disturbance_pulse_nm",
    "pad_slope_deg",
    "pad_slope_azimuth_deg",
    "leg_stiffness_scale_0",
    "leg_stiffness_scale_1",
    "leg_stiffness_scale_2",
    "leg_stiffness_scale_3",
)


def _lhs_uniform(n: int, d: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Generate exact (n, d) Latin Hypercube uniform strata in (0, 1)."""
    u = np.empty((n, d), dtype=np.float64)
    eps = 1e-6
    for j in range(d):
        perm = rng.permutation(n)
        u[:, j] = (perm + rng.uniform(eps, 1.0 - eps, size=n)) / float(n)
    return u


def _iman_conover_pair(
    driver: NDArray[np.float64],
    target_marginal: NDArray[np.float64],
    rho: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Reorder `target_marginal` via Iman-Conover van der Waerden scores for exact correlation."""
    n = len(driver)
    # Van der Waerden normal scores of the driver variable
    order_d = np.argsort(driver, kind="mergesort")
    ranks_d = np.empty(n, dtype=np.float64)
    ranks_d[order_d] = np.arange(1, n + 1, dtype=np.float64)
    s_d = norm.ppf(ranks_d / (n + 1.0))
    s_d = (s_d - float(np.mean(s_d))) / max(float(np.std(s_d)), 1e-12)

    # Independent normal score vector orthogonalized against s_d
    z_ind = norm.ppf((rng.permutation(n) + 0.5) / float(n))
    z_ind = z_ind - float(np.mean(z_ind))
    z_orth = z_ind - (float(np.dot(z_ind, s_d)) / max(float(np.dot(s_d, s_d)), 1e-12)) * s_d
    z_orth = z_orth / max(float(np.std(z_orth)), 1e-12)

    score = rho * s_d + float(np.sqrt(max(0.0, 1.0 - rho * rho))) * z_orth
    sorted_target = np.sort(target_marginal)
    reordered = np.empty(n, dtype=np.float64)
    reordered[np.argsort(score, kind="mergesort")] = sorted_target
    return reordered


def nearest_psd_correlation(corr: NDArray[np.float64], *, eps: float = 1e-6) -> NDArray[np.float64]:
    """Project a symmetric target correlation matrix onto the nearest PSD correlation matrix."""
    c = 0.5 * (np.asarray(corr, dtype=np.float64) + np.asarray(corr, dtype=np.float64).T)
    eigvals, eigvecs = np.linalg.eigh(c)
    eigvals = np.maximum(eigvals, float(eps))
    c_psd = (eigvecs * eigvals) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(c_psd), 1e-12))
    c_psd = c_psd / np.outer(d, d)
    c_psd = 0.5 * (c_psd + c_psd.T)
    np.fill_diagonal(c_psd, 1.0)
    return c_psd


def iman_conover_joint_cholesky(
    x_cols: NDArray[np.float64],
    corr_matrix: NDArray[np.float64],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Joint multi-variate Iman-Conover (1982) rank correlation via Cholesky + whitening (L16.1).

    Preserves every column's exact empirical marginal distribution while simultaneously inducing
    ALL off-diagonal entries of `corr_matrix` in one coherent matrix factorization (zero pairwise
    clobbering). Uses Higham spectral PSD projection so any near-PSD target matrix succeeds cleanly.
    """
    x = np.asarray(x_cols, dtype=np.float64)
    n, d = x.shape
    if n <= d + 1:
        return x.copy()
    r_target = nearest_psd_correlation(corr_matrix)
    chol_r = np.linalg.cholesky(r_target)

    # Independent van der Waerden normal score matrix Z (n x d)
    z = np.empty((n, d), dtype=np.float64)
    base_scores = norm.ppf((np.arange(1, n + 1, dtype=np.float64)) / (n + 1.0))
    for j in range(d):
        z[:, j] = base_scores[rng.permutation(n)]
    z -= np.mean(z, axis=0, keepdims=True)
    # Sample correlation matrix of Z -> whiten so Z_white @ L^T has exact sample correlation R
    cov_z = (z.T @ z) / max(float(n - 1), 1.0)
    sd_z = np.sqrt(np.maximum(np.diag(cov_z), 1e-12))
    corr_z = cov_z / np.outer(sd_z, sd_z)
    corr_z = nearest_psd_correlation(corr_z, eps=1e-7)
    chol_z = np.linalg.cholesky(corr_z)
    z_std = z / sd_z
    # Solve chol_z @ W = Z_std^T -> Z_white = W^T has exact identity sample correlation
    z_white = np.linalg.solve(chol_z, z_std.T).T
    scores = z_white @ chol_r.T

    out = np.empty_like(x)
    for j in range(d):
        order_s = np.argsort(scores[:, j], kind="mergesort")
        sorted_col = np.sort(x[:, j], kind="mergesort")
        out[order_s, j] = sorted_col
    return out


def sample_mc_1000_lhs_matrix(
    *,
    n_replicates: int = 10,
    per_replicate: int = 100,
    root_seed: int = 202604,
) -> NDArray[np.float64]:
    """Generate the exact CDR §4.2 54-scalar `10 x 100` Replicated LHS matrix.

    Preserves exact untransformed/untruncated marginals (with physical floors where specified)
    and induces Iman-Conover rank correlations:
      - rho(dryden_sigma, |wind_ground|) = +0.65
      - rho(T0, P0)                      = -0.35
      - rho(I_lat, dry_mass)             = +0.70
      - rho(I_roll, dry_mass)            = +0.70
      - rho(f1, f2)                      = +0.80
    """
    n_dim = len(MC_1000_SCALAR_NAMES)
    assert n_dim == 54
    root_ss = np.random.SeedSequence(int(root_seed))
    rep_seeds = root_ss.spawn(n_replicates)
    blocks: list[NDArray[np.float64]] = []

    for r_ss in rep_seeds:
        rng = np.random.default_rng(r_ss)
        u = _lhs_uniform(per_replicate, n_dim, rng)
        x = np.empty((per_replicate, n_dim), dtype=np.float64)

        # 1-5: Weather / Wind
        x[:, 0] = norm.ppf(u[:, 0]) * 2.67  # wind_ground [m/s]
        x[:, 1] = norm.ppf(u[:, 1]) * 6.67  # wind_aloft_jet [m/s]
        x[:, 2] = norm.ppf(u[:, 2]) * 0.67  # wind_forecast_err [m/s]
        x[:, 3] = norm.ppf(u[:, 3]) * 0.83  # wind_vertical [m/s]
        x[:, 4] = norm.ppf(0.5 + 0.5 * u[:, 4]) * 1.67  # gust_amp Half-Normal >= 0

        # 6-7: Wind azimuth & Dryden sigma (rho=+0.65 with |wind_ground|)
        x[:, 5] = u[:, 5] * 360.0
        dryden_raw = 1.0 + 1.5 * u[:, 6]
        x[:, 6] = _iman_conover_pair(np.abs(x[:, 0]), dryden_raw, 0.65, rng)

        # 8-10: Surface T0, P0 (rho=-0.35), and Upper-Air density (h > 10 km only)
        x[:, 7] = norm.ppf(u[:, 7]) * 6.0  # surface_temp_offset_k
        p0_raw = norm.ppf(u[:, 8]) * 1_200.0  # surface_pressure_offset_pa
        x[:, 8] = _iman_conover_pair(x[:, 7], p0_raw, -0.35, rng)
        x[:, 9] = np.maximum(0.85, 1.0 + norm.ppf(u[:, 9]) * 0.012)

        # 11-14: Dry mass, propellant load, I_lat & I_roll (rho=+0.70 with dry_mass)
        x[:, 10] = np.maximum(0.90, 1.0 + norm.ppf(u[:, 10]) * 0.00333)
        x[:, 11] = np.maximum(0.95, 1.0 + norm.ppf(u[:, 11]) * 0.001)
        i_lat_raw = np.maximum(0.85, 1.0 + norm.ppf(u[:, 12]) * 0.01)
        i_roll_raw = np.maximum(0.85, 1.0 + norm.ppf(u[:, 13]) * 0.01)
        x[:, 12] = _iman_conover_pair(x[:, 10], i_lat_raw, 0.70, rng)
        x[:, 13] = _iman_conover_pair(x[:, 10], i_roll_raw, 0.70, rng)

        # 15-21: Per-engine thrust bias (7 independent scalars)
        for eng_i in range(7):
            x[:, 14 + eng_i] = np.maximum(0.90, 1.0 + norm.ppf(u[:, 14 + eng_i]) * 0.005)

        # 22-24: Global thrust, drag, engine ignition/lag delay
        x[:, 21] = np.maximum(0.90, 1.0 + norm.ppf(u[:, 21]) * 0.00833)
        x[:, 22] = np.maximum(0.70, 1.0 + norm.ppf(u[:, 22]) * 0.0333)
        x[:, 23] = u[:, 23] * 0.040  # U[0.0, 0.040] s

        # 25-29: Flex f1/f2 (rho=+0.80), slosh baffle, SRP shield, ground effect
        x[:, 24] = np.maximum(0.70, 1.0 + norm.ppf(u[:, 24]) * 0.0333)
        f2_raw = np.maximum(0.70, 1.0 + norm.ppf(u[:, 25]) * 0.0333)
        x[:, 25] = _iman_conover_pair(x[:, 24], f2_raw, 0.80, rng)
        x[:, 26] = np.maximum(0.70, 1.0 + norm.ppf(u[:, 26]) * 0.0667)
        x[:, 27] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 27]) * 0.050)
        x[:, 28] = np.maximum(0.40, 1.0 + norm.ppf(u[:, 28]) * 0.0833)

        # 30-32: GPS pos/vel & radar altimeter noise scales
        x[:, 29] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 29]) * 0.15)
        x[:, 30] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 30]) * 0.15)
        x[:, 31] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 31]) * 0.15)

        # 33-38: 3-axis gyro bias [deg/s] & 3-axis accel bias [mg]
        for ax_i in range(3):
            x[:, 32 + ax_i] = norm.ppf(u[:, 32 + ax_i]) * 0.010
            x[:, 35 + ax_i] = norm.ppf(u[:, 35 + ax_i]) * 5.0

        # 39-44: ARW/VRW, scale error ppm, non-orthogonality deg
        x[:, 38] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 38]) * 0.15)
        x[:, 39] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 39]) * 0.15)
        x[:, 40] = norm.ppf(u[:, 40]) * 66.7
        x[:, 41] = norm.ppf(u[:, 41]) * 66.7
        x[:, 42] = norm.ppf(u[:, 42]) * 0.0167
        x[:, 43] = norm.ppf(u[:, 43]) * 0.0167

        # 45-48: Packet dropout, discrete comm delay {0,1,2}, GPS blackout, roll pulse
        x[:, 44] = u[:, 44] * 0.08
        x[:, 45] = np.floor(u[:, 45] * 3.0).clip(0.0, 2.0)
        x[:, 46] = u[:, 46] * 30.0
        x[:, 47] = norm.ppf(u[:, 47]) * 833.0

        # 49-54: Pad slope, slope azimuth, 4 independent leg stiffness scales
        x[:, 48] = u[:, 48] * 2.5
        x[:, 49] = u[:, 49] * 360.0
        for leg_i in range(4):
            x[:, 50 + leg_i] = np.maximum(0.75, 1.0 + norm.ppf(u[:, 50 + leg_i]) * 0.0167)

        blocks.append(x)

    return np.vstack(blocks)


def build_mc_1000_suite(
    *,
    n_replicates: int = 10,
    per_replicate: int = 100,
    root_seed: int = 202604,
    name_prefix: str = "mc1000",
    suite_name: str = "mc-1000",
) -> list[Scenario3D]:
    """Replicated LHS RTLS MC suite (`10 x 100` for `mc-1000`, `20 x 500` for `mc-10000`)."""
    mat = sample_mc_1000_lhs_matrix(
        n_replicates=n_replicates, per_replicate=per_replicate, root_seed=root_seed
    )
    aux_rng = np.random.default_rng(np.random.SeedSequence([int(root_seed), 99101]))
    base_v2 = PhysicsV2Config.full_v2()
    cases: list[Scenario3D] = []

    for global_idx in range(mat.shape[0]):
        rep_id = global_idx // per_replicate
        rep_case = global_idx % per_replicate
        row = mat[global_idx]

        az_rad = radians(float(row[5]))
        ca, sa = cos(az_rad), sin(az_rad)
        wg = float(row[0])
        wa = float(row[1])
        we = float(row[2])
        wz = float(row[3])
        wx_a, wx_f = _prof_unclipped(wg * ca, wa * ca, we * ca)
        wy_a, wy_f = _prof_unclipped(wg * sa, wa * sa, we * sa)

        comm_steps = int(round(float(row[45])))
        obs_delay = 1 if comm_steps >= 1 else 0
        act_delay = 1 if comm_steps >= 2 else 0

        gust_az = float(aux_rng.uniform(0.0, 2.0 * pi))
        gust_start = float(aux_rng.uniform(25.0, 480.0))
        gust_alt = float(aux_rng.uniform(2_000.0, 20_000.0))
        roll_start = float(aux_rng.uniform(260.0, 470.0))

        pv2 = replace(
            base_v2,
            booster_dry_mass_scale=float(row[10]),
            engine_thrust_bias_7=(
                float(row[14]),
                float(row[15]),
                float(row[16]),
                float(row[17]),
                float(row[18]),
                float(row[19]),
                float(row[20]),
            ),
            flex_freq_mode1_scale=float(row[24]),
            flex_freq_mode2_scale=float(row[25]),
            slosh_baffle_damping_scale=float(row[26]),
            srp_shield_scale=float(row[27]),
            ground_effect_coeff=0.07 * float(row[28]),
            dryden_sigma_m_s=float(row[6]),
            radar_alt_noise_scale=float(row[31]),
            gyro_arw_scale=float(row[38]),
            accel_vrw_scale=float(row[39]),
            gyro_scale_err_ppm=float(row[40]),
            accel_scale_err_ppm=float(row[41]),
            gyro_nonortho_deg=float(row[42]),
            accel_nonortho_deg=float(row[43]),
            gps_blackout_duration_s=float(row[46]),
            pad_slope_deg=float(row[48]),
            pad_slope_azimuth_deg=float(row[49]),
            leg_stiffness_scale_4=(
                float(row[50]),
                float(row[51]),
                float(row[52]),
                float(row[53]),
            ),
        )

        sensors = SensorConfig3D(
            position_noise_m=0.5 * float(row[29]),
            velocity_noise_m_s=0.15 * float(row[30]),
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.05,
            accel_noise_m_s2=0.05,
            gyro_bias_deg_s=(float(row[32]), float(row[33]), float(row[34])),
            accel_bias_m_s2=(
                float(row[35]) * 1e-3 * G0,
                float(row[36]) * 1e-3 * G0,
                float(row[37]) * 1e-3 * G0,
            ),
            dropout_rate=float(row[44]),
            observation_delay_steps=obs_delay,
            action_delay_steps=act_delay,
        )

        cases.append(
            Scenario3D(
                name=f"{name_prefix}-r{rep_id:02d}-c{rep_case:03d}",
                atmosphere=Atmosphere3DSettings(
                    sea_level_temperature_k=288.15 + float(row[7]),
                    sea_level_pressure_pa=101_325.0 + float(row[8]),
                    latitude_deg=37.0,
                    coriolis_enabled=True,
                    density_scale=1.0,
                    upper_air_density_scale=float(row[9]),
                ),
                wind=Wind3DConfig(
                    wind_x_profile=wx_a,
                    wind_y_profile=wy_a,
                    wind_z_profile=((0.0, wz), (100_000.0, wz)),
                    forecast_wind_x_profile=wx_f,
                    forecast_wind_y_profile=wy_f,
                    gust_amplitude_m_s=float(row[4]),
                    gust_azimuth_rad=gust_az,
                    gust_start_s=gust_start,
                    gust_duration_s=90.0,
                    gust_altitude_center_m=gust_alt,
                ),
                disturbances=Disturbances3D(
                    thrust_scale=float(row[21]),
                    drag_scale=float(row[22]),
                    initial_mass_scale=1.0,
                    inertia_scale=float(row[12]),
                    inertia_roll_scale=float(row[13]),
                    propellant_load_scale=float(row[11]),
                    engine_lag_s=float(row[23]),
                    roll_disturbance_torque_nm=float(row[47]),
                    roll_disturbance_start_s=roll_start,
                    roll_disturbance_duration_s=4.0,
                ),
                sensors=sensors,
                seed=root_seed + 10_000 + global_idx,
                physics_v2=pv2,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": suite_name,
                    "replicate_id": rep_id,
                    "replicate_case": rep_case,
                },
            )
        )
    return cases


def build_mc_10000_suite() -> list[Scenario3D]:
    """10,000-case v3.0.0 3-sigma certification RTLS suite (54-scalar `20 x 500` Replicated LHS)."""
    return build_mc_1000_suite(
        n_replicates=20,
        per_replicate=500,
        root_seed=202630,
        name_prefix="mc10k",
        suite_name="mc-10000",
    )


def build_fault_mc_160_suite(*, per_stratum: int = 40, root_seed: int = 202605) -> list[Scenario3D]:
    """160-case Tier-3B stratified Fault Monte Carlo suite (4 strata x 40 cases, CDR §4.1)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(root_seed), 40160]))
    base_v2 = PhysicsV2Config.full_v2()
    cases: list[Scenario3D] = []

    def _draw_nominal_env() -> tuple[
        Atmosphere3DSettings, Wind3DConfig, Disturbances3D, SensorConfig3D, dict[str, object]
    ]:
        az = float(rng.uniform(0.0, 2.0 * pi))
        wg = float(np.clip(rng.normal(0.0, 2.5), -6.5, 6.5))
        wa = float(np.clip(rng.normal(0.0, 6.0), -15.0, 15.0))
        we = float(np.clip(rng.normal(0.0, 0.5), -1.2, 1.2))
        wz = float(np.clip(rng.normal(0.0, 0.6), -1.5, 1.5))
        wx_a, wx_f = _prof_unclipped(wg * cos(az), wa * cos(az), we * cos(az))
        wy_a, wy_f = _prof_unclipped(wg * sin(az), wa * sin(az), we * sin(az))
        atmo = Atmosphere3DSettings(
            sea_level_temperature_k=288.15 + float(np.clip(rng.normal(0.0, 5.0), -12.0, 12.0)),
            sea_level_pressure_pa=101_325.0 + float(np.clip(rng.normal(0.0, 1_000.0), -2500, 2500)),
            latitude_deg=37.0,
            coriolis_enabled=True,
            upper_air_density_scale=float(np.clip(rng.normal(1.0, 0.010), 0.96, 1.04)),
        )
        wind = Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, wz), (100_000.0, wz)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )
        dist = Disturbances3D(
            thrust_scale=float(np.clip(rng.normal(1.0, 0.007), 0.98, 1.02)),
            drag_scale=float(np.clip(rng.normal(1.0, 0.030), 0.92, 1.08)),
            inertia_scale=float(np.clip(rng.normal(1.0, 0.008), 0.98, 1.02)),
            inertia_roll_scale=float(np.clip(rng.normal(1.0, 0.008), 0.98, 1.02)),
            propellant_load_scale=float(np.clip(rng.normal(1.0, 0.0008), 0.997, 1.003)),
            engine_lag_s=float(rng.uniform(0.0, 0.030)),
        )
        sensors = SensorConfig3D(
            position_noise_m=float(rng.uniform(0.35, 0.70)),
            velocity_noise_m_s=float(rng.uniform(0.10, 0.20)),
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.05,
            accel_noise_m_s2=0.05,
            gyro_bias_deg_s=(
                float(np.clip(rng.normal(0.0, 0.008), -0.025, 0.025)),
                float(np.clip(rng.normal(0.0, 0.008), -0.025, 0.025)),
                float(np.clip(rng.normal(0.0, 0.008), -0.025, 0.025)),
            ),
            accel_bias_m_s2=(
                float(np.clip(rng.normal(0.0, 4.0), -12.0, 12.0)) * 1e-3 * G0,
                float(np.clip(rng.normal(0.0, 4.0), -12.0, 12.0)) * 1e-3 * G0,
                float(np.clip(rng.normal(0.0, 4.0), -12.0, 12.0)) * 1e-3 * G0,
            ),
            dropout_rate=float(rng.uniform(0.0, 0.06)),
            observation_delay_steps=int(rng.integers(0, 2)),
            action_delay_steps=0,
        )
        pv2_common: dict[str, object] = {
            "booster_dry_mass_scale": float(np.clip(rng.normal(1.0, 0.003), 0.992, 1.008)),
            "engine_thrust_bias_7": tuple(
                float(np.clip(rng.normal(1.0, 0.004), 0.988, 1.012)) for _ in range(7)
            ),
            "flex_freq_mode1_scale": float(np.clip(rng.normal(1.0, 0.025), 0.93, 1.07)),
            "flex_freq_mode2_scale": float(np.clip(rng.normal(1.0, 0.025), 0.93, 1.07)),
            "slosh_baffle_damping_scale": float(np.clip(rng.normal(1.0, 0.05), 0.85, 1.15)),
            "srp_shield_scale": float(np.clip(rng.normal(1.0, 0.04), 0.90, 1.10)),
            "dryden_sigma_m_s": float(rng.uniform(1.0, 2.2)),
            "gps_blackout_duration_s": float(rng.uniform(0.0, 20.0)),
            "pad_slope_deg": float(rng.uniform(0.0, 2.0)),
            "pad_slope_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "leg_stiffness_scale_4": tuple(
                float(np.clip(rng.normal(1.0, 0.015), 0.96, 1.04)) for _ in range(4)
            ),
        }
        return atmo, wind, dist, sensors, pv2_common

    case_seq = 0

    # Stratum 1: Early-Ascent EO -> DOWNRANGE_SPLASHDOWN_ABORT window (t_eo in [20, 52] s)
    for k in range(per_stratum):
        atmo, wind, dist, sensors, pv2_c = _draw_nominal_env()
        eng_idx = int(rng.integers(1, 7))
        t_eo = float(rng.uniform(20.0, 52.0))
        tau_eo = float(rng.uniform(0.20, 0.30))
        pv2 = replace(
            base_v2,
            **pv2_c,  # type: ignore[arg-type]
            engine_out_index=eng_idx,
            engine_out_time_s=t_eo,
            engine_out_spindown_tau_s=tau_eo,
        )
        cases.append(
            Scenario3D(
                name=f"faultmc-s1-eo-abort-{k + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sensors,
                seed=root_seed + 1_000 + case_seq,
                physics_v2=pv2,
                expected_mission_mode=None,  # Fair causal mission_mode scoring near boundary
                suite_metadata={
                    "suite": "fault-mc-160",
                    "stratum": "stratum_1_eo_ascent_abort",
                    "stratum_index": 1,
                    "fault_kind": "engine_out_ascent_early",
                    "engine_out_index": eng_idx,
                    "engine_out_time_s": t_eo,
                },
            )
        )
        case_seq += 1

    # Stratum 2: Late-Ascent EO -> RTLS window (t_eo in [72, 108] s)
    for k in range(per_stratum):
        atmo, wind, dist, sensors, pv2_c = _draw_nominal_env()
        eng_idx = int(rng.integers(1, 7))
        t_eo = float(rng.uniform(72.0, 108.0))
        tau_eo = float(rng.uniform(0.20, 0.30))
        pv2 = replace(
            base_v2,
            **pv2_c,  # type: ignore[arg-type]
            engine_out_index=eng_idx,
            engine_out_time_s=t_eo,
            engine_out_spindown_tau_s=tau_eo,
        )
        cases.append(
            Scenario3D(
                name=f"faultmc-s2-eo-rtls-{k + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sensors,
                seed=root_seed + 1_000 + case_seq,
                physics_v2=pv2,
                expected_mission_mode=None,  # Fair causal mission_mode scoring near boundary
                suite_metadata={
                    "suite": "fault-mc-160",
                    "stratum": "stratum_2_eo_ascent_rtls",
                    "stratum_index": 2,
                    "fault_kind": "engine_out_ascent_late",
                    "engine_out_index": eng_idx,
                    "engine_out_time_s": t_eo,
                },
            )
        )
        case_seq += 1

    # Stratum 3: Post-Separation 3-Engine EO (boostback / entry_burn / landing_burn)
    # Active default 3-engine triplet is [0, 1, 4]; inject outer engine 1 or 4 failure.
    n_bb = per_stratum // 4
    n_eb = (per_stratum - n_bb) // 2
    for k in range(per_stratum):
        atmo, wind, dist, sensors, pv2_c = _draw_nominal_env()
        eng_idx = 1 if (k % 2 == 0) else 4
        tau_eo = float(rng.uniform(0.20, 0.30))
        if k < n_bb:
            eo_phase = "boostback"
            eo_el = float(rng.uniform(3.0, 20.0))
        elif k < n_bb + n_eb:
            eo_phase = "entry_burn"
            eo_el = float(rng.uniform(2.0, 12.0))
        else:
            eo_phase = "landing_burn"
            eo_el = float(rng.uniform(0.5, 2.5))
        pv2 = replace(
            base_v2,
            **pv2_c,  # type: ignore[arg-type]
            engine_out_index=eng_idx,
            engine_out_phase=eo_phase,
            engine_out_phase_elapsed_s=eo_el,
            engine_out_spindown_tau_s=tau_eo,
        )
        cases.append(
            Scenario3D(
                name=f"faultmc-s3-eo-postsep-{k + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sensors,
                seed=root_seed + 1_000 + case_seq,
                physics_v2=pv2,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "fault-mc-160",
                    "stratum": "stratum_3_eo_postsep_3to2",
                    "stratum_index": 3,
                    "fault_kind": f"engine_out_{eo_phase}",
                    "engine_out_index": eng_idx,
                    "engine_out_phase": eo_phase,
                    "engine_out_phase_elapsed_s": eo_el,
                },
            )
        )
        case_seq += 1

    # Stratum 4: Aero-Glide Grid-Fin Jam (+/- 6..10 deg across all 4 fins)
    for k in range(per_stratum):
        atmo, wind, dist, sensors, pv2_c = _draw_nominal_env()
        fin_idx = k % 4
        sign_j = 1.0 if (k % 2 == 0) else -1.0
        jam_deg = sign_j * float(rng.uniform(6.0, 10.0))
        jam_el = float(rng.uniform(3.0, 35.0))
        pv2 = replace(
            base_v2,
            **pv2_c,  # type: ignore[arg-type]
            fin_jam_index=fin_idx,
            fin_jam_phase="aero_glide",
            fin_jam_phase_elapsed_s=jam_el,
            fin_jam_angle_deg=jam_deg,
        )
        cases.append(
            Scenario3D(
                name=f"faultmc-s4-fin-jam-{k + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sensors,
                seed=root_seed + 1_000 + case_seq,
                physics_v2=pv2,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "fault-mc-160",
                    "stratum": "stratum_4_fin_jam_glide",
                    "stratum_index": 4,
                    "fault_kind": "fin_jam_aero_glide",
                    "fin_jam_index": fin_idx,
                    "fin_jam_angle_deg": jam_deg,
                    "fin_jam_phase_elapsed_s": jam_el,
                },
            )
        )
        case_seq += 1

    return cases


def build_envelope_boundary_suite() -> list[Scenario3D]:
    """100-case Tier-4 deterministic failure-boundary suite (4 x 5x5 grids, CDR §4.1)."""
    base_v2 = PhysicsV2Config.full_v2()
    nom_imu = SensorConfig3D(
        position_noise_m=0.5,
        velocity_noise_m_s=0.15,
        attitude_noise_deg=0.05,
        gyro_noise_deg_s=0.05,
        accel_noise_m_s2=0.05,
        gyro_bias_deg_s=(0.02, -0.02, 0.02),
        dropout_rate=0.05,
    )
    cases: list[Scenario3D] = []
    seed_seq = 80_000

    # Grid 1: Coupled wind v_g=[8,11,14,17,20] (v_a=2*v_g) x pad slope [2.0,3.5,5.0,6.5,8.0] deg
    g1_vg = (8.0, 11.0, 14.0, 17.0, 20.0)
    g1_slope = (2.0, 3.5, 5.0, 6.5, 8.0)
    for r, sl_deg in enumerate(g1_slope):
        for c, vg in enumerate(g1_vg):
            va = 2.0 * vg
            wx_a, wx_f = _prof_unclipped(vg, va, 0.0)
            wy_a, wy_f = _prof_unclipped(0.0, 0.0, 0.0)
            cases.append(
                Scenario3D(
                    name=f"env-g1-wind-slope-r{r}c{c}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                    wind=Wind3DConfig(
                        wind_x_profile=wx_a,
                        wind_y_profile=wy_a,
                        wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                        forecast_wind_x_profile=wx_f,
                        forecast_wind_y_profile=wy_f,
                    ),
                    disturbances=Disturbances3D(),
                    sensors=nom_imu,
                    seed=seed_seq,
                    physics_v2=replace(base_v2, pad_slope_deg=sl_deg, pad_slope_azimuth_deg=0.0),
                    expected_mission_mode="RTLS",
                    suite_metadata={
                        "suite": "envelope-boundary",
                        "grid_id": "g1_wind_slope",
                        "grid_title": "Coupled Wind vs Pad Slope",
                        "row": r,
                        "col": c,
                        "x_label": "Ground Wind v_g [m/s] (v_a=2v_g)",
                        "y_label": "Pad Slope [deg]",
                        "x_val": vg,
                        "y_val": sl_deg,
                    },
                )
            )
            seed_seq += 1

    # Grid 2: Fin-Jam [6,9,12,15,18] deg x glide crosswind [10,15,20,25,30] m/s
    g2_jam = (6.0, 9.0, 12.0, 15.0, 18.0)
    g2_wind = (10.0, 15.0, 20.0, 25.0, 30.0)
    for r, va in enumerate(g2_wind):
        for c, jam_deg in enumerate(g2_jam):
            vg = 0.4 * va
            wx_a, wx_f = _prof_unclipped(0.0, 0.0, 0.0)
            wy_a, wy_f = _prof_unclipped(vg, va, 0.0)
            cases.append(
                Scenario3D(
                    name=f"env-g2-finjam-wind-r{r}c{c}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                    wind=Wind3DConfig(
                        wind_x_profile=wx_a,
                        wind_y_profile=wy_a,
                        wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                        forecast_wind_x_profile=wx_f,
                        forecast_wind_y_profile=wy_f,
                    ),
                    disturbances=Disturbances3D(),
                    sensors=nom_imu,
                    seed=seed_seq,
                    physics_v2=replace(
                        base_v2,
                        fin_jam_index=2,
                        fin_jam_phase="aero_glide",
                        fin_jam_phase_elapsed_s=5.0,
                        fin_jam_angle_deg=jam_deg,
                    ),
                    expected_mission_mode="RTLS",
                    suite_metadata={
                        "suite": "envelope-boundary",
                        "grid_id": "g2_finjam_wind",
                        "grid_title": "Fin-Jam Angle vs Glide Crosswind",
                        "row": r,
                        "col": c,
                        "x_label": "Fin-Jam Angle [deg]",
                        "y_label": "Glide Crosswind v_a [m/s]",
                        "x_val": jam_deg,
                        "y_val": va,
                    },
                )
            )
            seed_seq += 1

    # Grid 3: Forced reentry GPS blackout [30,50,70,95,120] s x gyro bias [0.03..0.25] deg/s
    g3_bo = (30.0, 50.0, 70.0, 95.0, 120.0)
    g3_gb = (0.03, 0.06, 0.10, 0.15, 0.25)
    for r, gb in enumerate(g3_gb):
        for c, bo_s in enumerate(g3_bo):
            wx_a, wx_f = _prof_unclipped(4.0, 10.0, 0.0)
            wy_a, wy_f = _prof_unclipped(4.0, 10.0, 0.0)
            sens = SensorConfig3D(
                position_noise_m=0.8,
                velocity_noise_m_s=0.20,
                attitude_noise_deg=0.06,
                gyro_noise_deg_s=0.06,
                accel_noise_m_s2=0.06,
                gyro_bias_deg_s=(gb, -gb, gb),
                dropout_rate=0.06,
                observation_delay_steps=1,
                action_delay_steps=0,
            )
            cases.append(
                Scenario3D(
                    name=f"env-g3-blackout-gyro-r{r}c{c}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                    wind=Wind3DConfig(
                        wind_x_profile=wx_a,
                        wind_y_profile=wy_a,
                        wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                        forecast_wind_x_profile=wx_f,
                        forecast_wind_y_profile=wy_f,
                    ),
                    disturbances=Disturbances3D(),
                    sensors=sens,
                    seed=seed_seq,
                    physics_v2=replace(base_v2, gps_blackout_duration_s=bo_s),
                    expected_mission_mode="RTLS",
                    suite_metadata={
                        "suite": "envelope-boundary",
                        "grid_id": "g3_blackout_gyro",
                        "grid_title": "GPS Blackout Duration vs Gyro Bias",
                        "row": r,
                        "col": c,
                        "x_label": "Forced GPS Blackout [s]",
                        "y_label": "Gyro Bias [deg/s]",
                        "x_val": bo_s,
                        "y_val": gb,
                    },
                )
            )
            seed_seq += 1

    # Grid 4: Downward flex frequency error [-10,-14,-18,-22,-26]% x Dryden [2.0,3.5,5.0,6.5,8.0]
    g4_flex_pct = (-10.0, -14.0, -18.0, -22.0, -26.0)
    g4_dryden = (2.0, 3.5, 5.0, 6.5, 8.0)
    for r, sig_d in enumerate(g4_dryden):
        for c, f_pct in enumerate(g4_flex_pct):
            f_sc = 1.0 + f_pct / 100.0
            wx_a, wx_f = _prof_unclipped(4.0, 10.0, 0.0)
            wy_a, wy_f = _prof_unclipped(-4.0, -10.0, 0.0)
            cases.append(
                Scenario3D(
                    name=f"env-g4-flex-dryden-r{r}c{c}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                    wind=Wind3DConfig(
                        wind_x_profile=wx_a,
                        wind_y_profile=wy_a,
                        wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                        forecast_wind_x_profile=wx_f,
                        forecast_wind_y_profile=wy_f,
                    ),
                    disturbances=Disturbances3D(),
                    sensors=nom_imu,
                    seed=seed_seq,
                    physics_v2=replace(
                        base_v2,
                        flex_freq_mode1_scale=f_sc,
                        flex_freq_mode2_scale=f_sc,
                        dryden_sigma_m_s=sig_d,
                    ),
                    expected_mission_mode="RTLS",
                    suite_metadata={
                        "suite": "envelope-boundary",
                        "grid_id": "g4_flex_dryden",
                        "grid_title": "Flex Frequency Error vs Dryden Turbulence",
                        "row": r,
                        "col": c,
                        "x_label": "Flex Frequency Error [%]",
                        "y_label": "Dryden Turbulence sigma [m/s]",
                        "x_val": f_pct,
                        "y_val": sig_d,
                    },
                )
            )
            seed_seq += 1

    return cases


def build_edge_asds_suite() -> list[Scenario3D]:
    """32-case v2.3.0 Autonomous Spaceport Drone Ship (ASDS) boundary & fault suite.

    Covers Sea States 2–5, all wave/barge relative headings (head/beam/quartering/following),
    worst-phase sweeps, RF datalink delay/dropout, reentry GPS blackout, Dryden turbulence,
    displaced barge station-keeping (trim boostback), post-separation EO & Fin-Jam on ASDS,
    and autonomous RTLS<->ASDS mode selection at separation.
    """
    base_gnc = GncV2Config.asds_v23()
    nom_imu = SensorConfig3D(
        position_noise_m=0.5,
        velocity_noise_m_s=0.15,
        attitude_noise_deg=0.05,
        gyro_noise_deg_s=0.05,
        accel_noise_m_s2=0.05,
        gyro_bias_deg_s=(0.02, -0.02, 0.02),
        dropout_rate=0.04,
    )
    harsh_imu = SensorConfig3D(
        position_noise_m=0.9,
        velocity_noise_m_s=0.22,
        attitude_noise_deg=0.07,
        gyro_noise_deg_s=0.06,
        accel_noise_m_s2=0.06,
        gyro_bias_deg_s=(0.03, -0.03, 0.03),
        dropout_rate=0.07,
        observation_delay_steps=1,
        action_delay_steps=1,
    )
    cases: list[Scenario3D] = []

    def add(
        name: str,
        *,
        sea_state: int = 3,
        wave_heading_deg: float = 35.0,
        barge_heading_deg: float = 0.0,
        wave_seed: int = 23100,
        anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0),
        gx: float = 0.0,
        ax: float = 0.0,
        ex: float = 0.0,
        gy: float = 0.0,
        ay: float = 0.0,
        ey: float = 0.0,
        gust_amp: float = 0.0,
        gust_az: float = 1.57,
        gust_start: float = 430.0,
        gust_alt: float = 1_500.0,
        rho_scale: float = 1.0,
        thrust_scale: float = 1.0,
        drag_scale: float = 1.0,
        mass_scale: float = 1.0,
        dryden_sigma: float = 1.5,
        blackout_s: float = 0.0,
        dl_delay: int = 3,
        dl_drop: float = 0.02,
        eo_index: int | None = None,
        eo_phase: str | None = None,
        eo_phase_elapsed_s: float = 2.0,
        fin_jam_index: int | None = None,
        fin_jam_deg: float = 0.0,
        sensors: SensorConfig3D | None = None,
        gnc_override: GncV2Config | None = None,
        expected_mode: str | None = "ASDS",
        seed: int = 23100,
    ) -> None:
        wx_a, wx_f = _prof_unclipped(gx, ax, ex)
        wy_a, wy_f = _prof_unclipped(gy, ay, ey)
        pv2 = replace(
            PhysicsV2Config.asds_v23(
                sea_state=sea_state,
                wave_heading_deg=wave_heading_deg,
                barge_heading_deg=barge_heading_deg,
                anchor_xy_m=anchor_xy_m,
                wave_seed=wave_seed,
            ),
            dryden_sigma_m_s=dryden_sigma,
            gps_blackout_duration_s=blackout_s,
            asds_datalink_delay_steps=dl_delay,
            asds_datalink_dropout_rate=dl_drop,
            engine_out_index=eo_index,
            engine_out_phase=eo_phase,
            engine_out_phase_elapsed_s=eo_phase_elapsed_s,
            fin_jam_index=fin_jam_index,
            fin_jam_phase="aero_glide" if fin_jam_index is not None else None,
            fin_jam_phase_elapsed_s=6.0,
            fin_jam_angle_deg=fin_jam_deg,
        )
        gv2 = (
            gnc_override
            if gnc_override is not None
            else replace(base_gnc, asds_anchor_xy_m=anchor_xy_m)
        )
        cases.append(
            Scenario3D(
                name=name,
                atmosphere=Atmosphere3DSettings(
                    latitude_deg=37.0, coriolis_enabled=True, density_scale=rho_scale
                ),
                wind=Wind3DConfig(
                    wind_x_profile=wx_a,
                    wind_y_profile=wy_a,
                    wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                    forecast_wind_x_profile=wx_f,
                    forecast_wind_y_profile=wy_f,
                    gust_amplitude_m_s=gust_amp,
                    gust_azimuth_rad=gust_az,
                    gust_start_s=gust_start,
                    gust_duration_s=80.0,
                    gust_altitude_center_m=gust_alt,
                    gust_altitude_half_width_m=2_500.0,
                ),
                disturbances=Disturbances3D(
                    thrust_scale=thrust_scale,
                    drag_scale=drag_scale,
                    initial_mass_scale=mass_scale,
                ),
                sensors=sensors or nom_imu,
                seed=seed,
                physics_v2=pv2,
                gnc_v2=gv2,
                expected_mission_mode=expected_mode,
                suite_metadata={
                    "suite": "edge-asds",
                    "sea_state": sea_state,
                    "wave_heading_deg": wave_heading_deg,
                    "barge_heading_deg": barge_heading_deg,
                    "expected_mode": expected_mode,
                },
            )
        )

    # 1-10: SS2 & SS3 nominal, heading coverage, and wave-phase sweep
    add(
        "asds-01-ss2-calm-nominal",
        sea_state=2,
        wave_heading_deg=0.0,
        dryden_sigma=0.8,
        wave_seed=23101,
        seed=23101,
    )
    add(
        "asds-02-ss3-nominal-hero",
        sea_state=3,
        wave_heading_deg=35.0,
        gx=3.0,
        ax=8.0,
        gy=2.5,
        ay=7.0,
        dryden_sigma=1.5,
        wave_seed=23102,
        seed=23102,
    )
    add(
        "asds-03-ss3-head-sea",
        sea_state=3,
        wave_heading_deg=0.0,
        gx=6.0,
        ax=14.0,
        wave_seed=23103,
        seed=23103,
    )
    add(
        "asds-04-ss3-beam-sea",
        sea_state=3,
        wave_heading_deg=90.0,
        gy=6.0,
        ay=14.0,
        wave_seed=23104,
        seed=23104,
    )
    add(
        "asds-05-ss3-quartering-135",
        sea_state=3,
        wave_heading_deg=135.0,
        gx=-5.0,
        ax=12.0,
        gy=5.0,
        ay=-12.0,
        ex=1.0,
        ey=-1.0,
        wave_seed=23105,
        seed=23105,
    )
    add(
        "asds-06-ss3-following-180",
        sea_state=3,
        wave_heading_deg=180.0,
        barge_heading_deg=45.0,
        gx=-6.0,
        ax=-13.0,
        wave_seed=23106,
        seed=23106,
    )
    add(
        "asds-07-ss3-phase-a",
        sea_state=3,
        wave_heading_deg=50.0,
        gx=4.0,
        ax=10.0,
        wave_seed=23107,
        seed=23107,
    )
    add(
        "asds-08-ss3-phase-b",
        sea_state=3,
        wave_heading_deg=50.0,
        gx=4.0,
        ax=10.0,
        wave_seed=23108,
        seed=23108,
    )
    add(
        "asds-09-ss3-phase-c",
        sea_state=3,
        wave_heading_deg=50.0,
        gx=4.0,
        ax=10.0,
        wave_seed=23109,
        seed=23109,
    )
    add(
        "asds-10-ss3-phase-d",
        sea_state=3,
        wave_heading_deg=50.0,
        gx=4.0,
        ax=10.0,
        wave_seed=23110,
        seed=23110,
    )

    # 11-22: SS4 rough seas (roll/heave/blackout/turbulence/datalink/dispersions)
    add(
        "asds-11-ss4-moderate-head",
        sea_state=4,
        wave_heading_deg=0.0,
        gx=7.0,
        ax=15.0,
        dryden_sigma=2.2,
        wave_seed=23111,
        seed=23111,
    )
    add(
        "asds-12-ss4-beam-roll",
        sea_state=4,
        wave_heading_deg=90.0,
        gy=7.0,
        ay=15.0,
        dryden_sigma=2.2,
        wave_seed=23112,
        seed=23112,
    )
    add(
        "asds-13-ss4-quartering-rough-hero",
        sea_state=4,
        wave_heading_deg=50.0,
        gx=5.5,
        ax=13.0,
        gy=5.5,
        ay=13.0,
        dryden_sigma=2.5,
        blackout_s=30.0,
        wave_seed=23113,
        seed=23113,
    )
    add(
        "asds-14-ss4-barge-yaw-60",
        sea_state=4,
        wave_heading_deg=25.0,
        barge_heading_deg=60.0,
        gx=6.0,
        ax=14.0,
        gy=-5.0,
        ay=-12.0,
        dryden_sigma=2.2,
        wave_seed=23114,
        seed=23114,
    )
    add(
        "asds-15-ss4-high-delay-dropout",
        sea_state=4,
        wave_heading_deg=45.0,
        gx=5.0,
        ax=12.0,
        gy=5.0,
        ay=12.0,
        dl_delay=5,
        dl_drop=0.15,
        sensors=harsh_imu,
        dryden_sigma=2.2,
        wave_seed=23115,
        seed=23115,
    )
    add(
        "asds-16-ss4-phase-a",
        sea_state=4,
        wave_heading_deg=75.0,
        gx=-5.0,
        ax=-12.0,
        gy=5.0,
        ay=12.0,
        dryden_sigma=2.2,
        wave_seed=23116,
        seed=23116,
    )
    add(
        "asds-17-ss4-phase-b",
        sea_state=4,
        wave_heading_deg=105.0,
        gx=5.0,
        ax=12.0,
        gy=-5.0,
        ay=-12.0,
        dryden_sigma=2.2,
        wave_seed=23117,
        seed=23117,
    )
    add(
        "asds-18-ss4-heavy-low-thrust",
        sea_state=4,
        wave_heading_deg=40.0,
        mass_scale=1.006,
        thrust_scale=0.98,
        rho_scale=1.04,
        gx=5.0,
        ax=12.0,
        dryden_sigma=2.0,
        wave_seed=23118,
        seed=23118,
    )
    add(
        "asds-19-ss4-light-high-thrust",
        sea_state=4,
        wave_heading_deg=40.0,
        mass_scale=0.994,
        thrust_scale=1.02,
        drag_scale=0.92,
        gy=-5.0,
        ay=-12.0,
        dryden_sigma=2.0,
        wave_seed=23119,
        seed=23119,
    )
    add(
        "asds-20-ss4-gust-terminal-deck",
        sea_state=4,
        wave_heading_deg=60.0,
        gx=4.5,
        ax=11.0,
        gy=4.5,
        ay=11.0,
        gust_amp=4.0,
        gust_az=1.57,
        gust_start=390.0,
        gust_alt=1_500.0,
        dryden_sigma=2.0,
        wave_seed=23120,
        seed=23120,
    )
    add(
        "asds-21-ss4-dryden-turbulence",
        sea_state=4,
        wave_heading_deg=35.0,
        gx=6.0,
        ax=14.0,
        gy=-4.0,
        ay=-10.0,
        dryden_sigma=3.5,
        wave_seed=23121,
        seed=23121,
    )
    add(
        "asds-22-ss4-gps-blackout-45s",
        sea_state=4,
        wave_heading_deg=45.0,
        gx=5.0,
        ax=12.0,
        gy=4.0,
        ay=10.0,
        blackout_s=45.0,
        dryden_sigma=2.2,
        wave_seed=23122,
        seed=23122,
    )

    # 23-24: Displaced drone-ship station (triggers trim boostback + crossrange steering)
    add(
        "asds-23-ss3-displaced-barge-short",
        sea_state=3,
        wave_heading_deg=30.0,
        anchor_xy_m=(345_000.0, -5_600.0),
        gx=4.0,
        ax=10.0,
        wave_seed=23123,
        seed=23123,
    )
    add(
        "asds-24-ss3-displaced-barge-cross",
        sea_state=3,
        wave_heading_deg=60.0,
        anchor_xy_m=(358_000.0, -2_100.0),
        gy=4.0,
        ay=10.0,
        wave_seed=23124,
        seed=23124,
    )

    # 25-28: Fault injection on ASDS (EO during entry/landing + Aero-glide Fin-Jam)
    add(
        "asds-25-ss3-eo-entry-burn",
        sea_state=3,
        wave_heading_deg=30.0,
        gx=4.0,
        ax=10.0,
        eo_index=1,
        eo_phase="entry_burn",
        eo_phase_elapsed_s=4.0,
        wave_seed=23125,
        seed=23125,
    )
    add(
        "asds-26-ss3-eo-landing-burn",
        sea_state=3,
        wave_heading_deg=45.0,
        gy=4.0,
        ay=10.0,
        eo_index=4,
        eo_phase="landing_burn",
        eo_phase_elapsed_s=1.0,
        wave_seed=23126,
        seed=23126,
    )
    add(
        "asds-27-ss3-fin-jam-pos8deg",
        sea_state=3,
        wave_heading_deg=35.0,
        gx=4.0,
        ax=10.0,
        fin_jam_index=0,
        fin_jam_deg=8.0,
        wave_seed=23127,
        seed=23127,
    )
    add(
        "asds-28-ss3-fin-jam-neg8deg",
        sea_state=3,
        wave_heading_deg=55.0,
        gy=-4.0,
        ay=-10.0,
        fin_jam_index=2,
        fin_jam_deg=-8.0,
        wave_seed=23128,
        seed=23128,
    )

    # 29-30: Autonomous RTLS<->ASDS mode selection at stage separation
    add(
        "asds-29-ss3-auto-select-asds",
        sea_state=3,
        wave_heading_deg=35.0,
        gx=4.0,
        ax=10.0,
        gnc_override=replace(base_gnc, asds_auto_select=True, asds_rtls_min_prop_kg=12_800.0),
        expected_mode="ASDS",
        wave_seed=23129,
        seed=23129,
    )
    add(
        "asds-30-ss3-auto-select-rtls",
        sea_state=3,
        wave_heading_deg=35.0,
        gx=4.0,
        ax=10.0,
        gnc_override=replace(base_gnc, asds_auto_select=True, asds_rtls_min_prop_kg=11_500.0),
        expected_mode="RTLS",
        wave_seed=23130,
        seed=23130,
    )

    # 31-32: Sea State 5 extreme stress boundary cases
    add(
        "asds-31-ss5-extreme-head",
        sea_state=5,
        wave_heading_deg=0.0,
        gx=9.0,
        ax=17.0,
        dryden_sigma=2.8,
        wave_seed=23131,
        seed=23131,
    )
    add(
        "asds-32-ss5-extreme-quartering",
        sea_state=5,
        wave_heading_deg=40.0,
        gx=7.5,
        ax=16.0,
        gy=6.5,
        ay=14.0,
        dryden_sigma=2.8,
        wave_seed=23132,
        seed=23132,
    )
    return cases


def build_mc_asds_suite(
    *,
    n_replicates: int = 10,
    per_replicate: int = 50,
    root_seed: int = 202623,
    name_prefix: str = "mcasds",
    suite_name: str = "mc-asds",
    wave_seed_base: int = 240_000,
) -> list[Scenario3D]:
    """500-case (10 x 50 Replicated LHS) ASDS Sea States 2-4 Monte Carlo suite.

    Iman-Conover rank correlations enforce realistic marine meteorology & vehicle couplings:
      - rho(|wind_ground|, Hs)           = +0.70 (stronger winds accompany rougher seas)
      - rho(dryden_sigma, |wind_ground|) = +0.65
      - rho(I_lat, dry_mass)             = +0.70
      - rho(f1, f2)                      = +0.80
    """
    n_dim = 22
    root_ss = np.random.SeedSequence(int(root_seed))
    rep_seeds = root_ss.spawn(n_replicates)
    base_phys = PhysicsV2Config.asds_v23(sea_state=3)
    base_gnc = GncV2Config.asds_v23()
    cases: list[Scenario3D] = []
    global_idx = 0

    for rep_id, r_ss in enumerate(rep_seeds):
        rng = np.random.default_rng(r_ss)
        u = _lhs_uniform(per_replicate, n_dim, rng)

        # 0: Significant wave height Hs across SS2-SS4 [0.5, 2.5] m
        hs = 0.5 + 2.0 * u[:, 0]
        # 1: Surface wind speed magnitude [1.0, 10.5] m/s, correlated +0.70 with Hs
        vg_mag_raw = np.clip(norm.ppf(u[:, 1]) * 2.2 + 5.2, 0.5, 10.5)
        vg_mag = _iman_conover_pair(hs, vg_mag_raw, 0.70, rng)
        # 2: Dryden turbulence sigma [0.8, 3.2] m/s, correlated +0.65 with vg_mag
        dryden_raw = np.clip(norm.ppf(u[:, 2]) * 0.55 + 1.75, 0.8, 3.2)
        dryden = _iman_conover_pair(vg_mag, dryden_raw, 0.65, rng)
        # 3: Peak wave period residual Tp = 4.9 + 1.9 * Hs + N(0, 0.45)
        tp = np.clip(4.9 + 1.9 * hs + norm.ppf(u[:, 3]) * 0.45, 4.5, 11.2)
        # 4: JONSWAP gamma [2.5, 4.0]
        gamma = 2.5 + 1.5 * u[:, 4]
        # 5-6: Wave heading & barge heading [0, 360) deg
        wave_hdg = 360.0 * u[:, 5]
        barge_hdg = 360.0 * u[:, 6]
        # 7: Hydrodynamic RAO scale N(1.0, 0.06) clipped [0.85, 1.15]
        rao_sc = np.clip(1.0 + norm.ppf(u[:, 7]) * 0.06, 0.85, 1.15)
        # 8-9: Wind azimuth & aloft ratio
        w_az = 2.0 * pi * u[:, 8]
        va_ratio = np.clip(2.0 + norm.ppf(u[:, 9]) * 0.35, 1.2, 2.8)
        # 10-11: Wind forecast error & density scale
        w_err = np.clip(norm.ppf(u[:, 10]) * 0.9, -2.5, 2.5)
        rho_sc = np.clip(1.0 + norm.ppf(u[:, 11]) * 0.025, 0.92, 1.08)
        # 12-14: Thrust, drag, dry mass scales
        thr_sc = np.clip(1.0 + norm.ppf(u[:, 12]) * 0.008, 0.975, 1.025)
        drag_sc = np.clip(1.0 + norm.ppf(u[:, 13]) * 0.04, 0.88, 1.12)
        mass_sc = np.clip(1.0 + norm.ppf(u[:, 14]) * 0.0025, 0.992, 1.008)
        # 15: Inertia scale correlated +0.70 with mass_sc
        inert_raw = np.clip(1.0 + norm.ppf(u[:, 15]) * 0.015, 0.95, 1.05)
        inert_sc = _iman_conover_pair(mass_sc, inert_raw, 0.70, rng)
        # 16-17: Flex mode 1 & 2 frequency scales (rho = +0.80)
        f1_sc = np.clip(1.0 + norm.ppf(u[:, 16]) * 0.04, 0.88, 1.12)
        f2_raw = np.clip(1.0 + norm.ppf(u[:, 17]) * 0.04, 0.88, 1.12)
        f2_sc = _iman_conover_pair(f1_sc, f2_raw, 0.80, rng)
        # 18-19: Gyro bias & RF datalink dropout
        gb_mag = np.clip(norm.ppf(u[:, 18]) * 0.012 + 0.02, 0.005, 0.055)
        dl_drop = 0.01 + 0.05 * u[:, 19]
        # 20: GPS blackout (20% probability of 15-35s blackout)
        bo_s = np.where(u[:, 20] > 0.80, 15.0 + 20.0 * ((u[:, 20] - 0.80) / 0.20), 0.0)
        # 21: Sensor noise multiplier
        sens_sc = np.clip(1.0 + norm.ppf(u[:, 21]) * 0.25, 0.5, 1.7)

        for local_i in range(per_replicate):
            hs_i = float(hs[local_i])
            ss_band = 2 if hs_i < 1.0 else (3 if hs_i < 1.75 else 4)
            vg_i = float(vg_mag[local_i])
            az_i = float(w_az[local_i])
            va_i = min(20.0, vg_i * float(va_ratio[local_i]))
            gx_i, gy_i = vg_i * cos(az_i), vg_i * sin(az_i)
            ax_i, ay_i = va_i * cos(az_i), va_i * sin(az_i)
            wx_a, wx_f = _prof_unclipped(gx_i, ax_i, float(w_err[local_i]))
            wy_a, wy_f = _prof_unclipped(gy_i, ay_i, -0.5 * float(w_err[local_i]))
            gb_i = float(gb_mag[local_i])
            sc_i = float(sens_sc[local_i])
            dl_delay_i = 2 + (global_idx % 3)

            pv2 = replace(
                base_phys,
                asds_sea_state=ss_band,
                asds_hs_m=hs_i,
                asds_tp_s=float(tp[local_i]),
                asds_gamma=float(gamma[local_i]),
                asds_wave_heading_deg=float(wave_hdg[local_i]),
                asds_barge_heading_deg=float(barge_hdg[local_i]),
                asds_rao_scale=float(rao_sc[local_i]),
                asds_wave_seed=wave_seed_base + global_idx,
                asds_datalink_delay_steps=dl_delay_i,
                asds_datalink_dropout_rate=float(dl_drop[local_i]),
                dryden_sigma_m_s=float(dryden[local_i]),
                flex_freq_mode1_scale=float(f1_sc[local_i]),
                flex_freq_mode2_scale=float(f2_sc[local_i]),
                gps_blackout_duration_s=float(bo_s[local_i]),
            )
            sensors = SensorConfig3D(
                position_noise_m=0.5 * sc_i,
                velocity_noise_m_s=0.15 * sc_i,
                attitude_noise_deg=0.05 * sc_i,
                gyro_noise_deg_s=0.04 * sc_i,
                accel_noise_m_s2=0.04 * sc_i,
                gyro_bias_deg_s=(gb_i, -gb_i, 0.8 * gb_i),
                dropout_rate=0.04,
                observation_delay_steps=int(global_idx % 2),
                action_delay_steps=0,
            )
            cases.append(
                Scenario3D(
                    name=f"{name_prefix}-r{rep_id:02d}-{local_i + 1:03d}",
                    atmosphere=Atmosphere3DSettings(
                        latitude_deg=37.0,
                        coriolis_enabled=True,
                        density_scale=float(rho_sc[local_i]),
                    ),
                    wind=Wind3DConfig(
                        wind_x_profile=wx_a,
                        wind_y_profile=wy_a,
                        wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                        forecast_wind_x_profile=wx_f,
                        forecast_wind_y_profile=wy_f,
                    ),
                    disturbances=Disturbances3D(
                        thrust_scale=float(thr_sc[local_i]),
                        drag_scale=float(drag_sc[local_i]),
                        initial_mass_scale=float(mass_sc[local_i]),
                        inertia_scale=float(inert_sc[local_i]),
                    ),
                    sensors=sensors,
                    seed=wave_seed_base + global_idx,
                    physics_v2=pv2,
                    gnc_v2=base_gnc,
                    expected_mission_mode="ASDS",
                    suite_metadata={
                        "suite": suite_name,
                        "replicate_id": rep_id,
                        "sea_state_band": f"SS{ss_band}",
                        "hs_m": hs_i,
                        "tp_s": float(tp[local_i]),
                        "wave_heading_deg": float(wave_hdg[local_i]),
                        "barge_heading_deg": float(barge_hdg[local_i]),
                        "surface_wind_m_s": vg_i,
                    },
                )
            )
            global_idx += 1

    return cases


def build_mc_asds_2000_suite() -> list[Scenario3D]:
    """2,000-case v3.0.0 ASDS certification suite (22-scalar `20 x 100` Replicated LHS, SS2-SS4)."""
    return build_mc_asds_suite(
        n_replicates=20,
        per_replicate=100,
        root_seed=202631,
        name_prefix="mcasds2k",
        suite_name="mc-asds-2000",
        wave_seed_base=340_000,
    )


def build_mc_asds_wet_suite() -> list[Scenario3D]:
    """500-case v3.1.0 Wet ASDS suite (10x50 LHS, mu in [0.25, 0.40], wave spread, DP drift)."""
    base_cases = build_mc_asds_suite(
        n_replicates=10,
        per_replicate=50,
        root_seed=2026310,
        name_prefix="mcasdswet",
        suite_name="mc-asds-wet",
        wave_seed_base=410_000,
    )
    rng = np.random.default_rng(2026311)
    out: list[Scenario3D] = []
    for sc in base_cases:
        mu_wet = float(rng.uniform(0.25, 0.40))
        spread_deg = float(rng.uniform(20.0, 35.0))
        dp_amp = float(rng.uniform(0.8, 2.2))
        dp_per = float(rng.uniform(55.0, 80.0))
        pv2 = replace(
            sc.physics_v2 or PhysicsV2Config.asds_v23(),
            use_crush_core_gear=True,
            use_hydraulic_lockout=True,
            asds_deck_friction_mu=mu_wet,
            asds_directional_spread_deg=spread_deg,
            asds_dp_drift_amp_m=dp_amp,
            asds_dp_drift_period_s=dp_per,
        )
        gv2 = replace(
            sc.gnc_v2 or GncV2Config.asds_v23(),
            use_block2_margin_hardening=True,
        )
        meta = dict(sc.suite_metadata or {})
        meta["deck_friction_mu"] = mu_wet
        meta["directional_spread_deg"] = spread_deg
        meta["dp_drift_amp_m"] = dp_amp
        out.append(replace(sc, physics_v2=pv2, gnc_v2=gv2, suite_metadata=meta))
    return out


def build_mc_asds_wet_2000_suite() -> list[Scenario3D]:
    """2,000-case v4.2.0 Wet ASDS + Full v3.2 Launch Realism certification suite (40x50 LHS)."""
    base_cases = build_mc_asds_suite(
        n_replicates=40,
        per_replicate=50,
        root_seed=2026420,
        name_prefix="mcasdswet2k",
        suite_name="mc-asds-wet-2000",
        wave_seed_base=520_000,
    )
    rng = np.random.default_rng(2026421)
    out: list[Scenario3D] = []
    for sc in base_cases:
        mu_wet = float(rng.uniform(0.25, 0.40))
        spread_deg = float(rng.uniform(20.0, 35.0))
        dp_amp = float(rng.uniform(0.8, 2.2))
        dp_per = float(rng.uniform(55.0, 80.0))
        pv2 = replace(
            sc.physics_v2 or PhysicsV2Config.asds_v23(),
            use_crush_core_gear=True,
            use_hydraulic_lockout=True,
            asds_deck_friction_mu=mu_wet,
            asds_directional_spread_deg=spread_deg,
            asds_dp_drift_amp_m=dp_amp,
            asds_dp_drift_period_s=dp_per,
            hold_down_enabled=True,
            tower_clearance_enabled=True,
            ullage_enabled=True,
            pogo_enabled=True,
            pogo_freq_hz=float(rng.uniform(15.0, 21.0)),
            pogo_coupling_gain=float(rng.uniform(0.018, 0.032)),
            transonic_cp_jump_enabled=True,
            transonic_cp_shift_m=float(rng.uniform(1.0, 1.55)),
            tps_thermal_enabled=True,
            fts_corridor_enabled=True,
            fts_corridor_half_width_m=65_000.0,
        )
        gv2 = replace(
            sc.gnc_v2 or GncV2Config.asds_v23(),
            use_block2_margin_hardening=True,
            use_hold_down_sequencer=True,
            use_ullage_sequencer=True,
            use_sensor_fdir=True,
        )
        meta = dict(sc.suite_metadata or {})
        meta["deck_friction_mu"] = mu_wet
        meta["directional_spread_deg"] = spread_deg
        meta["dp_drift_amp_m"] = dp_amp
        meta["v32_realism_combined"] = True
        out.append(replace(sc, physics_v2=pv2, gnc_v2=gv2, suite_metadata=meta))
    return out


def build_asds_envelope_suite() -> list[Scenario3D]:
    """50-case deterministic ASDS destruction-boundary grid (10 Hs x 5 crosswind)."""
    base_phys = PhysicsV2Config.asds_v23(sea_state=3)
    base_gnc = GncV2Config.asds_v23()
    nom_imu = SensorConfig3D(
        position_noise_m=0.5,
        velocity_noise_m_s=0.15,
        attitude_noise_deg=0.05,
        gyro_noise_deg_s=0.05,
        accel_noise_m_s2=0.05,
        gyro_bias_deg_s=(0.02, -0.02, 0.02),
        dropout_rate=0.04,
    )
    hs_grid = (0.5, 0.9, 1.3, 1.7, 2.1, 2.5, 2.9, 3.3, 3.7, 4.0)
    wind_grid = (0.0, 4.5, 9.0, 13.5, 18.0)
    cases: list[Scenario3D] = []
    seed_seq = 250_000

    for r, hs_val in enumerate(hs_grid):
        tp_val = 4.8 + 1.8 * hs_val
        ss_band = 2 if hs_val < 1.0 else (3 if hs_val < 1.75 else (4 if hs_val <= 2.5 else 5))
        for c, vg in enumerate(wind_grid):
            va = 1.8 * vg
            wx_a, wx_f = _prof_unclipped(0.0, 0.0, 0.0)
            wy_a, wy_f = _prof_unclipped(vg, va, 0.0)
            pv2 = replace(
                base_phys,
                asds_sea_state=ss_band,
                asds_hs_m=hs_val,
                asds_tp_s=tp_val,
                asds_wave_heading_deg=55.0,
                asds_barge_heading_deg=0.0,
                asds_wave_seed=seed_seq,
                dryden_sigma_m_s=0.5 + 0.15 * vg,
            )
            cases.append(
                Scenario3D(
                    name=f"asds-env-r{r}c{c}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                    wind=Wind3DConfig(
                        wind_x_profile=wx_a,
                        wind_y_profile=wy_a,
                        wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                        forecast_wind_x_profile=wx_f,
                        forecast_wind_y_profile=wy_f,
                    ),
                    disturbances=Disturbances3D(),
                    sensors=nom_imu,
                    seed=seed_seq,
                    physics_v2=pv2,
                    gnc_v2=base_gnc,
                    expected_mission_mode="ASDS",
                    suite_metadata={
                        "suite": "asds-envelope",
                        "grid_id": "asds_hs_crosswind",
                        "grid_title": "ASDS Sea State Hs vs Surface Crosswind",
                        "row": r,
                        "col": c,
                        "x_label": "Surface Crosswind [m/s]",
                        "y_label": "Significant Wave Height Hs [m]",
                        "x_val": vg,
                        "y_val": hs_val,
                        "sea_state": ss_band,
                    },
                )
            )
            seed_seq += 1

    return cases


def build_gnc_bench_indist_suite() -> list[Scenario3D]:
    """40-case held-out In-Distribution suite for v3.0.0 3-way GNC benchmark (20 RTLS + 20 ASDS)."""
    rtls = build_mc_1000_suite(
        n_replicates=2,
        per_replicate=10,
        root_seed=202635,
        name_prefix="gncid-rtls",
        suite_name="gnc-bench-indist",
    )
    asds = build_mc_asds_suite(
        n_replicates=2,
        per_replicate=10,
        root_seed=202636,
        name_prefix="gncid-asds",
        suite_name="gnc-bench-indist",
        wave_seed_base=360_000,
    )
    out: list[Scenario3D] = []
    for c in rtls:
        meta = dict(c.suite_metadata or {})
        meta["domain"] = "indist_rtls"
        out.append(replace(c, gnc_v2=GncV2Config.full_v2(), suite_metadata=meta))
    for c in asds:
        meta = dict(c.suite_metadata or {})
        meta["domain"] = "indist_asds"
        out.append(replace(c, suite_metadata=meta))
    return out


def build_gnc_bench_ood_suite() -> list[Scenario3D]:
    """40-case Out-of-Distribution stress suite for v3.0.0 3-way GNC benchmark.

    Four 10-case strata never seen during RL training:
      - OOD-S1: Sea State 5 extreme ocean (Hs = 3.0-3.8 m) + 45 s GPS blackout
      - OOD-S2: 1.5x Extreme Dryden turbulence (sigma = 3.5-4.5 m/s) + +/-3.5 m/s wind forecast err
      - OOD-S3: Compound Engine-Out (3->2 LandingBurn) / Grid-Fin Jam (+/-8 deg) on ASDS & RTLS
      - OOD-S4: Extreme thrust (+/-5%), drag (+/-18%), dry-mass (+1.5%) & 2x sensor noise
    """
    rng = np.random.default_rng(202639)
    cases: list[Scenario3D] = []
    base_rtls = PhysicsV2Config.full_v2()
    base_asds = PhysicsV2Config.asds_v23(sea_state=4)

    # OOD-S1: 10 Sea State 5 ASDS storms
    for i in range(10):
        hs = float(rng.uniform(3.0, 3.8))
        tp = float(rng.uniform(10.5, 12.2))
        w_hdg = float(rng.uniform(0.0, 360.0))
        b_hdg = float(rng.uniform(0.0, 360.0))
        vg = float(rng.uniform(7.5, 11.5))
        az = float(rng.uniform(0.0, 2.0 * pi))
        wx_a, wx_f = _prof_unclipped(
            vg * cos(az), 1.8 * vg * cos(az), float(rng.uniform(-2.0, 2.0))
        )
        wy_a, wy_f = _prof_unclipped(
            vg * sin(az), 1.8 * vg * sin(az), float(rng.uniform(-2.0, 2.0))
        )
        pv2 = replace(
            base_asds,
            asds_sea_state=5,
            asds_hs_m=hs,
            asds_tp_s=tp,
            asds_wave_heading_deg=w_hdg,
            asds_barge_heading_deg=b_hdg,
            asds_wave_seed=390_000 + i,
            dryden_sigma_m_s=float(rng.uniform(2.5, 3.5)),
            gps_blackout_duration_s=45.0,
        )
        cases.append(
            Scenario3D(
                name=f"gncood-s1-ss5-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=Wind3DConfig(
                    wind_x_profile=wx_a,
                    wind_y_profile=wy_a,
                    wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                    forecast_wind_x_profile=wx_f,
                    forecast_wind_y_profile=wy_f,
                ),
                disturbances=Disturbances3D(),
                sensors=SensorConfig3D(
                    position_noise_m=0.6,
                    velocity_noise_m_s=0.18,
                    attitude_noise_deg=0.06,
                    gyro_noise_deg_s=0.05,
                    accel_noise_m_s2=0.05,
                    dropout_rate=0.05,
                    observation_delay_steps=1,
                ),
                seed=390_000 + i,
                physics_v2=pv2,
                gnc_v2=GncV2Config.asds_v23(),
                expected_mission_mode="ASDS",
                suite_metadata={"suite": "gnc-bench-ood", "stratum": "OOD-S1-SS5", "hs_m": hs},
            )
        )

    # OOD-S2: 10 Extreme 1.5x Dryden Turbulence + large wind forecast error (5 RTLS + 5 ASDS)
    for i in range(10):
        is_asds = i >= 5
        vg = float(rng.uniform(7.0, 11.0))
        az = float(rng.uniform(0.0, 2.0 * pi))
        w_err_x = float(rng.uniform(-3.5, 3.5))
        w_err_y = float(rng.uniform(-3.5, 3.5))
        wx_a, wx_f = _prof_unclipped(vg * cos(az), 2.0 * vg * cos(az), w_err_x)
        wy_a, wy_f = _prof_unclipped(vg * sin(az), 2.0 * vg * sin(az), w_err_y)
        dry_s = float(rng.uniform(3.5, 4.5))
        pv2 = (
            replace(
                base_asds,
                asds_sea_state=4,
                asds_hs_m=float(rng.uniform(2.0, 2.6)),
                asds_tp_s=9.8,
                asds_wave_seed=391_000 + i,
                dryden_sigma_m_s=dry_s,
            )
            if is_asds
            else replace(base_rtls, dryden_sigma_m_s=dry_s, pad_slope_deg=2.2)
        )
        cases.append(
            Scenario3D(
                name=f"gncood-s2-dryden-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=Wind3DConfig(
                    wind_x_profile=wx_a,
                    wind_y_profile=wy_a,
                    wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                    forecast_wind_x_profile=wx_f,
                    forecast_wind_y_profile=wy_f,
                ),
                disturbances=Disturbances3D(),
                sensors=SensorConfig3D(
                    position_noise_m=0.6,
                    velocity_noise_m_s=0.18,
                    attitude_noise_deg=0.06,
                    gyro_noise_deg_s=0.05,
                    accel_noise_m_s2=0.05,
                    dropout_rate=0.05,
                    observation_delay_steps=1,
                ),
                seed=391_000 + i,
                physics_v2=pv2,
                gnc_v2=GncV2Config.asds_v23() if is_asds else GncV2Config.full_v2(),
                expected_mission_mode="ASDS" if is_asds else "RTLS",
                suite_metadata={
                    "suite": "gnc-bench-ood",
                    "stratum": "OOD-S2-Dryden1.5x",
                    "dryden_sigma_m_s": dry_s,
                },
            )
        )

    # OOD-S3: 10 Compound Faults (Engine-Out 3->2 LandingBurn & Grid-Fin Jam +/-8 deg)
    for i in range(10):
        is_asds = i >= 5
        is_eo = (i % 2) == 0
        vg = float(rng.uniform(4.0, 8.5))
        az = float(rng.uniform(0.0, 2.0 * pi))
        wx_a, wx_f = _prof_unclipped(
            vg * cos(az), 1.8 * vg * cos(az), float(rng.uniform(-1.5, 1.5))
        )
        wy_a, wy_f = _prof_unclipped(
            vg * sin(az), 1.8 * vg * sin(az), float(rng.uniform(-1.5, 1.5))
        )
        base_p = (
            replace(
                base_asds,
                asds_sea_state=3,
                asds_hs_m=1.6,
                asds_tp_s=8.5,
                asds_wave_seed=392_000 + i,
            )
            if is_asds
            else replace(base_rtls, pad_slope_deg=2.0)
        )
        if is_eo:
            pv2 = replace(
                base_p,
                engine_out_index=1,
                engine_out_phase="landing_burn",
                engine_out_phase_elapsed_s=0.8,
                dryden_sigma_m_s=2.2,
            )
        else:
            pv2 = replace(
                base_p,
                fin_jam_index=i % 4,
                fin_jam_phase="aero_glide",
                fin_jam_phase_elapsed_s=4.0,
                fin_jam_angle_deg=8.0 if (i % 4 < 2) else -8.0,
                dryden_sigma_m_s=2.2,
            )
        cases.append(
            Scenario3D(
                name=f"gncood-s3-fault-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=Wind3DConfig(
                    wind_x_profile=wx_a,
                    wind_y_profile=wy_a,
                    wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                    forecast_wind_x_profile=wx_f,
                    forecast_wind_y_profile=wy_f,
                ),
                disturbances=Disturbances3D(),
                sensors=SensorConfig3D(
                    position_noise_m=0.5,
                    velocity_noise_m_s=0.15,
                    attitude_noise_deg=0.05,
                    gyro_noise_deg_s=0.04,
                    accel_noise_m_s2=0.04,
                    dropout_rate=0.04,
                    observation_delay_steps=1,
                ),
                seed=392_000 + i,
                physics_v2=pv2,
                gnc_v2=GncV2Config.asds_v23() if is_asds else GncV2Config.full_v2(),
                expected_mission_mode="ASDS" if is_asds else "RTLS",
                suite_metadata={
                    "suite": "gnc-bench-ood",
                    "stratum": "OOD-S3-CompoundFault",
                    "fault": "EO-Landing" if is_eo else "FinJam-8deg",
                },
            )
        )

    # OOD-S4: 10 Extreme Parametric Dispersions (+/-5% thrust, +/-18% drag, +1.5% mass, 2x noise)
    for i in range(10):
        is_asds = i >= 5
        thr_sc = 0.95 if (i % 2 == 0) else 1.05
        drag_sc = 1.18 if (i % 2 == 0) else 0.82
        vg = float(rng.uniform(5.0, 9.0))
        az = float(rng.uniform(0.0, 2.0 * pi))
        wx_a, wx_f = _prof_unclipped(
            vg * cos(az), 1.9 * vg * cos(az), float(rng.uniform(-2.2, 2.2))
        )
        wy_a, wy_f = _prof_unclipped(
            vg * sin(az), 1.9 * vg * sin(az), float(rng.uniform(-2.2, 2.2))
        )
        pv2 = (
            replace(
                base_asds,
                asds_sea_state=4,
                asds_hs_m=2.2,
                asds_tp_s=9.5,
                asds_wave_seed=393_000 + i,
                booster_dry_mass_scale=1.015,
                dryden_sigma_m_s=2.4,
            )
            if is_asds
            else replace(
                base_rtls,
                booster_dry_mass_scale=1.015,
                dryden_sigma_m_s=2.4,
                pad_slope_deg=2.4,
            )
        )
        cases.append(
            Scenario3D(
                name=f"gncood-s4-disp-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=Wind3DConfig(
                    wind_x_profile=wx_a,
                    wind_y_profile=wy_a,
                    wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                    forecast_wind_x_profile=wx_f,
                    forecast_wind_y_profile=wy_f,
                ),
                disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc),
                sensors=SensorConfig3D(
                    position_noise_m=1.0,
                    velocity_noise_m_s=0.30,
                    attitude_noise_deg=0.10,
                    gyro_noise_deg_s=0.08,
                    accel_noise_m_s2=0.08,
                    dropout_rate=0.08,
                    observation_delay_steps=1,
                ),
                seed=393_000 + i,
                physics_v2=pv2,
                gnc_v2=GncV2Config.asds_v23() if is_asds else GncV2Config.full_v2(),
                expected_mission_mode="ASDS" if is_asds else "RTLS",
                suite_metadata={
                    "suite": "gnc-bench-ood",
                    "stratum": "OOD-S4-Dispersions",
                    "thrust_scale": thr_sc,
                    "drag_scale": drag_sc,
                },
            )
        )

    return cases


def build_fault_sensor_120_suite() -> list[Scenario3D]:
    """120-case DM100 3D v3.2.0 Integrated Sensor FDIR & Full Real-World Launch Suite.

    4 balanced 30-case strata:
      - S1 (30): Stuck radar altimeter (baro + GPS fallback, pyro shock & plume guard active)
      - S2 (30): Radar step bias (+/-4.5..10.0 m) + terminal plume/dust multipath (chi^2 RAIM)
      - S3 (30): Runaway gyro ch0 bias ramp (+/-0.4..1.2 deg/s^2) + pyro sep IMU saturation (TMR)
      - S4 (30): 10 Pad Abort (engine anomaly during hold-down) + 10 Polar SSO (~98 deg incl)
                 + 10 Full-Realism POGO/Transonic/TPS/Plume/Pyro Zero-FP Audit
    """
    rng = np.random.default_rng(np.random.SeedSequence([320_120, 202612]))
    base_phys = PhysicsV2Config.full_v32()
    base_gnc = GncV2Config.full_v32()
    cases: list[Scenario3D] = []

    def _draw_env(
        az_deg: float = 90.0,
    ) -> tuple[Atmosphere3DSettings, Wind3DConfig, Disturbances3D, SensorConfig3D, dict[str, Any]]:
        wg = float(rng.uniform(1.0, 6.5))
        wa = float(rng.uniform(3.0, 16.0))
        we = float(rng.uniform(-1.5, 1.5))
        waz = float(rng.uniform(0.0, 2.0 * pi))
        wx_a, wx_f = _prof_unclipped(wg * cos(waz), wa * cos(waz), we * cos(waz))
        wy_a, wy_f = _prof_unclipped(wg * sin(waz), wa * sin(waz), we * sin(waz))
        atmo = Atmosphere3DSettings(
            sea_level_temperature_k=288.15 + float(rng.uniform(-8.0, 8.0)),
            sea_level_pressure_pa=101_325.0 + float(rng.uniform(-1_500.0, 1_500.0)),
            latitude_deg=37.0,
            coriolis_enabled=True,
        )
        wind = Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, float(rng.uniform(-0.8, 0.8))), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
            gust_amplitude_m_s=float(rng.uniform(0.5, 2.5)),
            gust_azimuth_rad=float(rng.uniform(0.0, 2.0 * pi)),
            gust_start_s=float(rng.uniform(40.0, 420.0)),
            gust_duration_s=80.0,
            gust_altitude_center_m=float(rng.uniform(3_000.0, 16_000.0)),
        )
        dist = Disturbances3D(
            thrust_scale=float(rng.uniform(0.985, 1.015)),
            drag_scale=float(rng.uniform(0.94, 1.06)),
            inertia_scale=float(rng.uniform(0.98, 1.02)),
            engine_lag_s=float(rng.uniform(0.0, 0.025)),
        )
        sens = SensorConfig3D(
            position_noise_m=0.5,
            velocity_noise_m_s=0.15,
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.05,
            accel_noise_m_s2=0.05,
            gyro_bias_deg_s=(
                float(rng.uniform(-0.015, 0.015)),
                float(rng.uniform(-0.015, 0.015)),
                float(rng.uniform(-0.015, 0.015)),
            ),
            accel_bias_m_s2=(
                float(rng.uniform(-0.04, 0.04)),
                float(rng.uniform(-0.04, 0.04)),
                float(rng.uniform(-0.04, 0.04)),
            ),
            dropout_rate=float(rng.uniform(0.0, 0.04)),
            observation_delay_steps=1,
            action_delay_steps=int(rng.integers(0, 2)),
        )
        phys_kw: dict[str, Any] = {
            "dryden_sigma_m_s": float(rng.uniform(1.0, 2.1)),
            "pad_slope_deg": float(rng.uniform(0.0, 2.2)),
            "pad_slope_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "gps_blackout_duration_s": float(rng.uniform(0.0, 18.0)),
            "pogo_freq_hz": float(rng.uniform(14.0, 22.0)),
            "pogo_damping_zeta": float(rng.uniform(0.048, 0.082)),
            "pogo_coupling_gain": float(rng.uniform(0.018, 0.032)),
            "transonic_cp_shift_m": float(rng.uniform(1.10, 1.55)),
            "launch_azimuth_deg": az_deg,
        }
        return atmo, wind, dist, sens, phys_kw

    # S1: 30 Stuck Radar Altimeter cases
    for i in range(30):
        atmo, wind, dist, sens, pkw = _draw_env(90.0)
        t_stuck = float(rng.uniform(350.0, 495.0))
        pv2 = replace(
            base_phys,
            **pkw,
            sensor_fault_radar_stuck_time_s=t_stuck,
            sensor_fault_plume_multipath_enabled=True,
            sensor_fault_pyro_imu_sat_enabled=True,
        )
        cases.append(
            Scenario3D(
                name=f"fs120-s1-radstuck-{i + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sens,
                seed=321_000 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "fault-sensor-120",
                    "stratum": "S1-RadarStuck",
                    "fault_time_s": t_stuck,
                },
            )
        )

    # S2: 30 Radar Step Bias + Terminal Plume/Dust Multipath cases
    for i in range(30):
        atmo, wind, dist, sens, pkw = _draw_env(90.0)
        t_bias = float(rng.uniform(320.0, 495.0))
        sign = 1.0 if (i % 2 == 0) else -1.0
        bias_m = sign * float(rng.uniform(4.5, 10.0))
        pv2 = replace(
            base_phys,
            **pkw,
            sensor_fault_radar_bias_time_s=t_bias,
            sensor_fault_radar_bias_m=bias_m,
            sensor_fault_plume_multipath_enabled=True,
            sensor_fault_pyro_imu_sat_enabled=(i % 3 == 0),
        )
        cases.append(
            Scenario3D(
                name=f"fs120-s2-radbias-{i + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sens,
                seed=322_000 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "fault-sensor-120",
                    "stratum": "S2-RadarBiasRAIM",
                    "fault_time_s": t_bias,
                    "bias_m": bias_m,
                },
            )
        )

    # S3: 30 Runaway Gyro Channel-0 Bias Ramp + Pyro Separation IMU Saturation cases
    for i in range(30):
        atmo, wind, dist, sens, pkw = _draw_env(90.0)
        t_ramp = float(rng.uniform(30.0, 430.0))
        axis = i % 3
        sign = 1.0 if (i % 2 == 0) else -1.0
        ramp_rate = sign * float(rng.uniform(0.4, 1.2))
        pv2 = replace(
            base_phys,
            **pkw,
            sensor_fault_gyro_ramp_time_s=t_ramp,
            sensor_fault_gyro_ramp_axis=axis,
            sensor_fault_gyro_ramp_deg_s2=ramp_rate,
            sensor_fault_pyro_imu_sat_enabled=True,
            sensor_fault_plume_multipath_enabled=True,
        )
        cases.append(
            Scenario3D(
                name=f"fs120-s3-gyroramp-{i + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sens,
                seed=323_000 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "fault-sensor-120",
                    "stratum": "S3-GyroRampTMR",
                    "fault_time_s": t_ramp,
                    "axis": axis,
                    "ramp_deg_s2": ramp_rate,
                },
            )
        )

    # S4a: 10 Hold-Down Pad Abort cases (engine anomaly during T=0..1.2 s)
    for i in range(10):
        atmo, wind, dist, sens, pkw = _draw_env(90.0)
        eng_idx = i % 7
        t_eo = float(rng.uniform(0.15, 0.85))
        pv2 = replace(
            base_phys,
            **pkw,
            engine_out_index=eng_idx,
            engine_out_time_s=t_eo,
            engine_out_spindown_tau_s=0.12,
        )
        cases.append(
            Scenario3D(
                name=f"fs120-s4-padabort-{i + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sens,
                seed=324_000 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="PAD_ABORT",
                suite_metadata={
                    "suite": "fault-sensor-120",
                    "stratum": "S4a-PadAbort",
                    "engine_out_index": eng_idx,
                    "engine_out_time_s": t_eo,
                },
            )
        )

    # S4b: 10 Polar SSO Multi-Azimuth (~213 deg from 37N => ~97.8 deg SSO) + Zero-FP Audit
    for i in range(10):
        az_sso = float(rng.uniform(212.0, 214.0))
        atmo, wind, dist, sens, pkw = _draw_env(az_sso)
        pv2 = replace(
            base_phys,
            **pkw,
            sensor_fault_plume_multipath_enabled=True,
            sensor_fault_pyro_imu_sat_enabled=True,
        )
        gv2 = replace(base_gnc, launch_azimuth_deg=az_sso)
        cases.append(
            Scenario3D(
                name=f"fs120-s4-polarsso-{i + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sens,
                seed=324_100 + i,
                physics_v2=pv2,
                gnc_v2=gv2,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "fault-sensor-120",
                    "stratum": "S4b-PolarSSO",
                    "launch_azimuth_deg": az_sso,
                },
            )
        )

    # S4c: 10 Full-Realism Heavy-Wind + Plume/Pyro Zero-FP Audit cases
    for i in range(10):
        atmo, wind, dist, sens, pkw = _draw_env(90.0)
        pkw["dryden_sigma_m_s"] = float(rng.uniform(1.8, 2.4))
        pv2 = replace(
            base_phys,
            **pkw,
            sensor_fault_plume_multipath_enabled=True,
            sensor_fault_pyro_imu_sat_enabled=True,
        )
        cases.append(
            Scenario3D(
                name=f"fs120-s4-nomfp-{i + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sens,
                seed=324_200 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "fault-sensor-120",
                    "stratum": "S4c-NominalZeroFP",
                },
            )
        )

    return cases


def build_catch_mc_100_suite() -> list[Scenario3D]:
    """100-case v4.0.0 Track A Mechazilla Chopstick Tower Catch Monte Carlo suite.

    Full 6DOF legless Block 2 booster (`-830 kg` dry mass savings) with full v3.2 launch
    realism (hold-down, tower clearance, ullage, POGO, transonic CP, TPS, FTS, sensor FDIR)
    returning to mid-air compliant twin-pin chopstick capture at z = 32.0 m.
    """
    rng = np.random.default_rng(401_000)
    base_phys = PhysicsV2Config.chopstick_v40()
    base_gnc = GncV2Config.chopstick_v40()
    cases: list[Scenario3D] = []
    for i in range(100):
        az_w = float(rng.uniform(0.0, 2.0 * pi))
        w_surf = float(rng.uniform(0.0, 5.8))
        w_jet = float(rng.uniform(w_surf, max(w_surf + 2.0, 14.0)))
        wx0, wy0 = w_surf * cos(az_w), w_surf * sin(az_w)
        wx10, wy10 = w_jet * cos(az_w), w_jet * sin(az_w)
        ex, ey = float(rng.normal(0.0, 0.85)), float(rng.normal(0.0, 0.85))
        wx_a, wx_f = _prof_unclipped(wx0, wx10, ex)
        wy_a, wy_f = _prof_unclipped(wy0, wy10, ey)
        atmo = Atmosphere3DSettings(
            latitude_deg=37.0,
            coriolis_enabled=True,
            density_scale=float(np.clip(rng.normal(1.0, 0.03), 0.92, 1.08)),
        )
        wind = Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, float(rng.normal(0.0, 0.3))), (10_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
            gust_amplitude_m_s=float(rng.uniform(0.2, 1.8)),
            gust_azimuth_rad=float(rng.uniform(0.0, 2.0 * pi)),
            gust_start_s=float(rng.uniform(240.0, 480.0)),
            gust_altitude_center_m=float(rng.uniform(1_500.0, 9_500.0)),
        )
        dist = Disturbances3D(
            thrust_scale=float(np.clip(rng.normal(1.0, 0.008), 0.975, 1.025)),
            drag_scale=float(np.clip(rng.normal(1.0, 0.03), 0.92, 1.08)),
            initial_mass_scale=float(np.clip(rng.normal(1.0, 0.004), 0.99, 1.01)),
            inertia_scale=float(np.clip(rng.normal(1.0, 0.03), 0.92, 1.08)),
            engine_lag_s=float(rng.uniform(0.0, 0.015)),
        )
        sens = SensorConfig3D(
            position_noise_m=float(rng.uniform(0.15, 0.65)),
            velocity_noise_m_s=float(rng.uniform(0.04, 0.16)),
            attitude_noise_deg=float(rng.uniform(0.02, 0.06)),
            gyro_noise_deg_s=float(rng.uniform(0.02, 0.05)),
            accel_noise_m_s2=float(rng.uniform(0.02, 0.06)),
            gyro_bias_deg_s=(
                float(rng.normal(0.0, 0.015)),
                float(rng.normal(0.0, 0.015)),
                float(rng.normal(0.0, 0.015)),
            ),
            dropout_rate=float(rng.uniform(0.01, 0.05)),
            observation_delay_steps=int(rng.choice([0, 1])),
            action_delay_steps=int(rng.choice([0, 1])),
        )
        pv2 = replace(
            base_phys,
            dryden_sigma_m_s=float(rng.uniform(0.8, 2.0)),
            pogo_freq_hz=float(rng.uniform(15.0, 21.0)),
            pogo_coupling_gain=float(rng.uniform(0.018, 0.032)),
            transonic_cp_shift_m=float(rng.uniform(1.0, 1.65)),
        )
        cases.append(
            Scenario3D(
                name=f"catch100-{i + 1:03d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sens,
                seed=401_000 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="CHOPSTICK_CATCH",
                suite_metadata={"suite": "catch-mc-100", "case_index": i},
            )
        )
    return cases


def build_mars_srp_100_suite() -> list[Scenario3D]:
    """100-case v4.0.0 Track B Mars 0.38g Supersonic Retro-Propulsion Monte Carlo suite.

    Disperses Mars Mach 2.15–2.80 entry corridor, CO2 density (+/-18%), dust-storm opacity
    tau in [0.3, 3.0], Martian jet wind shear, gusts, regolith slope [0, 3.5 deg], thrust
    scale (+/-3%), and dust-degraded optical/radar TRN sensor noise.
    """
    rng = np.random.default_rng(402_000)
    cases: list[Scenario3D] = []
    for i in range(100):
        x0 = float(rng.uniform(-13_800.0, -11_200.0))
        y0 = float(rng.uniform(-950.0, 950.0))
        z0 = float(rng.uniform(14_200.0, 16_800.0))
        vx0 = float(rng.uniform(450.0, 540.0))
        vy0 = float(rng.uniform(-38.0, 38.0))
        vz0 = float(rng.uniform(-260.0, -210.0))
        mars_dict = {
            "seed": 402_000 + i,
            "init_pos_enu_m": (x0, y0, z0),
            "init_vel_enu_m_s": (vx0, vy0, vz0),
            "init_propellant_kg": 14_000.0,
            "dry_mass_kg": 8_550.0,
            "density_scale": float(rng.uniform(0.82, 1.18)),
            "dust_opacity_tau": float(rng.uniform(0.30, 3.00)),
            "wind_x_m_s": float(rng.uniform(-22.0, 22.0)),
            "wind_y_m_s": float(rng.uniform(-18.0, 18.0)),
            "gust_amp_m_s": float(rng.uniform(1.5, 8.5)),
            "regolith_slope_deg": float(rng.uniform(0.0, 3.5)),
            "latitude_deg": 18.4,
            "thrust_scale": float(rng.uniform(0.97, 1.03)),
            "sensor_noise_scale": float(rng.uniform(0.70, 1.45)),
        }
        cases.append(
            Scenario3D(
                name=f"marssrp100-{i + 1:03d}",
                seed=402_000 + i,
                expected_mission_mode="MARS_SRP",
                suite_metadata={
                    "suite": "mars-srp-100",
                    "case_index": i,
                    "mars_scenario": mars_dict,
                },
            )
        )
    return cases


def build_catch_fault_40_suite() -> list[Scenario3D]:
    """40-case v4.2.0 Mechazilla Chopstick Catch FDIR & Powered Landing-Burn Fin-Jam suite.

    4 fault strata x 10 cases on legless `chopstick_block2`:
      - S1 (10): Late-ascent Engine-Out (7->6) -> Mechazilla Chopstick Catch
      - S2 (10): Aero-glide Grid-Fin Jam -> Mechazilla Chopstick Catch
      - S3 (10): Powered landing-burn Grid-Fin Jam (new v4.2 FDIR) -> Mechazilla Chopstick Catch
      - S4 (10): Terminal Radar Bias / Stuck Sensor Fault -> Mechazilla Chopstick Catch
    """
    base_100 = build_catch_mc_100_suite()
    rng = np.random.default_rng(420_040)
    cases: list[Scenario3D] = []

    # S1: Late-ascent Engine-Out (7->6) -> Chopstick Catch
    for i in range(10):
        sc = base_100[i]
        eng_idx = int(rng.integers(1, 7))
        t_eo = float(rng.uniform(76.0, 102.0))
        pv2 = replace(
            sc.physics_v2 or PhysicsV2Config.chopstick_v40(),
            engine_out_index=eng_idx,
            engine_out_time_s=t_eo,
            engine_out_spindown_tau_s=0.25,
        )
        cases.append(
            replace(
                sc,
                name=f"catchf40-s1-eo-{i + 1:02d}",
                seed=420_100 + i,
                physics_v2=pv2,
                suite_metadata={
                    "suite": "catch-fault-40",
                    "stratum": "S1-Catch-EO-Ascent",
                    "engine_out_index": eng_idx,
                    "engine_out_time_s": t_eo,
                },
            )
        )

    # S2: Aero-glide Fin-Jam -> Chopstick Catch
    for i in range(10):
        sc = base_100[10 + i]
        fin_idx = i % 4
        sign_j = 1.0 if (i % 2 == 0) else -1.0
        jam_deg = sign_j * float(rng.uniform(6.0, 9.0))
        jam_el = float(rng.uniform(4.0, 26.0))
        pv2 = replace(
            sc.physics_v2 or PhysicsV2Config.chopstick_v40(),
            fin_jam_index=fin_idx,
            fin_jam_phase="aero_glide",
            fin_jam_phase_elapsed_s=jam_el,
            fin_jam_angle_deg=jam_deg,
        )
        cases.append(
            replace(
                sc,
                name=f"catchf40-s2-fj-glide-{i + 1:02d}",
                seed=420_200 + i,
                physics_v2=pv2,
                suite_metadata={
                    "suite": "catch-fault-40",
                    "stratum": "S2-Catch-FinJam-Glide",
                    "fin_jam_index": fin_idx,
                    "fin_jam_angle_deg": jam_deg,
                },
            )
        )

    # S3: Powered Landing-Burn Fin-Jam (v4.2 powered FDIR) -> Chopstick Catch
    for i in range(10):
        sc = base_100[20 + i]
        fin_idx = i % 4
        sign_j = 1.0 if (i % 2 == 0) else -1.0
        jam_deg = sign_j * float(rng.uniform(6.0, 9.0))
        jam_el = float(rng.uniform(0.5, 2.2))
        pv2 = replace(
            sc.physics_v2 or PhysicsV2Config.chopstick_v40(),
            fin_jam_index=fin_idx,
            fin_jam_phase="landing_burn",
            fin_jam_phase_elapsed_s=jam_el,
            fin_jam_angle_deg=jam_deg,
        )
        cases.append(
            replace(
                sc,
                name=f"catchf40-s3-fj-land-{i + 1:02d}",
                seed=420_300 + i,
                physics_v2=pv2,
                suite_metadata={
                    "suite": "catch-fault-40",
                    "stratum": "S3-Catch-FinJam-LandingBurn",
                    "fin_jam_index": fin_idx,
                    "fin_jam_angle_deg": jam_deg,
                    "fin_jam_phase_elapsed_s": jam_el,
                },
            )
        )

    # S4: Terminal Radar Bias / Stuck Sensor Fault -> Chopstick Catch
    for i in range(10):
        sc = base_100[30 + i]
        t_flt = float(rng.uniform(350.0, 480.0))
        if i % 2 == 0:
            pv2 = replace(
                sc.physics_v2 or PhysicsV2Config.chopstick_v40(),
                sensor_fault_radar_stuck_time_s=t_flt,
                sensor_fault_plume_multipath_enabled=True,
            )
            kind = "radar_stuck"
        else:
            sign_b = 1.0 if ((i // 2) % 2 == 0) else -1.0
            pv2 = replace(
                sc.physics_v2 or PhysicsV2Config.chopstick_v40(),
                sensor_fault_radar_bias_time_s=t_flt,
                sensor_fault_radar_bias_m=sign_b * float(rng.uniform(4.5, 9.0)),
                sensor_fault_plume_multipath_enabled=True,
            )
            kind = "radar_bias"
        cases.append(
            replace(
                sc,
                name=f"catchf40-s4-sens-{i + 1:02d}",
                seed=420_400 + i,
                physics_v2=pv2,
                suite_metadata={
                    "suite": "catch-fault-40",
                    "stratum": "S4-Catch-SensorFault",
                    "fault_kind": kind,
                    "fault_time_s": t_flt,
                },
            )
        )
    return cases


MC_V65_RTLS_64D_NAMES: tuple[str, ...] = MC_1000_SCALAR_NAMES + (
    # 55-64: v6.5.0 L16.1 independent upper-wind shear, multi-azimuth/latitude, POGO, transonic, TPS
    "upper_wind_azimuth_deg",
    "launch_azimuth_deg",
    "launch_latitude_deg",
    "pogo_freq_hz",
    "pogo_damping_zeta",
    "pogo_coupling_gain",
    "transonic_cp_shift_m",
    "tps_emissivity_scale",
    "jet_shear_peak_m_s",
    "jet_shear_azimuth_deg",
)

MC_V65_ASDS_38D_NAMES: tuple[str, ...] = (
    # 0-21: Core marine, weather, vehicle, sensor
    "hs_m",
    "surface_wind_m_s",
    "dryden_sigma_m_s",
    "tp_residual_s",
    "jonswap_gamma",
    "wave_heading_deg",
    "barge_heading_deg",
    "rao_scale",
    "wind_azimuth_deg",
    "wind_aloft_ratio",
    "wind_forecast_err_m_s",
    "density_scale",
    "thrust_scale",
    "drag_scale",
    "booster_dry_mass_scale",
    "inertia_lat_scale",
    "flex_freq_mode1_scale",
    "flex_freq_mode2_scale",
    "gyro_bias_deg_s",
    "datalink_dropout_rate",
    "gps_blackout_u",
    "sensor_noise_scale",
    # 22-37: Wet deck, directional spread, DP drift, independent upper-wind shear & v6.5 physics
    "deck_friction_mu",
    "directional_spread_deg",
    "dp_drift_amp_m",
    "dp_drift_period_s",
    "upper_wind_azimuth_deg",
    "pogo_freq_hz",
    "pogo_coupling_gain",
    "transonic_cp_shift_m",
    "slosh_baffle_damping_scale",
    "srp_shield_scale",
    "ground_effect_scale",
    "propellant_load_scale",
    "inertia_roll_scale",
    "engine_ignition_delay_s",
    "jet_shear_peak_m_s",
    "jet_shear_azimuth_deg",
)


def sample_mc_v65_rtls_64d_lhs(
    *,
    n_replicates: int = 4,
    per_replicate: int = 100,
    root_seed: int = 202665,
) -> NDArray[np.float64]:
    """L16.1 64-scalar Joint Cholesky Iman-Conover Replicated LHS matrix for DM100-R v6.5 RTLS.

    Extends the 54-scalar RTLS envelope with 10 additional physical & mission scalars (independent
    upper-wind azimuth removing directional wind lock, stratified launch azimuth & latitude,
    POGO, transonic CP shift, TPS emissivity, and jetstream shear) and enforces ALL physical
    cross-correlations simultaneously via joint Cholesky rank correlation.
    """
    n_dim = len(MC_V65_RTLS_64D_NAMES)
    assert n_dim == 64
    idx = {name: i for i, name in enumerate(MC_V65_RTLS_64D_NAMES)}
    # Correlated subset indices (exact joint Cholesky block; keeps signed wind distinct)
    # We include |wind_ground| as an auxiliary driver column during Cholesky correlation!
    corr_names = [
        "dryden_sigma_m_s",
        "surface_temp_offset_k",
        "surface_pressure_offset_pa",
        "booster_dry_mass_scale",
        "inertia_lat_scale",
        "inertia_roll_scale",
        "flex_freq_mode1_scale",
        "flex_freq_mode2_scale",
        "jet_shear_peak_m_s",
    ]
    c_idx = [idx[nm] for nm in corr_names]
    # Auxiliary columns appended at end of Cholesky block: abs_wind_ground, abs_wind_aloft
    d_blk = len(c_idx) + 2
    r_blk = np.eye(d_blk, dtype=np.float64)
    # 0=dryden, 1=T0, 2=P0, 3=dry_mass, 4=I_lat, 5=I_roll, 6=f1, 7=f2, 8=jet_shear, 9=|wg|, 10=|wa|
    r_blk[0, 9] = r_blk[9, 0] = 0.65
    r_blk[1, 2] = r_blk[2, 1] = -0.35
    r_blk[3, 4] = r_blk[4, 3] = 0.70
    r_blk[3, 5] = r_blk[5, 3] = 0.70
    r_blk[4, 5] = r_blk[5, 4] = 0.65
    r_blk[6, 7] = r_blk[7, 6] = 0.80
    r_blk[8, 10] = r_blk[10, 8] = 0.60

    root_ss = np.random.SeedSequence(int(root_seed))
    rep_seeds = root_ss.spawn(n_replicates)
    blocks: list[NDArray[np.float64]] = []

    for r_ss in rep_seeds:
        rng = np.random.default_rng(r_ss)
        u = _lhs_uniform(per_replicate, n_dim, rng)
        x = np.empty((per_replicate, n_dim), dtype=np.float64)

        # Base 54 marginals (exact untruncated Normal / physical floors)
        x[:, 0] = norm.ppf(u[:, 0]) * 2.67
        x[:, 1] = norm.ppf(u[:, 1]) * 6.67
        x[:, 2] = norm.ppf(u[:, 2]) * 0.67
        x[:, 3] = norm.ppf(u[:, 3]) * 0.83
        x[:, 4] = norm.ppf(0.5 + 0.5 * u[:, 4]) * 1.67
        x[:, 5] = u[:, 5] * 360.0
        x[:, 6] = 1.0 + 1.5 * u[:, 6]
        x[:, 7] = norm.ppf(u[:, 7]) * 6.0
        x[:, 8] = norm.ppf(u[:, 8]) * 1_200.0
        x[:, 9] = np.maximum(0.85, 1.0 + norm.ppf(u[:, 9]) * 0.012)
        x[:, 10] = np.maximum(0.90, 1.0 + norm.ppf(u[:, 10]) * 0.00333)
        x[:, 11] = np.maximum(0.95, 1.0 + norm.ppf(u[:, 11]) * 0.001)
        x[:, 12] = np.maximum(0.85, 1.0 + norm.ppf(u[:, 12]) * 0.01)
        x[:, 13] = np.maximum(0.85, 1.0 + norm.ppf(u[:, 13]) * 0.01)
        for eng_i in range(7):
            x[:, 14 + eng_i] = np.maximum(0.90, 1.0 + norm.ppf(u[:, 14 + eng_i]) * 0.005)
        x[:, 21] = np.maximum(0.90, 1.0 + norm.ppf(u[:, 21]) * 0.00833)
        x[:, 22] = np.maximum(0.70, 1.0 + norm.ppf(u[:, 22]) * 0.0333)
        x[:, 23] = u[:, 23] * 0.040
        x[:, 24] = np.maximum(0.70, 1.0 + norm.ppf(u[:, 24]) * 0.0333)
        x[:, 25] = np.maximum(0.70, 1.0 + norm.ppf(u[:, 25]) * 0.0333)
        x[:, 26] = np.maximum(0.70, 1.0 + norm.ppf(u[:, 26]) * 0.0667)
        x[:, 27] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 27]) * 0.050)
        x[:, 28] = np.maximum(0.40, 1.0 + norm.ppf(u[:, 28]) * 0.0833)
        x[:, 29] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 29]) * 0.15)
        x[:, 30] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 30]) * 0.15)
        x[:, 31] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 31]) * 0.15)
        for ax_i in range(3):
            x[:, 32 + ax_i] = norm.ppf(u[:, 32 + ax_i]) * 0.010
            x[:, 35 + ax_i] = norm.ppf(u[:, 35 + ax_i]) * 5.0
        x[:, 38] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 38]) * 0.15)
        x[:, 39] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 39]) * 0.15)
        x[:, 40] = norm.ppf(u[:, 40]) * 66.7
        x[:, 41] = norm.ppf(u[:, 41]) * 66.7
        x[:, 42] = norm.ppf(u[:, 42]) * 0.0167
        x[:, 43] = norm.ppf(u[:, 43]) * 0.0167
        x[:, 44] = u[:, 44] * 0.08
        x[:, 45] = np.floor(u[:, 45] * 3.0).clip(0.0, 2.0)
        x[:, 46] = u[:, 46] * 30.0
        x[:, 47] = norm.ppf(u[:, 47]) * 833.0
        x[:, 48] = u[:, 48] * 2.5
        x[:, 49] = u[:, 49] * 360.0
        for leg_i in range(4):
            x[:, 50 + leg_i] = np.maximum(0.75, 1.0 + norm.ppf(u[:, 50 + leg_i]) * 0.0167)

        # New 10 v6.5 dimensions (54..63)
        x[:, 54] = u[:, 54] * 360.0  # independent upper_wind_azimuth_deg
        # Stratified 70% East (90 deg) / 30% Polar SSO (213 deg +/- 1.5 deg)
        x[:, 55] = np.where(u[:, 55] < 0.70, 90.0, 211.5 + 3.0 * ((u[:, 55] - 0.70) / 0.30))
        # Stratified launch latitude across operational sites (28.5..46.0 deg)
        x[:, 56] = 28.5 + 17.5 * u[:, 56]
        x[:, 57] = 14.5 + 6.5 * u[:, 57]  # pogo_freq_hz
        x[:, 58] = 0.048 + 0.034 * u[:, 58]  # pogo_damping_zeta
        x[:, 59] = 0.018 + 0.014 * u[:, 59]  # pogo_coupling_gain
        x[:, 60] = 1.05 + 0.55 * u[:, 60]  # transonic_cp_shift_m
        x[:, 61] = np.clip(1.0 + norm.ppf(u[:, 61]) * 0.05, 0.85, 1.15)  # tps_emissivity_scale
        x[:, 62] = norm.ppf(0.5 + 0.5 * u[:, 62]) * 6.0  # jet_shear_peak_m_s >= 0
        x[:, 63] = u[:, 63] * 360.0  # jet_shear_azimuth_deg

        # Joint Cholesky rank correlation on correlated block (preserving signed wind directions!)
        wg_signs = np.where(x[:, 0] >= 0.0, 1.0, -1.0)
        wa_signs = np.where(x[:, 1] >= 0.0, 1.0, -1.0)
        blk = np.column_stack([x[:, c_idx], np.abs(x[:, 0]), np.abs(x[:, 1])])
        blk_corr = iman_conover_joint_cholesky(blk, r_blk, rng)
        for loc_j, glob_j in enumerate(c_idx):
            x[:, glob_j] = blk_corr[:, loc_j]
        x[:, 0] = wg_signs * blk_corr[:, len(c_idx)]
        x[:, 1] = wa_signs * blk_corr[:, len(c_idx) + 1]

        blocks.append(x)

    return np.vstack(blocks)


def build_mc_v65_rtls_suite(
    *,
    n_replicates: int = 4,
    per_replicate: int = 100,
    root_seed: int = 202665,
    name_prefix: str = "mcv65rtls",
    suite_name: str = "mc-v65-rtls",
) -> list[Scenario3D]:
    """L16.1 64D Joint Cholesky LHS RTLS + Polar-SSO suite for DM100-R v6.5 (default 400 cases)."""
    mat = sample_mc_v65_rtls_64d_lhs(
        n_replicates=n_replicates, per_replicate=per_replicate, root_seed=root_seed
    )
    aux_rng = np.random.default_rng(np.random.SeedSequence([int(root_seed), 6564]))
    base_phys = PhysicsV2Config.full_v32()
    base_gnc = GncV2Config.dm100r_v65()
    cases: list[Scenario3D] = []

    for global_idx in range(mat.shape[0]):
        rep_id = global_idx // per_replicate
        rep_case = global_idx % per_replicate
        row = mat[global_idx]

        az_g = radians(float(row[5]))
        az_u = radians(float(row[54]))  # Independent upper-altitude wind shear azimuth!
        wg = float(row[0])
        wa = float(row[1])
        we = float(row[2])
        wz = float(row[3])
        wx_a, wx_f = _prof_unclipped(wg * cos(az_g), wa * cos(az_u), we * cos(az_g))
        wy_a, wy_f = _prof_unclipped(wg * sin(az_g), wa * sin(az_u), we * sin(az_g))

        comm_steps = int(round(float(row[45])))
        obs_delay = 1 if comm_steps >= 1 else 0
        act_delay = 1 if comm_steps >= 2 else 0
        launch_az = float(row[55])
        launch_lat = float(row[56])

        pv2 = replace(
            base_phys,
            booster_dry_mass_scale=float(row[10]),
            engine_thrust_bias_7=tuple(float(row[14 + j]) for j in range(7)),  # type: ignore[arg-type]
            flex_freq_mode1_scale=float(row[24]),
            flex_freq_mode2_scale=float(row[25]),
            slosh_baffle_damping_scale=float(row[26]),
            srp_shield_scale=float(row[27]),
            ground_effect_coeff=0.07 * float(row[28]),
            dryden_sigma_m_s=float(row[6]),
            radar_alt_noise_scale=float(row[31]),
            gyro_arw_scale=float(row[38]),
            accel_vrw_scale=float(row[39]),
            gyro_scale_err_ppm=float(row[40]),
            accel_scale_err_ppm=float(row[41]),
            gyro_nonortho_deg=float(row[42]),
            accel_nonortho_deg=float(row[43]),
            gps_blackout_duration_s=float(row[46]),
            pad_slope_deg=float(row[48]),
            pad_slope_azimuth_deg=float(row[49]),
            leg_stiffness_scale_4=tuple(float(row[50 + j]) for j in range(4)),  # type: ignore[arg-type]
            launch_azimuth_deg=launch_az,
            pogo_freq_hz=float(row[57]),
            pogo_damping_zeta=float(row[58]),
            pogo_coupling_gain=float(row[59]),
            transonic_cp_shift_m=float(row[60]),
            jet_shear_peak_m_s=float(row[62]),
            jet_shear_azimuth_deg=float(row[63]),
        )
        gv2 = replace(base_gnc, launch_azimuth_deg=launch_az)
        sensors = SensorConfig3D(
            position_noise_m=0.5 * float(row[29]),
            velocity_noise_m_s=0.15 * float(row[30]),
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.05,
            accel_noise_m_s2=0.05,
            gyro_bias_deg_s=(float(row[32]), float(row[33]), float(row[34])),
            accel_bias_m_s2=(
                float(row[35]) * 1e-3 * G0,
                float(row[36]) * 1e-3 * G0,
                float(row[37]) * 1e-3 * G0,
            ),
            dropout_rate=float(row[44]),
            observation_delay_steps=obs_delay,
            action_delay_steps=act_delay,
        )
        x_disp = {nm: float(row[j]) for j, nm in enumerate(MC_V65_RTLS_64D_NAMES)}
        cases.append(
            Scenario3D(
                name=f"{name_prefix}-r{rep_id:02d}-c{rep_case:03d}",
                atmosphere=Atmosphere3DSettings(
                    sea_level_temperature_k=288.15 + float(row[7]),
                    sea_level_pressure_pa=101_325.0 + float(row[8]),
                    latitude_deg=launch_lat,
                    coriolis_enabled=True,
                    density_scale=1.0,
                    upper_air_density_scale=float(row[9]),
                ),
                wind=Wind3DConfig(
                    wind_x_profile=wx_a,
                    wind_y_profile=wy_a,
                    wind_z_profile=((0.0, wz), (100_000.0, wz)),
                    forecast_wind_x_profile=wx_f,
                    forecast_wind_y_profile=wy_f,
                    gust_amplitude_m_s=float(row[4]),
                    gust_azimuth_rad=float(aux_rng.uniform(0.0, 2.0 * pi)),
                    gust_start_s=float(aux_rng.uniform(25.0, 480.0)),
                    gust_duration_s=90.0,
                    gust_altitude_center_m=float(aux_rng.uniform(2_000.0, 20_000.0)),
                ),
                disturbances=Disturbances3D(
                    thrust_scale=float(row[21]),
                    drag_scale=float(row[22]),
                    initial_mass_scale=1.0,
                    inertia_scale=float(row[12]),
                    inertia_roll_scale=float(row[13]),
                    propellant_load_scale=float(row[11]),
                    engine_lag_s=float(row[23]),
                    roll_disturbance_torque_nm=float(row[47]),
                    roll_disturbance_start_s=float(aux_rng.uniform(260.0, 470.0)),
                    roll_disturbance_duration_s=4.0,
                ),
                sensors=sensors,
                seed=root_seed + 10_000 + global_idx,
                physics_v2=pv2,
                gnc_v2=gv2,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": suite_name,
                    "replicate_id": rep_id,
                    "replicate_case": rep_case,
                    "dim": 64,
                    "x_disp": x_disp,
                },
            )
        )
    return cases


def sample_mc_v65_asds_38d_lhs(
    *,
    n_replicates: int = 4,
    per_replicate: int = 50,
    root_seed: int = 202666,
) -> NDArray[np.float64]:
    """L16.1 38-scalar Joint Cholesky Replicated LHS for Wet ASDS (`rho(Hs, mu_wet) = -0.55`)."""
    n_dim = len(MC_V65_ASDS_38D_NAMES)
    assert n_dim == 38
    # Joint Cholesky block on correlated marine + structural columns:
    # 0=hs_m, 1=surface_wind_m_s, 2=dryden_sigma_m_s, 22=deck_friction_mu,
    # 14=booster_dry_mass_scale, 15=inertia_lat_scale, 34=inertia_roll_scale,
    # 16=flex_freq_mode1_scale, 17=flex_freq_mode2_scale
    c_idx = [0, 1, 2, 22, 14, 15, 34, 16, 17]
    r_blk = np.eye(len(c_idx), dtype=np.float64)
    # Hs <-> surface_wind (+0.70), surface_wind <-> dryden (+0.65), Hs <-> dryden (+0.45)
    r_blk[0, 1] = r_blk[1, 0] = 0.70
    r_blk[1, 2] = r_blk[2, 1] = 0.65
    r_blk[0, 2] = r_blk[2, 0] = 0.45
    # Exact physical marine spray coupling: Hs <-> mu_wet (-0.55), wind <-> mu_wet (-0.35)
    r_blk[0, 3] = r_blk[3, 0] = -0.55
    r_blk[1, 3] = r_blk[3, 1] = -0.35
    # Mass <-> Inertia (+0.70) & Flex f1 <-> f2 (+0.80)
    r_blk[4, 5] = r_blk[5, 4] = 0.70
    r_blk[4, 6] = r_blk[6, 4] = 0.70
    r_blk[5, 6] = r_blk[6, 5] = 0.65
    r_blk[7, 8] = r_blk[8, 7] = 0.80

    root_ss = np.random.SeedSequence(int(root_seed))
    rep_seeds = root_ss.spawn(n_replicates)
    blocks: list[NDArray[np.float64]] = []
    for r_ss in rep_seeds:
        rng = np.random.default_rng(r_ss)
        u = _lhs_uniform(per_replicate, n_dim, rng)
        x = np.empty((per_replicate, n_dim), dtype=np.float64)

        x[:, 0] = 0.5 + 2.0 * u[:, 0]  # hs_m [0.5, 2.5]
        x[:, 1] = np.clip(norm.ppf(u[:, 1]) * 2.2 + 5.2, 0.5, 10.5)  # surface_wind
        x[:, 2] = np.clip(norm.ppf(u[:, 2]) * 0.55 + 1.75, 0.8, 3.2)  # dryden_sigma
        x[:, 3] = norm.ppf(u[:, 3]) * 0.45  # tp_residual_s
        x[:, 4] = 2.5 + 1.5 * u[:, 4]  # jonswap_gamma
        x[:, 5] = 360.0 * u[:, 5]  # wave_heading_deg
        x[:, 6] = 360.0 * u[:, 6]  # barge_heading_deg
        x[:, 7] = np.clip(1.0 + norm.ppf(u[:, 7]) * 0.06, 0.85, 1.15)  # rao_scale
        x[:, 8] = 360.0 * u[:, 8]  # wind_azimuth_deg
        x[:, 9] = np.clip(2.0 + norm.ppf(u[:, 9]) * 0.35, 1.2, 2.8)  # wind_aloft_ratio
        x[:, 10] = np.clip(norm.ppf(u[:, 10]) * 0.9, -2.5, 2.5)  # wind_forecast_err
        x[:, 11] = np.clip(1.0 + norm.ppf(u[:, 11]) * 0.025, 0.92, 1.08)  # density_scale
        x[:, 12] = np.clip(1.0 + norm.ppf(u[:, 12]) * 0.008, 0.975, 1.025)  # thrust_scale
        x[:, 13] = np.clip(1.0 + norm.ppf(u[:, 13]) * 0.04, 0.88, 1.12)  # drag_scale
        x[:, 14] = np.clip(1.0 + norm.ppf(u[:, 14]) * 0.0025, 0.992, 1.008)  # dry_mass
        x[:, 15] = np.clip(1.0 + norm.ppf(u[:, 15]) * 0.015, 0.95, 1.05)  # inertia_lat
        x[:, 16] = np.clip(1.0 + norm.ppf(u[:, 16]) * 0.04, 0.88, 1.12)  # flex f1
        x[:, 17] = np.clip(1.0 + norm.ppf(u[:, 17]) * 0.04, 0.88, 1.12)  # flex f2
        x[:, 18] = np.clip(norm.ppf(u[:, 18]) * 0.012 + 0.02, 0.005, 0.055)  # gyro_bias
        x[:, 19] = 0.01 + 0.05 * u[:, 19]  # datalink_dropout_rate
        x[:, 20] = u[:, 20]  # gps_blackout_u
        x[:, 21] = np.clip(1.0 + norm.ppf(u[:, 21]) * 0.25, 0.5, 1.7)  # sensor_noise_scale
        x[:, 22] = 0.25 + 0.15 * u[:, 22]  # deck_friction_mu [0.25, 0.40]
        x[:, 23] = 20.0 + 15.0 * u[:, 23]  # directional_spread_deg
        x[:, 24] = 0.8 + 1.4 * u[:, 24]  # dp_drift_amp_m
        x[:, 25] = 55.0 + 25.0 * u[:, 25]  # dp_drift_period_s
        x[:, 26] = 360.0 * u[:, 26]  # independent upper_wind_azimuth_deg
        x[:, 27] = 15.0 + 6.0 * u[:, 27]  # pogo_freq_hz
        x[:, 28] = 0.018 + 0.014 * u[:, 28]  # pogo_coupling_gain
        x[:, 29] = 1.0 + 0.55 * u[:, 29]  # transonic_cp_shift_m
        x[:, 30] = np.maximum(0.70, 1.0 + norm.ppf(u[:, 30]) * 0.06)  # slosh_baffle
        x[:, 31] = np.maximum(0.50, 1.0 + norm.ppf(u[:, 31]) * 0.05)  # srp_shield
        x[:, 32] = np.maximum(0.40, 1.0 + norm.ppf(u[:, 32]) * 0.08)  # ground_effect
        x[:, 33] = np.maximum(0.95, 1.0 + norm.ppf(u[:, 33]) * 0.001)  # prop_load
        x[:, 34] = np.clip(1.0 + norm.ppf(u[:, 34]) * 0.015, 0.95, 1.05)  # inertia_roll
        x[:, 35] = u[:, 35] * 0.030  # engine_ignition_delay_s
        x[:, 36] = norm.ppf(0.5 + 0.5 * u[:, 36]) * 5.0  # jet_shear_peak_m_s
        x[:, 37] = 360.0 * u[:, 37]  # jet_shear_azimuth_deg

        x[:, c_idx] = iman_conover_joint_cholesky(x[:, c_idx], r_blk, rng)
        blocks.append(x)

    return np.vstack(blocks)


def build_mc_v65_asds_wet_suite(
    *,
    n_replicates: int = 4,
    per_replicate: int = 50,
    root_seed: int = 202666,
    name_prefix: str = "mcv65asds",
    suite_name: str = "mc-v65-asds-wet",
    wave_seed_base: int = 650_000,
) -> list[Scenario3D]:
    """L16.1 38D Joint Cholesky Wet ASDS suite for DM100-R-ASDS v6.5 (default 200 cases)."""
    mat = sample_mc_v65_asds_38d_lhs(
        n_replicates=n_replicates, per_replicate=per_replicate, root_seed=root_seed
    )
    base_phys = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=3)
    base_gnc = GncV2Config.dm100r_asds_wet_v65()
    cases: list[Scenario3D] = []

    for global_idx in range(mat.shape[0]):
        rep_id = global_idx // per_replicate
        local_i = global_idx % per_replicate
        row = mat[global_idx]
        hs_i = float(row[0])
        ss_band = 2 if hs_i < 1.0 else (3 if hs_i < 1.75 else 4)
        tp_i = float(np.clip(4.9 + 1.9 * hs_i + float(row[3]), 4.5, 11.2))
        vg_i = float(row[1])
        az_g = radians(float(row[8]))
        az_u = radians(float(row[26]))  # Independent upper wind azimuth!
        va_i = min(22.0, vg_i * float(row[9]))
        wx_a, wx_f = _prof_unclipped(vg_i * cos(az_g), va_i * cos(az_u), float(row[10]))
        wy_a, wy_f = _prof_unclipped(vg_i * sin(az_g), va_i * sin(az_u), -0.5 * float(row[10]))
        bo_i = float(15.0 + 20.0 * ((row[20] - 0.80) / 0.20)) if row[20] > 0.80 else 0.0
        gb_i = float(row[18])
        sc_i = float(row[21])

        pv2 = replace(
            base_phys,
            asds_sea_state=ss_band,
            asds_hs_m=hs_i,
            asds_tp_s=tp_i,
            asds_gamma=float(row[4]),
            asds_wave_heading_deg=float(row[5]),
            asds_barge_heading_deg=float(row[6]),
            asds_rao_scale=float(row[7]),
            asds_wave_seed=wave_seed_base + global_idx,
            asds_datalink_delay_steps=2 + (global_idx % 3),
            asds_datalink_dropout_rate=float(row[19]),
            asds_deck_friction_mu=float(row[22]),
            asds_directional_spread_deg=float(row[23]),
            asds_dp_drift_amp_m=float(row[24]),
            asds_dp_drift_period_s=float(row[25]),
            dryden_sigma_m_s=float(row[2]),
            booster_dry_mass_scale=float(row[14]),
            flex_freq_mode1_scale=float(row[16]),
            flex_freq_mode2_scale=float(row[17]),
            gps_blackout_duration_s=bo_i,
            pogo_enabled=True,
            pogo_freq_hz=float(row[27]),
            pogo_coupling_gain=float(row[28]),
            transonic_cp_jump_enabled=True,
            transonic_cp_shift_m=float(row[29]),
            slosh_baffle_damping_scale=float(row[30]),
            srp_shield_scale=float(row[31]),
            ground_effect_coeff=0.07 * float(row[32]),
            jet_shear_peak_m_s=float(row[36]),
            jet_shear_azimuth_deg=float(row[37]),
        )
        sensors = SensorConfig3D(
            position_noise_m=0.5 * sc_i,
            velocity_noise_m_s=0.15 * sc_i,
            attitude_noise_deg=0.05 * sc_i,
            gyro_noise_deg_s=0.04 * sc_i,
            accel_noise_m_s2=0.04 * sc_i,
            gyro_bias_deg_s=(gb_i, -gb_i, 0.8 * gb_i),
            dropout_rate=0.04,
            observation_delay_steps=int(global_idx % 2),
            action_delay_steps=0,
        )
        x_disp = {nm: float(row[j]) for j, nm in enumerate(MC_V65_ASDS_38D_NAMES)}
        cases.append(
            Scenario3D(
                name=f"{name_prefix}-r{rep_id:02d}-{local_i + 1:03d}",
                atmosphere=Atmosphere3DSettings(
                    latitude_deg=37.0,
                    coriolis_enabled=True,
                    density_scale=float(row[11]),
                ),
                wind=Wind3DConfig(
                    wind_x_profile=wx_a,
                    wind_y_profile=wy_a,
                    wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
                    forecast_wind_x_profile=wx_f,
                    forecast_wind_y_profile=wy_f,
                ),
                disturbances=Disturbances3D(
                    thrust_scale=float(row[12]),
                    drag_scale=float(row[13]),
                    initial_mass_scale=1.0,
                    inertia_scale=float(row[15]),
                    inertia_roll_scale=float(row[34]),
                    propellant_load_scale=float(row[33]),
                    engine_lag_s=float(row[35]),
                ),
                sensors=sensors,
                seed=wave_seed_base + global_idx,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="ASDS",
                suite_metadata={
                    "suite": suite_name,
                    "replicate_id": rep_id,
                    "sea_state_band": f"SS{ss_band}",
                    "hs_m": hs_i,
                    "tp_s": tp_i,
                    "deck_friction_mu": float(row[22]),
                    "dim": 38,
                    "x_disp": x_disp,
                },
            )
        )
    return cases


def evaluate_causal_mode_oracle(scenario: Scenario3D, summary: dict[str, Any]) -> dict[str, Any]:
    """L16.3 Causal Mission-Mode Oracle for Strata 1-2 boundary-window & compound-fault cases.

    Instead of brittle hardcoded `t_eo` cutoffs that conflate physics dispersions with FDIR error,
    verifies causal mode consistency from observable post-flight separation propellant & outcome:
      - `RTLS` valid iff `requirements_passed` with `outcome == "landed"` and prop >= 0
      - `ASDS` valid iff ASDS fallback was enabled and booster landed safely on barge
      - `DOWNRANGE_SPLASHDOWN_ABORT` valid iff early/boundary EO or terminal wave-off occurred and
        vehicle executed controlled splashdown / off-pad divert without false abort on healthy fuel.
    """
    mode = str(summary.get("mission_mode", "RTLS"))
    outcome = str(summary.get("outcome", "unknown"))
    passed = bool(summary.get("requirements_passed", False))
    expected = scenario.expected_mission_mode
    auton = summary.get("v65_autonomy_metrics") or {}
    wave_off = bool(auton.get("wave_off_divert", False))
    rtls_to_asds = bool(auton.get("rtls_to_asds_divert", False))

    if expected == "WAVE_OFF":
        pos_xy = summary.get("pos_xy_m") or summary.get("final_pos_xy_m")
        r_clear = (
            float(np.hypot(float(pos_xy[0]), float(pos_xy[1])))
            if pos_xy is not None and len(pos_xy) == 2
            else 0.0
        )
        ok = wave_off and (mode == "DOWNRANGE_SPLASHDOWN_ABORT") and (r_clear >= 18.0)
        return {
            "oracle_passed": ok,
            "mode": mode,
            "expected": expected,
            "wave_off_divert": wave_off,
            "pad_clearance_m": r_clear,
        }
    if expected in ("RTLS", "ASDS", "DOWNRANGE_SPLASHDOWN_ABORT"):
        ok = (mode == expected) and passed
        return {"oracle_passed": ok, "mode": mode, "expected": expected, "passed": passed}
    # Boundary / flexible oracle (expected is None or "CAUSAL_BOUNDARY"):
    if mode == "RTLS":
        ok = passed and (outcome == "landed")
    elif mode == "ASDS":
        asds_en = bool(scenario.gnc_v2 and scenario.gnc_v2.use_asds_landing)
        ok = passed and (outcome == "landed") and (rtls_to_asds or asds_en)
    elif mode == "DOWNRANGE_SPLASHDOWN_ABORT":
        ok = passed and (outcome == "splashdown_abort")
    else:
        ok = passed
    return {
        "oracle_passed": ok,
        "mode": mode,
        "expected": expected or "CAUSAL_BOUNDARY",
        "outcome": outcome,
        "passed": passed,
    }


def build_fault_compound_80_suite(*, root_seed: int = 202680) -> list[Scenario3D]:
    """B10 + L16.3: 80-case Compound Multi-Fault & 50 m/s Winter Jetstream Suite (4 strata x 20).

    Uses untruncated LHS environmental dispersions (fixing L16.3 truncation bias):
      - S1 (20): Simultaneous Ascent Engine-Out (boundary window 48-76 s) + Aero-Glide Fin-Jam
      - S2 (20): Reentry GPS Blackout (30-50 s) + Slow/Med Gyro Ramp (0.15-0.80 deg/s^2, CUSUM)
                 + Sloped Pad / Radar Bias
      - S3 (20): Extreme Winter Jetstream (45-52 m/s @ 10.5 km, independent shear azimuth)
                 + Dryden Turbulence + Transonic CP Shift
      - S4 (20): 10 Autonomous RTLS->ASDS Divert (B08) + 10 Terminal Wave-Off Gear-Fail (B09)
    """
    rng = np.random.default_rng(np.random.SeedSequence([int(root_seed), 6580]))
    base_phys = PhysicsV2Config.full_v32()
    base_gnc = GncV2Config.dm100r_v65()
    cases: list[Scenario3D] = []

    def _draw_untruncated_env() -> tuple[
        Atmosphere3DSettings, Wind3DConfig, Disturbances3D, SensorConfig3D, dict[str, Any]
    ]:
        az_g = float(rng.uniform(0.0, 2.0 * pi))
        az_u = float(rng.uniform(0.0, 2.0 * pi))
        wg = float(rng.normal(0.0, 2.2))
        wa = float(rng.normal(0.0, 5.5))
        we = float(rng.normal(0.0, 0.6))
        wx_a, wx_f = _prof_unclipped(wg * cos(az_g), wa * cos(az_u), we * cos(az_g))
        wy_a, wy_f = _prof_unclipped(wg * sin(az_g), wa * sin(az_u), we * sin(az_g))
        atmo = Atmosphere3DSettings(
            sea_level_temperature_k=288.15 + float(rng.normal(0.0, 4.5)),
            sea_level_pressure_pa=101_325.0 + float(rng.normal(0.0, 900.0)),
            latitude_deg=37.0,
            coriolis_enabled=True,
            upper_air_density_scale=max(0.92, 1.0 + float(rng.normal(0.0, 0.010))),
        )
        wind = Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, float(rng.normal(0.0, 0.4))), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )
        dist = Disturbances3D(
            thrust_scale=max(0.96, 1.0 + float(rng.normal(0.0, 0.007))),
            drag_scale=max(0.85, 1.0 + float(rng.normal(0.0, 0.030))),
            inertia_scale=max(0.92, 1.0 + float(rng.normal(0.0, 0.008))),
            engine_lag_s=float(rng.uniform(0.0, 0.025)),
        )
        sens = SensorConfig3D(
            position_noise_m=0.5,
            velocity_noise_m_s=0.15,
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.05,
            accel_noise_m_s2=0.05,
            gyro_bias_deg_s=(
                float(rng.normal(0.0, 0.010)),
                float(rng.normal(0.0, 0.010)),
                float(rng.normal(0.0, 0.010)),
            ),
            dropout_rate=float(rng.uniform(0.0, 0.04)),
            observation_delay_steps=1,
            action_delay_steps=0,
        )
        pkw: dict[str, Any] = {
            "dryden_sigma_m_s": float(rng.uniform(1.0, 2.0)),
            "pad_slope_deg": float(rng.uniform(0.0, 2.0)),
            "pad_slope_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "gps_blackout_duration_s": float(rng.uniform(0.0, 15.0)),
            "transonic_cp_shift_m": float(rng.uniform(1.1, 1.5)),
        }
        return atmo, wind, dist, sens, pkw

    # S1: 20 Compound Ascent EO (boundary 48-76 s) + Aero-Glide Fin-Jam
    for i in range(20):
        atmo, wind, dist, sens, pkw = _draw_untruncated_env()
        eng_idx = 1 + (i % 6)
        t_eo = 48.0 + 28.0 * (i / 19.0)
        fin_idx = i % 4
        jam_deg = (1.0 if (i % 2 == 0) else -1.0) * float(rng.uniform(5.5, 8.5))
        pv2 = replace(
            base_phys,
            **pkw,
            engine_out_index=eng_idx,
            engine_out_time_s=t_eo,
            engine_out_spindown_tau_s=0.25,
            fin_jam_index=fin_idx,
            fin_jam_phase="aero_glide",
            fin_jam_phase_elapsed_s=5.0,
            fin_jam_angle_deg=jam_deg,
        )
        cases.append(
            Scenario3D(
                name=f"fc80-s1-eo-finjam-{i + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sens,
                seed=root_seed + 100 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode=None,  # Evaluated via L16.3 causal mode oracle
                suite_metadata={
                    "suite": "fault-compound-80",
                    "stratum": "S1-Compound-EO-FinJam",
                    "engine_out_index": eng_idx,
                    "engine_out_time_s": t_eo,
                    "fin_jam_index": fin_idx,
                    "fin_jam_angle_deg": jam_deg,
                },
            )
        )

    # S2: 20 Reentry GPS Blackout + Slow/Med Gyro Ramp (CUSUM L10.3) + Radar Bias
    for i in range(20):
        atmo, wind, dist, sens, pkw = _draw_untruncated_env()
        bo_s = float(rng.uniform(30.0, 48.0))
        ramp_rate = (1.0 if (i % 2 == 0) else -1.0) * float(rng.uniform(0.15, 0.80))
        t_ramp = float(rng.uniform(35.0, 380.0))
        t_bias = float(rng.uniform(360.0, 470.0))
        bias_m = (1.0 if ((i // 2) % 2 == 0) else -1.0) * float(rng.uniform(5.0, 9.0))
        pv2 = replace(
            base_phys,
            **{
                **pkw,
                "gps_blackout_duration_s": bo_s,
                "sensor_fault_gyro_ramp_time_s": t_ramp,
                "sensor_fault_gyro_ramp_axis": i % 3,
                "sensor_fault_gyro_ramp_deg_s2": ramp_rate,
                "sensor_fault_radar_bias_time_s": t_bias,
                "sensor_fault_radar_bias_m": bias_m,
            },
        )
        cases.append(
            Scenario3D(
                name=f"fc80-s2-bo-cusum-rad-{i + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sens,
                seed=root_seed + 200 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "fault-compound-80",
                    "stratum": "S2-Blackout-CUSUM-Radar",
                    "gps_blackout_duration_s": bo_s,
                    "gyro_ramp_deg_s2": ramp_rate,
                    "radar_bias_m": bias_m,
                },
            )
        )

    # S3: 20 Extreme Winter Jetstream (45-52 m/s @ 10.5 km, DOLILU balloon forecast + CAT shear)
    for i in range(20):
        atmo, wind, dist, sens, pkw = _draw_untruncated_env()
        jet_peak = 45.0 + 7.0 * (i / 19.0)
        jet_az = float(rng.uniform(0.0, 360.0))
        j_rad = radians(jet_az)
        jx, jy = jet_peak * cos(j_rad), jet_peak * sin(j_rad)
        fc_err_x = float(rng.normal(0.0, 1.8))
        fc_err_y = float(rng.normal(0.0, 1.8))
        wg_x = float(wind.wind_x_profile[0][1])
        wg_y = float(wind.wind_y_profile[0][1])
        wx_jet = (
            (0.0, wg_x),
            (6_000.0, 0.25 * jx),
            (10_500.0, jx),
            (15_000.0, 0.30 * jx),
            (30_000.0, 0.0),
            (100_000.0, 0.0),
        )
        wy_jet = (
            (0.0, wg_y),
            (6_000.0, 0.25 * jy),
            (10_500.0, jy),
            (15_000.0, 0.30 * jy),
            (30_000.0, 0.0),
            (100_000.0, 0.0),
        )
        wx_fc = (
            (0.0, wg_x),
            (6_000.0, 0.25 * jx),
            (10_500.0, jx + fc_err_x),
            (15_000.0, 0.30 * jx),
            (30_000.0, 0.0),
            (100_000.0, 0.0),
        )
        wy_fc = (
            (0.0, wg_y),
            (6_000.0, 0.25 * jy),
            (10_500.0, jy + fc_err_y),
            (15_000.0, 0.30 * jy),
            (30_000.0, 0.0),
            (100_000.0, 0.0),
        )
        wind_jet = Wind3DConfig(
            wind_x_profile=wx_jet,
            wind_y_profile=wy_jet,
            wind_z_profile=wind.wind_z_profile,
            forecast_wind_x_profile=wx_fc,
            forecast_wind_y_profile=wy_fc,
        )
        unfc_shear = float(rng.uniform(4.0, 8.0))
        pv2 = replace(
            base_phys,
            **{
                **pkw,
                "jet_shear_peak_m_s": unfc_shear,
                "jet_shear_azimuth_deg": (jet_az + 45.0) % 360.0,
                "jet_shear_alt_m": 10_500.0,
                "jet_shear_thickness_m": 1_800.0,
                "dryden_sigma_m_s": float(rng.uniform(1.8, 2.5)),
            },
        )
        cases.append(
            Scenario3D(
                name=f"fc80-s3-winterjet-{i + 1:02d}",
                atmosphere=atmo,
                wind=wind_jet,
                disturbances=dist,
                sensors=sens,
                seed=root_seed + 300 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "fault-compound-80",
                    "stratum": "S3-WinterJetstream-50ms",
                    "jet_stream_peak_m_s": jet_peak,
                    "jet_shear_unforecast_m_s": unfc_shear,
                    "jet_shear_azimuth_deg": jet_az,
                },
            )
        )

    # S4a: 10 Autonomous RTLS->ASDS Divert (B08)
    asds_phys = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=3)
    asds_gnc = GncV2Config.dm100r_asds_wet_v65(
        auto_select=True,
        asds_rtls_min_prop_kg=13_800.0,
    )
    for i in range(10):
        atmo, wind, dist, sens, pkw = _draw_untruncated_env()
        pv2 = replace(
            asds_phys,
            asds_wave_seed=root_seed + 400 + i,
            dryden_sigma_m_s=pkw["dryden_sigma_m_s"],
            asds_anchor_xy_m=DM100R_V60_ASDS_ANCHOR_XY_M,
        )
        cases.append(
            Scenario3D(
                name=f"fc80-s4-rtls2asds-{i + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sens,
                seed=root_seed + 400 + i,
                physics_v2=pv2,
                gnc_v2=asds_gnc,
                expected_mission_mode="ASDS",
                suite_metadata={
                    "suite": "fault-compound-80",
                    "stratum": "S4a-B08-RTLS-to-ASDS-Divert",
                },
            )
        )

    # S4b: 10 Terminal Wave-Off Divert on Hardware Gear Deployment Failure (B09)
    for i in range(10):
        atmo, wind, dist, sens, pkw = _draw_untruncated_env()
        pv2 = replace(base_phys, **pkw, gear_deploy_fail=True)
        cases.append(
            Scenario3D(
                name=f"fc80-s4-waveoff-{i + 1:02d}",
                atmosphere=atmo,
                wind=wind,
                disturbances=dist,
                sensors=sens,
                seed=root_seed + 450 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="WAVE_OFF",
                suite_metadata={
                    "suite": "fault-compound-80",
                    "stratum": "S4b-B09-TerminalWaveOff",
                },
            )
        )

    return cases


def _scale_wind_profile_for_go(
    prof: tuple[tuple[float, float], ...],
    scale: float,
    cap: float,
) -> tuple[tuple[float, float], ...]:
    return tuple((alt, float(np.clip(val * scale, -cap, cap))) for alt, val in prof)


def _make_go_winterjet_wind(
    rng: np.random.Generator,
    surf_speed: float,
    jet_peak: float,
    w_err_sigma: float = 1.2,
) -> tuple[Wind3DConfig, float, float]:
    """SpaceX-GO realistic winter jetstream profile (forecast jet + 4-8 m/s unforecast shear)."""
    az_g = float(rng.uniform(0.0, 2.0 * pi))
    az_j = float(rng.uniform(0.0, 2.0 * pi))
    sx, sy = surf_speed * cos(az_g), surf_speed * sin(az_g)
    jx, jy = jet_peak * cos(az_j), jet_peak * sin(az_j)
    ex = float(np.clip(rng.normal(0.0, w_err_sigma), -2.4, 2.4))
    ey = float(np.clip(rng.normal(0.0, w_err_sigma), -2.4, 2.4))
    wx_a = (
        (0.0, sx),
        (2_000.0, 0.85 * sx + 0.18 * jx),
        (7_000.0, 0.30 * sx + 0.65 * jx),
        (10_500.0, jx),
        (15_000.0, 0.30 * jx),
        (30_000.0, 0.0),
        (100_000.0, 0.0),
    )
    wy_a = (
        (0.0, sy),
        (2_000.0, 0.85 * sy + 0.18 * jy),
        (7_000.0, 0.30 * sy + 0.65 * jy),
        (10_500.0, jy),
        (15_000.0, 0.30 * jy),
        (30_000.0, 0.0),
        (100_000.0, 0.0),
    )
    wx_f = tuple((alt, val - ex) if alt <= 15_000.0 else (alt, val) for alt, val in wx_a)
    wy_f = tuple((alt, val - ey) if alt <= 15_000.0 else (alt, val) for alt, val in wy_a)
    wind = Wind3DConfig(
        wind_x_profile=wx_a,
        wind_y_profile=wy_a,
        wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
        forecast_wind_x_profile=wx_f,
        forecast_wind_y_profile=wy_f,
    )
    return wind, float(rng.uniform(4.0, 8.0)), float((np.degrees(az_j) + 45.0) % 360.0)


def _cap_wind_pair_for_go(
    wx: tuple[tuple[float, float], ...],
    wy: tuple[tuple[float, float], ...],
    scale: float,
    cap_aloft: float,
    cap_surf: float,
) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    """Scale and vector-cap a `(wx, wy)` wind profile pair consistently at every altitude node."""
    if not wx or not wy:
        return wx, wy
    out_x: list[tuple[float, float]] = []
    out_y: list[tuple[float, float]] = []
    for idx, ((ax, vx), (_, vy)) in enumerate(zip(wx, wy)):
        sx = float(vx) * scale
        sy = float(vy) * scale
        lim = cap_surf if idx == 0 else cap_aloft
        mag = float(np.hypot(sx, sy))
        if mag > lim and mag > 1e-12:
            fac = lim / mag
            sx *= fac
            sy *= fac
        out_x.append((ax, sx))
        out_y.append((ax, sy))
    return tuple(out_x), tuple(out_y)


def _bound_forecast_wind_error(
    wx: tuple[tuple[float, float], ...],
    wy: tuple[tuple[float, float], ...],
    f_wx: tuple[tuple[float, float], ...],
    f_wy: tuple[tuple[float, float], ...],
    max_err_m_s: float,
) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    """Clamp forecast-vs-actual wind error norm to `<= max_err_m_s` at every altitude node."""
    if not (wx and wy and f_wx and f_wy):
        return f_wx, f_wy
    out_fx: list[tuple[float, float]] = []
    out_fy: list[tuple[float, float]] = []
    for (ax, vx), (_, vy), (_, fx), (_, fy) in zip(wx, wy, f_wx, f_wy):
        dx = float(fx) - float(vx)
        dy = float(fy) - float(vy)
        err = float(np.hypot(dx, dy))
        if err > max_err_m_s and err > 1e-12:
            fac = max_err_m_s / err
            fx = float(vx) + dx * fac
            fy = float(vy) + dy * fac
        out_fx.append((ax, float(fx)))
        out_fy.append((ax, float(fy)))
    return tuple(out_fx), tuple(out_fy)


def _enforce_go_wind(
    sc: Scenario3D,
    *,
    lift_highwind: bool,
    target_surf_m_s: float,
    max_surf_m_s: float = 14.0,
    max_aloft_m_s: float = 48.0,
    max_unforecast_err_m_s: float = 3.5,
    max_jet_shear_m_s: float = 8.0,
    max_dryden_m_s: float = 3.0,
    max_hs_m: float | None = None,
) -> Scenario3D:
    wx = sc.wind.wind_x_profile
    wy = sc.wind.wind_y_profile
    sw = float(np.hypot(wx[0][1], wy[0][1])) if wx and wy else 0.0
    aw = max((float(np.hypot(x, y)) for (_, x), (_, y) in zip(wx, wy)), default=0.0)
    scale = 1.0
    if lift_highwind and sw < target_surf_m_s and sw > 0.25:
        scale = min(target_surf_m_s / sw, max_surf_m_s / sw, max_aloft_m_s / max(aw, 1e-6))
    new_wx, new_wy = _cap_wind_pair_for_go(wx, wy, scale, max_aloft_m_s, max_surf_m_s)
    new_f_wx, new_f_wy = _cap_wind_pair_for_go(
        sc.wind.forecast_wind_x_profile,
        sc.wind.forecast_wind_y_profile,
        scale,
        max_aloft_m_s,
        max_surf_m_s,
    )
    new_f_wx, new_f_wy = _bound_forecast_wind_error(
        new_wx, new_wy, new_f_wx, new_f_wy, max_unforecast_err_m_s
    )
    new_wind = replace(
        sc.wind,
        wind_x_profile=new_wx,
        wind_y_profile=new_wy,
        forecast_wind_x_profile=new_f_wx,
        forecast_wind_y_profile=new_f_wy,
    )
    pv2 = sc.physics_v2
    if pv2 is not None:
        dry_new = min(float(pv2.dryden_sigma_m_s or 0.0), max_dryden_m_s)
        sh_raw = float(pv2.jet_shear_peak_m_s or 0.0)
        sh_new = float(np.clip(sh_raw, -max_jet_shear_m_s, max_jet_shear_m_s))
        kw: dict[str, Any] = {
            "dryden_sigma_m_s": dry_new,
            "jet_shear_peak_m_s": sh_new,
        }
        if max_hs_m is not None:
            hs_new = min(float(pv2.asds_hs_m or 0.0), max_hs_m)
            kw["asds_hs_m"] = hs_new
            kw["asds_sea_state"] = min(int(pv2.asds_sea_state or 3), 4)
        pv2 = replace(pv2, **kw)
    return replace(sc, wind=new_wind, physics_v2=pv2)


def build_go_rtls_highwind_suite() -> list[Scenario3D]:
    """32-case SpaceX-GO RTLS High-Wind, Polar-SSO, Winter Jetstream & Extreme-Dispersion suite."""
    rng = np.random.default_rng(2026910)
    base_phys = PhysicsV2Config.full_v32()
    base_gnc = GncV2Config.dm100r_v65()
    cases: list[Scenario3D] = []

    def _nom_sensors(scale: float = 1.0, dropout: float = 0.04) -> SensorConfig3D:
        return SensorConfig3D(
            position_noise_m=0.5 * scale,
            velocity_noise_m_s=0.15 * scale,
            attitude_noise_deg=0.05 * scale,
            gyro_noise_deg_s=0.04 * scale,
            accel_noise_m_s2=0.04 * scale,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=dropout,
            observation_delay_steps=1,
            action_delay_steps=0,
        )

    def _hw_wind(surf_lo: float, surf_hi: float, aloft_lo: float, aloft_hi: float, err_lim: float) -> Wind3DConfig:
        vg = float(rng.uniform(surf_lo, surf_hi))
        va = float(rng.uniform(max(vg + 4.0, aloft_lo), aloft_hi))
        az_g = float(rng.uniform(0.0, 2.0 * pi))
        az_a = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-err_lim, err_lim))
        ey = float(rng.uniform(-err_lim, err_lim))
        wx_a, wx_f = _prof_unclipped(vg * cos(az_g), va * cos(az_a), ex)
        wy_a, wy_f = _prof_unclipped(vg * sin(az_g), va * sin(az_a), ey)
        return Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )

    # S1: High-Wind LEO (8) + S2: High-Wind Polar-SSO (8)
    for stratum, az_deg, a_lo, a_hi, tag in (
        ("S1-HighWind-LEO", 90.0, 20.0, 32.0, "leo"),
        ("S2-HighWind-PolarSSO", 180.0, 22.0, 36.0, "sso"),
    ):
        for i in range(8):
            wind = _hw_wind(10.5, 14.0, a_lo, a_hi, 2.2)
            pv2 = replace(
                base_phys,
                launch_azimuth_deg=az_deg,
                dryden_sigma_m_s=float(rng.uniform(2.0, 2.8)),
                pad_slope_deg=float(rng.uniform(0.5, 2.2)),
                pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)),
                pogo_freq_hz=float(rng.uniform(15.0, 21.0)),
                pogo_coupling_gain=float(rng.uniform(0.018, 0.032)),
                transonic_cp_shift_m=float(rng.uniform(1.05, 1.55)),
            )
            cases.append(
                Scenario3D(
                    name=f"gortls-hw-{tag}-{i + 1:02d}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                    wind=wind,
                    disturbances=Disturbances3D(),
                    sensors=_nom_sensors(1.0, 0.04),
                    seed=20269100 + (0 if tag == "leo" else 100) + i,
                    physics_v2=pv2,
                    gnc_v2=replace(base_gnc, launch_azimuth_deg=az_deg),
                    expected_mission_mode="RTLS",
                    suite_metadata={"suite": "go-rtls-highwind", "stratum": stratum},
                )
            )

    # S3: Winter Jetstream (42-50 m/s @ 10.5 km) + High Surface Wind (8)
    for i in range(8):
        az_deg = 90.0 if (i % 2 == 0) else 180.0
        surf_v = float(rng.uniform(8.0, 13.0))
        jet_v = float(rng.uniform(42.0, 50.0))
        wind, unfc_shear, shear_az = _make_go_winterjet_wind(rng, surf_v, jet_v)
        pv2 = replace(
            base_phys,
            launch_azimuth_deg=az_deg,
            dryden_sigma_m_s=float(rng.uniform(2.0, 2.7)),
            jet_shear_peak_m_s=unfc_shear,
            jet_shear_azimuth_deg=shear_az,
            jet_shear_alt_m=10_500.0,
            jet_shear_thickness_m=1_800.0,
            transonic_cp_shift_m=float(rng.uniform(1.05, 1.55)),
        )
        cases.append(
            Scenario3D(
                name=f"gortls-hw-jet-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=wind,
                disturbances=Disturbances3D(),
                sensors=_nom_sensors(1.0, 0.04),
                seed=20269300 + i,
                physics_v2=pv2,
                gnc_v2=replace(base_gnc, launch_azimuth_deg=az_deg),
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "go-rtls-highwind",
                    "stratum": "S3-WinterJet-HighWind",
                    "jet_peak_m_s": jet_v,
                },
            )
        )

    # S4: Extreme Vehicle Dispersions under SpaceX-GO weather (8)
    for i in range(8):
        thr_sc = 0.95 if (i % 2 == 0) else 1.05
        drag_sc = 1.18 if (i % 2 == 0) else 0.82
        wind = _hw_wind(7.0, 12.5, 16.0, 26.0, 2.0)
        pv2 = replace(
            base_phys,
            dryden_sigma_m_s=float(rng.uniform(2.0, 2.6)),
            booster_dry_mass_scale=1.015,
            pad_slope_deg=float(rng.uniform(1.5, 2.4)),
            pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)),
        )
        cases.append(
            Scenario3D(
                name=f"gortls-hw-disp-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=wind,
                disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc),
                sensors=_nom_sensors(2.0, 0.08),
                seed=20269400 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "go-rtls-highwind",
                    "stratum": "S4-ExtremeDisp-RTLS",
                    "thrust_scale": thr_sc,
                    "drag_scale": drag_sc,
                },
            )
        )
    return cases


def build_go_asds_wet_fault_suite() -> list[Scenario3D]:
    """48-case SpaceX-GO Wet ASDS (SS3-4, Hs <= 2.50 m) Fault, Sensor FDIR, High-Wind & Disp suite."""
    rng = np.random.default_rng(2026920)
    base_phys = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=3)
    base_gnc = GncV2Config.dm100r_asds_wet_v65()
    cases: list[Scenario3D] = []

    def _wet_ocean(idx: int, hs_lo: float, hs_hi: float, mu_lo: float = 0.25, mu_hi: float = 0.40) -> dict[str, Any]:
        hs = float(rng.uniform(hs_lo, hs_hi))
        ss = 3 if hs < 1.75 else 4
        tp = float(np.clip(4.9 + 1.9 * hs + rng.normal(0.0, 0.35), 6.0, 10.8))
        return {
            "asds_sea_state": ss,
            "asds_hs_m": hs,
            "asds_tp_s": tp,
            "asds_gamma": float(rng.uniform(2.5, 4.0)),
            "asds_wave_heading_deg": float(rng.uniform(0.0, 360.0)),
            "asds_barge_heading_deg": float(rng.uniform(0.0, 360.0)),
            "asds_deck_friction_mu": float(rng.uniform(mu_lo, mu_hi)),
            "asds_directional_spread_deg": float(rng.uniform(20.0, 35.0)),
            "asds_dp_drift_amp_m": float(rng.uniform(0.8, 2.2)),
            "asds_dp_drift_period_s": float(rng.uniform(55.0, 80.0)),
            "asds_wave_seed": 920_000 + idx,
            "asds_datalink_delay_steps": 2 + (idx % 3),
            "asds_datalink_dropout_rate": float(rng.uniform(0.01, 0.05)),
            "pogo_enabled": True,
            "pogo_freq_hz": float(rng.uniform(15.0, 21.0)),
            "pogo_coupling_gain": float(rng.uniform(0.018, 0.032)),
            "transonic_cp_jump_enabled": True,
            "transonic_cp_shift_m": float(rng.uniform(1.0, 1.55)),
            "tps_thermal_enabled": True,
        }

    def _aw_wind(surf_lo: float, surf_hi: float, aloft_lo: float, aloft_hi: float, err_lim: float = 2.0) -> Wind3DConfig:
        vg = float(rng.uniform(surf_lo, surf_hi))
        va = float(rng.uniform(max(vg + 3.0, aloft_lo), aloft_hi))
        az_g = float(rng.uniform(0.0, 2.0 * pi))
        az_a = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-err_lim, err_lim))
        ey = float(rng.uniform(-err_lim, err_lim))
        wx_a, wx_f = _prof_unclipped(vg * cos(az_g), va * cos(az_a), ex)
        wy_a, wy_f = _prof_unclipped(vg * sin(az_g), va * sin(az_a), ey)
        return Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )

    def _asds_sens(scale: float = 1.0, dropout: float = 0.04) -> SensorConfig3D:
        return SensorConfig3D(
            position_noise_m=0.5 * scale,
            velocity_noise_m_s=0.15 * scale,
            attitude_noise_deg=0.05 * scale,
            gyro_noise_deg_s=0.04 * scale,
            accel_noise_m_s2=0.04 * scale,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=dropout,
            observation_delay_steps=1,
            action_delay_steps=0,
        )

    idx = 0
    # S1: ASDS Engine-Out (4 entry_burn + 4 landing_burn)
    for i in range(8):
        is_entry = i < 4
        eo_phase = "entry_burn" if is_entry else "landing_burn"
        eo_el = float(rng.uniform(2.5, 4.5) if is_entry else rng.uniform(0.6, 1.2))
        pv2 = replace(
            base_phys,
            **_wet_ocean(idx, 1.6, 2.3),
            engine_out_index=1,
            engine_out_phase=eo_phase,
            engine_out_phase_elapsed_s=eo_el,
            dryden_sigma_m_s=float(rng.uniform(1.6, 2.5)),
        )
        cases.append(
            Scenario3D(
                name=f"goasds-s1-eo-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=_aw_wind(5.5, 10.5, 12.0, 22.0),
                disturbances=Disturbances3D(),
                sensors=_asds_sens(),
                seed=920_100 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="ASDS",
                suite_metadata={"suite": "go-asds-wet-fault", "stratum": "S1-ASDS-EngineOut", "eo_phase": eo_phase},
            )
        )
        idx += 1

    # S2: ASDS Fin-Jam +/-8 deg (4 aero_glide + 4 landing_burn)
    for i in range(8):
        is_glide = i < 4
        fj_phase = "aero_glide" if is_glide else "landing_burn"
        fj_el = 4.0 if is_glide else 0.5
        fj_deg = 8.0 if (i % 2 == 0) else -8.0
        pv2 = replace(
            base_phys,
            **_wet_ocean(idx, 1.6, 2.4),
            fin_jam_index=i % 4,
            fin_jam_phase=fj_phase,
            fin_jam_phase_elapsed_s=fj_el,
            fin_jam_angle_deg=fj_deg,
            dryden_sigma_m_s=float(rng.uniform(1.6, 2.5)),
        )
        cases.append(
            Scenario3D(
                name=f"goasds-s2-fj-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=_aw_wind(5.5, 10.5, 12.0, 22.0),
                disturbances=Disturbances3D(),
                sensors=_asds_sens(),
                seed=920_200 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="ASDS",
                suite_metadata={"suite": "go-asds-wet-fault", "stratum": "S2-ASDS-FinJam", "fj_phase": fj_phase},
            )
        )
        idx += 1

    # S3: ASDS Sensor FDIR + GPS blackout (3 stuck + 3 bias + 2 gyro ramp)
    for i in range(8):
        kw_s: dict[str, Any] = {
            "gps_blackout_duration_s": float(rng.uniform(20.0, 32.0)),
            "sensor_fault_plume_multipath_enabled": True,
        }
        if i < 3:
            kw_s["sensor_fault_radar_stuck_time_s"] = float(rng.uniform(360.0, 495.0))
            kind = "radar_stuck"
        elif i < 6:
            sign = 1.0 if (i % 2 == 0) else -1.0
            kw_s["sensor_fault_radar_bias_time_s"] = float(rng.uniform(340.0, 495.0))
            kw_s["sensor_fault_radar_bias_m"] = sign * float(rng.uniform(5.0, 9.0))
            kind = "radar_bias"
        else:
            sign = 1.0 if (i % 2 == 0) else -1.0
            kw_s["sensor_fault_gyro_ramp_time_s"] = float(rng.uniform(60.0, 420.0))
            kw_s["sensor_fault_gyro_ramp_axis"] = i % 3
            kw_s["sensor_fault_gyro_ramp_deg_s2"] = sign * float(rng.uniform(0.4, 1.0))
            kind = "gyro_ramp"
        pv2 = replace(
            base_phys,
            **_wet_ocean(idx, 1.6, 2.4),
            **kw_s,
            dryden_sigma_m_s=float(rng.uniform(1.6, 2.4)),
        )
        cases.append(
            Scenario3D(
                name=f"goasds-s3-sens-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=_aw_wind(5.5, 10.5, 12.0, 22.0),
                disturbances=Disturbances3D(),
                sensors=_asds_sens(),
                seed=920_300 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="ASDS",
                suite_metadata={"suite": "go-asds-wet-fault", "stratum": "S3-ASDS-SensorFDIR", "fault_kind": kind},
            )
        )
        idx += 1

    # S4: ASDS High Surface Wind (10.5-14.0 m/s) + Rough SS4 (8)
    for i in range(8):
        pv2 = replace(
            base_phys,
            **_wet_ocean(idx, 2.0, 2.50, 0.25, 0.35),
            gps_blackout_duration_s=float(rng.uniform(15.0, 30.0)),
            dryden_sigma_m_s=float(rng.uniform(2.2, 3.0)),
        )
        cases.append(
            Scenario3D(
                name=f"goasds-s4-hw-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=_aw_wind(10.5, 14.0, 20.0, 32.0, 2.2),
                disturbances=Disturbances3D(),
                sensors=_asds_sens(),
                seed=920_400 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="ASDS",
                suite_metadata={"suite": "go-asds-wet-fault", "stratum": "S4-ASDS-HighWind"},
            )
        )
        idx += 1

    # S5: ASDS Winter Jetstream (42-50 m/s @ 10.5 km) + Wet SS3-4 (8)
    for i in range(8):
        surf_v = float(rng.uniform(8.0, 12.5))
        jet_v = float(rng.uniform(42.0, 50.0))
        wind, unfc_shear, shear_az = _make_go_winterjet_wind(rng, surf_v, jet_v)
        pv2 = replace(
            base_phys,
            **_wet_ocean(idx, 1.8, 2.50),
            jet_shear_peak_m_s=unfc_shear,
            jet_shear_azimuth_deg=shear_az,
            jet_shear_alt_m=10_500.0,
            jet_shear_thickness_m=1_800.0,
            dryden_sigma_m_s=float(rng.uniform(1.8, 2.6)),
        )
        cases.append(
            Scenario3D(
                name=f"goasds-s5-jet-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=wind,
                disturbances=Disturbances3D(),
                sensors=_asds_sens(),
                seed=920_500 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="ASDS",
                suite_metadata={"suite": "go-asds-wet-fault", "stratum": "S5-ASDS-WinterJet", "jet_peak_m_s": jet_v},
            )
        )
        idx += 1

    # S6: ASDS Extreme Vehicle Dispersions under SpaceX-GO weather (8)
    for i in range(8):
        thr_sc = 0.95 if (i % 2 == 0) else 1.05
        drag_sc = 1.18 if (i % 2 == 0) else 0.82
        pv2 = replace(
            base_phys,
            **_wet_ocean(idx, 2.0, 2.50),
            booster_dry_mass_scale=1.015,
            dryden_sigma_m_s=float(rng.uniform(2.0, 2.6)),
        )
        cases.append(
            Scenario3D(
                name=f"goasds-s6-disp-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=_aw_wind(7.0, 12.0, 15.0, 26.0, 2.0),
                disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc),
                sensors=_asds_sens(2.0, 0.08),
                seed=920_600 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="ASDS",
                suite_metadata={
                    "suite": "go-asds-wet-fault",
                    "stratum": "S6-ASDS-ExtremeDisp",
                    "thrust_scale": thr_sc,
                    "drag_scale": drag_sc,
                },
            )
        )
        idx += 1

    return cases


def _resolve_cert_seed_offset(seed_offset: int | None = None) -> int:
    if seed_offset is not None:
        return int(seed_offset)
    raw = os.environ.get("DM100_CERT_SEED_OFFSET", "").strip()
    return int(raw) if raw else 0


def build_go_cert_rtls_4000_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """4,000-case SpaceX-GO 64D Joint Cholesky RTLS certification suite (with 15% high-wind band)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(20269011 + off)
    base_cases = build_mc_v65_rtls_suite(
        n_replicates=40,
        per_replicate=100,
        root_seed=2026901 + off,
        name_prefix="gocert-rtls",
        suite_name="go-cert-rtls-4000",
    )
    out: list[Scenario3D] = []
    for idx, sc in enumerate(base_cases):
        tgt = float(rng.uniform(10.0, 14.0))
        sc_go = _enforce_go_wind(
            sc,
            lift_highwind=(idx % 7 == 0),
            target_surf_m_s=tgt,
            max_surf_m_s=14.0,
            max_aloft_m_s=50.0,
            max_dryden_m_s=3.0,
        )
        if sc_go.physics_v2 is not None:
            dry_raw = float(sc_go.physics_v2.dryden_sigma_m_s or 1.0)
            dry_full = float(np.clip(1.0 + (dry_raw - 1.0) * (2.0 / 1.5), 1.0, 3.0))
            sc_go = replace(sc_go, physics_v2=replace(sc_go.physics_v2, dryden_sigma_m_s=dry_full))
        out.append(sc_go)
    return out


def build_go_cert_asds_wet_4000_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """4,000-case SpaceX-GO 38D Joint Cholesky Wet ASDS certification suite (SS2-4, Hs <= 2.50 m)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(20269021 + off)
    base_cases = build_mc_v65_asds_wet_suite(
        n_replicates=40,
        per_replicate=100,
        root_seed=2026902 + off,
        name_prefix="gocert-asds",
        suite_name="go-cert-asds-wet-4000",
        wave_seed_base=900_000 + off * 100,
    )
    out: list[Scenario3D] = []
    for idx, sc in enumerate(base_cases):
        tgt = float(rng.uniform(10.0, 14.0))
        out.append(
            _enforce_go_wind(
                sc,
                lift_highwind=(idx % 7 == 0),
                target_surf_m_s=tgt,
                max_surf_m_s=14.0,
                max_aloft_m_s=50.0,
                max_dryden_m_s=3.0,
                max_hs_m=2.50,
            )
        )
    return out


def build_go_cert_fault_rtls_750_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """750-case SpaceX-GO RTLS Fault, Sensor FDIR, Winter Jetstream & Extreme-Disp MC (5 x 150)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(2026930 + off)
    seed_shift = off * 10_000
    base_phys = PhysicsV2Config.full_v32()
    base_gnc = GncV2Config.dm100r_v65()
    cases: list[Scenario3D] = []

    def _draw(surf_lo: float, surf_hi: float, aloft_lo: float, aloft_hi: float, dry_lo: float, dry_hi: float, az_deg: float, sens_sc: float = 1.0) -> tuple[Wind3DConfig, SensorConfig3D, dict[str, Any]]:
        vg = float(rng.uniform(surf_lo, surf_hi))
        va = float(rng.uniform(max(vg + 3.0, aloft_lo), aloft_hi))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-2.0, 2.0))
        ey = float(rng.uniform(-2.0, 2.0))
        wx_a, wx_f = _prof_unclipped(vg * cos(ag), va * cos(aa), ex)
        wy_a, wy_f = _prof_unclipped(vg * sin(ag), va * sin(aa), ey)
        wind = Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )
        sens = SensorConfig3D(
            position_noise_m=0.5 * sens_sc,
            velocity_noise_m_s=0.15 * sens_sc,
            attitude_noise_deg=0.05 * sens_sc,
            gyro_noise_deg_s=0.04 * sens_sc,
            accel_noise_m_s2=0.04 * sens_sc,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=0.04 * min(sens_sc, 2.0),
            observation_delay_steps=1,
            action_delay_steps=0,
        )
        pkw: dict[str, Any] = {
            "launch_azimuth_deg": az_deg,
            "dryden_sigma_m_s": float(rng.uniform(dry_lo, dry_hi)),
            "pad_slope_deg": float(rng.uniform(0.0, 2.2)),
            "pad_slope_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "pogo_freq_hz": float(rng.uniform(15.0, 21.0)),
            "pogo_coupling_gain": float(rng.uniform(0.018, 0.032)),
            "transonic_cp_shift_m": float(rng.uniform(1.05, 1.55)),
        }
        return wind, sens, pkw

    # S1: Post-sep / boostback / entry / landing EO (150) — full SpaceX-GO wind & turbulence envelope
    phases = ("boostback", "entry_burn", "landing_burn")
    for i in range(150):
        az = 90.0 if (i % 3 != 0) else 180.0
        wind, sens, pkw = _draw(3.0, 14.0, 10.0, 30.0, 1.2, 3.0, az)
        ph = phases[i % len(phases)]
        el = float(rng.uniform(1.5, 4.0) if ph == "entry_burn" else rng.uniform(0.6, 1.5))
        pv2 = replace(base_phys, **pkw, engine_out_index=1, engine_out_phase=ph, engine_out_phase_elapsed_s=el)
        cases.append(Scenario3D(name=f"gocfrtls-s1-eo-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=930_100 + i + seed_shift, physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-fault-rtls-750", "stratum": "S1-EO-PostSep", "eo_phase": ph}))

    # S2: Fin-Jam +/-8 deg (150) — full SpaceX-GO wind & turbulence envelope
    for i in range(150):
        az = 90.0 if (i % 3 != 0) else 180.0
        wind, sens, pkw = _draw(3.0, 14.0, 10.0, 30.0, 1.2, 3.0, az)
        ph = "aero_glide" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(3.0, 18.0) if ph == "aero_glide" else rng.uniform(0.4, 1.8))
        deg = (1.0 if (i % 4 < 2) else -1.0) * float(rng.uniform(6.0, 8.5))
        pv2 = replace(base_phys, **pkw, fin_jam_index=i % 4, fin_jam_phase=ph, fin_jam_phase_elapsed_s=el, fin_jam_angle_deg=deg)
        cases.append(Scenario3D(name=f"gocfrtls-s2-fj-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=930_300 + i + seed_shift, physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-fault-rtls-750", "stratum": "S2-FinJam", "fj_phase": ph}))

    # S3: Sensor FDIR + GPS blackout 15-30 s (150) — full SpaceX-GO wind & turbulence envelope
    for i in range(150):
        az = 90.0 if (i % 3 != 0) else 180.0
        wind, sens, pkw = _draw(3.0, 14.0, 10.0, 30.0, 1.2, 3.0, az)
        kw_s: dict[str, Any] = {"gps_blackout_duration_s": float(rng.uniform(15.0, 30.0)), "sensor_fault_plume_multipath_enabled": True}
        if i % 3 == 0:
            kw_s["sensor_fault_radar_stuck_time_s"] = float(rng.uniform(350.0, 495.0))
        elif i % 3 == 1:
            kw_s["sensor_fault_radar_bias_time_s"] = float(rng.uniform(330.0, 495.0))
            kw_s["sensor_fault_radar_bias_m"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(4.5, 10.0))
        else:
            kw_s["sensor_fault_gyro_ramp_time_s"] = float(rng.uniform(40.0, 430.0))
            kw_s["sensor_fault_gyro_ramp_axis"] = i % 3
            kw_s["sensor_fault_gyro_ramp_deg_s2"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(0.4, 1.2))
        pv2 = replace(base_phys, **pkw, **kw_s)
        cases.append(Scenario3D(name=f"gocfrtls-s3-sens-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=930_500 + i + seed_shift, physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-fault-rtls-750", "stratum": "S3-SensorFDIR"}))

    # S4: Winter Jetstream 40-50 m/s + High Wind 8-14 m/s (150)
    for i in range(150):
        az = 90.0 if (i % 2 == 0) else 180.0
        _, sens, pkw = _draw(8.0, 14.0, 18.0, 26.0, 1.8, 3.0, az)
        wind, unfc_shear, shear_az = _make_go_winterjet_wind(rng, float(rng.uniform(8.0, 14.0)), float(rng.uniform(40.0, 50.0)))
        pv2 = replace(base_phys, **pkw, jet_shear_peak_m_s=unfc_shear, jet_shear_azimuth_deg=shear_az, jet_shear_alt_m=10_500.0, jet_shear_thickness_m=1_800.0)
        cases.append(Scenario3D(name=f"gocfrtls-s4-jet-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=930_700 + i + seed_shift, physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-fault-rtls-750", "stratum": "S4-WinterJet-HighWind"}))

    # S5: Extreme Vehicle Dispersions under SpaceX-GO weather (150)
    for i in range(150):
        az = 90.0 if (i % 3 != 0) else 180.0
        wind, sens, pkw = _draw(4.0, 14.0, 14.0, 28.0, 1.4, 3.0, az, sens_sc=2.0)
        thr_sc = float(rng.choice([0.95, 1.05]))
        drag_sc = float(rng.choice([0.82, 1.18]))
        mass_sc = float(rng.uniform(1.005, 1.015))
        pv2 = replace(base_phys, **pkw, booster_dry_mass_scale=mass_sc)
        cases.append(Scenario3D(name=f"gocfrtls-s5-disp-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc), sensors=sens, seed=930_900 + i + seed_shift, physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-fault-rtls-750", "stratum": "S5-ExtremeDisp"}))

    return cases


def build_go_cert_fault_asds_750_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """750-case SpaceX-GO Wet ASDS (SS2-4, Hs <= 2.50 m) Fault, Sensor, Jet & Disp MC (5 x 150)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(2026940 + off)
    seed_shift = off * 10_000
    base_phys = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=3)
    base_gnc = GncV2Config.dm100r_asds_wet_v65()
    cases: list[Scenario3D] = []

    def _draw_asds(idx: int, hs_lo: float, hs_hi: float, surf_lo: float, surf_hi: float, aloft_lo: float, aloft_hi: float, dry_lo: float, dry_hi: float, sens_sc: float = 1.0) -> tuple[Wind3DConfig, SensorConfig3D, dict[str, Any]]:
        hs = float(rng.uniform(hs_lo, hs_hi))
        ss = 2 if hs < 1.0 else (3 if hs < 1.75 else 4)
        tp = float(np.clip(4.9 + 1.9 * hs + rng.normal(0.0, 0.35), 5.5, 10.8))
        vg = float(rng.uniform(surf_lo, surf_hi))
        va = float(rng.uniform(max(vg + 3.0, aloft_lo), aloft_hi))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-2.0, 2.0))
        ey = float(rng.uniform(-2.0, 2.0))
        wx_a, wx_f = _prof_unclipped(vg * cos(ag), va * cos(aa), ex)
        wy_a, wy_f = _prof_unclipped(vg * sin(ag), va * sin(aa), ey)
        wind = Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )
        sens = SensorConfig3D(
            position_noise_m=0.5 * sens_sc,
            velocity_noise_m_s=0.15 * sens_sc,
            attitude_noise_deg=0.05 * sens_sc,
            gyro_noise_deg_s=0.04 * sens_sc,
            accel_noise_m_s2=0.04 * sens_sc,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=0.04 * min(sens_sc, 2.0),
            observation_delay_steps=1,
            action_delay_steps=0,
        )
        pkw: dict[str, Any] = {
            "asds_sea_state": ss,
            "asds_hs_m": hs,
            "asds_tp_s": tp,
            "asds_gamma": float(rng.uniform(2.5, 4.0)),
            "asds_wave_heading_deg": float(rng.uniform(0.0, 360.0)),
            "asds_barge_heading_deg": float(rng.uniform(0.0, 360.0)),
            "asds_deck_friction_mu": float(rng.uniform(0.25, 0.40)),
            "asds_directional_spread_deg": float(rng.uniform(20.0, 35.0)),
            "asds_dp_drift_amp_m": float(rng.uniform(0.8, 2.2)),
            "asds_dp_drift_period_s": float(rng.uniform(55.0, 80.0)),
            "asds_wave_seed": 940_000 + idx + seed_shift,
            "asds_datalink_delay_steps": 2 + (idx % 3),
            "asds_datalink_dropout_rate": float(rng.uniform(0.01, 0.05)),
            "dryden_sigma_m_s": float(rng.uniform(dry_lo, dry_hi)),
            "pogo_enabled": True,
            "pogo_freq_hz": float(rng.uniform(15.0, 21.0)),
            "pogo_coupling_gain": float(rng.uniform(0.018, 0.032)),
            "transonic_cp_shift_m": float(rng.uniform(1.0, 1.55)),
        }
        return wind, sens, pkw

    idx = 0
    # S1: ASDS EO (entry_burn / landing_burn) (150) — full SpaceX-GO wind & turbulence envelope
    for i in range(150):
        wind, sens, pkw = _draw_asds(idx, 1.4, 2.40, 4.0, 14.0, 12.0, 30.0, 1.4, 3.0)
        ph = "entry_burn" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(2.0, 4.5) if ph == "entry_burn" else rng.uniform(0.6, 1.3))
        pv2 = replace(base_phys, **pkw, engine_out_index=1, engine_out_phase=ph, engine_out_phase_elapsed_s=el)
        cases.append(Scenario3D(name=f"gocfasds-s1-eo-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=940_100 + i + seed_shift, physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-fault-asds-750", "stratum": "S1-ASDS-EO", "eo_phase": ph}))
        idx += 1

    # S2: ASDS Fin-Jam +/-8 deg (150) — full SpaceX-GO wind & turbulence envelope
    for i in range(150):
        wind, sens, pkw = _draw_asds(idx, 1.4, 2.45, 4.0, 14.0, 12.0, 30.0, 1.4, 3.0)
        ph = "aero_glide" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(3.0, 18.0) if ph == "aero_glide" else rng.uniform(0.4, 1.5))
        deg = (1.0 if (i % 4 < 2) else -1.0) * float(rng.uniform(6.0, 8.5))
        pv2 = replace(base_phys, **pkw, fin_jam_index=i % 4, fin_jam_phase=ph, fin_jam_phase_elapsed_s=el, fin_jam_angle_deg=deg)
        cases.append(Scenario3D(name=f"gocfasds-s2-fj-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=940_300 + i + seed_shift, physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-fault-asds-750", "stratum": "S2-ASDS-FinJam", "fj_phase": ph}))
        idx += 1

    # S3: ASDS Sensor FDIR + GPS blackout 15-30 s (150) — full SpaceX-GO wind & turbulence envelope
    for i in range(150):
        wind, sens, pkw = _draw_asds(idx, 1.4, 2.45, 4.0, 14.0, 12.0, 30.0, 1.4, 3.0)
        kw_s: dict[str, Any] = {"gps_blackout_duration_s": float(rng.uniform(15.0, 30.0)), "sensor_fault_plume_multipath_enabled": True}
        if i % 3 == 0:
            kw_s["sensor_fault_radar_stuck_time_s"] = float(rng.uniform(350.0, 495.0))
        elif i % 3 == 1:
            kw_s["sensor_fault_radar_bias_time_s"] = float(rng.uniform(330.0, 495.0))
            kw_s["sensor_fault_radar_bias_m"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(4.5, 9.5))
        else:
            kw_s["sensor_fault_gyro_ramp_time_s"] = float(rng.uniform(50.0, 420.0))
            kw_s["sensor_fault_gyro_ramp_axis"] = i % 3
            kw_s["sensor_fault_gyro_ramp_deg_s2"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(0.4, 1.1))
        pv2 = replace(base_phys, **pkw, **kw_s)
        cases.append(Scenario3D(name=f"gocfasds-s3-sens-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=940_500 + i + seed_shift, physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-fault-asds-750", "stratum": "S3-ASDS-SensorFDIR"}))
        idx += 1

    # S4: ASDS Winter Jetstream 40-50 m/s + High Wind 9-14 m/s + Hs 1.8-2.50 m (150)
    for i in range(150):
        _, sens, pkw = _draw_asds(idx, 1.8, 2.50, 9.0, 14.0, 18.0, 26.0, 1.8, 3.0)
        wind, unfc_shear, shear_az = _make_go_winterjet_wind(rng, float(rng.uniform(9.0, 14.0)), float(rng.uniform(40.0, 50.0)))
        pv2 = replace(base_phys, **pkw, jet_shear_peak_m_s=unfc_shear, jet_shear_azimuth_deg=shear_az, jet_shear_alt_m=10_500.0, jet_shear_thickness_m=1_800.0)
        cases.append(Scenario3D(name=f"gocfasds-s4-jet-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=940_700 + i + seed_shift, physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-fault-asds-750", "stratum": "S4-ASDS-WinterJet-HighWind"}))
        idx += 1

    # S5: ASDS Extreme Vehicle Dispersions on Wet SS3-4 (150)
    for i in range(150):
        wind, sens, pkw = _draw_asds(idx, 1.8, 2.50, 5.0, 14.0, 14.0, 28.0, 1.5, 3.0, sens_sc=2.0)
        thr_sc = float(rng.choice([0.95, 1.05]))
        drag_sc = float(rng.choice([0.82, 1.18]))
        mass_sc = float(rng.uniform(1.005, 1.015))
        pv2 = replace(base_phys, **pkw, booster_dry_mass_scale=mass_sc)
        cases.append(Scenario3D(name=f"gocfasds-s5-disp-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc), sensors=sens, seed=940_900 + i + seed_shift, physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-fault-asds-750", "stratum": "S5-ASDS-ExtremeDisp"}))
        idx += 1

    return cases


def build_go_fault_hw_probe_rtls_suite() -> list[Scenario3D]:
    """18-case RTLS feasibility probe: hardware faults (EO, FinJam, SensorFDIR) + 12.5-14 m/s wind + 2.8-3.0 m/s Dryden."""
    rng = np.random.default_rng(2026951)
    base_phys = PhysicsV2Config.full_v32()
    base_gnc = GncV2Config.dm100r_v65()
    cases: list[Scenario3D] = []

    def _draw_p(az_deg: float) -> tuple[Wind3DConfig, SensorConfig3D, dict[str, Any]]:
        vg = float(rng.uniform(12.5, 14.0))
        va = float(rng.uniform(22.0, 48.0))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-2.0, 2.0))
        ey = float(rng.uniform(-2.0, 2.0))
        wx_a, wx_f = _prof_unclipped(vg * cos(ag), va * cos(aa), ex)
        wy_a, wy_f = _prof_unclipped(vg * sin(ag), va * sin(aa), ey)
        wind = Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )
        sens = SensorConfig3D(
            position_noise_m=0.5,
            velocity_noise_m_s=0.15,
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.04,
            accel_noise_m_s2=0.04,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=0.04,
            observation_delay_steps=1,
            action_delay_steps=0,
        )
        pkw: dict[str, Any] = {
            "launch_azimuth_deg": az_deg,
            "dryden_sigma_m_s": float(rng.uniform(2.8, 3.0)),
            "pad_slope_deg": float(rng.uniform(0.5, 2.2)),
            "pad_slope_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "pogo_freq_hz": float(rng.uniform(15.0, 21.0)),
            "pogo_coupling_gain": float(rng.uniform(0.018, 0.032)),
            "transonic_cp_shift_m": float(rng.uniform(1.05, 1.55)),
        }
        return wind, sens, pkw

    phases = ("boostback", "entry_burn", "landing_burn")
    for i in range(6):
        az = 90.0 if (i % 2 == 0) else 180.0
        wind, sens, pkw = _draw_p(az)
        ph = phases[i % 3]
        el = float(rng.uniform(1.5, 3.5) if ph == "entry_burn" else rng.uniform(0.6, 1.4))
        pv2 = replace(base_phys, **pkw, engine_out_index=1, engine_out_phase=ph, engine_out_phase_elapsed_s=el)
        cases.append(Scenario3D(name=f"gofhw-rtls-eo-{i + 1:02d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=951_100 + i, physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-fault-hw-probe-rtls", "stratum": "Probe-RTLS-EO-HW", "eo_phase": ph}))
    for i in range(6):
        az = 90.0 if (i % 2 == 0) else 180.0
        wind, sens, pkw = _draw_p(az)
        ph = "aero_glide" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(4.0, 16.0) if ph == "aero_glide" else rng.uniform(0.5, 1.6))
        deg = (1.0 if (i % 4 < 2) else -1.0) * float(rng.uniform(7.5, 8.5))
        pv2 = replace(base_phys, **pkw, fin_jam_index=i % 4, fin_jam_phase=ph, fin_jam_phase_elapsed_s=el, fin_jam_angle_deg=deg)
        cases.append(Scenario3D(name=f"gofhw-rtls-fj-{i + 1:02d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=951_200 + i, physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-fault-hw-probe-rtls", "stratum": "Probe-RTLS-FinJam-HW", "fj_phase": ph}))
    for i in range(6):
        az = 90.0 if (i % 2 == 0) else 180.0
        wind, sens, pkw = _draw_p(az)
        kw_s: dict[str, Any] = {"gps_blackout_duration_s": 25.0, "sensor_fault_plume_multipath_enabled": True}
        if i % 3 == 0:
            kw_s["sensor_fault_radar_stuck_time_s"] = float(rng.uniform(370.0, 485.0))
        elif i % 3 == 1:
            kw_s["sensor_fault_radar_bias_time_s"] = float(rng.uniform(350.0, 485.0))
            kw_s["sensor_fault_radar_bias_m"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(6.0, 9.5))
        else:
            kw_s["sensor_fault_gyro_ramp_time_s"] = float(rng.uniform(60.0, 400.0))
            kw_s["sensor_fault_gyro_ramp_axis"] = i % 3
            kw_s["sensor_fault_gyro_ramp_deg_s2"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(0.6, 1.1))
        pv2 = replace(base_phys, **pkw, **kw_s)
        cases.append(Scenario3D(name=f"gofhw-rtls-sens-{i + 1:02d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=951_300 + i, physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-fault-hw-probe-rtls", "stratum": "Probe-RTLS-SensorFDIR-HW"}))
    return cases


def build_go_fault_hw_probe_asds_suite() -> list[Scenario3D]:
    """18-case ASDS feasibility probe: hardware faults (EO, FinJam, SensorFDIR) + 12.5-14 m/s wind + 2.8-3.0 m/s Dryden + Hs 2.0-2.5 m."""
    rng = np.random.default_rng(2026952)
    base_phys = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=4)
    base_gnc = GncV2Config.dm100r_asds_wet_v65()
    cases: list[Scenario3D] = []

    def _draw_a(idx: int) -> tuple[Wind3DConfig, SensorConfig3D, dict[str, Any]]:
        hs = float(rng.uniform(2.0, 2.50))
        tp = float(np.clip(4.9 + 1.9 * hs + rng.normal(0.0, 0.35), 6.5, 10.8))
        vg = float(rng.uniform(12.5, 14.0))
        va = float(rng.uniform(22.0, 48.0))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-2.0, 2.0))
        ey = float(rng.uniform(-2.0, 2.0))
        wx_a, wx_f = _prof_unclipped(vg * cos(ag), va * cos(aa), ex)
        wy_a, wy_f = _prof_unclipped(vg * sin(ag), va * sin(aa), ey)
        wind = Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )
        sens = SensorConfig3D(
            position_noise_m=0.5,
            velocity_noise_m_s=0.15,
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.04,
            accel_noise_m_s2=0.04,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=0.04,
            observation_delay_steps=1,
            action_delay_steps=0,
        )
        pkw: dict[str, Any] = {
            "asds_sea_state": 4,
            "asds_hs_m": hs,
            "asds_tp_s": tp,
            "asds_gamma": float(rng.uniform(2.5, 4.0)),
            "asds_wave_heading_deg": float(rng.uniform(0.0, 360.0)),
            "asds_barge_heading_deg": float(rng.uniform(0.0, 360.0)),
            "asds_deck_friction_mu": float(rng.uniform(0.25, 0.40)),
            "asds_directional_spread_deg": float(rng.uniform(20.0, 35.0)),
            "asds_dp_drift_amp_m": float(rng.uniform(0.8, 2.2)),
            "asds_dp_drift_period_s": float(rng.uniform(55.0, 80.0)),
            "asds_wave_seed": 952_000 + idx,
            "asds_datalink_delay_steps": 2 + (idx % 3),
            "asds_datalink_dropout_rate": float(rng.uniform(0.01, 0.05)),
            "dryden_sigma_m_s": float(rng.uniform(2.8, 3.0)),
            "pogo_enabled": True,
            "pogo_freq_hz": float(rng.uniform(15.0, 21.0)),
            "pogo_coupling_gain": float(rng.uniform(0.018, 0.032)),
            "transonic_cp_shift_m": float(rng.uniform(1.0, 1.55)),
        }
        return wind, sens, pkw

    idx = 0
    for i in range(6):
        wind, sens, pkw = _draw_a(idx)
        ph = "entry_burn" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(2.0, 4.0) if ph == "entry_burn" else rng.uniform(0.6, 1.3))
        pv2 = replace(base_phys, **pkw, engine_out_index=1, engine_out_phase=ph, engine_out_phase_elapsed_s=el)
        cases.append(Scenario3D(name=f"gofhw-asds-eo-{i + 1:02d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=952_100 + i, physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-fault-hw-probe-asds", "stratum": "Probe-ASDS-EO-HW", "eo_phase": ph}))
        idx += 1
    for i in range(6):
        wind, sens, pkw = _draw_a(idx)
        ph = "aero_glide" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(4.0, 16.0) if ph == "aero_glide" else rng.uniform(0.5, 1.5))
        deg = (1.0 if (i % 4 < 2) else -1.0) * float(rng.uniform(7.5, 8.5))
        pv2 = replace(base_phys, **pkw, fin_jam_index=i % 4, fin_jam_phase=ph, fin_jam_phase_elapsed_s=el, fin_jam_angle_deg=deg)
        cases.append(Scenario3D(name=f"gofhw-asds-fj-{i + 1:02d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=952_200 + i, physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-fault-hw-probe-asds", "stratum": "Probe-ASDS-FinJam-HW", "fj_phase": ph}))
        idx += 1
    for i in range(6):
        wind, sens, pkw = _draw_a(idx)
        kw_s: dict[str, Any] = {"gps_blackout_duration_s": 25.0, "sensor_fault_plume_multipath_enabled": True}
        if i % 3 == 0:
            kw_s["sensor_fault_radar_stuck_time_s"] = float(rng.uniform(370.0, 485.0))
        elif i % 3 == 1:
            kw_s["sensor_fault_radar_bias_time_s"] = float(rng.uniform(350.0, 485.0))
            kw_s["sensor_fault_radar_bias_m"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(6.0, 9.5))
        else:
            kw_s["sensor_fault_gyro_ramp_time_s"] = float(rng.uniform(60.0, 400.0))
            kw_s["sensor_fault_gyro_ramp_axis"] = i % 3
            kw_s["sensor_fault_gyro_ramp_deg_s2"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(0.6, 1.1))
        pv2 = replace(base_phys, **pkw, **kw_s)
        cases.append(Scenario3D(name=f"gofhw-asds-sens-{i + 1:02d}", atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=952_300 + i, physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-fault-hw-probe-asds", "stratum": "Probe-ASDS-SensorFDIR-HW"}))
        idx += 1
    return cases


def build_go_cert_catch_500_suite() -> list[Scenario3D]:
    """500-case SpaceX-GO Mechazilla Chopstick Tower Catch MC (350 nominal + 150 fault)."""
    rng = np.random.default_rng(405_000)
    base_phys = PhysicsV2Config.chopstick_v40()
    base_gnc = GncV2Config.chopstick_v40()
    cases: list[Scenario3D] = []

    for i in range(500):
        is_fault = i >= 350
        az_w = float(rng.uniform(0.0, 2.0 * pi))
        w_surf = float(rng.uniform(0.0, 12.0))
        w_jet = float(rng.uniform(max(w_surf + 2.0, 10.0), 26.0))
        wx0, wy0 = w_surf * cos(az_w), w_surf * sin(az_w)
        wx10, wy10 = w_jet * cos(az_w), w_jet * sin(az_w)
        ex, ey = float(rng.normal(0.0, 0.9)), float(rng.normal(0.0, 0.9))
        wx_a, wx_f = _prof_unclipped(wx0, wx10, ex)
        wy_a, wy_f = _prof_unclipped(wy0, wy10, ey)
        wind = Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, float(rng.normal(0.0, 0.3))), (10_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
            gust_amplitude_m_s=float(rng.uniform(0.2, 2.0)),
            gust_azimuth_rad=float(rng.uniform(0.0, 2.0 * pi)),
            gust_start_s=float(rng.uniform(240.0, 480.0)),
            gust_altitude_center_m=float(rng.uniform(1_500.0, 9_500.0)),
        )
        sens = SensorConfig3D(
            position_noise_m=float(rng.uniform(0.15, 0.65)),
            velocity_noise_m_s=float(rng.uniform(0.04, 0.16)),
            attitude_noise_deg=float(rng.uniform(0.02, 0.06)),
            gyro_noise_deg_s=float(rng.uniform(0.02, 0.05)),
            accel_noise_m_s2=float(rng.uniform(0.02, 0.06)),
            gyro_bias_deg_s=(float(rng.normal(0.0, 0.015)), float(rng.normal(0.0, 0.015)), float(rng.normal(0.0, 0.015))),
            dropout_rate=float(rng.uniform(0.01, 0.05)),
            observation_delay_steps=int(rng.choice([0, 1])),
            action_delay_steps=int(rng.choice([0, 1])),
        )
        fkw: dict[str, Any] = {}
        stratum = "Nominal"
        if is_fault:
            fi = i - 350
            if fi < 50:
                fkw["engine_out_index"] = int(rng.integers(1, 7))
                fkw["engine_out_time_s"] = float(rng.uniform(76.0, 102.0))
                fkw["engine_out_spindown_tau_s"] = 0.25
                stratum = "Fault-EO-Ascent"
            elif fi < 100:
                fkw["fin_jam_index"] = fi % 4
                fkw["fin_jam_phase"] = "aero_glide" if (fi % 2 == 0) else "landing_burn"
                fkw["fin_jam_phase_elapsed_s"] = float(rng.uniform(4.0, 22.0) if fi % 2 == 0 else rng.uniform(0.5, 2.0))
                fkw["fin_jam_angle_deg"] = (1.0 if fi % 4 < 2 else -1.0) * float(rng.uniform(6.0, 9.0))
                stratum = "Fault-FinJam"
            else:
                t_flt = float(rng.uniform(350.0, 480.0))
                fkw["sensor_fault_plume_multipath_enabled"] = True
                if fi % 2 == 0:
                    fkw["sensor_fault_radar_stuck_time_s"] = t_flt
                else:
                    fkw["sensor_fault_radar_bias_time_s"] = t_flt
                    fkw["sensor_fault_radar_bias_m"] = (1.0 if (fi // 2) % 2 == 0 else -1.0) * float(rng.uniform(4.5, 9.0))
                stratum = "Fault-SensorFDIR"
        pv2 = replace(
            base_phys,
            dryden_sigma_m_s=float(rng.uniform(0.8, 2.6)),
            pogo_freq_hz=float(rng.uniform(15.0, 21.0)),
            pogo_coupling_gain=float(rng.uniform(0.018, 0.032)),
            transonic_cp_shift_m=float(rng.uniform(1.0, 1.65)),
            **fkw,
        )
        cases.append(
            Scenario3D(
                name=f"gocatch500-{i + 1:03d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True, density_scale=float(np.clip(rng.normal(1.0, 0.03), 0.92, 1.08))),
                wind=wind,
                disturbances=Disturbances3D(
                    thrust_scale=float(np.clip(rng.normal(1.0, 0.008), 0.975, 1.025)),
                    drag_scale=float(np.clip(rng.normal(1.0, 0.03), 0.92, 1.08)),
                    initial_mass_scale=float(np.clip(rng.normal(1.0, 0.004), 0.99, 1.01)),
                    inertia_scale=float(np.clip(rng.normal(1.0, 0.03), 0.92, 1.08)),
                    engine_lag_s=float(rng.uniform(0.0, 0.015)),
                ),
                sensors=sens,
                seed=405_000 + i,
                physics_v2=pv2,
                gnc_v2=base_gnc,
                expected_mission_mode="CHOPSTICK_CATCH",
                suite_metadata={"suite": "go-cert-catch-500", "stratum": stratum, "case_index": i},
            )
        )
    return cases


def build_go_rtls_nom_suite() -> list[Scenario3D]:
    """SpaceX-GO compliant wrapper around `mc-v65-rtls` (400 cases, zero L&RCC violations)."""
    return [
        _enforce_go_wind(
            sc,
            lift_highwind=False,
            target_surf_m_s=14.0,
            max_surf_m_s=14.0,
            max_aloft_m_s=50.0,
            max_unforecast_err_m_s=3.5,
            max_jet_shear_m_s=8.0,
            max_dryden_m_s=3.0,
        )
        for sc in build_mc_v65_rtls_suite()
    ]


def build_go_asds_nom_suite() -> list[Scenario3D]:
    """SpaceX-GO compliant wrapper around `mc-v65-asds-wet` (200 cases, Hs <= 2.50 m)."""
    return [
        _enforce_go_wind(
            sc,
            lift_highwind=False,
            target_surf_m_s=14.0,
            max_surf_m_s=14.0,
            max_aloft_m_s=50.0,
            max_unforecast_err_m_s=3.5,
            max_jet_shear_m_s=8.0,
            max_dryden_m_s=3.0,
            max_hs_m=2.50,
        )
        for sc in build_mc_v65_asds_wet_suite()
    ]


def build_go_asds_edge_suite() -> list[Scenario3D]:
    """SpaceX-GO compliant wrapper around `edge-asds` (32 cases, SS4 Hs <= 2.50 m, Dryden <= 3.0)."""
    return [
        _enforce_go_wind(
            sc,
            lift_highwind=False,
            target_surf_m_s=14.0,
            max_surf_m_s=14.0,
            max_aloft_m_s=50.0,
            max_unforecast_err_m_s=3.5,
            max_jet_shear_m_s=8.0,
            max_dryden_m_s=3.0,
            max_hs_m=2.50,
        )
        for sc in build_edge_asds_suite()
    ]


def build_go_asds_wet_2000_suite() -> list[Scenario3D]:
    """SpaceX-GO compliant wrapper around `mc-asds-wet-2000` (2,000 cases, Hs <= 2.50 m, Dryden <= 3.0)."""
    return [
        _enforce_go_wind(
            sc,
            lift_highwind=False,
            target_surf_m_s=14.0,
            max_surf_m_s=14.0,
            max_aloft_m_s=50.0,
            max_unforecast_err_m_s=3.5,
            max_jet_shear_m_s=8.0,
            max_dryden_m_s=3.0,
            max_hs_m=2.50,
        )
        for sc in build_mc_asds_wet_2000_suite()
    ]


def build_go_fault_compound_80_suite() -> list[Scenario3D]:
    """SpaceX-GO compliant wrapper around `fault-compound-80` (80 cases, aloft <= 50.0 m/s)."""
    return [
        _enforce_go_wind(
            sc,
            lift_highwind=False,
            target_surf_m_s=14.0,
            max_surf_m_s=14.0,
            max_aloft_m_s=50.0,
            max_unforecast_err_m_s=3.5,
            max_jet_shear_m_s=8.0,
            max_dryden_m_s=3.0,
            max_hs_m=2.50 if sc.expected_mission_mode == "ASDS" else None,
        )
        for sc in build_fault_compound_80_suite()
    ]


def build_v110_ood_320_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """320-case True Distribution-Shift Out-of-Distribution (OOD) Generalization Suite (4 x 80).

    Designed strictly to test closed-loop physical generalization under unseen distribution shifts
    (never tuned against; evaluated head-to-head on v10.1 vs v11.0 with identical 100,000 kg GLOW
    and untouched 29 Spec criteria):
      - OOD-1 (80 RTLS): Continuous unseen launch azimuths 35..218 deg (prograde/high-inc/polar/retrograde)
                         + combined wind/thrust/drag dispersions.
      - OOD-2 (40 RTLS + 40 ASDS): Shifted non-standard jet-stream shear altitudes (4.5/7.0/14.5/17.0 km)
                                   + stronger unforecast jet-shear (7..13 m/s) & +/-3.0 m/s forecast bias.
      - OOD-3 (40 RTLS + 40 ASDS): Simultaneous off-nominal propulsion/aero/turbulence shift
                                   (thrust 0.945..1.055, drag 0.80..1.20, dry mass +0..1.8%, Dryden 2.2..3.6 m/s).
      - OOD-4 (40 ASDS + 40 RTLS/ASDS Fault): Off-distribution rough sea (Hs 2.55..3.15 m, Tp 6.2..12.2 s,
                                              gamma 3.5..4.8) & mid-flight fin-jam / engine-out / GPS blackout.
    """
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(20261100 + off)
    seed_shift = off * 10_000
    base_rtls = PhysicsV2Config.full_v32()
    base_asds = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=4)
    gnc_rtls = GncV2Config.dm100r_v65()
    gnc_asds = GncV2Config.dm100r_asds_wet_v65()
    cases: list[Scenario3D] = []

    def _sens(sc: float = 1.0) -> SensorConfig3D:
        return SensorConfig3D(
            position_noise_m=0.5 * sc,
            velocity_noise_m_s=0.15 * sc,
            attitude_noise_deg=0.05 * sc,
            gyro_noise_deg_s=0.04 * sc,
            accel_noise_m_s2=0.04 * sc,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=0.04 * min(sc, 2.0),
            observation_delay_steps=1,
            action_delay_steps=0,
        )

    def _wind(surf_lo: float, surf_hi: float, aloft_lo: float, aloft_hi: float, err_lim: float) -> Wind3DConfig:
        vg = float(rng.uniform(surf_lo, surf_hi))
        va = float(rng.uniform(max(vg + 3.0, aloft_lo), aloft_hi))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-err_lim, err_lim))
        ey = float(rng.uniform(-err_lim, err_lim))
        wx_a, wx_f = _prof_unclipped(vg * cos(ag), va * cos(aa), ex)
        wy_a, wy_f = _prof_unclipped(vg * sin(ag), va * sin(aa), ey)
        return Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )

    # OOD-1: 80 Multi-Azimuth RTLS (35..218 deg, including retrograde SSO & oblique prograde)
    az_grid = np.linspace(35.0, 218.0, 80)
    for i, az_val in enumerate(az_grid):
        az = float(az_val)
        wind = _wind(4.0, 14.0, 14.0, 42.0, 2.5)
        thr_sc = float(rng.uniform(0.955, 1.045))
        drag_sc = float(rng.uniform(0.85, 1.16))
        pv2 = replace(
            base_rtls,
            launch_azimuth_deg=az,
            dryden_sigma_m_s=float(rng.uniform(1.5, 3.0)),
            pad_slope_deg=float(rng.uniform(0.0, 2.0)),
            pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)),
            pogo_freq_hz=float(rng.uniform(15.0, 21.0)),
            pogo_coupling_gain=float(rng.uniform(0.018, 0.032)),
            transonic_cp_shift_m=float(rng.uniform(1.05, 1.55)),
        )
        cases.append(
            Scenario3D(
                name=f"v110ood-s1-az-{i + 1:03d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                wind=wind,
                disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc),
                sensors=_sens(1.2),
                seed=1_101_000 + i + seed_shift,
                physics_v2=pv2,
                gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az),
                expected_mission_mode="RTLS",
                suite_metadata={"suite": "v110-ood-320", "stratum": "OOD-1-MultiAzimuth", "az_deg": az},
            )
        )

    # OOD-2: 80 Shifted Jet-Stream Shear Altitudes (4.5, 7.0, 14.5, 17.0 km) + unforecast shear (40 RTLS + 40 ASDS)
    shear_alts = (4_500.0, 7_000.0, 14_500.0, 17_000.0)
    for i in range(80):
        is_asds = i >= 40
        s_alt = shear_alts[i % len(shear_alts)]
        s_peak = float(rng.uniform(7.0, 13.0))
        s_az = float(rng.uniform(0.0, 360.0))
        s_thk = float(rng.uniform(1_400.0, 2_200.0))
        wind = _wind(5.0, 14.0, 18.0, 44.0, 3.0)
        if is_asds:
            hs = float(rng.uniform(1.5, 2.45))
            tp = float(np.clip(4.9 + 1.9 * hs + rng.normal(0.0, 0.4), 5.8, 10.8))
            pv2 = replace(
                base_asds,
                asds_sea_state=3 if hs < 1.8 else 4,
                asds_hs_m=hs,
                asds_tp_s=tp,
                asds_gamma=float(rng.uniform(2.5, 4.0)),
                asds_wave_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_barge_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_wave_seed=1_102_000 + i + seed_shift,
                dryden_sigma_m_s=float(rng.uniform(1.6, 3.0)),
                jet_shear_peak_m_s=s_peak,
                jet_shear_azimuth_deg=s_az,
                jet_shear_alt_m=s_alt,
                jet_shear_thickness_m=s_thk,
            )
            cases.append(
                Scenario3D(
                    name=f"v110ood-s2-shear-asds-{i - 39:03d}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                    wind=wind,
                    disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.97, 1.03))),
                    sensors=_sens(1.2),
                    seed=1_102_000 + i + seed_shift,
                    physics_v2=pv2,
                    gnc_v2=gnc_asds,
                    expected_mission_mode="ASDS",
                    suite_metadata={"suite": "v110-ood-320", "stratum": "OOD-2-ShiftedShear-ASDS", "shear_alt_m": s_alt},
                )
            )
        else:
            az = 90.0 if (i % 2 == 0) else 180.0
            pv2 = replace(
                base_rtls,
                launch_azimuth_deg=az,
                dryden_sigma_m_s=float(rng.uniform(1.6, 3.0)),
                pad_slope_deg=float(rng.uniform(0.0, 2.0)),
                pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)),
                jet_shear_peak_m_s=s_peak,
                jet_shear_azimuth_deg=s_az,
                jet_shear_alt_m=s_alt,
                jet_shear_thickness_m=s_thk,
            )
            cases.append(
                Scenario3D(
                    name=f"v110ood-s2-shear-rtls-{i + 1:03d}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                    wind=wind,
                    disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.97, 1.03))),
                    sensors=_sens(1.2),
                    seed=1_102_000 + i + seed_shift,
                    physics_v2=pv2,
                    gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az),
                    expected_mission_mode="RTLS",
                    suite_metadata={"suite": "v110-ood-320", "stratum": "OOD-2-ShiftedShear-RTLS", "shear_alt_m": s_alt},
                )
            )

    # OOD-3: 80 Wide Off-Nominal Prop/Aero/DryMass/Turbulence Shift (40 RTLS + 40 ASDS)
    for i in range(80):
        is_asds = i >= 40
        wind = _wind(5.0, 14.0, 16.0, 38.0, 2.8)
        thr_sc = float(rng.uniform(0.945, 1.055))
        drag_sc = float(rng.uniform(0.80, 1.20))
        mass_sc = float(rng.uniform(1.000, 1.018))
        dry_s = float(rng.uniform(2.2, 3.6))
        cp_sh = float(rng.uniform(1.00, 1.65))
        if is_asds:
            hs = float(rng.uniform(1.6, 2.50))
            tp = float(np.clip(5.0 + 1.9 * hs + rng.normal(0.0, 0.5), 5.8, 11.0))
            pv2 = replace(
                base_asds,
                asds_sea_state=4,
                asds_hs_m=hs,
                asds_tp_s=tp,
                asds_gamma=float(rng.uniform(2.5, 4.2)),
                asds_wave_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_barge_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_wave_seed=1_103_000 + i + seed_shift,
                dryden_sigma_m_s=dry_s,
                booster_dry_mass_scale=mass_sc,
                transonic_cp_shift_m=cp_sh,
            )
            cases.append(
                Scenario3D(
                    name=f"v110ood-s3-disp-asds-{i - 39:03d}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                    wind=wind,
                    disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc),
                    sensors=_sens(2.0),
                    seed=1_103_000 + i + seed_shift,
                    physics_v2=pv2,
                    gnc_v2=gnc_asds,
                    expected_mission_mode="ASDS",
                    suite_metadata={"suite": "v110-ood-320", "stratum": "OOD-3-PropAeroTurb-ASDS"},
                )
            )
        else:
            az = 90.0 if (i % 3 != 0) else 180.0
            pv2 = replace(
                base_rtls,
                launch_azimuth_deg=az,
                dryden_sigma_m_s=dry_s,
                booster_dry_mass_scale=mass_sc,
                transonic_cp_shift_m=cp_sh,
                pad_slope_deg=float(rng.uniform(0.5, 2.2)),
                pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)),
            )
            cases.append(
                Scenario3D(
                    name=f"v110ood-s3-disp-rtls-{i + 1:03d}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                    wind=wind,
                    disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc),
                    sensors=_sens(2.0),
                    seed=1_103_000 + i + seed_shift,
                    physics_v2=pv2,
                    gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az),
                    expected_mission_mode="RTLS",
                    suite_metadata={"suite": "v110-ood-320", "stratum": "OOD-3-PropAeroTurb-RTLS"},
                )
            )

    # OOD-4: 80 Off-Distribution Rough Sea (Hs 2.55..3.15 m, non-standard Tp) + Compound Faults
    for i in range(80):
        wind = _wind(5.0, 14.0, 14.0, 36.0, 2.5)
        if i < 40:
            hs = float(rng.uniform(2.55, 3.15))
            tp = float(rng.uniform(6.2, 12.2))
            pv2 = replace(
                base_asds,
                asds_sea_state=5,
                asds_hs_m=hs,
                asds_tp_s=tp,
                asds_gamma=float(rng.uniform(3.5, 4.8)),
                asds_wave_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_barge_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_dp_drift_amp_m=float(rng.uniform(1.8, 3.0)),
                asds_wave_seed=1_104_000 + i + seed_shift,
                dryden_sigma_m_s=float(rng.uniform(1.8, 3.2)),
                gps_blackout_duration_s=float(rng.uniform(20.0, 35.0)),
            )
            cases.append(
                Scenario3D(
                    name=f"v110ood-s4-sea5-{i + 1:03d}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                    wind=wind,
                    disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.97, 1.03))),
                    sensors=_sens(1.5),
                    seed=1_104_000 + i + seed_shift,
                    physics_v2=pv2,
                    gnc_v2=gnc_asds,
                    expected_mission_mode="ASDS",
                    suite_metadata={"suite": "v110-ood-320", "stratum": "OOD-4-RoughSea5", "hs_m": hs},
                )
            )
        else:
            j = i - 40
            is_asds_f = (j % 2 == 1)
            fj_deg = (1.0 if (j % 4 < 2) else -1.0) * float(rng.uniform(6.5, 8.5))
            if is_asds_f:
                hs = float(rng.uniform(1.8, 2.50))
                tp = float(rng.uniform(6.5, 11.5))
                kw_f: dict[str, Any] = {
                    "asds_sea_state": 4,
                    "asds_hs_m": hs,
                    "asds_tp_s": tp,
                    "asds_wave_heading_deg": float(rng.uniform(0.0, 360.0)),
                    "asds_barge_heading_deg": float(rng.uniform(0.0, 360.0)),
                    "asds_wave_seed": 1_104_000 + i + seed_shift,
                    "dryden_sigma_m_s": float(rng.uniform(1.8, 3.0)),
                    "gps_blackout_duration_s": float(rng.uniform(15.0, 30.0)),
                }
                if j % 4 == 1:
                    kw_f.update(fin_jam_index=j % 4, fin_jam_phase="aero_glide", fin_jam_phase_elapsed_s=float(rng.uniform(4.0, 16.0)), fin_jam_angle_deg=fj_deg)
                else:
                    kw_f.update(engine_out_index=1, engine_out_phase="entry_burn", engine_out_phase_elapsed_s=float(rng.uniform(2.0, 4.5)))
                cases.append(
                    Scenario3D(
                        name=f"v110ood-s4-flt-asds-{j + 1:03d}",
                        atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                        wind=wind,
                        disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.96, 1.04)), drag_scale=float(rng.uniform(0.88, 1.12))),
                        sensors=_sens(1.5),
                        seed=1_104_000 + i + seed_shift,
                        physics_v2=replace(base_asds, **kw_f),
                        gnc_v2=gnc_asds,
                        expected_mission_mode="ASDS",
                        suite_metadata={"suite": "v110-ood-320", "stratum": "OOD-4-FaultDisp-ASDS"},
                    )
                )
            else:
                az = float(rng.uniform(65.0, 200.0))
                kw_r: dict[str, Any] = {
                    "launch_azimuth_deg": az,
                    "dryden_sigma_m_s": float(rng.uniform(1.8, 3.0)),
                    "pad_slope_deg": float(rng.uniform(0.5, 2.2)),
                    "gps_blackout_duration_s": float(rng.uniform(15.0, 30.0)),
                }
                if j % 4 == 0:
                    kw_r.update(fin_jam_index=j % 4, fin_jam_phase="aero_glide", fin_jam_phase_elapsed_s=float(rng.uniform(4.0, 16.0)), fin_jam_angle_deg=fj_deg)
                else:
                    kw_r.update(engine_out_index=1, engine_out_phase="boostback", engine_out_phase_elapsed_s=float(rng.uniform(1.5, 4.0)))
                cases.append(
                    Scenario3D(
                        name=f"v110ood-s4-flt-rtls-{j + 1:03d}",
                        atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
                        wind=wind,
                        disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.96, 1.04)), drag_scale=float(rng.uniform(0.88, 1.12))),
                        sensors=_sens(1.5),
                        seed=1_104_000 + i + seed_shift,
                        physics_v2=replace(base_rtls, **kw_r),
                        gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az),
                        expected_mission_mode="RTLS",
                        suite_metadata={"suite": "v110-ood-320", "stratum": "OOD-4-FaultDisp-RTLS"},
                    )
                )
    return cases


def _safe_v21_int32_seed(suite_id: int, offset: int, idx: int) -> int:
    """Deterministic signed 32-bit C++ safe seed in disjoint per-suite 300M buckets (< INT32_MAX)."""
    bucket_base = (1 + (int(suite_id) % 6)) * 300_000_000
    h = int.from_bytes(
        hashlib.blake2b(f"dm100_v21:{int(suite_id)}:{int(offset)}".encode("ascii"), digest_size=4).digest(),
        "little",
    )
    slot = h % 29_900
    return bucket_base + slot * 10_000 + int(idx)


def build_go_cert_v21_rtls_4000_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.1 4,000-case 64D Joint Cholesky RTLS cert suite (Cape 28.5N / VSFB 34.7N, 15.4 m/s LCC).

    - Keeps unmeasured manufacturing & flight dispersions untruncated natural Gaussian (no +/-3sigma
      double-counting).
    - Maps launch sites strictly to Cape Canaveral (28.5 deg N, 70% East) & Vandenberg (34.7 deg N,
      30% Retrograde SSO 211.5..214.5 deg).
    - Upgrades RTLS sustained surface wind LCC to NASA/45WS 30 knots = 15.4 m/s (with explicit
      idx % 7 == 0 ~14.3% high-wind stress band [10.0, 15.4] m/s).
    - Uses signed 32-bit safe deterministic seeds (zero int32 overflow for any seed_offset).
    """
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261201, int(off)]))
    base_cases = build_mc_v65_rtls_suite(
        n_replicates=40,
        per_replicate=100,
        root_seed=20261201 + off,
        name_prefix="gocertv21-rtls",
        suite_name="go-cert-v21-rtls-4000",
    )
    out: list[Scenario3D] = []
    for idx, sc in enumerate(base_cases):
        launch_az = float(sc.physics_v2.launch_azimuth_deg) if sc.physics_v2 is not None else 90.0
        site_lat = 28.5 if launch_az < 150.0 else 34.7
        tgt = float(rng.uniform(10.0, 15.4))
        sc_go = _enforce_go_wind(
            sc,
            lift_highwind=(idx % 7 == 0),
            target_surf_m_s=tgt,
            max_surf_m_s=15.4,
            max_aloft_m_s=50.0,
            max_unforecast_err_m_s=3.5,
            max_jet_shear_m_s=8.0,
            max_dryden_m_s=3.0,
        )
        pv2 = sc_go.physics_v2
        if pv2 is not None:
            dry_raw = float(pv2.dryden_sigma_m_s or 1.0)
            dry_full = float(np.clip(1.0 + (dry_raw - 1.0) * (2.0 / 1.5), 1.0, 3.0))
            pv2 = replace(pv2, dryden_sigma_m_s=dry_full)
        meta = dict(sc_go.suite_metadata or {})
        meta.update(
            {
                "suite": "go-cert-v21-rtls-4000",
                "env_v21": True,
                "spec_v21": True,
                "launch_site": "Cape" if site_lat < 30.0 else "Vandenberg",
                "high_wind_stress_band": bool(idx % 7 == 0),
                "seed_offset": off,
            }
        )
        out.append(
            replace(
                sc_go,
                atmosphere=replace(sc_go.atmosphere, latitude_deg=site_lat),
                seed=_safe_v21_int32_seed(1, off, idx),
                physics_v2=pv2,
                suite_metadata=meta,
            )
        )
    return out


def build_go_cert_v21_asds_wet_4000_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.1 4,000-case 38D Wet ASDS cert suite (Cape 28.5N, 14.0 m/s LCC, Hs<=2.50 m, DP<=2.5 m)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261202, int(off)]))
    base_cases = build_mc_v65_asds_wet_suite(
        n_replicates=40,
        per_replicate=100,
        root_seed=20261202 + off,
        name_prefix="gocertv21-asds",
        suite_name="go-cert-v21-asds-wet-4000",
        wave_seed_base=_safe_v21_int32_seed(2, off, 0),
    )
    out: list[Scenario3D] = []
    for idx, sc in enumerate(base_cases):
        tgt = float(rng.uniform(10.0, 14.0))
        sc_go = _enforce_go_wind(
            sc,
            lift_highwind=(idx % 7 == 0),
            target_surf_m_s=tgt,
            max_surf_m_s=14.0,
            max_aloft_m_s=50.0,
            max_unforecast_err_m_s=3.5,
            max_jet_shear_m_s=8.0,
            max_dryden_m_s=3.0,
            max_hs_m=2.50,
        )
        pv2 = sc_go.physics_v2
        if pv2 is not None:
            dp_scaled = float(np.clip(0.8 + (float(pv2.asds_dp_drift_amp_m) - 0.8) * (1.7 / 1.4), 0.8, 2.5))
            w_seed = _safe_v21_int32_seed(2, off, idx)
            pv2 = replace(pv2, asds_dp_drift_amp_m=dp_scaled, asds_wave_seed=w_seed)
        meta = dict(sc_go.suite_metadata or {})
        meta.update(
            {
                "suite": "go-cert-v21-asds-wet-4000",
                "env_v21": True,
                "spec_v21": True,
                "launch_site": "Cape",
                "high_wind_stress_band": bool(idx % 7 == 0),
                "seed_offset": off,
            }
        )
        out.append(
            replace(
                sc_go,
                atmosphere=replace(sc_go.atmosphere, latitude_deg=28.5),
                seed=_safe_v21_int32_seed(2, off, idx),
                physics_v2=pv2,
                suite_metadata=meta,
            )
        )
    return out


def build_go_cert_v21_fault_rtls_750_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.1 750-case RTLS Fault/Sensor/Jet/Disp MC (Cape 28.5N / VSFB 34.7N, up to 15.4 m/s)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261203, int(off)]))
    base_phys = PhysicsV2Config.full_v32()
    base_gnc = GncV2Config.dm100r_v65()
    cases: list[Scenario3D] = []

    def _draw(surf_lo: float, surf_hi: float, aloft_lo: float, aloft_hi: float, dry_lo: float, dry_hi: float, az_deg: float, sens_sc: float = 1.0) -> tuple[Wind3DConfig, SensorConfig3D, dict[str, Any]]:
        vg = float(rng.uniform(surf_lo, surf_hi))
        va = float(rng.uniform(max(vg + 3.0, aloft_lo), aloft_hi))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-2.0, 2.0))
        ey = float(rng.uniform(-2.0, 2.0))
        wx_a, wx_f = _prof_unclipped(vg * cos(ag), va * cos(aa), ex)
        wy_a, wy_f = _prof_unclipped(vg * sin(ag), va * sin(aa), ey)
        wind = Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )
        sens = SensorConfig3D(
            position_noise_m=0.5 * sens_sc,
            velocity_noise_m_s=0.15 * sens_sc,
            attitude_noise_deg=0.05 * sens_sc,
            gyro_noise_deg_s=0.04 * sens_sc,
            accel_noise_m_s2=0.04 * sens_sc,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=0.04 * min(sens_sc, 2.0),
            observation_delay_steps=1,
            action_delay_steps=0,
        )
        pkw: dict[str, Any] = {
            "launch_azimuth_deg": az_deg,
            "dryden_sigma_m_s": float(rng.uniform(dry_lo, dry_hi)),
            "pad_slope_deg": float(rng.uniform(0.0, 2.2)),
            "pad_slope_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "pogo_freq_hz": float(rng.uniform(15.0, 21.0)),
            "pogo_coupling_gain": float(rng.uniform(0.018, 0.032)),
            "transonic_cp_shift_m": float(rng.uniform(1.0, 1.55)),
        }
        return wind, sens, pkw

    def _site_az(i: int, polar_ratio_mod: int = 3) -> tuple[float, float]:
        if i % polar_ratio_mod == 0:
            return 34.7, float(rng.uniform(211.5, 214.5))
        return 28.5, 90.0

    idx = 0
    for i in range(150):
        lat, az = _site_az(i, 3)
        wind, sens, pkw = _draw(3.0, 15.4, 10.0, 30.0, 1.2, 3.0, az)
        ph = ("boostback", "entry_burn", "landing_burn")[i % 3]
        el = float(rng.uniform(2.0, 6.0) if ph != "landing_burn" else rng.uniform(0.6, 1.5))
        pv2 = replace(base_phys, **pkw, engine_out_index=1, engine_out_phase=ph, engine_out_phase_elapsed_s=el)
        cases.append(Scenario3D(name=f"gocfv21rtls-s1-eo-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v21_int32_seed(3, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-v21-fault-rtls-750", "stratum": "S1-EO-PostSep", "eo_phase": ph, "env_v21": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        lat, az = _site_az(i, 3)
        wind, sens, pkw = _draw(3.0, 15.4, 10.0, 30.0, 1.2, 3.0, az)
        ph = "aero_glide" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(3.0, 18.0) if ph == "aero_glide" else rng.uniform(0.4, 1.8))
        deg = (1.0 if (i % 4 < 2) else -1.0) * float(rng.uniform(6.0, 8.5))
        pv2 = replace(base_phys, **pkw, fin_jam_index=i % 4, fin_jam_phase=ph, fin_jam_phase_elapsed_s=el, fin_jam_angle_deg=deg)
        cases.append(Scenario3D(name=f"gocfv21rtls-s2-fj-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v21_int32_seed(3, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-v21-fault-rtls-750", "stratum": "S2-FinJam", "fj_phase": ph, "env_v21": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        lat, az = _site_az(i, 3)
        wind, sens, pkw = _draw(3.0, 15.4, 10.0, 30.0, 1.2, 3.0, az)
        kw_s: dict[str, Any] = {"gps_blackout_duration_s": float(rng.uniform(15.0, 30.0)), "sensor_fault_plume_multipath_enabled": True}
        if i % 3 == 0:
            kw_s["sensor_fault_radar_stuck_time_s"] = float(rng.uniform(350.0, 495.0))
        elif i % 3 == 1:
            kw_s["sensor_fault_radar_bias_time_s"] = float(rng.uniform(330.0, 495.0))
            kw_s["sensor_fault_radar_bias_m"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(4.5, 10.0))
        else:
            kw_s["sensor_fault_gyro_ramp_time_s"] = float(rng.uniform(40.0, 430.0))
            kw_s["sensor_fault_gyro_ramp_axis"] = i % 3
            kw_s["sensor_fault_gyro_ramp_deg_s2"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(0.4, 1.2))
        pv2 = replace(base_phys, **pkw, **kw_s)
        cases.append(Scenario3D(name=f"gocfv21rtls-s3-sens-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v21_int32_seed(3, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-v21-fault-rtls-750", "stratum": "S3-SensorFDIR", "env_v21": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        lat, az = _site_az(i, 2)
        _, sens, pkw = _draw(8.0, 15.4, 18.0, 26.0, 1.8, 3.0, az)
        wind, unfc_shear, shear_az = _make_go_winterjet_wind(rng, float(rng.uniform(8.0, 15.4)), float(rng.uniform(40.0, 50.0)))
        pv2 = replace(base_phys, **pkw, jet_shear_peak_m_s=unfc_shear, jet_shear_azimuth_deg=shear_az, jet_shear_alt_m=10_500.0, jet_shear_thickness_m=1_800.0)
        cases.append(Scenario3D(name=f"gocfv21rtls-s4-jet-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v21_int32_seed(3, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-v21-fault-rtls-750", "stratum": "S4-WinterJet-HighWind", "env_v21": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        lat, az = _site_az(i, 3)
        wind, sens, pkw = _draw(4.0, 15.4, 14.0, 28.0, 1.4, 3.0, az, sens_sc=2.0)
        thr_sc = float(rng.choice([0.95, 1.05]))
        drag_sc = float(rng.choice([0.82, 1.18]))
        mass_sc = float(rng.uniform(1.005, 1.015))
        pv2 = replace(base_phys, **pkw, booster_dry_mass_scale=mass_sc)
        cases.append(Scenario3D(name=f"gocfv21rtls-s5-disp-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc), sensors=sens, seed=_safe_v21_int32_seed(3, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-v21-fault-rtls-750", "stratum": "S5-ExtremeDisp", "env_v21": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    return cases


def build_go_cert_v21_fault_asds_750_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.1 750-case Wet ASDS Fault/Sensor/Jet/Disp MC (Cape 28.5N, 14.0 m/s, DP<=2.5 m, int32-safe)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261204, int(off)]))
    base_phys = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=3)
    base_gnc = GncV2Config.dm100r_asds_wet_v65()
    cases: list[Scenario3D] = []

    def _draw_asds(idx: int, hs_lo: float, hs_hi: float, surf_lo: float, surf_hi: float, aloft_lo: float, aloft_hi: float, dry_lo: float, dry_hi: float, sens_sc: float = 1.0) -> tuple[Wind3DConfig, SensorConfig3D, dict[str, Any]]:
        hs = float(rng.uniform(hs_lo, hs_hi))
        ss = 2 if hs < 1.0 else (3 if hs < 1.75 else 4)
        tp = float(np.clip(4.9 + 1.9 * hs + rng.normal(0.0, 0.35), 5.5, 10.8))
        vg = float(rng.uniform(surf_lo, surf_hi))
        va = float(rng.uniform(max(vg + 3.0, aloft_lo), aloft_hi))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-2.0, 2.0))
        ey = float(rng.uniform(-2.0, 2.0))
        wx_a, wx_f = _prof_unclipped(vg * cos(ag), va * cos(aa), ex)
        wy_a, wy_f = _prof_unclipped(vg * sin(ag), va * sin(aa), ey)
        wind = Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )
        sens = SensorConfig3D(
            position_noise_m=0.5 * sens_sc,
            velocity_noise_m_s=0.15 * sens_sc,
            attitude_noise_deg=0.05 * sens_sc,
            gyro_noise_deg_s=0.04 * sens_sc,
            accel_noise_m_s2=0.04 * sens_sc,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=0.04 * min(sens_sc, 2.0),
            observation_delay_steps=1,
            action_delay_steps=0,
        )
        pkw: dict[str, Any] = {
            "asds_sea_state": ss,
            "asds_hs_m": hs,
            "asds_tp_s": tp,
            "asds_gamma": float(rng.uniform(2.5, 4.0)),
            "asds_wave_heading_deg": float(rng.uniform(0.0, 360.0)),
            "asds_barge_heading_deg": float(rng.uniform(0.0, 360.0)),
            "asds_deck_friction_mu": float(rng.uniform(0.25, 0.40)),
            "asds_directional_spread_deg": float(rng.uniform(20.0, 35.0)),
            "asds_dp_drift_amp_m": float(rng.uniform(0.8, 2.5)),
            "asds_dp_drift_period_s": float(rng.uniform(55.0, 80.0)),
            "asds_wave_seed": _safe_v21_int32_seed(4, off, idx),
            "asds_datalink_delay_steps": 2 + (idx % 3),
            "asds_datalink_dropout_rate": float(rng.uniform(0.01, 0.05)),
            "dryden_sigma_m_s": float(rng.uniform(dry_lo, dry_hi)),
            "pogo_enabled": True,
            "pogo_freq_hz": float(rng.uniform(15.0, 21.0)),
            "pogo_coupling_gain": float(rng.uniform(0.018, 0.032)),
            "transonic_cp_shift_m": float(rng.uniform(1.0, 1.55)),
        }
        return wind, sens, pkw

    idx = 0
    for i in range(150):
        wind, sens, pkw = _draw_asds(idx, 1.4, 2.40, 4.0, 14.0, 12.0, 30.0, 1.4, 3.0)
        ph = "entry_burn" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(2.0, 4.5) if ph == "entry_burn" else rng.uniform(0.6, 1.3))
        pv2 = replace(base_phys, **pkw, engine_out_index=1, engine_out_phase=ph, engine_out_phase_elapsed_s=el)
        cases.append(Scenario3D(name=f"gocfv21asds-s1-eo-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v21_int32_seed(4, off, idx), physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-v21-fault-asds-750", "stratum": "S1-ASDS-EO", "eo_phase": ph, "env_v21": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        wind, sens, pkw = _draw_asds(idx, 1.4, 2.45, 4.0, 14.0, 12.0, 30.0, 1.4, 3.0)
        ph = "aero_glide" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(3.0, 18.0) if ph == "aero_glide" else rng.uniform(0.4, 1.5))
        deg = (1.0 if (i % 4 < 2) else -1.0) * float(rng.uniform(6.0, 8.5))
        pv2 = replace(base_phys, **pkw, fin_jam_index=i % 4, fin_jam_phase=ph, fin_jam_phase_elapsed_s=el, fin_jam_angle_deg=deg)
        cases.append(Scenario3D(name=f"gocfv21asds-s2-fj-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v21_int32_seed(4, off, idx), physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-v21-fault-asds-750", "stratum": "S2-ASDS-FinJam", "fj_phase": ph, "env_v21": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        wind, sens, pkw = _draw_asds(idx, 1.4, 2.45, 4.0, 14.0, 12.0, 30.0, 1.4, 3.0)
        kw_s: dict[str, Any] = {"gps_blackout_duration_s": float(rng.uniform(15.0, 30.0)), "sensor_fault_plume_multipath_enabled": True}
        if i % 3 == 0:
            kw_s["sensor_fault_radar_stuck_time_s"] = float(rng.uniform(350.0, 495.0))
        elif i % 3 == 1:
            kw_s["sensor_fault_radar_bias_time_s"] = float(rng.uniform(330.0, 495.0))
            kw_s["sensor_fault_radar_bias_m"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(4.5, 9.5))
        else:
            kw_s["sensor_fault_gyro_ramp_time_s"] = float(rng.uniform(50.0, 420.0))
            kw_s["sensor_fault_gyro_ramp_axis"] = i % 3
            kw_s["sensor_fault_gyro_ramp_deg_s2"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(0.4, 1.1))
        pv2 = replace(base_phys, **pkw, **kw_s)
        cases.append(Scenario3D(name=f"gocfv21asds-s3-sens-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v21_int32_seed(4, off, idx), physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-v21-fault-asds-750", "stratum": "S3-ASDS-SensorFDIR", "env_v21": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        _, sens, pkw = _draw_asds(idx, 1.8, 2.50, 9.0, 14.0, 18.0, 26.0, 1.8, 3.0)
        wind, unfc_shear, shear_az = _make_go_winterjet_wind(rng, float(rng.uniform(9.0, 14.0)), float(rng.uniform(40.0, 50.0)))
        pv2 = replace(base_phys, **pkw, jet_shear_peak_m_s=unfc_shear, jet_shear_azimuth_deg=shear_az, jet_shear_alt_m=10_500.0, jet_shear_thickness_m=1_800.0)
        cases.append(Scenario3D(name=f"gocfv21asds-s4-jet-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v21_int32_seed(4, off, idx), physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-v21-fault-asds-750", "stratum": "S4-ASDS-WinterJet-HighWind", "env_v21": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        wind, sens, pkw = _draw_asds(idx, 1.8, 2.50, 5.0, 14.0, 14.0, 28.0, 1.5, 3.0, sens_sc=2.0)
        thr_sc = float(rng.choice([0.95, 1.05]))
        drag_sc = float(rng.choice([0.82, 1.18]))
        mass_sc = float(rng.uniform(1.005, 1.015))
        pv2 = replace(base_phys, **pkw, booster_dry_mass_scale=mass_sc)
        cases.append(Scenario3D(name=f"gocfv21asds-s5-disp-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc), sensors=sens, seed=_safe_v21_int32_seed(4, off, idx), physics_v2=pv2, gnc_v2=base_gnc, expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-v21-fault-asds-750", "stratum": "S5-ASDS-ExtremeDisp", "env_v21": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    return cases


def build_v120_ascent_eo_60_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """60-case S0-Ascent-EO (1-of-7 Ascent Engine-Out T+45s..MECO-15s) suite with MECO oracle tags.

    Stratified across:
      - 20 RTLS East (Cape 28.5N, az=90 deg, winds 4..15.4 m/s, outer engine out T+45..102 s)
      - 10 RTLS Retrograde SSO (Vandenberg 34.7N, az=211.5..214.5 deg, winds 4..15.4 m/s, T+45..102 s)
      - 30 Wet ASDS East (Cape 28.5N, az=90 deg, Hs 1.0..2.50 m, winds 4..14.0 m/s, T+45..105 s)
    """
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261205, int(off)]))
    base_rtls = PhysicsV2Config.full_v32()
    base_asds = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=3)
    gnc_rtls = GncV2Config.dm100r_v65()
    gnc_asds = GncV2Config.dm100r_asds_wet_v65()
    cases: list[Scenario3D] = []

    def _sens() -> SensorConfig3D:
        return SensorConfig3D(
            position_noise_m=0.5,
            velocity_noise_m_s=0.15,
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.04,
            accel_noise_m_s2=0.04,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=0.04,
            observation_delay_steps=1,
            action_delay_steps=0,
        )

    def _wind(surf_hi: float) -> Wind3DConfig:
        vg = float(rng.uniform(4.0, surf_hi))
        va = float(rng.uniform(max(vg + 4.0, 14.0), 40.0))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-2.0, 2.0))
        ey = float(rng.uniform(-2.0, 2.0))
        wx_a, wx_f = _prof_unclipped(vg * cos(ag), va * cos(aa), ex)
        wy_a, wy_f = _prof_unclipped(vg * sin(ag), va * sin(aa), ey)
        return Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )

    # 30 RTLS (20 Cape East + 10 Vandenberg Retrograde SSO)
    t_grid_rtls = np.linspace(45.0, 102.0, 30)
    for i in range(30):
        is_sso = i >= 20
        lat = 34.7 if is_sso else 28.5
        az = float(rng.uniform(211.5, 214.5)) if is_sso else 90.0
        t_eo = float(t_grid_rtls[i])
        eng_idx = 1 + (i % 6)
        pv2 = replace(
            base_rtls,
            launch_azimuth_deg=az,
            dryden_sigma_m_s=float(rng.uniform(1.2, 2.8)),
            pad_slope_deg=float(rng.uniform(0.0, 1.8)),
            pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)),
            engine_out_index=eng_idx,
            engine_out_time_s=t_eo,
            engine_out_phase=None,
        )
        cases.append(
            Scenario3D(
                name=f"v120aeo-rtls-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True),
                wind=_wind(15.4),
                disturbances=Disturbances3D(
                    thrust_scale=float(rng.uniform(0.98, 1.02)),
                    drag_scale=float(rng.uniform(0.92, 1.08)),
                ),
                sensors=_sens(),
                seed=_safe_v21_int32_seed(5, off, i),
                physics_v2=pv2,
                gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az),
                expected_mission_mode="RTLS",
                suite_metadata={
                    "suite": "v120-ascent-eo-60",
                    "stratum": "S0-AscentEO-RTLS-SSO" if is_sso else "S0-AscentEO-RTLS-East",
                    "ascent_eo_oracle": True,
                    "intended_recovery_mode": "RTLS",
                    "eo_time_s": t_eo,
                    "eo_engine_index": eng_idx,
                    "env_v21": True,
                    "spec_v21": True,
                    "seed_offset": off,
                },
            )
        )

    # 30 Wet ASDS East (Cape 28.5N)
    t_grid_asds = np.linspace(45.0, 105.0, 30)
    for i in range(30):
        t_eo = float(t_grid_asds[i])
        eng_idx = 1 + (i % 6)
        hs = float(rng.uniform(1.0, 2.50))
        tp = float(np.clip(4.9 + 1.9 * hs + rng.normal(0.0, 0.35), 5.5, 10.8))
        w_seed = _safe_v21_int32_seed(5, off, 30 + i)
        pv2 = replace(
            base_asds,
            asds_sea_state=2 if hs < 1.0 else (3 if hs < 1.75 else 4),
            asds_hs_m=hs,
            asds_tp_s=tp,
            asds_gamma=float(rng.uniform(2.5, 4.0)),
            asds_wave_heading_deg=float(rng.uniform(0.0, 360.0)),
            asds_barge_heading_deg=float(rng.uniform(0.0, 360.0)),
            asds_deck_friction_mu=float(rng.uniform(0.25, 0.40)),
            asds_directional_spread_deg=float(rng.uniform(20.0, 35.0)),
            asds_dp_drift_amp_m=float(rng.uniform(0.8, 2.5)),
            asds_dp_drift_period_s=float(rng.uniform(55.0, 80.0)),
            asds_wave_seed=w_seed,
            asds_datalink_delay_steps=2 + (i % 3),
            asds_datalink_dropout_rate=float(rng.uniform(0.01, 0.05)),
            dryden_sigma_m_s=float(rng.uniform(1.2, 2.8)),
            engine_out_index=eng_idx,
            engine_out_time_s=t_eo,
            engine_out_phase=None,
        )
        cases.append(
            Scenario3D(
                name=f"v120aeo-asds-{i + 1:02d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True),
                wind=_wind(14.0),
                disturbances=Disturbances3D(
                    thrust_scale=float(rng.uniform(0.98, 1.02)),
                    drag_scale=float(rng.uniform(0.92, 1.08)),
                ),
                sensors=_sens(),
                seed=w_seed,
                physics_v2=pv2,
                gnc_v2=gnc_asds,
                expected_mission_mode="ASDS",
                suite_metadata={
                    "suite": "v120-ascent-eo-60",
                    "stratum": "S0-AscentEO-ASDS-East",
                    "ascent_eo_oracle": True,
                    "intended_recovery_mode": "ASDS",
                    "eo_time_s": t_eo,
                    "eo_engine_index": eng_idx,
                    "env_v21": True,
                    "spec_v21": True,
                    "seed_offset": off,
                },
            )
        )
    return cases


def build_v120_ood_blind_320_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Brand-new unseen 320-case OOD suite strictly beyond Env v2.1 bounds (RTLS >15.4 m/s, SS5, etc.).

    Leaves `v110-ood-320` 100% untouched. Designed for Gate 5 pre-registered blind OOD at offset=175000.
    """
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261206, int(off)]))
    base_rtls = PhysicsV2Config.full_v32()
    base_asds = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=4)
    gnc_rtls = GncV2Config.dm100r_v65()
    gnc_asds = GncV2Config.dm100r_asds_wet_v65()
    cases: list[Scenario3D] = []

    def _sens(sc: float = 1.0) -> SensorConfig3D:
        return SensorConfig3D(
            position_noise_m=0.5 * sc,
            velocity_noise_m_s=0.15 * sc,
            attitude_noise_deg=0.05 * sc,
            gyro_noise_deg_s=0.04 * sc,
            accel_noise_m_s2=0.04 * sc,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=0.04 * min(sc, 2.0),
            observation_delay_steps=1,
            action_delay_steps=0,
        )

    def _wind(surf_lo: float, surf_hi: float, aloft_lo: float, aloft_hi: float, err_lim: float) -> Wind3DConfig:
        vg = float(rng.uniform(surf_lo, surf_hi))
        va = float(rng.uniform(max(vg + 3.0, aloft_lo), aloft_hi))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-err_lim, err_lim))
        ey = float(rng.uniform(-err_lim, err_lim))
        wx_a, wx_f = _prof_unclipped(vg * cos(ag), va * cos(aa), ex)
        wy_a, wy_f = _prof_unclipped(vg * sin(ag), va * sin(aa), ey)
        return Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        )

    idx = 0
    # OOD-1: 80 Continuous Multi-Azimuth RTLS (35..218 deg) + wind up to 16.8 m/s (beyond 15.4 m/s LCC)
    az_grid = np.linspace(35.0, 218.0, 80)
    for i, az_val in enumerate(az_grid):
        az = float(az_val)
        lat = 28.5 if az < 150.0 else 34.7
        pv2 = replace(
            base_rtls,
            launch_azimuth_deg=az,
            dryden_sigma_m_s=float(rng.uniform(1.6, 3.2)),
            pad_slope_deg=float(rng.uniform(0.0, 2.2)),
            pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)),
            pogo_freq_hz=float(rng.uniform(15.0, 21.0)),
            pogo_coupling_gain=float(rng.uniform(0.018, 0.032)),
            transonic_cp_shift_m=float(rng.uniform(1.05, 1.55)),
        )
        cases.append(
            Scenario3D(
                name=f"v120ood-s1-az-{i + 1:03d}",
                atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True),
                wind=_wind(5.0, 16.8, 16.0, 44.0, 2.8),
                disturbances=Disturbances3D(
                    thrust_scale=float(rng.uniform(0.955, 1.045)),
                    drag_scale=float(rng.uniform(0.85, 1.16)),
                ),
                sensors=_sens(1.2),
                seed=_safe_v21_int32_seed(6, off, idx),
                physics_v2=pv2,
                gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az),
                expected_mission_mode="RTLS",
                suite_metadata={"suite": "v120-ood-blind-320", "stratum": "OOD-1-MultiAzimuth", "az_deg": az, "env_v21": True, "spec_v21": True, "seed_offset": off},
            )
        )
        idx += 1

    # OOD-2: 80 Shifted Jet-Stream Shear Altitudes (4.5, 7.0, 14.5, 17.0 km) + shear 7..13 m/s
    shear_alts = (4_500.0, 7_000.0, 14_500.0, 17_000.0)
    for i in range(80):
        is_asds = i >= 40
        s_alt = shear_alts[i % len(shear_alts)]
        s_peak = float(rng.uniform(7.0, 13.0))
        s_az = float(rng.uniform(0.0, 360.0))
        s_thk = float(rng.uniform(1_400.0, 2_200.0))
        s_seed = _safe_v21_int32_seed(6, off, idx)
        if is_asds:
            hs = float(rng.uniform(1.6, 2.50))
            tp = float(np.clip(4.9 + 1.9 * hs + rng.normal(0.0, 0.4), 5.8, 10.8))
            pv2 = replace(
                base_asds,
                asds_sea_state=3 if hs < 1.8 else 4,
                asds_hs_m=hs,
                asds_tp_s=tp,
                asds_gamma=float(rng.uniform(2.5, 4.0)),
                asds_wave_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_barge_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_dp_drift_amp_m=float(rng.uniform(1.0, 2.6)),
                asds_wave_seed=s_seed,
                dryden_sigma_m_s=float(rng.uniform(1.8, 3.2)),
                jet_shear_peak_m_s=s_peak,
                jet_shear_azimuth_deg=s_az,
                jet_shear_alt_m=s_alt,
                jet_shear_thickness_m=s_thk,
            )
            cases.append(
                Scenario3D(
                    name=f"v120ood-s2-shear-asds-{i - 39:03d}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True),
                    wind=_wind(6.0, 15.0, 18.0, 46.0, 3.0),
                    disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.97, 1.03))),
                    sensors=_sens(1.2),
                    seed=s_seed,
                    physics_v2=pv2,
                    gnc_v2=gnc_asds,
                    expected_mission_mode="ASDS",
                    suite_metadata={"suite": "v120-ood-blind-320", "stratum": "OOD-2-ShiftedShear-ASDS", "shear_alt_m": s_alt, "env_v21": True, "spec_v21": True, "seed_offset": off},
                )
            )
        else:
            is_sso = i % 2 == 1
            lat = 34.7 if is_sso else 28.5
            az = float(rng.uniform(211.5, 214.5)) if is_sso else 90.0
            pv2 = replace(
                base_rtls,
                launch_azimuth_deg=az,
                dryden_sigma_m_s=float(rng.uniform(1.8, 3.2)),
                pad_slope_deg=float(rng.uniform(0.0, 2.2)),
                pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)),
                jet_shear_peak_m_s=s_peak,
                jet_shear_azimuth_deg=s_az,
                jet_shear_alt_m=s_alt,
                jet_shear_thickness_m=s_thk,
            )
            cases.append(
                Scenario3D(
                    name=f"v120ood-s2-shear-rtls-{i + 1:03d}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True),
                    wind=_wind(6.0, 16.0, 18.0, 46.0, 3.0),
                    disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.97, 1.03))),
                    sensors=_sens(1.2),
                    seed=s_seed,
                    physics_v2=pv2,
                    gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az),
                    expected_mission_mode="RTLS",
                    suite_metadata={"suite": "v120-ood-blind-320", "stratum": "OOD-2-ShiftedShear-RTLS", "shear_alt_m": s_alt, "env_v21": True, "spec_v21": True, "seed_offset": off},
                )
            )
        idx += 1

    # OOD-3: 80 Beyond-LCC Wind (RTLS 15.5..17.5 m/s, ASDS 14.2..15.8 m/s) + Wide Prop/Aero/Turb
    for i in range(80):
        is_asds = i >= 40
        thr_sc = float(rng.uniform(0.945, 1.055))
        drag_sc = float(rng.uniform(0.80, 1.20))
        mass_sc = float(rng.uniform(1.000, 1.018))
        dry_s = float(rng.uniform(2.2, 3.6))
        cp_sh = float(rng.uniform(1.00, 1.65))
        s_seed = _safe_v21_int32_seed(6, off, idx)
        if is_asds:
            hs = float(rng.uniform(1.6, 2.50))
            tp = float(np.clip(5.0 + 1.9 * hs + rng.normal(0.0, 0.5), 5.8, 11.0))
            pv2 = replace(
                base_asds,
                asds_sea_state=4,
                asds_hs_m=hs,
                asds_tp_s=tp,
                asds_gamma=float(rng.uniform(2.5, 4.2)),
                asds_wave_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_barge_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_dp_drift_amp_m=float(rng.uniform(1.0, 2.7)),
                asds_wave_seed=s_seed,
                dryden_sigma_m_s=dry_s,
                booster_dry_mass_scale=mass_sc,
                transonic_cp_shift_m=cp_sh,
            )
            cases.append(
                Scenario3D(
                    name=f"v120ood-s3-disp-asds-{i - 39:03d}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True),
                    wind=_wind(14.2, 15.8, 18.0, 40.0, 2.8),
                    disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc),
                    sensors=_sens(2.0),
                    seed=s_seed,
                    physics_v2=pv2,
                    gnc_v2=gnc_asds,
                    expected_mission_mode="ASDS",
                    suite_metadata={"suite": "v120-ood-blind-320", "stratum": "OOD-3-BeyondWindDisp-ASDS", "env_v21": True, "spec_v21": True, "seed_offset": off},
                )
            )
        else:
            is_sso = i % 3 == 0
            lat = 34.7 if is_sso else 28.5
            az = float(rng.uniform(211.5, 214.5)) if is_sso else 90.0
            pv2 = replace(
                base_rtls,
                launch_azimuth_deg=az,
                dryden_sigma_m_s=dry_s,
                booster_dry_mass_scale=mass_sc,
                transonic_cp_shift_m=cp_sh,
                pad_slope_deg=float(rng.uniform(0.5, 2.2)),
                pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)),
            )
            cases.append(
                Scenario3D(
                    name=f"v120ood-s3-disp-rtls-{i + 1:03d}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True),
                    wind=_wind(15.5, 17.5, 18.0, 40.0, 2.8),
                    disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc),
                    sensors=_sens(2.0),
                    seed=s_seed,
                    physics_v2=pv2,
                    gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az),
                    expected_mission_mode="RTLS",
                    suite_metadata={"suite": "v120-ood-blind-320", "stratum": "OOD-3-BeyondWindDisp-RTLS", "env_v21": True, "spec_v21": True, "seed_offset": off},
                )
            )
        idx += 1

    # OOD-4: 40 Rough Sea State 5 (Hs 2.55..3.15 m) + 40 OOD Compound Faults (20 RTLS + 20 ASDS)
    for i in range(80):
        s_seed = _safe_v21_int32_seed(6, off, idx)
        if i < 40:
            hs = float(rng.uniform(2.55, 3.15))
            tp = float(np.clip(5.4 + 1.95 * hs + rng.normal(0.0, 0.5), 6.2, 12.2))
            pv2 = replace(
                base_asds,
                asds_sea_state=5,
                asds_hs_m=hs,
                asds_tp_s=tp,
                asds_gamma=float(rng.uniform(3.5, 4.8)),
                asds_wave_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_barge_heading_deg=float(rng.uniform(0.0, 360.0)),
                asds_deck_friction_mu=float(rng.uniform(0.24, 0.36)),
                asds_directional_spread_deg=float(rng.uniform(22.0, 38.0)),
                asds_dp_drift_amp_m=float(rng.uniform(1.2, 2.8)),
                asds_wave_seed=s_seed,
                dryden_sigma_m_s=float(rng.uniform(1.8, 3.2)),
            )
            cases.append(
                Scenario3D(
                    name=f"v120ood-s4-sea5-{i + 1:03d}",
                    atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True),
                    wind=_wind(6.0, 14.5, 16.0, 34.0, 2.5),
                    disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.97, 1.03))),
                    sensors=_sens(1.4),
                    seed=s_seed,
                    physics_v2=pv2,
                    gnc_v2=gnc_asds,
                    expected_mission_mode="ASDS",
                    suite_metadata={"suite": "v120-ood-blind-320", "stratum": "OOD-4-RoughSea5", "hs_m": hs, "env_v21": True, "spec_v21": True, "seed_offset": off},
                )
            )
        else:
            j = i - 40
            is_asds = (j % 2 == 1)
            if is_asds:
                hs = float(rng.uniform(1.9, 2.65))
                tp = float(np.clip(5.0 + 1.9 * hs + rng.normal(0.0, 0.4), 6.0, 11.2))
                kw_a: dict[str, Any] = {
                    "asds_sea_state": 4 if hs <= 2.5 else 5,
                    "asds_hs_m": hs,
                    "asds_tp_s": tp,
                    "asds_gamma": float(rng.uniform(2.8, 4.2)),
                    "asds_wave_heading_deg": float(rng.uniform(0.0, 360.0)),
                    "asds_barge_heading_deg": float(rng.uniform(0.0, 360.0)),
                    "asds_dp_drift_amp_m": float(rng.uniform(1.0, 2.6)),
                    "asds_wave_seed": s_seed,
                    "dryden_sigma_m_s": float(rng.uniform(1.8, 3.2)),
                    "gps_blackout_duration_s": float(rng.uniform(18.0, 30.0)),
                }
                if (j // 2) % 2 == 0:
                    kw_a.update(fin_jam_index=j % 4, fin_jam_phase="aero_glide", fin_jam_phase_elapsed_s=float(rng.uniform(4.0, 16.0)), fin_jam_angle_deg=(1.0 if j % 4 < 2 else -1.0) * float(rng.uniform(6.5, 8.5)))
                else:
                    kw_a.update(engine_out_index=1, engine_out_phase="entry_burn", engine_out_phase_elapsed_s=float(rng.uniform(2.0, 4.5)))
                cases.append(
                    Scenario3D(
                        name=f"v120ood-s4-flt-asds-{j + 1:03d}",
                        atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True),
                        wind=_wind(6.0, 14.5, 14.0, 34.0, 2.5),
                        disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.96, 1.04)), drag_scale=float(rng.uniform(0.88, 1.12))),
                        sensors=_sens(1.5),
                        seed=s_seed,
                        physics_v2=replace(base_asds, **kw_a),
                        gnc_v2=gnc_asds,
                        expected_mission_mode="ASDS",
                        suite_metadata={"suite": "v120-ood-blind-320", "stratum": "OOD-4-FaultDisp-ASDS", "env_v21": True, "spec_v21": True, "seed_offset": off},
                    )
                )
            else:
                is_sso = (j // 2) % 3 == 0
                lat = 34.7 if is_sso else 28.5
                az = float(rng.uniform(211.5, 214.5)) if is_sso else 90.0
                kw_r: dict[str, Any] = {
                    "launch_azimuth_deg": az,
                    "dryden_sigma_m_s": float(rng.uniform(1.8, 3.2)),
                    "pad_slope_deg": float(rng.uniform(0.5, 2.2)),
                    "pad_slope_azimuth_deg": float(rng.uniform(0.0, 360.0)),
                    "gps_blackout_duration_s": float(rng.uniform(18.0, 30.0)),
                }
                if (j // 2) % 2 == 0:
                    kw_r.update(fin_jam_index=j % 4, fin_jam_phase="landing_burn", fin_jam_phase_elapsed_s=float(rng.uniform(0.5, 1.6)), fin_jam_angle_deg=(1.0 if j % 4 < 2 else -1.0) * float(rng.uniform(6.5, 8.5)))
                else:
                    kw_r.update(engine_out_index=1, engine_out_phase="boostback", engine_out_phase_elapsed_s=float(rng.uniform(2.5, 6.0)))
                cases.append(
                    Scenario3D(
                        name=f"v120ood-s4-flt-rtls-{j + 1:03d}",
                        atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True),
                        wind=_wind(6.0, 16.0, 14.0, 34.0, 2.5),
                        disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.96, 1.04)), drag_scale=float(rng.uniform(0.88, 1.12))),
                        sensors=_sens(1.5),
                        seed=s_seed,
                        physics_v2=replace(base_rtls, **kw_r),
                        gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az),
                        expected_mission_mode="RTLS",
                        suite_metadata={"suite": "v120-ood-blind-320", "stratum": "OOD-4-FaultDisp-RTLS", "env_v21": True, "spec_v21": True, "seed_offset": off},
                    )
                )
        idx += 1
    return cases


def _safe_v22_int32_seed(suite_id: int, offset: int, idx: int) -> int:
    """Deterministic signed 32-bit C++ safe seed for additive Env v2.2 suites (< INT32_MAX)."""
    bucket_base = (1 + (int(suite_id) % 6)) * 300_000_000
    h = int.from_bytes(
        hashlib.blake2b(f"dm100_v22:{int(suite_id)}:{int(offset)}".encode("ascii"), digest_size=4).digest(),
        "little",
    )
    slot = h % 29_900
    return bucket_base + slot * 10_000 + int(idx)


def _asds_anchor_for_az(az_deg: float) -> tuple[float, float]:
    """Rotate DM100-R 315 km downrange + 4.8 km Coriolis-right ASDS station to arbitrary azimuth."""
    az = radians(float(az_deg))
    s_az, c_az = sin(az), cos(az)
    return (315_000.0 * s_az + 4_800.0 * c_az, 315_000.0 * c_az - 4_800.0 * s_az)


def _make_v22_gram_wind(
    sx: float,
    sy: float,
    jx: float,
    jy: float,
    ex: float,
    ey: float,
    wz: float = 0.0,
    gust_amp: float = 0.0,
    gust_az: float = 0.0,
    gust_start: float = 100.0,
    gust_dur: float = 90.0,
    gust_alt: float = 10_000.0,
) -> Wind3DConfig:
    """Meteorologically authentic GRAM-style tropopause jet profile (surface 0..50 m -> peak 10.5 km -> 0 at 30 km)."""
    ex_c = float(np.clip(ex, -3.5, 3.5))
    ey_c = float(np.clip(ey, -3.5, 3.5))
    wx_a = (
        (0.0, sx),
        (50.0, sx),
        (2_000.0, 0.85 * sx + 0.20 * jx),
        (7_000.0, 0.30 * sx + 0.68 * jx),
        (10_500.0, jx),
        (15_000.0, 0.35 * jx),
        (22_000.0, 0.10 * jx),
        (30_000.0, 0.0),
        (100_000.0, 0.0),
    )
    wy_a = (
        (0.0, sy),
        (50.0, sy),
        (2_000.0, 0.85 * sy + 0.20 * jy),
        (7_000.0, 0.30 * sy + 0.68 * jy),
        (10_500.0, jy),
        (15_000.0, 0.35 * jy),
        (22_000.0, 0.10 * jy),
        (30_000.0, 0.0),
        (100_000.0, 0.0),
    )
    wx_f = tuple((alt, val - ex_c) if alt <= 22_000.0 else (alt, val) for alt, val in wx_a)
    wy_f = tuple((alt, val - ey_c) if alt <= 22_000.0 else (alt, val) for alt, val in wy_a)
    return Wind3DConfig(
        wind_x_profile=wx_a,
        wind_y_profile=wy_a,
        wind_z_profile=((0.0, wz), (100_000.0, wz)),
        forecast_wind_x_profile=wx_f,
        forecast_wind_y_profile=wy_f,
        gust_amplitude_m_s=gust_amp,
        gust_azimuth_rad=gust_az,
        gust_start_s=gust_start,
        gust_duration_s=gust_dur,
        gust_altitude_center_m=gust_alt,
    )


def build_go_cert_v22_rtls_4000_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.2 4,000-case RTLS cert suite: realistic Cape 42..138 / VSFB 189..196, GRAM jet<=72 m/s, valve lag."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261211, int(off)]))
    base_cases = build_mc_v65_rtls_suite(
        n_replicates=40,
        per_replicate=100,
        root_seed=20261211 + off,
        name_prefix="gocertv22-rtls",
        suite_name="go-cert-v22-rtls-4000",
    )
    out: list[Scenario3D] = []
    for idx, sc in enumerate(base_cases):
        raw_az = float(sc.physics_v2.launch_azimuth_deg) if sc.physics_v2 is not None else 90.0
        is_vsfb = raw_az >= 150.0
        site_lat = 34.7 if is_vsfb else 28.5
        launch_az = float(rng.uniform(189.0, 196.0)) if is_vsfb else float(rng.uniform(42.0, 138.0))
        is_hw = (idx % 7 == 0)
        is_wjet = (idx % 11 == 0)

        wx0, wy0 = sc.wind.wind_x_profile, sc.wind.wind_y_profile
        fwx0, fwy0 = sc.wind.forecast_wind_x_profile, sc.wind.forecast_wind_y_profile
        sx0, sy0 = float(wx0[0][1]), float(wy0[0][1])
        sw0 = float(np.hypot(sx0, sy0))
        az_g = float(np.arctan2(sy0, sx0)) if sw0 > 1e-6 else float(rng.uniform(0.0, 2.0 * pi))
        sw = float(np.clip(float(rng.uniform(10.0, 15.4)) if is_hw else sw0, 0.2, 15.4))
        jx0, jy0 = float(wx0[-1][1]), float(wy0[-1][1])
        aw0 = float(np.hypot(jx0, jy0))
        az_j = float(np.arctan2(jy0, jx0)) if aw0 > 1e-6 else float(rng.uniform(0.0, 2.0 * pi))
        aw = (
            float(rng.uniform(45.0, 70.0))
            if is_wjet
            else float(
                np.clip(max(aw0, float(rng.uniform(max(sw + 3.0, 12.0), 46.0))), sw, 72.0)
            )
        )
        ex0 = float(wx0[0][1] - fwx0[0][1]) if fwx0 else float(rng.normal(0.0, 1.0))
        ey0 = float(wy0[0][1] - fwy0[0][1]) if fwy0 else float(rng.normal(0.0, 1.0))
        wz0 = float(sc.wind.wind_z_profile[0][1]) if sc.wind.wind_z_profile else 0.0
        wind_use = _make_v22_gram_wind(
            sw * cos(az_g),
            sw * sin(az_g),
            aw * cos(az_j),
            aw * sin(az_j),
            ex0,
            ey0,
            wz=wz0,
            gust_amp=float(sc.wind.gust_amplitude_m_s),
            gust_az=float(sc.wind.gust_azimuth_rad),
            gust_start=float(sc.wind.gust_start_s),
            gust_dur=float(sc.wind.gust_duration_s),
            gust_alt=float(sc.wind.gust_altitude_center_m),
        )
        pv2 = sc.physics_v2
        if pv2 is not None:
            dry_raw = float(pv2.dryden_sigma_m_s or 1.0)
            dry_full = float(np.clip(1.0 + (dry_raw - 1.0) * (2.0 / 1.5), 1.0, 3.0))
            sh_cl = float(np.clip(float(pv2.jet_shear_peak_m_s or 0.0), -8.0, 8.0))
            tv_sc = float(rng.uniform(0.85, 1.35))
            p_upd: dict[str, Any] = {
                "launch_azimuth_deg": launch_az,
                "dryden_sigma_m_s": dry_full,
                "jet_shear_peak_m_s": float(rng.uniform(4.0, 8.0)) if is_wjet else sh_cl,
                "throttle_valve_tau_scale": tv_sc,
            }
            if is_wjet:
                p_upd.update(
                    jet_shear_azimuth_deg=float((np.degrees(az_j) + 45.0) % 360.0),
                    jet_shear_alt_m=10_500.0,
                    jet_shear_thickness_m=1_800.0,
                )
            pv2 = replace(pv2, **p_upd)
        gv2 = replace(sc.gnc_v2, launch_azimuth_deg=launch_az) if sc.gnc_v2 is not None else None
        meta = dict(sc.suite_metadata or {})
        meta.update(
            {
                "suite": "go-cert-v22-rtls-4000",
                "env_v22": True,
                "spec_v21": True,
                "launch_site": "Vandenberg" if is_vsfb else "Cape",
                "launch_azimuth_deg": launch_az,
                "high_wind_stress_band": bool(is_hw),
                "winter_jet_aloft_band": bool(is_wjet),
                "seed_offset": off,
            }
        )
        out.append(
            replace(
                sc,
                atmosphere=replace(sc.atmosphere, latitude_deg=site_lat),
                wind=wind_use,
                seed=_safe_v22_int32_seed(1, off, idx),
                physics_v2=pv2,
                gnc_v2=gv2,
                suite_metadata=meta,
            )
        )
    return out


def build_go_cert_v22_asds_wet_4000_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.2 4,000-case Wet ASDS cert suite: Cape 42..138 + rotated barge, GRAM jet<=72 m/s, valve lag."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261212, int(off)]))
    base_cases = build_mc_v65_asds_wet_suite(
        n_replicates=40,
        per_replicate=100,
        root_seed=20261212 + off,
        name_prefix="gocertv22-asds",
        suite_name="go-cert-v22-asds-wet-4000",
        wave_seed_base=_safe_v22_int32_seed(2, off, 0),
    )
    out: list[Scenario3D] = []
    for idx, sc in enumerate(base_cases):
        launch_az = float(rng.uniform(42.0, 138.0))
        anchor_xy = _asds_anchor_for_az(launch_az)
        is_hw = (idx % 7 == 0)
        is_wjet = (idx % 11 == 0)

        wx0, wy0 = sc.wind.wind_x_profile, sc.wind.wind_y_profile
        fwx0, fwy0 = sc.wind.forecast_wind_x_profile, sc.wind.forecast_wind_y_profile
        sx0, sy0 = float(wx0[0][1]), float(wy0[0][1])
        sw0 = float(np.hypot(sx0, sy0))
        az_g = float(np.arctan2(sy0, sx0)) if sw0 > 1e-6 else float(rng.uniform(0.0, 2.0 * pi))
        sw = float(np.clip(float(rng.uniform(10.0, 14.0)) if is_hw else sw0, 0.5, 14.0))
        jx0, jy0 = float(wx0[-1][1]), float(wy0[-1][1])
        aw0 = float(np.hypot(jx0, jy0))
        az_j = float(np.arctan2(jy0, jx0)) if aw0 > 1e-6 else float(rng.uniform(0.0, 2.0 * pi))
        aw = (
            float(rng.uniform(45.0, 70.0))
            if is_wjet
            else float(rng.uniform(max(sw + 4.0, 14.0), 48.0))
        )
        ex0 = float(wx0[0][1] - fwx0[0][1]) if fwx0 else float(rng.normal(0.0, 1.0))
        ey0 = float(wy0[0][1] - fwy0[0][1]) if fwy0 else float(rng.normal(0.0, 1.0))
        wind_use = _make_v22_gram_wind(
            sw * cos(az_g), sw * sin(az_g), aw * cos(az_j), aw * sin(az_j), ex0, ey0
        )

        pv2 = sc.physics_v2
        if pv2 is not None:
            dp_raw = float(pv2.asds_dp_drift_amp_m)
            dp_scaled = float(np.clip(0.8 + (dp_raw - 0.8) * (1.7 / 1.4), 0.8, 2.5))
            w_seed = _safe_v22_int32_seed(2, off, idx)
            tv_sc = float(rng.uniform(0.85, 1.35))
            hs_new = min(float(pv2.asds_hs_m or 0.0), 2.50)
            dry_new = min(float(pv2.dryden_sigma_m_s or 0.0), 3.0)
            sh_cl = float(np.clip(float(pv2.jet_shear_peak_m_s or 0.0), -8.0, 8.0))
            p_upd: dict[str, Any] = {
                "launch_azimuth_deg": launch_az,
                "asds_anchor_xy_m": anchor_xy,
                "asds_hs_m": hs_new,
                "asds_sea_state": min(int(pv2.asds_sea_state or 3), 4),
                "asds_dp_drift_amp_m": dp_scaled,
                "asds_wave_seed": w_seed,
                "dryden_sigma_m_s": dry_new,
                "jet_shear_peak_m_s": float(rng.uniform(4.0, 8.0)) if is_wjet else sh_cl,
                "throttle_valve_tau_scale": tv_sc,
            }
            if is_wjet:
                p_upd.update(
                    jet_shear_azimuth_deg=float((np.degrees(az_j) + 45.0) % 360.0),
                    jet_shear_alt_m=10_500.0,
                    jet_shear_thickness_m=1_800.0,
                )
            pv2 = replace(pv2, **p_upd)
        gv2 = (
            replace(sc.gnc_v2, launch_azimuth_deg=launch_az, asds_anchor_xy_m=anchor_xy)
            if sc.gnc_v2 is not None
            else None
        )
        meta = dict(sc.suite_metadata or {})
        meta.update(
            {
                "suite": "go-cert-v22-asds-wet-4000",
                "env_v22": True,
                "spec_v21": True,
                "launch_site": "Cape",
                "launch_azimuth_deg": launch_az,
                "high_wind_stress_band": bool(is_hw),
                "winter_jet_aloft_band": bool(is_wjet),
                "seed_offset": off,
            }
        )
        out.append(
            replace(
                sc,
                atmosphere=replace(sc.atmosphere, latitude_deg=28.5),
                wind=wind_use,
                seed=_safe_v22_int32_seed(2, off, idx),
                physics_v2=pv2,
                gnc_v2=gv2,
                suite_metadata=meta,
            )
        )
    return out


def build_go_cert_v22_fault_rtls_900_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.2 900-case RTLS Fault/Sensor/WinterJet(45..70)/Disp/ThrottleValve MC (Cape 42..138 / VSFB 189..196)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261213, int(off)]))
    base_phys = PhysicsV2Config.full_v32()
    base_gnc = GncV2Config.dm100r_v65()
    cases: list[Scenario3D] = []

    def _draw(surf_lo: float, surf_hi: float, aloft_lo: float, aloft_hi: float, dry_lo: float, dry_hi: float, az_deg: float, sens_sc: float = 1.0, tv_lo: float = 0.85, tv_hi: float = 1.35) -> tuple[Wind3DConfig, SensorConfig3D, dict[str, Any]]:
        vg = float(rng.uniform(surf_lo, surf_hi))
        va = float(rng.uniform(max(vg + 3.0, aloft_lo), aloft_hi))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-2.0, 2.0))
        ey = float(rng.uniform(-2.0, 2.0))
        wind = _make_v22_gram_wind(vg * cos(ag), vg * sin(ag), va * cos(aa), va * sin(aa), ex, ey)
        sens = SensorConfig3D(
            position_noise_m=0.5 * sens_sc,
            velocity_noise_m_s=0.15 * sens_sc,
            attitude_noise_deg=0.05 * sens_sc,
            gyro_noise_deg_s=0.04 * sens_sc,
            accel_noise_m_s2=0.04 * sens_sc,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=0.04 * min(sens_sc, 2.0),
            observation_delay_steps=1,
            action_delay_steps=0,
        )
        pkw: dict[str, Any] = {
            "launch_azimuth_deg": az_deg,
            "dryden_sigma_m_s": float(rng.uniform(dry_lo, dry_hi)),
            "pad_slope_deg": float(rng.uniform(0.0, 2.2)),
            "pad_slope_azimuth_deg": float(rng.uniform(0.0, 360.0)),
            "pogo_freq_hz": float(rng.uniform(15.0, 21.0)),
            "pogo_coupling_gain": float(rng.uniform(0.018, 0.032)),
            "transonic_cp_shift_m": float(rng.uniform(1.0, 1.55)),
            "throttle_valve_tau_scale": float(rng.uniform(tv_lo, tv_hi)),
        }
        return wind, sens, pkw

    def _site_az(i: int, polar_ratio_mod: int = 3) -> tuple[float, float]:
        if i % polar_ratio_mod == 0:
            return 34.7, float(rng.uniform(189.0, 196.0))
        return 28.5, float(rng.uniform(42.0, 138.0))

    idx = 0
    for i in range(150):
        lat, az = _site_az(i, 3)
        wind, sens, pkw = _draw(3.0, 15.4, 12.0, 38.0, 1.2, 3.0, az)
        ph = ("boostback", "entry_burn", "landing_burn")[i % 3]
        el = float(rng.uniform(2.0, 6.0) if ph != "landing_burn" else rng.uniform(0.6, 1.5))
        pv2 = replace(base_phys, **pkw, engine_out_index=1, engine_out_phase=ph, engine_out_phase_elapsed_s=el)
        cases.append(Scenario3D(name=f"gocfv22rtls-s1-eo-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v22_int32_seed(3, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-v22-fault-rtls-900", "stratum": "S1-EO-PostSep", "eo_phase": ph, "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        lat, az = _site_az(i, 3)
        wind, sens, pkw = _draw(3.0, 15.4, 12.0, 38.0, 1.2, 3.0, az)
        ph = "aero_glide" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(3.0, 18.0) if ph == "aero_glide" else rng.uniform(0.4, 1.8))
        deg = (1.0 if (i % 4 < 2) else -1.0) * float(rng.uniform(6.0, 8.5))
        pv2 = replace(base_phys, **pkw, fin_jam_index=i % 4, fin_jam_phase=ph, fin_jam_phase_elapsed_s=el, fin_jam_angle_deg=deg)
        cases.append(Scenario3D(name=f"gocfv22rtls-s2-fj-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v22_int32_seed(3, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-v22-fault-rtls-900", "stratum": "S2-FinJam", "fj_phase": ph, "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        lat, az = _site_az(i, 3)
        wind, sens, pkw = _draw(3.0, 15.4, 12.0, 38.0, 1.2, 3.0, az)
        kw_s: dict[str, Any] = {"gps_blackout_duration_s": float(rng.uniform(15.0, 30.0)), "sensor_fault_plume_multipath_enabled": True}
        if i % 3 == 0:
            kw_s["sensor_fault_radar_stuck_time_s"] = float(rng.uniform(350.0, 495.0))
        elif i % 3 == 1:
            kw_s["sensor_fault_radar_bias_time_s"] = float(rng.uniform(330.0, 495.0))
            kw_s["sensor_fault_radar_bias_m"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(4.5, 10.0))
        else:
            kw_s["sensor_fault_gyro_ramp_time_s"] = float(rng.uniform(40.0, 430.0))
            kw_s["sensor_fault_gyro_ramp_axis"] = i % 3
            kw_s["sensor_fault_gyro_ramp_deg_s2"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(0.4, 1.2))
        pv2 = replace(base_phys, **pkw, **kw_s)
        cases.append(Scenario3D(name=f"gocfv22rtls-s3-sens-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v22_int32_seed(3, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-v22-fault-rtls-900", "stratum": "S3-SensorFDIR", "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        lat, az = _site_az(i, 2)
        _, sens, pkw = _draw(8.0, 15.4, 20.0, 32.0, 1.8, 3.0, az)
        wind, unfc_shear, shear_az = _make_go_winterjet_wind(rng, float(rng.uniform(8.0, 15.4)), float(rng.uniform(45.0, 70.0)))
        pv2 = replace(base_phys, **pkw, jet_shear_peak_m_s=unfc_shear, jet_shear_azimuth_deg=shear_az, jet_shear_alt_m=10_500.0, jet_shear_thickness_m=1_800.0)
        cases.append(Scenario3D(name=f"gocfv22rtls-s4-jet-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v22_int32_seed(3, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-v22-fault-rtls-900", "stratum": "S4-WinterJet-HighWind", "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        lat, az = _site_az(i, 3)
        wind, sens, pkw = _draw(4.0, 15.4, 16.0, 42.0, 1.4, 3.0, az, sens_sc=2.0, tv_lo=0.80, tv_hi=1.40)
        thr_sc = float(rng.choice([0.95, 1.05]))
        drag_sc = float(rng.choice([0.82, 1.18]))
        mass_sc = float(rng.uniform(1.005, 1.015))
        pv2 = replace(base_phys, **pkw, booster_dry_mass_scale=mass_sc)
        cases.append(Scenario3D(name=f"gocfv22rtls-s5-disp-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc), sensors=sens, seed=_safe_v22_int32_seed(3, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-v22-fault-rtls-900", "stratum": "S5-ExtremeDisp", "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        lat, az = _site_az(i, 3)
        wind, sens, pkw = _draw(3.0, 15.4, 12.0, 40.0, 1.2, 3.0, az, tv_lo=0.95, tv_hi=1.15)
        if i < 75:
            ph = "entry_burn" if (i % 2 == 0) else "landing_burn"
            el = float(rng.uniform(1.5, 4.5) if ph == "entry_burn" else rng.uniform(0.3, 2.0))
            tau_f = float(rng.uniform(2.5, 4.5))
            pv2 = replace(base_phys, **pkw, throttle_valve_fault_phase=ph, throttle_valve_fault_phase_elapsed_s=el, throttle_valve_fault_tau_scale=tau_f)
            sub = "S6a-SluggishValve"
        else:
            j = i - 75
            ph = ("boostback", "entry_burn", "landing_burn")[j % 3]
            el = float(rng.uniform(2.0, 6.0) if ph != "landing_burn" else rng.uniform(0.25, 1.1))
            eng_i = 1 if (j % 2 == 0) else 4
            pv2 = replace(base_phys, **pkw, throttle_stuck_index=eng_i, throttle_stuck_phase=ph, throttle_stuck_phase_elapsed_s=el)
            sub = "S6b-StuckOuterValve"
        cases.append(Scenario3D(name=f"gocfv22rtls-s6-tv-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v22_int32_seed(3, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "go-cert-v22-fault-rtls-900", "stratum": "S6-ThrottleValve", "sub_stratum": sub, "tv_phase": ph, "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    return cases


def build_go_cert_v22_fault_asds_900_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.2 900-case Wet ASDS Fault/Sensor/WinterJet(45..70)/Disp/ThrottleValve MC (Cape 42..138)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261214, int(off)]))
    base_phys = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=3)
    base_gnc = GncV2Config.dm100r_asds_wet_v65()
    cases: list[Scenario3D] = []

    def _draw_asds(idx: int, hs_lo: float, hs_hi: float, surf_lo: float, surf_hi: float, aloft_lo: float, aloft_hi: float, dry_lo: float, dry_hi: float, sens_sc: float = 1.0, tv_lo: float = 0.85, tv_hi: float = 1.35) -> tuple[float, tuple[float, float], Wind3DConfig, SensorConfig3D, dict[str, Any]]:
        az_deg = float(rng.uniform(42.0, 138.0))
        anchor_xy = _asds_anchor_for_az(az_deg)
        hs = float(rng.uniform(hs_lo, hs_hi))
        ss = 2 if hs < 1.0 else (3 if hs < 1.75 else 4)
        tp = float(np.clip(4.9 + 1.9 * hs + rng.normal(0.0, 0.35), 5.5, 10.8))
        vg = float(rng.uniform(surf_lo, surf_hi))
        va = float(rng.uniform(max(vg + 3.0, aloft_lo), aloft_hi))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-2.0, 2.0))
        ey = float(rng.uniform(-2.0, 2.0))
        wind = _make_v22_gram_wind(vg * cos(ag), vg * sin(ag), va * cos(aa), va * sin(aa), ex, ey)
        sens = SensorConfig3D(
            position_noise_m=0.5 * sens_sc,
            velocity_noise_m_s=0.15 * sens_sc,
            attitude_noise_deg=0.05 * sens_sc,
            gyro_noise_deg_s=0.04 * sens_sc,
            accel_noise_m_s2=0.04 * sens_sc,
            gyro_bias_deg_s=(0.015, -0.015, 0.012),
            dropout_rate=0.04 * min(sens_sc, 2.0),
            observation_delay_steps=1,
            action_delay_steps=0,
        )
        pkw: dict[str, Any] = {
            "launch_azimuth_deg": az_deg,
            "asds_anchor_xy_m": anchor_xy,
            "asds_sea_state": ss,
            "asds_hs_m": hs,
            "asds_tp_s": tp,
            "asds_gamma": float(rng.uniform(2.5, 4.0)),
            "asds_wave_heading_deg": float(rng.uniform(0.0, 360.0)),
            "asds_barge_heading_deg": float(rng.uniform(0.0, 360.0)),
            "asds_deck_friction_mu": float(rng.uniform(0.25, 0.40)),
            "asds_directional_spread_deg": float(rng.uniform(20.0, 35.0)),
            "asds_dp_drift_amp_m": float(rng.uniform(0.8, 2.5)),
            "asds_dp_drift_period_s": float(rng.uniform(55.0, 80.0)),
            "asds_wave_seed": _safe_v22_int32_seed(4, off, idx),
            "asds_datalink_delay_steps": 2 + (idx % 3),
            "asds_datalink_dropout_rate": float(rng.uniform(0.01, 0.05)),
            "dryden_sigma_m_s": float(rng.uniform(dry_lo, dry_hi)),
            "pogo_enabled": True,
            "pogo_freq_hz": float(rng.uniform(15.0, 21.0)),
            "pogo_coupling_gain": float(rng.uniform(0.018, 0.032)),
            "transonic_cp_shift_m": float(rng.uniform(1.0, 1.55)),
            "throttle_valve_tau_scale": float(rng.uniform(tv_lo, tv_hi)),
        }
        return az_deg, anchor_xy, wind, sens, pkw

    idx = 0
    for i in range(150):
        az, anc, wind, sens, pkw = _draw_asds(idx, 1.4, 2.40, 4.0, 14.0, 14.0, 38.0, 1.4, 3.0)
        ph = "entry_burn" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(2.0, 4.5) if ph == "entry_burn" else rng.uniform(0.6, 1.3))
        pv2 = replace(base_phys, **pkw, engine_out_index=1, engine_out_phase=ph, engine_out_phase_elapsed_s=el)
        cases.append(Scenario3D(name=f"gocfv22asds-s1-eo-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v22_int32_seed(4, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-v22-fault-asds-900", "stratum": "S1-ASDS-EO", "eo_phase": ph, "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        az, anc, wind, sens, pkw = _draw_asds(idx, 1.4, 2.45, 4.0, 14.0, 14.0, 38.0, 1.4, 3.0)
        ph = "aero_glide" if (i % 2 == 0) else "landing_burn"
        el = float(rng.uniform(3.0, 18.0) if ph == "aero_glide" else rng.uniform(0.4, 1.5))
        deg = (1.0 if (i % 4 < 2) else -1.0) * float(rng.uniform(6.0, 8.5))
        pv2 = replace(base_phys, **pkw, fin_jam_index=i % 4, fin_jam_phase=ph, fin_jam_phase_elapsed_s=el, fin_jam_angle_deg=deg)
        cases.append(Scenario3D(name=f"gocfv22asds-s2-fj-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v22_int32_seed(4, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-v22-fault-asds-900", "stratum": "S2-ASDS-FinJam", "fj_phase": ph, "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        az, anc, wind, sens, pkw = _draw_asds(idx, 1.4, 2.45, 4.0, 14.0, 14.0, 38.0, 1.4, 3.0)
        kw_s: dict[str, Any] = {"gps_blackout_duration_s": float(rng.uniform(15.0, 30.0)), "sensor_fault_plume_multipath_enabled": True}
        if i % 3 == 0:
            kw_s["sensor_fault_radar_stuck_time_s"] = float(rng.uniform(350.0, 495.0))
        elif i % 3 == 1:
            kw_s["sensor_fault_radar_bias_time_s"] = float(rng.uniform(330.0, 495.0))
            kw_s["sensor_fault_radar_bias_m"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(4.5, 9.5))
        else:
            kw_s["sensor_fault_gyro_ramp_time_s"] = float(rng.uniform(50.0, 420.0))
            kw_s["sensor_fault_gyro_ramp_axis"] = i % 3
            kw_s["sensor_fault_gyro_ramp_deg_s2"] = (1.0 if i % 2 == 0 else -1.0) * float(rng.uniform(0.4, 1.1))
        pv2 = replace(base_phys, **pkw, **kw_s)
        cases.append(Scenario3D(name=f"gocfv22asds-s3-sens-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v22_int32_seed(4, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-v22-fault-asds-900", "stratum": "S3-ASDS-SensorFDIR", "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        az, anc, _, sens, pkw = _draw_asds(idx, 1.8, 2.50, 9.0, 14.0, 20.0, 32.0, 1.8, 3.0)
        wind, unfc_shear, shear_az = _make_go_winterjet_wind(rng, float(rng.uniform(9.0, 14.0)), float(rng.uniform(45.0, 70.0)))
        pv2 = replace(base_phys, **pkw, jet_shear_peak_m_s=unfc_shear, jet_shear_azimuth_deg=shear_az, jet_shear_alt_m=10_500.0, jet_shear_thickness_m=1_800.0)
        cases.append(Scenario3D(name=f"gocfv22asds-s4-jet-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v22_int32_seed(4, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-v22-fault-asds-900", "stratum": "S4-ASDS-WinterJet-HighWind", "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        az, anc, wind, sens, pkw = _draw_asds(idx, 1.8, 2.50, 5.0, 14.0, 16.0, 42.0, 1.5, 3.0, sens_sc=2.0, tv_lo=0.80, tv_hi=1.40)
        thr_sc = float(rng.choice([0.95, 1.05]))
        drag_sc = float(rng.choice([0.82, 1.18]))
        mass_sc = float(rng.uniform(1.005, 1.015))
        pv2 = replace(base_phys, **pkw, booster_dry_mass_scale=mass_sc)
        cases.append(Scenario3D(name=f"gocfv22asds-s5-disp-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc), sensors=sens, seed=_safe_v22_int32_seed(4, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-v22-fault-asds-900", "stratum": "S5-ASDS-ExtremeDisp", "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    for i in range(150):
        az, anc, wind, sens, pkw = _draw_asds(idx, 1.4, 2.45, 4.0, 14.0, 14.0, 40.0, 1.4, 3.0, tv_lo=0.95, tv_hi=1.15)
        if i < 75:
            ph = "entry_burn" if (i % 2 == 0) else "landing_burn"
            el = float(rng.uniform(1.5, 4.0) if ph == "entry_burn" else rng.uniform(0.3, 2.0))
            tau_f = float(rng.uniform(2.5, 4.5))
            pv2 = replace(base_phys, **pkw, throttle_valve_fault_phase=ph, throttle_valve_fault_phase_elapsed_s=el, throttle_valve_fault_tau_scale=tau_f)
            sub = "S6a-ASDS-SluggishValve"
        else:
            j = i - 75
            ph = "entry_burn" if (j % 2 == 0) else "landing_burn"
            el = float(rng.uniform(1.5, 4.0) if ph == "entry_burn" else rng.uniform(0.25, 1.0))
            eng_i = 1 if (j % 2 == 0) else 4
            pv2 = replace(base_phys, **pkw, throttle_stuck_index=eng_i, throttle_stuck_phase=ph, throttle_stuck_phase_elapsed_s=el)
            sub = "S6b-ASDS-StuckOuterValve"
        cases.append(Scenario3D(name=f"gocfv22asds-s6-tv-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=wind, disturbances=Disturbances3D(), sensors=sens, seed=_safe_v22_int32_seed(4, off, idx), physics_v2=pv2, gnc_v2=replace(base_gnc, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "go-cert-v22-fault-asds-900", "stratum": "S6-ASDS-ThrottleValve", "sub_stratum": sub, "tv_phase": ph, "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    return cases


def build_v22_ascent_eo_60_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.2 60-case S0-Ascent-EO suite (Cape 42..138, VSFB 189..196, aloft<=65 m/s, valve lag)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261215, int(off)]))
    base_rtls = PhysicsV2Config.full_v32()
    base_asds = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=3)
    gnc_rtls = GncV2Config.dm100r_v65()
    gnc_asds = GncV2Config.dm100r_asds_wet_v65()
    cases: list[Scenario3D] = []

    def _sens() -> SensorConfig3D:
        return SensorConfig3D(position_noise_m=0.5, velocity_noise_m_s=0.15, attitude_noise_deg=0.05, gyro_noise_deg_s=0.04, accel_noise_m_s2=0.04, gyro_bias_deg_s=(0.015, -0.015, 0.012), dropout_rate=0.04, observation_delay_steps=1, action_delay_steps=0)

    def _wind(surf_hi: float) -> Wind3DConfig:
        vg = float(rng.uniform(4.0, surf_hi))
        va = float(rng.uniform(max(vg + 4.0, 16.0), 65.0))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-2.0, 2.0))
        ey = float(rng.uniform(-2.0, 2.0))
        return _make_v22_gram_wind(vg * cos(ag), vg * sin(ag), va * cos(aa), va * sin(aa), ex, ey)

    t_grid_rtls = np.linspace(45.0, 102.0, 30)
    for i in range(30):
        is_sso = i >= 20
        lat = 34.7 if is_sso else 28.5
        az = float(rng.uniform(189.0, 196.0)) if is_sso else float(rng.uniform(42.0, 138.0))
        t_eo = float(t_grid_rtls[i])
        eng_idx = 1 + (i % 6)
        pv2 = replace(base_rtls, launch_azimuth_deg=az, dryden_sigma_m_s=float(rng.uniform(1.2, 2.8)), pad_slope_deg=float(rng.uniform(0.0, 1.8)), pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)), throttle_valve_tau_scale=float(rng.uniform(0.85, 1.35)), engine_out_index=eng_idx, engine_out_time_s=t_eo, engine_out_phase=None)
        cases.append(Scenario3D(name=f"v22aeo-rtls-{i + 1:02d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=_wind(15.4), disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.98, 1.02)), drag_scale=float(rng.uniform(0.92, 1.08))), sensors=_sens(), seed=_safe_v22_int32_seed(5, off, i), physics_v2=pv2, gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "v22-ascent-eo-60", "stratum": "S0-AscentEO-RTLS-SSO" if is_sso else "S0-AscentEO-RTLS-Cape", "ascent_eo_oracle": True, "intended_recovery_mode": "RTLS", "eo_time_s": t_eo, "eo_engine_index": eng_idx, "env_v22": True, "spec_v21": True, "seed_offset": off}))

    t_grid_asds = np.linspace(45.0, 105.0, 30)
    for i in range(30):
        az = float(rng.uniform(42.0, 138.0))
        anc = _asds_anchor_for_az(az)
        t_eo = float(t_grid_asds[i])
        eng_idx = 1 + (i % 6)
        hs = float(rng.uniform(1.0, 2.50))
        tp = float(np.clip(4.9 + 1.9 * hs + rng.normal(0.0, 0.35), 5.5, 10.8))
        w_seed = _safe_v22_int32_seed(5, off, 30 + i)
        pv2 = replace(base_asds, launch_azimuth_deg=az, asds_anchor_xy_m=anc, asds_sea_state=2 if hs < 1.0 else (3 if hs < 1.75 else 4), asds_hs_m=hs, asds_tp_s=tp, asds_gamma=float(rng.uniform(2.5, 4.0)), asds_wave_heading_deg=float(rng.uniform(0.0, 360.0)), asds_barge_heading_deg=float(rng.uniform(0.0, 360.0)), asds_deck_friction_mu=float(rng.uniform(0.25, 0.40)), asds_directional_spread_deg=float(rng.uniform(20.0, 35.0)), asds_dp_drift_amp_m=float(rng.uniform(0.8, 2.5)), asds_dp_drift_period_s=float(rng.uniform(55.0, 80.0)), asds_wave_seed=w_seed, asds_datalink_delay_steps=2 + (i % 3), asds_datalink_dropout_rate=float(rng.uniform(0.01, 0.05)), dryden_sigma_m_s=float(rng.uniform(1.2, 2.8)), throttle_valve_tau_scale=float(rng.uniform(0.85, 1.35)), engine_out_index=eng_idx, engine_out_time_s=t_eo, engine_out_phase=None)
        cases.append(Scenario3D(name=f"v22aeo-asds-{i + 1:02d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=_wind(14.0), disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.98, 1.02)), drag_scale=float(rng.uniform(0.92, 1.08))), sensors=_sens(), seed=w_seed, physics_v2=pv2, gnc_v2=replace(gnc_asds, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "v22-ascent-eo-60", "stratum": "S0-AscentEO-ASDS-Cape", "ascent_eo_oracle": True, "intended_recovery_mode": "ASDS", "eo_time_s": t_eo, "eo_engine_index": eng_idx, "env_v22": True, "spec_v21": True, "seed_offset": off}))
    return cases


def build_v22_ood_blind_360_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.2 360-case Blind OOD suite strictly beyond Env v2.2 bounds (aloft 55..78 m/s, SS5, severe valve)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261216, int(off)]))
    base_rtls = PhysicsV2Config.full_v32()
    base_asds = PhysicsV2Config.dm100r_asds_wet_v60(sea_state=4)
    gnc_rtls = GncV2Config.dm100r_v65()
    gnc_asds = GncV2Config.dm100r_asds_wet_v65()
    cases: list[Scenario3D] = []

    def _sens(sc: float = 1.0) -> SensorConfig3D:
        return SensorConfig3D(position_noise_m=0.5 * sc, velocity_noise_m_s=0.15 * sc, attitude_noise_deg=0.05 * sc, gyro_noise_deg_s=0.04 * sc, accel_noise_m_s2=0.04 * sc, gyro_bias_deg_s=(0.015, -0.015, 0.012), dropout_rate=0.04 * min(sc, 2.0), observation_delay_steps=1, action_delay_steps=0)

    def _wind(surf_lo: float, surf_hi: float, aloft_lo: float, aloft_hi: float, err_lim: float) -> Wind3DConfig:
        vg = float(rng.uniform(surf_lo, surf_hi))
        va = float(rng.uniform(max(vg + 3.0, aloft_lo), aloft_hi))
        ag = float(rng.uniform(0.0, 2.0 * pi))
        aa = float(rng.uniform(0.0, 2.0 * pi))
        ex = float(rng.uniform(-err_lim, err_lim))
        ey = float(rng.uniform(-err_lim, err_lim))
        return _make_v22_gram_wind(vg * cos(ag), vg * sin(ag), va * cos(aa), va * sin(aa), ex, ey)

    idx = 0
    # OOD-1: 80 Extreme Multi-Azimuth RTLS (35..220 deg) + surf up to 17.0 m/s + aloft up to 75 m/s
    az_grid = np.linspace(35.0, 220.0, 80)
    for i, az_val in enumerate(az_grid):
        az = float(az_val)
        lat = 28.5 if az < 150.0 else 34.7
        pv2 = replace(base_rtls, launch_azimuth_deg=az, dryden_sigma_m_s=float(rng.uniform(1.6, 3.2)), pad_slope_deg=float(rng.uniform(0.0, 2.2)), pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)), pogo_freq_hz=float(rng.uniform(15.0, 21.0)), pogo_coupling_gain=float(rng.uniform(0.018, 0.032)), transonic_cp_shift_m=float(rng.uniform(1.05, 1.55)), throttle_valve_tau_scale=float(rng.uniform(0.80, 1.50)))
        cases.append(Scenario3D(name=f"v22ood-s1-az-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=_wind(5.0, 17.0, 25.0, 75.0, 2.8), disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.955, 1.045)), drag_scale=float(rng.uniform(0.85, 1.16))), sensors=_sens(1.2), seed=_safe_v22_int32_seed(6, off, idx), physics_v2=pv2, gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "v22-ood-blind-360", "stratum": "OOD-1-ExtremeAzimuth", "az_deg": az, "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    # OOD-2: 80 Extreme Jet-Stream + Shifted Shear (aloft 55..78 m/s, shear 8..15 m/s)
    shear_alts = (4_500.0, 7_000.0, 14_500.0, 17_000.0)
    for i in range(80):
        is_asds = i >= 40
        s_alt = shear_alts[i % len(shear_alts)]
        s_peak = float(rng.uniform(8.0, 15.0))
        s_az = float(rng.uniform(0.0, 360.0))
        s_thk = float(rng.uniform(1_400.0, 2_200.0))
        s_seed = _safe_v22_int32_seed(6, off, idx)
        if is_asds:
            az = float(rng.uniform(42.0, 138.0))
            anc = _asds_anchor_for_az(az)
            hs = float(rng.uniform(1.6, 2.50))
            tp = float(np.clip(4.9 + 1.9 * hs + rng.normal(0.0, 0.4), 5.8, 10.8))
            pv2 = replace(base_asds, launch_azimuth_deg=az, asds_anchor_xy_m=anc, asds_sea_state=3 if hs < 1.8 else 4, asds_hs_m=hs, asds_tp_s=tp, asds_gamma=float(rng.uniform(2.5, 4.0)), asds_wave_heading_deg=float(rng.uniform(0.0, 360.0)), asds_barge_heading_deg=float(rng.uniform(0.0, 360.0)), asds_dp_drift_amp_m=float(rng.uniform(1.0, 2.6)), asds_wave_seed=s_seed, dryden_sigma_m_s=float(rng.uniform(1.8, 3.2)), throttle_valve_tau_scale=float(rng.uniform(0.85, 1.40)), jet_shear_peak_m_s=s_peak, jet_shear_azimuth_deg=s_az, jet_shear_alt_m=s_alt, jet_shear_thickness_m=s_thk)
            cases.append(Scenario3D(name=f"v22ood-s2-shear-asds-{i - 39:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=_wind(6.0, 15.0, 55.0, 78.0, 3.0), disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.97, 1.03))), sensors=_sens(1.2), seed=s_seed, physics_v2=pv2, gnc_v2=replace(gnc_asds, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "v22-ood-blind-360", "stratum": "OOD-2-ExtremeJetShear-ASDS", "shear_alt_m": s_alt, "env_v22": True, "spec_v21": True, "seed_offset": off}))
        else:
            is_sso = i % 2 == 1
            lat = 34.7 if is_sso else 28.5
            az = float(rng.uniform(189.0, 196.0)) if is_sso else float(rng.uniform(42.0, 138.0))
            pv2 = replace(base_rtls, launch_azimuth_deg=az, dryden_sigma_m_s=float(rng.uniform(1.8, 3.2)), pad_slope_deg=float(rng.uniform(0.0, 2.2)), pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)), throttle_valve_tau_scale=float(rng.uniform(0.85, 1.40)), jet_shear_peak_m_s=s_peak, jet_shear_azimuth_deg=s_az, jet_shear_alt_m=s_alt, jet_shear_thickness_m=s_thk)
            cases.append(Scenario3D(name=f"v22ood-s2-shear-rtls-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=_wind(6.0, 16.0, 55.0, 78.0, 3.0), disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.97, 1.03))), sensors=_sens(1.2), seed=s_seed, physics_v2=pv2, gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "v22-ood-blind-360", "stratum": "OOD-2-ExtremeJetShear-RTLS", "shear_alt_m": s_alt, "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    # OOD-3: 80 Beyond-LCC Surface Wind + Wide Prop/Aero/Turb/Valve Disp
    for i in range(80):
        is_asds = i >= 40
        thr_sc = float(rng.uniform(0.945, 1.055))
        drag_sc = float(rng.uniform(0.80, 1.20))
        mass_sc = float(rng.uniform(1.000, 1.018))
        dry_s = float(rng.uniform(2.2, 3.6))
        cp_sh = float(rng.uniform(1.00, 1.65))
        tv_sc = float(rng.uniform(0.75, 1.60))
        s_seed = _safe_v22_int32_seed(6, off, idx)
        if is_asds:
            az = float(rng.uniform(42.0, 138.0))
            anc = _asds_anchor_for_az(az)
            hs = float(rng.uniform(1.6, 2.50))
            tp = float(np.clip(5.0 + 1.9 * hs + rng.normal(0.0, 0.5), 5.8, 11.0))
            pv2 = replace(base_asds, launch_azimuth_deg=az, asds_anchor_xy_m=anc, asds_sea_state=4, asds_hs_m=hs, asds_tp_s=tp, asds_gamma=float(rng.uniform(2.5, 4.2)), asds_wave_heading_deg=float(rng.uniform(0.0, 360.0)), asds_barge_heading_deg=float(rng.uniform(0.0, 360.0)), asds_dp_drift_amp_m=float(rng.uniform(1.0, 2.7)), asds_wave_seed=s_seed, dryden_sigma_m_s=dry_s, booster_dry_mass_scale=mass_sc, transonic_cp_shift_m=cp_sh, throttle_valve_tau_scale=tv_sc)
            cases.append(Scenario3D(name=f"v22ood-s3-disp-asds-{i - 39:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=_wind(14.2, 15.8, 25.0, 62.0, 2.8), disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc), sensors=_sens(2.0), seed=s_seed, physics_v2=pv2, gnc_v2=replace(gnc_asds, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "v22-ood-blind-360", "stratum": "OOD-3-BeyondWindDisp-ASDS", "env_v22": True, "spec_v21": True, "seed_offset": off}))
        else:
            is_sso = i % 3 == 0
            lat = 34.7 if is_sso else 28.5
            az = float(rng.uniform(189.0, 196.0)) if is_sso else float(rng.uniform(42.0, 138.0))
            pv2 = replace(base_rtls, launch_azimuth_deg=az, dryden_sigma_m_s=dry_s, booster_dry_mass_scale=mass_sc, transonic_cp_shift_m=cp_sh, throttle_valve_tau_scale=tv_sc, pad_slope_deg=float(rng.uniform(0.5, 2.2)), pad_slope_azimuth_deg=float(rng.uniform(0.0, 360.0)))
            cases.append(Scenario3D(name=f"v22ood-s3-disp-rtls-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=_wind(15.5, 17.5, 25.0, 62.0, 2.8), disturbances=Disturbances3D(thrust_scale=thr_sc, drag_scale=drag_sc), sensors=_sens(2.0), seed=s_seed, physics_v2=pv2, gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "v22-ood-blind-360", "stratum": "OOD-3-BeyondWindDisp-RTLS", "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    # OOD-4: 40 Rough Sea State 5 (Hs 2.55..3.15 m) + 40 OOD Compound Faults (20 RTLS + 20 ASDS)
    for i in range(80):
        s_seed = _safe_v22_int32_seed(6, off, idx)
        if i < 40:
            az = float(rng.uniform(42.0, 138.0))
            anc = _asds_anchor_for_az(az)
            hs = float(rng.uniform(2.55, 3.15))
            tp = float(np.clip(5.4 + 1.95 * hs + rng.normal(0.0, 0.5), 6.2, 12.2))
            pv2 = replace(base_asds, launch_azimuth_deg=az, asds_anchor_xy_m=anc, asds_sea_state=5, asds_hs_m=hs, asds_tp_s=tp, asds_gamma=float(rng.uniform(3.5, 4.8)), asds_wave_heading_deg=float(rng.uniform(0.0, 360.0)), asds_barge_heading_deg=float(rng.uniform(0.0, 360.0)), asds_deck_friction_mu=float(rng.uniform(0.24, 0.36)), asds_directional_spread_deg=float(rng.uniform(22.0, 38.0)), asds_dp_drift_amp_m=float(rng.uniform(1.2, 2.8)), asds_wave_seed=s_seed, dryden_sigma_m_s=float(rng.uniform(1.8, 3.2)), throttle_valve_tau_scale=float(rng.uniform(0.85, 1.35)))
            cases.append(Scenario3D(name=f"v22ood-s4-sea5-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=_wind(6.0, 14.5, 22.0, 58.0, 2.5), disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.97, 1.03))), sensors=_sens(1.4), seed=s_seed, physics_v2=pv2, gnc_v2=replace(gnc_asds, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "v22-ood-blind-360", "stratum": "OOD-4-RoughSea5", "hs_m": hs, "env_v22": True, "spec_v21": True, "seed_offset": off}))
        else:
            j = i - 40
            is_asds = (j % 2 == 1)
            if is_asds:
                az = float(rng.uniform(42.0, 138.0))
                anc = _asds_anchor_for_az(az)
                hs = float(rng.uniform(1.9, 2.65))
                tp = float(np.clip(5.0 + 1.9 * hs + rng.normal(0.0, 0.4), 6.0, 11.2))
                kw_a: dict[str, Any] = {"launch_azimuth_deg": az, "asds_anchor_xy_m": anc, "asds_sea_state": 4 if hs <= 2.5 else 5, "asds_hs_m": hs, "asds_tp_s": tp, "asds_gamma": float(rng.uniform(2.8, 4.2)), "asds_wave_heading_deg": float(rng.uniform(0.0, 360.0)), "asds_barge_heading_deg": float(rng.uniform(0.0, 360.0)), "asds_dp_drift_amp_m": float(rng.uniform(1.0, 2.6)), "asds_wave_seed": s_seed, "dryden_sigma_m_s": float(rng.uniform(1.8, 3.2)), "gps_blackout_duration_s": float(rng.uniform(18.0, 30.0)), "throttle_valve_tau_scale": float(rng.uniform(0.90, 1.35))}
                if (j // 2) % 2 == 0:
                    kw_a.update(fin_jam_index=j % 4, fin_jam_phase="aero_glide", fin_jam_phase_elapsed_s=float(rng.uniform(4.0, 16.0)), fin_jam_angle_deg=(1.0 if j % 4 < 2 else -1.0) * float(rng.uniform(6.5, 8.5)))
                else:
                    kw_a.update(engine_out_index=1, engine_out_phase="entry_burn", engine_out_phase_elapsed_s=float(rng.uniform(2.0, 4.5)))
                cases.append(Scenario3D(name=f"v22ood-s4-flt-asds-{j + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=_wind(6.0, 14.5, 22.0, 58.0, 2.5), disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.96, 1.04)), drag_scale=float(rng.uniform(0.88, 1.12))), sensors=_sens(1.5), seed=s_seed, physics_v2=replace(base_asds, **kw_a), gnc_v2=replace(gnc_asds, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "v22-ood-blind-360", "stratum": "OOD-4-FaultDisp-ASDS", "env_v22": True, "spec_v21": True, "seed_offset": off}))
            else:
                is_sso = (j // 2) % 3 == 0
                lat = 34.7 if is_sso else 28.5
                az = float(rng.uniform(189.0, 196.0)) if is_sso else float(rng.uniform(42.0, 138.0))
                kw_r: dict[str, Any] = {"launch_azimuth_deg": az, "dryden_sigma_m_s": float(rng.uniform(1.8, 3.2)), "pad_slope_deg": float(rng.uniform(0.5, 2.2)), "pad_slope_azimuth_deg": float(rng.uniform(0.0, 360.0)), "gps_blackout_duration_s": float(rng.uniform(18.0, 30.0)), "throttle_valve_tau_scale": float(rng.uniform(0.90, 1.35))}
                if (j // 2) % 2 == 0:
                    kw_r.update(fin_jam_index=j % 4, fin_jam_phase="landing_burn", fin_jam_phase_elapsed_s=float(rng.uniform(0.5, 1.6)), fin_jam_angle_deg=(1.0 if j % 4 < 2 else -1.0) * float(rng.uniform(6.5, 8.5)))
                else:
                    kw_r.update(engine_out_index=1, engine_out_phase="boostback", engine_out_phase_elapsed_s=float(rng.uniform(2.5, 6.0)))
                cases.append(Scenario3D(name=f"v22ood-s4-flt-rtls-{j + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=_wind(6.0, 16.0, 22.0, 58.0, 2.5), disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.96, 1.04)), drag_scale=float(rng.uniform(0.88, 1.12))), sensors=_sens(1.5), seed=s_seed, physics_v2=replace(base_rtls, **kw_r), gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "v22-ood-blind-360", "stratum": "OOD-4-FaultDisp-RTLS", "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1

    # OOD-5: 40 Compound Severe Throttle-Valve Faults (20 RTLS + 20 ASDS: 4.5..6.0x lag or stuck + high wind/sea)
    for i in range(40):
        s_seed = _safe_v22_int32_seed(6, off, idx)
        is_asds = (i % 2 == 1)
        if is_asds:
            az = float(rng.uniform(42.0, 138.0))
            anc = _asds_anchor_for_az(az)
            hs = float(rng.uniform(2.0, 2.70))
            tp = float(np.clip(5.0 + 1.9 * hs + rng.normal(0.0, 0.4), 6.0, 11.4))
            kw_tva: dict[str, Any] = {"launch_azimuth_deg": az, "asds_anchor_xy_m": anc, "asds_sea_state": 4 if hs <= 2.5 else 5, "asds_hs_m": hs, "asds_tp_s": tp, "asds_gamma": float(rng.uniform(2.8, 4.2)), "asds_wave_heading_deg": float(rng.uniform(0.0, 360.0)), "asds_barge_heading_deg": float(rng.uniform(0.0, 360.0)), "asds_dp_drift_amp_m": float(rng.uniform(1.0, 2.6)), "asds_wave_seed": s_seed, "dryden_sigma_m_s": float(rng.uniform(1.8, 3.2))}
            if (i // 2) % 2 == 0:
                kw_tva.update(throttle_valve_fault_phase="landing_burn", throttle_valve_fault_phase_elapsed_s=float(rng.uniform(0.2, 1.5)), throttle_valve_fault_tau_scale=float(rng.uniform(4.5, 6.0)))
            else:
                kw_tva.update(throttle_stuck_index=1 if ((i // 4) % 2 == 0) else 4, throttle_stuck_phase="landing_burn", throttle_stuck_phase_elapsed_s=float(rng.uniform(0.25, 1.0)))
            cases.append(Scenario3D(name=f"v22ood-s5-tv-asds-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=28.5, coriolis_enabled=True), wind=_wind(8.0, 15.0, 24.0, 64.0, 2.5), disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.96, 1.04)), drag_scale=float(rng.uniform(0.88, 1.12))), sensors=_sens(1.4), seed=s_seed, physics_v2=replace(base_asds, **kw_tva), gnc_v2=replace(gnc_asds, launch_azimuth_deg=az, asds_anchor_xy_m=anc), expected_mission_mode="ASDS", suite_metadata={"suite": "v22-ood-blind-360", "stratum": "OOD-5-CompoundThrottleValve-ASDS", "env_v22": True, "spec_v21": True, "seed_offset": off}))
        else:
            is_sso = (i // 2) % 3 == 0
            lat = 34.7 if is_sso else 28.5
            az = float(rng.uniform(189.0, 196.0)) if is_sso else float(rng.uniform(42.0, 138.0))
            kw_tvr: dict[str, Any] = {"launch_azimuth_deg": az, "dryden_sigma_m_s": float(rng.uniform(1.8, 3.2)), "pad_slope_deg": float(rng.uniform(0.5, 2.2)), "pad_slope_azimuth_deg": float(rng.uniform(0.0, 360.0))}
            if (i // 2) % 2 == 0:
                kw_tvr.update(throttle_valve_fault_phase="landing_burn", throttle_valve_fault_phase_elapsed_s=float(rng.uniform(0.2, 1.5)), throttle_valve_fault_tau_scale=float(rng.uniform(4.5, 6.0)))
            else:
                kw_tvr.update(throttle_stuck_index=1 if ((i // 4) % 2 == 0) else 4, throttle_stuck_phase="landing_burn", throttle_stuck_phase_elapsed_s=float(rng.uniform(0.25, 1.0)))
            cases.append(Scenario3D(name=f"v22ood-s5-tv-rtls-{i + 1:03d}", atmosphere=Atmosphere3DSettings(latitude_deg=lat, coriolis_enabled=True), wind=_wind(8.0, 16.5, 24.0, 64.0, 2.5), disturbances=Disturbances3D(thrust_scale=float(rng.uniform(0.96, 1.04)), drag_scale=float(rng.uniform(0.88, 1.12))), sensors=_sens(1.4), seed=s_seed, physics_v2=replace(base_rtls, **kw_tvr), gnc_v2=replace(gnc_rtls, launch_azimuth_deg=az), expected_mission_mode="RTLS", suite_metadata={"suite": "v22-ood-blind-360", "stratum": "OOD-5-CompoundThrottleValve-RTLS", "env_v22": True, "spec_v21": True, "seed_offset": off}))
        idx += 1
    return cases


def build_go_cert_v22_vsfb_asds_1000_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.2 additive 1,000-case Vandenberg Pacific ASDS suite (az 133..160 deg, OCISLY)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261217, int(off)]))
    base_cases = build_mc_v65_asds_wet_suite(
        n_replicates=10,
        per_replicate=100,
        root_seed=20261217 + off,
        name_prefix="gocertv22-vsfb-asds",
        suite_name="go-cert-v22-vsfb-asds-1000",
        wave_seed_base=_safe_v22_int32_seed(7, off, 0),
    )
    out: list[Scenario3D] = []
    for idx, sc in enumerate(base_cases):
        launch_az = float(rng.uniform(133.0, 160.0))
        anchor_xy = _asds_anchor_for_az(launch_az)
        is_hw = (idx % 7 == 0)
        is_wjet = (idx % 11 == 0)

        wx0, wy0 = sc.wind.wind_x_profile, sc.wind.wind_y_profile
        fwx0, fwy0 = sc.wind.forecast_wind_x_profile, sc.wind.forecast_wind_y_profile
        sx0, sy0 = float(wx0[0][1]), float(wy0[0][1])
        sw0 = float(np.hypot(sx0, sy0))
        az_g = float(np.arctan2(sy0, sx0)) if sw0 > 1e-6 else float(rng.uniform(0.0, 2.0 * pi))
        sw = float(np.clip(float(rng.uniform(10.0, 14.0)) if is_hw else sw0, 0.5, 14.0))
        jx0, jy0 = float(wx0[-1][1]), float(wy0[-1][1])
        aw0 = float(np.hypot(jx0, jy0))
        az_j = float(np.arctan2(jy0, jx0)) if aw0 > 1e-6 else float(rng.uniform(0.0, 2.0 * pi))
        aw = (
            float(rng.uniform(45.0, 70.0))
            if is_wjet
            else float(rng.uniform(max(sw + 4.0, 14.0), 48.0))
        )
        ex0 = float(wx0[0][1] - fwx0[0][1]) if fwx0 else float(rng.normal(0.0, 1.0))
        ey0 = float(wy0[0][1] - fwy0[0][1]) if fwy0 else float(rng.normal(0.0, 1.0))
        wind_use = _make_v22_gram_wind(
            sw * cos(az_g), sw * sin(az_g), aw * cos(az_j), aw * sin(az_j), ex0, ey0
        )

        pv2 = sc.physics_v2
        if pv2 is not None:
            dp_raw = float(pv2.asds_dp_drift_amp_m)
            dp_scaled = float(np.clip(0.8 + (dp_raw - 0.8) * (1.7 / 1.4), 0.8, 2.5))
            w_seed = _safe_v22_int32_seed(7, off, idx)
            tv_sc = float(rng.uniform(0.85, 1.35))
            hs_new = min(float(pv2.asds_hs_m or 0.0), 2.50)
            tp_pacific = float(rng.uniform(8.5, 13.5))
            dry_new = min(float(pv2.dryden_sigma_m_s or 0.0), 3.0)
            sh_cl = float(np.clip(float(pv2.jet_shear_peak_m_s or 0.0), -8.0, 8.0))
            p_upd: dict[str, Any] = {
                "launch_azimuth_deg": launch_az,
                "asds_anchor_xy_m": anchor_xy,
                "asds_hs_m": hs_new,
                "asds_tp_s": tp_pacific,
                "asds_sea_state": min(int(pv2.asds_sea_state or 3), 4),
                "asds_dp_drift_amp_m": dp_scaled,
                "asds_wave_seed": w_seed,
                "dryden_sigma_m_s": dry_new,
                "jet_shear_peak_m_s": float(rng.uniform(4.0, 8.0)) if is_wjet else sh_cl,
                "throttle_valve_tau_scale": tv_sc,
            }
            if is_wjet:
                p_upd.update(
                    jet_shear_azimuth_deg=float((np.degrees(az_j) + 45.0) % 360.0),
                    jet_shear_alt_m=10_500.0,
                    jet_shear_thickness_m=1_800.0,
                )
            pv2 = replace(pv2, **p_upd)
        gv2 = (
            replace(sc.gnc_v2, launch_azimuth_deg=launch_az, asds_anchor_xy_m=anchor_xy)
            if sc.gnc_v2 is not None
            else None
        )
        meta = dict(sc.suite_metadata or {})
        meta.update(
            {
                "suite": "go-cert-v22-vsfb-asds-1000",
                "env_v22": True,
                "spec_v21": True,
                "launch_site": "Vandenberg",
                "corridor": "VSFB-Starlink-Pacific-ASDS",
                "launch_azimuth_deg": launch_az,
                "high_wind_stress_band": bool(is_hw),
                "winter_jet_aloft_band": bool(is_wjet),
                "seed_offset": off,
            }
        )
        out.append(
            replace(
                sc,
                atmosphere=replace(sc.atmosphere, latitude_deg=34.7),
                wind=wind_use,
                seed=_safe_v22_int32_seed(7, off, idx),
                physics_v2=pv2,
                gnc_v2=gv2,
                suite_metadata=meta,
            )
        )
    return out


def build_go_cert_v22_corridor_ext_400_suite(seed_offset: int | None = None) -> list[Scenario3D]:
    """Env v2.2 additive 400-case extended corridor RTLS (200 VSFB 133..160 + 200 Cape 170..185)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261218, int(off)]))
    base_cases = build_mc_v65_rtls_suite(
        n_replicates=4,
        per_replicate=100,
        root_seed=20261218 + off,
        name_prefix="gocertv22-corrext",
        suite_name="go-cert-v22-corridor-ext-400",
    )
    out: list[Scenario3D] = []
    for idx, sc in enumerate(base_cases):
        is_vsfb_ext = idx < 200
        site_lat = 34.7 if is_vsfb_ext else 28.5
        launch_az = (
            float(rng.uniform(133.0, 160.0))
            if is_vsfb_ext
            else float(rng.uniform(170.0, 185.0))
        )
        is_hw = (idx % 7 == 0)
        is_wjet = (idx % 11 == 0)

        wx0, wy0 = sc.wind.wind_x_profile, sc.wind.wind_y_profile
        fwx0, fwy0 = sc.wind.forecast_wind_x_profile, sc.wind.forecast_wind_y_profile
        sx0, sy0 = float(wx0[0][1]), float(wy0[0][1])
        sw0 = float(np.hypot(sx0, sy0))
        az_g = float(np.arctan2(sy0, sx0)) if sw0 > 1e-6 else float(rng.uniform(0.0, 2.0 * pi))
        sw = float(np.clip(float(rng.uniform(10.0, 15.4)) if is_hw else sw0, 0.2, 15.4))
        jx0, jy0 = float(wx0[-1][1]), float(wy0[-1][1])
        aw0 = float(np.hypot(jx0, jy0))
        az_j = float(np.arctan2(jy0, jx0)) if aw0 > 1e-6 else float(rng.uniform(0.0, 2.0 * pi))
        aw = (
            float(rng.uniform(45.0, 70.0))
            if is_wjet
            else float(
                np.clip(max(aw0, float(rng.uniform(max(sw + 3.0, 12.0), 46.0))), sw, 72.0)
            )
        )
        ex0 = float(wx0[0][1] - fwx0[0][1]) if fwx0 else float(rng.normal(0.0, 1.0))
        ey0 = float(wy0[0][1] - fwy0[0][1]) if fwy0 else float(rng.normal(0.0, 1.0))
        wz0 = float(sc.wind.wind_z_profile[0][1]) if sc.wind.wind_z_profile else 0.0
        wind_use = _make_v22_gram_wind(
            sw * cos(az_g),
            sw * sin(az_g),
            aw * cos(az_j),
            aw * sin(az_j),
            ex0,
            ey0,
            wz=wz0,
            gust_amp=float(sc.wind.gust_amplitude_m_s),
            gust_az=float(sc.wind.gust_azimuth_rad),
            gust_start=float(sc.wind.gust_start_s),
            gust_dur=float(sc.wind.gust_duration_s),
            gust_alt=float(sc.wind.gust_altitude_center_m),
        )
        pv2 = sc.physics_v2
        if pv2 is not None:
            dry_raw = float(pv2.dryden_sigma_m_s or 1.0)
            dry_full = float(np.clip(1.0 + (dry_raw - 1.0) * (2.0 / 1.5), 1.0, 3.0))
            sh_cl = float(np.clip(float(pv2.jet_shear_peak_m_s or 0.0), -8.0, 8.0))
            tv_sc = float(rng.uniform(0.85, 1.35))
            p_upd: dict[str, Any] = {
                "launch_azimuth_deg": launch_az,
                "dryden_sigma_m_s": dry_full,
                "jet_shear_peak_m_s": float(rng.uniform(4.0, 8.0)) if is_wjet else sh_cl,
                "throttle_valve_tau_scale": tv_sc,
            }
            if is_wjet:
                p_upd.update(
                    jet_shear_azimuth_deg=float((np.degrees(az_j) + 45.0) % 360.0),
                    jet_shear_alt_m=10_500.0,
                    jet_shear_thickness_m=1_800.0,
                )
            pv2 = replace(pv2, **p_upd)
        gv2 = replace(sc.gnc_v2, launch_azimuth_deg=launch_az) if sc.gnc_v2 is not None else None
        meta = dict(sc.suite_metadata or {})
        meta.update(
            {
                "suite": "go-cert-v22-corridor-ext-400",
                "env_v22": True,
                "spec_v21": True,
                "launch_site": "Vandenberg" if is_vsfb_ext else "Cape",
                "corridor": "VSFB-Starlink-RTLS" if is_vsfb_ext else "Cape-SouthPolar-RTLS",
                "launch_azimuth_deg": launch_az,
                "high_wind_stress_band": bool(is_hw),
                "winter_jet_aloft_band": bool(is_wjet),
                "seed_offset": off,
            }
        )
        out.append(
            replace(
                sc,
                atmosphere=replace(sc.atmosphere, latitude_deg=site_lat),
                wind=wind_use,
                seed=_safe_v22_int32_seed(8, off, idx),
                physics_v2=pv2,
                gnc_v2=gv2,
                suite_metadata=meta,
            )
        )
    return out


def build_go_cert_v22_cape_polar_asds_200_suite(
    seed_offset: int | None = None,
) -> list[Scenario3D]:
    """Env v2.2 additive 200-case Cape South Polar corridor ASDS suite (az 170..185 deg)."""
    off = _resolve_cert_seed_offset(seed_offset)
    rng = np.random.default_rng(np.random.SeedSequence([20261219, int(off)]))
    base_cases = build_mc_v65_asds_wet_suite(
        n_replicates=2,
        per_replicate=100,
        root_seed=20261219 + off,
        name_prefix="gocertv22-capepolar-asds",
        suite_name="go-cert-v22-cape-polar-asds-200",
        wave_seed_base=_safe_v22_int32_seed(9, off, 0),
    )
    out: list[Scenario3D] = []
    for idx, sc in enumerate(base_cases):
        launch_az = float(rng.uniform(170.0, 185.0))
        anchor_xy = _asds_anchor_for_az(launch_az)
        is_hw = (idx % 7 == 0)
        is_wjet = (idx % 11 == 0)

        wx0, wy0 = sc.wind.wind_x_profile, sc.wind.wind_y_profile
        fwx0, fwy0 = sc.wind.forecast_wind_x_profile, sc.wind.forecast_wind_y_profile
        sx0, sy0 = float(wx0[0][1]), float(wy0[0][1])
        sw0 = float(np.hypot(sx0, sy0))
        az_g = float(np.arctan2(sy0, sx0)) if sw0 > 1e-6 else float(rng.uniform(0.0, 2.0 * pi))
        sw = float(np.clip(float(rng.uniform(10.0, 14.0)) if is_hw else sw0, 0.5, 14.0))
        jx0, jy0 = float(wx0[-1][1]), float(wy0[-1][1])
        aw0 = float(np.hypot(jx0, jy0))
        az_j = float(np.arctan2(jy0, jx0)) if aw0 > 1e-6 else float(rng.uniform(0.0, 2.0 * pi))
        aw = (
            float(rng.uniform(45.0, 70.0))
            if is_wjet
            else float(rng.uniform(max(sw + 4.0, 14.0), 48.0))
        )
        ex0 = float(wx0[0][1] - fwx0[0][1]) if fwx0 else float(rng.normal(0.0, 1.0))
        ey0 = float(wy0[0][1] - fwy0[0][1]) if fwy0 else float(rng.normal(0.0, 1.0))
        wind_use = _make_v22_gram_wind(
            sw * cos(az_g), sw * sin(az_g), aw * cos(az_j), aw * sin(az_j), ex0, ey0
        )

        pv2 = sc.physics_v2
        if pv2 is not None:
            dp_raw = float(pv2.asds_dp_drift_amp_m)
            dp_scaled = float(np.clip(0.8 + (dp_raw - 0.8) * (1.7 / 1.4), 0.8, 2.5))
            w_seed = _safe_v22_int32_seed(9, off, idx)
            tv_sc = float(rng.uniform(0.85, 1.35))
            hs_new = min(float(pv2.asds_hs_m or 0.0), 2.50)
            dry_new = min(float(pv2.dryden_sigma_m_s or 0.0), 3.0)
            sh_cl = float(np.clip(float(pv2.jet_shear_peak_m_s or 0.0), -8.0, 8.0))
            p_upd: dict[str, Any] = {
                "launch_azimuth_deg": launch_az,
                "asds_anchor_xy_m": anchor_xy,
                "asds_hs_m": hs_new,
                "asds_sea_state": min(int(pv2.asds_sea_state or 3), 4),
                "asds_dp_drift_amp_m": dp_scaled,
                "asds_wave_seed": w_seed,
                "dryden_sigma_m_s": dry_new,
                "jet_shear_peak_m_s": float(rng.uniform(4.0, 8.0)) if is_wjet else sh_cl,
                "throttle_valve_tau_scale": tv_sc,
            }
            if is_wjet:
                p_upd.update(
                    jet_shear_azimuth_deg=float((np.degrees(az_j) + 45.0) % 360.0),
                    jet_shear_alt_m=10_500.0,
                    jet_shear_thickness_m=1_800.0,
                )
            pv2 = replace(pv2, **p_upd)
        gv2 = (
            replace(sc.gnc_v2, launch_azimuth_deg=launch_az, asds_anchor_xy_m=anchor_xy)
            if sc.gnc_v2 is not None
            else None
        )
        meta = dict(sc.suite_metadata or {})
        meta.update(
            {
                "suite": "go-cert-v22-cape-polar-asds-200",
                "env_v22": True,
                "spec_v21": True,
                "launch_site": "Cape",
                "corridor": "Cape-SouthPolar-ASDS",
                "launch_azimuth_deg": launch_az,
                "high_wind_stress_band": bool(is_hw),
                "winter_jet_aloft_band": bool(is_wjet),
                "seed_offset": off,
            }
        )
        out.append(
            replace(
                sc,
                atmosphere=replace(sc.atmosphere, latitude_deg=28.5),
                wind=wind_use,
                seed=_safe_v22_int32_seed(9, off, idx),
                physics_v2=pv2,
                gnc_v2=gv2,
                suite_metadata=meta,
            )
        )
    return out


SUPPORTED_SUITES: tuple[str, ...] = (
    "edge-3d",
    "holdout-3d",
    "full-3d",
    "edge-v2",
    "mc-1000",
    "mc-10000",
    "fault-mc-160",
    "fault-sensor-120",
    "fault-compound-80",
    "envelope-boundary",
    "edge-asds",
    "mc-asds",
    "mc-asds-2000",
    "mc-asds-wet",
    "mc-asds-wet-2000",
    "mc-v65-rtls",
    "mc-v65-asds-wet",
    "asds-envelope",
    "gnc-bench-indist",
    "gnc-bench-ood",
    "catch-mc-100",
    "catch-fault-40",
    "mars-srp-100",
    "go-rtls-nom",
    "go-asds-nom",
    "go-asds-edge",
    "go-asds-wet-2000",
    "go-fault-compound-80",
    "go-rtls-highwind",
    "go-asds-wet-fault",
    "go-cert-rtls-4000",
    "go-cert-asds-wet-4000",
    "go-cert-fault-rtls-750",
    "go-cert-fault-asds-750",
    "go-cert-catch-500",
    "go-fault-hw-probe-rtls",
    "go-fault-hw-probe-asds",
    "v110-ood-320",
    "go-cert-v21-rtls-4000",
    "go-cert-v21-asds-wet-4000",
    "go-cert-v21-fault-rtls-750",
    "go-cert-v21-fault-asds-750",
    "v120-ascent-eo-60",
    "v120-ood-blind-320",
    "go-cert-v22-rtls-4000",
    "go-cert-v22-asds-wet-4000",
    "go-cert-v22-fault-rtls-900",
    "go-cert-v22-fault-asds-900",
    "v22-ascent-eo-60",
    "v22-ood-blind-360",
    "go-cert-v22-vsfb-asds-1000",
    "go-cert-v22-corridor-ext-400",
    "go-cert-v22-cape-polar-asds-200",
)


def get_validation_suite(name: str) -> list[Scenario3D]:
    """Return scenarios for all v1, v2, ASDS, v3.0 10k MC, v3.2 FDIR, v4.x, v6.5 & SpaceX-GO suites."""
    if name == "edge-3d":
        return build_edge_3d_suite()
    if name == "holdout-3d":
        return build_holdout_3d_suite(64)
    if name == "full-3d":
        return build_edge_3d_suite() + build_holdout_3d_suite(64)
    if name == "edge-v2":
        return build_edge_v2_suite()
    if name == "mc-1000":
        return build_mc_1000_suite()
    if name == "mc-10000":
        return build_mc_10000_suite()
    if name == "fault-mc-160":
        return build_fault_mc_160_suite()
    if name == "fault-sensor-120":
        return build_fault_sensor_120_suite()
    if name == "fault-compound-80":
        return build_fault_compound_80_suite()
    if name == "envelope-boundary":
        return build_envelope_boundary_suite()
    if name == "edge-asds":
        return build_edge_asds_suite()
    if name == "mc-asds":
        return build_mc_asds_suite()
    if name == "mc-asds-2000":
        return build_mc_asds_2000_suite()
    if name == "mc-asds-wet":
        return build_mc_asds_wet_suite()
    if name == "mc-asds-wet-2000":
        return build_mc_asds_wet_2000_suite()
    if name == "mc-v65-rtls":
        return build_mc_v65_rtls_suite()
    if name == "mc-v65-asds-wet":
        return build_mc_v65_asds_wet_suite()
    if name == "asds-envelope":
        return build_asds_envelope_suite()
    if name == "gnc-bench-indist":
        return build_gnc_bench_indist_suite()
    if name == "gnc-bench-ood":
        return build_gnc_bench_ood_suite()
    if name == "catch-mc-100":
        return build_catch_mc_100_suite()
    if name == "catch-fault-40":
        return build_catch_fault_40_suite()
    if name == "mars-srp-100":
        return build_mars_srp_100_suite()
    if name == "go-rtls-nom":
        return build_go_rtls_nom_suite()
    if name == "go-asds-nom":
        return build_go_asds_nom_suite()
    if name == "go-asds-edge":
        return build_go_asds_edge_suite()
    if name == "go-asds-wet-2000":
        return build_go_asds_wet_2000_suite()
    if name == "go-fault-compound-80":
        return build_go_fault_compound_80_suite()
    if name == "go-rtls-highwind":
        return build_go_rtls_highwind_suite()
    if name == "go-asds-wet-fault":
        return build_go_asds_wet_fault_suite()
    if name == "go-cert-rtls-4000":
        return build_go_cert_rtls_4000_suite()
    if name == "go-cert-asds-wet-4000":
        return build_go_cert_asds_wet_4000_suite()
    if name == "go-cert-fault-rtls-750":
        return build_go_cert_fault_rtls_750_suite()
    if name == "go-cert-fault-asds-750":
        return build_go_cert_fault_asds_750_suite()
    if name == "go-cert-catch-500":
        return build_go_cert_catch_500_suite()
    if name == "go-fault-hw-probe-rtls":
        return build_go_fault_hw_probe_rtls_suite()
    if name == "go-fault-hw-probe-asds":
        return build_go_fault_hw_probe_asds_suite()
    if name == "v110-ood-320":
        return build_v110_ood_320_suite()
    if name == "go-cert-v21-rtls-4000":
        return build_go_cert_v21_rtls_4000_suite()
    if name == "go-cert-v21-asds-wet-4000":
        return build_go_cert_v21_asds_wet_4000_suite()
    if name == "go-cert-v21-fault-rtls-750":
        return build_go_cert_v21_fault_rtls_750_suite()
    if name == "go-cert-v21-fault-asds-750":
        return build_go_cert_v21_fault_asds_750_suite()
    if name == "v120-ascent-eo-60":
        return build_v120_ascent_eo_60_suite()
    if name == "v120-ood-blind-320":
        return build_v120_ood_blind_320_suite()
    if name == "go-cert-v22-rtls-4000":
        return build_go_cert_v22_rtls_4000_suite()
    if name == "go-cert-v22-asds-wet-4000":
        return build_go_cert_v22_asds_wet_4000_suite()
    if name == "go-cert-v22-fault-rtls-900":
        return build_go_cert_v22_fault_rtls_900_suite()
    if name == "go-cert-v22-fault-asds-900":
        return build_go_cert_v22_fault_asds_900_suite()
    if name == "v22-ascent-eo-60":
        return build_v22_ascent_eo_60_suite()
    if name == "v22-ood-blind-360":
        return build_v22_ood_blind_360_suite()
    if name == "go-cert-v22-vsfb-asds-1000":
        return build_go_cert_v22_vsfb_asds_1000_suite()
    if name == "go-cert-v22-corridor-ext-400":
        return build_go_cert_v22_corridor_ext_400_suite()
    if name == "go-cert-v22-cape-polar-asds-200":
        return build_go_cert_v22_cape_polar_asds_200_suite()
    raise ValueError(
        f"Unknown suite {name!r}; expected one of {', '.join(repr(s) for s in SUPPORTED_SUITES)}"
    )


def select_shard_indexed(cases: list[Scenario3D], shard_spec: str) -> list[tuple[int, Scenario3D]]:
    """Select deterministic round-robin shard `index/total` preserving global case indices."""
    parts = shard_spec.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid shard spec {shard_spec!r}; expected '<index>/<total>'")
    idx, total = int(parts[0]), int(parts[1])
    if total <= 0 or not (0 <= idx < total):
        raise ValueError(f"Invalid shard range {idx}/{total}")
    return [(pos, case) for pos, case in enumerate(cases) if pos % total == idx]


def select_shard(cases: list[Scenario3D], shard_spec: str) -> list[Scenario3D]:
    """Select deterministic round-robin shard `index/total` (0 <= index < total)."""
    return [case for _, case in select_shard_indexed(cases, shard_spec)]
