"""Closed-loop 6DOF MuJoCo Plant (`MuJoCoPlant3D`) and RTLS Flight runner (`RtlsFlight3D`).

Couples:
  - MuJoCoRocketBody (float64 RK4, 50 Hz mj_setConst dynamic 3-axis inertia, 4-leg contact)
  - Pure 3D external forces (`forces_3d.py`) + 3D Coriolis + 2-DOF spherical slosh (`slosh_3d.py`)
  - Closed helium feed & restart readiness (`feed_3d.py`)
  - Momentum-conserving 3D cold separation + 700 km Stage 2 orbit & 25 s departure (`orbit_3d.py`)
  - Causal sensor noise, bias, delay queues, and deterministic packet dropouts
  - 50 Hz `dm100_replay_3d_v1` recording (with `base_pos_enu_m`, `cg_station_m`, and Stage 2)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from math import acos, cos, degrees, exp, floor, hypot, isfinite, log, pi, radians, sin, sqrt
from typing import Any

import numpy as np

from dm100_3d._backend import get_cpp_backend, use_cpp_full_engine
from dm100_3d.config import (
    G0,
    R_AIR,
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
    mass_properties_3d,
)
from dm100_3d.coords import (
    axis_angle_to_quat_wxyz,
    base_to_com_pos_enu,
    normalize_quat_wxyz,
    quat_multiply_wxyz,
    quat_to_rotmat,
    roll_angle_az_rad,
    roll_angle_rad,
    tilt_angle_rad,
)
from dm100_3d.gnc.guidance_3d import Guidance3DSettings, RtlsController3D
from dm100_3d.gnc.mekf import SensorConfig3D
from dm100_3d.interfaces import (
    ActuatorCommand3D,
    ContactSample3D,
    ControllerProtocol3D,
    ReplayFrame3D,
    TelemetryPacket3D,
)
from dm100_3d.mjcf.builder import LEG_UNIT_DIRS
from dm100_3d.physics import (
    GPS_L1_FREQ_HZ,
    AsdsDatalink3D,
    AsdsWaveConfig3D,
    AsdsWaveModel3D,
    Atmosphere3DSettings,
    AtmosphereLUT,
    AutogenousPressSystem3D,
    ChopstickCatchArms3D,
    ChopstickCatchConfig3D,
    CryoTankThermo3D,
    DeckState3D,
    DrydenTurbulence3D,
    DrydenTurbulenceSettings,
    DualTankSloshSettings,
    DualTankSloshState,
    EngineClusterFaultModel3D,
    FaultSettings3D,
    FeedSettings,
    FeedState,
    FlexBodySettings,
    FlexBodyState,
    GroundEffect3DSettings,
    IgnitionSettings,
    MultiZoneTpsModel3D,
    PogoOscillator3D,
    RcsPwmActuator3D,
    SensorSuiteV2,
    SensorV2Settings,
    Separation3DSettings,
    Slosh3DSettings,
    Slosh3DState,
    Srp3DSettings,
    SrpBuffetFilter,
    Stage2PlumeState3D,
    TpsThermalModel1D,
    UllageSettlingState3D,
    UpperStageOrbitResult,
    Wind3DConfig,
    Wind3DLUT,
    compute_ascent_iip_cross_track_m,
    compute_coriolis_and_centrifugal_3d,
    compute_engine_thrust_3d,
    compute_flex_modal_properties,
    compute_forces_and_torques_3d,
    compute_ground_effect_3d,
    compute_ground_effect_asds_3d,
    compute_ground_hotgas_density_ratio,
    compute_leg_deploy_aero_3d,
    compute_liftoff_iop_3d,
    compute_npsha_3d,
    compute_saha_plasma_freq_hz,
    compute_sp8007_buckling_envelope,
    compute_srp_effects,
    compute_summerfield_sideload_3d,
    compute_tower_clearance_m,
    compute_transonic_buffet_torque_nm,
    compute_transonic_cp_shift_m,
    dual_slosh_3d_response,
    dual_slosh_body_offset_3d,
    evaluate_upper_stage_orbit_3d,
    feed_rates,
    ignition_ready,
    init_stage2_plume_state_3d,
    initial_feed_state,
    project_flex_state_at_separation,
    separation_event_3d,
    slosh_3d_response,
    slosh_body_offset_3d,
    step_flex_body_3d,
    step_stage2_plume_impingement_3d,
    wgs84_coriolis_and_transport_enu,
    wgs84_local_vertical_j2_j4_and_transport,
    wgs84_normal_gravity,
)
from dm100_3d.physics.faults_3d import default_engine_mask_for_count
from dm100_3d.physics.feed_3d import step_propellant_utilization
from dm100_3d.plant_mujoco import MuJoCoRocketBody, fast_gravity
from dm100_3d.replay import build_nozzle_layout_spec


@dataclass(frozen=True, slots=True)
class Disturbances3D:
    """Hidden healthy-model plant dispersions & optional 3D roll pulse disturbance."""

    thrust_scale: float = 1.0
    drag_scale: float = 1.0
    initial_mass_scale: float = 1.0
    inertia_scale: float = 1.0
    inertia_roll_scale: float | None = None
    propellant_load_scale: float = 1.0
    engine_lag_s: float = 0.0
    roll_disturbance_torque_nm: float = 0.0
    roll_disturbance_start_s: float = 260.0
    roll_disturbance_duration_s: float = 6.0


@dataclass(frozen=True, slots=True)
class SimConfig3D:
    integration_dt_s: float = 0.01
    control_dt_s: float = 0.02
    contact_dt_s: float = 0.002
    deadline_s: float = 680.0
    replay_hz: float = 50.0
    record_replay: bool = True
    seed: int = 378
    sensor_seed: int = 1378
    physics_v2: PhysicsV2Config = field(default_factory=PhysicsV2Config)
    gnc_v2: GncV2Config = field(default_factory=GncV2Config)
    strict_fsw_isolation: bool = True


@dataclass(frozen=True, slots=True)
class Scenario3D:
    """Self-contained specification for one 6DOF DM100 3D mission."""

    name: str = "calm_3d"
    atmosphere: Atmosphere3DSettings = field(default_factory=Atmosphere3DSettings)
    wind: Wind3DConfig = field(default_factory=Wind3DConfig)
    disturbances: Disturbances3D = field(default_factory=Disturbances3D)
    sensors: SensorConfig3D = field(default_factory=SensorConfig3D)
    seed: int = 378
    physics_v2: PhysicsV2Config | None = None
    gnc_v2: GncV2Config | None = None
    expected_mission_mode: str | None = None
    suite_metadata: dict[str, Any] | None = None


class MuJoCoPlant3D:
    """Full 6DOF MuJoCo rocket plant implementing `PlantProtocol3D`."""

    def __init__(
        self,
        *,
        vehicle: DM100VehicleConfig | None = None,
        scenario: Scenario3D | None = None,
        sim_config: SimConfig3D | None = None,
    ) -> None:
        self.vehicle = vehicle or DM100VehicleConfig()
        self.scenario = scenario or Scenario3D()
        self.config = sim_config or SimConfig3D(
            seed=self.scenario.seed, sensor_seed=self.scenario.seed + 1000
        )

        self.physics_v2 = self.config.physics_v2
        if (
            self.vehicle.geometry.body_radius_m > 1.60
            and self.physics_v2.dual_tank_geometry.tank_inner_radius_m == 1.50
        ):
            from dm100_3d.config import DualTankGeometry

            self.physics_v2 = replace(
                self.physics_v2, dual_tank_geometry=DualTankGeometry.dm100_r_v90()
            )
            self.config = replace(self.config, physics_v2=self.physics_v2)
        pv2 = self.physics_v2

        atmo_cfg = (
            replace(
                self.scenario.atmosphere,
                use_v70_nrlmsise00=True,
                f107_sfu=pv2.f107_sfu,
                ap_index=pv2.ap_index,
            )
            if pv2.use_v70_global_env
            else self.scenario.atmosphere
        )
        self.atmo_lut = AtmosphereLUT(atmo_cfg, step_m=100.0)
        self.wind_lut = Wind3DLUT(self.scenario.wind, forecast=False)
        self.feed_settings = (
            FeedSettings.dual_tank_v2(pv2.dual_tank_geometry)
            if pv2.dual_tank_slosh
            else FeedSettings()
        )
        self.ignition_settings = IgnitionSettings()
        self.slosh_settings = Slosh3DSettings()
        self.dual_slosh_settings = DualTankSloshSettings(
            geometry=pv2.dual_tank_geometry,
            damping_scale=pv2.slosh_baffle_damping_scale,
            use_dome_slosh=self.vehicle.use_v60_core_physics,
        )
        self.srp_settings = Srp3DSettings(
            shield_scale=pv2.srp_shield_scale,
            buffet_enabled=pv2.srp_buffet_enabled,
            cm_rms_peak=pv2.srp_cm_rms_peak,
        )
        self.srp_buffet_filter = (
            SrpBuffetFilter(seed=self.config.seed) if pv2.srp_interference else None
        )
        self.ground_effect_settings = GroundEffect3DSettings(
            c_ge=pv2.ground_effect_coeff,
            c_lat=pv2.ground_effect_lat_coeff,
        )
        self.flex_settings = FlexBodySettings(
            freq_mode1_scale=pv2.flex_freq_mode1_scale,
            freq_mode2_scale=pv2.flex_freq_mode2_scale,
            damping_scale=pv2.flex_damping_scale,
        )
        self.flex_state: FlexBodyState = FlexBodyState()
        self._cached_flex_props = None
        self.max_flex_tip_deflection_m: float = 0.0
        self.max_bending_moment_nm: float = 0.0
        self.dryden_settings = DrydenTurbulenceSettings(
            sigma_m_s=pv2.dryden_sigma_m_s,
            jet_shear_peak_m_s=pv2.jet_shear_peak_m_s,
            jet_shear_azimuth_deg=pv2.jet_shear_azimuth_deg,
            jet_shear_alt_m=pv2.jet_shear_alt_m,
            jet_shear_thickness_m=pv2.jet_shear_thickness_m,
            use_wind_frame_v70=pv2.use_v70_global_env,
        )
        self.dryden_turbulence = (
            DrydenTurbulence3D(seed=self.config.seed, settings=self.dryden_settings)
            if pv2.dryden_turbulence
            else None
        )
        self.sensors_v2 = (
            SensorSuiteV2(
                sensor_seed=self.config.sensor_seed,
                base_config=self.scenario.sensors,
                settings=SensorV2Settings(
                    gyro_arw_scale=pv2.gyro_arw_scale,
                    accel_vrw_scale=pv2.accel_vrw_scale,
                    gyro_scale_err_ppm=pv2.gyro_scale_err_ppm,
                    accel_scale_err_ppm=pv2.accel_scale_err_ppm,
                    gyro_nonortho_deg=pv2.gyro_nonortho_deg,
                    accel_nonortho_deg=pv2.accel_nonortho_deg,
                    gps_blackout_duration_s=pv2.gps_blackout_duration_s,
                    gps_blackout_heat_flux_w_m2=pv2.gps_blackout_heat_flux_w_m2,
                    gps_blackout_alt_min_m=pv2.gps_blackout_alt_min_m,
                    gps_blackout_alt_max_m=pv2.gps_blackout_alt_max_m,
                    radar_alt_noise_scale=pv2.radar_alt_noise_scale,
                    fin_resolver_noise_deg=pv2.fin_resolver_noise_deg,
                    prop_gauge_noise_kg=pv2.prop_gauge_noise_kg,
                    pad_radius_m=pv2.pad_radius_m,
                ),
            )
            if pv2.sensors_v2
            else None
        )
        self.separation_settings = Separation3DSettings(
            relative_axial_speed_m_s=self.vehicle.upper_stage.separation_rel_speed_m_s,
            application_station_m=24.0 if pv2.use_v70_global_env else 20.0,
        )
        self._stage2_plume_state: Stage2PlumeState3D = Stage2PlumeState3D()
        self.sep_clearance_at_s2_ignition_m: float = 0.0
        self.peak_stage2_plume_force_n: float = 0.0
        self.fault_model: EngineClusterFaultModel3D | None = (
            EngineClusterFaultModel3D(
                seed=self.config.seed,
                vehicle=self.vehicle,
                settings=FaultSettings3D(
                    engine_thrust_bias_7=pv2.engine_thrust_bias_7,
                    engine_ign_delay_s_7=pv2.engine_ign_delay_s_7,
                    side_load_peak_n=pv2.side_load_peak_n,
                    engine_out_index=pv2.engine_out_index,
                    engine_out_time_s=pv2.engine_out_time_s,
                    engine_out_phase=pv2.engine_out_phase,
                    engine_out_phase_elapsed_s=pv2.engine_out_phase_elapsed_s,
                    engine_out_spindown_tau_s=pv2.engine_out_spindown_tau_s,
                    fin_jam_index=pv2.fin_jam_index,
                    fin_jam_time_s=pv2.fin_jam_time_s,
                    fin_jam_phase=pv2.fin_jam_phase,
                    fin_jam_phase_elapsed_s=pv2.fin_jam_phase_elapsed_s,
                    fin_jam_angle_deg=pv2.fin_jam_angle_deg,
                    throttle_valve_tau_scale=pv2.throttle_valve_tau_scale,
                    throttle_valve_fault_time_s=pv2.throttle_valve_fault_time_s,
                    throttle_valve_fault_phase=pv2.throttle_valve_fault_phase,
                    throttle_valve_fault_phase_elapsed_s=pv2.throttle_valve_fault_phase_elapsed_s,
                    throttle_valve_fault_tau_scale=pv2.throttle_valve_fault_tau_scale,
                    throttle_stuck_index=pv2.throttle_stuck_index,
                    throttle_stuck_time_s=pv2.throttle_stuck_time_s,
                    throttle_stuck_phase=pv2.throttle_stuck_phase,
                    throttle_stuck_phase_elapsed_s=pv2.throttle_stuck_phase_elapsed_s,
                    throttle_stuck_value=pv2.throttle_stuck_value,
                ),
            )
            if pv2.faults_v2
            else None
        )
        self.mission_mode: str = "RTLS"
        self.fdir_state: str = "NOMINAL"
        self.fault_transient_peak_accel_deg_s2: float = 0.0
        # v2.3.0 ASDS 6DOF ocean wave & causal RF datalink models
        self.asds_wave: AsdsWaveModel3D | None = (
            AsdsWaveModel3D(
                AsdsWaveConfig3D(
                    enabled=True,
                    sea_state=pv2.asds_sea_state,
                    hs_m=pv2.asds_hs_m,
                    tp_s=pv2.asds_tp_s,
                    gamma=pv2.asds_gamma,
                    wave_heading_deg=pv2.asds_wave_heading_deg,
                    barge_heading_deg=pv2.asds_barge_heading_deg,
                    anchor_xy_m=pv2.asds_anchor_xy_m,
                    deck_mean_z_m=pv2.asds_deck_mean_z_m,
                    deck_half_x_m=pv2.asds_deck_half_x_m,
                    deck_half_y_m=pv2.asds_deck_half_y_m,
                    deck_half_thickness_m=pv2.asds_deck_half_thickness_m,
                    seed=pv2.asds_wave_seed,
                    rao_scale=pv2.asds_rao_scale,
                    directional_spread_deg=pv2.asds_directional_spread_deg,
                    dp_drift_amp_m=pv2.asds_dp_drift_amp_m,
                    dp_drift_period_s=pv2.asds_dp_drift_period_s,
                    freeboard_z_m=(
                        pv2.asds_deck_mean_z_m if self.vehicle.use_v60_core_physics else 0.0
                    ),
                    use_dynamic_yaw=self.vehicle.use_v60_core_physics,
                )
            )
            if pv2.asds_enabled
            else None
        )
        self.asds_datalink: AsdsDatalink3D | None = (
            AsdsDatalink3D(
                seed=self.config.sensor_seed,
                delay_steps=pv2.asds_datalink_delay_steps,
                pos_noise_m=pv2.asds_datalink_pos_noise_m,
                vel_noise_m_s=pv2.asds_datalink_vel_noise_m_s,
                att_noise_deg=pv2.asds_datalink_att_noise_deg,
                omega_noise_deg_s=pv2.asds_datalink_omega_noise_deg_s,
                dropout_prob=pv2.asds_datalink_dropout_rate,
            )
            if pv2.asds_enabled
            else None
        )
        self._last_deck_state: DeckState3D | None = (
            self.asds_wave.evaluate(0.0) if self.asds_wave is not None else None
        )
        self.asds_touchdown_deck_tilt_deg: float = 0.0
        self.asds_touchdown_heave_m: float = 0.0
        self.asds_touchdown_heave_vel_m_s: float = 0.0
        self.asds_ocean_contact: bool = False
        self.octagrabber_engaged: bool = False
        self.octagrabber_engage_time_s: float | None = None
        self._octagrabber_anchor_loc_xy: tuple[float, float] = (0.0, 0.0)
        self._last_engine_throttles_7: tuple[float, float, float, float, float, float, float] = (
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
        self._last_chamber_ratios_7: tuple[float, float, float, float, float, float, float] = (
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )

        dist = self.scenario.disturbances
        self.airframe_mass_offset_kg = (dist.initial_mass_scale - 1.0) * self.vehicle.launch_mass_kg
        if pv2.booster_dry_mass_scale != 1.0:
            self.airframe_mass_offset_kg += (
                pv2.booster_dry_mass_scale - 1.0
            ) * self.vehicle.booster_dry_mass_kg
        self.actual_dry_mass_kg = self.vehicle.booster_dry_mass_kg + self.airframe_mass_offset_kg
        self.engine_tau_s = max(self.vehicle.propulsion.nominal_engine_tau_s, dist.engine_lag_s)

        # Dynamic plant state
        if dist.propellant_load_scale != 1.0:
            raw_prop = self.vehicle.propellant.main_propellant_kg * max(
                0.85, float(dist.propellant_load_scale)
            )
            if pv2.dual_tank_slosh:
                # Cap at 98% of 91.0 m^3 dual-tank volume so positive helium ullage is guaranteed
                max_prop = (
                    0.98
                    * pv2.dual_tank_geometry.total_tank_volume_m3
                    * pv2.dual_tank_geometry.bulk_propellant_density_kg_m3
                )
                raw_prop = min(raw_prop, max_prop)
            self.main_prop_kg = raw_prop
        else:
            self.main_prop_kg = self.vehicle.propellant.main_propellant_kg
        self.rcs_prop_kg: float = self.vehicle.propellant.rcs_propellant_kg
        self._m_lox_kg: float = self.main_prop_kg * pv2.dual_tank_geometry.lox_mass_fraction
        self._m_ch4_kg: float = max(0.0, self.main_prop_kg - self._m_lox_kg)
        self._pu_cstar_eff: float = 1.0
        self._last_of_actual: float = pv2.dual_tank_geometry.of_ratio
        self._single_prop_dryout: bool = False
        self._last_slosh_lat_f_xy: tuple[float, float] = (0.0, 0.0)
        self.min_buckling_ms: float = 10.0
        self.peak_mode_accel_bending_nm: float = 0.0
        self.feed_state: FeedState = initial_feed_state(self.main_prop_kg, self.feed_settings)
        self.slosh_state: Slosh3DState = Slosh3DState()
        self.dual_slosh_state: DualTankSloshState = DualTankSloshState()
        self.peak_srp_drag_reduction: float = 0.0
        self.peak_ground_effect_n: float = 0.0
        self.peak_dual_slosh_force_n: float = 0.0

        self.gear_extension: float = 0.0
        self.fin_extension: float = 0.0
        self.fin_deflection: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.gimbal: list[float] = [0.0, 0.0]
        self.engine_throttle: float = 0.0
        self.active_engines: int = 0
        self.restarts_used: int = 0
        self._engine_lit_before: bool = False
        self._ignition_requested: bool = False
        self._ignition_ready_s: float = float("inf")

        self.upper_attached: bool = True
        self.on_pad: bool = True
        self.time_s: float = 0.0
        self._sim_tick_us: int = 0
        self.phase: str = "ascent"
        self.outcome: str = "running"

        # Initialize MuJoCo body on launchpad (nozzle tip at z = 0)
        self.body = MuJoCoRocketBody(
            self.vehicle,
            timestep_s=self.config.integration_dt_s,
            gear_deployed=False,
            upper_attached=True,
            sloped_pad_enabled=pv2.sloped_pad,
            pad_slope_deg=pv2.pad_slope_deg,
            pad_slope_azimuth_deg=pv2.pad_slope_azimuth_deg,
            pad_radius_m=pv2.pad_radius_m,
            leg_stiffness_scale_4=pv2.leg_stiffness_scale_4,
            asds_enabled=pv2.asds_enabled,
            asds_anchor_xy_m=pv2.asds_anchor_xy_m,
            asds_deck_mean_z_m=pv2.asds_deck_mean_z_m,
            asds_deck_half_x_m=pv2.asds_deck_half_x_m,
            asds_deck_half_y_m=pv2.asds_deck_half_y_m,
            asds_deck_half_thickness_m=pv2.asds_deck_half_thickness_m,
            asds_deck_friction_mu=pv2.asds_deck_friction_mu,
            use_crush_core_gear=pv2.use_crush_core_gear,
            gear_crush_yield_m=pv2.gear_crush_yield_m,
            gear_crush_max_plastic_m=pv2.gear_crush_max_plastic_m,
            use_hydraulic_lockout=pv2.use_hydraulic_lockout,
            gear_lockout_delay_s=pv2.gear_lockout_delay_s,
            gear_lockout_stiffness_mult=pv2.gear_lockout_stiffness_mult,
            gear_lockout_damping_mult=pv2.gear_lockout_damping_mult,
        )
        if self.asds_wave is not None and self._last_deck_state is not None:
            d0 = self._last_deck_state
            self.body.set_asds_state(
                pos_enu_m=d0.pos_enu_m,
                vel_enu_m_s=d0.vel_enu_m_s,
                accel_enu_m_s2=d0.accel_enu_m_s2,
                quat_wxyz=d0.quat_wxyz,
                omega_world_rad_s=d0.omega_world_rad_s,
                alpha_world_rad_s2=d0.alpha_world_rad_s2,
                upper_attached=True,
                booster_xy_m=(0.0, 0.0),
            )
        mp0 = self.body.update_mass_properties(
            self._total_mass(),
            0.0,
            upper_attached=True,
            airframe_mass_offset_kg=self.airframe_mass_offset_kg,
            inertia_scale=dist.inertia_scale,
            inertia_roll_scale=dist.inertia_roll_scale,
            dual_tank=pv2.dual_tank_slosh,
            rcs_propellant_kg=self.rcs_prop_kg if pv2.dual_tank_slosh else None,
            dual_tank_geom=pv2.dual_tank_geometry if pv2.dual_tank_slosh else None,
            struts_active=False,
        )
        p0 = base_to_com_pos_enu(
            (0.0, 0.0, -self.vehicle.geometry.nozzle_station_m),
            (1.0, 0.0, 0.0, 0.0),
            mp0.cg_station_m,
        )
        self.body.set_pose_from_com(p0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        if pv2.sloped_pad:
            self.body.update_ground_surface(upper_attached=True, pos_xy_m=(0.0, 0.0))

        # Sensor RNG & delay queues
        self.sensor_rng = np.random.default_rng(self.config.sensor_seed)
        sc = self.scenario.sensors
        self.obs_queue: deque[TelemetryPacket3D] = deque(maxlen=sc.observation_delay_steps + 1)
        self.action_queue: deque[ActuatorCommand3D] = deque(
            [ActuatorCommand3D(release_hold_down=not pv2.hold_down_enabled)]
            * (sc.action_delay_steps + 1),
            maxlen=sc.action_delay_steps + 1,
        )
        # v3.2.0 launchpad hold-down, ullage, POGO, 1D TPS, tower, FTS & sensor-fault runtime state
        self.hold_down_clamped: bool = bool(pv2.hold_down_enabled)
        self.pad_abort_triggered: bool = False
        self._pad_abort_hold_s: float = 0.0
        self.min_tower_clearance_m: float = 1e6
        self.ullage_burns_completed: int = 0
        self.ullage_vapor_ingestion_events: int = 0
        self.peak_pogo_g: float = 0.0
        self.peak_tps_temp_k: float = 288.15
        self.total_heat_load_mj_m2: float = 0.0
        self.max_fts_corridor_err_m: float = 0.0
        self._pogo_osc = PogoOscillator3D()
        self._pogo_osc.reset(pv2.pogo_freq_hz, pv2.pogo_damping_zeta, pv2.pogo_coupling_gain)
        self._tps_model = TpsThermalModel1D()
        self._tps_model.reset(288.15)
        self._ullage_state = UllageSettlingState3D()
        self._ullage_state.reset(pv2.ullage_min_dv_m_s)
        self._rcs_pwm = RcsPwmActuator3D()
        _prop = self.vehicle.propulsion
        _eff_xy_max = (
            min(_prop.rcs_torque_limit_nm, _prop.rcs_xy_high_bank_nm)
            if _prop.rcs_xy_high_bank_nm > 1.0
            else min(_prop.rcs_torque_limit_nm, 55_000.0)
        )
        _eff_roll_low = (
            _prop.rcs_roll_low_bank_nm
            if _prop.rcs_roll_low_bank_nm > 1.0
            else (2_400.0 if self.vehicle.use_v60_core_physics else 1_500.0)
        )
        _eff_xy_low = _prop.rcs_xy_low_bank_nm if _prop.rcs_xy_low_bank_nm > 1.0 else 12_000.0
        _eff_valve_tau = _prop.rcs_valve_tau_s if _prop.rcs_valve_tau_s > 1e-4 else 0.025
        self._rcs_pwm.reset(
            _eff_xy_max,
            min(_prop.rcs_roll_torque_limit_nm, 12_000.0),
            _eff_roll_low,
            _eff_xy_low,
            _eff_valve_tau,
            _prop.rcs_proportional_mode,
        )
        self.peak_rcs_xy_nm: float = 0.0
        self.peak_landing_rcs_xy_nm: float = 0.0
        self.rcs_pwm_pulse_count: int = 0
        self.peak_leg_aero_drag_n: float = 0.0
        self._cryo_thermo = CryoTankThermo3D()
        self._cryo_thermo.reset(self.feed_settings.gas_temperature_k)
        self._tps_5zone = MultiZoneTpsModel3D()
        self._tps_5zone.reset(288.15)
        self._auto_press = AutogenousPressSystem3D()
        self._auto_press.reset(
            self._m_lox_kg,
            self._m_ch4_kg,
            pv2.dual_tank_geometry.lox_tank_volume_m3,
            pv2.dual_tank_geometry.ch4_tank_volume_m3,
            pv2.dual_tank_geometry.lox_density_kg_m3,
            pv2.dual_tank_geometry.ch4_density_kg_m3,
        )
        self._pump_temp_k: float = 115.0
        self.min_npsha_m: float = 100.0
        self.cavitation_events: int = 0
        self.peak_p_lox_bar: float = 3.80
        self.min_p_lox_bar: float = 3.80
        self.peak_p_ch4_bar: float = 3.75
        self.min_p_ch4_bar: float = 3.75
        self.final_p_lox_bar: float = 3.80
        self.final_p_ch4_bar: float = 3.75
        self.total_vented_kg: float = 0.0
        self.passivation_completed: bool = False
        # v7.0.0 Batch 7.0-B metrics
        self.peak_ali_inner_wall_k: float = 288.15
        self.cork_pyrolysis_absorbed_mj_m2: float = 0.0
        self.peak_s2_sidewall_heat_w_m2: float = 0.0
        self.peak_ground_vortex_n: float = 0.0
        self.max_radial_scrub_m: float = 0.0
        self.max_strut_binding_ratio: float = 0.0
        self.flight_fatigue_damage_d: float = 0.0
        self.peak_torsion_deg: float = 0.0
        self.barge_dp_drift_m: float = 0.0
        self.barge_dp_power_kw: float = 0.0
        self.barge_peak_impact_heave_dip_m: float = 0.0
        self.barge_peak_impact_heel_deg: float = 0.0
        self.peak_slosh_mode2_freq_hz: float = 0.0
        self.srp_spm_active: bool = False
        # v8.2.0 Hard Certification Gate telemetry (zero-hover hoverslam & lifting-body glide)
        self.climb_duration_s: float = 0.0
        self.hover_duration_s: float = 0.0
        self.crawl_duration_s: float = 0.0
        self.landing_burn_duration_s: float = 0.0
        self.leg_deploy_start_time_s: float | None = None
        self.peak_glide_alpha_deg: float = 0.0
        self.subsonic_glide_alpha_sum: float = 0.0
        self.subsonic_glide_ticks: int = 0
        self.v90_flight_diag: dict[str, Any] | None = None
        self._plant_liftoff_time_s: float | None = None
        self._last_saha_blackout: bool = False
        self.peak_tps_nozzle_k: float = 288.15
        self.peak_tps_fin_le_k: float = 288.15
        self.peak_tps_interstage_k: float = 288.15
        self.peak_tps_tank_wall_k: float = 288.15
        self.total_cryo_boiloff_kg: float = 0.0
        self.min_ullage_temp_k: float = self._cryo_thermo.ullage_temp_k
        self.total_chilldown_bleed_kg: float = 0.0
        self.peak_iop_force_n: float = 0.0
        self.peak_summerfield_sideload_n: float = 0.0
        self.peak_plasma_freq_ghz: float = 0.0
        self.peak_s2_plume_heat_w_m2: float = 0.0
        self.min_ground_rho_ratio: float = 1.0
        self._v32_aux_rng_state: int = (
            int(self.config.sensor_seed) ^ 0x56333200
        ) & 0xFFFFFFFFFFFFFFFF
        self._radar_stuck_latched: bool = False
        self._radar_stuck_val_m: float = 0.0
        self._last_packet: TelemetryPacket3D | None = None
        g0_pad = (
            wgs84_normal_gravity(self.scenario.atmosphere.latitude_deg, 0.0)
            if pv2.earth_wgs84_j2
            else G0
        )
        self._last_accel_body: np.ndarray = np.array([0.0, 0.0, g0_pad], dtype=np.float64)
        self._last_contact = ContactSample3D()
        self._last_ft_q_pa: float = 0.0
        self._last_ft_heat_w_m2: float = 0.0
        self._last_ft_thrust_n: float = 0.0
        self._last_gps_pos: tuple[float, float, float] = (float(p0[0]), float(p0[1]), float(p0[2]))
        self._last_gps_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.gps_blackout_total_s: float = 0.0
        if self.sensors_v2 is not None:
            self.sensors_v2.step_imu_500hz(
                omega_true_body_rad_s=(0.0, 0.0, 0.0),
                accel_true_body_m_s2=self._last_accel_body,
                thrust_ratio=0.0,
            )

        # Extrema & mission audit records
        self.max_q_pa: float = 0.0
        self.max_heat_flux_w_m2: float = 0.0
        self.max_q_alpha_kpa_deg: float = 0.0
        self.max_ascent_high_q_alpha_deg: float = 0.0
        self.max_hqa_time_s: float = 0.0
        self.max_hqa_alt_m: float = 0.0
        self.max_hqa_q_pa: float = 0.0
        self.max_hqa_mach: float = 0.0
        self.max_hqa_vz_m_s: float = 0.0
        self.max_fts_time_s: float = 0.0
        self.max_fts_alt_m: float = 0.0
        self.max_fts_q_pa: float = 0.0
        self.max_ascent_axial_g: float = 0.0
        self.max_recovery_g: float = 0.0
        self.max_rate_deg_s: float = 0.0
        self.max_accel_deg_s2: float = 0.0
        self.max_accel_time_s: float = 0.0
        self.max_accel_phase: str = "ascent"
        self.max_accel_q_pa: float = 0.0
        self.max_accel_alt_m: float = 0.0
        self.max_accel_axes_deg_s2: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.max_accel_omega_deg_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.max_accel_tau_total_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.max_accel_tau_fin_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.max_accel_tau_rcs_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.max_accel_fin_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.max_accel_cmd_fin_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.max_accel_roll_deg: float = 0.0
        self.phase_max_accel_deg_s2: dict[str, float] = {}
        self.max_roll_deg: float = 0.0
        self.max_gimbal_deg: float = 0.0
        self.max_fin_hinge_nm: float = 0.0
        self.max_leg_stroke_m: float = 0.0
        self.max_leg_force_n: float = 0.0
        self.max_contact_load_g: float = 0.0
        self.body_ground_collision: bool = False
        self.post_contact_max_tilt_deg: float = 0.0
        self.standing_stable: bool | None = None
        # v4.0.0 Next-Gen Track A: Mechazilla Chopstick Tower Catch state & metrics
        self.chopstick_arms = ChopstickCatchArms3D(
            ChopstickCatchConfig3D(
                enabled=self.physics_v2.chopstick_catch_enabled,
                rail_height_m=self.physics_v2.chopstick_rail_height_m,
                pin_station_m=self.physics_v2.chopstick_pin_station_m,
                capture_radius_m=self.physics_v2.chopstick_capture_radius_m,
            )
        )
        self.chopstick_engaged: bool = False
        self.chopstick_caught_stable: bool = False
        self.chopstick_max_arm_stroke_m: float = 0.0
        self.chopstick_max_pin_load_n: float = 0.0
        self.chopstick_contact_pos_err_m: float = 0.0
        self.chopstick_contact_vz_m_s: float = 0.0
        self.chopstick_contact_tilt_deg: float = 0.0
        self.observed_max_q_passed: bool = False
        self._peak_ascent_q: float = 0.0
        self.feed_inventory_ok: bool = True
        self.slosh_domain_ok: bool = True
        self._prev_omega_b: np.ndarray = np.zeros(3, dtype=np.float64)

        self.separation_time_s: float | None = None
        self.separation_record: dict | None = None
        self.upper_orbit_result: UpperStageOrbitResult | None = None
        self.touchdown_time_s: float | None = None
        self.first_contact_record: dict | None = None
        self.phase_stats: dict[str, dict] = {}
        self.replay_frames: list[ReplayFrame3D] = []
        self._next_replay_s: float = 0.0
        self._replay_dt_s: float = 1.0 / max(self.config.replay_hz, 1.0)
        self._last_mass_update_s: float = -1.0
        self._last_struts_on: bool = False
        self._last_applied_rcs_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_flex_tip_xy_m: tuple[float, float] = (0.0, 0.0)
        self._last_ge_force_n: float = 0.0
        self._last_gps_blackout: bool = False
        self._step_mpc_solve_ms: float = 0.0
        self._step_mpc_traj_enu: tuple[tuple[float, float, float], ...] | None = None

    def set_step_mpc_telemetry(
        self,
        *,
        solve_ms: float,
        predicted_traj_enu: tuple[tuple[float, float, float], ...] | None,
    ) -> None:
        """Attach passive per-step MPC diagnostics for dm100_replay_3d_v2 export."""
        self._step_mpc_solve_ms = float(solve_ms)
        self._step_mpc_traj_enu = predicted_traj_enu

    def _total_mass(self) -> float:
        return (
            self.actual_dry_mass_kg
            + max(self.main_prop_kg, 0.0)
            + max(self.rcs_prop_kg, 0.0)
            + (self.vehicle.upper_stage.total_mass_kg if self.upper_attached else 0.0)
        )

    @property
    def done(self) -> bool:
        return self.outcome != "running"

    def _v32_splitmix64_uniform01(self) -> float:
        self._v32_aux_rng_state = (
            self._v32_aux_rng_state + 0x9E3779B97F4A7C15
        ) & 0xFFFFFFFFFFFFFFFF
        z = self._v32_aux_rng_state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return float(z >> 11) * (1.0 / 9007199254740992.0)

    def _v32_next_normal(self) -> float:
        u1 = max(self._v32_splitmix64_uniform01(), 1e-12)
        u2 = self._v32_splitmix64_uniform01()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * pi * u2)

    def _any_v32_sensor_channels(self) -> bool:
        pv2 = self.physics_v2
        return bool(
            self.config.gnc_v2.use_sensor_fdir
            or pv2.sensor_fault_radar_stuck_time_s is not None
            or pv2.sensor_fault_radar_bias_time_s is not None
            or pv2.sensor_fault_plume_multipath_enabled
            or pv2.sensor_fault_pyro_imu_sat_enabled
            or pv2.sensor_fault_gyro_ramp_time_s is not None
        )

    def telemetry(self) -> TelemetryPacket3D:
        """Build strictly causal noisy/delayed TelemetryPacket3D (zero hidden truth)."""
        if self.sensors_v2 is not None:
            return self._telemetry_v2()
        sc = self.scenario.sensors
        p_com, v_com, q, om_b = self.body.get_com_state()

        dropped = (
            self._last_packet is not None
            and sc.dropout_rate > 0.0
            and float(self.sensor_rng.random()) < sc.dropout_rate
        )
        if dropped and self._last_packet is not None:
            pkt = TelemetryPacket3D(
                time_s=self.time_s,
                measurement_time_s=self._last_packet.measurement_time_s,
                pos_enu_m=self._last_packet.pos_enu_m,
                vel_enu_m_s=self._last_packet.vel_enu_m_s,
                quat_wxyz=self._last_packet.quat_wxyz,
                omega_body_rad_s=self._last_packet.omega_body_rad_s,
                accel_body_m_s2=self._last_packet.accel_body_m_s2,
                main_propellant_kg=self.main_prop_kg,
                rcs_propellant_kg=self.rcs_prop_kg,
                gear_extension=self.gear_extension,
                fin_deflection_rad=(
                    self.fin_deflection[0],
                    self.fin_deflection[1],
                    self.fin_deflection[2],
                    self.fin_deflection[3],
                ),
                fin_extension=self.fin_extension,
                gimbal_rad=(self.gimbal[0], self.gimbal[1]),
                engine_throttle=self.engine_throttle,
                upper_attached=self.upper_attached,
                on_pad=self.on_pad,
                touchdown_detected=self.touchdown_time_s is not None,
                active_engines=self.active_engines,
                restarts_used=self.restarts_used,
                packet_dropped=True,
            )
        else:
            p_m = p_com + self.sensor_rng.normal(0.0, sc.position_noise_m, size=3)
            v_m = v_com + self.sensor_rng.normal(0.0, sc.velocity_noise_m_s, size=3)
            if sc.attitude_noise_deg > 0.0:
                ang_n = self.sensor_rng.normal(0.0, radians(sc.attitude_noise_deg), size=3)
                dq = axis_angle_to_quat_wxyz(ang_n, float(np.linalg.norm(ang_n)))
                q_m = normalize_quat_wxyz(quat_multiply_wxyz(q, dq), canonical=True)
            else:
                q_m = q
            gb = np.array([radians(v) for v in sc.gyro_bias_deg_s], dtype=np.float64)
            om_m = om_b + gb + self.sensor_rng.normal(0.0, radians(sc.gyro_noise_deg_s), size=3)
            ab = np.asarray(sc.accel_bias_m_s2, dtype=np.float64)
            acc_m = (
                self._last_accel_body
                + ab
                + self.sensor_rng.normal(0.0, sc.accel_noise_m_s2, size=3)
            )

            pkt = TelemetryPacket3D(
                time_s=self.time_s,
                measurement_time_s=self.time_s,
                pos_enu_m=(float(p_m[0]), float(p_m[1]), float(p_m[2])),
                vel_enu_m_s=(float(v_m[0]), float(v_m[1]), float(v_m[2])),
                quat_wxyz=(float(q_m[0]), float(q_m[1]), float(q_m[2]), float(q_m[3])),
                omega_body_rad_s=(float(om_m[0]), float(om_m[1]), float(om_m[2])),
                accel_body_m_s2=(float(acc_m[0]), float(acc_m[1]), float(acc_m[2])),
                main_propellant_kg=self.main_prop_kg,
                rcs_propellant_kg=self.rcs_prop_kg,
                gear_extension=self.gear_extension,
                fin_deflection_rad=(
                    self.fin_deflection[0],
                    self.fin_deflection[1],
                    self.fin_deflection[2],
                    self.fin_deflection[3],
                ),
                fin_extension=self.fin_extension,
                gimbal_rad=(self.gimbal[0], self.gimbal[1]),
                engine_throttle=self.engine_throttle,
                upper_attached=self.upper_attached,
                on_pad=self.on_pad,
                touchdown_detected=self.touchdown_time_s is not None,
                active_engines=self.active_engines,
                restarts_used=self.restarts_used,
                packet_dropped=False,
                hold_down_clamped=self.hold_down_clamped,
            )
            self._last_packet = pkt

        self.obs_queue.append(pkt)
        delayed = self.obs_queue[0]
        use_del = self.vehicle.use_v60_core_physics
        return TelemetryPacket3D(
            time_s=self.time_s,
            measurement_time_s=delayed.measurement_time_s,
            pos_enu_m=delayed.pos_enu_m,
            vel_enu_m_s=delayed.vel_enu_m_s,
            quat_wxyz=delayed.quat_wxyz,
            omega_body_rad_s=delayed.omega_body_rad_s,
            accel_body_m_s2=delayed.accel_body_m_s2,
            main_propellant_kg=delayed.main_propellant_kg,
            rcs_propellant_kg=delayed.rcs_propellant_kg,
            gear_extension=delayed.gear_extension,
            fin_deflection_rad=delayed.fin_deflection_rad,
            fin_extension=delayed.fin_extension,
            gimbal_rad=delayed.gimbal_rad,
            engine_throttle=delayed.engine_throttle,
            upper_attached=delayed.upper_attached if use_del else self.upper_attached,
            on_pad=delayed.on_pad if use_del else self.on_pad,
            touchdown_detected=(
                delayed.touchdown_detected if use_del else (self.touchdown_time_s is not None)
            ),
            active_engines=delayed.active_engines if use_del else self.active_engines,
            restarts_used=delayed.restarts_used if use_del else self.restarts_used,
            packet_dropped=delayed.packet_dropped,
            hold_down_clamped=delayed.hold_down_clamped if use_del else self.hold_down_clamped,
        )

    def _telemetry_v2(self) -> TelemetryPacket3D:
        """Build strictly causal DM100 3D v2 multi-sensor packet (zero oracle leaks)."""
        assert self.sensors_v2 is not None
        sc = self.scenario.sensors
        p_com, v_com, q, _ = self.body.get_com_state()
        r_wb = quat_to_rotmat(q)
        mp = self.body.current_mass_props

        # Per-engine chamber pressure ratios (actual 7-engine cluster when faults_v2 active)
        if self.fault_model is not None:
            ratios_7 = self._last_chamber_ratios_7
        else:
            eng_thr = (
                min(1.0, self.engine_throttle * (7.0 / max(self.active_engines, 1)))
                if self.active_engines > 0
                else 0.0
            )
            if self.active_engines == 7:
                ratios_7 = (eng_thr,) * 7
            elif self.active_engines == 3:
                ratios_7 = (eng_thr, eng_thr, 0.0, 0.0, eng_thr, 0.0, 0.0)
            elif self.active_engines == 1:
                ratios_7 = (eng_thr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            else:
                ratios_7 = (0.0,) * 7

        deck_now = self.asds_wave.evaluate(self.time_s) if self.asds_wave is not None else None
        if deck_now is not None:
            self._last_deck_state = deck_now

        s_out = self.sensors_v2.sample_50hz(
            time_s=self.time_s,
            pos_com_enu_m=p_com,
            vel_com_enu_m_s=v_com,
            quat_wxyz=q,
            rot_wb=r_wb,
            cg_station_m=mp.cg_station_m,
            dynamic_pressure_pa=self._last_ft_q_pa,
            heat_flux_w_m2=self._last_ft_heat_w_m2,
            thrust_n=self._last_ft_thrust_n,
            upper_attached=self.upper_attached,
            on_pad=self.on_pad,
            pad_normal_enu=self.body.pad_normal_enu,
            sloped_pad_enabled=self.physics_v2.sloped_pad,
            true_fin_deflection_rad=(
                self.fin_deflection[0],
                self.fin_deflection[1],
                self.fin_deflection[2],
                self.fin_deflection[3],
            ),
            true_main_prop_kg=self.main_prop_kg,
            true_chamber_ratios_7=ratios_7,
            dt_ctrl_s=self.config.control_dt_s,
            asds_enabled=self.physics_v2.asds_enabled,
            asds_pos_enu_m=deck_now.pos_enu_m if deck_now is not None else (0.0, 0.0, 0.0),
            asds_vel_enu_m_s=deck_now.vel_enu_m_s if deck_now is not None else (0.0, 0.0, 0.0),
            asds_rot_wb=deck_now.rot_wb if deck_now is not None else None,
            asds_half_x_m=self.physics_v2.asds_deck_half_x_m,
            asds_half_y_m=self.physics_v2.asds_deck_half_y_m,
            saha_plasma_blackout=(
                self._last_saha_blackout if self.vehicle.use_v50_full_thermo_tvc else False
            ),
        )
        dl_pkt = (
            self.asds_datalink.sample(deck_now)
            if (self.asds_datalink is not None and deck_now is not None)
            else None
        )
        if self.sensors_v2.gps_blackout_active:
            self.gps_blackout_total_s += self.config.control_dt_s
        self._last_gps_blackout = bool(self.sensors_v2.gps_blackout_active)

        gps_pos = s_out["gps_pos_enu_m"]
        gps_vel = s_out["gps_vel_enu_m_s"]
        if gps_pos is not None and gps_vel is not None:
            self._last_gps_pos = gps_pos  # type: ignore[assignment]
            self._last_gps_vel = gps_vel  # type: ignore[assignment]

        sensed_throttle = self.engine_throttle
        if self.config.strict_fsw_isolation:
            pc_7 = s_out["engine_chamber_pressure_ratio_7"]
            sensed_throttle = max(0.0, min(1.0, sum(float(v) for v in pc_7) / 7.0))  # type: ignore[union-attr]

        # v3.2.0 Causal TMR 3-String Gyro, Baro Altimeter & Plant-Only Sensor Fault Injection
        pv2 = self.physics_v2
        om_s = s_out["omega_body_rad_s"]
        acc_s = s_out["accel_body_m_s2"]
        om_out = [float(om_s[0]), float(om_s[1]), float(om_s[2])]  # type: ignore[index]
        acc_out = [float(acc_s[0]), float(acc_s[1]), float(acc_s[2])]  # type: ignore[index]
        has_tmr = False
        gyro_ch2 = (0.0, 0.0, 0.0)
        gyro_ch3 = (0.0, 0.0, 0.0)
        baro_valid = False
        baro_alt = 0.0
        rad_valid = bool(s_out["radar_alt_valid"])
        rad_range = float(s_out["radar_range_m"])
        rad_rate = float(s_out["radar_range_rate_m_s"])

        if self._any_v32_sensor_channels():
            has_tmr = True
            sig_diff = radians(0.03)
            g2 = [
                om_out[0] + sig_diff * self._v32_next_normal(),
                om_out[1] + sig_diff * self._v32_next_normal(),
                om_out[2] + sig_diff * self._v32_next_normal(),
            ]
            g3 = [
                om_out[0] + sig_diff * self._v32_next_normal(),
                om_out[1] + sig_diff * self._v32_next_normal(),
                om_out[2] + sig_diff * self._v32_next_normal(),
            ]
            if (
                pv2.sensor_fault_gyro_ramp_time_s is not None
                and self.time_s >= pv2.sensor_fault_gyro_ramp_time_s
            ):
                ax = max(0, min(2, int(pv2.sensor_fault_gyro_ramp_axis)))
                ramp_rad_s = radians(
                    pv2.sensor_fault_gyro_ramp_deg_s2
                    * (self.time_s - pv2.sensor_fault_gyro_ramp_time_s)
                )
                om_out[ax] += ramp_rad_s
            if pv2.sensor_fault_pyro_imu_sat_enabled and self.separation_time_s is not None:
                dt_sep = self.time_s - self.separation_time_s
                if -1e-9 <= dt_sep <= 0.06:
                    acc_out[2] = 140.0
                    om_out[0] = 6.0
                    g2[0] = 6.0
                    g3[0] = 6.0
            gyro_ch2 = (g2[0], g2[1], g2[2])
            gyro_ch3 = (g3[0], g3[1], g3[2])
            if float(p_com[2]) <= 30_000.0:
                baro_valid = True
                baro_alt = float(p_com[2]) + 1.2 * self._v32_next_normal()
            if rad_valid:
                if (
                    pv2.sensor_fault_radar_stuck_time_s is not None
                    and self.time_s >= pv2.sensor_fault_radar_stuck_time_s
                ):
                    if not self._radar_stuck_latched:
                        self._radar_stuck_latched = True
                        self._radar_stuck_val_m = rad_range
                    rad_range = self._radar_stuck_val_m
                    rad_rate = 0.0
                if (
                    pv2.sensor_fault_radar_bias_time_s is not None
                    and self.time_s >= pv2.sensor_fault_radar_bias_time_s
                ):
                    rad_range += float(pv2.sensor_fault_radar_bias_m)
                if (
                    pv2.sensor_fault_plume_multipath_enabled
                    and (not self.upper_attached)
                    and (self.touchdown_time_s is None)
                    and self.engine_throttle > 0.05
                    and rad_range < 9.5
                ):
                    rad_range += 0.8 + 1.4 * abs(self._v32_next_normal())

        om_out_t = (om_out[0], om_out[1], om_out[2])
        acc_out_t = (acc_out[0], acc_out[1], acc_out[2])

        dropped = (
            self._last_packet is not None
            and sc.dropout_rate > 0.0
            and float(self.sensor_rng.random()) < sc.dropout_rate
        )
        if dropped and self._last_packet is not None:
            pkt = TelemetryPacket3D(
                time_s=self.time_s,
                measurement_time_s=self._last_packet.measurement_time_s,
                pos_enu_m=self._last_packet.pos_enu_m,
                vel_enu_m_s=self._last_packet.vel_enu_m_s,
                quat_wxyz=self._last_packet.quat_wxyz,
                omega_body_rad_s=om_out_t,
                accel_body_m_s2=acc_out_t,
                main_propellant_kg=float(s_out["main_propellant_kg"]),
                rcs_propellant_kg=self.rcs_prop_kg,
                gear_extension=self.gear_extension,
                fin_deflection_rad=s_out["fin_deflection_rad"],  # type: ignore[arg-type]
                fin_extension=self.fin_extension,
                gimbal_rad=(self.gimbal[0], self.gimbal[1]),
                engine_throttle=sensed_throttle,
                upper_attached=self.upper_attached,
                on_pad=self.on_pad,
                touchdown_detected=self.touchdown_time_s is not None,
                active_engines=self.active_engines,
                restarts_used=self.restarts_used,
                packet_dropped=True,
                gps_valid=False,
                gps_pos_enu_m=None,
                gps_vel_enu_m_s=None,
                attitude_valid=False,
                star_tracker_valid=False,
                star_tracker_quat_wxyz=None,
                radar_alt_valid=False,
                radar_range_m=0.0,
                engine_chamber_pressure_ratio_7=s_out["engine_chamber_pressure_ratio_7"],  # type: ignore[arg-type]
                hold_down_clamped=self.hold_down_clamped,
                has_tmr_imu=has_tmr,
                gyro_ch2_body_rad_s=gyro_ch2,
                gyro_ch3_body_rad_s=gyro_ch3,
                baro_alt_valid=False,
                baro_alt_m=0.0,
            )
        else:
            pkt = TelemetryPacket3D(
                time_s=self.time_s,
                measurement_time_s=self.time_s,
                pos_enu_m=self._last_gps_pos,
                vel_enu_m_s=self._last_gps_vel,
                quat_wxyz=s_out["quat_wxyz"],  # type: ignore[arg-type]
                omega_body_rad_s=om_out_t,
                accel_body_m_s2=acc_out_t,
                main_propellant_kg=float(s_out["main_propellant_kg"]),
                rcs_propellant_kg=self.rcs_prop_kg,
                gear_extension=self.gear_extension,
                fin_deflection_rad=s_out["fin_deflection_rad"],  # type: ignore[arg-type]
                fin_extension=self.fin_extension,
                gimbal_rad=(self.gimbal[0], self.gimbal[1]),
                engine_throttle=sensed_throttle,
                upper_attached=self.upper_attached,
                on_pad=self.on_pad,
                touchdown_detected=self.touchdown_time_s is not None,
                active_engines=self.active_engines,
                restarts_used=self.restarts_used,
                packet_dropped=False,
                gps_valid=bool(s_out["gps_valid"]),
                gps_pos_enu_m=gps_pos,  # type: ignore[arg-type]
                gps_vel_enu_m_s=gps_vel,  # type: ignore[arg-type]
                attitude_valid=bool(s_out["attitude_valid"]),
                star_tracker_valid=bool(s_out["star_tracker_valid"]),
                star_tracker_quat_wxyz=s_out["star_tracker_quat_wxyz"],  # type: ignore[arg-type]
                radar_alt_valid=rad_valid,
                radar_range_m=rad_range,
                radar_range_rate_m_s=rad_rate,
                engine_chamber_pressure_ratio_7=s_out["engine_chamber_pressure_ratio_7"],  # type: ignore[arg-type]
                hold_down_clamped=self.hold_down_clamped,
                has_tmr_imu=has_tmr,
                gyro_ch2_body_rad_s=gyro_ch2,
                gyro_ch3_body_rad_s=gyro_ch3,
                baro_alt_valid=baro_valid,
                baro_alt_m=baro_alt,
            )
            self._last_packet = pkt

        self.obs_queue.append(pkt)
        delayed = self.obs_queue[0]
        return TelemetryPacket3D(
            time_s=self.time_s,
            measurement_time_s=delayed.measurement_time_s,
            pos_enu_m=delayed.pos_enu_m,
            vel_enu_m_s=delayed.vel_enu_m_s,
            quat_wxyz=delayed.quat_wxyz,
            omega_body_rad_s=delayed.omega_body_rad_s,
            accel_body_m_s2=delayed.accel_body_m_s2,
            main_propellant_kg=delayed.main_propellant_kg,
            rcs_propellant_kg=delayed.rcs_propellant_kg,
            gear_extension=delayed.gear_extension,
            fin_deflection_rad=delayed.fin_deflection_rad,
            fin_extension=delayed.fin_extension,
            gimbal_rad=delayed.gimbal_rad,
            engine_throttle=delayed.engine_throttle,
            upper_attached=(
                delayed.upper_attached if self.vehicle.use_v60_core_physics else self.upper_attached
            ),
            on_pad=delayed.on_pad if self.vehicle.use_v60_core_physics else self.on_pad,
            touchdown_detected=(
                delayed.touchdown_detected
                if self.vehicle.use_v60_core_physics
                else (self.touchdown_time_s is not None)
            ),
            active_engines=(
                delayed.active_engines if self.vehicle.use_v60_core_physics else self.active_engines
            ),
            restarts_used=(
                delayed.restarts_used if self.vehicle.use_v60_core_physics else self.restarts_used
            ),
            packet_dropped=delayed.packet_dropped,
            gps_valid=delayed.gps_valid,
            gps_pos_enu_m=delayed.gps_pos_enu_m,
            gps_vel_enu_m_s=delayed.gps_vel_enu_m_s,
            attitude_valid=delayed.attitude_valid,
            star_tracker_valid=delayed.star_tracker_valid,
            star_tracker_quat_wxyz=delayed.star_tracker_quat_wxyz,
            radar_alt_valid=delayed.radar_alt_valid,
            radar_range_m=delayed.radar_range_m,
            radar_range_rate_m_s=delayed.radar_range_rate_m_s,
            engine_chamber_pressure_ratio_7=delayed.engine_chamber_pressure_ratio_7,
            deck_datalink_valid=dl_pkt.valid if dl_pkt is not None else False,
            deck_datalink_time_s=dl_pkt.time_s if dl_pkt is not None else 0.0,
            deck_pos_enu_m=dl_pkt.pos_enu_m if dl_pkt is not None else (0.0, 0.0, 0.0),
            deck_vel_enu_m_s=dl_pkt.vel_enu_m_s if dl_pkt is not None else (0.0, 0.0, 0.0),
            deck_quat_wxyz=dl_pkt.quat_wxyz if dl_pkt is not None else (1.0, 0.0, 0.0, 0.0),
            deck_omega_world_rad_s=(
                dl_pkt.omega_world_rad_s if dl_pkt is not None else (0.0, 0.0, 0.0)
            ),
            hold_down_clamped=(
                delayed.hold_down_clamped
                if self.vehicle.use_v60_core_physics
                else self.hold_down_clamped
            ),
            has_tmr_imu=delayed.has_tmr_imu,
            gyro_ch2_body_rad_s=delayed.gyro_ch2_body_rad_s,
            gyro_ch3_body_rad_s=delayed.gyro_ch3_body_rad_s,
            baro_alt_valid=delayed.baro_alt_valid,
            baro_alt_m=delayed.baro_alt_m,
        )

    def _upper_stage_pose_at(
        self, time_s: float
    ) -> tuple[tuple[float, float, float] | None, tuple[float, float, float, float] | None]:
        if self.upper_attached or self.separation_time_s is None or self.upper_orbit_result is None:
            return None, None
        dt_sep = time_s - self.separation_time_s
        samples = self.upper_orbit_result.replay_samples
        if dt_sep < -1e-6 or not samples or dt_sep > samples[-1].time_since_sep_s + 1e-6:
            return None, None
        dt_c = max(0.0, min(dt_sep, samples[-1].time_since_sep_s))
        n = len(samples)
        if n == 1:
            return samples[0].pos_enu_m, samples[0].quat_wxyz
        f_idx = dt_c * self.config.replay_hz
        i0 = min(n - 2, max(0, int(f_idx)))
        while i0 + 1 < n - 1 and samples[i0 + 1].time_since_sep_s < dt_c:
            i0 += 1
        while i0 > 0 and samples[i0].time_since_sep_s > dt_c:
            i0 -= 1
        s0 = samples[i0]
        s1 = samples[i0 + 1]
        span = s1.time_since_sep_s - s0.time_since_sep_s
        u = max(0.0, min(1.0, (dt_c - s0.time_since_sep_s) / span)) if span > 1e-12 else 0.0
        p0, p1 = s0.pos_enu_m, s1.pos_enu_m
        pos = (
            p0[0] + u * (p1[0] - p0[0]),
            p0[1] + u * (p1[1] - p0[1]),
            p0[2] + u * (p1[2] - p0[2]),
        )
        q0, q1 = s0.quat_wxyz, s1.quat_wxyz
        dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3]
        sgn = -1.0 if dot < 0.0 else 1.0
        qw = q0[0] + u * (sgn * q1[0] - q0[0])
        qx = q0[1] + u * (sgn * q1[1] - q0[1])
        qy = q0[2] + u * (sgn * q1[2] - q0[2])
        qz = q0[3] + u * (sgn * q1[3] - q0[3])
        qn = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        quat = (qw / qn, qx / qn, qy / qn, qz / qn) if qn > 1e-12 else q0
        return pos, quat

    def _check_separation(self, q_pa: float, alpha_deg: float) -> None:
        if not self.upper_attached:
            return
        if q_pa > self._peak_ascent_q:
            self._peak_ascent_q = q_pa
        elif self._peak_ascent_q > 10_000.0 and q_pa < 0.85 * self._peak_ascent_q:
            self.observed_max_q_passed = True

        ag = self.vehicle.ascent_gate
        p_com, v_com, q_wxyz, om_b = self.body.get_com_state()
        spd = float(np.linalg.norm(v_com))
        eo_active = self.fault_model is not None and any(self.fault_model.engine_failed)
        if self.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT":
            sep_min_prop = 3_500.0
            sep_alt_tol = 24_000.0
        elif eo_active:
            sep_min_prop = 9_500.0
            sep_alt_tol = 20_000.0
        else:
            sep_min_prop = ag.separation_min_main_propellant_kg
            sep_alt_tol = ag.separation_tolerance_m
        checks = {
            "altitude": abs(float(p_com[2]) - ag.separation_altitude_m) <= sep_alt_tol,
            "speed": spd >= ag.separation_min_speed_m_s,
            "dynamic_pressure": q_pa <= ag.separation_max_q_pa,
            "angular_rate": degrees(float(np.linalg.norm(om_b))) <= ag.separation_max_rate_deg_s,
            "alpha": abs(alpha_deg) <= ag.separation_max_alpha_deg,
            "main_reserve": self.main_prop_kg >= sep_min_prop,
            "main_engine_off": self.engine_throttle <= 0.01,
            "after_observed_max_q": self.observed_max_q_passed,
        }
        if not all(checks.values()):
            if float(p_com[2]) > ag.separation_altitude_m + sep_alt_tol:
                self.outcome = "separation_gate_missed"
            return

        # Execute 6DOF momentum-conserving cold stage separation
        dist = self.scenario.disturbances
        pv2 = self.physics_v2
        tot_m = self._total_mass()
        u_m = self.vehicle.upper_stage.total_mass_kg
        b_m = tot_m - u_m
        use_pu_sep = self.vehicle.use_v60_core_physics and pv2.dual_tank_slosh
        mp_b = mass_properties_3d(
            b_m,
            self.gear_extension,
            vehicle=self.vehicle,
            upper_attached=False,
            airframe_mass_offset_kg=self.airframe_mass_offset_kg,
            inertia_scale=dist.inertia_scale,
            inertia_roll_scale=(
                dist.inertia_roll_scale if self.config.gnc_v2.use_v65_numerical_hardening else None
            ),
            dual_tank=pv2.dual_tank_slosh,
            rcs_propellant_kg=self.rcs_prop_kg if pv2.dual_tank_slosh else None,
            dual_tank_geom=pv2.dual_tank_geometry if pv2.dual_tank_slosh else None,
            m_lox_override_kg=self._m_lox_kg if use_pu_sep else None,
            m_ch4_override_kg=self._m_ch4_kg if use_pu_sep else None,
        )
        r = self.vehicle.geometry.body_radius_m
        u_l = self.vehicle.geometry.upper_length_m
        u_i_lat = u_m * (u_l * u_l / 12.0 + r * r / 4.0)
        u_i_roll = 0.5 * u_m * r * r

        imp = separation_event_3d(
            stack_pos_com_enu_m=p_com,
            stack_vel_com_enu_m_s=v_com,
            quat_wxyz=q_wxyz,
            omega_body_rad_s=om_b,
            booster_mass_kg=b_m,
            upper_mass_kg=u_m,
            booster_cg_station_m=mp_b.cg_station_m,
            upper_cg_station_m=self.vehicle.geometry.upper_station_m,
            booster_inertia_diag_kg_m2=mp_b.inertia_diag_kg_m2,
            upper_inertia_diag_kg_m2=(u_i_lat, u_i_lat, u_i_roll),
            settings=self.separation_settings,
        )

        self.upper_attached = False
        self.separation_time_s = self.time_s
        if pv2.flex_body:
            # Exact L2 inner-product projection from stack onto booster modes
            if self.vehicle.use_v60_core_physics:
                self.flex_state = project_flex_state_at_separation(
                    self.flex_state,
                    l_stack=self.vehicle.geometry.body_length_m
                    + self.vehicle.geometry.upper_length_m,
                    l_booster=self.vehicle.geometry.body_length_m,
                )
            else:
                self.flex_state = project_flex_state_at_separation(self.flex_state)
            self._cached_flex_props = None
        if pv2.sloped_pad:
            self.body.update_ground_surface(
                upper_attached=False,
                pos_xy_m=(float(imp["booster_pos_enu_m"][0]), float(imp["booster_pos_enu_m"][1])),
            )
        self.body.update_mass_properties(
            b_m,
            self.gear_extension,
            upper_attached=False,
            airframe_mass_offset_kg=self.airframe_mass_offset_kg,
            inertia_scale=dist.inertia_scale,
            inertia_roll_scale=dist.inertia_roll_scale,
            dual_tank=pv2.dual_tank_slosh,
            rcs_propellant_kg=self.rcs_prop_kg if pv2.dual_tank_slosh else None,
            dual_tank_geom=pv2.dual_tank_geometry if pv2.dual_tank_slosh else None,
            struts_active=False,
            m_lox_override_kg=self._m_lox_kg if use_pu_sep else None,
            m_ch4_override_kg=self._m_ch4_kg if use_pu_sep else None,
        )
        self.body.set_pose_from_com(
            imp["booster_pos_enu_m"],
            imp["booster_vel_enu_m_s"],
            q_wxyz,
            imp["booster_omega_body_rad_s"],
            fin_deflections_rad=(
                self.fin_deflection[0],
                self.fin_deflection[1],
                self.fin_deflection[2],
                self.fin_deflection[3],
            ),
        )
        up_p = np.asarray(imp["upper_pos_enu_m"], dtype=np.float64)
        up_v = np.asarray(imp["upper_vel_enu_m_s"], dtype=np.float64)
        if self.vehicle.upper_stage.stage2_plume_impingement_enabled:
            self._stage2_plume_state = init_stage2_plume_state_3d(
                up_p, up_v, self.vehicle.upper_stage.propellant_mass_kg
            )
        self.upper_orbit_result = evaluate_upper_stage_orbit_3d(
            pos_sep_enu_m=(float(up_p[0]), float(up_p[1]), float(up_p[2])),
            vel_sep_enu_m_s=(float(up_v[0]), float(up_v[1]), float(up_v[2])),
            latitude_deg=self.scenario.atmosphere.latitude_deg,
            settings=self.vehicle.upper_stage,
            replay_hz=self.config.replay_hz,
            use_wgs84_j2=pv2.earth_wgs84_j2,
            launch_longitude_deg=pv2.launch_longitude_deg,
            epoch_gmst_rad=pv2.epoch_gmst_rad,
            f107_sfu=pv2.f107_sfu,
            ap_index=pv2.ap_index,
        )
        self.separation_record = {
            "time_s": self.time_s,
            "altitude_m": float(imp["booster_pos_enu_m"][2]),
            "speed_m_s": float(np.linalg.norm(imp["booster_vel_enu_m_s"])),
            "main_propellant_kg": self.main_prop_kg,
            "checks_before_separation": checks,
            "linear_momentum_residual_kg_m_s": float(imp["linear_momentum_residual_kg_m_s"]),
        }

    def _record_first_contact(self) -> None:
        p_com, v_com, q, om_b = self.body.get_com_state()
        r_wb = quat_to_rotmat(q)
        cg = self.body.current_mass_props.cg_station_m
        gear = self.vehicle.landing_gear

        # Evaluate 4 footpad positions and velocities
        foot_positions = []
        foot_v_vert_max = 0.0
        foot_v_horiz_max = 0.0
        for ux, uy in LEG_UNIT_DIRS:
            r_f_b = np.array(
                [ux * gear.half_span_m, uy * gear.half_span_m, gear.foot_station_m - cg]
            )
            p_f = p_com + r_wb @ r_f_b
            v_f = v_com + r_wb @ np.cross(om_b, r_f_b)
            foot_positions.append(p_f)
            foot_v_vert_max = max(foot_v_vert_max, max(0.0, -float(v_f[2])))
            foot_v_horiz_max = max(foot_v_horiz_max, hypot(float(v_f[0]), float(v_f[1])))

        pos_err = hypot(float(p_com[0]), float(p_com[1]))
        tilt_deg = degrees(tilt_angle_rad(q))
        rate_deg_s = degrees(float(np.linalg.norm(om_b)))
        feet_on_pad = all(
            hypot(float(fp[0]), float(fp[1])) <= gear.pad_radius_m for fp in foot_positions
        )

        # Pad-frame normal/tangential velocities & relative tilt (PDR P-M4)
        _, n_surf = self.body.surface_height_and_normal(
            float(p_com[0]), float(p_com[1]), upper_attached=self.upper_attached
        )
        v_pad_norm_max = 0.0
        v_pad_tan_max = 0.0
        for ux, uy in LEG_UNIT_DIRS:
            r_f_b = np.array(
                [ux * gear.half_span_m, uy * gear.half_span_m, gear.foot_station_m - cg]
            )
            v_f = v_com + r_wb @ np.cross(om_b, r_f_b)
            vn = -float(v_f @ n_surf)
            vt = float(np.linalg.norm(v_f - float(v_f @ n_surf) * n_surf))
            v_pad_norm_max = max(v_pad_norm_max, max(0.0, vn))
            v_pad_tan_max = max(v_pad_tan_max, vt)
        tilt_pad_deg = degrees(acos(max(-1.0, min(1.0, float(r_wb[:, 2] @ n_surf)))))

        lim = self.vehicle.safety
        if self.mission_mode == "ASDS" and self.asds_wave is not None:
            deck = self.asds_wave.evaluate(self.time_s)
            self.asds_touchdown_deck_tilt_deg = float(deck.tilt_deg)
            self.asds_touchdown_heave_m = float(deck.heave_m)
            self.asds_touchdown_heave_vel_m_s = float(deck.vel_enu_m_s[2])
            p_deck = np.asarray(deck.pos_enu_m, dtype=np.float64)
            v_deck = np.asarray(deck.vel_enu_m_s, dtype=np.float64)
            om_deck = np.asarray(deck.omega_world_rad_s, dtype=np.float64)
            n_deck = np.asarray(deck.normal_enu, dtype=np.float64)
            r_deck = deck.rot_wb

            dp_com_loc = r_deck.T @ (p_com - p_deck)
            pos_err = hypot(float(dp_com_loc[0]), float(dp_com_loc[1]))
            hx_guard = self.physics_v2.asds_deck_half_x_m - 1.5
            hy_guard = self.physics_v2.asds_deck_half_y_m - 1.5
            feet_on_pad = True
            v_pad_norm_max = 0.0
            v_pad_tan_max = 0.0
            for ux, uy in LEG_UNIT_DIRS:
                r_f_b = np.array(
                    [ux * gear.half_span_m, uy * gear.half_span_m, gear.foot_station_m - cg]
                )
                p_f = p_com + r_wb @ r_f_b
                v_f = v_com + r_wb @ np.cross(om_b, r_f_b)
                v_df = v_deck + np.cross(om_deck, p_f - p_deck)
                v_rel = v_f - v_df
                vn = -float(v_rel @ n_deck)
                vt = float(np.linalg.norm(v_rel - float(v_rel @ n_deck) * n_deck))
                v_pad_norm_max = max(v_pad_norm_max, max(0.0, vn))
                v_pad_tan_max = max(v_pad_tan_max, vt)
                fp_loc = r_deck.T @ (p_f - p_deck)
                if abs(float(fp_loc[0])) > hx_guard or abs(float(fp_loc[1])) > hy_guard:
                    feet_on_pad = False
            foot_v_vert_max = v_pad_norm_max
            foot_v_horiz_max = v_pad_tan_max
            tilt_pad_deg = degrees(acos(max(-1.0, min(1.0, float(r_wb[:, 2] @ n_deck)))))
            tilt_deg = tilt_pad_deg
            om_rel_b = om_b - r_wb.T @ om_deck
            rate_deg_s = degrees(float(np.linalg.norm(om_rel_b)))
            criteria = {
                "position": pos_err <= lim.max_position_error_m,
                "vertical_foot_speed": foot_v_vert_max <= lim.max_vertical_foot_speed_m_s,
                "horizontal_foot_speed": foot_v_horiz_max <= lim.max_horizontal_contact_speed_m_s,
                "tilt": tilt_deg <= lim.max_contact_tilt_deg,
                "angular_rate": rate_deg_s <= lim.max_contact_rate_deg_s,
                "main_propellant": self.main_prop_kg > 0.0,
                "rcs_propellant": self.rcs_prop_kg >= 0.0,
                "gear_deployed": self.gear_extension >= 0.99,
                "feet_on_pad": feet_on_pad and (not self._last_contact.ocean_ground_contact),
            }
        elif self.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT":
            criteria = {
                "vertical_foot_speed": foot_v_vert_max <= lim.max_vertical_foot_speed_m_s,
                "horizontal_foot_speed": foot_v_horiz_max <= 0.8,
                "tilt": tilt_deg <= 5.0,
                "angular_rate": rate_deg_s <= 2.0,
                "main_propellant": self.main_prop_kg > 0.0,
                "rcs_propellant": self.rcs_prop_kg >= 0.0,
                "gear_deployed": self.gear_extension >= 0.99,
            }
        else:
            criteria = {
                "position": pos_err <= lim.max_position_error_m,
                "vertical_foot_speed": foot_v_vert_max <= lim.max_vertical_foot_speed_m_s,
                "horizontal_foot_speed": foot_v_horiz_max <= lim.max_horizontal_contact_speed_m_s,
                "tilt": tilt_deg <= lim.max_contact_tilt_deg,
                "angular_rate": rate_deg_s <= lim.max_contact_rate_deg_s,
                "main_propellant": self.main_prop_kg > 0.0,
                "rcs_propellant": self.rcs_prop_kg >= 0.0,
                "gear_deployed": self.gear_extension >= 0.99,
                "feet_on_pad": feet_on_pad,
            }
        self.first_contact_record = {
            "time_s": self.time_s,
            "pos_xy_m": (float(p_com[0]), float(p_com[1])),
            "position_error_m": pos_err,
            "vertical_foot_speed_m_s": foot_v_vert_max,
            "horizontal_foot_speed_m_s": foot_v_horiz_max,
            "pad_normal_speed_m_s": v_pad_norm_max,
            "pad_tangent_speed_m_s": v_pad_tan_max,
            "tilt_deg": tilt_deg,
            "tilt_pad_deg": tilt_pad_deg,
            "contact_rate_deg_s": rate_deg_s,
            "criteria": criteria,
        }

    def step(
        self,
        command: ActuatorCommand3D,
        duration_s: float,
        *,
        inner_controller: Any | None = None,
    ) -> None:
        """Advance the 6DOF MuJoCo plant by one control interval `duration_s` (typically 0.02 s)."""
        if self.done:
            return
        self.action_queue.append(command)
        cmd = self.action_queue[0]
        self.phase = cmd.phase
        if cmd.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT":
            self.mission_mode = "DOWNRANGE_SPLASHDOWN_ABORT"
        elif cmd.mission_mode == "ASDS" and self.mission_mode != "DOWNRANGE_SPLASHDOWN_ABORT":
            self.mission_mode = "ASDS"
        self.fdir_state = cmd.fdir_state

        # v3.2.0 Launchpad Hold-Down Clamps & Pad Abort Gate
        if self.hold_down_clamped:
            if cmd.pad_abort_commanded:
                self.pad_abort_triggered = True
            elif cmd.release_hold_down:
                self.hold_down_clamped = False

        # Enforce engine restart readiness, ignition delay (0.2 s), and max 3 restarts
        prop = self.vehicle.propulsion
        req_thr = prop.quantize_throttle(cmd.throttle_cmd, cmd.active_engines)
        if self.touchdown_time_s is not None or self.pad_abort_triggered:
            req_thr = 0.0
            cmd_engines = 0
        else:
            cmd_engines = cmd.active_engines if req_thr > 0.0 else 0

        if req_thr > 0.0 and self.main_prop_kg > 0.0:
            if not self._engine_lit_before:
                self._engine_lit_before = True
                self.active_engines = cmd_engines
            elif self.active_engines == 0:
                if not self._ignition_requested and self.restarts_used < prop.max_restarts:
                    fr_chk = feed_rates(
                        self.main_prop_kg,
                        0.0,
                        0.0,
                        self.feed_state,
                        self.feed_settings,
                        gas_temperature_k_override=(
                            self._cryo_thermo.ullage_temp_k
                            if self.vehicle.use_v50_full_thermo_tvc
                            else None
                        ),
                    )
                    if ignition_ready(
                        self.feed_state, fr_chk.tank_pressure_pa, self.ignition_settings
                    ):
                        self._ignition_requested = True
                        self._ignition_ready_s = self.time_s + self.ignition_settings.delay_s
                if self._ignition_requested and self.time_s >= self._ignition_ready_s - 1e-9:
                    self.restarts_used += 1
                    if self.vehicle.use_v50_full_thermo_tvc and (
                        not self.config.gnc_v2.use_v65_thermo_prop
                    ):
                        bleed_kg = min(14.0, max(0.0, self.main_prop_kg - 10.0))
                        self.main_prop_kg -= bleed_kg
                        if self.vehicle.use_v60_core_physics and self.physics_v2.dual_tank_slosh:
                            dm_l = min(
                                self._m_lox_kg,
                                bleed_kg * self.physics_v2.dual_tank_geometry.lox_mass_fraction,
                            )
                            dm_c = min(self._m_ch4_kg, max(0.0, bleed_kg - dm_l))
                            self._m_lox_kg = max(0.0, self._m_lox_kg - dm_l)
                            self._m_ch4_kg = max(0.0, self._m_ch4_kg - dm_c)
                            self.main_prop_kg = self._m_lox_kg + self._m_ch4_kg
                        self.total_chilldown_bleed_kg += bleed_kg
                        if self.feed_state.buffer_kg > self.main_prop_kg:
                            self.feed_state = FeedState(
                                buffer_kg=self.main_prop_kg,
                                acquisition=self.feed_state.acquisition,
                                tank_gas_kg=self.feed_state.tank_gas_kg,
                                bottle_gas_kg=self.feed_state.bottle_gas_kg,
                            )
                    self.active_engines = cmd_engines
                    self._ignition_requested = False
                    self._ignition_ready_s = float("inf")
                else:
                    req_thr = 0.0
            else:
                self.active_engines = cmd_engines
        else:
            self.active_engines = 0
            self._ignition_requested = False
            self._ignition_ready_s = float("inf")
            req_thr = 0.0

        # Choose integration dt: 0.002 s in landing contact zone (h < 25 m), else 0.01 s
        p_c0, _, _, _ = self.body.get_com_state()
        pv2 = self.physics_v2
        z_zone_off = (
            (pv2.asds_deck_mean_z_m + 5.0)
            if pv2.asds_enabled
            else ((pv2.chopstick_rail_height_m + 10.0) if pv2.chopstick_catch_enabled else 0.0)
        )
        in_contact_zone = (not self.upper_attached) and (float(p_c0[2]) < 35.0 + z_zone_off)
        gear_strut_thr = 0.999 if self.vehicle.use_v43_hoverslam_sep else 0.85
        struts_on = (
            (not self.upper_attached)
            and (self.gear_extension >= gear_strut_thr)
            and (float(p_c0[2]) < 45.0 + z_zone_off)
        )
        block2_gear_on = (pv2.use_crush_core_gear or pv2.use_hydraulic_lockout) and struts_on
        sub_dt = (
            self.config.contact_dt_s
            if (in_contact_zone or block2_gear_on)
            else self.config.integration_dt_s
        )
        if self.config.gnc_v2.use_3rate_avionics and sub_dt > 0.005:
            # v8.2 T2.4: 5 ms plant sub-step (4x per 20 ms): exact 200 Hz inner loop (zero jitter)
            # + exact {2,3,2,3} = 10x 500 Hz IMU/flex accumulator
            sub_dt = 0.005
        n_sub = max(1, int(round(duration_s / sub_dt)))
        dt = duration_s / n_sub
        if self.config.gnc_v2.use_v65_numerical_hardening:
            self.body.set_contact_solver_guard(in_contact_zone and block2_gear_on, dt)
        # v8.2 T1.4 + T2.1A: Pure 6-DOF MuJoCo free-flight mjModel above 100 m with gear stowed
        # (gated on use_3rate_avionics so legacy v1-v6.0 regression tests stay bit-exact)
        use_ff = (
            self.config.gnc_v2.use_3rate_avionics
            and (not self.on_pad)
            and (not in_contact_zone)
            and (float(p_c0[2]) > 100.0)
            and (self.gear_extension <= 0.0)
            and (not struts_on)
            and (not pv2.chopstick_catch_enabled)
        )
        self.body.set_freeflight_mode(use_ff)
        self.body.set_contact_enabled(
            self.on_pad
            or in_contact_zone
            or (float(p_c0[2]) <= 100.0)
            or pv2.chopstick_catch_enabled
        )

        # Dynamic mass/COM/3-axis inertia update via scratch MjData (50 Hz in v6.0, 10 Hz legacy)
        dist = self.scenario.disturbances
        if (
            self.vehicle.use_v60_core_physics
            or self.time_s >= self._last_mass_update_s + 0.10 - 1e-9
            or struts_on != self._last_struts_on
            or (0.0 < self.gear_extension < 1.0)
        ):
            mp = self.body.update_mass_properties(
                self._total_mass(),
                self.gear_extension,
                upper_attached=self.upper_attached,
                airframe_mass_offset_kg=self.airframe_mass_offset_kg,
                inertia_scale=dist.inertia_scale,
                inertia_roll_scale=dist.inertia_roll_scale,
                dual_tank=pv2.dual_tank_slosh,
                rcs_propellant_kg=self.rcs_prop_kg if pv2.dual_tank_slosh else None,
                dual_tank_geom=pv2.dual_tank_geometry if pv2.dual_tank_slosh else None,
                struts_active=struts_on,
                m_lox_override_kg=(
                    self._m_lox_kg
                    if (self.vehicle.use_v60_core_physics and pv2.dual_tank_slosh)
                    else None
                ),
                m_ch4_override_kg=(
                    self._m_ch4_kg
                    if (self.vehicle.use_v60_core_physics and pv2.dual_tank_slosh)
                    else None
                ),
            )
            self._last_mass_update_s = self.time_s
            self._last_struts_on = struts_on
            if pv2.flex_body:
                self._cached_flex_props = compute_flex_modal_properties(
                    total_mass_kg=self._total_mass(),
                    main_propellant_kg=self.main_prop_kg,
                    rcs_propellant_kg=self.rcs_prop_kg,
                    gear_extension=self.gear_extension,
                    upper_attached=self.upper_attached,
                    vehicle=self.vehicle,
                    settings=self.flex_settings,
                    dual_tank_geom=pv2.dual_tank_geometry,
                )
        else:
            mp = self.body.current_mass_props

        f_rate = radians(self.vehicle.fins.deflection_rate_deg_s)
        f_tau = self.vehicle.fins.actuator_time_constant_s
        f_lim = radians(self.vehicle.fins.deflection_limit_deg)
        g_rate = radians(prop.gimbal_rate_deg_s)
        g_tau = prop.gimbal_tau_s
        g_lim = radians(prop.gimbal_limit_deg)

        last_ft = None
        inner_acc_s = 0.0
        imu_flex_acc_s = 0.0
        for sub_i in range(n_sub):
            if self.config.gnc_v2.use_3rate_avionics:
                imu_flex_acc_s += dt
                n_500hz = max(1, int(floor((imu_flex_acc_s + 1e-9) / 0.002)))
                imu_flex_acc_s -= 0.002 * n_500hz
                n_flex_override: int | None = n_500hz
            else:
                n_500hz = max(1, int(round(dt / 0.002)))
                n_flex_override = None
            # B14: 200 Hz inner attitude loop sub-tick using strictly causal IMU angular rate
            if self.config.gnc_v2.use_3rate_avionics and inner_controller is not None and sub_i > 0:
                inner_acc_s += dt
                if inner_acc_s >= 0.005 - 1e-9:
                    inner_acc_s -= 0.005
                    if self.sensors_v2 is not None:
                        om_imu_200 = (
                            float(self.sensors_v2._last_gyro_aa[0]),
                            float(self.sensors_v2._last_gyro_aa[1]),
                            float(self.sensors_v2._last_gyro_aa[2]),
                        )
                    else:
                        _, _, _, om_tmp = self.body.get_com_state()
                        om_imu_200 = (float(om_tmp[0]), float(om_tmp[1]), float(om_tmp[2]))
                    cmd = inner_controller.step_inner_attitude_200hz(om_imu_200, 0.005, cmd)

            # 1. Update actuator first-order + rate-limited states (or 7-engine fault cluster)
            for i in range(2):
                dg = cmd.gimbal_rad[i] - self.gimbal[i]
                step_g = max(-g_rate * dt, min(g_rate * dt, dg * (1.0 - exp(-dt / g_tau))))
                self.gimbal[i] = max(-g_lim, min(g_lim, self.gimbal[i] + step_g))
            g_mag = hypot(self.gimbal[0], self.gimbal[1])
            if g_mag > g_lim and g_mag > 1e-12:
                self.gimbal[0] *= g_lim / g_mag
                self.gimbal[1] *= g_lim / g_mag

            if self.fault_model is not None:
                self.fin_deflection = self.fault_model.apply_fin_jam_dynamics(
                    time_s=self.time_s,
                    dt_s=dt,
                    phase=self.phase,
                    fin_deflection=self.fin_deflection,
                    cmd_fin_deflection_rad=cmd.fin_deflection_rad,
                    fin_rate_rad_s=f_rate,
                    fin_tau_s=f_tau,
                    fin_limit_rad=f_lim,
                    dynamic_pressure_pa=self._last_ft_q_pa,
                )
            else:
                self.engine_throttle += (req_thr - self.engine_throttle) * (
                    1.0 - exp(-dt / self.engine_tau_s)
                )
                if self.main_prop_kg <= 0.0 or self.touchdown_time_s is not None:
                    self.engine_throttle = 0.0
                for i in range(4):
                    df = cmd.fin_deflection_rad[i] - self.fin_deflection[i]
                    step_f = max(-f_rate * dt, min(f_rate * dt, df * (1.0 - exp(-dt / f_tau))))
                    self.fin_deflection[i] = max(
                        -f_lim, min(f_lim, self.fin_deflection[i] + step_f)
                    )

            if cmd.deploy_fins and not self.upper_attached:
                self.fin_extension = min(
                    1.0, self.fin_extension + dt / self.vehicle.fins.deployment_time_s
                )
            elif not cmd.deploy_fins and self.fin_extension > 0.0:
                self.fin_extension = max(
                    0.0, self.fin_extension - dt / self.vehicle.fins.retraction_time_s
                )
            if cmd.deploy_gear and (not self.upper_attached) and (not pv2.gear_deploy_fail):
                self.gear_extension = min(
                    1.0, self.gear_extension + dt / self.vehicle.landing_gear.deployment_time_s
                )

            self.body.sync_kinematic_fins(
                (
                    self.fin_deflection[0],
                    self.fin_deflection[1],
                    self.fin_deflection[2],
                    self.fin_deflection[3],
                )
            )

            # 2. Evaluate 3D external forces, feed limiting, slosh, flex, Dryden, and sensors_v2
            p_com, v_com, q_wxyz, om_b = self.body.get_com_state()
            r_wb = quat_to_rotmat(q_wxyz)
            tot_m = self._total_mass()
            if pv2.sloped_pad:
                self.body.update_ground_surface(
                    upper_attached=self.upper_attached,
                    pos_xy_m=(float(p_com[0]), float(p_com[1])),
                )
            t_k_cur, p_pa, rho_cur = self.atmo_lut.at(float(p_com[2]))
            if pv2.dual_tank_slosh:
                b_off = dual_slosh_body_offset_3d(
                    tot_m, self.main_prop_kg, self.dual_slosh_state, self.dual_slosh_settings
                )
            else:
                b_off = slosh_body_offset_3d(
                    tot_m, self.main_prop_kg, self.slosh_state, self.slosh_settings
                )

            cluster_asym_tau = (0.0, 0.0, 0.0)
            cluster_side_f_b = (0.0, 0.0, 0.0)
            cluster_side_tau = (0.0, 0.0, 0.0)
            if self.fault_model is not None:
                cl_out = self.fault_model.step_cluster(
                    time_s=self.time_s,
                    dt_s=dt,
                    phase=self.phase,
                    req_total_throttle=req_thr,
                    active_engines=self.active_engines,
                    engine_mask_7=cmd.engine_mask_7,
                    engine_throttles_cmd_7=cmd.engine_throttles_7,
                    engine_tau_s=self.engine_tau_s,
                    ambient_pressure_pa=p_pa,
                    cg_station_m=mp.cg_station_m,
                    gimbal_rad=(self.gimbal[0], self.gimbal[1]),
                    thrust_scale=dist.thrust_scale,
                    delivered_ratio=1.0,
                    main_prop_kg=self.main_prop_kg,
                    touchdown_detected=self.touchdown_time_s is not None,
                    body_offset_body_m=b_off,
                    use_v65_thermo_prop=self.config.gnc_v2.use_v65_thermo_prop,
                )
                self.engine_throttle = cl_out.total_throttle_equiv
                self._last_engine_throttles_7 = cl_out.engine_throttles_7
                self._last_chamber_ratios_7 = cl_out.chamber_pressure_ratios_7
                cluster_asym_tau = cl_out.asymmetric_torque_body_nm
                cluster_side_f_b = cl_out.side_load_force_body_n
                cluster_side_tau = cl_out.side_load_torque_body_nm

            _, dem_flow = compute_engine_thrust_3d(
                self.engine_throttle, p_pa, self.vehicle, thrust_scale=dist.thrust_scale
            )
            ax_proper = float(self._last_accel_body[2])
            fr = feed_rates(
                self.main_prop_kg,
                dem_flow,
                ax_proper,
                self.feed_state,
                self.feed_settings,
                gas_temperature_k_override=(
                    self._cryo_thermo.ullage_temp_k
                    if self.vehicle.use_v50_full_thermo_tvc
                    else None
                ),
            )
            if not fr.inventory_valid:
                self.feed_inventory_ok = False
            delivered_ratio = fr.delivered_flow_kg_s / dem_flow if dem_flow > 1e-6 else 1.0
            if self.fault_model is not None and delivered_ratio < 1.0:
                cluster_asym_tau = tuple(v * delivered_ratio for v in cluster_asym_tau)  # type: ignore[assignment]
                self._last_chamber_ratios_7 = tuple(
                    v * delivered_ratio for v in self._last_chamber_ratios_7
                )  # type: ignore[assignment]

            td_rcs_lim_s = (
                4.75 if (self.asds_wave is not None and cmd.mission_mode == "ASDS") else 3.5
            )
            td_rcs_ok = (
                pv2.any_enabled()
                and self.touchdown_time_s is not None
                and (self.time_s - self.touchdown_time_s) <= td_rcs_lim_s
            )
            rcs_cmd = (
                cmd.rcs_torque_nm
                if (self.rcs_prop_kg > 0.0 and (self.touchdown_time_s is None or td_rcs_ok))
                else (0.0, 0.0, 0.0)
            )
            if self.vehicle.use_v50_full_thermo_tvc:
                rcs_cmd = self._rcs_pwm.step(
                    dt_s=dt,
                    cmd_nm=(float(rcs_cmd[0]), float(rcs_cmd[1]), float(rcs_cmd[2])),
                    sub_i=sub_i,
                    n_sub=n_sub,
                    rcs_prop_kg=self.rcs_prop_kg,
                    in_landing_burn=(self.phase == "landing_burn"),
                )
                self.peak_rcs_xy_nm = self._rcs_pwm.peak_xy_nm
                self.peak_landing_rcs_xy_nm = self._rcs_pwm.peak_landing_xy_nm
                self.rcs_pwm_pulse_count = self._rcs_pwm.pulse_count
            self._last_applied_rcs_nm = (float(rcs_cmd[0]), float(rcs_cmd[1]), float(rcs_cmd[2]))

            extra_wind = (0.0, 0.0, 0.0)
            if pv2.use_v70_global_env:
                wx_sp, wy_sp, wz_sp = self.wind_lut.at_spatial(
                    (float(p_com[0]), float(p_com[1]), float(p_com[2])), self.time_s
                )
                wx_b, wy_b, wz_b = self.wind_lut.at(float(p_com[2]), self.time_s)
                ex_x, ex_y, ex_z = wx_sp - wx_b, wy_sp - wy_b, wz_sp - wz_b
                if self.dryden_turbulence is not None:
                    dvx0 = float(v_com[0]) - wx_sp
                    dvy0 = float(v_com[1]) - wy_sp
                    dvz0 = float(v_com[2]) - wz_sp
                    v_air0 = sqrt(dvx0 * dvx0 + dvy0 * dvy0 + dvz0 * dvz0)
                    dg = self.dryden_turbulence.step(
                        altitude_m=float(p_com[2]),
                        airspeed_m_s=v_air0,
                        dt_s=dt,
                        vel_rel_enu_m_s=(dvx0, dvy0, dvz0),
                    )
                    ex_x += dg[0]
                    ex_y += dg[1]
                    ex_z += dg[2]
                extra_wind = (ex_x, ex_y, ex_z)
            elif self.dryden_turbulence is not None:
                wx0, wy0, wz0 = self.wind_lut.at(float(p_com[2]), self.time_s)
                dvx0 = float(v_com[0]) - wx0
                dvy0 = float(v_com[1]) - wy0
                dvz0 = float(v_com[2]) - wz0
                v_air0 = sqrt(dvx0 * dvx0 + dvy0 * dvy0 + dvz0 * dvz0)
                extra_wind = self.dryden_turbulence.step(
                    altitude_m=float(p_com[2]), airspeed_m_s=v_air0, dt_s=dt
                )

            srp_drag_mult = 1.0
            srp_cp_shift = 0.0
            srp_buffet_tau = (0.0, 0.0, 0.0)
            if pv2.srp_interference and (not self.upper_attached) and self.engine_throttle > 1e-6:
                t_k_s, p_pa_s, rho_s = self.atmo_lut.at(float(p_com[2]))
                wx_s, wy_s, wz_s = self.wind_lut.at(float(p_com[2]), self.time_s)
                wx_s += extra_wind[0]
                wy_s += extra_wind[1]
                wz_s += extra_wind[2]
                v_rel_s = np.array(
                    [float(v_com[0]) - wx_s, float(v_com[1]) - wy_s, float(v_com[2]) - wz_s],
                    dtype=np.float64,
                )
                spd_s = float(np.linalg.norm(v_rel_s))
                if spd_s > 1.0:
                    q_s = 0.5 * rho_s * spd_s * spd_s
                    mach_s = spd_s / np.sqrt(1.4 * R_AIR * t_k_s)
                    vz_b_s = float((r_wb.T @ v_rel_s)[2])
                    t_est_s, _ = compute_engine_thrust_3d(
                        self.engine_throttle,
                        p_pa_s,
                        self.vehicle,
                        thrust_scale=dist.thrust_scale,
                        active_engines=self.active_engines,
                    )
                    srp_eff = compute_srp_effects(
                        mach=float(mach_s),
                        v_air_zb_m_s=vz_b_s,
                        thrust_n=t_est_s * delivered_ratio,
                        dynamic_pressure_pa=q_s,
                        body_radius_m=self.vehicle.geometry.body_radius_m,
                        dt_s=dt,
                        upper_attached=self.upper_attached,
                        settings=self.srp_settings,
                        buffet_filter=self.srp_buffet_filter,
                    )
                    srp_drag_mult = srp_eff.drag_multiplier
                    srp_cp_shift = srp_eff.delta_z_cp_m
                    srp_buffet_tau = srp_eff.buffet_torque_body_nm
                    self.peak_srp_drag_reduction = max(
                        self.peak_srp_drag_reduction, 1.0 - srp_drag_mult
                    )

            ullage_thr_now = 0.0
            ullage_thrust_mult = 1.0
            ullage_flow_kg_s = 0.0
            if pv2.ullage_enabled:
                if (
                    (not self.upper_attached)
                    and (self.touchdown_time_s is None)
                    and self.rcs_prop_kg > 0.0
                ):
                    ullage_thr_now = max(0.0, min(5_000.0, float(cmd.ullage_thrust_n)))
                a_settle_in = max(float(self._last_accel_body[2]), ullage_thr_now / max(tot_m, 1.0))
                _, ullage_thrust_mult, _ = self._ullage_state.step(
                    dt_s=dt,
                    axial_nongrav_accel_m_s2=a_settle_in,
                    throttle_cmd=self.engine_throttle,
                    q_pa=self._last_ft_q_pa,
                    on_pad=self.on_pad,
                    ullage_thrust_n=ullage_thr_now,
                )
                self.ullage_burns_completed = self._ullage_state.ullage_burns_completed
                self.ullage_vapor_ingestion_events = self._ullage_state.vapor_ingestion_events
                if ullage_thr_now > 0.0:
                    ullage_flow_kg_s = ullage_thr_now / (self.vehicle.propulsion.rcs_isp_s * G0)

            transonic_cp_shift = 0.0
            transonic_buffet_tau = (0.0, 0.0, 0.0)
            if pv2.transonic_cp_jump_enabled and (not self.on_pad):
                wx_tr, wy_tr, wz_tr = self.wind_lut.at(float(p_com[2]), self.time_s)
                dvx_tr = float(v_com[0]) - (wx_tr + extra_wind[0])
                dvy_tr = float(v_com[1]) - (wy_tr + extra_wind[1])
                dvz_tr = float(v_com[2]) - (wz_tr + extra_wind[2])
                spd_tr = sqrt(dvx_tr * dvx_tr + dvy_tr * dvy_tr + dvz_tr * dvz_tr)
                if spd_tr > 1.0:
                    q_tr = 0.5 * rho_cur * spd_tr * spd_tr
                    mach_tr = spd_tr / sqrt(1.4 * R_AIR * t_k_cur)
                    transonic_cp_shift = compute_transonic_cp_shift_m(
                        mach_tr, pv2.transonic_cp_shift_m, self.upper_attached
                    )
                    transonic_buffet_tau = compute_transonic_buffet_torque_nm(
                        mach_tr,
                        q_tr,
                        self.vehicle.geometry.body_radius_m,
                        self.vehicle.geometry.body_length_m,
                        self.time_s,
                        pv2.transonic_cp_shift_m,
                    )

            pu_mult = (
                (0.0 if self._single_prop_dryout else self._pu_cstar_eff)
                if (self.vehicle.use_v60_core_physics and pv2.dual_tank_slosh)
                else 1.0
            )
            delivered_ratio_eff = delivered_ratio * ullage_thrust_mult * pu_mult
            ft = compute_forces_and_torques_3d(
                altitude_m=float(p_com[2]),
                vel_enu_m_s=v_com,
                quat_wxyz=q_wxyz,
                omega_body_rad_s=om_b,
                cg_station_m=mp.cg_station_m,
                throttle_actual=self.engine_throttle,
                gimbal_rad=(self.gimbal[0], self.gimbal[1]),
                rcs_torque_body_nm=rcs_cmd,
                fin_deflection_rad=(
                    self.fin_deflection[0],
                    self.fin_deflection[1],
                    self.fin_deflection[2],
                    self.fin_deflection[3],
                ),
                fin_extension=self.fin_extension,
                atmo_lut=self.atmo_lut,
                wind_lut=self.wind_lut,
                time_s=self.time_s,
                vehicle=self.vehicle,
                upper_attached=self.upper_attached,
                thrust_scale=dist.thrust_scale,
                drag_scale=dist.drag_scale,
                delivered_ratio=delivered_ratio_eff,
                body_offset_body_m=b_off,
                axial_drag_multiplier=srp_drag_mult,
                cp_shift_m=srp_cp_shift + transonic_cp_shift,
                extra_wind_enu_m_s=extra_wind,
                active_engines=self.active_engines,
            )
            last_ft = ft
            self._last_ft_q_pa = ft.dynamic_pressure_pa
            self._last_ft_heat_w_m2 = ft.heat_flux_w_m2
            self._last_ft_thrust_n = ft.thrust_n

            # Optional external 3D roll disturbance pulse + SRP buffeting + 7-eng asym/side-load
            tau_b = np.asarray(ft.torque_body_nm, dtype=np.float64)
            if cluster_asym_tau != (0.0, 0.0, 0.0):
                tau_b = tau_b + np.asarray(cluster_asym_tau, dtype=np.float64)
            if cluster_side_tau != (0.0, 0.0, 0.0):
                tau_b = tau_b + np.asarray(cluster_side_tau, dtype=np.float64)
            if srp_buffet_tau != (0.0, 0.0, 0.0):
                tau_b = tau_b + np.asarray(srp_buffet_tau, dtype=np.float64)
            if transonic_buffet_tau != (0.0, 0.0, 0.0):
                tau_b = tau_b + np.asarray(transonic_buffet_tau, dtype=np.float64)
            if (
                dist.roll_disturbance_torque_nm != 0.0
                and dist.roll_disturbance_start_s
                <= self.time_s
                <= dist.roll_disturbance_start_s + dist.roll_disturbance_duration_s
            ):
                t_in = self.time_s - dist.roll_disturbance_start_s
                t_left = dist.roll_disturbance_duration_s - t_in
                u_env = max(0.0, min(1.0, min(t_in, t_left) / 0.5))
                env = u_env * u_env * (3.0 - 2.0 * u_env)
                tau_b[2] += dist.roll_disturbance_torque_nm * env

            f_w_ext = np.asarray(ft.force_world_n, dtype=np.float64)
            iop_f_b = np.zeros(3, dtype=np.float64)
            iop_tau_b = (0.0, 0.0, 0.0)
            sum_f_b = np.zeros(3, dtype=np.float64)
            sum_tau_b = (0.0, 0.0, 0.0)
            h_noz_cur = 100.0
            rho_ratio_ge = 1.0
            if self.vehicle.use_v50_full_thermo_tvc:
                z_surf_ge = 0.0
                if (
                    pv2.asds_enabled
                    and self.asds_wave is not None
                    and (not self.upper_attached)
                    and float(p_com[2]) < 40.0 + z_zone_off
                ):
                    z_surf_ge = float(self.asds_wave.evaluate(self.time_s).pos_enu_m[2])
                h_noz_cur = max(
                    0.0,
                    float(p_com[2])
                    - z_surf_ge
                    - (mp.cg_station_m - self.vehicle.geometry.nozzle_station_m),
                )
                rho_ratio_ge = compute_ground_hotgas_density_ratio(
                    h_noz_m=h_noz_cur,
                    throttle=self.engine_throttle,
                    t_amb_k=t_k_cur,
                    upper_attached=self.upper_attached,
                )
                if rho_ratio_ge < self.min_ground_rho_ratio:
                    self.min_ground_rho_ratio = rho_ratio_ge
                if rho_ratio_ge < 1.0 - 1e-9:
                    f_w_ext = f_w_ext + np.asarray(ft.aero_force_world_n, dtype=np.float64) * (
                        rho_ratio_ge - 1.0
                    )
                if (
                    self.upper_attached
                    and (not self.hold_down_clamped)
                    and (self._plant_liftoff_time_s is not None)
                ):
                    f_iop_w, tau_iop_b, iop_mag = compute_liftoff_iop_3d(
                        t_since_liftoff_s=self.time_s - self._plant_liftoff_time_s,
                        h_base_m=max(0.0, float(p_com[2]) - mp.cg_station_m),
                        throttle=self.engine_throttle,
                        cg_station_m=mp.cg_station_m,
                        nozzle_station_m=self.vehicle.geometry.nozzle_station_m,
                        rot_wb=r_wb,
                        upper_attached=self.upper_attached,
                        hold_down_clamped=self.hold_down_clamped,
                    )
                    if iop_mag > 0.0:
                        f_iop_arr = np.asarray(f_iop_w, dtype=np.float64)
                        f_w_ext = f_w_ext + f_iop_arr
                        tau_b = tau_b + np.asarray(tau_iop_b, dtype=np.float64)
                        iop_f_b = r_wb.T @ f_iop_arr
                        iop_tau_b = tau_iop_b
                        if iop_mag > self.peak_iop_force_n:
                            self.peak_iop_force_n = iop_mag
                f_sum_w, tau_sum_b, sum_mag = compute_summerfield_sideload_3d(
                    time_s=self.time_s,
                    p_amb_pa=p_pa,
                    thrust_n=ft.thrust_n,
                    throttle=self.engine_throttle,
                    active_engines=self.active_engines,
                    cg_station_m=mp.cg_station_m,
                    nozzle_station_m=self.vehicle.geometry.nozzle_station_m,
                    rot_wb=r_wb,
                )
                if sum_mag > 0.0:
                    f_sum_arr = np.asarray(f_sum_w, dtype=np.float64)
                    f_w_ext = f_w_ext + f_sum_arr
                    tau_b = tau_b + np.asarray(tau_sum_b, dtype=np.float64)
                    sum_f_b = r_wb.T @ f_sum_arr
                    sum_tau_b = tau_sum_b
                    if sum_mag > self.peak_summerfield_sideload_n:
                        self.peak_summerfield_sideload_n = sum_mag
            if (
                self.vehicle.use_v50_full_thermo_tvc
                and (not self.upper_attached)
                and self.gear_extension > 0.005
            ):
                wx_lg, wy_lg, wz_lg = self.wind_lut.at(float(p_com[2]), self.time_s)
                v_air_lg = (
                    float(v_com[0]) - (wx_lg + extra_wind[0]),
                    float(v_com[1]) - (wy_lg + extra_wind[1]),
                    float(v_com[2]) - (wz_lg + extra_wind[2]),
                )
                f_leg_w, tau_leg_b, leg_drag_n = compute_leg_deploy_aero_3d(
                    vel_air_enu_m_s=v_air_lg,
                    rot_wb=r_wb,
                    rho_kg_m3=rho_cur * rho_ratio_ge,
                    gear_extension=self.gear_extension,
                    cg_station_m=mp.cg_station_m,
                    upper_attached=self.upper_attached,
                )
                if leg_drag_n > 0.0:
                    f_w_ext = f_w_ext + np.asarray(f_leg_w, dtype=np.float64)
                    tau_b = tau_b + np.asarray(tau_leg_b, dtype=np.float64)
                    if leg_drag_n > self.peak_leg_aero_drag_n:
                        self.peak_leg_aero_drag_n = leg_drag_n
            if cluster_side_f_b != (0.0, 0.0, 0.0):
                f_w_ext = f_w_ext + r_wb @ np.asarray(cluster_side_f_b, dtype=np.float64)
            if ullage_thr_now > 0.0:
                f_w_ext = f_w_ext + r_wb @ np.array([0.0, 0.0, ullage_thr_now], dtype=np.float64)
            s2_q_now = 0.0
            if (not self.upper_attached) and self._stage2_plume_state.active:
                us = self.vehicle.upper_stage
                f_s2_w, tau_s2_b = step_stage2_plume_impingement_3d(
                    self._stage2_plume_state,
                    dt_s=dt,
                    booster_pos_com_enu_m=p_com,
                    booster_rot_wb=r_wb,
                    booster_cg_station_m=mp.cg_station_m,
                    body_length_m=self.vehicle.geometry.body_length_m,
                    body_radius_m=self.vehicle.geometry.body_radius_m,
                    ignition_coast_s=us.ignition_coast_s,
                    vacuum_thrust_n=us.vacuum_thrust_n,
                    vacuum_isp_s=us.vacuum_isp_s,
                    dry_mass_kg=us.dry_mass_kg,
                    payload_mass_kg=us.payload_mass_kg,
                    fairing_mass_kg=us.fairing_mass_kg,
                    fairing_jettison_alt_m=us.fairing_jettison_alt_m,
                    latitude_deg=self.scenario.atmosphere.latitude_deg,
                    use_wgs84_j2=pv2.earth_wgs84_j2,
                    use_v50_peg=self.vehicle.use_v50_full_thermo_tvc,
                )
                if f_s2_w != (0.0, 0.0, 0.0):
                    f_w_ext = f_w_ext + np.asarray(f_s2_w, dtype=np.float64)
                    tau_b = tau_b + np.asarray(tau_s2_b, dtype=np.float64)
                if self._stage2_plume_state.has_clearance_at_ign:
                    self.sep_clearance_at_s2_ignition_m = (
                        self._stage2_plume_state.clearance_at_ignition_m
                    )
                self.peak_stage2_plume_force_n = self._stage2_plume_state.peak_force_n
                s2_q_now = self._stage2_plume_state.last_heat_flux_w_m2
                self.peak_s2_plume_heat_w_m2 = self._stage2_plume_state.peak_heat_flux_w_m2
            if pv2.tps_thermal_enabled:
                if self.vehicle.use_v50_full_thermo_tvc:
                    fin_defl_max_rad = max(
                        abs(float(self.fin_deflection[0])),
                        abs(float(self.fin_deflection[1])),
                        abs(float(self.fin_deflection[2])),
                        abs(float(self.fin_deflection[3])),
                    )
                    if self.config.gnc_v2.use_v65_numerical_hardening and dt > 0.005 + 1e-9:
                        # L15.4: 2-substep midpoint thermal ODE refinement when dt > 5 ms
                        self._tps_5zone.step(
                            0.5 * dt,
                            ft.heat_flux_w_m2,
                            t_k_cur,
                            p_pa,
                            ft.dynamic_pressure_pa,
                            ft.mach,
                            self.engine_throttle,
                            self.upper_attached,
                            self.fin_extension,
                            h_noz_cur,
                            s2_q_now,
                            ft.total_alpha_deg,
                            fin_defl_max_rad,
                            self.active_engines,
                        )
                        _, hl_mj, fin_scale = self._tps_5zone.step(
                            0.5 * dt,
                            ft.heat_flux_w_m2,
                            t_k_cur,
                            p_pa,
                            ft.dynamic_pressure_pa,
                            ft.mach,
                            self.engine_throttle,
                            self.upper_attached,
                            self.fin_extension,
                            h_noz_cur,
                            s2_q_now,
                            ft.total_alpha_deg,
                            fin_defl_max_rad,
                            self.active_engines,
                        )
                    else:
                        _, hl_mj, fin_scale = self._tps_5zone.step(
                            dt,
                            ft.heat_flux_w_m2,
                            t_k_cur,
                            p_pa,
                            ft.dynamic_pressure_pa,
                            ft.mach,
                            self.engine_throttle,
                            self.upper_attached,
                            self.fin_extension,
                            h_noz_cur,
                            s2_q_now,
                            ft.total_alpha_deg,
                            fin_defl_max_rad,
                            self.active_engines,
                        )
                    self.peak_tps_temp_k = self._tps_5zone.peak_base_k
                    self.peak_tps_nozzle_k = self._tps_5zone.peak_nozzle_k
                    self.peak_tps_fin_le_k = self._tps_5zone.peak_fin_le_k
                    self.peak_tps_interstage_k = self._tps_5zone.peak_interstage_k
                    self.peak_tps_tank_wall_k = self._tps_5zone.peak_tank_wall_k
                else:
                    _, hl_mj, fin_scale = self._tps_model.step(
                        dt,
                        ft.heat_flux_w_m2,
                        t_k_cur,
                        ft.dynamic_pressure_pa,
                        ft.mach,
                        self.engine_throttle,
                        self.upper_attached,
                    )
                    self.peak_tps_temp_k = self._tps_model.peak_temp_k
                self.total_heat_load_mj_m2 = hl_mj
                fin_df = fin_scale - 1.0
                if abs(fin_df) > 1e-12:
                    f_w_ext = f_w_ext + np.asarray(ft.fin_force_world_n, dtype=np.float64) * fin_df
                    tau_b = tau_b + np.asarray(ft.fin_torque_body_nm, dtype=np.float64) * fin_df
            if self.vehicle.use_v50_full_thermo_tvc:
                if (not self.upper_attached) and ft.mach > 2.0:
                    f_plasma_hz, _, _ = compute_saha_plasma_freq_hz(ft.mach, t_k_cur, p_pa)
                    f_plasma_ghz = f_plasma_hz * 1e-9
                    if f_plasma_ghz > self.peak_plasma_freq_ghz:
                        self.peak_plasma_freq_ghz = f_plasma_ghz
                    self._last_saha_blackout = f_plasma_hz >= GPS_L1_FREQ_HZ
                else:
                    self._last_saha_blackout = False
            pogo_accel_axial = 0.0
            if pv2.pogo_enabled and (not self.on_pad or not self.hold_down_clamped):
                dt_pogo, a_pogo, _ = self._pogo_osc.step(
                    dt, ft.thrust_n, tot_m, self.engine_throttle, self.time_s
                )
                self.peak_pogo_g = self._pogo_osc.peak_pogo_g
                if abs(dt_pogo) > 1e-12:
                    f_w_ext = f_w_ext + r_wb @ np.array([0.0, 0.0, dt_pogo], dtype=np.float64)
                pogo_accel_axial = a_pogo
            ge_force_sub = 0.0
            if (
                pv2.ground_effect
                and (not self.upper_attached)
                and ft.thrust_n > 1.0
                and float(p_com[2]) < 35.0 + z_zone_off
            ):
                if pv2.asds_enabled and self.asds_wave is not None:
                    deck_ge = self.asds_wave.evaluate(self.time_s)
                    ge = compute_ground_effect_asds_3d(
                        pos_com_enu_m=p_com,
                        rot_wb=r_wb,
                        cg_station_m=mp.cg_station_m,
                        nozzle_station_m=self.vehicle.geometry.nozzle_station_m,
                        thrust_n=ft.thrust_n,
                        upper_attached=self.upper_attached,
                        deck_pos_enu_m=deck_ge.pos_enu_m,
                        deck_rot_wb=deck_ge.rot_wb,
                        deck_half_x_m=pv2.asds_deck_half_x_m,
                        deck_half_y_m=pv2.asds_deck_half_y_m,
                        settings=self.ground_effect_settings,
                    )
                else:
                    ge = compute_ground_effect_3d(
                        pos_com_enu_m=p_com,
                        rot_wb=r_wb,
                        cg_station_m=mp.cg_station_m,
                        nozzle_station_m=self.vehicle.geometry.nozzle_station_m,
                        thrust_n=ft.thrust_n,
                        upper_attached=self.upper_attached,
                        pad_normal_enu=self.body.pad_normal_enu,
                        settings=self.ground_effect_settings,
                    )
                if ge.cushion_force_n > 0.0:
                    f_w_ext = f_w_ext + np.asarray(ge.force_world_n, dtype=np.float64)
                    tau_b = tau_b + np.asarray(ge.torque_body_nm, dtype=np.float64)
                    ge_force_sub = float(ge.cushion_force_n)
                    self.peak_ground_effect_n = max(self.peak_ground_effect_n, ge.cushion_force_n)
            self._last_ge_force_n = ge_force_sub

            # Multi-rate 500 Hz NASA SP-8003 2-plane x 2-mode flexible-body dynamics (M2)
            flex_samples = None
            if pv2.flex_body and (not (self.on_pad and self.upper_attached)):
                if self._cached_flex_props is None:
                    self._cached_flex_props = compute_flex_modal_properties(
                        total_mass_kg=tot_m,
                        main_propellant_kg=self.main_prop_kg,
                        rcs_propellant_kg=self.rcs_prop_kg,
                        gear_extension=self.gear_extension,
                        upper_attached=self.upper_attached,
                        vehicle=self.vehicle,
                        settings=self.flex_settings,
                        dual_tank_geom=pv2.dual_tank_geometry,
                    )
                fprops = self._cached_flex_props
                gy_f, gx_f = self.gimbal[0], self.gimbal[1]
                g_mag_f = hypot(gy_f, gx_f)
                s_gf = sin(g_mag_f) / g_mag_f if g_mag_f > 1e-12 else 1.0
                tvc_lat_xy = (ft.thrust_n * gy_f * s_gf, ft.thrust_n * gx_f * s_gf)
                fin_f_b = r_wb.T @ np.asarray(ft.fin_force_world_n, dtype=np.float64)
                body_aero_w = np.asarray(ft.aero_force_world_n, dtype=np.float64) - np.asarray(
                    ft.fin_force_world_n, dtype=np.float64
                )
                body_aero_b = r_wb.T @ body_aero_w
                cp_nom = (
                    self.vehicle.aerodynamics.pressure_center_ascent_m + transonic_cp_shift
                    if self.upper_attached
                    else self.vehicle.aerodynamics.pressure_center_descent_m
                    + srp_cp_shift
                    + transonic_cp_shift
                )
                flex_noz_xy = tvc_lat_xy
                flex_eo_xy = (0.0, 0.0)
                flex_buf_xy = (float(srp_buffet_tau[0]), float(srp_buffet_tau[1]))
                flex_slosh_xy = (0.0, 0.0)
                if self.vehicle.use_v60_core_physics:
                    cont_b = (
                        r_wb.T @ np.asarray(self._last_contact.force_world_n, dtype=np.float64)
                        if (in_contact_zone and self._last_contact.any_contact)
                        else np.zeros(3, dtype=np.float64)
                    )
                    flex_noz_xy = (
                        tvc_lat_xy[0]
                        + float(cluster_side_f_b[0])
                        + float(iop_f_b[0])
                        + float(sum_f_b[0])
                        + float(cont_b[0]),
                        tvc_lat_xy[1]
                        + float(cluster_side_f_b[1])
                        + float(iop_f_b[1])
                        + float(sum_f_b[1])
                        + float(cont_b[1]),
                    )
                    flex_eo_xy = (
                        float(cluster_asym_tau[0])
                        + float(cluster_side_tau[0])
                        + float(iop_tau_b[0])
                        + float(sum_tau_b[0]),
                        float(cluster_asym_tau[1])
                        + float(cluster_side_tau[1])
                        + float(iop_tau_b[1])
                        + float(sum_tau_b[1]),
                    )
                    flex_buf_xy = (
                        float(srp_buffet_tau[0]) + float(transonic_buffet_tau[0]),
                        float(srp_buffet_tau[1]) + float(transonic_buffet_tau[1]),
                    )
                    flex_slosh_xy = self._last_slosh_lat_f_xy
                flex_samples = step_flex_body_3d(
                    state=self.flex_state,
                    dt_s=dt,
                    modal_props=fprops,
                    cg_station_m=mp.cg_station_m,
                    thrust_axial_n=ft.thrust_n,
                    tvc_lateral_force_body_xy_n=flex_noz_xy,
                    fin_force_body_xy_n=(float(fin_f_b[0]), float(fin_f_b[1])),
                    aero_force_body_xy_n=(float(body_aero_b[0]), float(body_aero_b[1])),
                    rcs_torque_body_xy_nm=(float(rcs_cmd[0]), float(rcs_cmd[1])),
                    cp_station_m=cp_nom,
                    vehicle=self.vehicle,
                    engine_out_torque_body_xy_nm=flex_eo_xy,
                    buffet_torque_body_xy_nm=flex_buf_xy,
                    settings=self.flex_settings,
                    slosh_force_body_xy_n=flex_slosh_xy,
                    n_sub_override=n_flex_override,
                )
                self.flex_state = flex_samples[-1].state
                if self.vehicle.use_v60_core_physics and (sub_i == n_sub - 1):
                    p_ull_eff = (
                        min(self._auto_press.p_lox_pa, self._auto_press.p_ch4_pa)
                        if (self.config.gnc_v2.use_v65_thermo_prop and pv2.dual_tank_slosh)
                        else fr.tank_pressure_pa
                    )
                    p_ull_g = max(0.0, p_ull_eff - p_pa)
                    t_wall_k = (
                        self._tps_5zone.temp_tank_wall_k
                        if self.vehicle.use_v50_full_thermo_tvc
                        else 288.15
                    )
                    aero_ax_comp = max(0.0, -float(body_aero_b[2]))
                    buck = compute_sp8007_buckling_envelope(
                        length_m=fprops.length_m,
                        body_length_m=self.vehicle.geometry.body_length_m,
                        body_radius_m=self.vehicle.geometry.body_radius_m,
                        ei_eff_nm2=fprops.ei_eff_nm2,
                        freq_hz=fprops.freq_hz,
                        gen_mass_kg=fprops.gen_mass_kg,
                        eta_x=self.flex_state.eta_x,
                        eta_y=self.flex_state.eta_y,
                        cg_station_m=mp.cg_station_m,
                        thrust_axial_n=ft.thrust_n,
                        aero_axial_comp_n=aero_ax_comp,
                        tvc_lat_xy=flex_noz_xy,
                        fin_f_xy=(float(fin_f_b[0]), float(fin_f_b[1])),
                        aero_f_xy=(float(body_aero_b[0]), float(body_aero_b[1])),
                        rcs_tau_xy=(float(rcs_cmd[0]), float(rcs_cmd[1])),
                        slosh_f_xy=flex_slosh_xy,
                        eo_tau_xy=flex_eo_xy,
                        buf_tau_xy=flex_buf_xy,
                        cp_station_m=cp_nom,
                        z_noz=self.vehicle.geometry.nozzle_station_m,
                        z_fin=self.vehicle.fins.station_m,
                        z_rcs=self.vehicle.geometry.rcs_station_m,
                        tank_ullage_gauge_pa=p_ull_g,
                        tank_wall_temp_k=t_wall_k,
                        engine_mass_frac=self.vehicle.geometry.engine_mass_kg / max(tot_m, 1.0),
                        skin_eq_thickness_m=self.vehicle.geometry.skin_eq_thickness_m,
                    )
                    if buck.min_buckling_ms < self.min_buckling_ms:
                        self.min_buckling_ms = buck.min_buckling_ms
                    if buck.max_bending_nm > self.peak_mode_accel_bending_nm:
                        self.peak_mode_accel_bending_nm = buck.max_bending_nm
                n_fs = float(len(flex_samples))
                sx_t = sy_t = sz_t = 0.0
                sx_f = sy_f = sz_f = 0.0
                for fs in flex_samples:
                    rt = fs.rigid_torque_delta_body_nm
                    rf = fs.rigid_force_delta_body_n
                    sx_t += rt[0]
                    sy_t += rt[1]
                    sz_t += rt[2]
                    sx_f += rf[0]
                    sy_f += rf[1]
                    sz_f += rf[2]
                    if fs.tip_deflection_norm_m > self.max_flex_tip_deflection_m:
                        self.max_flex_tip_deflection_m = fs.tip_deflection_norm_m
                    if fs.max_bending_moment_nm > self.max_bending_moment_nm:
                        self.max_bending_moment_nm = fs.max_bending_moment_nm
                inv_nfs = 1.0 / n_fs
                tau_b = tau_b + np.array(
                    [sx_t * inv_nfs, sy_t * inv_nfs, sz_t * inv_nfs], dtype=np.float64
                )
                f_w_ext = f_w_ext + r_wb @ np.array(
                    [sx_f * inv_nfs, sy_f * inv_nfs, sz_f * inv_nfs], dtype=np.float64
                )
                self._last_flex_tip_xy_m = flex_samples[-1].tip_deflection_xy_m
            else:
                self._last_flex_tip_xy_m = (0.0, 0.0)

            # Slosh response (v2 dual-tank 3x3 coupled vs legacy v1 single-tank)
            # In v2, include the MuJoCo ground normal/friction reaction force in proper
            # acceleration while in contact so resting/standing tanks experience true +1 g
            # restoring & multi-ring baffle damping instead of fake zero-g on the pad.
            f_proper_w = f_w_ext
            if (
                (pv2.dual_tank_slosh or pv2.sensors_v2)
                and in_contact_zone
                and self._last_contact.any_contact
            ):
                f_proper_w = f_w_ext + np.asarray(
                    self._last_contact.force_world_n, dtype=np.float64
                )
            a_proper_b = r_wb.T @ (f_proper_w / max(tot_m, 1.0))
            self._last_accel_body = a_proper_b
            if pv2.dual_tank_slosh:
                dsl = dual_slosh_3d_response(
                    total_mass_kg=tot_m,
                    rigid_inertia_diag_kg_m2=mp.inertia_diag_kg_m2,
                    main_propellant_kg=self.main_prop_kg,
                    cg_station_m=mp.cg_station_m,
                    proper_accel_body_m_s2=a_proper_b,
                    external_torque_body_nm=tau_b,
                    omega_body_rad_s=om_b,
                    state=self.dual_slosh_state,
                    settings=self.dual_slosh_settings,
                )
                if not dsl.valid:
                    self.slosh_domain_ok = False
                self.peak_dual_slosh_force_n = max(
                    self.peak_dual_slosh_force_n, dsl.constraint_force_n
                )
                tau_b_pre_slosh = tau_b
                tau_b = tau_b + np.asarray(dsl.slosh_torque_body_nm, dtype=np.float64)
                cf_lim = float(dsl.constraint_force_n)
                self._last_slosh_lat_f_xy = (
                    max(-cf_lim, min(cf_lim, float(dsl.slosh_torque_body_nm[1]) / 4.0)),
                    max(-cf_lim, min(cf_lim, -float(dsl.slosh_torque_body_nm[0]) / 4.0)),
                )

                # Integrate both LOX and CH4 spherical pendulums (RK2 midpoint in v6.5)
                s_lox = self.dual_slosh_state.lox
                s_ch4 = self.dual_slosh_state.ch4
                if self.config.gnc_v2.use_v65_numerical_hardening:
                    h_half = 0.5 * dt
                    lox_mid = Slosh3DState(
                        qx_m=s_lox.qx_m + h_half * s_lox.qxd_m_s,
                        qy_m=s_lox.qy_m + h_half * s_lox.qyd_m_s,
                        qxd_m_s=s_lox.qxd_m_s + h_half * dsl.lox_qdd_m_s2[0],
                        qyd_m_s=s_lox.qyd_m_s + h_half * dsl.lox_qdd_m_s2[1],
                    )
                    ch4_mid = Slosh3DState(
                        qx_m=s_ch4.qx_m + h_half * s_ch4.qxd_m_s,
                        qy_m=s_ch4.qy_m + h_half * s_ch4.qyd_m_s,
                        qxd_m_s=s_ch4.qxd_m_s + h_half * dsl.ch4_qdd_m_s2[0],
                        qyd_m_s=s_ch4.qyd_m_s + h_half * dsl.ch4_qdd_m_s2[1],
                    )
                    dsl_m = dual_slosh_3d_response(
                        total_mass_kg=tot_m,
                        rigid_inertia_diag_kg_m2=mp.inertia_diag_kg_m2,
                        main_propellant_kg=self.main_prop_kg,
                        cg_station_m=mp.cg_station_m,
                        proper_accel_body_m_s2=a_proper_b,
                        external_torque_body_nm=tau_b_pre_slosh,
                        omega_body_rad_s=om_b,
                        state=DualTankSloshState(lox=lox_mid, ch4=ch4_mid),
                        settings=self.dual_slosh_settings,
                    )
                    self.dual_slosh_state = DualTankSloshState(
                        lox=Slosh3DState(
                            qx_m=s_lox.qx_m + dt * lox_mid.qxd_m_s,
                            qy_m=s_lox.qy_m + dt * lox_mid.qyd_m_s,
                            qxd_m_s=s_lox.qxd_m_s + dt * dsl_m.lox_qdd_m_s2[0],
                            qyd_m_s=s_lox.qyd_m_s + dt * dsl_m.lox_qdd_m_s2[1],
                        ),
                        ch4=Slosh3DState(
                            qx_m=s_ch4.qx_m + dt * ch4_mid.qxd_m_s,
                            qy_m=s_ch4.qy_m + dt * ch4_mid.qyd_m_s,
                            qxd_m_s=s_ch4.qxd_m_s + dt * dsl_m.ch4_qdd_m_s2[0],
                            qyd_m_s=s_ch4.qyd_m_s + dt * dsl_m.ch4_qdd_m_s2[1],
                        ),
                    )
                else:
                    lox_qxd = s_lox.qxd_m_s + dsl.lox_qdd_m_s2[0] * dt
                    lox_qyd = s_lox.qyd_m_s + dsl.lox_qdd_m_s2[1] * dt
                    ch4_qxd = s_ch4.qxd_m_s + dsl.ch4_qdd_m_s2[0] * dt
                    ch4_qyd = s_ch4.qyd_m_s + dsl.ch4_qdd_m_s2[1] * dt
                    self.dual_slosh_state = DualTankSloshState(
                        lox=Slosh3DState(
                            qx_m=s_lox.qx_m + 0.5 * (s_lox.qxd_m_s + lox_qxd) * dt,
                            qy_m=s_lox.qy_m + 0.5 * (s_lox.qyd_m_s + lox_qyd) * dt,
                            qxd_m_s=lox_qxd,
                            qyd_m_s=lox_qyd,
                        ),
                        ch4=Slosh3DState(
                            qx_m=s_ch4.qx_m + 0.5 * (s_ch4.qxd_m_s + ch4_qxd) * dt,
                            qy_m=s_ch4.qy_m + 0.5 * (s_ch4.qyd_m_s + ch4_qyd) * dt,
                            qxd_m_s=ch4_qxd,
                            qyd_m_s=ch4_qyd,
                        ),
                    )
            else:
                tank_st = self.vehicle.geometry.tank_bottom_m + 0.5 * mp.fuel_height_m
                sl_resp = slosh_3d_response(
                    total_mass_kg=tot_m,
                    rigid_inertia_diag_kg_m2=mp.inertia_diag_kg_m2,
                    main_propellant_kg=self.main_prop_kg,
                    station_offset_m=tank_st - mp.cg_station_m,
                    proper_accel_body_m_s2=a_proper_b,
                    external_torque_body_nm=tau_b,
                    omega_body_rad_s=om_b,
                    state=self.slosh_state,
                    settings=self.slosh_settings,
                )
                if not sl_resp.valid:
                    self.slosh_domain_ok = False
                tau_b = tau_b + np.asarray(sl_resp.slosh_torque_body_nm, dtype=np.float64)

                # Integrate slosh (symplectic midpoint)
                qxd_new = self.slosh_state.qxd_m_s + sl_resp.qdd_m_s2[0] * dt
                qyd_new = self.slosh_state.qyd_m_s + sl_resp.qdd_m_s2[1] * dt
                self.slosh_state = Slosh3DState(
                    qx_m=self.slosh_state.qx_m + 0.5 * (self.slosh_state.qxd_m_s + qxd_new) * dt,
                    qy_m=self.slosh_state.qy_m + 0.5 * (self.slosh_state.qyd_m_s + qyd_new) * dt,
                    qxd_m_s=qxd_new,
                    qyd_m_s=qyd_new,
                )

            if self.vehicle.use_v60_core_physics and pv2.dual_tank_slosh:
                dtg = pv2.dual_tank_geometry
                (
                    self._m_lox_kg,
                    self._m_ch4_kg,
                    self._last_of_actual,
                    self._pu_cstar_eff,
                    _,
                    dry_flag,
                ) = step_propellant_utilization(
                    self._m_lox_kg,
                    self._m_ch4_kg,
                    fr.delivered_flow_kg_s,
                    fr.tank_pressure_pa,
                    float(a_proper_b[2]),
                    dt,
                    dtg.of_ratio,
                    dtg.lox_density_kg_m3,
                    dtg.ch4_density_kg_m3,
                    dtg.tank_inner_radius_m,
                    dtg.common_bulkhead_dome_depth_m,
                )
                if dry_flag:
                    self._single_prop_dryout = True
                self.main_prop_kg = self._m_lox_kg + self._m_ch4_kg
            else:
                self.main_prop_kg = max(0.0, self.main_prop_kg - fr.delivered_flow_kg_s * dt)
            if self.config.gnc_v2.use_v65_thermo_prop and self.vehicle.use_v50_full_thermo_tvc:
                # L1.3: Continuous pump-node bleed chilldown (zero -14 kg single-tick step!)
                if self._ignition_requested and (not self.on_pad) and self.main_prop_kg > 10.0:
                    warm_f = max(0.15, min(1.0, (self._pump_temp_k - 110.0) / 140.0))
                    dm_ch = min(self.main_prop_kg - 10.0, 62.0 * warm_f * dt)
                    self._pump_temp_k = max(110.0, self._pump_temp_k - 620.0 * warm_f * dt)
                    if self.vehicle.use_v60_core_physics and pv2.dual_tank_slosh:
                        dm_l = min(
                            self._m_lox_kg,
                            dm_ch * pv2.dual_tank_geometry.lox_mass_fraction,
                        )
                        dm_c = min(self._m_ch4_kg, max(0.0, dm_ch - dm_l))
                        self._m_lox_kg = max(0.0, self._m_lox_kg - dm_l)
                        self._m_ch4_kg = max(0.0, self._m_ch4_kg - dm_c)
                        self.main_prop_kg = self._m_lox_kg + self._m_ch4_kg
                    else:
                        self.main_prop_kg = max(0.0, self.main_prop_kg - dm_ch)
                    self.total_chilldown_bleed_kg += dm_ch
                    if self.feed_state.buffer_kg > self.main_prop_kg:
                        self.feed_state = FeedState(
                            buffer_kg=self.main_prop_kg,
                            acquisition=self.feed_state.acquisition,
                            tank_gas_kg=self.feed_state.tank_gas_kg,
                            bottle_gas_kg=self.feed_state.bottle_gas_kg,
                        )
                elif self.active_engines > 0:
                    self._pump_temp_k = max(
                        108.0, self._pump_temp_k + (108.0 - self._pump_temp_k) * (dt / 0.5)
                    )
                elif not self.on_pad:
                    self._pump_temp_k = max(
                        108.0,
                        min(260.0, self._pump_temp_k + (255.0 - self._pump_temp_k) * (dt / 55.0)),
                    )
            if self.config.gnc_v2.use_v65_thermo_prop and pv2.dual_tank_slosh:
                dtg_ap = pv2.dual_tank_geometry
                sl_l_amp = hypot(self.dual_slosh_state.lox.qx_m, self.dual_slosh_state.lox.qy_m)
                sl_c_amp = hypot(self.dual_slosh_state.ch4.qx_m, self.dual_slosh_state.ch4.qy_m)
                t_wall_ap = (
                    self._tps_5zone.temp_tank_wall_k
                    if self.vehicle.use_v50_full_thermo_tvc
                    else 288.15
                )
                t_td_el = (
                    max(0.0, self.time_s - self.touchdown_time_s)
                    if self.touchdown_time_s is not None
                    else 0.0
                )
                (
                    p_lox_ap,
                    p_ch4_ap,
                    t_ll_ap,
                    t_lc_ap,
                    dm_ll_net,
                    dm_lc_net,
                    _,
                    _,
                ) = self._auto_press.step(
                    dt,
                    self._m_lox_kg,
                    self._m_ch4_kg,
                    dtg_ap.lox_tank_volume_m3,
                    dtg_ap.ch4_tank_volume_m3,
                    dtg_ap.lox_density_kg_m3,
                    dtg_ap.ch4_density_kg_m3,
                    dtg_ap.tank_inner_radius_m,
                    fr.delivered_flow_kg_s,
                    t_wall_ap,
                    sl_l_amp,
                    sl_c_amp,
                    self.on_pad,
                    self.touchdown_time_s is not None,
                    t_td_el,
                )
                self._m_lox_kg = max(0.0, self._m_lox_kg - dm_ll_net)
                self._m_ch4_kg = max(0.0, self._m_ch4_kg - dm_lc_net)
                self.main_prop_kg = self._m_lox_kg + self._m_ch4_kg
                self.total_cryo_boiloff_kg = self._auto_press.total_boiloff_conserved_kg
                self.peak_p_lox_bar = self._auto_press.peak_p_lox_bar
                self.min_p_lox_bar = self._auto_press.min_p_lox_bar
                self.peak_p_ch4_bar = self._auto_press.peak_p_ch4_bar
                self.min_p_ch4_bar = self._auto_press.min_p_ch4_bar
                self.final_p_lox_bar = p_lox_ap * 1e-5
                self.final_p_ch4_bar = p_ch4_ap * 1e-5
                self.total_vented_kg = self._auto_press.total_vented_kg
                self.passivation_completed = self._auto_press.passivation_completed
                if fr.delivered_flow_kg_s > 2.0:
                    f_l_n = dtg_ap.lox_mass_fraction
                    np_l = compute_npsha_3d(
                        p_lox_ap,
                        t_ll_ap,
                        self._m_lox_kg,
                        dtg_ap.lox_density_kg_m3,
                        dtg_ap.tank_inner_radius_m,
                        dtg_ap.common_bulkhead_dome_depth_m,
                        float(a_proper_b[2]),
                        fr.delivered_flow_kg_s * f_l_n,
                        True,
                    )
                    np_c = compute_npsha_3d(
                        p_ch4_ap,
                        t_lc_ap,
                        self._m_ch4_kg,
                        dtg_ap.ch4_density_kg_m3,
                        dtg_ap.tank_inner_radius_m,
                        dtg_ap.common_bulkhead_dome_depth_m,
                        float(a_proper_b[2]),
                        fr.delivered_flow_kg_s * (1.0 - f_l_n),
                        False,
                    )
                    np_min = min(np_l[0], np_c[0])
                    if np_min < self.min_npsha_m:
                        self.min_npsha_m = np_min
                    if np_l[3] or np_c[3]:
                        self.cavitation_events += 1
            elif self.vehicle.use_v50_full_thermo_tvc:
                _, dm_boil_kg = self._cryo_thermo.step(
                    dt_s=dt,
                    main_prop_kg=self.main_prop_kg,
                    delivered_flow_kg_s=fr.delivered_flow_kg_s,
                    reg_he_flow_kg_s=fr.tank_gas_derivative_kg_s,
                    tank_gas_kg=self.feed_state.tank_gas_kg,
                    tank_wall_temp_k=self._tps_5zone.temp_tank_wall_k,
                    main_tank_volume_m3=self.feed_settings.main_tank_volume_m3,
                    liquid_density_kg_m3=self.feed_settings.liquid_density_kg_m3,
                    on_pad=self.on_pad,
                )
                if dm_boil_kg > 0.0:
                    if self.vehicle.use_v60_core_physics and pv2.dual_tank_slosh:
                        dm_lb = min(self._m_lox_kg, 0.65 * dm_boil_kg)
                        dm_cb = min(self._m_ch4_kg, max(0.0, dm_boil_kg - dm_lb))
                        self._m_lox_kg = max(0.0, self._m_lox_kg - dm_lb)
                        self._m_ch4_kg = max(0.0, self._m_ch4_kg - dm_cb)
                        self.main_prop_kg = self._m_lox_kg + self._m_ch4_kg
                    else:
                        self.main_prop_kg = max(0.0, self.main_prop_kg - dm_boil_kg)
                self.total_cryo_boiloff_kg = self._cryo_thermo.total_boiloff_kg
                self.min_ullage_temp_k = self._cryo_thermo.min_ullage_temp_k
            self.rcs_prop_kg = max(
                0.0, self.rcs_prop_kg - (ft.rcs_flow_kg_s + ullage_flow_kg_s) * dt
            )
            if self.config.gnc_v2.use_v65_numerical_hardening:
                fs0 = self.feed_state
                fs_mid = FeedState(
                    buffer_kg=max(
                        0.0,
                        min(
                            self.main_prop_kg,
                            fs0.buffer_kg + 0.5 * fr.buffer_derivative_kg_s * dt,
                        ),
                    ),
                    acquisition=max(
                        0.0,
                        min(1.0, fs0.acquisition + 0.5 * fr.acquisition_derivative_s_inv * dt),
                    ),
                    tank_gas_kg=max(0.0, fs0.tank_gas_kg + 0.5 * fr.tank_gas_derivative_kg_s * dt),
                    bottle_gas_kg=max(
                        0.0, fs0.bottle_gas_kg + 0.5 * fr.bottle_gas_derivative_kg_s * dt
                    ),
                )
                fr_mid = feed_rates(
                    self.main_prop_kg,
                    dem_flow,
                    ax_proper,
                    fs_mid,
                    self.feed_settings,
                    gas_temperature_k_override=(
                        self._cryo_thermo.ullage_temp_k
                        if self.vehicle.use_v50_full_thermo_tvc
                        else None
                    ),
                )
                self.feed_state = FeedState(
                    buffer_kg=max(
                        0.0,
                        min(
                            self.main_prop_kg,
                            fs0.buffer_kg + fr_mid.buffer_derivative_kg_s * dt,
                        ),
                    ),
                    acquisition=max(
                        0.0,
                        min(1.0, fs0.acquisition + fr_mid.acquisition_derivative_s_inv * dt),
                    ),
                    tank_gas_kg=max(0.0, fs0.tank_gas_kg + fr_mid.tank_gas_derivative_kg_s * dt),
                    bottle_gas_kg=max(
                        0.0, fs0.bottle_gas_kg + fr_mid.bottle_gas_derivative_kg_s * dt
                    ),
                )
            else:
                self.feed_state = FeedState(
                    buffer_kg=max(
                        0.0,
                        min(
                            self.main_prop_kg,
                            self.feed_state.buffer_kg + fr.buffer_derivative_kg_s * dt,
                        ),
                    ),
                    acquisition=max(
                        0.0,
                        min(
                            1.0, self.feed_state.acquisition + fr.acquisition_derivative_s_inv * dt
                        ),
                    ),
                    tank_gas_kg=max(
                        0.0, self.feed_state.tank_gas_kg + fr.tank_gas_derivative_kg_s * dt
                    ),
                    bottle_gas_kg=max(
                        0.0, self.feed_state.bottle_gas_kg + fr.bottle_gas_derivative_kg_s * dt
                    ),
                )

            # Pad hold-down before TWR > 1 & Coriolis / gravity
            if pv2.use_v70_global_env:
                g_step, a_cor, _, _ = wgs84_local_vertical_j2_j4_and_transport(
                    pos_enu_m=p_com,
                    vel_enu_m_s=v_com,
                    launch_latitude_deg=self.scenario.atmosphere.latitude_deg,
                    launch_longitude_deg=pv2.launch_longitude_deg,
                    coriolis_enabled=self.scenario.atmosphere.coriolis_enabled,
                    planar_coriolis_only=self.scenario.atmosphere.planar_coriolis_only,
                )
            elif pv2.earth_wgs84_j2:
                a_cor = wgs84_coriolis_and_transport_enu(
                    altitude_m=float(p_com[2]),
                    vel_enu_m_s=v_com,
                    latitude_deg=self.scenario.atmosphere.latitude_deg,
                    coriolis_enabled=self.scenario.atmosphere.coriolis_enabled,
                    planar_coriolis_only=self.scenario.atmosphere.planar_coriolis_only,
                )
                g_step = wgs84_normal_gravity(
                    self.scenario.atmosphere.latitude_deg, float(p_com[2])
                )
            else:
                a_cor = compute_coriolis_and_centrifugal_3d(
                    altitude_m=float(p_com[2]),
                    vel_enu_m_s=v_com,
                    latitude_deg=self.scenario.atmosphere.latitude_deg,
                    coriolis_enabled=self.scenario.atmosphere.coriolis_enabled,
                    planar_coriolis_only=self.scenario.atmosphere.planar_coriolis_only,
                )
                g_step = None

            if self.on_pad and self.upper_attached:
                g_pad = g_step if g_step is not None else fast_gravity(float(p_com[2]))
                if (not self.hold_down_clamped) and (f_w_ext[2] > tot_m * g_pad):
                    self.on_pad = False
                    if self._plant_liftoff_time_s is None:
                        self._plant_liftoff_time_s = self.time_s
                else:
                    if self.sensors_v2 is not None:
                        pad_acc = np.array([0.0, 0.0, g_pad], dtype=np.float64)
                        for _ in range(n_500hz):
                            self.sensors_v2.step_imu_500hz(
                                omega_true_body_rad_s=(0.0, 0.0, 0.0),
                                accel_true_body_m_s2=pad_acc,
                                thrust_ratio=self.engine_throttle,
                            )
                    if self.config.gnc_v2.use_v65_numerical_hardening:
                        self._sim_tick_us += int(round(dt * 1e6))
                        self.time_s = self._sim_tick_us * 1e-6
                    else:
                        self.time_s += dt
                    if self.pad_abort_triggered:
                        self._pad_abort_hold_s += dt
                        if self._pad_abort_hold_s >= 0.40 and self.engine_throttle <= 0.05:
                            self.outcome = "pad_abort"
                            return
                    if self.time_s >= self.config.deadline_s:
                        self.outcome = "timeout"
                        return
                    continue

            # Clock 500 Hz anti-aliased IMU filter (in lockstep with flex_samples when active)
            if self.sensors_v2 is not None:
                a_imu_b = (
                    a_proper_b + np.array([0.0, 0.0, pogo_accel_axial], dtype=np.float64)
                    if pogo_accel_axial != 0.0
                    else a_proper_b
                )
                if flex_samples is not None:
                    self.sensors_v2.step_imu_500hz_batch(
                        omega_true_body_rad_s=om_b,
                        accel_true_body_m_s2=a_imu_b,
                        flex_samples=flex_samples,
                        thrust_ratio=self.engine_throttle,
                    )
                else:
                    self.sensors_v2.step_imu_500hz_batch(
                        omega_true_body_rad_s=om_b,
                        accel_true_body_m_s2=a_imu_b,
                        n_steps=n_500hz,
                        thrust_ratio=self.engine_throttle,
                    )

            if self.asds_wave is not None and (not self.upper_attached) and in_contact_zone:
                deck_sub = self.asds_wave.evaluate(self.time_s)
                self._last_deck_state = deck_sub
                self.body.set_asds_state(
                    pos_enu_m=deck_sub.pos_enu_m,
                    vel_enu_m_s=deck_sub.vel_enu_m_s,
                    accel_enu_m_s2=deck_sub.accel_enu_m_s2,
                    quat_wxyz=deck_sub.quat_wxyz,
                    omega_world_rad_s=deck_sub.omega_world_rad_s,
                    alpha_world_rad_s2=deck_sub.alpha_world_rad_s2,
                    upper_attached=self.upper_attached,
                    booster_xy_m=(float(p_com[0]), float(p_com[1])),
                )
                # v5.1.0 Causal ASDS Octagrabber post-touchdown capture (DM100-R only;
                # activates >= 1.8 s post-touchdown so first-contact criteria stay untouched)
                if (
                    self.vehicle.use_v50_full_thermo_tvc
                    and self.mission_mode == "ASDS"
                    and self.touchdown_time_s is not None
                    and (self.time_s - self.touchdown_time_s >= 1.8)
                ):
                    p_dk_og = np.asarray(deck_sub.pos_enu_m, dtype=np.float64)
                    v_dk_og = np.asarray(deck_sub.vel_enu_m_s, dtype=np.float64)
                    om_dk_og = np.asarray(deck_sub.omega_world_rad_s, dtype=np.float64)
                    dp_dk = p_com - p_dk_og
                    v_dk_com = v_dk_og + np.cross(om_dk_og, dp_dk)
                    v_rel = v_com - v_dk_com
                    if not self.octagrabber_engaged:
                        all_legs = all(self._last_contact.leg_in_contact)
                        n_dk_og = np.asarray(deck_sub.normal_enu, dtype=np.float64)
                        zdn = float(r_wb[:, 2] @ n_dk_og)
                        tilt_rel_deg = degrees(acos(max(-1.0, min(1.0, zdn))))
                        rel_spd = float(np.linalg.norm(v_rel))
                        if (
                            all_legs
                            and tilt_rel_deg <= 3.5
                            and rel_spd <= 0.45
                            and self.engine_throttle <= 1e-3
                        ):
                            self.octagrabber_engaged = True
                            self.octagrabber_engage_time_s = self.time_s
                            dp_loc0 = deck_sub.rot_wb.T @ dp_dk
                            self._octagrabber_anchor_loc_xy = (
                                float(dp_loc0[0]),
                                float(dp_loc0[1]),
                            )
                    if self.octagrabber_engaged and self.octagrabber_engage_time_s is not None:
                        dp_loc = deck_sub.rot_wb.T @ dp_dk
                        v_rel_loc = deck_sub.rot_wb.T @ v_rel
                        og_ramp = max(
                            0.0,
                            min(1.0, (self.time_s - self.octagrabber_engage_time_s) / 0.40),
                        )
                        fx_loc = -45_000.0 * (
                            float(dp_loc[0]) - self._octagrabber_anchor_loc_xy[0]
                        ) - 18_000.0 * float(v_rel_loc[0])
                        fy_loc = -45_000.0 * (
                            float(dp_loc[1]) - self._octagrabber_anchor_loc_xy[1]
                        ) - 18_000.0 * float(v_rel_loc[1])
                        fxy_norm = hypot(fx_loc, fy_loc)
                        f_og_cap = (
                            min(
                                35_000.0,
                                max(0.05, self.body.asds_deck_friction_mu)
                                * (10_000.0 * G0 + 8_000.0),
                            )
                            if self.vehicle.use_v60_core_physics
                            else 35_000.0
                        )
                        if fxy_norm > f_og_cap:
                            sc_og = f_og_cap / fxy_norm
                            fx_loc *= sc_og
                            fy_loc *= sc_og
                        f_og_loc = np.array(
                            [fx_loc * og_ramp, fy_loc * og_ramp, -8_000.0 * og_ramp],
                            dtype=np.float64,
                        )
                        f_og_w = deck_sub.rot_wb @ f_og_loc
                        f_w_ext = f_w_ext + f_og_w
                        if self.vehicle.use_v60_core_physics:
                            # L13.5: True hull-base Octagrabber hold-down lug wrench (z_lug = 1.0 m)
                            f_og_b = r_wb.T @ f_og_w
                            r_lug_b = np.array([0.0, 0.0, 1.0 - mp.cg_station_m], dtype=np.float64)
                            tau_b = tau_b + np.cross(r_lug_b, f_og_b)

            if in_contact_zone and (not pv2.chopstick_catch_enabled):
                self.body.step_block2_gear_mechanics(
                    self.touchdown_time_s is not None,
                    (self.time_s - self.touchdown_time_s)
                    if self.touchdown_time_s is not None
                    else 0.0,
                )

            if pv2.chopstick_catch_enabled and (not self.upper_attached):
                desc_term = self.phase in ("landing_burn", "touchdown_settle", "aero_glide")
                ch_out = self.chopstick_arms.step(
                    dt,
                    self.time_s,
                    p_com,
                    v_com,
                    r_wb,
                    om_b,
                    mp.cg_station_m,
                    tot_m,
                    desc_term,
                )
                if ch_out.engaged:
                    f_w_ext = f_w_ext + np.asarray(ch_out.force_world_n, dtype=np.float64)
                    tau_b = tau_b + np.asarray(ch_out.torque_body_nm, dtype=np.float64)
                    self.chopstick_engaged = True
                    self.chopstick_max_arm_stroke_m = self.chopstick_arms.max_arm_stroke_m
                    self.chopstick_max_pin_load_n = self.chopstick_arms.max_pin_load_n
                    self.chopstick_contact_pos_err_m = self.chopstick_arms.contact_pos_err_m
                    self.chopstick_contact_vz_m_s = self.chopstick_arms.contact_vz_m_s
                    self.chopstick_contact_tilt_deg = self.chopstick_arms.contact_tilt_deg
                    self.max_contact_load_g = max(
                        self.max_contact_load_g, self.chopstick_arms.max_contact_load_g
                    )
                    if self.chopstick_arms.engine_cutoff_latched and self.touchdown_time_s is None:
                        self.touchdown_time_s = self.chopstick_arms.first_contact_time_s
                        self.first_contact_record = {
                            "time_s": self.chopstick_arms.first_contact_time_s,
                            "pos_xy_m": (float(p_com[0]), float(p_com[1])),
                            "position_error_m": self.chopstick_arms.contact_pos_err_m,
                            "vertical_foot_speed_m_s": self.chopstick_arms.contact_vz_m_s,
                            "horizontal_foot_speed_m_s": self.chopstick_arms.contact_vh_m_s,
                            "pad_normal_speed_m_s": self.chopstick_arms.contact_vz_m_s,
                            "pad_tangent_speed_m_s": self.chopstick_arms.contact_vh_m_s,
                            "tilt_deg": self.chopstick_arms.contact_tilt_deg,
                            "tilt_pad_deg": self.chopstick_arms.contact_tilt_deg,
                            "contact_rate_deg_s": self.chopstick_arms.contact_rate_deg_s,
                            "criteria": {
                                "position_error": self.chopstick_arms.contact_pos_err_m <= 1.50,
                                "vertical_speed": self.chopstick_arms.contact_vz_m_s <= 1.50,
                                "horizontal_speed": self.chopstick_arms.contact_vh_m_s <= 0.50,
                                "tilt": self.chopstick_arms.contact_tilt_deg <= 3.0,
                                "contact_rate": self.chopstick_arms.contact_rate_deg_s <= 1.50,
                                "main_propellant_nonneg": self.main_prop_kg >= 0.0,
                                "rcs_propellant_nonneg": self.rcs_prop_kg >= 0.0,
                                "gear_deployed": True,
                                "feet_inside_pad": True,
                            },
                        }

            if self.vehicle.use_v60_core_physics:
                # L15.2 / L15.3: True mjcb_passive RK4 k1..k4 wrench eval + jet damping
                ge_aero_0 = (
                    np.asarray(ft.aero_force_world_n, dtype=np.float64) * (rho_ratio_ge - 1.0)
                    if rho_ratio_ge < 1.0 - 1e-9
                    else np.zeros(3, dtype=np.float64)
                )
                fixed_f_w = f_w_ext - np.asarray(ft.force_world_n, dtype=np.float64) - ge_aero_0
                fixed_tau_b = tau_b - np.asarray(ft.torque_body_nm, dtype=np.float64)
                arm_noz_j = self.vehicle.geometry.nozzle_station_m - mp.cg_station_m
                jet_damp_c = (
                    fr.delivered_flow_kg_s * arm_noz_j * arm_noz_j
                    if fr.delivered_flow_kg_s > 0.0
                    else 0.0
                )
                rk4_ctx = (
                    self.time_s,
                    (self.gimbal[0], self.gimbal[1]),
                    rcs_cmd,
                    (
                        self.fin_deflection[0],
                        self.fin_deflection[1],
                        self.fin_deflection[2],
                        self.fin_deflection[3],
                    ),
                    delivered_ratio_eff,
                    b_off,
                    srp_drag_mult,
                    srp_cp_shift + transonic_cp_shift,
                    extra_wind,
                    fixed_f_w,
                    fixed_tau_b,
                    rho_ratio_ge,
                    pv2.earth_wgs84_j2,
                    self.scenario.atmosphere.latitude_deg,
                    self.scenario.atmosphere.coriolis_enabled,
                    self.scenario.atmosphere.planar_coriolis_only,
                    tot_m,
                    jet_damp_c,
                    mp.cg_station_m,
                )

                def _eval_rk4_stage(
                    p_c_s: np.ndarray,
                    v_c_s: np.ndarray,
                    q_s: np.ndarray,
                    om_s: np.ndarray,
                    dt_st: float,
                    g_ref_s: float,
                    _c: tuple[Any, ...] = rk4_ctx,
                ) -> tuple[np.ndarray, np.ndarray]:
                    (
                        t0_s,
                        gim_s,
                        rcs_s,
                        fin_s,
                        del_s,
                        boff_s,
                        srp_d_s,
                        cp_s,
                        ew_s,
                        ff_w_s,
                        ft_b_s,
                        rr_ge_s,
                        wgs_s,
                        lat_s,
                        cor_s,
                        pl_s,
                        tm_s,
                        jd_s,
                        cg_s,
                    ) = _c
                    ft_s = compute_forces_and_torques_3d(
                        altitude_m=float(p_c_s[2]),
                        vel_enu_m_s=v_c_s,
                        quat_wxyz=q_s,
                        omega_body_rad_s=om_s,
                        cg_station_m=cg_s,
                        throttle_actual=self.engine_throttle,
                        gimbal_rad=gim_s,
                        rcs_torque_body_nm=rcs_s,
                        fin_deflection_rad=fin_s,
                        fin_extension=self.fin_extension,
                        atmo_lut=self.atmo_lut,
                        wind_lut=self.wind_lut,
                        time_s=t0_s + dt_st,
                        vehicle=self.vehicle,
                        upper_attached=self.upper_attached,
                        thrust_scale=dist.thrust_scale,
                        drag_scale=dist.drag_scale,
                        delivered_ratio=del_s,
                        body_offset_body_m=boff_s,
                        axial_drag_multiplier=srp_d_s,
                        cp_shift_m=cp_s,
                        extra_wind_enu_m_s=ew_s,
                        active_engines=self.active_engines,
                    )
                    f_w_s = np.asarray(ft_s.force_world_n, dtype=np.float64) + ff_w_s
                    if rr_ge_s < 1.0 - 1e-9:
                        f_w_s = f_w_s + np.asarray(ft_s.aero_force_world_n, dtype=np.float64) * (
                            rr_ge_s - 1.0
                        )
                    if wgs_s:
                        a_cor_s = wgs84_coriolis_and_transport_enu(
                            altitude_m=float(p_c_s[2]),
                            vel_enu_m_s=v_c_s,
                            latitude_deg=lat_s,
                            coriolis_enabled=cor_s,
                            planar_coriolis_only=pl_s,
                        )
                        g_live = wgs84_normal_gravity(lat_s, float(p_c_s[2]))
                    else:
                        a_cor_s = compute_coriolis_and_centrifugal_3d(
                            altitude_m=float(p_c_s[2]),
                            vel_enu_m_s=v_c_s,
                            latitude_deg=lat_s,
                            coriolis_enabled=cor_s,
                            planar_coriolis_only=pl_s,
                        )
                        g_live = fast_gravity(float(p_c_s[2]))
                    f_w_s[0] += float(a_cor_s[0]) * tm_s
                    f_w_s[1] += float(a_cor_s[1]) * tm_s
                    f_w_s[2] += (float(a_cor_s[2]) + (g_ref_s - g_live)) * tm_s
                    tau_b_s = np.asarray(ft_s.torque_body_nm, dtype=np.float64) + ft_b_s
                    tau_b_s[0] -= jd_s * float(om_s[0])
                    tau_b_s[1] -= jd_s * float(om_s[1])
                    return f_w_s, tau_b_s

                self.body.step_physics_rk4_passive(
                    dt_s=dt,
                    eval_com_wrench_fn=_eval_rk4_stage,
                    altitude_for_gravity_m=float(p_com[2]),
                    gravity_m_s2=g_step,
                )
            else:
                f_tot_w = f_w_ext + tot_m * a_cor
                tau_w = r_wb @ tau_b
                self.body.step_physics(
                    dt_s=dt,
                    force_world_n=f_tot_w,
                    torque_world_nm=tau_w,
                    altitude_for_gravity_m=float(p_com[2]),
                    gravity_m_s2=g_step,
                    p_com_enu_m=p_com,
                )
            if self.config.gnc_v2.use_v65_numerical_hardening:
                self._sim_tick_us += int(round(dt * 1e6))
                self.time_s = self._sim_tick_us * 1e-6
            else:
                self.time_s += dt

            # 3. Monitor contacts, extrema, separation, and post-touchdown stability
            p_after, v_after, q_after, om_after = self.body.get_com_state()
            if not np.all(np.isfinite(p_after)) or not isfinite(float(q_after[0])):
                self.outcome = "numerical_divergence"
                return

            if self.upper_attached and (not self.on_pad):
                if pv2.tower_clearance_enabled and float(p_after[2]) <= pv2.tower_height_m + 35.0:
                    r_wb_tw = quat_to_rotmat(q_after)
                    p_base_tw = p_after - r_wb_tw[:, 2] * mp.cg_station_m
                    if float(p_base_tw[2]) <= pv2.tower_height_m + 6.0:
                        clr = compute_tower_clearance_m(
                            p_base_tw,
                            r_wb_tw,
                            self.vehicle.geometry.body_radius_m,
                            self.vehicle.geometry.body_length_m,
                            pv2.tower_pos_xy_m,
                            pv2.tower_height_m,
                            pv2.tower_radius_m,
                        )
                        if clr < self.min_tower_clearance_m:
                            self.min_tower_clearance_m = clr
                if pv2.fts_corridor_enabled and self.time_s > 12.0:
                    fts_err = compute_ascent_iip_cross_track_m(
                        p_after, v_after, pv2.launch_azimuth_deg
                    )
                    if fts_err > self.max_fts_corridor_err_m:
                        self.max_fts_corridor_err_m = fts_err

            z_surf_after = (
                self.body.surface_height_and_normal(
                    float(p_after[0]), float(p_after[1]), upper_attached=self.upper_attached
                )[0]
                if pv2.sloped_pad
                else 0.0
            )
            if pv2.any_enabled() and in_contact_zone:
                cs_pre = self.body.sample_contact()
                r_wb_after = quat_to_rotmat(q_after)
                gear = self.vehicle.landing_gear
                min_foot_clear = min(
                    float(
                        (
                            p_after
                            + r_wb_after
                            @ np.array(
                                [
                                    ux * gear.half_span_m,
                                    uy * gear.half_span_m,
                                    gear.foot_station_m - mp.cg_station_m,
                                ],
                                dtype=np.float64,
                            )
                        )[2]
                    )
                    - self.body.surface_height_and_normal(
                        float(
                            p_after[0]
                            + (r_wb_after[0, 0] * ux + r_wb_after[0, 1] * uy) * gear.half_span_m
                        ),
                        float(
                            p_after[1]
                            + (r_wb_after[1, 0] * ux + r_wb_after[1, 1] * uy) * gear.half_span_m
                        ),
                        upper_attached=self.upper_attached,
                    )[0]
                    for ux, uy in LEG_UNIT_DIRS
                )
                in_ground_contact = (
                    self.touchdown_time_s is not None
                    or self.chopstick_arms.first_contact_recorded
                    or cs_pre.any_contact
                    or any(st > 1e-6 for st in cs_pre.leg_stroke_m)
                    or min_foot_clear <= 0.05
                )
            else:
                in_ground_contact = self.touchdown_time_s is not None or (
                    in_contact_zone
                    and (
                        self.body.sample_contact().any_contact
                        or float(p_after[2]) - mp.cg_station_m - z_surf_after
                        <= -self.vehicle.landing_gear.foot_station_m + 0.05
                    )
                )
            self.max_q_pa = max(self.max_q_pa, ft.dynamic_pressure_pa)
            self.max_heat_flux_w_m2 = max(self.max_heat_flux_w_m2, ft.heat_flux_w_m2)
            if self.upper_attached:
                qa = (ft.dynamic_pressure_pa / 1_000.0) * abs(ft.total_alpha_deg)
                self.max_q_alpha_kpa_deg = max(self.max_q_alpha_kpa_deg, qa)
                if ft.dynamic_pressure_pa >= self.vehicle.safety.high_q_alpha_min_q_pa:
                    self.max_ascent_high_q_alpha_deg = max(
                        self.max_ascent_high_q_alpha_deg, abs(ft.total_alpha_deg)
                    )
                self.max_ascent_axial_g = max(
                    self.max_ascent_axial_g, float(np.linalg.norm(a_proper_b)) / G0
                )
                if pv2.any_enabled():
                    # Criterion #21 (CDR §2.1): track roll across full flight incl. ascent in v2
                    r_now_deg = (
                        abs(degrees(roll_angle_az_rad(q_after, pv2.launch_azimuth_deg)))
                        if self.vehicle.use_v60_core_physics
                        else abs(degrees(roll_angle_rad(q_after)))
                    )
                    self.max_roll_deg = max(self.max_roll_deg, r_now_deg)
            elif not in_ground_contact:
                self.max_recovery_g = max(
                    self.max_recovery_g, float(np.linalg.norm(a_proper_b)) / G0
                )
                if self.vehicle.use_v60_core_physics:
                    if ft.dynamic_pressure_pa >= 250.0 or float(p_after[2]) <= 52_000.0:
                        self.max_roll_deg = max(
                            self.max_roll_deg,
                            abs(degrees(roll_angle_az_rad(q_after, pv2.launch_azimuth_deg))),
                        )
                else:
                    self.max_roll_deg = max(
                        self.max_roll_deg, abs(degrees(roll_angle_rad(q_after)))
                    )

            ang_acc_vec = (om_after - self._prev_omega_b) / dt
            ang_acc = degrees(float(np.linalg.norm(ang_acc_vec)))
            if not in_ground_contact:
                self.max_rate_deg_s = max(
                    self.max_rate_deg_s, degrees(float(np.linalg.norm(om_after)))
                )
                in_fault_window = False
                if self.fault_model is not None:
                    t_eo_f = self.fault_model.engine_out_triggered_time_s
                    t_fj_f = self.fault_model.fin_jam_triggered_time_s
                    if t_eo_f is not None and t_eo_f <= self.time_s <= t_eo_f + 0.35:
                        in_fault_window = True
                    if t_fj_f is not None and t_fj_f <= self.time_s <= t_fj_f + 0.35:
                        in_fault_window = True
                if in_fault_window:
                    self.fault_transient_peak_accel_deg_s2 = max(
                        self.fault_transient_peak_accel_deg_s2, ang_acc
                    )
                elif self.separation_time_s is None or self.time_s > self.separation_time_s + 0.20:
                    prev_ph = self.phase_max_accel_deg_s2.get(self.phase, 0.0)
                    if ang_acc > prev_ph:
                        self.phase_max_accel_deg_s2[self.phase] = ang_acc
                    if ang_acc > self.max_accel_deg_s2:
                        self.max_accel_deg_s2 = ang_acc
                        self.max_accel_time_s = self.time_s
                        self.max_accel_phase = self.phase
                        self.max_accel_q_pa = float(ft.dynamic_pressure_pa)
                        self.max_accel_alt_m = float(p_after[2])
                        self.max_accel_axes_deg_s2 = (
                            degrees(float(ang_acc_vec[0])),
                            degrees(float(ang_acc_vec[1])),
                            degrees(float(ang_acc_vec[2])),
                        )
                        self.max_accel_omega_deg_s = (
                            degrees(float(om_after[0])),
                            degrees(float(om_after[1])),
                            degrees(float(om_after[2])),
                        )
                        self.max_accel_tau_total_nm = (
                            float(tau_b[0]),
                            float(tau_b[1]),
                            float(tau_b[2]),
                        )
                        self.max_accel_tau_fin_nm = (
                            float(ft.fin_torque_body_nm[0]),
                            float(ft.fin_torque_body_nm[1]),
                            float(ft.fin_torque_body_nm[2]),
                        )
                        self.max_accel_tau_rcs_nm = (
                            float(rcs_cmd[0]),
                            float(rcs_cmd[1]),
                            float(rcs_cmd[2]),
                        )
                        self.max_accel_fin_deg = (
                            degrees(self.fin_deflection[0]),
                            degrees(self.fin_deflection[1]),
                            degrees(self.fin_deflection[2]),
                            degrees(self.fin_deflection[3]),
                        )
                        self.max_accel_cmd_fin_deg = (
                            degrees(float(cmd.fin_deflection_rad[0])),
                            degrees(float(cmd.fin_deflection_rad[1])),
                            degrees(float(cmd.fin_deflection_rad[2])),
                            degrees(float(cmd.fin_deflection_rad[3])),
                        )
                        self.max_accel_roll_deg = degrees(roll_angle_rad(q_after))
            self._prev_omega_b = om_after.copy()
            self.max_gimbal_deg = max(
                self.max_gimbal_deg, degrees(hypot(self.gimbal[0], self.gimbal[1]))
            )
            self.max_fin_hinge_nm = max(self.max_fin_hinge_nm, max(ft.fin_hinge_nm))

            self._check_separation(ft.dynamic_pressure_pa, ft.total_alpha_deg)
            if self.done:
                return
            if self.vehicle.use_v60_core_physics:
                mp = self.body.current_mass_props

            if in_contact_zone:
                cs = self.body.sample_contact()
                self._last_contact = cs
                if cs.body_ground_collision:
                    self.body_ground_collision = True
                    self.standing_stable = False
                    self.outcome = "body_ground_collision"
                    return
                if cs.ocean_ground_contact and self.mission_mode == "ASDS":
                    self.asds_ocean_contact = True
                    self.body_ground_collision = True
                    self.standing_stable = False
                    self.outcome = "ocean_miss"
                    return
                if cs.any_contact:
                    if self.touchdown_time_s is None:
                        self.touchdown_time_s = self.time_s
                        self._record_first_contact()
                    self.max_leg_stroke_m = max(self.max_leg_stroke_m, max(cs.leg_stroke_m))
                    self.max_leg_force_n = max(self.max_leg_force_n, max(cs.leg_normal_n))
                    self.max_contact_load_g = max(self.max_contact_load_g, cs.contact_load_g)
                    if self.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT":
                        # Ocean soft splashdown terminates immediately upon z=0 contact (CDR §4.3)
                        splash_ok = (
                            self.first_contact_record is not None
                            and all(self.first_contact_record["criteria"].values())
                            and not self.body_ground_collision
                        )
                        self.standing_stable = splash_ok
                        self.outcome = "splashdown_abort" if splash_ok else "hard_splashdown"
                        return

                if self.touchdown_time_s is not None:
                    if self.mission_mode == "ASDS" and self.asds_wave is not None:
                        deck_chk = self.asds_wave.evaluate(self.time_s)
                        r_wb_chk = quat_to_rotmat(q_after)
                        n_chk = np.asarray(deck_chk.normal_enu, dtype=np.float64)
                        tilt_now = degrees(acos(max(-1.0, min(1.0, float(r_wb_chk[:, 2] @ n_chk)))))
                    else:
                        deck_chk = None
                        r_wb_chk = None
                        tilt_now = degrees(tilt_angle_rad(q_after))
                    self.post_contact_max_tilt_deg = max(self.post_contact_max_tilt_deg, tilt_now)
                    if tilt_now > 35.0:
                        self.standing_stable = False
                        self.outcome = "tip_over"
                        return
                    if pv2.chopstick_catch_enabled:
                        if self.chopstick_arms.caught_stable or (
                            self.time_s - self.touchdown_time_s
                            >= self.chopstick_arms.cfg.settle_duration_s + 0.5
                        ):
                            stable = (
                                (not self.body_ground_collision)
                                and self.chopstick_arms.caught_stable
                                and self.engine_throttle <= 1e-3
                            )
                            self.chopstick_caught_stable = stable
                            self.standing_stable = stable
                            self.outcome = "caught" if stable else "catch_unstable"
                            return
                    elif (
                        self.time_s - self.touchdown_time_s
                        >= self.vehicle.landing_gear.settle_duration_s
                    ):
                        gear = self.vehicle.landing_gear
                        spd_lim = gear.max_standing_speed_m_s
                        rate_lim = gear.max_standing_rate_deg_s
                        if deck_chk is not None and r_wb_chk is not None:
                            p_dk = np.asarray(deck_chk.pos_enu_m, dtype=np.float64)
                            v_dk = np.asarray(deck_chk.vel_enu_m_s, dtype=np.float64)
                            om_dk = np.asarray(deck_chk.omega_world_rad_s, dtype=np.float64)
                            dp_dk = p_after - p_dk
                            dp_loc = deck_chk.rot_wb.T @ dp_dk
                            v_dk_com = v_dk + np.cross(om_dk, dp_dk)
                            spd = float(np.linalg.norm(v_after - v_dk_com))
                            rate = degrees(float(np.linalg.norm(om_after - r_wb_chk.T @ om_dk)))
                            inside_deck = (
                                abs(float(dp_loc[0])) <= self.physics_v2.asds_deck_half_x_m - 1.5
                                and abs(float(dp_loc[1]))
                                <= self.physics_v2.asds_deck_half_y_m - 1.5
                            )
                            on_deck_ok = (
                                cs.asds_deck_contact
                                and (not cs.ocean_ground_contact)
                                and inside_deck
                            )
                            # Moving 6DOF ocean ship elastic-strut wave-heave standing envelope
                            spd_lim = 0.45
                            rate_lim = 1.80
                        else:
                            spd = float(np.linalg.norm(v_after))
                            rate = degrees(float(np.linalg.norm(om_after)))
                            on_deck_ok = True
                        grounded_strokes = [
                            cs.leg_stroke_m[li] for li in range(4) if cs.leg_in_contact[li]
                        ]
                        legs_down = len(grounded_strokes)
                        max_grounded_stroke = max(grounded_strokes) if grounded_strokes else 0.0
                        collet_tilt_lim = 2.5 if deck_chk is not None else 3.5
                        legs_grounded_ok = (
                            (legs_down == 4)
                            or (
                                self.vehicle.use_v60_core_physics
                                and self.physics_v2.use_hydraulic_lockout
                                and legs_down >= 3
                                and max_grounded_stroke >= 0.05
                                and tilt_now <= collet_tilt_lim
                            )
                            or (
                                self.vehicle.use_v60_core_physics
                                and self.physics_v2.use_hydraulic_lockout
                                and ((deck_chk is None) or self._octagrabber_engaged)
                                and legs_down >= 2
                                and max_grounded_stroke >= 0.05
                                and tilt_now <= collet_tilt_lim
                                and spd <= 0.15
                                and rate <= 0.8
                            )
                            or (
                                self.vehicle.use_v60_core_physics
                                and self.physics_v2.use_hydraulic_lockout
                                and (deck_chk is None)
                                and legs_down >= 1
                                and max_grounded_stroke >= 0.05
                                and tilt_now <= 2.0
                                and spd <= 0.05
                                and rate <= 0.25
                            )
                        )
                        self.standing_stable = (
                            not self.body_ground_collision
                            and on_deck_ok
                            and self.engine_throttle <= 1e-3
                            and tilt_now <= gear.max_standing_tilt_deg
                            and spd <= spd_lim
                            and rate <= rate_lim
                            and legs_grounded_ok
                        )
                        if (
                            (not self.standing_stable)
                            and (not self.body_ground_collision)
                            and on_deck_ok
                            and self.engine_throttle <= 1e-3
                            and tilt_now <= 2.0
                            and spd <= 0.05
                            and rate <= 0.25
                            and (not legs_grounded_ok)
                            and (
                                self.time_s - self.touchdown_time_s < gear.settle_duration_s + 0.15
                            )
                        ):
                            pass
                        else:
                            self.outcome = "landed" if self.standing_stable else "standing_unstable"
                            return

            eff_deadline = (
                max(self.config.deadline_s, 800.0)
                if self.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT"
                else self.config.deadline_s
            )
            if self.time_s >= eff_deadline:
                self.outcome = "timeout"
                return

        # Track per-phase stats & record 50 Hz replay frame
        ps = self.phase_stats.setdefault(
            self.phase,
            {
                "start_s": self.time_s - duration_s,
                "end_s": self.time_s,
                "max_throttle": 0.0,
                "max_throttle_cmd": 0.0,
                "steps": 0,
            },
        )
        ps["end_s"] = self.time_s
        ps["max_throttle"] = max(ps["max_throttle"], self.engine_throttle)
        ps["max_throttle_cmd"] = max(ps["max_throttle_cmd"], cmd.throttle_cmd)
        ps["steps"] += 1

        # v8.2 Hard Certification Gate telemetry (1:1 mirror of episode_runner.hpp)
        if self.leg_deploy_start_time_s is None and self.gear_extension > 0.01:
            self.leg_deploy_start_time_s = self.time_s
        if last_ft is not None:
            p_m, v_m, _, _ = self.body.get_com_state()
            if self.phase == "aero_glide" and last_ft.dynamic_pressure_pa >= 150.0:
                if last_ft.total_alpha_deg > self.peak_glide_alpha_deg:
                    self.peak_glide_alpha_deg = float(last_ft.total_alpha_deg)
                if (
                    last_ft.mach < 0.90
                    and last_ft.dynamic_pressure_pa >= 1_000.0
                    and float(p_m[2]) < 14_000.0
                ):
                    self.subsonic_glide_alpha_sum += float(last_ft.total_alpha_deg)
                    self.subsonic_glide_ticks += 1
            elif self.phase == "landing_burn" and self.touchdown_time_s is None:
                self.landing_burn_duration_s += duration_s
                z_surf_m = 0.0
                vz_surf_m = 0.0
                if self.asds_wave is not None and self.mission_mode == "ASDS":
                    dk_m = self.asds_wave.evaluate(self.time_s)
                    z_surf_m = float(dk_m.pos_enu_m[2])
                    vz_surf_m = float(dk_m.vel_enu_m_s[2])
                h_agl_rel = (
                    float(p_m[2])
                    - self.body.current_mass_props.cg_station_m
                    + self.vehicle.landing_gear.foot_station_m
                ) - z_surf_m
                vz_rel = float(v_m[2]) - vz_surf_m
                if h_agl_rel < 150.0:
                    if vz_rel > 0.05:
                        self.climb_duration_s += duration_s
                    if h_agl_rel > 1.5 and vz_rel > -1.0:
                        self.hover_duration_s += duration_s
                    if h_agl_rel > 5.0 and vz_rel > -2.5:
                        self.crawl_duration_s += duration_s

        if (
            self.config.record_replay
            and self.time_s >= self._next_replay_s - 1e-9
            and last_ft is not None
        ):
            p_base, q_b = self.body.get_base_pose()
            p_com, v_com, _, om_b = self.body.get_com_state()
            up_pos, up_quat = self._upper_stage_pose_at(self.time_s)
            v2_replay = self.physics_v2.any_enabled() or self.config.gnc_v2.any_enabled()
            eng_thr_7: tuple[float, float, float, float, float, float, float] | None = None
            if v2_replay:
                if self.fault_model is not None:
                    eng_thr_7 = self._last_engine_throttles_7
                else:
                    mask_7 = default_engine_mask_for_count(self.active_engines)
                    per_e = (
                        min(1.0, self.engine_throttle * (7.0 / max(self.active_engines, 1)))
                        if self.active_engines > 0
                        else 0.0
                    )
                    eng_thr_7 = tuple(per_e if m else 0.0 for m in mask_7)  # type: ignore[assignment]
            deck_rep = self.asds_wave.evaluate(self.time_s) if self.asds_wave is not None else None
            # B18: Real Air-Data Computer AoA gating (q >= 150 Pa & V >= 15 m/s) & exact foot AGL
            v_rep_mag = float(np.linalg.norm(v_com))
            adc_aoa_ok = (last_ft.dynamic_pressure_pa >= 150.0) and (v_rep_mag >= 15.0)
            rep_alpha_deg = (
                (last_ft.total_alpha_deg if adc_aoa_ok else 0.0)
                if self.vehicle.use_v60_core_physics
                else last_ft.total_alpha_deg
            )
            foot_agl_val: float | None = None
            if self.vehicle.use_v60_core_physics:
                if self.on_pad or self._last_contact.any_contact:
                    foot_agl_val = 0.0
                else:
                    r_wb_rep = quat_to_rotmat(q_b)
                    ge_ext = self.gear_extension
                    z_foot_rep = (
                        float(p_base[2])
                        + float(r_wb_rep[2, 2])
                        * (self.vehicle.landing_gear.foot_station_m * ge_ext)
                        - (abs(float(r_wb_rep[2, 0])) + abs(float(r_wb_rep[2, 1])))
                        * (self.vehicle.landing_gear.half_span_m * ge_ext)
                    )
                    z_ref_rep = (
                        float(deck_rep.pos_enu_m[2])
                        if (
                            deck_rep is not None
                            and (not self.upper_attached)
                            and float(p_base[2]) < 5_000.0
                        )
                        else 0.0
                    )
                    foot_agl_val = max(0.0, z_foot_rep - z_ref_rep)
            self.replay_frames.append(
                ReplayFrame3D(
                    time_s=self.time_s,
                    phase=self.phase,
                    pos_enu_m=(float(p_com[0]), float(p_com[1]), float(p_com[2])),
                    quat_wxyz=(float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3])),
                    vel_enu_m_s=(float(v_com[0]), float(v_com[1]), float(v_com[2])),
                    omega_body_rad_s=(float(om_b[0]), float(om_b[1]), float(om_b[2])),
                    throttle=self.engine_throttle,
                    active_engines=self.active_engines,
                    gimbal_rad=(self.gimbal[0], self.gimbal[1]),
                    rcs_torque_nm=self._last_applied_rcs_nm,
                    fin_extension=self.fin_extension,
                    fin_deflection_rad=(
                        self.fin_deflection[0],
                        self.fin_deflection[1],
                        self.fin_deflection[2],
                        self.fin_deflection[3],
                    ),
                    gear_extension=self.gear_extension,
                    leg_stroke_m=self._last_contact.leg_stroke_m,
                    dynamic_pressure_pa=last_ft.dynamic_pressure_pa,
                    mach=last_ft.mach,
                    alpha_deg=rep_alpha_deg,
                    main_propellant_kg=self.main_prop_kg,
                    rcs_propellant_kg=self.rcs_prop_kg,
                    upper_attached=self.upper_attached,
                    upper_pos_enu_m=up_pos,
                    upper_quat_wxyz=up_quat,
                    base_pos_enu_m=(float(p_base[0]), float(p_base[1]), float(p_base[2])),
                    cg_station_m=self.body.current_mass_props.cg_station_m,
                    heat_flux_w_m2=last_ft.heat_flux_w_m2,
                    engine_throttles_7=eng_thr_7,
                    flex_tip_deflection_m=self._last_flex_tip_xy_m if v2_replay else None,
                    gps_blackout=self._last_gps_blackout if v2_replay else None,
                    fdir_state=self.fdir_state if v2_replay else None,
                    mpc_solve_ms=self._step_mpc_solve_ms if v2_replay else None,
                    ground_effect_force_n=self._last_ge_force_n if v2_replay else None,
                    mpc_predicted_traj_enu=self._step_mpc_traj_enu if v2_replay else None,
                    deck_pos_enu_m=deck_rep.pos_enu_m if deck_rep is not None else None,
                    deck_quat_wxyz=deck_rep.quat_wxyz if deck_rep is not None else None,
                    deck_vel_enu_m_s=deck_rep.vel_enu_m_s if deck_rep is not None else None,
                    deck_omega_enu_rad_s=(
                        deck_rep.omega_world_rad_s if deck_rep is not None else None
                    ),
                    leg_plastic_crush_m=(
                        (
                            float(self.body.leg_plastic_crush_m[0]),
                            float(self.body.leg_plastic_crush_m[1]),
                            float(self.body.leg_plastic_crush_m[2]),
                            float(self.body.leg_plastic_crush_m[3]),
                        )
                        if self.physics_v2.use_crush_core_gear
                        else None
                    ),
                    tps_temp_k=(
                        (
                            self._tps_5zone.temp_base_k
                            if self.vehicle.use_v50_full_thermo_tvc
                            else self._tps_model.temp_k
                        )
                        if self.physics_v2.tps_thermal_enabled
                        else None
                    ),
                    octagrabber_engaged=(
                        self.octagrabber_engaged
                        if (self.asds_wave is not None and self.vehicle.use_v50_full_thermo_tvc)
                        else None
                    ),
                    foot_agl_m=foot_agl_val,
                    adc_aoa_valid=adc_aoa_ok if self.vehicle.use_v60_core_physics else None,
                )
            )
            self._next_replay_s += self._replay_dt_s

    def summary(self) -> dict:
        self.body.set_freeflight_mode(False)
        s = self.vehicle.safety
        gear = self.vehicle.landing_gear
        eps = 1e-6
        pv2 = self.physics_v2
        sep_ok = self.separation_record is not None and all(
            self.separation_record["checks_before_separation"].values()
        )
        touch_ok = self.first_contact_record is not None and all(
            self.first_contact_record["criteria"].values()
        )
        is_pad_abort = self.outcome == "pad_abort"
        min_bend_sf = (
            self.flex_settings.allowable_bending_moment_nm / max(self.max_bending_moment_nm, 1.0)
            if pv2.flex_body
            else float("inf")
        )
        if is_pad_abort:
            pad_abort_safe = bool(
                self.on_pad
                and self.hold_down_clamped
                and self.engine_throttle <= 0.05
                and (not self.body_ground_collision)
            )
            pad_abort_justified = bool(
                self.fault_model is not None
                and self.fault_model.engine_out_triggered_time_s is not None
                and self.fault_model.engine_out_triggered_time_s < pv2.hold_down_duration_s
            )
            criteria = {
                "pad_abort_safe": pad_abort_safe,
                "pad_abort_justified": pad_abort_justified,
                "dynamic_pressure": self.max_q_pa <= s.max_q_pa + eps,
                "feed_inventory": self.feed_inventory_ok,
                "slosh_domain": self.slosh_domain_ok,
            }
            failed = [k for k, v in criteria.items() if not v]
            passed = len(failed) == 0
        else:
            criteria = {
                "dynamic_pressure": self.max_q_pa <= s.max_q_pa + eps,
                "entry_heat_flux": self.max_heat_flux_w_m2 <= s.max_heat_flux_w_m2 + eps,
                "ascent_q_alpha": self.max_q_alpha_kpa_deg <= s.max_q_alpha_kpa_deg + eps,
                "ascent_high_q_alpha": self.max_ascent_high_q_alpha_deg
                <= s.max_high_q_alpha_deg + eps,
                "ascent_axial_g": self.max_ascent_axial_g <= s.max_ascent_axial_g + eps,
                "flight_load_g": self.max_recovery_g <= s.max_recovery_flight_g + eps,
                "angular_rate": self.max_rate_deg_s <= s.max_angular_rate_deg_s + eps,
                "angular_acceleration": (
                    (
                        float(self.phase_max_accel_deg_s2.get("ascent", 0.0))
                        <= s.max_angular_acceleration_deg_s2 + eps
                        and max(
                            (
                                float(v)
                                for k, v in self.phase_max_accel_deg_s2.items()
                                if k != "ascent"
                            ),
                            default=0.0,
                        )
                        <= s.max_recovery_angular_acceleration_deg_s2 + eps
                    )
                    if s.max_recovery_angular_acceleration_deg_s2 is not None
                    else (self.max_accel_deg_s2 <= s.max_angular_acceleration_deg_s2 + eps)
                ),
                "gimbal": self.max_gimbal_deg <= self.vehicle.propulsion.gimbal_limit_deg + eps,
                "fin_hinge": self.max_fin_hinge_nm
                <= self.vehicle.fins.per_fin_hinge_limit_nm + eps,
                "feed_inventory": self.feed_inventory_ok,
                "slosh_domain": self.slosh_domain_ok,
                "separation": sep_ok,
                "upper_stage_orbit": bool(
                    self.upper_orbit_result and self.upper_orbit_result.orbit_inserted
                ),
                "touchdown": touch_ok,
                "leg_stroke": self.max_leg_stroke_m <= gear.max_leg_stroke_m + eps,
                "leg_force": self.max_leg_force_n <= gear.max_leg_force_n + eps,
                "contact_load_g": self.max_contact_load_g <= gear.max_contact_load_g + eps,
                "engine_off_standing": bool(self.standing_stable),
            }
            if pv2.flex_body:
                # Criterion #20 (CDR §2.1): Structural integrity (tip deflection & bending SF)
                criteria["structural_integrity"] = (
                    self.max_flex_tip_deflection_m <= self.flex_settings.max_tip_deflection_m + eps
                    and min_bend_sf >= self.flex_settings.min_bending_safety_factor - eps
                )
            if pv2.any_enabled():
                # Criterion #21 (CDR §2.1): All-flight roll stability <= 5.0 deg
                criteria["roll_stability"] = self.max_roll_deg <= 5.0 + eps
            if self.fault_model is not None and self.fault_model.first_fault_time_s is not None:
                criteria["fault_transient_accel"] = (
                    self.fault_transient_peak_accel_deg_s2 <= 25.0 + eps
                )
            if pv2.tower_clearance_enabled:
                criteria["tower_clearance"] = self.min_tower_clearance_m >= 0.5 - eps
            if pv2.pogo_enabled:
                criteria["pogo_stability"] = self.peak_pogo_g <= 0.50 + eps
            if pv2.tps_thermal_enabled:
                criteria["tps_thermal"] = self.peak_tps_temp_k <= pv2.tps_max_temp_k + eps
                if (
                    self.config.gnc_v2.use_v65_autonomy_fdir
                    and self.vehicle.use_v50_full_thermo_tvc
                ):
                    criteria["tps_5zone_thermal"] = (
                        self.peak_tps_temp_k <= 1_550.0 + eps
                        and self.peak_tps_nozzle_k <= 1_550.0 + eps
                        and self.peak_tps_fin_le_k <= 1_450.0 + eps
                        and self.peak_tps_interstage_k <= 950.0 + eps
                        and self.peak_tps_tank_wall_k <= 500.0 + eps
                    )
            if pv2.fts_corridor_enabled:
                criteria["fts_corridor"] = (
                    self.max_fts_corridor_err_m <= pv2.fts_corridor_half_width_m + eps
                )
            if pv2.chopstick_catch_enabled:
                criteria["chopstick_arm_stroke"] = (
                    self.chopstick_max_arm_stroke_m
                    <= self.chopstick_arms.cfg.max_arm_stroke_m + eps
                )
                criteria["chopstick_pin_load"] = (
                    self.chopstick_max_pin_load_n <= self.chopstick_arms.cfg.max_pin_load_n + eps
                )
                criteria["chopstick_caught_stable"] = bool(self.chopstick_caught_stable)
            if self.scenario.expected_mission_mode == "PAD_ABORT":
                criteria["pad_abort_executed"] = False
            if (
                self.config.gnc_v2.use_v82_zerohover_glide
                and self.mission_mode != "DOWNRANGE_SPLASHDOWN_ABORT"
                and (not pv2.chopstick_catch_enabled)
                and (not pv2.gear_deploy_fail)
            ):
                is_asds_v82 = self.mission_mode == "ASDS"
                fc_v82 = self.first_contact_record or {}
                vz_td_v82 = abs(float(fc_v82.get("vertical_foot_speed_m_s") or 99.0))
                criteria["v82_zero_climb"] = self.climb_duration_s <= 0.0 + eps
                criteria["v82_zero_hover"] = self.hover_duration_s <= 0.50 + eps
                criteria["v82_zero_crawl"] = (
                    self.crawl_duration_s <= (2.50 if is_asds_v82 else 1.50) + eps
                )
                criteria["v82_landing_burn_time"] = (
                    self.landing_burn_duration_s <= (36.0 if is_asds_v82 else 31.0) + eps
                )
                criteria["v82_touchdown_vz"] = vz_td_v82 <= s.max_v82_touchdown_vz_m_s + eps
                if pv2.pogo_enabled:
                    criteria["v82_pogo_strict"] = self.peak_pogo_g <= 0.25 + eps
                if pv2.use_v70_ocean_physics:
                    criteria["v82_ali_thermal"] = self.peak_ali_inner_wall_k <= 440.0 + eps
                    criteria["v82_strut_binding"] = self.max_strut_binding_ratio < 1.0
            failed = [k for k, v in criteria.items() if not v]
            is_abort = self.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT"
            expected_ok_outcome = (
                "splashdown_abort"
                if is_abort
                else ("caught" if pv2.chopstick_catch_enabled else "landed")
            )
            passed = (self.outcome == expected_ok_outcome) and (len(failed) == 0)
        fc = self.first_contact_record or {}
        p_end, v_end, q_end, om_end = self.body.get_com_state()
        if self.mission_mode == "ASDS" and self.asds_wave is not None:
            dk_end = self.asds_wave.evaluate(self.time_s)
            r_wb_end = quat_to_rotmat(q_end)
            p_dk_e = np.asarray(dk_end.pos_enu_m, dtype=np.float64)
            v_dk_e = np.asarray(dk_end.vel_enu_m_s, dtype=np.float64)
            om_dk_e = np.asarray(dk_end.omega_world_rad_s, dtype=np.float64)
            final_spd_m_s = float(
                np.linalg.norm(v_end - (v_dk_e + np.cross(om_dk_e, p_end - p_dk_e)))
            )
            final_rate_deg_s = degrees(float(np.linalg.norm(om_end - r_wb_end.T @ om_dk_e)))
            final_tilt_deg = degrees(
                acos(
                    max(
                        -1.0,
                        min(
                            1.0,
                            float(r_wb_end[:, 2] @ np.asarray(dk_end.normal_enu, dtype=np.float64)),
                        ),
                    )
                )
            )
        else:
            final_spd_m_s = float(np.linalg.norm(v_end))
            final_rate_deg_s = degrees(float(np.linalg.norm(om_end)))
            final_tilt_deg = degrees(tilt_angle_rad(q_end))
        if is_pad_abort:
            catastrophic = not criteria["pad_abort_safe"]
        else:
            catastrophic = (
                self.outcome
                in {
                    "body_ground_collision",
                    "tip_over",
                    "numerical_divergence",
                    "timeout",
                    "separation_gate_missed",
                    "hard_splashdown",
                    "ocean_miss",
                }
                or (not criteria["upper_stage_orbit"])
                or (not criteria.get("structural_integrity", True))
                or (pv2.tower_clearance_enabled and self.min_tower_clearance_m < 0.0)
                or (float(fc.get("vertical_foot_speed_m_s") or 0.0) > 3.5)
            )
        has_v32_phys = any(
            (
                pv2.hold_down_enabled,
                pv2.tower_clearance_enabled,
                pv2.ullage_enabled,
                pv2.pogo_enabled,
                pv2.transonic_cp_jump_enabled,
                pv2.tps_thermal_enabled,
                pv2.fts_corridor_enabled,
                abs(pv2.launch_azimuth_deg - 90.0) > 1e-6,
            )
        )
        outcome_tier = (
            "NOMINAL_PASS" if passed else ("DESTROYED" if catastrophic else "SURVIVED_OUT_OF_SPEC")
        )
        # L16.2: Continuous normalized safety margins (+ = safe headroom, 0 = limit, - = violation)
        criteria_margins: dict[str, float] = {
            "dynamic_pressure": (s.max_q_pa - self.max_q_pa) / max(s.max_q_pa, 1.0),
        }
        if not is_pad_abort:
            criteria_margins.update(
                {
                    "entry_heat_flux": (s.max_heat_flux_w_m2 - self.max_heat_flux_w_m2)
                    / max(s.max_heat_flux_w_m2, 1.0),
                    "ascent_q_alpha": (s.max_q_alpha_kpa_deg - self.max_q_alpha_kpa_deg)
                    / max(s.max_q_alpha_kpa_deg, 1.0),
                    "ascent_high_q_alpha": (
                        s.max_high_q_alpha_deg - self.max_ascent_high_q_alpha_deg
                    )
                    / max(s.max_high_q_alpha_deg, 1.0),
                    "ascent_axial_g": (s.max_ascent_axial_g - self.max_ascent_axial_g)
                    / max(s.max_ascent_axial_g, 1.0),
                    "flight_load_g": (s.max_recovery_flight_g - self.max_recovery_g)
                    / max(s.max_recovery_flight_g, 1.0),
                    "angular_rate": (s.max_angular_rate_deg_s - self.max_rate_deg_s)
                    / max(s.max_angular_rate_deg_s, 1.0),
                    "angular_acceleration": (
                        min(
                            (
                                s.max_angular_acceleration_deg_s2
                                - float(self.phase_max_accel_deg_s2.get("ascent", 0.0))
                            )
                            / max(s.max_angular_acceleration_deg_s2, 1.0),
                            (
                                s.max_recovery_angular_acceleration_deg_s2
                                - max(
                                    (
                                        float(v)
                                        for k, v in self.phase_max_accel_deg_s2.items()
                                        if k != "ascent"
                                    ),
                                    default=0.0,
                                )
                            )
                            / max(s.max_recovery_angular_acceleration_deg_s2, 1.0),
                        )
                        if s.max_recovery_angular_acceleration_deg_s2 is not None
                        else (
                            (s.max_angular_acceleration_deg_s2 - self.max_accel_deg_s2)
                            / max(s.max_angular_acceleration_deg_s2, 1.0)
                        )
                    ),
                    "gimbal": (self.vehicle.propulsion.gimbal_limit_deg - self.max_gimbal_deg)
                    / max(self.vehicle.propulsion.gimbal_limit_deg, 1.0),
                    "fin_hinge": (self.vehicle.fins.per_fin_hinge_limit_nm - self.max_fin_hinge_nm)
                    / max(self.vehicle.fins.per_fin_hinge_limit_nm, 1.0),
                    "leg_stroke": (gear.max_leg_stroke_m - self.max_leg_stroke_m)
                    / max(gear.max_leg_stroke_m, 1e-6),
                    "leg_force": (gear.max_leg_force_n - self.max_leg_force_n)
                    / max(gear.max_leg_force_n, 1.0),
                    "contact_load_g": (gear.max_contact_load_g - self.max_contact_load_g)
                    / max(gear.max_contact_load_g, 1.0),
                }
            )
            if fc:
                if (
                    self.mission_mode != "DOWNRANGE_SPLASHDOWN_ABORT"
                    and fc.get("position_error_m") is not None
                ):
                    pos_lim = (
                        float(s.max_position_error_m)
                        if self.vehicle.aerodynamics.ascent_slender_lift_slope > 0.0
                        else (2.5 if self.mission_mode == "ASDS" else float(s.max_position_error_m))
                    )
                    criteria_margins["position_error"] = (
                        pos_lim - float(fc["position_error_m"])
                    ) / max(pos_lim, 1e-6)
                if fc.get("vertical_foot_speed_m_s") is not None:
                    criteria_margins["vertical_foot_speed"] = (
                        s.max_vertical_foot_speed_m_s - float(fc["vertical_foot_speed_m_s"])
                    ) / max(s.max_vertical_foot_speed_m_s, 1e-6)
                if fc.get("horizontal_foot_speed_m_s") is not None:
                    criteria_margins["horizontal_foot_speed"] = (
                        s.max_horizontal_contact_speed_m_s - float(fc["horizontal_foot_speed_m_s"])
                    ) / max(s.max_horizontal_contact_speed_m_s, 1e-6)
                if fc.get("tilt_deg") is not None:
                    criteria_margins["touchdown_tilt"] = (
                        s.max_contact_tilt_deg - float(fc["tilt_deg"])
                    ) / max(s.max_contact_tilt_deg, 1e-6)
                if fc.get("contact_rate_deg_s") is not None:
                    criteria_margins["contact_rate"] = (
                        s.max_contact_rate_deg_s - float(fc["contact_rate_deg_s"])
                    ) / max(s.max_contact_rate_deg_s, 1e-6)
            if pv2.flex_body:
                criteria_margins["structural_tip"] = (
                    self.flex_settings.max_tip_deflection_m - self.max_flex_tip_deflection_m
                ) / max(self.flex_settings.max_tip_deflection_m, 1e-6)
                if isfinite(min_bend_sf):
                    criteria_margins["structural_bending_sf"] = (
                        min_bend_sf - self.flex_settings.min_bending_safety_factor
                    ) / max(self.flex_settings.min_bending_safety_factor, 1e-6)
            if pv2.any_enabled():
                criteria_margins["roll_stability"] = (5.0 - self.max_roll_deg) / 5.0
            if pv2.tower_clearance_enabled and self.min_tower_clearance_m < 9e5:
                criteria_margins["tower_clearance"] = (self.min_tower_clearance_m - 0.5) / 0.5
            if pv2.pogo_enabled:
                pogo_lim = (
                    0.25
                    if (
                        self.vehicle.aerodynamics.ascent_slender_lift_slope > 0.0
                        and self.config.gnc_v2.use_v82_zerohover_glide
                    )
                    else 0.50
                )
                criteria_margins["pogo_stability"] = (pogo_lim - self.peak_pogo_g) / pogo_lim
            if pv2.tps_thermal_enabled:
                criteria_margins["tps_base_temp"] = (
                    pv2.tps_max_temp_k - self.peak_tps_temp_k
                ) / max(pv2.tps_max_temp_k, 1.0)
                if self.vehicle.use_v50_full_thermo_tvc:
                    criteria_margins["tps_nozzle_temp"] = (
                        1_550.0 - self.peak_tps_nozzle_k
                    ) / 1_550.0
                    criteria_margins["tps_fin_le_temp"] = (
                        1_450.0 - self.peak_tps_fin_le_k
                    ) / 1_450.0
                    criteria_margins["tps_interstage_temp"] = (
                        950.0 - self.peak_tps_interstage_k
                    ) / 950.0
                    criteria_margins["tps_tank_wall_temp"] = (
                        500.0 - self.peak_tps_tank_wall_k
                    ) / 500.0
            if pv2.fts_corridor_enabled:
                criteria_margins["fts_corridor"] = (
                    pv2.fts_corridor_half_width_m - self.max_fts_corridor_err_m
                ) / max(pv2.fts_corridor_half_width_m, 1.0)
        min_safety_margin = min(criteria_margins.values()) if criteria_margins else 0.0
        if not passed:
            min_safety_margin = min(min_safety_margin, -0.05)
        return {
            "version": "dm100_3d_mujoco",
            "scenario": self.scenario.name,
            "outcome": self.outcome,
            "mission_mode": self.mission_mode,
            "fdir_state": self.fdir_state,
            "catastrophic_failure": catastrophic,
            "outcome_tier": outcome_tier,
            "requirements_passed": passed,
            "criteria": criteria,
            "failed_criteria": failed,
            "criteria_margins": criteria_margins,
            "min_safety_margin": float(min_safety_margin),
            "flight_time_s": self.time_s,
            "touchdown_time_s": self.touchdown_time_s,
            "restarts_used": self.restarts_used,
            "main_remaining_kg": self.main_prop_kg,
            "rcs_remaining_kg": self.rcs_prop_kg,
            "position_error_m": fc.get("position_error_m"),
            "pos_xy_m": fc.get("pos_xy_m"),
            "final_pos_xy_m": [float(p_end[0]), float(p_end[1])],
            "vertical_foot_speed_m_s": fc.get("vertical_foot_speed_m_s"),
            "horizontal_foot_speed_m_s": fc.get("horizontal_foot_speed_m_s"),
            "tilt_deg": fc.get("tilt_deg"),
            "contact_rate_deg_s": fc.get("contact_rate_deg_s"),
            "peak_dynamic_pressure_pa": self.max_q_pa,
            "peak_heat_flux_w_m2": self.max_heat_flux_w_m2,
            "peak_ascent_axial_g": self.max_ascent_axial_g,
            "peak_recovery_g": self.max_recovery_g,
            "peak_angular_rate_deg_s": self.max_rate_deg_s,
            "peak_angular_acceleration_deg_s2": self.max_accel_deg_s2,
            "peak_ascent_xray": {
                "hqa_deg": self.max_ascent_high_q_alpha_deg,
                "hqa_time_s": self.max_hqa_time_s,
                "hqa_alt_m": self.max_hqa_alt_m,
                "hqa_q_pa": self.max_hqa_q_pa,
                "hqa_mach": self.max_hqa_mach,
                "hqa_vz_m_s": self.max_hqa_vz_m_s,
                "fts_time_s": self.max_fts_time_s,
                "fts_alt_m": self.max_fts_alt_m,
                "fts_q_pa": self.max_fts_q_pa,
            },
            "peak_angular_acceleration_info": {
                "time_s": self.max_accel_time_s,
                "phase": self.max_accel_phase,
                "q_pa": self.max_accel_q_pa,
                "alt_m": self.max_accel_alt_m,
                "axes_deg_s2": list(self.max_accel_axes_deg_s2),
                "omega_deg_s": list(self.max_accel_omega_deg_s),
                "tau_total_nm": list(self.max_accel_tau_total_nm),
                "tau_fin_nm": list(self.max_accel_tau_fin_nm),
                "tau_rcs_nm": list(self.max_accel_tau_rcs_nm),
                "fin_deg": list(self.max_accel_fin_deg),
                "cmd_fin_deg": list(self.max_accel_cmd_fin_deg),
                "roll_deg": self.max_accel_roll_deg,
                "by_phase_deg_s2": self.phase_max_accel_deg_s2,
            },
            "peak_roll_deg": self.max_roll_deg,
            "peak_fin_hinge_nm": self.max_fin_hinge_nm,
            "post_contact": {
                "max_leg_stroke_m": self.max_leg_stroke_m,
                "max_leg_force_n": self.max_leg_force_n,
                "max_contact_load_g": self.max_contact_load_g,
                "max_tilt_deg": self.post_contact_max_tilt_deg,
                "standing_stable": self.standing_stable,
                "final_speed_m_s": final_spd_m_s,
                "final_rate_deg_s": final_rate_deg_s,
                "final_tilt_deg": final_tilt_deg,
            },
            "asds_metrics": (
                {
                    "sea_state": self.physics_v2.asds_sea_state,
                    "hs_m": self.physics_v2.asds_hs_m,
                    "tp_s": self.physics_v2.asds_tp_s,
                    "wave_heading_deg": self.physics_v2.asds_wave_heading_deg,
                    "barge_heading_deg": self.physics_v2.asds_barge_heading_deg,
                    "anchor_xy_m": list(self.physics_v2.asds_anchor_xy_m),
                    "touchdown_deck_tilt_deg": self.asds_touchdown_deck_tilt_deg,
                    "touchdown_heave_m": self.asds_touchdown_heave_m,
                    "touchdown_heave_vel_m_s": self.asds_touchdown_heave_vel_m_s,
                    "ocean_contact": self.asds_ocean_contact,
                    "deck_friction_mu": self.physics_v2.asds_deck_friction_mu,
                    "directional_spread_deg": self.physics_v2.asds_directional_spread_deg,
                    "dp_drift_amp_m": self.physics_v2.asds_dp_drift_amp_m,
                    "octagrabber_engaged": self.octagrabber_engaged,
                    "octagrabber_engage_time_s": self.octagrabber_engage_time_s,
                }
                if self.asds_wave is not None
                else None
            ),
            "block2_gear_metrics": (
                {
                    "use_crush_core_gear": self.physics_v2.use_crush_core_gear,
                    "use_hydraulic_lockout": self.physics_v2.use_hydraulic_lockout,
                    "leg_plastic_crush_m": [float(v) for v in self.body.leg_plastic_crush_m],
                    "max_plastic_crush_m": max(float(v) for v in self.body.leg_plastic_crush_m),
                    "lockout_blend": float(self.body.lockout_blend),
                }
                if (self.physics_v2.use_crush_core_gear or self.physics_v2.use_hydraulic_lockout)
                else None
            ),
            "upper_stage_orbit": (
                {
                    "orbit_inserted": self.upper_orbit_result.orbit_inserted,
                    "burn1_duration_s": self.upper_orbit_result.burn1_duration_s,
                    "ignition_coast_s": self.vehicle.upper_stage.ignition_coast_s,
                    "sep_clearance_at_s2_ignition_m": self.sep_clearance_at_s2_ignition_m,
                    "peak_stage2_plume_force_n": self.peak_stage2_plume_force_n,
                    "final_apogee_km": self.upper_orbit_result.final_apogee_km,
                    "mean_radius_altitude_km": self.upper_orbit_result.mean_radius_altitude_km,
                    "mean_eccentricity": self.upper_orbit_result.mean_eccentricity,
                    "inclination_deg": self.upper_orbit_result.inclination_deg,
                    "upper_propellant_remaining_kg": (
                        self.upper_orbit_result.upper_propellant_remaining_kg
                    ),
                    "fairing_jettisoned": self.upper_orbit_result.fairing_jettisoned,
                    "deorbit_propellant_kg": self.upper_orbit_result.deorbit_propellant_kg,
                    "peak_axial_g": self.upper_orbit_result.peak_axial_g,
                    "replay_samples_count": len(self.upper_orbit_result.replay_samples),
                    **(
                        {
                            "payload_mass_kg": self.upper_orbit_result.payload_mass_kg,
                            "burn2_duration_s": self.upper_orbit_result.burn2_duration_s,
                            "coast_duration_s": self.upper_orbit_result.coast_duration_s,
                            "nodal_period_s": self.upper_orbit_result.nodal_period_s,
                            "inclination_error_deg": self.upper_orbit_result.inclination_error_deg,
                            "boiloff_lost_kg": self.upper_orbit_result.boiloff_lost_kg,
                            "chilldown_used_kg": self.upper_orbit_result.chilldown_used_kg,
                            "drag_dv_loss_m_s": self.upper_orbit_result.drag_dv_loss_m_s,
                            "backpressure_dv_loss_m_s": (
                                self.upper_orbit_result.backpressure_dv_loss_m_s
                            ),
                            "fairing_jettison_alt_km": (
                                self.upper_orbit_result.fairing_jettison_alt_km
                            ),
                            "fairing_jettison_heat_flux_w_m2": (
                                self.upper_orbit_result.fairing_jettison_heat_flux_w_m2
                            ),
                            "min_fairing_payload_clearance_m": (
                                self.upper_orbit_result.min_fairing_payload_clearance_m
                            ),
                            "deorbit_completed": self.upper_orbit_result.deorbit_completed,
                            "deorbit_burn_duration_s": (
                                self.upper_orbit_result.deorbit_burn_duration_s
                            ),
                            "deorbit_dv_m_s": self.upper_orbit_result.deorbit_dv_m_s,
                            "entry_interface_120km_fpa_deg": (
                                self.upper_orbit_result.entry_interface_120km_fpa_deg
                            ),
                            "spoua_footprint_3sigma_km": (
                                self.upper_orbit_result.spoua_footprint_3sigma_km
                            ),
                            "casualty_expectation_ec": (
                                self.upper_orbit_result.casualty_expectation_ec
                            ),
                        }
                        if self.vehicle.upper_stage.use_v70_6dof_upfg
                        else {}
                    ),
                }
                if self.upper_orbit_result is not None
                else None
            ),
            "v32_realism_metrics": (
                {
                    "hold_down_enabled": pv2.hold_down_enabled,
                    "pad_abort_triggered": self.pad_abort_triggered,
                    "min_tower_clearance_m": (
                        self.min_tower_clearance_m if self.min_tower_clearance_m < 9e5 else None
                    ),
                    "ullage_burns_completed": self.ullage_burns_completed,
                    "ullage_vapor_ingestion_events": self.ullage_vapor_ingestion_events,
                    "peak_pogo_g": self.peak_pogo_g,
                    "peak_tps_temp_k": self.peak_tps_temp_k,
                    "total_heat_load_mj_m2": self.total_heat_load_mj_m2,
                    "max_fts_corridor_err_m": self.max_fts_corridor_err_m,
                    "launch_azimuth_deg": pv2.launch_azimuth_deg,
                    **(
                        {
                            "peak_rcs_xy_nm": self.peak_rcs_xy_nm,
                            "peak_landing_rcs_xy_nm": self.peak_landing_rcs_xy_nm,
                            "rcs_pwm_pulse_count": self.rcs_pwm_pulse_count,
                            "peak_leg_aero_drag_n": self.peak_leg_aero_drag_n,
                            "peak_tps_nozzle_k": self.peak_tps_nozzle_k,
                            "peak_tps_fin_le_k": self.peak_tps_fin_le_k,
                            "peak_tps_interstage_k": self.peak_tps_interstage_k,
                            "peak_tps_tank_wall_k": self.peak_tps_tank_wall_k,
                            "total_cryo_boiloff_kg": self.total_cryo_boiloff_kg,
                            "min_ullage_temp_k": self.min_ullage_temp_k,
                            "total_chilldown_bleed_kg": self.total_chilldown_bleed_kg,
                            "peak_iop_force_n": self.peak_iop_force_n,
                            "peak_summerfield_sideload_n": self.peak_summerfield_sideload_n,
                            "peak_plasma_freq_ghz": self.peak_plasma_freq_ghz,
                            "peak_s2_plume_heat_w_m2": self.peak_s2_plume_heat_w_m2,
                            "min_ground_rho_ratio": self.min_ground_rho_ratio,
                            **(
                                {
                                    "peak_p_lox_bar": self.peak_p_lox_bar,
                                    "min_p_lox_bar": self.min_p_lox_bar,
                                    "peak_p_ch4_bar": self.peak_p_ch4_bar,
                                    "min_p_ch4_bar": self.min_p_ch4_bar,
                                    "final_p_lox_bar": self.final_p_lox_bar,
                                    "final_p_ch4_bar": self.final_p_ch4_bar,
                                    "min_npsha_m": (
                                        self.min_npsha_m if self.min_npsha_m < 99.0 else 25.0
                                    ),
                                    "cavitation_events": self.cavitation_events,
                                    "total_vented_kg": self.total_vented_kg,
                                    "passivation_completed": self.passivation_completed,
                                }
                                if self.config.gnc_v2.use_v65_thermo_prop
                                else {}
                            ),
                        }
                        if self.vehicle.use_v50_full_thermo_tvc
                        else {}
                    ),
                }
                if has_v32_phys
                else None
            ),
            "v40_chopstick_metrics": (
                {
                    "chopstick_catch_enabled": True,
                    "engaged": self.chopstick_engaged,
                    "caught_stable": self.chopstick_caught_stable,
                    "rail_height_m": pv2.chopstick_rail_height_m,
                    "pin_station_m": pv2.chopstick_pin_station_m,
                    "max_arm_stroke_m": self.chopstick_max_arm_stroke_m,
                    "max_pin_load_n": self.chopstick_max_pin_load_n,
                    "contact_pos_err_m": self.chopstick_contact_pos_err_m,
                    "contact_vz_m_s": self.chopstick_contact_vz_m_s,
                    "contact_tilt_deg": self.chopstick_contact_tilt_deg,
                }
                if pv2.chopstick_catch_enabled
                else None
            ),
            "v70_physics_metrics": (
                {
                    "peak_ali_inner_wall_k": self.peak_ali_inner_wall_k,
                    "cork_pyrolysis_absorbed_mj_m2": self.cork_pyrolysis_absorbed_mj_m2,
                    "peak_s2_sidewall_heat_w_m2": self.peak_s2_sidewall_heat_w_m2,
                    "peak_ground_vortex_n": self.peak_ground_vortex_n,
                    "max_radial_scrub_m": self.max_radial_scrub_m,
                    "max_strut_binding_ratio": self.max_strut_binding_ratio,
                    "flight_fatigue_damage_d": self.flight_fatigue_damage_d,
                    "peak_torsion_deg": self.peak_torsion_deg,
                    "barge_dp_drift_m": self.barge_dp_drift_m,
                    "barge_dp_power_kw": self.barge_dp_power_kw,
                    "barge_peak_impact_heave_dip_m": self.barge_peak_impact_heave_dip_m,
                    "barge_peak_impact_heel_deg": self.barge_peak_impact_heel_deg,
                    "peak_slosh_mode2_freq_hz": self.peak_slosh_mode2_freq_hz,
                    "srp_spm_active": self.srp_spm_active,
                }
                if pv2.use_v70_ocean_physics
                else None
            ),
            "v82_zerohover_glide_metrics": (
                {
                    "climb_duration_s": self.climb_duration_s,
                    "hover_duration_s": self.hover_duration_s,
                    "crawl_duration_s": self.crawl_duration_s,
                    "landing_burn_duration_s": self.landing_burn_duration_s,
                    "leg_deploy_start_time_s": self.leg_deploy_start_time_s,
                    "leg_deploy_before_td_s": (
                        (self.touchdown_time_s - self.leg_deploy_start_time_s)
                        if (
                            self.touchdown_time_s is not None
                            and self.leg_deploy_start_time_s is not None
                        )
                        else None
                    ),
                    "peak_glide_alpha_deg": self.peak_glide_alpha_deg,
                    "mean_subsonic_glide_alpha_deg": (
                        self.subsonic_glide_alpha_sum / self.subsonic_glide_ticks
                        if self.subsonic_glide_ticks > 0
                        else 0.0
                    ),
                }
                if self.config.gnc_v2.use_v82_zerohover_glide
                else None
            ),
            "physics_v2_metrics": (
                {
                    "peak_srp_drag_reduction": self.peak_srp_drag_reduction,
                    "peak_ground_effect_n": self.peak_ground_effect_n,
                    "peak_dual_slosh_force_n": self.peak_dual_slosh_force_n,
                    "max_flex_tip_deflection_m": self.max_flex_tip_deflection_m,
                    "max_bending_moment_nm": self.max_bending_moment_nm,
                    "min_buckling_ms": self.min_buckling_ms,
                    "peak_mode_accel_bending_nm": self.peak_mode_accel_bending_nm,
                    "min_bending_safety_factor": (min_bend_sf if isfinite(min_bend_sf) else None),
                    "pad_slope_deg": self.body.pad_slope_deg,
                    "gps_blackout_total_s": self.gps_blackout_total_s,
                    "fault_transient_peak_accel_deg_s2": self.fault_transient_peak_accel_deg_s2,
                    "engine_out_triggered_time_s": (
                        self.fault_model.engine_out_triggered_time_s
                        if self.fault_model is not None
                        else None
                    ),
                    "fin_jam_triggered_time_s": (
                        self.fault_model.fin_jam_triggered_time_s
                        if self.fault_model is not None
                        else None
                    ),
                    "throttle_valve_fault_triggered_time_s": (
                        self.fault_model.throttle_valve_fault_triggered_time_s
                        if self.fault_model is not None
                        else None
                    ),
                    "throttle_stuck_triggered_time_s": (
                        self.fault_model.throttle_stuck_triggered_time_s
                        if self.fault_model is not None
                        else None
                    ),
                }
                if self.physics_v2.any_enabled()
                else None
            ),
            "phases": self.phase_stats,
            "v90_flight_diag": self.v90_flight_diag,
            "replay_frame_count": len(self.replay_frames),
            **(
                {
                    "pad_quat_wxyz": [float(v) for v in self.body.pad_quat_wxyz],
                    "pad_normal_enu": [float(v) for v in self.body.pad_normal_enu],
                    "pad_slope_deg": float(self.body.pad_slope_deg),
                    "nozzle_layout_spec": build_nozzle_layout_spec(),
                    "separation_time_s": self.separation_time_s,
                }
                if (self.physics_v2.any_enabled() or self.config.gnc_v2.any_enabled())
                else {}
            ),
        }


def run_flight_3d(
    scenario: Scenario3D | None = None,
    *,
    vehicle: DM100VehicleConfig | None = None,
    sim_config: SimConfig3D | None = None,
    guidance_settings: Guidance3DSettings | None = None,
    controller: ControllerProtocol3D | None = None,
) -> tuple[dict, list[ReplayFrame3D]]:
    """Run one complete closed-loop 6DOF DM100 3D flight and return (summary, replay_frames)."""
    cfg = vehicle or DM100VehicleConfig()
    scen = scenario or Scenario3D()
    scfg = sim_config or SimConfig3D(seed=scen.seed, sensor_seed=scen.seed + 1000)
    plant = MuJoCoPlant3D(vehicle=cfg, scenario=scen, sim_config=scfg)
    fsw_sensor_cfg = (
        replace(
            scen.sensors,
            gyro_bias_deg_s=(0.0, 0.0, 0.0),
            accel_bias_m_s2=(0.0, 0.0, 0.0),
        )
        if scfg.strict_fsw_isolation
        else scen.sensors
    )
    fsw_atmo_cfg = (
        Atmosphere3DSettings(
            latitude_deg=scen.atmosphere.latitude_deg,
            coriolis_enabled=scen.atmosphere.coriolis_enabled,
            planar_coriolis_only=scen.atmosphere.planar_coriolis_only,
        )
        if (scfg.strict_fsw_isolation and cfg.use_v60_core_physics)
        else scen.atmosphere
    )
    ctrl: ControllerProtocol3D = controller or RtlsController3D(
        vehicle=cfg,
        atmo_settings=fsw_atmo_cfg,
        wind_config=scen.wind,
        sensor_config=fsw_sensor_cfg,
        guidance_settings=guidance_settings,
        gnc_v2=scfg.gnc_v2,
    )

    cpp = get_cpp_backend()
    if (
        cpp is not None
        and use_cpp_full_engine()
        and controller is None
        and isinstance(ctrl, RtlsController3D)
    ):
        cpp.run_episode_cpp(plant, ctrl, strict_fsw_isolation=scfg.strict_fsw_isolation)
    else:
        dt_ctrl = scfg.control_dt_s
        v2_replay = scfg.record_replay and (
            scfg.physics_v2.any_enabled() or scfg.gnc_v2.any_enabled()
        )
        while not plant.done:
            pkt = plant.telemetry()
            cmd = ctrl.step(pkt)
            if v2_replay and isinstance(ctrl, RtlsController3D):
                plant.set_step_mpc_telemetry(
                    solve_ms=ctrl._last_step_mpc_solve_ms,
                    predicted_traj_enu=(
                        ctrl._last_step_mpc_traj_enu if ctrl._last_step_mpc_solved else None
                    ),
                )
            plant.step(
                cmd,
                dt_ctrl,
                inner_controller=(ctrl if isinstance(ctrl, RtlsController3D) else None),
            )
        plant.body.set_freeflight_mode(False)

    summary = plant.summary()
    diag = ctrl.diagnostics()
    summary["socp_solver_used"] = diag.socp_solver_used
    summary["socp_solver_status"] = diag.socp_solver_status
    summary["socp_solve_ms"] = diag.socp_solve_ms
    if scen.suite_metadata is not None:
        summary["suite_metadata"] = dict(scen.suite_metadata)
    if scfg.gnc_v2.any_enabled() and isinstance(ctrl, RtlsController3D):
        summary["expected_mission_mode"] = scen.expected_mission_mode
        if ctrl.online_mpc is not None:
            mpc_tot = int(ctrl.online_mpc.total_solves)
            mpc_val = int(ctrl.online_mpc.total_valid_solves)
            mpc_conv = int(getattr(ctrl.online_mpc, "total_converged_solves", 0))
            summary["mpc_metrics"] = {
                "total_solves": mpc_tot,
                "valid_solves": mpc_val,
                "converged_solves": mpc_conv,
                "valid_rate": (mpc_val / mpc_tot) if mpc_tot > 0 else 1.0,
                "converged_rate": (mpc_conv / mpc_tot) if mpc_tot > 0 else 1.0,
                "max_solve_ms": ctrl.online_mpc.max_solve_ms,
                "max_iterations": ctrl.online_mpc.max_iterations,
            }
            if (
                scfg.gnc_v2.use_v82_zerohover_glide
                and summary.get("outcome") != "pad_abort"
                and summary.get("mission_mode") != "DOWNRANGE_SPLASHDOWN_ABORT"
                and (not ctrl.wave_off_divert)
                and mpc_tot > 0
            ):
                admm_ok = (mpc_val / mpc_tot >= 0.98) and (mpc_conv / mpc_tot >= 0.95)
                summary["criteria"]["v82_admm_health"] = admm_ok
                if not admm_ok:
                    if "v82_admm_health" not in summary["failed_criteria"]:
                        summary["failed_criteria"].append("v82_admm_health")
                    summary["requirements_passed"] = False
                    if not summary["catastrophic_failure"]:
                        summary["outcome_tier"] = "SURVIVED_OUT_OF_SPEC"
        if ctrl.fdir is not None:
            summary["fdir_metrics"] = {
                "engine_out_detected_time_s": ctrl.fdir.engine_out_detected_time_s,
                "fin_jam_detected_time_s": ctrl.fdir.fin_jam_detected_time_s,
                "abort_triggered_time_s": ctrl.fdir.abort_triggered_time_s,
                "engine_failed_7": tuple(ctrl.fdir.engine_failed),
                "fin_jammed_4": tuple(ctrl.fdir.fin_jammed),
            }
        if scfg.gnc_v2.rl_mode != "none" or scfg.gnc_v2.cbf_enabled:
            summary["v3_ai_gnc_metrics"] = dict(ctrl._v3_ai_metrics)
        if (
            scfg.gnc_v2.use_native_cpp_mpc
            or scfg.gnc_v2.use_3rate_avionics
            or scfg.gnc_v2.use_v65_allocator
            or scfg.gnc_v2.use_v65_numerical_hardening
        ):
            summary["v65_avionics_metrics"] = {
                "use_native_cpp_mpc": bool(scfg.gnc_v2.use_native_cpp_mpc),
                "native_mpc_used": bool(
                    scfg.gnc_v2.use_native_cpp_mpc
                    and ctrl.online_mpc is not None
                    and ctrl.online_mpc.total_valid_solves > 0
                ),
                "use_3rate_avionics": bool(scfg.gnc_v2.use_3rate_avionics),
                "inner_loop_ticks": int(ctrl._inner_loop_ticks),
                "use_v65_allocator": bool(scfg.gnc_v2.use_v65_allocator),
                "use_v65_numerical_hardening": bool(scfg.gnc_v2.use_v65_numerical_hardening),
            }
        if scfg.gnc_v2.use_sensor_fdir or plant._any_v32_sensor_channels():
            pv2 = scfg.physics_v2
            rad_inj = (pv2.sensor_fault_radar_stuck_time_s is not None) or (
                pv2.sensor_fault_radar_bias_time_s is not None
                and abs(pv2.sensor_fault_radar_bias_m) > 1e-9
            )
            gyro_inj = (
                pv2.sensor_fault_gyro_ramp_time_s is not None
                and abs(pv2.sensor_fault_gyro_ramp_deg_s2) > 1e-9
            )
            rf = bool(ctrl.estimator.sensor_fdir_radar_fault)
            gf = bool(ctrl.estimator.sensor_fdir_gyro_fault)
            pi_iso = bool(ctrl.estimator.sensor_fdir_pyro_isolated)
            pm = bool(ctrl.estimator.sensor_fdir_plume_mitigated)
            fp = (rf and (not rad_inj)) or (gf and (not gyro_inj))
            summary["sensor_fdir_metrics"] = {
                "radar_fault_detected": rf,
                "gyro_fault_detected": gf,
                "pyro_shock_isolated": pi_iso,
                "plume_multipath_mitigated": pm,
                "radar_fault_injected": rad_inj,
                "gyro_fault_injected": gyro_inj,
                "false_positive": fp,
                "sensor_health_mask": int(ctrl.estimator.sensor_health_mask),
            }
            summary["criteria"]["sensor_fdir_no_fp"] = not fp
            if fp:
                if "sensor_fdir_no_fp" not in summary["failed_criteria"]:
                    summary["failed_criteria"].append("sensor_fdir_no_fp")
                summary["requirements_passed"] = False
                if not summary["catastrophic_failure"]:
                    summary["outcome_tier"] = "SURVIVED_OUT_OF_SPEC"
        if scfg.gnc_v2.use_v65_autonomy_fdir or ctrl.rtls_to_asds_divert or ctrl.wave_off_divert:
            summary["v65_autonomy_metrics"] = {
                "sensor_health_mask": int(ctrl.estimator.sensor_health_mask),
                "rtls_to_asds_divert": bool(ctrl.rtls_to_asds_divert),
                "wave_off_divert": bool(ctrl.wave_off_divert),
                "wave_off_time_s": ctrl.wave_off_time_s,
                "cusum_gyro_detected": bool(ctrl.estimator.sensor_fdir_cusum_gyro),
                "gyro_2ch_loss_detected": bool(ctrl.estimator.sensor_fdir_gyro_2ch),
                "accel_anomaly_detected": bool(ctrl.estimator.sensor_fdir_accel_anomaly),
                "radar_clamp_isolated": bool(ctrl.estimator.sensor_fdir_radar_clamp_isolated),
            }
        if scfg.gnc_v2.use_v120_clean_gnc or bool((scen.suite_metadata or {}).get("spec_v21")):
            pv2 = scfg.physics_v2
            if plant.separation_record is not None:
                summary["separation_record"] = dict(plant.separation_record)
            tm_raw = getattr(ctrl, "_fsw_timing_metrics", None)
            if isinstance(tm_raw, dict):
                summary["fsw_timing_metrics"] = dict(tm_raw)
            summary["fault_injection_truth"] = {
                "engine_out_injected": pv2.engine_out_index is not None,
                "fin_jam_injected": pv2.fin_jam_index is not None,
                "throttle_valve_fault_injected": (pv2.throttle_valve_fault_tau_scale > 1.0 + 1e-9),
                "throttle_stuck_index": pv2.throttle_stuck_index,
                "radar_fault_injected": (pv2.sensor_fault_radar_stuck_time_s is not None)
                or (
                    pv2.sensor_fault_radar_bias_time_s is not None
                    and abs(pv2.sensor_fault_radar_bias_m) > 1e-9
                ),
                "gyro_fault_injected": (
                    pv2.sensor_fault_gyro_ramp_time_s is not None
                    and abs(pv2.sensor_fault_gyro_ramp_deg_s2) > 1e-9
                ),
            }
            from dm100_3d.spec_v21 import evaluate_spec_v21_case

            summary["spec_v21_metrics"] = evaluate_spec_v21_case(summary)
    return summary, plant.replay_frames
