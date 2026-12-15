"""8-Phase Causal 6DOF RTLS Guidance & Control Core (`RtlsController3D`).

Implements `ControllerProtocol3D` strictly causally (TelemetryPacket3D -> ActuatorCommand3D):
  1. ascent           : 7-engine 3D gravity turn + roll hold + Max-Q throttle bucket
  2. flip             : Low-q 3-axis RCS flip toward 3D pad-return vector
  3. boostback        : 3-engine 3D predictor-corrector canceling both X & Y drift/Coriolis
  4. coast            : 3D retrograde alignment + grid-fin deployment at 58 km
  5. entry_burn       : 3-engine q/heat-flux guarded burn with 0.85 s ignition ramp
  6. aero_glide       : 0% main throttle! 4-grid-fin 3D glide steering (x_iip, y_iip) -> (0, 0)
  7. landing_burn     : 3->1 Hoverslam with Clarabel 3D GFOLD SOCP + 3D zero-tilt guidance
  8. touchdown_settle : Immediate MECO on first leg contact + 5 s 4-leg upright settle
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from math import acos, asin, atan2, cos, degrees, exp, hypot, log, pi, radians, sin, sqrt
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from dm100_3d._backend import _CPP_MOD, get_cpp_backend
from dm100_3d.config import (
    EARTH_RADIUS_M,
    G0,
    LEG_UNIT_DIRS,
    OMEGA_EARTH,
    R_AIR,
    DM100VehicleConfig,
    GncV2Config,
    MassProperties3D,
    mass_properties_3d,
)
from dm100_3d.coords import (
    normalize_quat_wxyz,
    pointing_dir_to_quat_az_wxyz,
    quat_conjugate_wxyz,
    quat_multiply_wxyz,
    quat_to_rotmat,
    roll_angle_az_rad,
    roll_angle_rad,
    rotmat_to_quat_wxyz,
    tilt_angle_rad,
)
from dm100_3d.gnc.allocation_3d import Allocation3DInput, PriorityControlAllocator3D
from dm100_3d.gnc.fdir_3d import CausalFdir3D, FdirStatus3D
from dm100_3d.gnc.gfold_mpc_admm import GfoldAdmmConfig, OnlineGfoldMpcAdmm3D
from dm100_3d.gnc.mekf import CausalEstimator3D, EstimatedState3D, SensorConfig3D
from dm100_3d.gnc.mpc_gfold_3d import MpcGfold3DConfig, OnlineGfoldMpc3D
from dm100_3d.gnc.notch_filter import StructuralFilter3D, StructuralFilterConfig
from dm100_3d.gnc.socp_gfold import (
    Gfold3DProblem,
    Gfold3DSolution,
    predict_zero_tilt_state_3d,
    solve_gfold_3d_socp,
)
from dm100_3d.gnc.wave_predictor_3d import CausalWavePredictor3D, DeckPrediction3D
from dm100_3d.interfaces import ActuatorCommand3D, GuidanceDiagnostics3D, TelemetryPacket3D
from dm100_3d.physics import (
    Atmosphere3DSettings,
    AtmosphereLUT,
    Wind3DConfig,
    Wind3DLUT,
    compute_body_aero_3d,
    compute_coriolis_and_centrifugal_3d,
    compute_engine_thrust_3d,
    compute_fins_aero_3d,
    compute_stagnation_heat_flux_w_m2,
    ground_effect_nominal_lift_n,
    srp_nominal_cp_shift_m,
    srp_nominal_drag_multiplier,
    wgs84_coriolis_and_transport_enu,
    wgs84_normal_gravity,
    wgs84_radii_of_curvature,
)
from dm100_3d.physics.atmosphere_3d import fast_gravity
from dm100_3d.rl.cbf_safety_filter import CbfFilterInput, CbfSafetyFilter3D
from dm100_3d.rl.mlp_policy import (
    MlpPolicy3D,
    MlpPolicyWeights,
    build_terminal_rl_obs,
    load_mlp_weights,
)


def _smoothstep(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def pointing_dir_to_quat_wxyz(dir_enu: NDArray[np.float64]) -> NDArray[np.float64]:
    """Build gimbal-lock-free zero-roll ENU quaternion aligning body +z_b with `dir_enu`.

    Keeps body +y_b aligned with North (+Y) projection so planar XZ pitch and 180 deg flips
    produce zero parasitic roll rotation.
    """
    cpp = get_cpp_backend()
    if cpp is not None:
        return cpp.pointing_dir_to_quat_wxyz(dir_enu)
    nrm = float(np.linalg.norm(dir_enu))
    zb = np.array([0.0, 0.0, 1.0], dtype=np.float64) if nrm < 1e-12 else dir_enu / nrm
    y_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(zb @ y_ref)) > 0.98:
        y_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    yb = y_ref - float(y_ref @ zb) * zb
    yb /= float(np.linalg.norm(yb))
    xb = np.cross(yb, zb)
    xb /= float(np.linalg.norm(xb))
    rot = np.column_stack([xb, yb, zb])
    return rotmat_to_quat_wxyz(rot)


@dataclass(frozen=True, slots=True)
class Guidance3DSettings:
    control_dt_s: float = 0.02
    # Ascent gravity turn (matches DM100 2D AscentGuidanceSettings)
    pitch_start_s: float = 8.0
    pitch_duration_s: float = 10.0
    final_pitch_deg: float = 6.4
    separation_alignment_preview_s: float = 8.0
    separation_alignment_blend_s: float = 4.0
    # Flip & attitude limits
    flip_max_q_pa: float = 250.0
    flip_rate_limit_deg_s: float = 11.0
    flip_accel_limit_deg_s2: float = 2.8
    attitude_rate_limit_deg_s: float = 10.0
    attitude_accel_limit_deg_s2: float = 2.8
    high_q_accel_limit_deg_s2: float = 1.5
    high_q_threshold_pa: float = 5_000.0
    roll_rate_limit_deg_s: float = 8.0
    roll_accel_limit_deg_s2: float = 2.4
    # Boostback
    boostback_throttle_total: float = 3.0 / 7.0
    boostback_max_load_g: float = 3.85
    boostback_replan_period_s: float = 0.40
    boostback_miss_tolerance_m: float = 70.0
    # Entry burn
    entry_q_trigger_pa: float = 26_500.0
    entry_q_cutoff_pa: float = 25_500.0
    entry_heat_trigger_w_m2: float = 62_000.0
    entry_heat_cutoff_w_m2: float = 58_000.0
    entry_min_ignite_q_pa: float = 350.0
    entry_min_ignite_heat_w_m2: float = 10_000.0
    entry_max_load_g: float = 4.10
    # Aero glide
    fin_deploy_altitude_m: float = 58_000.0
    glide_iip_period_s: float = 0.25
    glide_max_alpha_deg: float = 16.0
    glide_handoff_altitude_m: float = 950.0
    # 3->1 Hoverslam
    landing_v_switch_m_s: float = 100.0
    landing_touchdown_speed_m_s: float = 0.65
    landing_divert_max_tilt_deg: float = 20.0
    landing_vertical_align_height_m: float = 48.0
    landing_vertical_body_height_m: float = 20.0
    gear_deploy_height_m: float = 400.0
    use_socp_reference: bool = True
    ignition_delay_budget_s: float = 0.28
    ignition_height_margin_m: float = 80.0


class RtlsController3D:
    """Strictly causal 6DOF RTLS controller implementing ControllerProtocol3D."""

    def __init__(
        self,
        *,
        vehicle: DM100VehicleConfig | None = None,
        atmo_settings: Atmosphere3DSettings | None = None,
        wind_config: Wind3DConfig | None = None,
        sensor_config: SensorConfig3D | None = None,
        guidance_settings: Guidance3DSettings | None = None,
        gnc_v2: GncV2Config | None = None,
    ) -> None:
        self.vehicle = vehicle or DM100VehicleConfig()
        self.gnc_v2 = gnc_v2 or GncV2Config()
        base_atmo = atmo_settings or Atmosphere3DSettings()
        # Causal forecast atmosphere NEVER sees hidden density_scale or upper_air_density_scale != 1
        self.forecast_atmo_settings = Atmosphere3DSettings(
            sea_level_temperature_k=base_atmo.sea_level_temperature_k,
            sea_level_pressure_pa=base_atmo.sea_level_pressure_pa,
            latitude_deg=base_atmo.latitude_deg,
            coriolis_enabled=base_atmo.coriolis_enabled,
            planar_coriolis_only=base_atmo.planar_coriolis_only,
            density_scale=1.0,
            upper_air_density_scale=1.0,
        )
        self.forecast_atmo = AtmosphereLUT(self.forecast_atmo_settings, step_m=100.0)
        self.forecast_wind = Wind3DLUT(wind_config or Wind3DConfig(), forecast=True)
        self.sensor_config = sensor_config or SensorConfig3D()
        if (
            guidance_settings is None
            and self.vehicle.use_v50_full_thermo_tvc
            and self.gnc_v2.use_structural_filter
        ):
            # v5.3.0 DM100-R supersonic aero-braking entry burn: 21.5 kPa RTLS / 23.5 kPa ASDS
            # entry cutoff (still well below 32.5 kPa ascent Max-Q and 42 kPa structural limit),
            # cutting Entry Burn by ~5-7 s for Mach ~1.8 supersonic drag braking while
            # preserving 100.00% 5-zone TPS and <=5.0 deg/s^2 Dryden/Fin-Jam margin.
            q_cut_v53 = 17_000.0 if self.gnc_v2.use_asds_landing else 19_000.0
            self.settings = replace(
                Guidance3DSettings(),
                entry_q_trigger_pa=q_cut_v53 + 1_000.0,
                entry_q_cutoff_pa=q_cut_v53,
            )
        elif (
            guidance_settings is None
            and self.gnc_v2.use_block2_margin_hardening
            and (not self.gnc_v2.use_asds_landing)
        ):
            self.settings = replace(
                Guidance3DSettings(),
                entry_q_trigger_pa=19_000.0,
                entry_q_cutoff_pa=18_000.0,
            )
        elif guidance_settings is None and self.gnc_v2.use_structural_filter:
            # Size v2 entry burn using our >2,500 kg propellant reserve to cap reentry peak-q
            # near ~19.5 kPa (vs 25.5 kPa legacy), cutting high-Dryden supersonic gust torque
            # and high-q Fin-Jam runaway loads by ~21% while keeping >2,200 kg landing margin.
            self.settings = replace(
                Guidance3DSettings(),
                entry_q_trigger_pa=20_500.0,
                entry_q_cutoff_pa=19_500.0,
            )
        else:
            self.settings = guidance_settings or Guidance3DSettings()

        self.allocator = PriorityControlAllocator3D(self.vehicle)
        self.estimator = CausalEstimator3D(
            vehicle=self.vehicle,
            forecast_atmo=self.forecast_atmo,
            forecast_wind=self.forecast_wind,
            latitude_deg=self.forecast_atmo_settings.latitude_deg,
            coriolis_enabled=self.forecast_atmo_settings.coriolis_enabled,
            planar_coriolis_only=self.forecast_atmo_settings.planar_coriolis_only,
            sensor_config=self.sensor_config,
            control_dt_s=self.settings.control_dt_s,
            gnc_v2=self.gnc_v2,
        )

        # Mission phase state
        self.phase: str = "ascent"
        self.cutoff_pending: bool = False
        self.sep_align_started_s: float | None = None
        self.flip_started_s: float | None = None
        self.boost_started_s: float | None = None
        self.boost_dir_xy: NDArray[np.float64] = np.array([-1.0, 0.0], dtype=np.float64)
        self.boost_end_s: float = 0.0
        self.next_replan_s: float = 0.0
        self.entry_burn_done: bool = False
        self.entry_single_engine: bool = False
        self.entry_burn_started_s: float | None = None
        self.glide_started_s: float | None = None
        self.landing_started_s: float | None = None
        self.landing_single_engine: bool = False
        self.in_vertical_body: bool = False
        self._vb_started_s: float | None = None
        self._land_bxy_smooth: NDArray[np.float64] = np.zeros(2, dtype=np.float64)
        self._land_bz_smooth: float = 0.0
        self._vb_wind_trim_xy: NDArray[np.float64] = np.zeros(2, dtype=np.float64)
        self._vb_v_hist_x: list[float] = [0.0] * 8
        self._vb_v_hist_y: list[float] = [0.0] * 8
        self._vb_v_hist_idx: int = 0
        self._vb_v_hist_cnt: int = 0
        self._eb_steer_xy_deg: NDArray[np.float64] = np.zeros(2, dtype=np.float64)
        self._eb_iip_vel_xy_m_s: NDArray[np.float64] = np.zeros(2, dtype=np.float64)
        self._glide_alpha_xy_deg: NDArray[np.float64] = np.zeros(2, dtype=np.float64)
        self.cached_drag_scale: float = 1.0
        self.last_iip_time_s: float = -1e9
        self.last_peak_q_time_s: float = -1e9
        self.cached_iip_xy_m: tuple[float, float] = (0.0, 0.0)
        self.cached_unpowered_q_pa: float | None = None
        self.cached_unpowered_qdot_w_m2: float = 0.0
        self.socp_solution: Gfold3DSolution | None = None
        self.socp_plan_start_s: float = 0.0
        self.last_diag = GuidanceDiagnostics3D()
        self._was_upper_attached: bool = True
        self._sep_detected_time_s: float | None = None
        self._prop_filt_kg: float | None = None
        self._gear_deploy_latched: bool = False
        self._land_divert_w: float = 0.0
        self._last_ig_divert_w: float = 0.0
        self._hc_started_s: float | None = None
        self._se_started_s: float | None = None
        # v8.2 radar/GPS-reacquisition IIP slew filter state (1:1 mirror of fsw_guidance.hpp)
        self._has_glide_iip_filt: bool = False
        self._glide_iip_filt_xy: list[float] = [0.0, 0.0]
        self._prev_gps_blackout_gl: bool = False
        self._lb_v_mono_cap: float = 1e9
        self._lb_h_mono_ref: float = 0.0
        self._hc_rescue_latched: bool = False
        self._crisp_no_radar_ticks: int = 0
        # v3.2.0 Hold-Down Sequencer, Pad Abort & Ullage Settling state (opt-in)
        self._pad_abort_latched: bool = False
        self._hold_down_anom_count: int = 0
        self._liftoff_time_s: float | None = None
        self._fsw_zero_g_coast_s: float = 0.0
        self._ullage_remaining_s: float = 0.0
        # v6.5.0 Smooth Ascent, Boostback, Entry, Glide & Terminal Hoverslam state
        self._has_asc_pitch_filt: bool = False
        self._asc_pitch_filt_xy: list[float] = [0.0, 0.0]
        self._asc_a_lat_lpf_xy: list[float] = [0.0, 0.0]
        self._w_qa_lr_filt: float = 0.0
        self._has_prev_asc_thr: bool = False
        self._prev_asc_thr: float = 0.0
        self._asc_soft_meco_stage: int = 0
        self._has_boost_dir_target: bool = False
        self._boost_dir_target_xy: NDArray[np.float64] = np.array([-1.0, 0.0], dtype=np.float64)
        self._fsw_base_tps_k: float = 288.15
        self._fsw_fin_tps_k: float = 288.15
        self._eb_tailoff_active: bool = False
        self._eb_tailoff_start_s: float = 0.0
        self._eb_tailoff_thr0: float = 0.0
        self._has_glide_iip_prev: bool = False
        self._glide_iip_prev_xy: list[float] = [0.0, 0.0]
        self._glide_iip_vel_xy: list[float] = [0.0, 0.0]
        self._has_prev_land_u: bool = False
        self._prev_land_u_enu: tuple[float, float, float] = (0.0, 0.0, 9.81)
        self._prev_land_mode_id: int = 0
        self._land_mode_blend_start_s: float = -1e9
        self._land_mode_blend_u0: tuple[float, float, float] = (0.0, 0.0, 9.81)
        self._land_rcs_db_filt: float = 0.0
        # v6.5.0 Batch 6.5-C Autonomous Diverts (B08 RTLS->ASDS, B09 Terminal Wave-Off)
        self.rtls_to_asds_divert: bool = False
        self.wave_off_divert: bool = False
        self.wave_off_time_s: float | None = None
        self._gear_deploy_start_s: float | None = None
        self._wave_off_deck_tilt_s: float = 0.0
        self._wave_off_target_xy: tuple[float, float] = (70.0, 0.0)
        # M3 online 2 Hz log-mass GFOLD MPC & causal FDIR state (None when flags disabled)
        self.fdir: CausalFdir3D | None = (
            CausalFdir3D(
                vehicle=self.vehicle,
                control_dt_s=self.settings.control_dt_s,
                observation_delay_steps=self.sensor_config.observation_delay_steps,
                action_delay_steps=self.sensor_config.action_delay_steps,
                allow_powered_fin_jam_fdir=self.gnc_v2.use_block2_margin_hardening,
                asds_fallback_available=self.gnc_v2.use_asds_landing,
            )
            if self.gnc_v2.use_fdir_v2
            else None
        )
        self.online_mpc: OnlineGfoldMpc3D | OnlineGfoldMpcAdmm3D | None = None
        if self.gnc_v2.use_native_cpp_mpc:
            self.online_mpc = OnlineGfoldMpcAdmm3D(
                GfoldAdmmConfig(
                    moving_deck_enabled=bool(self.gnc_v2.use_asds_landing),
                    use_v82_mode=bool(self.gnc_v2.use_v82_zerohover_glide),
                )
            )
        elif self.gnc_v2.use_online_mpc:
            self.online_mpc = OnlineGfoldMpc3D(
                MpcGfold3DConfig(
                    moving_deck_enabled=bool(self.gnc_v2.use_asds_landing),
                    deterministic_asds_probes=bool(self.gnc_v2.use_block2_margin_hardening),
                )
            )
        # v6.5.0 B14 200 Hz inner attitude loop state & 200 Hz mass-scheduled CSI notch
        self._inner_csi_200hz: StructuralFilter3D | None = None
        if self.gnc_v2.use_3rate_avionics:
            self._inner_csi_200hz = StructuralFilter3D(
                StructuralFilterConfig(sample_rate_hz=200.0), upper_attached=True
            )
            self._inner_csi_200hz.enable_mass_scheduled(
                self.vehicle.propellant.main_propellant_kg, sample_rate_hz=200.0
            )
        self._inner_state: dict[str, object] | None = None
        self._inner_loop_ticks: int = 0
        self._last_diff_thr_7: tuple[float, ...] | None = None
        # v2.3.0 ASDS 6DOF moving-deck wave predictor & RTLS/ASDS auto-selector
        self.wave_predictor: CausalWavePredictor3D | None = (
            CausalWavePredictor3D(
                anchor_xy_m=self.gnc_v2.asds_anchor_xy_m,
                deck_mean_z_m=self.gnc_v2.asds_deck_mean_z_m,
                enable_dp_drift_basis=self.gnc_v2.use_block2_margin_hardening,
                use_v82_kinematic_xy=self.gnc_v2.use_v82_zerohover_glide,
            )
            if self.gnc_v2.use_asds_landing
            else None
        )
        self._asds_mode_active: bool = bool(
            self.gnc_v2.use_asds_landing and (not self.gnc_v2.asds_auto_select)
        )
        self._asds_mode_selected: bool = False
        self._has_last_deck_om: bool = False
        self._last_deck_om_t_s: float = 0.0
        self._last_deck_om_w: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_deck_pos_enu: tuple[float, float, float] = (0.0, 0.0, 4.0)
        self._last_deck_vel_enu: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._asds_target_xy: tuple[float, float] = (
            float(self.gnc_v2.asds_anchor_xy_m[0]),
            float(self.gnc_v2.asds_anchor_xy_m[1]),
        )
        self._asds_deck_mean_z_m: float = float(self.gnc_v2.asds_deck_mean_z_m)
        self._fdir_status: FdirStatus3D | None = None
        self._land_mask_7: tuple[bool, bool, bool, bool, bool, bool, bool] | None = None
        self._td_started_s: float | None = None
        self._prev_eo_count: int = 0
        self._prev_fj_count: int = 0
        self._mpc_terminal_latched: bool = False
        self._last_step_mpc_solved: bool = False
        self._last_step_mpc_solve_ms: float = 0.0
        self._last_step_mpc_traj_enu: tuple[tuple[float, float, float], ...] | None = None
        self._fin_model_rad: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._fin_cmd_queue: deque[tuple[float, float, float, float]] = deque()
        # v3.0.0 AI-Hybrid GNC policy & C++20/Python CBF-QP safety filter state
        self._rl_weights: MlpPolicyWeights | None = (
            load_mlp_weights(self.gnc_v2.rl_weights_path) if self.gnc_v2.rl_weights_path else None
        )
        self._rl_policy: MlpPolicy3D = MlpPolicy3D(self._rl_weights)
        self._has_cbf_prev_u: bool = False
        self._cbf_prev_u_enu: tuple[float, float, float] = (0.0, 0.0, 9.81)
        self._cbf_prev_theta_dot: tuple[float, float] = (0.0, 0.0)
        self._v3_ai_metrics: dict[str, float | int | str] = {
            "rl_mode": str(self.gnc_v2.rl_mode),
            "cbf_enabled": bool(self.gnc_v2.cbf_enabled or self.gnc_v2.rl_mode == "hybrid_cbf"),
            "rl_inference_calls": 0,
            "rl_total_inference_ms": 0.0,
            "rl_max_inference_ms": 0.0,
            "cbf_active_steps": 0,
            "cbf_interventions": 0,
            "cbf_fallbacks": 0,
            "cbf_total_solve_ms": 0.0,
            "cbf_max_solve_ms": 0.0,
            "cbf_max_correction_m_s2": 0.0,
        }
        self._cpp_traj_params = self._build_cpp_traj_params()

    def _build_cpp_traj_params(self) -> object | None:
        if _CPP_MOD is None:
            return None
        p = _CPP_MOD.TrajectoryPredParams()
        v = self.vehicle
        s = self.settings
        fa = self.forecast_atmo_settings
        p.body_radius_m = float(v.geometry.body_radius_m)
        p.fin_installed_area_m2 = float(v.fins.installed_area_m2)
        p.axial_cd_descent = float(v.aerodynamics.axial_cd_descent)
        p.fin_base_drag_coeff = float(v.fins.base_drag_coefficient)
        p.transonic_drag_rise = float(v.aerodynamics.transonic_drag_rise)
        p.sea_level_thrust_n = float(v.propulsion.sea_level_thrust_n)
        p.nozzle_exit_area_m2 = float(v.propulsion.nozzle_exit_area_m2)
        p.sea_level_isp_s = float(v.propulsion.sea_level_isp_s)
        p.engine_count = int(v.propulsion.engine_count)
        p.min_engine_throttle = float(v.propulsion.min_engine_throttle)
        p.booster_dry_mass_kg = float(v.booster_dry_mass_kg)
        p.launch_mass_kg = float(v.launch_mass_kg)
        p.fin_deploy_altitude_m = float(s.fin_deploy_altitude_m)
        p.boostback_throttle_total = float(s.boostback_throttle_total)
        p.boostback_max_load_g = float(s.boostback_max_load_g)
        p.ignition_delay_budget_s = float(s.ignition_delay_budget_s)
        p.entry_min_ignite_q_pa = float(s.entry_min_ignite_q_pa)
        p.entry_min_ignite_heat_w_m2 = float(s.entry_min_ignite_heat_w_m2)
        p.entry_q_trigger_pa = float(s.entry_q_trigger_pa)
        p.entry_heat_trigger_w_m2 = float(s.entry_heat_trigger_w_m2)
        p.entry_q_cutoff_pa = float(s.entry_q_cutoff_pa)
        p.entry_heat_cutoff_w_m2 = float(s.entry_heat_cutoff_w_m2)
        p.entry_max_load_g = float(s.entry_max_load_g)
        p.latitude_deg = float(fa.latitude_deg)
        p.coriolis_enabled = bool(fa.coriolis_enabled)
        p.planar_coriolis_only = bool(fa.planar_coriolis_only)
        p.use_wgs84_gravity = bool(self.gnc_v2.use_wgs84_gravity)
        p.use_srp_iip_feedforward = bool(self.gnc_v2.use_srp_iip_feedforward)
        p.srp_nominal_eta = float(self.gnc_v2.srp_nominal_eta)
        p.use_structural_filter = bool(self.gnc_v2.use_structural_filter)
        p.use_v60_core_physics = bool(v.use_v60_core_physics)
        p.use_v65_rk2 = bool(self.gnc_v2.use_v65_smooth_gnc)
        p.boostback_engines = 3
        return p

    def _step_fsw_tps_observer(self, est: EstimatedState3D, q_pa: float) -> None:
        v_air = self._air_vel(est)
        spd = float(np.linalg.norm(v_air))
        _, _, rho = self.forecast_atmo.at(est.pos_enu_m[2])
        qdot_stag = compute_stagnation_heat_flux_w_m2(rho, spd, self.vehicle.geometry.body_radius_m)
        thr_on = 1.0 if est.engine_throttle > 0.02 else 0.0
        q_base_in = 0.28 * qdot_stag + thr_on * 45_000.0 * _smoothstep((q_pa - 500.0) / 4_000.0)
        q_fin_in = 0.62 * qdot_stag * est.fin_extension
        sigma_sb = 5.670374419e-8
        t0_4 = 288.15 * 288.15 * 288.15 * 288.15
        tb2 = self._fsw_base_tps_k * self._fsw_base_tps_k
        tf2 = self._fsw_fin_tps_k * self._fsw_fin_tps_k
        q_base_rad = 0.85 * sigma_sb * (tb2 * tb2 - t0_4)
        q_fin_rad = 0.85 * sigma_sb * (tf2 * tf2 - t0_4)
        dt = self.settings.control_dt_s
        self._fsw_base_tps_k = max(
            220.0, min(2_200.0, self._fsw_base_tps_k + ((q_base_in - q_base_rad) / 12_000.0) * dt)
        )
        self._fsw_fin_tps_k = max(
            220.0, min(2_200.0, self._fsw_fin_tps_k + ((q_fin_in - q_fin_rad) / 9_500.0) * dt)
        )

    def _effective_mission_mode(self) -> str:
        if self.wave_off_divert:
            return "DOWNRANGE_SPLASHDOWN_ABORT"
        if self.fdir is not None and self.fdir.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT":
            return "DOWNRANGE_SPLASHDOWN_ABORT"
        if self._asds_mode_active:
            return "ASDS"
        return self.fdir.mission_mode if self.fdir is not None else "RTLS"

    def _current_deck_pred(self, time_s: float) -> DeckPrediction3D:
        if self._asds_mode_active and self.wave_predictor is not None:
            return self.wave_predictor.predict(time_s)
        return DeckPrediction3D(
            valid=False,
            target_time_s=time_s,
            pos_enu_m=(0.0, 0.0, 0.0),
            vel_enu_m_s=(0.0, 0.0, 0.0),
            normal_enu=(0.0, 0.0, 1.0),
            omega_world_rad_s=(0.0, 0.0, 0.0),
            sigma_heave_m=0.0,
            sigma_vz_m_s=0.0,
            deck_tilt_deg=0.0,
        )

    def _nominal_mass(self, est: EstimatedState3D) -> float:
        return (
            self.vehicle.booster_dry_mass_kg
            + max(est.main_propellant_kg, 0.0)
            + max(est.rcs_propellant_kg, 0.0)
            + (self.vehicle.upper_stage.total_mass_kg if est.upper_attached else 0.0)
        )

    def _gravity(self, altitude_m: float) -> float:
        if self.gnc_v2.use_wgs84_gravity:
            return wgs84_normal_gravity(self.forecast_atmo_settings.latitude_deg, altitude_m)
        return fast_gravity(altitude_m)

    def _coriolis(
        self, altitude_m: float, vel_enu_m_s: tuple[float, float, float]
    ) -> NDArray[np.float64]:
        if self.gnc_v2.use_wgs84_gravity:
            return wgs84_coriolis_and_transport_enu(
                altitude_m=altitude_m,
                vel_enu_m_s=vel_enu_m_s,
                latitude_deg=self.forecast_atmo_settings.latitude_deg,
                coriolis_enabled=self.forecast_atmo_settings.coriolis_enabled,
                planar_coriolis_only=self.forecast_atmo_settings.planar_coriolis_only,
            )
        return compute_coriolis_and_centrifugal_3d(
            altitude_m=altitude_m,
            vel_enu_m_s=vel_enu_m_s,
            latitude_deg=self.forecast_atmo_settings.latitude_deg,
            coriolis_enabled=self.forecast_atmo_settings.coriolis_enabled,
            planar_coriolis_only=self.forecast_atmo_settings.planar_coriolis_only,
        )

    def _mass_props(
        self, mass: float, gear_ext: float, upper_attached: bool, rcs_kg: float
    ) -> MassProperties3D:
        if self.gnc_v2.use_dual_tank_mass_props:
            return mass_properties_3d(
                mass,
                gear_ext,
                vehicle=self.vehicle,
                upper_attached=upper_attached,
                dual_tank=True,
                rcs_propellant_kg=rcs_kg,
                dual_tank_geom=self.gnc_v2.dual_tank_geometry,
            )
        return mass_properties_3d(
            mass, gear_ext, vehicle=self.vehicle, upper_attached=upper_attached
        )

    def _foot_height_m(self, est: EstimatedState3D, cg_m: float) -> float:
        r_wb = quat_to_rotmat(est.quat_wxyz)
        if self.gnc_v2.use_chopstick_catch:
            return (
                float(est.pos_enu_m[2])
                + float(r_wb[2, 2]) * (self.gnc_v2.chopstick_pin_station_m - cg_m)
            ) - self.gnc_v2.chopstick_rail_height_m
        g = self.vehicle.geometry
        gear = self.vehicle.landing_gear
        dep = max(0.0, min(1.0, est.gear_extension))
        span = g.body_radius_m + dep * (gear.half_span_m - g.body_radius_m)
        f_st = gear.anchor_station_m + dep * (gear.foot_station_m - gear.anchor_station_m)
        z_com = est.pos_enu_m[2]
        return min(
            z_com + float((r_wb @ np.array([ux * span, uy * span, f_st - cg_m]))[2])
            for ux, uy in LEG_UNIT_DIRS
        )

    def _air_vel(self, est: EstimatedState3D) -> NDArray[np.float64]:
        wx, wy, wz = self.forecast_wind.at(est.pos_enu_m[2], est.time_s)
        return np.array(
            [est.vel_enu_m_s[0] - wx, est.vel_enu_m_s[1] - wy, est.vel_enu_m_s[2] - wz],
            dtype=np.float64,
        )

    def _retro_dir(self, v_air: NDArray[np.float64], min_vz: float = 20.0) -> NDArray[np.float64]:
        d = np.array([-float(v_air[0]), -float(v_air[1]), max(-float(v_air[2]), min_vz)])
        return d / max(float(np.linalg.norm(d)), 1e-9)

    def _predict_unpowered_peak_q_3d(
        self,
        pos: tuple[float, float, float],
        vel: tuple[float, float, float],
        mass0: float,
        time0: float,
        *,
        dt: float = 0.30,
    ) -> tuple[float, float]:
        cpp = get_cpp_backend()
        if (
            cpp is not None
            and self._cpp_traj_params is not None
            and self.forecast_atmo._cpp_lut is not None
            and self.forecast_wind._cpp_lut is not None
        ):
            return cpp.predict_unpowered_peak_q_3d(
                float(pos[2]),
                float(vel[0]),
                float(vel[1]),
                float(vel[2]),
                float(mass0),
                float(time0),
                float(dt),
                self.forecast_atmo._cpp_lut,
                self.forecast_wind._cpp_lut,
                self._cpp_traj_params,
            )
        z = float(pos[2])
        vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
        t = time0
        peak_q = 0.0
        peak_qdot = 0.0
        r = self.vehicle.geometry.body_radius_m
        ax_area = pi * r * r
        fin_area_eff = 0.5 * self.vehicle.fins.installed_area_m2
        cd_desc = self.vehicle.aerodynamics.axial_cd_descent
        fin_cd0 = self.vehicle.fins.base_drag_coefficient
        tdr = self.vehicle.aerodynamics.transonic_drag_rise
        lat = radians(self.forecast_atmo_settings.latitude_deg)
        cor_on = self.forecast_atmo_settings.coriolis_enabled
        om_y = OMEGA_EARTH * cos(lat) if cor_on else 0.0
        om_z = (
            0.0
            if (not cor_on or self.forecast_atmo_settings.planar_coriolis_only)
            else OMEGA_EARTH * sin(lat)
        )
        declining = 0

        for _ in range(700):
            if z <= 800.0:
                break
            t_k, _, rho = self.forecast_atmo.at(z)
            wx, wy, _ = self.forecast_wind.at(z, t)
            rx, ry, rz = vx - wx, vy - wy, vz
            spd = sqrt(rx * rx + ry * ry + rz * rz)
            q = 0.5 * rho * spd * spd
            qdot = compute_stagnation_heat_flux_w_m2(rho, spd, r)
            if q > peak_q:
                peak_q = q
                declining = 0
            elif z < 18_000.0 and q < 0.85 * peak_q:
                declining += 1
                if declining >= 6:
                    break
            peak_qdot = max(peak_qdot, qdot)
            mach = spd / sqrt(1.4 * R_AIR * t_k) if spd > 1.0 else 0.0
            corr = 1.0 + tdr * exp(-(((mach - 1.0) / 0.2) ** 2))
            fin_d = (
                fin_area_eff * fin_cd0
                if (z < self.settings.fin_deploy_altitude_m and vz < 0.0)
                else 0.0
            )
            drag = q * (corr * cd_desc * ax_area + fin_d)
            inv_s = 1.0 / max(spd, 1.0)
            if self.gnc_v2.use_wgs84_gravity:
                h_c = z if z > 0.0 else 0.0
                r_m_w, r_n_w = wgs84_radii_of_curvature(self.forecast_atmo_settings.latitude_deg)
                a_cent_z = (vx * vx) / (r_n_w + h_c) + (vy * vy) / (r_m_w + h_c)
            else:
                r_orb = EARTH_RADIUS_M + (z if z > 0.0 else 0.0)
                a_cent_z = (vx * vx + vy * vy) / r_orb
            ax = -drag * (rx * inv_s) / mass0 - 2.0 * (om_y * vz - om_z * vy)
            ay = -drag * (ry * inv_s) / mass0 - 2.0 * (om_z * vx)
            az = -drag * (rz * inv_s) / mass0 - self._gravity(z) + 2.0 * om_y * vx + a_cent_z
            z += vz * dt + 0.5 * az * dt * dt
            vx += ax * dt
            vy += ay * dt
            vz += az * dt
            t += dt
        return peak_q, peak_qdot

    def _predict_rtls_iip_3d(
        self,
        est: EstimatedState3D,
        burn_duration_s: float,
        boost_dir_xy: NDArray[np.float64],
        *,
        include_entry_burn: bool = True,
        handoff_z_m: float = 950.0,
        dt: float = 0.40,
        use_nav_bias: bool = False,
    ) -> tuple[float, float, float]:
        """Predict 3D horizontal impact point (x_iip, y_iip) at `handoff_z_m` and peak_q."""
        x, y, z = est.pos_enu_m
        vx, vy, vz = est.vel_enu_m_s
        mass = self._nominal_mass(est)
        t = est.time_s
        elapsed = 0.0
        peak_q = 0.0
        r = self.vehicle.geometry.body_radius_m
        ax_area = pi * r * r
        fin_area_eff = 0.5 * self.vehicle.fins.installed_area_m2
        cd_desc = self.vehicle.aerodynamics.axial_cd_descent
        fin_cd0 = self.vehicle.fins.base_drag_coefficient
        tdr = self.vehicle.aerodynamics.transonic_drag_rise
        lat = radians(self.forecast_atmo_settings.latitude_deg)
        cor_on = self.forecast_atmo_settings.coriolis_enabled
        om_y = OMEGA_EARTH * cos(lat) if cor_on else 0.0
        om_z = (
            0.0
            if (not cor_on or self.forecast_atmo_settings.planar_coriolis_only)
            else OMEGA_EARTH * sin(lat)
        )

        entry_active = False
        entry_done = self.entry_burn_done or (not include_entry_burn)
        bb_thr_cap = self.settings.boostback_throttle_total
        ign_wait = (
            self.settings.ignition_delay_budget_s
            if (burn_duration_s > 0.0 and est.engine_throttle < 0.05)
            else 0.0
        )

        bx, by = 0.0, 0.0
        if use_nav_bias and est.engine_throttle < 0.02 and z < 10_000.0:
            # Gate horizontal accel-bias by small body AoA (mirrors 2D): prevents high-AoA
            # lift-scale residuals from creating positive-feedback IIP runaway in thin air.
            r_wb0 = quat_to_rotmat(est.quat_wxyz)
            v_air0 = self._air_vel(est)
            v_air_b0 = r_wb0.T @ v_air0
            v_perp0 = hypot(float(v_air_b0[0]), float(v_air_b0[1]))
            alpha_b0_deg = degrees(atan2(v_perp0, max(-float(v_air_b0[2]), 1.0)))
            zero_aoa_w = max(0.0, 1.0 - alpha_b0_deg / 7.0)
            bx = zero_aoa_w * max(-1.6, min(1.6, est.accel_bias_world_m_s2[0]))
            by = zero_aoa_w * max(-1.6, min(1.6, est.accel_bias_world_m_s2[1]))

        drag_scale_est = 1.0
        if use_nav_bias and est.engine_throttle < 0.02 and z < 22_000.0:
            t0_k, _, rho0 = self.forecast_atmo.at(z)
            wx0, wy0, _ = self.forecast_wind.at(z, t)
            spd0 = sqrt((vx - wx0) ** 2 + (vy - wy0) ** 2 + vz * vz)
            q0 = 0.5 * rho0 * spd0 * spd0
            if q0 > 1_500.0 and vz < -50.0:
                m0 = spd0 / sqrt(1.4 * R_AIR * t0_k)
                c0 = 1.0 + tdr * exp(-(((m0 - 1.0) / 0.2) ** 2))
                f_nom_z = q0 * (c0 * cd_desc * ax_area + fin_area_eff * fin_cd0) * (-vz / spd0)
                a_nom_z = f_nom_z / max(mass, 1.0)
                if a_nom_z > 2.5:
                    drag_scale_est = max(
                        0.75, min(1.35, 1.0 + est.accel_bias_world_m_s2[2] / a_nom_z)
                    )
                    self.cached_drag_scale = drag_scale_est

        eff_q_cut = (
            min(
                self.settings.entry_q_cutoff_pa,
                17_000.0 if self.vehicle.use_v50_full_thermo_tvc else 18_000.0,
            )
            if (self._asds_mode_active and est.main_propellant_kg > 3_800.0)
            else (
                min(
                    self.settings.entry_q_cutoff_pa,
                    16_500.0
                    if (
                        self.gnc_v2.use_v82_zerohover_glide
                        and self._effective_mission_mode() != "DOWNRANGE_SPLASHDOWN_ABORT"
                    )
                    else 19_000.0,
                )
                if (
                    self.vehicle.use_v50_full_thermo_tvc
                    and (not self._asds_mode_active)
                    and est.main_propellant_kg
                    > (3_800.0 if self.gnc_v2.use_v82_zerohover_glide else 5_000.0)
                )
                else self.settings.entry_q_cutoff_pa
            )
        )
        eff_q_trig = (
            eff_q_cut
            if (self._asds_mode_active and self.phase == "entry_burn")
            else self.settings.entry_q_trigger_pa
        )
        eff_heat_trig = (
            self.settings.entry_heat_cutoff_w_m2
            if (self._asds_mode_active and self.phase == "entry_burn")
            else self.settings.entry_heat_trigger_w_m2
        )
        cpp = get_cpp_backend()
        if (
            cpp is not None
            and self._cpp_traj_params is not None
            and self.forecast_atmo._cpp_lut is not None
            and self.forecast_wind._cpp_lut is not None
        ):
            orig_q_cut = self._cpp_traj_params.entry_q_cutoff_pa
            orig_q_trig = self._cpp_traj_params.entry_q_trigger_pa
            orig_h_trig = self._cpp_traj_params.entry_heat_trigger_w_m2
            orig_v65_rk2 = self._cpp_traj_params.use_v65_rk2
            orig_bb_eng = self._cpp_traj_params.boostback_engines
            self._cpp_traj_params.entry_q_cutoff_pa = float(eff_q_cut)
            self._cpp_traj_params.entry_q_trigger_pa = float(eff_q_trig)
            self._cpp_traj_params.entry_heat_trigger_w_m2 = float(eff_heat_trig)
            if self.gnc_v2.use_v65_smooth_gnc:
                self._cpp_traj_params.use_v65_rk2 = True
                self._cpp_traj_params.boostback_engines = (
                    max(1, min(3, int(self.fdir.select_3eng_mask()[1])))
                    if self.fdir is not None
                    else 3
                )
            try:
                return cpp.predict_rtls_iip_3d(
                    (float(x), float(y), float(z)),
                    (float(vx), float(vy), float(vz)),
                    float(mass),
                    float(t),
                    float(est.engine_throttle),
                    float(burn_duration_s),
                    boost_dir_xy,
                    bool(self.entry_burn_done),
                    bool(include_entry_burn),
                    float(handoff_z_m),
                    float(dt),
                    float(bx),
                    float(by),
                    float(drag_scale_est),
                    self.forecast_atmo._cpp_lut,
                    self.forecast_wind._cpp_lut,
                    self._cpp_traj_params,
                )
            finally:
                self._cpp_traj_params.entry_q_cutoff_pa = orig_q_cut
                self._cpp_traj_params.entry_q_trigger_pa = orig_q_trig
                self._cpp_traj_params.entry_heat_trigger_w_m2 = orig_h_trig
                self._cpp_traj_params.use_v65_rk2 = orig_v65_rk2
                self._cpp_traj_params.boostback_engines = orig_bb_eng

        b_xy_sq = float(boost_dir_xy[0]) ** 2 + float(boost_dir_xy[1]) ** 2
        b_dir_z = sqrt(max(0.0, 1.0 - b_xy_sq)) if b_xy_sq < 0.999999 else 0.0
        bb_eng_v65 = (
            max(1, min(3, int(self.fdir.select_3eng_mask()[1])))
            if (self.gnc_v2.use_v65_smooth_gnc and self.fdir is not None)
            else 3
        )
        lo_bb_v65 = self.vehicle.propulsion.throttle_bounds(bb_eng_v65)[0]
        bias_alt_m_v65 = 7_000.0 if self.gnc_v2.use_structural_filter else 14_000.0

        def _eval_deriv_rk2(
            z_s: float,
            vx_s: float,
            vy_s: float,
            vz_s: float,
            m_s: float,
            t_s: float,
            el_s: float,
            boosting_s: bool,
            entry_act_s: bool,
        ) -> tuple[float, float, float, float, float]:
            t_ks, p_pas, rho_s = self.forecast_atmo.at(z_s)
            wxs, wys, _ = self.forecast_wind.at(z_s, t_s)
            rxs, rys, rzs = vx_s - wxs, vy_s - wys, vz_s
            spds = sqrt(rxs * rxs + rys * rys + rzs * rzs)
            qs = 0.5 * rho_s * spds * spds
            machs = spds / sqrt(1.4 * R_AIR * t_ks) if spds > 1.0 else 0.0
            corrs = 1.0 + tdr * exp(-(((machs - 1.0) / 0.2) ** 2))
            fin_ds = (
                fin_area_eff * fin_cd0
                if (not boosting_s and z_s < self.settings.fin_deploy_altitude_m and vz_s < 0.0)
                else 0.0
            )
            drags = drag_scale_est * qs * (corrs * cd_desc * ax_area + fin_ds)
            inv_ss = 1.0 / max(spds, 1.0)
            fxs = -drags * (rxs * inv_ss)
            fys = -drags * (rys * inv_ss)
            fzs = -drags * (rzs * inv_ss)
            flows = 0.0
            if boosting_s:
                if el_s >= ign_wait:
                    full_ts, _ = compute_engine_thrust_3d(1.0, p_pas, self.vehicle)
                    min_ms = max(
                        self.vehicle.booster_dry_mass_kg - 1_000.0,
                        m_s - 0.01 * self.vehicle.launch_mass_kg,
                    )
                    max_bb_ts = self.settings.boostback_max_load_g * G0 * min_ms / 1.03
                    ramps = (
                        _smoothstep((el_s - ign_wait) / 2.00) if est.engine_throttle < 0.05 else 1.0
                    )
                    t_rem_bb = burn_duration_s - el_s
                    tail_w = (
                        _smoothstep(max(0.0, min(1.0, t_rem_bb / 0.60))) if t_rem_bb < 0.60 else 1.0
                    )
                    bb_cap_eng = bb_thr_cap * (bb_eng_v65 / 3.0)
                    bb_req_s = lo_bb_v65 + ramps * tail_w * max(0.0, bb_cap_eng - lo_bb_v65)
                    bb_thrs = self.vehicle.propulsion.quantize_throttle(
                        min(bb_req_s, max_bb_ts / max(full_ts, 1.0)), bb_eng_v65
                    )
                    thrusts, flows = compute_engine_thrust_3d(
                        bb_thrs, p_pas, self.vehicle, active_engines=bb_eng_v65
                    )
                    fxs += float(boost_dir_xy[0]) * thrusts
                    fys += float(boost_dir_xy[1]) * thrusts
                    fzs += b_dir_z * thrusts
            elif entry_act_s:
                full_ts, _ = compute_engine_thrust_3d(1.0, p_pas, self.vehicle)
                min_ms = max(
                    self.vehicle.booster_dry_mass_kg - 1_000.0,
                    m_s - 0.01 * self.vehicle.launch_mass_kg,
                )
                max_ts = max(
                    0.0, (self.settings.entry_max_load_g * G0 * min_ms - 1.15 * drags) / 1.03
                )
                raw_thrs = max(0.0, max_ts / max(full_ts, 1.0))
                eb_engs = 1 if (qs > 12_000.0 and raw_thrs < lo_bb_v65) else bb_eng_v65
                e_thrs = self.vehicle.propulsion.quantize_throttle(raw_thrs, eb_engs)
                thrusts, flows = compute_engine_thrust_3d(
                    e_thrs, p_pas, self.vehicle, active_engines=eb_engs
                )
                if self.gnc_v2.use_srp_iip_feedforward:
                    body_drag_only = drag_scale_est * qs * corrs * cd_desc * ax_area
                    srp_mult = srp_nominal_drag_multiplier(
                        mach=machs,
                        v_air_zb_m_s=-spds,
                        thrust_n=thrusts,
                        dynamic_pressure_pa=qs,
                        body_radius_m=r,
                        eta_nom=self.gnc_v2.srp_nominal_eta,
                    )
                    delta_drag = body_drag_only * (1.0 - srp_mult)
                    fxs += delta_drag * (rxs * inv_ss)
                    fys += delta_drag * (rys * inv_ss)
                    fzs += delta_drag * (rzs * inv_ss)
                fxs += thrusts * (-rxs * inv_ss)
                fys += thrusts * (-rys * inv_ss)
                fzs += thrusts * (-rzs * inv_ss)
            m_eff = max(self.vehicle.booster_dry_mass_kg, m_s)
            h_cs = z_s if z_s > 0.0 else 0.0
            if self.gnc_v2.use_wgs84_gravity:
                r_m_w, r_n_w = wgs84_radii_of_curvature(self.forecast_atmo_settings.latitude_deg)
                a_cent_zs = (vx_s * vx_s) / (r_n_w + h_cs) + (vy_s * vy_s) / (r_m_w + h_cs)
            else:
                a_cent_zs = (vx_s * vx_s + vy_s * vy_s) / (EARTH_RADIUS_M + h_cs)
            axs = (
                fxs / m_eff
                - 2.0 * (om_y * vz_s - om_z * vy_s)
                + (bx if z_s < bias_alt_m_v65 else 0.0)
            )
            ays = fys / m_eff - 2.0 * (om_z * vx_s) + (by if z_s < bias_alt_m_v65 else 0.0)
            azs = fzs / m_eff - self._gravity(z_s) + 2.0 * om_y * vx_s + a_cent_zs
            return axs, ays, azs, flows, qs

        while z > handoff_z_m and elapsed < 580.0:
            step = dt
            boosting = elapsed < burn_duration_s - 1e-9
            if boosting and elapsed + step > burn_duration_s:
                step = max(1e-4, burn_duration_s - elapsed)

            if self.gnc_v2.use_v65_smooth_gnc:
                if (not boosting) and (not entry_done) and vz < 0.0 and z < 68_000.0:
                    _, _, rho0_s = self.forecast_atmo.at(z)
                    wx0_s, wy0_s, _ = self.forecast_wind.at(z, t)
                    spd0_s = sqrt((vx - wx0_s) ** 2 + (vy - wy0_s) ** 2 + vz * vz)
                    q0_s = 0.5 * rho0_s * spd0_s * spd0_s
                    qdot0_s = compute_stagnation_heat_flux_w_m2(rho0_s, spd0_s, r)
                    if not entry_active:
                        if (
                            q0_s >= self.settings.entry_min_ignite_q_pa
                            or qdot0_s >= self.settings.entry_min_ignite_heat_w_m2
                        ):
                            pq, pqd = self._predict_unpowered_peak_q_3d(
                                (x, y, z), (vx, vy, vz), mass, t, dt=0.45
                            )
                            if pq > eff_q_trig or pqd > eff_heat_trig:
                                entry_active = True
                    else:
                        pq, pqd = self._predict_unpowered_peak_q_3d(
                            (x, y, z), (vx, vy, vz), mass, t, dt=0.45
                        )
                        if (
                            pq <= eff_q_cut and pqd <= self.settings.entry_heat_cutoff_w_m2
                        ) or z < 11_000.0:
                            entry_active = False
                            entry_done = True
                ax1, ay1, az1, fl1, q1 = _eval_deriv_rk2(
                    z, vx, vy, vz, mass, t, elapsed, boosting, entry_active
                )
                peak_q = max(peak_q, q1)
                half = 0.5 * step
                zm = z + vz * half
                vxm = vx + ax1 * half
                vym = vy + ay1 * half
                vzm = vz + az1 * half
                mm = max(self.vehicle.booster_dry_mass_kg, mass - fl1 * half)
                ax2, ay2, az2, fl2, q2 = _eval_deriv_rk2(
                    zm, vxm, vym, vzm, mm, t + half, elapsed + half, boosting, entry_active
                )
                peak_q = max(peak_q, q2)
                x += vxm * step
                y += vym * step
                z += vzm * step
                vx += ax2 * step
                vy += ay2 * step
                vz += az2 * step
                mass = max(self.vehicle.booster_dry_mass_kg, mass - fl2 * step)
                t += step
                elapsed += step
                continue

            t_k, p_pa, rho = self.forecast_atmo.at(z)
            wx, wy, _ = self.forecast_wind.at(z, t)
            rx, ry, rz = vx - wx, vy - wy, vz
            spd = sqrt(rx * rx + ry * ry + rz * rz)
            q = 0.5 * rho * spd * spd
            peak_q = max(peak_q, q)
            qdot = compute_stagnation_heat_flux_w_m2(rho, spd, r)
            mach = spd / sqrt(1.4 * R_AIR * t_k) if spd > 1.0 else 0.0
            corr = 1.0 + tdr * exp(-(((mach - 1.0) / 0.2) ** 2))
            fin_d = (
                fin_area_eff * fin_cd0
                if (not boosting and z < self.settings.fin_deploy_altitude_m and vz < 0.0)
                else 0.0
            )
            drag = drag_scale_est * q * (corr * cd_desc * ax_area + fin_d)
            inv_s = 1.0 / max(spd, 1.0)
            fx = -drag * (rx * inv_s)
            fy = -drag * (ry * inv_s)
            fz = -drag * (rz * inv_s)
            flow = 0.0

            if boosting:
                if elapsed >= ign_wait:
                    full_t, _ = compute_engine_thrust_3d(1.0, p_pa, self.vehicle)
                    min_m = max(
                        self.vehicle.booster_dry_mass_kg - 1_000.0,
                        mass - 0.01 * self.vehicle.launch_mass_kg,
                    )
                    max_bb_t = self.settings.boostback_max_load_g * G0 * min_m / 1.03
                    lo3, _ = self.vehicle.propulsion.throttle_bounds(3)
                    ramp = (
                        _smoothstep((elapsed - ign_wait) / 2.00)
                        if est.engine_throttle < 0.05
                        else 1.0
                    )
                    bb_req = lo3 + ramp * max(0.0, bb_thr_cap - lo3)
                    bb_thr = self.vehicle.propulsion.quantize_throttle(
                        min(bb_req, max_bb_t / max(full_t, 1.0)), 3
                    )
                    thrust, flow = compute_engine_thrust_3d(
                        bb_thr, p_pa, self.vehicle, active_engines=3
                    )
                    fx += float(boost_dir_xy[0]) * thrust
                    fy += float(boost_dir_xy[1]) * thrust
                    fz += b_dir_z * thrust
            elif not entry_done and vz < 0.0 and z < 68_000.0:
                if not entry_active:
                    if (
                        q >= self.settings.entry_min_ignite_q_pa
                        or qdot >= self.settings.entry_min_ignite_heat_w_m2
                    ):
                        pq, pqd = self._predict_unpowered_peak_q_3d(
                            (x, y, z), (vx, vy, vz), mass, t, dt=0.45
                        )
                        if pq > eff_q_trig or pqd > eff_heat_trig:
                            entry_active = True
                else:
                    pq, pqd = self._predict_unpowered_peak_q_3d(
                        (x, y, z), (vx, vy, vz), mass, t, dt=0.45
                    )
                    if (
                        pq <= eff_q_cut and pqd <= self.settings.entry_heat_cutoff_w_m2
                    ) or z < 11_000.0:
                        entry_active = False
                        entry_done = True
                if entry_active:
                    full_t, _ = compute_engine_thrust_3d(1.0, p_pa, self.vehicle)
                    min_m = max(
                        self.vehicle.booster_dry_mass_kg - 1_000.0,
                        mass - 0.01 * self.vehicle.launch_mass_kg,
                    )
                    max_t = max(
                        0.0, (self.settings.entry_max_load_g * G0 * min_m - 1.15 * drag) / 1.03
                    )
                    raw_thr = max(0.0, max_t / max(full_t, 1.0))
                    lo3, _ = self.vehicle.propulsion.throttle_bounds(3)
                    eb_eng = 1 if (q > 12_000.0 and raw_thr < lo3) else 3
                    e_thr = self.vehicle.propulsion.quantize_throttle(raw_thr, eb_eng)
                    thrust, flow = compute_engine_thrust_3d(
                        e_thr, p_pa, self.vehicle, active_engines=eb_eng
                    )
                    if self.gnc_v2.use_srp_iip_feedforward:
                        body_drag_only = drag_scale_est * q * corr * cd_desc * ax_area
                        srp_mult = srp_nominal_drag_multiplier(
                            mach=mach,
                            v_air_zb_m_s=-spd,
                            thrust_n=thrust,
                            dynamic_pressure_pa=q,
                            body_radius_m=r,
                            eta_nom=self.gnc_v2.srp_nominal_eta,
                        )
                        delta_drag = body_drag_only * (1.0 - srp_mult)
                        fx += delta_drag * (rx * inv_s)
                        fy += delta_drag * (ry * inv_s)
                        fz += delta_drag * (rz * inv_s)
                    fx += thrust * (-rx * inv_s)
                    fy += thrust * (-ry * inv_s)
                    fz += thrust * (-rz * inv_s)

            mid_m = max(self.vehicle.booster_dry_mass_kg, mass - 0.5 * flow * step)
            if self.gnc_v2.use_wgs84_gravity:
                h_c = z if z > 0.0 else 0.0
                r_m_w, r_n_w = wgs84_radii_of_curvature(self.forecast_atmo_settings.latitude_deg)
                a_cent_z = (vx * vx) / (r_n_w + h_c) + (vy * vy) / (r_m_w + h_c)
            else:
                r_orb = EARTH_RADIUS_M + (z if z > 0.0 else 0.0)
                a_cent_z = (vx * vx + vy * vy) / r_orb
            bias_alt_m = 7_000.0 if self.gnc_v2.use_structural_filter else 14_000.0
            ax = fx / mid_m - 2.0 * (om_y * vz - om_z * vy) + (bx if z < bias_alt_m else 0.0)
            ay = fy / mid_m - 2.0 * (om_z * vx) + (by if z < bias_alt_m else 0.0)
            az = fz / mid_m - self._gravity(z) + 2.0 * om_y * vx + a_cent_z
            x += vx * step + 0.5 * ax * step * step
            y += vy * step + 0.5 * ay * step * step
            z += vz * step + 0.5 * az * step * step
            vx += ax * step
            vy += ay * step
            vz += az * step
            mass = max(self.vehicle.booster_dry_mass_kg, mass - flow * step)
            t += step
            elapsed += step

        rem_h = max(0.0, z)
        scale_rem = (rem_h / max(-vz, 30.0)) * 0.55
        return x + vx * scale_rem, y + vy * scale_rem, peak_q

    @staticmethod
    def _meridian_roll_gain(cur_quat_wxyz: NDArray[np.float64]) -> float:
        r_wb = quat_to_rotmat(normalize_quat_wxyz(cur_quat_wxyz, canonical=True))
        zby = max(-0.96, min(0.96, float(r_wb[1, 2])))
        s_mer = sqrt(max(1e-6, 1.0 - zby * zby))
        return abs(zby) / s_mer

    @staticmethod
    def _meridian_roll_rate_ff(
        cur_quat_wxyz: NDArray[np.float64], om_b: NDArray[np.float64]
    ) -> float:
        r_wb = quat_to_rotmat(normalize_quat_wxyz(cur_quat_wxyz, canonical=True))
        xb = r_wb[:, 0]
        yb = r_wb[:, 1]
        zb = r_wb[:, 2]
        zby = float(zb[1])
        if abs(zby) > 0.96:
            return 0.0
        s_mer = sqrt(max(1e-6, 1.0 - zby * zby))
        y0 = np.array(
            [-zby * float(zb[0]) / s_mer, (1.0 - zby * zby) / s_mer, -zby * float(zb[2]) / s_mer],
            dtype=np.float64,
        )
        x0 = np.cross(y0, zb)
        dot_zb = float(om_b[1]) * xb - float(om_b[0]) * yb
        return (zby / s_mer) * float(dot_zb @ x0)

    @staticmethod
    def _zero_roll_carrot_dir(
        cur_quat_wxyz: NDArray[np.float64],
        target_dir_enu: NDArray[np.float64],
        max_step_rad: float,
    ) -> NDArray[np.float64]:
        r_wb = quat_to_rotmat(normalize_quat_wxyz(cur_quat_wxyz, canonical=True))
        zb = np.array([float(r_wb[0, 2]), float(r_wb[1, 2]), float(r_wb[2, 2])], dtype=np.float64)
        zn = float(np.linalg.norm(zb))
        zb = zb / zn if zn > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        td = np.asarray(target_dir_enu, dtype=np.float64)
        tn = float(np.linalg.norm(td))
        td = td / tn if tn > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        c = max(-1.0, min(1.0, float(zb @ td)))
        ang = acos(c)
        if ang <= max_step_rad:
            return td
        if ang > pi - 1e-4:
            d_mid = np.array(
                [zb[0] * cos(max_step_rad), zb[1] * cos(max_step_rad), sin(max_step_rad)],
                dtype=np.float64,
            )
        else:
            inv_s = 1.0 / sin(ang)
            w0 = sin(ang - max_step_rad) * inv_s
            w1 = sin(max_step_rad) * inv_s
            d_mid = w0 * zb + w1 * td
        if abs(float(d_mid[1])) > 0.72:
            d_mid[2] += 0.65 * (abs(float(d_mid[1])) - 0.72)
        mn = float(np.linalg.norm(d_mid))
        return d_mid / mn if mn > 1e-12 else td

    def _plan_boostback_3d(self, est: EstimatedState3D) -> None:
        """Solve 3D horizontal boostback direction and burn duration targeting pad or ASDS."""
        non_east_az = abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 1.0
        az_bb = radians(self.gnc_v2.launch_azimuth_deg)
        bb_fault_active = self.fdir is not None and (
            any(self.fdir.engine_failed) or any(self.fdir.fin_jammed)
        )
        if self._asds_mode_active:
            asds_bb_bias = (
                165.0
                if (self.gnc_v2.use_v82_zerohover_glide and (not bb_fault_active))
                else (165.0 if self.vehicle.use_v50_full_thermo_tvc else 0.0)
            )
            target_xy = np.array(
                [
                    self._asds_target_xy[0] + asds_bb_bias * sin(az_bb),
                    self._asds_target_xy[1] + asds_bb_bias * cos(az_bb),
                ],
                dtype=np.float64,
            )
            miss_tol = (
                (
                    (250.0 if self.gnc_v2.use_v82_zerohover_glide else 650.0)
                    if self.boost_started_s is not None
                    else 1_200.0
                )
                if self.vehicle.use_v50_full_thermo_tvc
                else 1_200.0
            )
        else:
            rtls_bb_off = (
                520.0 if (self.gnc_v2.use_v82_zerohover_glide and (not bb_fault_active)) else -150.0
            )
            if non_east_az:
                target_xy = np.array(
                    [rtls_bb_off * sin(az_bb), rtls_bb_off * cos(az_bb)], dtype=np.float64
                )
            else:
                target_xy = np.array([rtls_bb_off, 0.0], dtype=np.float64)
            miss_tol = self.settings.boostback_miss_tolerance_m
        x0, y0, _ = self._predict_rtls_iip_3d(
            est,
            0.0,
            self.boost_dir_xy,
            include_entry_burn=True,
            handoff_z_m=self.settings.glide_handoff_altitude_m,
        )
        miss_vec0 = np.array([x0, y0], dtype=np.float64) - target_xy
        miss_dist0 = float(np.linalg.norm(miss_vec0))
        if miss_dist0 <= miss_tol:
            self.boost_end_s = est.time_s
            self.next_replan_s = est.time_s + self.settings.boostback_replan_period_s
            return

        def _clamp_asds_bdir(bd: NDArray[np.float64]) -> NDArray[np.float64]:
            if self.vehicle.use_v60_core_physics:
                return bd
            if (not self._asds_mode_active) and (not non_east_az):
                return bd
            max_by = 0.82 if self._asds_mode_active else 0.90
            if abs(float(bd[1])) > max_by:
                sc = max_by / abs(float(bd[1]))
                return np.array([float(bd[0]) * sc, float(bd[1]) * sc], dtype=np.float64)
            return bd

        # Aim opposite the unpowered IIP miss vector (cancels X downrange AND Y crossrange/Coriolis)
        b_dir = _clamp_asds_bdir(-miss_vec0 / miss_dist0)
        if self.gnc_v2.use_v65_smooth_gnc and self.phase == "boostback":
            self._boost_dir_target_xy = b_dir.copy()
            self._has_boost_dir_target = True
        else:
            self.boost_dir_xy = b_dir
            self._boost_dir_target_xy = b_dir.copy()
            self._has_boost_dir_target = True

        # Solve burn duration along `b_dir` where projection of miss onto -b_dir crosses 0
        cache: dict[float, float] = {}

        def eval_proj(dur: float) -> float:
            key = round(dur, 4)
            if key not in cache:
                xi, yi, _ = self._predict_rtls_iip_3d(
                    est,
                    dur,
                    b_dir,
                    include_entry_burn=True,
                    handoff_z_m=self.settings.glide_handoff_altitude_m,
                )
                m_vec = np.array([xi, yi], dtype=np.float64) - target_xy
                cache[key] = float(m_vec @ (-b_dir))
            return cache[key]

        def solve_dur() -> float:
            prev_t = 0.0
            prev_val = eval_proj(0.0)
            if not self._asds_mode_active:
                for lim in (4.0, 10.0, 18.0, 28.0, 40.0, 54.0, 70.0):
                    val = eval_proj(lim)
                    if prev_val * val <= 0.0:
                        return float(brentq(eval_proj, prev_t, lim, xtol=0.02, maxiter=20))
                    prev_t, prev_val = lim, val
                return 28.0
            best_t = 0.0
            best_abs = abs(prev_val)
            for lim in (1.5, 4.0, 10.0, 18.0, 28.0, 40.0, 54.0, 70.0):
                val = eval_proj(lim)
                if abs(val) < best_abs:
                    best_abs = abs(val)
                    best_t = lim
                if prev_val * val <= 0.0:
                    return float(brentq(eval_proj, prev_t, lim, xtol=0.02, maxiter=20))
                prev_t, prev_val = lim, val
            return min(best_t, 12.0)

        dur = solve_dur()

        # Refine 2D direction using exact residual vector (sign-consistent across all 360 deg)
        n_ref_iters = 4 if (self._asds_mode_active and self.phase != "boostback") else 1
        eff_miss = miss_vec0.copy()
        for r_it in range(n_ref_iters):
            xi_r, yi_r, _ = self._predict_rtls_iip_3d(
                est,
                dur,
                b_dir,
                include_entry_burn=True,
                handoff_z_m=self.settings.glide_handoff_altitude_m,
            )
            res_vec = np.array([xi_r, yi_r], dtype=np.float64) - target_xy
            res_norm = float(np.linalg.norm(res_vec))
            if dur <= 1.0 or res_norm <= (40.0 if r_it == 0 else 180.0):
                break
            eff_miss = eff_miss + 0.85 * res_vec
            eff_norm = float(np.linalg.norm(eff_miss))
            if eff_norm <= 1e-6:
                break
            b_new = -eff_miss / eff_norm
            b_n0 = max(float(np.linalg.norm(b_dir)), 1e-9)
            b_u = b_dir / b_n0
            # Limit per-replan azimuth step to 0.30 rad for smooth attitude tracking
            dot_b = max(-1.0, min(1.0, float(b_u @ b_new)))
            cross_b = float(b_u[0] * b_new[1] - b_u[1] * b_new[0])
            max_d_ang = (
                (0.04 if self.phase == "boostback" else 0.80) if self._asds_mode_active else 0.30
            )
            d_ang = max(-max_d_ang, min(max_d_ang, atan2(cross_b, dot_b)))
            c_y, s_y = cos(d_ang), sin(d_ang)
            b_dir = np.array(
                [c_y * b_u[0] - s_y * b_u[1], s_y * b_u[0] + c_y * b_u[1]],
                dtype=np.float64,
            )
            b_dir /= float(np.linalg.norm(b_dir))
            b_dir = _clamp_asds_bdir(b_dir)
            if self.gnc_v2.use_v65_smooth_gnc and self.phase == "boostback":
                self._boost_dir_target_xy = b_dir.copy()
                self._has_boost_dir_target = True
            else:
                self.boost_dir_xy = b_dir
                self._boost_dir_target_xy = b_dir.copy()
                self._has_boost_dir_target = True
            if res_norm > 150.0:
                cache.clear()
                dur = solve_dur()

        if self._asds_mode_active and self.gnc_v2.use_block2_margin_hardening:
            bb_prop_floor = 8_800.0 if self.gnc_v2.use_v82_zerohover_glide else 9_600.0
            if est.main_propellant_kg < bb_prop_floor:
                dur = 0.0
            elif self.boost_started_s is not None:
                bb_used = max(0.0, est.time_s - self.boost_started_s)
                dur = min(dur, max(0.0, 32.0 - bb_used))
            else:
                dur = min(dur, 32.0)

        self.boost_end_s = est.time_s + dur
        self.next_replan_s = est.time_s + self.settings.boostback_replan_period_s

    def _attitude_allocate_3d(
        self,
        est: EstimatedState3D,
        target_quat_wxyz: NDArray[np.float64],
        throttle_cmd: float,
        *,
        rate_limit_deg_s: float | None = None,
        fb_rate_limit_deg_s: float | None = None,
        roll_rate_limit_deg_s: float | None = None,
        accel_limit_deg_s2: float | None = None,
        allow_fin: bool = False,
        thrust_tilt_cmd_body_xy: tuple[float, float] | None = None,
        rcs_deadband_nm: float = 0.0,
        high_q_guard: bool = True,
        accel_guard_deg_s2: float = 3.5,
        use_xy_torque_bias: bool = False,
        engine_mask_7: tuple[bool, ...] | None = None,
        target_omega_body_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ign_roll_guard: bool = False,
        vb_gimbal_max_step_deg: float | None = None,
        roll_rate_damp_only: bool = False,
        force_passive_fins: bool = False,
        roll_accel_limit_deg_s2: float | None = None,
        extra_bg_torque_body_nm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> tuple[tuple[float, float], tuple[float, float, float], tuple[float, float, float, float]]:
        """3-axis quaternion attitude controller -> PriorityControlAllocator3D (3x9)."""
        s = self.settings
        mass = self._nominal_mass(est)
        mp = self._mass_props(mass, est.gear_extension, est.upper_attached, est.rcs_propellant_kg)
        cg = mp.cg_station_m
        i_diag = mp.inertia_diag_kg_m2

        # Conservative lower inertia (97%) for angular-acceleration safety guards
        i_low = (0.97 * i_diag[0], 0.97 * i_diag[1], 0.97 * i_diag[2])
        q_est = normalize_quat_wxyz(est.quat_wxyz, canonical=True)
        r_wb = quat_to_rotmat(q_est)
        om_b = np.asarray(est.omega_body_rad_s, dtype=np.float64)

        t_k_a, p_pa_a, rho_a = self.forecast_atmo.at(est.pos_enu_m[2])
        cur_eng_a = est.active_engines if est.active_engines > 0 else 7
        cmd_eng_a = cur_eng_a
        if engine_mask_7 is not None:
            cnt_e = sum(1 for b in engine_mask_7 if b)
            if cnt_e > 0:
                cmd_eng_a = cnt_e
        cur_t, _ = compute_engine_thrust_3d(
            est.engine_throttle, p_pa_a, self.vehicle, active_engines=cur_eng_a
        )
        cmd_t, _ = compute_engine_thrust_3d(
            throttle_cmd, p_pa_a, self.vehicle, active_engines=cmd_eng_a
        )
        fut_t = cmd_t + (cur_t - cmd_t) * exp(
            -s.control_dt_s / self.vehicle.propulsion.nominal_engine_tau_s
        )
        srp_drag_mult = 1.0
        srp_cp_shift = 0.0
        if (
            self.gnc_v2.use_srp_iip_feedforward
            and (not est.upper_attached)
            and est.engine_throttle >= 1e-3
        ):
            t_srp_mid = 0.5 * (cur_t + fut_t) if throttle_cmd > 1e-3 else cur_t
            if t_srp_mid > 1.0:
                v_air_s = self._air_vel(est)
                spd_s = float(np.linalg.norm(v_air_s))
                if spd_s > 1.0:
                    q_s = 0.5 * rho_a * spd_s * spd_s
                    mach_s = spd_s / sqrt(1.4 * R_AIR * t_k_a)
                    vz_b_s = float((r_wb.T @ v_air_s)[2])
                    r_body = self.vehicle.geometry.body_radius_m
                    srp_drag_mult = srp_nominal_drag_multiplier(
                        mach=mach_s,
                        v_air_zb_m_s=vz_b_s,
                        thrust_n=t_srp_mid,
                        dynamic_pressure_pa=q_s,
                        body_radius_m=r_body,
                        eta_nom=self.gnc_v2.srp_nominal_eta,
                        upper_attached=False,
                    )
                    srp_cp_shift = srp_nominal_cp_shift_m(
                        mach=mach_s,
                        v_air_zb_m_s=vz_b_s,
                        thrust_n=t_srp_mid,
                        dynamic_pressure_pa=q_s,
                        body_radius_m=r_body,
                        upper_attached=False,
                    )

        _, btau_b, q_pa, _, _, _, _ = compute_body_aero_3d(
            altitude_m=est.pos_enu_m[2],
            vel_enu_m_s=est.vel_enu_m_s,
            rot_wb=r_wb,
            omega_body_rad_s=om_b,
            cg_station_m=cg,
            atmo_lut=self.forecast_atmo,
            wind_lut=self.forecast_wind,
            time_s=est.time_s,
            vehicle=self.vehicle,
            upper_attached=est.upper_attached,
            axial_drag_multiplier=srp_drag_mult,
            cp_shift_m=srp_cp_shift,
        )
        passive_low_q_fins = (
            self.gnc_v2.use_block2_margin_hardening
            and (not est.upper_attached)
            and est.fin_extension >= 0.05
            and (q_pa < self.vehicle.fins.control_min_q_pa or (force_passive_fins and q_pa < 180.0))
        )
        if passive_low_q_fins:
            _, fa_lo_tau, _ = compute_fins_aero_3d(
                altitude_m=est.pos_enu_m[2],
                vel_enu_m_s=est.vel_enu_m_s,
                rot_wb=r_wb,
                omega_body_rad_s=om_b,
                cg_station_m=cg,
                fin_deflection_rad=est.fin_deflection_rad,
                fin_extension=est.fin_extension,
                atmo_lut=self.forecast_atmo,
                wind_lut=self.forecast_wind,
                time_s=est.time_s,
                vehicle=self.vehicle,
            )
            btau_b = btau_b + fa_lo_tau

        # Decoupled 2-axis pointing error (body X/Y) + direct geometric zero-roll error (body Z)
        # Prevents large 130 deg 3D flip geodesics from inducing parasitic geometric roll!
        q_des = normalize_quat_wxyz(target_quat_wxyz, canonical=True)
        if self.vehicle.use_v60_core_physics and roll_rate_damp_only:
            z_des = quat_to_rotmat(q_des)[:, 2]
            d_b = r_wb.T @ z_des
            s_xy = hypot(float(d_b[0]), float(d_b[1]))
            ang = atan2(s_xy, max(-1.0, min(1.0, float(d_b[2]))))
            if s_xy > 1e-6:
                err_vec = np.array(
                    [ang * (-float(d_b[1]) / s_xy), ang * (float(d_b[0]) / s_xy), 0.0],
                    dtype=np.float64,
                )
            elif float(d_b[2]) < 0.0:
                err_vec = np.array([0.0, pi, 0.0], dtype=np.float64)
            else:
                err_vec = np.zeros(3, dtype=np.float64)
        else:
            q_err = quat_multiply_wxyz(quat_conjugate_wxyz(q_est), q_des)
            if q_err[0] < 0.0:
                q_err = -q_err
            err_vec = 2.0 * q_err[1:4]
            err_vec[2] = (
                -roll_angle_az_rad(q_est, self.gnc_v2.launch_azimuth_deg)
                if self.vehicle.use_v60_core_physics
                else -roll_angle_rad(q_est)
            )

        r_lim_xy = radians(rate_limit_deg_s or s.attitude_rate_limit_deg_s)
        a_lim_xy = radians(accel_limit_deg_s2 or s.attitude_accel_limit_deg_s2)
        if high_q_guard and not est.upper_attached and q_pa >= s.high_q_threshold_pa:
            a_lim_xy = min(a_lim_xy, radians(s.high_q_accel_limit_deg_s2))
        r_lim_z = radians(
            roll_rate_limit_deg_s if roll_rate_limit_deg_s is not None else s.roll_rate_limit_deg_s
        )
        r_lims = (r_lim_xy, r_lim_xy, r_lim_z)
        roll_a_lim_deg = s.roll_accel_limit_deg_s2
        if (
            self.fdir is not None
            and any(self.fdir.fin_jammed)
            and self.fdir.fin_jam_detected_time_s is not None
            and q_pa >= 8_000.0
            and (
                (est.time_s - self.fdir.fin_jam_detected_time_s)
                <= (2.50 if self.vehicle.use_v50_full_thermo_tvc else 1.25)
                or (self.vehicle.use_v50_full_thermo_tvc and q_pa >= 15_500.0)
            )
        ):
            # Budget roll-PD acceleration during high-q Fin-Jam reconfiguration so commanded
            # recovery torque never stacks onto resolver tracking uncertainty above 5.0 deg/s^2,
            # while smoothly restoring full authority if |roll| grows past 2.0 deg.
            roll_urge_fj = _smoothstep((abs(degrees(float(err_vec[2]))) - 1.7) / 1.3)
            roll_a_lim_deg = min(roll_a_lim_deg, 0.85 + 1.55 * roll_urge_fj)
        if ign_roll_guard:
            # Budget roll-PD acceleration during the initial 0.45 s 3-engine atmospheric ignition
            # side-load pulse so commanded roll torque never stacks onto random-azimuth nozzle
            # side-loads above the 90% (4.5 deg/s^2) Block 2 safety cap, while restoring full
            # roll authority smoothly if |roll| grows past 1.5 deg.
            roll_urge_ign = _smoothstep((abs(degrees(float(err_vec[2]))) - 1.5) / 1.5)
            ign_roll_cap = (
                ((0.35 if self._asds_mode_active else 0.65) + 1.45 * roll_urge_ign)
                if (self.gnc_v2.use_v82_zerohover_glide and q_pa > 6_000.0)
                else (
                    (1.80 + 1.20 * roll_urge_ign)
                    if (self.gnc_v2.use_v70_ground_vortex_ff and allow_fin and q_pa > 2_500.0)
                    else (0.25 + 2.75 * roll_urge_ign)
                )
            )
            roll_a_lim_deg = min(roll_a_lim_deg, ign_roll_cap)
        if roll_accel_limit_deg_s2 is not None:
            roll_a_lim_deg = min(roll_a_lim_deg, float(roll_accel_limit_deg_s2))
        a_lims = (a_lim_xy, a_lim_xy, radians(roll_a_lim_deg))

        des_r_vec = np.zeros(3, dtype=np.float64)
        des_alpha = np.zeros(3, dtype=np.float64)
        kd_used = [1.0, 1.0, 2.0]
        fb_lim_xy = (
            min(r_lim_xy, radians(fb_rate_limit_deg_s))
            if fb_rate_limit_deg_s is not None
            else r_lim_xy
        )
        fb_lims = (fb_lim_xy, fb_lim_xy, r_lim_z)
        for ax in range(3):
            e = float(err_vec[ax])
            stop_r = sqrt(2.0 * 0.78 * a_lims[ax] * abs(e))
            if self.gnc_v2.use_structural_filter:
                if self.vehicle.use_v60_core_physics:
                    # B04: v6.0.0 12-regime honest CSI-certified gains
                    # (all 12 regimes GM>=8.0 dB, PM>=50 deg, Ms<=1.75, F1/F2<=-10 dB)
                    if ax == 2:
                        kp = 1.10
                        kd = 2.70
                    elif est.upper_attached:
                        kp = 0.30
                        kd = 1.08
                    else:
                        kp = 0.48
                        kd = (
                            (1.85 if self._asds_mode_active else 1.80)
                            if (
                                self.gnc_v2.use_block2_margin_hardening
                                and (fb_rate_limit_deg_s is not None)
                            )
                            else 1.42
                        )
                elif ax == 2:
                    kp = 1.35 if self.gnc_v2.use_block2_margin_hardening else 1.20
                    kd = 3.10 if self.gnc_v2.use_block2_margin_hardening else 2.50
                elif est.upper_attached:
                    kp = 0.38 if self.gnc_v2.use_block2_margin_hardening else 0.40
                    kd = 1.15 if self.gnc_v2.use_block2_margin_hardening else 1.20
                else:
                    kp = 0.55
                    kd = (
                        (2.45 if self._asds_mode_active else 2.25)
                        if (
                            self.gnc_v2.use_block2_margin_hardening
                            and (fb_rate_limit_deg_s is not None)
                        )
                        else 1.65
                    )
            else:
                kp = 3.2 if ax == 2 else 1.8
                kd = 5.5 if ax == 2 else 4.2
            fb_r = (1.0 if e >= 0.0 else -1.0) * min(fb_lims[ax], kp * abs(e), stop_r)
            des_r_vec[ax] = max(
                -r_lims[ax],
                min(r_lims[ax], float(target_omega_body_rad_s[ax]) + fb_r),
            )
            kd_used[ax] = kd
        if self.gnc_v2.use_v65_smooth_gnc:
            r_xy_n = hypot(float(des_r_vec[0]), float(des_r_vec[1]))
            if r_xy_n > r_lim_xy and r_xy_n > 1e-12:
                sc_r = r_lim_xy / r_xy_n
                des_r_vec[0] *= sc_r
                des_r_vec[1] *= sc_r
        for ax in range(3):
            des_alpha[ax] = max(
                -a_lims[ax],
                min(a_lims[ax], kd_used[ax] * (float(des_r_vec[ax]) - float(om_b[ax]))),
            )

        # Clamp pitch/yaw norm to a_lim_xy, and full 3D vector norm inside accel_guard_deg_s2
        xy_norm = hypot(float(des_alpha[0]), float(des_alpha[1]))
        if xy_norm > a_lim_xy and xy_norm > 1e-12:
            des_alpha[0] *= a_lim_xy / xy_norm
            des_alpha[1] *= a_lim_xy / xy_norm
        alpha_norm = float(np.linalg.norm(des_alpha))
        max_vec_acc_deg = min(accel_guard_deg_s2, 3.6)
        thr_hiq_min = 0.05 if self.vehicle.use_v50_full_thermo_tvc else 0.20
        if (
            self.gnc_v2.use_block2_margin_hardening
            and (not est.upper_attached)
            and throttle_cmd > thr_hiq_min
            and q_pa >= 1_500.0
        ):
            # Cap powered atmospheric burn angular-accel demand (v5.0 covers 1E step-down +
            # Summerfield nozzle side-load + 5 Hz MPC across q >= 1.5 kPa).
            hi_q_pwr = _smoothstep((q_pa - 1_500.0) / 3_500.0)
            if self.vehicle.use_v50_full_thermo_tvc:
                max_vec_acc_deg = min(max_vec_acc_deg, 2.00 - 0.30 * hi_q_pwr)
            else:
                max_vec_acc_deg = min(max_vec_acc_deg, 2.35 - 0.35 * hi_q_pwr)
        max_vec_acc = radians(max_vec_acc_deg)
        if alpha_norm > max_vec_acc and alpha_norm > 1e-12:
            des_alpha *= max_vec_acc / alpha_norm

        # Gyroscopic coupling feedforward: omega x (I * omega)
        i_vec = np.asarray(i_low, dtype=np.float64)
        om0, om1, om2 = float(om_b[0]), float(om_b[1]), float(om_b[2])
        il0, il1, il2 = float(i_low[0]), float(i_low[1]), float(i_low[2])
        gyro_ff = np.array(
            [
                (il2 - il1) * om1 * om2,
                (il0 - il2) * om2 * om0,
                (il1 - il0) * om0 * om1,
            ],
            dtype=np.float64,
        )
        tb = np.asarray(est.torque_bias_body_nm, dtype=np.float64).copy()
        if not use_xy_torque_bias:
            tb[0] = 0.0
            tb[1] = 0.0
        if (
            self.fdir is not None
            and any(self.fdir.fin_jammed)
            and self.fdir.fin_jam_detected_time_s is not None
            and (est.time_s - self.fdir.fin_jam_detected_time_s) <= 1.05
        ) or ign_roll_guard:
            tb[2] = 0.0
        if (
            self.fdir is not None
            and any(self.fdir.engine_failed)
            and self.fdir.engine_out_detected_time_s is not None
            and (est.time_s - self.fdir.engine_out_detected_time_s) <= 0.40
        ):
            # Suppress P/Y DOB during the 0.40 s post-EO turbopump spindown & 3->3_sym swap
            # so transient asymmetric thrust mismatch cannot charge wrong-sign P/Y bias.
            tb[0] = 0.0
            tb[1] = 0.0
        # M3 causal 3-axis asymmetric engine-offset moment feedforward (matches mekf.py tau_model +
        # conical gimbal roll coupling + causal chamber-pressure spindown residual)
        if self.fdir is not None and engine_mask_7 is not None and est.engine_throttle >= 1e-3:
            t_asym = 0.5 * (cur_t + fut_t) if throttle_cmd > 1e-3 else cur_t
            full_t_a, _ = compute_engine_thrust_3d(1.0, p_pa_a, self.vehicle)
            if t_asym > 1.0 or full_t_a > 1.0:
                asym_ff = self.fdir.causal_asymmetric_torque_ff_nm(
                    engine_mask_7=engine_mask_7,
                    total_thrust_n=t_asym,
                    full_thrust_7_n=full_t_a,
                    gimbal_rad=est.gimbal_rad,
                )
                btau_b = btau_b + np.asarray(asym_ff, dtype=np.float64)
        if (
            self.vehicle.use_v60_core_physics
            and self.fdir is not None
            and self.fdir.gimbal_jammed
            and cur_t > 1.0
        ):
            gy_j = float(self.fdir.gimbal_jam_rad[0])
            gx_j = float(self.fdir.gimbal_jam_rad[1])
            gm_j = hypot(gy_j, gx_j)
            sm_j = (sin(gm_j) / gm_j) if gm_j > 1e-12 else 1.0
            lev_j = cg - self.vehicle.geometry.nozzle_station_m
            btau_b = btau_b + np.array(
                [lev_j * cur_t * gx_j * sm_j, -lev_j * cur_t * gy_j * sm_j, 0.0],
                dtype=np.float64,
            )
        btau_b = btau_b + np.asarray(extra_bg_torque_body_nm, dtype=np.float64)
        req_tau = i_vec * des_alpha + gyro_ff - btau_b - tb
        bg_tau = btau_b - gyro_ff + tb

        tvc_jammed = (
            self.vehicle.use_v60_core_physics and self.fdir is not None and self.fdir.gimbal_jammed
        )
        if (
            tvc_jammed
            or throttle_cmd <= 1e-3
            or (est.engine_throttle < 1e-3 and throttle_cmd > 0.0)
        ):
            sizing_t = 0.0
        else:
            sizing_t = max(cur_t, fut_t)

        # Compute body-frame retrograde AoA components for fin bounds & weathercock term
        v_air_w = self._air_vel(est)
        v_air_b = r_wb.T @ v_air_w
        if float(v_air_b[2]) < 0.0:
            ax_ret = atan2(float(v_air_b[0]), max(-float(v_air_b[2]), 1e-3))
            ay_ret = atan2(float(v_air_b[1]), max(-float(v_air_b[2]), 1e-3))
        else:
            ax_ret, ay_ret = 0.0, 0.0

        # Exact operating-point linearization of 4-fin aero (includes fin drag weathercock
        # torque and cos(alpha) lift projection so RCS seamlessly fills any true fin deficit).
        fin_tau0_exact: tuple[float, float, float] | None = None
        fin_eff_exact: tuple[float, float, float] | None = None
        fin_jac_3x4: NDArray[np.float64] | None = None
        fin_ref_def: tuple[float, float, float, float] | None = None
        fin_ref_tau: tuple[float, float, float] | None = None
        fin_jam_mask: tuple[bool, bool, bool, bool] | None = None
        fin_jam_ang: tuple[float, float, float, float] | None = None
        h_fin_start: list[float] | None = None
        has_fin_jam = self.fdir is not None and any(self.fdir.fin_jammed)
        if (
            not est.upper_attached
            and (not passive_low_q_fins)
            and est.fin_extension >= 0.05
            and q_pa >= self.vehicle.fins.control_min_q_pa
        ):
            ref_lim_op = (
                radians(self.vehicle.fins.deflection_limit_deg)
                if self.gnc_v2.use_v70_ground_vortex_ff
                else 0.25
            )
            dx_ref = max(-ref_lim_op, min(ref_lim_op, ax_ret))
            dy_ref = max(-ref_lim_op, min(ref_lim_op, ay_ret))
            u_fin = radians(1.0)

            def _eval_fin(d4: tuple[float, float, float, float]) -> NDArray[np.float64]:
                _, t_f, _ = compute_fins_aero_3d(
                    altitude_m=est.pos_enu_m[2],
                    vel_enu_m_s=est.vel_enu_m_s,
                    rot_wb=r_wb,
                    omega_body_rad_s=om_b,
                    cg_station_m=cg,
                    fin_deflection_rad=d4,
                    fin_extension=est.fin_extension,
                    atmo_lut=self.forecast_atmo,
                    wind_lut=self.forecast_wind,
                    time_s=est.time_s,
                    vehicle=self.vehicle,
                )
                return t_f

            if has_fin_jam and self.fdir is not None:
                # Exact per-column 3x4 Jacobian around ACTUAL operating fin angles (eliminates
                # 14-deg linearization roll drift when healthy fins deflect far from feather!).
                # For healthy fins, use the noise-free causal commanded-fin model rolled forward
                # through any pending action-delay commands so resolver noise never pollutes J.
                jam_m = tuple(self.fdir.fin_jammed)
                jam_a = tuple(self.fdir.fin_jam_angles_rad)
                f_lim_op = radians(self.vehicle.fins.deflection_limit_deg)
                if self.gnc_v2.use_structural_filter:
                    h_fin_start = list(self._fin_model_rad)
                    if self._fin_cmd_queue:
                        dt_h = 0.5 * s.control_dt_s
                        a_h = 1.0 - exp(-dt_h / self.vehicle.fins.actuator_time_constant_s)
                        max_h = radians(self.vehicle.fins.deflection_rate_deg_s) * dt_h
                        for u_pend in self._fin_cmd_queue:
                            for j_h in range(4):
                                if jam_m[j_h]:
                                    continue
                                v_h = h_fin_start[j_h]
                                for _ in range(2):
                                    step_h = max(-max_h, min(max_h, (u_pend[j_h] - v_h) * a_h))
                                    v_h = max(-f_lim_op, min(f_lim_op, v_h + step_h))
                                h_fin_start[j_h] = v_h
                d_base = [
                    jam_a[j]
                    if jam_m[j]
                    else (
                        h_fin_start[j]
                        if h_fin_start is not None
                        else max(-f_lim_op, min(f_lim_op, float(est.fin_deflection_rad[j])))
                    )
                    for j in range(4)
                ]
                d_ref_t = (d_base[0], d_base[1], d_base[2], d_base[3])
                t_ref = _eval_fin(d_ref_t)
                jac = np.zeros((3, 4), dtype=np.float64)
                for j in range(4):
                    dp = list(d_base)
                    dm = list(d_base)
                    dp[j] += u_fin
                    dm[j] -= u_fin
                    tp = _eval_fin((dp[0], dp[1], dp[2], dp[3]))
                    tm = _eval_fin((dm[0], dm[1], dm[2], dm[3]))
                    jac[:, j] = (tp - tm) / (2.0 * u_fin)
                fin_jac_3x4 = jac
                fin_ref_def = d_ref_t
                fin_ref_tau = (float(t_ref[0]), float(t_ref[1]), float(t_ref[2]))
                fin_jam_mask = jam_m  # type: ignore[assignment]
                fin_jam_ang = jam_a  # type: ignore[assignment]
            elif self.gnc_v2.use_v82_zerohover_glide and self.gnc_v2.use_v65_allocator:
                f_lim_op = radians(self.vehicle.fins.deflection_limit_deg)
                if self.gnc_v2.use_structural_filter:
                    d_base = [
                        max(-f_lim_op, min(f_lim_op, float(self._fin_model_rad[j])))
                        for j in range(4)
                    ]
                else:
                    d_base = [dy_ref, dy_ref, dx_ref, dx_ref]
                d_ref_t = (d_base[0], d_base[1], d_base[2], d_base[3])
                t_ref = _eval_fin(d_ref_t)
                jac = np.zeros((3, 4), dtype=np.float64)
                for j in range(4):
                    dp = list(d_base)
                    dm = list(d_base)
                    dp[j] += u_fin
                    dm[j] -= u_fin
                    tp = _eval_fin((dp[0], dp[1], dp[2], dp[3]))
                    tm = _eval_fin((dm[0], dm[1], dm[2], dm[3]))
                    jac[:, j] = (tp - tm) / (2.0 * u_fin)
                fin_jac_3x4 = jac
                fin_ref_def = d_ref_t
                fin_ref_tau = (float(t_ref[0]), float(t_ref[1]), float(t_ref[2]))
            else:
                t_ref = _eval_fin((dy_ref, dy_ref, dx_ref, dx_ref))
                t_yp = _eval_fin((dy_ref + u_fin, dy_ref + u_fin, dx_ref, dx_ref))
                t_ym = _eval_fin((dy_ref - u_fin, dy_ref - u_fin, dx_ref, dx_ref))
                t_pp = _eval_fin((dy_ref, dy_ref, dx_ref + u_fin, dx_ref + u_fin))
                t_pm = _eval_fin((dy_ref, dy_ref, dx_ref - u_fin, dx_ref - u_fin))
                t_rp = _eval_fin((dy_ref + u_fin, dy_ref - u_fin, dx_ref - u_fin, dx_ref + u_fin))
                t_rm = _eval_fin((dy_ref - u_fin, dy_ref + u_fin, dx_ref + u_fin, dx_ref - u_fin))
                eff_x = float(t_yp[0] - t_ym[0]) / (2.0 * u_fin)
                eff_y = float(t_pp[1] - t_pm[1]) / (2.0 * u_fin)
                eff_z = float(t_rp[2] - t_rm[2]) / (2.0 * u_fin)
                fin_tau0_exact = (
                    float(t_ref[0]) - eff_x * dy_ref,
                    float(t_ref[1]) - eff_y * dx_ref,
                    float(t_ref[2]),
                )
                fin_eff_exact = (eff_x, eff_y, eff_z)
                if self.gnc_v2.use_v70_ground_vortex_ff and self.gnc_v2.use_v65_allocator:
                    fin_ref_def = (dy_ref, dy_ref, dx_ref, dx_ref)
                    fin_ref_tau = (float(t_ref[0]), float(t_ref[1]), float(t_ref[2]))

        lever = cg - self.vehicle.geometry.nozzle_station_m
        fin_arm_z = self.vehicle.fins.station_m - cg
        v65_mask_7: tuple[bool, ...] | None = None
        v65_base_thr = 0.0
        v65_f1_n = 0.0
        if self.gnc_v2.use_v65_allocator and throttle_cmd > 1e-3 and (not tvc_jammed):
            if engine_mask_7 is not None:
                v65_mask_7 = tuple(bool(b) for b in engine_mask_7)
            elif cmd_eng_a >= 7:
                v65_mask_7 = (True, True, True, True, True, True, True)
            elif cmd_eng_a >= 3:
                v65_mask_7 = (True, True, False, False, True, False, False)
            elif cmd_eng_a >= 1:
                v65_mask_7 = (True, False, False, False, False, False, False)
            else:
                v65_mask_7 = (False, False, False, False, False, False, False)
            v65_base_thr = float(throttle_cmd)
            full_t_v65, _ = compute_engine_thrust_3d(1.0, p_pa_a, self.vehicle)
            v65_f1_n = full_t_v65 / max(self.vehicle.propulsion.engine_count, 1)
        out = self.allocator.allocate(
            Allocation3DInput(
                requested_torque_body_nm=(float(req_tau[0]), float(req_tau[1]), float(req_tau[2])),
                background_torque_body_nm=(float(bg_tau[0]), float(bg_tau[1]), float(bg_tau[2])),
                inertia_diag_kg_m2=i_low,
                lever_arm_m=lever,
                sizing_thrust_n=sizing_t,
                fin_arm_z_m=fin_arm_z,
                dynamic_pressure_pa=q_pa,
                fin_extension=(0.0 if passive_low_q_fins else est.fin_extension),
                alpha_retro_xy_rad=(ax_ret, ay_ret),
                rcs_available=est.rcs_propellant_kg > 0.0,
                allow_fin_allocation=(
                    allow_fin and (not passive_low_q_fins) and (est.fin_extension >= 0.05)
                ),
                thrust_tilt_cmd_body_xy=thrust_tilt_cmd_body_xy,
                current_gimbal_rad=est.gimbal_rad,
                current_thrust_n=cur_t,
                control_dt_s=s.control_dt_s,
                angular_accel_guard_deg_s2=accel_guard_deg_s2,
                rcs_deadband_nm=rcs_deadband_nm,
                fin_zero_torque_body_nm=fin_tau0_exact,
                fin_axis_eff_nm_per_rad=fin_eff_exact,
                fin_jacobian_3x4=fin_jac_3x4,
                fin_ref_deflection_rad=fin_ref_def,
                fin_ref_torque_body_nm=fin_ref_tau,
                fin_jammed_mask=fin_jam_mask,
                fin_jammed_angles_rad=fin_jam_ang,
                current_fin_deflection_rad=(est.fin_deflection_rad if has_fin_jam else None),
                nominal_fin_deflection_rad=(
                    (
                        h_fin_start[0],
                        h_fin_start[1],
                        h_fin_start[2],
                        h_fin_start[3],
                    )
                    if (has_fin_jam and h_fin_start is not None)
                    else (
                        (
                            self._fin_model_rad[0],
                            self._fin_model_rad[1],
                            self._fin_model_rad[2],
                            self._fin_model_rad[3],
                        )
                        if (self.gnc_v2.use_structural_filter and not has_fin_jam)
                        else None
                    )
                ),
                fin_jam_elapsed_s=(
                    max(0.0, est.time_s - self.fdir.fin_jam_detected_time_s)
                    if (
                        has_fin_jam
                        and self.fdir is not None
                        and self.fdir.fin_jam_detected_time_s is not None
                    )
                    else None
                ),
                vb_gimbal_max_step_deg=(
                    vb_gimbal_max_step_deg
                    if vb_gimbal_max_step_deg is not None
                    else (1.0 if self.gnc_v2.use_structural_filter else 1.6)
                ),
                use_v65_allocator=bool(self.gnc_v2.use_v65_allocator),
                engine_mask_7=v65_mask_7,
                base_throttle_total=v65_base_thr,
                single_engine_full_thrust_n=v65_f1_n,
            )
        )
        if self.gnc_v2.use_v65_allocator and out.engine_throttles_7 is not None:
            self._last_diff_thr_7 = out.engine_throttles_7
        if self.gnc_v2.use_3rate_avionics:
            prop_c = self.vehicle.propulsion
            self._inner_state = {
                "upper_attached": bool(est.upper_attached),
                "on_pad": bool(est.on_pad),
                "touchdown_detected": bool(est.touchdown_detected),
                "rcs_available": bool(est.rcs_propellant_kg > 0.0),
                "has_thrust_tilt": thrust_tilt_cmd_body_xy is not None,
                "main_prop_kg": float(est.main_propellant_kg),
                "lever_arm_m": float(lever),
                "sizing_thrust_n": float(sizing_t),
                "eff_rcs_xy": (
                    min(prop_c.rcs_torque_limit_nm, 55_000.0)
                    if self.vehicle.use_v50_full_thermo_tvc
                    else prop_c.rcs_torque_limit_nm
                ),
                "eff_rcs_z": (
                    min(prop_c.rcs_roll_torque_limit_nm, 12_000.0)
                    if self.vehicle.use_v50_full_thermo_tvc
                    else prop_c.rcs_roll_torque_limit_nm
                ),
                "i_low": (float(i_low[0]), float(i_low[1]), float(i_low[2])),
                "kd_vec": (float(kd_used[0]), float(kd_used[1]), float(kd_used[2])),
                "a_lims": (float(a_lims[0]), float(a_lims[1]), float(a_lims[2])),
                "last_om_50hz": (float(om_b[0]), float(om_b[1]), float(om_b[2])),
                "gyro_bias": (
                    float(est.gyro_bias_body_rad_s[0]),
                    float(est.gyro_bias_body_rad_s[1]),
                    float(est.gyro_bias_body_rad_s[2]),
                ),
            }
        # Guard pre-separation RCS torque against lighter post-separation booster inertia
        fin_cmd_out = out.fin_deflection_rad
        if (
            (self._asds_mode_active or self.gnc_v2.use_block2_margin_hardening)
            and allow_fin
            and (not (self.fdir is not None and any(self.fdir.fin_jammed)))
            and (not est.upper_attached)
            and q_pa > 6_000.0
            and est.fin_extension > 0.5
            and est.engine_throttle < 0.12
        ):
            f_lim_ld = radians(self.vehicle.fins.deflection_limit_deg)
            du_cap = radians(2.5)
            lead_g = (
                0.55 * (1.0 - 0.50 * _smoothstep((q_pa - 12_000.0) / 5_000.0))
                if self.gnc_v2.use_block2_margin_hardening
                else 0.55 * (1.0 - _smoothstep((q_pa - 12_000.0) / 3_000.0))
            )
            if (
                self.gnc_v2.use_v82_zerohover_glide
                and self._asds_mode_active
                and est.engine_throttle > 0.01
            ):
                lead_g = 0.0
            elif (
                self.gnc_v2.use_v82_zerohover_glide
                and (not self._asds_mode_active)
                and est.engine_throttle > 0.01
                and q_pa > 17_000.0
            ):
                lead_g *= 1.0 - _smoothstep((q_pa - 17_000.0) / 4_000.0)
            fin_cmd_out = tuple(
                max(
                    -f_lim_ld,
                    min(
                        f_lim_ld,
                        fin_cmd_out[j]
                        + lead_g
                        * max(-du_cap, min(du_cap, fin_cmd_out[j] - self._fin_model_rad[j])),
                    ),
                )
                for j in range(4)
            )
        rcs_cmd = out.rcs_torque_body_nm
        if est.upper_attached and self.cutoff_pending:
            mp_sep = self._mass_props(
                mass - self.vehicle.upper_stage.total_mass_kg,
                est.gear_extension,
                False,
                est.rcs_propellant_kg,
            )
            lims_sep = [i_s * radians(2.0) for i_s in mp_sep.inertia_diag_kg_m2]
            rcs_cmd = (
                max(-lims_sep[0], min(lims_sep[0], rcs_cmd[0])),
                max(-lims_sep[1], min(lims_sep[1], rcs_cmd[1])),
                max(-lims_sep[2], min(lims_sep[2], rcs_cmd[2])),
            )
        vac_roll_cap_i = 2_380.0 if self.vehicle.use_v60_core_physics else 1_480.0
        vac_bg_lim_i = 2_600.0 if self.vehicle.use_v60_core_physics else 1_700.0
        vac_q_lim_i = 350.0 if self.gnc_v2.use_v70_ground_vortex_ff else 250.0
        apply_vac_roll_cap = (
            ((not allow_fin) or q_pa < vac_q_lim_i)
            and (sizing_t <= 1.0 or est.fin_extension < 0.05)
            and (not (self.fdir is not None and any(self.fdir.fin_jammed)))
            and abs(float(bg_tau[2])) < vac_bg_lim_i
        )
        if self.gnc_v2.use_v70_ground_vortex_ff and apply_vac_roll_cap:
            rcs_cmd = (
                rcs_cmd[0],
                rcs_cmd[1],
                max(-vac_roll_cap_i, min(vac_roll_cap_i, float(rcs_cmd[2]))),
            )
        if self.gnc_v2.use_3rate_avionics and self._inner_state is not None:
            self._inner_state["base_gimbal_rad"] = (
                float(out.gimbal_rad[0]),
                float(out.gimbal_rad[1]),
            )
            self._inner_state["base_rcs_nm"] = (
                float(rcs_cmd[0]),
                float(rcs_cmd[1]),
                float(rcs_cmd[2]),
            )
            if apply_vac_roll_cap:
                self._inner_state["eff_rcs_z"] = min(
                    float(self._inner_state["eff_rcs_z"]), vac_roll_cap_i
                )
        return out.gimbal_rad, rcs_cmd, fin_cmd_out

    def step_inner_attitude_200hz(
        self,
        omega_imu_raw_rad_s: tuple[float, float, float],
        dt_inner_s: float,
        cmd_io: ActuatorCommand3D,
    ) -> ActuatorCommand3D:
        """B14: 200 Hz inner attitude rate-damping loop (exact mirror of C++20 FSW)."""
        st = self._inner_state
        if (
            (not self.gnc_v2.use_3rate_avionics)
            or st is None
            or bool(st["on_pad"])
            or bool(st["touchdown_detected"])
            or dt_inner_s <= 0.0
        ):
            return cmd_io
        self._inner_loop_ticks += 1
        gb = st["gyro_bias"]  # type: ignore[assignment]
        om_corr = np.array(
            [
                float(omega_imu_raw_rad_s[0]) - float(gb[0]),
                float(omega_imu_raw_rad_s[1]) - float(gb[1]),
                float(omega_imu_raw_rad_s[2]) - float(gb[2]),
            ],
            dtype=np.float64,
        )
        if self._inner_csi_200hz is not None:
            om_corr = self._inner_csi_200hz.filter_sample(
                om_corr,
                upper_attached=bool(st["upper_attached"]),
                main_prop_kg=float(st["main_prop_kg"]),
            )
        last_om = st["last_om_50hz"]  # type: ignore[assignment]
        kd_vec = st["kd_vec"]  # type: ignore[assignment]
        a_lims = st["a_lims"]  # type: ignore[assignment]
        i_low = st["i_low"]  # type: ignore[assignment]
        base_gim = st.get("base_gimbal_rad", cmd_io.gimbal_rad)  # type: ignore[assignment]
        base_rcs = st.get("base_rcs_nm", cmd_io.rcs_torque_nm)  # type: ignore[assignment]
        dom_cap = radians(3.0)
        d_tau = [0.0, 0.0, 0.0]
        for ax in range(3):
            d_om = max(-dom_cap, min(dom_cap, float(om_corr[ax]) - float(last_om[ax])))
            d_lim = 0.25 * float(a_lims[ax])
            d_alpha = max(-d_lim, min(d_lim, -0.50 * float(kd_vec[ax]) * d_om))
            d_tau[ax] = float(i_low[ax]) * d_alpha

        gim = [float(cmd_io.gimbal_rad[0]), float(cmd_io.gimbal_rad[1])]
        rcs = [
            float(cmd_io.rcs_torque_nm[0]),
            float(cmd_io.rcs_torque_nm[1]),
            float(cmd_io.rcs_torque_nm[2]),
        ]
        sizing_t = float(st["sizing_thrust_n"])
        lever = float(st["lever_arm_m"])
        t_lev = (lever * sizing_t) if (sizing_t > 1.0 and cmd_io.throttle_cmd > 1e-3) else 0.0
        g_lim = radians(self.vehicle.propulsion.gimbal_limit_deg)
        g_step_max = radians(self.vehicle.propulsion.gimbal_rate_deg_s) * dt_inner_s
        d_tau_tvc = [0.0, 0.0]
        if t_lev > 1.0 and (not bool(st["has_thrust_tilt"])):
            b_gy = float(base_gim[0])
            b_gx = float(base_gim[1])
            d_gy = max(-g_step_max, min(g_step_max, -d_tau[1] / t_lev))
            d_gx = max(-g_step_max, min(g_step_max, d_tau[0] / t_lev))
            new_gy = b_gy + d_gy
            new_gx = b_gx + d_gx
            g_mag = hypot(new_gy, new_gx)
            if g_mag > g_lim and g_mag > 1e-12:
                new_gy *= g_lim / g_mag
                new_gx *= g_lim / g_mag
            d_tau_tvc[0] = t_lev * (new_gx - b_gx)
            d_tau_tvc[1] = -t_lev * (new_gy - b_gy)
            gim = [new_gy, new_gx]

        if bool(st["rcs_available"]) and (not bool(st["upper_attached"])):
            r_lims = (float(st["eff_rcs_xy"]), float(st["eff_rcs_xy"]), float(st["eff_rcs_z"]))
            res_d = (d_tau[0] - d_tau_tvc[0], d_tau[1] - d_tau_tvc[1], d_tau[2])
            for ax in range(3):
                b_rcs = float(base_rcs[ax])
                allow_ax = (
                    (t_lev <= 1.0)
                    or (ax == 2 and abs(b_rcs) > 1.0)
                    or (bool(st["has_thrust_tilt"]) and ax < 2)
                )
                if not allow_ax:
                    continue
                thresh = 1_500.0 if ax < 2 else 250.0
                if abs(b_rcs) > 1.0 or abs(res_d[ax]) > thresh:
                    rcs[ax] = max(-r_lims[ax], min(r_lims[ax], b_rcs + res_d[ax]))
                else:
                    rcs[ax] = b_rcs

        return replace(
            cmd_io,
            gimbal_rad=(float(gim[0]), float(gim[1])),
            rcs_torque_nm=(float(rcs[0]), float(rcs[1]), float(rcs[2])),
        )

    def _compute_hoverslam_ignition_height(self, est: EstimatedState3D, mass: float) -> float:
        s = self.settings
        vz_down = max(0.0, -est.vel_enu_m_s[2])
        v_td = 0.50 if self.gnc_v2.use_strapdown_mekf else s.landing_touchdown_speed_m_s
        if vz_down <= v_td:
            return 0.0

        g_loc = self._gravity(est.pos_enu_m[2])
        _, p_pa, rho = self.forecast_atmo.at(min(max(est.pos_enu_m[2], 0.0), 3_000.0))
        r = self.vehicle.geometry.body_radius_m
        drag_eff = min(1.0, max(0.75, self.cached_drag_scale))
        cda = drag_eff * (
            self.vehicle.aerodynamics.axial_cd_descent * (pi * r * r)
            + self.vehicle.fins.base_drag_coefficient * 0.5 * self.vehicle.fins.installed_area_m2
        )

        t_lag = (
            s.ignition_delay_budget_s
            + (self.sensor_config.observation_delay_steps + self.sensor_config.action_delay_steps)
            * s.control_dt_s
        )
        dt_lag = t_lag / 10.0
        v = vz_down
        m = mass
        dist = 0.0
        for _ in range(10):
            drag = 0.5 * rho * v * v * cda
            dv = g_loc - drag / m
            dist += v * dt_lag + 0.5 * dv * dt_lag * dt_lag
            v = max(v_td, v + dv * dt_lag)

        full_t, _ = compute_engine_thrust_3d(1.0, p_pa, self.vehicle)
        n_stage_a = (
            max(1, self.fdir.select_3eng_mask()[1])
            if (self.vehicle.use_v60_core_physics and self.fdir is not None)
            else 3
        )
        n_stage_b = (
            max(1, self.fdir.select_1eng_mask()[1])
            if (self.vehicle.use_v60_core_physics and self.fdir is not None)
            else 1
        )
        _, hi3 = self.vehicle.propulsion.throttle_bounds(n_stage_a)
        thr_3 = self.vehicle.propulsion.quantize_throttle(
            min(hi3, 3.75 * G0 * m / max(full_t, 1.0)), n_stage_a
        )
        t_3, f_3 = compute_engine_thrust_3d(thr_3, p_pa, self.vehicle, active_engines=n_stage_a)
        lo1, hi1 = self.vehicle.propulsion.throttle_bounds(n_stage_b)
        t_min_1, _ = compute_engine_thrust_3d(lo1, p_pa, self.vehicle, active_engines=n_stage_b)
        t_max_1, _ = compute_engine_thrust_3d(hi1, p_pa, self.vehicle, active_engines=n_stage_b)

        m_b = max(self.vehicle.booster_dry_mass_kg, m - 700.0)
        m_light = max(self.vehicle.booster_dry_mass_kg, m_b - 0.011 * self.vehicle.launch_mass_kg)
        a_min_1 = max(
            1.35
            if (self._asds_mode_active and (not self.gnc_v2.use_v82_zerohover_glide))
            else 0.35,
            t_min_1 / m_b - g_loc,
        )
        a_min_w = max(a_min_1, 1.04 * t_min_1 / m_light - g_loc)
        a_max_1 = max(a_min_w + 2.5, t_max_1 / m_b - g_loc)
        a_lo_safe = (
            max(1.25, min(max(1.25, a_max_1 - 3.0), max(1.25, a_min_w + 0.35)))
            if self.gnc_v2.use_v82_zerohover_glide
            else min(a_max_1 - 3.0, a_min_w + 0.45)
        )
        a_hi_safe = min(a_max_1 - 2.0, max(a_lo_safe + 2.0, a_min_1 + 0.58 * (a_max_1 - a_min_1)))
        if self.gnc_v2.use_v82_zerohover_glide:
            p_tx = self._asds_target_xy[0] if self._asds_mode_active else 0.0
            p_ty = self._asds_target_xy[1] if self._asds_mode_active else 0.0
            r_now_ig = hypot(est.pos_enu_m[0] - p_tx, est.pos_enu_m[1] - p_ty)
            v_now_ig = hypot(est.vel_enu_m_s[0], est.vel_enu_m_s[1])
            r_iip_ig = hypot(self.cached_iip_xy_m[0] - p_tx, self.cached_iip_xy_m[1] - p_ty)
            d_err_ig = max(r_now_ig, r_iip_ig, 3.0 * v_now_ig)
            has_fj_ig = self.fdir is not None and any(self.fdir.fin_jammed)
            has_fault_ig = (self.fdir is not None and any(self.fdir.engine_failed)) or has_fj_ig
            wd = (
                1.0
                if has_fault_ig
                else _smoothstep((d_err_ig - (35.0 if self._asds_mode_active else 55.0)) / 65.0)
            )
            self._last_ig_divert_w = wd
            thr_3_cap = (0.88 + 0.12 * wd) * hi3
            g_3_cap = (3.45 if self._asds_mode_active else 3.80) + 0.35 * wd
            thr_3 = self.vehicle.propulsion.quantize_throttle(
                min(thr_3_cap, g_3_cap * G0 * m / max(full_t, 1.0)), n_stage_a
            )
            t_3, f_3 = compute_engine_thrust_3d(thr_3, p_pa, self.vehicle, active_engines=n_stage_a)
            a_lo = a_lo_safe
            a_hi_fast = min(
                a_max_1 - 1.80,
                max(a_lo + 2.8, a_min_1 + 0.56 * (a_max_1 - a_min_1)),
            )
            a_hi = (1.0 - wd) * a_hi_fast + wd * a_hi_safe
            h_sh_nom = 600.0 if self._asds_mode_active else 540.0
            h_sh_div = (
                (590.0 if has_fj_ig else (660.0 if has_fault_ig else 600.0))
                if (not self._asds_mode_active)
                else 660.0
            )
            h_shape = (1.0 - wd) * h_sh_nom + wd * h_sh_div
            ign_margin = (95.0 if self._asds_mode_active else 88.0) + (
                (14.0 if has_fj_ig else (30.0 if has_fault_ig else 15.0))
                if (not self._asds_mode_active)
                else 30.0
            ) * wd
            v_top = sqrt(v_td * v_td + (a_lo + a_hi) * h_shape)
            v_sw_nom = 82.0 if self._asds_mode_active else 80.0
            v_sw = min(s.landing_v_switch_m_s, max(v_sw_nom, 0.92 * v_top))
        elif self.vehicle.use_v43_hoverslam_sep:
            p_tx = self._asds_target_xy[0] if self._asds_mode_active else 0.0
            p_ty = self._asds_target_xy[1] if self._asds_mode_active else 0.0
            r_now_ig = hypot(est.pos_enu_m[0] - p_tx, est.pos_enu_m[1] - p_ty)
            v_now_ig = hypot(est.vel_enu_m_s[0], est.vel_enu_m_s[1])
            r_iip_ig = hypot(self.cached_iip_xy_m[0] - p_tx, self.cached_iip_xy_m[1] - p_ty)
            d_err_ig = max(r_now_ig, r_iip_ig, 3.0 * v_now_ig)
            has_fault_ig = self.fdir is not None and (
                any(self.fdir.engine_failed) or any(self.fdir.fin_jammed)
            )
            d_err_ig_thr = 32.0 if self._asds_mode_active else 65.0
            d_err_ig_span = 40.0 if self._asds_mode_active else 75.0
            wd = 1.0 if has_fault_ig else _smoothstep((d_err_ig - d_err_ig_thr) / d_err_ig_span)
            self._last_ig_divert_w = wd
            thr_3_cap = (0.86 + 0.14 * wd) * hi3
            g_3_base = (
                3.80
                if (self.vehicle.use_v50_full_thermo_tvc and not self._asds_mode_active)
                else 3.30
            )
            g_3_cap = g_3_base + 0.45 * wd
            thr_3 = self.vehicle.propulsion.quantize_throttle(
                min(thr_3_cap, g_3_cap * G0 * m / max(full_t, 1.0)), n_stage_a
            )
            t_3, f_3 = compute_engine_thrust_3d(thr_3, p_pa, self.vehicle, active_engines=n_stage_a)
            a_lo_fast = a_lo_safe
            a_hi_fast = min(
                a_max_1 - 1.55,
                max(a_lo_fast + 3.0, a_min_1 + 0.82 * (a_max_1 - a_min_1)),
            )
            a_lo = (1.0 - wd) * a_lo_fast + wd * a_lo_safe
            a_hi = (1.0 - wd) * a_hi_fast + wd * a_hi_safe
            h_shape_fast = (
                330.0
                if self._asds_mode_active
                else (310.0 if self.vehicle.use_v50_full_thermo_tvc else 260.0)
            )
            h_shape = (1.0 - wd) * h_shape_fast + wd * 680.0
            ign_margin_fast = (
                55.0
                if self._asds_mode_active
                else (45.0 if self.vehicle.use_v50_full_thermo_tvc else 40.0)
            )
            ign_margin = (1.0 - wd) * ign_margin_fast + wd * s.ignition_height_margin_m
            v_top = sqrt(v_td * v_td + (a_lo + a_hi) * h_shape)
            v_sw_fast = min(
                s.landing_v_switch_m_s,
                68.0
                if (self.vehicle.use_v50_full_thermo_tvc and not self._asds_mode_active)
                else 72.0,
            )
            v_sw_safe = min(
                s.landing_v_switch_m_s, sqrt(v_td * v_td + (a_lo_safe + a_hi_safe) * 680.0)
            )
            v_sw = (1.0 - wd) * v_sw_fast + wd * v_sw_safe
        else:
            a_lo = a_lo_safe
            a_hi = a_hi_safe
            h_shape = 680.0
            ign_margin = s.ignition_height_margin_m
            v_top = sqrt(v_td * v_td + (a_lo + a_hi) * h_shape)
            v_sw = min(s.landing_v_switch_m_s, v_top)

        k2 = (a_hi - a_lo) / h_shape
        v_b = min(v, v_sw)
        if v_b <= v_top:
            rhs_v = max(0.0, v_b * v_b - v_td * v_td)
            h_stage_b = (
                (-a_lo + sqrt(a_lo * a_lo + k2 * rhs_v)) / k2 if k2 > 1e-6 else rhs_v / (2.0 * a_lo)
            )
        else:
            h_stage_b = h_shape + (v_b * v_b - v_top * v_top) / (2.0 * max(a_hi, 1.0))

        dt = 0.05
        h_stage_a = 0.0
        z_sim_a = max(0.0, est.pos_enu_m[2] - dist)
        while v > v_sw:
            rho_s = rho
            t_3_s = t_3
            cda_s = cda
            if self.gnc_v2.use_v65_smooth_gnc:
                _, p_s, rho_s = self.forecast_atmo.at(min(max(z_sim_a, 0.0), 5_000.0))
                t_3_s, _ = compute_engine_thrust_3d(
                    thr_3, p_s, self.vehicle, active_engines=n_stage_a
                )
                if z_sim_a < 50.0:
                    cda_s += drag_eff * 1.45 * _smoothstep((50.0 - z_sim_a) / 20.0)
            drag = 0.5 * rho_s * v * v * cda_s
            a_dec = max(2.0, (t_3_s + 0.7 * drag) / m - g_loc)
            step_t = min(dt, (v - v_sw) / a_dec)
            dz_a = v * step_t - 0.5 * a_dec * step_t * step_t
            h_stage_a += dz_a
            z_sim_a = max(0.0, z_sim_a - dz_a)
            v -= a_dec * step_t
            m = max(self.vehicle.booster_dry_mass_kg, m - f_3 * step_t)

        return dist + h_stage_a + h_stage_b + ign_margin

    def _ascent_guidance(self, est: EstimatedState3D) -> ActuatorCommand3D:
        s = self.settings
        ag = self.vehicle.ascent_gate
        mass = self._nominal_mass(est)
        mp = self._mass_props(mass, est.gear_extension, True, est.rcs_propellant_kg)
        r_wb = quat_to_rotmat(est.quat_wxyz)
        bf_w, _, q_pa, _, _, _, _ = compute_body_aero_3d(
            altitude_m=est.pos_enu_m[2],
            vel_enu_m_s=est.vel_enu_m_s,
            rot_wb=r_wb,
            omega_body_rad_s=est.omega_body_rad_s,
            cg_station_m=mp.cg_station_m,
            atmo_lut=self.forecast_atmo,
            wind_lut=self.forecast_wind,
            time_s=est.time_s,
            vehicle=self.vehicle,
            upper_attached=True,
        )
        v_air = self._air_vel(est)
        speed = float(np.linalg.norm(v_air))
        _, p_pa, rho = self.forecast_atmo.at(est.pos_enu_m[2])
        full_t, full_flow = compute_engine_thrust_3d(1.0, p_pa, self.vehicle)

        shutdown_delay = (
            self.sensor_config.observation_delay_steps + self.sensor_config.action_delay_steps + 1
        ) * s.control_dt_s + 0.05
        prop_est_kg = est.main_propellant_kg
        flow_for_res = full_flow
        gauge_margin_kg = 85.0 if self.gnc_v2.use_strapdown_mekf else 0.0
        if self.vehicle.use_v60_core_physics:
            _, live_flow_now = compute_engine_thrust_3d(
                max(0.0, min(1.0, est.engine_throttle)), p_pa, self.vehicle
            )
            if self._prop_filt_kg is None:
                self._prop_filt_kg = est.main_propellant_kg
            else:
                m_pred = max(0.0, self._prop_filt_kg - live_flow_now * s.control_dt_s)
                alpha_p = 1.0 - exp(-s.control_dt_s / 0.25)
                self._prop_filt_kg = m_pred + alpha_p * (est.main_propellant_kg - m_pred)
            prop_est_kg = self._prop_filt_kg
            flow_for_res = max(0.30 * full_flow, live_flow_now)
            gauge_margin_kg = 35.0 if self.gnc_v2.use_strapdown_mekf else 0.0
        shutdown_res = flow_for_res * shutdown_delay + 20.0 + gauge_margin_kg
        fdir_eo_ascent = self.fdir is not None and any(self.fdir.engine_failed)
        is_abort_ascent = (
            self.fdir is not None and self.fdir.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT"
        )
        base_sep_min_prop = ag.separation_min_main_propellant_kg
        v_earth_e_now = (
            OMEGA_EARTH
            * (EARTH_RADIUS_M + max(0.0, float(est.pos_enu_m[2])))
            * cos(radians(self.forecast_atmo_settings.latitude_deg))
        )
        v_eci_now = sqrt(
            (est.vel_enu_m_s[0] + v_earth_e_now) ** 2
            + est.vel_enu_m_s[1] ** 2
            + est.vel_enu_m_s[2] ** 2
        )
        v_eci_ref = 1_635.0 + OMEGA_EARTH * (EARTH_RADIUS_M + 50_000.0) * cos(radians(37.0))
        eo_vel_reached = (
            (v_eci_now >= v_eci_ref)
            if self.vehicle.use_v60_core_physics
            else (float(np.linalg.norm(est.vel_enu_m_s)) >= 1_635.0)
        )
        if is_abort_ascent:
            sep_min_prop_target = 3_500.0
            if (
                prop_est_kg <= sep_min_prop_target + shutdown_res
                or (eo_vel_reached and est.pos_enu_m[2] >= 48_000.0)
                or est.pos_enu_m[2] >= ag.separation_altitude_m + 18_000.0
            ):
                self.cutoff_pending = True
        elif fdir_eo_ascent:
            sep_min_prop_target = 9_500.0
            if (
                prop_est_kg <= sep_min_prop_target + shutdown_res
                or (prop_est_kg <= base_sep_min_prop + shutdown_res and eo_vel_reached)
                or est.pos_enu_m[2] >= ag.separation_altitude_m + 0.75 * ag.separation_tolerance_m
            ):
                self.cutoff_pending = True
        else:
            sep_min_prop_target = base_sep_min_prop
            if self.gnc_v2.use_v70_ground_vortex_ff and base_sep_min_prop > 10_000.0:
                east_frac = sin(radians(self.gnc_v2.launch_azimuth_deg))
                if east_frac > 0.50 and (not self.gnc_v2.use_asds_landing):
                    sep_min_prop_target = base_sep_min_prop + 200.0 * max(
                        0.0, min(1.0, (east_frac - 0.50) / 0.50)
                    )
            if (
                prop_est_kg <= sep_min_prop_target + shutdown_res
                or est.pos_enu_m[2] >= ag.separation_altitude_m + 0.75 * ag.separation_tolerance_m
            ):
                self.cutoff_pending = True

        # 3D Gravity Turn (optional arbitrary launch_azimuth_deg; 90 deg = exact East legacy)
        has_custom_az = abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 1e-6
        az_rad = radians(self.gnc_v2.launch_azimuth_deg)
        u_dr_x = sin(az_rad) if has_custom_az else 1.0
        u_dr_y = cos(az_rad) if has_custom_az else 0.0
        u_cr_x = cos(az_rad) if has_custom_az else 0.0
        u_cr_y = -sin(az_rad) if has_custom_az else 1.0

        v_air_dr = (
            float(v_air[0]) * u_dr_x + float(v_air[1]) * u_dr_y
            if has_custom_az
            else float(v_air[0])
        )
        v_air_cr = (
            float(v_air[0]) * u_cr_x + float(v_air[1]) * u_cr_y
            if has_custom_az
            else float(v_air[1])
        )
        v_in_dr = (
            est.vel_enu_m_s[0] * u_dr_x + est.vel_enu_m_s[1] * u_dr_y
            if has_custom_az
            else est.vel_enu_m_s[0]
        )
        v_in_cr = (
            est.vel_enu_m_s[0] * u_cr_x + est.vel_enu_m_s[1] * u_cr_y
            if has_custom_az
            else est.vel_enu_m_s[1]
        )

        flow_x = atan2(v_air_dr, max(float(v_air[2]), 1.0)) if speed > 20.0 else 0.0
        flow_y = atan2(v_air_cr, max(float(v_air[2]), 1.0)) if speed > 20.0 else 0.0
        flow_inert_x = (
            atan2(v_in_dr, max(est.vel_enu_m_s[2], 1.0)) if est.vel_enu_m_s[2] > 20.0 else 0.0
        )
        flow_inert_y = (
            atan2(v_in_cr, max(est.vel_enu_m_s[2], 1.0)) if est.vel_enu_m_s[2] > 20.0 else 0.0
        )

        wx_1k, wy_1k, _ = self.forecast_wind.at(1_000.0, 0.0)
        wx_4k, wy_4k, _ = self.forecast_wind.at(4_000.0, 0.0)
        w1_dr = wx_1k * u_dr_x + wy_1k * u_dr_y if has_custom_az else wx_1k
        w4_dr = wx_4k * u_dr_x + wy_4k * u_dr_y if has_custom_az else wx_4k
        w1_cr = wx_1k * u_cr_x + wy_1k * u_cr_y if has_custom_az else wy_1k
        w4_cr = wx_4k * u_cr_x + wy_4k * u_cr_y if has_custom_az else wy_4k
        is_polar_kick = (
            self.vehicle.use_v50_full_thermo_tvc
            and self.gnc_v2.use_v70_ground_vortex_ff
            and abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 25.0
        )
        w_tw_asds = (
            _smoothstep((w1_dr - 1.0) / 3.0)
            if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
            else 0.0
        )
        if is_polar_kick:
            wx_10k, wy_10k, _ = self.forecast_wind.at(10_000.0, 0.0)
            w10_dr = wx_10k * u_dr_x + wy_10k * u_dr_y if has_custom_az else wx_10k
            dolilu_lead_deg = 0.22 * max(0.0, w10_dr - 10.0)
            kick_deg = max(
                6.2,
                min(
                    11.0,
                    s.final_pitch_deg + 0.16 * (0.65 * w1_dr + 0.35 * w4_dr) + dolilu_lead_deg,
                ),
            )
        else:
            kick_deg = max(
                3.5,
                min(
                    9.5 + 2.5 * w_tw_asds,
                    s.final_pitch_deg + (0.16 + 0.22 * w_tw_asds) * (0.65 * w1_dr + 0.35 * w4_dr),
                ),
            )
        kick_y_deg = max(-3.0, min(3.0, 0.16 * (0.65 * w1_cr + 0.35 * w4_cr)))
        t_asc = (
            max(0.0, est.time_s - self._liftoff_time_s)
            if (self.gnc_v2.use_hold_down_sequencer and self._liftoff_time_s is not None)
            else est.time_s
        )
        pitch_start_eff = s.pitch_start_s - 2.2 * w_tw_asds
        t_kick_end = pitch_start_eff + s.pitch_duration_s
        if t_asc < pitch_start_eff:
            pitch_x = 0.0
            pitch_y = 0.0
            if self.gnc_v2.use_hold_down_sequencer and 16.0 < est.pos_enu_m[2] < 58.0:
                tw_in = _smoothstep((est.pos_enu_m[2] - 16.0) / 6.0)
                tw_out = 1.0 - _smoothstep((est.pos_enu_m[2] - 34.0) / 22.0)
                tw_pitch = radians(1.2) * tw_in * tw_out
                pitch_x = tw_pitch * u_dr_x if has_custom_az else tw_pitch
                pitch_y = tw_pitch * u_cr_x if has_custom_az else 0.0
        elif t_asc < t_kick_end:
            u_k = _smoothstep((t_asc - pitch_start_eff) / s.pitch_duration_s)
            pitch_x = radians(kick_deg) * u_k
            pitch_y = radians(kick_y_deg) * u_k
        else:
            gt_blend = _smoothstep((t_asc - t_kick_end) / 4.0)
            pitch_x = (1.0 - gt_blend) * radians(kick_deg) + gt_blend * flow_inert_x
            pitch_y = (1.0 - gt_blend) * radians(kick_y_deg) + gt_blend * flow_inert_y
            is_polar_gt = (
                self.vehicle.use_v50_full_thermo_tvc
                and abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 25.0
            )
            gt_alt_start = (
                3_200.0
                if (self.gnc_v2.use_block2_margin_hardening and self._asds_mode_active)
                else (
                    5_500.0 if (is_polar_gt and self.gnc_v2.use_v70_ground_vortex_ff) else 10_000.0
                )
            )
            if est.pos_enu_m[2] > gt_alt_start:
                base_px_gt = pitch_x
                base_py_gt = pitch_y
                rem = max(0.0, est.main_propellant_kg - ag.separation_min_main_propellant_kg)
                tot_burn = max(
                    self.vehicle.propellant.main_propellant_kg
                    - ag.separation_min_main_propellant_kg,
                    1.0,
                )
                frac = max(0.0, min(1.0, 1.0 - rem / tot_burn))
                target_gt_deg = (
                    (72.0 if self.gnc_v2.use_v70_ground_vortex_ff else 42.0)
                    if is_polar_gt
                    else 38.5
                )
                target_gt = radians(target_gt_deg) * frac
                asds_b2 = self.gnc_v2.use_block2_margin_hardening and self._asds_mode_active
                trim_span_deg = (
                    22.7
                    if asds_b2
                    else (38.0 if (is_polar_gt and self.gnc_v2.use_v70_ground_vortex_ff) else 14.7)
                )
                trim_q_top = (
                    16_500.0 if (is_polar_gt and self.gnc_v2.use_v70_ground_vortex_ff) else 13_500.0
                )
                trim_q_span = (
                    10_000.0 if (is_polar_gt and self.gnc_v2.use_v70_ground_vortex_ff) else 8_500.0
                )
                trim_lim = radians(
                    2.3 + trim_span_deg * _smoothstep((trim_q_top - q_pa) / trim_q_span)
                )
                gt_gain = (
                    2.60
                    if (asds_b2 and q_pa < 9_500.0)
                    else (
                        2.80
                        if (is_polar_gt and self.gnc_v2.use_v70_ground_vortex_ff and q_pa < 9_500.0)
                        else 1.60
                    )
                )
                pitch_x = flow_inert_x + max(
                    -trim_lim, min(trim_lim, gt_gain * (target_gt - flow_inert_x))
                )
                use_asds_fts = asds_b2 and est.pos_enu_m[2] > 8_500.0 and q_pa < 32_000.0
                fts_q_lim = 32_000.0 if self.gnc_v2.use_block2_margin_hardening else 18_000.0
                p_cr = (
                    est.pos_enu_m[0] * u_cr_x + est.pos_enu_m[1] * u_cr_y
                    if has_custom_az
                    else est.pos_enu_m[1]
                )
                z_f = max(0.0, est.pos_enu_m[2])
                vz_f = est.vel_enu_m_s[2]
                t_imp_f = (vz_f + sqrt(max(0.0, vz_f * vz_f + 2.0 * G0 * z_f))) / G0
                iip_cr_now = p_cr + v_in_cr * t_imp_f
                if (self.gnc_v2.use_hold_down_sequencer and q_pa < fts_q_lim) or use_asds_fts:
                    iip_cr = iip_cr_now
                    w_fts_emg_r = (
                        _smoothstep((abs(iip_cr) - 10_000.0) / 6_000.0)
                        if (self.gnc_v2.use_block2_margin_hardening and (not use_asds_fts))
                        else 0.0
                    )
                    fts_lim_deg = (
                        30.0
                        if use_asds_fts
                        else (
                            30.0 + 4.0 * w_fts_emg_r
                            if self.gnc_v2.use_block2_margin_hardening
                            else 12.0
                        )
                    )
                    fts_div_m = (
                        950.0
                        if use_asds_fts
                        else (
                            550.0 - 100.0 * w_fts_emg_r
                            if self.gnc_v2.use_block2_margin_hardening
                            else 1_800.0
                        )
                    )
                    fts_trim = max(
                        radians(-fts_lim_deg),
                        min(radians(fts_lim_deg), -radians(iip_cr / fts_div_m)),
                    )
                    y_trim_lim = (
                        max(
                            trim_lim,
                            radians(3.6 + 32.4 * _smoothstep((18_000.0 - q_pa) / 12_000.0)),
                        )
                        if use_asds_fts
                        else max(
                            trim_lim,
                            radians(
                                (3.6 if self.gnc_v2.use_block2_margin_hardening else 3.2)
                                + (32.4 if self.gnc_v2.use_block2_margin_hardening else 13.8)
                                * _smoothstep(
                                    (18_000.0 - q_pa) / 12_000.0
                                    if self.gnc_v2.use_block2_margin_hardening
                                    else (16_000.0 - q_pa) / 10_000.0
                                )
                            ),
                        )
                    )
                    pitch_y = flow_inert_y + max(
                        -y_trim_lim, min(y_trim_lim, 2.80 * (0.0 - flow_inert_y) + fts_trim)
                    )
                else:
                    pitch_y = flow_inert_y + max(
                        -trim_lim, min(trim_lim, 1.60 * (0.0 - flow_inert_y))
                    )
                if self.gnc_v2.use_v65_smooth_gnc:
                    w_gt_alt = _smoothstep((est.pos_enu_m[2] - gt_alt_start) / 1_500.0)
                    pitch_x = (1.0 - w_gt_alt) * base_px_gt + w_gt_alt * pitch_x
                    pitch_y = (1.0 - w_gt_alt) * base_py_gt + w_gt_alt * pitch_y

        # Protect 3D Max-Q structural q * total_alpha bound with circular norm clamp
        if q_pa > 100.0:
            dep = _smoothstep((est.vel_enu_m_s[2] - 40.0) / 60.0)
            w_lo_alt = (
                1.0 - _smoothstep((est.pos_enu_m[2] - 2_350.0) / 550.0)
                if (self.gnc_v2.use_block2_margin_hardening and self._asds_mode_active)
                else 0.0
            )
            ang_budget = (
                16.0
                - (14.6 if self.gnc_v2.use_v70_ground_vortex_ff else 14.3)
                * _smoothstep((q_pa - 2_500.0) / 5_500.0)
                if (self.gnc_v2.use_block2_margin_hardening and (not self._asds_mode_active))
                else (16.0 - 13.5 * _smoothstep((q_pa - 2_500.0) / 5_500.0))
            )
            fy_deg_abs = abs(degrees(flow_y))
            w_cr_asds = (
                _smoothstep((fy_deg_abs - 2.0) / 1.8)
                if (self.gnc_v2.use_block2_margin_hardening and self._asds_mode_active)
                else 1.0
            )
            q_lo_asds_start = (
                6_000.0 + 1_000.0 * w_tw_asds
                if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                else 7_500.0
            )
            if w_lo_alt > 1e-6 and q_pa > q_lo_asds_start:
                tw_fl_asds = (
                    1.85
                    * w_tw_asds
                    * (1.0 - _smoothstep((degrees(flow_x) - 1.5) / 2.5))
                    * (1.0 - _smoothstep((q_pa - 6_800.0) / 1_500.0))
                )
                asds_lo_floor = max(0.15 + 0.45 * w_cr_asds, tw_fl_asds)
                ang_budget = max(
                    asds_lo_floor,
                    ang_budget
                    - (2.50 - asds_lo_floor)
                    * w_lo_alt
                    * _smoothstep((q_pa - q_lo_asds_start) / 2_500.0),
                )
            p_cr_b = (
                est.pos_enu_m[0] * u_cr_x + est.pos_enu_m[1] * u_cr_y
                if has_custom_az
                else est.pos_enu_m[1]
            )
            z_fb = max(0.0, est.pos_enu_m[2])
            vz_fb = est.vel_enu_m_s[2]
            t_imp_fb = (vz_fb + sqrt(max(0.0, vz_fb * vz_fb + 2.0 * G0 * z_fb))) / G0
            abs_iip_cr = abs(p_cr_b + v_in_cr * t_imp_fb)
            w_fts_emg_b = (
                _smoothstep((abs_iip_cr - 10_000.0) / 6_000.0)
                if (self.gnc_v2.use_block2_margin_hardening and (not self._asds_mode_active))
                else 0.0
            )
            fts_alt_min = 8_500.0 if self.gnc_v2.use_block2_margin_hardening else 14_000.0
            fts_q_cap = 32_000.0 if self.gnc_v2.use_block2_margin_hardening else 18_000.0
            q_fts_hi = 9_500.0 + 350.0 * w_fts_emg_b
            if (
                self.gnc_v2.use_hold_down_sequencer
                and est.pos_enu_m[2] > fts_alt_min
                and q_pa < fts_q_cap
            ):
                if self.gnc_v2.use_block2_margin_hardening and q_pa < q_fts_hi:
                    q_knee_r = 3_000.0 + 4_500.0 * w_fts_emg_b
                    ang_budget = max(
                        ang_budget,
                        (34.0 + 4.0 * w_fts_emg_b)
                        - (29.8 + 4.0 * w_fts_emg_b)
                        * _smoothstep((q_pa - q_knee_r) / (q_fts_hi - q_knee_r)),
                    )
                elif self.gnc_v2.use_block2_margin_hardening:
                    w_fts_hiq = _smoothstep((est.pos_enu_m[2] - 8_500.0) / 3_500.0) * _smoothstep(
                        (abs_iip_cr - 2_200.0) / 3_800.0
                    )
                    hiq_fts_cap = 3.55 + 0.65 * _smoothstep((28_000.0 - q_pa) / 10_000.0)
                    ang_budget = max(ang_budget, hiq_fts_cap * w_fts_hiq)
                    if est.pos_enu_m[2] > 12_500.0 and q_pa < 21_000.0:
                        ang_budget = max(ang_budget, 3.65 + 0.55 * w_fts_emg_b)
                else:
                    ang_budget = max(
                        ang_budget, 16.0 - 12.2 * _smoothstep((q_pa - 3_000.0) / 8_000.0)
                    )
            if (
                self.gnc_v2.use_block2_margin_hardening
                and self._asds_mode_active
                and est.pos_enu_m[2] > 8_500.0
                and q_pa < 32_000.0
            ):
                if q_pa < 9_500.0:
                    ang_budget = max(
                        ang_budget, 36.0 - 31.8 * _smoothstep((q_pa - 3_000.0) / 6_500.0)
                    )
                else:
                    w_fts_hiq_a = _smoothstep((est.pos_enu_m[2] - 8_500.0) / 3_500.0) * _smoothstep(
                        (abs_iip_cr - 5_000.0) / 7_000.0
                    )
                    hiq_fts_cap_a = 3.55 + 0.60 * _smoothstep((28_000.0 - q_pa) / 10_000.0)
                    ang_budget = max(ang_budget, hiq_fts_cap_a * w_fts_hiq_a)
                    if est.pos_enu_m[2] > 13_000.0 and q_pa < 22_000.0:
                        ang_budget = max(ang_budget, 3.55)
            flow_x_eff = flow_x
            flow_y_eff = flow_y
            lr_q_min = (
                5_500.0 + 1_500.0 * w_cr_asds
                if (self.gnc_v2.use_block2_margin_hardening and self._asds_mode_active)
                else 7_000.0
            )
            lr_z_max = (
                5_600.0 - 1_000.0 * w_cr_asds
                if (self.gnc_v2.use_block2_margin_hardening and self._asds_mode_active)
                else 4_600.0
            )
            if (
                self.gnc_v2.use_block2_margin_hardening
                and t_asc >= t_kick_end
                and q_pa > lr_q_min
                and est.pos_enu_m[2] < lr_z_max
            ):
                w_lr = _smoothstep((q_pa - lr_q_min) / 2_000.0) * (
                    1.0 - _smoothstep((est.pos_enu_m[2] - (lr_z_max - 1_000.0)) / 1_000.0)
                )
                tb_w = quat_to_rotmat(est.quat_wxyz) @ np.asarray(
                    est.torque_bias_body_nm, dtype=np.float64
                )
                tb_dr = (
                    float(tb_w[1]) * u_dr_x - float(tb_w[0]) * u_dr_y
                    if has_custom_az
                    else float(tb_w[1])
                )
                tb_cr = (
                    float(tb_w[1]) * u_cr_x - float(tb_w[0]) * u_cr_y
                    if has_custom_az
                    else -float(tb_w[0])
                )
                tb_db = 2_000.0 + 2_000.0 * w_cr_asds if self._asds_mode_active else 4_000.0
                lr_cap_deg = (
                    (4.4 if self.gnc_v2.use_v82_zerohover_glide else 4.0) - 0.8 * w_cr_asds
                    if self._asds_mode_active
                    else 3.2
                )
                lr_gain_deg = (
                    (4.7 if self.gnc_v2.use_v82_zerohover_glide else 4.2) - 0.4 * w_cr_asds
                    if self._asds_mode_active
                    else 3.8
                )
                lr_dr_floor_base = -4.0 + 2.4 * w_cr_asds if self._asds_mode_active else -1.6
                lr_dr_floor = (1.0 - w_tw_asds) * lr_dr_floor_base + w_tw_asds * (-0.25)
                lr_dr = max(
                    radians(lr_dr_floor),
                    (1.0 if tb_dr >= 0.0 else -1.0)
                    * min(
                        radians(lr_cap_deg),
                        radians(lr_gain_deg) * max(0.0, abs(tb_dr) - tb_db) / 10_000.0,
                    )
                    * w_lr,
                )
                lr_cr = (
                    (1.0 if tb_cr >= 0.0 else -1.0)
                    * min(
                        radians(lr_cap_deg),
                        radians(lr_gain_deg) * max(0.0, abs(tb_cr) - tb_db) / 10_000.0,
                    )
                    * w_lr
                )
                flow_x_eff += lr_dr
                flow_y_eff += lr_cr
            if (
                self.gnc_v2.use_v65_smooth_gnc
                and t_asc >= t_kick_end
                and q_pa > 4_000.0
                and est.pos_enu_m[2] <= 22_000.0
            ):
                a_lat_dr_raw = (
                    est.accel_bias_world_m_s2[0] * u_dr_x + est.accel_bias_world_m_s2[1] * u_dr_y
                    if has_custom_az
                    else est.accel_bias_world_m_s2[0]
                )
                a_lat_cr_raw = (
                    est.accel_bias_world_m_s2[0] * u_cr_x + est.accel_bias_world_m_s2[1] * u_cr_y
                    if has_custom_az
                    else est.accel_bias_world_m_s2[1]
                )
                a_lp = 1.0 - exp(-s.control_dt_s / 0.30)
                self._asc_a_lat_lpf_xy[0] += a_lp * (a_lat_dr_raw - self._asc_a_lat_lpf_xy[0])
                self._asc_a_lat_lpf_xy[1] += a_lp * (a_lat_cr_raw - self._asc_a_lat_lpf_xy[1])
                w_lr_jet = (
                    _smoothstep((q_pa - 4_000.0) / 2_500.0)
                    * _smoothstep((est.pos_enu_m[2] - 4_200.0) / 1_800.0)
                    * (1.0 - _smoothstep((est.pos_enu_m[2] - 19_000.0) / 3_000.0))
                )
                if w_lr_jet > 1e-6:
                    s_ref_a = pi * (self.vehicle.geometry.body_radius_m**2)
                    a_per_rad = max(
                        3.0,
                        q_pa
                        * s_ref_a
                        * self.vehicle.aerodynamics.slender_lift_slope
                        / max(mass, 1.0),
                    )
                    for idx_al, a_val in enumerate(self._asc_a_lat_lpf_xy):
                        mag_al = max(0.0, abs(a_val) - 0.15)
                        sgn_al = 1.0 if a_val >= 0.0 else -1.0
                        d_trim = max(
                            -radians(3.0),
                            min(radians(3.0), -sgn_al * (0.65 * mag_al / a_per_rad) * w_lr_jet),
                        )
                        if idx_al == 0:
                            flow_x_eff += d_trim
                        else:
                            flow_y_eff += d_trim
            if (
                self.gnc_v2.use_v82_zerohover_glide
                and self._asds_mode_active
                and t_asc >= t_kick_end
                and q_pa > 8_600.0
                and speed > 40.0
            ):
                r_wb_a = quat_to_rotmat(est.quat_wxyz)
                cos_aoa_a = max(
                    -1.0,
                    min(
                        1.0,
                        (
                            float(r_wb_a[0, 2]) * float(v_air[0])
                            + float(r_wb_a[1, 2]) * float(v_air[1])
                            + float(r_wb_a[2, 2]) * float(v_air[2])
                        )
                        / speed,
                    ),
                )
                alpha_air_deg = degrees(acos(cos_aoa_a))
                s_ref_emg = pi * (self.vehicle.geometry.body_radius_m**2)
                a_per_rad_emg = max(
                    3.0,
                    q_pa
                    * s_ref_emg
                    * self.vehicle.aerodynamics.slender_lift_slope
                    / max(mass, 1.0),
                )
                d_aoa_imu_deg = degrees(
                    hypot(self._asc_a_lat_lpf_xy[0], self._asc_a_lat_lpf_xy[1]) / a_per_rad_emg
                )
                w_fts_safe_a = 1.0 - _smoothstep((abs_iip_cr - 25_000.0) / 5_000.0)
                w_aoa_emg = (
                    _smoothstep((q_pa - 8_600.0) / 1_000.0)
                    * max(
                        _smoothstep((alpha_air_deg - 3.60) / 0.65),
                        _smoothstep((alpha_air_deg + 0.70 * d_aoa_imu_deg - 4.05) / 0.65),
                    )
                    * w_fts_safe_a
                )
                if w_aoa_emg > 1e-6:
                    for idx_em, a_val in enumerate(self._asc_a_lat_lpf_xy):
                        mag_em = max(0.0, abs(a_val) - 0.15)
                        sgn_em = 1.0 if a_val >= 0.0 else -1.0
                        d_em = max(
                            -radians(1.5),
                            min(
                                radians(1.5),
                                -sgn_em * (0.35 * mag_em / a_per_rad_emg) * w_aoa_emg,
                            ),
                        )
                        if idx_em == 0:
                            flow_x_eff += d_em
                        else:
                            flow_y_eff += d_em
                    ang_budget = (1.0 - w_aoa_emg) * ang_budget + w_aoa_emg * min(
                        ang_budget, 0.85
                    )
            qa_boost = 0.25 + 0.08 * w_fts_emg_b
            qa_knee = 4_000.0 + 2_600.0 * w_fts_emg_b
            w_qa_alt = (
                _smoothstep((est.pos_enu_m[2] - 10_000.0) / 4_000.0)
                if self.gnc_v2.use_v65_smooth_gnc
                else (1.0 if est.pos_enu_m[2] > 12_000.0 else 0.0)
            )
            q_alpha_frac = (
                0.55
                + w_qa_alt * qa_boost * (1.0 - _smoothstep((q_pa - qa_knee) / (q_fts_hi - qa_knee)))
                if self.gnc_v2.use_block2_margin_hardening
                else 0.55
            )
            allow = radians(
                min(
                    ang_budget,
                    q_alpha_frac * self.vehicle.safety.max_q_alpha_kpa_deg * 1_000.0 / q_pa,
                )
            )
            dx_a = pitch_x - dep * flow_x_eff
            dy_a = pitch_y - dep * flow_y_eff
            if (
                self.gnc_v2.use_block2_margin_hardening
                and q_pa > 7_500.0
                and est.pos_enu_m[2] < 2_900.0
            ):
                w_lo_dx = (1.0 - _smoothstep((est.pos_enu_m[2] - 2_350.0) / 550.0)) * _smoothstep(
                    (q_pa - 7_500.0) / 2_200.0
                )
                dx_lim = radians(
                    (2.50 - (2.15 - 1.50 * w_tw_asds) * w_lo_dx)
                    if self._asds_mode_active
                    else (1.70 - 1.25 * w_lo_dx)
                )
                dx_a = max(-dx_lim, min(dx_lim, dx_a))
                pitch_x = dep * flow_x_eff + dx_a
            d_norm = hypot(dx_a, dy_a)
            if d_norm > allow and d_norm > 1e-12:
                sc_a = allow / d_norm
                pitch_x = dep * flow_x_eff + dx_a * sc_a
                pitch_y = dep * flow_y_eff + dy_a * sc_a

        time_to_res = (prop_est_kg - sep_min_prop_target - shutdown_res) / max(flow_for_res, 1.0)
        if self.sep_align_started_s is None and (
            (est.vel_enu_m_s[2] > 100.0 and time_to_res <= s.separation_alignment_preview_s)
            or (self.vehicle.use_v60_core_physics and self.cutoff_pending)
        ):
            self.sep_align_started_s = est.time_s
        if self.sep_align_started_s is not None:
            blend_dur = (
                min(1.0, s.separation_alignment_blend_s)
                if (self.vehicle.use_v60_core_physics and self.cutoff_pending)
                else s.separation_alignment_blend_s
            )
            blend = _smoothstep((est.time_s - self.sep_align_started_s) / blend_dur)
            pitch_x += blend * (flow_x - pitch_x)
            pitch_y += blend * (flow_y - pitch_y)

        if has_custom_az:
            px_enu = pitch_x * u_dr_x + pitch_y * u_cr_x
            py_enu = pitch_x * u_dr_y + pitch_y * u_cr_y
            pitch_x, pitch_y = px_enu, py_enu
        if self.gnc_v2.use_v65_smooth_gnc and (not est.on_pad):
            if not self._has_asc_pitch_filt:
                self._asc_pitch_filt_xy = [pitch_x, pitch_y]
                self._has_asc_pitch_filt = True
            else:
                a_pf = 1.0 - exp(-s.control_dt_s / 0.35)
                dpx = a_pf * (pitch_x - self._asc_pitch_filt_xy[0])
                dpy = a_pf * (pitch_y - self._asc_pitch_filt_xy[1])
                max_dp = radians(4.5) * s.control_dt_s
                dp_n = hypot(dpx, dpy)
                if dp_n > max_dp and dp_n > 1e-12:
                    dpx *= max_dp / dp_n
                    dpy *= max_dp / dp_n
                self._asc_pitch_filt_xy[0] += dpx
                self._asc_pitch_filt_xy[1] += dpy
                pitch_x = self._asc_pitch_filt_xy[0]
                pitch_y = self._asc_pitch_filt_xy[1]

        t_k_asc, _, _ = self.forecast_atmo.at(est.pos_enu_m[2])
        mach_asc = speed / sqrt(1.4 * R_AIR * max(t_k_asc, 150.0)) if speed > 1.0 else 0.0
        ascent_mask_7: tuple[bool, bool, bool, bool, bool, bool, bool] | None = None
        if self.cutoff_pending:
            if not self.vehicle.use_v60_core_physics:
                pitch_x = flow_x * u_dr_x + flow_y * u_cr_x if has_custom_az else flow_x
                pitch_y = flow_x * u_dr_y + flow_y * u_cr_y if has_custom_az else flow_y
            throttle = 0.0
            active_engines = 0
            if self.fdir is not None:
                ascent_mask_7 = (False, False, False, False, False, False, False)
        else:
            min_m = mass - 0.01 * self.vehicle.launch_mass_kg
            g_cap_asc = 3.95 if self.vehicle.use_v50_full_thermo_tvc else 3.55
            thrust = min(full_t, g_cap_asc * G0 * min_m / 1.03)
            w_q_gate = (
                _smoothstep(
                    (q_pa - 0.40 * self.vehicle.safety.max_q_pa)
                    / max(0.15 * self.vehicle.safety.max_q_pa, 1.0)
                )
                if self.gnc_v2.use_v65_smooth_gnc
                else (1.0 if q_pa > 0.55 * self.vehicle.safety.max_q_pa else 0.0)
            )
            if w_q_gate > 1e-6 and speed > 10.0:
                _, _, rho_hi = self.forecast_atmo.at(est.pos_enu_m[2] + 20.0)
                grad = (log(max(rho_hi, 1e-30)) - log(max(rho, 1e-30))) / 20.0
                if self.vehicle.use_v50_full_thermo_tvc:
                    tb_xy_asc = hypot(
                        float(est.torque_bias_body_nm[0]),
                        float(est.torque_bias_body_nm[1]),
                    )
                    b_ax_z = quat_to_rotmat(est.quat_wxyz)[:, 2]
                    cos_a_est = max(-1.0, min(1.0, float(b_ax_z @ v_air) / max(speed, 1e-6)))
                    qa_est_kpa_deg = (q_pa * 1e-3) * degrees(acos(cos_a_est))
                    w_qa_lr_raw = _smoothstep((q_pa - 27_500.0) / 2_000.0) * max(
                        _smoothstep((qa_est_kpa_deg - 95.0) / 25.0),
                        _smoothstep((tb_xy_asc - 30_000.0) / 12_000.0),
                    )
                    w_qa_use = w_qa_lr_raw
                    w_mach_bucket = 0.0
                    if self.gnc_v2.use_v65_smooth_gnc:
                        a_wq = 1.0 - exp(-s.control_dt_s / 0.25)
                        self._w_qa_lr_filt += a_wq * (w_qa_lr_raw - self._w_qa_lr_filt)
                        w_qa_use = self._w_qa_lr_filt
                        polar_bkt_sc = (
                            0.0 if abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 25.0 else 1.0
                        )
                        w_mach_bucket = (
                            polar_bkt_sc
                            * _smoothstep((mach_asc - 0.78) / 0.14)
                            * (1.0 - _smoothstep((mach_asc - 1.24) / 0.16))
                            * _smoothstep((q_pa - 14_000.0) / 6_000.0)
                        )
                    q_frac_asc = 0.84 - 0.14 * w_qa_use - 0.09 * w_mach_bucket
                else:
                    q_frac_asc = 0.77
                rob_q = q_frac_asc * self.vehicle.safety.max_q_pa / 1.10
                cap = sqrt(2.0 * rob_q / max(rho, 1e-9))
                des = -0.5 * cap * grad * est.vel_enu_m_s[2] + 0.7 * (cap - speed)
                free_v = (
                    (float(bf_w[0]) / mass) * float(v_air[0])
                    + (float(bf_w[1]) / mass) * float(v_air[1])
                    + (float(bf_w[2]) / mass - self._gravity(est.pos_enu_m[2])) * float(v_air[2])
                ) / speed
                d_vec = np.array(
                    [sin(pitch_x), sin(pitch_y) * cos(pitch_x), cos(pitch_x) * cos(pitch_y)]
                )
                d_vec /= float(np.linalg.norm(d_vec))
                proj = float(d_vec @ v_air) / speed
                if proj > 0.05:
                    min_asc_thr = 1e-3 * full_t if self.vehicle.use_v50_full_thermo_tvc else 0.0
                    thrust_q_cap = min(thrust, max(min_asc_thr, mass * (des - free_v) / proj))
                    thrust = (1.0 - w_q_gate) * thrust + w_q_gate * thrust_q_cap
            if self.fdir is not None:
                ascent_mask_7 = self.fdir.healthy_ascent_mask()
                active_engines = sum(1 for v in ascent_mask_7 if v)
            else:
                active_engines = self.vehicle.propulsion.engine_count
            throttle = self.vehicle.propulsion.quantize_throttle(
                thrust / max(full_t, 1.0), active_engines
            )
            if self.gnc_v2.use_v65_smooth_gnc:
                if (not self.gnc_v2.use_hold_down_sequencer) and t_asc < 0.45:
                    lo_asc = self.vehicle.propulsion.throttle_bounds(active_engines)[0]
                    w_lo_r = 0.35 + 0.65 * _smoothstep(t_asc / 0.45)
                    throttle = self.vehicle.propulsion.quantize_throttle(
                        max(lo_asc, throttle * w_lo_r), active_engines
                    )
                if (
                    (not fdir_eo_ascent)
                    and (not is_abort_ascent)
                    and active_engines == 7
                    and est.pos_enu_m[2] > 28_000.0
                    and est.vel_enu_m_s[2] > 100.0
                ):
                    prop_above_meco = prop_est_kg - sep_min_prop_target - shutdown_res
                    t_rem_full = prop_above_meco / max(full_flow, 1.0)
                    is_polar_meco = abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 25.0
                    t_meco_s1 = 0.75 if is_polar_meco else 1.50
                    t_meco_s2 = 0.35 if is_polar_meco else 0.65
                    if t_rem_full <= t_meco_s2:
                        self._asc_soft_meco_stage = max(self._asc_soft_meco_stage, 2)
                    elif t_rem_full <= t_meco_s1:
                        self._asc_soft_meco_stage = max(self._asc_soft_meco_stage, 1)
                    if self._asc_soft_meco_stage == 1:
                        ascent_mask_7 = (True, True, False, True, True, False, True)
                        active_engines = 5
                        frac_s1 = max(
                            0.0,
                            min(1.0, (t_rem_full - t_meco_s2) / max(t_meco_s1 - t_meco_s2, 1e-3)),
                        )
                        thr_s1 = 0.56 + 0.154 * _smoothstep(frac_s1)
                        throttle = self.vehicle.propulsion.quantize_throttle(
                            min(throttle, thr_s1), 5
                        )
                    elif self._asc_soft_meco_stage == 2:
                        ascent_mask_7 = (True, True, False, False, True, False, False)
                        active_engines = 3
                        frac_s2 = max(0.0, min(1.0, t_rem_full / t_meco_s2))
                        lo3_m = self.vehicle.propulsion.throttle_bounds(3)[0]
                        thr_s2 = lo3_m + (0.428 - lo3_m) * _smoothstep(frac_s2)
                        throttle = self.vehicle.propulsion.quantize_throttle(
                            min(throttle, thr_s2), 3
                        )
                if self._asc_soft_meco_stage == 0 and t_asc >= 0.45 and self._has_prev_asc_thr:
                    max_dthr = 0.25 * s.control_dt_s
                    thr_clamped = max(
                        self._prev_asc_thr - max_dthr, min(self._prev_asc_thr + max_dthr, throttle)
                    )
                    throttle = self.vehicle.propulsion.quantize_throttle(
                        thr_clamped, active_engines
                    )
                self._prev_asc_thr = throttle
                self._has_prev_asc_thr = True

        dir_des = np.array(
            [sin(pitch_x), sin(pitch_y) * cos(pitch_x), cos(pitch_x) * cos(pitch_y)],
            dtype=np.float64,
        )
        q_des = (
            pointing_dir_to_quat_az_wxyz(dir_des, self.gnc_v2.launch_azimuth_deg)
            if self.vehicle.use_v60_core_physics
            else pointing_dir_to_quat_wxyz(dir_des)
        )
        asc_rate_lim = 8.0
        asc_acc_lim = 2.5
        if self.gnc_v2.use_v65_smooth_gnc and (not est.on_pad):
            dm_asc = (mach_asc - 1.05) / 0.25
            w_tq = max(
                _smoothstep((q_pa - 16_000.0) / 10_000.0),
                exp(-(dm_asc * dm_asc)) * _smoothstep((q_pa - 8_000.0) / 6_000.0),
            )
            b_z_dot = max(
                -1.0,
                min(
                    1.0,
                    float(r_wb[0, 2] * v_air[0] + r_wb[1, 2] * v_air[1] + r_wb[2, 2] * v_air[2])
                    / max(speed, 1.0),
                ),
            )
            aoa_deg = degrees(acos(b_z_dot))
            w_emg_aoa = _smoothstep((aoa_deg - 4.0) / 2.5)
            asc_rate_lim = 8.0 - 2.2 * w_tq * (1.0 - w_emg_aoa)
            asc_acc_lim = 2.5 - 0.65 * w_tq * (1.0 - w_emg_aoa)
        gim, rcs, fins = self._attitude_allocate_3d(
            est,
            q_des,
            throttle,
            rate_limit_deg_s=asc_rate_lim,
            accel_limit_deg_s2=asc_acc_lim,
            accel_guard_deg_s2=(
                asc_acc_lim if (self.gnc_v2.use_v70_ground_vortex_ff and (not est.on_pad)) else 3.5
            ),
            allow_fin=False,
            use_xy_torque_bias=(self.gnc_v2.use_structural_filter and (not est.on_pad)),
            engine_mask_7=ascent_mask_7,
        )
        self.last_diag = GuidanceDiagnostics3D(
            phase="ascent",
            tilt_target_deg=degrees(tilt_angle_rad(q_des)),
            roll_deg=degrees(roll_angle_rad(est.quat_wxyz)),
        )
        return ActuatorCommand3D(
            throttle_cmd=throttle,
            active_engines=active_engines,
            gimbal_rad=gim,
            rcs_torque_nm=rcs,
            fin_deflection_rad=fins,
            deploy_fins=False,
            deploy_gear=False,
            phase="ascent",
            engine_mask_7=ascent_mask_7,
            mission_mode=self._effective_mission_mode(),
            fdir_state=(
                self._fdir_status.fdir_state if self._fdir_status is not None else "NOMINAL"
            ),
        )

    def _landing_burn_guidance(
        self, est: EstimatedState3D, mass: float, cg: float, h: float
    ) -> ActuatorCommand3D:
        s = self.settings
        _, p_pa, _ = self.forecast_atmo.at(est.pos_enu_m[2])
        g_loc = self._gravity(est.pos_enu_m[2])
        h_vref = max(0.0, h)
        if self._asds_mode_active:
            deck_now = self._current_deck_pred(est.time_s)
            om_lead_s = (
                0.30
                if self.gnc_v2.use_v82_zerohover_glide
                else (0.38 if self.gnc_v2.use_block2_margin_hardening else 0.58)
            )
            deck_lead_om = self._current_deck_pred(est.time_s + om_lead_s)
            p_d = deck_now.pos_enu_m
            v_d = deck_now.vel_enu_m_s
            n_d = deck_now.normal_enu
            om_d_w = deck_lead_om.omega_world_rad_s
            if self.gnc_v2.use_block2_margin_hardening and self._has_last_deck_om:
                dt_om_age = max(0.0, est.time_s - self._last_deck_om_t_s)
                if dt_om_age < 2.0:
                    deck_at_meas = self._current_deck_pred(self._last_deck_om_t_s)
                    w_anchor = exp(-dt_om_age / 1.0)
                    om_d_w = (
                        om_d_w[0]
                        + w_anchor * (self._last_deck_om_w[0] - deck_at_meas.omega_world_rad_s[0]),
                        om_d_w[1]
                        + w_anchor * (self._last_deck_om_w[1] - deck_at_meas.omega_world_rad_s[1]),
                        om_d_w[2]
                        + w_anchor * (self._last_deck_om_w[2] - deck_at_meas.omega_world_rad_s[2]),
                    )
                    if self.gnc_v2.use_v70_ground_vortex_ff and dt_om_age < 1.5:
                        w_apv = exp(-dt_om_age / 0.85)
                        p_d = (
                            p_d[0]
                            + w_apv * (self._last_deck_pos_enu[0] - deck_at_meas.pos_enu_m[0]),
                            p_d[1]
                            + w_apv * (self._last_deck_pos_enu[1] - deck_at_meas.pos_enu_m[1]),
                            p_d[2]
                            + w_apv * (self._last_deck_pos_enu[2] - deck_at_meas.pos_enu_m[2]),
                        )
                        v_d = (
                            v_d[0]
                            + w_apv * (self._last_deck_vel_enu[0] - deck_at_meas.vel_enu_m_s[0]),
                            v_d[1]
                            + w_apv * (self._last_deck_vel_enu[1] - deck_at_meas.vel_enu_m_s[1]),
                            v_d[2]
                            + w_apv * (self._last_deck_vel_enu[2] - deck_at_meas.vel_enu_m_s[2]),
                        )
            w_dvel = (
                _smoothstep((65.0 - h_vref) / 28.0)
                if self.gnc_v2.use_v70_ground_vortex_ff
                else (
                    _smoothstep((45.0 - h_vref) / 22.0)
                    if self.gnc_v2.use_block2_margin_hardening
                    else _smoothstep((35.0 - h_vref) / 20.0)
                )
            )
            p_rel_xy = (est.pos_enu_m[0] - p_d[0], est.pos_enu_m[1] - p_d[1])
            v_rel_xy = (
                est.vel_enu_m_s[0] - v_d[0] * w_dvel,
                est.vel_enu_m_s[1] - v_d[1] * w_dvel,
            )
            vz_eff = est.vel_enu_m_s[2] - v_d[2] * w_dvel
            vz_down = max(0.0, -vz_eff)
        else:
            p_d = (0.0, 0.0, 0.0)
            v_d = (0.0, 0.0, 0.0)
            n_d = (0.0, 0.0, 1.0)
            om_d_w = (0.0, 0.0, 0.0)
            p_rel_xy = (est.pos_enu_m[0], est.pos_enu_m[1])
            v_rel_xy = (est.vel_enu_m_s[0], est.vel_enu_m_s[1])
            vz_eff = est.vel_enu_m_s[2]
            vz_down = max(0.0, -est.vel_enu_m_s[2])
            if self.gnc_v2.use_block2_margin_hardening:
                self._vb_v_hist_x[self._vb_v_hist_idx] = float(v_rel_xy[0])
                self._vb_v_hist_y[self._vb_v_hist_idx] = float(v_rel_xy[1])
                self._vb_v_hist_idx = (self._vb_v_hist_idx + 1) % 8
                if self._vb_v_hist_cnt < 8:
                    self._vb_v_hist_cnt += 1

        # B09: Tier-3 Autonomous Terminal Wave-Off Divert (gear fail, extreme deck tilt, 0-eng)
        if self.gnc_v2.use_v65_autonomy_fdir and (not self.wave_off_divert):
            gear_stuck = False
            if (
                (not self.gnc_v2.use_chopstick_catch)
                and (self._gear_deploy_start_s is not None)
                and 8.0 < h_vref < 250.0
            ):
                el_gd = est.time_s - self._gear_deploy_start_s
                gd_fast_t = 0.55 if self.gnc_v2.use_v70_ground_vortex_ff else 0.80
                gear_stuck = (el_gd >= gd_fast_t and est.gear_extension < 0.15) or (
                    el_gd >= self.vehicle.landing_gear.deployment_time_s + 0.50
                    and est.gear_extension < 0.80
                )
            deck_unsafe = False
            if self._asds_mode_active and 15.0 < h_vref < 240.0:
                dtilt_wo = degrees(acos(max(-1.0, min(1.0, float(n_d[2])))))
                if dtilt_wo > 5.2:
                    self._wave_off_deck_tilt_s += s.control_dt_s
                else:
                    self._wave_off_deck_tilt_s = max(
                        0.0, self._wave_off_deck_tilt_s - 2.0 * s.control_dt_s
                    )
                deck_unsafe = self._wave_off_deck_tilt_s >= 1.20
            no_eng_wo = False
            compound_wo = False
            if self.fdir is not None:
                no_eng_wo = (self.fdir.select_1eng_mask()[1] == 0) and 5.0 < h_vref < 300.0
                eo_wo = any(self.fdir.engine_failed)
                fj_wo = any(self.fdir.fin_jammed)
                compound_wo = (
                    eo_wo
                    and fj_wo
                    and 10.0 < h_vref < 45.0
                    and degrees(tilt_angle_rad(est.quat_wxyz)) > 18.0
                )
            if gear_stuck or deck_unsafe or no_eng_wo or compound_wo:
                self.wave_off_divert = True
                self.wave_off_time_s = float(est.time_s)
                self.in_vertical_body = False
                self._mpc_terminal_latched = True
                self._wave_off_target_xy = (
                    (float(p_d[0]) + 75.0, float(p_d[1]) + 45.0)
                    if self._asds_mode_active
                    else (70.0, 0.0)
                )

        # Smooth causal horizontal/vertical acceleration bias compensation
        blend_b = _smoothstep((950.0 - h) / 250.0)
        b_vec = np.asarray(est.accel_bias_world_m_s2, dtype=np.float64)
        b_norm = float(np.linalg.norm(b_vec))
        b_sc = min(1.0, 3.5 / max(b_norm, 1e-9)) * blend_b
        b_xy = b_sc * b_vec[0:2]
        b_z = float(b_sc * b_vec[2])
        r_bxy_now = hypot(p_rel_xy[0], p_rel_xy[1])
        tau_bxy = (
            0.60
            if self.in_vertical_body
            else (
                1.45 - 1.00 * _smoothstep((r_bxy_now - 1.15) / 1.35)
                if self.gnc_v2.use_v82_zerohover_glide
                else 1.50
            )
        )
        a_bxy = 1.0 - exp(-s.control_dt_s / tau_bxy)
        self._land_bxy_smooth += a_bxy * (b_xy - self._land_bxy_smooth)
        self._land_bz_smooth += (1.0 - exp(-s.control_dt_s / 0.50)) * (b_z - self._land_bz_smooth)

        n_stage_b = (
            max(1, self.fdir.select_1eng_mask()[1])
            if (self.vehicle.use_v60_core_physics and self.fdir is not None)
            else 1
        )
        t_min_1, _ = compute_engine_thrust_3d(
            self.vehicle.propulsion.throttle_bounds(n_stage_b)[0],
            p_pa,
            self.vehicle,
            active_engines=n_stage_b,
        )
        t_max_1, _ = compute_engine_thrust_3d(
            self.vehicle.propulsion.throttle_bounds(n_stage_b)[1],
            p_pa,
            self.vehicle,
            active_engines=n_stage_b,
        )
        m_light = max(self.vehicle.booster_dry_mass_kg, mass - 0.01 * self.vehicle.launch_mass_kg)
        a_min_1_chk = max(
            1.35
            if (self._asds_mode_active and (not self.gnc_v2.use_v82_zerohover_glide))
            else 0.35,
            t_min_1 / mass - g_loc,
        )
        a_min_1_w = max(a_min_1_chk, 1.03 * t_min_1 / m_light - g_loc)
        a_min_1_eff = a_min_1_w + 0.25
        a_max_1_net = max(a_min_1_eff + 2.5, t_max_1 / mass - g_loc)
        a_vb_nom_v82 = max(1.45, min(2.40, (t_min_1 / mass - g_loc) + 0.55))
        a_lo_safe = (
            a_vb_nom_v82
            if self.gnc_v2.use_v82_zerohover_glide
            else min(a_max_1_net - 3.0, a_min_1_eff + 0.16)
        )
        a_hi_safe = min(
            a_max_1_net - 2.0,
            max(a_lo_safe + 2.0, a_min_1_chk + 0.58 * (a_max_1_net - a_min_1_chk)),
        )
        if self.gnc_v2.use_v82_zerohover_glide:
            v_td = 0.50 if self._asds_mode_active else 0.48
        elif self._asds_mode_active:
            v_td = (
                (
                    0.28
                    if self._hc_rescue_latched
                    else (0.32 + 0.46 * _smoothstep((-float(v_d[2]) - 0.04) / 0.52))
                )
                if self.vehicle.use_v50_full_thermo_tvc
                else (0.28 if self.gnc_v2.use_block2_margin_hardening else 0.35)
            )
        else:
            v_td = (
                0.38
                if self.gnc_v2.use_online_mpc
                else (0.50 if self.gnc_v2.use_strapdown_mekf else s.landing_touchdown_speed_m_s)
            )
        if self.gnc_v2.use_v82_zerohover_glide:
            wd = 1.0
            w_crisp = 0.0
            use_v51_hiwind_rtls = False
            a_lo_v51 = a_lo_safe
            a_hi_v51 = a_hi_safe
            h_shape_v51 = 680.0
            a_lo = a_vb_nom_v82
            a_mid = min(a_max_1_net - 1.8, max(a_lo + 2.0, 4.2 if self._asds_mode_active else 4.6))
            a_hi = min(
                a_max_1_net - 1.8,
                max(a_mid + 1.5, a_min_1_chk + 0.56 * (a_max_1_net - a_min_1_chk)),
            )
            h_flare = 14.0
            h_shape = 600.0 if self._asds_mode_active else 540.0
        elif self.vehicle.use_v43_hoverslam_sep:
            r_div_b = hypot(p_rel_xy[0], p_rel_xy[1])
            v_div_b = hypot(v_rel_xy[0], v_rel_xy[1])
            r_stop_b = hypot(p_rel_xy[0] + 2.5 * v_rel_xy[0], p_rel_xy[1] + 2.5 * v_rel_xy[1])
            d_err_b = max(r_div_b, r_stop_b, 2.8 * v_div_b)
            has_fault_b = self.fdir is not None and (
                any(self.fdir.engine_failed) or any(self.fdir.fin_jammed)
            )
            # Upward-only ratchet so divert envelope never collapses mid-braking
            if has_fault_b:
                self._land_divert_w = 1.0
            elif h_vref > 18.0:
                d_err_b_thr = 24.0 if self._asds_mode_active else 48.0
                d_err_b_span = 36.0 if self._asds_mode_active else 60.0
                w_req_b = _smoothstep((d_err_b - d_err_b_thr) / d_err_b_span)
                if w_req_b > self._land_divert_w:
                    self._land_divert_w = w_req_b
            wd = self._land_divert_w
            a_lo_fast = a_lo_safe
            a_hi_fast = min(
                a_max_1_net - 1.55,
                max(a_lo_fast + 3.0, a_min_1_chk + 0.82 * (a_max_1_net - a_min_1_chk)),
            )
            a_lo_v51 = (1.0 - wd) * a_lo_fast + wd * a_lo_safe
            a_hi_v51 = (1.0 - wd) * a_hi_fast + wd * a_hi_safe
            h_shape_fast = (
                330.0
                if self._asds_mode_active
                else (310.0 if self.vehicle.use_v50_full_thermo_tvc else 260.0)
            )
            h_shape_v51 = (1.0 - wd) * h_shape_fast + wd * 680.0

            # v5.2.0 decoupled terminal convergence gate: crisp Falcon 9 2-zone hoverslam
            # on centered nominal approaches; high-wind RTLS (>6.2 m/s surface forecast wind)
            # preserves the bit-exact v5.1.0 Stage-B profile for 100.00% sloped-pad standing margin.
            w_fc_surf_x, w_fc_surf_y, _ = self.forecast_wind.at(0.0, est.time_s)
            w_fc_surf_spd = hypot(w_fc_surf_x, w_fc_surf_y)
            use_v51_hiwind_rtls = (
                self.vehicle.use_v50_full_thermo_tvc
                and (not self._asds_mode_active)
                and (w_fc_surf_spd > 6.2)
            )
            if h_vref > 190.0:
                self._crisp_no_radar_ticks = 0
            elif h_vref > 16.0:
                if est.radar_foot_height_m is not None:
                    self._crisp_no_radar_ticks = 0
                elif self._crisp_no_radar_ticks < 100:
                    self._crisp_no_radar_ticks += 1
            radar_lost_crisp = self._crisp_no_radar_ticks >= 8
            tilt_b_deg = degrees(tilt_angle_rad(est.quat_wxyz))
            gb_deg_s = degrees(float(np.linalg.norm(est.gyro_bias_body_rad_s)))
            a_lat_dist_b = hypot(float(self._land_bxy_smooth[0]), float(self._land_bxy_smooth[1]))
            h_crisp_top = 95.0 if self._asds_mode_active else 70.0
            h_crisp_span = 30.0 if self._asds_mode_active else 25.0
            r_crisp_thr = 1.60 if self._asds_mode_active else 1.20
            r_crisp_span = 1.60 if self._asds_mode_active else 1.40
            rs_crisp_thr = 1.75 if self._asds_mode_active else 1.60
            rs_crisp_span = 0.85 if self._asds_mode_active else 0.65
            v_crisp_thr = 0.95 if self._asds_mode_active else 0.82
            v_crisp_span = 0.80 if self._asds_mode_active else 0.65
            tl_crisp_thr = 2.60 if self._asds_mode_active else 1.85
            tl_crisp_span = 1.50 if self._asds_mode_active else 1.15
            w_crisp = (
                (1.0 - _smoothstep((h_vref - h_crisp_top) / h_crisp_span))
                * (1.0 - _smoothstep((r_div_b - r_crisp_thr) / r_crisp_span))
                * (1.0 - _smoothstep((r_stop_b - rs_crisp_thr) / rs_crisp_span))
                * (1.0 - _smoothstep((v_div_b - v_crisp_thr) / v_crisp_span))
                * (1.0 - _smoothstep((tilt_b_deg - tl_crisp_thr) / tl_crisp_span))
                * (1.0 - _smoothstep((gb_deg_s - 0.12) / 0.20))
                * (1.0 - _smoothstep((a_lat_dist_b - 0.65) / 0.55))
                if (
                    self.vehicle.use_v50_full_thermo_tvc
                    and (not use_v51_hiwind_rtls)
                    and (not has_fault_b)
                    and (not self._hc_rescue_latched)
                    and (not est.gps_blackout)
                    and (not radar_lost_crisp)
                    and self.landing_single_engine
                )
                else 0.0
            )
            a_lo_crisp = a_lo_safe
            a_hi_crisp = min(
                a_max_1_net - 1.45,
                max(a_lo_crisp + 3.0, a_min_1_chk + 0.84 * (a_max_1_net - a_min_1_chk)),
            )
            a_mid_raw = 4.2 if self._asds_mode_active else 5.6
            a_mid_crisp = max(a_lo_crisp, min(max(a_lo_crisp, a_hi_crisp - 0.8), a_mid_raw))
            h_fl_crisp = 15.0 if self._asds_mode_active else 13.5
            h_shape_crisp = 205.0 if self._asds_mode_active else 170.0

            a_lo = (1.0 - w_crisp) * a_lo_v51 + w_crisp * a_lo_crisp
            a_mid = (1.0 - w_crisp) * a_lo_v51 + w_crisp * a_mid_crisp
            a_hi = (1.0 - w_crisp) * a_hi_v51 + w_crisp * a_hi_crisp
            h_flare = (1.0 - w_crisp) * 1.0 + w_crisp * h_fl_crisp
            h_shape = max(h_flare + 20.0, (1.0 - w_crisp) * h_shape_v51 + w_crisp * h_shape_crisp)
        else:
            wd = 1.0
            w_crisp = 0.0
            use_v51_hiwind_rtls = False
            a_lo_v51 = a_lo_safe
            a_hi_v51 = a_hi_safe
            h_shape_v51 = 680.0
            a_lo = a_lo_safe
            a_mid = a_lo_safe
            a_hi = a_hi_safe
            h_flare = 1.0
            h_shape = 680.0
        v_fl_sq_b = v_td * v_td + (a_lo + a_mid) * h_flare
        v_top_sq_b = v_fl_sq_b + (a_mid + a_hi) * (h_shape - h_flare)
        if use_v51_hiwind_rtls:
            h_c_v51 = min(h_vref, h_shape_v51)
            v_stage_b_cap = sqrt(
                v_td * v_td
                + 2.0 * a_lo_v51 * h_vref
                + ((a_hi_v51 - a_lo_v51) / h_shape_v51) * h_c_v51 * h_c_v51
                + 2.0 * a_hi_v51 * max(0.0, h_vref - h_shape_v51)
            )
            v_top_b = sqrt(v_td * v_td + (a_lo_v51 + a_hi_v51) * h_shape_v51)
            a_ff_2z = a_lo_v51 + (a_hi_v51 - a_lo_v51) * (h_c_v51 / h_shape_v51)
        else:
            v_top_b = sqrt(max(v_td * v_td, v_top_sq_b))
            if h_vref <= h_flare:
                k1_b = (a_mid - a_lo) / max(h_flare, 1e-6)
                v_b_sq = v_td * v_td + 2.0 * a_lo * h_vref + k1_b * h_vref * h_vref
                a_ff_2z = a_lo + k1_b * h_vref
            elif h_vref <= h_shape:
                dh_b = h_vref - h_flare
                k2_b = (a_hi - a_mid) / max(h_shape - h_flare, 1e-6)
                v_b_sq = v_fl_sq_b + 2.0 * a_mid * dh_b + k2_b * dh_b * dh_b
                a_ff_2z = a_mid + k2_b * dh_b
            else:
                v_b_sq = v_top_sq_b + 2.0 * a_hi * (h_vref - h_shape)
                a_ff_2z = a_hi
            v_stage_b_cap = sqrt(max(v_td * v_td, v_b_sq))
        if self.vehicle.use_v43_hoverslam_sep:
            v_sw_fast = min(
                s.landing_v_switch_m_s,
                68.0
                if (self.vehicle.use_v50_full_thermo_tvc and not self._asds_mode_active)
                else 72.0,
            )
            v_sw_safe = min(
                s.landing_v_switch_m_s, sqrt(v_td * v_td + (a_lo_safe + a_hi_safe) * 680.0)
            )
            v_sw_lim = (1.0 - wd) * v_sw_fast + wd * v_sw_safe
        else:
            v_sw_lim = s.landing_v_switch_m_s

        is_abort = self.fdir is not None and self.fdir.mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT"
        land_mask_7: tuple[bool, bool, bool, bool, bool, bool, bool] | None = None
        if self.fdir is not None and self._land_mask_7 is None:
            self._land_mask_7, _ = self.fdir.select_3eng_mask()

        # M3 FDIR Engine-Out mid-landing reconfiguration (CDR §3.4: 3->1 if h > h_stop_1 + 80 m,
        # else hold 2-engine trimmed burn only until 1-engine stopping margin clears or h <= 350 m)
        if (
            self.fdir is not None
            and (not self.landing_single_engine)
            and self._land_mask_7 is not None
        ):
            has_failed_in_mask = any(
                self._land_mask_7[i] and self.fdir.engine_failed[i] for i in range(7)
            )
            in_asym_2eng = sum(1 for v in self._land_mask_7 if v) == 2 and bool(
                self._land_mask_7[0]
            )
            if has_failed_in_mask or in_asym_2eng:
                m_sym3, c_sym3 = self.fdir.select_3eng_mask(
                    current_mask=self._land_mask_7, allow_2eng_trim=False
                )
                if (
                    self.gnc_v2.use_v82_zerohover_glide
                    and has_failed_in_mask
                    and (not in_asym_2eng)
                    and c_sym3 == 3
                    and vz_down > 55.0
                    and h > 350.0
                ):
                    self._land_mask_7 = m_sym3
                else:
                    h_stop_1 = vz_down * vz_down / (2.0 * max(a_max_1_net - 1.0, 2.0)) + 60.0
                    margin_1 = 60.0 if in_asym_2eng else 80.0
                    if h > h_stop_1 + margin_1 or h <= 350.0:
                        self.landing_single_engine = True
                        if self._se_started_s is None:
                            self._se_started_s = est.time_s
                    elif has_failed_in_mask:
                        allow_2eng = not self.gnc_v2.use_v82_zerohover_glide
                        self._land_mask_7, _ = self.fdir.select_3eng_mask(
                            current_mask=self._land_mask_7, allow_2eng_trim=allow_2eng
                        )

        # Monotone 3 -> 1 engine switch + one-shot Clarabel 3D GFOLD SOCP reference plan
        if not self.landing_single_engine and (
            vz_down <= min(v_sw_lim, v_stage_b_cap) or h <= 200.0
        ):
            self.landing_single_engine = True
            if self._se_started_s is None:
                self._se_started_s = est.time_s
            if s.use_socp_reference and (self.online_mpc is None) and (not is_abort) and h > 30.0:
                prob = Gfold3DProblem(
                    pos0_enu_m=(p_rel_xy[0], p_rel_xy[1], max(h, 5.0)),
                    vel0_enu_m_s=(
                        v_rel_xy[0],
                        v_rel_xy[1],
                        min(vz_eff, -2.0),
                    ),
                    a_min_m_s2=t_min_1 / mass,
                    a_max_m_s2=t_max_1 / mass,
                    gravity_m_s2=g_loc,
                    v_touchdown_m_s=v_td,
                    max_tilt_deg=s.landing_divert_max_tilt_deg,
                )
                self.socp_solution = solve_gfold_3d_socp(prob)
                self.socp_plan_start_s = est.time_s

        if self.fdir is not None:
            if self.landing_single_engine:
                land_mask_7, active_engines = self.fdir.select_1eng_mask()
                self._land_mask_7 = land_mask_7
            else:
                assert self._land_mask_7 is not None
                land_mask_7 = self._land_mask_7
                active_engines = sum(1 for v in land_mask_7 if v)
                if active_engines <= 0:
                    land_mask_7, active_engines = self.fdir.select_1eng_mask()
                    self._land_mask_7 = land_mask_7
        else:
            active_engines = 1 if self.landing_single_engine else 3
        t_min, _ = compute_engine_thrust_3d(
            self.vehicle.propulsion.throttle_bounds(active_engines)[0],
            p_pa,
            self.vehicle,
            active_engines=active_engines,
        )
        t_max, _ = compute_engine_thrust_3d(
            self.vehicle.propulsion.throttle_bounds(active_engines)[1],
            p_pa,
            self.vehicle,
            active_engines=active_engines,
        )
        full_t, _ = compute_engine_thrust_3d(1.0, p_pa, self.vehicle, active_engines=7)

        r_wb = quat_to_rotmat(est.quat_wxyz)
        bf_w, btau_b_now, _, _, _, _, _ = compute_body_aero_3d(
            altitude_m=est.pos_enu_m[2],
            vel_enu_m_s=est.vel_enu_m_s,
            rot_wb=r_wb,
            omega_body_rad_s=est.omega_body_rad_s,
            cg_station_m=cg,
            atmo_lut=self.forecast_atmo,
            wind_lut=self.forecast_wind,
            time_s=est.time_s,
            vehicle=self.vehicle,
        )
        ff_w, ftau_b_now, _ = compute_fins_aero_3d(
            altitude_m=est.pos_enu_m[2],
            vel_enu_m_s=est.vel_enu_m_s,
            rot_wb=r_wb,
            omega_body_rad_s=est.omega_body_rad_s,
            cg_station_m=cg,
            fin_deflection_rad=est.fin_deflection_rad,
            fin_extension=est.fin_extension,
            atmo_lut=self.forecast_atmo,
            wind_lut=self.forecast_wind,
            time_s=est.time_s,
            vehicle=self.vehicle,
        )
        aero_f = bf_w + ff_w
        tau_aero_b_now = btau_b_now + ftau_b_now
        lever_trim = max(cg - self.vehicle.geometry.nozzle_station_m, 1.0)
        max_gim_rad = radians(self.vehicle.propulsion.gimbal_limit_deg)
        a_cor = self._coriolis(est.pos_enu_m[2], est.vel_enu_m_s)

        # Current body +z_b tilt projections along ENU X and Y
        zb_w = r_wb[:, 2]
        om_w = r_wb @ np.asarray(est.omega_body_rad_s, dtype=np.float64)
        tilt_x = atan2(float(zb_w[0]), max(float(zb_w[2]), 0.1))
        tilt_y = atan2(float(zb_w[1]), max(float(zb_w[2]), 0.1))
        # d(zb)/dt = om_w x zb -> rate of tilt_x is +om_wy, rate of tilt_y is -om_wx
        rate_tx = float(om_w[1])
        rate_ty = -float(om_w[0])

        a_avg_b = a_lo + 0.5 * (a_hi - a_lo) * min(h_vref / h_shape, 1.0)
        vertical_body = False
        in_hover_capture = False
        asds_vh_hold = False
        vb_dir_xy = np.zeros(2, dtype=np.float64)
        mpc_ref: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None = None

        if not self.landing_single_engine:
            v_sw = min(v_sw_lim, v_stage_b_cap)
            t_go = max(0.0, (vz_down - v_sw) / 28.0) + max(1.0, (v_sw - v_td) / max(a_avg_b, 1.5))
            k2 = (a_hi - a_lo) / h_shape
            if v_sw <= v_top_b:
                rhs_sw = max(0.0, v_sw * v_sw - v_td * v_td)
                h_sw = (-a_lo + sqrt(a_lo * a_lo + k2 * rhs_sw)) / max(k2, 1e-6)
            else:
                h_sw = h_shape + (v_sw * v_sw - v_top_b * v_top_b) / (2.0 * max(a_hi, 1.0))
            dh = max(h - h_sw, 25.0)
            az3_lim = (
                3.05 * G0
                if (self.vehicle.use_v50_full_thermo_tvc and (not self._asds_mode_active))
                else 2.85 * G0
            )
            az_net = max(
                t_min / mass - g_loc,
                min(az3_lim, (vz_down * vz_down - v_sw * v_sw) / (2.0 * dh)),
            )
            a_t_sm = max(t_min / mass, min(t_max / mass, az_net + g_loc))
            r_xy_3 = hypot(p_rel_xy[0], p_rel_xy[1])
            if is_abort:
                # Downrange ocean splashdown abort: null horizontal drift only (no pad divert)
                a_xy_cmd = np.array(
                    [-0.45 * est.vel_enu_m_s[0], -0.45 * est.vel_enu_m_s[1]], dtype=np.float64
                )
            else:
                p_lead, v_lead = predict_zero_tilt_state_3d(
                    p_rel_xy,
                    v_rel_xy,
                    (tilt_x, tilt_y),
                    (rate_tx, rate_ty),
                    a_t_sm,
                    radians(2.8),
                    x_horizon_cap_s=2.4,
                )
                el_lb_3 = (
                    est.time_s - self.landing_started_s
                    if self.landing_started_s is not None
                    else 0.0
                )
                w_v82_3eng = (
                    _smoothstep((r_xy_3 - (145.0 if self._asds_mode_active else 110.0)) / 30.0)
                    * _smoothstep((el_lb_3 - 0.75) / 0.45)
                    if (self.gnc_v2.use_v82_zerohover_glide and active_engines == 3)
                    else 0.0
                )
                t_align_base = (
                    max(4.5, min(11.5, t_go - 6.0))
                    if self._asds_mode_active
                    else max(3.2, t_go - 2.8)
                )
                t_align = (1.0 - w_v82_3eng) * t_align_base + w_v82_3eng * max(
                    4.5, min(6.8, t_align_base)
                )
                a_xy_cmd = np.array(
                    [
                        -6.5 * p_lead[0] / (t_align * t_align) - 5.5 * v_lead[0] / t_align,
                        -6.5 * p_lead[1] / (t_align * t_align) - 5.5 * v_lead[1] / t_align,
                    ],
                    dtype=np.float64,
                )
            a_xy_lim_3 = (
                2.5
                if (self.vehicle.use_v50_full_thermo_tvc and active_engines == 2)
                else (
                    7.5
                    + 4.5
                    * _smoothstep((r_xy_3 - (145.0 if self._asds_mode_active else 110.0)) / 35.0)
                    if self.gnc_v2.use_v82_zerohover_glide
                    else 7.5
                )
            )
            a_xy_mag = float(np.linalg.norm(a_xy_cmd))
            if a_xy_mag > a_xy_lim_3:
                a_xy_cmd *= a_xy_lim_3 / a_xy_mag
            max_tilt = radians(
                6.0
                if (self.vehicle.use_v50_full_thermo_tvc and active_engines == 2)
                else s.landing_divert_max_tilt_deg
            )
        else:
            if h_vref > 70.0:
                self._lb_v_mono_cap = 1e9
                self._lb_h_mono_ref = 0.0
                self._hc_rescue_latched = False
            a_ff = a_ff_2z
            v_ref_b = v_stage_b_cap
            a_ff_b = a_ff
            if (
                (not self.gnc_v2.use_v82_zerohover_glide)
                and self.vehicle.use_v50_full_thermo_tvc
                and (not is_abort)
                and (not self._hc_rescue_latched)
                and h_vref <= 52.0
                and h_vref > 1.0
                and self._lb_v_mono_cap < 1e8
                and self._lb_h_mono_ref > 1.0
            ):
                v_td_m = max(v_td, 0.80) if self._asds_mode_active else v_td
                a_mono_min = 0.35 if self._asds_mode_active else 0.22
                a_mono = max(
                    a_mono_min,
                    (self._lb_v_mono_cap * self._lb_v_mono_cap - v_td_m * v_td_m)
                    / max(2.0 * self._lb_h_mono_ref, 1.0),
                )
                v_mono_now = sqrt(v_td_m * v_td_m + 2.0 * a_mono * max(h_vref, 0.0))
                if v_mono_now < v_ref_b:
                    w_mc_rel = _smoothstep((w_crisp - 0.65) / 0.25) * _smoothstep(
                        (h_vref - 14.0) / 8.0
                    )
                    v_rel_b = min(v_ref_b, v_mono_now + 0.22)
                    v_ref_b = (1.0 - w_mc_rel) * v_mono_now + w_mc_rel * v_rel_b
                    a_ff_b = (1.0 - w_mc_rel) * a_mono + w_mc_rel * a_ff_b
            if (
                (not self.gnc_v2.use_v82_zerohover_glide)
                and self.vehicle.use_v50_full_thermo_tvc
                and self._asds_mode_active
                and self._hc_rescue_latched
                and (not is_abort)
            ):
                a_resc = min(a_lo_safe, 0.40)
                v_resc = sqrt(v_td * v_td + 2.0 * a_resc * max(h_vref, 0.0))
                if v_resc < v_ref_b:
                    v_ref_b = v_resc
                    a_ff_b = a_resc
            if vz_down <= 0.78 * v_td:
                az_net = -3.5
            else:
                k_v = (
                    (2.7 if h <= 15.0 else 2.1)
                    if vz_down > v_ref_b
                    else (1.8 if h > 15.0 else 1.45)
                )
                az_net = a_ff_b + k_v * (vz_down - v_ref_b)
            az_net = max(-3.5, min(a_max_1_net, az_net))
            if (
                w_crisp > 0.35
                and h_vref > 6.0
                and vz_down < v_ref_b
                and (self._asds_mode_active or vz_down > 1.8)
            ):
                w_vz_fl = 1.0 if self._asds_mode_active else _smoothstep((vz_down - 1.8) / 1.2)
                az_net = max(az_net, 0.45 * w_vz_fl)

            # Hover-Translate Terminal Capture Gate (for TWR_min < 1 deep-throttle boosters):
            # When horizontal offset/speed or tilt has not converged by h ~ 26..65 m, smoothly
            # arrest descent around h = 26 m and finish centering with zero-overshoot translation
            # before handing off cleanly to Vertical Body (100% no-op on nominal centered flights).
            w_hold = 0.0
            t_min_eff_ratio = (t_min_1 + mass * max(0.0, float(self._land_bz_smooth))) / max(
                mass * g_loc, 1.0
            )
            vz_hc_lim = (
                (
                    (1.15 if self._asds_mode_active else 1.25)
                    if self._hc_started_s is not None
                    else 0.35
                )
                if self.vehicle.use_v50_full_thermo_tvc
                else 0.35
            )
            h_hc_min_gate = (
                5.5
                if (
                    self.gnc_v2.use_v70_ground_vortex_ff
                    and (self._hc_rescue_latched or hypot(p_rel_xy[0], p_rel_xy[1]) > 1.75)
                )
                else (
                    8.0
                    if ((not self._asds_mode_active) and self.vehicle.use_v50_full_thermo_tvc)
                    else 12.0
                )
            )
            hc_prop_min_kg = 1_350.0 if self.gnc_v2.use_v70_ground_vortex_ff else 1_850.0
            if (
                (not self.gnc_v2.use_v82_zerohover_glide)
                and self.gnc_v2.use_block2_margin_hardening
                and (not is_abort)
                and (not self.in_vertical_body)
                and (t_min_eff_ratio < 0.935)
                and (est.main_propellant_kg > hc_prop_min_kg)
                and (float(est.vel_enu_m_s[2]) < vz_hc_lim)
                and (h_hc_min_gate < h_vref < 100.0)
            ):
                r_xy_h = hypot(p_rel_xy[0], p_rel_xy[1])
                v_xy_h = hypot(v_rel_xy[0], v_rel_xy[1])
                r_stop_h = hypot(
                    p_rel_xy[0] + 2.5 * v_rel_xy[0],
                    p_rel_xy[1] + 2.5 * v_rel_xy[1],
                )
                tilt_h_deg = degrees(tilt_angle_rad(est.quat_wxyz))
                tilt_h_eff_deg = tilt_h_deg
                if self.gnc_v2.use_v70_ground_vortex_ff:
                    a_t_hc = max(g_loc, 5.0)
                    wt_hc_lim = radians(3.5)
                    wt_hc_x = max(
                        -wt_hc_lim,
                        min(
                            wt_hc_lim,
                            -(
                                float(aero_f[0]) / mass
                                + float(self._land_bxy_smooth[0])
                                + float(a_cor[0])
                            )
                            / a_t_hc,
                        ),
                    )
                    wt_hc_y = max(
                        -wt_hc_lim,
                        min(
                            wt_hc_lim,
                            -(
                                float(aero_f[1]) / mass
                                + float(self._land_bxy_smooth[1])
                                + float(a_cor[1])
                            )
                            / a_t_hc,
                        ),
                    )
                    tilt_h_eff_deg = degrees(hypot(tilt_x - wt_hc_x, tilt_y - wt_hc_y))
                align_err_h = max(r_xy_h, r_stop_h, 3.0 * v_xy_h)
                w_fuel_h = _smoothstep((est.main_propellant_kg - hc_prop_min_kg) / 350.0) * (
                    1.0 - _smoothstep((t_min_eff_ratio - 0.895) / 0.040)
                )
                if self.vehicle.use_v43_hoverslam_sep:
                    h_hc_top = (44.0 + 21.0 * wd) if self._asds_mode_active else (34.0 + 31.0 * wd)
                    h_hc_span = (16.0 + 19.0 * wd) if self._asds_mode_active else (10.0 + 25.0 * wd)
                    err_hc_thr = (
                        (
                            (1.55 - 0.70 * wd)
                            if self.vehicle.use_v50_full_thermo_tvc
                            else (2.20 - 1.35 * wd)
                        )
                        if self._asds_mode_active
                        else (
                            (1.40 - 0.55 * wd)
                            if self.vehicle.use_v50_full_thermo_tvc
                            else (3.20 - 2.35 * wd)
                        )
                    )
                    tl_hc_thr = (3.20 - 1.40 * wd) if self._asds_mode_active else (4.20 - 2.40 * wd)
                    low_resc_hc = self.gnc_v2.use_v70_ground_vortex_ff and (
                        self._hc_rescue_latched or r_xy_h > 1.75
                    )
                    h_lo_hc = (
                        5.5
                        if low_resc_hc
                        else (
                            12.0 - 3.5 * _smoothstep((r_xy_h - 1.75) / 0.65)
                            if (
                                (not self._asds_mode_active)
                                and self.vehicle.use_v50_full_thermo_tvc
                            )
                            else 12.0
                        )
                    )
                    h_lo_span = 2.5 if low_resc_hc else 6.0
                    w_alt_h = _smoothstep((h_vref - h_lo_hc) / h_lo_span) * (
                        1.0 - _smoothstep((h_vref - h_hc_top) / h_hc_span)
                    )
                    w_err_h = max(
                        _smoothstep((align_err_h - err_hc_thr) / 1.45),
                        _smoothstep((tilt_h_eff_deg - tl_hc_thr) / 1.8),
                    )
                else:
                    w_alt_h = _smoothstep((h_vref - 12.0) / 6.0) * (
                        1.0 - _smoothstep((h_vref - 65.0) / 35.0)
                    )
                    w_err_h = max(
                        _smoothstep((align_err_h - 0.85) / 1.45),
                        _smoothstep((tilt_h_eff_deg - 1.8) / 1.8),
                    )
                w_hold = w_fuel_h * w_alt_h * w_err_h
                if w_hold > 1e-4:
                    v_down_floor = 0.75 * _smoothstep((t_min_eff_ratio - 0.880) / 0.045)
                    climb_lim_hc = -2.0 if self.gnc_v2.use_v70_ground_vortex_ff else -0.8
                    if (
                        self.vehicle.use_v43_hoverslam_sep
                        and (self.vehicle.use_v50_full_thermo_tvc or (not self._asds_mode_active))
                        and h_vref < 23.0
                    ):
                        v_hold_legacy = max(
                            climb_lim_hc + v_down_floor,
                            min(v_stage_b_cap, 0.28 * (h_vref - 23.0)),
                        )
                    else:
                        v_hold_legacy = max(
                            -0.8 + v_down_floor,
                            min(v_stage_b_cap, max(v_down_floor, 0.28 * (h_vref - 25.0))),
                        )
                    if self.vehicle.use_v50_full_thermo_tvc:
                        r_cap_h = max(r_xy_h, r_stop_h)
                        w_crisp_hc = (
                            w_crisp
                            * (1.0 - _smoothstep((r_cap_h - 1.60) / 0.50))
                            * (1.0 - _smoothstep((v_xy_h - 0.88) / 0.40))
                            * (1.0 - _smoothstep((tilt_h_eff_deg - 1.8) / 1.1))
                        )
                        v_hc_lo = (
                            (2.75 if self.vehicle.use_v60_core_physics else 3.5)
                            if self._asds_mode_active
                            else 3.8
                        )
                        v_hc_hi = 5.8 if self._asds_mode_active else 7.8
                        v_hc_base = (1.0 - w_crisp_hc) * v_hc_lo + w_crisp_hc * v_hc_hi
                        v_hc_slp = (1.0 - w_crisp_hc) * 0.14 + w_crisp_hc * 0.22
                        v_hold_cont = min(
                            v_ref_b,
                            max(v_down_floor, v_hc_base + v_hc_slp * max(0.0, h_vref - 18.0)),
                        )
                        h_latch_top = (
                            (52.0 if self.gnc_v2.use_v70_ground_vortex_ff else 43.0)
                            if self._asds_mode_active
                            else 35.0
                        )
                        r_latch_c = (
                            (4.6 if self.vehicle.use_v60_core_physics else 3.4)
                            if self._asds_mode_active
                            else 4.3
                        )
                        tl_latch_c = 4.4 if self._asds_mode_active else 4.7
                        benign_pass_asds = (
                            self._asds_mode_active
                            and h_vref > 30.0
                            and tilt_h_eff_deg < 3.0
                            and (
                                r_xy_h < 1.3
                                or (self.vehicle.use_v60_core_physics and r_stop_h < 2.6)
                            )
                        )
                        if (
                            w_hold > 0.20
                            and h_vref <= h_latch_top
                            and (not benign_pass_asds)
                            and (r_cap_h > r_latch_c or tilt_h_eff_deg > tl_latch_c)
                        ):
                            self._hc_rescue_latched = True
                        h_low_c = (
                            15.5
                            if self.vehicle.use_v60_core_physics
                            else (22.5 if self._asds_mode_active else 21.0)
                        )
                        err_low_c = (
                            (2.80 if self.vehicle.use_v60_core_physics else 1.75)
                            if self._asds_mode_active
                            else (2.40 if self.vehicle.use_v60_core_physics else 1.80)
                        )
                        r_wr_c = (
                            4.8
                            if (self._asds_mode_active and self.vehicle.use_v60_core_physics)
                            else 4.2
                        )
                        w_r_h = _smoothstep((r_cap_h - r_wr_c) / 2.2)
                        w_low_h = _smoothstep((h_low_c - h_vref) / 4.0) * _smoothstep(
                            (align_err_h - err_low_c) / 1.5
                        )
                        w_tl_h = _smoothstep((tilt_h_eff_deg - 4.6) / 2.0)
                        w_rescue = 1.0 if self._hc_rescue_latched else max(w_r_h, w_low_h, w_tl_h)
                        if self.gnc_v2.use_v70_ground_vortex_ff and self._hc_rescue_latched:
                            w_hc_settled = (
                                (1.0 - _smoothstep((r_cap_h - 1.15) / 0.45))
                                * (1.0 - _smoothstep((v_xy_h - 0.35) / 0.25))
                                * (1.0 - _smoothstep((tilt_h_eff_deg - 1.4) / 0.8))
                            )
                            w_rescue = 1.0 - w_hc_settled
                        v_hold_down = (1.0 - w_rescue) * v_hold_cont + w_rescue * v_hold_legacy
                        if self._hc_rescue_latched or w_rescue > 0.60:
                            self._lb_v_mono_cap = 1e9
                            self._lb_h_mono_ref = 0.0
                        elif (
                            w_hold > (0.16 if self._asds_mode_active else 0.12)
                            and w_rescue < 0.45
                            and vz_down >= 2.2
                        ):
                            self._lb_v_mono_cap = max(2.2, min(v_hold_down, vz_down))
                            self._lb_h_mono_ref = max(h_vref, 6.0)
                    else:
                        v_hold_down = v_hold_legacy
                    vz_hold_des = -v_hold_down
                    k_az_hold = (
                        1.75
                        if (self.gnc_v2.use_v70_ground_vortex_ff and self._hc_rescue_latched)
                        else 1.25
                    )
                    az_hold = max(
                        -2.5,
                        min(a_max_1_net, k_az_hold * (vz_hold_des - float(est.vel_enu_m_s[2]))),
                    )
                    az_net = (1.0 - w_hold) * az_net + w_hold * az_hold
                    in_hover_capture = w_hold > 0.20 and h_vref <= 65.0
            if in_hover_capture and self._hc_started_s is None:
                self._hc_started_s = est.time_s
            elif not in_hover_capture:
                self._hc_started_s = None

            a_t_sm = max(
                t_min / mass,
                min(
                    t_max / mass,
                    (az_net if in_hover_capture else a_ff_b) + g_loc - float(aero_f[2]) / mass,
                ),
            )

            # Causal sign-monotone 1st-order attitude-lag lead state for Online GFOLD MPC:
            # projects actual current net horizontal acceleration (thrust tilt + aero + bias + Cor)
            # over the CSI attitude loop lead horizon without `th_tr` false-reversal bias under
            # strong opposing wind shear.
            p_lead_mpc = (est.pos_enu_m[0], est.pos_enu_m[1])
            v_lead_mpc = (est.vel_enu_m_s[0], est.vel_enu_m_s[1])
            allow_online_mpc = self.online_mpc is not None and self.gnc_v2.rl_mode != "pure_rl"
            mpc_gate_h_min = (
                (10.5 if self._asds_mode_active else 8.5)
                if self.gnc_v2.use_v82_zerohover_glide
                else 12.0
            )
            if (
                allow_online_mpc
                and (not self.in_vertical_body)
                and (not in_hover_capture)
                and (not is_abort)
                and h_vref > mpc_gate_h_min
            ):
                v_xy_lead_now = hypot(v_rel_xy[0], v_rel_xy[1])
                lead_floor = (
                    0.65 + 0.35 * _smoothstep((v_xy_lead_now - 3.5) / 4.5)
                    if (
                        self.gnc_v2.use_block2_margin_hardening
                        or self.gnc_v2.use_v82_zerohover_glide
                    )
                    else 0.65
                )
                tau_lead_mpc = (2.15 if self.gnc_v2.use_structural_filter else 0.55) * min(
                    1.0, max(lead_floor, (h_vref - 20.0) / 60.0)
                )
                z_tgt_v82 = 0.0
                v_tgt_v82 = v_td
                if self.gnc_v2.use_v82_zerohover_glide:
                    t_go_lead_v82 = 2.0 * max(h_vref, 1.0) / max(vz_down + v_td, 1.0)
                    tau_lead_mpc = min(tau_lead_mpc, 0.55 * t_go_lead_v82)
                    if self._asds_mode_active:
                        r_xy_lead_now = hypot(p_rel_xy[0], p_rel_xy[1])
                        w_near_lead = 1.0 - _smoothstep((r_xy_lead_now - 7.5) / 6.5)
                        tau_near_lim = 0.85 + 1.30 * _smoothstep((h_vref - 15.0) / 18.0)
                        tau_asds_cap = (
                            (1.0 - w_near_lead) * tau_lead_mpc + w_near_lead * tau_near_lim
                        )
                        tau_lead_mpc = min(tau_lead_mpc, tau_asds_cap)
                # Include mid-horizon angular-rate projection (capped +/-20 deg) so CSI attitude
                # inertia during large landing-burn EO / blackout diverts unwinds without overshoot.
                dt_mid = min(0.70, 0.40 * tau_lead_mpc)
                tx_mid = max(-radians(20.0), min(radians(20.0), tilt_x + rate_tx * dt_mid))
                ty_mid = max(-radians(20.0), min(radians(20.0), tilt_y + rate_ty * dt_mid))
                a_now_xy = (
                    a_t_sm * sin(tx_mid)
                    + float(aero_f[0]) / mass
                    + float(self._land_bxy_smooth[0])
                    + float(a_cor[0]),
                    a_t_sm * sin(ty_mid)
                    + float(aero_f[1]) / mass
                    + float(self._land_bxy_smooth[1])
                    + float(a_cor[1]),
                )
                p_lead_mpc = (
                    est.pos_enu_m[0]
                    + est.vel_enu_m_s[0] * tau_lead_mpc
                    + 0.5 * a_now_xy[0] * (tau_lead_mpc * tau_lead_mpc),
                    est.pos_enu_m[1]
                    + est.vel_enu_m_s[1] * tau_lead_mpc
                    + 0.5 * a_now_xy[1] * (tau_lead_mpc * tau_lead_mpc),
                )
                v_lead_mpc = (
                    est.vel_enu_m_s[0] + a_now_xy[0] * tau_lead_mpc,
                    est.vel_enu_m_s[1] + a_now_xy[1] * tau_lead_mpc,
                )
                # 2 Hz online N=12 log-mass GFOLD MPC targeting Vertical Body handoff (h=30 m);
                # when a severe EO/blackout leaves r_xy >= 4.0 m at h=40 m, keep MPC active down
                # to h=22 m (z_tgt=15 m) so terminal centering finishes smoothly inside MPC
                # instead of discontinuously jumping to v1 guidance!
                r_xy_pre = hypot(p_rel_xy[0], p_rel_xy[1])
                v_xy_pre = hypot(v_rel_xy[0], v_rel_xy[1])
                r_stop_pre = hypot(
                    p_rel_xy[0] + 2.0 * v_rel_xy[0],
                    p_rel_xy[1] + 2.0 * v_rel_xy[1],
                )
                if self.gnc_v2.use_v82_zerohover_glide:
                    r_vb_gate = 3.6 if self._asds_mode_active else 3.2
                    v_vb_gate = 3.0 if self._asds_mode_active else 2.2
                    h_vb_lim_v82 = (
                        14.0
                        - 5.0
                        * max(
                            _smoothstep((r_xy_pre - r_vb_gate) / 2.2),
                            _smoothstep((v_xy_pre - v_vb_gate) / 1.8),
                        )
                        - (
                            2.0 * _smoothstep((v_xy_pre - 4.0) / 1.5)
                            if self._asds_mode_active
                            else 0.0
                        )
                    )
                    mpc_min_h = h_vb_lim_v82
                    if h_vref <= h_vb_lim_v82:
                        self._mpc_terminal_latched = True
                elif self.vehicle.use_v50_full_thermo_tvc:
                    h_lat_v5 = 22.0 if self._asds_mode_active else 18.0
                    r_lat_v5 = 0.85 if self._asds_mode_active else 0.95
                    v_lat_v5 = 0.58 if self._asds_mode_active else 0.75
                    rs_lat_v5 = 1.05 if self._asds_mode_active else 1.15
                    tilt_ok_lat = self._asds_mode_active or (
                        degrees(tilt_angle_rad(est.quat_wxyz)) < 2.45
                    )
                    if (
                        h_vref <= h_lat_v5
                        and tilt_ok_lat
                        and r_xy_pre < r_lat_v5
                        and v_xy_pre < v_lat_v5
                        and r_stop_pre < rs_lat_v5
                    ) or h_vref <= 11.5:
                        self._mpc_terminal_latched = True
                    mpc_min_h = 11.5
                elif self.gnc_v2.use_block2_margin_hardening:
                    if (
                        (
                            h_vref <= 40.0
                            and r_xy_pre < 1.30
                            and v_xy_pre < 1.1
                            and r_stop_pre < 1.55
                        )
                        or (h_vref <= 22.0 and r_xy_pre < 1.50 and v_xy_pre < 1.1)
                        or h_vref <= 11.5
                    ):
                        self._mpc_terminal_latched = True
                    mpc_min_h = 11.5
                else:
                    if (h_vref <= 40.0 and r_xy_pre < 4.0) or h_vref <= 22.0:
                        self._mpc_terminal_latched = True
                    mpc_min_h = 22.0
                mpc_replan_dt = (
                    0.20
                    if self.gnc_v2.use_native_cpp_mpc
                    else (
                        (0.20 if h_vref > 120.0 else 0.50)
                        if self.vehicle.use_v50_full_thermo_tvc
                        else self.online_mpc.cfg.replan_period_s
                    )
                )
                if (
                    h_vref > mpc_min_h
                    and (not self._mpc_terminal_latched)
                    and est.time_s >= self.online_mpc.last_solve_time_s + mpc_replan_dt - 1e-9
                ):
                    a_aero_est = aero_f / mass + np.array(
                        [
                            float(self._land_bxy_smooth[0]),
                            float(self._land_bxy_smooth[1]),
                            float(self._land_bz_smooth),
                        ],
                        dtype=np.float64,
                    )
                    if self.gnc_v2.use_v82_zerohover_glide:
                        z_tgt_mpc = z_tgt_v82
                    elif self.gnc_v2.use_block2_margin_hardening:
                        z_tgt_mpc = 24.0 if h_vref > 40.0 else max(8.0, h_vref - 14.0)
                    else:
                        z_tgt_mpc = 30.0 if h_vref > 42.0 else max(14.0, h_vref - 12.0)
                    if self.gnc_v2.use_v82_zerohover_glide:
                        v_tgt_raw = v_tgt_v82
                    elif use_v51_hiwind_rtls:
                        v_tgt_raw = sqrt(
                            v_td * v_td
                            + 2.0 * a_lo_v51 * z_tgt_mpc
                            + ((a_hi_v51 - a_lo_v51) / h_shape_v51) * z_tgt_mpc * z_tgt_mpc
                        )
                    else:
                        if z_tgt_mpc <= h_flare:
                            k1_m = (a_mid - a_lo) / max(h_flare, 1e-6)
                            v_tgt_sq_m = (
                                v_td * v_td + 2.0 * a_lo * z_tgt_mpc + k1_m * z_tgt_mpc * z_tgt_mpc
                            )
                        elif z_tgt_mpc <= h_shape:
                            dh_m = z_tgt_mpc - h_flare
                            k2_m = (a_hi - a_mid) / max(h_shape - h_flare, 1e-6)
                            v_tgt_sq_m = v_fl_sq_b + 2.0 * a_mid * dh_m + k2_m * dh_m * dh_m
                        else:
                            v_tgt_sq_m = v_top_sq_b + 2.0 * a_hi * (z_tgt_mpc - h_shape)
                        v_tgt_raw = sqrt(max(v_td * v_td, v_tgt_sq_m))
                    v_tgt_mpc = min(v_tgt_raw, max(2.5, vz_down + 1.0))
                    # Cap MPC planned thrust at smooth 1-engine tracking envelope (~72% max)
                    # so GFOLD avoids cliff-dive bang-bang & leaves ample tracking headroom.
                    t_max_mpc = (
                        t_max_1
                        if self.gnc_v2.use_v82_zerohover_glide
                        else max(
                            t_min_1 + 25_000.0,
                            min(t_max_1, mass * (g_loc + a_hi + 1.0)),
                        )
                    )
                    if self._asds_mode_active and self.wave_predictor is not None:
                        t_kin_m = (
                            2.0
                            * max(h_vref - z_tgt_mpc, 1.0)
                            / (max(-est.vel_enu_m_s[2], 0.5) + max(v_tgt_mpc, 0.2))
                        )
                        t_vb_est = 2.0 * z_tgt_mpc / (max(v_tgt_mpc, 0.5) + v_td)
                        if self.gnc_v2.use_v82_zerohover_glide:
                            sync_sc = _smoothstep((h_vref - 25.0) / 60.0) * (
                                1.0 - 0.20 * _smoothstep((h_vref - 350.0) / 100.0)
                            )
                            pos_sc_v82 = max(sync_sc, _smoothstep((h_vref - 14.0) / 22.0))
                            offsets_w: tuple[float, ...] = (
                                -2.0,
                                -1.0,
                                -0.5,
                                0.0,
                                0.5,
                                1.25,
                                2.25,
                                3.5,
                                5.2,
                            )
                            tf_floor_w = 1.0
                        else:
                            sync_sc = (
                                _smoothstep((h_vref - 45.0) / 95.0)
                                * (1.0 - 0.35 * _smoothstep((h_vref - 360.0) / 120.0))
                                if self.gnc_v2.use_v65_smooth_gnc
                                else _smoothstep((h_vref - 65.0) / 110.0)
                            )
                            pos_sc_v82 = sync_sc
                            offsets_w = (
                                (-2.0, -1.0, 0.0, 1.0, 2.0)
                                if self.gnc_v2.use_v65_smooth_gnc
                                else (-1.5, -0.75, 0.0, 0.75, 1.5)
                            )
                            tf_floor_w = 1.2
                        probes = []
                        a_wind_lat_m = hypot(float(a_aero_est[0]), float(a_aero_est[1]))
                        w_wind_asds = _smoothstep((a_wind_lat_m - 0.65) / 0.55) * (
                            1.0 - _smoothstep((h_vref - 140.0) / 80.0)
                        )
                        w_far_asds = max(
                            _smoothstep((r_xy_pre - 90.0) / 40.0),
                            _smoothstep((r_xy_pre / max(h_vref, 30.0) - 0.28) / 0.18),
                            w_wind_asds,
                        )
                        el_lb_now = (
                            max(0.0, est.time_s - self.landing_started_s)
                            if self.landing_started_s is not None
                            else 0.0
                        )
                        t_lb_proj = el_lb_now + (1.14 + 0.21 * w_far_asds) * t_kin_m + t_vb_est
                        w_lb_cap = _smoothstep((t_lb_proj - 32.6) / 1.4)
                        k_nom_asds = (
                            1.14 + 0.21 * w_far_asds * _smoothstep((h_vref - 28.0) / 32.0)
                        ) * (1.0 - 0.14 * w_lb_cap)
                        t_kin_base_w = (
                            k_nom_asds * t_kin_m
                            if self.gnc_v2.use_v82_zerohover_glide
                            else t_kin_m
                        )
                        dp_res_x, dp_res_y = 0.0, 0.0
                        if (
                            self.gnc_v2.use_v82_zerohover_glide
                            and self.gnc_v2.use_v70_ground_vortex_ff
                            and self._has_last_deck_om
                        ):
                            dt_dp_age = max(0.0, est.time_s - self._last_deck_om_t_s)
                            if dt_dp_age < 1.5:
                                dm_dp = self._current_deck_pred(self._last_deck_om_t_s)
                                w_dp_r = exp(-dt_dp_age / 0.85)
                                dp_res_x = w_dp_r * (
                                    self._last_deck_pos_enu[0] - dm_dp.pos_enu_m[0]
                                )
                                dp_res_y = w_dp_r * (
                                    self._last_deck_pos_enu[1] - dm_dp.pos_enu_m[1]
                                )
                        for dt_off in offsets_w:
                            sc_pi = pos_sc_v82 if dt_off > 0.0 else sync_sc
                            tf_c = max(tf_floor_w, t_kin_base_w + sc_pi * dt_off)
                            if self.gnc_v2.use_v82_zerohover_glide and el_lb_now > 16.0:
                                tf_budget = max(1.2, 33.2 - el_lb_now - t_vb_est)
                                tf_c = min(tf_c, tf_budget + 0.35 * max(0.0, dt_off))
                            pr_c = self.wave_predictor.predict(est.time_s + tf_c + t_vb_est)
                            dp_dec = (
                                exp(-tf_c / 20.0) if self.gnc_v2.use_v82_zerohover_glide else 0.0
                            )
                            pr_pos = (
                                pr_c.pos_enu_m[0] + dp_res_x * dp_dec,
                                pr_c.pos_enu_m[1] + dp_res_y * dp_dec,
                                pr_c.pos_enu_m[2],
                            )
                            probes.append((tf_c, pr_pos, pr_c.vel_enu_m_s, pr_c.normal_enu))
                        asds_tmin_pad = (
                            1.05 * (1.0 - _smoothstep((r_xy_pre - 15.0) / 30.0))
                            if self.gnc_v2.use_block2_margin_hardening
                            else 1.05
                        )
                        t_min_asds_mpc = (
                            t_min_1
                            if self.gnc_v2.use_v82_zerohover_glide
                            else min(
                                t_max_mpc - 15_000.0, max(t_min_1, mass * (g_loc + asds_tmin_pad))
                            )
                        )
                        mpc_sol = self.online_mpc.solve(
                            time_s=est.time_s,
                            pos0_enu_m=(p_lead_mpc[0], p_lead_mpc[1], h_vref + p_d[2]),
                            vel0_enu_m_s=(
                                v_lead_mpc[0],
                                v_lead_mpc[1],
                                min(est.vel_enu_m_s[2], -0.5),
                            ),
                            mass0_kg=mass,
                            dry_mass_kg=self.vehicle.booster_dry_mass_kg,
                            t_min_n=t_min_asds_mpc,
                            t_max_n=t_max_mpc,
                            isp_eff_s=self.vehicle.propulsion.sea_level_isp_s,
                            gravity_m_s2=g_loc,
                            v_touchdown_m_s=v_tgt_mpc,
                            a_aero_now_enu_m_s2=(
                                float(a_aero_est[0]),
                                float(a_aero_est[1]),
                                float(a_aero_est[2]),
                            ),
                            ground_effect_coeff=(
                                self.gnc_v2.ground_effect_nominal_coeff
                                if self.gnc_v2.use_ground_effect_feedforward
                                else 0.0
                            ),
                            z_target_m=z_tgt_mpc,
                            p_target_enu_m=p_d,
                            v_target_enu_m_s=v_d,
                            n_target_enu=n_d,
                            deck_probes=probes,
                            wave_sync_weight=self.gnc_v2.asds_wave_sync_weight * sync_sc,
                        )
                    else:
                        mpc_sol = self.online_mpc.solve(
                            time_s=est.time_s,
                            pos0_enu_m=(p_lead_mpc[0], p_lead_mpc[1], h_vref),
                            vel0_enu_m_s=(
                                v_lead_mpc[0],
                                v_lead_mpc[1],
                                min(est.vel_enu_m_s[2], -0.5),
                            ),
                            mass0_kg=mass,
                            dry_mass_kg=self.vehicle.booster_dry_mass_kg,
                            t_min_n=t_min_1,
                            t_max_n=t_max_mpc,
                            isp_eff_s=self.vehicle.propulsion.sea_level_isp_s,
                            gravity_m_s2=g_loc,
                            v_touchdown_m_s=v_tgt_mpc,
                            a_aero_now_enu_m_s2=(
                                float(a_aero_est[0]),
                                float(a_aero_est[1]),
                                float(a_aero_est[2]),
                            ),
                            ground_effect_coeff=(
                                self.gnc_v2.ground_effect_nominal_coeff
                                if self.gnc_v2.use_ground_effect_feedforward
                                else 0.0
                            ),
                            z_target_m=z_tgt_mpc,
                        )
                    self._last_step_mpc_solved = True
                    if mpc_sol is not None:
                        self._last_step_mpc_solve_ms = float(mpc_sol.solve_ms)
                        self._last_step_mpc_traj_enu = mpc_sol.pos_enu_m
                mpc_ref = self.online_mpc.sample_reference(est.time_s)
                if (
                    not self._last_step_mpc_solved
                    and self.online_mpc.last_valid_solution is not None
                ):
                    self._last_step_mpc_solve_ms = float(
                        self.online_mpc.last_valid_solution.solve_ms
                    )

            v_xy_mag_now = hypot(v_rel_xy[0], v_rel_xy[1])
            r_xy_now = hypot(p_rel_xy[0], p_rel_xy[1])
            r_stop_now = hypot(
                p_rel_xy[0] + 2.0 * v_rel_xy[0],
                p_rel_xy[1] + 2.0 * v_rel_xy[1],
            )
            if self.online_mpc is not None and not is_abort:
                # CDR C6 unconditional safety floor handoff to Vertical Body (30 m capture gate);
                # keeps MPC smoothly active down to h=14 m whenever r_xy or stopping distance > 4 m.
                tilt_now_deg = degrees(tilt_angle_rad(est.quat_wxyz))
                if self.gnc_v2.use_v82_zerohover_glide:
                    r_vb_tr = 3.6 if self._asds_mode_active else 3.2
                    v_vb_tr = 3.0 if self._asds_mode_active else 2.2
                    h_vb_lim_tr = (
                        14.0
                        - 5.0
                        * max(
                            _smoothstep((r_xy_now - r_vb_tr) / 2.2),
                            _smoothstep((v_xy_mag_now - v_vb_tr) / 1.8),
                        )
                        - (
                            2.0 * _smoothstep((v_xy_mag_now - 4.0) / 1.5)
                            if self._asds_mode_active
                            else 0.0
                        )
                    )
                    vb_trigger = (
                        (h_vref <= h_vb_lim_tr)
                        or (
                            h_vref <= 18.0
                            and r_xy_now < 1.10
                            and v_xy_mag_now < 0.55
                            and tilt_now_deg < 2.5
                        )
                        or (
                            (mpc_ref is None)
                            and h_vref <= 22.0
                            and r_xy_now < 2.20
                            and tilt_now_deg < 3.2
                        )
                    )
                elif self.vehicle.use_v50_full_thermo_tvc:
                    h_vb_v5 = 22.0 if self._asds_mode_active else 18.0
                    tl_vb_v5 = 2.1 if self._asds_mode_active else 2.45
                    v_vb_v5 = 0.58 if self._asds_mode_active else 0.75
                    r_vb_v5 = 0.85 if self._asds_mode_active else 0.95
                    rs_vb_v5 = 1.05 if self._asds_mode_active else 1.15
                    h_fb_v5 = 32.0 if self._asds_mode_active else 28.0
                    tilt_vb_chk = tilt_now_deg
                    if self.gnc_v2.use_v70_ground_vortex_ff and tilt_now_deg < (
                        3.8 if self._asds_mode_active else 3.5
                    ):
                        a_t_vb = max(g_loc, 5.0)
                        wt_vb_lim = radians(3.5)
                        wt_vb_x = max(
                            -wt_vb_lim,
                            min(
                                wt_vb_lim,
                                -(
                                    float(aero_f[0]) / mass
                                    + float(self._land_bxy_smooth[0])
                                    + float(a_cor[0])
                                )
                                / a_t_vb,
                            ),
                        )
                        wt_vb_y = max(
                            -wt_vb_lim,
                            min(
                                wt_vb_lim,
                                -(
                                    float(aero_f[1]) / mass
                                    + float(self._land_bxy_smooth[1])
                                    + float(a_cor[1])
                                )
                                / a_t_vb,
                            ),
                        )
                        tilt_vb_chk = min(
                            tilt_now_deg, degrees(hypot(tilt_x - wt_vb_x, tilt_y - wt_vb_y))
                        )
                    h_vb_floor = (
                        6.0
                        if (
                            self.gnc_v2.use_v70_ground_vortex_ff
                            and in_hover_capture
                            and (self._hc_rescue_latched or r_xy_now > 1.75)
                            and est.main_propellant_kg > hc_prop_min_kg
                        )
                        else (
                            8.2
                            if (
                                (
                                    (not self._asds_mode_active)
                                    or self.gnc_v2.use_v70_ground_vortex_ff
                                )
                                and in_hover_capture
                                and r_xy_now > 1.75
                            )
                            else 11.5
                        )
                    )
                    vb_trigger = (
                        (
                            (not in_hover_capture)
                            and h_vref <= h_vb_v5
                            and tilt_vb_chk < tl_vb_v5
                            and v_xy_mag_now < v_vb_v5
                            and r_xy_now < r_vb_v5
                            and r_stop_now < rs_vb_v5
                        )
                        or (h_vref <= h_vb_floor)
                        or (
                            (not in_hover_capture)
                            and h_vref <= h_fb_v5
                            and mpc_ref is None
                            and tilt_now_deg < (3.8 if self._asds_mode_active else 4.2)
                            and r_xy_now < (1.25 if self._asds_mode_active else 2.20)
                        )
                    )
                elif self.gnc_v2.use_block2_margin_hardening:
                    vb_trigger = (
                        (
                            (not in_hover_capture)
                            and h_vref <= 30.0
                            and tilt_now_deg < 2.2
                            and v_xy_mag_now < 1.0
                            and r_xy_now < 1.15
                            and r_stop_now < 1.35
                        )
                        or (h_vref <= 11.5)
                        or ((not in_hover_capture) and h_vref <= 36.0 and mpc_ref is None)
                    )
                else:
                    vb_trigger = (
                        (
                            h_vref <= 30.0
                            and tilt_now_deg < 2.5
                            and v_xy_mag_now < 3.5
                            and r_xy_now < 4.0
                        )
                        or (h_vref <= 14.0)
                        or (h_vref <= 36.0 and mpc_ref is None)
                    )
            else:
                vb_trigger = h_vref <= 10.0 or (
                    h_vref <= s.landing_vertical_body_height_m and v_xy_mag_now <= 4.5
                )
            if vb_trigger:
                if not self.in_vertical_body:
                    self._vb_started_s = est.time_s
                self.in_vertical_body = True
            vertical_body = self.in_vertical_body
            if vertical_body:
                mpc_ref = None

            if vertical_body:
                lever = lever_trim
                t_rem = 2.0 * h_vref / max(vz_down + v_td, 1.0)
                bf0_w, _, _, _, _, _, _ = compute_body_aero_3d(
                    altitude_m=est.pos_enu_m[2],
                    vel_enu_m_s=est.vel_enu_m_s,
                    rot_wb=np.eye(3),
                    omega_body_rad_s=(0.0, 0.0, 0.0),
                    cg_station_m=cg,
                    atmo_lut=self.forecast_atmo,
                    wind_lut=self.forecast_wind,
                    time_s=est.time_s,
                    vehicle=self.vehicle,
                )
                fa0_f_w = np.zeros(3, dtype=np.float64)
                if self.gnc_v2.use_block2_margin_hardening and est.fin_extension >= 0.05:
                    fa0_f_w, _, _ = compute_fins_aero_3d(
                        altitude_m=est.pos_enu_m[2],
                        vel_enu_m_s=est.vel_enu_m_s,
                        rot_wb=np.eye(3, dtype=np.float64),
                        omega_body_rad_s=(0.0, 0.0, 0.0),
                        cg_station_m=cg,
                        fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
                        fin_extension=est.fin_extension,
                        atmo_lut=self.forecast_atmo,
                        wind_lut=self.forecast_wind,
                        time_s=est.time_s,
                        vehicle=self.vehicle,
                    )
                a_wind_xy = (bf0_w[0:2] + fa0_f_w[0:2]) / mass + self._land_bxy_smooth + a_cor[0:2]
                a_pred_xy = np.array(
                    [
                        a_t_sm * tilt_x + max(-2.2, min(2.2, float(a_wind_xy[0]))),
                        a_t_sm * tilt_y + max(-2.2, min(2.2, float(a_wind_xy[1]))),
                    ],
                    dtype=np.float64,
                )
                raw_wt_cap = radians(
                    2.55
                    if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                    else (2.15 if self.vehicle.use_v50_full_thermo_tvc else 1.8)
                )
                raw_wt = np.clip(-a_wind_xy / max(a_t_sm, 5.0), -raw_wt_cap, raw_wt_cap)
                if (
                    self.vehicle.use_v50_full_thermo_tvc
                    and (self._vb_started_s is not None)
                    and (est.time_s - self._vb_started_s) < 1e-6
                ):
                    self._vb_wind_trim_xy = raw_wt.copy()
                else:
                    tau_wt = (
                        0.45 + 0.40 * _smoothstep((h_vref - 2.0) / 4.0)
                        if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                        else 0.85
                    )
                    self._vb_wind_trim_xy += (1.0 - exp(-s.control_dt_s / tau_wt)) * (
                        raw_wt - self._vb_wind_trim_xy
                    )

                p_xy = np.array([p_rel_xy[0], p_rel_xy[1]], dtype=np.float64)
                v_xy = np.array([v_rel_xy[0], v_rel_xy[1]], dtype=np.float64)
                r_xy = float(np.linalg.norm(p_xy))
                # Gentle off-pad centering lean (<= 2.40 deg, smoothly zeroed before final braking;
                # v2 CSI loop uses longer 2.4 s velocity lead & h > 5 m fade so body unwinds early)
                if self.gnc_v2.use_structural_filter:
                    if self.gnc_v2.use_block2_margin_hardening:
                        if self._asds_mode_active:
                            p_cap_mid = (
                                (
                                    2.80
                                    + 1.80 * _smoothstep((h_vref - 4.0) / 8.0)
                                    + 3.20
                                    * _smoothstep((r_xy - 2.0) / 2.5)
                                    * _smoothstep((h_vref - 2.4) / 2.2)
                                    + 2.60
                                    * _smoothstep((r_xy - 4.5) / 3.5)
                                    * _smoothstep((h_vref - 4.5) / 5.5)
                                )
                                if self.gnc_v2.use_v82_zerohover_glide
                                else (
                                    0.80
                                    + 1.50 * _smoothstep((h_vref - 6.0) / 10.0)
                                    + 2.60
                                    * _smoothstep((r_xy - 4.5) / 3.5)
                                    * _smoothstep((h_vref - 4.5) / 5.5)
                                )
                            )
                            p_sc = (p_cap_mid / r_xy) if (r_xy > p_cap_mid and r_xy > 1e-6) else 1.0
                            v_xy_ks = hypot(float(v_xy[0]), float(v_xy[1]))
                            k_v_stop = (
                                2.15 + 0.70 * _smoothstep((v_xy_ks - 1.4) / 1.1)
                                if self.gnc_v2.use_v82_zerohover_glide
                                else 4.20
                            )
                            v_stop_eff = v_xy
                            if self.gnc_v2.use_v82_zerohover_glide:
                                w_hi_ps = _smoothstep((v_xy_ks - 1.00) / 0.70)
                                tau_ps_ld = (
                                    (0.95 + 0.45 * w_hi_ps)
                                    * _smoothstep((h_vref - 0.50) / 1.35)
                                    * (1.0 - _smoothstep((r_xy - 0.90) / 0.45) * (1.0 - w_hi_ps))
                                )
                                j_ps_w = (
                                    0.38
                                    * tau_ps_ld
                                    * tau_ps_ld
                                    * a_t_sm
                                    * _smoothstep((h_vref - 0.50) / 1.25)
                                )
                                v_stop_eff = (
                                    v_xy
                                    + tau_ps_ld * a_pred_xy
                                    + j_ps_w * np.array([rate_tx, rate_ty], dtype=np.float64)
                                )
                            p_stop_xy = p_xy * p_sc + k_v_stop * v_stop_eff
                        else:
                            p_cap_mid = (
                                (
                                    2.60
                                    + 1.80 * _smoothstep((h_vref - 4.0) / 8.0)
                                    + 2.40
                                    * _smoothstep((r_xy - 5.0) / 3.5)
                                    * _smoothstep((h_vref - 4.5) / 5.5)
                                )
                                if self.gnc_v2.use_v82_zerohover_glide
                                else (
                                    1.15
                                    + 1.80 * _smoothstep((h_vref - 6.0) / 10.0)
                                    + 2.40
                                    * _smoothstep((r_xy - 5.0) / 3.5)
                                    * _smoothstep((h_vref - 4.5) / 5.5)
                                )
                            )
                            p_sc = (p_cap_mid / r_xy) if (r_xy > p_cap_mid and r_xy > 1e-6) else 1.0
                            k_v_stop = 2.60 if self.gnc_v2.use_v82_zerohover_glide else 4.00
                            v_stop_r = v_xy
                            if self.gnc_v2.use_v82_zerohover_glide:
                                wt_fl_ps_r = 0.68 + 0.24 * max(
                                    _smoothstep((v_xy_mag_now - 0.18) / 0.25),
                                    _smoothstep((r_xy - 0.85) / 0.65),
                                )
                                wt_ps_r = max(wt_fl_ps_r, _smoothstep((h_vref - 6.8) / 8.5))
                                tau_ps_r = (
                                    0.72
                                    * _smoothstep((h_vref - 0.50) / 1.35)
                                    * (1.0 - _smoothstep((r_xy - 0.85) / 0.45))
                                )
                                v_stop_r = v_xy + tau_ps_r * a_t_sm * np.array(
                                    [
                                        tilt_x - float(self._vb_wind_trim_xy[0]) * wt_ps_r,
                                        tilt_y - float(self._vb_wind_trim_xy[1]) * wt_ps_r,
                                    ],
                                    dtype=np.float64,
                                )
                            p_stop_xy = p_xy * p_sc + k_v_stop * v_stop_r
                    else:
                        p_stop_xy = p_xy + 2.40 * v_xy
                    r_stop = float(np.linalg.norm(p_stop_xy))
                    v_xy_spd = float(np.linalg.norm(v_xy))
                    r_vb_eff = (
                        (
                            max(r_xy, 1.05 * r_stop, 3.2 * v_xy_spd)
                            if self.gnc_v2.use_block2_margin_hardening
                            else max(r_xy, 0.75 * r_stop)
                        )
                        if self._asds_mode_active
                        else (
                            max(r_xy, 1.05 * r_stop, 3.2 * v_xy_spd)
                            if self.gnc_v2.use_block2_margin_hardening
                            else r_xy
                        )
                    )
                    r_stop_thr = (
                        0.85 - 0.55 * _smoothstep((v_xy_spd - 0.25) / 0.25)
                        if self.gnc_v2.use_v82_zerohover_glide
                        else (
                            1.50 - 1.05 * _smoothstep((v_xy_spd - 0.25) / 0.25)
                            if self.gnc_v2.use_block2_margin_hardening
                            else 1.50
                        )
                    )
                    w_slow_in_asds = 1.0 - _smoothstep((v_xy_mag_now - 0.46) / 0.24)
                    h_mid_env = (
                        (
                            _smoothstep(
                                (
                                    h_vref
                                    - (
                                        2.6
                                        - 2.0
                                        * w_slow_in_asds
                                        * _smoothstep((r_xy - 1.40) / 0.40)
                                    )
                                )
                                / 2.8
                            )
                            if self._asds_mode_active
                            else _smoothstep(
                                (
                                    h_vref
                                    - (
                                        3.8
                                        - 1.0 * _smoothstep((r_xy - 1.4) / 1.2)
                                        - 1.4
                                        * w_slow_in_asds
                                        * _smoothstep((r_xy - 2.0) / 1.0)
                                    )
                                )
                                / 3.4
                            )
                        )
                        if self.gnc_v2.use_v82_zerohover_glide
                        else (
                            _smoothstep((h_vref - 1.6) / 3.2)
                            if self.vehicle.use_v50_full_thermo_tvc
                            else (
                                _smoothstep((h_vref - 2.6) / 4.2)
                                if self.gnc_v2.use_block2_margin_hardening
                                else _smoothstep((h_vref - 3.2) / 5.5)
                            )
                        )
                    )
                    r_vb_thr = (
                        (0.55 if self._asds_mode_active else 1.15)
                        if self.gnc_v2.use_v82_zerohover_glide
                        else (
                            1.5
                            if (self._asds_mode_active or self.gnc_v2.use_block2_margin_hardening)
                            else 2.0
                        )
                    )
                    r_vb_sp = (
                        (1.4 if self._asds_mode_active else 1.6)
                        if self.gnc_v2.use_v82_zerohover_glide
                        else 2.0
                    )
                    vb_mid_env = (
                        h_mid_env
                        * _smoothstep((r_vb_eff - r_vb_thr) / r_vb_sp)
                        * _smoothstep((r_stop - r_stop_thr) / r_vb_sp)
                    )
                    if self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active:
                        v_in_now = -float(p_xy[0] * v_xy[0] + p_xy[1] * v_xy[1]) / max(r_xy, 0.25)
                        vb_mid_env *= (
                            1.0
                            - _smoothstep((v_in_now - 0.42) / 0.22)
                            * (1.0 - _smoothstep((h_vref - 3.2) / 2.2))
                        ) * (
                            1.0
                            - _smoothstep((v_in_now - 2.0) / 1.2)
                            * (1.0 - _smoothstep((r_xy - 9.0) / 5.0))
                        )
                else:
                    p_stop_xy = p_xy + 0.95 * v_xy
                    r_stop = float(np.linalg.norm(p_stop_xy))
                    vb_mid_env = (
                        _smoothstep((h_vref - 2.2) / 3.4)
                        * _smoothstep((r_xy - 2.0) / 2.0)
                        * _smoothstep((r_stop - 1.2) / 1.8)
                    )
                w_slow_asds_vb = 1.0 - _smoothstep((v_xy_mag_now - 0.46) / 0.24)
                k_mid_deg = (
                    (
                        (
                            1.55
                            + 1.15 * _smoothstep((r_xy - 1.2) / 1.4)
                            + 3.40 * w_slow_asds_vb * _smoothstep((r_xy - 1.45) / 0.45)
                        )
                        if self._asds_mode_active
                        else (
                            1.45
                            + 1.20 * _smoothstep((r_xy - 1.4) / 1.3)
                            + 3.00 * w_slow_asds_vb * _smoothstep((r_xy - 1.45) / 0.55)
                        )
                    )
                    if self.gnc_v2.use_v82_zerohover_glide
                    else (1.05 if self.gnc_v2.use_block2_margin_hardening else 0.75)
                )
                th_vb_mid = -radians(k_mid_deg) * p_stop_xy * vb_mid_env
                w_hi_ov_asds = (
                    _smoothstep((v_xy_mag_now - 1.75) / 0.85)
                    * _smoothstep((h_vref - 6.2) / 3.2)
                    if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                    else 0.0
                )
                w_hi_ov_rtls = (
                    _smoothstep((v_xy_mag_now - 1.65) / 0.85)
                    * _smoothstep((h_vref - 6.0) / 3.2)
                    if (self.gnc_v2.use_v82_zerohover_glide and (not self._asds_mode_active))
                    else 0.0
                )
                vb_mid_lim_deg = (
                    2.40
                    + 1.00
                    * _smoothstep((max(r_xy, r_stop) - 2.5) / 4.0)
                    * _smoothstep((h_vref - 4.0) / 4.0)
                    + (
                        1.20 * _smoothstep((r_xy - 1.85) / 1.5) * _smoothstep((h_vref - 2.5) / 3.0)
                        + (
                            1.25
                            * _smoothstep((hypot(float(v_xy[0]), float(v_xy[1])) - 1.6) / 1.0)
                            * _smoothstep((h_vref - 3.5) / 3.0)
                            + 1.80 * w_hi_ov_asds
                            if self._asds_mode_active
                            else 1.60 * w_hi_ov_rtls
                        )
                        if self.gnc_v2.use_v82_zerohover_glide
                        else 0.0
                    )
                    if self.gnc_v2.use_block2_margin_hardening
                    else 2.40
                )
                mid_nrm = float(np.linalg.norm(th_vb_mid))
                if mid_nrm > radians(vb_mid_lim_deg) and mid_nrm > 1e-12:
                    th_vb_mid *= radians(vb_mid_lim_deg) / mid_nrm
                th_v_brake_v5 = np.zeros(2, dtype=np.float64)
                if self.vehicle.use_v50_full_thermo_tvc and (not is_abort):
                    v_err_v5 = v_xy.copy()
                    h_vin_lo = (
                        (
                            (4.8 - 4.4 * w_slow_asds_vb * _smoothstep((r_xy - 1.45) / 0.45))
                            if self._asds_mode_active
                            else (4.8 - 3.2 * _smoothstep((r_xy - 1.45) / 0.55))
                        )
                        if self.gnc_v2.use_v82_zerohover_glide
                        else 1.5
                    )
                    h_vin_sp = (
                        (2.2 if self._asds_mode_active else 2.8)
                        if self.gnc_v2.use_v82_zerohover_glide
                        else 2.5
                    )
                    if r_xy > 0.35 and h_vref > h_vin_lo:
                        v_in_cap = min(
                            0.50 * r_xy,
                            0.35 + 0.25 * max(t_rem - 1.0, 0.0),
                            1.40,
                        ) * _smoothstep((h_vref - h_vin_lo) / h_vin_sp)
                        if self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active:
                            v_in_fl_a = 0.34 * max(
                                _smoothstep((h_vref - 0.55) / 1.25),
                                _smoothstep((r_xy - 1.15) / 0.50),
                            )
                            v_in_cap = min(
                                v_in_cap,
                                v_in_fl_a
                                + 0.25
                                * w_slow_asds_vb
                                * _smoothstep((r_xy - 1.60) / 0.45)
                                * _smoothstep((h_vref - 1.1) / 0.8)
                                + 0.90 * _smoothstep((h_vref - 2.2) / 2.6),
                            )
                        elif self.gnc_v2.use_v82_zerohover_glide and (not self._asds_mode_active):
                            v_in_cap = min(
                                v_in_cap,
                                0.38
                                + 0.32
                                * w_slow_asds_vb
                                * _smoothstep((r_xy - 2.0) / 0.8)
                                * _smoothstep((h_vref - 1.4) / 1.0)
                                + 0.85 * _smoothstep((h_vref - 3.6) / 3.0),
                            )
                        v_err_v5 = v_xy - (-p_xy / r_xy) * v_in_cap
                    if self.gnc_v2.use_v82_zerohover_glide:
                        wt_fl_ld_r = 0.68 + 0.24 * max(
                            _smoothstep((v_xy_mag_now - 0.18) / 0.25),
                            _smoothstep((r_xy - 0.85) / 0.65),
                        )
                        wt_lead_taper = (
                            max(0.92, _smoothstep((h_vref - 12.0) / 10.0))
                            if self._asds_mode_active
                            else max(wt_fl_ld_r, _smoothstep((h_vref - 6.8) / 8.5))
                        )
                        v_rad_asds = (
                            float(p_xy[0] * v_xy[0] + p_xy[1] * v_xy[1]) / max(r_xy, 0.25)
                        )
                        r_in_tap = (
                            _smoothstep((r_xy - 1.30) / 0.55)
                            * (1.0 - _smoothstep((v_rad_asds + 0.05) / 0.35))
                            * (1.0 - _smoothstep((v_xy_mag_now - 0.65) / 0.55))
                            * _smoothstep((h_vref - 1.10) / 1.40)
                        )
                        asds_lead_base = (
                            1.18
                            + 0.38 * _smoothstep((h_vref - 2.8) / 3.2)
                            + 0.32 * _smoothstep((v_xy_mag_now - 0.65) / 0.45)
                            + 0.35 * (1.0 - _smoothstep((r_xy - 1.2) / 0.8))
                        )
                        tau_vb_lead = (
                            asds_lead_base
                            * (0.35 + 0.65 * _smoothstep((h_vref - 0.50) / 1.35))
                            * (1.0 - 0.25 * r_in_tap)
                            if self._asds_mode_active
                            else (
                                1.02
                                * _smoothstep((h_vref - 0.50) / 1.35)
                                * (1.0 - 0.40 * _smoothstep((r_xy - 1.65) / 0.60))
                            )
                        )
                        if self._asds_mode_active:
                            j_lead_w = (
                                0.72
                                * tau_vb_lead
                                * tau_vb_lead
                                * a_t_sm
                                * _smoothstep((h_vref - 0.55) / 1.25)
                            )
                            v_err_v5 = (
                                v_err_v5
                                + tau_vb_lead * a_pred_xy
                                + j_lead_w * np.array([rate_tx, rate_ty], dtype=np.float64)
                            )
                        else:
                            v_err_v5 = v_err_v5 + tau_vb_lead * a_t_sm * np.array(
                                [
                                    tilt_x - float(self._vb_wind_trim_xy[0]) * wt_lead_taper,
                                    tilt_y - float(self._vb_wind_trim_xy[1]) * wt_lead_taper,
                                ],
                                dtype=np.float64,
                            )
                    v_vb_nrm = float(np.linalg.norm(v_err_v5))
                    w_v_brk = (
                        _smoothstep((v_vb_nrm - 0.10) / 0.18) * _smoothstep((h_vref - 0.10) / 1.0)
                        if (self._asds_mode_active or self.gnc_v2.use_v82_zerohover_glide)
                        else _smoothstep((v_vb_nrm - 0.12) / 0.22)
                        * _smoothstep((h_vref - 0.25) / 1.6)
                    )
                    w_v_hi = (
                        _smoothstep((v_vb_nrm - 0.20) / 0.24)
                        if self._asds_mode_active
                        else _smoothstep((v_vb_nrm - 0.18) / 0.25)
                    )
                    w_v_emg_r = (
                        _smoothstep((v_vb_nrm - 0.42) / 0.22)
                        if (self.gnc_v2.use_v82_zerohover_glide and (not self._asds_mode_active))
                        else 0.0
                    )
                    k_v_brk_deg = (
                        (
                            (
                                4.20
                                + 3.10 * w_v_hi
                                + 2.10
                                * _smoothstep((v_vb_nrm - 0.30) / 0.22)
                                * _smoothstep((h_vref - 0.80) / 0.90)
                            )
                            if self.gnc_v2.use_v82_zerohover_glide
                            else (
                                (4.20 + 2.50 * w_v_hi)
                                if self.gnc_v2.use_v70_ground_vortex_ff
                                else (3.20 + 2.05 * w_v_hi)
                            )
                        )
                        if self._asds_mode_active
                        else (
                            (4.25 + 3.05 * w_v_hi + 2.00 * w_v_emg_r)
                            if self.gnc_v2.use_v82_zerohover_glide
                            else (2.25 + 1.75 * w_v_hi)
                        )
                    )
                    th_v_brake_v5 = -radians(k_v_brk_deg) * v_err_v5 * w_v_brk
                    vb_brk_base = (
                        (
                            (2.85 + 2.40 * w_v_hi)
                            if self.gnc_v2.use_v82_zerohover_glide
                            else (
                                (2.45 + 1.35 * w_v_hi)
                                if self.gnc_v2.use_v70_ground_vortex_ff
                                else (1.95 + 1.15 * w_v_hi)
                            )
                        )
                        if self._asds_mode_active
                        else (
                            (2.85 + 2.35 * w_v_hi + 1.35 * w_v_emg_r)
                            if self.gnc_v2.use_v82_zerohover_glide
                            else (1.45 + 1.00 * w_v_hi)
                        )
                    )
                    vb_fast_asds_boost = (
                        5.20
                        * _smoothstep((v_xy_mag_now - 1.6) / 1.1)
                        * _smoothstep((h_vref - 1.8) / 1.4)
                        if self.gnc_v2.use_v82_zerohover_glide
                        else 0.0
                    )
                    vb_brk_lim = radians(
                        vb_brk_base
                        + 0.85 * _smoothstep((h_vref - 2.5) / 4.0)
                        + 1.80 * w_hi_ov_asds
                        + vb_fast_asds_boost
                        + 1.60 * w_hi_ov_rtls
                    )
                    brk_nrm = float(np.linalg.norm(th_v_brake_v5))
                    if brk_nrm > vb_brk_lim and brk_nrm > 1e-12:
                        th_v_brake_v5 *= vb_brk_lim / brk_nrm
                # In v2 dual-tank configuration, the higher LOX-dominant CG (~9.1 m vs 7.3 m)
                # increases post-touchdown 4-leg rocking inertia; taper upwind body lean smoothly
                # before touchdown. Under M2 Dryden turbulence + CSI gains, pre-trim to the causal
                # 4-leg static wind-lean equilibrium (capped <= 1.45 deg) to eliminate the initial
                # downwind rocking step excitation while TVC+RCS holds lateral pad position.
                if self.gnc_v2.use_structural_filter:
                    wt_taper = (
                        _smoothstep((h_vref - 6.8) / 8.5)
                        if (
                            self.gnc_v2.use_block2_margin_hardening and (not self._asds_mode_active)
                        )
                        else _smoothstep((h_vref - 12.0) / 10.0)
                    )
                    if self.vehicle.use_v50_full_thermo_tvc:
                        wt_floor = (
                            0.92
                            if self._asds_mode_active
                            else (
                                0.68
                                + 0.24
                                * max(
                                    _smoothstep((v_xy_mag_now - 0.18) / 0.25),
                                    _smoothstep((r_xy - 0.85) / 0.65),
                                )
                            )
                        )
                        wt_taper = max(wt_floor, wt_taper)
                    gear = self.vehicle.landing_gear
                    arm_cp = (
                        self.vehicle.aerodynamics.pressure_center_descent_m - gear.foot_station_m
                    )
                    k_rot = max(
                        2.0 * gear.per_leg_stiffness_n_m * (gear.half_span_m**2)
                        - mass * g_loc * (cg - gear.foot_station_m),
                        250_000.0,
                    )
                    # Causal surface wind lateral force (forecast + damped MEKF wind offset so
                    # brief pre-touchdown Dryden lulls do not under-trim steady mean wind lean)
                    f_wind_xy = bf0_w[0:2] + 0.5 * mass * self._land_bxy_smooth
                    arm_fin = self.vehicle.fins.station_m - gear.foot_station_m
                    th_eq_xy = (arm_cp * f_wind_xy + arm_fin * fa0_f_w[0:2]) / k_rot
                    eq_nrm = float(np.linalg.norm(th_eq_xy))
                    eq_cap = radians(
                        0.55
                        if (
                            self.gnc_v2.use_block2_margin_hardening and (not self._asds_mode_active)
                        )
                        else 1.10
                    )
                    if eq_nrm > eq_cap and eq_nrm > 1e-12:
                        th_eq_xy *= eq_cap / eq_nrm
                    if self.gnc_v2.use_block2_margin_hardening and (not self._asds_mode_active):
                        v_eq_spd = hypot(v_rel_xy[0], v_rel_xy[1])
                        th_eq_xy *= 1.0 - _smoothstep((v_eq_spd - 0.14) / 0.30)
                    vb_dir_xy = (
                        self._vb_wind_trim_xy * wt_taper
                        + th_eq_xy * (1.0 - wt_taper)
                        + th_vb_mid
                        + th_v_brake_v5
                    )
                elif self.gnc_v2.use_dual_tank_mass_props:
                    wt_taper = _smoothstep((h_vref - 2.5) / 6.5)
                    vb_dir_xy = self._vb_wind_trim_xy * wt_taper + th_vb_mid + th_v_brake_v5
                else:
                    wt_taper = 1.0
                    vb_dir_xy = self._vb_wind_trim_xy * wt_taper + th_vb_mid + th_v_brake_v5
                if self._asds_mode_active:
                    # Smoothly match causal deck normal below 14 m (v5.1.0) / 26 m (legacy) so all
                    # 4 legs touch down nearly simultaneously without accumulating wave-roll drift.
                    w_n_align = (
                        _smoothstep((5.0 - h_vref) / 3.5)
                        if self.gnc_v2.use_v82_zerohover_glide
                        else (
                            _smoothstep((14.0 - h_vref) / 8.0)
                            if self.vehicle.use_v50_full_thermo_tvc
                            else _smoothstep((26.0 - h_vref) / 14.0)
                        )
                    )
                    d_tilt_raw = np.array(
                        [
                            atan2(float(n_d[0]), max(float(n_d[2]), 0.5)),
                            atan2(float(n_d[1]), max(float(n_d[2]), 0.5)),
                        ],
                        dtype=np.float64,
                    )
                    d_tilt = d_tilt_raw.copy()
                    v_dn_spd = float(np.linalg.norm(v_xy))
                    dt_lim_rad = radians(
                        (1.75 - 0.70 * _smoothstep((v_dn_spd - 0.16) / 0.14))
                        if self.vehicle.use_v50_full_thermo_tvc
                        else 1.80
                    )
                    dt_nrm = float(np.linalg.norm(d_tilt))
                    if dt_nrm > dt_lim_rad and dt_nrm > 1e-12:
                        d_tilt *= dt_lim_rad / dt_nrm
                    if self.vehicle.use_v50_full_thermo_tvc:
                        steep_wave_rel = (
                            _smoothstep(
                                (float(np.linalg.norm(d_tilt_raw)) - radians(1.6)) / radians(0.7)
                            )
                            if self.gnc_v2.use_v82_zerohover_glide
                            else 0.0
                        )
                        w_n_align *= (
                            1.0
                            - 0.85
                            * (
                                1.0
                                - 0.70
                                * steep_wave_rel
                                * (1.0 - _smoothstep((v_dn_spd - 0.30) / 0.15))
                            )
                            * _smoothstep((v_dn_spd - 0.12) / 0.20)
                        )
                        if self.gnc_v2.use_v82_zerohover_glide and (
                            float(d_tilt[0] * v_xy[0] + d_tilt[1] * v_xy[1]) > 0.0
                        ):
                            w_n_align *= (
                                1.0
                                - (
                                    1.0
                                    - 0.80
                                    * steep_wave_rel
                                    * (1.0 - _smoothstep((v_dn_spd - 0.28) / 0.14))
                                )
                                * _smoothstep((v_dn_spd - 0.14) / 0.16)
                            )
                        wt_nrm_al = float(np.linalg.norm(self._vb_wind_trim_xy))
                        if wt_nrm_al > radians(0.6) and (
                            float(
                                d_tilt[0] * self._vb_wind_trim_xy[0]
                                + d_tilt[1] * self._vb_wind_trim_xy[1]
                            )
                            < 0.0
                        ):
                            w_n_align *= 1.0 - 0.85 * (1.0 - steep_wave_rel) * _smoothstep(
                                (wt_nrm_al - radians(0.6)) / radians(0.9)
                            )
                    wt_taper_asds = wt_taper
                    if self.gnc_v2.use_v82_zerohover_glide:
                        wt_dot_v = float(
                            self._vb_wind_trim_xy[0] * v_xy[0] + self._vb_wind_trim_xy[1] * v_xy[1]
                        )
                        p_dot_v_wt = float(p_xy[0] * v_xy[0] + p_xy[1] * v_xy[1])
                        v_dot_a_wt = float(v_xy[0] * a_pred_xy[0] + v_xy[1] * a_pred_xy[1])
                        if wt_dot_v > 0.003 and (
                            v_xy_mag_now > 0.35 or (v_xy_mag_now > 0.20 and v_dot_a_wt > 0.02)
                        ):
                            w_out_gate = max(
                                _smoothstep((p_dot_v_wt - 0.05) / 0.25),
                                1.0 - _smoothstep((r_xy - 1.30) / 0.25),
                                _smoothstep((v_xy_mag_now - 1.25) / 0.55)
                                * _smoothstep((h_vref - 3.5) / 1.5),
                            )
                            w_v_wt = (
                                max(
                                    _smoothstep((v_xy_mag_now - 0.35) / 0.35),
                                    _smoothstep((v_xy_mag_now - 0.20) / 0.22)
                                    * _smoothstep((v_dot_a_wt - 0.02) / 0.06),
                                )
                                if v_dot_a_wt > 0.02
                                else _smoothstep((v_xy_mag_now - 0.35) / 0.35)
                            )
                            wt_taper_asds *= (
                                1.0
                                - 0.85
                                * w_out_gate
                                * w_v_wt
                                * _smoothstep((wt_dot_v - 0.003) / 0.015)
                            )
                    th_deck_acc = np.zeros(2, dtype=np.float64)
                    if self.gnc_v2.use_v82_zerohover_glide:
                        pr_now = self.wave_predictor.predict(est.time_s)
                        pr_fwd = self.wave_predictor.predict(est.time_s + 0.30)
                        a_deck_xy = (
                            np.asarray(pr_fwd.vel_enu_m_s[0:2], dtype=np.float64)
                            - np.asarray(pr_now.vel_enu_m_s[0:2], dtype=np.float64)
                        ) / 0.30
                        w_da = _smoothstep((h_vref - 0.50) / 1.20) * (
                            1.0 - _smoothstep((h_vref - 5.5) / 2.5)
                        )
                        da_lim = radians(1.15)
                        th_deck_acc = np.clip(
                            0.85 * a_deck_xy / max(a_t_sm, 5.0), -da_lim, da_lim
                        ) * w_da
                    vb_dir_xy = (
                        self._vb_wind_trim_xy * wt_taper_asds
                        + th_vb_mid
                        + th_v_brake_v5
                        + th_deck_acc
                        + d_tilt * w_n_align
                    )
                    if self.vehicle.use_v50_full_thermo_tvc:
                        # Bound deck-relative tilt while keeping velocity brake headroom
                        rel_d = vb_dir_xy - d_tilt_raw
                        rel_nrm = float(np.linalg.norm(rel_d))
                        rel_cap = radians(
                            1.65
                            + 0.85 * _smoothstep((h_vref - 4.5) / 5.0)
                            + 0.95 * _smoothstep((v_xy_mag_now - 0.18) / 0.24)
                            + (
                                2.00 * _smoothstep((h_vref - 0.90) / 1.20)
                                + 2.00 * w_hi_ov_asds
                                + 0.90
                                * _smoothstep((v_xy_mag_now - 0.28) / 0.20)
                                * _smoothstep((h_vref - 0.45) / 0.85)
                                if self.gnc_v2.use_v82_zerohover_glide
                                else 0.0
                            )
                        )
                        if self.gnc_v2.use_v82_zerohover_glide:
                            dt_raw_deg_r = degrees(float(np.linalg.norm(d_tilt_raw)))
                            steep_rel_w = _smoothstep((dt_raw_deg_r - 1.6) / 0.7) * (
                                1.0 - _smoothstep((v_xy_mag_now - 0.80) / 0.45)
                            )
                            rel_fast_emg = (
                                3.00 * w_hi_ov_asds
                                + 5.20
                                * _smoothstep((v_xy_mag_now - 1.6) / 1.1)
                                * _smoothstep((h_vref - 1.8) / 1.4)
                                + 1.80
                                * _smoothstep((r_xy - 2.0) / 1.8)
                                * _smoothstep((h_vref - 2.4) / 2.2)
                            )
                            rel_cap = min(
                                rel_cap,
                                radians(
                                    (1.85 - 0.45 * steep_rel_w)
                                    + 2.75
                                    * (1.0 - 0.65 * steep_rel_w)
                                    * _smoothstep((h_vref - 1.00) / 1.05)
                                    + rel_fast_emg
                                ),
                            )
                        if rel_nrm > rel_cap and rel_nrm > 1e-12:
                            vb_dir_xy = d_tilt_raw + rel_d * (rel_cap / rel_nrm)
                vb_v_boost = (
                    (
                        1.20 * _smoothstep((v_xy_mag_now - 0.18) / 0.28)
                        if (not self._asds_mode_active)
                        else (
                            (0.30 + 0.85 * _smoothstep((h_vref - 0.35) / 0.90))
                            if self.gnc_v2.use_v82_zerohover_glide
                            else 0.70
                        )
                        * _smoothstep((v_xy_mag_now - 0.18) / 0.25)
                    )
                    if self.vehicle.use_v50_full_thermo_tvc
                    else 0.0
                )
                vb_r_resc = (
                    (
                        1.20
                        * _smoothstep((r_xy - 1.85) / 1.5)
                        * _smoothstep((h_vref - 3.5) / 3.2)
                        + 1.40
                        * _smoothstep((r_xy - 2.0) / 1.8)
                        * _smoothstep((h_vref - 2.4) / 2.2)
                        if self._asds_mode_active
                        else 1.20
                        * _smoothstep((r_xy - 1.85) / 1.5)
                        * _smoothstep((h_vref - 2.8) / 3.2)
                    )
                    if self.gnc_v2.use_v82_zerohover_glide
                    else 0.0
                )
                vb_fast_cap = (
                    5.20
                    * _smoothstep((v_xy_mag_now - 1.6) / 1.1)
                    * _smoothstep((h_vref - 1.8) / 1.4)
                    if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                    else 0.0
                )
                vb_cap_deg = (
                    (2.65 if self._asds_mode_active else 2.55)
                    + (
                        0.95
                        * _smoothstep((max(r_xy, r_stop) - 2.5) / 4.0)
                        * _smoothstep((h_vref - 4.0) / 4.0)
                        if self.gnc_v2.use_block2_margin_hardening
                        else 0.0
                    )
                    + vb_v_boost
                    + vb_r_resc
                    + 2.00 * w_hi_ov_asds
                    + vb_fast_cap
                    + 1.80 * w_hi_ov_rtls
                )
                if self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active:
                    vb_cap_deg = min(
                        vb_cap_deg,
                        2.55
                        + 1.50 * _smoothstep((h_vref - 0.50) / 0.90)
                        + 2.00 * w_hi_ov_asds
                        + 1.50 * _smoothstep((h_vref - 2.60) / 2.20)
                        + 1.80
                        * _smoothstep((r_xy - 2.0) / 1.8)
                        * _smoothstep((h_vref - 2.4) / 2.2)
                        + vb_fast_cap,
                    )
                vb_nrm = float(np.linalg.norm(vb_dir_xy))
                if vb_nrm > radians(vb_cap_deg) and vb_nrm > 1e-12:
                    vb_dir_xy *= radians(vb_cap_deg) / vb_nrm

                eff_rcs_xy_vb = (
                    min(self.vehicle.propulsion.rcs_torque_limit_nm, 55_000.0)
                    if self.vehicle.use_v50_full_thermo_tvc
                    else self.vehicle.propulsion.rcs_torque_limit_nm
                )
                ax_lim_rcs = 0.90 * eff_rcs_xy_vb / max(lever * mass, 1.0)
                if self.gnc_v2.use_structural_filter:
                    v_ground_safe = (
                        0.06 + 0.42 * ax_lim_rcs * max(t_rem - 0.55, 0.0)
                        if self.gnc_v2.use_block2_margin_hardening
                        else 0.10 + 0.65 * ax_lim_rcs * max(t_rem - 0.35, 0.0)
                    )
                    v_deck_cap = (
                        0.05
                        + (
                            0.55
                            * w_slow_asds_vb
                            * _smoothstep((r_xy - 1.48) / 0.42)
                            * _smoothstep((h_vref - 0.7) / 0.8)
                            + 1.40
                            * _smoothstep((r_xy - 2.1) / 1.6)
                            * _smoothstep((h_vref - 2.2) / 1.8)
                            if self._asds_mode_active
                            else 0.0
                        )
                        + 3.2 * _smoothstep((h_vref - 1.8) / 2.4)
                        if self.gnc_v2.use_v82_zerohover_glide
                        else 0.08 + 3.2 * _smoothstep((h_vref - 0.5) / 1.8)
                    )
                    closing = min(
                        0.65 * r_xy,
                        sqrt(2.0 * 0.55 * ax_lim_rcs * r_xy),
                        v_ground_safe,
                        v_deck_cap,
                    )
                    if self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active:
                        v_in_nudge_v82 = (
                            0.42
                            * (1.0 - _smoothstep((v_xy_mag_now - 0.36) / 0.14))
                            * _smoothstep((r_xy - 1.40) / 0.45)
                            * _smoothstep((h_vref - 0.10) / 0.35)
                        )
                        closing = max(closing, v_in_nudge_v82)
                else:
                    v_ground_safe = 0.14 + 0.85 * ax_lim_rcs * max(t_rem - 0.25, 0.0)
                    v_deck_cap = 0.08 + 3.4 * _smoothstep((h_vref - 0.5) / 1.65)
                    closing = min(
                        0.82 * r_xy,
                        sqrt(2.0 * 0.85 * ax_lim_rcs * r_xy),
                        v_ground_safe,
                        v_deck_cap,
                    )
                des_v_xy = (
                    np.zeros(2, dtype=np.float64)
                    if is_abort
                    else ((-p_xy / r_xy) * closing if r_xy > 1e-4 else np.zeros(2))
                )
                if is_abort:
                    # Keep gentle wind-trim in ocean abort so surface wind cannot push vh > 0.8 m/s
                    vb_dir_xy = self._vb_wind_trim_xy * wt_taper
                k_vb = (
                    (
                        (
                            4.7
                            if (self.gnc_v2.use_v70_ground_vortex_ff and self._asds_mode_active)
                            else 3.7
                        )
                        + (
                            3.2
                            * _smoothstep((v_xy_mag_now - 0.18) / 0.20)
                            * (1.0 - _smoothstep((h_vref - 3.5) / 1.5))
                            if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                            else 0.0
                        )
                        + 0.9 * _smoothstep((h_vref - 1.5) / 4.0)
                    )
                    if self.gnc_v2.use_block2_margin_hardening
                    else (3.2 + 0.8 * _smoothstep((h_vref - 1.5) / 4.0))
                )
                v_xy_vb = v_xy
                if (
                    self.gnc_v2.use_block2_margin_hardening
                    and (not self._asds_mode_active)
                    and self._vb_v_hist_cnt > 0
                ):
                    # 8-tap (0.16 s @ 50 Hz) FIR notch placing exact zeros at 6.25 Hz (Flex 1)
                    # and 12.5 Hz (Flex 2) so IMU flex bending never drives a VB TVC+RCS cycle.
                    sx_vb = 0.0
                    sy_vb = 0.0
                    for k_vb_i in range(self._vb_v_hist_cnt):
                        sx_vb += self._vb_v_hist_x[k_vb_i]
                        sy_vb += self._vb_v_hist_y[k_vb_i]
                    inv_cnt_vb = 1.0 / float(self._vb_v_hist_cnt)
                    v_xy_vb = np.array([sx_vb * inv_cnt_vb, sy_vb * inv_cnt_vb], dtype=np.float64)
                a_xy_cmd = k_vb * (des_v_xy - v_xy_vb)
                a_nrm = float(np.linalg.norm(a_xy_cmd))
                a_vb_cap = (
                    3.5 + 1.6 * _smoothstep((v_xy_mag_now - 0.25) / 0.25)
                    if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                    else 3.5
                )
                if a_nrm > a_vb_cap:
                    a_xy_cmd *= a_vb_cap / a_nrm
                if self.gnc_v2.use_v82_zerohover_glide and (not is_abort):
                    h_vb_flare = h_vref if self._asds_mode_active else max(0.0, h_vref - 0.16)
                    v_vb_ref = sqrt(v_td * v_td + 2.0 * a_vb_nom_v82 * h_vb_flare)
                    a_vb_req = max(
                        a_vb_nom_v82,
                        (vz_down * vz_down - v_td * v_td) / (2.0 * max(h_vb_flare, 0.25)),
                    )
                    az_net = max(
                        max(-3.0, t_min_1 / mass - g_loc),
                        min(a_max_1_net, a_vb_req + 2.2 * (vz_down - v_vb_ref)),
                    )
                    vz_floor_v82 = max(0.85 * v_td, 0.42)
                    if (
                        h_vref > 0.15
                        and h_vref < (4.8 if self._asds_mode_active else 4.9)
                        and est.main_propellant_kg > 1_500.0
                    ):
                        v_rel_vb_h = hypot(float(v_xy[0]), float(v_xy[1]))
                        r_pred_1s = hypot(
                            float(p_xy[0]) + 1.0 * float(v_xy[0]),
                            float(p_xy[1]) + 1.0 * float(v_xy[1]),
                        )
                        p_dot_v_vb = float(p_xy[0] * v_xy[0] + p_xy[1] * v_xy[1])
                        r_p1_thr = (
                            (1.85 if p_dot_v_vb > 0.05 else 2.60)
                            if self._asds_mode_active
                            else (1.82 if p_dot_v_vb > 0.05 else 2.40)
                        )
                        el_lb_vb = (
                            max(0.0, est.time_s - self.landing_started_s)
                            if self.landing_started_s is not None
                            else 0.0
                        )
                        w_lb_ok = (
                            1.0 - _smoothstep((el_lb_vb - 33.40) / 0.80)
                            if self._asds_mode_active
                            else (1.0 - _smoothstep((el_lb_vb - 29.5) / 0.8))
                        )
                        w_out_td_stop = (
                            _smoothstep((r_xy - (1.72 if self._asds_mode_active else 1.40)) / 0.35)
                            * _smoothstep((p_dot_v_vb - 0.05) / 0.25)
                            * (1.0 - _smoothstep((h_vref - 1.05) / 0.65))
                        )
                        w_vh_mod = (
                            _smoothstep(
                                (v_rel_vb_h - (0.28 if self._asds_mode_active else 0.36)) / 0.16
                            )
                            * (
                                1.0
                                - _smoothstep(
                                    (h_vref - (4.0 if self._asds_mode_active else 4.1)) / 0.8
                                )
                            )
                            * (1.0 - _smoothstep((r_pred_1s - r_p1_thr) / 0.65))
                            * (1.0 - w_out_td_stop)
                            * (w_lb_ok if self._asds_mode_active else 1.0)
                        )
                        if w_vh_mod > 1e-4:
                            w_hi_h = _smoothstep((h_vref - 1.24) / 0.22)
                            v_fast_thr = (
                                0.30 + 0.09 * _smoothstep((el_lb_vb - 32.2) / 1.0)
                                if self._asds_mode_active
                                else 0.40
                            )
                            v_dot_a_sl = (
                                float(v_xy[0] * a_pred_xy[0] + v_xy[1] * a_pred_xy[1])
                                if self._asds_mode_active
                                else (
                                    float(v_xy[0])
                                    * a_t_sm
                                    * (tilt_x - float(self._vb_wind_trim_xy[0]) * 0.92)
                                    + float(v_xy[1])
                                    * a_t_sm
                                    * (tilt_y - float(self._vb_wind_trim_xy[1]) * 0.92)
                                )
                            )
                            v_dot_a_sl_eff = v_dot_a_sl - 0.38 * v_rel_vb_h * (
                                1.0
                                - _smoothstep(
                                    (hypot(tilt_x, tilt_y) - radians(1.4)) / radians(0.8)
                                )
                            )
                            w_slingshot = (
                                _smoothstep((v_dot_a_sl_eff - 0.04) / 0.12)
                                * (1.0 - _smoothstep((h_vref - 1.15) / 0.40))
                                if self._asds_mode_active
                                else 0.0
                            )
                            w_fast_lo = (
                                _smoothstep((v_rel_vb_h - v_fast_thr) / 0.11)
                                * (1.0 - w_hi_h)
                                * (1.0 - w_slingshot)
                                * w_lb_ok
                            )
                            vz_lo_tgt = (
                                -0.56 + 0.34 * w_fast_lo
                                if self._asds_mode_active
                                else (-0.44 + 0.22 * w_fast_lo)
                            )
                            vz_hi_tgt = -1.32 if self._asds_mode_active else -1.26
                            vz_tgt_v82 = (1.0 - w_hi_h) * vz_lo_tgt + w_hi_h * vz_hi_tgt
                            k_az_vh = 4.5 if w_fast_lo > 0.05 else 2.6
                            az_vh_v82 = max(
                                max(-3.0, t_min_1 / mass - g_loc),
                                min(a_max_1_net, k_az_vh * (vz_tgt_v82 - vz_eff)),
                            )
                            az_net = (1.0 - w_vh_mod) * az_net + w_vh_mod * az_vh_v82
                            if w_fast_lo > 0.05:
                                vz_floor_v82 = min(vz_floor_v82, 0.16)
                                asds_vh_hold = True
                        if (
                            self._asds_mode_active
                            and h_vref > 0.20
                            and h_vref < 2.2
                            and r_xy > 1.75
                            and p_dot_v_vb <= 0.15
                            and el_lb_vb < 32.5
                        ):
                            w_pp = (
                                _smoothstep((r_xy - 1.75) / 0.35)
                                * (1.0 - _smoothstep((h_vref - 1.50) / 0.70))
                                * (1.0 - _smoothstep((p_dot_v_vb - 0.00) / 0.15))
                                * (1.0 - _smoothstep((v_rel_vb_h - 0.42) / 0.14))
                                * (1.0 - _smoothstep((el_lb_vb - 31.5) / 1.0))
                            )
                            if w_pp > 1e-4:
                                az_pp = max(
                                    max(-3.0, t_min_1 / mass - g_loc),
                                    min(a_max_1_net, 3.0 * (-0.42 - vz_eff)),
                                )
                                az_net = (1.0 - w_pp) * az_net + w_pp * az_pp
                    if vz_down <= vz_floor_v82:
                        az_net = min(0.0, t_min_1 / mass - g_loc)
                elif (
                    self._asds_mode_active
                    and self.gnc_v2.use_v70_ground_vortex_ff
                    and (not is_abort)
                    and h_vref > 0.30
                    and h_vref < 8.0
                    and est.main_propellant_kg > 1_500.0
                    and (self._vb_started_s is not None)
                    and (est.time_s - self._vb_started_s) < 12.0
                ):
                    v_rel_vb_h = hypot(float(v_xy[0]), float(v_xy[1]))
                    t_min_eff_vb = (t_min_1 + mass * max(0.0, float(self._land_bz_smooth))) / max(
                        mass * g_loc, 1.0
                    )
                    w_t_ok = 1.0 - _smoothstep((t_min_eff_vb - 0.90) / 0.04)
                    w_vh_part = (
                        (
                            _smoothstep((v_rel_vb_h - 0.32) / 0.14)
                            * _smoothstep((h_vref - 0.30) / 0.65)
                            * (1.0 - _smoothstep((r_xy - 1.05) / 0.35))
                        )
                        if (r_xy < 1.35 and h_vref < 5.0)
                        else 0.0
                    )
                    w_pos_part = (
                        (_smoothstep((r_xy - 1.65) / 0.45) * _smoothstep((h_vref - 0.80) / 0.80))
                        if (
                            est.main_propellant_kg > 1_800.0
                            and (est.time_s - self._vb_started_s) < 8.0
                        )
                        else 0.0
                    )
                    w_vh_hold = max(w_vh_part, w_pos_part) * w_t_ok
                    if w_vh_hold > 1e-4:
                        vz_tgt_h = -0.35 if w_pos_part > w_vh_part else -0.18
                        az_vh_hold = max(-1.0, min(2.5, 2.0 * (vz_tgt_h - vz_eff)))
                        az_net = (1.0 - w_vh_hold) * az_net + w_vh_hold * az_vh_hold
                        asds_vh_hold = w_vh_hold > 0.20
                max_tilt = radians(s.landing_divert_max_tilt_deg)
            else:
                t_kin = 2.0 * h_vref / max(vz_down + v_td, 1.0)
                a_dec_eff = max(1.5, 0.5 * (a_lo + a_ff) + max(0.0, 0.55 * self._land_bz_smooth))
                t_dec = max(0.0, vz_down - v_td) / a_dec_eff
                t_rem_b = min(28.0, max(1.0, 0.5 * (t_kin + t_dec)))
                t_align = max(2.75, t_rem_b - 3.85)
                a_att_b = (
                    radians(1.40)
                    if self.gnc_v2.use_structural_filter
                    else radians(2.44 + 0.34 * _smoothstep((self._land_bz_smooth - 0.85) / 0.22))
                )

                # Quasi-static 2-axis TVC aerodynamic trim:
                #   tvc_tau = [lever*T*gx, -lever*T*gy, 0] cancels tau_aero_b_now
                #   -> gy_trim = +tau_y / (lever*T), gx_trim = -tau_x / (lever*T)
                denom_gt = max(lever_trim * mass * a_t_sm, 1.0)
                lim_gt = 0.85 * sin(max_gim_rad)
                gim_trim_x = asin(max(-lim_gt, min(lim_gt, float(tau_aero_b_now[1]) / denom_gt)))
                gim_trim_y = asin(max(-lim_gt, min(lim_gt, -float(tau_aero_b_now[0]) / denom_gt)))

                th_trim_xy = np.clip(
                    (-aero_f[0:2] / mass - self._land_bxy_smooth - a_cor[0:2]) / max(a_t_sm, 5.0),
                    -0.25,
                    0.25,
                )
                tx_rel = tilt_x - float(th_trim_xy[0])
                ty_rel = tilt_y - float(th_trim_xy[1])
                if tx_rel * gim_trim_x < 0.0:
                    tx_rel_eff = tx_rel + 0.80 * gim_trim_x
                    if tx_rel_eff * tx_rel < 0.0:
                        tx_rel_eff = 0.0
                else:
                    tx_rel_eff = tx_rel
                if ty_rel * gim_trim_y < 0.0:
                    ty_rel_eff = ty_rel + 0.80 * gim_trim_y
                    if ty_rel_eff * ty_rel < 0.0:
                        ty_rel_eff = 0.0
                else:
                    ty_rel_eff = ty_rel

                p_lead, v_lead = predict_zero_tilt_state_3d(
                    p_rel_xy,
                    v_rel_xy,
                    (tx_rel_eff, ty_rel_eff),
                    (rate_tx, rate_ty),
                    a_t_sm,
                    a_att_b,
                    x_horizon_cap_s=(3.0 if self.gnc_v2.use_structural_filter else 2.4),
                )
                r_err = max(hypot(p_rel_xy[0], p_rel_xy[1]), hypot(p_lead[0], p_lead[1]))
                v_err = hypot(v_lead[0], v_lead[1])
                tilt_frac = _smoothstep(
                    (h_vref - s.landing_vertical_body_height_m)
                    / max(s.landing_vertical_align_height_m - s.landing_vertical_body_height_m, 1.0)
                )
                tilt_floor = (
                    0.08
                    + 0.42 * _smoothstep((r_err - 1.5) / 7.5)
                    + 0.24 * _smoothstep((v_err - 0.6) / 1.5)
                )
                max_tilt = radians(s.landing_divert_max_tilt_deg) * max(tilt_floor, tilt_frac)
                if is_abort:
                    # Zero-tilt lead velocity nulling -> monotonic vh -> 0 with tilt < 1 deg!
                    a_xy_cmd = np.array([-0.85 * v_lead[0], -0.85 * v_lead[1]], dtype=np.float64)
                    max_tilt = radians(8.0) * _smoothstep((h_vref - 32.0) / 45.0)
                    max_lat = a_t_sm * sin(max_tilt)
                elif in_hover_capture:
                    r_lead_hc = hypot(p_lead[0], p_lead[1])
                    v_des_hc = min(7.0, 0.35 * r_lead_hc, sqrt(2.0 * 0.65 * r_lead_hc))
                    if r_lead_hc > 1e-4:
                        vx_des_hc = (-p_lead[0] / r_lead_hc) * v_des_hc
                        vy_des_hc = (-p_lead[1] / r_lead_hc) * v_des_hc
                    else:
                        vx_des_hc = 0.0
                        vy_des_hc = 0.0
                    a_xy_cmd = np.array(
                        [0.90 * (vx_des_hc - v_lead[0]), 0.90 * (vy_des_hc - v_lead[1])],
                        dtype=np.float64,
                    )
                    max_lat = a_t_sm * sin(radians(8.5))
                    f_wind_hc = hypot(
                        mass * float(self._land_bxy_smooth[0]) + float(aero_f[0]),
                        mass * float(self._land_bxy_smooth[1]) + float(aero_f[1]),
                    )
                    th_wind_hc = min(radians(7.0), atan2(f_wind_hc, max(mass * a_t_sm, 1.0)))
                    max_tilt = min(radians(15.5), radians(8.5) + th_wind_hc)
                else:
                    a_xy_cmd = np.array(
                        [
                            -7.4 * p_lead[0] / (t_align * t_align) - 6.2 * v_lead[0] / t_align,
                            -7.4 * p_lead[1] / (t_align * t_align) - 6.2 * v_lead[1] / t_align,
                        ],
                        dtype=np.float64,
                    )
                    max_lat = a_t_sm * sin(max_tilt)
                a_nrm = float(np.linalg.norm(a_xy_cmd))
                if a_nrm > max_lat and a_nrm > 1e-9:
                    a_xy_cmd *= max_lat / a_nrm

        # B09: Active terminal wave-off lateral/vertical escape away from pad/tower or ASDS hull
        if self.wave_off_divert:
            vertical_body = False
            self.in_vertical_body = False
            mpc_ref = None
            dp_wo_x = self._wave_off_target_xy[0] - est.pos_enu_m[0]
            dp_wo_y = self._wave_off_target_xy[1] - est.pos_enu_m[1]
            d_wo = hypot(dp_wo_x, dp_wo_y)
            v_wo_mag = (
                min(17.0, 0.55 * d_wo)
                if self.gnc_v2.use_v70_ground_vortex_ff
                else min(14.0, 0.45 * d_wo)
            )
            if d_wo > 1e-3:
                v_wo_dx = dp_wo_x * (v_wo_mag / d_wo)
                v_wo_dy = dp_wo_y * (v_wo_mag / d_wo)
            else:
                v_wo_dx = 0.0
                v_wo_dy = 0.0
            a_xy_cmd = np.array(
                [0.85 * (v_wo_dx - est.vel_enu_m_s[0]), 0.85 * (v_wo_dy - est.vel_enu_m_s[1])],
                dtype=np.float64,
            )
            max_tilt = radians(18.0)
            max_lat_wo = a_t_sm * sin(max_tilt)
            a_wo_nrm = float(np.linalg.norm(a_xy_cmd))
            if a_wo_nrm > max_lat_wo and a_wo_nrm > 1e-9:
                a_xy_cmd *= max_lat_wo / a_wo_nrm
            r_clear = (
                max(abs(est.pos_enu_m[0] - p_d[0]) - 45.0, abs(est.pos_enu_m[1] - p_d[1]) - 26.0)
                if self._asds_mode_active
                else (hypot(est.pos_enu_m[0], est.pos_enu_m[1]) - 25.0)
            )
            r_clr_thr = 22.0 if self.gnc_v2.use_v70_ground_vortex_ff else 15.0
            vz_des_wo = (
                (
                    (3.4 if self.gnc_v2.use_v70_ground_vortex_ff else 2.2)
                    if h_vref < 32.0
                    else (
                        (0.5 if self.gnc_v2.use_v70_ground_vortex_ff else 0.2)
                        if h_vref < 45.0
                        else -1.0
                    )
                )
                if (r_clear < r_clr_thr and est.main_propellant_kg > 700.0)
                else -max(1.5, min(5.0, 0.22 * h_vref))
            )
            k_wo_z = 1.85 if self.gnc_v2.use_v70_ground_vortex_ff else 1.45
            az_net = max(-3.0, min(a_max_1_net, k_wo_z * (vz_des_wo - est.vel_enu_m_s[2])))

        # Assemble required 3D thrust vector (2 Hz GFOLD MPC upstream of v1 gimbal-trim decoupler)
        if mpc_ref is not None and (not vertical_body):
            p_ref, v_ref, a_ref = mpc_ref
            # Track attitude-lead state + exact 50 Hz crosswind/bias decoupling (zero wind drift!)
            p_err_xy = p_ref[0:2] - np.array([p_lead_mpc[0], p_lead_mpc[1]], dtype=np.float64)
            v_err_xy = v_ref[0:2] - np.array([v_lead_mpc[0], v_lead_mpc[1]], dtype=np.float64)
            kp_mpc_xy = 0.35 + (
                (0.95 if self._asds_mode_active else 0.65) * _smoothstep((r_xy_now - 1.5) / 2.0)
                if self.gnc_v2.use_v82_zerohover_glide
                else 0.0
            )
            kd_mpc_xy = 1.30
            a_xy_mpc = a_ref[0:2] + kp_mpc_xy * p_err_xy + kd_mpc_xy * v_err_xy
            prop_xy_mpc = a_xy_mpc - self._land_bxy_smooth - a_cor[0:2]
            f_xy_req = mass * prop_xy_mpc - aero_f[0:2]
            u_z_mpc = (
                float(a_ref[2])
                + 0.45 * (float(p_ref[2]) - (h_vref + p_d[2]))
                + 1.35 * (float(v_ref[2]) - est.vel_enu_m_s[2])
                - float(a_cor[2])
            )
            u_z = u_z_mpc
            if not self.gnc_v2.use_v82_zerohover_glide:
                u_z_v1 = max(
                    t_min / mass,
                    (az_net + g_loc - b_z - float(a_cor[2])) - float(aero_f[2]) / mass,
                )
                w_v1 = 0.25 + 0.75 * _smoothstep(
                    (0.88 * v_stage_b_cap - vz_down) / max(0.22 * v_stage_b_cap, 1.0)
                )
                u_z = (1.0 - w_v1) * u_z_mpc + w_v1 * u_z_v1
            if self.gnc_v2.use_v82_zerohover_glide and vz_down <= 0.55:
                fz_req = t_min
            else:
                fz_req = max(t_min * 0.9, mass * u_z)
            if (
                self.gnc_v2.use_v65_smooth_gnc
                and self.gnc_v2.use_ground_effect_feedforward
                and self.landing_single_engine
                and h < 18.0
            ):
                h_noz_est = h + (
                    self.vehicle.geometry.nozzle_station_m
                    - self.vehicle.landing_gear.foot_station_m
                )
                ge_ff = ground_effect_nominal_lift_n(
                    nozzle_height_m=h_noz_est,
                    thrust_n=max(t_min, fz_req),
                    c_ge_nom=self.gnc_v2.ground_effect_nominal_coeff,
                )
                fz_req = max(t_min * 0.9, fz_req - ge_ff)
            r_stop_mpc = hypot(
                p_rel_xy[0] + 2.0 * v_rel_xy[0],
                p_rel_xy[1] + 2.0 * v_rel_xy[1],
            )
            r_err_mpc = max(
                r_xy_now,
                hypot(p_lead_mpc[0] - p_d[0], p_lead_mpc[1] - p_d[1]),
                max(r_stop_mpc, 2.2 * v_xy_mag_now)
                if (self._asds_mode_active or self.gnc_v2.use_block2_margin_hardening)
                else 0.0,
            )
            mpc_tilt_span_deg = (
                11.0
                + (
                    (
                        3.2
                        + 7.5
                        * _smoothstep((r_xy_now - 105.0) / 35.0)
                        * _smoothstep((h_vref - 80.0) / 60.0)
                        + 8.4
                        * _smoothstep((r_xy_now - 135.0) / 30.0)
                        * _smoothstep((h_vref - 110.0) / 70.0)
                    )
                    if self._asds_mode_active
                    else (
                        2.5
                        + 5.0
                        * _smoothstep((r_xy_now - 45.0) / 35.0)
                        * _smoothstep((h_vref - 45.0) / 45.0)
                    )
                )
                * _smoothstep((r_err_mpc - 55.0) / 65.0)
                if self.gnc_v2.use_v82_zerohover_glide
                else (
                    11.5 + 1.8 * _smoothstep((r_err_mpc - 80.0) / 80.0)
                    if (self._asds_mode_active or self.gnc_v2.use_block2_margin_hardening)
                    else 9.5
                )
            )
            r_lo_gate = 3.6 if self._asds_mode_active else 3.2
            v_lo_gate = 3.0 if self._asds_mode_active else 2.2
            mpc_tilt_lo_h = (
                (
                    (13.0 if self._asds_mode_active else 14.0)
                    - 4.5
                    * max(
                        _smoothstep((r_xy_now - r_lo_gate) / 2.2),
                        _smoothstep((v_xy_mag_now - v_lo_gate) / 1.8),
                    )
                )
                if self.gnc_v2.use_v82_zerohover_glide
                else (
                    13.0
                    if self.gnc_v2.use_block2_margin_hardening
                    else (16.0 if self._asds_mode_active else 22.0)
                )
            )
            emg_mpc_span_deg = 8.5 if self.gnc_v2.use_block2_margin_hardening else 5.5
            emg_mpc_h_ramp = (
                (9.0 if self._asds_mode_active else 8.0)
                if self.gnc_v2.use_v82_zerohover_glide
                else (18.0 if self.gnc_v2.use_block2_margin_hardening else 25.0)
            )
            mpc_h_base = 24.0 if self.gnc_v2.use_v82_zerohover_glide else 32.0
            mpc_h_span = 52.0 if self.gnc_v2.use_v82_zerohover_glide else 55.0
            r_emg_0 = (
                (1.0 if self._asds_mode_active else 1.6)
                if self.gnc_v2.use_v82_zerohover_glide
                else 2.5
            )
            r_emg_sp = (
                (3.5 if self._asds_mode_active else 4.5)
                if self.gnc_v2.use_v82_zerohover_glide
                else 7.5
            )
            emg_fast_asds_deg = (
                4.2
                * _smoothstep((v_xy_mag_now - 3.2) / 1.8)
                * _smoothstep((h_vref - 8.0) / 5.5)
                if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                else 0.0
            )
            max_tilt = max(
                radians(2.0)
                + radians(mpc_tilt_span_deg) * _smoothstep((h_vref - mpc_h_base) / mpc_h_span),
                radians(2.0)
                + radians(emg_mpc_span_deg)
                * _smoothstep((r_err_mpc - r_emg_0) / r_emg_sp)
                * _smoothstep((h_vref - mpc_tilt_lo_h) / emg_mpc_h_ramp)
                + radians(emg_fast_asds_deg),
            )
            if self.gnc_v2.use_block2_margin_hardening:
                f_wind_lat = hypot(
                    mass * float(self._land_bxy_smooth[0]) + float(aero_f[0]),
                    mass * float(self._land_bxy_smooth[1]) + float(aero_f[1]),
                )
                w_wt_h = (
                    (
                        _smoothstep((h_vref - 6.0) / 8.0)
                        if self._asds_mode_active
                        else _smoothstep((h_vref - 9.0) / 11.0)
                    )
                    if self.gnc_v2.use_v82_zerohover_glide
                    else _smoothstep((h_vref - 16.0) / 18.0)
                )
                theta_wind_trim = (
                    min(radians(6.5), atan2(f_wind_lat, max(fz_req, 1.0))) * w_wt_h
                )
                max_tilt_ceil_deg = (
                    18.5
                    + 4.5
                    * _smoothstep((f_wind_lat / max(mass, 1.0) - 0.90) / 0.50)
                    * _smoothstep((r_xy_now - 35.0) / 30.0)
                    * _smoothstep((h_vref - 60.0) / 50.0)
                    + 6.0
                    * _smoothstep((r_xy_now - 105.0) / 35.0)
                    * _smoothstep((h_vref - 80.0) / 60.0)
                    + 7.8
                    * _smoothstep((r_xy_now - 135.0) / 30.0)
                    * _smoothstep((h_vref - 110.0) / 70.0)
                    if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                    else 18.5
                )
                max_tilt = min(radians(max_tilt_ceil_deg), max_tilt + theta_wind_trim)
        else:
            prop_xy = a_xy_cmd - self._land_bxy_smooth - a_cor[0:2]
            if (
                self.gnc_v2.use_v82_zerohover_glide
                and self.landing_single_engine
                and (not vertical_body)
                and (not is_abort)
                and (not self._wave_off_divert)
            ):
                v_fb_ref = sqrt(v_td * v_td + 2.0 * a_vb_nom_v82 * max(h_vref, 0.0))
                a_fb_req = max(
                    a_vb_nom_v82,
                    (vz_down * vz_down - v_td * v_td) / (2.0 * max(h_vref, 0.25)),
                )
                az_net = max(
                    max(-3.0, t_min_1 / mass - g_loc),
                    min(a_max_1_net, a_fb_req + 1.8 * (vz_down - v_fb_ref)),
                )
            if (
                self.landing_single_engine
                and (not in_hover_capture)
                and (not asds_vh_hold)
                and vz_down <= 0.78 * v_td
            ):
                fz_req = t_min
            else:
                prop_z = az_net + g_loc - b_z - float(a_cor[2])
                fz_req = max(t_min * 0.9, mass * prop_z - float(aero_f[2]))
                if (
                    self.gnc_v2.use_ground_effect_feedforward
                    and self.landing_single_engine
                    and h < 18.0
                ):
                    h_noz_est = h + (
                        self.vehicle.geometry.nozzle_station_m
                        - self.vehicle.landing_gear.foot_station_m
                    )
                    ge_ff = ground_effect_nominal_lift_n(
                        nozzle_height_m=h_noz_est,
                        thrust_n=max(t_min, fz_req),
                        c_ge_nom=self.gnc_v2.ground_effect_nominal_coeff,
                    )
                    fz_req = max(t_min * 0.9, fz_req - ge_ff)
            f_xy_req = mass * prop_xy - aero_f[0:2]

        # v7.0.0 B15: Strictly causal ground-vortex mean feedforward (h < 15 m, forecast wind only)
        tau_vort_ff_b: tuple[float, float, float] = (0.0, 0.0, 0.0)
        if self.gnc_v2.use_v70_ground_vortex_ff and self.landing_single_engine and h < 15.0:
            h_noz_v = h + (
                self.vehicle.geometry.nozzle_station_m
                - self.vehicle.landing_gear.foot_station_m
            )
            w_fc = self.forecast_wind.at(est.pos_enu_m[2], est.time_s)
            v_air_v = (
                float(est.vel_enu_m_s[0]) - float(w_fc[0]),
                float(est.vel_enu_m_s[1]) - float(w_fc[1]),
                float(est.vel_enu_m_s[2]) - float(w_fc[2]),
            )
            t_v = max(t_min, fz_req)
            if t_v > 1.0 and -1.0 <= h_noz_v < 15.0:
                hv = max(0.25, h_noz_v)
                wh_v = (1.0 - _smoothstep((hv - 10.0) / 5.0)) * exp(-hv / 4.8)
                v_cross_v = hypot(v_air_v[0], v_air_v[1])
                u_cross_v = max(0.0, min(1.0, v_cross_v / 18.0))
                int_v = wh_v * (0.20 + 0.80 * u_cross_v)
                if int_v > 1e-6:
                    f_lat_v = min(0.024 * t_v, 4_800.0) * int_v
                    ux_v = (-v_air_v[0] / v_cross_v) if v_cross_v > 0.25 else 0.0
                    uy_v = (-v_air_v[1] / v_cross_v) if v_cross_v > 0.25 else 0.0
                    f_z_v = -min(0.012 * t_v, 2_400.0) * int_v * _smoothstep((hv - 1.5) / 2.5)
                    f_xy_req = np.array(
                        [
                            float(f_xy_req[0]) - 0.85 * f_lat_v * ux_v,
                            float(f_xy_req[1]) - 0.85 * f_lat_v * uy_v,
                        ],
                        dtype=np.float64,
                    )
                    fz_req = max(t_min * 0.9, fz_req - 0.85 * f_z_v)
                    if (
                        self.gnc_v2.use_v82_zerohover_glide
                        and self._asds_mode_active
                        and h_vref > 1.8
                    ):
                        w_vt_h = _smoothstep((h_vref - 1.8) / 1.4)
                        f_vort_b = r_wb.T @ np.array(
                            [f_lat_v * ux_v, f_lat_v * uy_v, f_z_v], dtype=np.float64
                        )
                        r_vz = (self.vehicle.geometry.nozzle_station_m + 0.8) - cg
                        tau_vort_ff_b = (
                            -0.85 * w_vt_h * r_vz * float(f_vort_b[1]),
                            0.85 * w_vt_h * r_vz * float(f_vort_b[0]),
                            0.0,
                        )

        # v3.0.0 Causal AI-Hybrid GNC & CBF-QP Safety Filter (zero-cost no-op when disabled)
        if (
            self.landing_single_engine
            and (self.gnc_v2.rl_mode != "none" or self.gnc_v2.cbf_enabled)
            and (not is_abort)
            and (not self.wave_off_divert)
        ):
            fdir_fault_now = (
                self._fdir_status is not None and self._fdir_status.fdir_state != "nominal"
            )
            a_dist_obs = (
                float(aero_f[0]) / mass + float(self._land_bxy_smooth[0]),
                float(aero_f[1]) / mass + float(self._land_bxy_smooth[1]),
                float(aero_f[2]) / mass + float(self._land_bz_smooth),
            )
            twr_m = (t_max_1 / max(mass * g_loc, 1.0)) - 1.0
            obs_rl = build_terminal_rl_obs(
                p_rel_xy=p_rel_xy,
                h_vref=h_vref,
                v_rel_xy=v_rel_xy,
                vz_rel=vz_eff,
                tilt_x_rad=tilt_x,
                tilt_y_rad=tilt_y,
                omega_body_rad_s=(
                    float(est.omega_body_rad_s[0]),
                    float(est.omega_body_rad_s[1]),
                    float(est.omega_body_rad_s[2]),
                ),
                main_propellant_kg=est.main_propellant_kg,
                twr_margin=twr_m,
                a_dist_est_enu=a_dist_obs,
                deck_normal_enu=n_d,
                deck_vz_m_s=float(v_d[2]),
                deck_omega_world_rad_s=om_d_w,
                asds_mode_active=self._asds_mode_active,
                vertical_body=vertical_body,
                gps_blackout=bool(est.gps_blackout),
                fdir_fault_active=fdir_fault_now,
            )
            u_nom = (float(f_xy_req[0]) / mass, float(f_xy_req[1]) / mass, float(fz_req) / mass)
            u_des = u_nom
            if self.gnc_v2.rl_mode == "pure_rl" and self._rl_policy.loaded:
                vertical_body = False
                t0 = perf_counter()
                act, ok_rl = self._rl_policy.forward(obs_rl)
                ms = (perf_counter() - t0) * 1_000.0
                self._v3_ai_metrics["rl_inference_calls"] = (
                    int(self._v3_ai_metrics["rl_inference_calls"]) + 1
                )
                self._v3_ai_metrics["rl_total_inference_ms"] = (
                    float(self._v3_ai_metrics["rl_total_inference_ms"]) + ms
                )
                self._v3_ai_metrics["rl_max_inference_ms"] = max(
                    float(self._v3_ai_metrics["rl_max_inference_ms"]), ms
                )
                if ok_rl:
                    a_lo_rl = t_min / mass
                    a_hi_rl = t_max / mass
                    max_tilt_rl = radians(3.5 + 10.5 * _smoothstep((h_vref - 15.0) / 60.0))
                    a_xy_lim = a_hi_rl * sin(max_tilt_rl)
                    u_des = (
                        act[0] * a_xy_lim,
                        act[1] * a_xy_lim,
                        a_lo_rl + 0.5 * (act[2] + 1.0) * (a_hi_rl - a_lo_rl),
                    )
                    max_tilt = max_tilt_rl
            elif self.gnc_v2.rl_mode == "hybrid_cbf" and self._rl_policy.loaded:
                t0 = perf_counter()
                act, ok_rl = self._rl_policy.forward(obs_rl)
                ms = (perf_counter() - t0) * 1_000.0
                self._v3_ai_metrics["rl_inference_calls"] = (
                    int(self._v3_ai_metrics["rl_inference_calls"]) + 1
                )
                self._v3_ai_metrics["rl_total_inference_ms"] = (
                    float(self._v3_ai_metrics["rl_total_inference_ms"]) + ms
                )
                self._v3_ai_metrics["rl_max_inference_ms"] = max(
                    float(self._v3_ai_metrics["rl_max_inference_ms"]), ms
                )
                if ok_rl:
                    w_rl = 0.0 if vertical_body else _smoothstep((h_vref - 14.0) / 14.0)
                    u_des = (
                        u_nom[0] + w_rl * self.gnc_v2.rl_residual_xy_max_m_s2 * act[0],
                        u_nom[1] + w_rl * self.gnc_v2.rl_residual_xy_max_m_s2 * act[1],
                        u_nom[2] + w_rl * self.gnc_v2.rl_residual_z_max_m_s2 * act[2],
                    )
            u_final = u_des
            if self.gnc_v2.cbf_enabled or self.gnc_v2.rl_mode == "hybrid_cbf":
                tc0 = perf_counter()
                cbf_out = CbfSafetyFilter3D.filter(
                    CbfFilterInput(
                        u_des_enu=u_des,
                        u_nominal_enu=u_nom,
                        p_rel_xy=p_rel_xy,
                        h_rel_m=h_vref,
                        v_rel_xy=v_rel_xy,
                        vz_rel_m_s=vz_eff,
                        a_aero_enu=a_dist_obs,
                        deck_normal_enu=n_d,
                        gravity_m_s2=g_loc,
                        a_min_m_s2=(t_min * 0.9) / mass,
                        a_max_m_s2=t_max / mass,
                        max_tilt_rad=max_tilt,
                        v_td_target_m_s=v_td,
                        pad_safe_radius_m=2.0 if self._asds_mode_active else 1.8,
                        dt_s=s.control_dt_s,
                        asds_mode=self._asds_mode_active,
                        has_prev_u=self._has_cbf_prev_u,
                        prev_u_enu=self._cbf_prev_u_enu,
                        prev_theta_dot_rad_s=self._cbf_prev_theta_dot,
                        use_v60_cbf_hardening=self.vehicle.use_v60_core_physics,
                        has_body_attitude=self.vehicle.use_v60_core_physics,
                        body_tilt_xy_rad=(tilt_x, tilt_y),
                        body_tilt_rate_xy_rad_s=(rate_tx, rate_ty),
                    )
                )
                cbf_ms = (perf_counter() - tc0) * 1_000.0
                self._v3_ai_metrics["cbf_active_steps"] = (
                    int(self._v3_ai_metrics["cbf_active_steps"]) + 1
                )
                self._v3_ai_metrics["cbf_total_solve_ms"] = (
                    float(self._v3_ai_metrics["cbf_total_solve_ms"]) + cbf_ms
                )
                self._v3_ai_metrics["cbf_max_solve_ms"] = max(
                    float(self._v3_ai_metrics["cbf_max_solve_ms"]), cbf_ms
                )
                if cbf_out.intervened:
                    self._v3_ai_metrics["cbf_interventions"] = (
                        int(self._v3_ai_metrics["cbf_interventions"]) + 1
                    )
                if cbf_out.fallback_used:
                    self._v3_ai_metrics["cbf_fallbacks"] = (
                        int(self._v3_ai_metrics["cbf_fallbacks"]) + 1
                    )
                self._v3_ai_metrics["cbf_max_correction_m_s2"] = max(
                    float(self._v3_ai_metrics["cbf_max_correction_m_s2"]),
                    cbf_out.correction_norm_m_s2,
                )
                u_final = cbf_out.u_safe_enu
                self._has_cbf_prev_u = True
                self._cbf_prev_u_enu = u_final
                self._cbf_prev_theta_dot = cbf_out.next_theta_dot_rad_s
            f_xy_req = np.array([mass * u_final[0], mass * u_final[1]], dtype=np.float64)
            fz_req = mass * u_final[2]

        if self.gnc_v2.use_v65_smooth_gnc:
            cur_land_mode = (
                1
                if (not self.landing_single_engine)
                else (
                    5
                    if vertical_body
                    else (4 if in_hover_capture else (2 if mpc_ref is not None else 3))
                )
            )
            u_cur = (float(f_xy_req[0]) / mass, float(f_xy_req[1]) / mass, float(fz_req) / mass)
            if (
                self._prev_land_mode_id != 0
                and cur_land_mode != self._prev_land_mode_id
                and self._has_prev_land_u
            ):
                self._land_mode_blend_start_s = est.time_s
                self._land_mode_blend_u0 = self._prev_land_u_enu
            el_mb = est.time_s - self._land_mode_blend_start_s
            if 0.0 <= el_mb < 0.35 and self._has_prev_land_u:
                w_mb = _smoothstep(el_mb / 0.35)
                ow_mb = 1.0 - w_mb
                u_cur = (
                    ow_mb * self._land_mode_blend_u0[0] + w_mb * u_cur[0],
                    ow_mb * self._land_mode_blend_u0[1] + w_mb * u_cur[1],
                    ow_mb * self._land_mode_blend_u0[2] + w_mb * u_cur[2],
                )
                f_xy_req = np.array([mass * u_cur[0], mass * u_cur[1]], dtype=np.float64)
                fz_req = max(t_min * 0.9, mass * u_cur[2])
            self._prev_land_u_enu = (
                float(f_xy_req[0]) / mass,
                float(f_xy_req[1]) / mass,
                float(fz_req) / mass,
            )
            self._has_prev_land_u = True
            self._prev_land_mode_id = cur_land_mode

        thrust_tilt_body_xy: tuple[float, float] | None = None
        if vertical_body:
            lever = max(cg - self.vehicle.geometry.nozzle_station_m, 1.0)
            vb_lat_scale = (
                _smoothstep((est.time_s - (self._vb_started_s or est.time_s)) / 0.45)
                if self.gnc_v2.use_structural_filter
                else 1.0
            )
            v_rel_vb_lat = hypot(float(v_rel_xy[0]), float(v_rel_xy[1]))
            r_rel_vb_lat = hypot(float(p_rel_xy[0]), float(p_rel_xy[1]))
            rel_tl_vb_lat = degrees(acos(max(-1.0, min(1.0, float(r_wb[:, 2] @ n_d)))))
            w_tl_rcs_free = (
                _smoothstep((rel_tl_vb_lat - 2.45) / 0.55)
                * (1.0 - _smoothstep((v_rel_vb_lat - 0.36) / 0.14))
                * (1.0 - _smoothstep((r_rel_vb_lat - 1.35) / 0.35))
                if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                else 0.0
            )
            tilt_now_vb_deg = degrees(hypot(tilt_x, tilt_y))
            tilt_err_vb_lat_deg = degrees(
                hypot(float(vb_dir_xy[0]) - tilt_x, float(vb_dir_xy[1]) - tilt_y)
            )
            w_big_tl_free = (
                max(
                    _smoothstep((tilt_err_vb_lat_deg - 2.2) / 1.4),
                    _smoothstep((tilt_now_vb_deg - 3.8) / 1.2),
                )
                if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                else 0.0
            )
            w_rcs_v82 = (
                max(
                    _smoothstep((v_rel_vb_lat - 0.12) / 0.18),
                    _smoothstep((r_rel_vb_lat - 1.40) / 0.45),
                )
                * (1.0 - w_tl_rcs_free)
                * (1.0 - w_big_tl_free)
            )
            rcs_xy_cap_v82 = (
                55_000.0 + 38_000.0 * w_rcs_v82 * (1.0 - _smoothstep((h_vref - 3.2) / 1.8))
                if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                else 55_000.0
            )
            eff_rcs_xy_lat = (
                min(self.vehicle.propulsion.rcs_torque_limit_nm, rcs_xy_cap_v82)
                if self.vehicle.use_v50_full_thermo_tvc
                else self.vehicle.propulsion.rcs_torque_limit_nm
            )
            lat_frac = 0.80 if self.vehicle.use_v50_full_thermo_tvc else 0.85
            if self._asds_mode_active and self.gnc_v2.use_block2_margin_hardening:
                om_err_deg = degrees(hypot(float(om_w[0] - om_d_w[0]), float(om_w[1] - om_d_w[1])))
                v_rel_vb = hypot(float(v_rel_xy[0]), float(v_rel_xy[1]))
                w_vh_keep = (
                    _smoothstep((v_rel_vb - 0.12) / 0.12)
                    if self.gnc_v2.use_v70_ground_vortex_ff
                    else _smoothstep((v_rel_vb - 0.22) / 0.16)
                )
                if self.gnc_v2.use_v82_zerohover_glide:
                    w_vh_keep = max(w_vh_keep, _smoothstep((r_rel_vb_lat - 1.45) / 0.45))
                om_lat_start = 0.12 if self.vehicle.use_v43_hoverslam_sep else 0.20
                om_lat_span = 0.22 if self.vehicle.use_v43_hoverslam_sep else 0.25
                om_lat_cut = 0.65 if self.vehicle.use_v43_hoverslam_sep else 0.50
                lat_base_asds = (
                    0.86
                    if self.gnc_v2.use_v82_zerohover_glide
                    else (0.82 if self.vehicle.use_v50_full_thermo_tvc else 0.85)
                )
                lat_frac = (
                    lat_base_asds
                    + (0.08 if self.gnc_v2.use_v82_zerohover_glide else 0.09) * w_vh_keep
                    - om_lat_cut
                    * (1.0 - 0.85 * w_vh_keep)
                    * (1.0 - _smoothstep((h_vref - 0.8) / 2.7))
                    * _smoothstep((om_err_deg - om_lat_start) / om_lat_span)
                )
                if self.gnc_v2.use_v82_zerohover_glide:
                    tilt_err_vb_deg = degrees(
                        hypot(float(vb_dir_xy[0]) - tilt_x, float(vb_dir_xy[1]) - tilt_y)
                    )
                    lat_frac *= (
                        (
                            1.0
                            - 0.45
                            * _smoothstep((tilt_err_vb_deg - 1.0) / 1.0)
                            * _smoothstep((h_vref - 1.6) / 1.0)
                        )
                        * (1.0 - 0.50 * w_tl_rcs_free)
                        * (1.0 - w_big_tl_free)
                    )
                    if h_vref < 1.5:
                        w_cr_guard = (
                            _smoothstep((om_err_deg - 0.28) / 0.16)
                            * (1.0 - _smoothstep((h_vref - 0.55) / 0.95))
                            * (1.0 - _smoothstep((v_rel_vb - 0.22) / 0.10))
                            * (1.0 - _smoothstep((r_rel_vb_lat - 1.55) / 0.40))
                        )
                        lat_frac = min(lat_frac, 0.86 - 0.45 * w_cr_guard)
            elif self.vehicle.use_v50_full_thermo_tvc and (not self._asds_mode_active):
                om_xy_vb_deg = degrees(
                    hypot(float(est.omega_body_rad_s[0]), float(est.omega_body_rad_s[1]))
                )
                v_rel_vb = hypot(float(v_rel_xy[0]), float(v_rel_xy[1]))
                w_vh_keep_r = _smoothstep((v_rel_vb - 0.18) / 0.16)
                w_vh_hi_r = _smoothstep((v_rel_vb - 0.32) / 0.14)
                w_om_cut_r = _smoothstep((om_xy_vb_deg - 0.14) / 0.18)
                w_low_h_r = 1.0 - _smoothstep((h_vref - 0.8) / 2.2)
                lat_frac *= max(
                    0.22,
                    1.0
                    - 0.72
                    * w_low_h_r
                    * (1.0 - 0.82 * w_vh_hi_r)
                    * max(w_om_cut_r, 0.75 * (1.0 - w_vh_keep_r)),
                )
                if self.gnc_v2.use_v82_zerohover_glide:
                    tilt_err_vb_r_deg = degrees(
                        hypot(float(vb_dir_xy[0]) - tilt_x, float(vb_dir_xy[1]) - tilt_y)
                    )
                    lat_frac *= (
                        1.0
                        - 0.45
                        * _smoothstep((tilt_err_vb_r_deg - 0.8) / 0.8)
                        * _smoothstep((h_vref - 1.2) / 1.0)
                    )
            lat_lim = lat_frac * vb_lat_scale * eff_rcs_xy_lat / lever
            f_center = fz_req * np.array([sin(tilt_x), sin(tilt_y)], dtype=np.float64)
            df = f_xy_req - f_center
            df_nrm = float(np.linalg.norm(df))
            if df_nrm > lat_lim and df_nrm > 1e-9:
                df *= lat_lim / df_nrm
            f_xy_req = f_center + df
            f_req_w = np.array([float(f_xy_req[0]), float(f_xy_req[1]), fz_req], dtype=np.float64)
            f_req_b = r_wb.T @ f_req_w
            f_req_nrm = max(float(np.linalg.norm(f_req_b)), 1.0)
            thrust_tilt_body_xy = (
                asin(max(-0.5, min(0.5, float(f_req_b[0]) / f_req_nrm))),
                asin(max(-0.5, min(0.5, float(f_req_b[1]) / f_req_nrm))),
            )
            dir_des = np.array([float(vb_dir_xy[0]), float(vb_dir_xy[1]), 1.0], dtype=np.float64)
        else:
            f_xy_mag = float(np.linalg.norm(f_xy_req))
            max_f_xy = fz_req * sin(max_tilt) / max(cos(max_tilt), 0.5)
            if f_xy_mag > max_f_xy and f_xy_mag > 1e-9:
                f_xy_req *= max_f_xy / f_xy_mag
            dir_thrust = np.array(
                [float(f_xy_req[0]), float(f_xy_req[1]), fz_req], dtype=np.float64
            )
            # Decouple 2-axis aerodynamic TVC gimbal trim so actual (body + gimbal) thrust aligns
            # with `dir_thrust` without crosswind static bias (3D port of DM100 2D guidance).
            r_dir = quat_to_rotmat(pointing_dir_to_quat_wxyz(dir_thrust))
            _, btau_dir, _, _, _, _, _ = compute_body_aero_3d(
                altitude_m=est.pos_enu_m[2],
                vel_enu_m_s=est.vel_enu_m_s,
                rot_wb=r_dir,
                omega_body_rad_s=(0.0, 0.0, 0.0),
                cg_station_m=cg,
                atmo_lut=self.forecast_atmo,
                wind_lut=self.forecast_wind,
                time_s=est.time_s,
                vehicle=self.vehicle,
                drag_scale=self.cached_drag_scale,
            )
            denom_gd = max(lever_trim * mass * a_t_sm, 1.0)
            lim_gd = 0.85 * sin(max_gim_rad)
            g_trim_x = asin(max(-lim_gd, min(lim_gd, float(btau_dir[1]) / denom_gd)))
            g_trim_y = asin(max(-lim_gd, min(lim_gd, -float(btau_dir[0]) / denom_gd)))
            # Rotate thrust direction back into body centerline frame (subtract gimbal offset)
            t_unit = dir_thrust / max(float(np.linalg.norm(dir_thrust)), 1e-9)
            tx_b = atan2(float(t_unit[0]), max(float(t_unit[2]), 0.1)) - g_trim_x
            ty_b = atan2(float(t_unit[1]), max(float(t_unit[2]), 0.1)) - g_trim_y
            b_tilt_mag = hypot(tx_b, ty_b)
            if b_tilt_mag > max_tilt and b_tilt_mag > 1e-12:
                sc_b = max_tilt / b_tilt_mag
                tx_b *= sc_b
                ty_b *= sc_b
            dir_des = np.array(
                [sin(tx_b), sin(ty_b) * cos(tx_b), cos(tx_b) * cos(ty_b)],
                dtype=np.float64,
            )

        f_mag = sqrt(float(f_xy_req[0]) ** 2 + float(f_xy_req[1]) ** 2 + fz_req * fz_req)
        if self.vehicle.use_v60_core_physics and active_engines > 0 and f_mag > 0.0:
            lo_i, hi_i = self.vehicle.propulsion.throttle_bounds(active_engines)
            t_lo_i, _ = compute_engine_thrust_3d(
                lo_i, p_pa, self.vehicle, active_engines=active_engines
            )
            t_hi_i, _ = compute_engine_thrust_3d(
                hi_i, p_pa, self.vehicle, active_engines=active_engines
            )
            if f_mag <= t_lo_i:
                throttle = lo_i
            elif f_mag >= t_hi_i:
                throttle = hi_i
            else:
                a_i, b_i = lo_i, hi_i
                for _ in range(20):
                    mid_i = 0.5 * (a_i + b_i)
                    t_mid_i, _ = compute_engine_thrust_3d(
                        mid_i, p_pa, self.vehicle, active_engines=active_engines
                    )
                    if t_mid_i < f_mag:
                        a_i = mid_i
                    else:
                        b_i = mid_i
                throttle = 0.5 * (a_i + b_i)
        else:
            throttle = self.vehicle.propulsion.quantize_throttle(
                f_mag / max(full_t, 1.0), active_engines
            )
        if (
            self.vehicle.use_v43_hoverslam_sep
            and self.landing_single_engine
            and (not vertical_body)
            and est.engine_throttle > 0.02
            and active_engines == 1
        ):
            gim_mag_deg = degrees(hypot(est.gimbal_rad[0], est.gimbal_rad[1]))
            w_gim = _smoothstep((gim_mag_deg - 0.35) / 0.75)
            max_up_dthr = 0.0068 + (1.0 - w_gim) * 0.025
            lo_1_cur = self.vehicle.propulsion.throttle_bounds(1)[0]
            if throttle > est.engine_throttle + max_up_dthr:
                throttle = self.vehicle.propulsion.quantize_throttle(
                    max(lo_1_cur, est.engine_throttle + max_up_dthr), active_engines
                )

        if self._asds_mode_active:
            vz_rel_td = est.vel_enu_m_s[2] - v_d[2]
            meco3 = self.landing_single_engine and h_vref <= 0.15 and vz_rel_td >= 0.20
        else:
            meco3 = self.landing_single_engine and h_vref <= 0.25 and est.vel_enu_m_s[2] >= 0.05
        if (
            meco3
            and (not self.gnc_v2.use_chopstick_catch)
            and self.gnc_v2.use_strapdown_mekf
            and est.radar_foot_height_m is not None
            and est.radar_foot_height_m > 0.15
        ):
            meco3 = False
        if meco3:
            throttle = 0.0
            active_engines = 0
            thrust_tilt_body_xy = None

        lit_thr = 0.5 * self.vehicle.propulsion.throttle_bounds(1)[0]
        d_ret_lb = self._retro_dir(self._air_vel(est))
        el_lb = est.time_s - (self.landing_started_s or est.time_s)
        any_eo_lb = self.fdir is not None and any(self.fdir.engine_failed)
        if (
            self.vehicle.use_v50_full_thermo_tvc
            and ((not self._asds_mode_active) or self.gnc_v2.use_v70_ground_vortex_ff)
            and (not self.landing_single_engine)
            and (not vertical_body)
            and (not meco3)
            and (not any_eo_lb)
            and active_engines == 3
            and el_lb < 0.45
            and est.engine_throttle < (0.220 if self.gnc_v2.use_v70_ground_vortex_ff else 0.185)
        ):
            _, _, rho_k_lb = self.forecast_atmo.at(est.pos_enu_m[2])
            q_k_lb = 0.5 * rho_k_lb * (
                float(est.vel_enu_m_s[0]) ** 2
                + float(est.vel_enu_m_s[1]) ** 2
                + float(est.vel_enu_m_s[2]) ** 2
            )
            kick_g_lb = (
                (
                    (4.55 + 0.30 * _smoothstep((q_k_lb - 8_500.0) / 1_500.0))
                    if self._asds_mode_active
                    else 4.85
                )
                if self.gnc_v2.use_v82_zerohover_glide
                else (4.10 if self.gnc_v2.use_v70_ground_vortex_ff else 3.90)
            )
            kick_cap = (
                (0.34 if self._asds_mode_active else 0.35)
                if self.gnc_v2.use_v82_zerohover_glide
                else (0.35 if self.gnc_v2.use_v70_ground_vortex_ff else 0.32)
            )
            kick_thr = min(kick_cap, (kick_g_lb * mass * 9.80665) / max(full_t, 1.0))
            throttle = max(
                throttle, self.vehicle.propulsion.quantize_throttle(kick_thr, active_engines)
            )
        if est.engine_throttle < lit_thr:
            q_des = pointing_dir_to_quat_wxyz(d_ret_lb)
        elif self.gnc_v2.use_structural_filter and el_lb < 0.90:
            # Smoothly blend out of retrograde over 0.55 s so 3-engine divert step does not
            # stack on top of the 0.15 s atmospheric ignition nozzle side-load pulse!
            b_ign_t0 = 0.35 if self.gnc_v2.use_v82_zerohover_glide else 0.20
            b_ign = _smoothstep((el_lb - b_ign_t0) / 0.55)
            d_u = dir_des / max(float(np.linalg.norm(dir_des)), 1e-9)
            q_des = pointing_dir_to_quat_wxyz((1.0 - b_ign) * d_ret_lb + b_ign * d_u)
        else:
            q_des = pointing_dir_to_quat_wxyz(dir_des)

        land_rate_lim = 9.0
        land_fb_rate_lim: float | None = None
        if vertical_body and degrees(tilt_angle_rad(est.quat_wxyz)) < (
            4.5 if (self._asds_mode_active or self.gnc_v2.use_v82_zerohover_glide) else 2.9
        ):
            if self._asds_mode_active:
                if self.gnc_v2.use_block2_margin_hardening:
                    land_rate_lim = 2.8 + 3.2 * _smoothstep((h_vref - 2.00) / 4.50)
                    v_fb_gain = 0.20 if self.gnc_v2.use_v82_zerohover_glide else 0.32
                    v_fb_h0 = 0.18 if self.gnc_v2.use_v82_zerohover_glide else 0.10
                    fb_amp_asds = 5.15 if self.gnc_v2.use_v82_zerohover_glide else 3.95
                    fb_h0_asds = 1.10 if self.gnc_v2.use_v82_zerohover_glide else 1.35
                    fb_sp_asds = 3.40 if self.gnc_v2.use_v82_zerohover_glide else 3.80
                    land_fb_rate_lim = (
                        (
                            0.05
                            + fb_amp_asds * _smoothstep((h_vref - fb_h0_asds) / fb_sp_asds)
                            + v_fb_gain
                            * _smoothstep((hypot(v_rel_xy[0], v_rel_xy[1]) - 0.16) / 0.18)
                            * _smoothstep((h_vref - v_fb_h0) / 0.50)
                        )
                        if self.vehicle.use_v50_full_thermo_tvc
                        else (0.05 + 3.95 * _smoothstep((h_vref - 2.00) / 4.50))
                    )
                    if self.vehicle.use_v50_full_thermo_tvc:
                        rel_tl_now = degrees(acos(max(-1.0, min(1.0, float(r_wb[:, 2] @ n_d)))))
                        if rel_tl_now > 2.25:
                            land_fb_rate_lim += (
                                0.32
                                * _smoothstep((rel_tl_now - 2.25) / 0.45)
                                * _smoothstep((h_vref - 0.35) / 0.50)
                            )
                        if rel_tl_now > 2.75:
                            land_fb_rate_lim += (
                                1.65
                                * _smoothstep((rel_tl_now - 2.75) / 0.75)
                                * _smoothstep((h_vref - 1.15) / 1.15)
                            )
                        if self.gnc_v2.use_v82_zerohover_glide and rel_tl_now > 2.35:
                            h_tl_lo = 0.45 if rel_tl_now > 2.65 else 0.50
                            h_tl_sp = 0.65 if rel_tl_now > 2.65 else 0.90
                            land_fb_rate_lim += (
                                3.00
                                * _smoothstep((rel_tl_now - 2.35) / 0.85)
                                * _smoothstep((h_vref - h_tl_lo) / h_tl_sp)
                            )
                    if self.gnc_v2.use_v82_zerohover_glide and h_vref > 0.22:
                        wt_rec_tp = max(0.92, _smoothstep((h_vref - 12.0) / 10.0))
                        dtx_wt = tilt_x - float(self._vb_wind_trim_xy[0]) * wt_rec_tp
                        dty_wt = tilt_y - float(self._vb_wind_trim_xy[1]) * wt_rec_tp
                        e_wt_rad = hypot(dtx_wt, dty_wt)
                        ax_rec = a_t_sm * tilt_x + max(
                            -2.2,
                            min(
                                2.2,
                                float(aero_f[0]) / mass
                                + float(self._land_bxy_smooth[0])
                                + float(a_cor[0]),
                            ),
                        )
                        ay_rec = a_t_sm * tilt_y + max(
                            -2.2,
                            min(
                                2.2,
                                float(aero_f[1]) / mass
                                + float(self._land_bxy_smooth[1])
                                + float(a_cor[1]),
                            ),
                        )
                        v_dot_a = float(v_rel_xy[0]) * ax_rec + float(v_rel_xy[1]) * ay_rec
                        v_rel_r = hypot(float(v_rel_xy[0]), float(v_rel_xy[1]))
                        v_dot_t_a = float(v_rel_xy[0]) * tilt_x + float(v_rel_xy[1]) * tilt_y
                        land_fb_rate_lim += (
                            1.65
                            * _smoothstep((v_dot_a - 0.03) / 0.12)
                            * _smoothstep((v_rel_r - 0.22) / 0.18)
                            * _smoothstep((h_vref - 0.25) / 0.55)
                            + 2.60
                            * _smoothstep((v_dot_t_a - 0.005) / 0.012)
                            * _smoothstep((v_rel_r - 0.22) / 0.16)
                            * _smoothstep((h_vref - 0.22) / 0.55)
                            + 1.10
                            * _smoothstep((e_wt_rad - radians(0.85)) / radians(0.75))
                            * _smoothstep((h_vref - 1.15) / 0.70)
                            + 1.70
                            * _smoothstep((e_wt_rad - radians(1.15)) / radians(0.70))
                            * _smoothstep((h_vref - 0.58) / 0.38)
                            * (1.0 - _smoothstep((h_vref - 1.45) / 0.50))
                            + 1.00
                            * _smoothstep((r_xy_now - 1.65) / 0.55)
                            * _smoothstep((h_vref - 1.15) / 0.70)
                        )
                else:
                    land_rate_lim = 2.2 + 3.8 * _smoothstep((h_vref - 2.00) / 4.50)
                    land_fb_rate_lim = 0.05 + 3.95 * _smoothstep((h_vref - 2.00) / 4.50)
            elif self.gnc_v2.use_structural_filter:
                # Clamp body rate smoothly down to 0.06 deg/s near touchdown so
                # touchdown angular rate stays well below 0.50 deg/s under Dryden gusts & slopes.
                land_rate_lim = (
                    0.06 + 5.94 * _smoothstep((h_vref - 0.72) / 3.10)
                    if self.gnc_v2.use_v82_zerohover_glide
                    else 0.06 + 5.94 * _smoothstep((h_vref - 2.00) / 4.50)
                )
                if self.gnc_v2.use_v82_zerohover_glide:
                    tl_rtls_vb = degrees(tilt_angle_rad(est.quat_wxyz))
                    tl_rec_floor = (
                        2.6
                        * _smoothstep((tl_rtls_vb - 2.20) / 1.00)
                        * _smoothstep((h_vref - 1.20) / 2.20)
                    )
                    v_rtls_vb = hypot(v_rel_xy[0], v_rel_xy[1])
                    v_rec_floor = (
                        0.16
                        * _smoothstep((v_rtls_vb - 0.22) / 0.18)
                        * _smoothstep((h_vref - 0.35) / 0.50)
                    )
                    ww_rtls_boost = 0.0
                    if h_vref > 0.25:
                        wt_fl_rec_r = 0.68 + 0.24 * max(
                            _smoothstep((v_rtls_vb - 0.18) / 0.25),
                            _smoothstep((r_xy_now - 0.85) / 0.65),
                        )
                        wt_rec_r = max(wt_fl_rec_r, _smoothstep((h_vref - 6.8) / 8.5))
                        dtx_wt_r = tilt_x - float(self._vb_wind_trim_xy[0]) * wt_rec_r
                        dty_wt_r = tilt_y - float(self._vb_wind_trim_xy[1]) * wt_rec_r
                        e_wt_rad_r = hypot(dtx_wt_r, dty_wt_r)
                        ax_rec_r = a_t_sm * dtx_wt_r
                        ay_rec_r = a_t_sm * dty_wt_r
                        v_dot_a_r = float(v_rel_xy[0]) * ax_rec_r + float(v_rel_xy[1]) * ay_rec_r
                        v_dot_t_r = float(v_rel_xy[0]) * tilt_x + float(v_rel_xy[1]) * tilt_y
                        ww_rtls_boost = (
                            1.35
                            * _smoothstep((v_dot_a_r - 0.03) / 0.12)
                            * _smoothstep((v_rtls_vb - 0.16) / 0.16)
                            * _smoothstep((h_vref - 0.25) / 0.55)
                            + 1.25
                            * _smoothstep((e_wt_rad_r - radians(0.60)) / radians(0.65))
                            * _smoothstep((h_vref - 0.35) / 0.60)
                            + 1.15
                            * _smoothstep((v_rtls_vb - 0.38) / 0.18)
                            * _smoothstep((h_vref - 0.40) / 0.50)
                            * (1.0 - _smoothstep((tl_rtls_vb - 2.35) / 0.55))
                            + 0.85
                            * _smoothstep((v_rtls_vb - 0.45) / 0.20)
                            * _smoothstep((h_vref - 0.35) / 0.45)
                            * (1.0 - _smoothstep((tl_rtls_vb - 2.35) / 0.55))
                            + 2.40
                            * _smoothstep((v_dot_t_r - 0.005) / 0.012)
                            * _smoothstep((v_rtls_vb - 0.24) / 0.16)
                            * _smoothstep((h_vref - 0.25) / 0.45)
                        )
                    land_rate_lim = max(land_rate_lim + ww_rtls_boost, tl_rec_floor, v_rec_floor)
                if self.gnc_v2.use_block2_margin_hardening and h_vref < (
                    7.5 if self.gnc_v2.use_v82_zerohover_glide else 7.0
                ):
                    land_fb_rate_lim = land_rate_lim
            else:
                land_rate_lim = 0.25 + 5.75 * _smoothstep((h_vref - 0.65) / 3.1)
        vb_blend_tau = (
            0.48 if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active) else 0.28
        )
        vb_blend = (
            _smoothstep((est.time_s - (self._vb_started_s or est.time_s)) / vb_blend_tau)
            if vertical_body
            else 1.0
        )
        vb_acc = (
            (1.95 + 0.20 * vb_blend + 0.20 * (1.0 - _smoothstep((h_vref - 2.0) / 1.5)))
            if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
            else (2.30 + 0.50 * vb_blend)
        )
        if vertical_body:
            land_acc_lim = vb_acc
        elif self.gnc_v2.use_structural_filter:
            ign_acc_ramp = _smoothstep((el_lb - 0.42) / 0.55)
            land_acc_lim = 0.85 + 1.95 * ign_acc_ramp * _smoothstep(
                (est.engine_throttle - lit_thr) / 0.030
            )
        else:
            land_acc_lim = 3.05

        pre_ign = (self._asds_mode_active or self.gnc_v2.use_structural_filter) and (
            est.engine_throttle < lit_thr
        )
        if pre_ign:
            land_acc_lim = min(
                land_acc_lim, 0.55 if self.gnc_v2.use_block2_margin_hardening else 0.65
            )
        rtls_hiq_ign = False
        el_ig_lim = (
            (1.15 if self._asds_mode_active else 1.00)
            if self.gnc_v2.use_v82_zerohover_glide
            else 0.45
        )
        if (
            (
                (self.vehicle.use_v50_full_thermo_tvc and (not self._asds_mode_active))
                or self.gnc_v2.use_v82_zerohover_glide
            )
            and (not vertical_body)
            and (el_lb < el_ig_lim)
        ):
            _, _, rho_ig = self.forecast_atmo.at(est.pos_enu_m[2])
            v2_ig = (
                float(est.vel_enu_m_s[0]) ** 2
                + float(est.vel_enu_m_s[1]) ** 2
                + float(est.vel_enu_m_s[2]) ** 2
            )
            q_lb_ig = 0.5 * rho_ig * v2_ig
            q_ig_thr = (
                6_000.0
                if self.gnc_v2.use_v82_zerohover_glide
                else (6_500.0 if self.gnc_v2.use_v70_ground_vortex_ff else 7_500.0)
            )
            if q_lb_ig > q_ig_thr:
                q_ig_w = _smoothstep((q_lb_ig - q_ig_thr) / 1_500.0)
                t_ig_w = (
                    (
                        (1.0 - _smoothstep((el_lb - 0.85) / 0.30))
                        if self._asds_mode_active
                        else (1.0 - _smoothstep((el_lb - 0.72) / 0.28))
                    )
                    if self.gnc_v2.use_v82_zerohover_glide
                    else (
                        (1.0 - _smoothstep((el_lb - 0.30) / 0.20))
                        if self.gnc_v2.use_v70_ground_vortex_ff
                        else (1.0 - _smoothstep((el_lb - 0.18) / 0.27))
                    )
                )
                ig_q_base = (
                    (0.14 if self._asds_mode_active else 0.16)
                    if self.gnc_v2.use_v82_zerohover_glide
                    else (0.35 if self.gnc_v2.use_v70_ground_vortex_ff else 0.55)
                )
                ig_q_cap = ig_q_base + (1.0 - q_ig_w * t_ig_w) * (2.80 - ig_q_base)
                land_acc_lim = min(land_acc_lim, ig_q_cap)
                rtls_hiq_ign = (
                    ((el_lb < (1.05 if self._asds_mode_active else 0.90)) and (q_lb_ig > 6_800.0))
                    if self.gnc_v2.use_v82_zerohover_glide
                    else (
                        ((el_lb < 0.45) and (q_lb_ig > 6_800.0))
                        if self.gnc_v2.use_v70_ground_vortex_ff
                        else ((el_lb < 0.35) and (q_lb_ig > 8_000.0))
                    )
                )
        if self.gnc_v2.use_v82_zerohover_glide and (not vertical_body):
            _, _, rho_lb_q = self.forecast_atmo.at(est.pos_enu_m[2])
            v2_lb_q = (
                float(est.vel_enu_m_s[0]) ** 2
                + float(est.vel_enu_m_s[1]) ** 2
                + float(est.vel_enu_m_s[2]) ** 2
            )
            q_lb_now = 0.5 * rho_lb_q * v2_lb_q
            if self._asds_mode_active and h_vref < 25.0:
                land_acc_lim = min(land_acc_lim, 2.15)
            if q_lb_now > 2_000.0:
                q_mid_cap = (
                    (
                        2.05
                        - 0.85 * _smoothstep((q_lb_now - 2_000.0) / 2_000.0)
                        - 0.45 * _smoothstep((q_lb_now - 6_500.0) / 2_500.0)
                    )
                    if self._asds_mode_active
                    else (2.45 - 0.95 * _smoothstep((q_lb_now - 2_200.0) / 2_200.0))
                )
                land_acc_lim = min(land_acc_lim, q_mid_cap)
            if self._se_started_s is not None and q_lb_now > 2_000.0:
                dt_se = est.time_s - self._se_started_s
                if 0.0 <= dt_se < 0.85:
                    se_cap = (
                        (0.85 + 1.55 * _smoothstep((dt_se - 0.35) / 0.55))
                        if self._asds_mode_active
                        else (1.10 + 1.70 * _smoothstep((dt_se - 0.30) / 0.55))
                    )
                    land_acc_lim = min(land_acc_lim, se_cap)
        if (
            self.vehicle.use_v43_hoverslam_sep
            and in_hover_capture
            and (not vertical_body)
            and self._hc_started_s is not None
        ):
            dt_hc_lb = est.time_s - self._hc_started_s
            if 0.0 <= dt_hc_lb < 0.30:
                hc_acc_cap = 2.15 + 0.65 * _smoothstep(dt_hc_lb / 0.30)
                land_acc_lim = min(land_acc_lim, hc_acc_cap)
        if (
            self.vehicle.use_v43_hoverslam_sep
            and (not vertical_body)
            and self.fdir is not None
            and self.fdir.engine_out_detected_time_s is not None
        ):
            dt_eo_lb = est.time_s - self.fdir.engine_out_detected_time_s
            if 0.0 <= dt_eo_lb < 2.6:
                eo_acc_cap = 1.85 + 0.95 * _smoothstep((dt_eo_lb - 1.6) / 1.0)
                land_acc_lim = min(land_acc_lim, eo_acc_cap)

        om_ff_b = (0.0, 0.0, 0.0)
        if self._asds_mode_active and vertical_body:
            w_om_ff = (
                _smoothstep((3.5 - h_vref) / 2.2)
                if self.gnc_v2.use_v82_zerohover_glide
                else (
                    _smoothstep((10.0 - h_vref) / 6.0)
                    if self.vehicle.use_v50_full_thermo_tvc
                    else _smoothstep((26.0 - h_vref) / 14.0)
                )
            )
            om_d_use = np.asarray(om_d_w, dtype=np.float64).copy()
            if self.gnc_v2.use_v82_zerohover_glide and h_vref > 0.55:
                e_tx_om = float(vb_dir_xy[0]) - tilt_x
                e_ty_om = float(vb_dir_xy[1]) - tilt_y
                zdn_om = float(
                    r_wb[0, 2] * n_d[0] + r_wb[1, 2] * n_d[1] + r_wb[2, 2] * n_d[2]
                )
                rel_tl_om = degrees(acos(max(-1.0, min(1.0, zdn_om))))
                e_wt_om = hypot(
                    tilt_x - float(self._vb_wind_trim_xy[0]) * 0.92,
                    tilt_y - float(self._vb_wind_trim_xy[1]) * 0.92,
                )
                h_opp_w = max(
                    _smoothstep((h_vref - 0.75) / 0.85),
                    0.55
                    * _smoothstep((rel_tl_om - 2.65) / 0.35)
                    * _smoothstep((h_vref - 0.55) / 0.45),
                    0.85
                    * _smoothstep((e_wt_om - radians(1.15)) / radians(0.70))
                    * _smoothstep((h_vref - 0.55) / 0.35)
                    * (1.0 - _smoothstep((h_vref - 1.45) / 0.50)),
                )
                if h_opp_w > 1e-6:
                    if (-float(om_d_use[0])) * e_ty_om < 0.0:
                        om_d_use[0] *= 1.0 - h_opp_w * _smoothstep(
                            (abs(e_ty_om) - radians(0.30)) / radians(0.50)
                        )
                    if float(om_d_use[1]) * e_tx_om < 0.0:
                        om_d_use[1] *= 1.0 - h_opp_w * _smoothstep(
                            (abs(e_tx_om) - radians(0.30)) / radians(0.50)
                        )
            om_dk_b = r_wb.T @ om_d_use
            om_ff_lim = radians(2.35 if self.gnc_v2.use_block2_margin_hardening else 1.18)
            om_ff_b = (
                max(-om_ff_lim, min(om_ff_lim, float(om_dk_b[0]) * w_om_ff)),
                max(-om_ff_lim, min(om_ff_lim, float(om_dk_b[1]) * w_om_ff)),
                max(-om_ff_lim, min(om_ff_lim, float(om_dk_b[2]) * w_om_ff))
                if self.gnc_v2.use_block2_margin_hardening
                else 0.0,
            )
        has_fj_land = self.fdir is not None and any(self.fdir.fin_jammed)
        fin_ho_thr = 0.215 if self.gnc_v2.use_v82_zerohover_glide else 0.18
        fin_ho_el_max = 8.0 if self.gnc_v2.use_v82_zerohover_glide else 1.8
        block2_fin_handoff = (
            (not self.landing_single_engine)
            and (el_lb < fin_ho_el_max)
            and (
                (est.engine_throttle < fin_ho_thr)
                or (
                    self.vehicle.use_v50_full_thermo_tvc
                    and (not self._asds_mode_active)
                    and (el_lb < (0.55 if self.gnc_v2.use_v82_zerohover_glide else 0.85))
                )
                or (
                    self.gnc_v2.use_v82_zerohover_glide
                    and self._asds_mode_active
                    and rtls_hiq_ign
                    and (el_lb < 0.65)
                )
            )
        )
        block2_1eng_fin_trim = (
            self.landing_single_engine
            and (not vertical_body)
            and (
                (not self.gnc_v2.use_v65_smooth_gnc)
                or h_vref > (1_200.0 if self.gnc_v2.use_v82_zerohover_glide else 650.0)
            )
        )
        ign_roll_guard = (
            self.gnc_v2.use_block2_margin_hardening
            and (not vertical_body)
            and (not has_fj_land)
            and (
                ((not self.landing_single_engine) and (el_lb <= 0.45))
                or (
                    self.gnc_v2.use_v82_zerohover_glide
                    and rtls_hiq_ign
                    and (el_lb <= (0.95 if self._asds_mode_active else 0.65))
                )
            )
        )
        vb_roll_rate_lim: float | None = None
        if self.gnc_v2.use_structural_filter and vertical_body:
            vb_roll_lim = land_fb_rate_lim if land_fb_rate_lim is not None else land_rate_lim
            if self.gnc_v2.use_block2_margin_hardening and (not self._asds_mode_active):
                roll_abs_vb = abs(degrees(roll_angle_rad(est.quat_wxyz)))
                roll_emer_vb = _smoothstep((roll_abs_vb - 2.2) / 1.4) * _smoothstep(
                    (h_vref - 0.8) / 1.4
                )
                vb_roll_lim = max(vb_roll_lim, 3.0 * roll_emer_vb)
            vb_roll_rate_lim = min(s.roll_rate_limit_deg_s, vb_roll_lim)
        rcs_db_raw_lb = (
            25_000.0
            if (
                self.gnc_v2.use_v82_zerohover_glide
                and rtls_hiq_ign
                and (block2_fin_handoff or el_lb < 0.65)
                and (not has_fj_land)
                and (el_lb < 0.85)
            )
            else (
                5_000.0
                if (pre_ign or (self.gnc_v2.use_block2_margin_hardening and block2_fin_handoff))
                else 0.0
            )
        )
        if self.gnc_v2.use_v65_smooth_gnc:
            if rcs_db_raw_lb > self._land_rcs_db_filt:
                self._land_rcs_db_filt = rcs_db_raw_lb
            else:
                a_db = 1.0 - exp(-s.control_dt_s / 0.14)
                self._land_rcs_db_filt += a_db * (rcs_db_raw_lb - self._land_rcs_db_filt)
                if self._land_rcs_db_filt < 25.0:
                    self._land_rcs_db_filt = 0.0
            rcs_db_eff_lb = self._land_rcs_db_filt
        else:
            rcs_db_eff_lb = rcs_db_raw_lb
        land_roll_acc_lim: float | None = None
        if (
            self.gnc_v2.use_v82_zerohover_glide
            and self._asds_mode_active
            and (not has_fj_land)
        ):
            roll_abs_lb = abs(degrees(roll_angle_rad(est.quat_wxyz)))
            land_roll_acc_lim = 1.65 + 0.75 * _smoothstep((roll_abs_lb - 2.2) / 1.0)
        gim, rcs, fins = self._attitude_allocate_3d(
            est,
            q_des,
            throttle,
            rate_limit_deg_s=land_rate_lim,
            fb_rate_limit_deg_s=land_fb_rate_lim,
            roll_rate_limit_deg_s=vb_roll_rate_lim,
            accel_limit_deg_s2=land_acc_lim,
            roll_accel_limit_deg_s2=land_roll_acc_lim,
            allow_fin=(
                (
                    (block2_fin_handoff or block2_1eng_fin_trim or has_fj_land)
                    and est.fin_extension >= 0.05
                )
                if self.gnc_v2.use_block2_margin_hardening
                else (est.fin_extension >= 0.05 and h > 300.0)
            ),
            thrust_tilt_cmd_body_xy=thrust_tilt_body_xy,
            high_q_guard=(pre_ign or rtls_hiq_ign),
            rcs_deadband_nm=rcs_db_eff_lb,
            accel_guard_deg_s2=land_acc_lim,
            use_xy_torque_bias=(
                (self.gnc_v2.use_block2_margin_hardening or (not pre_ign))
                and ((not vertical_body) or self.gnc_v2.use_structural_filter)
            ),
            engine_mask_7=land_mask_7,
            target_omega_body_rad_s=om_ff_b,
            ign_roll_guard=ign_roll_guard,
            force_passive_fins=(
                self.gnc_v2.use_v70_ground_vortex_ff
                and (vertical_body or (self.landing_single_engine and h_vref < 35.0))
            ),
            vb_gimbal_max_step_deg=(
                (0.18 + 0.82 * _smoothstep((h_vref - 0.9) / 2.1))
                if (
                    self.vehicle.use_v50_full_thermo_tvc
                    and vertical_body
                    and (not self._asds_mode_active)
                )
                else (
                    0.65
                    if (
                        (not self.gnc_v2.use_v82_zerohover_glide)
                        and self.vehicle.use_v50_full_thermo_tvc
                        and self.landing_single_engine
                        and (not vertical_body)
                        and (not self._asds_mode_active)
                        and (not has_fj_land)
                        and (self.fdir is None or self.fdir.engine_out_detected_time_s is None)
                        and h_vref < 150.0
                    )
                    else None
                )
            ),
            extra_bg_torque_body_nm=tau_vort_ff_b,
        )
        if est.engine_throttle < lit_thr:
            gim = (0.0, 0.0)

        mpc_used = self.online_mpc is not None and self.online_mpc.total_valid_solves > 0
        mpc_ms = self.online_mpc.max_solve_ms if self.online_mpc is not None else 0.0
        self.last_diag = GuidanceDiagnostics3D(
            phase="landing_burn",
            tilt_target_deg=degrees(tilt_angle_rad(q_des)),
            roll_deg=degrees(roll_angle_rad(est.quat_wxyz)),
            socp_solver_used=(
                mpc_used or (self.socp_solution is not None and self.socp_solution.feasible)
            ),
            socp_solver_status=(
                "mpc_optimal"
                if mpc_used
                else (self.socp_solution.status if self.socp_solution is not None else "unused")
            ),
            socp_solve_ms=(
                mpc_ms
                if mpc_used
                else (self.socp_solution.solve_ms if self.socp_solution is not None else 0.0)
            ),
            extra={
                "active_engines": active_engines,
                "vertical_body": vertical_body,
                "mpc_solves": self.online_mpc.total_solves if self.online_mpc is not None else 0,
                "mpc_valid_solves": (
                    self.online_mpc.total_valid_solves if self.online_mpc is not None else 0
                ),
                "mpc_converged_solves": (
                    getattr(self.online_mpc, "total_converged_solves", 0)
                    if self.online_mpc is not None
                    else 0
                ),
                "mpc_max_iter": (
                    self.online_mpc.max_iterations if self.online_mpc is not None else 0
                ),
            },
        )
        if self.gnc_v2.use_v82_zerohover_glide:
            t_go_kin = 2.0 * max(h_vref, 0.0) / max(vz_down + v_td, 1.0)
            if (
                mpc_ref is not None
                and self.online_mpc is not None
                and self.online_mpc.last_valid_solution is not None
            ):
                sol_l = self.online_mpc.last_valid_solution
                t_go_td = max(0.0, sol_l.flight_time_s - (est.time_s - sol_l.plan_start_s))
            else:
                t_go_td = t_go_kin
            if (h_vref <= 40.0) or (h_vref <= 135.0 and t_go_td <= 5.6):
                self._gear_deploy_latched = True
            deploy_gear_cmd = (not self.gnc_v2.use_chopstick_catch) and self._gear_deploy_latched
        elif self.vehicle.use_v43_hoverslam_sep:
            t_go_gear = 2.0 * max(h, 0.0) / max(vz_down + v_td, 1.0)
            t_need_gear = self.vehicle.landing_gear.deployment_time_s + (
                2.3 if self._asds_mode_active else 1.9
            )
            h_floor_gear = (
                (56.0 if self._asds_mode_active else 52.0)
                if self.gnc_v2.use_v70_ground_vortex_ff
                else (46.0 if self._asds_mode_active else 36.0)
            )
            if (h <= h_floor_gear) or (h <= 150.0 and t_go_gear <= t_need_gear):
                self._gear_deploy_latched = True
            deploy_gear_cmd = (not self.gnc_v2.use_chopstick_catch) and self._gear_deploy_latched
        else:
            deploy_gear_cmd = (not self.gnc_v2.use_chopstick_catch) and (
                h <= s.gear_deploy_height_m
            )
        if deploy_gear_cmd and self._gear_deploy_start_s is None:
            self._gear_deploy_start_s = float(est.time_s)
        return ActuatorCommand3D(
            throttle_cmd=throttle,
            active_engines=active_engines,
            gimbal_rad=gim,
            rcs_torque_nm=rcs,
            fin_deflection_rad=fins,
            deploy_fins=self.gnc_v2.use_block2_margin_hardening,
            deploy_gear=deploy_gear_cmd,
            phase="landing_burn",
            engine_mask_7=(
                (False, False, False, False, False, False, False) if meco3 else land_mask_7
            ),
            mission_mode=self._effective_mission_mode(),
            fdir_state=(
                self._fdir_status.fdir_state if self._fdir_status is not None else "NOMINAL"
            ),
        )

    def step(self, telemetry: TelemetryPacket3D) -> ActuatorCommand3D:
        """Execute one strictly causal 50 Hz 6DOF GNC cycle."""
        self._last_step_mpc_solved = False
        self._last_step_mpc_solve_ms = 0.0
        self._last_step_mpc_traj_enu = None
        self._last_diff_thr_7 = None
        self._inner_state = None
        # Cleanly reset MEKF linear bias across stage-separation COM shift
        if self._was_upper_attached and not telemetry.upper_attached:
            if self.vehicle.use_v60_core_physics:
                # L15.1: Never teleport MEKF to raw packet pos during GPS blackout/drop
                # or between 5 Hz GPS updates (when gps_pos_enu_m/gps_vel_enu_m_s are None).
                if (
                    telemetry.gps_valid
                    and (not telemetry.packet_dropped)
                    and telemetry.gps_pos_enu_m is not None
                    and telemetry.gps_vel_enu_m_s is not None
                ):
                    self.estimator.reset_for_separation(
                        np.asarray(telemetry.gps_pos_enu_m, dtype=np.float64),
                        np.asarray(telemetry.gps_vel_enu_m_s, dtype=np.float64),
                        time_s=telemetry.time_s,
                    )
                else:
                    self.estimator.reset_for_separation(
                        self.estimator.p.copy(),
                        self.estimator.v.copy(),
                        time_s=telemetry.time_s,
                    )
            else:
                self.estimator.reset_for_separation(
                    np.asarray(telemetry.pos_enu_m, dtype=np.float64),
                    np.asarray(telemetry.vel_enu_m_s, dtype=np.float64),
                    time_s=telemetry.time_s,
                )
            self._was_upper_attached = False
            if self.gnc_v2.use_asds_landing and (not self._asds_mode_selected):
                self._asds_mode_selected = True
                if self.gnc_v2.asds_auto_select:
                    if self.gnc_v2.use_v65_autonomy_fdir:
                        eo_sep = self.fdir is not None and any(self.fdir.engine_failed)
                        min_rtls_p = self.gnc_v2.asds_rtls_min_prop_kg + (
                            1_200.0 if eo_sep else 0.0
                        )
                        v_h_sep = hypot(float(self.estimator.v[0]), float(self.estimator.v[1]))
                        r_h_sep = hypot(float(self.estimator.p[0]), float(self.estimator.p[1]))
                        m_sep = (
                            self.vehicle.booster_dry_mass_kg
                            + max(float(telemetry.main_propellant_kg), 0.0)
                            + max(float(telemetry.rcs_propellant_kg), 0.0)
                        )
                        ve_vac = (self.vehicle.propulsion.sea_level_isp_s + 22.0) * G0
                        dv_bb_req = v_h_sep + r_h_sep / 240.0
                        m_bb_est = m_sep * (1.0 - exp(-dv_bb_req / max(ve_vac, 100.0)))
                        m_post_bb = float(telemetry.main_propellant_kg) - m_bb_est
                        if telemetry.main_propellant_kg < min_rtls_p or m_post_bb < 5_200.0:
                            self._asds_mode_active = True
                            self.rtls_to_asds_divert = True
                            if (
                                self.fdir is not None
                                and self.fdir.mission_mode != "DOWNRANGE_SPLASHDOWN_ABORT"
                            ):
                                self.fdir.mission_mode = "ASDS"
                        else:
                            self._asds_mode_active = False
                    else:
                        self._asds_mode_active = (
                            telemetry.main_propellant_kg < self.gnc_v2.asds_rtls_min_prop_kg
                        )
                else:
                    self._asds_mode_active = True

        est = self.estimator.observe(telemetry)

        # v2.3.0 strictly causal ASDS wave predictor ingestion from RF barge datalink
        if (
            self.wave_predictor is not None
            and telemetry.deck_datalink_valid
            and (not telemetry.packet_dropped)
        ):
            self.wave_predictor.observe(
                telemetry.deck_datalink_time_s,
                telemetry.deck_pos_enu_m,
                telemetry.deck_vel_enu_m_s,
                telemetry.deck_quat_wxyz,
                telemetry.deck_omega_world_rad_s,
            )
            self._has_last_deck_om = True
            self._last_deck_om_t_s = float(telemetry.deck_datalink_time_s)
            self._last_deck_om_w = (
                float(telemetry.deck_omega_world_rad_s[0]),
                float(telemetry.deck_omega_world_rad_s[1]),
                float(telemetry.deck_omega_world_rad_s[2]),
            )
            self._last_deck_pos_enu = (
                float(telemetry.deck_pos_enu_m[0]),
                float(telemetry.deck_pos_enu_m[1]),
                float(telemetry.deck_pos_enu_m[2]),
            )
            self._last_deck_vel_enu = (
                float(telemetry.deck_vel_enu_m_s[0]),
                float(telemetry.deck_vel_enu_m_s[1]),
                float(telemetry.deck_vel_enu_m_s[2]),
            )

        # M3 Strictly Causal FDIR update (Engine-Out & Grid-Fin Jam)
        if self.fdir is not None:
            mass_f = self._nominal_mass(est)
            _, _, rho_f = self.forecast_atmo.at(est.pos_enu_m[2])
            v_air_f = self._air_vel(est)
            q_f = 0.5 * rho_f * float(np.dot(v_air_f, v_air_f))
            self._fdir_status = self.fdir.update(
                pkt=telemetry,
                q_pa=q_f,
                vel_enu_m_s=est.vel_enu_m_s,
                pos_enu_m=est.pos_enu_m,
                accel_dist_world_m_s2=est.accel_bias_world_m_s2,
                torque_bias_body_nm=est.torque_bias_body_nm,
                mass_kg=mass_f,
                est_omega_body_rad_s=est.omega_body_rad_s,
            )
            if (
                self.vehicle.use_v60_core_physics
                and self.gnc_v2.use_asds_landing
                and self.fdir.mission_mode == "ASDS"
            ):
                self._asds_mode_active = True
                self._asds_mode_selected = True
                if self.gnc_v2.use_v65_autonomy_fdir and self.gnc_v2.asds_auto_select:
                    self.rtls_to_asds_divert = True
            eo_cnt = sum(1 for f in self.fdir.engine_failed if f)
            if eo_cnt > self._prev_eo_count:
                # Reset stale pre-isolation asymmetric disturbance torque bias & Matched-DOB SOS
                # state immediately upon symmetric engine reconfiguration (no pitch rebound!).
                self.estimator.reset_torque_bias_on_reconfig(upper_attached=est.upper_attached)
                est = replace(est, torque_bias_body_nm=(0.0, 0.0, est.torque_bias_body_nm[2]))
                self._prev_eo_count = eo_cnt
            fj_cnt = sum(1 for f in self.fdir.fin_jammed if f)
            if self.vehicle.use_v60_core_physics:
                if fj_cnt > self._prev_fj_count:
                    # L10.2: Reset roll DOB once without freezing pitch/yaw DOB!
                    self.estimator.reset_torque_bias_on_reconfig(
                        upper_attached=est.upper_attached, reset_roll=True
                    )
                    est = replace(
                        est,
                        torque_bias_body_nm=(
                            est.torque_bias_body_nm[0],
                            est.torque_bias_body_nm[1],
                            0.0,
                        ),
                    )
                    self._prev_fj_count = fj_cnt
                elif (
                    fj_cnt > 0
                    and self.fdir.fin_jam_detected_time_s is not None
                    and (est.time_s - self.fdir.fin_jam_detected_time_s) <= 0.75
                ):
                    damp_r = exp(-self.settings.control_dt_s / 0.15)
                    self.estimator.damp_roll_torque_bias(damp_r)
                    est = replace(
                        est,
                        torque_bias_body_nm=(
                            est.torque_bias_body_nm[0],
                            est.torque_bias_body_nm[1],
                            est.torque_bias_body_nm[2] * damp_r,
                        ),
                    )
            elif fj_cnt > self._prev_fj_count or (
                fj_cnt > 0
                and self.fdir.fin_jam_detected_time_s is not None
                and (est.time_s - self.fdir.fin_jam_detected_time_s) <= 0.75
            ):
                # Keep Roll DOB clean across the 0.75 s Fin-Jam runaway & healthy-fin slew
                # so resolver lag never charges wrong-sign roll bias into post-slew recovery!
                self.estimator.reset_torque_bias_on_reconfig(
                    upper_attached=est.upper_attached, reset_roll=True
                )
                est = replace(
                    est,
                    torque_bias_body_nm=(
                        est.torque_bias_body_nm[0],
                        est.torque_bias_body_nm[1],
                        0.0,
                    ),
                )
                self._prev_fj_count = fj_cnt

        def _finish(cmd_out: ActuatorCommand3D) -> ActuatorCommand3D:
            if (
                self.gnc_v2.use_v65_allocator
                and self._last_diff_thr_7 is not None
                and cmd_out.engine_throttles_7 is None
                and cmd_out.throttle_cmd > 1e-3
            ):
                cmd_out = replace(cmd_out, engine_throttles_7=self._last_diff_thr_7)
            self.last_diag.extra["sensor_health_mask"] = int(self.estimator.sensor_health_mask)
            self.last_diag.extra["rtls_to_asds_divert"] = bool(self.rtls_to_asds_divert)
            self.last_diag.extra["wave_off_divert"] = bool(self.wave_off_divert)
            self.last_diag.extra["wave_off_time_s"] = self.wave_off_time_s
            self.estimator.record_command(est.time_s, cmd_out)
            if self.fdir is not None:
                self.fdir.record_command(cmd_out)
            if self.gnc_v2.use_structural_filter:
                if est.fin_extension < 0.05:
                    self._fin_model_rad = [0.0, 0.0, 0.0, 0.0]
                    self._fin_cmd_queue.clear()
                else:
                    self._fin_cmd_queue.append(cmd_out.fin_deflection_rad)
                    if len(self._fin_cmd_queue) > self.sensor_config.action_delay_steps:
                        u_exec = self._fin_cmd_queue.popleft()
                    else:
                        u_exec = (0.0, 0.0, 0.0, 0.0)
                    dt_f = self.settings.control_dt_s
                    f_tau = self.vehicle.fins.actuator_time_constant_s
                    f_rate = radians(self.vehicle.fins.deflection_rate_deg_s)
                    f_lim = radians(self.vehicle.fins.deflection_limit_deg)
                    if self.fdir is not None and any(self.fdir.fin_jammed):
                        dt_sub = 0.5 * dt_f
                        a_sub = 1.0 - exp(-dt_sub / f_tau)
                        max_sub = f_rate * dt_sub
                        for j in range(4):
                            v_m = self._fin_model_rad[j]
                            for _ in range(2):
                                df = max(-max_sub, min(max_sub, (u_exec[j] - v_m) * a_sub))
                                v_m = max(-f_lim, min(f_lim, v_m + df))
                            self._fin_model_rad[j] = v_m
                    else:
                        a_f = 1.0 - exp(-dt_f / f_tau)
                        max_df = f_rate * dt_f
                        for j in range(4):
                            df = max(
                                -max_df, min(max_df, (u_exec[j] - self._fin_model_rad[j]) * a_f)
                            )
                            self._fin_model_rad[j] = max(
                                -f_lim, min(f_lim, self._fin_model_rad[j] + df)
                            )
            return cmd_out

        m_mode = self._effective_mission_mode()
        f_state = self._fdir_status.fdir_state if self._fdir_status is not None else "NOMINAL"

        # Phase 8: Touchdown Settle (immediate MECO + 5 s 4-leg upright settle)
        if est.touchdown_detected:
            self.phase = "touchdown_settle"
            if self._td_started_s is None:
                self._td_started_s = est.time_s
            # In v2 sloped-pad / ASDS landings, brief cold-gas nitrogen RCS rate damping during the
            # first 3.5 s after MECO (strictly 0.0 during final 1.5 s passive standing check; main
            # engine 100% OFF!) damps deck-relative leg rocking (Falcon 9 ASDS standard practice).
            td_rcs = (0.0, 0.0, 0.0)
            dt_td = est.time_s - self._td_started_s
            td_rcs_dur = 4.98 if self._asds_mode_active else 3.50
            if self.gnc_v2.use_online_mpc and dt_td <= td_rcs_dur and est.rcs_propellant_kg > 0.0:
                fade_end = (
                    (1.0 - _smoothstep((dt_td - 4.90) / 0.08))
                    if self._asds_mode_active
                    else (1.0 - _smoothstep((dt_td - (td_rcs_dur - 0.25)) / 0.25))
                )
                ramp_freeze = _smoothstep((dt_td - 1.85) / 0.55)
                err_att_x = 0.0
                err_att_y = 0.0
                if self._asds_mode_active:
                    # Damp deck-relative angular rate so RCS never fights the pitching/rolling deck!
                    pred_td = self._current_deck_pred(est.time_s)
                    r_wb_td = quat_to_rotmat(est.quat_wxyz)
                    om_deck_b = r_wb_td.T @ np.asarray(pred_td.omega_world_rad_s, dtype=np.float64)
                    om_rel_x = float(est.omega_body_rad_s[0]) - float(om_deck_b[0])
                    om_rel_y = float(est.omega_body_rad_s[1]) - float(om_deck_b[1])
                    q_deck_n = pointing_dir_to_quat_wxyz(
                        np.asarray(pred_td.normal_enu, dtype=np.float64)
                    )
                    dq_td = quat_multiply_wxyz(quat_conjugate_wxyz(est.quat_wxyz), q_deck_n)
                    if dq_td[0] < 0.0:
                        dq_td = -dq_td
                    err_att_x = 2.0 * float(dq_td[1])
                    err_att_y = 2.0 * float(dq_td[2])
                    tilt_td_deg = degrees(
                        2.0 * atan2(hypot(float(dq_td[1]), float(dq_td[2])), abs(float(dq_td[0])))
                    )
                else:
                    om_rel_x = float(est.omega_body_rad_s[0])
                    om_rel_y = float(est.omega_body_rad_s[1])
                    tilt_td_deg = degrees(tilt_angle_rad(est.quat_wxyz))
                om_xy_deg_s = degrees(hypot(om_rel_x, om_rel_y))
                w_guard = max(
                    ramp_freeze,
                    _smoothstep((om_xy_deg_s - 0.85) / 0.75),
                    _smoothstep((tilt_td_deg - 3.30) / 0.70),
                )
                k_td_damp = (850_000.0 + 1_350_000.0 * w_guard) * fade_end
                k_td_att = (550_000.0 * fade_end) if self._asds_mode_active else 0.0
                td_cap_xy = (
                    min(38_000.0, self.vehicle.propulsion.rcs_torque_limit_nm)
                    if self.vehicle.use_v50_full_thermo_tvc
                    else min(
                        45_000.0 + 50_000.0 * w_guard, self.vehicle.propulsion.rcs_torque_limit_nm
                    )
                )
                td_lim = td_cap_xy * fade_end
                td_rcs = (
                    max(-td_lim, min(td_lim, -k_td_damp * om_rel_x + k_td_att * err_att_x)),
                    max(-td_lim, min(td_lim, -k_td_damp * om_rel_y + k_td_att * err_att_y)),
                    0.0,
                )
            cmd = ActuatorCommand3D(
                throttle_cmd=0.0,
                active_engines=0,
                gimbal_rad=(0.0, 0.0),
                rcs_torque_nm=td_rcs,
                fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
                deploy_fins=True,
                deploy_gear=not self.gnc_v2.use_chopstick_catch,
                phase="touchdown_settle",
                mission_mode=m_mode,
                fdir_state=f_state,
            )
            mpc_used = self.online_mpc is not None and self.online_mpc.total_valid_solves > 0
            mpc_ms = self.online_mpc.max_solve_ms if self.online_mpc is not None else 0.0
            self.last_diag = GuidanceDiagnostics3D(
                phase="touchdown_settle",
                roll_deg=degrees(roll_angle_rad(est.quat_wxyz)),
                socp_solver_used=(
                    mpc_used or (self.socp_solution is not None and self.socp_solution.feasible)
                ),
                socp_solver_status=(
                    "mpc_optimal"
                    if mpc_used
                    else (self.socp_solution.status if self.socp_solution is not None else "unused")
                ),
                socp_solve_ms=(
                    mpc_ms
                    if mpc_used
                    else (self.socp_solution.solve_ms if self.socp_solution is not None else 0.0)
                ),
                extra={
                    "mpc_solves": self.online_mpc.total_solves
                    if self.online_mpc is not None
                    else 0,
                    "mpc_valid_solves": (
                        self.online_mpc.total_valid_solves if self.online_mpc is not None else 0
                    ),
                    "mpc_converged_solves": (
                        getattr(self.online_mpc, "total_converged_solves", 0)
                        if self.online_mpc is not None
                        else 0
                    ),
                    "mpc_max_iter": (
                        self.online_mpc.max_iterations if self.online_mpc is not None else 0
                    ),
                },
            )
            return _finish(cmd)

        # Phase 1: Hold-Down Health Check / Pad Abort & Powered Ascent
        if est.upper_attached:
            self.phase = "ascent"
            if self.gnc_v2.use_hold_down_sequencer:
                if self._pad_abort_latched or telemetry.hold_down_clamped:
                    if (
                        (not self._pad_abort_latched)
                        and telemetry.engine_chamber_pressure_ratio_7 is not None
                        and 0.65 <= est.time_s < self.gnc_v2.hold_down_duration_s - 0.02
                    ):
                        any_low_pc = any(
                            p_c < 0.72 for p_c in telemetry.engine_chamber_pressure_ratio_7
                        )
                        if any_low_pc:
                            self._hold_down_anom_count += 1
                            if self._hold_down_anom_count >= 3:
                                self._pad_abort_latched = True
                        else:
                            self._hold_down_anom_count = 0
                    if self._pad_abort_latched:
                        hd_cmd = ActuatorCommand3D(
                            throttle_cmd=0.0,
                            active_engines=0,
                            phase="ascent",
                            mission_mode=m_mode,
                            fdir_state=f_state,
                            release_hold_down=False,
                            pad_abort_commanded=True,
                        )
                    else:
                        hd_cmd = ActuatorCommand3D(
                            throttle_cmd=(
                                0.35 + 0.65 * _smoothstep(est.time_s / 0.40)
                                if self.gnc_v2.use_v65_smooth_gnc
                                else 1.0
                            ),
                            active_engines=7,
                            phase="ascent",
                            engine_mask_7=(True, True, True, True, True, True, True),
                            mission_mode=m_mode,
                            fdir_state=f_state,
                            release_hold_down=(
                                est.time_s >= self.gnc_v2.hold_down_duration_s - 0.01
                            ),
                            pad_abort_commanded=False,
                        )
                    self.last_diag = GuidanceDiagnostics3D(
                        phase="ascent",
                        roll_deg=degrees(roll_angle_rad(est.quat_wxyz)),
                    )
                    return _finish(hd_cmd)
                if self._liftoff_time_s is None:
                    self._liftoff_time_s = est.time_s
            cmd = self._ascent_guidance(est)
            return _finish(cmd)

        s = self.settings
        mass = self._nominal_mass(est)
        mp = self._mass_props(mass, est.gear_extension, False, est.rcs_propellant_kg)
        cg = mp.cg_station_m
        z_surf = self._current_deck_pred(est.time_s).pos_enu_m[2] if self._asds_mode_active else 0.0
        h = self._foot_height_m(est, cg) - z_surf
        r_wb = quat_to_rotmat(est.quat_wxyz)
        _, _, q_pa, _, _, _, _ = compute_body_aero_3d(
            altitude_m=est.pos_enu_m[2],
            vel_enu_m_s=est.vel_enu_m_s,
            rot_wb=r_wb,
            omega_body_rad_s=est.omega_body_rad_s,
            cg_station_m=cg,
            atmo_lut=self.forecast_atmo,
            wind_lut=self.forecast_wind,
            time_s=est.time_s,
            vehicle=self.vehicle,
        )
        if self.gnc_v2.use_ullage_sequencer:
            if est.engine_throttle < 0.02 and q_pa < 250.0 and (not est.on_pad):
                self._fsw_zero_g_coast_s += s.control_dt_s
            elif est.engine_throttle >= 0.05 or q_pa >= 350.0:
                self._fsw_zero_g_coast_s = 0.0

        if self.phase == "ascent":
            self.phase = "flip"
            if self._sep_detected_time_s is None:
                self._sep_detected_time_s = est.time_s

        # Phase 2: Low-q 3-Axis RCS Flip
        if self.phase == "flip":
            if m_mode == "DOWNRANGE_SPLASHDOWN_ABORT":
                # Skip boostback completely in ocean abort mode -> align retrograde in coast
                self.phase = "coast"
            else:
                if self.flip_started_s is None:
                    sep_el = est.time_s - (self._sep_detected_time_s or est.time_s)
                    in_sep_calm = self.vehicle.use_v60_core_physics and (sep_el < 0.50)
                    hold_for_sep_clear = (
                        (sep_el < 1.25)
                        if self.vehicle.use_v60_core_physics
                        else (self.vehicle.use_v43_hoverslam_sep and (sep_el < 1.0))
                    )
                    eff_flip_max_q = (
                        800.0 if self.vehicle.use_v43_hoverslam_sep else s.flip_max_q_pa
                    )
                    if hold_for_sep_clear or q_pa > eff_flip_max_q:
                        v_air = self._air_vel(est)
                        d_hold = (
                            v_air if est.vel_enu_m_s[2] > 0.0 else self._retro_dir(v_air, 260.0)
                        )
                        q_des = (
                            np.asarray(est.quat_wxyz, dtype=np.float64)
                            if in_sep_calm
                            else (
                                pointing_dir_to_quat_az_wxyz(d_hold, self.gnc_v2.launch_azimuth_deg)
                                if self.vehicle.use_v60_core_physics
                                else pointing_dir_to_quat_wxyz(d_hold)
                            )
                        )
                        if in_sep_calm:
                            gim, rcs, fins = self._attitude_allocate_3d(
                                est,
                                q_des,
                                0.0,
                                accel_limit_deg_s2=1.0,
                                accel_guard_deg_s2=1.2,
                                high_q_guard=False,
                                roll_rate_damp_only=True,
                            )
                        elif self.vehicle.use_v60_core_physics and hold_for_sep_clear:
                            gim, rcs, fins = self._attitude_allocate_3d(
                                est,
                                q_des,
                                0.0,
                                accel_limit_deg_s2=1.5,
                                accel_guard_deg_s2=1.8,
                                high_q_guard=False,
                                roll_rate_damp_only=True,
                            )
                        else:
                            gim, rcs, fins = self._attitude_allocate_3d(est, q_des, 0.0)
                        cmd = ActuatorCommand3D(
                            gimbal_rad=gim,
                            rcs_torque_nm=rcs,
                            fin_deflection_rad=fins,
                            phase="flip",
                            mission_mode=m_mode,
                            fdir_state=f_state,
                        )
                        return _finish(cmd)
                    self.flip_started_s = est.time_s
                    self._plan_boostback_3d(est)
                    if self._asds_mode_active and self.boost_end_s <= est.time_s + 0.15:
                        # Ballistic trajectory already lands within ASDS corridor -> skip flip/BB
                        self.phase = "coast"

                if self.phase == "flip":
                    use_mer_flip = (not self.vehicle.use_v60_core_physics) and (
                        self._asds_mode_active or abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 1.0
                    )
                    b_xy_sq = float(self.boost_dir_xy[0]) ** 2 + float(self.boost_dir_xy[1]) ** 2
                    b_z = (
                        sqrt(max(0.0, 1.0 - b_xy_sq))
                        if (use_mer_flip and b_xy_sq < 0.999999)
                        else 0.0
                    )
                    flip_dir = np.array(
                        [float(self.boost_dir_xy[0]), float(self.boost_dir_xy[1]), b_z],
                        dtype=np.float64,
                    )
                    q_target = (
                        pointing_dir_to_quat_az_wxyz(flip_dir, self.gnc_v2.launch_azimuth_deg)
                        if self.vehicle.use_v60_core_physics
                        else pointing_dir_to_quat_wxyz(flip_dir)
                    )
                    if self.vehicle.use_v60_core_physics:
                        zb_fl = quat_to_rotmat(est.quat_wxyz)[:, 2]
                        fn_fl = max(float(np.linalg.norm(flip_dir)), 1e-12)
                        c_fl = max(-1.0, min(1.0, float(zb_fl @ flip_dir) / fn_fl))
                        err_ang_deg = degrees(acos(c_fl))
                    else:
                        q_err = quat_multiply_wxyz(quat_conjugate_wxyz(est.quat_wxyz), q_target)
                        err_ang_deg = degrees(
                            2.0 * atan2(float(np.linalg.norm(q_err[1:4])), abs(float(q_err[0])))
                        )
                    om_mag_deg = degrees(float(np.linalg.norm(est.omega_body_rad_s)))
                    flip_el = est.time_s - (self.flip_started_s or est.time_s)
                    if (err_ang_deg < 2.0 and om_mag_deg < 1.0) or (
                        use_mer_flip and flip_el > 28.0 and err_ang_deg < 6.0 and om_mag_deg < 2.0
                    ):
                        if self._asds_mode_active:
                            self._plan_boostback_3d(est)
                            if self.boost_end_s <= est.time_s + 0.15:
                                self.phase = "coast"
                            else:
                                b_sq2 = (
                                    float(self.boost_dir_xy[0]) ** 2
                                    + float(self.boost_dir_xy[1]) ** 2
                                )
                                b_z2 = (
                                    sqrt(max(0.0, 1.0 - b_sq2))
                                    if (
                                        (not self.vehicle.use_v60_core_physics) and b_sq2 < 0.999999
                                    )
                                    else 0.0
                                )
                                fd2 = np.array(
                                    [
                                        float(self.boost_dir_xy[0]),
                                        float(self.boost_dir_xy[1]),
                                        b_z2,
                                    ],
                                    dtype=np.float64,
                                )
                                if self.vehicle.use_v60_core_physics:
                                    zb_chk = quat_to_rotmat(est.quat_wxyz)[:, 2]
                                    fn2 = max(float(np.linalg.norm(fd2)), 1e-12)
                                    chk_deg = degrees(
                                        acos(max(-1.0, min(1.0, float(zb_chk @ fd2) / fn2)))
                                    )
                                else:
                                    q_chk = pointing_dir_to_quat_wxyz(fd2)
                                    qe_chk = quat_multiply_wxyz(
                                        quat_conjugate_wxyz(est.quat_wxyz), q_chk
                                    )
                                    chk_deg = degrees(
                                        2.0
                                        * atan2(
                                            float(np.linalg.norm(qe_chk[1:4])),
                                            abs(float(qe_chk[0])),
                                        )
                                    )
                                if chk_deg < 2.5 or flip_el > 22.0:
                                    self.phase = "boostback"
                                    self.boost_started_s = est.time_s
                                    if (
                                        self.gnc_v2.use_ullage_sequencer
                                        and self._fsw_zero_g_coast_s > 1.5
                                    ):
                                        self._ullage_remaining_s = 0.85
                                        self._fsw_zero_g_coast_s = 0.0
                        else:
                            self.phase = "boostback"
                            self.boost_started_s = est.time_s
                            self._plan_boostback_3d(est)
                            if self.gnc_v2.use_ullage_sequencer and self._fsw_zero_g_coast_s > 1.5:
                                self._ullage_remaining_s = 0.85
                                self._fsw_zero_g_coast_s = 0.0
                    if self.phase == "flip":
                        b_sq3 = float(self.boost_dir_xy[0]) ** 2 + float(self.boost_dir_xy[1]) ** 2
                        b_z3 = (
                            sqrt(max(0.0, 1.0 - b_sq3))
                            if (use_mer_flip and b_sq3 < 0.999999)
                            else 0.0
                        )
                        cmd_dir = (
                            self._zero_roll_carrot_dir(
                                est.quat_wxyz,
                                np.array(
                                    [
                                        float(self.boost_dir_xy[0]),
                                        float(self.boost_dir_xy[1]),
                                        b_z3,
                                    ],
                                    dtype=np.float64,
                                ),
                                radians(16.0),
                            )
                            if use_mer_flip
                            else flip_dir
                        )
                        q_des = (
                            pointing_dir_to_quat_az_wxyz(cmd_dir, self.gnc_v2.launch_azimuth_deg)
                            if self.vehicle.use_v60_core_physics
                            else pointing_dir_to_quat_wxyz(cmd_dir)
                        )
                        flip_rlim = s.flip_rate_limit_deg_s
                        flip_roll_rlim: float | None = None
                        flip_om_ff = (0.0, 0.0, 0.0)
                        if use_mer_flip:
                            mer_gain = self._meridian_roll_gain(est.quat_wxyz)
                            flip_rlim = min(s.flip_rate_limit_deg_s, 3.4 / max(0.35, mer_gain))
                            flip_roll_rlim = 6.5
                            flip_om_ff = (
                                0.0,
                                0.0,
                                self._meridian_roll_rate_ff(est.quat_wxyz, est.omega_body_rad_s),
                            )
                        gim, rcs, fins = self._attitude_allocate_3d(
                            est,
                            q_des,
                            0.0,
                            rate_limit_deg_s=flip_rlim,
                            roll_rate_limit_deg_s=flip_roll_rlim,
                            accel_limit_deg_s2=(
                                2.40
                                if (
                                    self.gnc_v2.use_v70_ground_vortex_ff
                                    and (not self._asds_mode_active)
                                )
                                else s.flip_accel_limit_deg_s2
                            ),
                            high_q_guard=False,
                            target_omega_body_rad_s=flip_om_ff,
                            roll_rate_damp_only=self.vehicle.use_v60_core_physics,
                            roll_accel_limit_deg_s2=(
                                0.65 if self.gnc_v2.use_v70_ground_vortex_ff else None
                            ),
                        )
                        cmd = ActuatorCommand3D(
                            gimbal_rad=gim,
                            rcs_torque_nm=rcs,
                            fin_deflection_rad=fins,
                            phase="flip",
                            mission_mode=m_mode,
                            fdir_state=f_state,
                        )
                        self.last_diag = GuidanceDiagnostics3D(
                            phase="flip",
                            tilt_target_deg=degrees(tilt_angle_rad(q_des)),
                            roll_deg=degrees(roll_angle_rad(est.quat_wxyz)),
                        )
                        return _finish(cmd)

        # Phase 3: 3-Engine 3D Boostback Burn (Restart #1)
        if self.phase == "boostback":
            if est.time_s >= self.boost_end_s - 1e-8:
                self.phase = "coast"
            else:
                if est.time_s >= self.next_replan_s and self.boost_end_s - est.time_s > 0.15:
                    self._plan_boostback_3d(est)
                if est.time_s >= self.boost_end_s - 1e-8:
                    self.phase = "coast"
                else:
                    if self.gnc_v2.use_v65_smooth_gnc and self._has_boost_dir_target:
                        bn0 = max(float(np.linalg.norm(self.boost_dir_xy)), 1e-9)
                        bt0 = max(float(np.linalg.norm(self._boost_dir_target_xy)), 1e-9)
                        bu = self.boost_dir_xy / bn0
                        bt = self._boost_dir_target_xy / bt0
                        dot_s = max(-1.0, min(1.0, float(bu[0] * bt[0] + bu[1] * bt[1])))
                        cross_s = float(bu[0] * bt[1] - bu[1] * bt[0])
                        max_step = radians(18.0) * s.control_dt_s
                        da_s = max(-max_step, min(max_step, atan2(cross_s, dot_s)))
                        cs, ss = cos(da_s), sin(da_s)
                        nx = cs * float(bu[0]) - ss * float(bu[1])
                        ny = ss * float(bu[0]) + cs * float(bu[1])
                        nn = max(hypot(nx, ny), 1e-9)
                        self.boost_dir_xy = np.array([nx / nn, ny / nn], dtype=np.float64)
                    use_mer_bb = (not self.vehicle.use_v60_core_physics) and (
                        self._asds_mode_active or abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 1.0
                    )
                    b_sq_bb = float(self.boost_dir_xy[0]) ** 2 + float(self.boost_dir_xy[1]) ** 2
                    b_z_bb = (
                        sqrt(max(0.0, 1.0 - b_sq_bb))
                        if (use_mer_bb and b_sq_bb < 0.999999)
                        else 0.0
                    )
                    bb_dir = np.array(
                        [float(self.boost_dir_xy[0]), float(self.boost_dir_xy[1]), b_z_bb],
                        dtype=np.float64,
                    )
                    q_des = (
                        pointing_dir_to_quat_az_wxyz(bb_dir, self.gnc_v2.launch_azimuth_deg)
                        if self.vehicle.use_v60_core_physics
                        else pointing_dir_to_quat_wxyz(bb_dir)
                    )
                    _, p_pa, _ = self.forecast_atmo.at(est.pos_enu_m[2])
                    full_t, _ = compute_engine_thrust_3d(1.0, p_pa, self.vehicle)
                    min_m = max(
                        self.vehicle.booster_dry_mass_kg - 1_000.0,
                        mass - 0.01 * self.vehicle.launch_mass_kg,
                    )
                    max_bb_t = s.boostback_max_load_g * G0 * min_m / 1.03
                    if self.fdir is not None:
                        bb_mask_7, bb_eng = self.fdir.select_3eng_mask()
                    else:
                        bb_mask_7, bb_eng = None, 3
                    bb_ullage = self.gnc_v2.use_ullage_sequencer and self._ullage_remaining_s > 1e-6
                    ullage_n = 0.0
                    if bb_ullage:
                        throttle = 0.0
                        bb_eng = 0
                        bb_mask_7 = None
                        ullage_n = 3_600.0
                        self.boost_end_s += s.control_dt_s
                        if self.boost_started_s is not None:
                            self.boost_started_s += s.control_dt_s
                        self._ullage_remaining_s = max(
                            0.0, self._ullage_remaining_s - s.control_dt_s
                        )
                        bb_el = est.time_s - (self.boost_started_s or est.time_s)
                    else:
                        lo3, _ = self.vehicle.propulsion.throttle_bounds(bb_eng)
                        bb_el = est.time_s - (self.boost_started_s or est.time_s)
                        bb_ramp_dur = (
                            3.0
                            if (
                                self.gnc_v2.use_block2_margin_hardening
                                and (not self._asds_mode_active)
                            )
                            else 2.0
                        )
                        ramp = _smoothstep((bb_el - 0.15) / bb_ramp_dur)
                        t_rem_bb = self.boost_end_s - est.time_s
                        bb_tail_w = (
                            _smoothstep(max(0.0, min(1.0, t_rem_bb / 0.60)))
                            if (self.gnc_v2.use_v65_smooth_gnc and t_rem_bb < 0.60)
                            else 1.0
                        )
                        bb_req = lo3 + ramp * bb_tail_w * max(0.0, s.boostback_throttle_total - lo3)
                        throttle = self.vehicle.propulsion.quantize_throttle(
                            min(bb_req, max_bb_t / max(full_t, 1.0)), bb_eng
                        )
                    gim, rcs, fins = self._attitude_allocate_3d(
                        est,
                        q_des,
                        throttle,
                        rate_limit_deg_s=6.0,
                        accel_limit_deg_s2=(
                            0.70
                            if (
                                self.gnc_v2.use_block2_margin_hardening
                                and (not self._asds_mode_active)
                            )
                            else 1.0
                        ),
                        roll_rate_limit_deg_s=4.0 if use_mer_bb else None,
                        high_q_guard=False,
                        accel_guard_deg_s2=(
                            1.6
                            if self._asds_mode_active
                            else (1.10 if self.gnc_v2.use_block2_margin_hardening else 3.5)
                        ),
                        use_xy_torque_bias=(
                            self.gnc_v2.use_structural_filter
                            and (not self.gnc_v2.use_block2_margin_hardening)
                            and ((not self._asds_mode_active) or bb_el > 0.60)
                        ),
                        engine_mask_7=bb_mask_7,
                        target_omega_body_rad_s=(
                            (
                                0.0,
                                0.0,
                                self._meridian_roll_rate_ff(est.quat_wxyz, est.omega_body_rad_s),
                            )
                            if use_mer_bb
                            else (0.0, 0.0, 0.0)
                        ),
                        roll_rate_damp_only=self.vehicle.use_v60_core_physics,
                    )
                    cmd = ActuatorCommand3D(
                        throttle_cmd=throttle,
                        active_engines=bb_eng,
                        gimbal_rad=gim,
                        rcs_torque_nm=rcs,
                        fin_deflection_rad=fins,
                        phase="boostback",
                        engine_mask_7=bb_mask_7,
                        mission_mode=m_mode,
                        fdir_state=f_state,
                        ullage_thrust_n=ullage_n,
                    )
                    self.last_diag = GuidanceDiagnostics3D(
                        phase="boostback",
                        tilt_target_deg=degrees(tilt_angle_rad(q_des)),
                        roll_deg=degrees(roll_angle_rad(est.quat_wxyz)),
                    )
                    return _finish(cmd)

        # Phase 4: Ballistic Coast & Grid-Fin Deployment
        if self.phase == "coast":
            if (
                self.gnc_v2.use_v65_smooth_gnc
                and est.vel_enu_m_s[2] < 0.0
                and est.pos_enu_m[2] < 80_000.0
            ):
                self._step_fsw_tps_observer(est, q_pa)
            deploy_fins = est.vel_enu_m_s[2] < 0.0 and est.pos_enu_m[2] <= s.fin_deploy_altitude_m
            if (
                est.vel_enu_m_s[2] < 0.0
                and est.pos_enu_m[2] < 68_000.0
                and not self.entry_burn_done
            ):
                _, _, rho_now = self.forecast_atmo.at(est.pos_enu_m[2])
                v_air = self._air_vel(est)
                qdot_now = compute_stagnation_heat_flux_w_m2(
                    rho_now, float(np.linalg.norm(v_air)), self.vehicle.geometry.body_radius_m
                )
                if q_pa >= s.entry_min_ignite_q_pa or qdot_now >= s.entry_min_ignite_heat_w_m2:
                    if (
                        self.cached_unpowered_q_pa is None
                        or est.time_s >= self.last_peak_q_time_s + 0.20 - 1e-9
                    ):
                        pq, pqd = self._predict_unpowered_peak_q_3d(
                            est.pos_enu_m, est.vel_enu_m_s, mass, est.time_s
                        )
                        self.cached_unpowered_q_pa = pq
                        self.cached_unpowered_qdot_w_m2 = pqd
                        self.last_peak_q_time_s = est.time_s
                    any_eo_eb_trig = (
                        self.gnc_v2.use_v65_smooth_gnc
                        and self.fdir is not None
                        and any(self.fdir.engine_failed)
                    )
                    q_trig_eff = (
                        0.85 * s.entry_q_trigger_pa
                        if (self.gnc_v2.use_v65_smooth_gnc and any_eo_eb_trig)
                        else s.entry_q_trigger_pa
                    )
                    tps_early_trig = self.gnc_v2.use_v65_smooth_gnc and (
                        self._fsw_base_tps_k > 920.0 or self._fsw_fin_tps_k > 1_050.0
                    )
                    if (
                        self.cached_unpowered_q_pa > q_trig_eff
                        or self.cached_unpowered_qdot_w_m2 > s.entry_heat_trigger_w_m2
                        or tps_early_trig
                    ):
                        self.phase = "entry_burn"
                        self.entry_burn_started_s = est.time_s
                        self._eb_tailoff_active = False
                        if (
                            self.gnc_v2.use_ullage_sequencer
                            and self._fsw_zero_g_coast_s > 1.5
                            and q_pa < 350.0
                        ):
                            self._ullage_remaining_s = 0.85
                            self._fsw_zero_g_coast_s = 0.0
                elif est.pos_enu_m[2] < 22_000.0:
                    self.entry_burn_done = True
                    self.phase = "aero_glide"
                    self.glide_started_s = est.time_s

            if self.phase == "coast":
                use_mer_coast = (not self.vehicle.use_v60_core_physics) and (
                    self._asds_mode_active or abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 1.0
                )
                coast_target = self._retro_dir(self._air_vel(est), 260.0)
                coast_dir = (
                    self._zero_roll_carrot_dir(est.quat_wxyz, coast_target, radians(16.0))
                    if use_mer_coast
                    else coast_target
                )
                q_des = (
                    pointing_dir_to_quat_az_wxyz(coast_dir, self.gnc_v2.launch_azimuth_deg)
                    if self.vehicle.use_v60_core_physics
                    else pointing_dir_to_quat_wxyz(coast_dir)
                )
                coast_rlim: float | None = None
                coast_alim: float | None = None
                coast_aguard = 3.5
                coast_roll_rlim: float | None = None
                coast_om_ff = (0.0, 0.0, 0.0)
                coast_roll_damp = False
                coast_roll_alim: float | None = None
                if self.vehicle.use_v60_core_physics:
                    in_vac_coast = (q_pa < 150.0) and (
                        (
                            est.vel_enu_m_s[2]
                            > (-160.0 if self.gnc_v2.use_v82_zerohover_glide else -20.0)
                        )
                        if self.gnc_v2.use_v65_smooth_gnc
                        else (est.pos_enu_m[2] > 105_000.0 or est.vel_enu_m_s[2] > -80.0)
                    )
                    coast_roll_damp = in_vac_coast
                    if not in_vac_coast:
                        coast_roll_rlim = 7.5 if self.gnc_v2.use_v70_ground_vortex_ff else 5.0
                    if self.gnc_v2.use_v65_smooth_gnc:
                        coast_aguard = min(coast_aguard, 3.5)
                    if self.gnc_v2.use_v70_ground_vortex_ff and q_pa < 250.0:
                        coast_alim = 1.50
                        coast_aguard = min(coast_aguard, 2.05)
                        tbz_cst = float(est.torque_bias_body_nm[2])
                        omz_cst_deg = degrees(float(est.omega_body_rad_s[2]))
                        w_cst_rp = (
                            _smoothstep((abs(tbz_cst) - 240.0) / 180.0)
                            if (
                                self.gnc_v2.use_v82_zerohover_glide
                                and in_vac_coast
                                and (omz_cst_deg * tbz_cst > 0.0)
                            )
                            else 0.0
                        )
                        w_cst_om = (
                            _smoothstep((abs(omz_cst_deg) - 2.8) / 0.8)
                            if (self.gnc_v2.use_v82_zerohover_glide and in_vac_coast)
                            else 0.0
                        )
                        coast_roll_alim = 0.85 + 2.15 * max(w_cst_rp, w_cst_om)
                if use_mer_coast:
                    mer_gain = self._meridian_roll_gain(est.quat_wxyz)
                    coast_rlim = min(s.attitude_rate_limit_deg_s, 3.4 / max(0.35, mer_gain))
                    coast_alim = 1.8
                    coast_aguard = 2.2
                    coast_roll_rlim = 6.5
                    coast_om_ff = (
                        0.0,
                        0.0,
                        self._meridian_roll_rate_ff(est.quat_wxyz, est.omega_body_rad_s),
                    )
                gim, rcs, fins = self._attitude_allocate_3d(
                    est,
                    q_des,
                    0.0,
                    rate_limit_deg_s=coast_rlim,
                    roll_rate_limit_deg_s=coast_roll_rlim,
                    accel_limit_deg_s2=coast_alim,
                    allow_fin=deploy_fins,
                    rcs_deadband_nm=150.0 if q_pa < 100.0 else 0.0,
                    accel_guard_deg_s2=coast_aguard,
                    target_omega_body_rad_s=coast_om_ff,
                    roll_rate_damp_only=coast_roll_damp,
                    roll_accel_limit_deg_s2=coast_roll_alim,
                )
                cmd = ActuatorCommand3D(
                    gimbal_rad=gim,
                    rcs_torque_nm=rcs,
                    fin_deflection_rad=fins,
                    deploy_fins=deploy_fins,
                    phase="coast",
                    mission_mode=m_mode,
                    fdir_state=f_state,
                )
                self.last_diag = GuidanceDiagnostics3D(
                    phase="coast",
                    tilt_target_deg=degrees(tilt_angle_rad(q_des)),
                    roll_deg=degrees(roll_angle_rad(est.quat_wxyz)),
                    predicted_unpowered_peak_q_pa=self.cached_unpowered_q_pa,
                )
                return _finish(cmd)

        # Phase 5: Entry Burn (Restart #2)
        if self.phase == "entry_burn":
            if self.gnc_v2.use_v65_smooth_gnc:
                self._step_fsw_tps_observer(est, q_pa)
            if (
                self.cached_unpowered_q_pa is None
                or est.time_s >= self.last_peak_q_time_s + 0.20 - 1e-9
            ):
                pq, pqd = self._predict_unpowered_peak_q_3d(
                    est.pos_enu_m, est.vel_enu_m_s, mass, est.time_s
                )
                self.cached_unpowered_q_pa = pq
                self.cached_unpowered_qdot_w_m2 = pqd
                self.last_peak_q_time_s = est.time_s
            pq = self.cached_unpowered_q_pa
            pqd = self.cached_unpowered_qdot_w_m2
            eff_entry_q_cutoff = (
                (
                    min(s.entry_q_cutoff_pa, 17_000.0)
                    if self.vehicle.use_v50_full_thermo_tvc
                    else min(s.entry_q_cutoff_pa, 18_000.0)
                )
                if (self._asds_mode_active and est.main_propellant_kg > 3_800.0)
                else (
                    min(
                        s.entry_q_cutoff_pa,
                        16_500.0
                        if (
                            self.gnc_v2.use_v82_zerohover_glide
                            and m_mode != "DOWNRANGE_SPLASHDOWN_ABORT"
                        )
                        else 19_000.0,
                    )
                    if (
                        self.vehicle.use_v50_full_thermo_tvc
                        and (not self._asds_mode_active)
                        and est.main_propellant_kg
                        > (3_800.0 if self.gnc_v2.use_v82_zerohover_glide else 5_000.0)
                    )
                    else s.entry_q_cutoff_pa
                )
            )
            eb_cut_cond = (
                pq <= eff_entry_q_cutoff and pqd <= s.entry_heat_cutoff_w_m2
            ) or est.pos_enu_m[2] <= 11_000.0
            eb_finish_now = False
            if self.gnc_v2.use_v65_smooth_gnc:
                if eb_cut_cond and (not self._eb_tailoff_active):
                    self._eb_tailoff_active = True
                    self._eb_tailoff_start_s = est.time_s
                    self._eb_tailoff_thr0 = est.engine_throttle
                if self._eb_tailoff_active and (
                    (est.time_s - self._eb_tailoff_start_s) >= 0.50 - 1e-9
                    or est.pos_enu_m[2] <= 10_000.0
                ):
                    eb_finish_now = True
            else:
                eb_finish_now = eb_cut_cond
            if eb_finish_now:
                self.entry_burn_done = True
                self.phase = "aero_glide"
                self.glide_started_s = est.time_s
                if self.gnc_v2.use_v65_smooth_gnc:
                    self._glide_alpha_xy_deg[0] = max(
                        -6.0, min(6.0, float(self._eb_steer_xy_deg[0]))
                    )
                    self._glide_alpha_xy_deg[1] = max(
                        -6.0, min(6.0, float(self._eb_steer_xy_deg[1]))
                    )
                    self._eb_tailoff_active = False
            else:
                v_air = self._air_vel(est)
                d_ret = self._retro_dir(v_air, 20.0)
                if est.time_s >= self.last_iip_time_s + 0.40 - 1e-9:
                    xi, yi, _ = self._predict_rtls_iip_3d(
                        est,
                        0.0,
                        self.boost_dir_xy,
                        include_entry_burn=self._asds_mode_active,
                        handoff_z_m=100.0,
                        dt=0.35,
                    )
                    dt_iip = est.time_s - self.last_iip_time_s
                    if 0.05 <= dt_iip <= 2.0:
                        raw_v_iip = np.clip(
                            np.array(
                                [
                                    (xi - self.cached_iip_xy_m[0]) / dt_iip,
                                    (yi - self.cached_iip_xy_m[1]) / dt_iip,
                                ],
                                dtype=np.float64,
                            ),
                            -250.0,
                            250.0,
                        )
                        self._eb_iip_vel_xy_m_s += (1.0 - exp(-dt_iip / 0.65)) * (
                            raw_v_iip - self._eb_iip_vel_xy_m_s
                        )
                    else:
                        self._eb_iip_vel_xy_m_s[:] = 0.0
                    self.cached_iip_xy_m = (xi, yi)
                    self.last_iip_time_s = est.time_s

                eb_el = est.time_s - (self.entry_burn_started_s or est.time_s)
                eb_ramp = _smoothstep(eb_el / 0.85)
                eb_lim = (
                    (
                        9.0
                        - 3.0 * _smoothstep((q_pa - 10_000.0) / 6_000.0)
                        - 2.5 * _smoothstep((q_pa - 20_000.0) / 6_000.0)
                    )
                    if self.gnc_v2.use_v65_smooth_gnc
                    else (9.0 if q_pa < 14_000.0 else (6.0 if q_pa < 24_000.0 else 3.5))
                )
                non_east_eb = abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 1.0
                az_eb = radians(self.gnc_v2.launch_azimuth_deg)
                if self._asds_mode_active:
                    asds_eb_bias = 165.0 if self.vehicle.use_v50_full_thermo_tvc else 0.0
                    err_xy = np.array(
                        [
                            self.cached_iip_xy_m[0] - (self._asds_target_xy[0] + asds_eb_bias),
                            self.cached_iip_xy_m[1] - self._asds_target_xy[1],
                        ]
                    )
                elif non_east_eb:
                    err_xy = np.array(
                        [
                            self.cached_iip_xy_m[0] + 150.0 * sin(az_eb),
                            self.cached_iip_xy_m[1] + 150.0 * cos(az_eb),
                        ]
                    )
                else:
                    err_xy = np.array([self.cached_iip_xy_m[0] + 150.0, self.cached_iip_xy_m[1]])
                if m_mode == "DOWNRANGE_SPLASHDOWN_ABORT":
                    raw_st = np.zeros(2, dtype=np.float64)
                    tau_eb_st = 0.70
                elif self.gnc_v2.use_structural_filter:
                    # CSI-certified softer booster loop (kp=0.55, kd=1.65) has ~3 s settling lag;
                    # use causal PD phase-lead on IIP velocity + circular cap + earlier cutoff
                    # taper to eliminate entry-burn coning & slosh wall rebound at MECO-2.
                    eb_lim_v2 = (
                        min(
                            eb_lim,
                            (
                                9.0
                                - 3.0 * _smoothstep((q_pa - 8_000.0) / 5_000.0)
                                - 4.5 * _smoothstep((q_pa - 13_000.0) / 6_000.0)
                            )
                            if self.gnc_v2.use_v70_ground_vortex_ff
                            else (
                                9.0
                                - 3.0 * _smoothstep((q_pa - 8_000.0) / 6_000.0)
                                - 4.8 * _smoothstep((q_pa - 19_000.0) / 5_000.0)
                            ),
                        )
                        if self._asds_mode_active
                        else min(
                            eb_lim,
                            (6.0 - 4.8 * _smoothstep((q_pa - 6_000.0) / 7_000.0))
                            if self.gnc_v2.use_v70_ground_vortex_ff
                            else 6.0,
                        )
                    )
                    if (
                        self.gnc_v2.use_v70_ground_vortex_ff
                        and (not self._asds_mode_active)
                        and est.gps_blackout
                    ):
                        eb_lim_v2 = min(
                            eb_lim_v2, 3.0 - 1.8 * _smoothstep((q_pa - 4_000.0) / 4_000.0)
                        )
                    q_taper = (
                        _smoothstep((pq - (eff_entry_q_cutoff + 500.0)) / 5_500.0)
                        if self._asds_mode_active
                        else _smoothstep((pq - (s.entry_q_cutoff_pa + 1_500.0)) / 7_500.0)
                    )
                    err_lead = err_xy + 3.2 * self._eb_iip_vel_xy_m_s
                    k_eb = -0.022 if self._asds_mode_active else -0.012
                    raw_st = k_eb * err_lead * q_taper * eb_ramp
                    st_nrm = float(np.linalg.norm(raw_st))
                    if st_nrm > eb_lim_v2 and st_nrm > 1e-9:
                        raw_st *= eb_lim_v2 / st_nrm
                    tau_eb_st = 0.70
                else:
                    q_taper = _smoothstep((pq - s.entry_q_cutoff_pa) / 6_500.0)
                    raw_st = np.clip(-0.040 * err_xy, -eb_lim, eb_lim) * q_taper * eb_ramp
                    tau_eb_st = 0.45
                self._eb_steer_xy_deg += (1.0 - exp(-s.control_dt_s / tau_eb_st)) * (
                    raw_st - self._eb_steer_xy_deg
                )
                d_des = d_ret + np.array(
                    [
                        radians(float(self._eb_steer_xy_deg[0])),
                        radians(float(self._eb_steer_xy_deg[1])),
                        0.0,
                    ]
                )
                q_des = (
                    pointing_dir_to_quat_az_wxyz(d_des, self.gnc_v2.launch_azimuth_deg)
                    if self.vehicle.use_v60_core_physics
                    else pointing_dir_to_quat_wxyz(d_des)
                )

                _, p_pa, _ = self.forecast_atmo.at(est.pos_enu_m[2])
                full_t, _ = compute_engine_thrust_3d(1.0, p_pa, self.vehicle)
                bf_w, _, _, _, _, _, _ = compute_body_aero_3d(
                    altitude_m=est.pos_enu_m[2],
                    vel_enu_m_s=est.vel_enu_m_s,
                    rot_wb=r_wb,
                    omega_body_rad_s=est.omega_body_rad_s,
                    cg_station_m=cg,
                    atmo_lut=self.forecast_atmo,
                    wind_lut=self.forecast_wind,
                    time_s=est.time_s,
                    vehicle=self.vehicle,
                )
                aero_mag = float(np.linalg.norm(bf_w))
                min_m = max(
                    self.vehicle.booster_dry_mass_kg - 1_000.0,
                    mass - 0.01 * self.vehicle.launch_mass_kg,
                )
                max_t = max(0.0, (s.entry_max_load_g * G0 * min_m - 1.15 * aero_mag) / 1.03)
                lo3, hi3 = self.vehicle.propulsion.throttle_bounds(3)
                raw_thr = min(hi3, max_t / max(full_t, 1.0))
                if q_pa > 12_000.0 and raw_thr < lo3:
                    self.entry_single_engine = True
                eb_mask_7: tuple[bool, bool, bool, bool, bool, bool, bool] | None = None
                if self.fdir is not None:
                    if self.entry_single_engine:
                        eb_mask_7, eb_eng = self.fdir.select_1eng_mask()
                    else:
                        eb_mask_7, eb_eng = self.fdir.select_3eng_mask()
                else:
                    eb_eng = 1 if self.entry_single_engine else 3
                eb_ullage = self.gnc_v2.use_ullage_sequencer and self._ullage_remaining_s > 1e-6
                eb_ullage_n = 0.0
                if eb_ullage:
                    throttle = 0.0
                    eb_eng = 0
                    eb_mask_7 = None
                    eb_ullage_n = 3_600.0
                    if self.entry_burn_started_s is not None:
                        self.entry_burn_started_s += s.control_dt_s
                    self._ullage_remaining_s = max(0.0, self._ullage_remaining_s - s.control_dt_s)
                else:
                    lo_eb = self.vehicle.propulsion.throttle_bounds(eb_eng)[0]
                    thr_eb_req = lo_eb + eb_ramp * max(0.0, raw_thr - lo_eb)
                    if self.gnc_v2.use_v65_smooth_gnc and self._eb_tailoff_active:
                        w_tail_eb = _smoothstep(
                            max(0.0, min(1.0, (est.time_s - self._eb_tailoff_start_s) / 0.50))
                        )
                        t0_eb = max(lo_eb, min(thr_eb_req, self._eb_tailoff_thr0))
                        thr_eb_req = t0_eb + (lo_eb - t0_eb) * w_tail_eb
                    throttle = self.vehicle.propulsion.quantize_throttle(thr_eb_req, eb_eng)
                eb_acc_lim = 1.6
                eb_acc_guard = (
                    (
                        1.80
                        if (self._asds_mode_active and eb_el < 1.5)
                        else (
                            (2.2 - 0.65 * _smoothstep((q_pa - 16_000.0) / 9_000.0))
                            if self.gnc_v2.use_v70_ground_vortex_ff
                            else 2.2
                        )
                    )
                    if self.gnc_v2.use_structural_filter
                    else 3.5
                )
                if (
                    self.gnc_v2.use_v82_zerohover_glide
                    and self._asds_mode_active
                    and q_pa > 12_000.0
                ):
                    eb_q_v82 = _smoothstep((q_pa - 12_000.0) / 7_000.0)
                    eb_acc_lim = min(eb_acc_lim, 1.28 - 0.62 * eb_q_v82)
                    eb_acc_guard = min(eb_acc_guard, 1.60 - 0.72 * eb_q_v82)
                elif (
                    self.gnc_v2.use_v82_zerohover_glide
                    and m_mode == "DOWNRANGE_SPLASHDOWN_ABORT"
                    and q_pa > 17_000.0
                ):
                    eb_q_ab = _smoothstep((q_pa - 17_000.0) / 5_000.0)
                    eb_acc_lim = min(eb_acc_lim, 1.35 - 0.40 * eb_q_ab)
                    eb_acc_guard = min(eb_acc_guard, 1.60 - 0.55 * eb_q_ab)
                gim, rcs, fins = self._attitude_allocate_3d(
                    est,
                    q_des,
                    throttle,
                    rate_limit_deg_s=6.5,
                    accel_limit_deg_s2=eb_acc_lim,
                    allow_fin=True,
                    accel_guard_deg_s2=eb_acc_guard,
                    use_xy_torque_bias=(eb_el > 1.2),
                    engine_mask_7=eb_mask_7,
                )
                cmd = ActuatorCommand3D(
                    throttle_cmd=throttle,
                    active_engines=eb_eng,
                    gimbal_rad=gim,
                    rcs_torque_nm=rcs,
                    fin_deflection_rad=fins,
                    deploy_fins=True,
                    phase="entry_burn",
                    engine_mask_7=eb_mask_7,
                    mission_mode=m_mode,
                    fdir_state=f_state,
                    ullage_thrust_n=eb_ullage_n,
                )
                self.last_diag = GuidanceDiagnostics3D(
                    phase="entry_burn",
                    tilt_target_deg=degrees(tilt_angle_rad(q_des)),
                    roll_deg=degrees(roll_angle_rad(est.quat_wxyz)),
                    predicted_unpowered_peak_q_pa=pq,
                )
                return _finish(cmd)

        # Phase 6: Unpowered 4-Grid-Fin 3D Aerodynamic Glide (0% Main Throttle!)
        if self.phase == "aero_glide":
            h_ignite = self._compute_hoverslam_ignition_height(est, mass)
            if h <= h_ignite:
                self.phase = "landing_burn"
                self.landing_started_s = est.time_s
                if self.vehicle.use_v43_hoverslam_sep:
                    self._land_divert_w = getattr(self, "_last_ig_divert_w", 0.0)
            else:
                if est.time_s >= self.last_iip_time_s + s.glide_iip_period_s - 1e-9:
                    xi, yi, _ = self._predict_rtls_iip_3d(
                        est,
                        0.0,
                        self.boost_dir_xy,
                        include_entry_burn=False,
                        handoff_z_m=100.0,
                        dt=0.20,
                        use_nav_bias=True,
                    )
                    if self.gnc_v2.use_v65_smooth_gnc:
                        dt_gi = est.time_s - self.last_iip_time_s
                        if self._has_glide_iip_prev and 0.05 <= dt_gi <= 1.5:
                            rvx_g = max(
                                -120.0, min(120.0, (xi - self._glide_iip_prev_xy[0]) / dt_gi)
                            )
                            rvy_g = max(
                                -120.0, min(120.0, (yi - self._glide_iip_prev_xy[1]) / dt_gi)
                            )
                            a_gv = 1.0 - exp(-dt_gi / 0.35)
                            self._glide_iip_vel_xy[0] += a_gv * (rvx_g - self._glide_iip_vel_xy[0])
                            self._glide_iip_vel_xy[1] += a_gv * (rvy_g - self._glide_iip_vel_xy[1])
                        else:
                            self._glide_iip_vel_xy = [0.0, 0.0]
                        self._glide_iip_prev_xy = [xi, yi]
                        self._has_glide_iip_prev = True
                    self.cached_iip_xy_m = (xi, yi)
                    self.last_iip_time_s = est.time_s
                if self.gnc_v2.use_v65_smooth_gnc and self._has_glide_iip_prev:
                    dt_ex = max(0.0, min(s.glide_iip_period_s, est.time_s - self.last_iip_time_s))
                    iip_eff_xy = (
                        self.cached_iip_xy_m[0] + 0.65 * self._glide_iip_vel_xy[0] * dt_ex,
                        self.cached_iip_xy_m[1] + 0.65 * self._glide_iip_vel_xy[1] * dt_ex,
                    )
                else:
                    iip_eff_xy = self.cached_iip_xy_m
                if self.gnc_v2.use_v82_zerohover_glide:
                    if not self._has_glide_iip_filt:
                        self._glide_iip_filt_xy = [iip_eff_xy[0], iip_eff_xy[1]]
                        self._has_glide_iip_filt = True
                    else:
                        dx_f = iip_eff_xy[0] - self._glide_iip_filt_xy[0]
                        dy_f = iip_eff_xy[1] - self._glide_iip_filt_xy[1]
                        d_jump = hypot(dx_f, dy_f)
                        reacq = self._prev_gps_blackout_gl and (not est.gps_blackout)
                        a_f = 1.0 - exp(-s.control_dt_s / 0.60)
                        step_x = a_f * dx_f
                        step_y = a_f * dy_f
                        max_step_m = (
                            180.0 * s.control_dt_s
                            if (reacq or d_jump > 60.0)
                            else 450.0 * s.control_dt_s
                        )
                        step_n = hypot(step_x, step_y)
                        if step_n > max_step_m and step_n > 1e-9:
                            step_x *= max_step_m / step_n
                            step_y *= max_step_m / step_n
                        self._glide_iip_filt_xy[0] += step_x
                        self._glide_iip_filt_xy[1] += step_y
                    self._prev_gps_blackout_gl = bool(est.gps_blackout)
                    iip_eff_xy = (self._glide_iip_filt_xy[0], self._glide_iip_filt_xy[1])

                v_air = self._air_vel(est)
                d_ret = self._retro_dir(v_air, 20.0)
                has_fj_gl = self.fdir is not None and any(self.fdir.fin_jammed)
                has_eo_gl = self.fdir is not None and any(self.fdir.engine_failed)
                non_east_gl = abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 1.0
                r_abs_gl0 = abs(degrees(roll_angle_rad(est.quat_wxyz)))
                r_om_gl0 = abs(degrees(est.omega_body_rad_s[2]))
                r_safe_asds = (
                    0.0
                    if has_fj_gl
                    else (1.0 - _smoothstep((r_abs_gl0 - 0.65) / 0.85))
                    * (1.0 - _smoothstep((r_om_gl0 - 0.35) / 0.55))
                )
                r_safe_rtls = (
                    0.0
                    if has_fj_gl
                    else (1.0 - _smoothstep((r_abs_gl0 - 0.65) / 0.80))
                    * (1.0 - _smoothstep((r_om_gl0 - 0.35) / 0.50))
                )
                q_rtls_0_eff = 5_200.0 if non_east_gl else 3_600.0
                q_rtls_sp_eff = 2_800.0 if non_east_gl else 1_300.0
                q_lift_w_rtls = (
                    1.0 - _smoothstep((q_pa - q_rtls_0_eff) / q_rtls_sp_eff)
                ) * r_safe_rtls
                q_lift_w_asds = (1.0 - _smoothstep((q_pa - 4_800.0) / 2_200.0)) * r_safe_asds
                h_above = max(h - h_ignite, 150.0)
                k_gl_base = (
                    (0.228 if self._asds_mode_active else 0.180)
                    if self.gnc_v2.use_v82_zerohover_glide
                    else (
                        0.120
                        if (
                            self.vehicle.use_v50_full_thermo_tvc
                            and (not has_fj_gl)
                            and self._asds_mode_active
                        )
                        else 0.11
                    )
                )
                k_gl_lo = (
                    (0.165 if has_fj_gl else (0.172 if self._asds_mode_active else 0.148))
                    if self.gnc_v2.use_v82_zerohover_glide
                    else (
                        (
                            (0.07 + 0.130 * q_lift_w_asds)
                            if self._asds_mode_active
                            else (0.07 + (0.130 if non_east_gl else 0.180) * q_lift_w_rtls)
                        )
                        if self.vehicle.use_v50_full_thermo_tvc
                        else 0.07
                    )
                )
                k_gl = max(
                    k_gl_lo,
                    min(
                        0.33
                        if self.gnc_v2.use_v82_zerohover_glide
                        else (0.34 if self.vehicle.use_v50_full_thermo_tvc else 0.28),
                        k_gl_base * (5_000.0 / max(h_above, 1_500.0)),
                    ),
                )
                iip_err_pre_v82 = (
                    hypot(
                        self.cached_iip_xy_m[0] - self._asds_target_xy[0],
                        self.cached_iip_xy_m[1] - self._asds_target_xy[1],
                    )
                    if (self.gnc_v2.use_v82_zerohover_glide and self._asds_mode_active)
                    else 0.0
                )
                pt_off_asds_v82 = 580.0 - 110.0 * _smoothstep(
                    (iip_err_pre_v82 - 260.0) / 160.0
                ) * _smoothstep((6_000.0 - h) / 1_000.0)
                pre_taper = (
                    (
                        _smoothstep((h - (h_ignite + pt_off_asds_v82)) / 520.0)
                        if self._asds_mode_active
                        else (
                            _smoothstep((h - (h_ignite + 260.0)) / 360.0)
                            if has_fj_gl
                            else _smoothstep((h - (h_ignite + 620.0)) / 520.0)
                        )
                    )
                    if self.gnc_v2.use_v82_zerohover_glide
                    else (
                        _smoothstep((h - (h_ignite + 120.0)) / 280.0)
                        if self._asds_mode_active
                        else _smoothstep((h - (h_ignite + 280.0)) / 420.0)
                    )
                )
                gl_max_a_eff = (
                    18.5
                    if (
                        self.vehicle.use_v50_full_thermo_tvc and (not has_fj_gl) and (not has_eo_gl)
                    )
                    else (
                        17.5
                        if (self.vehicle.use_v50_full_thermo_tvc and (not has_fj_gl))
                        else s.glide_max_alpha_deg
                    )
                )
                hi_z0_eff = (
                    26_500.0
                    if (
                        self.vehicle.use_v50_full_thermo_tvc and (not has_fj_gl) and (not has_eo_gl)
                    )
                    else (
                        25_000.0
                        if (self.vehicle.use_v50_full_thermo_tvc and (not has_fj_gl))
                        else 19_000.0
                    )
                )
                hi_z_cap = 6.0 + (gl_max_a_eff - 6.0) * (
                    1.0 - _smoothstep((est.pos_enu_m[2] - hi_z0_eff) / 8_000.0)
                )
                w_trans_gl = 0.0
                mach_gl = 0.0
                if self.gnc_v2.use_v82_zerohover_glide:
                    t_k_gl, _, _ = self.forecast_atmo.at(est.pos_enu_m[2])
                    mach_gl = float(np.linalg.norm(v_air)) / sqrt(1.4 * R_AIR * max(t_k_gl, 150.0))
                    dm_gl = (mach_gl - 1.06) / 0.28
                    w_trans_gl = exp(-(dm_gl * dm_gl)) * _smoothstep((q_pa - 6_000.0) / 3_000.0)
                    r_safe_v82 = (
                        0.0
                        if has_fj_gl
                        else (1.0 - _smoothstep((r_abs_gl0 - 1.4) / 1.2))
                        * (1.0 - _smoothstep((r_om_gl0 - 0.9) / 0.8))
                    )
                    alpha_sub_base = 14.5
                    alpha_sub = alpha_sub_base * (
                        1.0 - 0.24 * _smoothstep((q_pa - 9_500.0) / 3_500.0)
                    )
                    alpha_sup_base = 3.2 if self._asds_mode_active else 6.0
                    alpha_sup = alpha_sup_base * (
                        1.0 - 0.50 * _smoothstep((q_pa - 10_500.0) / 3_800.0)
                    )
                    w_sup = _smoothstep((mach_gl - 0.88) / 0.34)
                    alpha_env = ((1.0 - w_sup) * alpha_sub + w_sup * alpha_sup) * (
                        1.0 - 0.92 * w_trans_gl
                    )
                    iip_err_v82 = (
                        hypot(
                            self.cached_iip_xy_m[0] - self._asds_target_xy[0],
                            self.cached_iip_xy_m[1] - self._asds_target_xy[1],
                        )
                        if self._asds_mode_active
                        else hypot(self.cached_iip_xy_m[0], self.cached_iip_xy_m[1])
                    )
                    om_xy_gl0 = degrees(
                        hypot(float(est.omega_body_rad_s[0]), float(est.omega_body_rad_s[1]))
                    )
                    w_turb_gl_a = max(
                        _smoothstep((r_abs_gl0 - 0.35) / 0.45),
                        _smoothstep((om_xy_gl0 - 0.45) / 0.45)
                        * (1.0 - _smoothstep((iip_err_v82 - 120.0) / 100.0)),
                        _smoothstep((om_xy_gl0 - 0.75) / 0.45),
                    )
                    w_div_v82 = (
                        _smoothstep((iip_err_v82 - 140.0) / 220.0)
                        * (1.0 - w_sup)
                        * (1.0 - _smoothstep((q_pa - 11_800.0) / 1_800.0))
                        * _smoothstep((h - 2_600.0) / 1_400.0)
                        * r_safe_v82
                        if self._asds_mode_active
                        else (
                            _smoothstep((iip_err_v82 - 70.0) / 150.0)
                            * (1.0 - w_sup)
                            * (1.0 - _smoothstep((q_pa - 9_600.0) / 1_500.0))
                            * _smoothstep((h - 2_000.0) / 1_000.0)
                            * r_safe_v82
                        )
                    )
                    w_big_div_v82 = (
                        _smoothstep((iip_err_v82 - 220.0) / 150.0)
                        * (1.0 - w_sup)
                        * _smoothstep((6_200.0 - h) / 1_200.0)
                        * _smoothstep((h - 2_800.0) / 1_000.0)
                        * (1.0 - _smoothstep((q_pa - 8_200.0) / 1_200.0))
                        * r_safe_v82
                        if self._asds_mode_active
                        else (
                            _smoothstep((iip_err_v82 - 220.0) / 160.0)
                            * (1.0 - w_sup)
                            * _smoothstep((6_500.0 - h) / 1_200.0)
                            * _smoothstep((h - 2_200.0) / 1_000.0)
                            * (1.0 - _smoothstep((q_pa - 8_200.0) / 1_200.0))
                            * r_safe_v82
                        )
                    )
                    w_sub_hi_v82 = (
                        _smoothstep((h - 3_000.0) / 1_200.0)
                        * (1.0 - w_sup)
                        * (1.0 - _smoothstep((q_pa - 11_800.0) / 1_400.0))
                        * r_safe_v82
                        if self._asds_mode_active
                        else 0.0
                    )
                    w_calm_asds_gl = 0.0
                    if (
                        self._asds_mode_active
                        and (not has_fj_gl)
                        and (not has_eo_gl)
                        and m_mode != "DOWNRANGE_SPLASHDOWN_ABORT"
                    ):
                        w_fc_c0 = self.forecast_wind.at(150.0, est.time_s)
                        w_fc_c1 = self.forecast_wind.at(10_000.0, est.time_s)
                        w_fc_c_max = max(
                            hypot(float(w_fc_c0[0]), float(w_fc_c0[1])),
                            hypot(float(w_fc_c1[0]), float(w_fc_c1[1])),
                        )
                        w_calm_asds_gl = (
                            (1.0 - _smoothstep((w_fc_c_max - 0.5) / 0.8))
                            * r_safe_v82
                            * (1.0 - w_sup)
                        )
                    qa_num_v82 = (
                        (
                            88.0
                            + 4.0 * w_sub_hi_v82
                            + 18.0 * w_div_v82
                            + 18.0 * w_big_div_v82
                            + 16.0
                            * w_calm_asds_gl
                            * _smoothstep((h - 2_600.0) / 1_000.0)
                            * (1.0 - _smoothstep((h - 7_200.0) / 1_600.0))
                            - 26.0 * _smoothstep((q_pa - 8_200.0) / 1_800.0)
                            - 26.0
                            * w_turb_gl_a
                            * (1.0 - w_calm_asds_gl)
                            * _smoothstep((q_pa - 7_600.0) / 1_200.0)
                            - 22.0
                            * (1.0 - w_calm_asds_gl)
                            * _smoothstep((om_xy_gl0 - 0.50) / 0.30)
                            * _smoothstep((q_pa - 8_200.0) / 600.0)
                            * (1.0 - _smoothstep((h - 6_200.0) / 800.0))
                            - 22.0
                            * _smoothstep((h - 6_000.0) / 1_200.0)
                            * _smoothstep((q_pa - 9_600.0) / 1_400.0)
                            - 24.0 * w_sup
                        )
                        if self._asds_mode_active
                        else (
                            96.0
                            + 16.0 * w_div_v82
                            + 18.0 * w_big_div_v82
                            - 24.0 * _smoothstep((q_pa - 8_000.0) / 1_700.0)
                            - 28.0 * w_turb_gl_a * _smoothstep((q_pa - 7_000.0) / 1_400.0)
                            - 28.0
                            * _smoothstep((h - 6_500.0) / 1_200.0)
                            * _smoothstep((q_pa - 8_500.0) / 1_400.0)
                            - 22.0 * w_sup
                        )
                    )
                    if self._asds_mode_active:
                        w_lo_hiq_w = (
                            (1.0 - w_calm_asds_gl)
                            * (1.0 - _smoothstep((h - 4_400.0) / 800.0))
                            * _smoothstep((q_pa - 8_200.0) / 800.0)
                        )
                        qa_num_v82 = (1.0 - w_lo_hiq_w) * qa_num_v82 + w_lo_hiq_w * min(
                            qa_num_v82, 60.0
                        )
                        w_mid_hiq_w = (
                            (1.0 - w_calm_asds_gl)
                            * (1.0 - _smoothstep((h - 6_800.0) / 800.0))
                            * _smoothstep((q_pa - 8_400.0) / 700.0)
                        )
                        qa_num_v82 = (1.0 - w_mid_hiq_w) * qa_num_v82 + w_mid_hiq_w * min(
                            qa_num_v82, 74.0
                        )
                    alpha_qa = qa_num_v82 / max(q_pa * 1e-3, 1.0)
                    q_hi_lo_v82 = _smoothstep((q_pa - 8_800.0) / 1_000.0)
                    q_hi2_lo_v82 = _smoothstep((q_pa - 9_300.0) / 600.0)
                    calm_lo_boost_v82 = 1.6 * w_calm_asds_gl * _smoothstep((h - 2_600.0) / 1_000.0)
                    alpha_low_base_v82 = (
                        (6.4 - 2.3 * q_hi_lo_v82)
                        + (4.6 + 2.3 * q_hi_lo_v82) * _smoothstep((h - 2_550.0) / 1_200.0)
                        + 4.0 * w_big_div_v82
                        + calm_lo_boost_v82
                    )
                    alpha_low_hiq_v82 = (
                        (6.0 - 3.2 * q_hi_lo_v82)
                        + (5.0 + 3.2 * q_hi_lo_v82) * _smoothstep((h - 3_050.0) / 1_200.0)
                        + 4.0 * w_big_div_v82
                        + calm_lo_boost_v82
                    )
                    alpha_low_v82 = (
                        (1.0 - q_hi2_lo_v82) * alpha_low_base_v82
                        + q_hi2_lo_v82 * alpha_low_hiq_v82
                        if self._asds_mode_active
                        else 15.0
                    )
                    a_fj_floor = (
                        6.0 + 5.0 * (1.0 - _smoothstep((q_pa - 7_500.0) / 2_500.0))
                        if (has_fj_gl and not self._asds_mode_active)
                        else 6.0
                    )
                    if alpha_env > a_fj_floor:
                        alpha_env = a_fj_floor + (alpha_env - a_fj_floor) * r_safe_v82
                    q_cap = min(hi_z_cap, alpha_env, alpha_qa, alpha_low_v82, 15.0)
                elif self.gnc_v2.use_structural_filter:
                    qcap_asds_base = (
                        11.0
                        - 4.8 * _smoothstep((q_pa - 3_200.0) / 4_300.0)
                        - 0.8 * _smoothstep((q_pa - 7_500.0) / 3_500.0)
                    )
                    qcap_rtls_base = (
                        11.0
                        - 6.2 * _smoothstep((q_pa - 3_200.0) / 4_300.0)
                        - 0.8 * _smoothstep((q_pa - 7_500.0) / 3_500.0)
                    )
                    qcap_asds_lift = (
                        (11.5 if has_eo_gl else 12.2)
                        * (1.0 - _smoothstep((q_pa - 5_500.0) / 2_500.0))
                        * r_safe_asds
                    )
                    qcap_rtls_lift = (13.5 if has_eo_gl else 14.5) * q_lift_w_rtls
                    q_cap = min(
                        hi_z_cap,
                        (
                            max(qcap_asds_base, qcap_asds_lift)
                            if self.vehicle.use_v50_full_thermo_tvc
                            else qcap_asds_base
                        )
                        if self._asds_mode_active
                        else (
                            max(qcap_rtls_base, qcap_rtls_lift)
                            if self.vehicle.use_v50_full_thermo_tvc
                            else qcap_rtls_base
                        ),
                    )
                    if self.gnc_v2.use_block2_margin_hardening:
                        t_k_gl, _, _ = self.forecast_atmo.at(est.pos_enu_m[2])
                        mach_gl = float(np.linalg.norm(v_air)) / sqrt(
                            1.4 * R_AIR * max(t_k_gl, 150.0)
                        )
                        w_trans_gl = exp(-(((mach_gl - 1.06) / 0.25) ** 2)) * _smoothstep(
                            (q_pa - 9_500.0) / 3_000.0
                        )
                    else:
                        w_trans_gl = 0.0
                    if self.gnc_v2.use_block2_margin_hardening and (not self._asds_mode_active):
                        if self.vehicle.use_v50_full_thermo_tvc:
                            q_cap -= 1.85 * _smoothstep((q_pa - 10_500.0) / 4_000.0)
                            q_cap = max(0.0, q_cap * (1.0 - 0.96 * w_trans_gl))
                            q_cap *= 1.0 - 0.35 * _smoothstep(
                                (q_pa - 14_500.0) / 3_500.0
                            ) * _smoothstep((mach_gl - 1.00) / 0.15)
                            if h < 7_500.0 and q_pa < (11_500.0 if non_east_gl else 9_500.0):
                                a_sub_floor = (
                                    (4.6 + 3.2 * r_safe_rtls)
                                    if (non_east_gl and mach_gl < 0.78)
                                    else 4.6
                                )
                                a_sub_r = a_sub_floor + (12.0 - a_sub_floor) * q_lift_w_rtls * (
                                    1.0 - 0.96 * w_trans_gl
                                )
                                q_cap = max(q_cap, min(hi_z_cap, a_sub_r))
                        else:
                            q_cap -= 1.85 * _smoothstep((q_pa - 10_500.0) / 4_000.0)
                            q_cap = max(0.0, q_cap * (1.0 - 0.96 * w_trans_gl))
                            if h < 5_500.0 and q_pa < 9_500.0:
                                q_cap = max(q_cap, min(hi_z_cap, 4.6))
                        if abs(self.gnc_v2.launch_azimuth_deg - 90.0) > 1.0 or (
                            self.gnc_v2.use_v70_ground_vortex_ff
                            and (not has_fj_gl)
                            and (not est.gps_blackout)
                        ):
                            iip_err_gl = hypot(self.cached_iip_xy_m[0], self.cached_iip_xy_m[1])
                            divert_boost = (
                                2.8
                                * _smoothstep((iip_err_gl - 60.0) / 140.0)
                                * (1.0 - _smoothstep((q_pa - 14_500.0) / 4_500.0))
                                * (1.0 - 0.96 * w_trans_gl)
                            )
                            q_cap = min(hi_z_cap, q_cap + divert_boost)
                    elif self.gnc_v2.use_block2_margin_hardening and self._asds_mode_active:
                        q_cap -= 3.65 * _smoothstep((q_pa - 9_200.0) / 3_200.0)
                        w_tr_asds = w_trans_gl * _smoothstep((q_pa - 9_500.0) / 2_500.0)
                        q_cap = max(0.0, q_cap * (1.0 - 0.96 * w_tr_asds))
                        if self.vehicle.use_v50_full_thermo_tvc:
                            q_cap *= (1.0 - 0.42 * _smoothstep((mach_gl - 1.50) / 0.25)) * (
                                1.0
                                - 0.35
                                * _smoothstep((q_pa - 14_500.0) / 3_500.0)
                                * _smoothstep((mach_gl - 1.00) / 0.15)
                            )
                            if h < 7_500.0 and q_pa < 9_000.0:
                                a_sub_a = 5.4 + (10.5 - 5.4) * r_safe_asds * (
                                    1.0 - _smoothstep((q_pa - 6_500.0) / 2_500.0)
                                )
                                q_cap = max(q_cap, min(hi_z_cap, a_sub_a))
                        elif h < 5_500.0 and q_pa < 9_500.0:
                            q_cap = max(q_cap, min(hi_z_cap, 5.4))
                        iip_err_gl = hypot(
                            self.cached_iip_xy_m[0] - self._asds_target_xy[0],
                            self.cached_iip_xy_m[1] - self._asds_target_xy[1],
                        )
                        divert_boost = (
                            2.6
                            * _smoothstep((iip_err_gl - 350.0) / 550.0)
                            * (1.0 - _smoothstep((q_pa - 10_000.0) / 3_500.0))
                            * (1.0 - 0.96 * w_tr_asds)
                        )
                        q_cap = min(hi_z_cap, q_cap + divert_boost)
                else:
                    q_cap = min(
                        hi_z_cap,
                        s.glide_max_alpha_deg - 7.5 * _smoothstep((q_pa - 3_500.0) / 6_500.0),
                    )
                max_a = q_cap * pre_taper

                # Causal 3D upwind drift lead compensating 24 s Hoverslam wind exposure
                # (scaled down smoothly in thin/low-drag air to avoid over-leading)
                glide_target_xy = (
                    np.array([self._asds_target_xy[0], self._asds_target_xy[1]], dtype=np.float64)
                    if self._asds_mode_active
                    else np.zeros(2, dtype=np.float64)
                )
                if (
                    self.gnc_v2.use_v82_zerohover_glide
                    and self._asds_mode_active
                    and (not has_fj_gl)
                    and (not has_eo_gl)
                    and m_mode != "DOWNRANGE_SPLASHDOWN_ABORT"
                ):
                    w_fc_sm = self.forecast_wind.at(150.0, est.time_s)
                    w_fc_hi = self.forecast_wind.at(10_000.0, est.time_s)
                    w_fc_sm_max = max(
                        hypot(float(w_fc_sm[0]), float(w_fc_sm[1])),
                        hypot(float(w_fc_hi[0]), float(w_fc_hi[1])),
                    )
                    w_sm_asds = (
                        _smoothstep((h - 5_100.0) / 950.0)
                        * (1.0 - _smoothstep((iip_err_pre_v82 - 620.0) / 200.0))
                        * (1.0 - _smoothstep((w_fc_sm_max - 0.5) / 0.8))
                    )
                    az_sm = radians(self.gnc_v2.launch_azimuth_deg)
                    glide_target_xy[0] -= 420.0 * w_sm_asds * sin(az_sm)
                    glide_target_xy[1] -= 420.0 * w_sm_asds * cos(az_sm)
                elif (
                    self.gnc_v2.use_v82_zerohover_glide
                    and (not self._asds_mode_active)
                    and (not has_fj_gl)
                    and (not has_eo_gl)
                    and m_mode != "DOWNRANGE_SPLASHDOWN_ABORT"
                ):
                    w_fc_sm = self.forecast_wind.at(150.0, est.time_s)
                    w_fc_hi = self.forecast_wind.at(10_000.0, est.time_s)
                    w_fc_sm_max = max(
                        hypot(float(w_fc_sm[0]), float(w_fc_sm[1])),
                        hypot(float(w_fc_hi[0]), float(w_fc_hi[1])),
                    )
                    w_sm_rtls = (
                        _smoothstep((h - 5_200.0) / 1_400.0)
                        * (1.0 - _smoothstep((iip_err_pre_v82 - 360.0) / 140.0))
                        * (1.0 - _smoothstep((w_fc_sm_max - 0.5) / 0.7))
                    )
                    az_sm = radians(self.gnc_v2.launch_azimuth_deg)
                    glide_target_xy[0] += 340.0 * w_sm_rtls * sin(az_sm)
                    glide_target_xy[1] += 340.0 * w_sm_rtls * cos(az_sm)
                w_wl_gl = (
                    1.0 - _smoothstep((est.pos_enu_m[2] - 12_000.0) / 4_000.0)
                    if self.gnc_v2.use_v65_smooth_gnc
                    else (1.0 if est.pos_enu_m[2] < 14_000.0 else 0.0)
                )
                if w_wl_gl > 1e-6:
                    dense_w = max(0.0, min(1.3, (self.cached_drag_scale - 0.85) / 0.15))
                    w_gnd = self.forecast_wind.at(150.0, est.time_s)
                    w_mid = self.forecast_wind.at(2_000.0, est.time_s)
                    w_hi = self.forecast_wind.at(5_000.0, est.time_s)
                    for ax_i in range(2):
                        sign_ok = (
                            w_gnd[ax_i] * w_mid[ax_i] > 0.0
                            if self.gnc_v2.use_block2_margin_hardening
                            else (
                                w_gnd[ax_i] * w_mid[ax_i] > 0.0 and w_gnd[ax_i] * w_hi[ax_i] > 0.0
                            )
                        )
                        if sign_ok:
                            w_low = 0.65 * w_gnd[ax_i] + 0.35 * w_mid[ax_i]
                            w_lead_k = -3.6 if self.vehicle.use_v43_hoverslam_sep else -4.5
                            glide_target_xy[ax_i] += w_wl_gl * max(
                                -55.0, min(55.0, w_lead_k * w_low * dense_w)
                            )

                gl_ramp_dur = (
                    1.80 if (self.vehicle.use_v50_full_thermo_tvc and (not has_fj_gl)) else 2.5
                )
                gl_ramp = _smoothstep(
                    (est.time_s - (self.glide_started_s or est.time_s)) / gl_ramp_dur
                )
                iip_vec = np.array(iip_eff_xy, dtype=np.float64) - glide_target_xy
                raw_a_xy = (
                    np.zeros(2, dtype=np.float64)
                    if m_mode == "DOWNRANGE_SPLASHDOWN_ABORT"
                    else k_gl * iip_vec * gl_ramp
                )
                a_nrm = float(np.linalg.norm(raw_a_xy))
                max_a_eff = (
                    min(max_a, 10.0)
                    if (
                        self.vehicle.use_v60_core_physics
                        and self._fdir_status is not None
                        and self._fdir_status.fdir_state == "MULTI_FAULT"
                    )
                    else max_a
                )
                nav_degraded_gl = bool(self.gnc_v2.use_v70_ground_vortex_ff and est.gps_blackout)
                if nav_degraded_gl:
                    deg_cap_gl = 4.2 - 1.8 * _smoothstep((q_pa - 5_000.0) / 5_000.0)
                    max_a_eff = min(max_a_eff, deg_cap_gl)
                if a_nrm > max_a_eff and a_nrm > 1e-9:
                    raw_a_xy *= max_a_eff / a_nrm
                # M3 Fin-Jam AoA Corridor Shift (CDR §3.4): keep jammed fin well inside
                # hinge limit while capping high-q body AoA (<= 4.5 deg at q >= 16 kPa -> 9.5 deg
                # at low q) so the single healthy fin on the jammed axis NEVER hits +/-20 deg stop!
                if has_fj_gl and self.fdir is not None and q_pa >= 400.0:
                    v82_rtls_fj = self.gnc_v2.use_v82_zerohover_glide and (
                        not self._asds_mode_active
                    )
                    hi_q_w = (
                        _smoothstep((q_pa - 7_500.0) / 6_500.0)
                        if v82_rtls_fj
                        else _smoothstep((q_pa - 5_000.0) / 7_000.0)
                    )
                    w_rcs_fj = _smoothstep((est.rcs_propellant_kg - 28.0) / 42.0)
                    body_lim_deg = (
                        (6.0 - 3.2 * hi_q_w) + w_rcs_fj * (2.6 - 1.6 * hi_q_w)
                        if v82_rtls_fj
                        else (6.5 - 4.0 * hi_q_w)
                    )
                    corridor_half_deg = (
                        (13.0 - 3.0 * hi_q_w + 1.5 * w_rcs_fj)
                        if v82_rtls_fj
                        else (13.0 - 2.6 * hi_q_w)
                    )
                    for j in range(4):
                        if self.fdir.fin_jammed[j]:
                            d_jam_deg = degrees(self.fdir.fin_jam_angles_rad[j])
                            # Fins 0,1 (+X/-X) see ay_ret (1); fins 2,3 (+Y/-Y) see ax_ret (0)
                            ax_j = 1 if j < 2 else 0
                            lo_c = max(-body_lim_deg, d_jam_deg - corridor_half_deg)
                            hi_c = min(body_lim_deg, d_jam_deg + corridor_half_deg)
                            if lo_c > hi_c:
                                mid_c = max(-body_lim_deg, min(body_lim_deg, d_jam_deg))
                                lo_c, hi_c = mid_c, mid_c
                            raw_a_xy[ax_j] = max(lo_c, min(hi_c, float(raw_a_xy[ax_j])))
                    fj_cap = (
                        (6.2 - 3.2 * hi_q_w) + w_rcs_fj * (2.8 - 1.7 * hi_q_w)
                        if v82_rtls_fj
                        else (7.0 - 4.0 * hi_q_w)
                    )
                    a_fj_nrm = float(np.linalg.norm(raw_a_xy))
                    if a_fj_nrm > fj_cap and a_fj_nrm > 1e-9:
                        raw_a_xy *= fj_cap / a_fj_nrm
                if est.engine_throttle > 0.01:
                    raw_a_xy[:] = 0.0

                tau_gl_a = (
                    (0.18 if self.vehicle.use_v50_full_thermo_tvc else 0.55)
                    if has_fj_gl
                    else (
                        (0.65 if self._asds_mode_active else 0.55)
                        if self.gnc_v2.use_v82_zerohover_glide
                        else (0.65 if self.gnc_v2.use_structural_filter else 0.35)
                    )
                )
                self._glide_alpha_xy_deg += (1.0 - exp(-s.control_dt_s / tau_gl_a)) * (
                    raw_a_xy - self._glide_alpha_xy_deg
                )
                if has_fj_gl and self.vehicle.use_v50_full_thermo_tvc and q_pa >= 400.0:
                    v82_rtls_fj_c = self.gnc_v2.use_v82_zerohover_glide and (
                        not self._asds_mode_active
                    )
                    hi_q_fj_c = (
                        _smoothstep((q_pa - 7_500.0) / 6_500.0)
                        if v82_rtls_fj_c
                        else _smoothstep((q_pa - 5_000.0) / 7_000.0)
                    )
                    w_rcs_fj_c = _smoothstep((est.rcs_propellant_kg - 28.0) / 42.0)
                    fj_snap_cap = (
                        (6.2 - 3.2 * hi_q_fj_c) + w_rcs_fj_c * (2.8 - 1.7 * hi_q_fj_c)
                        if v82_rtls_fj_c
                        else (7.0 - 4.0 * hi_q_fj_c)
                    )
                    g_nrm = float(np.linalg.norm(self._glide_alpha_xy_deg))
                    if g_nrm > fj_snap_cap and g_nrm > 1e-9:
                        self._glide_alpha_xy_deg *= fj_snap_cap / g_nrm
                # Construct 3D target pointing vector by tilting retrograde axis in ENU X/Y
                a_x_r = radians(float(self._glide_alpha_xy_deg[0]))
                a_y_r = radians(float(self._glide_alpha_xy_deg[1]))
                if self.gnc_v2.use_v65_smooth_gnc:
                    a_mag_s2 = hypot(a_x_r, a_y_r)
                    if a_mag_s2 > 1e-9:
                        ex_t = np.array(
                            [
                                1.0 - float(d_ret[0]) * float(d_ret[0]),
                                -float(d_ret[1]) * float(d_ret[0]),
                                -float(d_ret[2]) * float(d_ret[0]),
                            ],
                            dtype=np.float64,
                        )
                        ex_t /= max(float(np.linalg.norm(ex_t)), 1e-9)
                        ey_t = np.cross(d_ret, ex_t)
                        ey_t /= max(float(np.linalg.norm(ey_t)), 1e-9)
                        u_tan = (a_x_r * ex_t + a_y_r * ey_t) / a_mag_s2
                        d_des = cos(a_mag_s2) * d_ret + sin(a_mag_s2) * u_tan
                    else:
                        d_des = d_ret.copy()
                else:
                    d_des = d_ret + np.array([a_x_r, a_y_r, 0.0], dtype=np.float64)
                q_des = (
                    pointing_dir_to_quat_az_wxyz(d_des, self.gnc_v2.launch_azimuth_deg)
                    if self.vehicle.use_v60_core_physics
                    else pointing_dir_to_quat_wxyz(d_des)
                )

                deploy_fins_gl = (
                    True
                    if self.gnc_v2.use_block2_margin_hardening
                    else (
                        h
                        > h_ignite
                        + (
                            100.0
                            if (self._asds_mode_active or self.gnc_v2.use_structural_filter)
                            else 240.0
                        )
                    )
                )
                hi_q_gl = (
                    _smoothstep((q_pa - 6_000.0) / 7_000.0)
                    if (self.gnc_v2.use_structural_filter and not has_fj_gl)
                    else 0.0
                )
                gl_acc_lim = (
                    (
                        (
                            1.12 - 0.42 * hi_q_gl
                            if self.gnc_v2.use_v82_zerohover_glide
                            else (
                                1.32 - 0.52 * hi_q_gl
                                if self.gnc_v2.use_block2_margin_hardening
                                else 2.00 - 0.15 * hi_q_gl
                            )
                        )
                        if self._asds_mode_active
                        else (
                            1.12 - 0.34 * hi_q_gl
                            if self.gnc_v2.use_v82_zerohover_glide
                            else (
                                1.18 - 0.30 * hi_q_gl
                                if self.gnc_v2.use_block2_margin_hardening
                                else 1.45 - 0.35 * hi_q_gl
                            )
                        )
                    )
                    if self.gnc_v2.use_structural_filter
                    else 2.2
                )
                gl_acc_guard = (
                    (
                        (
                            1.45 - 0.50 * hi_q_gl
                            if self.gnc_v2.use_v82_zerohover_glide
                            else (
                                1.72 - 0.65 * hi_q_gl
                                if self.gnc_v2.use_block2_margin_hardening
                                else 2.65 - 0.15 * hi_q_gl
                            )
                        )
                        if self._asds_mode_active
                        else (
                            1.45 - 0.42 * hi_q_gl
                            if self.gnc_v2.use_v82_zerohover_glide
                            else (
                                1.55 - 0.38 * hi_q_gl
                                if self.gnc_v2.use_block2_margin_hardening
                                else 1.85 - 0.45 * hi_q_gl
                            )
                        )
                    )
                    if self.gnc_v2.use_structural_filter
                    else 2.3
                )
                roll_rate_gl = abs(degrees(est.omega_body_rad_s[2]))
                if self.gnc_v2.use_structural_filter and not has_fj_gl:
                    # Smoothly preserve full roll braking authority during external roll pulses
                    roll_err_gl = abs(degrees(roll_angle_rad(est.quat_wxyz)))
                    roll_urge = max(
                        _smoothstep((roll_err_gl - 0.25) / 0.65),
                        _smoothstep((roll_rate_gl - 0.40) / 0.80),
                    )
                    # Only boost aero-glide roll acceleration guard when the causal DOB
                    # confirms a sustained external roll disturbance (|tau_bias_z| > 440 Nm
                    # with omega_z * tau_bias_z > 0); ignore brief gyro-noise/gust blips.
                    tbz_gl = float(est.torque_bias_body_nm[2])
                    w_roll_push = (
                        _smoothstep((abs(tbz_gl) - 440.0) / 180.0)
                        if (est.omega_body_rad_s[2] * tbz_gl > 0.0)
                        else 0.0
                    )
                    roll_rate_urge = _smoothstep((roll_rate_gl - 0.25) / 0.35) * w_roll_push
                    if self.gnc_v2.use_block2_margin_hardening:
                        bi_roll_boost = (
                            0.85 * _smoothstep((roll_rate_gl - 1.50) / 0.80)
                            if (
                                self.gnc_v2.use_v82_zerohover_glide
                                and (not self._asds_mode_active)
                            )
                            else 0.0
                        )
                        gl_acc_guard = max(
                            gl_acc_guard,
                            (1.15 + 0.60 * roll_urge)
                            if self._asds_mode_active
                            else (
                                1.30 + 0.45 * roll_urge + 0.75 * roll_rate_urge + bi_roll_boost
                            ),
                        )
                    else:
                        gl_acc_guard = max(gl_acc_guard, 1.40 + 1.35 * roll_urge)
                if has_fj_gl and (
                    abs(degrees(roll_angle_rad(est.quat_wxyz))) > 0.8
                    or abs(degrees(est.omega_body_rad_s[2])) > 1.5
                ):
                    el_fj_gl = (
                        est.time_s - self.fdir.fin_jam_detected_time_s
                        if (self.fdir is not None and self.fdir.fin_jam_detected_time_s is not None)
                        else 0.0
                    )
                    gl_acc_guard = max(gl_acc_guard, 2.9 if el_fj_gl > 1.00 else 2.25)
                rcs_db_gl = (
                    3_500.0
                    if has_fj_gl
                    else (
                        5_000.0 * _smoothstep((est.fin_extension - 0.10) / 0.35)
                        if (self.gnc_v2.use_structural_filter and q_pa > 1_000.0)
                        else (5_000.0 if (q_pa > 1_000.0 and est.fin_extension >= 0.4) else 0.0)
                    )
                )
                om_xy_gl = degrees(hypot(est.omega_body_rad_s[0], est.omega_body_rad_s[1]))
                if (
                    self.gnc_v2.use_block2_margin_hardening
                    and (not has_fj_gl)
                    and self.gnc_v2.use_structural_filter
                    and q_pa > 1_000.0
                ):
                    db_relief = max(
                        _smoothstep((om_xy_gl - 0.50) / 0.50),
                        _smoothstep((roll_rate_gl - 0.20) / 0.25),
                    )
                    rcs_db_gl *= 1.0 - db_relief
                if (
                    self.gnc_v2.use_block2_margin_hardening
                    and (not self._asds_mode_active)
                    and (not has_fj_gl)
                    and self.gnc_v2.use_structural_filter
                    and q_pa > 12_500.0
                ):
                    # In the tight high-q transonic zero-AoA corridor (Mach 1.02 +/- 0.16,
                    # q > 12.5 kPa) when damping pitch/yaw gust rate (om_xy > 0.35 deg/s),
                    # freeing fin/RCS rate-damping cancels CP-jump + gust torque at 0 fuel.
                    w_trans_damp = (
                        exp(-(((mach_gl - 1.02) / 0.16) ** 2))
                        * _smoothstep((q_pa - 12_500.0) / 2_500.0)
                        * _smoothstep((om_xy_gl - 0.35) / 0.45)
                        * (1.0 - _smoothstep((roll_rate_gl - 0.80) / 0.80))
                    )
                    if w_trans_damp > 1e-4:
                        td_gain = (
                            0.45 * (1.0 - _smoothstep((q_pa - 14_500.0) / 2_500.0))
                            if self.vehicle.use_v50_full_thermo_tvc
                            else 1.35
                        )
                        gl_acc_lim += td_gain * w_trans_damp
                        gl_acc_guard += td_gain * w_trans_damp
                    if self.vehicle.use_v50_full_thermo_tvc and q_pa > 13_000.0:
                        q_sh_r_gate = (
                            1.0 - _smoothstep((roll_rate_gl - 0.35) / 0.45)
                            if self.gnc_v2.use_v82_zerohover_glide
                            else 1.0
                        )
                        q_shave = q_sh_r_gate * (
                            0.48 * _smoothstep((q_pa - 13_000.0) / 3_000.0)
                            + 0.30 * _smoothstep((q_pa - 16_000.0) / 3_000.0)
                        )
                        gl_acc_lim = max(0.36, gl_acc_lim - q_shave)
                        gl_acc_guard = max(0.58, gl_acc_guard - q_shave)
                if (
                    self.vehicle.use_v50_full_thermo_tvc
                    and self.gnc_v2.use_block2_margin_hardening
                    and self._asds_mode_active
                    and (not has_fj_gl)
                    and q_pa > 11_500.0
                ):
                    roll_ok_a = 1.0 - _smoothstep((roll_err_gl - 1.4) / 1.0)
                    q_shave_a = roll_ok_a * (
                        0.45 * _smoothstep((q_pa - 11_500.0) / 3_000.0)
                        + 0.25 * _smoothstep((q_pa - 15_500.0) / 3_500.0)
                    )
                    gl_acc_lim = max(0.38, gl_acc_lim - q_shave_a)
                    gl_acc_guard = max(0.62, gl_acc_guard - q_shave_a)
                if self.gnc_v2.use_v82_zerohover_glide and (not has_fj_gl) and q_pa > 6_500.0:
                    roll_ok_v82 = (
                        1.0
                        - _smoothstep(
                            (roll_err_gl - (1.8 if self._asds_mode_active else 1.0))
                            / (1.0 if self._asds_mode_active else 0.8)
                        )
                    ) * (
                        1.0
                        if self._asds_mode_active
                        else (1.0 - _smoothstep((roll_rate_gl - 0.25) / 0.35))
                    )
                    gust_damp_v82 = (
                        _smoothstep((om_xy_gl - 0.45) / 0.55)
                        * _smoothstep((h - 4_200.0) / 800.0)
                        * (1.0 - _smoothstep((q_pa - 8_500.0) / 1_800.0))
                    )
                    q_sh_v82 = (
                        roll_ok_v82
                        * (1.0 - 0.65 * gust_damp_v82)
                        * (
                            0.40 * _smoothstep((q_pa - 6_500.0) / 3_000.0)
                            + 0.30 * _smoothstep((q_pa - 10_500.0) / 3_500.0)
                        )
                    )
                    lo_h_sh_v82 = (
                        0.54
                        * roll_ok_v82
                        * _smoothstep((7_600.0 - h) / 1_000.0)
                        * _smoothstep((q_pa - 8_200.0) / 1_500.0)
                        if self._asds_mode_active
                        else 0.0
                    )
                    div_acc_fl = (
                        0.48
                        * _smoothstep((iip_err_pre_v82 - 160.0) / 140.0)
                        * (1.0 - _smoothstep((om_xy_gl - 0.70) / 0.55))
                        if (self._asds_mode_active and self.rtls_to_asds_divert)
                        else 0.0
                    )
                    hi_q_fl_cut = (
                        0.10 * _smoothstep((q_pa - 9_000.0) / 1_200.0)
                        if (self._asds_mode_active and (not self.rtls_to_asds_divert))
                        else 0.0
                    )
                    gl_acc_lim = max(
                        0.32 - hi_q_fl_cut + div_acc_fl,
                        gl_acc_lim - q_sh_v82 - 0.55 * lo_h_sh_v82,
                    )
                    gl_acc_guard = max(
                        0.46 - 1.3 * hi_q_fl_cut + 1.25 * div_acc_fl,
                        gl_acc_guard - q_sh_v82 - lo_h_sh_v82,
                    )
                if (
                    self.gnc_v2.use_v65_smooth_gnc
                    and (not has_fj_gl)
                    and est.engine_throttle > 0.005
                ):
                    gl_acc_lim = min(gl_acc_lim, 0.90)
                    gl_acc_guard = min(gl_acc_guard, 1.10)
                if nav_degraded_gl and (not has_fj_gl):
                    gl_acc_lim = min(gl_acc_lim, 1.25)
                    gl_acc_guard = min(gl_acc_guard, 1.75)
                gl_roll_acc_lim: float | None = None
                if (
                    self.gnc_v2.use_v82_zerohover_glide
                    and self._asds_mode_active
                    and (not has_fj_gl)
                    and q_pa > 7_500.0
                ):
                    gl_roll_err_now = abs(degrees(roll_angle_rad(est.quat_wxyz)))
                    gl_roll_acc_lim = 0.75 + 1.45 * _smoothstep((gl_roll_err_now - 1.6) / 1.0)
                gim, rcs, fins = self._attitude_allocate_3d(
                    est,
                    q_des,
                    0.0,
                    rate_limit_deg_s=9.0,
                    accel_limit_deg_s2=gl_acc_lim,
                    roll_accel_limit_deg_s2=gl_roll_acc_lim,
                    allow_fin=True,
                    rcs_deadband_nm=rcs_db_gl,
                    accel_guard_deg_s2=gl_acc_guard,
                    use_xy_torque_bias=True,
                )
                cmd = ActuatorCommand3D(
                    throttle_cmd=0.0,
                    active_engines=0,
                    gimbal_rad=gim,
                    rcs_torque_nm=rcs,
                    fin_deflection_rad=fins,
                    deploy_fins=deploy_fins_gl,
                    deploy_gear=(not self.gnc_v2.use_chopstick_catch)
                    and (
                        h <= (46.0 if self._asds_mode_active else 36.0)
                        if self.vehicle.use_v43_hoverslam_sep
                        else h <= s.gear_deploy_height_m
                    ),
                    phase="aero_glide",
                    mission_mode=m_mode,
                    fdir_state=f_state,
                )
                self.last_diag = GuidanceDiagnostics3D(
                    phase="aero_glide",
                    tilt_target_deg=degrees(tilt_angle_rad(q_des)),
                    roll_deg=degrees(roll_angle_rad(est.quat_wxyz)),
                    predicted_iip_xy_m=self.cached_iip_xy_m,
                    hoverslam_ignition_height_m=h_ignite,
                )
                return _finish(cmd)

        # Phase 7: 3->1 Center-Engine 3D Hoverslam
        cmd = self._landing_burn_guidance(est, mass, cg, h)
        return _finish(cmd)

    def diagnostics(self) -> GuidanceDiagnostics3D:
        return self.last_diag
