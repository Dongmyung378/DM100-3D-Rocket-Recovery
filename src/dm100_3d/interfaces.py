"""Strictly causal 6DOF interfaces bridging MuJoCo Plant, 6DOF GNC, and UE 5.4 Replay.

Causality contract (inherited from DM100 2D):
  - TelemetryPacket3D carries ONLY sensor-observable / delayed / noisy measurements.
  - Hidden plant truth (true wind gusts, thrust/drag/mass/inertia scales, internal
    slosh states, true IMU biases) MUST NEVER appear in TelemetryPacket3D.
  - ReplayFrame3D preserves full dm100_replay_3d_v1 compatibility while adding
    optional hull-base geometry fields (`base_pos_enu_m`, `cg_station_m`) so
    UE 5.4 meshes never drift vertically as propellant burns or stages separate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class TelemetryPacket3D:
    """Strictly causal 6DOF telemetry delivered from Plant/Sensors to the GNC core."""

    time_s: float
    measurement_time_s: float
    pos_enu_m: tuple[float, float, float]
    vel_enu_m_s: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    omega_body_rad_s: tuple[float, float, float]
    accel_body_m_s2: tuple[float, float, float]
    main_propellant_kg: float
    rcs_propellant_kg: float
    gear_extension: float
    fin_deflection_rad: tuple[float, float, float, float]
    fin_extension: float
    gimbal_rad: tuple[float, float]
    engine_throttle: float
    upper_attached: bool
    on_pad: bool
    touchdown_detected: bool
    active_engines: int
    restarts_used: int
    packet_dropped: bool = False
    # Optional DM100 3D v2 causal multi-sensor telemetry channels (v1 bit-exact defaults)
    gps_valid: bool = True
    gps_pos_enu_m: tuple[float, float, float] | None = None
    gps_vel_enu_m_s: tuple[float, float, float] | None = None
    attitude_valid: bool = True
    star_tracker_valid: bool = False
    star_tracker_quat_wxyz: tuple[float, float, float, float] | None = None
    radar_alt_valid: bool = False
    radar_range_m: float = 0.0
    radar_range_rate_m_s: float = 0.0
    engine_chamber_pressure_ratio_7: (
        tuple[float, float, float, float, float, float, float] | None
    ) = None
    # Optional DM100 3D v2.3 causal ASDS barge RF datalink (noisy, delayed, dropout-prone)
    deck_datalink_valid: bool = False
    deck_datalink_time_s: float = 0.0
    deck_pos_enu_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    deck_vel_enu_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    deck_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    deck_omega_world_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Optional DM100 3D v3.2 causal hold-down switch, TMR IMU strings & baro altimeter
    hold_down_clamped: bool = False
    has_tmr_imu: bool = False
    gyro_ch2_body_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyro_ch3_body_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    baro_alt_valid: bool = False
    baro_alt_m: float = 0.0


@dataclass(frozen=True, slots=True)
class ActuatorCommand3D:
    """6DOF actuator commands issued by the GNC core to the MuJoCo Plant."""

    throttle_cmd: float = 0.0
    active_engines: int = 0
    gimbal_rad: tuple[float, float] = (0.0, 0.0)
    rcs_torque_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    fin_deflection_rad: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    deploy_fins: bool = False
    deploy_gear: bool = False
    phase: str = "ascent"
    engine_mask_7: tuple[bool, bool, bool, bool, bool, bool, bool] | None = None
    engine_throttles_7: tuple[float, float, float, float, float, float, float] | None = None
    mission_mode: str = "RTLS"
    fdir_state: str = "NOMINAL"
    # Optional DM100 3D v3.2 hold-down release, pad abort & axial RCS ullage settling
    release_hold_down: bool = True
    pad_abort_commanded: bool = False
    ullage_thrust_n: float = 0.0


@dataclass(frozen=True, slots=True)
class ForceTorqueSample3D:
    """World-frame forces [N] and world/body torques [N*m] produced by 3D external forces."""

    force_world_n: tuple[float, float, float]
    torque_body_nm: tuple[float, float, float]
    aero_force_world_n: tuple[float, float, float]
    aero_torque_body_nm: tuple[float, float, float]
    fin_force_world_n: tuple[float, float, float]
    fin_torque_body_nm: tuple[float, float, float]
    fin_hinge_nm: tuple[float, float, float, float]
    thrust_n: float
    main_flow_kg_s: float
    rcs_flow_kg_s: float
    dynamic_pressure_pa: float
    heat_flux_w_m2: float
    mach: float
    total_alpha_deg: float
    aero_roll_deg: float


@dataclass(frozen=True, slots=True)
class ContactSample3D:
    """Post-touchdown 4-leg 3D contact loads, strokes, and hull clearance state."""

    force_world_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    torque_body_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    leg_normal_n: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    leg_stroke_m: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    leg_in_contact: tuple[bool, bool, bool, bool] = (False, False, False, False)
    any_contact: bool = False
    body_ground_collision: bool = False
    contact_load_g: float = 0.0
    asds_deck_contact: bool = False
    ocean_ground_contact: bool = False


@dataclass(frozen=True, slots=True)
class ReplayFrame3D:
    """50 Hz dm100_replay_3d_v1 frame (right-handed ENU meters + unit quaternion wxyz)."""

    time_s: float
    phase: str
    pos_enu_m: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    vel_enu_m_s: tuple[float, float, float]
    omega_body_rad_s: tuple[float, float, float]
    throttle: float
    active_engines: int
    gimbal_rad: tuple[float, float]
    rcs_torque_nm: tuple[float, float, float]
    fin_extension: float
    fin_deflection_rad: tuple[float, float, float, float]
    gear_extension: float
    leg_stroke_m: tuple[float, float, float, float]
    dynamic_pressure_pa: float
    mach: float
    alpha_deg: float
    main_propellant_kg: float
    rcs_propellant_kg: float
    upper_attached: bool
    upper_pos_enu_m: tuple[float, float, float] | None = None
    upper_quat_wxyz: tuple[float, float, float, float] | None = None
    base_pos_enu_m: tuple[float, float, float] | None = None
    cg_station_m: float | None = None
    heat_flux_w_m2: float | None = None
    # Optional dm100_replay_3d_v2 fields (omitted from JSON when None for v1 compat)
    engine_throttles_7: tuple[float, float, float, float, float, float, float] | None = None
    flex_tip_deflection_m: tuple[float, float] | None = None
    gps_blackout: bool | None = None
    fdir_state: str | None = None
    mpc_solve_ms: float | None = None
    ground_effect_force_n: float | None = None
    mpc_predicted_traj_enu: tuple[tuple[float, float, float], ...] | None = None
    # Optional dm100_replay_3d_v2.3 ASDS 6DOF barge pose fields (omitted when None)
    deck_pos_enu_m: tuple[float, float, float] | None = None
    deck_quat_wxyz: tuple[float, float, float, float] | None = None
    deck_vel_enu_m_s: tuple[float, float, float] | None = None
    deck_omega_enu_rad_s: tuple[float, float, float] | None = None
    # Optional dm100_replay_3d_v2 (v5.1.0) crush-core, TPS temperature & ASDS Octagrabber fields
    leg_plastic_crush_m: tuple[float, float, float, float] | None = None
    tps_temp_k: float | None = None
    octagrabber_engaged: bool | None = None
    # Optional v6.0.0 B18 Air-Data Computer AoA gating & exact footpad AGL fields
    foot_agl_m: float | None = None
    adc_aoa_valid: bool | None = None

    def has_v2_fields(self) -> bool:
        """Return True if any dm100_replay_3d_v2 optional field is populated."""
        return (
            self.engine_throttles_7 is not None
            or self.flex_tip_deflection_m is not None
            or self.gps_blackout is not None
            or self.fdir_state is not None
            or self.mpc_solve_ms is not None
            or self.ground_effect_force_n is not None
            or self.mpc_predicted_traj_enu is not None
            or self.deck_pos_enu_m is not None
            or self.leg_plastic_crush_m is not None
            or self.tps_temp_k is not None
            or self.octagrabber_engaged is not None
            or self.foot_agl_m is not None
            or self.adc_aoa_valid is not None
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "time_s": float(self.time_s),
            "phase": self.phase,
            "pos_enu_m": [float(v) for v in self.pos_enu_m],
            "quat_wxyz": [float(v) for v in self.quat_wxyz],
            "vel_enu_m_s": [float(v) for v in self.vel_enu_m_s],
            "omega_body_rad_s": [float(v) for v in self.omega_body_rad_s],
            "throttle": float(self.throttle),
            "active_engines": int(self.active_engines),
            "gimbal_rad": [float(v) for v in self.gimbal_rad],
            "rcs_torque_nm": [float(v) for v in self.rcs_torque_nm],
            "fin_extension": float(self.fin_extension),
            "fin_deflection_rad": [float(v) for v in self.fin_deflection_rad],
            "gear_extension": float(self.gear_extension),
            "leg_stroke_m": [float(v) for v in self.leg_stroke_m],
            "dynamic_pressure_pa": float(self.dynamic_pressure_pa),
            "mach": float(self.mach),
            "alpha_deg": float(self.alpha_deg),
            "main_propellant_kg": float(self.main_propellant_kg),
            "rcs_propellant_kg": float(self.rcs_propellant_kg),
            "upper_attached": bool(self.upper_attached),
            "upper_pos_enu_m": (
                [float(v) for v in self.upper_pos_enu_m]
                if self.upper_pos_enu_m is not None
                else None
            ),
            "upper_quat_wxyz": (
                [float(v) for v in self.upper_quat_wxyz]
                if self.upper_quat_wxyz is not None
                else None
            ),
        }
        if self.base_pos_enu_m is not None:
            payload["base_pos_enu_m"] = [float(v) for v in self.base_pos_enu_m]
        if self.cg_station_m is not None:
            payload["cg_station_m"] = float(self.cg_station_m)
        if self.heat_flux_w_m2 is not None:
            payload["heat_flux_w_m2"] = float(self.heat_flux_w_m2)
        if self.engine_throttles_7 is not None:
            payload["engine_throttles_7"] = [float(v) for v in self.engine_throttles_7]
        if self.flex_tip_deflection_m is not None:
            payload["flex_tip_deflection_m"] = [float(v) for v in self.flex_tip_deflection_m]
        if self.gps_blackout is not None:
            payload["gps_blackout"] = bool(self.gps_blackout)
        if self.fdir_state is not None:
            payload["fdir_state"] = str(self.fdir_state)
        if self.mpc_solve_ms is not None:
            payload["mpc_solve_ms"] = float(self.mpc_solve_ms)
        if self.ground_effect_force_n is not None:
            payload["ground_effect_force_n"] = float(self.ground_effect_force_n)
        if self.mpc_predicted_traj_enu is not None:
            payload["mpc_predicted_traj_enu"] = [
                [float(p[0]), float(p[1]), float(p[2])] for p in self.mpc_predicted_traj_enu
            ]
        if self.deck_pos_enu_m is not None:
            payload["deck_pos_enu_m"] = [float(v) for v in self.deck_pos_enu_m]
        if self.deck_quat_wxyz is not None:
            payload["deck_quat_wxyz"] = [float(v) for v in self.deck_quat_wxyz]
        if self.deck_vel_enu_m_s is not None:
            payload["deck_vel_enu_m_s"] = [float(v) for v in self.deck_vel_enu_m_s]
        if self.deck_omega_enu_rad_s is not None:
            payload["deck_omega_enu_rad_s"] = [float(v) for v in self.deck_omega_enu_rad_s]
        if self.leg_plastic_crush_m is not None:
            payload["leg_plastic_crush_m"] = [float(v) for v in self.leg_plastic_crush_m]
        if self.tps_temp_k is not None:
            payload["tps_temp_k"] = float(self.tps_temp_k)
        if self.octagrabber_engaged is not None:
            payload["octagrabber_engaged"] = bool(self.octagrabber_engaged)
        if self.foot_agl_m is not None:
            payload["foot_agl_m"] = float(self.foot_agl_m)
        if self.adc_aoa_valid is not None:
            payload["adc_aoa_valid"] = bool(self.adc_aoa_valid)
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ReplayFrame3D:
        def _t3(val: Any) -> tuple[float, float, float]:
            return (float(val[0]), float(val[1]), float(val[2]))

        def _t4(val: Any) -> tuple[float, float, float, float]:
            return (float(val[0]), float(val[1]), float(val[2]), float(val[3]))

        def _t7(val: Any) -> tuple[float, float, float, float, float, float, float]:
            return (
                float(val[0]),
                float(val[1]),
                float(val[2]),
                float(val[3]),
                float(val[4]),
                float(val[5]),
                float(val[6]),
            )

        def _t2(val: Any) -> tuple[float, float]:
            return (float(val[0]), float(val[1]))

        raw_traj = raw.get("mpc_predicted_traj_enu")
        parsed_traj = tuple(_t3(pt) for pt in raw_traj) if raw_traj is not None else None

        return cls(
            time_s=float(raw["time_s"]),
            phase=str(raw["phase"]),
            pos_enu_m=_t3(raw["pos_enu_m"]),
            quat_wxyz=_t4(raw["quat_wxyz"]),
            vel_enu_m_s=_t3(raw["vel_enu_m_s"]),
            omega_body_rad_s=_t3(raw["omega_body_rad_s"]),
            throttle=float(raw["throttle"]),
            active_engines=int(raw["active_engines"]),
            gimbal_rad=_t2(raw["gimbal_rad"]),
            rcs_torque_nm=_t3(raw["rcs_torque_nm"]),
            fin_extension=float(raw["fin_extension"]),
            fin_deflection_rad=_t4(raw["fin_deflection_rad"]),
            gear_extension=float(raw["gear_extension"]),
            leg_stroke_m=_t4(raw["leg_stroke_m"]),
            dynamic_pressure_pa=float(raw["dynamic_pressure_pa"]),
            mach=float(raw["mach"]),
            alpha_deg=float(raw["alpha_deg"]),
            main_propellant_kg=float(raw["main_propellant_kg"]),
            rcs_propellant_kg=float(raw["rcs_propellant_kg"]),
            upper_attached=bool(raw["upper_attached"]),
            upper_pos_enu_m=_t3(raw["upper_pos_enu_m"])
            if raw.get("upper_pos_enu_m") is not None
            else None,
            upper_quat_wxyz=_t4(raw["upper_quat_wxyz"])
            if raw.get("upper_quat_wxyz") is not None
            else None,
            base_pos_enu_m=_t3(raw["base_pos_enu_m"])
            if raw.get("base_pos_enu_m") is not None
            else None,
            cg_station_m=float(raw["cg_station_m"])
            if raw.get("cg_station_m") is not None
            else None,
            heat_flux_w_m2=float(raw["heat_flux_w_m2"])
            if raw.get("heat_flux_w_m2") is not None
            else None,
            engine_throttles_7=_t7(raw["engine_throttles_7"])
            if raw.get("engine_throttles_7") is not None
            else None,
            flex_tip_deflection_m=_t2(raw["flex_tip_deflection_m"])
            if raw.get("flex_tip_deflection_m") is not None
            else None,
            gps_blackout=bool(raw["gps_blackout"]) if raw.get("gps_blackout") is not None else None,
            fdir_state=str(raw["fdir_state"]) if raw.get("fdir_state") is not None else None,
            mpc_solve_ms=float(raw["mpc_solve_ms"])
            if raw.get("mpc_solve_ms") is not None
            else None,
            ground_effect_force_n=float(raw["ground_effect_force_n"])
            if raw.get("ground_effect_force_n") is not None
            else None,
            mpc_predicted_traj_enu=parsed_traj,
            deck_pos_enu_m=_t3(raw["deck_pos_enu_m"])
            if raw.get("deck_pos_enu_m") is not None
            else None,
            deck_quat_wxyz=_t4(raw["deck_quat_wxyz"])
            if raw.get("deck_quat_wxyz") is not None
            else None,
            deck_vel_enu_m_s=_t3(raw["deck_vel_enu_m_s"])
            if raw.get("deck_vel_enu_m_s") is not None
            else None,
            deck_omega_enu_rad_s=_t3(raw["deck_omega_enu_rad_s"])
            if raw.get("deck_omega_enu_rad_s") is not None
            else None,
            leg_plastic_crush_m=_t4(raw["leg_plastic_crush_m"])
            if raw.get("leg_plastic_crush_m") is not None
            else None,
            tps_temp_k=float(raw["tps_temp_k"]) if raw.get("tps_temp_k") is not None else None,
            octagrabber_engaged=bool(raw["octagrabber_engaged"])
            if raw.get("octagrabber_engaged") is not None
            else None,
            foot_agl_m=float(raw["foot_agl_m"]) if raw.get("foot_agl_m") is not None else None,
            adc_aoa_valid=bool(raw["adc_aoa_valid"])
            if raw.get("adc_aoa_valid") is not None
            else None,
        )


@dataclass(slots=True)
class GuidanceDiagnostics3D:
    """Optional diagnostic telemetry exported by the 6DOF GNC core."""

    phase: str = "ascent"
    tilt_target_deg: float = 0.0
    roll_deg: float = 0.0
    predicted_iip_xy_m: tuple[float, float] | None = None
    predicted_unpowered_peak_q_pa: float | None = None
    hoverslam_ignition_height_m: float | None = None
    socp_solver_used: bool = False
    socp_solver_status: str = "unused"
    socp_solve_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class ControllerProtocol3D(Protocol):
    """Engine-agnostic 6DOF GNC interface."""

    def step(self, telemetry: TelemetryPacket3D) -> ActuatorCommand3D: ...

    def diagnostics(self) -> GuidanceDiagnostics3D: ...


class PlantProtocol3D(Protocol):
    """Physics backend interface implemented by MuJoCoPlant3D."""

    def telemetry(self) -> TelemetryPacket3D: ...

    def step(self, command: ActuatorCommand3D, duration_s: float) -> None: ...

    @property
    def done(self) -> bool: ...
