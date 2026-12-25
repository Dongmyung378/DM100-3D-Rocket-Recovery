"""3D spherical-Earth Stage 2 700 km circular orbit evaluator + 25 s post-sep 3D trajectory.

Extends DM100 2D `orbit.py` to 3D separation state `(x, y, z, vx, vy, vz)` while:
  1. Preserving bit-for-bit parity with 2D orbital altitude & propellant budget when vy == 0.
  2. Recording a 50 Hz 3D ENU trajectory (`upper_pos_enu_m`, `upper_quat_wxyz`) for the
     configured post-separation window (`25.0 s`, including 4.0 s coast + Stage 2 vacuum
     engine 240 kN ignition and departure) for Unreal Engine 5.4 separation cinematics.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, exp, hypot, pi, radians, sin, sqrt

import numpy as np

from dm100_3d.config import (
    EARTH_EQUATORIAL_SPEED_M_S,
    EARTH_MU_M3_S2,
    EARTH_RADIUS_M,
    G0,
    UpperStageConfig,
)
from dm100_3d.coords import axis_angle_to_quat_wxyz, quat_multiply_wxyz
from dm100_3d.physics.earth_wgs84 import (
    WGS84_MU_M3_S2,
    WGS84_R_MEAN_M,
    audit_j2_orbit_one_rev,
    enu_to_eci_state,
    j2_circular_speed,
    rk4_step_eci_j2,
    wgs84_normal_gravity,
    wgs84_radii_of_curvature,
)


@dataclass(frozen=True, slots=True)
class UpperStageTrajectorySample:
    time_since_sep_s: float
    pos_enu_m: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    engine_lit: bool


@dataclass(frozen=True, slots=True)
class UpperStageOrbitResult:
    orbit_inserted: bool
    target_altitude_km: float
    payload_mass_kg: float
    burn1_duration_s: float
    transfer_perigee_km: float | None
    transfer_apogee_km: float | None
    final_perigee_km: float | None
    final_apogee_km: float | None
    circular_speed_m_s: float | None
    circularization_dv_m_s: float | None
    upper_propellant_remaining_kg: float
    replay_samples: tuple[UpperStageTrajectorySample, ...]
    mean_radius_altitude_km: float | None = None
    mean_eccentricity: float | None = None
    inclination_deg: float | None = None
    fairing_jettisoned: bool = False
    deorbit_propellant_kg: float = 0.0
    peak_axial_g: float | None = None
    # Milestone v7.0 Batch 7.0-A (B11, L11.1-L11.6) 6DOF UPFG, Fairing Gate & SPOUA Deorbit
    burn2_duration_s: float = 0.0
    coast_duration_s: float = 0.0
    nodal_period_s: float | None = None
    inclination_error_deg: float | None = None
    max_tvc_gimbal_deg: float | None = None
    max_attitude_err_deg: float | None = None
    boiloff_lost_kg: float = 0.0
    chilldown_used_kg: float = 0.0
    drag_dv_loss_m_s: float = 0.0
    backpressure_dv_loss_m_s: float = 0.0
    fairing_jettison_alt_km: float | None = None
    fairing_jettison_heat_flux_w_m2: float | None = None
    min_fairing_payload_clearance_m: float | None = None
    deorbit_completed: bool = False
    deorbit_burn_duration_s: float = 0.0
    deorbit_dv_m_s: float = 0.0
    entry_interface_120km_fpa_deg: float | None = None
    entry_interface_speed_m_s: float | None = None
    spoua_footprint_3sigma_km: float | None = None
    casualty_expectation_ec: float | None = None


def _heading_pitch_to_quat_wxyz(
    heading_from_east_rad: float, pitch_from_horiz_rad: float
) -> tuple[float, float, float, float]:
    """Build ENU unit quaternion with body +z_b pointing along (heading, elevation=pitch)."""
    # Tilt +z_b toward +X by (pi/2 - pitch_from_horiz), then yaw around +Z by heading
    tilt_from_vert = 0.5 * pi - pitch_from_horiz_rad
    q_pitch = axis_angle_to_quat_wxyz((0.0, 1.0, 0.0), tilt_from_vert)
    q_yaw = axis_angle_to_quat_wxyz((0.0, 0.0, 1.0), heading_from_east_rad)
    q = quat_multiply_wxyz(q_yaw, q_pitch)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _coast_to_j2_apogee(
    r0: np.ndarray,
    v0: np.ndarray,
    *,
    dt_s: float = 12.0,
    max_time_s: float = 7_000.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Propagate 3D ECI + J2 unpowered coast to true apogee (`r . v` crossing + -> -).

    Handles SECO states with `r . v <= 0` cleanly by coasting through perigee first, then up to
    the ascending-to-descending apogee crossing.
    """
    r = r0.copy()
    v = v0.copy()
    rv_prev = float(r @ v)
    t = 0.0
    while t < max_time_s:
        r_next, v_next = rk4_step_eci_j2(r, v, dt_s)
        rv_next = float(r_next @ v_next)
        if rv_prev > 0.0 and rv_next <= 0.0:
            # Bisect exact apogee crossing inside [0, dt_s]
            lo, hi = 0.0, dt_s
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                rm, vm = rk4_step_eci_j2(r, v, mid)
                if float(rm @ vm) > 0.0:
                    lo = mid
                else:
                    hi = mid
            r_ap, v_ap = rk4_step_eci_j2(r, v, 0.5 * (lo + hi))
            return r_ap, v_ap, float(np.linalg.norm(r_ap))
        r, v = r_next, v_next
        rv_prev = rv_next
        t += dt_s
    return r, v, float(np.linalg.norm(r))


def _evaluate_upper_stage_wgs84_j2(
    *,
    pos_sep_enu_m: tuple[float, float, float],
    vel_sep_enu_m_s: tuple[float, float, float],
    latitude_deg: float,
    settings: UpperStageConfig,
    samples: tuple[UpperStageTrajectorySample, ...],
) -> UpperStageOrbitResult:
    """Exact 3D ECI + WGS84 J2 RK4 2-burn 700 km orbit insertion & 1-rev mean-radius audit."""
    s = settings
    m_inert = s.dry_mass_kg + s.payload_mass_kg
    target_km = s.target_altitude_m / 1000.0
    r_target = WGS84_R_MEAN_M + s.target_altitude_m

    r_eci, v_eci = enu_to_eci_state(pos_sep_enu_m, vel_sep_enu_m_s, latitude_deg)

    # 1. Post-separation ignition coast under 3D ECI + J2 gravity
    dt_coast = 0.2
    for _ in range(int(round(s.ignition_coast_s / dt_coast))):
        r_eci, v_eci = rk4_step_eci_j2(r_eci, v_eci, dt_coast)

    # 2. Burn 1: Steer in instantaneous orbital plane until true J2 transfer apogee >= r_target
    m_prop = s.propellant_mass_kg
    fairing_attached = s.fairing_mass_kg > 0.0
    fairing_jettisoned = False
    peak_axial_g = 0.0
    burn1_s = 0.0
    dt = 0.2
    while m_prop > 0.0 and burn1_s < 520.0:
        r_mag = float(np.linalg.norm(r_eci))
        if fairing_attached and (r_mag - WGS84_R_MEAN_M) >= s.fairing_jettison_alt_m:
            fairing_attached = False
            fairing_jettisoned = True
        v_sq = float(v_eci @ v_eci)
        eps = 0.5 * v_sq - WGS84_MU_M3_S2 / r_mag
        h_vec = np.cross(r_eci, v_eci)
        h_mag = float(np.linalg.norm(h_vec))
        step_dt = dt
        if eps < 0.0:
            a_osc = -WGS84_MU_M3_S2 / (2.0 * eps)
            e_osc = sqrt(max(0.0, 1.0 + 2.0 * eps * h_mag * h_mag / (WGS84_MU_M3_S2**2)))
            ra_osc = a_osc * (1.0 + e_osc)
            if ra_osc >= r_target - 40_000.0:
                _, _, ra_j2 = _coast_to_j2_apogee(r_eci, v_eci, dt_s=20.0)
                if ra_j2 >= r_target:
                    break
                if ra_j2 > r_target - 80_000.0:
                    step_dt = 0.02
            elif ra_osc > r_target - 140_000.0:
                step_dt = 0.05
        else:
            break

        u_r = r_eci / r_mag
        if h_mag > 1e-3:
            u_n = h_vec / h_mag
            u_t = np.cross(u_n, u_r)
            u_t /= max(float(np.linalg.norm(u_t)), 1e-12)
        else:
            u_t = v_eci / max(sqrt(v_sq), 1.0)

        m_fair = s.fairing_mass_kg if fairing_attached else 0.0
        mass = m_inert + m_fair + m_prop
        thrust_cur = s.vacuum_thrust_n
        if s.use_peg_guidance and s.max_axial_g > 0.0:
            thrust_cur = min(thrust_cur, s.max_axial_g * G0 * mass)
        a_thr_mag = thrust_cur / mass
        peak_axial_g = max(peak_axial_g, a_thr_mag / G0)

        if s.use_peg_guidance:
            # Closed-loop Powered Explicit Guidance (PEG) pitch steering:
            # Keeps perigee safely above atmosphere while minimizing cosine/gravity steering loss.
            v_r = float(r_eci @ v_eci) / r_mag
            v_t = h_mag / r_mag
            alt_m = r_mag - WGS84_R_MEAN_M
            g_eff = WGS84_MU_M3_S2 / (r_mag * r_mag) - (v_t * v_t) / r_mag
            # Target smooth radial climb rate tapering to ~0 near transfer insertion
            h_safe = 185_000.0
            v_r_tgt = max(0.0, min(420.0, (h_safe - alt_m) * 0.0042))
            t_hor = max(12.0, min(55.0, (7_850.0 - v_t) / max(a_thr_mag, 5.0)))
            a_r_cmd = g_eff + (v_r_tgt - v_r) / t_hor
            sin_p = max(-0.08, min(0.38, a_r_cmd / max(a_thr_mag, 1.0)))
            cos_p = sqrt(max(0.0, 1.0 - sin_p * sin_p))
            a_thr = a_thr_mag * (sin_p * u_r + cos_p * u_t)
        else:
            pitch_rad = radians(max(0.0, 14.0 - 0.06 * burn1_s))
            a_thr = a_thr_mag * (sin(pitch_rad) * u_r + cos(pitch_rad) * u_t)

        mdot_cur = thrust_cur / (s.vacuum_isp_s * G0)
        r_eci, v_eci = rk4_step_eci_j2(r_eci, v_eci, step_dt, a_thr)
        m_prop = max(0.0, m_prop - mdot_cur * step_dt)
        burn1_s += step_dt

    r_mag = float(np.linalg.norm(r_eci))
    v_sq = float(v_eci @ v_eci)
    eps = 0.5 * v_sq - WGS84_MU_M3_S2 / r_mag
    if eps >= 0.0 or m_prop <= 0.0:
        return UpperStageOrbitResult(
            orbit_inserted=False,
            target_altitude_km=target_km,
            payload_mass_kg=s.payload_mass_kg,
            burn1_duration_s=burn1_s,
            transfer_perigee_km=None,
            transfer_apogee_km=None,
            final_perigee_km=None,
            final_apogee_km=None,
            circular_speed_m_s=None,
            circularization_dv_m_s=None,
            upper_propellant_remaining_kg=0.0,
            replay_samples=samples,
            mean_radius_altitude_km=None,
            mean_eccentricity=None,
            fairing_jettisoned=fairing_jettisoned,
            deorbit_propellant_kg=0.0,
            peak_axial_g=peak_axial_g if peak_axial_g > 0.0 else None,
        )

    h_mag = float(np.linalg.norm(np.cross(r_eci, v_eci)))
    a_tr = -WGS84_MU_M3_S2 / (2.0 * eps)
    e_tr = sqrt(max(0.0, 1.0 + 2.0 * eps * h_mag * h_mag / (WGS84_MU_M3_S2**2)))
    rp_tr = a_tr * (1.0 - e_tr)

    # 3. Coast in 3D ECI + J2 to exact transfer apogee and circularize with J2-compensated speed
    r_ap, v_ap, ra_j2 = _coast_to_j2_apogee(r_eci, v_eci, dt_s=10.0)
    u_r_ap = r_ap / ra_j2
    h_ap = np.cross(r_ap, v_ap)
    u_n_ap = h_ap / max(float(np.linalg.norm(h_ap)), 1e-12)
    u_t_ap = np.cross(u_n_ap, u_r_ap)
    u_t_ap /= max(float(np.linalg.norm(u_t_ap)), 1e-12)

    sin_lat_ap = float(r_ap[2]) / ra_j2
    v_circ = j2_circular_speed(ra_j2, sin_lat_ap)
    v_target_vec = v_circ * u_t_ap
    dv_circ = float(np.linalg.norm(v_target_vec - v_ap))

    m_fair_circ = s.fairing_mass_kg if fairing_attached else 0.0
    m_before = m_inert + m_fair_circ + m_prop
    m_after = m_before / exp(dv_circ / (s.vacuum_isp_s * G0))
    prop_rem = m_after - (m_inert + m_fair_circ)

    # Controlled Stage-2 ocean deorbit propellant reserve (after payload release at 700 km)
    m_deorbit = (
        s.dry_mass_kg * (exp(s.deorbit_dv_m_s / (s.vacuum_isp_s * G0)) - 1.0)
        if s.deorbit_dv_m_s > 0.0
        else 0.0
    )

    # 4. Propagate 1 full J2 orbit via RK4 to audit mean radius and mean eccentricity
    audit = audit_j2_orbit_one_rev(r_ap, v_target_vec, dt_s=10.0)
    tol_km = s.altitude_tolerance_m / 1000.0
    ok = (
        (prop_rem > m_deorbit)
        and (abs(audit.mean_altitude_km - target_km) <= tol_km)
        and (audit.mean_eccentricity < 0.005)
    )

    from math import acos, degrees

    incl_deg = degrees(acos(max(-1.0, min(1.0, float(u_n_ap[2])))))

    return UpperStageOrbitResult(
        orbit_inserted=bool(ok),
        target_altitude_km=target_km,
        payload_mass_kg=s.payload_mass_kg,
        burn1_duration_s=burn1_s,
        transfer_perigee_km=(rp_tr - WGS84_R_MEAN_M) / 1000.0,
        transfer_apogee_km=(ra_j2 - WGS84_R_MEAN_M) / 1000.0,
        final_perigee_km=audit.min_altitude_km if ok else (rp_tr - WGS84_R_MEAN_M) / 1000.0,
        final_apogee_km=audit.max_altitude_km,
        circular_speed_m_s=v_circ,
        circularization_dv_m_s=dv_circ,
        upper_propellant_remaining_kg=max(0.0, prop_rem),
        replay_samples=samples,
        mean_radius_altitude_km=audit.mean_altitude_km,
        mean_eccentricity=audit.mean_eccentricity,
        inclination_deg=incl_deg,
        fairing_jettisoned=fairing_jettisoned,
        deorbit_propellant_kg=m_deorbit,
        peak_axial_g=peak_axial_g if peak_axial_g > 0.0 else None,
    )


def evaluate_upper_stage_orbit_3d(
    *,
    pos_sep_enu_m: tuple[float, float, float],
    vel_sep_enu_m_s: tuple[float, float, float],
    latitude_deg: float = 37.0,
    settings: UpperStageConfig | None = None,
    replay_hz: float = 50.0,
    use_wgs84_j2: bool = False,
    launch_longitude_deg: float | None = None,
    epoch_gmst_rad: float | None = None,
    f107_sfu: float | None = None,
    ap_index: float | None = None,
) -> UpperStageOrbitResult:
    """Evaluate 3D 2-burn 700 km circular orbit insertion and record 25 s separation trajectory."""
    s = settings or UpperStageConfig()
    if s.use_v70_6dof_upfg:
        from dm100_3d._backend import get_cpp_backend

        cpp = get_cpp_backend()
        if cpp is not None and hasattr(cpp, "evaluate_stage2_6dof_upfg"):
            lon_eff = (
                s.launch_longitude_deg if launch_longitude_deg is None else launch_longitude_deg
            )
            gmst_eff = s.epoch_gmst_rad if epoch_gmst_rad is None else epoch_gmst_rad
            f107_eff = 150.0 if f107_sfu is None else f107_sfu
            ap_eff = 15.0 if ap_index is None else ap_index
            raw = cpp.evaluate_stage2_6dof_upfg(
                tuple(float(v) for v in pos_sep_enu_m),
                tuple(float(v) for v in vel_sep_enu_m_s),
                {
                    "dry_mass_kg": float(s.dry_mass_kg),
                    "propellant_mass_kg": float(s.propellant_mass_kg),
                    "payload_mass_kg": float(s.payload_mass_kg),
                    "fairing_mass_kg": float(s.fairing_mass_kg),
                    "fairing_jettison_min_alt_m": 95_000.0,
                    "fairing_max_heat_flux_w_m2": 1_135.0,
                    "fairing_max_q_pa": 15.0,
                    "vacuum_thrust_n": float(s.vacuum_thrust_n),
                    "vacuum_isp_s": float(s.vacuum_isp_s),
                    "target_altitude_m": float(s.target_altitude_m),
                    "altitude_tolerance_m": float(s.altitude_tolerance_m),
                    "target_inclination_deg": float(s.target_inclination_deg),
                    "ignition_coast_s": float(s.ignition_coast_s),
                    "max_axial_g": float(s.max_axial_g),
                    "f107_sfu": float(f107_eff),
                    "ap_index": float(ap_eff),
                    "launch_latitude_deg": float(latitude_deg),
                    "launch_longitude_deg": float(lon_eff),
                    "epoch_gmst_rad": float(gmst_eff),
                    "execute_controlled_deorbit": bool(s.execute_controlled_deorbit),
                    "replay_post_sep_duration_s": float(s.replay_post_sep_duration_s),
                    "replay_hz": float(replay_hz),
                    "v90_upfg_loft_mode": bool(s.v90_upfg_loft_mode),
                },
            )
            samps = tuple(
                UpperStageTrajectorySample(
                    time_since_sep_s=float(t_s),
                    pos_enu_m=(float(p[0]), float(p[1]), float(p[2])),
                    quat_wxyz=(float(q[0]), float(q[1]), float(q[2]), float(q[3])),
                    engine_lit=bool(lit),
                )
                for t_s, p, q, lit in raw["replay_samples"]
            )
            return UpperStageOrbitResult(
                orbit_inserted=bool(raw["orbit_inserted"]),
                target_altitude_km=float(raw["target_altitude_km"]),
                payload_mass_kg=float(raw["payload_mass_kg"]),
                burn1_duration_s=float(raw["burn1_duration_s"]),
                transfer_perigee_km=float(raw["transfer_perigee_km"]),
                transfer_apogee_km=float(raw["transfer_apogee_km"]),
                final_perigee_km=float(raw["final_perigee_km"]),
                final_apogee_km=float(raw["final_apogee_km"]),
                circular_speed_m_s=float(raw["circular_speed_m_s"]),
                circularization_dv_m_s=float(raw["circularization_dv_m_s"]),
                upper_propellant_remaining_kg=float(raw["upper_propellant_remaining_kg"]),
                replay_samples=samps,
                mean_radius_altitude_km=float(raw["mean_radius_altitude_km"]),
                mean_eccentricity=float(raw["mean_eccentricity"]),
                inclination_deg=float(raw["inclination_deg"]),
                fairing_jettisoned=bool(raw["fairing_jettisoned"]),
                deorbit_propellant_kg=float(raw["deorbit_propellant_kg"]),
                peak_axial_g=float(raw["peak_axial_g"]),
                burn2_duration_s=float(raw["burn2_duration_s"]),
                coast_duration_s=float(raw["coast_duration_s"]),
                nodal_period_s=float(raw["nodal_period_s"]),
                inclination_error_deg=float(raw["inclination_error_deg"]),
                max_tvc_gimbal_deg=float(raw["max_tvc_gimbal_deg"]),
                max_attitude_err_deg=float(raw["max_attitude_err_deg"]),
                boiloff_lost_kg=float(raw["boiloff_lost_kg"]),
                chilldown_used_kg=float(raw["chilldown_used_kg"]),
                drag_dv_loss_m_s=float(raw["drag_dv_loss_m_s"]),
                backpressure_dv_loss_m_s=float(raw["backpressure_dv_loss_m_s"]),
                fairing_jettison_alt_km=float(raw["fairing_jettison_alt_km"]),
                fairing_jettison_heat_flux_w_m2=float(raw["fairing_jettison_heat_flux_w_m2"]),
                min_fairing_payload_clearance_m=float(raw["min_fairing_payload_clearance_m"]),
                deorbit_completed=bool(raw["deorbit_completed"]),
                deorbit_burn_duration_s=float(raw["deorbit_burn_duration_s"]),
                deorbit_dv_m_s=float(raw["deorbit_dv_m_s"]),
                entry_interface_120km_fpa_deg=float(raw["entry_interface_120km_fpa_deg"]),
                entry_interface_speed_m_s=float(raw["entry_interface_speed_m_s"]),
                spoua_footprint_3sigma_km=float(raw["spoua_footprint_3sigma_km"]),
                casualty_expectation_ec=float(raw["casualty_expectation_ec"]),
            )
    x_sep, y_sep, z_sep = (
        float(pos_sep_enu_m[0]),
        float(pos_sep_enu_m[1]),
        float(pos_sep_enu_m[2]),
    )
    vx_sep, vy_sep, vz_sep = (
        float(vel_sep_enu_m_s[0]),
        float(vel_sep_enu_m_s[1]),
        float(vel_sep_enu_m_s[2]),
    )

    # 1. Record local-ENU 50 Hz visual trajectory over [0, replay_post_sep_duration_s]
    rec_dt = 1.0 / max(replay_hz, 1.0)
    n_rec = int(round(s.replay_post_sep_duration_s / rec_dt))
    p_rec = np.array([x_sep, y_sep, z_sep], dtype=np.float64)
    v_rec = np.array([vx_sep, vy_sep, vz_sep], dtype=np.float64)
    m_prop_rec = s.propellant_mass_kg
    m_inert = s.dry_mass_kg + s.payload_mass_kg
    mdot = s.vacuum_thrust_n / (s.vacuum_isp_s * G0)
    horiz_spd0 = hypot(vx_sep, vy_sep)
    heading_rad = atan2(vy_sep, vx_sep) if horiz_spd0 > 1e-3 else 0.0
    hx, hy = cos(heading_rad), sin(heading_rad)

    samples: list[UpperStageTrajectorySample] = []
    for step_idx in range(n_rec + 1):
        t_rel = step_idx * rec_dt
        lit = t_rel >= s.ignition_coast_s and m_prop_rec > 0.0
        burn_t = max(0.0, t_rel - s.ignition_coast_s)
        pitch_rad = radians(max(0.0, 14.0 - 0.06 * burn_t))
        v_h = hypot(float(v_rec[0]), float(v_rec[1]))
        gamma_rad = atan2(float(v_rec[2]), max(v_h, 1.0))
        if not lit:
            q_now = _heading_pitch_to_quat_wxyz(heading_rad, gamma_rad)
        else:
            u_b = min(1.0, burn_t / 1.8)
            w_b = u_b * u_b * (3.0 - 2.0 * u_b)
            pitch_vis = gamma_rad + w_b * (pitch_rad - gamma_rad)
            q_now = _heading_pitch_to_quat_wxyz(heading_rad, pitch_vis)

        samples.append(
            UpperStageTrajectorySample(
                time_since_sep_s=t_rel,
                pos_enu_m=(float(p_rec[0]), float(p_rec[1]), float(p_rec[2])),
                quat_wxyz=q_now,
                engine_lit=lit,
            )
        )
        if step_idx == n_rec:
            break

        if use_wgs84_j2:
            h_rec = max(float(p_rec[2]), 0.0)
            g_loc = wgs84_normal_gravity(latitude_deg, h_rec)
            r_m, r_n = wgs84_radii_of_curvature(latitude_deg)
            a_cent = (float(v_rec[0]) ** 2) / (r_n + h_rec) + (float(v_rec[1]) ** 2) / (r_m + h_rec)
        else:
            r_loc = EARTH_RADIUS_M + max(float(p_rec[2]), 0.0)
            g_loc = EARTH_MU_M3_S2 / (r_loc * r_loc)
            a_cent = (float(v_rec[0]) ** 2 + float(v_rec[1]) ** 2) / r_loc
        ax = 0.0
        ay = 0.0
        az = -g_loc + a_cent
        if lit:
            m_fair_rec = (
                s.fairing_mass_kg
                if (s.fairing_mass_kg > 0.0 and float(p_rec[2]) < s.fairing_jettison_alt_m)
                else 0.0
            )
            mass_rec = m_inert + m_fair_rec + m_prop_rec
            a_thr = s.vacuum_thrust_n / mass_rec
            ax += a_thr * cos(pitch_rad) * hx
            ay += a_thr * cos(pitch_rad) * hy
            az += a_thr * sin(pitch_rad)
            m_prop_rec = max(0.0, m_prop_rec - mdot * rec_dt)
        p_rec += v_rec * rec_dt + 0.5 * np.array([ax, ay, az]) * (rec_dt * rec_dt)
        v_rec += np.array([ax, ay, az]) * rec_dt

    if use_wgs84_j2:
        return _evaluate_upper_stage_wgs84_j2(
            pos_sep_enu_m=pos_sep_enu_m,
            vel_sep_enu_m_s=vel_sep_enu_m_s,
            latitude_deg=latitude_deg,
            settings=s,
            samples=tuple(samples),
        )

    # 2. Exact spherical-Earth 2-burn orbital insertion check (matches DM100 2D orbit.py when vy=0)
    r = EARTH_RADIUS_M + max(z_sep, 0.0)
    v_earth = EARTH_EQUATORIAL_SPEED_M_S * cos(radians(latitude_deg))
    vt_east = vx_sep + v_earth
    vt = hypot(vt_east, vy_sep)
    vr = vz_sep

    dt_coast = 0.2
    for _ in range(int(round(s.ignition_coast_s / dt_coast))):
        g_loc = EARTH_MU_M3_S2 / (r * r)
        ar = -g_loc + (vt * vt) / r
        at = -(vr * vt) / r
        vr += ar * dt_coast
        vt += at * dt_coast
        r += vr * dt_coast

    m_prop = s.propellant_mass_kg
    r_target = EARTH_RADIUS_M + s.target_altitude_m
    dt = 0.2
    burn1_s = 0.0
    fairing_attached_leg = s.fairing_mass_kg > 0.0
    fairing_jettisoned_leg = False
    peak_axial_g_leg = 0.0

    while m_prop > 0.0 and burn1_s < 460.0:
        if fairing_attached_leg and (r - EARTH_RADIUS_M) >= s.fairing_jettison_alt_m:
            fairing_attached_leg = False
            fairing_jettisoned_leg = True

        v2 = vr * vr + vt * vt
        eps = 0.5 * v2 - EARTH_MU_M3_S2 / r
        h_ang = r * vt
        step_dt = dt
        if eps < 0.0:
            a_orb = -EARTH_MU_M3_S2 / (2.0 * eps)
            e = sqrt(max(0.0, 1.0 + 2.0 * eps * h_ang * h_ang / (EARTH_MU_M3_S2**2)))
            ra = a_orb * (1.0 + e)
            if ra >= r_target:
                break
            if ra > r_target - 120_000.0:
                step_dt = 0.02
        else:
            break

        m_fair_leg = s.fairing_mass_kg if fairing_attached_leg else 0.0
        mass = m_inert + m_fair_leg + m_prop
        thrust_leg = s.vacuum_thrust_n
        mdot_leg = mdot
        if s.use_peg_guidance and s.max_axial_g > 0.0:
            max_thr_g = mass * s.max_axial_g * G0
            if thrust_leg > max_thr_g:
                scale_leg = max_thr_g / thrust_leg
                thrust_leg = max_thr_g
                mdot_leg = mdot * scale_leg
            peak_axial_g_leg = max(peak_axial_g_leg, thrust_leg / (mass * G0))
        pitch_rad = radians(max(0.0, 14.0 - 0.06 * burn1_s))
        ar = (thrust_leg * sin(pitch_rad)) / mass - EARTH_MU_M3_S2 / (r * r) + (vt * vt) / r
        at = (thrust_leg * cos(pitch_rad)) / mass - (vr * vt) / r
        vr += ar * step_dt
        vt += at * step_dt
        r += vr * step_dt
        m_prop = max(0.0, m_prop - mdot_leg * step_dt)
        burn1_s += step_dt

    v_end = hypot(vr, vt)
    eps = 0.5 * v_end * v_end - EARTH_MU_M3_S2 / r
    h_ang = r * vt
    target_km = s.target_altitude_m / 1000.0
    if eps >= 0.0 or m_prop <= 0.0:
        return UpperStageOrbitResult(
            orbit_inserted=False,
            target_altitude_km=target_km,
            payload_mass_kg=s.payload_mass_kg,
            burn1_duration_s=burn1_s,
            transfer_perigee_km=None,
            transfer_apogee_km=None,
            final_perigee_km=None,
            final_apogee_km=None,
            circular_speed_m_s=None,
            circularization_dv_m_s=None,
            upper_propellant_remaining_kg=0.0,
            replay_samples=tuple(samples),
            fairing_jettisoned=fairing_jettisoned_leg,
            peak_axial_g=peak_axial_g_leg if peak_axial_g_leg > 0.0 else None,
        )

    a_orb = -EARTH_MU_M3_S2 / (2.0 * eps)
    e = sqrt(max(0.0, 1.0 + 2.0 * eps * h_ang * h_ang / (EARTH_MU_M3_S2**2)))
    ra = a_orb * (1.0 + e)
    rp = a_orb * (1.0 - e)

    v_at_ra = sqrt(max(0.0, EARTH_MU_M3_S2 * (2.0 / ra - 1.0 / a_orb)))
    v_circ = sqrt(EARTH_MU_M3_S2 / ra)
    dv_circ = max(0.0, v_circ - v_at_ra)
    m_fair_circ_leg = s.fairing_mass_kg if fairing_attached_leg else 0.0
    m_before = m_inert + m_fair_circ_leg + m_prop
    m_after = m_before / exp(dv_circ / (s.vacuum_isp_s * G0))
    prop_rem = m_after - (m_inert + m_fair_circ_leg)
    m_deorbit_leg = (
        s.dry_mass_kg * (exp(s.deorbit_dv_m_s / (s.vacuum_isp_s * G0)) - 1.0)
        if s.deorbit_dv_m_s > 0.0
        else 0.0
    )
    alt_km = (ra - EARTH_RADIUS_M) / 1000.0
    tol_km = s.altitude_tolerance_m / 1000.0
    ok = (prop_rem > m_deorbit_leg) and (abs(alt_km - target_km) <= tol_km)

    return UpperStageOrbitResult(
        orbit_inserted=bool(ok),
        target_altitude_km=target_km,
        payload_mass_kg=s.payload_mass_kg,
        burn1_duration_s=burn1_s,
        transfer_perigee_km=(rp - EARTH_RADIUS_M) / 1000.0,
        transfer_apogee_km=alt_km,
        final_perigee_km=alt_km if ok else (rp - EARTH_RADIUS_M) / 1000.0,
        final_apogee_km=alt_km,
        circular_speed_m_s=v_circ,
        circularization_dv_m_s=dv_circ,
        upper_propellant_remaining_kg=max(0.0, prop_rem),
        replay_samples=tuple(samples),
        fairing_jettisoned=fairing_jettisoned_leg,
        deorbit_propellant_kg=m_deorbit_leg,
        peak_axial_g=peak_axial_g_leg if peak_axial_g_leg > 0.0 else None,
    )
