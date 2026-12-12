"""Pure Python/NumPy mirror of `cpp/include/dm100/fsw/cbf_safety_filter.hpp`.

Implements Dykstra's alternating projection algorithm for the exact 3-DOF translational +
rotational CBF-QP with unconditional zero-regression fallback (`delta_rl = 0`).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, sin, sqrt, tan


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _smoothstep(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def _v3_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v3_norm(a: tuple[float, float, float]) -> float:
    return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v3_add(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v3_sub(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


@dataclass(frozen=True, slots=True)
class CbfFilterInput:
    u_des_enu: tuple[float, float, float]
    u_nominal_enu: tuple[float, float, float]
    p_rel_xy: tuple[float, float]
    h_rel_m: float
    v_rel_xy: tuple[float, float]
    vz_rel_m_s: float
    a_aero_enu: tuple[float, float, float]
    deck_normal_enu: tuple[float, float, float] = (0.0, 0.0, 1.0)
    gravity_m_s2: float = 9.80665
    a_min_m_s2: float = 5.0
    a_max_m_s2: float = 22.0
    max_tilt_rad: float = 0.20
    v_td_target_m_s: float = 0.85
    pad_safe_radius_m: float = 2.0
    dt_s: float = 0.02
    asds_mode: bool = False
    has_prev_u: bool = False
    prev_u_enu: tuple[float, float, float] = (0.0, 0.0, 9.81)
    prev_theta_dot_rad_s: tuple[float, float] = (0.0, 0.0)
    max_tilt_rate_rad_s: float = 0.17453292519943295
    max_tilt_accel_rad_s2: float = 0.06981317007977318
    use_v60_cbf_hardening: bool = False
    has_body_attitude: bool = False
    body_tilt_xy_rad: tuple[float, float] = (0.0, 0.0)
    body_tilt_rate_xy_rad_s: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True, slots=True)
class CbfFilterOutput:
    u_safe_enu: tuple[float, float, float]
    intervened: bool
    fallback_used: bool
    vert_barrier_active: bool
    lat_barrier_active: bool
    cone_barrier_active: bool
    rot_barrier_active: bool
    correction_norm_m_s2: float
    h_vert_m: float
    h_lat_m: float
    next_theta_dot_rad_s: tuple[float, float]
    dykstra_iters: int


class CbfSafetyFilter3D:
    """Bit-aligned Python mirror of `dm100::fsw::CbfSafetyFilter3DCpp`."""

    MAX_DYKSTRA_ITERS = 24
    TOL = 1e-7

    @staticmethod
    def project_soc_cone(
        u: tuple[float, float, float],
        n_unit: tuple[float, float, float],
        tan_th: float,
    ) -> tuple[float, float, float]:
        z = _v3_dot(u, n_unit)
        perp = (u[0] - z * n_unit[0], u[1] - z * n_unit[1], u[2] - z * n_unit[2])
        r = _v3_norm(perp)
        if r <= tan_th * z and z >= 0.0:
            return u
        if r <= -z / max(tan_th, 1e-9):
            return (0.0, 0.0, 0.0)
        inv_s2 = 1.0 / (1.0 + tan_th * tan_th)
        z_p = max(0.0, (z + tan_th * r) * inv_s2)
        r_p = tan_th * z_p
        if r < 1e-12:
            return (z_p * n_unit[0], z_p * n_unit[1], z_p * n_unit[2])
        scale = r_p / r
        return (
            z_p * n_unit[0] + scale * perp[0],
            z_p * n_unit[1] + scale * perp[1],
            z_p * n_unit[2] + scale * perp[2],
        )

    @classmethod
    def filter(cls, inp: CbfFilterInput) -> CbfFilterOutput:
        def _fin3(v: tuple[float, float, float]) -> bool:
            return isfinite(v[0]) and isfinite(v[1]) and isfinite(v[2])

        if (
            not _fin3(inp.u_des_enu)
            or not _fin3(inp.u_nominal_enu)
            or not isfinite(inp.a_min_m_s2)
            or not isfinite(inp.a_max_m_s2)
            or inp.a_max_m_s2 <= 1.0
        ):
            return CbfFilterOutput(
                u_safe_enu=inp.u_nominal_enu,
                intervened=True,
                fallback_used=True,
                vert_barrier_active=False,
                lat_barrier_active=False,
                cone_barrier_active=False,
                rot_barrier_active=False,
                correction_norm_m_s2=0.0,
                h_vert_m=0.0,
                h_lat_m=0.0,
                next_theta_dot_rad_s=(0.0, 0.0),
                dykstra_iters=0,
            )

        a_min = max(0.5, inp.a_min_m_s2)
        a_max = max(a_min + 0.5, inp.a_max_m_s2)
        th_c = _clamp(inp.max_tilt_rad, 0.005, 0.65)
        tan_th = tan(th_c)
        cos_th = cos(th_c)
        n_norm = _v3_norm(inp.deck_normal_enu)
        n_unit = (
            (
                inp.deck_normal_enu[0] / n_norm,
                inp.deck_normal_enu[1] / n_norm,
                inp.deck_normal_enu[2] / n_norm,
            )
            if n_norm > 1e-9
            else (0.0, 0.0, 1.0)
        )
        # Certified nominal containment: never fight a valid u_nominal's tilt cone
        z_nom_c = _v3_dot(inp.u_nominal_enu, n_unit)
        if z_nom_c > 1.0:
            p_nom_c = (
                inp.u_nominal_enu[0] - z_nom_c * n_unit[0],
                inp.u_nominal_enu[1] - z_nom_c * n_unit[1],
                inp.u_nominal_enu[2] - z_nom_c * n_unit[2],
            )
            tan_nom = _v3_norm(p_nom_c) / z_nom_c
            if tan_nom > tan_th:
                tan_th = min(tan_nom + 1e-4, 0.55)

        # 1. Vertical Stopping-Distance HOCBF
        a_dec_safe = max(1.5, 0.88 * (a_max * cos_th - inp.gravity_m_s2))
        v_down_ex = max(0.0, -inp.vz_rel_m_s - inp.v_td_target_m_s)
        h_vert = inp.h_rel_m - (v_down_ex * v_down_ex) / (2.0 * a_dec_safe)

        uz_min = a_min * cos_th
        uz_max = a_max
        vert_active = False
        if inp.use_v60_cbf_hardening:
            if v_down_ex > 0.10 and h_vert < 26.0:
                w_v = _smoothstep((26.0 - h_vert) / 10.0) * _smoothstep((v_down_ex - 0.10) / 0.25)
                rhs = (-inp.vz_rel_m_s - 1.60 * h_vert) * a_dec_safe / max(v_down_ex, 0.35)
                uz_cbf = inp.gravity_m_s2 - inp.a_aero_enu[2] + rhs
                if h_vert >= 0.0 and inp.u_nominal_enu[2] >= uz_min:
                    uz_cbf = min(uz_cbf, inp.u_nominal_enu[2])
                uz_blend = (1.0 - w_v) * uz_min + w_v * uz_cbf
                if uz_blend > uz_min:
                    uz_min = min(uz_blend, a_max)
                    vert_active = True
        elif v_down_ex > 0.25 and h_vert < 18.0:
            rhs = (-inp.vz_rel_m_s - 1.60 * h_vert) * a_dec_safe / max(v_down_ex, 0.35)
            uz_cbf = inp.gravity_m_s2 - inp.a_aero_enu[2] + rhs
            if h_vert >= 0.0 and inp.u_nominal_enu[2] >= uz_min:
                uz_cbf = min(uz_cbf, inp.u_nominal_enu[2])
            if uz_cbf > uz_min:
                uz_min = min(uz_cbf, a_max)
                vert_active = True
        if inp.h_rel_m < 15.0 and inp.vz_rel_m_s > 0.15:
            uz_cap = inp.gravity_m_s2 - inp.a_aero_enu[2] - 1.5 * (inp.vz_rel_m_s - 0.10)
            uz_max = max(uz_min, min(uz_max, uz_cap))
        if uz_min > uz_max:
            uz_min = uz_max

        # 2. Lateral Funnel CBF Half-Space
        tau_br = 2.0
        tan_gs = 0.35
        gamma_xy = 1.25
        r_safe = max(1.5, inp.pad_safe_radius_m) + tan_gs * max(0.0, inp.h_rel_m)
        p_stop = (
            inp.p_rel_xy[0] + tau_br * inp.v_rel_xy[0],
            inp.p_rel_xy[1] + tau_br * inp.v_rel_xy[1],
        )
        r_stop = hypot(p_stop[0], p_stop[1])
        h_lat = r_safe - r_stop

        use_lat_hs = False
        n_r = (0.0, 0.0)
        b_r = 1e9
        lat_start_frac = 0.55 if inp.use_v60_cbf_hardening else 0.75
        if r_stop > lat_start_frac * r_safe and r_stop > 0.5:
            n_r = (p_stop[0] / r_stop, p_stop[1] / r_stop)
            vr_dot = n_r[0] * inp.v_rel_xy[0] + n_r[1] * inp.v_rel_xy[1]
            a_aero_r = n_r[0] * inp.a_aero_enu[0] + n_r[1] * inp.a_aero_enu[1]
            b_r = (gamma_xy * h_lat + tan_gs * inp.vz_rel_m_s - vr_dot) / tau_br - a_aero_r
            b_r = max(b_r, -a_max * sin(_clamp(inp.max_tilt_rad, 0.01, 0.65)))
            if inp.use_v60_cbf_hardening:
                w_lat = _smoothstep((r_stop - 0.55 * r_safe) / max(0.20 * r_safe, 0.5))
                b_r += (1.0 - w_lat) * 20.0
            if h_lat >= 0.0:
                nom_r = n_r[0] * inp.u_nominal_enu[0] + n_r[1] * inp.u_nominal_enu[1]
                b_r = max(b_r, nom_r)
            use_lat_hs = True

        # 3. Rotational CBF trust box (always contains certified u_nominal)
        use_rot_box = False
        th_lo = [-1.0, -1.0]
        th_hi = [1.0, 1.0]
        prev_th = (0.0, 0.0)
        dt = max(inp.dt_s, 1e-3)
        nom_th = (
            atan2(inp.u_nominal_enu[0], max(inp.u_nominal_enu[2], 1.0)),
            atan2(inp.u_nominal_enu[1], max(inp.u_nominal_enu[2], 1.0)),
        )
        if inp.has_prev_u and inp.prev_u_enu[2] > 1.0:
            prev_th = (
                atan2(inp.prev_u_enu[0], inp.prev_u_enu[2]),
                atan2(inp.prev_u_enu[1], inp.prev_u_enu[2]),
            )
            w_lim = max(0.02, inp.max_tilt_rate_rad_s)
            a_lim = max(0.01, inp.max_tilt_accel_rad_s2)
            for k in range(2):
                wd_lo = max(-w_lim, inp.prev_theta_dot_rad_s[k] - a_lim * dt)
                wd_hi = min(w_lim, inp.prev_theta_dot_rad_s[k] + a_lim * dt)
                th_lo[k] = min(prev_th[k] + wd_lo * dt, nom_th[k])
                th_hi[k] = max(prev_th[k] + wd_hi * dt, nom_th[k])
            use_rot_box = True
        if inp.use_v60_cbf_hardening and inp.has_body_attitude:
            th_lim = _clamp(inp.max_tilt_rad, 0.02, 0.65)
            w_lim = max(0.02, inp.max_tilt_rate_rad_s)
            a_lim = max(0.01, inp.max_tilt_accel_rad_s2)
            for k in range(2):
                th_b = inp.body_tilt_xy_rad[k]
                om_b = inp.body_tilt_rate_xy_rad_s[k]
                om_lo_hocbf = max(-w_lim, -2.0 * (th_lim + th_b))
                om_hi_hocbf = min(w_lim, 2.0 * (th_lim - th_b))
                om_lo_k = max(om_lo_hocbf, om_b - a_lim * dt)
                om_hi_k = min(om_hi_hocbf, om_b + a_lim * dt)
                lo_b = min(th_b + om_lo_k * dt, nom_th[k])
                hi_b = max(th_b + om_hi_k * dt, nom_th[k])
                if use_rot_box:
                    th_lo[k] = min(max(th_lo[k], lo_b), nom_th[k])
                    th_hi[k] = max(min(th_hi[k], hi_b), nom_th[k])
                else:
                    th_lo[k] = lo_b
                    th_hi[k] = hi_b
            use_rot_box = True

        # L9.2: Inscribed convex minimum-thrust halfspace C5: u_hat . u >= a_min_hs
        u_nom_nrm = _v3_norm(inp.u_nominal_enu)
        u_hat_min = (
            (
                inp.u_nominal_enu[0] / u_nom_nrm,
                inp.u_nominal_enu[1] / u_nom_nrm,
                inp.u_nominal_enu[2] / u_nom_nrm,
            )
            if u_nom_nrm > 1e-6
            else n_unit
        )
        a_min_hs = min(a_min, a_max - 1e-3)

        # 4. Dykstra alternating projections (C0..C5)
        u = inp.u_des_enu
        d0 = d1 = d2 = d3 = d4 = d5 = (0.0, 0.0, 0.0)
        uz_ref_rot = max(uz_min, min(uz_max, inp.u_nominal_enu[2]))
        ux_lo = (uz_ref_rot * tan(th_lo[0]), uz_ref_rot * tan(th_lo[1]))
        ux_hi = (uz_ref_rot * tan(th_hi[0]), uz_ref_rot * tan(th_hi[1]))

        iters = 0
        for it in range(cls.MAX_DYKSTRA_ITERS):
            u_prev = u
            # C0: Vertical slab
            y0 = _v3_add(u, d0)
            p0 = (y0[0], y0[1], _clamp(y0[2], uz_min, uz_max))
            d0 = _v3_sub(y0, p0)
            u = p0
            # C1: Lateral CBF half-space
            if use_lat_hs:
                y1 = _v3_add(u, d1)
                viol = (n_r[0] * y1[0] + n_r[1] * y1[1]) - b_r
                p1 = (y1[0] - viol * n_r[0], y1[1] - viol * n_r[1], y1[2]) if viol > 0.0 else y1
                d1 = _v3_sub(y1, p1)
                u = p1
            # C2: Thrust ball
            y2 = _v3_add(u, d2)
            nrm2 = _v3_norm(y2)
            if nrm2 > a_max and nrm2 > 1e-12:
                s = a_max / nrm2
                p2 = (y2[0] * s, y2[1] * s, y2[2] * s)
            else:
                p2 = y2
            d2 = _v3_sub(y2, p2)
            u = p2
            # C3: Deck-normal tilt cone SOC
            y3 = _v3_add(u, d3)
            p3 = cls.project_soc_cone(y3, n_unit, tan_th)
            d3 = _v3_sub(y3, p3)
            u = p3
            # C4: Rotational CBF box
            if use_rot_box:
                y4 = _v3_add(u, d4)
                p4 = (
                    _clamp(y4[0], ux_lo[0], ux_hi[0]),
                    _clamp(y4[1], ux_lo[1], ux_hi[1]),
                    y4[2],
                )
                d4 = _v3_sub(y4, p4)
                u = p4
            # C5: Inscribed minimum-thrust halfspace u_hat_min . u >= a_min_hs
            if inp.use_v60_cbf_hardening:
                y5 = _v3_add(u, d5)
                viol5 = a_min_hs - _v3_dot(u_hat_min, y5)
                if viol5 > 0.0:
                    p5 = (
                        y5[0] + viol5 * u_hat_min[0],
                        y5[1] + viol5 * u_hat_min[1],
                        y5[2] + viol5 * u_hat_min[2],
                    )
                else:
                    p5 = y5
                d5 = _v3_sub(y5, p5)
                u = p5
            iters = it + 1
            if _v3_norm(_v3_sub(u, u_prev)) < cls.TOL:
                break

        fin_ok = _fin3(u)
        z_cone = _v3_dot(u, n_unit)
        perp_cone = (
            u[0] - z_cone * n_unit[0],
            u[1] - z_cone * n_unit[1],
            u[2] - z_cone * n_unit[2],
        )
        cone_ok = (z_cone >= -1e-4) and (_v3_norm(perp_cone) <= z_cone * tan_th + 1e-2)
        ball_ok = _v3_norm(u) <= a_max + 1e-2
        slab_ok = (u[2] >= uz_min - 2e-2) and (u[2] <= uz_max + 2e-2)
        lat_ok = (
            (not inp.use_v60_cbf_hardening)
            or (not use_lat_hs)
            or ((n_r[0] * u[0] + n_r[1] * u[1]) <= b_r + 2e-2)
        )
        rot_ok = (
            (not inp.use_v60_cbf_hardening)
            or (not use_rot_box)
            or (
                u[0] >= ux_lo[0] - 2e-2
                and u[0] <= ux_hi[0] + 2e-2
                and u[1] >= ux_lo[1] - 2e-2
                and u[1] <= ux_hi[1] + 2e-2
            )
        )
        min_thr_ok = (not inp.use_v60_cbf_hardening) or (_v3_norm(u) >= a_min_hs - 2e-2)

        fallback_used = not (
            fin_ok and cone_ok and ball_ok and slab_ok and lat_ok and rot_ok and min_thr_ok
        )
        if fallback_used:
            if (
                inp.use_v60_cbf_hardening
                and inp.has_prev_u
                and _fin3(inp.prev_u_enu)
                and inp.prev_u_enu[2] > 1.0
                and inp.u_nominal_enu[2] > 1.0
            ):
                uz_fb = _clamp(inp.u_nominal_enu[2], uz_min, uz_max)
                max_dth = max(0.02, inp.max_tilt_rate_rad_s) * dt
                th_fb_x = prev_th[0] + _clamp(nom_th[0] - prev_th[0], -max_dth, max_dth)
                th_fb_y = prev_th[1] + _clamp(nom_th[1] - prev_th[1], -max_dth, max_dth)
                u_fb = (uz_fb * tan(th_fb_x), uz_fb * tan(th_fb_y), uz_fb)
                u_fb = cls.project_soc_cone(u_fb, n_unit, tan_th)
                nrm_fb = _v3_norm(u_fb)
                if nrm_fb > a_max and nrm_fb > 1e-12:
                    s_fb = a_max / nrm_fb
                    u_fb = (u_fb[0] * s_fb, u_fb[1] * s_fb, u_fb[2] * s_fb)
                u_safe = u_fb
            else:
                u_safe = inp.u_nominal_enu
        else:
            u_safe = u
        corr = _v3_norm(_v3_sub(u_safe, inp.u_des_enu))
        intervened = fallback_used or (corr > 1e-4)
        lat_active = use_lat_hs and (
            (n_r[0] * inp.u_des_enu[0] + n_r[1] * inp.u_des_enu[1]) > b_r + 1e-4
        )
        zd = _v3_dot(inp.u_des_enu, n_unit)
        pd = (
            inp.u_des_enu[0] - zd * n_unit[0],
            inp.u_des_enu[1] - zd * n_unit[1],
            inp.u_des_enu[2] - zd * n_unit[2],
        )
        cone_active = _v3_norm(pd) > zd * tan_th + 1e-4
        rot_active = use_rot_box and (
            inp.u_des_enu[0] < ux_lo[0] - 1e-4
            or inp.u_des_enu[0] > ux_hi[0] + 1e-4
            or inp.u_des_enu[1] < ux_lo[1] - 1e-4
            or inp.u_des_enu[1] > ux_hi[1] + 1e-4
        )
        next_td = (0.0, 0.0)
        if inp.has_prev_u and u_safe[2] > 1.0:
            cur_th = (atan2(u_safe[0], u_safe[2]), atan2(u_safe[1], u_safe[2]))
            next_td = ((cur_th[0] - prev_th[0]) / dt, (cur_th[1] - prev_th[1]) / dt)

        return CbfFilterOutput(
            u_safe_enu=u_safe,
            intervened=intervened,
            fallback_used=fallback_used,
            vert_barrier_active=vert_active,
            lat_barrier_active=lat_active,
            cone_barrier_active=cone_active,
            rot_barrier_active=rot_active,
            correction_norm_m_s2=corr,
            h_vert_m=h_vert,
            h_lat_m=h_lat,
            next_theta_dot_rad_s=next_td,
            dykstra_iters=iters,
        )
