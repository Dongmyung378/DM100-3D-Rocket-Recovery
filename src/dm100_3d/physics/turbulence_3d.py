"""MIL-F-8785C continuous clamped Dryden atmospheric turbulence & bounded jet shear (M2).

Implements DM100 3D v2 CDR Rev 3.1 §2.6:
  - Strict low-altitude and low-airspeed clamping: h_eff = max(h, 15.0 m), V_eff = max(V_a, 5.0 m/s)
    so filter poles never divide by zero or explode near pad touchdown / liftoff.
  - Isolated SeedSequence RNG (`SeedSequence([seed, 70301])`) — zero RNG consumption when disabled.
  - Smooth altitude taper above 25 km (zero in vacuum above 42 km).
  - Bounded smooth Gaussian jet-stream wind shear layer (8-13 km, thickness 1.3-2.5 km).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, exp, pi, radians, sin, sqrt

import numpy as np


def _smoothstep(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


@dataclass(frozen=True, slots=True)
class DrydenTurbulenceSettings:
    """Clamped MIL-F-8785C / MIL-HDBK-1797 Dryden turbulence + bounded jet-shear layer settings."""

    sigma_m_s: float = 1.5
    min_altitude_m: float = 15.0
    min_airspeed_m_s: float = 5.0
    taper_start_alt_m: float = 25_000.0
    taper_end_alt_m: float = 42_000.0
    sigma_clip_mult: float = 4.0
    # Bounded jet-stream shear layer (8-13 km)
    jet_shear_peak_m_s: float = 0.0
    jet_shear_azimuth_deg: float = 0.0
    jet_shear_alt_m: float = 10_500.0
    jet_shear_thickness_m: float = 1_800.0
    # L12.4: Wind-frame exact matrix-exponential MIL-HDBK-1797 Dryden + rotational gusts
    use_wind_frame_v70: bool = False
    ref_span_m: float = 3.8


def jet_shear_wind_enu(
    altitude_m: float, settings: DrydenTurbulenceSettings
) -> tuple[float, float, float]:
    """Deterministic smooth Gaussian jet-stream shear layer `(wx, wy, 0)` [m/s]."""
    peak = float(settings.jet_shear_peak_m_s)
    if abs(peak) <= 1e-9:
        return (0.0, 0.0, 0.0)
    dh = float(altitude_m) - float(settings.jet_shear_alt_m)
    sig_z = max(float(settings.jet_shear_thickness_m), 200.0)
    val = peak * exp(-0.5 * (dh / sig_z) ** 2)
    az = radians(float(settings.jet_shear_azimuth_deg))
    return (val * cos(az), val * sin(az), 0.0)


class DrydenTurbulence3D:
    """Stateful 3-axis MIL-F-8785C / MIL-HDBK-1797 Dryden colored-noise wind generator."""

    def __init__(
        self,
        *,
        seed: int,
        settings: DrydenTurbulenceSettings = DrydenTurbulenceSettings(),
    ) -> None:
        self.settings = settings
        ss = np.random.SeedSequence([int(seed), 70301])
        self._rng = np.random.default_rng(ss)
        # 1st-order longitudinal state u; 2nd-order lateral/vertical states (v, vd), (w, wd)
        self._u = 0.0
        self._v = np.zeros(2, dtype=np.float64)
        self._w = np.zeros(2, dtype=np.float64)
        self._last_gust = (0.0, 0.0, 0.0)
        self._pg_state = 0.0
        self._qg_state = 0.0
        self._rg_state = 0.0
        self._prev_vg = 0.0
        self._prev_wg = 0.0
        self._last_rot_gust = (0.0, 0.0, 0.0)
        self._has_wind_frame = False
        self._wf_eu = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._wf_ev = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    def reset(self) -> None:
        self._u = 0.0
        self._v[:] = 0.0
        self._w[:] = 0.0
        self._last_gust = (0.0, 0.0, 0.0)
        self._pg_state = 0.0
        self._qg_state = 0.0
        self._rg_state = 0.0
        self._prev_vg = 0.0
        self._prev_wg = 0.0
        self._last_rot_gust = (0.0, 0.0, 0.0)
        self._has_wind_frame = False
        self._wf_eu = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._wf_ev = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    @property
    def last_gust_enu_m_s(self) -> tuple[float, float, float]:
        return self._last_gust

    @property
    def last_rotational_gust_rad_s(self) -> tuple[float, float, float]:
        return self._last_rot_gust

    def _scale_lengths(self, altitude_m: float) -> tuple[float, float, float]:
        h_eff = max(float(altitude_m), self.settings.min_altitude_m)
        # MIL-F-8785C low-altitude (< 305 m) blended smoothly to medium/high-altitude (533.4 m)
        lw_lo = h_eff
        lu_lo = h_eff / ((0.177 + 0.00270 * h_eff) ** 1.2)
        blend = _smoothstep((h_eff - 305.0) / 305.0)
        lu = lu_lo + blend * (533.4 - lu_lo)
        lw = lw_lo + blend * (533.4 - lw_lo)
        return max(lu, 10.0), max(lu, 10.0), max(lw, 10.0)

    @staticmethod
    def _step_exact_2nd_dryden(
        st: np.ndarray, omega_dt: float, sig: float, n0: float, n1: float
    ) -> float:
        a = max(float(omega_dt), 1e-9)
        e = exp(-a)
        e2 = e * e
        a2 = a * a
        phi00 = e * (1.0 + a)
        phi01 = e * a
        phi10 = -e * a
        phi11 = e * (1.0 - a)
        q00 = max(1e-15, 1.0 - e2 * (1.0 + 2.0 * a + 2.0 * a2))
        q01 = 2.0 * a2 * e2
        q11 = max(1e-15, 1.0 - e2 * (1.0 - 2.0 * a + 2.0 * a2))
        l00 = sqrt(q00)
        l10 = q01 / l00
        l11 = sqrt(max(0.0, q11 - l10 * l10))
        x0, x1 = float(st[0]), float(st[1])
        st[0] = phi00 * x0 + phi01 * x1 + l00 * n0
        st[1] = phi10 * x0 + phi11 * x1 + l10 * n0 + l11 * n1
        return sig * (0.5 * float(st[0]) + 0.86602540378443864676 * float(st[1]))

    def step(
        self,
        *,
        altitude_m: float,
        airspeed_m_s: float,
        dt_s: float,
        vel_rel_enu_m_s: tuple[float, float, float] | np.ndarray | None = None,
    ) -> tuple[float, float, float]:
        """Advance 3-axis Dryden filter by `dt_s` and return total `(wx, wy, wz)` perturbation."""
        s = self.settings
        jx, jy, jz = jet_shear_wind_enu(altitude_m, s)
        if s.sigma_m_s <= 1e-9 or altitude_m >= s.taper_end_alt_m:
            self._last_gust = (jx, jy, jz)
            self._last_rot_gust = (0.0, 0.0, 0.0)
            return self._last_gust

        dt = max(float(dt_s), 1e-4)
        v_eff = max(float(airspeed_m_s), s.min_airspeed_m_s)
        lu, lv, lw = self._scale_lengths(altitude_m)
        alt_env = 1.0 - _smoothstep(
            (float(altitude_m) - s.taper_start_alt_m)
            / max(s.taper_end_alt_m - s.taper_start_alt_m, 1.0)
        )
        sig_h = float(s.sigma_m_s) * alt_env
        sig_w = 0.7 * sig_h

        if s.use_wind_frame_v70:
            n6 = self._rng.standard_normal(6)
            tau_u = max(lu / v_eff, 0.05)
            a_u = exp(-dt / tau_u)
            self._u = a_u * self._u + sig_h * sqrt(max(0.0, 1.0 - a_u * a_u)) * float(n6[0])
            vg_raw = self._step_exact_2nd_dryden(
                self._v, (v_eff / lv) * dt, sig_h, float(n6[1]), float(n6[2])
            )
            wg_raw = self._step_exact_2nd_dryden(
                self._w, (v_eff / lw) * dt, sig_w, float(n6[3]), float(n6[4])
            )
            cap_h = s.sigma_clip_mult * max(sig_h, 1e-6)
            cap_w = s.sigma_clip_mult * max(sig_w, 1e-6)
            ug = max(-cap_h, min(cap_h, self._u))
            vg = max(-cap_h, min(cap_h, vg_raw))
            wg = max(-cap_w, min(cap_w, wg_raw))

            e_u = (
                self._wf_eu.copy()
                if self._has_wind_frame
                else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            if vel_rel_enu_m_s is not None:
                vr = np.asarray(vel_rel_enu_m_s, dtype=np.float64).reshape(3)
                vn = float(np.linalg.norm(vr))
                if vn > 1.0:
                    e_u = vr / vn
            if not self._has_wind_frame:
                ref_v = (
                    np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    if abs(float(e_u[2])) < 0.90
                    else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                )
                v_tmp = np.cross(ref_v, e_u)
                e_v = v_tmp / max(float(np.linalg.norm(v_tmp)), 1e-12)
                self._has_wind_frame = True
            else:
                c = max(-1.0, min(1.0, float(np.dot(self._wf_eu, e_u))))
                ax = np.cross(self._wf_eu, e_u)
                ax_n = float(np.linalg.norm(ax))
                ev_rot = self._wf_ev.copy()
                if ax_n > 1e-12:
                    k = ax / ax_n
                    k_dot_v = float(np.dot(k, self._wf_ev))
                    k_x_v = np.cross(k, self._wf_ev)
                    ev_rot = self._wf_ev * c + k_x_v * ax_n + k * (k_dot_v * (1.0 - c))
                ev_proj = ev_rot - e_u * float(np.dot(ev_rot, e_u))
                ev_n = float(np.linalg.norm(ev_proj))
                if ev_n > 1e-9:
                    e_v = ev_proj / ev_n
                else:
                    ref_v = (
                        np.array([0.0, 0.0, 1.0], dtype=np.float64)
                        if abs(float(e_u[2])) < 0.90
                        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    )
                    v_tmp = np.cross(ref_v, e_u)
                    e_v = v_tmp / max(float(np.linalg.norm(v_tmp)), 1e-12)
            self._wf_eu = e_u
            self._wf_ev = e_v
            e_w = np.cross(e_u, e_v)
            g_enu = ug * e_u + vg * e_v + wg * e_w
            self._last_gust = (float(g_enu[0] + jx), float(g_enu[1] + jy), float(g_enu[2] + jz))

            b_ref = max(float(s.ref_span_m), 0.5)
            tau_p = max(4.0 * b_ref / (pi * v_eff), 0.02)
            ap = exp(-dt / tau_p)
            sig_p = sig_w * sqrt(0.8 / lw) * (((pi * lw) / (4.0 * b_ref)) ** (1.0 / 6.0))
            self._pg_state = ap * self._pg_state + sig_p * sqrt(max(0.0, 1.0 - ap * ap)) * float(
                n6[5]
            )
            dw_dt = (wg - self._prev_wg) / dt
            dv_dt = (vg - self._prev_vg) / dt
            aq = exp(-dt / max(tau_p, 0.04))
            self._qg_state = aq * self._qg_state + (1.0 - aq) * (-dw_dt / v_eff)
            self._rg_state = aq * self._rg_state + (1.0 - aq) * (dv_dt / v_eff)
            self._prev_vg = vg
            self._prev_wg = wg
            self._last_rot_gust = (
                float(self._pg_state),
                float(self._qg_state),
                float(self._rg_state),
            )
            return self._last_gust

        # Exact discrete OU / second-order matched-variance updates (legacy v2..v6.5 bit-exact)
        n3 = self._rng.standard_normal(3)
        tau_u = max(lu / v_eff, 0.05)
        a_u = exp(-dt / tau_u)
        self._u = a_u * self._u + sig_h * sqrt(max(0.0, 1.0 - a_u * a_u)) * float(n3[0])

        def _step_2nd(st: np.ndarray, length: float, sig: float, noise: float) -> float:
            om = v_eff / max(length, 10.0)
            e = exp(-om * dt)
            q_std = sig * sqrt(max(0.0, 1.0 - e * e))
            x0, x1 = float(st[0]), float(st[1])
            st[0] = e * x0 + q_std * noise
            st[1] = e * x1 + (1.0 - e) * st[0]
            return 0.75 * float(st[0]) + 0.55 * float(st[1])

        vy = _step_2nd(self._v, lv, sig_h, float(n3[1]))
        vz = _step_2nd(self._w, lw, sig_w, float(n3[2]))

        cap_h = s.sigma_clip_mult * max(sig_h, 1e-6)
        cap_w = s.sigma_clip_mult * max(sig_w, 1e-6)
        gx = max(-cap_h, min(cap_h, self._u)) + jx
        gy = max(-cap_h, min(cap_h, vy)) + jy
        gz = max(-cap_w, min(cap_w, vz)) + jz
        self._last_gust = (float(gx), float(gy), float(gz))
        return self._last_gust
