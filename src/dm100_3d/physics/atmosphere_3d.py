"""3D US Standard Atmosphere LUT and 3D wind/shear/gust field (East X, North Y, Vertical Z).

Matches DM100 2D atmosphere & wind identically when crosswind_y == 0 and gust_azimuth == 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, exp, hypot, log, pi, sin, sinh, sqrt

from dm100_3d._backend import _CPP_MOD, get_cpp_backend
from dm100_3d.config import EARTH_RADIUS_M, G0, R_AIR

PROFILE_TOP_M = 100_000.0
US76_EARTH_RADIUS_M = 6_356_766.0


def geometric_to_geopotential_m(altitude_m: float) -> float:
    """L12.3: Exact US-1976 geometric altitude -> geopotential height `H` [m]."""
    h = float(altitude_m) if altitude_m > 0.0 else 0.0
    return (US76_EARTH_RADIUS_M * h) / (US76_EARTH_RADIUS_M + h)


def sutherland_viscosity_pa_s(temperature_k: float) -> float:
    """L12.3: Sutherland dynamic viscosity of air `mu(T)` [Pa-s]."""
    t = max(float(temperature_k), 50.0)
    return 1.458e-6 * (t * sqrt(t)) / (t + 110.4)


def air_gamma_of_temperature(temperature_k: float) -> float:
    """L12.3: Thermally-perfect diatomic air specific-heat ratio `gamma(T)` (theta_v = 3055 K)."""
    t = max(float(temperature_k), 100.0)
    x = 3_055.0 / t
    if x > 30.0:
        return 1.4
    half_x = 0.5 * x
    vib = half_x / max(sinh(half_x), 1e-12)
    return 1.0 + 1.0 / (2.5 + vib * vib)


@dataclass(frozen=True, slots=True)
class UpperAtmoSample:
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float
    mean_molar_mass_g_mol: float
    viscosity_pa_s: float
    gamma: float


def nrlmsise00_atmosphere(
    altitude_m: float,
    settings: Atmosphere3DSettings | None = None,
) -> UpperAtmoSample:
    """L12.3: Geopotential US-1976 (0..86 km) + Bates/NRLMSISE-00 thermosphere (86..1000 km)."""
    s = settings or Atmosphere3DSettings()
    cpp = get_cpp_backend()
    if cpp is not None and hasattr(cpp, "nrlmsise00_atmosphere"):
        t_k, p_pa, rho, m_mol, mu_v, gam = cpp.nrlmsise00_atmosphere(
            float(altitude_m),
            float(s.sea_level_temperature_k),
            float(s.sea_level_pressure_pa),
            float(s.density_scale),
            float(s.upper_air_density_scale),
            float(s.f107_sfu),
            float(s.ap_index),
        )
        return UpperAtmoSample(
            temperature_k=float(t_k),
            pressure_pa=float(p_pa),
            density_kg_m3=float(rho),
            mean_molar_mass_g_mol=float(m_mol),
            viscosity_pa_s=float(mu_v),
            gamma=float(gam),
        )
    h = max(0.0, float(altitude_m))
    t_offset = s.sea_level_temperature_k - 288.15
    h86_geom = 86_000.0
    h_eval_geom = min(h, h86_geom)
    h_geop = geometric_to_geopotential_m(h_eval_geom)
    p_pa = s.sea_level_pressure_pa * s.density_scale
    t_k = max(120.0, 288.15 + t_offset)
    for idx, (h0, t0_std, lapse) in enumerate(_STD_LAYERS):
        t0 = max(120.0, t0_std + t_offset)
        h_next = _STD_LAYERS[idx + 1][0] if idx + 1 < len(_STD_LAYERS) else 1e9
        if h_geop <= h_next:
            dh = max(0.0, h_geop - h0)
            t_k = max(120.0, t0 + lapse * dh)
            if abs(lapse) < 1e-12:
                p_pa *= exp(-G0 * dh / (R_AIR * t0))
            else:
                p_pa *= (t_k / t0) ** (-G0 / (R_AIR * lapse))
            break
        dh_full = h_next - h0
        t_next = max(120.0, t0 + lapse * dh_full)
        if abs(lapse) < 1e-12:
            p_pa *= exp(-G0 * dh_full / (R_AIR * t0))
        else:
            p_pa *= (t_next / t0) ** (-G0 / (R_AIR * lapse))
        t_k = t_next

    u_fac = _upper_air_density_factor(h_eval_geom, s.upper_air_density_scale)
    p_pa *= u_fac
    rho = p_pa / (R_AIR * t_k)
    if h <= h86_geom:
        return UpperAtmoSample(
            temperature_k=t_k,
            pressure_pa=p_pa,
            density_kg_m3=rho,
            mean_molar_mass_g_mol=28.9644,
            viscosity_pa_s=sutherland_viscosity_pa_s(t_k),
            gamma=air_gamma_of_temperature(t_k),
        )

    t_86 = t_k
    rho_86 = rho
    t_inf = max(650.0, min(2_200.0, 900.0 + 2.5 * (s.f107_sfu - 70.0) + 1.5 * s.ap_index))
    z_geo = ((h - h86_geom) * (US76_EARTH_RADIUS_M + h86_geom)) / (US76_EARTH_RADIUS_M + h)
    s_bates = 2.0e-5
    t_h = t_inf - (t_inf - t_86) * exp(-s_bates * z_geo)
    int_inv_t = (log(max(t_h / t_86, 1e-12)) + s_bates * z_geo) / (s_bates * t_inf)
    g86 = G0 * ((US76_EARTH_RADIUS_M / (US76_EARTH_RADIUS_M + h86_geom)) ** 2)
    r_univ = 8_314.462618
    mass_fracs = (0.7552, 0.2314, 0.01338, 1.8e-5, 1.5e-7)
    molar_masses = (28.0134, 31.9988, 15.9994, 4.0026, 1.0079)
    u_w = max(0.0, min(1.0, (h - 90_000.0) / 22_000.0))
    w_diff = u_w * u_w * (3.0 - 2.0 * u_w)
    rho_sum = 0.0
    n_mol_sum = 0.0
    t_ratio = t_86 / max(t_h, 100.0)
    for mf, mm in zip(mass_fracs, molar_masses, strict=True):
        m_eff = (1.0 - w_diff) * 28.9644 + w_diff * mm
        expo = -(m_eff * g86 / r_univ) * int_inv_t
        rho_sp = rho_86 * mf * t_ratio * exp(max(expo, -700.0))
        rho_sum += rho_sp
        n_mol_sum += rho_sp / mm
    m_mean = (rho_sum / n_mol_sum) if n_mol_sum > 1e-30 else 4.0026
    r_spec = r_univ / max(m_mean, 1.0)
    p_h = rho_sum * r_spec * t_h
    return UpperAtmoSample(
        temperature_k=t_h,
        pressure_pa=p_h,
        density_kg_m3=rho_sum,
        mean_molar_mass_g_mol=m_mean,
        viscosity_pa_s=sutherland_viscosity_pa_s(t_h),
        gamma=air_gamma_of_temperature(t_h),
    )


def monin_obukhov_log_wind_scale(
    altitude_m: float, z_ref_m: float = 10.0, z0_m: float = 0.03
) -> float:
    """L12.5: Monin-Obukhov surface boundary-layer logarithmic wind speed scaling (`0..300 m`)."""
    z = max(float(altitude_m), 0.0)
    if z >= 300.0:
        return 1.0
    z0 = max(float(z0_m), 1e-4)
    denom = log((max(float(z_ref_m), 1.0) + z0) / z0)
    log_scale = log((z + z0) / z0) / max(denom, 1e-6)
    u = max(0.0, min(1.0, (z - 120.0) / 180.0))
    blend = u * u * (3.0 - 2.0 * u)
    return (1.0 - blend) * max(0.15, min(1.65, log_scale)) + blend * 1.0


@dataclass(frozen=True, slots=True)
class LaunchCommitEval:
    """L12.5: Official Launch Commit Criteria (LCC) Go/No-Go assessment."""

    go_for_launch: bool
    ground_wind_ok: bool
    upper_shear_ok: bool
    max_q_alpha_ok: bool
    sea_state_ok: bool
    min_margin: float


def evaluate_launch_commit_criteria(
    *,
    ground_wind_m_s: float,
    upper_wind_shear_m_s: float,
    predicted_max_q_alpha_kpa_deg: float,
    sea_state_hs_m: float = 0.0,
    asds_recovery: bool = False,
) -> LaunchCommitEval:
    """L12.5: Evaluate official Launch Commit Criteria (LCC) Go/No-Go margins."""
    m_gw = 1.0 - abs(float(ground_wind_m_s)) / 15.0
    m_us = 1.0 - abs(float(upper_wind_shear_m_s)) / 55.0
    m_qa = 1.0 - max(0.0, float(predicted_max_q_alpha_kpa_deg)) / 120.0
    m_hs = (1.0 - max(0.0, float(sea_state_hs_m)) / 4.0) if asds_recovery else 1.0
    return LaunchCommitEval(
        go_for_launch=(m_gw >= 0.0 and m_us >= 0.0 and m_qa >= 0.0 and m_hs >= 0.0),
        ground_wind_ok=(m_gw >= 0.0),
        upper_shear_ok=(m_us >= 0.0),
        max_q_alpha_ok=(m_qa >= 0.0),
        sea_state_ok=(m_hs >= 0.0),
        min_margin=min(m_gw, m_us, m_qa, m_hs),
    )


def generate_t4h_wind_forecast_profile(
    actual_profile: tuple[tuple[float, float], ...],
    *,
    lead_time_hours: float = 4.0,
    seed: int = 70125,
    sigma_surface_m_s: float = 1.2,
    sigma_jet_m_s: float = 4.5,
) -> tuple[tuple[float, float], ...]:
    """L12.5: Generate realistic T-4h radiosonde persistence wind forecast error profile."""
    import numpy as np

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 70125]))
    t_scale = sqrt(max(float(lead_time_hours), 0.1) / 4.0)
    out: list[tuple[float, float]] = []
    err_prev = 0.0
    z_prev = 0.0
    for idx, (z_m, w_act) in enumerate(actual_profile):
        z_f = float(z_m)
        jet_w = exp(-0.5 * ((z_f - 10_500.0) / 3_500.0) ** 2)
        sig = t_scale * (sigma_surface_m_s + (sigma_jet_m_s - sigma_surface_m_s) * jet_w)
        if idx == 0:
            err = float(rng.normal(0.0, sig))
        else:
            dz = max(abs(z_f - z_prev), 1.0)
            rho_z = exp(-dz / 3_500.0)
            err = rho_z * err_prev + sqrt(max(0.0, 1.0 - rho_z * rho_z)) * float(
                rng.normal(0.0, sig)
            )
        out.append((z_f, float(w_act) + err))
        err_prev = err
        z_prev = z_f
    return tuple(out)


def fast_gravity(altitude_m: float) -> float:
    """Spherical-Earth altitude-varying gravitational acceleration [m/s^2]."""
    cpp = get_cpp_backend()
    if cpp is not None:
        return float(cpp.fast_gravity(float(altitude_m)))
    h = altitude_m if altitude_m > 0.0 else 0.0
    ratio = EARTH_RADIUS_M / (EARTH_RADIUS_M + h)
    return G0 * ratio * ratio


# 1976 US Standard Atmosphere base layers: (altitude_m, base_temp_K, lapse_K_per_m)
_STD_LAYERS: tuple[tuple[float, float, float], ...] = (
    (0.0, 288.15, -0.0065),
    (11_000.0, 216.65, 0.0),
    (20_000.0, 216.65, 0.0010),
    (32_000.0, 228.65, 0.0028),
    (47_000.0, 270.65, 0.0),
    (51_000.0, 270.65, -0.0028),
    (71_000.0, 214.65, -0.0020),
    (84_852.0, 186.946, 0.0),
)


@dataclass(frozen=True, slots=True)
class Atmosphere3DSettings:
    sea_level_temperature_k: float = 288.15
    sea_level_pressure_pa: float = 101_325.0
    latitude_deg: float = 37.0
    coriolis_enabled: bool = True
    planar_coriolis_only: bool = False
    density_scale: float = 1.0
    upper_air_density_scale: float = 1.0
    # L12.3: Geopotential US-1976 + NRLMSISE-00 upper thermosphere (opt-in; default False)
    use_v70_nrlmsise00: bool = False
    f107_sfu: float = 150.0
    ap_index: float = 15.0


def _upper_air_density_factor(altitude_m: float, upper_scale: float) -> float:
    """Smoothstep upper-air density multiplier for h > 10 km (zero double-counting with T0/P0)."""
    if upper_scale == 1.0 or altitude_m <= 10_000.0:
        return 1.0
    u = min(1.0, (altitude_m - 10_000.0) / 4_000.0)
    return 1.0 + (upper_scale - 1.0) * (u * u * (3.0 - 2.0 * u))


def standard_atmosphere(
    altitude_m: float,
    settings: Atmosphere3DSettings | None = None,
) -> tuple[float, float, float]:
    """Return (temperature_K, pressure_Pa, density_kg_m3) matching DM100 2D atmosphere."""
    s = settings or Atmosphere3DSettings()
    h = max(0.0, float(altitude_m))
    t_offset = s.sea_level_temperature_k - 288.15
    p_pa = s.sea_level_pressure_pa

    for idx, (h0, t0_std, lapse) in enumerate(_STD_LAYERS):
        t0 = max(120.0, t0_std + t_offset)
        h_next = _STD_LAYERS[idx + 1][0] if idx + 1 < len(_STD_LAYERS) else float("inf")
        if h <= h_next:
            dh = h - h0
            t_k = max(120.0, t0 + lapse * dh)
            if abs(lapse) < 1e-12:
                p_pa *= exp(-G0 * dh / (R_AIR * t0))
            else:
                p_pa *= (t_k / t0) ** (-G0 / (R_AIR * lapse))
            rho = (p_pa / (R_AIR * t_k)) * s.density_scale
            if s.upper_air_density_scale != 1.0:
                rho *= _upper_air_density_factor(h, s.upper_air_density_scale)
            return t_k, p_pa, rho
        dh_full = h_next - h0
        t_next = max(120.0, t0 + lapse * dh_full)
        if abs(lapse) < 1e-12:
            p_pa *= exp(-G0 * dh_full / (R_AIR * t0))
        else:
            p_pa *= (t_next / t0) ** (-G0 / (R_AIR * lapse))

    t_top = max(120.0, _STD_LAYERS[-1][1] + t_offset)
    rho = (p_pa / (R_AIR * t_top)) * s.density_scale
    if s.upper_air_density_scale != 1.0:
        rho *= _upper_air_density_factor(h, s.upper_air_density_scale)
    return t_top, p_pa, rho


class AtmosphereLUT:
    """Fast scalar 100 m piecewise log-pressure atmosphere lookup table."""

    __slots__ = (
        "_dz",
        "_inv_dz",
        "_max_h",
        "_n",
        "_t",
        "_log_p",
        "_log_rho",
        "_rho",
        "_upper_n",
        "_ut",
        "_ulog_p",
        "_ulog_rho",
        "_settings",
        "_cpp_lut",
    )

    def __init__(
        self,
        settings: Atmosphere3DSettings | None = None,
        step_m: float = 100.0,
    ) -> None:
        self._dz = float(step_m)
        self._inv_dz = 1.0 / self._dz
        self._max_h = PROFILE_TOP_M
        n = int(round(self._max_h / self._dz)) + 1
        self._n = n
        self._t = [0.0] * n
        self._log_p = [0.0] * n
        self._log_rho = [0.0] * n
        self._rho = [0.0] * n
        s = settings or Atmosphere3DSettings()
        self._settings = s
        for i in range(n):
            h_i = i * self._dz
            if s.use_v70_nrlmsise00:
                s70 = nrlmsise00_atmosphere(h_i, s)
                t_k, p_pa, rho = s70.temperature_k, s70.pressure_pa, s70.density_kg_m3
            else:
                t_k, p_pa, rho = standard_atmosphere(h_i, s)
            self._t[i] = t_k
            self._log_p[i] = log(max(p_pa, 1e-30))
            self._rho[i] = rho
            self._log_rho[i] = log(max(rho, 1e-30))
        self._upper_n = 0
        self._ut: list[float] = []
        self._ulog_p: list[float] = []
        self._ulog_rho: list[float] = []
        if s.use_v70_nrlmsise00:
            self._upper_n = 301
            self._ut = [0.0] * 301
            self._ulog_p = [0.0] * 301
            self._ulog_rho = [0.0] * 301
            for i in range(301):
                h_u = 100_000.0 + i * 500.0
                su = nrlmsise00_atmosphere(h_u, s)
                self._ut[i] = su.temperature_k
                self._ulog_p[i] = log(max(su.pressure_pa, 1e-30))
                self._ulog_rho[i] = log(max(su.density_kg_m3, 1e-30))
        if _CPP_MOD is not None:
            if s.use_v70_nrlmsise00:
                self._cpp_lut = _CPP_MOD.AtmosphereLUTCORE(
                    float(s.sea_level_temperature_k),
                    float(s.sea_level_pressure_pa),
                    float(s.density_scale),
                    float(s.upper_air_density_scale),
                    self._dz,
                    True,
                    float(s.f107_sfu),
                    float(s.ap_index),
                )
            else:
                self._cpp_lut = _CPP_MOD.AtmosphereLUTCORE(
                    float(s.sea_level_temperature_k),
                    float(s.sea_level_pressure_pa),
                    float(s.density_scale),
                    float(s.upper_air_density_scale),
                    self._dz,
                )
        else:
            self._cpp_lut = None

    def at(self, altitude_m: float) -> tuple[float, float, float]:
        if get_cpp_backend() is not None and self._cpp_lut is not None:
            return self._cpp_lut.at(float(altitude_m))
        if altitude_m <= 0.0:
            return self._t[0], exp(self._log_p[0]), self._rho[0]
        if altitude_m >= self._max_h:
            if self._settings.use_v70_nrlmsise00:
                if altitude_m <= 250_000.0 and self._upper_n > 1:
                    pos_u = (altitude_m - 100_000.0) * (1.0 / 500.0)
                    idx_u = int(pos_u)
                    last_u = self._upper_n - 1
                    if idx_u >= last_u:
                        return (
                            self._ut[last_u],
                            exp(self._ulog_p[last_u]),
                            exp(self._ulog_rho[last_u]),
                        )
                    frac_u = pos_u - idx_u
                    t_u = self._ut[idx_u] + frac_u * (self._ut[idx_u + 1] - self._ut[idx_u])
                    p_u = exp(
                        self._ulog_p[idx_u]
                        + frac_u * (self._ulog_p[idx_u + 1] - self._ulog_p[idx_u])
                    )
                    rho_u = exp(
                        self._ulog_rho[idx_u]
                        + frac_u * (self._ulog_rho[idx_u + 1] - self._ulog_rho[idx_u])
                    )
                    return t_u, p_u, rho_u
                s70 = nrlmsise00_atmosphere(altitude_m, self._settings)
                return s70.temperature_k, s70.pressure_pa, s70.density_kg_m3
            last = self._n - 1
            t_top = self._t[last]
            extra = altitude_m - self._max_h
            lp_top = self._log_p[last] - G0 * extra / (R_AIR * t_top)
            p_top = exp(lp_top)
            rho_top = self._rho[last] * exp(lp_top - self._log_p[last])
            return t_top, p_top, rho_top
        pos = altitude_m * self._inv_dz
        idx = int(pos)
        if idx >= self._n - 1:
            last = self._n - 1
            return self._t[last], exp(self._log_p[last]), self._rho[last]
        frac = pos - idx
        t_k = self._t[idx] + frac * (self._t[idx + 1] - self._t[idx])
        p_pa = exp(self._log_p[idx] + frac * (self._log_p[idx + 1] - self._log_p[idx]))
        rho = exp(self._log_rho[idx] + frac * (self._log_rho[idx + 1] - self._log_rho[idx]))
        return t_k, p_pa, rho


@dataclass(frozen=True, slots=True)
class Wind3DConfig:
    """3D wind profiles (East X, North Y, Vertical Z) + compact smoothstep 3D gust."""

    wind_x_profile: tuple[tuple[float, float], ...] = ((0.0, 0.0), (PROFILE_TOP_M, 0.0))
    wind_y_profile: tuple[tuple[float, float], ...] = ((0.0, 0.0), (PROFILE_TOP_M, 0.0))
    wind_z_profile: tuple[tuple[float, float], ...] = ((0.0, 0.0), (PROFILE_TOP_M, 0.0))
    forecast_wind_x_profile: tuple[tuple[float, float], ...] = ((0.0, 0.0), (PROFILE_TOP_M, 0.0))
    forecast_wind_y_profile: tuple[tuple[float, float], ...] = ((0.0, 0.0), (PROFILE_TOP_M, 0.0))
    gust_amplitude_m_s: float = 0.0
    gust_azimuth_rad: float = 0.0  # 0 = pure East (+X), pi/2 = pure North (+Y)
    gust_period_s: float = 16.0
    gust_phase_rad: float = 0.0
    gust_start_s: float = 0.0
    gust_duration_s: float = 100.0
    gust_altitude_center_m: float = 10_000.0
    gust_altitude_half_width_m: float = 4_000.0
    # L12.5: 2-site spatial wind field (Launch Site <-> Downrange Ocean ASDS) & Monin-Obukhov BL
    site2_enabled: bool = False
    site2_xy_m: tuple[float, float] = (315_000.0, 0.0)
    site2_surface_wind_xy_m_s: tuple[float, float] = (0.0, 0.0)
    use_monin_obukhov_bl: bool = False
    surface_roughness_z0_m: float = 0.03


class Wind3DLUT:
    """Fast scalar 3D wind evaluator `(wx, wy, wz)` for Plant (actual) and GNC (forecast)."""

    __slots__ = (
        "_zx",
        "_wx",
        "_zy",
        "_wy",
        "_zz",
        "_wz",
        "_gust_amp",
        "_gust_cos",
        "_gust_sin",
        "_gust_omega",
        "_gust_phase",
        "_gust_start",
        "_gust_end",
        "_gust_dur",
        "_gust_zc",
        "_gust_zhw",
        "_forecast",
        "_site2_enabled",
        "_site2_x",
        "_site2_y",
        "_site2_wx",
        "_site2_wy",
        "_use_mo_bl",
        "_z0_m",
        "_cpp_lut",
    )

    def __init__(self, config: Wind3DConfig | None = None, *, forecast: bool = False) -> None:
        c = config or Wind3DConfig()
        px = c.forecast_wind_x_profile if forecast else c.wind_x_profile
        py = c.forecast_wind_y_profile if forecast else c.wind_y_profile
        pz = c.wind_z_profile
        self._zx = tuple(p[0] for p in px)
        self._wx = tuple(p[1] for p in px)
        self._zy = tuple(p[0] for p in py)
        self._wy = tuple(p[1] for p in py)
        self._zz = tuple(p[0] for p in pz)
        self._wz = tuple(p[1] for p in pz)
        self._forecast = forecast
        self._gust_amp = 0.0 if forecast else float(c.gust_amplitude_m_s)
        self._gust_cos = cos(c.gust_azimuth_rad)
        self._gust_sin = sin(c.gust_azimuth_rad)
        self._gust_omega = 2.0 * pi / max(c.gust_period_s, 1e-3)
        self._gust_phase = float(c.gust_phase_rad)
        self._gust_start = float(c.gust_start_s)
        self._gust_dur = max(float(c.gust_duration_s), 1e-3)
        self._gust_end = self._gust_start + self._gust_dur
        self._gust_zc = float(c.gust_altitude_center_m)
        self._gust_zhw = max(float(c.gust_altitude_half_width_m), 1e-3)
        self._site2_enabled = bool(c.site2_enabled)
        self._site2_x = float(c.site2_xy_m[0])
        self._site2_y = float(c.site2_xy_m[1])
        self._site2_wx = float(c.site2_surface_wind_xy_m_s[0])
        self._site2_wy = float(c.site2_surface_wind_xy_m_s[1])
        self._use_mo_bl = bool(c.use_monin_obukhov_bl)
        self._z0_m = max(float(c.surface_roughness_z0_m), 1e-4)
        self._cpp_lut = (
            _CPP_MOD.Wind3DLUTCORE(
                list(self._zx),
                list(self._wx),
                list(self._zy),
                list(self._wy),
                list(self._zz),
                list(self._wz),
                bool(forecast),
                float(c.gust_amplitude_m_s),
                float(c.gust_azimuth_rad),
                float(c.gust_period_s),
                float(c.gust_phase_rad),
                float(c.gust_start_s),
                float(c.gust_duration_s),
                float(c.gust_altitude_center_m),
                float(c.gust_altitude_half_width_m),
            )
            if _CPP_MOD is not None
            else None
        )
        if (
            self._cpp_lut is not None
            and (self._site2_enabled or self._use_mo_bl)
            and hasattr(self._cpp_lut, "set_spatial_site2")
        ):
            self._cpp_lut.set_spatial_site2(
                self._site2_enabled,
                self._site2_x,
                self._site2_y,
                self._site2_wx,
                self._site2_wy,
                self._use_mo_bl,
                self._z0_m,
            )

    @staticmethod
    def _interp(zs: tuple[float, ...], vs: tuple[float, ...], z: float) -> float:
        if z <= zs[0]:
            return vs[0]
        if z >= zs[-1]:
            return vs[-1]
        for i in range(len(zs) - 1):
            z1 = zs[i + 1]
            if z <= z1:
                z0 = zs[i]
                return vs[i] + (z - z0) / (z1 - z0) * (vs[i + 1] - vs[i])
        return vs[-1]

    @staticmethod
    def _smoothstep(u: float) -> float:
        if u <= 0.0:
            return 0.0
        if u >= 1.0:
            return 1.0
        return u * u * (3.0 - 2.0 * u)

    def at(self, altitude_m: float, time_s: float) -> tuple[float, float, float]:
        if get_cpp_backend() is not None and self._cpp_lut is not None:
            return self._cpp_lut.at(float(altitude_m), float(time_s))
        wx = self._interp(self._zx, self._wx, altitude_m)
        wy = self._interp(self._zy, self._wy, altitude_m)
        wz = 0.0 if self._forecast else self._interp(self._zz, self._wz, altitude_m)
        if self._gust_amp != 0.0 and self._gust_start < time_s < self._gust_end:
            dz = abs(altitude_m - self._gust_zc)
            if dz < self._gust_zhw:
                z_env = self._smoothstep(1.0 - dz / self._gust_zhw)
                t_unit = (time_s - self._gust_start) / self._gust_dur
                t_env = self._smoothstep(2.0 * min(t_unit, 1.0 - t_unit))
                g_val = (
                    self._gust_amp
                    * z_env
                    * t_env
                    * sin(self._gust_omega * (time_s - self._gust_start) + self._gust_phase)
                )
                wx += g_val * self._gust_cos
                wy += g_val * self._gust_sin
        return wx, wy, wz

    def at_spatial(
        self, pos_enu_m: tuple[float, float, float], time_s: float
    ) -> tuple[float, float, float]:
        """L12.5: 2-site spatially interpolated wind + Monin-Obukhov surface log boundary layer."""
        if (
            get_cpp_backend() is not None
            and self._cpp_lut is not None
            and hasattr(self._cpp_lut, "at_spatial")
        ):
            return self._cpp_lut.at_spatial(
                (float(pos_enu_m[0]), float(pos_enu_m[1]), float(pos_enu_m[2])),
                float(time_s),
            )
        px, py, pz = float(pos_enu_m[0]), float(pos_enu_m[1]), float(pos_enu_m[2])
        wx, wy, wz = self.at(pz, time_s)
        if self._site2_enabled:
            d2 = hypot(self._site2_x, self._site2_y)
            if d2 > 1_000.0:
                proj = (px * self._site2_x + py * self._site2_y) / (d2 * d2)
                w_site2 = self._smoothstep((proj - 0.20) / 0.60)
                w_alt = 1.0 - self._smoothstep((pz - 1_500.0) / 2_500.0)
                alpha = w_site2 * w_alt
                wx = (1.0 - alpha) * wx + alpha * self._site2_wx
                wy = (1.0 - alpha) * wy + alpha * self._site2_wy
        if self._use_mo_bl and pz < 300.0:
            bl_sc = monin_obukhov_log_wind_scale(pz, 10.0, self._z0_m)
            wx *= bl_sc
            wy *= bl_sc
        return wx, wy, wz
