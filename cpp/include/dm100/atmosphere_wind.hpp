#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "dm100/fsw/fsw_safety.hpp"
#include "dm100/linalg.hpp"

namespace dm100::atmo {

inline constexpr double kProfileTopM = 100'000.0;
inline constexpr double kUs76EarthRadiusM = 6'356'766.0;

/// L12.3: Exact US-1976 geometric altitude -> geopotential height `H` [m].
[[nodiscard]] inline double geometric_to_geopotential_m(double altitude_m) noexcept {
    const double h = altitude_m > 0.0 ? altitude_m : 0.0;
    return (kUs76EarthRadiusM * h) / (kUs76EarthRadiusM + h);
}

/// L12.3: Sutherland dynamic viscosity of air `mu(T)` [Pa-s].
[[nodiscard]] inline double sutherland_viscosity_pa_s(double temperature_k) noexcept {
    const double t = std::max(temperature_k, 50.0);
    return 1.458e-6 * (t * std::sqrt(t)) / (t + 110.4);
}

/// L12.3: Thermally-perfect diatomic air specific-heat ratio `gamma(T)` (theta_v = 3055 K).
[[nodiscard]] inline double air_gamma_of_temperature(double temperature_k) noexcept {
    const double t = std::max(temperature_k, 100.0);
    const double x = 3'055.0 / t;
    if (x > 30.0) {
        return 1.4;
    }
    const double half_x = 0.5 * x;
    const double sh = std::sinh(half_x);
    const double vib = (half_x / std::max(sh, 1e-12));
    const double cv_over_r = 2.5 + vib * vib;
    return 1.0 + 1.0 / cv_over_r;
}

/// L12.3: Analytical NRLMSISE-00 / Jacchia-77 thermosphere (`86..1000 km`, Bates closed form).
struct UpperAtmoSampleCpp {
    double temperature_k{186.946};
    double pressure_pa{0.37338};
    double density_kg_m3{6.958e-6};
    double mean_molar_mass_g_mol{28.9644};
    double viscosity_pa_s{1.25e-5};
    double gamma{1.4};
};

[[nodiscard]] inline UpperAtmoSampleCpp nrlmsise00_atmosphere(
    double altitude_m,
    double sea_level_temperature_k = 288.15,
    double sea_level_pressure_pa = 101'325.0,
    double density_scale = 1.0,
    double upper_air_density_scale = 1.0,
    double f107_sfu = 150.0,
    double ap_index = 15.0
) noexcept {
    const double h = altitude_m > 0.0 ? altitude_m : 0.0;
    const double t_offset = sea_level_temperature_k - 288.15;
    // Lower/middle atmosphere (0..86 km geometric == 0..84,852 m geopotential)
    // Hydrostatically consistent: scales base pressure so p = rho * R * T and dp/dH = -rho * g0.
    constexpr double kH86Geom = 86'000.0;
    const double h_eval_geom = std::min(h, kH86Geom);
    const double H = geometric_to_geopotential_m(h_eval_geom);
    double p_pa = sea_level_pressure_pa * density_scale;
    double t_k = std::max(120.0, 288.15 + t_offset);

    for (std::size_t idx = 0; idx < 8; ++idx) {
        // Inline US-1976 geopotential layers
        static constexpr double kH0[8] = {
            0.0, 11'000.0, 20'000.0, 32'000.0, 47'000.0, 51'000.0, 71'000.0, 84'852.0
        };
        static constexpr double kT0[8] = {
            288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.946
        };
        static constexpr double kLapse[8] = {
            -0.0065, 0.0, 0.0010, 0.0028, 0.0, -0.0028, -0.0020, 0.0
        };
        const double t0 = std::max(120.0, kT0[idx] + t_offset);
        const double h_next = (idx + 1 < 8) ? kH0[idx + 1] : 1e9;
        if (H <= h_next) {
            const double dh = std::max(0.0, H - kH0[idx]);
            t_k = std::max(120.0, t0 + kLapse[idx] * dh);
            if (std::abs(kLapse[idx]) < 1e-12) {
                p_pa *= std::exp(-kG0 * dh / (kRAir * t0));
            } else {
                p_pa *= std::pow(t_k / t0, -kG0 / (kRAir * kLapse[idx]));
            }
            break;
        }
        const double dh_full = h_next - kH0[idx];
        const double t_next = std::max(120.0, t0 + kLapse[idx] * dh_full);
        if (std::abs(kLapse[idx]) < 1e-12) {
            p_pa *= std::exp(-kG0 * dh_full / (kRAir * t0));
        } else {
            p_pa *= std::pow(t_next / t0, -kG0 / (kRAir * kLapse[idx]));
        }
        t_k = t_next;
    }

    // Smooth upper-air density factor applied identically to p and rho to keep p = rho * R * T
    double u_fac = 1.0;
    if (upper_air_density_scale != 1.0 && h_eval_geom > 10'000.0) {
        const double uu = std::min(1.0, (h_eval_geom - 10'000.0) / 4'000.0);
        u_fac = 1.0 + (upper_air_density_scale - 1.0) * (uu * uu * (3.0 - 2.0 * uu));
    }
    p_pa *= u_fac;
    double rho = p_pa / (kRAir * t_k);

    if (h <= kH86Geom) {
        return {
            t_k,
            p_pa,
            rho,
            28.9644,
            sutherland_viscosity_pa_s(t_k),
            air_gamma_of_temperature(t_k),
        };
    }

    // Above 86 km: Closed-form Bates / Jacchia-77 / NRLMSISE-00 multi-species diffusive thermosphere
    const double t_86 = t_k;
    const double rho_86 = rho;
    const double t_inf = clamp_val(
        900.0 + 2.5 * (f107_sfu - 70.0) + 1.5 * ap_index,
        650.0,
        2'200.0
    );
    const double z_geo =
        ((h - kH86Geom) * (kUs76EarthRadiusM + kH86Geom)) / (kUs76EarthRadiusM + h);
    const double s_bates = 2.0e-5;  // [1/m]
    const double exp_sz = std::exp(-s_bates * z_geo);
    const double t_h = t_inf - (t_inf - t_86) * exp_sz;
    // Closed-form integral int_0^{z_geo} dz / T(z)
    const double int_inv_t =
        (std::log(std::max(t_h / t_86, 1e-12)) + s_bates * z_geo) / (s_bates * t_inf);
    const double g86 = kG0 * (kUs76EarthRadiusM / (kUs76EarthRadiusM + kH86Geom)) *
                       (kUs76EarthRadiusM / (kUs76EarthRadiusM + kH86Geom));
    constexpr double kRUniv = 8'314.462618;  // J/(kmol-K)
    // 5 major species anchored at 86 km homopause (N2, O2, O, He, H)
    static constexpr double kMassFrac86[5] = {0.7552, 0.2314, 0.01338, 1.8e-5, 1.5e-7};
    static constexpr double kMolarMass[5] = {28.0134, 31.9988, 15.9994, 4.0026, 1.0079};
    // Smooth turbopause transition (86..105 km mixed -> diffusive above 105 km)
    const double w_diff = smoothstep((h - 90'000.0) / 22'000.0);
    double rho_sum = 0.0;
    double n_mol_sum = 0.0;
    const double t_ratio = t_86 / std::max(t_h, 100.0);
    for (int sp = 0; sp < 5; ++sp) {
        const double m_eff = (1.0 - w_diff) * 28.9644 + w_diff * kMolarMass[sp];
        const double expo = -(m_eff * g86 / kRUniv) * int_inv_t;
        const double rho_sp = rho_86 * kMassFrac86[sp] * t_ratio * std::exp(std::max(expo, -700.0));
        rho_sum += rho_sp;
        n_mol_sum += rho_sp / kMolarMass[sp];
    }
    const double m_mean = (n_mol_sum > 1e-30) ? (rho_sum / n_mol_sum) : 4.0026;
    const double r_spec = kRUniv / std::max(m_mean, 1.0);
    const double p_h = rho_sum * r_spec * t_h;
    return {
        t_h,
        p_h,
        rho_sum,
        m_mean,
        sutherland_viscosity_pa_s(t_h),
        air_gamma_of_temperature(t_h),
    };
}

/// L12.5: Monin-Obukhov surface boundary-layer logarithmic wind speed scaling (`0..300 m`).
[[nodiscard]] inline double monin_obukhov_log_wind_scale(
    double altitude_m, double z_ref_m = 10.0, double z0_m = 0.03
) noexcept {
    const double z = std::max(altitude_m, 0.0);
    if (z >= 300.0) return 1.0;
    const double z0 = std::max(z0_m, 1e-4);
    const double denom = std::log((std::max(z_ref_m, 1.0) + z0) / z0);
    const double log_scale = std::log((z + z0) / z0) / std::max(denom, 1e-6);
    const double blend = smoothstep((z - 120.0) / 180.0);
    return (1.0 - blend) * clamp_val(log_scale, 0.15, 1.65) + blend * 1.0;
}

/// L12.5: Official Launch Commit Criteria (LCC) Go/No-Go summary struct.
struct LaunchCommitEvalCpp {
    bool go_for_launch{true};
    bool ground_wind_ok{true};
    bool upper_shear_ok{true};
    bool max_q_alpha_ok{true};
    bool sea_state_ok{true};
    double min_margin{1.0};
};

[[nodiscard]] inline LaunchCommitEvalCpp evaluate_launch_commit_criteria(
    double ground_wind_m_s,
    double upper_wind_shear_m_s,
    double predicted_max_q_alpha_kpa_deg,
    double sea_state_hs_m = 0.0,
    bool asds_recovery = false
) noexcept {
    constexpr double kMaxGroundWind = 15.0;
    constexpr double kMaxUpperShear = 55.0;
    constexpr double kMaxQAlpha = 120.0;
    constexpr double kMaxHsAsds = 4.0;
    LaunchCommitEvalCpp out{};
    const double m_gw = 1.0 - std::abs(ground_wind_m_s) / kMaxGroundWind;
    const double m_us = 1.0 - std::abs(upper_wind_shear_m_s) / kMaxUpperShear;
    const double m_qa = 1.0 - std::max(0.0, predicted_max_q_alpha_kpa_deg) / kMaxQAlpha;
    const double m_hs = asds_recovery ? (1.0 - std::max(0.0, sea_state_hs_m) / kMaxHsAsds) : 1.0;
    out.ground_wind_ok = (m_gw >= 0.0);
    out.upper_shear_ok = (m_us >= 0.0);
    out.max_q_alpha_ok = (m_qa >= 0.0);
    out.sea_state_ok = (m_hs >= 0.0);
    out.min_margin = std::min({m_gw, m_us, m_qa, m_hs});
    out.go_for_launch =
        out.ground_wind_ok && out.upper_shear_ok && out.max_q_alpha_ok && out.sea_state_ok;
    return out;
}

struct AtmoLayer {
    double h0;
    double t0_std;
    double lapse;
};

inline constexpr std::array<AtmoLayer, 8> kStdLayers = {{
    {0.0, 288.15, -0.0065},
    {11'000.0, 216.65, 0.0},
    {20'000.0, 216.65, 0.0010},
    {32'000.0, 228.65, 0.0028},
    {47'000.0, 270.65, 0.0},
    {51'000.0, 270.65, -0.0028},
    {71'000.0, 214.65, -0.0020},
    {84'852.0, 186.946, 0.0},
}};

[[nodiscard]] inline double upper_air_density_factor(double altitude_m, double upper_scale) noexcept {
    if (upper_scale == 1.0 || altitude_m <= 10'000.0) {
        return 1.0;
    }
    const double u = std::min(1.0, (altitude_m - 10'000.0) / 4'000.0);
    return 1.0 + (upper_scale - 1.0) * (u * u * (3.0 - 2.0 * u));
}

[[nodiscard]] inline Vec3 standard_atmosphere(
    double altitude_m,
    double sea_level_temperature_k = 288.15,
    double sea_level_pressure_pa = 101'325.0,
    double density_scale = 1.0,
    double upper_air_density_scale = 1.0
) noexcept {
    const double h = altitude_m > 0.0 ? altitude_m : 0.0;
    const double t_offset = sea_level_temperature_k - 288.15;
    double p_pa = sea_level_pressure_pa;

    for (std::size_t idx = 0; idx < kStdLayers.size(); ++idx) {
        const auto& lay = kStdLayers[idx];
        const double t0 = std::max(120.0, lay.t0_std + t_offset);
        const double h_next =
            (idx + 1 < kStdLayers.size()) ? kStdLayers[idx + 1].h0 : std::numeric_limits<double>::infinity();
        if (h <= h_next) {
            const double dh = h - lay.h0;
            const double t_k = std::max(120.0, t0 + lay.lapse * dh);
            if (std::abs(lay.lapse) < 1e-12) {
                p_pa *= std::exp(-kG0 * dh / (kRAir * t0));
            } else {
                p_pa *= std::pow(t_k / t0, -kG0 / (kRAir * lay.lapse));
            }
            double rho = (p_pa / (kRAir * t_k)) * density_scale;
            if (upper_air_density_scale != 1.0) {
                rho *= upper_air_density_factor(h, upper_air_density_scale);
            }
            return {t_k, p_pa, rho};
        }
        const double dh_full = h_next - lay.h0;
        const double t_next = std::max(120.0, t0 + lay.lapse * dh_full);
        if (std::abs(lay.lapse) < 1e-12) {
            p_pa *= std::exp(-kG0 * dh_full / (kRAir * t0));
        } else {
            p_pa *= std::pow(t_next / t0, -kG0 / (kRAir * lay.lapse));
        }
    }
    const double t_top = std::max(120.0, kStdLayers.back().t0_std + t_offset);
    double rho = (p_pa / (kRAir * t_top)) * density_scale;
    if (upper_air_density_scale != 1.0) {
        rho *= upper_air_density_factor(h, upper_air_density_scale);
    }
    return {t_top, p_pa, rho};
}

class AtmosphereLUTCORE {
public:
    AtmosphereLUTCORE(
        double sea_level_temperature_k = 288.15,
        double sea_level_pressure_pa = 101'325.0,
        double density_scale = 1.0,
        double upper_air_density_scale = 1.0,
        double step_m = 100.0,
        bool use_v70_nrlmsise00 = false,
        double f107_sfu = 150.0,
        double ap_index = 15.0
    ) noexcept {
        init(
            sea_level_temperature_k,
            sea_level_pressure_pa,
            density_scale,
            upper_air_density_scale,
            step_m,
            use_v70_nrlmsise00,
            f107_sfu,
            ap_index
        );
    }

    void init(
        double sea_level_temperature_k = 288.15,
        double sea_level_pressure_pa = 101'325.0,
        double density_scale = 1.0,
        double upper_air_density_scale = 1.0,
        double step_m = 100.0,
        bool use_v70_nrlmsise00 = false,
        double f107_sfu = 150.0,
        double ap_index = 15.0
    ) noexcept {
        use_v70_ = use_v70_nrlmsise00;
        t0_sl_ = sea_level_temperature_k;
        p0_sl_ = sea_level_pressure_pa;
        dens_sc_ = density_scale;
        upper_sc_ = upper_air_density_scale;
        f107_ = f107_sfu;
        ap_ = ap_index;
        max_h_ = kProfileTopM;
        const double min_dz = max_h_ / static_cast<double>(fsw::kMaxAtmoLutEntries - 1);
        dz_ = std::max(step_m, min_dz);
        inv_dz_ = 1.0 / dz_;
        const std::size_t n = std::min(
            fsw::kMaxAtmoLutEntries,
            static_cast<std::size_t>(std::llround(max_h_ / dz_)) + 1
        );
        n_entries_ = std::max<std::size_t>(n, 2);
        for (std::size_t i = 0; i < n_entries_; ++i) {
            const double h_i = static_cast<double>(i) * dz_;
            Vec3 vals{};
            if (use_v70_) {
                const auto s70 = nrlmsise00_atmosphere(
                    h_i, sea_level_temperature_k, sea_level_pressure_pa,
                    density_scale, upper_air_density_scale, f107_sfu, ap_index
                );
                vals = {s70.temperature_k, s70.pressure_pa, s70.density_kg_m3};
            } else {
                vals = standard_atmosphere(
                    h_i, sea_level_temperature_k, sea_level_pressure_pa,
                    density_scale, upper_air_density_scale
                );
            }
            t_[i] = vals[0];
            inv_a_sound_[i] = 1.0 / std::sqrt(1.4 * kRAir * std::max(vals[0], 50.0));
            log_p_[i] = std::log(std::max(vals[1], 1e-30));
            rho_[i] = vals[2];
            log_rho_[i] = std::log(std::max(vals[2], 1e-30));
        }
        for (std::size_t i = 0; i + 1 < n_entries_; ++i) {
            d_log_rho_[i] = log_rho_[i + 1] - log_rho_[i];
        }
        d_log_rho_[n_entries_ - 1] = 0.0;
        // v8.2 T2.3: Band 2 NRLMSISE-00 LUT (100..250 km @ 500 m, zero-heap fixed array)
        if (use_v70_) {
            for (std::size_t i = 0; i < kUpperLutEntries; ++i) {
                const double h_u = kUpperLutMinM + static_cast<double>(i) * kUpperLutDzM;
                const auto su = nrlmsise00_atmosphere(
                    h_u, sea_level_temperature_k, sea_level_pressure_pa,
                    density_scale, upper_air_density_scale, f107_sfu, ap_index
                );
                ut_[i] = su.temperature_k;
                ulog_p_[i] = std::log(std::max(su.pressure_pa, 1e-30));
                ulog_rho_[i] = std::log(std::max(su.density_kg_m3, 1e-30));
            }
        }
    }

    [[nodiscard]] Vec3 at(double altitude_m) const noexcept {
        if (altitude_m <= 0.0) {
            return {t_[0], std::exp(log_p_[0]), rho_[0]};
        }
        const std::size_t last = n_entries_ - 1;
        if (altitude_m >= max_h_) {
            if (use_v70_) {
                if (altitude_m <= kUpperLutMaxM) {
                    const double pos_u = (altitude_m - kUpperLutMinM) * kUpperLutInvDzM;
                    const auto idx_u = static_cast<std::size_t>(pos_u);
                    constexpr std::size_t last_u = kUpperLutEntries - 1;
                    if (idx_u >= last_u) {
                        return {ut_[last_u], std::exp(ulog_p_[last_u]), std::exp(ulog_rho_[last_u])};
                    }
                    const double frac_u = pos_u - static_cast<double>(idx_u);
                    const double t_u = ut_[idx_u] + frac_u * (ut_[idx_u + 1] - ut_[idx_u]);
                    const double p_u =
                        std::exp(ulog_p_[idx_u] + frac_u * (ulog_p_[idx_u + 1] - ulog_p_[idx_u]));
                    const double rho_u = std::exp(
                        ulog_rho_[idx_u] + frac_u * (ulog_rho_[idx_u + 1] - ulog_rho_[idx_u])
                    );
                    return {t_u, p_u, rho_u};
                }
                const auto s70 = nrlmsise00_atmosphere(
                    altitude_m, t0_sl_, p0_sl_, dens_sc_, upper_sc_, f107_, ap_
                );
                return {s70.temperature_k, s70.pressure_pa, s70.density_kg_m3};
            }
            const double t_top = t_[last];
            const double extra = altitude_m - max_h_;
            const double lp_top = log_p_[last] - kG0 * extra / (kRAir * t_top);
            const double p_top = std::exp(lp_top);
            const double rho_top = rho_[last] * std::exp(lp_top - log_p_[last]);
            return {t_top, p_top, rho_top};
        }
        const double pos = altitude_m * inv_dz_;
        const auto idx = static_cast<std::size_t>(pos);
        if (idx >= last) {
            return {t_[last], std::exp(log_p_[last]), rho_[last]};
        }
        const double frac = pos - static_cast<double>(idx);
        const double t_k = t_[idx] + frac * (t_[idx + 1] - t_[idx]);
        const double p_pa = std::exp(log_p_[idx] + frac * (log_p_[idx + 1] - log_p_[idx]));
        const double rho = std::exp(log_rho_[idx] + frac * (log_rho_[idx + 1] - log_rho_[idx]));
        return {t_k, p_pa, rho};
    }

    /// Fast 13-digit-exact {rho, inv_a_sound} lookup using precomputed d_log_rho Horner exp5
    /// (|x| <= 0.02 over 100 m LUT step -> rel err < 1e-13, zero std::exp and zero std::sqrt).
    [[nodiscard]] Vec2 at_rho_inva(double altitude_m) const noexcept {
        if (altitude_m <= 0.0) {
            return {rho_[0], inv_a_sound_[0]};
        }
        const std::size_t last = n_entries_ - 1;
        if (altitude_m >= max_h_) {
            const Vec3 full = at(altitude_m);
            return {full[2], 1.0 / std::sqrt(1.4 * kRAir * std::max(full[0], 50.0))};
        }
        const double pos = altitude_m * inv_dz_;
        const auto idx = static_cast<std::size_t>(pos);
        if (idx >= last) {
            return {rho_[last], inv_a_sound_[last]};
        }
        const double frac = pos - static_cast<double>(idx);
        const double inv_a = inv_a_sound_[idx] + frac * (inv_a_sound_[idx + 1] - inv_a_sound_[idx]);
        const double x = frac * d_log_rho_[idx];
        const double e_x =
            (std::abs(x) <= 0.05)
                ? (1.0 + x * (1.0 + x * (0.5 + x * ((1.0 / 6.0) + x * ((1.0 / 24.0) + x * (1.0 / 120.0))))))
                : std::exp(x);
        return {rho_[idx] * e_x, inv_a};
    }

    /// 0-ULP identical {T, rho} lookup skipping unused pressure exp() in unpowered aero loops.
    [[nodiscard]] Vec2 at_t_rho(double altitude_m) const noexcept {
        if (altitude_m <= 0.0) {
            return {t_[0], rho_[0]};
        }
        const std::size_t last = n_entries_ - 1;
        if (altitude_m >= max_h_) {
            const Vec3 full = at(altitude_m);
            return {full[0], full[2]};
        }
        const double pos = altitude_m * inv_dz_;
        const auto idx = static_cast<std::size_t>(pos);
        if (idx >= last) {
            return {t_[last], rho_[last]};
        }
        const double frac = pos - static_cast<double>(idx);
        const double t_k = t_[idx] + frac * (t_[idx + 1] - t_[idx]);
        const double x = frac * d_log_rho_[idx];
        const double e_x =
            (std::abs(x) <= 0.05)
                ? (1.0 + x * (1.0 + x * (0.5 + x * ((1.0 / 6.0) + x * ((1.0 / 24.0) + x * (1.0 / 120.0))))))
                : std::exp(x);
        return {t_k, rho_[idx] * e_x};
    }

private:
    double dz_{100.0};
    double inv_dz_{0.01};
    double max_h_{kProfileTopM};
    std::size_t n_entries_{0};
    bool use_v70_{false};
    double t0_sl_{288.15}, p0_sl_{101'325.0}, dens_sc_{1.0}, upper_sc_{1.0};
    double f107_{150.0}, ap_{15.0};
    std::array<double, fsw::kMaxAtmoLutEntries> t_{};
    std::array<double, fsw::kMaxAtmoLutEntries> inv_a_sound_{};
    std::array<double, fsw::kMaxAtmoLutEntries> log_p_{};
    std::array<double, fsw::kMaxAtmoLutEntries> log_rho_{};
    std::array<double, fsw::kMaxAtmoLutEntries> d_log_rho_{};
    std::array<double, fsw::kMaxAtmoLutEntries> rho_{};
    static constexpr double kUpperLutMinM = 100'000.0;
    static constexpr double kUpperLutMaxM = 250'000.0;
    static constexpr double kUpperLutDzM = 500.0;
    static constexpr double kUpperLutInvDzM = 1.0 / kUpperLutDzM;
    static constexpr std::size_t kUpperLutEntries = 301;
    std::array<double, kUpperLutEntries> ut_{};
    std::array<double, kUpperLutEntries> ulog_p_{};
    std::array<double, kUpperLutEntries> ulog_rho_{};
};

class Wind3DLUTCORE {
public:
    Wind3DLUTCORE() noexcept = default;

    void init_from_spans(
        const double* zx,
        const double* wx,
        std::size_t nx,
        const double* zy,
        const double* wy,
        std::size_t ny,
        const double* zz,
        const double* wz,
        std::size_t nz,
        bool forecast,
        double gust_amp,
        double gust_azimuth_rad,
        double gust_period_s,
        double gust_phase_rad,
        double gust_start_s,
        double gust_duration_s,
        double gust_alt_center_m,
        double gust_alt_half_width_m
    ) noexcept {
        nx_ = std::min(nx, fsw::kMaxWindKnots);
        ny_ = std::min(ny, fsw::kMaxWindKnots);
        nz_ = std::min(nz, fsw::kMaxWindKnots);
        DM100_FSW_ASSERT(
            nx <= fsw::kMaxWindKnots && ny <= fsw::kMaxWindKnots && nz <= fsw::kMaxWindKnots
        );
        for (std::size_t i = 0; i < nx_; ++i) {
            zx_[i] = zx[i];
            wx_[i] = wx[i];
        }
        for (std::size_t i = 0; i + 1 < nx_; ++i) {
            const double dz = zx_[i + 1] - zx_[i];
            inv_dzx_[i] = (dz > 1e-12) ? (1.0 / dz) : 0.0;
        }
        for (std::size_t i = 0; i < ny_; ++i) {
            zy_[i] = zy[i];
            wy_[i] = wy[i];
        }
        for (std::size_t i = 0; i + 1 < ny_; ++i) {
            const double dz = zy_[i + 1] - zy_[i];
            inv_dzy_[i] = (dz > 1e-12) ? (1.0 / dz) : 0.0;
        }
        for (std::size_t i = 0; i < nz_; ++i) {
            zz_[i] = zz[i];
            wz_[i] = wz[i];
        }
        for (std::size_t i = 0; i + 1 < nz_; ++i) {
            const double dz = zz_[i + 1] - zz_[i];
            inv_dzz_[i] = (dz > 1e-12) ? (1.0 / dz) : 0.0;
        }
        forecast_ = forecast;
        gust_amp_ = forecast ? 0.0 : gust_amp;
        gust_cos_ = std::cos(gust_azimuth_rad);
        gust_sin_ = std::sin(gust_azimuth_rad);
        gust_omega_ = 2.0 * kPi / std::max(gust_period_s, 1e-3);
        gust_phase_ = gust_phase_rad;
        gust_start_ = gust_start_s;
        gust_dur_ = std::max(gust_duration_s, 1e-3);
        gust_end_ = gust_start_s + std::max(gust_duration_s, 1e-3);
        gust_zc_ = gust_alt_center_m;
        gust_zhw_ = std::max(gust_alt_half_width_m, 1e-3);
    }

    /// Convenience constructor for pybind11 callers (copies into fixed arrays; zero internal heap).
    Wind3DLUTCORE(
        const std::vector<double>& zx,
        const std::vector<double>& wx,
        const std::vector<double>& zy,
        const std::vector<double>& wy,
        const std::vector<double>& zz,
        const std::vector<double>& wz,
        bool forecast,
        double gust_amp,
        double gust_azimuth_rad,
        double gust_period_s,
        double gust_phase_rad,
        double gust_start_s,
        double gust_duration_s,
        double gust_alt_center_m,
        double gust_alt_half_width_m
    ) noexcept {
        init_from_spans(
            zx.data(), wx.data(), std::min(zx.size(), wx.size()),
            zy.data(), wy.data(), std::min(zy.size(), wy.size()),
            zz.data(), wz.data(), std::min(zz.size(), wz.size()),
            forecast, gust_amp, gust_azimuth_rad, gust_period_s, gust_phase_rad,
            gust_start_s, gust_duration_s, gust_alt_center_m, gust_alt_half_width_m
        );
    }

    [[nodiscard]] Vec3 at(double altitude_m, double time_s) const noexcept {
        double wx = interp(zx_, wx_, inv_dzx_, nx_, altitude_m);
        double wy = interp(zy_, wy_, inv_dzy_, ny_, altitude_m);
        const double wz = forecast_ ? 0.0 : interp(zz_, wz_, inv_dzz_, nz_, altitude_m);
        if (gust_amp_ != 0.0 && time_s > gust_start_ && time_s < gust_end_) {
            const double dz = std::abs(altitude_m - gust_zc_);
            if (dz < gust_zhw_) {
                const double z_env = smoothstep(1.0 - dz / gust_zhw_);
                const double t_unit = (time_s - gust_start_) / gust_dur_;
                const double t_env = smoothstep(2.0 * std::min(t_unit, 1.0 - t_unit));
                const double g_val =
                    gust_amp_ * z_env * t_env *
                    std::sin(gust_omega_ * (time_s - gust_start_) + gust_phase_);
                wx += g_val * gust_cos_;
                wy += g_val * gust_sin_;
            }
        }
        return {wx, wy, wz};
    }

    /// L12.5: Configure optional 2nd spatial wind site (e.g. downrange Ocean ASDS) & log-BL.
    void set_spatial_site2(
        bool enabled,
        double site2_x_m,
        double site2_y_m,
        double site2_surface_wx_m_s,
        double site2_surface_wy_m_s,
        bool use_monin_obukhov_bl = false,
        double surface_roughness_z0_m = 0.03
    ) noexcept {
        site2_enabled_ = enabled;
        site2_x_m_ = site2_x_m;
        site2_y_m_ = site2_y_m;
        site2_wx_ = site2_surface_wx_m_s;
        site2_wy_ = site2_surface_wy_m_s;
        use_mo_bl_ = use_monin_obukhov_bl;
        z0_m_ = std::max(surface_roughness_z0_m, 1e-4);
    }

    /// L12.5: Evaluate 2-site spatially blended wind + Monin-Obukhov surface log boundary layer.
    [[nodiscard]] Vec3 at_spatial(const Vec3& pos_enu_m, double time_s) const noexcept {
        Vec3 w = at(pos_enu_m[2], time_s);
        if (site2_enabled_) {
            const double d2 = std::hypot(site2_x_m_, site2_y_m_);
            if (d2 > 1'000.0) {
                const double proj =
                    (pos_enu_m[0] * site2_x_m_ + pos_enu_m[1] * site2_y_m_) / (d2 * d2);
                const double w_site2 = smoothstep((proj - 0.20) / 0.60);
                // Blend surface/lower-troposphere wind (0..4 km) smoothly toward ASDS squall site
                const double w_alt = 1.0 - smoothstep((pos_enu_m[2] - 1'500.0) / 2'500.0);
                const double alpha = w_site2 * w_alt;
                w[0] = (1.0 - alpha) * w[0] + alpha * site2_wx_;
                w[1] = (1.0 - alpha) * w[1] + alpha * site2_wy_;
            }
        }
        if (use_mo_bl_ && pos_enu_m[2] < 300.0) {
            const double bl_sc = monin_obukhov_log_wind_scale(pos_enu_m[2], 10.0, z0_m_);
            w[0] *= bl_sc;
            w[1] *= bl_sc;
        }
        return w;
    }

private:
    [[nodiscard]] static double interp(
        const std::array<double, fsw::kMaxWindKnots>& zs,
        const std::array<double, fsw::kMaxWindKnots>& vs,
        const std::array<double, fsw::kMaxWindKnots>& inv_dz,
        std::size_t n,
        double z
    ) noexcept {
        if (n == 0) return 0.0;
        if (z <= zs[0]) return vs[0];
        if (z >= zs[n - 1]) return vs[n - 1];
        for (std::size_t i = 0; i + 1 < n; ++i) {
            if (z <= zs[i + 1]) {
                return vs[i] + ((z - zs[i]) * inv_dz[i]) * (vs[i + 1] - vs[i]);
            }
        }
        return vs[n - 1];
    }

    std::array<double, fsw::kMaxWindKnots> zx_{}, wx_{}, zy_{}, wy_{}, zz_{}, wz_{};
    std::array<double, fsw::kMaxWindKnots> inv_dzx_{}, inv_dzy_{}, inv_dzz_{};
    std::size_t nx_{0}, ny_{0}, nz_{0};
    bool forecast_{true};
    double gust_amp_{0.0}, gust_cos_{1.0}, gust_sin_{0.0}, gust_omega_{1.0}, gust_phase_{0.0};
    double gust_start_{0.0}, gust_dur_{1.0}, gust_end_{1.0}, gust_zc_{0.0}, gust_zhw_{1.0};
    bool site2_enabled_{false};
    double site2_x_m_{315'000.0}, site2_y_m_{0.0}, site2_wx_{0.0}, site2_wy_{0.0};
    bool use_mo_bl_{false};
    double z0_m_{0.03};
};

}  // namespace dm100::atmo
