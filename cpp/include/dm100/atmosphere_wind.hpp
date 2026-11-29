#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "dm100/linalg.hpp"

namespace dm100::atmo {

inline constexpr double kProfileTopM = 100'000.0;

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
        double step_m = 100.0
    )
        : dz_(step_m), inv_dz_(1.0 / step_m), max_h_(kProfileTopM) {
        const auto n = static_cast<std::size_t>(std::llround(max_h_ / dz_)) + 1;
        t_.resize(n);
        log_p_.resize(n);
        log_rho_.resize(n);
        rho_.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3 vals = standard_atmosphere(
                static_cast<double>(i) * dz_,
                sea_level_temperature_k,
                sea_level_pressure_pa,
                density_scale,
                upper_air_density_scale
            );
            t_[i] = vals[0];
            log_p_[i] = std::log(std::max(vals[1], 1e-30));
            rho_[i] = vals[2];
            log_rho_[i] = std::log(std::max(vals[2], 1e-30));
        }
    }

    [[nodiscard]] Vec3 at(double altitude_m) const noexcept {
        if (altitude_m <= 0.0) {
            return {t_[0], std::exp(log_p_[0]), rho_[0]};
        }
        const std::size_t last = t_.size() - 1;
        if (altitude_m >= max_h_) {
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

private:
    double dz_;
    double inv_dz_;
    double max_h_;
    std::vector<double> t_;
    std::vector<double> log_p_;
    std::vector<double> log_rho_;
    std::vector<double> rho_;
};

class Wind3DLUTCORE {
public:
    Wind3DLUTCORE(
        std::vector<double> zx,
        std::vector<double> wx,
        std::vector<double> zy,
        std::vector<double> wy,
        std::vector<double> zz,
        std::vector<double> wz,
        bool forecast,
        double gust_amp,
        double gust_azimuth_rad,
        double gust_period_s,
        double gust_phase_rad,
        double gust_start_s,
        double gust_duration_s,
        double gust_alt_center_m,
        double gust_alt_half_width_m
    )
        : zx_(std::move(zx)),
          wx_(std::move(wx)),
          zy_(std::move(zy)),
          wy_(std::move(wy)),
          zz_(std::move(zz)),
          wz_(std::move(wz)),
          forecast_(forecast),
          gust_amp_(forecast ? 0.0 : gust_amp),
          gust_cos_(std::cos(gust_azimuth_rad)),
          gust_sin_(std::sin(gust_azimuth_rad)),
          gust_omega_(2.0 * kPi / std::max(gust_period_s, 1e-3)),
          gust_phase_(gust_phase_rad),
          gust_start_(gust_start_s),
          gust_dur_(std::max(gust_duration_s, 1e-3)),
          gust_end_(gust_start_s + std::max(gust_duration_s, 1e-3)),
          gust_zc_(gust_alt_center_m),
          gust_zhw_(std::max(gust_alt_half_width_m, 1e-3)) {}

    [[nodiscard]] Vec3 at(double altitude_m, double time_s) const noexcept {
        double wx = interp(zx_, wx_, altitude_m);
        double wy = interp(zy_, wy_, altitude_m);
        const double wz = forecast_ ? 0.0 : interp(zz_, wz_, altitude_m);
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

private:
    [[nodiscard]] static double interp(
        const std::vector<double>& zs, const std::vector<double>& vs, double z
    ) noexcept {
        if (zs.empty()) return 0.0;
        if (z <= zs.front()) return vs.front();
        if (z >= zs.back()) return vs.back();
        for (std::size_t i = 0; i + 1 < zs.size(); ++i) {
            const double z1 = zs[i + 1];
            if (z <= z1) {
                const double z0 = zs[i];
                return vs[i] + (z - z0) / (z1 - z0) * (vs[i + 1] - vs[i]);
            }
        }
        return vs.back();
    }

    std::vector<double> zx_, wx_, zy_, wy_, zz_, wz_;
    bool forecast_;
    double gust_amp_, gust_cos_, gust_sin_, gust_omega_, gust_phase_;
    double gust_start_, gust_dur_, gust_end_, gust_zc_, gust_zhw_;
};

}  // namespace dm100::atmo
