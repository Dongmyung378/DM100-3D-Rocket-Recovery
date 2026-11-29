#pragma once

#include <cmath>
#include <utility>

#include "dm100/linalg.hpp"

namespace dm100::earth {

inline constexpr double kWgs84A = 6'378'137.0;
inline constexpr double kWgs84F = 1.0 / 298.257223563;
inline constexpr double kWgs84E2 = kWgs84F * (2.0 - kWgs84F);
inline constexpr double kWgs84RMean = 6'371'008.8;
inline constexpr double kWgs84J2 = 1.08262668e-3;
inline constexpr double kWgs84Mu = 3.986004418e14;
inline constexpr double kWgs84Omega = 7.292115e-5;
inline constexpr double kWgs84GammaEq = 9.7803253359;
inline constexpr double kWgs84SomigK = 0.00193185265241;

[[nodiscard]] inline double fast_gravity(double altitude_m) noexcept {
    const double h = altitude_m > 0.0 ? altitude_m : 0.0;
    const double ratio = kEarthRadiusM / (kEarthRadiusM + h);
    return kG0 * ratio * ratio;
}

[[nodiscard]] inline std::pair<double, double> wgs84_radii_of_curvature(double latitude_deg) noexcept {
    const double sin_phi = std::sin(latitude_deg * kDegToRad);
    const double w_sq = 1.0 - kWgs84E2 * sin_phi * sin_phi;
    const double w = std::sqrt(w_sq);
    const double r_n = kWgs84A / w;
    const double r_m = kWgs84A * (1.0 - kWgs84E2) / (w_sq * w);
    return {r_m, r_n};
}

[[nodiscard]] inline double wgs84_normal_gravity(double latitude_deg, double altitude_m) noexcept {
    const double sin_phi = std::sin(latitude_deg * kDegToRad);
    const double sin2 = sin_phi * sin_phi;
    const double w_sq = 1.0 - kWgs84E2 * sin2;
    const double w = std::sqrt(w_sq);
    const double gamma_0 = kWgs84GammaEq * (1.0 + kWgs84SomigK * sin2) / w;
    const double h = altitude_m > 0.0 ? altitude_m : 0.0;
    const double r_n = kWgs84A / w;
    const double r_m = kWgs84A * (1.0 - kWgs84E2) / (w_sq * w);
    const double r_eff = std::sqrt(r_m * r_n);
    const double ratio = r_eff / (r_eff + h);
    return gamma_0 * ratio * ratio;
}

[[nodiscard]] inline Vec3 wgs84_coriolis_and_transport_enu(
    double altitude_m,
    const Vec3& vel_enu_m_s,
    double latitude_deg,
    bool coriolis_enabled = true,
    bool planar_coriolis_only = false
) noexcept {
    const double vx = vel_enu_m_s[0];
    const double vy = vel_enu_m_s[1];
    const double vz = vel_enu_m_s[2];
    const double h = altitude_m > 0.0 ? altitude_m : 0.0;
    const auto [r_m, r_n] = wgs84_radii_of_curvature(latitude_deg);

    double ax = 0.0;
    double ay = 0.0;
    double az = (vx * vx) / (r_n + h) + (vy * vy) / (r_m + h);

    if (coriolis_enabled) {
        const double lat = latitude_deg * kDegToRad;
        const double om_y = kWgs84Omega * std::cos(lat);
        const double om_z = planar_coriolis_only ? 0.0 : kWgs84Omega * std::sin(lat);
        ax += -2.0 * (om_y * vz - om_z * vy);
        ay += -2.0 * (om_z * vx);
        az += 2.0 * (om_y * vx);
    }
    return {ax, ay, az};
}

[[nodiscard]] inline Vec3 eci_j2_gravity(const Vec3& r_eci) noexcept {
    const double x = r_eci[0], y = r_eci[1], z = r_eci[2];
    const double r2 = x * x + y * y + z * z;
    const double r = std::sqrt(r2);
    if (r <= 1.0) {
        return {0.0, 0.0, 0.0};
    }
    const double r3 = r2 * r;
    const double r5 = r3 * r2;
    const double mu_r3 = -kWgs84Mu / r3;
    const double z2_r2 = (z * z) / r2;
    const double j2_fac = -1.5 * kWgs84J2 * kWgs84Mu * (kWgs84A * kWgs84A) / r5;
    return {
        mu_r3 * x + j2_fac * x * (1.0 - 5.0 * z2_r2),
        mu_r3 * y + j2_fac * y * (1.0 - 5.0 * z2_r2),
        mu_r3 * z + j2_fac * z * (3.0 - 5.0 * z2_r2),
    };
}

}  // namespace dm100::earth
