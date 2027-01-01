#pragma once

#include <cmath>
#include <utility>

#include "dm100/linalg.hpp"

namespace dm100::earth {

inline constexpr double kWgs84A = 6'378'137.0;
inline constexpr double kWgs84F = 1.0 / 298.257223563;
inline constexpr double kWgs84B = kWgs84A * (1.0 - kWgs84F);
inline constexpr double kWgs84E2 = kWgs84F * (2.0 - kWgs84F);
inline constexpr double kWgs84Ep2 = (kWgs84A * kWgs84A - kWgs84B * kWgs84B) / (kWgs84B * kWgs84B);
inline constexpr double kWgs84RMean = 6'371'008.8;
inline constexpr double kWgs84J2 = 1.08262668e-3;
inline constexpr double kWgs84J3 = -2.53265648533224e-6;
inline constexpr double kWgs84J4 = -1.619621591367e-6;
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

[[nodiscard]] inline std::pair<double, double> wgs84_gravity_params(double latitude_deg) noexcept {
    const double sin_phi = std::sin(latitude_deg * kDegToRad);
    const double sin2 = sin_phi * sin_phi;
    const double w_sq = 1.0 - kWgs84E2 * sin2;
    const double w = std::sqrt(w_sq);
    const double gamma_0 = kWgs84GammaEq * (1.0 + kWgs84SomigK * sin2) / w;
    const double r_n = kWgs84A / w;
    const double r_m = kWgs84A * (1.0 - kWgs84E2) / (w_sq * w);
    const double r_eff = std::sqrt(r_m * r_n);
    return {gamma_0, r_eff};
}

[[nodiscard]] inline double wgs84_normal_gravity(double latitude_deg, double altitude_m) noexcept {
    const auto [gamma_0, r_eff] = wgs84_gravity_params(latitude_deg);
    const double h = altitude_m > 0.0 ? altitude_m : 0.0;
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

/// L12.2: Exact WGS-84 zonal harmonic gravity (Central + J2 + J3 + J4) in ECI/ECEF [m/s^2].
[[nodiscard]] inline Vec3 eci_j2_j4_gravity(const Vec3& r_vec) noexcept {
    const double x = r_vec[0], y = r_vec[1], z = r_vec[2];
    const double r2 = x * x + y * y + z * z;
    const double r = std::sqrt(r2);
    if (r <= 1.0) {
        return {0.0, 0.0, 0.0};
    }
    const double r3 = r2 * r;
    const double r5 = r3 * r2;
    const double r7 = r5 * r2;
    const double s2 = (z * z) / r2;
    const double s4 = s2 * s2;
    const double a2 = kWgs84A * kWgs84A;
    const double a3 = a2 * kWgs84A;
    const double a4 = a2 * a2;

    const double mu_r3 = -kWgs84Mu / r3;
    const double j2_fac = -1.5 * kWgs84J2 * kWgs84Mu * a2 / r5;
    const double j3_fac = -2.5 * kWgs84J3 * kWgs84Mu * a3 / r7;
    const double j4_fac = 1.875 * kWgs84J4 * kWgs84Mu * a4 / r7;

    const double xy_scale =
        mu_r3 + j2_fac * (1.0 - 5.0 * s2) + j3_fac * z * (3.0 - 7.0 * s2) +
        j4_fac * (1.0 - 14.0 * s2 + 21.0 * s4);
    const double az =
        mu_r3 * z + j2_fac * z * (3.0 - 5.0 * s2) +
        j3_fac * (z * z * (6.0 - 7.0 * s2) - 0.6 * r2) +
        j4_fac * z * (5.0 - (70.0 / 3.0) * s2 + 21.0 * s4);
    return {xy_scale * x, xy_scale * y, az};
}

/// L12.1: 3x3 orthogonal rotation matrix `R_ecef_enu` mapping local ENU vectors to ECEF.
[[nodiscard]] inline Mat3 enu_to_ecef_rotmat(
    double latitude_deg, double longitude_deg = 0.0
) noexcept {
    const double lat = latitude_deg * kDegToRad;
    const double lon = longitude_deg * kDegToRad;
    const double slat = std::sin(lat), clat = std::cos(lat);
    const double slon = std::sin(lon), clon = std::cos(lon);
    return {
        -slon, -slat * clon, clat * clon,
         clon, -slat * slon, clat * slon,
          0.0,         clat,        slat,
    };
}

/// L12.1: Geodetic `(lat_deg, lon_deg, alt_m)` on WGS-84 ellipsoid -> ECEF [m].
[[nodiscard]] inline Vec3 geodetic_to_ecef(
    double latitude_deg, double longitude_deg = 0.0, double altitude_m = 0.0
) noexcept {
    const double lat = latitude_deg * kDegToRad;
    const double lon = longitude_deg * kDegToRad;
    const double slat = std::sin(lat), clat = std::cos(lat);
    const double slon = std::sin(lon), clon = std::cos(lon);
    const double w = std::sqrt(1.0 - kWgs84E2 * slat * slat);
    const double r_n = kWgs84A / w;
    return {
        (r_n + altitude_m) * clat * clon,
        (r_n + altitude_m) * clat * slon,
        (r_n * (1.0 - kWgs84E2) + altitude_m) * slat,
    };
}

struct GeodeticPointCpp {
    double latitude_deg{0.0};
    double longitude_deg{0.0};
    double altitude_m{0.0};
};

/// L12.1: Exact Bowring + 2-step iterative WGS-84 ECEF -> Geodetic `(lat_deg, lon_deg, alt_m)`.
[[nodiscard]] inline GeodeticPointCpp ecef_to_geodetic_bowring(const Vec3& r_ecef) noexcept {
    const double x = r_ecef[0], y = r_ecef[1], z = r_ecef[2];
    const double p = std::hypot(x, y);
    const double lon_rad = std::atan2(y, x);
    if (p < 1e-6) {
        const double lat_deg = (z >= 0.0) ? 90.0 : -90.0;
        return {lat_deg, lon_rad * kRadToDeg, std::abs(z) - kWgs84B};
    }
    const double theta = std::atan2(z * kWgs84A, p * kWgs84B);
    const double st = std::sin(theta), ct = std::cos(theta);
    double lat = std::atan2(
        z + kWgs84Ep2 * kWgs84B * st * st * st,
        p - kWgs84E2 * kWgs84A * ct * ct * ct
    );
    for (int iter = 0; iter < 3; ++iter) {
        const double slat = std::sin(lat);
        const double r_n = kWgs84A / std::sqrt(1.0 - kWgs84E2 * slat * slat);
        lat = std::atan2(z + kWgs84E2 * r_n * slat, p);
    }
    double alt = 0.0;
    const double slat = std::sin(lat);
    const double clat = std::cos(lat);
    const double r_n = kWgs84A / std::sqrt(1.0 - kWgs84E2 * slat * slat);
    if (std::abs(clat) > 1e-6) {
        alt = p / clat - r_n;
    } else {
        alt = std::abs(z) / std::max(std::abs(slat), 1e-12) - r_n * (1.0 - kWgs84E2);
    }
    return {lat * kRadToDeg, lon_rad * kRadToDeg, alt};
}

/// L12.1: Convert local launch-pad ENU `(pos, vel)` to inertial ECI with epoch GMST/ERA angle.
[[nodiscard]] inline std::pair<Vec3, Vec3> enu_to_eci_state_epoch(
    const Vec3& pos_enu_m,
    const Vec3& vel_enu_m_s,
    double latitude_deg,
    double longitude_deg = 0.0,
    double gmst_rad = 0.0
) noexcept {
    const Vec3 r0_ecef = geodetic_to_ecef(latitude_deg, longitude_deg, 0.0);
    const Mat3 r_ecef_enu = enu_to_ecef_rotmat(latitude_deg, longitude_deg);
    const Vec3 r_ecef = r0_ecef + mat3_vec(r_ecef_enu, pos_enu_m);
    const Vec3 v_ecef = mat3_vec(r_ecef_enu, vel_enu_m_s);
    const Vec3 v_eci_at_0{
        v_ecef[0] - kWgs84Omega * r_ecef[1],
        v_ecef[1] + kWgs84Omega * r_ecef[0],
        v_ecef[2],
    };
    if (std::abs(gmst_rad) <= 1e-15) {
        return {r_ecef, v_eci_at_0};
    }
    const double cg = std::cos(gmst_rad), sg = std::sin(gmst_rad);
    const Vec3 r_eci{
        cg * r_ecef[0] - sg * r_ecef[1],
        sg * r_ecef[0] + cg * r_ecef[1],
        r_ecef[2],
    };
    const Vec3 v_eci{
        cg * v_eci_at_0[0] - sg * v_eci_at_0[1],
        sg * v_eci_at_0[0] + cg * v_eci_at_0[1],
        v_eci_at_0[2],
    };
    return {r_eci, v_eci};
}

/// L12.1 + L12.2: Exact ECEF J2-J4 gravity + centrifugal + Coriolis mapped to launch-pad ENU.
/// Eliminates flat-plane curvature drop (~10 km at 358 km ASDS) and lateral plumb-line drift.
struct EnuDynamicGravityOutCpp {
    Vec3 accel_enu_m_s2{0.0, 0.0, 0.0};  // Total gravitational + centrifugal + Coriolis in pad ENU
    GeodeticPointCpp geodetic{};          // Live WGS-84 geodetic (lat_deg, lon_deg, alt_m)
    Vec3 r_ecef_m{0.0, 0.0, 0.0};
};

[[nodiscard]] inline EnuDynamicGravityOutCpp wgs84_enu_dynamic_gravity_and_coriolis(
    const Vec3& pos_enu_m,
    const Vec3& vel_enu_m_s,
    double launch_lat_deg,
    double launch_lon_deg = 0.0,
    bool coriolis_enabled = true
) noexcept {
    const Vec3 r0_ecef = geodetic_to_ecef(launch_lat_deg, launch_lon_deg, 0.0);
    const Mat3 r_ecef_enu = enu_to_ecef_rotmat(launch_lat_deg, launch_lon_deg);
    const Vec3 r_ecef = r0_ecef + mat3_vec(r_ecef_enu, pos_enu_m);
    const Vec3 v_ecef = mat3_vec(r_ecef_enu, vel_enu_m_s);

    const Vec3 g_grav_ecef = eci_j2_j4_gravity(r_ecef);
    const double om2 = kWgs84Omega * kWgs84Omega;
    const Vec3 a_cent_ecef{om2 * r_ecef[0], om2 * r_ecef[1], 0.0};
    Vec3 a_tot_ecef = g_grav_ecef + a_cent_ecef;
    if (coriolis_enabled) {
        // -2 * (Omega x v_ecef) with Omega = (0, 0, kWgs84Omega)
        a_tot_ecef[0] += 2.0 * kWgs84Omega * v_ecef[1];
        a_tot_ecef[1] -= 2.0 * kWgs84Omega * v_ecef[0];
    }
    const Vec3 a_tot_enu = mat3_t_vec(r_ecef_enu, a_tot_ecef);
    return {a_tot_enu, ecef_to_geodetic_bowring(r_ecef), r_ecef};
}

/// L12.1 + L12.2: Curvilinear local-vertical WGS-84 J2-J4 gravity + full 3D ellipsoidal
/// transport & Coriolis at live `(lat(y), lon(x), h=z)` for global-range ENU MuJoCo simulation
/// (keeps both LC-01 and 315-358 km downrange ASDS ocean at true WGS-84 sea level `z = 0`).
struct LocalVerticalGravityOutCpp {
    double gravity_down_m_s2{kG0};       // Exact local-vertical J2-J4 + centrifugal down [m/s^2]
    Vec3 transport_coriolis_enu_m_s2{};  // Full 3D ellipsoidal transport + Coriolis + plumb defl
    GeodeticPointCpp geodetic{};
    Vec3 r_ecef_m{};
};

[[nodiscard]] inline LocalVerticalGravityOutCpp wgs84_local_vertical_j2_j4_and_transport(
    const Vec3& pos_enu_m,
    const Vec3& vel_enu_m_s,
    double launch_lat_deg,
    double launch_lon_deg = 0.0,
    bool coriolis_enabled = true,
    bool planar_coriolis_only = false,
    double launch_r_m0 = -1.0
) noexcept {
    const double h = pos_enu_m[2] > 0.0 ? pos_enu_m[2] : 0.0;
    const double r_m0 =
        (launch_r_m0 > 0.0) ? launch_r_m0 : wgs84_radii_of_curvature(launch_lat_deg).first;
    const double dlat_deg = (pos_enu_m[1] / (r_m0 + h)) * kRadToDeg;
    const double lat_deg = clamp_val(launch_lat_deg + dlat_deg, -89.999, 89.999);
    const double lat_rad = lat_deg * kDegToRad;
    const double slat = std::sin(lat_rad);
    const double clat_raw = std::cos(lat_rad);
    const double clat = std::max(clat_raw, 1e-6);
    const double w_sq = 1.0 - kWgs84E2 * slat * slat;
    const double w = std::sqrt(w_sq);
    const double r_n = kWgs84A / w;
    const double r_m = kWgs84A * (1.0 - kWgs84E2) / (w_sq * w);
    const double dlon_deg = (pos_enu_m[0] / ((r_n + h) * clat)) * kRadToDeg;
    const double lon_deg = launch_lon_deg + dlon_deg;
    const double lon_rad = lon_deg * kDegToRad;
    const double slon = std::sin(lon_rad);
    const double clon = std::cos(lon_rad);

    const double alt = pos_enu_m[2];
    const Vec3 r_ecef{
        (r_n + alt) * clat_raw * clon,
        (r_n + alt) * clat_raw * slon,
        (r_n * (1.0 - kWgs84E2) + alt) * slat,
    };
    const Mat3 r_ecef_loc{
        -slon, -slat * clon, clat_raw * clon,
         clon, -slat * slon, clat_raw * slon,
          0.0,     clat_raw,            slat,
    };
    const Vec3 g_j24_ecef = eci_j2_j4_gravity(r_ecef);
    const double om2 = kWgs84Omega * kWgs84Omega;
    const Vec3 g_eff_ecef{
        g_j24_ecef[0] + om2 * r_ecef[0],
        g_j24_ecef[1] + om2 * r_ecef[1],
        g_j24_ecef[2],
    };
    const Vec3 g_loc_enu = mat3_t_vec(r_ecef_loc, g_eff_ecef);
    const double g_down = std::max(0.0, -g_loc_enu[2]);

    const double vx = vel_enu_m_s[0];
    const double vy = vel_enu_m_s[1];
    const double vz = vel_enu_m_s[2];
    const double inv_rn = 1.0 / (r_n + h);
    const double inv_rm = 1.0 / (r_m + h);

    // Exact Wander-Azimuth Local-Level (omega_en_z = 0) transport + live J2-J4 plumb deflection
    // (zero polar singularity and zero small-circle tan(lat) drift in great-circle tangent ENU).
    double ax = g_loc_enu[0] - (vx * vz) * inv_rn;
    double ay = g_loc_enu[1] - (vy * vz) * inv_rm;
    double az = (vx * vx) * inv_rn + (vy * vy) * inv_rm;
    if (coriolis_enabled) {
        const double om_y = kWgs84Omega * clat;
        const double om_z = planar_coriolis_only ? 0.0 : (kWgs84Omega * slat);
        ax += -2.0 * (om_y * vz - om_z * vy);
        ay += -2.0 * (om_z * vx);
        az += 2.0 * (om_y * vx);
    }
    return {g_down, {ax, ay, az}, {lat_deg, lon_deg, pos_enu_m[2]}, r_ecef};
}

}  // namespace dm100::earth
