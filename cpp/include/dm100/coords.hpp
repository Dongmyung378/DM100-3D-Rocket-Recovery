#pragma once

#include <cmath>

#include "dm100/linalg.hpp"

namespace dm100::coords {

[[nodiscard]] inline Vec4 normalize_quat_wxyz(const Vec4& q, bool canonical = false) noexcept {
    const double n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    const double norm = std::sqrt(n2);
    if (!std::isfinite(norm) || norm < 1e-15) {
        return {1.0, 0.0, 0.0, 0.0};
    }
    const double inv = 1.0 / norm;
    Vec4 u{q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv};
    if (canonical && u[0] < 0.0) {
        u = {-u[0], -u[1], -u[2], -u[3]};
    }
    return u;
}

[[nodiscard]] constexpr Vec4 quat_conjugate_wxyz(const Vec4& q) noexcept {
    return {q[0], -q[1], -q[2], -q[3]};
}

[[nodiscard]] constexpr Vec4 quat_multiply_wxyz(const Vec4& q1, const Vec4& q2) noexcept {
    return {
        q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3],
        q1[0] * q2[1] + q1[1] * q2[0] + q1[2] * q2[3] - q1[3] * q2[2],
        q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1],
        q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0],
    };
}

[[nodiscard]] inline Vec4 axis_angle_to_quat_wxyz(const Vec3& axis, double angle_rad) noexcept {
    const double norm = v3_norm(axis);
    if (norm < 1e-15) {
        return {1.0, 0.0, 0.0, 0.0};
    }
    const double inv = 1.0 / norm;
    const double half = 0.5 * angle_rad;
    const double s = std::sin(half);
    return {std::cos(half), axis[0] * inv * s, axis[1] * inv * s, axis[2] * inv * s};
}

[[nodiscard]] inline Mat3 quat_to_rotmat(const Vec4& q) noexcept {
    const Vec4 u = normalize_quat_wxyz(q, false);
    const double w = u[0], x = u[1], y = u[2], z = u[3];
    const double xx = x * x, yy = y * y, zz = z * z;
    const double xy = x * y, xz = x * z, yz = y * z;
    const double wx = w * x, wy = w * y, wz = w * z;
    return {
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
        2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
        2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy),
    };
}

[[nodiscard]] inline Vec4 rotmat_to_quat_wxyz(const Mat3& r) noexcept {
    const double tr = r[0] + r[4] + r[8];
    Vec4 q{};
    if (tr > 0.0) {
        const double s = 2.0 * std::sqrt(tr + 1.0);
        q = {0.25 * s, (r[7] - r[5]) / s, (r[2] - r[6]) / s, (r[3] - r[1]) / s};
    } else if (r[0] >= r[4] && r[0] >= r[8]) {
        const double s = 2.0 * std::sqrt(std::max(1e-18, 1.0 + r[0] - r[4] - r[8]));
        q = {(r[7] - r[5]) / s, 0.25 * s, (r[1] + r[3]) / s, (r[2] + r[6]) / s};
    } else if (r[4] >= r[8]) {
        const double s = 2.0 * std::sqrt(std::max(1e-18, 1.0 + r[4] - r[0] - r[8]));
        q = {(r[2] - r[6]) / s, (r[1] + r[3]) / s, 0.25 * s, (r[5] + r[7]) / s};
    } else {
        const double s = 2.0 * std::sqrt(std::max(1e-18, 1.0 + r[8] - r[0] - r[4]));
        q = {(r[3] - r[1]) / s, (r[2] + r[6]) / s, (r[5] + r[7]) / s, 0.25 * s};
    }
    return normalize_quat_wxyz(q, true);
}

[[nodiscard]] inline double tilt_angle_rad(const Vec4& q) noexcept {
    const Vec4 u = normalize_quat_wxyz(q, false);
    const double r22 = 1.0 - 2.0 * (u[1] * u[1] + u[2] * u[2]);
    return std::acos(clamp_val(r22, -1.0, 1.0));
}

[[nodiscard]] inline double roll_angle_rad(const Vec4& q) noexcept {
    const Mat3 r = quat_to_rotmat(q);
    const Vec3 zb{r[2], r[5], r[8]};
    const Vec3 yb{r[1], r[4], r[7]};
    Vec3 y_ref{0.0, 1.0, 0.0};
    if (std::abs(zb[1]) > 0.98) {
        y_ref = {1.0, 0.0, 0.0};
    }
    const double proj = v3_dot(y_ref, zb);
    Vec3 y0 = v3_sub(y_ref, v3_scale(zb, proj));
    const double n0 = v3_norm(y0);
    y0 = v3_scale(y0, 1.0 / n0);
    const Vec3 x0 = v3_cross(y0, zb);
    return std::atan2(-v3_dot(yb, x0), v3_dot(yb, y0));
}

/// L7.1: 360-degree singularity-free Hopf parallel-transport pointing quaternion.
/// Maps +Z -> dir_enu with zero twist (exact match to legacy East XZ plane, C-inf smooth
/// across Polar/SSO North/South 0/180 deg with zero 90-deg roll jump and zero pad roll offset).
[[nodiscard]] inline Vec4 pointing_dir_to_quat_az_wxyz(
    const Vec3& dir_enu, double launch_azimuth_deg
) noexcept {
    const double nrm = v3_norm(dir_enu);
    const Vec3 zb = nrm < 1e-12 ? Vec3{0.0, 0.0, 1.0} : v3_scale(dir_enu, 1.0 / nrm);
    if (zb[2] > -0.999) {
        return normalize_quat_wxyz({1.0 + zb[2], -zb[1], zb[0], 0.0}, true);
    }
    const double az = deg2rad(launch_azimuth_deg);
    return normalize_quat_wxyz({0.0, -std::cos(az), std::sin(az), 0.0}, true);
}

/// L7.1: 360-degree singularity-free Hopf parallel-transport roll angle about body +z_b.
[[nodiscard]] inline double roll_angle_az_rad(const Vec4& q, double launch_azimuth_deg) noexcept {
    const Vec4 u = normalize_quat_wxyz(q, true);
    const Mat3 r = quat_to_rotmat(u);
    const Vec3 zb{r[2], r[5], r[8]};
    const Vec4 q_ref = pointing_dir_to_quat_az_wxyz(zb, launch_azimuth_deg);
    Vec4 q_rel = quat_multiply_wxyz(quat_conjugate_wxyz(q_ref), u);
    if (q_rel[0] < 0.0) {
        q_rel = {-q_rel[0], -q_rel[1], -q_rel[2], -q_rel[3]};
    }
    return 2.0 * std::atan2(q_rel[3], q_rel[0]);
}

[[nodiscard]] inline Vec3 com_to_base_pos_enu(
    const Vec3& pos_com_enu_m, const Vec4& q_wxyz, double cg_station_m
) noexcept {
    const Mat3 r = quat_to_rotmat(q_wxyz);
    return {
        pos_com_enu_m[0] - cg_station_m * r[2],
        pos_com_enu_m[1] - cg_station_m * r[5],
        pos_com_enu_m[2] - cg_station_m * r[8],
    };
}

[[nodiscard]] inline Vec3 base_to_com_pos_enu(
    const Vec3& pos_base_enu_m, const Vec4& q_wxyz, double cg_station_m
) noexcept {
    const Mat3 r = quat_to_rotmat(q_wxyz);
    return {
        pos_base_enu_m[0] + cg_station_m * r[2],
        pos_base_enu_m[1] + cg_station_m * r[5],
        pos_base_enu_m[2] + cg_station_m * r[8],
    };
}

[[nodiscard]] inline Vec3 rotate_body_to_world(const Vec4& q_wxyz, const Vec3& vec_body) noexcept {
    return m3_mul_v3(quat_to_rotmat(q_wxyz), vec_body);
}

[[nodiscard]] inline Vec3 rotate_world_to_body(const Vec4& q_wxyz, const Vec3& vec_world) noexcept {
    return m3_tmul_v3(quat_to_rotmat(q_wxyz), vec_world);
}

struct ComStateOut {
    Vec3 p_com;
    Vec3 v_com;
    Vec4 q_canon;
};

[[nodiscard]] inline ComStateOut com_state_from_base(
    const Vec3& p_base,
    const Vec4& q_raw,
    const Vec3& v_base,
    const Vec3& omega_b,
    double cg_station_m
) noexcept {
    const Vec4 q = normalize_quat_wxyz(q_raw, true);
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double xx = x * x, yy = y * y, zz = z * z;
    const double xy = x * y, xz = x * z, yz = y * z;
    const double wx = w * x, wy = w * y, wz = w * z;
    const Mat3 r{
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
        2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
        2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy),
    };
    const Vec3 p_com{
        p_base[0] + cg_station_m * r[2],
        p_base[1] + cg_station_m * r[5],
        p_base[2] + cg_station_m * r[8],
    };
    // omega_b x [0, 0, cg] = [omega_b[1]*cg, -omega_b[0]*cg, 0]
    const Vec3 oxr{omega_b[1] * cg_station_m, -omega_b[0] * cg_station_m, 0.0};
    const Vec3 dv = m3_mul_v3(r, oxr);
    const Vec3 v_com{v_base[0] + dv[0], v_base[1] + dv[1], v_base[2] + dv[2]};
    return {p_com, v_com, q};
}

[[nodiscard]] inline Vec4 pointing_dir_to_quat_wxyz(const Vec3& dir_enu) noexcept {
    const double nrm = v3_norm(dir_enu);
    const Vec3 zb = nrm < 1e-12 ? Vec3{0.0, 0.0, 1.0} : v3_scale(dir_enu, 1.0 / nrm);
    Vec3 y_ref{0.0, 1.0, 0.0};
    if (std::abs(zb[1]) > 0.98) {
        y_ref = {1.0, 0.0, 0.0};
    }
    const double proj = v3_dot(y_ref, zb);
    Vec3 yb = v3_sub(y_ref, v3_scale(zb, proj));
    yb = v3_scale(yb, 1.0 / v3_norm(yb));
    Vec3 xb = v3_cross(yb, zb);
    xb = v3_scale(xb, 1.0 / v3_norm(xb));
    const Mat3 rot{
        xb[0], yb[0], zb[0],
        xb[1], yb[1], zb[1],
        xb[2], yb[2], zb[2],
    };
    return rotmat_to_quat_wxyz(rot);
}

}  // namespace dm100::coords
