#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "dm100/linalg.hpp"

namespace dm100::slosh {

inline constexpr double kXi1Cyl = 1.841183781;
inline constexpr double kXi2Cyl = 5.331442774;  // L2.3: 2nd antisymmetric cylindrical slosh mode

struct PendulumKin {
    Vec3 u;
    Vec3 du_dqx;
    Vec3 du_dqy;
    double theta;
};

[[nodiscard]] inline PendulumKin pendulum_kinematics(double qx, double qy, double l_p) noexcept {
    const double r_arc = std::sqrt(qx * qx + qy * qy);
    if (r_arc < 1e-12) {
        return {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.0};
    }
    const double theta = r_arc / l_p;
    const double inv_r = 1.0 / r_arc;
    const double ux = qx * inv_r;
    const double uy = qy * inv_r;
    const double st = std::sin(theta);
    const double ct = std::cos(theta);
    const Vec3 u{l_p * st * ux, l_p * st * uy, l_p * (1.0 - ct)};
    // Match Python: ((theta + pi) % (2.0 * pi)) - pi (note: theta > 0 here)
    const double two_pi = 2.0 * kPi;
    double rem = std::fmod(theta + kPi, two_pi);
    if (rem < 0.0) rem += two_pi;
    const double theta_w = rem - kPi;
    const double sinc = std::abs(theta_w) < 1e-9 ? 1.0 : std::sin(theta_w) / theta_w;
    const Vec3 du_dqx{ct * ux * ux + sinc * uy * uy, (ct - sinc) * ux * uy, st * ux};
    const Vec3 du_dqy{(ct - sinc) * ux * uy, ct * uy * uy + sinc * ux * ux, st * uy};
    return {u, du_dqx, du_dqy, theta};
}

[[nodiscard]] inline Vec3 slosh_body_offset_3d(
    double total_mass_kg,
    double main_propellant_kg,
    double qx,
    double qy,
    double modal_mass_fraction,
    double pendulum_length_m
) noexcept {
    if (total_mass_kg <= 0.0 || main_propellant_kg <= 0.0) {
        return {0.0, 0.0, 0.0};
    }
    const double eta = modal_mass_fraction * std::max(main_propellant_kg, 0.0) / total_mass_kg;
    const auto kin = pendulum_kinematics(qx, qy, pendulum_length_m);
    return {-eta * kin.u[0], -eta * kin.u[1], -eta * kin.u[2]};
}

struct Slosh3DOut {
    Vec3 slosh_torque_body_nm;
    Vec2 qdd_m_s2;
    double modal_mass_kg;
    double constraint_force_n;
    bool valid;
};

[[nodiscard]] inline Slosh3DOut slosh_3d_response(
    double total_mass_kg,
    const Vec3& rigid_inertia_diag,
    double main_propellant_kg,
    double station_offset_m,
    const Vec3& a_b,
    const Vec3& tau_ext,
    const Vec3& om,
    double qx,
    double qy,
    double qxd,
    double qyd,
    double modal_mass_fraction,
    double tank_radius_m,
    double tank_length_m,
    double l_p,
    double liquid_density_kg_m3,
    double surface_tension_n_m,
    double damping_ratio,
    double viscous_decay_rate_s_inv,
    double maximum_mode_force_n
) noexcept {
    const double m = modal_mass_fraction * std::max(main_propellant_kg, 0.0);
    if (m <= 1e-9 || total_mass_kg <= 0.0) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0}, 0.0, 0.0, true};
    }

    const auto kin = pendulum_kinematics(qx, qy, l_p);
    const double mu = m * (1.0 - m / total_mass_kg);
    const double depth = main_propellant_kg / (liquid_density_kg_m3 * kPi * tank_radius_m * tank_radius_m);
    const double k_wave = kXi1Cyl / tank_radius_m;
    const double omega_cap_sq =
        (surface_tension_n_m / liquid_density_kg_m3) * (k_wave * k_wave * k_wave) * std::tanh(k_wave * depth);
    const double axial = a_b[2];
    const double freq_sq = axial / l_p + omega_cap_sq;
    const double damping =
        m * (2.0 * damping_ratio * std::sqrt(std::max(0.0, freq_sq)) + viscous_decay_rate_s_inv);

    auto solve_axis = [&](double inertia_ax,
                          double u_lat,
                          double u_z,
                          double t_lat,
                          double t_z,
                          double lat_acc,
                          double tau_ax,
                          double om_ax,
                          double qd_ax,
                          double sign_couple) -> Vec3 {
        const double eff_i =
            inertia_ax + 2.0 * m * station_offset_m * u_z + mu * (u_lat * u_lat + u_z * u_z);
        const double b_c = sign_couple * (m * station_offset_m * t_lat + mu * (u_z * t_lat - u_lat * t_z));
        const double det = eff_i * mu - b_c * b_c;
        if (det <= 1e-6 || eff_i <= 1e-6) {
            return {0.0, 0.0, 0.0};
        }
        const double ai = 2.0 * (m * station_offset_m + mu * l_p) * t_z;
        const double bi = -sign_couple * (m * station_offset_m / l_p + mu) * t_z;
        const double rot_rhs = tau_ax - ai * qd_ax * om_ax - bi * qd_ax * qd_ax;
        const double mod_rhs = 0.5 * ai * om_ax * om_ax - m * (lat_acc * t_lat + axial * t_z) -
                               m * l_p * omega_cap_sq * t_z - damping * qd_ax;
        const double alpha = (mu * rot_rhs - b_c * mod_rhs) / det;
        const double qdd = (eff_i * mod_rhs - b_c * rot_rhs) / det;
        return {inertia_ax * alpha - tau_ax, qdd, alpha};
    };

    const Vec3 res_xz = solve_axis(
        rigid_inertia_diag[1], kin.u[0], kin.u[2], kin.du_dqx[0], kin.du_dqx[2], a_b[0], tau_ext[1], om[1], qxd, 1.0
    );
    const Vec3 res_yz = solve_axis(
        rigid_inertia_diag[0], kin.u[1], kin.u[2], kin.du_dqy[1], kin.du_dqy[2], a_b[1], tau_ext[0], om[0], qyd, -1.0
    );

    const double tau_y_sl = res_xz[0], qdd_x = res_xz[1], alpha_y = res_xz[2];
    const double tau_x_sl = res_yz[0], qdd_y = res_yz[1], alpha_x = res_yz[2];
    const Vec3 a_mode{
        a_b[0] + alpha_y * station_offset_m + qdd_x,
        a_b[1] - alpha_x * station_offset_m + qdd_y,
        axial,
    };
    const double c_force = m * v3_norm(a_mode);
    const bool valid =
        std::isfinite(tau_x_sl) && std::isfinite(tau_y_sl) && std::isfinite(qdd_x) &&
        std::isfinite(qdd_y) && std::isfinite(c_force) &&
        std::sqrt(kin.u[0] * kin.u[0] + kin.u[1] * kin.u[1]) <= tank_radius_m &&
        kin.u[2] >= -1e-12 && kin.u[2] <= tank_length_m && c_force <= maximum_mode_force_n;
    return {{tau_x_sl, tau_y_sl, 0.0}, {qdd_x, qdd_y}, m, c_force, valid};
}

// --- Dual-tank (LOX + CH4) 3x3 coupled slosh ---
[[nodiscard]] inline double regularized_ring_baffle_damping(
    double theta_rad, double zeta0, double kb, double eps_rad, double damping_scale
) noexcept {
    const double th2 = theta_rad * theta_rad;
    const double e2 = eps_rad * eps_rad;
    const double nl = std::sqrt(std::sqrt(th2 + e2)) - std::sqrt(eps_rad);
    return std::max(0.01, damping_scale * (zeta0 + kb * nl));
}

struct TankModalParams {
    double m_mode;
    double l_p;
    double z_act;
};

[[nodiscard]] inline TankModalParams tank_modal_params(
    double liquid_mass_kg,
    double liquid_depth_m,
    double tank_bottom_m,
    double tank_radius_m,
    double min_lp,
    double max_lp
) noexcept {
    if (liquid_mass_kg <= 1e-6 || liquid_depth_m <= 1e-4) {
        return {0.0, min_lp, tank_bottom_m};
    }
    const double r = tank_radius_m;
    const double h = liquid_depth_m;
    const double th = std::tanh(kXi1Cyl * h / r);
    const double frac = clamp_val(
        (2.0 * r / (kXi1Cyl * (kXi1Cyl * kXi1Cyl - 1.0) * h)) * th, 0.0, 0.85
    );
    const double m_mode = liquid_mass_kg * frac;
    const double l_p = clamp_val(r / std::max(kXi1Cyl * th, 1e-6), min_lp, max_lp);
    const double z_act = tank_bottom_m + h - (r / kXi1Cyl) * th;
    return {m_mode, l_p, z_act};
}

struct DualSloshParams {
    double tank_inner_radius_m;
    double lox_mass_fraction;
    double lox_density_kg_m3;
    double ch4_density_kg_m3;
    double lox_bottom_m;
    double ch4_bottom_m;
    double ring_baffle_zeta0;
    double ring_baffle_kb;
    double ring_baffle_eps_rad;
    double damping_scale;
    double surface_tension_lox_n_m;
    double surface_tension_ch4_n_m;
    double viscous_decay_rate_s_inv;
    double zero_g_wall_drag_s_inv;
    double wall_confinement_angle_rad;
    double wall_confinement_radius_frac;
    double wall_stiffness_s_inv2;
    double wall_damping_s_inv;
    double wall_ramp_width_m;
    double maximum_mode_force_n;
    double min_pendulum_length_m;
    double max_pendulum_length_m;
    double dome_depth_m{0.0};
    // L2.3: 2nd slosh mode, 3D Coriolis rotary swirl & Miles discrete ring-baffle depth damping
    bool use_v70_slosh_v2{false};
};

/// L2.3: Miles discrete ring-baffle depth-dependent damping multiplier (peaks near baffle depth).
[[nodiscard]] inline double miles_discrete_baffle_factor(double liquid_depth_m) noexcept {
    // 4 internal ring baffles spaced every 1.65 m along the tank cylinder
    static constexpr double kBaffleZ[4] = {1.35, 3.00, 4.65, 6.30};
    double proximity = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double dz = (liquid_depth_m - kBaffleZ[i]) / 0.45;
        proximity += std::exp(-(dz * dz));
    }
    // Between baffles damping dips to 0.72x; near a ring baffle peaks at 1.45x
    return clamp_val(0.72 + 0.73 * std::min(1.0, proximity), 0.70, 1.50);
}

struct DomeFillSloshGeom {
    double h_surf_m;
    double h_eq_m;
    double r_eff_m;
};

[[nodiscard]] inline DomeFillSloshGeom compute_dome_slosh_geom(
    double liquid_mass_kg, double density_kg_m3, double r_in, double dome_depth_m
) noexcept {
    const double area = kPi * r_in * r_in;
    if (dome_depth_m <= 1e-9 || liquid_mass_kg <= 1e-12) {
        const double h = std::max(0.0, liquid_mass_kg) / (std::max(1.0, density_kg_m3) * area);
        return {h, h, r_in};
    }
    const double v_liq = liquid_mass_kg / std::max(1.0, density_kg_m3);
    const double v_dome = (2.0 / 3.0) * area * dome_depth_m;
    if (v_liq <= v_dome) {
        const double w = clamp_val(v_liq / v_dome, 0.0, 1.0);
        const double eta = clamp_val(
            1.0 + 2.0 * std::cos((2.0 * kPi - std::acos(clamp_val(1.0 - w, -1.0, 1.0))) / 3.0),
            0.0,
            1.0
        );
        const double h_surf = eta * dome_depth_m;
        const double r_eff = r_in * std::sqrt(std::max(0.08, 2.0 * eta - eta * eta));
        const double h_eq = v_liq / (kPi * r_eff * r_eff);
        return {h_surf, h_eq, r_eff};
    }
    const double h_surf = dome_depth_m + (v_liq - v_dome) / area;
    const double h_eq = v_liq / area;
    return {h_surf, h_eq, r_in};
}

[[nodiscard]] inline Vec3 dual_slosh_body_offset_3d(
    double total_mass_kg,
    double main_propellant_kg,
    double lox_qx,
    double lox_qy,
    double ch4_qx,
    double ch4_qy,
    const DualSloshParams& p
) noexcept {
    if (total_mass_kg <= 0.0 || main_propellant_kg <= 0.0) {
        return {0.0, 0.0, 0.0};
    }
    const double main = std::max(0.0, main_propellant_kg);
    const double m_lox_liq = main * p.lox_mass_fraction;
    const double m_ch4_liq = main - m_lox_liq;
    const auto g_lox = compute_dome_slosh_geom(m_lox_liq, p.lox_density_kg_m3, p.tank_inner_radius_m, p.dome_depth_m);
    const auto g_ch4 = compute_dome_slosh_geom(m_ch4_liq, p.ch4_density_kg_m3, p.tank_inner_radius_m, p.dome_depth_m);

    const auto tp1 = tank_modal_params(
        m_lox_liq, g_lox.h_eq_m, p.lox_bottom_m + (g_lox.h_surf_m - g_lox.h_eq_m), g_lox.r_eff_m,
        p.min_pendulum_length_m, p.max_pendulum_length_m
    );
    const auto tp2 = tank_modal_params(
        m_ch4_liq, g_ch4.h_eq_m, p.ch4_bottom_m + (g_ch4.h_surf_m - g_ch4.h_eq_m), g_ch4.r_eff_m,
        p.min_pendulum_length_m, p.max_pendulum_length_m
    );
    const auto k1 = pendulum_kinematics(lox_qx, lox_qy, tp1.l_p);
    const auto k2 = pendulum_kinematics(ch4_qx, ch4_qy, tp2.l_p);
    const double inv_m = -1.0 / total_mass_kg;
    return {
        inv_m * (tp1.m_mode * k1.u[0] + tp2.m_mode * k2.u[0]),
        inv_m * (tp1.m_mode * k1.u[1] + tp2.m_mode * k2.u[1]),
        inv_m * (tp1.m_mode * k1.u[2] + tp2.m_mode * k2.u[2]),
    };
}

struct DualSlosh3DOut {
    Vec3 slosh_torque_body_nm;
    Vec2 lox_qdd_m_s2;
    Vec2 ch4_qdd_m_s2;
    double lox_modal_mass_kg;
    double ch4_modal_mass_kg;
    double lox_freq_hz;
    double ch4_freq_hz;
    double constraint_force_n;
    bool valid;
};

[[nodiscard]] inline DualSlosh3DOut dual_slosh_3d_response(
    double total_mass_kg,
    const Vec3& rigid_inertia_diag,
    double main_propellant_kg,
    double cg_station_m,
    const Vec3& a_b,
    const Vec3& tau_ext,
    const Vec3& om,
    const Vec4& lox_st,  // qx, qy, qxd, qyd
    const Vec4& ch4_st,  // qx, qy, qxd, qyd
    const DualSloshParams& p
) noexcept {
    if (main_propellant_kg <= 1e-6 || total_mass_kg <= 0.0) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, 0.0, 0.0, 0.0, 0.0, 0.0, true};
    }
    const double main = std::max(0.0, main_propellant_kg);
    const double r_in = p.tank_inner_radius_m;
    const double m_lox_liq = main * p.lox_mass_fraction;
    const double m_ch4_liq = main - m_lox_liq;
    const auto g_lox = compute_dome_slosh_geom(m_lox_liq, p.lox_density_kg_m3, r_in, p.dome_depth_m);
    const auto g_ch4 = compute_dome_slosh_geom(m_ch4_liq, p.ch4_density_kg_m3, r_in, p.dome_depth_m);
    const double h_lox = g_lox.h_eq_m;
    const double h_ch4 = g_ch4.h_eq_m;

    const auto tp1 = tank_modal_params(
        m_lox_liq, g_lox.h_eq_m, p.lox_bottom_m + (g_lox.h_surf_m - g_lox.h_eq_m), g_lox.r_eff_m,
        p.min_pendulum_length_m, p.max_pendulum_length_m
    );
    const auto tp2 = tank_modal_params(
        m_ch4_liq, g_ch4.h_eq_m, p.ch4_bottom_m + (g_ch4.h_surf_m - g_ch4.h_eq_m), g_ch4.r_eff_m,
        p.min_pendulum_length_m, p.max_pendulum_length_m
    );
    const double m1 = tp1.m_mode, lp1 = tp1.l_p, z1 = tp1.z_act;
    const double m2 = tp2.m_mode, lp2 = tp2.l_p, z2 = tp2.z_act;
    if (m1 <= 1e-9 && m2 <= 1e-9) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, 0.0, 0.0, 0.0, 0.0, 0.0, true};
    }

    const double axial = a_b[2];
    const double k_wave1 = kXi1Cyl / g_lox.r_eff_m;
    const double k_wave2 = kXi1Cyl / g_ch4.r_eff_m;

    const auto k1 = pendulum_kinematics(lox_st[0], lox_st[1], lp1);
    const auto k2 = pendulum_kinematics(ch4_st[0], ch4_st[1], lp2);
    const double d1 = z1 - cg_station_m;
    const double d2 = z2 - cg_station_m;
    const double mu1 = m1 * (1.0 - m1 / total_mass_kg);
    const double mu2 = m2 * (1.0 - m2 / total_mass_kg);

    const double om_cap1_sq =
        (p.surface_tension_lox_n_m / p.lox_density_kg_m3) * (k_wave1 * k_wave1 * k_wave1) *
        std::tanh(k_wave1 * std::max(h_lox, 1e-4));
    const double om_cap2_sq =
        (p.surface_tension_ch4_n_m / p.ch4_density_kg_m3) * (k_wave2 * k_wave2 * k_wave2) *
        std::tanh(k_wave2 * std::max(h_ch4, 1e-4));
    const double freq1_sq = axial / lp1 + om_cap1_sq;
    const double freq2_sq = axial / lp2 + om_cap2_sq;

    double zeta1 = regularized_ring_baffle_damping(
        k1.theta, p.ring_baffle_zeta0, p.ring_baffle_kb, p.ring_baffle_eps_rad, p.damping_scale
    );
    double zeta2 = regularized_ring_baffle_damping(
        k2.theta, p.ring_baffle_zeta0, p.ring_baffle_kb, p.ring_baffle_eps_rad, p.damping_scale
    );
    if (p.use_v70_slosh_v2) {
        zeta1 *= miles_discrete_baffle_factor(g_lox.h_surf_m);
        zeta2 *= miles_discrete_baffle_factor(g_ch4.h_surf_m);
    }
    const double u_zg = clamp_val(1.0 - std::max(0.0, axial), 0.0, 1.0);
    const double visc_eff =
        p.viscous_decay_rate_s_inv + p.zero_g_wall_drag_s_inv * (u_zg * u_zg * (3.0 - 2.0 * u_zg));
    const double damp1 = m1 * (2.0 * zeta1 * std::sqrt(std::max(0.0, freq1_sq)) + visc_eff);
    const double damp2 = m2 * (2.0 * zeta2 * std::sqrt(std::max(0.0, freq2_sq)) + visc_eff);

    auto wall_force = [&](const Vec4& st, double mj, double lpj) -> Vec2 {
        const double r_arc = std::sqrt(st[0] * st[0] + st[1] * st[1]);
        const double q_lim =
            std::min(p.wall_confinement_angle_rad * lpj, p.wall_confinement_radius_frac * r_in);
        if (mj <= 1e-9 || r_arc <= q_lim || r_arc <= 1e-12) {
            return {0.0, 0.0};
        }
        const double exc = r_arc - q_lim;
        const double nx = st[0] / r_arc;
        const double ny = st[1] / r_arc;
        const double v_rad = st[2] * nx + st[3] * ny;
        const double ramp = std::min(1.0, exc / std::max(p.wall_ramp_width_m, 0.05));
        const double f_sp = mj * p.wall_stiffness_s_inv2 * exc * (1.0 + exc / std::max(q_lim, 0.10));
        const double f_dp = mj * p.wall_damping_s_inv * ramp * std::max(0.0, v_rad);
        const double f_mag = f_sp + f_dp;
        return {-f_mag * nx, -f_mag * ny};
    };

    const Vec2 fw1 = wall_force(lox_st, m1, lp1);
    const Vec2 fw2 = wall_force(ch4_st, m2, lp2);

    auto solve_plane = [&](double inertia_ax,
                           double u1_lat,
                           double u1_z,
                           double t1_lat,
                           double t1_z,
                           double u2_lat,
                           double u2_z,
                           double t2_lat,
                           double t2_z,
                           double lat_acc,
                           double tau_ax,
                           double om_ax,
                           double qd1,
                           double qd2,
                           double f_wall1,
                           double f_wall2,
                           double sign_couple) -> Vec4 {
        const double eff_i = inertia_ax + 2.0 * m1 * d1 * u1_z + mu1 * (u1_lat * u1_lat + u1_z * u1_z) +
                             2.0 * m2 * d2 * u2_z + mu2 * (u2_lat * u2_lat + u2_z * u2_z);
        const double b1 = sign_couple * (m1 * d1 * t1_lat + mu1 * (u1_z * t1_lat - u1_lat * t1_z));
        const double b2 = sign_couple * (m2 * d2 * t2_lat + mu2 * (u2_z * t2_lat - u2_lat * t2_z));
        const double c12 = -(m1 * m2 / total_mass_kg) * (t1_lat * t2_lat + t1_z * t2_z);

        const double ai1 = 2.0 * (m1 * d1 + mu1 * lp1) * t1_z;
        const double bi1 = -sign_couple * (m1 * d1 / lp1 + mu1) * t1_z;
        const double ai2 = 2.0 * (m2 * d2 + mu2 * lp2) * t2_z;
        const double bi2 = -sign_couple * (m2 * d2 / lp2 + mu2) * t2_z;

        const double rot_rhs =
            tau_ax - ai1 * qd1 * om_ax - bi1 * qd1 * qd1 - ai2 * qd2 * om_ax - bi2 * qd2 * qd2;
        const double mod1_rhs = 0.5 * ai1 * om_ax * om_ax - m1 * (lat_acc * t1_lat + axial * t1_z) -
                                m1 * lp1 * om_cap1_sq * t1_z - damp1 * qd1 + f_wall1;
        const double mod2_rhs = 0.5 * ai2 * om_ax * om_ax - m2 * (lat_acc * t2_lat + axial * t2_z) -
                                m2 * lp2 * om_cap2_sq * t2_z - damp2 * qd2 + f_wall2;

        double alpha = 0.0, qdd1 = 0.0, qdd2 = 0.0;
        if (m1 > 1e-9 && m2 > 1e-9) {
            const Mat3 mat{eff_i, b1, b2, b1, mu1, c12, b2, c12, mu2};
            const Vec3 rhs{rot_rhs, mod1_rhs, mod2_rhs};
            Vec3 sol{};
            if (!solve_3x3(mat, rhs, sol)) {
                return {0.0, 0.0, 0.0, 0.0};
            }
            alpha = sol[0];
            qdd1 = sol[1];
            qdd2 = sol[2];
        } else if (m1 > 1e-9) {
            const double det = eff_i * mu1 - b1 * b1;
            if (det <= 1e-6) return {0.0, 0.0, 0.0, 0.0};
            alpha = (mu1 * rot_rhs - b1 * mod1_rhs) / det;
            qdd1 = (eff_i * mod1_rhs - b1 * rot_rhs) / det;
        } else {
            const double det = eff_i * mu2 - b2 * b2;
            if (det <= 1e-6) return {0.0, 0.0, 0.0, 0.0};
            alpha = (mu2 * rot_rhs - b2 * mod2_rhs) / det;
            qdd2 = (eff_i * mod2_rhs - b2 * rot_rhs) / det;
        }
        return {inertia_ax * alpha - tau_ax, qdd1, qdd2, alpha};
    };

    const Vec4 xz = solve_plane(
        rigid_inertia_diag[1],
        k1.u[0], k1.u[2], k1.du_dqx[0], k1.du_dqx[2],
        k2.u[0], k2.u[2], k2.du_dqx[0], k2.du_dqx[2],
        a_b[0], tau_ext[1], om[1], lox_st[2], ch4_st[2], fw1[0], fw2[0], 1.0
    );
    const Vec4 yz = solve_plane(
        rigid_inertia_diag[0],
        k1.u[1], k1.u[2], k1.du_dqy[1], k1.du_dqy[2],
        k2.u[1], k2.u[2], k2.du_dqy[1], k2.du_dqy[2],
        a_b[1], tau_ext[0], om[0], lox_st[3], ch4_st[3], fw1[1], fw2[1], -1.0
    );

    const double tau_y_sl = xz[0];
    double qdd1_x = xz[1], qdd2_x = xz[2];
    const double alpha_y = xz[3];
    const double tau_x_sl = yz[0];
    double qdd1_y = yz[1], qdd2_y = yz[2];
    const double alpha_x = yz[3];
    double tau_z_swirl = 0.0;
    if (p.use_v70_slosh_v2) {
        // L2.3: 3D Coriolis rotary swirl coupling (-2 * omega_z x q_dot) + bounded swirl roll torque
        const double om_z = om[2];
        qdd1_x += 2.0 * om_z * lox_st[3];
        qdd1_y -= 2.0 * om_z * lox_st[2];
        qdd2_x += 2.0 * om_z * ch4_st[3];
        qdd2_y -= 2.0 * om_z * ch4_st[2];
        // Rotary swirl angular-momentum transfer to tank wall via anti-vortex baffles
        const double h_swirl1 = m1 * (lox_st[0] * lox_st[3] - lox_st[1] * lox_st[2]);
        const double h_swirl2 = m2 * (ch4_st[0] * ch4_st[3] - ch4_st[1] * ch4_st[2]);
        tau_z_swirl = clamp_val(-0.18 * (h_swirl1 + h_swirl2), -650.0, 650.0);
    }

    const Vec3 a_mode1{a_b[0] + alpha_y * d1 + qdd1_x, a_b[1] - alpha_x * d1 + qdd1_y, axial};
    const Vec3 a_mode2{a_b[0] + alpha_y * d2 + qdd2_x, a_b[1] - alpha_x * d2 + qdd2_y, axial};
    const double c_force = std::max(m1 * v3_norm(a_mode1), m2 * v3_norm(a_mode2));
    const double rad1 = std::sqrt(k1.u[0] * k1.u[0] + k1.u[1] * k1.u[1]);
    const double rad2 = std::sqrt(k2.u[0] * k2.u[0] + k2.u[1] * k2.u[1]);
    const bool valid =
        std::isfinite(tau_x_sl) && std::isfinite(tau_y_sl) && std::isfinite(qdd1_x) &&
        std::isfinite(qdd1_y) && std::isfinite(qdd2_x) && std::isfinite(qdd2_y) &&
        std::isfinite(c_force) && rad1 <= r_in + 1e-6 && rad2 <= r_in + 1e-6 &&
        c_force <= p.maximum_mode_force_n;
    const double f1_hz = m1 > 1e-9 ? std::sqrt(std::max(0.0, freq1_sq)) / (2.0 * kPi) : 0.0;
    const double f2_hz = m2 > 1e-9 ? std::sqrt(std::max(0.0, freq2_sq)) / (2.0 * kPi) : 0.0;
    return {
        {tau_x_sl, tau_y_sl, tau_z_swirl},
        {qdd1_x, qdd1_y},
        {qdd2_x, qdd2_y},
        m1,
        m2,
        f1_hz,
        f2_hz,
        c_force,
        valid,
    };
}

/// L2.3: Zero-heap 2nd lateral slosh mode (xi_2 = 5.33144) oscillator per tank (LOX + CH4).
struct SloshMode2StateCpp {
    Vec2 q_lox{0.0, 0.0};
    Vec2 qd_lox{0.0, 0.0};
    Vec2 q_ch4{0.0, 0.0};
    Vec2 qd_ch4{0.0, 0.0};
};

struct SloshMode2OutCpp {
    Vec3 torque_body_nm{0.0, 0.0, 0.0};
    Vec2 lateral_force_xy_n{0.0, 0.0};
    double mode2_freq_hz{0.0};
};

[[nodiscard]] inline SloshMode2OutCpp step_slosh_mode2_v70(
    SloshMode2StateCpp& st,
    double dt_s,
    double main_propellant_kg,
    double cg_station_m,
    const Vec3& a_b,
    double omega_z_rad_s,
    const DualSloshParams& p
) noexcept {
    SloshMode2OutCpp out{};
    if (main_propellant_kg <= 20.0) {
        return out;
    }
    const double m_lox = main_propellant_kg * p.lox_mass_fraction;
    const double m_ch4 = main_propellant_kg - m_lox;
    const double r_in = std::max(p.tank_inner_radius_m, 0.3);
    const double area = kPi * r_in * r_in;
    const double a_ax = std::max(0.15, a_b[2]);
    const double dt = clamp_val(dt_s, 1e-4, 0.02);

    auto step_tank = [&](double m_liq, double rho, double z_bot, Vec2& q, Vec2& qd) noexcept -> double {
        if (m_liq <= 10.0) return 0.0;
        const double h = m_liq / (rho * area);
        const double th = std::tanh(kXi2Cyl * h / r_in);
        // Exact NASA SP-106 2nd-mode mass fraction (~3-5% of liquid mass, ~1.70x 1st-mode freq)
        const double frac2 = clamp_val(
            (2.0 * r_in / (kXi2Cyl * (kXi2Cyl * kXi2Cyl - 1.0) * std::max(h, 0.05))) * th, 0.0, 0.08
        );
        const double m2 = m_liq * frac2;
        const double lp2 = clamp_val(r_in / std::max(kXi2Cyl * th, 1e-4), 0.12, 1.5);
        const double wn = std::sqrt(a_ax / lp2);
        const double zeta = clamp_val(
            1.15 * p.ring_baffle_zeta0 * p.damping_scale * miles_discrete_baffle_factor(h), 0.04, 0.35
        );
        const double q_lim = 0.25 * r_in;
        // Symplectic midpoint update with 3D Coriolis rotary swirl
        const double ax_q = -a_b[0] - 2.0 * zeta * wn * qd[0] - wn * wn * q[0] + 2.0 * omega_z_rad_s * qd[1];
        const double ay_q = -a_b[1] - 2.0 * zeta * wn * qd[1] - wn * wn * q[1] - 2.0 * omega_z_rad_s * qd[0];
        qd[0] = clamp_val(qd[0] + ax_q * dt, -3.0, 3.0);
        qd[1] = clamp_val(qd[1] + ay_q * dt, -3.0, 3.0);
        q[0] = clamp_val(q[0] + qd[0] * dt, -q_lim, q_lim);
        q[1] = clamp_val(q[1] + qd[1] * dt, -q_lim, q_lim);
        const double fx = clamp_val(-m2 * (wn * wn * q[0] + 2.0 * zeta * wn * qd[0]), -25'000.0, 25'000.0);
        const double fy = clamp_val(-m2 * (wn * wn * q[1] + 2.0 * zeta * wn * qd[1]), -25'000.0, 25'000.0);
        const double z_act = z_bot + h - (r_in / kXi2Cyl) * th;
        const double d_arm = z_act - cg_station_m;
        out.lateral_force_xy_n[0] += fx;
        out.lateral_force_xy_n[1] += fy;
        out.torque_body_nm[0] += -d_arm * fy;
        out.torque_body_nm[1] += d_arm * fx;
        return wn / (2.0 * kPi);
    };
    const double f_l = step_tank(m_lox, p.lox_density_kg_m3, p.lox_bottom_m, st.q_lox, st.qd_lox);
    const double f_c = step_tank(m_ch4, p.ch4_density_kg_m3, p.ch4_bottom_m, st.q_ch4, st.qd_ch4);
    out.mode2_freq_hz = std::max(f_l, f_c);
    return out;
}

}  // namespace dm100::slosh
