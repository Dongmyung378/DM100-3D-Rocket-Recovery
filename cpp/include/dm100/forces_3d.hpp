#pragma once

#include <cmath>

#include "dm100/atmosphere_wind.hpp"
#include "dm100/coords.hpp"
#include "dm100/linalg.hpp"

namespace dm100::forces {

struct VehicleForceParams {
    // Geometry
    double body_radius_m;
    double body_length_m;
    double nozzle_station_m;
    double rcs_arm_m;
    // Aerodynamics
    double axial_cd_ascent;
    double axial_cd_descent;
    double normal_cd;
    double transonic_drag_rise;
    double pressure_center_ascent_m;
    double pressure_center_descent_m;
    double slender_lift_slope;
    double ascent_slender_lift_slope{0.0};
    double rotation_damping;
    double roll_damping;
    // Propulsion
    double sea_level_thrust_n;
    double nozzle_exit_area_m2;
    double sea_level_isp_s;
    double rcs_isp_s;
    double gimbal_limit_deg;
    // Fins
    double fin_station_m;
    double fin_radial_center_m;
    double fin_per_area_m2;
    double fin_control_max_alpha_deg;
    double fin_base_drag_coeff;
    double fin_lift_slope_rad_inv;
    double fin_max_lift_coeff;
    double fin_induced_drag_factor;
    double fin_hinge_arm_m;
    double fin_hinge_limit_nm{7500.0};
    bool use_v60_core_physics{false};
};

struct SingleEngineThrustOut {
    double thrust_n;
    double flow_kg_s;
};

/// L1.1 Active-nozzle back-pressure & Summerfield separation-coupled single-engine thrust/flow.
[[nodiscard]] inline SingleEngineThrustOut compute_single_engine_thrust_v60(
    double per_eng_throttle,
    double ambient_pressure_pa,
    double sea_level_thrust_7_n,
    double nozzle_exit_area_7_m2,
    double sea_level_isp_s,
    double thrust_scale,
    double delivered_ratio
) noexcept {
    if (per_eng_throttle <= 0.0 || delivered_ratio <= 0.0) {
        return {0.0, 0.0};
    }
    const double th = clamp_val(per_eng_throttle, 0.0, 1.2);
    const double f_sl_1 = sea_level_thrust_7_n / 7.0;
    const double a_e_1 = nozzle_exit_area_7_m2 / 7.0;
    const double f_vac_1 = (f_sl_1 + 101'325.0 * a_e_1) * thrust_scale;
    const double dth = 1.0 - std::min(th, 1.0);
    const double eta_cstar = 1.0 - 0.015 * dth * dth;
    const double p_e = 72'000.0 * th;
    const double r_sep = p_e / std::max(ambient_pressure_pa, 100.0);
    const double s_sep = clamp_val(r_sep / 0.38, 0.0, 1.0);
    const double f_sep = s_sep * (0.55 + 0.45 * std::sqrt(s_sep));
    const double thrust_1 =
        std::max(0.0, (eta_cstar * th * f_vac_1 - ambient_pressure_pa * a_e_1 * f_sep) * delivered_ratio);
    const double flow_1 = th * (f_sl_1 * thrust_scale / (sea_level_isp_s * kG0)) * delivered_ratio;
    return {thrust_1, flow_1};
}

struct BodyAeroOut {
    Vec3 f_world_n;
    Vec3 tau_body_nm;
    double q_pa;
    double heat_flux_w_m2;
    double mach;
    double alpha_deg;
    double aero_roll_deg;
};

struct FinsAeroOut {
    Vec3 f_world_n;
    Vec3 tau_body_nm;
    Vec4 hinges_nm;
};

struct ForcesTorquesOut {
    Vec3 force_world_n;
    Vec3 torque_body_nm;
    Vec3 aero_force_world_n;
    Vec3 aero_torque_body_nm;
    Vec3 fin_force_world_n;
    Vec3 fin_torque_body_nm;
    Vec4 fin_hinge_nm;
    double thrust_n;
    double main_flow_kg_s;
    double rcs_flow_kg_s;
    double dynamic_pressure_pa;
    double heat_flux_w_m2;
    double mach;
    double total_alpha_deg;
    double aero_roll_deg;
};

[[nodiscard]] inline double compute_stagnation_heat_flux_w_m2(
    double rho_kg_m3, double speed_m_s, double nose_radius_m = 1.55
) noexcept {
    if (rho_kg_m3 <= 0.0 || speed_m_s <= 0.0) {
        return 0.0;
    }
    return kSuttonGravesK * std::sqrt(rho_kg_m3 / std::max(nose_radius_m, 0.1)) *
           (speed_m_s * speed_m_s * speed_m_s);
}

[[nodiscard]] inline BodyAeroOut compute_body_aero_3d_precomp(
    const Vec3& atm,
    const Vec3& w_lut,
    const Vec3& vel_enu_m_s,
    const Mat3& rot_wb,
    const Vec3& omega_body_rad_s,
    double cg_station_m,
    const VehicleForceParams& p,
    double drag_scale,
    bool upper_attached,
    const Vec3& body_offset_body_m,
    double axial_drag_multiplier,
    double cp_shift_m,
    const Vec3& extra_wind_enu_m_s,
    double throttle_for_base_drag = 0.0
) noexcept {
    const double t_k = atm[0];
    const double rho = atm[2];
    const double wx = w_lut[0] + extra_wind_enu_m_s[0];
    const double wy = w_lut[1] + extra_wind_enu_m_s[1];
    const double wz = w_lut[2] + extra_wind_enu_m_s[2];

    const Vec3 v_rel_w{vel_enu_m_s[0] - wx, vel_enu_m_s[1] - wy, vel_enu_m_s[2] - wz};
    const double speed = v3_norm(v_rel_w);
    const double q = 0.5 * rho * speed * speed;
    const double heat_flux = compute_stagnation_heat_flux_w_m2(rho, speed, p.body_radius_m);
    double gamma_air = 1.4;
    if (p.use_v60_core_physics && speed > 1e-9) {
        const double m0 = speed / std::sqrt(1.4 * kRAir * t_k);
        const double t0 = clamp_val(t_k * (1.0 + 0.2 * m0 * m0), 160.0, 6'000.0);
        gamma_air = 1.40 - 0.14 * smoothstep((t0 - 600.0) / 2'400.0);
    }
    const double mach = speed > 1e-9 ? speed / std::sqrt(gamma_air * kRAir * t_k) : 0.0;
    if (speed <= 1e-9) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 0.0, 0.0, 0.0, 0.0, 0.0};
    }

    const Vec3 v_rel_b = m3_tmul_v3(rot_wb, v_rel_w);
    const double vx_b = v_rel_b[0], vy_b = v_rel_b[1], vz_b = v_rel_b[2];
    const double v_perp = std::hypot(vx_b, vy_b);

    const double r = p.body_radius_m;
    const double length = p.body_length_m;
    const double axial_area = kPi * r * r;
    const double normal_area = 2.0 * r * length;

    const bool ascending_flow = (vz_b >= 0.0) || upper_attached;
    const double rx = body_offset_body_m[0];
    const double ry = body_offset_body_m[1];
    double fx_b = 0.0;
    double fy_b = 0.0;
    double fz_b = 0.0;
    Vec3 tau_cp{0.0, 0.0, 0.0};

    if (p.use_v60_core_physics) {
        // L3.2: Full Mach-regime wave drag, power-on base drag reduction, permanent supersonic CP
        // travel, split potential vs crossflow CP, and C-inf smooth tanh blending across vz_b = 0.
        const double w_asc = upper_attached ? 1.0 : (0.5 * (1.0 + std::tanh(vz_b / 12.0)));
        const double dm1 = (mach - 1.05) / 0.22;
        const double dm_s = std::max(0.0, mach - 1.15);
        const double corr_asc =
            1.0 + 0.35 * std::exp(-(dm1 * dm1)) +
            (0.12 + 0.14 / std::sqrt(1.0 + dm_s * dm_s)) * smoothstep((mach - 0.95) / 0.45);
        const double base_red =
            1.0 - 0.38 * smoothstep(throttle_for_base_drag / 0.30) *
                      (1.0 - 0.50 * smoothstep((mach - 2.0) / 2.5));
        const double dm2 = (mach - 1.02) / 0.22;
        const double corr_desc =
            1.0 + 0.22 * std::exp(-(dm2 * dm2)) + 0.16 * smoothstep((mach - 1.05) / 1.10);

        const double axial_cd_eff =
            (w_asc * (p.axial_cd_ascent * corr_asc * base_red) +
             (1.0 - w_asc) * (p.axial_cd_descent * corr_desc)) *
            axial_drag_multiplier;
        const double corr_norm = w_asc * corr_asc + (1.0 - w_asc) * corr_desc;
        const double q_fac = -0.5 * rho * drag_scale;
        fz_b = q_fac * axial_cd_eff * axial_area * std::abs(vz_b) * vz_b;

        const double w_sup = smoothstep((mach - 1.15) / 0.85);
        const double cp_sup_perm = w_asc * (-0.65 * w_sup) + (1.0 - w_asc) * (0.45 * w_sup);
        // Detached Stage-1 core has no Stage-2/fairing nose cone; cap forward-flow CP at 0.5*L.
        const double cp_fwd =
            upper_attached ? p.pressure_center_ascent_m
                           : std::min(p.pressure_center_ascent_m, 0.5 * length);
        const double cp_pot = w_asc * cp_fwd +
                              (1.0 - w_asc) * p.pressure_center_descent_m + cp_shift_m + cp_sup_perm;
        const double cp_cross = 0.5 * length;

        double fx_cross = 0.0, fy_cross = 0.0;
        double fx_pot = 0.0, fy_pot = 0.0;
        if (v_perp > 1e-12) {
            const double inv_vp = 1.0 / v_perp;
            const double ux = vx_b * inv_vp;
            const double uy = vy_b * inv_vp;
            const double f_cross = q_fac * corr_norm * p.normal_cd * normal_area * v_perp * v_perp;
            fx_cross = f_cross * ux;
            fy_cross = f_cross * uy;
            const double c_n_slope =
                upper_attached ? p.ascent_slender_lift_slope : p.slender_lift_slope;
            if (c_n_slope > 0.0) {
                const double sin_a = v_perp / speed;
                const double cos_a = std::abs(vz_b) / speed;
                const double f_pot =
                    q_fac * corr_norm * c_n_slope * axial_area * speed * speed * sin_a * cos_a;
                fx_pot = f_pot * ux;
                fy_pot = f_pot * uy;
            }
            fx_b = fx_cross + fx_pot;
            fy_b = fy_cross + fy_pot;
        }
        const double rz_pot = (cp_pot - cg_station_m) + body_offset_body_m[2];
        const double rz_cross = (cp_cross - cg_station_m) + body_offset_body_m[2];
        tau_cp = {
            ry * fz_b - rz_pot * fy_pot - rz_cross * fy_cross,
            rz_pot * fx_pot + rz_cross * fx_cross - rx * fz_b,
            rx * fy_b - ry * fx_b,
        };
    } else {
        const double dm = (mach - 1.0) / 0.2;
        const double corr = 1.0 + p.transonic_drag_rise * std::exp(-(dm * dm));
        double axial_cd = ascending_flow ? p.axial_cd_ascent : p.axial_cd_descent;
        const double cp_fwd =
            upper_attached ? p.pressure_center_ascent_m
                           : std::min(p.pressure_center_ascent_m, 0.5 * length);
        double cp_m = ascending_flow ? cp_fwd : p.pressure_center_descent_m;
        axial_cd *= axial_drag_multiplier;
        cp_m += cp_shift_m;

        const double scale = -0.5 * rho * corr * drag_scale;
        fz_b = scale * axial_cd * axial_area * std::abs(vz_b) * vz_b;

        if (v_perp > 1e-12) {
            double f_perp = scale * p.normal_cd * normal_area * v_perp * v_perp;
            const double c_n_slope =
                upper_attached ? p.ascent_slender_lift_slope : p.slender_lift_slope;
            if (c_n_slope > 0.0) {
                const double sin_a = v_perp / speed;
                const double cos_a = std::abs(vz_b) / speed;
                f_perp += scale * c_n_slope * axial_area * speed * speed * sin_a * cos_a;
            }
            const double inv_vp = 1.0 / v_perp;
            fx_b = f_perp * (vx_b * inv_vp);
            fy_b = f_perp * (vy_b * inv_vp);
        }
        const double rz = (cp_m - cg_station_m) + body_offset_body_m[2];
        tau_cp = {
            ry * fz_b - rz * fy_b,
            rz * fx_b - rx * fz_b,
            rx * fy_b - ry * fx_b,
        };
    }

    const Vec3 f_body{fx_b, fy_b, fz_b};
    const Vec3 f_world = m3_mul_v3(rot_wb, f_body);

    const double damp_coeff = 0.5 * rho * drag_scale * normal_area * length * length * p.rotation_damping;
    const double roll_coeff = 0.5 * rho * drag_scale * (2.0 * kPi * r * length) * r * r * p.roll_damping;
    const Vec3 tau_body{
        tau_cp[0] - damp_coeff * (speed + length * std::abs(omega_body_rad_s[0])) * omega_body_rad_s[0],
        tau_cp[1] - damp_coeff * (speed + length * std::abs(omega_body_rad_s[1])) * omega_body_rad_s[1],
        tau_cp[2] - roll_coeff * (speed + r * std::abs(omega_body_rad_s[2])) * omega_body_rad_s[2],
    };

    const double v_ax_ref = ascending_flow ? std::max(vz_b, 1e-9) : std::max(-vz_b, 1e-9);
    double alpha_tot_deg = std::atan2(v_perp, v_ax_ref) * kRadToDeg;
    if (std::abs(vy_b) < 1e-12 && vx_b < 0.0) {
        alpha_tot_deg = -alpha_tot_deg;
    }
    const double aero_roll_deg = v_perp > 1e-9 ? std::atan2(vy_b, vx_b) * kRadToDeg : 0.0;
    return {f_world, tau_body, q, heat_flux, mach, alpha_tot_deg, aero_roll_deg};
}

[[nodiscard]] inline BodyAeroOut compute_body_aero_3d(
    double altitude_m,
    const Vec3& vel_enu_m_s,
    const Mat3& rot_wb,
    const Vec3& omega_body_rad_s,
    double cg_station_m,
    const atmo::AtmosphereLUTCORE& atmo_lut,
    const atmo::Wind3DLUTCORE& wind_lut,
    double time_s,
    const VehicleForceParams& p,
    double drag_scale,
    bool upper_attached,
    const Vec3& body_offset_body_m,
    double axial_drag_multiplier,
    double cp_shift_m,
    const Vec3& extra_wind_enu_m_s,
    double throttle_for_base_drag = 0.0
) noexcept {
    return compute_body_aero_3d_precomp(
        atmo_lut.at(altitude_m),
        wind_lut.at(altitude_m, time_s),
        vel_enu_m_s,
        rot_wb,
        omega_body_rad_s,
        cg_station_m,
        p,
        drag_scale,
        upper_attached,
        body_offset_body_m,
        axial_drag_multiplier,
        cp_shift_m,
        extra_wind_enu_m_s,
        throttle_for_base_drag
    );
}

[[nodiscard]] inline FinsAeroOut compute_fins_aero_3d_precomp(
    const Vec3& atm,
    const Vec3& w_lut,
    const Vec3& vel_enu_m_s,
    const Mat3& rot_wb,
    const Vec3& omega_body_rad_s,
    double cg_station_m,
    const Vec4& fin_deflection_rad,
    double fin_extension,
    const VehicleForceParams& p,
    double drag_scale,
    bool upper_attached,
    const Vec3& body_offset_body_m,
    const Vec3& extra_wind_enu_m_s
) noexcept {
    if (upper_attached || fin_extension <= 1e-9) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
    }
    const double t_k = atm[0];
    const double rho = atm[2];
    const Vec3 v_rel_w{
        vel_enu_m_s[0] - (w_lut[0] + extra_wind_enu_m_s[0]),
        vel_enu_m_s[1] - (w_lut[1] + extra_wind_enu_m_s[1]),
        vel_enu_m_s[2] - (w_lut[2] + extra_wind_enu_m_s[2]),
    };
    const double spd_cg = v3_norm(v_rel_w);
    if (spd_cg < 1e-6) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
    }

    const Vec3 v_rel_b_cg = m3_tmul_v3(rot_wb, v_rel_w);
    const double om_x = omega_body_rad_s[0];
    const double om_y = omega_body_rad_s[1];
    const double om_z = omega_body_rad_s[2];
    const double ox = body_offset_body_m[0];
    const double oy = body_offset_body_m[1];
    const double arm_z = p.fin_station_m - cg_station_m + body_offset_body_m[2];
    const double r_c = p.fin_radial_center_m;
    const double area_fin = p.fin_per_area_m2 * fin_extension;
    const double max_a = p.fin_control_max_alpha_deg * kDegToRad;
    const double per_fin_cd0 = 0.5 * p.fin_base_drag_coeff;

    // L3.1: Washington-Miller Mach-scheduled grid-fin aerodynamics, wake shadowing & hinge blowback
    double k_cn = 1.0;
    double k_cd0 = 1.0;
    double hinge_arm_eff = p.fin_hinge_arm_m;
    double alpha_body_deg = 0.0;
    const double v_perp_cg = std::hypot(v_rel_b_cg[0], v_rel_b_cg[1]);
    if (p.use_v60_core_physics) {
        const double mach = spd_cg / std::sqrt(1.4 * kRAir * t_k);
        const double dmc = (mach - 1.05) / 0.22;
        const double k_choke = 1.0 - 0.48 * std::exp(-(dmc * dmc));
        const double dm_sup = std::max(0.0, mach - 1.35);
        const double k_sup = 1.0 / std::sqrt(1.0 + 0.42 * dm_sup * dm_sup);
        k_cn = clamp_val(k_choke * k_sup, 0.28, 1.05);
        const double dmd = (mach - 1.05) / 0.24;
        k_cd0 = 1.0 + 1.60 * std::exp(-(dmd * dmd)) + 0.55 * smoothstep((mach - 0.90) / 0.60);
        const double dmh = (mach - 1.02) / 0.20;
        hinge_arm_eff = p.fin_hinge_arm_m * (1.0 - 0.55 * std::exp(-(dmh * dmh)) +
                                             0.15 * smoothstep((mach - 1.35) / 0.60));
        alpha_body_deg = std::atan2(v_perp_cg, std::max(-v_rel_b_cg[2], 1e-3)) * kRadToDeg;
    }

    const std::array<Vec3, 4> r_fins = {{
        {r_c + ox, oy, arm_z},
        {-r_c + ox, oy, arm_z},
        {ox, r_c + oy, arm_z},
        {ox, -r_c + oy, arm_z},
    }};
    const std::array<Vec3, 4> lift_axes = {{
        {0.0, 1.0, 0.0},
        {0.0, 1.0, 0.0},
        {1.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
    }};
    constexpr std::array<std::array<double, 2>, 4> kFinRadUnit = {{
        {1.0, 0.0},
        {-1.0, 0.0},
        {0.0, 1.0},
        {0.0, -1.0},
    }};

    Vec3 total_f_b{0.0, 0.0, 0.0};
    Vec3 total_tau_b{0.0, 0.0, 0.0};
    Vec4 hinges{0.0, 0.0, 0.0, 0.0};

    for (std::size_t idx = 0; idx < 4; ++idx) {
        const Vec3& r_fin = r_fins[idx];
        const Vec3& la = lift_axes[idx];
        const Vec3 v_loc = p.use_v60_core_physics
                               ? Vec3{
                                     v_rel_b_cg[0] + (om_y * r_fin[2] - om_z * r_fin[1]),
                                     v_rel_b_cg[1] + (om_z * r_fin[0] - om_x * r_fin[2]),
                                     v_rel_b_cg[2] + (om_x * r_fin[1] - om_y * r_fin[0]),
                                 }
                               : Vec3{
                                     v_rel_b_cg[0] - om_z * r_fin[1],
                                     v_rel_b_cg[1] + om_z * r_fin[0],
                                     v_rel_b_cg[2],
                                 };
        const double spd = v3_norm(v_loc);
        if (spd < 1e-6) {
            continue;
        }
        const double q_loc = 0.5 * rho * spd * spd;
        double q_shadow = 1.0;
        double ae_fac = 1.0;
        if (p.use_v60_core_physics) {
            if (v_perp_cg > 1e-6) {
                const double lee_proj = std::max(
                    0.0,
                    -(kFinRadUnit[idx][0] * v_rel_b_cg[0] + kFinRadUnit[idx][1] * v_rel_b_cg[1]) /
                        v_perp_cg
                );
                q_shadow = 1.0 - 0.35 * lee_proj * smoothstep((alpha_body_deg - 4.0) / 14.0);
            }
            ae_fac = clamp_val(1.0 - 0.32 * (q_loc / 145'000.0), 0.68, 1.0);
        }
        const double v_lat = v3_dot(v_loc, la);
        const double v_ax = v_loc[2];

        const double alpha_retro = v_ax < 0.0 ? std::atan2(v_lat, std::max(-v_ax, 1e-3)) : 0.0;
        const double alpha_eff = clamp_val(fin_deflection_rad[idx] - alpha_retro, -max_a, max_a);
        const double cl_cap = p.fin_max_lift_coeff * k_cn;
        double cl = clamp_val(p.fin_lift_slope_rad_inv * k_cn * ae_fac * alpha_eff, -cl_cap, cl_cap);

        double lift = q_loc * q_shadow * area_fin * cl * drag_scale;
        double hinge_nm = std::abs(lift) * hinge_arm_eff;
        if (p.use_v60_core_physics && p.fin_hinge_limit_nm > 1.0 && hinge_nm > p.fin_hinge_limit_nm) {
            const double bb = p.fin_hinge_limit_nm / hinge_nm;
            lift *= bb;
            cl *= bb;
            hinge_nm = p.fin_hinge_limit_nm;
        }
        const double drag = q_loc * q_shadow * area_fin *
                            (per_fin_cd0 * k_cd0 + p.fin_induced_drag_factor * cl * cl) * drag_scale;

        const double in_plane = std::hypot(v_lat, v_ax);
        double n_lat = 1.0, n_ax = 0.0;
        if (in_plane > 1e-9) {
            n_lat = -v_ax / in_plane;
            n_ax = v_lat / in_plane;
        }
        const double inv_spd = 1.0 / spd;
        const Vec3 f_fin_b{
            lift * (n_lat * la[0]) - drag * (v_loc[0] * inv_spd),
            lift * (n_lat * la[1]) - drag * (v_loc[1] * inv_spd),
            lift * n_ax - drag * (v_loc[2] * inv_spd),
        };
        total_f_b = v3_add(total_f_b, f_fin_b);
        total_tau_b = v3_add(total_tau_b, v3_cross(r_fin, f_fin_b));
        hinges[idx] = hinge_nm;
    }

    return {m3_mul_v3(rot_wb, total_f_b), total_tau_b, hinges};
}

[[nodiscard]] inline FinsAeroOut compute_fins_aero_3d(
    double altitude_m,
    const Vec3& vel_enu_m_s,
    const Mat3& rot_wb,
    const Vec3& omega_body_rad_s,
    double cg_station_m,
    const Vec4& fin_deflection_rad,
    double fin_extension,
    const atmo::AtmosphereLUTCORE& atmo_lut,
    const atmo::Wind3DLUTCORE& wind_lut,
    double time_s,
    const VehicleForceParams& p,
    double drag_scale,
    bool upper_attached,
    const Vec3& body_offset_body_m,
    const Vec3& extra_wind_enu_m_s
) noexcept {
    if (upper_attached || fin_extension <= 1e-9) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
    }
    return compute_fins_aero_3d_precomp(
        atmo_lut.at(altitude_m),
        wind_lut.at(altitude_m, time_s),
        vel_enu_m_s,
        rot_wb,
        omega_body_rad_s,
        cg_station_m,
        fin_deflection_rad,
        fin_extension,
        p,
        drag_scale,
        upper_attached,
        body_offset_body_m,
        extra_wind_enu_m_s
    );
}

[[nodiscard]] inline Vec3 compute_coriolis_and_centrifugal_3d(
    double altitude_m,
    const Vec3& vel_enu_m_s,
    double latitude_deg,
    bool coriolis_enabled = true,
    bool planar_coriolis_only = false
) noexcept {
    const double vx = vel_enu_m_s[0], vy = vel_enu_m_s[1], vz = vel_enu_m_s[2];
    const double r_orb = kEarthRadiusM + (altitude_m > 0.0 ? altitude_m : 0.0);
    double ax = 0.0, ay = 0.0, az = (vx * vx + vy * vy) / r_orb;
    if (coriolis_enabled) {
        const double lat = latitude_deg * kDegToRad;
        const double om_y = kOmegaEarth * std::cos(lat);
        const double om_z = planar_coriolis_only ? 0.0 : kOmegaEarth * std::sin(lat);
        ax += -2.0 * (om_y * vz - om_z * vy);
        ay += -2.0 * (om_z * vx);
        az += 2.0 * (om_y * vx);
    }
    return {ax, ay, az};
}

[[nodiscard]] inline ForcesTorquesOut compute_forces_and_torques_3d_precomp(
    const Vec3& atm,
    const Vec3& w_lut,
    const Mat3& rot_wb,
    const Vec3& vel_enu_m_s,
    const Vec3& omega_body_rad_s,
    double cg_station_m,
    double throttle_actual,
    const Vec2& gimbal_rad,
    const Vec3& rcs_torque_body_nm,
    const Vec4& fin_deflection_rad,
    double fin_extension,
    const VehicleForceParams& p,
    bool upper_attached,
    double thrust_scale,
    double drag_scale,
    double delivered_ratio,
    const Vec3& body_offset_body_m,
    double axial_drag_multiplier,
    double cp_shift_m,
    const Vec3& extra_wind_enu_m_s,
    int active_engines = 7
) noexcept {
    const double pressure_pa = atm[1];

    double thrust = 0.0;
    double main_flow = 0.0;
    if (throttle_actual > 0.0) {
        if (p.use_v60_core_physics) {
            const int n_act = std::clamp(active_engines > 0 ? active_engines : 7, 1, 7);
            const double th_per =
                clamp_val(throttle_actual * (7.0 / static_cast<double>(n_act)), 0.0, 1.2);
            const auto eng1 = compute_single_engine_thrust_v60(
                th_per,
                pressure_pa,
                p.sea_level_thrust_n,
                p.nozzle_exit_area_m2,
                p.sea_level_isp_s,
                thrust_scale,
                delivered_ratio
            );
            thrust = static_cast<double>(n_act) * eng1.thrust_n;
            main_flow = static_cast<double>(n_act) * eng1.flow_kg_s;
        } else {
            thrust = throttle_actual *
                     (p.sea_level_thrust_n + p.nozzle_exit_area_m2 * (101'325.0 - pressure_pa)) *
                     thrust_scale * delivered_ratio;
            main_flow =
                throttle_actual * p.sea_level_thrust_n * thrust_scale / (p.sea_level_isp_s * kG0) *
                delivered_ratio;
        }
    }

    const double rcs_flow =
        ((std::abs(rcs_torque_body_nm[0]) + std::abs(rcs_torque_body_nm[1])) / p.rcs_arm_m +
         std::abs(rcs_torque_body_nm[2]) / p.body_radius_m) /
        (p.rcs_isp_s * kG0);

    const BodyAeroOut ba = compute_body_aero_3d_precomp(
        atm,
        w_lut,
        vel_enu_m_s,
        rot_wb,
        omega_body_rad_s,
        cg_station_m,
        p,
        drag_scale,
        upper_attached,
        body_offset_body_m,
        axial_drag_multiplier,
        cp_shift_m,
        extra_wind_enu_m_s,
        throttle_actual
    );
    const FinsAeroOut fa = compute_fins_aero_3d_precomp(
        atm,
        w_lut,
        vel_enu_m_s,
        rot_wb,
        omega_body_rad_s,
        cg_station_m,
        fin_deflection_rad,
        fin_extension,
        p,
        drag_scale,
        upper_attached,
        body_offset_body_m,
        extra_wind_enu_m_s
    );

    const double g_lim = p.gimbal_limit_deg * kDegToRad;
    double gy = gimbal_rad[0], gx = gimbal_rad[1];
    double g_mag = std::hypot(gy, gx);
    if (g_mag > g_lim && g_mag > 1e-12) {
        const double sc = g_lim / g_mag;
        gy *= sc;
        gx *= sc;
        g_mag = g_lim;
    }
    Vec3 t_body{0.0, 0.0, thrust};
    if (g_mag > 1e-12) {
        const double s_g = std::sin(g_mag) / g_mag;
        t_body = {thrust * gy * s_g, thrust * gx * s_g, thrust * std::cos(g_mag)};
    }
    const Vec3 t_world = m3_mul_v3(rot_wb, t_body);
    const Vec3 r_noz_b{
        body_offset_body_m[0],
        body_offset_body_m[1],
        p.nozzle_station_m - cg_station_m + body_offset_body_m[2],
    };
    const Vec3 tvc_tau_b = v3_cross(r_noz_b, t_body);

    const Vec3 aero_f_w = v3_add(ba.f_world_n, fa.f_world_n);
    const Vec3 total_f_w = v3_add(aero_f_w, t_world);
    const Vec3 total_tau_b = v3_add(
        v3_add(tvc_tau_b, rcs_torque_body_nm), v3_add(ba.tau_body_nm, fa.tau_body_nm)
    );

    return {
        total_f_w,
        total_tau_b,
        aero_f_w,
        ba.tau_body_nm,
        fa.f_world_n,
        fa.tau_body_nm,
        fa.hinges_nm,
        thrust,
        main_flow,
        rcs_flow,
        ba.q_pa,
        ba.heat_flux_w_m2,
        ba.mach,
        ba.alpha_deg,
        ba.aero_roll_deg,
    };
}

[[nodiscard]] inline ForcesTorquesOut compute_forces_and_torques_3d(
    double altitude_m,
    const Vec3& vel_enu_m_s,
    const Vec4& quat_wxyz,
    const Vec3& omega_body_rad_s,
    double cg_station_m,
    double throttle_actual,
    const Vec2& gimbal_rad,
    const Vec3& rcs_torque_body_nm,
    const Vec4& fin_deflection_rad,
    double fin_extension,
    const atmo::AtmosphereLUTCORE& atmo_lut,
    const atmo::Wind3DLUTCORE& wind_lut,
    double time_s,
    const VehicleForceParams& p,
    bool upper_attached,
    double thrust_scale,
    double drag_scale,
    double delivered_ratio,
    const Vec3& body_offset_body_m,
    double axial_drag_multiplier,
    double cp_shift_m,
    const Vec3& extra_wind_enu_m_s,
    int active_engines = 7
) {
    return compute_forces_and_torques_3d_precomp(
        atmo_lut.at(altitude_m),
        wind_lut.at(altitude_m, time_s),
        coords::quat_to_rotmat(quat_wxyz),
        vel_enu_m_s,
        omega_body_rad_s,
        cg_station_m,
        throttle_actual,
        gimbal_rad,
        rcs_torque_body_nm,
        fin_deflection_rad,
        fin_extension,
        p,
        upper_attached,
        thrust_scale,
        drag_scale,
        delivered_ratio,
        body_offset_body_m,
        axial_drag_multiplier,
        cp_shift_m,
        extra_wind_enu_m_s,
        active_engines
    );
}

}  // namespace dm100::forces
