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
};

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
    const Vec3& extra_wind_enu_m_s
) noexcept {
    const Vec3 atm = atmo_lut.at(altitude_m);
    const double t_k = atm[0];
    const double rho = atm[2];
    const Vec3 w_lut = wind_lut.at(altitude_m, time_s);
    const double wx = w_lut[0] + extra_wind_enu_m_s[0];
    const double wy = w_lut[1] + extra_wind_enu_m_s[1];
    const double wz = w_lut[2] + extra_wind_enu_m_s[2];

    const Vec3 v_rel_w{vel_enu_m_s[0] - wx, vel_enu_m_s[1] - wy, vel_enu_m_s[2] - wz};
    const double speed = v3_norm(v_rel_w);
    const double q = 0.5 * rho * speed * speed;
    const double heat_flux = compute_stagnation_heat_flux_w_m2(rho, speed, p.body_radius_m);
    const double mach = speed > 1e-9 ? speed / std::sqrt(1.4 * kRAir * t_k) : 0.0;
    if (speed <= 1e-9) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 0.0, 0.0, 0.0, 0.0, 0.0};
    }

    const Vec3 v_rel_b = m3_tmul_v3(rot_wb, v_rel_w);
    const double vx_b = v_rel_b[0], vy_b = v_rel_b[1], vz_b = v_rel_b[2];
    const double v_perp = std::hypot(vx_b, vy_b);

    const double dm = (mach - 1.0) / 0.2;
    const double corr = 1.0 + p.transonic_drag_rise * std::exp(-(dm * dm));
    const double r = p.body_radius_m;
    const double length = p.body_length_m;
    const double axial_area = kPi * r * r;
    const double normal_area = 2.0 * r * length;

    const bool ascending_flow = (vz_b >= 0.0) || upper_attached;
    double axial_cd = ascending_flow ? p.axial_cd_ascent : p.axial_cd_descent;
    double cp_m = ascending_flow ? p.pressure_center_ascent_m : p.pressure_center_descent_m;
    axial_cd *= axial_drag_multiplier;
    cp_m += cp_shift_m;

    const double scale = -0.5 * rho * corr * drag_scale;
    const double fz_b = scale * axial_cd * axial_area * std::abs(vz_b) * vz_b;

    double fx_b = 0.0;
    double fy_b = 0.0;
    if (v_perp > 1e-12) {
        double f_perp = scale * p.normal_cd * normal_area * v_perp * v_perp;
        if (!upper_attached && p.slender_lift_slope > 0.0) {
            const double sin_a = v_perp / speed;
            const double cos_a = std::abs(vz_b) / speed;
            f_perp += scale * p.slender_lift_slope * axial_area * speed * speed * sin_a * cos_a;
        }
        const double inv_vp = 1.0 / v_perp;
        fx_b = f_perp * (vx_b * inv_vp);
        fy_b = f_perp * (vy_b * inv_vp);
    }

    const Vec3 f_body{fx_b, fy_b, fz_b};
    const Vec3 f_world = m3_mul_v3(rot_wb, f_body);

    const double rx = body_offset_body_m[0];
    const double ry = body_offset_body_m[1];
    const double rz = (cp_m - cg_station_m) + body_offset_body_m[2];
    const Vec3 tau_cp{
        ry * fz_b - rz * fy_b,
        rz * fx_b - rx * fz_b,
        rx * fy_b - ry * fx_b,
    };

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
    const double rho = atmo_lut.at(altitude_m)[2];
    const Vec3 w_lut = wind_lut.at(altitude_m, time_s);
    const Vec3 v_rel_w{
        vel_enu_m_s[0] - (w_lut[0] + extra_wind_enu_m_s[0]),
        vel_enu_m_s[1] - (w_lut[1] + extra_wind_enu_m_s[1]),
        vel_enu_m_s[2] - (w_lut[2] + extra_wind_enu_m_s[2]),
    };
    if (v3_norm(v_rel_w) < 1e-6) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
    }

    const Vec3 v_rel_b_cg = m3_tmul_v3(rot_wb, v_rel_w);
    const double om_z = omega_body_rad_s[2];
    const double ox = body_offset_body_m[0];
    const double oy = body_offset_body_m[1];
    const double arm_z = p.fin_station_m - cg_station_m + body_offset_body_m[2];
    const double r_c = p.fin_radial_center_m;
    const double area_fin = p.fin_per_area_m2 * fin_extension;
    const double max_a = p.fin_control_max_alpha_deg * kDegToRad;
    const double per_fin_cd0 = 0.5 * p.fin_base_drag_coeff;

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

    Vec3 total_f_b{0.0, 0.0, 0.0};
    Vec3 total_tau_b{0.0, 0.0, 0.0};
    Vec4 hinges{0.0, 0.0, 0.0, 0.0};

    for (std::size_t idx = 0; idx < 4; ++idx) {
        const Vec3& r_fin = r_fins[idx];
        const Vec3& la = lift_axes[idx];
        const Vec3 v_loc{
            v_rel_b_cg[0] - om_z * r_fin[1],
            v_rel_b_cg[1] + om_z * r_fin[0],
            v_rel_b_cg[2],
        };
        const double spd = v3_norm(v_loc);
        if (spd < 1e-6) {
            continue;
        }
        const double q_loc = 0.5 * rho * spd * spd;
        const double v_lat = v3_dot(v_loc, la);
        const double v_ax = v_loc[2];

        const double alpha_retro = v_ax < 0.0 ? std::atan2(v_lat, std::max(-v_ax, 1e-3)) : 0.0;
        const double alpha_eff = clamp_val(fin_deflection_rad[idx] - alpha_retro, -max_a, max_a);
        const double cl = clamp_val(
            p.fin_lift_slope_rad_inv * alpha_eff, -p.fin_max_lift_coeff, p.fin_max_lift_coeff
        );

        const double lift = q_loc * area_fin * cl * drag_scale;
        const double drag =
            q_loc * area_fin * (per_fin_cd0 + p.fin_induced_drag_factor * cl * cl) * drag_scale;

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
        hinges[idx] = std::abs(lift) * p.fin_hinge_arm_m;
    }

    return {m3_mul_v3(rot_wb, total_f_b), total_tau_b, hinges};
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
    const Vec3& extra_wind_enu_m_s
) {
    const Mat3 rot_wb = coords::quat_to_rotmat(quat_wxyz);
    const double pressure_pa = atmo_lut.at(altitude_m)[1];

    double thrust = 0.0;
    double main_flow = 0.0;
    if (throttle_actual > 0.0) {
        thrust = throttle_actual *
                 (p.sea_level_thrust_n + p.nozzle_exit_area_m2 * (101'325.0 - pressure_pa)) *
                 thrust_scale * delivered_ratio;
        main_flow =
            throttle_actual * p.sea_level_thrust_n * thrust_scale / (p.sea_level_isp_s * kG0) *
            delivered_ratio;
    }

    const double rcs_flow =
        ((std::abs(rcs_torque_body_nm[0]) + std::abs(rcs_torque_body_nm[1])) / p.rcs_arm_m +
         std::abs(rcs_torque_body_nm[2]) / p.body_radius_m) /
        (p.rcs_isp_s * kG0);

    const BodyAeroOut ba = compute_body_aero_3d(
        altitude_m,
        vel_enu_m_s,
        rot_wb,
        omega_body_rad_s,
        cg_station_m,
        atmo_lut,
        wind_lut,
        time_s,
        p,
        drag_scale,
        upper_attached,
        body_offset_body_m,
        axial_drag_multiplier,
        cp_shift_m,
        extra_wind_enu_m_s
    );
    const FinsAeroOut fa = compute_fins_aero_3d(
        altitude_m,
        vel_enu_m_s,
        rot_wb,
        omega_body_rad_s,
        cg_station_m,
        fin_deflection_rad,
        fin_extension,
        atmo_lut,
        wind_lut,
        time_s,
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

}  // namespace dm100::forces
