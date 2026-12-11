#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "dm100/linalg.hpp"

namespace dm100::sys {

// --- Feed rates ---
struct FeedRatesOut {
    double delivered_flow_kg_s;
    double pickup_flow_kg_s;
    double buffer_derivative_kg_s;
    double acquisition_derivative_s_inv;
    double tank_gas_derivative_kg_s;
    double bottle_gas_derivative_kg_s;
    double tank_pressure_pa;
    double bottle_pressure_pa;
    double demand_shortfall_kg_s;
    bool inventory_valid;
};

[[nodiscard]] inline FeedRatesOut feed_rates(
    double main_propellant_kg,
    double demanded_flow_kg_s,
    double axial_proper_acceleration_m_s2,
    double buffer_kg,
    double acquisition,
    double tank_gas_kg,
    double bottle_gas_kg,
    double main_tank_volume_m3,
    double liquid_density_kg_m3,
    double buffer_capacity_kg,
    double maximum_flow_kg_s,
    double buffer_fill_time_s,
    double flow_emptying_time_s,
    double acquisition_time_s,
    double acquisition_loss_time_s,
    double settled_acceleration_m_s2,
    double regulated_pressure_pa,
    double minimum_pressure_pa,
    double bottle_volume_m3,
    double helium_total_mass_kg,
    double gas_temperature_k,
    double helium_r,
    double regulator_time_s,
    double regulator_maximum_flow_kg_s,
    double regulator_head_pa
) noexcept {
    const double main = std::max(0.0, main_propellant_kg);
    const double buf = std::min(main, std::max(0.0, buffer_kg));
    const double acq = clamp_val(acquisition, 0.0, 1.0);
    const double ullage = std::max(1e-9, main_tank_volume_m3 - main / liquid_density_kg_m3);
    const double gas_rt = helium_r * gas_temperature_k;
    const double tank_p = std::max(0.0, tank_gas_kg) * gas_rt / ullage;
    const double bottle_p = std::max(0.0, bottle_gas_kg) * gas_rt / bottle_volume_m3;

    const double p_margin = clamp_val(
        (tank_p - minimum_pressure_pa) / (regulated_pressure_pa - minimum_pressure_pa), 0.0, 1.0
    );
    const double p_flow_lim = maximum_flow_kg_s * std::sqrt(p_margin);
    const double demand = std::max(0.0, demanded_flow_kg_s);
    const double desired_pickup =
        demand + std::max(0.0, buffer_capacity_kg - buf) / buffer_fill_time_s;
    const double pickup = std::min({
        acq * p_flow_lim,
        desired_pickup,
        std::max(0.0, main - buf) / flow_emptying_time_s,
    });
    const double delivered = std::min({demand, p_flow_lim, pickup + buf / flow_emptying_time_s});
    const double settled = clamp_val(axial_proper_acceleration_m_s2 / settled_acceleration_m_s2, 0.0, 1.0);
    const double acq_tau = settled > acq ? acquisition_time_s : acquisition_loss_time_s;

    const double target_gas = regulated_pressure_pa * ullage / gas_rt;
    const double gas_ff = regulated_pressure_pa * delivered / (liquid_density_kg_m3 * gas_rt);
    const double req_gas = std::max(0.0, (target_gas - tank_gas_kg) / regulator_time_s + gas_ff);
    const double reg_frac = clamp_val((bottle_p - tank_p) / regulator_head_pa, 0.0, 1.0);
    const double xfer = std::min({
        req_gas,
        reg_frac * regulator_maximum_flow_kg_s,
        std::max(0.0, bottle_gas_kg) / regulator_time_s,
    });

    const bool valid = std::isfinite(main_propellant_kg) && main_propellant_kg >= -1e-6 &&
                       buffer_kg >= -1e-6 &&
                       buffer_kg <= std::min(main, buffer_capacity_kg) + 1e-6 &&
                       acquisition >= -1e-8 && acquisition <= 1.0 + 1e-8 && tank_gas_kg >= -1e-8 &&
                       bottle_gas_kg >= -1e-8 &&
                       std::abs(tank_gas_kg + bottle_gas_kg - helium_total_mass_kg) <= 1e-6;
    return {
        delivered,
        pickup,
        pickup - delivered,
        (settled - acq) / acq_tau,
        xfer,
        -xfer,
        tank_p,
        bottle_p,
        demand - delivered,
        valid,
    };
}

// --- L1.2: Independent LOX/CH4 Propellant Utilization (PU) & Head-Driven O/F Shift ---
struct PropellantUtilizationOut {
    double m_lox_next_kg{0.0};
    double m_ch4_next_kg{0.0};
    double of_actual{3.6};
    double cstar_eff{1.0};
    double pu_trim{1.0};
    bool single_prop_dryout{false};
};

[[nodiscard]] inline PropellantUtilizationOut step_propellant_utilization(
    double m_lox_kg,
    double m_ch4_kg,
    double delivered_flow_kg_s,
    double tank_pressure_pa,
    double axial_accel_m_s2,
    double dt_s,
    double of_nom,
    double lox_density_kg_m3,
    double ch4_density_kg_m3,
    double tank_inner_radius_m,
    double dome_depth_m
) noexcept {
    const double m_l = std::max(0.0, m_lox_kg);
    const double m_c = std::max(0.0, m_ch4_kg);
    const double area = kPi * tank_inner_radius_m * tank_inner_radius_m;
    const double v_dome = (2.0 / 3.0) * area * std::max(0.0, dome_depth_m);
    auto fill_h = [&](double m_kg, double rho) noexcept -> double {
        const double v = m_kg / std::max(1.0, rho);
        if (dome_depth_m <= 1e-9) return v / area;
        if (v <= v_dome) {
            const double w = clamp_val(v / v_dome, 0.0, 1.0);
            const double eta = clamp_val(
                1.0 + 2.0 * std::cos((2.0 * kPi - std::acos(clamp_val(1.0 - w, -1.0, 1.0))) / 3.0),
                0.0,
                1.0
            );
            return eta * dome_depth_m;
        }
        return dome_depth_m + (v - v_dome) / area;
    };
    const double h_l = fill_h(m_l, lox_density_kg_m3);
    const double h_c = fill_h(m_c, ch4_density_kg_m3);
    const double a_ax = std::max(0.0, axial_accel_m_s2);
    const double p_ull = std::max(100'000.0, tank_pressure_pa);
    const double f_l_nom = of_nom / (1.0 + of_nom);
    const double mdot_l_nom = std::max(0.0, delivered_flow_kg_s) * f_l_nom;
    const double mdot_c_nom = std::max(0.0, delivered_flow_kg_s) - mdot_l_nom;
    // Feedline inlet pressures: ullage + hydrostatic head - quadratic line friction
    const double p_in_l = p_ull + lox_density_kg_m3 * a_ax * h_l - 0.12 * mdot_l_nom * mdot_l_nom;
    const double p_in_c = p_ull + ch4_density_kg_m3 * a_ax * h_c - 0.95 * mdot_c_nom * mdot_c_nom;
    // Reference 1g full-load hydrostatic baseline (h_l_ref ~ 6.7 m, h_c_ref ~ 5.0 m)
    constexpr double kPInLRef = 350'000.0 + 1'141.0 * 9.80665 * 6.7 - 0.12 * 370.0 * 370.0;
    constexpr double kPInCRef = 350'000.0 + 422.0 * 9.80665 * 5.0 - 0.95 * 103.0 * 103.0;
    const double head_ratio = std::sqrt(
        (std::max(p_in_l, 80'000.0) / kPInLRef) / (std::max(p_in_c, 80'000.0) / kPInCRef)
    );
    const double of_open = clamp_val(of_nom * head_ratio, 3.20, 4.00);
    // Closed-loop PU trim valve (+/-4% O/F authority) targeting synchronized depletion
    double pu_trim = 1.0;
    if (m_l > 5.0 && m_c > 2.0) {
        const double ratio_err = (m_l / m_c) / of_nom - 1.0;
        pu_trim = clamp_val(1.0 + 1.8 * ratio_err, 0.96, 1.04);
    }
    const double of_act = clamp_val(of_open * pu_trim, 3.15, 4.05);
    // Methalox c*(O/F) combustion efficiency curve peaking at O/F = 3.55
    const double d_of = of_act - 3.55;
    const double cstar_eff = clamp_val(1.0 - 0.045 * d_of * d_of, 0.94, 1.0);

    const double dm_tot = std::max(0.0, delivered_flow_kg_s) * std::max(0.0, dt_s);
    const double dm_l = dm_tot * (of_act / (1.0 + of_act));
    const double dm_c = dm_tot - dm_l;
    const bool dryout = (dm_tot > 1e-9) && ((dm_l > m_l + 1e-9) || (dm_c > m_c + 1e-9));
    return {
        std::max(0.0, m_l - dm_l),
        std::max(0.0, m_c - dm_c),
        of_act,
        cstar_eff,
        pu_trim,
        dryout,
    };
}

// --- L1.3: Hydrostatic + Antoine Cryogenic Vapor-Pressure NPSHa Cavitation Margin ---
struct NpshaOut {
    double npsha_m{25.0};
    double vapor_pressure_pa{101'325.0};
    double cavitation_margin_m{18.5};
    bool cavitating{false};
};

[[nodiscard]] inline NpshaOut compute_npsha_3d(
    double tank_pressure_pa,
    double liquid_temp_k,
    double liquid_mass_kg,
    double liquid_density_kg_m3,
    double tank_inner_radius_m,
    double dome_depth_m,
    double axial_accel_m_s2,
    double line_flow_kg_s,
    bool is_lox
) noexcept {
    const double rho = std::max(100.0, liquid_density_kg_m3);
    const double t_k = clamp_val(liquid_temp_k, 65.0, 145.0);
    // Antoine-calibrated saturation vapor pressure (LOX NBP=90.2 K, CH4 NBP=111.7 K)
    const double t_nbp = is_lox ? 90.2 : 111.7;
    const double a_ant = is_lox ? 7.85 : 8.10;
    const double p_vap = 101'325.0 * std::exp(clamp_val(a_ant * (1.0 - t_nbp / t_k), -8.0, 3.5));

    const double area = kPi * tank_inner_radius_m * tank_inner_radius_m;
    const double v_dome = (2.0 / 3.0) * area * std::max(0.0, dome_depth_m);
    const double v_liq = std::max(0.0, liquid_mass_kg) / rho;
    double h_liq = 0.0;
    if (dome_depth_m <= 1e-9) {
        h_liq = v_liq / std::max(area, 1e-6);
    } else if (v_liq <= v_dome) {
        const double w = clamp_val(v_liq / std::max(v_dome, 1e-9), 0.0, 1.0);
        const double eta = clamp_val(
            1.0 + 2.0 * std::cos((2.0 * kPi - std::acos(clamp_val(1.0 - w, -1.0, 1.0))) / 3.0),
            0.0,
            1.0
        );
        h_liq = eta * dome_depth_m;
    } else {
        h_liq = dome_depth_m + (v_liq - v_dome) / std::max(area, 1e-6);
    }

    const double a_ax = std::max(0.0, axial_accel_m_s2);
    const double k_line = is_lox ? 0.12 : 0.95;
    const double dp_line = k_line * line_flow_kg_s * line_flow_kg_s;
    const double p_inlet = tank_pressure_pa + rho * a_ax * h_liq - dp_line;
    const double npsha_m = (p_inlet - p_vap) / (rho * kG0);
    constexpr double kNpshrM = 6.5;  // Inducer required NPSHr
    const double margin_m = npsha_m - kNpshrM;
    return {npsha_m, p_vap, margin_m, (line_flow_kg_s > 2.0) && (margin_m < 0.0)};
}

// --- Ground Effect 3D ---
struct GroundEffectOut {
    Vec3 force_world_n;
    Vec3 torque_body_nm;
    double nozzle_height_m;
    double cushion_force_n;
};

[[nodiscard]] inline GroundEffectOut compute_ground_effect_3d(
    const Vec3& pos_com_enu_m,
    const Mat3& rot_wb,
    double cg_station_m,
    double nozzle_station_m,
    double thrust_n,
    bool upper_attached,
    const Vec3& pad_normal_enu,
    const Vec3& pad_origin_enu_m,
    double c_ge,
    double c_lat,
    double d_eff_m,
    double taper_start_m,
    double taper_end_m,
    double pad_blend_inner_m,
    double pad_blend_outer_m
) noexcept {
    if (upper_attached || thrust_n <= 1.0 || c_ge <= 0.0) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, std::numeric_limits<double>::infinity(), 0.0};
    }
    const double rz = nozzle_station_m - cg_station_m;
    const Vec3 r_noz_b{0.0, 0.0, rz};
    const Vec3 zb_w{rot_wb[2], rot_wb[5], rot_wb[8]};
    const Vec3 p_noz{
        pos_com_enu_m[0] + rz * zb_w[0],
        pos_com_enu_m[1] + rz * zb_w[1],
        pos_com_enu_m[2] + rz * zb_w[2],
    };

    const double np_norm = v3_norm(pad_normal_enu);
    const Vec3 n_pad = np_norm > 1e-12 ? v3_scale(pad_normal_enu, 1.0 / np_norm) : Vec3{0.0, 0.0, 1.0};
    const double r_xy = std::hypot(p_noz[0] - pad_origin_enu_m[0], p_noz[1] - pad_origin_enu_m[1]);
    const double blend_outer = smoothstep(
        (r_xy - pad_blend_inner_m) / std::max(pad_blend_outer_m - pad_blend_inner_m, 1e-6)
    );
    Vec3 n_eff{
        (1.0 - blend_outer) * n_pad[0],
        (1.0 - blend_outer) * n_pad[1],
        (1.0 - blend_outer) * n_pad[2] + blend_outer,
    };
    const double ne_norm = v3_norm(n_eff);
    n_eff = v3_scale(n_eff, 1.0 / ne_norm);

    const double h_pad = v3_dot(v3_sub(p_noz, pad_origin_enu_m), n_pad);
    const double h_noz = (1.0 - blend_outer) * h_pad + blend_outer * p_noz[2];
    if (h_noz >= taper_end_m) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, h_noz, 0.0};
    }

    const double w_ge =
        1.0 - smoothstep((h_noz - taper_start_m) / std::max(taper_end_m - taper_start_m, 1e-6));
    const double f_mag = w_ge * thrust_n * c_ge * std::exp(-std::max(0.0, h_noz) / (2.4 * d_eff_m));
    const double zb_dot_n = v3_dot(zb_w, n_eff);
    const Vec3 zb_tan = v3_sub(zb_w, v3_scale(n_eff, zb_dot_n));
    const Vec3 f_world = v3_scale(v3_add(n_eff, v3_scale(zb_tan, c_lat)), f_mag);
    const Vec3 f_body = m3_tmul_v3(rot_wb, f_world);
    const Vec3 tau_body = v3_cross(r_noz_b, f_body);
    return {f_world, tau_body, h_noz, f_mag};
}

/// Rectangular moving ASDS deck ground effect with C1 smoothstep edge taper to ocean z = 0.
[[nodiscard]] inline GroundEffectOut compute_ground_effect_asds_3d(
    const Vec3& pos_com_enu_m,
    const Mat3& rot_wb,
    double cg_station_m,
    double nozzle_station_m,
    double thrust_n,
    bool upper_attached,
    const Vec3& deck_pos_enu_m,
    const Mat3& deck_rot_wb,
    double deck_half_x_m,
    double deck_half_y_m,
    double c_ge,
    double c_lat,
    double d_eff_m,
    double taper_start_m,
    double taper_end_m,
    double ocean_surface_z_m = 0.0
) noexcept {
    if (upper_attached || thrust_n <= 1.0 || c_ge <= 0.0) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, std::numeric_limits<double>::infinity(), 0.0};
    }
    const double rz = nozzle_station_m - cg_station_m;
    const Vec3 r_noz_b{0.0, 0.0, rz};
    const Vec3 zb_w{rot_wb[2], rot_wb[5], rot_wb[8]};
    const Vec3 p_noz{
        pos_com_enu_m[0] + rz * zb_w[0],
        pos_com_enu_m[1] + rz * zb_w[1],
        pos_com_enu_m[2] + rz * zb_w[2],
    };
    const Vec3 rel_w = v3_sub(p_noz, deck_pos_enu_m);
    const Vec3 p_loc = m3_tmul_v3(deck_rot_wb, rel_w);
    const double d_edge = std::max(std::abs(p_loc[0]) - deck_half_x_m, std::abs(p_loc[1]) - deck_half_y_m);
    const double blend_outer = smoothstep((d_edge + 2.0) / 4.0);
    const Vec3 n_deck{deck_rot_wb[2], deck_rot_wb[5], deck_rot_wb[8]};
    Vec3 n_eff{
        (1.0 - blend_outer) * n_deck[0],
        (1.0 - blend_outer) * n_deck[1],
        (1.0 - blend_outer) * n_deck[2] + blend_outer,
    };
    n_eff = v3_scale(n_eff, 1.0 / std::max(v3_norm(n_eff), 1e-12));
    // L13.4: Real-time wave_elevation_at(p_noz) outer ocean reference instead of flat z = 0
    const double h_ocean = p_noz[2] - ocean_surface_z_m;
    const double h_noz = (1.0 - blend_outer) * p_loc[2] + blend_outer * h_ocean;
    if (h_noz >= taper_end_m) {
        return {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, h_noz, 0.0};
    }
    const double w_ge =
        1.0 - smoothstep((h_noz - taper_start_m) / std::max(taper_end_m - taper_start_m, 1e-6));
    const double f_mag = w_ge * thrust_n * c_ge * std::exp(-std::max(0.0, h_noz) / (2.4 * d_eff_m));
    const double zb_dot_n = v3_dot(zb_w, n_eff);
    const Vec3 zb_tan = v3_sub(zb_w, v3_scale(n_eff, zb_dot_n));
    const Vec3 f_world = v3_scale(v3_add(n_eff, v3_scale(zb_tan, c_lat)), f_mag);
    const Vec3 f_body = m3_tmul_v3(rot_wb, f_world);
    const Vec3 tau_body = v3_cross(r_noz_b, f_body);
    return {f_world, tau_body, h_noz, f_mag};
}

// --- B15: Asymmetric Supersonic Ground Vortex Disturbance (h < 15 m) ---
struct GroundVortexOut {
    Vec3 force_world_n{0.0, 0.0, 0.0};
    Vec3 torque_body_nm{0.0, 0.0, 0.0};
    double heat_flux_surge_w_m2{0.0};
    double vortex_intensity{0.0};
};

[[nodiscard]] inline GroundVortexOut compute_ground_vortex_3d(
    double h_noz_m,
    double thrust_n,
    const Vec3& vel_air_enu_m_s,
    const Mat3& rot_wb,
    double cg_station_m,
    double nozzle_station_m,
    double time_s,
    bool upper_attached
) noexcept {
    if (upper_attached || thrust_n <= 1.0 || h_noz_m >= 15.0 || h_noz_m < -1.0) {
        return {};
    }
    const double h = std::max(0.25, h_noz_m);
    const double w_h = (1.0 - smoothstep((h - 10.0) / 5.0)) * std::exp(-h / 4.8);
    // Horizontal crossflow (wind + lateral vehicle motion) advects the radial wall jet into
    // an asymmetric horseshoe ground vortex underneath the aft skirt.
    const double vx_h = vel_air_enu_m_s[0];
    const double vy_h = vel_air_enu_m_s[1];
    const double v_cross = std::hypot(vx_h, vy_h);
    const double u_cross = clamp_val(v_cross / 18.0, 0.0, 1.0);
    const double intensity = w_h * (0.20 + 0.80 * u_cross);
    if (intensity <= 1e-6) {
        return {};
    }
    // Mean asymmetric lateral suction toward upwind side + bounded unsteady horseshoe vortex shedding
    const double ux = (v_cross > 0.25) ? (-vx_h / v_cross) : std::cos(0.7 * time_s);
    const double uy = (v_cross > 0.25) ? (-vy_h / v_cross) : std::sin(0.7 * time_s);
    const double osc = 1.0 + 0.22 * std::sin(2.0 * kPi * 3.4 * time_s + 0.5) +
                       0.14 * std::cos(2.0 * kPi * 5.7 * time_s + 1.4);
    const double f_lat_mag = std::min(0.024 * thrust_n, 4'800.0) * intensity * osc;
    // Slight ground-vortex suckdown offset partially offsetting static cushion at h ~ 3..8 m
    const double f_z_suck = -std::min(0.012 * thrust_n, 2'400.0) * intensity * smoothstep((h - 1.5) / 2.5);
    const Vec3 f_world{f_lat_mag * ux, f_lat_mag * uy, f_z_suck};
    const Vec3 f_body = m3_tmul_v3(rot_wb, f_world);
    const Vec3 r_vort_b{0.0, 0.0, (nozzle_station_m + 0.8) - cg_station_m};
    const Vec3 tau_body = v3_cross(r_vort_b, f_body);
    const double q_vort = 48'000.0 * intensity * std::min(1.0, thrust_n / 300'000.0);
    return {f_world, tau_body, q_vort, intensity};
}

// --- SRP gating & nominal drag/CP ---
[[nodiscard]] inline double srp_gating_weight(
    double mach,
    double v_air_zb_m_s,
    double thrust_n,
    bool upper_attached,
    double mach_low = 0.95,
    double mach_high = 1.35,
    double retro_low = 30.0,
    double retro_high = 80.0
) noexcept {
    if (upper_attached || thrust_n <= 1.0) return 0.0;
    const double w_m = smoothstep((mach - mach_low) / std::max(mach_high - mach_low, 1e-6));
    const double w_v = smoothstep((-v_air_zb_m_s - retro_low) / std::max(retro_high - retro_low, 1e-6));
    return w_m * w_v;
}

[[nodiscard]] inline double srp_nominal_drag_multiplier(
    double mach,
    double v_air_zb_m_s,
    double thrust_n,
    double dynamic_pressure_pa,
    double body_radius_m,
    double eta_nom = 0.40,
    bool upper_attached = false
) noexcept {
    if (upper_attached || thrust_n <= 1.0 || dynamic_pressure_pa <= 1.0) return 1.0;
    const double w = srp_gating_weight(mach, v_air_zb_m_s, thrust_n, upper_attached);
    if (w <= 1e-9) return 1.0;
    const double s_ref = kPi * body_radius_m * body_radius_m;
    const double c_t = thrust_n / std::max(dynamic_pressure_pa * s_ref, 1.0);
    return clamp_val(1.0 - w * eta_nom * (c_t / (c_t + 1.4)), 0.15, 1.0);
}

[[nodiscard]] inline double srp_nominal_cp_shift_m(
    double mach,
    double v_air_zb_m_s,
    double thrust_n,
    double dynamic_pressure_pa,
    double body_radius_m,
    double max_cp_shift_m = -1.4,
    double ct_cp_knee = 2.0,
    bool upper_attached = false
) noexcept {
    if (upper_attached || thrust_n <= 1.0 || dynamic_pressure_pa <= 1.0) return 0.0;
    const double w = srp_gating_weight(mach, v_air_zb_m_s, thrust_n, upper_attached);
    if (w <= 1e-9) return 0.0;
    const double s_ref = kPi * body_radius_m * body_radius_m;
    const double c_t = thrust_n / std::max(dynamic_pressure_pa * s_ref, 1.0);
    return max_cp_shift_m * w * (c_t / (c_t + ct_cp_knee));
}

// --- 500 Hz IMU 3-axis Calibration + 2nd-Order Butterworth DF-II-T Anti-Aliasing Filter ---
class ImuFilter500HzCpp {
public:
    ImuFilter500HzCpp(
        double b0,
        double b1,
        double b2,
        double a1,
        double a2,
        double zi0,
        double zi1,
        const Mat3& m_gyro,
        const Mat3& m_accel,
        const Vec3& gyro_bias_rad_s,
        const Vec3& accel_bias_m_s2
    ) noexcept
        : b0_(b0),
          b1_(b1),
          b2_(b2),
          a1_(a1),
          a2_(a2),
          zi0_(zi0),
          zi1_(zi1),
          m_gyro_(m_gyro),
          m_accel_(m_accel),
          gyro_bias_(gyro_bias_rad_s),
          accel_bias_(accel_bias_m_s2),
          g_z0_{0.0, 0.0, 0.0},
          g_z1_{0.0, 0.0, 0.0},
          a_z0_{0.0, 0.0, 0.0},
          a_z1_{0.0, 0.0, 0.0},
          last_g_{0.0, 0.0, 0.0},
          last_a_{0.0, 0.0, 9.80665},
          initialized_(false) {}

    std::pair<Vec3, Vec3> step(
        const Vec3& om_true,
        const Vec3& ac_true,
        const Vec3& flex_om,
        const Vec3& flex_ac,
        const Vec3& g_noise,
        const Vec3& a_noise
    ) noexcept {
        const Vec3 om = v3_add(om_true, flex_om);
        const Vec3 ac = v3_add(ac_true, flex_ac);
        const Vec3 om_raw = v3_add(v3_add(m3_mul_v3(m_gyro_, om), gyro_bias_), g_noise);
        const Vec3 ac_raw = v3_add(v3_add(m3_mul_v3(m_accel_, ac), accel_bias_), a_noise);

        if (!initialized_) {
            for (std::size_t i = 0; i < 3; ++i) {
                g_z0_[i] = zi0_ * om_raw[i];
                g_z1_[i] = zi1_ * om_raw[i];
                a_z0_[i] = zi0_ * ac_raw[i];
                a_z1_[i] = zi1_ * ac_raw[i];
            }
            initialized_ = true;
        }
        for (std::size_t i = 0; i < 3; ++i) {
            const double gy = b0_ * om_raw[i] + g_z0_[i];
            g_z0_[i] = b1_ * om_raw[i] - a1_ * gy + g_z1_[i];
            g_z1_[i] = b2_ * om_raw[i] - a2_ * gy;
            last_g_[i] = gy;

            const double ay = b0_ * ac_raw[i] + a_z0_[i];
            a_z0_[i] = b1_ * ac_raw[i] - a1_ * ay + a_z1_[i];
            a_z1_[i] = b2_ * ac_raw[i] - a2_ * ay;
            last_a_[i] = ay;
        }
        return {last_g_, last_a_};
    }

    [[nodiscard]] const Vec3& last_gyro() const noexcept { return last_g_; }
    [[nodiscard]] const Vec3& last_accel() const noexcept { return last_a_; }

    /// Fused N-step 500 Hz IMU biquad batch (zero Python per-substep loop, bit-exact RNG input).
    std::pair<Vec3, Vec3> step_batch(
        const Vec3& om_true,
        const Vec3& ac_true,
        const double* flex_om_nx3,  // nullptr if no flex
        const double* flex_ac_nx3,  // nullptr if no flex
        const double* g_noise_nx3,  // nullptr if zero noise
        const double* a_noise_nx3,  // nullptr if zero noise
        int n_steps
    ) noexcept {
        for (int k = 0; k < n_steps; ++k) {
            const Vec3 fl_om = flex_om_nx3
                                   ? Vec3{flex_om_nx3[3 * k], flex_om_nx3[3 * k + 1], flex_om_nx3[3 * k + 2]}
                                   : Vec3{0.0, 0.0, 0.0};
            const Vec3 fl_ac = flex_ac_nx3
                                   ? Vec3{flex_ac_nx3[3 * k], flex_ac_nx3[3 * k + 1], flex_ac_nx3[3 * k + 2]}
                                   : Vec3{0.0, 0.0, 0.0};
            const Vec3 gn = g_noise_nx3
                                ? Vec3{g_noise_nx3[3 * k], g_noise_nx3[3 * k + 1], g_noise_nx3[3 * k + 2]}
                                : Vec3{0.0, 0.0, 0.0};
            const Vec3 an = a_noise_nx3
                                ? Vec3{a_noise_nx3[3 * k], a_noise_nx3[3 * k + 1], a_noise_nx3[3 * k + 2]}
                                : Vec3{0.0, 0.0, 0.0};
            (void)step(om_true, ac_true, fl_om, fl_ac, gn, an);
        }
        return {last_g_, last_a_};
    }

private:
    double b0_, b1_, b2_, a1_, a2_, zi0_, zi1_;
    Mat3 m_gyro_, m_accel_;
    Vec3 gyro_bias_, accel_bias_;
    Vec3 g_z0_, g_z1_, a_z0_, a_z1_;
    Vec3 last_g_, last_a_;
    bool initialized_;
};

}  // namespace dm100::sys
