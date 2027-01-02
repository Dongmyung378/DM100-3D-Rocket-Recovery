#pragma once

/// DM100-R v12.0 Clean-Sheet Modular GNC — Zero-Hover Hoverslam Ignition, 3->1 Burn,
/// Phase-Matched Smith-Predictor 5 Hz FOH ADMM MPC & Static Gimbal-Trim Approach.
/// Delegates final `h <= 14 m` flare to `v12_vertical_brake.hpp`. Zero legacy flags, zero heap.

#include <algorithm>
#include <array>
#include <cmath>

#include "dm100/fsw/v12_clean/v12_fdir_allocator.hpp"
#include "dm100/fsw/v12_clean/v12_types.hpp"
#include "dm100/fsw/v12_clean/v12_vertical_brake.hpp"

namespace dm100::fsw::v12 {

[[nodiscard]] inline double current_foot_agl_m(const V12Context& ctx, const abi::EstimatedState3DCpp& est, double cg_m, double z_surf_m) noexcept {
    const double h_est = (est.pos_enu_m[2] - cg_m + ctx.vehicle.gear_foot_station_m) - z_surf_m;
    if (est.has_radar_foot_height && h_est < 45.0 && est.radar_foot_height_m > -2.0 && est.radar_foot_height_m < 65.0) {
        const double w_rad = 1.0 - smoothstep((h_est - 25.0) / 18.0);
        return (1.0 - w_rad) * h_est + w_rad * est.radar_foot_height_m;
    }
    return h_est;
}

[[nodiscard]] inline double compute_hoverslam_ignition_height_v12(const V12Context& ctx, const abi::EstimatedState3DCpp& est) noexcept {
    const double vz_down = std::max(0.0, -est.vel_enu_m_s[2]);
    constexpr double v_td = 0.55;
    if (vz_down <= v_td) return 0.0;
    const int n_a = std::max(1, select_healthy_engine_mask(3, ctx.st.fdir.engine_failed).first);
    const double mass0 = nominal_mass_kg(ctx, est), z_c = clamp_val(est.pos_enu_m[2], 0.0, 2'500.0);
    const double g = local_gravity_m_s2(ctx, z_c);
    const Vec3 atm = ctx.forecast_atmo->at(z_c);
    const double p_pa = atm[1], rho = atm[2], r = ctx.vehicle.body_radius_m;
    const double cda = clamp_val(ctx.st.drag_scale_est, 0.78, 1.05) *
                       (ctx.vehicle.axial_cd_descent * (kPi * r * r) + ctx.vehicle.fin_base_cd * 0.5 * ctx.vehicle.fin_installed_area_m2);

    const double t_lag = ctx.settings.ignition_delay_budget_s +
                         static_cast<double>(ctx.sensor_cfg.observation_delay_steps + ctx.sensor_cfg.action_delay_steps) * ctx.settings.control_dt_s;
    double v = vz_down, dist = 0.0;
    for (int k = 0; k < 8; ++k) {
        const double dt_l = t_lag / 8.0, dv = g - (0.5 * rho * v * v * cda) / mass0;
        dist += v * dt_l + 0.5 * dv * dt_l * dt_l;
        v = std::max(v_td, v + dv * dt_l);
    }

    const double t_min_1 = single_engine_thrust_n(ctx.vehicle, p_pa, ctx.vehicle.single_engine_min_throttle);
    const double t_max_1 = single_engine_thrust_n(ctx.vehicle, p_pa, 1.0);
    const double m_b = std::max(ctx.vehicle.booster_dry_mass_kg(), mass0 - 700.0);
    const double m_light = std::max(ctx.vehicle.booster_dry_mass_kg(), m_b - 0.011 * ctx.vehicle.launch_mass_kg());
    const double a_min_1 = std::max(0.40, t_min_1 / m_b - g), a_min_w = std::max(a_min_1, 1.04 * t_min_1 / m_light - g);
    const double a_max_1 = std::max(a_min_w + 2.5, t_max_1 / m_b - g);
    const double a_lo = clamp_val(std::max(1.55, a_min_w + 0.35), 1.55, std::max(1.55, a_max_1 - 3.0));
    const double a_hi = std::min(a_max_1 - 1.85, std::max(a_lo + 2.6, a_min_1 + 0.56 * (a_max_1 - a_min_1)));
    const double h_shape = ctx.st.asds_active ? 595.0 : 540.0;
    const double v_top = std::sqrt(v_td * v_td + (a_lo + a_hi) * h_shape);
    const double v_sw = std::min(ctx.settings.landing_v_switch_m_s, std::max(ctx.st.asds_active ? 82.0 : 78.0, 0.92 * v_top));

    const double f_a_cap = std::min(static_cast<double>(n_a) * single_engine_thrust_n(ctx.vehicle, p_pa, 0.90), (ctx.st.asds_active ? 3.55 : 3.85) * kG0 * mass0);
    const double mdot_a = (f_a_cap / std::max(t_max_1, 1.0)) * (ctx.vehicle.sea_level_thrust_n / (7.0 * ctx.vehicle.sea_level_isp_s * kG0));
    double m = mass0;
    for (int k = 0; k < 250 && v > v_sw; ++k) {
        const double a_dec = std::max(2.0, (f_a_cap + 0.5 * rho * v * v * cda) / m - g);
        const double sdt = std::min(0.08, (v - v_sw) / a_dec);
        dist += v * sdt - 0.5 * a_dec * sdt * sdt;
        v -= a_dec * sdt;
        m = std::max(ctx.vehicle.booster_dry_mass_kg(), m - mdot_a * sdt);
    }

    double h_b = 0.0;
    if (v >= v_top) h_b = h_shape + (v * v - v_top * v_top) / std::max(2.0 * a_hi, 1.0);
    else if (v > v_td) {
        const double k_s = (a_hi - a_lo) / std::max(h_shape, 1.0);
        h_b = (-a_lo + std::sqrt(a_lo * a_lo + k_s * (v * v - v_td * v_td))) / std::max(k_s, 1e-6);
    }
    return clamp_val(dist + h_b + (ctx.st.asds_active ? 115.0 : 95.0), 480.0, 2'800.0);
}

struct V12MpcRef {
    bool valid{false};
    Vec3 p_ref{0.0, 0.0, 0.0}, v_ref{0.0, 0.0, 0.0}, a_ref{0.0, 0.0, 0.0};
};

[[nodiscard]] inline V12MpcRef eval_single_mpc_v12(const abi::MpcSolutionCpp& sol, double t_s) noexcept {
    if (!sol.feasible || sol.n_steps <= 0) return {};
    const double t_q = std::max(0.0, (t_s - sol.plan_start_s) + 0.02);
    if (t_q >= sol.flight_time_s) return {};
    const double dt = std::max(sol.dt_s, 1e-6);
    const int k = std::min(sol.n_steps - 1, std::max(0, static_cast<int>(t_q / dt)));
    const double tau = clamp_val((t_q - static_cast<double>(k) * dt) / dt, 0.0, 1.0), t2 = tau * tau, t3 = t2 * tau;
    const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0, h10 = t3 - 2.0 * t2 + tau, h01 = -2.0 * t3 + 3.0 * t2, h11 = t3 - t2;
    const auto ks = static_cast<std::size_t>(k);
    const Vec3 &p0 = sol.pos_enu_m[ks], &p1 = sol.pos_enu_m[ks + 1];
    const Vec3 &v0 = sol.vel_enu_m_s[ks], &v1 = sol.vel_enu_m_s[ks + 1];
    const Vec3 &a0 = sol.accel_enu_m_s2[ks], &a1 = sol.accel_enu_m_s2[ks + 1];
    return {true,
            {h00 * p0[0] + h10 * dt * v0[0] + h01 * p1[0] + h11 * dt * v1[0], h00 * p0[1] + h10 * dt * v0[1] + h01 * p1[1] + h11 * dt * v1[1], h00 * p0[2] + h10 * dt * v0[2] + h01 * p1[2] + h11 * dt * v1[2]},
            {v0[0] + tau * (v1[0] - v0[0]), v0[1] + tau * (v1[1] - v0[1]), v0[2] + tau * (v1[2] - v0[2])},
            {a0[0] + tau * (a1[0] - a0[0]), a0[1] + tau * (a1[1] - a0[1]), a0[2] + tau * (a1[2] - a0[2])}};
}

[[nodiscard]] inline V12MpcRef eval_mpc_ref_v12(const V12State& st, double t_s) noexcept {
    if (!st.has_mpc_sol || (t_s - st.mpc_sol.plan_start_s) > 1.50) return {};
    const V12MpcRef cur = eval_single_mpc_v12(st.mpc_sol, t_s);
    if (!cur.valid) return {};
    if (st.has_mpc_prev_sol) {
        const double el_b = t_s - st.mpc_blend_start_s;
        if (el_b >= 0.0 && el_b < 0.15) {
            const V12MpcRef prev = eval_single_mpc_v12(st.mpc_prev_sol, t_s);
            if (prev.valid) {
                const double w = smoothstep(el_b / 0.15), ow = 1.0 - w;
                return {true, {ow * prev.p_ref[0] + w * cur.p_ref[0], ow * prev.p_ref[1] + w * cur.p_ref[1], ow * prev.p_ref[2] + w * cur.p_ref[2]},
                        {ow * prev.v_ref[0] + w * cur.v_ref[0], ow * prev.v_ref[1] + w * cur.v_ref[1], ow * prev.v_ref[2] + w * cur.v_ref[2]},
                        {ow * prev.a_ref[0] + w * cur.a_ref[0], ow * prev.a_ref[1] + w * cur.a_ref[1], ow * prev.a_ref[2] + w * cur.a_ref[2]}};
            }
        }
    }
    return cur;
}

[[nodiscard]] inline abi::ActuatorCommand3DCpp step_landing_burn_v12(const V12Context& ctx, const abi::EstimatedState3DCpp& est) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::LandingBurn;
    if (st.lb_start_s < 0.0) {
        st.lb_start_s = est.time_s;
        st.lb_ullage_end_s = est.time_s + (ctx.gnc_v2.use_ullage_sequencer ? 0.35 : 0.0);
    }

    const double mass = nominal_mass_kg(ctx, est);
    const auto mp = abi::mass_properties_3d(mass, est.gear_extension, ctx.vehicle, false, 0.0, 1.0, -1.0,
                                            ctx.gnc_v2.use_dual_tank_mass_props, ctx.gnc_v2.use_dual_tank_mass_props ? est.rcs_propellant_kg : -1.0);
    const double cg = mp.cg_station_m, g_loc = local_gravity_m_s2(ctx, est.pos_enu_m[2]);
    const Vec3 a_cor = local_coriolis_m_s2(ctx, est.pos_enu_m[2], est.vel_enu_m_s), atm = ctx.forecast_atmo->at(est.pos_enu_m[2]);
    const double p_pa = atm[1];
    const bool is_abort = (st.fdir.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort);

    // 1. Deck/pad kinematics (0.30 s deck-omega lead + smooth velocity blend below 65 m)
    Vec3 p_tgt{0.0, 0.0, 0.0}, v_tgt{0.0, 0.0, 0.0}, n_d{0.0, 0.0, 1.0}, om_d_w{0.0, 0.0, 0.0};
    Vec2 dp_res_xy{0.0, 0.0};
    if (st.asds_active && (!is_abort)) {
        const DeckPredictionCpp dk_now = predict_deck_at(ctx, est.time_s), dk_om = predict_deck_at(ctx, est.time_s + 0.30);
        p_tgt = dk_now.pos_enu_m; v_tgt = dk_now.vel_enu_m_s; n_d = dk_now.normal_enu; om_d_w = dk_om.omega_world_rad_s;
        if (st.has_deck_meas && (est.time_s - st.last_deck_t_s) < 1.5 && (est.time_s - st.last_deck_t_s) >= 0.0) {
            const double age = est.time_s - st.last_deck_t_s, w_a = std::exp(-age / 0.85), w_o = std::exp(-age / 1.0);
            const DeckPredictionCpp dm = predict_deck_at(ctx, st.last_deck_t_s);
            dp_res_xy = {w_a * (st.last_deck_pos[0] - dm.pos_enu_m[0]), w_a * (st.last_deck_pos[1] - dm.pos_enu_m[1])};
            for (std::size_t i = 0; i < 3; ++i) {
                p_tgt[i] += w_a * (st.last_deck_pos[i] - dm.pos_enu_m[i]);
                v_tgt[i] += w_a * (st.last_deck_vel[i] - dm.vel_enu_m_s[i]);
                om_d_w[i] += w_o * (st.last_deck_om_w[i] - dm.omega_world_rad_s[i]);
            }
        }
    }

    const double h_foot = current_foot_agl_m(ctx, est, cg, p_tgt[2]), h_vref = std::max(0.0, h_foot);
    const double w_dvel = st.asds_active ? smoothstep((65.0 - h_vref) / 28.0) : 0.0;
    const Vec2 p_rel_xy = is_abort ? Vec2{0.0, 0.0} : Vec2{est.pos_enu_m[0] - p_tgt[0], est.pos_enu_m[1] - p_tgt[1]};
    const Vec2 v_rel_xy = is_abort ? Vec2{est.vel_enu_m_s[0], est.vel_enu_m_s[1]} : Vec2{est.vel_enu_m_s[0] - v_tgt[0] * w_dvel, est.vel_enu_m_s[1] - v_tgt[1] * w_dvel};
    const double vz_rel = est.vel_enu_m_s[2] - v_tgt[2] * w_dvel, vz_dn = std::max(0.0, -vz_rel);
    const double r_xy_now = std::hypot(p_rel_xy[0], p_rel_xy[1]), v_xy_now = std::hypot(v_rel_xy[0], v_rel_xy[1]);

    // 2. Clean 3->1 step-down + landing gear + causal wave-off
    const auto [lo1, hi1] = ctx.vehicle.throttle_bounds(1);
    const double t_min_1 = single_engine_thrust_n(ctx.vehicle, p_pa, lo1 * 7.0), t_max_1 = single_engine_thrust_n(ctx.vehicle, p_pa, hi1 * 7.0);
    const double a_max_1_net = std::max(2.5, t_max_1 / mass - g_loc);
    const double v_td_tgt = is_abort ? 0.85 : ((st.asds_active ? 0.50 : 0.48) + 0.24 * smoothstep(((t_min_1 / mass - g_loc) + 0.15) / 0.25));
    const double v_sw_cap = std::min(ctx.settings.landing_v_switch_m_s, st.asds_active ? 76.0 : 72.0);
    if ((!st.lb_single_engine) && ((vz_dn <= v_sw_cap && h_foot >= (vz_dn * vz_dn) / (2.0 * std::max(a_max_1_net - 1.2, 2.0)) + 85.0) || vz_dn <= 56.0 || h_foot <= 320.0)) {
        st.lb_single_engine = true;
        if (!st.has_se_started) { st.has_se_started = true; st.se_started_s = est.time_s; }
        if (std::hypot(est.torque_bias_body_nm[0], est.torque_bias_body_nm[1]) > 70'000.0) ctx.estimator.reset_torque_bias_on_reconfig(false, false);
    }
    const auto [lb_eng, lb_mask] = select_healthy_engine_mask(st.lb_single_engine ? 1 : 3, st.fdir.engine_failed);
    const auto [lo_a, hi_a] = ctx.vehicle.throttle_bounds(lb_eng);
    const double t_min = static_cast<double>(lb_eng) * single_engine_thrust_n(ctx.vehicle, p_pa, lo_a * (7.0 / lb_eng));
    const double t_max = static_cast<double>(lb_eng) * single_engine_thrust_n(ctx.vehicle, p_pa, hi_a * (7.0 / lb_eng));

    if (h_foot <= 85.0 && (!st.lb_gear_latched)) { st.lb_gear_latched = true; st.lb_gear_start_s = est.time_s; }
    if ((!is_abort) && (!st.wave_off_divert)) {
        bool gear_stuck = false;
        if (st.lb_gear_latched && st.lb_gear_start_s >= 0.0 && h_vref > 8.0 && h_vref < 250.0) {
            const double el_gd = est.time_s - st.lb_gear_start_s;
            gear_stuck = (el_gd >= 0.55 && est.gear_extension < 0.15) ||
                         (el_gd >= ctx.vehicle.gear_deployment_time_s + 0.50 && est.gear_extension < 0.80);
        }
        bool deck_unsafe = false;
        if (st.asds_active && h_vref > 15.0 && h_vref < 240.0) {
            const double dtilt_wo = rad2deg(std::acos(clamp_val(n_d[2], -1.0, 1.0)));
            st.deck_unsafe_timer_s = (dtilt_wo > 5.2) ? (st.deck_unsafe_timer_s + ctx.settings.control_dt_s)
                                                      : std::max(0.0, st.deck_unsafe_timer_s - 2.0 * ctx.settings.control_dt_s);
            deck_unsafe = (st.deck_unsafe_timer_s >= 1.20);
        }
        if (gear_stuck || deck_unsafe) {
            st.wave_off_divert = st.has_wave_off_time = true; st.wave_off_time_s = est.time_s;
            st.lb_in_vertical_body = st.vb_td_committed = false; st.mpc_terminal_latched = true;
            // Aim wave-off DOWNWIND so rocket never fights headwind into fuel depletion!
            const Vec3 w_wo = forecast_wind_at(ctx, 15.0, est.time_s);
            const double w_wo_n = std::hypot(w_wo[0], w_wo[1]);
            const Vec2 dir_wo = (w_wo_n > 1.5) ? Vec2{w_wo[0] / w_wo_n, w_wo[1] / w_wo_n}
                                               : ((v_xy_now > 1.5) ? Vec2{v_rel_xy[0] / v_xy_now, v_rel_xy[1] / v_xy_now} : Vec2{1.0, 0.0});
            const double dist_wo = st.asds_active ? 95.0 : 85.0;
            st.wave_off_target_xy = {p_tgt[0] + dist_wo * dir_wo[0], p_tgt[1] + dist_wo * dir_wo[1]};
            st.fdir.mission_mode = abi::MissionModeId::DownrangeSplashdownAbort;
            if (!st.fdir.has_abort_time) { st.fdir.has_abort_time = true; st.fdir.abort_triggered_time_s = est.time_s; }
        }
    }

    if (est.time_s < st.lb_ullage_end_s && h_foot > 450.0) {
        const Vec3 v_air = air_velocity_enu(ctx, est);
        const double va = norm3(v_air);
        V12AttitudeOpts aopt{};
        aopt.rate_limit_deg_s = 8.0; aopt.accel_limit_deg_s2 = 1.2; aopt.accel_guard_deg_s2 = 2.0; aopt.allow_fins = true;
        const auto att = attitude_allocate_v12(ctx, est, (va > 5.0) ? (v_air * (-1.0 / va)) : Vec3{0.0, 0.0, 1.0}, 0.0, aopt);
        abi::ActuatorCommand3DCpp cmd{};
        cmd.rcs_torque_nm = att.rcs_torque_nm; cmd.fin_deflection_rad = att.fin_deflection_rad;
        cmd.deploy_fins = true; cmd.deploy_gear = st.lb_gear_latched; cmd.ullage_thrust_n = 3'600.0;
        cmd.phase = abi::PhaseId::LandingBurn; cmd.mission_mode = st.fdir.mission_mode; cmd.fdir_state = current_fdir_state_id(st.fdir);
        return cmd;
    }

    // 3. Smoothed MEKF bias + aero + ground-effect + ground-vortex + Coriolis observer
    const double b_sc = std::min(1.0, 3.5 / std::max(norm3(est.accel_bias_world_m_s2), 1e-9)) * smoothstep((950.0 - h_foot) / 250.0);
    const double a_bxy = 1.0 - std::exp(-ctx.settings.control_dt_s / (st.lb_in_vertical_body ? 0.60 : (0.65 - 0.20 * smoothstep((r_xy_now - 1.15) / 1.35))));
    st.land_bxy_smooth[0] += a_bxy * (b_sc * est.accel_bias_world_m_s2[0] - st.land_bxy_smooth[0]);
    st.land_bxy_smooth[1] += a_bxy * (b_sc * est.accel_bias_world_m_s2[1] - st.land_bxy_smooth[1]);
    st.land_bz_smooth += (1.0 - std::exp(-ctx.settings.control_dt_s / 0.50)) * (b_sc * est.accel_bias_world_m_s2[2] - st.land_bz_smooth);

    const Mat3 r_wb = coords::quat_to_rotmat(est.quat_wxyz);
    const Vec3 w_fc = forecast_wind_at(ctx, est.pos_enu_m[2], est.time_s), v_air = air_velocity_enu(ctx, est);
    const auto ba = forces::compute_body_aero_3d_precomp(atm, w_fc, est.vel_enu_m_s, r_wb, est.omega_body_rad_s, cg,
                                                         ctx.force_params, 1.0, false, {0.0, 0.0, 0.0}, 1.0, 0.0, {0.0, 0.0, 0.0}, est.engine_throttle);
    // P4-3: Eliminate Stage-2 high-q AoA body-lift over-tilt feedback above h=95m (0-ULP if tilt<=11.5, q<=350, or h<=95).
    Vec2 ba_xy_ff{ba.f_world_n[0], ba.f_world_n[1]};
    const double tilt_deg_ff = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
    if (st.lb_single_engine && (!is_abort) && (!st.wave_off_divert) && tilt_deg_ff > 11.5 && ba.q_pa > 350.0 && h_vref > 95.0) {
        const auto ba_v = forces::compute_body_aero_3d_precomp(atm, w_fc, est.vel_enu_m_s, {1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 0, 0}, cg,
                                                               ctx.force_params, 1.0, false, {0.0, 0.0, 0.0}, 1.0, 0.0, {0.0, 0.0, 0.0}, est.engine_throttle);
        const double w_lc = smoothstep((tilt_deg_ff - 11.5) / 4.5) * smoothstep((ba.q_pa - 350.0) / 250.0) * smoothstep((h_vref - 95.0) / 30.0);
        ba_xy_ff[0] += w_lc * (ba_v.f_world_n[0] - ba.f_world_n[0]);
        ba_xy_ff[1] += w_lc * (ba_v.f_world_n[1] - ba.f_world_n[1]);
    }
    Vec3 fa_fw{0.0, 0.0, 0.0};
    if (est.fin_extension >= 0.05) {
        fa_fw = forces::compute_fins_aero_3d_precomp(atm, w_fc, est.vel_enu_m_s, r_wb, est.omega_body_rad_s, cg,
                                                     est.fin_deflection_rad, est.fin_extension, ctx.force_params, 1.0, false, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}).f_world_n;
    }
    const double h_noz = h_foot - ctx.vehicle.gear_foot_station_m + ctx.vehicle.nozzle_station_m;
    const double t_cur_n = static_cast<double>(lb_eng) * single_engine_thrust_n(ctx.vehicle, p_pa, clamp_val(est.engine_throttle * (7.0 / lb_eng), 0.0, 1.2));
    const double f_ge_z = (st.lb_single_engine && h_foot < 18.0) ? ground_effect_lift_ff(h_noz, std::max(t_min, t_cur_n)) : 0.0;
    const Vec3 f_gv = (st.lb_single_engine && h_foot < 15.0) ? (ground_vortex_ff(h_noz, std::max(t_min, t_cur_n), v_air) * 0.85) : Vec3{0.0, 0.0, 0.0};
    const Vec3 a_dist_obs{
        (ba_xy_ff[0] + fa_fw[0] + f_gv[0]) / mass + st.land_bxy_smooth[0] + a_cor[0],
        (ba_xy_ff[1] + fa_fw[1] + f_gv[1]) / mass + st.land_bxy_smooth[1] + a_cor[1],
        (ba.f_world_n[2] + fa_fw[2] + f_ge_z + f_gv[2]) / mass + st.land_bz_smooth + a_cor[2],
    };

    // 4. Phase-Matched Smith Predictor (v12.3 W4: v12.2 unified crisp_1e 2.02..2.30 s + tilt-gated tau_near)
    const double tilt_x = std::atan2(r_wb[2], std::max(r_wb[8], 0.1)), tilt_y = std::atan2(r_wb[5], std::max(r_wb[8], 0.1));
    const double tilt_deg_sp = rad2deg(std::hypot(tilt_x, tilt_y));
    const Vec3 om_w = m3_mul_v3(r_wb, est.omega_body_rad_s);
    const double rate_tx = om_w[1], rate_ty = -om_w[0], el_lb = std::max(0.0, est.time_s - st.lb_start_s);
    const double t_go_kin = 2.0 * std::max(h_vref, 1.0) / std::max(vz_dn + v_td_tgt, 1.0);
    const bool crisp_1e = st.lb_single_engine && (!is_abort) && (!st.wave_off_divert) && (h_vref < 350.0);
    const double lead_floor = 0.68 + 0.32 * smoothstep((v_xy_now - 3.0) / 4.0);
    const double tau_nom = crisp_1e ? (2.02 + 0.28 * smoothstep((tilt_deg_sp - 7.0) / 7.0)) : 2.15;
    const double tgo_cap = 0.56 - 0.11 * (1.0 - smoothstep((h_vref - 20.0) / 15.0)) * smoothstep((v_xy_now - 3.0) / 2.5);
    double tau_lead = std::min(tau_nom * clamp_val((h_vref - 20.0) / 60.0, lead_floor, 1.0), tgo_cap * t_go_kin);
    if (r_xy_now < 10.0 && tilt_deg_sp < 7.0) {
        const double w_near = (1.0 - smoothstep((r_xy_now - 5.0) / 5.0)) * (1.0 - smoothstep((tilt_deg_sp - 3.5) / 3.5));
        const double tau_near = (st.asds_active ? 1.24 : 1.22) + 0.85 * smoothstep((h_vref - 16.0) / 18.0);
        tau_lead = std::min(tau_lead, (1.0 - w_near) * tau_lead + w_near * tau_near);
    }
    const double dt_mid = std::min(0.68, 0.40 * tau_lead), a_t_now = std::max(t_min / mass, t_cur_n / mass);
    const Vec2 a_now_xy{a_t_now * std::sin(clamp_val(tilt_x + rate_tx * dt_mid, -deg2rad(24.0), deg2rad(24.0))) + a_dist_obs[0],
                        a_t_now * std::sin(clamp_val(tilt_y + rate_ty * dt_mid, -deg2rad(24.0), deg2rad(24.0))) + a_dist_obs[1]};
    const Vec2 p_lead_mpc{est.pos_enu_m[0] + est.vel_enu_m_s[0] * tau_lead + 0.50 * a_now_xy[0] * tau_lead * tau_lead,
                          est.pos_enu_m[1] + est.vel_enu_m_s[1] * tau_lead + 0.50 * a_now_xy[1] * tau_lead * tau_lead};
    const Vec2 v_lead_mpc{est.vel_enu_m_s[0] + a_now_xy[0] * tau_lead, est.vel_enu_m_s[1] + a_now_xy[1] * tau_lead};

    // 5. VerticalBrake gate + 5 Hz Native C++20 ADMM MPC Solve (Fix #4: lift 220 cap -> 600!)
    const double h_vb_lim = 14.0 - 5.0 * std::max(smoothstep((r_xy_now - (st.asds_active ? 3.6 : 3.2)) / 2.2), smoothstep((v_xy_now - (st.asds_active ? 3.0 : 2.2)) / 1.8)) -
                            (st.asds_active ? (2.0 * smoothstep((v_xy_now - 4.0) / 1.5)) : 0.0);
    if (st.lb_single_engine && h_vref <= h_vb_lim) st.mpc_terminal_latched = true;

    if ((!is_abort) && st.lb_single_engine && (!st.lb_in_vertical_body) && (!st.mpc_terminal_latched) &&
        h_vref > h_vb_lim && r_xy_now < 650.0 && st.mpc_solves < 600 && est.time_s >= st.mpc_next_solve_s - 1e-6) {
        const Vec3 atm_15 = ctx.forecast_atmo->at(15.0), w_15 = forecast_wind_at(ctx, 15.0, est.time_s);
        const auto ba_st = forces::compute_body_aero_3d_precomp(atm_15, w_15, {0.0, 0.0, -6.0}, {1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 0, 0}, cg,
                                                                ctx.force_params, 1.0, false, {0, 0, 0}, 1.0, 0.0, {0, 0, 0}, est.engine_throttle);
        Vec3 fa_st_f{0.0, 0.0, 0.0};
        if (est.fin_extension >= 0.05) {
            fa_st_f = forces::compute_fins_aero_3d(15.0, {0.0, 0.0, -6.0}, {1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 0, 0}, cg, {0, 0, 0, 0}, est.fin_extension,
                                                   *ctx.forecast_atmo, *ctx.forecast_wind, est.time_s, ctx.force_params, 1.0, false, {0, 0, 0}, {0, 0, 0}).f_world_n;
        }
        abi::MpcRequestCpp req{};
        req.time_s = est.time_s;
        req.pos0_enu_m = {p_lead_mpc[0], p_lead_mpc[1], st.asds_active ? (std::max(0.5, h_vref) + p_tgt[2]) : std::max(0.5, h_vref)};
        req.vel0_enu_m_s = {v_lead_mpc[0], v_lead_mpc[1], std::min(est.vel_enu_m_s[2], -0.5)};
        req.mass0_kg = mass; req.dry_mass_kg = ctx.vehicle.booster_dry_mass_kg();
        req.t_min_n = t_min_1; req.t_max_n = t_max_1; req.isp_eff_s = ctx.vehicle.sea_level_isp_s;
        req.gravity_m_s2 = g_loc; req.v_touchdown_m_s = v_td_tgt; req.ground_effect_coeff = 0.06; req.z_target_m = 0.0;
        req.a_aero_now_enu_m_s2 = {(ba_xy_ff[0] + fa_fw[0]) / mass + st.land_bxy_smooth[0], (ba_xy_ff[1] + fa_fw[1]) / mass + st.land_bxy_smooth[1], (ba.f_world_n[2] + fa_fw[2]) / mass + st.land_bz_smooth};
        req.moving_deck = st.asds_active; req.v90_mode = req.v100_mode = req.v110_mode = true;
        req.high_wind_rtls = (!st.asds_active) && (std::hypot(w_15[0], w_15[1]) > 8.5 || r_xy_now > 110.0 || std::hypot(a_dist_obs[0], a_dist_obs[1]) > 0.45);
        req.a_wind_stat_xy_m_s2 = {(ba_st.f_world_n[0] + fa_st_f[0]) / mass + st.land_bxy_smooth[0], (ba_st.f_world_n[1] + fa_st_f[1]) / mass + st.land_bxy_smooth[1]};
        if ((!st.asds_active) && el_lb > 14.0) req.rtls_tf_budget_s = std::max(1.8, std::max(1.12 * t_go_kin, 29.0 - el_lb));
        if (st.asds_active) {
            const double sync_sc = smoothstep((h_vref - 25.0) / 60.0) * (1.0 - 0.20 * smoothstep((h_vref - 350.0) / 100.0));
            const double w_far = std::max({smoothstep((r_xy_now - 90.0) / 40.0), smoothstep((r_xy_now / std::max(h_vref, 30.0) - 0.28) / 0.18),
                                           smoothstep((std::hypot(a_dist_obs[0], a_dist_obs[1]) - 0.65) / 0.55) * (1.0 - smoothstep((h_vref - 140.0) / 80.0))});
            const double k_nom = (1.14 + 0.21 * w_far * smoothstep((h_vref - 28.0) / 32.0)) * (1.0 - 0.14 * smoothstep((el_lb + 1.14 * t_go_kin - 32.6) / 1.4));
            const double pos_sc = std::max(sync_sc, smoothstep((h_vref - 14.0) / 22.0));
            static constexpr std::array<double, 9> kOffs{-2.0, -1.0, -0.5, 0.0, 0.5, 1.25, 2.25, 3.5, 5.2};
            req.n_deck_probes = 9; req.wave_sync_weight = ctx.gnc_v2.asds_wave_sync_weight * sync_sc;
            for (std::size_t pi = 0; pi < 9; ++pi) {
                double tf_p = std::max(1.0, k_nom * t_go_kin + ((kOffs[pi] > 0.0) ? pos_sc : sync_sc) * kOffs[pi]);
                if (el_lb > 16.0) tf_p = std::min(tf_p, std::max(1.2, 33.2 - el_lb) + 0.35 * std::max(0.0, kOffs[pi]));
                const DeckPredictionCpp pr = predict_deck_at(ctx, est.time_s + tf_p);
                const double dec = std::exp(-tf_p / 20.0);
                req.probe_tfs_s[pi] = tf_p;
                req.probe_deck_pos_enu[pi] = {pr.pos_enu_m[0] + dp_res_xy[0] * dec, pr.pos_enu_m[1] + dp_res_xy[1] * dec, pr.pos_enu_m[2]};
                req.probe_deck_vel_enu[pi] = pr.vel_enu_m_s; req.probe_deck_normal_enu[pi] = pr.normal_enu; req.probe_deck_omega_enu[pi] = pr.omega_world_rad_s;
            }
        }
        const abi::MpcSolutionCpp sol = ctx.native_mpc.solve_online_mpc(req);
        ++st.mpc_solves; st.mpc_next_solve_s = est.time_s + 0.20;
        if (sol.feasible) {
            ++st.mpc_valid_solves; if (sol.converged) ++st.mpc_converged_solves;
            if (sol.converged || (!st.has_mpc_sol) || ((est.time_s - st.mpc_sol.plan_start_s) >= std::min(1.20, std::max(0.25, st.mpc_sol.flight_time_s - 0.25)))) {
                if (st.has_mpc_sol) { st.has_mpc_prev_sol = true; st.mpc_prev_sol = st.mpc_sol; st.mpc_blend_start_s = est.time_s; }
                st.has_mpc_sol = true; st.mpc_sol = sol;
            }
            st.mpc_max_iter = std::max(st.mpc_max_iter, sol.iterations);
            st.mpc_max_solve_ms = std::max(st.mpc_max_solve_ms, sol.solve_ms);
            ctx.last_diag.last_step_mpc_solved = true; ctx.last_diag.last_step_mpc_solve_ms = sol.solve_ms;
        }
    }

    const V12MpcRef mpc_ref = eval_mpc_ref_v12(st, est.time_s);
    const double tilt_now_deg = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
    if (st.lb_single_engine && (!st.lb_in_vertical_body) && (!is_abort) &&
        ((h_vref <= h_vb_lim) || (h_vref <= 18.0 && r_xy_now < 1.10 && v_xy_now < 0.55 && tilt_now_deg < 2.5) ||
         ((!mpc_ref.valid) && h_vref <= 22.0 && r_xy_now < 2.20 && tilt_now_deg < 3.2))) {
        st.lb_in_vertical_body = true; st.lb_vb_start_s = est.time_s;
    }

    // 6. Guidance Dispatch (VerticalBrake vs 1-eng MPC vs 3-eng/Abort)
    Vec3 f_req_w{0.0, 0.0, t_min}, dir_des{0.0, 0.0, 1.0}, target_om_b{0.0, 0.0, 0.0};
    Vec2 thrust_tilt_b{0.0, 0.0}, a_mpc_log{0.0, 0.0};
    double max_tilt_log_deg = 0.0;
    bool has_thrust_tilt = false;
    V12AttitudeOpts aopt{};
    double w_unwind = 0.0, w_ov_g = 0.0;
    const bool any_fj_lb = count_jammed_fins(st.fdir) > 0, any_eo_lb = count_failed_engines(st.fdir) > 0;

    if (st.lb_in_vertical_body && (!is_abort)) {
        const V12VbOut vb = compute_vertical_brake_v12(ctx, est, {mass, cg, g_loc, h_vref, v_td_tgt, t_min_1, t_max_1, tilt_x, tilt_y, rate_tx, rate_ty, el_lb, p_rel_xy, v_rel_xy, vz_rel, a_dist_obs, n_d, om_d_w, om_w, r_wb});
        // Fix #1d: Pure TVC survival fallback if RCS <= 1.5 kg (prevents 68 deg uncancelled gimbal tip_over!)
        f_req_w = vb.f_req_w; dir_des = vb.dir_des; has_thrust_tilt = (est.rcs_propellant_kg > 1.5);
        thrust_tilt_b = vb.thrust_tilt_b; target_om_b = vb.target_om_b;
        aopt.rate_limit_deg_s = vb.rate_limit_deg_s; aopt.fb_rate_limit_deg_s = vb.fb_rate_limit_deg_s;
        aopt.accel_limit_deg_s2 = (any_fj_lb && ba.q_pa > 800.0) ? std::min(vb.accel_limit_deg_s2, 3.2) : vb.accel_limit_deg_s2;
        aopt.accel_guard_deg_s2 = (any_fj_lb && ba.q_pa > 800.0) ? std::min(vb.accel_guard_deg_s2, 4.2) : vb.accel_guard_deg_s2;
        aopt.term_kp_w = vb.term_kp_w; aopt.kp_xy_scale = vb.kp_xy_scale; aopt.kd_xy_scale = vb.kd_xy_scale; aopt.force_passive_fins = true;
    } else {
        Vec3 u_nom{0.0, 0.0, g_loc};
        const double max_tilt_rad = [&]() noexcept {
            if (st.wave_off_divert) return deg2rad(22.0);
            if (!st.lb_single_engine) return deg2rad(lb_eng == 2 ? 6.0 : 16.0);
            const double r_err = std::max({r_xy_now, std::hypot(p_rel_xy[0] + 2.0 * v_rel_xy[0], p_rel_xy[1] + 2.0 * v_rel_xy[1]), 2.2 * v_xy_now});
            const double wt_hd = std::min(9.5, rad2deg(std::atan2(std::hypot(a_dist_obs[0], a_dist_obs[1]), std::max(g_loc, 5.0)))) * smoothstep((h_vref - 6.0) / 5.5);
            const double span = 11.5 + 7.5 * smoothstep((r_xy_now - 80.0) / 40.0) * smoothstep((h_vref - 65.0) / 50.0);
            const double base = std::max(2.0 + span * smoothstep((h_vref - 24.0) / 52.0), 2.0 + 8.5 * smoothstep((r_err - 1.4) / 4.0) * smoothstep((h_vref - (h_vb_lim - 1.0)) / 9.0));
            return deg2rad(clamp_val(base + wt_hd, 2.0, 25.0));
        }();

        if (st.wave_off_divert) {
            const Vec2 dp_wo{st.wave_off_target_xy[0] - est.pos_enu_m[0], st.wave_off_target_xy[1] - est.pos_enu_m[1]};
            const double d_wo = std::hypot(dp_wo[0], dp_wo[1]), v_wo_m = std::min(20.0, 0.60 * d_wo);
            const Vec2 v_wo_d = (d_wo > 1e-3) ? Vec2{dp_wo[0] * (v_wo_m / d_wo), dp_wo[1] * (v_wo_m / d_wo)} : Vec2{0.0, 0.0};
            Vec2 a_wo{0.95 * (v_wo_d[0] - est.vel_enu_m_s[0]), 0.95 * (v_wo_d[1] - est.vel_enu_m_s[1])};
            const double a_wo_n = std::hypot(a_wo[0], a_wo[1]), a_wo_cap = std::max(t_min / mass, g_loc) * std::sin(deg2rad(22.0));
            if (a_wo_n > a_wo_cap && a_wo_n > 1e-6) a_wo = {a_wo[0] * a_wo_cap / a_wo_n, a_wo[1] * a_wo_cap / a_wo_n};
            const double r_clr = st.asds_active ? std::max(std::abs(est.pos_enu_m[0] - p_tgt[0]) - 45.0, std::abs(est.pos_enu_m[1] - p_tgt[1]) - 26.0)
                                                : (std::hypot(est.pos_enu_m[0], est.pos_enu_m[1]) - 25.0);
            const double vz_wo = (r_clr < 18.0 && est.main_propellant_kg > 950.0)
                                     ? ((h_vref < 28.0) ? 2.8 : ((h_vref < 40.0) ? 0.3 : -1.2))
                                     : -std::max(1.8, std::min(5.5, 0.24 * h_vref));
            const double az_wo = clamp_val(1.85 * (vz_wo - est.vel_enu_m_s[2]), -3.0, a_max_1_net);
            u_nom = {a_wo[0] - a_dist_obs[0], a_wo[1] - a_dist_obs[1], clamp_val(g_loc + az_wo - a_dist_obs[2], t_min / mass, t_max / mass)};
        } else if (is_abort) {
            const double vz_ref = -std::max(v_td_tgt, std::sqrt(std::max(0.0, 15.0 * std::max(0.0, h_vref - 2.0))));
            u_nom = {clamp_val(-0.85 * v_rel_xy[0] - a_dist_obs[0], -3.0, 3.0),
                     clamp_val(-0.85 * v_rel_xy[1] - a_dist_obs[1], -3.0, 3.0),
                     clamp_val(g_loc + 2.4 * (vz_ref - vz_rel) - a_dist_obs[2], t_min / mass, t_max / mass)};
        } else if (!st.lb_single_engine) {
            const double t_go_3 = std::max(0.0, (vz_dn - v_sw_cap) / 28.0) + std::max(1.0, (v_sw_cap - v_td_tgt) / 4.0);
            const double t_al = clamp_val(st.asds_active ? (t_go_3 - 5.5) : (t_go_3 - 2.8), 4.0, 10.5);
            const double a_br3 = clamp_val((vz_dn * vz_dn - v_sw_cap * v_sw_cap) / (2.0 * std::max(h_vref - 340.0, 30.0)), t_min / mass - g_loc, (st.asds_active ? 2.85 : 3.05) * kG0);
            const double a_t3 = clamp_val(a_br3 + g_loc, t_min / mass, t_max / mass);
            const Vec2 p_ld3{p_rel_xy[0] + 1.4 * v_rel_xy[0] + 0.98 * a_t3 * std::sin(tilt_x), p_rel_xy[1] + 1.4 * v_rel_xy[1] + 0.98 * a_t3 * std::sin(tilt_y)};
            const Vec2 v_ld3{v_rel_xy[0] + 1.4 * a_t3 * std::sin(tilt_x), v_rel_xy[1] + 1.4 * a_t3 * std::sin(tilt_y)};
            Vec2 a_xy3{-6.0 * p_ld3[0] / (t_al * t_al) - 5.2 * v_ld3[0] / t_al, -6.0 * p_ld3[1] / (t_al * t_al) - 5.2 * v_ld3[1] / t_al};
            const double lim3 = (lb_eng == 2) ? 2.5 : (7.5 + 3.5 * smoothstep((r_xy_now - 120.0) / 35.0)), n3 = std::hypot(a_xy3[0], a_xy3[1]);
            if (n3 > lim3 && n3 > 1e-6) a_xy3 = {a_xy3[0] * lim3 / n3, a_xy3[1] * lim3 / n3};
            u_nom = {a_xy3[0] - a_dist_obs[0], a_xy3[1] - a_dist_obs[1], clamp_val(a_br3 + g_loc - a_dist_obs[2], t_min / mass, t_max / mass)};
        } else if (mpc_ref.valid) {
            const double z_fw = st.asds_active ? (h_vref + p_tgt[2]) : h_vref;
            const double kp_m = 0.35 + 0.95 * smoothstep((r_xy_now - 1.5) / 2.0);
            Vec2 a_xy_mpc{mpc_ref.a_ref[0] + kp_m * (mpc_ref.p_ref[0] - p_lead_mpc[0]) + 1.30 * (mpc_ref.v_ref[0] - v_lead_mpc[0]),
                          mpc_ref.a_ref[1] + kp_m * (mpc_ref.p_ref[1] - p_lead_mpc[1]) + 1.30 * (mpc_ref.v_ref[1] - v_lead_mpc[1])};
            if (h_vref < 48.0 && r_xy_now > 0.45 && r_xy_now < 14.0) {
                const double ux = -p_rel_xy[0] / r_xy_now, uy = -p_rel_xy[1] / r_xy_now;
                const double v_in = v_rel_xy[0] * ux + v_rel_xy[1] * uy, a_in = a_now_xy[0] * ux + a_now_xy[1] * uy;
                const double w_hi_ti = (!st.asds_active) ? (smoothstep((tilt_now_deg - 6.8) / 3.8) * (1.0 - smoothstep((r_xy_now - 4.35) / 0.85))) : 0.0;
                const double tau_o = 0.98 + 0.30 * smoothstep(a_in / 0.80) + 1.05 * w_hi_ti * smoothstep((a_in - 0.35) / 0.35);
                const double v_ef = v_in + tau_o * clamp_val(a_in, -1.8, 2.2);
                const double r_ef = std::max(0.0, r_xy_now - tau_o * std::max(0.0, v_in) - 0.45 * tau_o * tau_o * std::max(0.0, a_in));
                const double dv = v_ef - std::sqrt(2.0 * 0.52 * r_ef);
                const double w_o = (1.0 - smoothstep((h_vref - 32.0) / 14.0)) * (1.0 - smoothstep((r_xy_now - 8.5) / 5.0)) * smoothstep((v_ef - 0.65) / 0.35);
                if (dv > 0.0 && w_o > 1e-4) {
                    const double ac = a_xy_mpc[0] * ux + a_xy_mpc[1] * uy, cap = clamp_val(-1.65 * dv, -1.8, 0.0);
                    if (ac > cap) { a_xy_mpc[0] += w_o * (cap - ac) * ux; a_xy_mpc[1] += w_o * (cap - ac) * uy; w_ov_g = w_o * smoothstep(dv / 0.45); }
                }
            }
            if ((!st.asds_active) && h_vref > 55.0 && r_xy_now > 25.0) {
                const double ux = -p_rel_xy[0] / r_xy_now, uy = -p_rel_xy[1] / r_xy_now;
                const double v_in = v_rel_xy[0] * ux + v_rel_xy[1] * uy, a_in = a_now_xy[0] * ux + a_now_xy[1] * uy;
                if (v_in > 4.5) {
                    const double w_vm = smoothstep((v_in - 4.5) / 2.5) * smoothstep((h_vref - 55.0) / 25.0) * smoothstep((r_xy_now - 25.0) / 15.0);
                    if (h_vref > 80.0 && r_xy_now > 30.0) {
                        const double ac = a_xy_mpc[0] * ux + a_xy_mpc[1] * uy, ceil_m = 1.95 * (1.0 - smoothstep((v_in - 6.0) / 4.5));
                        if (ac > ceil_m) { const double da = w_vm * (ceil_m - ac); a_xy_mpc[0] += da * ux; a_xy_mpc[1] += da * uy; }
                    }
                    if (a_in > 0.15) {
                        const double tau_rm = 1.55 + 0.08 * std::max(0.0, tilt_now_deg - 8.0);
                        const double r_rm = std::max(0.0, r_xy_now - tau_rm * v_in - 0.45 * tau_rm * tau_rm * a_in);
                        const double dv_m = (v_in + tau_rm * a_in) - std::sqrt(2.0 * 1.25 * r_rm);
                        if (dv_m > 0.0) {
                            const double ac = a_xy_mpc[0] * ux + a_xy_mpc[1] * uy, cap_m = clamp_val(-1.10 * dv_m, -3.8, 0.0);
                            if (ac > cap_m) {
                                const double wm = w_vm * smoothstep((a_in - 0.15) / 0.50);
                                a_xy_mpc[0] += wm * (cap_m - ac) * ux; a_xy_mpc[1] += wm * (cap_m - ac) * uy;
                                w_ov_g = std::max(w_ov_g, wm * smoothstep(dv_m / 1.0));
                            }
                        }
                    }
                }
            }
            if (h_vref < 56.0 && h_vref > 10.0) {
                const Vec2 a_u{a_t_now * std::sin(clamp_val(tilt_x + 0.35 * rate_tx, -deg2rad(18.0), deg2rad(18.0))) + a_dist_obs[0],
                               a_t_now * std::sin(clamp_val(tilt_y + 0.35 * rate_ty, -deg2rad(18.0), deg2rad(18.0))) + a_dist_obs[1]};
                const double tau_r = st.asds_active ? 1.45 : 1.35, vp_thr = st.asds_active ? 0.28 : 0.18;
                for (std::size_t j = 0; j < 2; ++j) {
                    if (a_u[j] * v_rel_xy[j] < -0.15) {
                        const double vp = v_rel_xy[j] + tau_r * a_u[j], pp = p_rel_xy[j] + tau_r * v_rel_xy[j] + 0.45 * tau_r * tau_r * a_u[j];
                        if (vp * a_u[j] > vp_thr && pp * a_u[j] > -1.8) {
                            const double wr = smoothstep((std::abs(vp) - vp_thr) / 0.55) * (1.0 - smoothstep((std::abs(p_rel_xy[j]) - 4.0) / 2.5)) * (1.0 - smoothstep((h_vref - 38.0) / 18.0));
                            if (wr > 1e-4) {
                                if (a_xy_mpc[j] * a_u[j] > 0.0) a_xy_mpc[j] *= (1.0 - wr);
                                if (wr > 0.25 && a_xy_mpc[j] * a_u[j] > -0.35 * std::abs(vp)) a_xy_mpc[j] = (1.0 - wr) * a_xy_mpc[j] + wr * (-clamp_val(0.75 * vp, -1.2, 1.2));
                                w_unwind = std::max(w_unwind, wr);
                            }
                        }
                    }
                }
            }
            u_nom = {a_xy_mpc[0] - a_dist_obs[0], a_xy_mpc[1] - a_dist_obs[1],
                     mpc_ref.a_ref[2] + 0.45 * (mpc_ref.p_ref[2] - z_fw) + 1.35 * (mpc_ref.v_ref[2] - est.vel_enu_m_s[2]) - a_cor[2] - (f_ge_z + f_gv[2]) / mass};
            a_mpc_log = {a_xy_mpc[0], a_xy_mpc[1]};
        } else {
        const double a_br = (vz_dn * vz_dn - v_td_tgt * v_td_tgt) / std::max(2.0 * std::max(h_vref - 1.0, 1.0), 2.0), tgo = clamp_val(t_go_kin, 1.2, 26.0);
        u_nom = {(-5.5 * p_rel_xy[0] / (tgo * tgo) - 3.8 * v_rel_xy[0] / tgo) - a_dist_obs[0], (-5.5 * p_rel_xy[1] / (tgo * tgo) - 3.8 * v_rel_xy[1] / tgo) - a_dist_obs[1], clamp_val(g_loc + a_br - a_dist_obs[2], t_min / mass, t_max / mass)};
        }

        if (st.lb_single_engine && (!is_abort) && (!st.wave_off_divert) && h_vref > 4.0) {
            const double a_fl = st.asds_active ? std::max(0.50, std::max(0.0, t_min_1 / mass - g_loc) + 0.35) : std::max(0.70, std::max(0.0, t_min_1 / mass - g_loc) + 0.45);
            const double vz_fl = std::sqrt(v_td_tgt * v_td_tgt + 2.0 * a_fl * h_vref);
            if (vz_dn < vz_fl) u_nom[2] = std::min(u_nom[2], std::max(t_min / mass, g_loc - a_dist_obs[2] - 2.4 * (vz_fl - vz_dn)));
        }
        if (st.lb_single_engine && (!st.wave_off_divert) && vz_dn <= 0.55) u_nom[2] = t_min / mass;
        // P4-2(a): Wrong-way-tilt excess-thrust cap (0-ULP base_ddb3 for h>=60m or v_xy<=3m/s; tighter below h=60m when v_xy>3)
        if (st.lb_single_engine && (!is_abort) && (!st.wave_off_divert) && h_vref > h_vb_lim && (tilt_deg_sp > 9.0 || (h_vref < 60.0 && v_xy_now > 3.0 && tilt_deg_sp > 6.0))) {
            const double w_fast_lo = (1.0 - smoothstep((h_vref - 45.0) / 15.0)) * smoothstep((v_xy_now - 3.0) / 2.5);
            const double opp_dot = tilt_x * u_nom[0] + tilt_y * u_nom[1];
            const double a_br_o = (vz_dn * vz_dn - v_td_tgt * v_td_tgt) / std::max(2.0 * std::max(h_vref - 1.5, 1.5), 3.0);
            const double opp_th = 0.15 - 0.03 * w_fast_lo, tl_th = 9.0 - 3.0 * w_fast_lo, tl_rmp = 4.0 - 1.5 * w_fast_lo;
            const bool br_ok = (w_fast_lo > 1e-4) ? (a_br_o < (0.78 - 0.06 * w_fast_lo) * a_max_1_net) : (mpc_ref.valid && a_br_o < 0.78 * a_max_1_net);
            if (opp_dot < -opp_th && br_ok) {
                const double w_br_guard = (w_fast_lo > 1e-4) ? (1.0 - w_fast_lo * smoothstep((a_br_o / a_max_1_net - 0.62) / 0.10)) : 1.0;
                const double w_opp = smoothstep((tilt_deg_sp - tl_th) / tl_rmp) * smoothstep((-opp_dot - opp_th) / 0.35) * w_br_guard;
                const double u_z_before = u_nom[2];
                const double u_z_cap = std::max(g_loc + a_br_o - a_dist_obs[2] + (1.20 - 0.15 * w_fast_lo), t_min / mass);
                u_nom[2] = std::min(u_nom[2], (1.0 - w_opp) * u_nom[2] + w_opp * u_z_cap);
                const double w_unw_gate = 1.0 - w_fast_lo * (1.0 - std::max(smoothstep((tilt_deg_sp - 8.5) / 2.0), smoothstep((u_z_before - u_z_cap - 2.0) / 2.5)));
                w_unwind = std::max(w_unwind, w_opp * w_unw_gate);
            }
        }
        u_nom[2] = clamp_val(u_nom[2], t_min / mass, t_max / mass);
        const double uxy_pre_n = std::hypot(u_nom[0], u_nom[1]), uxy_pre_cap = u_nom[2] * std::tan(max_tilt_rad);
        if (uxy_pre_n > uxy_pre_cap && uxy_pre_n > 1e-6) { u_nom[0] *= uxy_pre_cap / uxy_pre_n; u_nom[1] *= uxy_pre_cap / uxy_pre_n; }
        Vec3 u_final = u_nom;
        if (st.lb_single_engine && (!is_abort) && (!st.wave_off_divert)) {
            const double tau_cbf = 0.65 * tau_lead * smoothstep((h_vref - 14.0) / 6.0);
            CbfFilterInputCpp ci{};
            ci.u_des_enu = ci.u_nominal_enu = u_nom; ci.h_rel_m = h_vref; ci.vz_rel_m_s = vz_rel; ci.a_aero_enu = a_dist_obs; ci.deck_normal_enu = n_d;
            ci.p_rel_xy = {p_rel_xy[0] + v_rel_xy[0] * tau_cbf + 0.45 * a_now_xy[0] * tau_cbf * tau_cbf, p_rel_xy[1] + v_rel_xy[1] * tau_cbf + 0.45 * a_now_xy[1] * tau_cbf * tau_cbf};
            ci.v_rel_xy = {v_rel_xy[0] + a_now_xy[0] * tau_cbf, v_rel_xy[1] + a_now_xy[1] * tau_cbf};
            ci.gravity_m_s2 = g_loc; ci.a_min_m_s2 = (t_min_1 * 0.90) / mass; ci.a_max_m_s2 = t_max_1 / mass;
            ci.max_tilt_rad = max_tilt_rad; ci.v_td_target_m_s = v_td_tgt; ci.pad_safe_radius_m = st.asds_active ? 2.0 : 1.8;
            ci.dt_s = ctx.settings.control_dt_s; ci.asds_mode = st.asds_active; ci.has_prev_u = st.has_prev_u_land;
            ci.prev_u_enu = st.prev_u_land; ci.prev_theta_dot_rad_s = st.prev_theta_dot;
            ci.max_tilt_rate_rad_s = deg2rad(28.0); ci.max_tilt_accel_rad_s2 = deg2rad(20.0);
            ci.use_v60_cbf_hardening = ci.has_body_attitude = ci.use_v100_dop_cbf = true;
            ci.body_tilt_xy_rad = {tilt_x, tilt_y}; ci.body_tilt_rate_xy_rad_s = {rate_tx, rate_ty};
            const auto co = CbfSafetyFilter3DCpp::filter(ci);
            u_final = co.u_safe_enu; st.has_prev_u_land = true; st.prev_theta_dot = co.next_theta_dot_rad_s;
        }

        const int mode_id = (!st.lb_single_engine) ? 1 : (mpc_ref.valid ? 2 : 3);
        if (st.prev_land_mode != 0 && mode_id != st.prev_land_mode) { st.mode_blend_start_s = est.time_s; st.mode_blend_u0 = st.prev_u_land; }
        const double el_mb = est.time_s - st.mode_blend_start_s;
        if (el_mb >= 0.0 && el_mb < 0.35 && st.prev_land_mode != 0) {
            const double w = smoothstep(el_mb / 0.35), ow = 1.0 - w;
            u_final = {ow * st.mode_blend_u0[0] + w * u_final[0], ow * st.mode_blend_u0[1] + w * u_final[1], ow * st.mode_blend_u0[2] + w * u_final[2]};
        }
        st.prev_land_mode = mode_id; st.prev_u_land = u_final;

        f_req_w = {mass * u_final[0], mass * u_final[1], std::max(t_min * 0.90, mass * u_final[2])};
        const double f_xy = std::hypot(f_req_w[0], f_req_w[1]), f_xy_cap = f_req_w[2] * std::tan(max_tilt_rad);
        if (f_xy > f_xy_cap && f_xy > 1e-6) { f_req_w[0] *= f_xy_cap / f_xy; f_req_w[1] *= f_xy_cap / f_xy; }

        // Static aero-torque gimbal-trim subtraction (exact match to fsw_guidance: throttle_for_base_drag=0.0!)
        max_tilt_log_deg = rad2deg(max_tilt_rad);
        const Mat3 r_dir = coords::quat_to_rotmat(coords::pointing_dir_to_quat_wxyz(f_req_w));
        const auto ba_dir = forces::compute_body_aero_3d_precomp(atm, w_fc, est.vel_enu_m_s, r_dir, {0, 0, 0}, cg,
                                                                 ctx.force_params, 1.0, false, {0, 0, 0}, 1.0, 0.0, {0, 0, 0}, 0.0);
        const double denom_gd = std::max(std::max(cg - ctx.vehicle.nozzle_station_m, 1.0) * std::max(norm3(f_req_w), t_min), 1.0);
        const double lim_gd = 0.85 * std::sin(deg2rad(ctx.vehicle.gimbal_limit_deg));
        const double g_trim_x = std::asin(clamp_val(ba_dir.tau_body_nm[1] / denom_gd, -lim_gd, lim_gd));
        const double g_trim_y = std::asin(clamp_val(-ba_dir.tau_body_nm[0] / denom_gd, -lim_gd, lim_gd));
        const Vec3 t_u = f_req_w * (1.0 / std::max(norm3(f_req_w), 1.0));
        double tx_b = std::atan2(t_u[0], std::max(t_u[2], 0.1)) - g_trim_x, ty_b = std::atan2(t_u[1], std::max(t_u[2], 0.1)) - g_trim_y;
        const double bt_m = std::hypot(tx_b, ty_b);
        if (bt_m > max_tilt_rad && bt_m > 1e-12) { tx_b *= max_tilt_rad / bt_m; ty_b *= max_tilt_rad / bt_m; }
        dir_des = {std::sin(tx_b), std::sin(ty_b) * std::cos(tx_b), std::cos(tx_b) * std::cos(ty_b)};

        const double lit_thr = 0.5 * lo1, va = norm3(v_air);
        const Vec3 d_ret = (va > 5.0) ? (v_air * (-1.0 / va)) : Vec3{0.0, 0.0, 1.0};
        if (est.engine_throttle < lit_thr) dir_des = d_ret;
        else if (el_lb < 0.90) { const double bi = smoothstep((el_lb - 0.35) / 0.55); dir_des = d_ret * (1.0 - bi) + dir_des * bi; }

        // Wave 2 Phase-Matched Crisp 1-engine attitude loop (kp=0.72, kd=1.83, acc=3.55 -> exact tau_eff ~ 2.17 s!)
        double acc_l = 0.85 + 1.95 * smoothstep((el_lb - 0.42) / 0.55) * smoothstep((est.engine_throttle - lit_thr) / 0.030) + std::max(1.80 * w_unwind, 2.00 * w_ov_g);
        if (crisp_1e && el_lb > 1.2) {
            acc_l = std::max(acc_l, 3.55 + std::max(1.45 * w_unwind, 1.50 * w_ov_g));
            aopt.rate_limit_deg_s = st.asds_active ? (7.2 + 2.6 * smoothstep((h_vref - 75.0) / 55.0) + 1.5 * w_ov_g) : (7.6 + 2.2 * smoothstep((h_vref - 65.0) / 55.0) + 1.5 * std::max(w_ov_g, w_unwind));
            aopt.term_kp_w = std::max({0.55, w_unwind, w_ov_g});
            aopt.kd_xy_scale = 1.06;
        } else {
            if (st.asds_active) acc_l = std::min(acc_l, 2.35 + 2.40 * w_unwind + 0.40 * w_ov_g);
            aopt.rate_limit_deg_s = (st.asds_active && st.lb_single_engine) ? (4.8 + 4.2 * smoothstep((h_vref - 95.0) / 55.0) + 1.8 * w_ov_g) : 9.0;
            aopt.term_kp_w = std::max(w_unwind, w_ov_g);
        }
        if (any_fj_lb && (ba.q_pa > 800.0 || (!st.lb_single_engine))) acc_l = std::min(acc_l, 3.20);
        aopt.accel_limit_deg_s2 = acc_l; aopt.accel_guard_deg_s2 = (any_fj_lb && (ba.q_pa > 800.0 || (!st.lb_single_engine))) ? std::min(acc_l + 0.8, 4.2) : (acc_l + 0.8);
        const bool fin_ho = (!st.lb_single_engine) && (el_lb < 8.0) && ((est.engine_throttle < 0.215) || (el_lb < 0.65));
        const bool fin_1e = st.lb_single_engine && (h_vref > 1'200.0);
        aopt.allow_fins = (fin_ho || fin_1e || (any_fj_lb && (!st.lb_single_engine) && ba.q_pa > 2'500.0)) && (est.fin_extension >= 0.05);
        aopt.force_passive_fins = st.lb_single_engine && (h_vref < 35.0);
        const double rcs_db_raw = ((!st.asds_active) && (ba.q_pa > 3'500.0) && (fin_ho || el_lb < 0.65) && (el_lb < 0.85)) ? 25'000.0 : (fin_ho ? 5'000.0 : 0.0);
        st.land_rcs_db_filt = (rcs_db_raw > st.land_rcs_db_filt) ? rcs_db_raw : (st.land_rcs_db_filt + (1.0 - std::exp(-ctx.settings.control_dt_s / 0.14)) * (rcs_db_raw - st.land_rcs_db_filt));
        if (st.land_rcs_db_filt < 25.0) st.land_rcs_db_filt = 0.0;
        aopt.rcs_deadband_nm = st.land_rcs_db_filt;
        if ((!is_abort) && (!any_eo_lb)) aopt.gimbal_soft_limit_rad = deg2rad(st.asds_active ? (crisp_1e ? 6.2 : 5.2) : 7.5);
    }

    double thr = throttle_for_thrust_v12(ctx.vehicle, norm3(f_req_w), p_pa, lb_eng);
    int cmd_eng = lb_eng;
    // Fast-spool 3-engine ignition kick (gives 2.5x TVC authority during high-q ignition!)
    if ((!st.lb_single_engine) && (!st.lb_in_vertical_body) && (!any_eo_lb) && lb_eng == 3 && el_lb < 0.45 && est.engine_throttle < (st.asds_active ? 0.180 : 0.210)) {
        const double full_t = ctx.vehicle.sea_level_thrust_n + ctx.vehicle.nozzle_exit_area_m2 * (101'325.0 - p_pa);
        const double kick_f = std::max(0.0, 4.05 * mass * kG0 - norm3(ba.f_world_n + fa_fw));
        thr = std::max(thr, ctx.vehicle.quantize_throttle(std::min(st.asds_active ? 0.34 : 0.33, kick_f / std::max(full_t, 1.0)), 3));
    }
    if (st.lb_single_engine && (!st.lb_in_vertical_body) && est.engine_throttle > 0.02 && lb_eng == 1) {
        const double w_gim = smoothstep((rad2deg(std::hypot(est.gimbal_rad[0], est.gimbal_rad[1])) - 0.35) / 0.75);
        const double max_up = 0.0068 + (1.0 - w_gim) * 0.025;
        if (thr > est.engine_throttle + max_up) thr = ctx.vehicle.quantize_throttle(std::max(lo1, est.engine_throttle + max_up), 1);
    }
    bool meco3 = (!st.wave_off_divert) && (st.asds_active ? (st.lb_single_engine && h_vref <= 0.15 && vz_rel >= 0.20) : (st.lb_single_engine && h_vref <= 0.25 && est.vel_enu_m_s[2] >= 0.05));
    if (meco3 && est.has_radar_foot_height && est.radar_foot_height_m > 0.15) meco3 = false;
    if (meco3) { thr = 0.0; cmd_eng = 0; has_thrust_tilt = false; }

    const double roll_err_lb = std::abs(rad2deg(coords::roll_angle_az_rad(est.quat_wxyz, ctx.gnc_v2.launch_azimuth_deg)));
    aopt.roll_rate_limit_deg_s = st.lb_in_vertical_body ? std::min(7.5, aopt.rate_limit_deg_s) : 7.5;
    aopt.roll_accel_limit_deg_s2 = (el_lb < 0.65 && ba.q_pa > 4'000.0) ? 1.5 : (st.asds_active ? (2.4 + 2.0 * smoothstep((roll_err_lb - 1.5) / 1.5)) : 4.5);
    aopt.has_thrust_tilt = has_thrust_tilt; aopt.thrust_tilt_body_xy = thrust_tilt_b; aopt.use_xy_torque_bias = (!st.has_se_started) || ((est.time_s - st.se_started_s) > 0.05) || (std::hypot(est.torque_bias_body_nm[0], est.torque_bias_body_nm[1]) <= 25'000.0);  // 50ms soft FF pause (>25kNm) vs hard MEKF reset (>70kNm)
    aopt.target_omega_body_rad_s = target_om_b; aopt.has_engine_mask_7 = (cmd_eng > 0); aopt.engine_mask_7 = lb_mask;
    const auto att = attitude_allocate_v12(ctx, est, dir_des, thr, aopt);

    const double dd_n = std::max(norm3(dir_des), 1e-9);
    ctx.last_diag.lb_tcmd_x_deg = rad2deg(std::atan2(dir_des[0] / dd_n, std::max(dir_des[2] / dd_n, 0.1)));
    ctx.last_diag.lb_tcmd_y_deg = rad2deg(std::atan2(dir_des[1] / dd_n, std::max(dir_des[2] / dd_n, 0.1)));
    ctx.last_diag.lb_max_tilt_deg = max_tilt_log_deg;
    ctx.last_diag.lb_a_mpc_x = a_mpc_log[0]; ctx.last_diag.lb_a_mpc_y = a_mpc_log[1];
    ctx.last_diag.lb_a_aero_x = a_dist_obs[0]; ctx.last_diag.lb_a_aero_y = a_dist_obs[1];
    ctx.last_diag.vertical_body = st.lb_in_vertical_body; ctx.last_diag.mpc_solves = st.mpc_solves;
    ctx.last_diag.mpc_valid_solves = st.mpc_valid_solves; ctx.last_diag.mpc_converged_solves = st.mpc_converged_solves;
    ctx.last_diag.mpc_max_iter = st.mpc_max_iter; ctx.last_diag.socp_solver_used = (st.mpc_valid_solves > 0);
    ctx.last_diag.socp_solve_ms = st.mpc_max_solve_ms;

    abi::ActuatorCommand3DCpp cmd{};
    cmd.throttle_cmd = thr; cmd.active_engines = cmd_eng; cmd.gimbal_rad = att.gimbal_rad;
    cmd.rcs_torque_nm = att.rcs_torque_nm; cmd.fin_deflection_rad = att.fin_deflection_rad;
    cmd.deploy_fins = true; cmd.deploy_gear = st.lb_gear_latched; cmd.phase = abi::PhaseId::LandingBurn;
    cmd.has_engine_mask_7 = (cmd_eng > 0); cmd.engine_mask_7 = lb_mask;
    cmd.has_engine_throttles_7 = att.has_engine_throttles_7; cmd.engine_throttles_7 = att.engine_throttles_7;
    cmd.mission_mode = st.fdir.mission_mode; cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

}  // namespace dm100::fsw::v12
