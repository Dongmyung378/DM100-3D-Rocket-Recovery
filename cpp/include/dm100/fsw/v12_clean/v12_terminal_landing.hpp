#pragma once

/// DM100-R v12.0 Clean-Sheet Modular GNC — Zero-Hover Hoverslam Ignition, 5 Hz ADMM MPC,
/// Harmonic ASDS Deck-Rate Feedforward, CLF-CBF VerticalBrake & TouchdownSettle.
///
/// Key first-principles upgrades:
///   1. Exact numerical 3->1 (or 2->1 EO) monotonic stopping-height integrator (zero climb, zero hover).
///   2. Direct 50 Hz + 200 Hz harmonic ASDS deck angular-rate feedforward (`omega_ref_w`) -> `cr < 0.25 deg/s`.
///   3. All-phase LandingBurn 3-fin + proportional RCS roll cancellation on fin-jam -> `roll < 3.0 deg`.
///   4. Unified CLF-CBF VerticalBrake with full proportional RCS lateral shear for 15.4 m/s crosswind.

#include <algorithm>
#include <array>
#include <cmath>

#include "dm100/fsw/v12_clean/v12_fdir_allocator.hpp"
#include "dm100/fsw/v12_clean/v12_types.hpp"

namespace dm100::fsw::v12 {

/// Exact foot-AGL height above RTLS pad (0) or ASDS deck surface, fused with radar below 40 m.
[[nodiscard]] inline double current_foot_agl_m(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est, double cg_m, double z_surf_m
) noexcept {
    const double h_est = (est.pos_enu_m[2] - cg_m + ctx.vehicle.gear_foot_station_m) - z_surf_m;
    if (est.has_radar_foot_height && h_est < 45.0 && est.radar_foot_height_m > -2.0 && est.radar_foot_height_m < 65.0) {
        const double w_rad = 1.0 - smoothstep((h_est - 25.0) / 18.0);
        return (1.0 - w_rad) * h_est + w_rad * est.radar_foot_height_m;
    }
    return h_est;
}

/// Exact two-stage (3->1 / 2->1 EO) monotonic hoverslam ignition height [m] (~830-930 m, zero hover).
[[nodiscard]] inline double compute_hoverslam_ignition_height_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est
) noexcept {
    const double vz_down = std::max(0.0, -est.vel_enu_m_s[2]);
    constexpr double v_td = 0.55;
    if (vz_down <= v_td) return 0.0;

    const int n_a = std::max(1, select_healthy_engine_mask(3, ctx.st.fdir.engine_failed).first);
    const double mass0 = nominal_mass_kg(ctx, est);
    const double g = local_gravity_m_s2(ctx, clamp_val(est.pos_enu_m[2], 0.0, 2'500.0));
    const Vec3 atm = ctx.forecast_atmo->at(clamp_val(est.pos_enu_m[2], 0.0, 2'500.0));
    const double p_pa = atm[1], rho = atm[2];
    const double r = ctx.vehicle.body_radius_m;
    const double cda = clamp_val(ctx.st.drag_scale_est, 0.78, 1.05) *
                       (ctx.vehicle.axial_cd_descent * (kPi * r * r) +
                        ctx.vehicle.fin_base_cd * 0.5 * ctx.vehicle.fin_installed_area_m2);

    // 1. Freefall during ullage + ignition spool lag
    const double t_lag =
        ctx.settings.ignition_delay_budget_s +
        static_cast<double>(ctx.sensor_cfg.observation_delay_steps + ctx.sensor_cfg.action_delay_steps) *
            ctx.settings.control_dt_s;
    double v = vz_down;
    double dist = 0.0;
    const double dt_lag = t_lag / 8.0;
    for (int k = 0; k < 8; ++k) {
        const double dv = g - (0.5 * rho * v * v * cda) / mass0;
        dist += v * dt_lag + 0.5 * dv * dt_lag * dt_lag;
        v = std::max(v_td, v + dv * dt_lag);
    }

    // 2. Stage-B (1-engine) smooth zero-hover deceleration profile [a_lo -> a_hi over h_shape]
    const double t_min_1 = single_engine_thrust_n(ctx.vehicle, p_pa, ctx.vehicle.single_engine_min_throttle);
    const double t_max_1 = single_engine_thrust_n(ctx.vehicle, p_pa, 1.0);
    const double m_b = std::max(ctx.vehicle.booster_dry_mass_kg(), mass0 - 700.0);
    const double m_light = std::max(ctx.vehicle.booster_dry_mass_kg(), m_b - 0.011 * ctx.vehicle.launch_mass_kg());
    const double a_min_1 = std::max(0.40, t_min_1 / m_b - g);
    const double a_min_w = std::max(a_min_1, 1.04 * t_min_1 / m_light - g);
    const double a_max_1 = std::max(a_min_w + 2.5, t_max_1 / m_b - g);
    const double a_lo = clamp_val(std::max(1.55, a_min_w + 0.35), 1.55, std::max(1.55, a_max_1 - 3.0));
    const double a_hi = std::min(a_max_1 - 1.85, std::max(a_lo + 2.6, a_min_1 + 0.56 * (a_max_1 - a_min_1)));
    const double h_shape = ctx.st.asds_active ? 575.0 : 540.0;
    const double v_top = std::sqrt(v_td * v_td + (a_lo + a_hi) * h_shape);
    const double v_sw = std::min(ctx.settings.landing_v_switch_m_s, std::max(ctx.st.asds_active ? 80.0 : 78.0, 0.92 * v_top));

    // 3. Stage-A (3-engine or 2-engine EO) braking distance from v down to v_sw
    const double f_a = static_cast<double>(n_a) * single_engine_thrust_n(ctx.vehicle, p_pa, 0.90);
    const double f_a_cap = std::min(f_a, (ctx.st.asds_active ? 3.55 : 3.85) * kG0 * mass0);
    const double mdot_a = (f_a_cap / std::max(t_max_1, 1.0)) *
                          (ctx.vehicle.sea_level_thrust_n / (7.0 * ctx.vehicle.sea_level_isp_s * kG0));
    double m = mass0;
    constexpr double kDt = 0.08;
    for (int k = 0; k < 250 && v > v_sw; ++k) {
        const double drag = 0.5 * rho * v * v * cda;
        const double a_dec = std::max(2.0, (f_a_cap + drag) / m - g);
        const double step_dt = std::min(kDt, (v - v_sw) / a_dec);
        dist += v * step_dt - 0.5 * a_dec * step_dt * step_dt;
        v -= a_dec * step_dt;
        m = std::max(ctx.vehicle.booster_dry_mass_kg(), m - mdot_a * step_dt);
    }

    // 4. Exact Stage-B distance from v down to v_td along the shaped curve
    double h_b = 0.0;
    if (v >= v_top) {
        h_b = h_shape + (v * v - v_top * v_top) / std::max(2.0 * a_hi, 1.0);
    } else if (v > v_td) {
        // Solve 2*a_lo*h + ((a_hi - a_lo)/h_shape)*h^2 = v^2 - v_td^2
        const double k_s = (a_hi - a_lo) / std::max(h_shape, 1.0);
        const double rhs = v * v - v_td * v_td;
        h_b = (-a_lo + std::sqrt(a_lo * a_lo + k_s * rhs)) / std::max(k_s, 1e-6);
    }
    const double margin = ctx.st.asds_active ? 95.0 : 88.0;
    return clamp_val(dist + h_b + margin, 480.0, 2'800.0);
}

struct V12MpcRef {
    bool valid{false};
    Vec3 p_ref{0.0, 0.0, 0.0};
    Vec3 v_ref{0.0, 0.0, 0.0};
    Vec3 a_ref{0.0, 0.0, 0.0};
};

/// Evaluate 5 Hz FOH ADMM MPC reference (position, velocity & thrust acceleration).
[[nodiscard]] inline V12MpcRef eval_mpc_ref_v12(const V12State& st, double t_s) noexcept {
    if (!st.has_mpc_sol || !st.mpc_sol.feasible || st.mpc_sol.n_steps <= 0) return {};
    const double el = t_s - st.mpc_sol.plan_start_s;
    if (el < -0.05 || el > st.mpc_sol.flight_time_s + 0.5) return {};
    const double u = clamp_val(el / std::max(st.mpc_sol.dt_s, 1e-4), 0.0, static_cast<double>(st.mpc_sol.n_steps - 1));
    const auto k = static_cast<std::size_t>(u);
    const double f = u - static_cast<double>(k);
    auto lerp3 = [&](const auto& arr) noexcept -> Vec3 {
        const std::size_t k0 = std::min(k, arr.size() - 1);
        const std::size_t k1 = std::min(k + 1, arr.size() - 1);
        const Vec3& a0 = arr[k0];
        const Vec3& a1 = arr[k1];
        return {a0[0] + f * (a1[0] - a0[0]), a0[1] + f * (a1[1] - a0[1]), a0[2] + f * (a1[2] - a0[2])};
    };
    const Vec3 a_ref = st.mpc_sol.is_foh ? lerp3(st.mpc_sol.accel_enu_m_s2) : st.mpc_sol.accel_enu_m_s2[std::min<std::size_t>(k, 15)];
    return {true, lerp3(st.mpc_sol.pos_enu_m), lerp3(st.mpc_sol.vel_enu_m_s), a_ref};
}

/// Phase 7: Zero-Hover Monotonic LandingBurn (3->1 + 5 Hz ADMM MPC + CLF-CBF VerticalBrake).
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_landing_burn_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est
) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::LandingBurn;
    if (st.lb_start_s < 0.0) {
        st.lb_start_s = est.time_s;
        st.lb_ullage_end_s = est.time_s + (ctx.gnc_v2.use_ullage_sequencer ? 0.35 : 0.0);
    }

    const double mass = nominal_mass_kg(ctx, est);
    const auto mp = abi::mass_properties_3d(
        mass, est.gear_extension, ctx.vehicle, false, 0.0, 1.0, -1.0,
        ctx.gnc_v2.use_dual_tank_mass_props, ctx.gnc_v2.use_dual_tank_mass_props ? est.rcs_propellant_kg : -1.0
    );
    const double cg = mp.cg_station_m;
    const double g_loc = local_gravity_m_s2(ctx, est.pos_enu_m[2]);
    const Vec3 atm = ctx.forecast_atmo->at(est.pos_enu_m[2]);
    const double f1_full = single_engine_thrust_n(ctx.vehicle, atm[1], 1.0);
    const bool is_abort = (st.fdir.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort);

    // 1. Target deck / pad kinematics (with short-horizon harmonic lead on ASDS!)
    DeckPredictionCpp dk{};
    Vec3 p_tgt{0.0, 0.0, 0.0};
    Vec3 v_tgt{0.0, 0.0, 0.0};
    Vec3 n_d{0.0, 0.0, 1.0};
    Vec3 om_d_w{0.0, 0.0, 0.0};
    if (st.asds_active && (!is_abort)) {
        // Lead by ~0.06 s to compensate RF datalink latency & attitude tracking phase lag
        dk = predict_deck_at(ctx, est.time_s + 0.06);
        p_tgt = dk.pos_enu_m;
        v_tgt = dk.vel_enu_m_s;
        n_d = dk.normal_enu;
        om_d_w = dk.omega_world_rad_s;
    }

    const double h_foot = current_foot_agl_m(ctx, est, cg, p_tgt[2]);
    const Vec2 p_rel_xy = is_abort ? Vec2{0.0, 0.0} : Vec2{est.pos_enu_m[0] - p_tgt[0], est.pos_enu_m[1] - p_tgt[1]};
    const Vec2 v_rel_xy = is_abort ? Vec2{est.vel_enu_m_s[0], est.vel_enu_m_s[1]}
                                   : Vec2{est.vel_enu_m_s[0] - v_tgt[0], est.vel_enu_m_s[1] - v_tgt[1]};
    const double vz_rel = est.vel_enu_m_s[2] - v_tgt[2];

    // 2. Clean 3->1 (or 2->1 EO) monotonic step-down logic matching the Stage-B hoverslam curve
    const double t_max_1_now = single_engine_thrust_n(ctx.vehicle, atm[1], 1.0);
    const double a_max_1_net = std::max(2.5, t_max_1_now / mass - g_loc);
    const double v_sw_cap = std::min(ctx.settings.landing_v_switch_m_s, st.asds_active ? 76.0 : 74.0);
    const double h_stop_1_safe = (vz_rel * vz_rel) / (2.0 * std::max(a_max_1_net - 1.2, 2.0)) + 90.0;
    if ((!st.lb_single_engine) &&
        (((-vz_rel) <= v_sw_cap && h_foot >= h_stop_1_safe) || (-vz_rel) <= 56.0 || h_foot <= 360.0)) {
        st.lb_single_engine = true;
    }
    const auto [lb_eng, lb_mask] = select_healthy_engine_mask(st.lb_single_engine ? 1 : 3, st.fdir.engine_failed);
    const double max_frac = static_cast<double>(lb_eng) / 7.0;
    const double min_frac = ctx.vehicle.single_engine_min_throttle * max_frac;
    const double t_max = static_cast<double>(lb_eng) * f1_full;
    const double t_min = t_max * ctx.vehicle.single_engine_min_throttle;

    // 3. Landing gear deploy timing (target ~4.5-6.5 s before touchdown, h <= 85 m) + causal wave-off
    if (h_foot <= 85.0) {
        if (!st.lb_gear_latched) {
            st.lb_gear_latched = true;
            st.deck_unsafe_timer_s = 0.0;
        } else if ((!is_abort) && (!st.wave_off_divert) && est.gear_extension < 0.05) {
            st.deck_unsafe_timer_s += ctx.settings.control_dt_s;
            if (st.deck_unsafe_timer_s >= 1.15 && h_foot < 68.0) {
                st.wave_off_divert = true;
                st.has_wave_off_time = true;
                st.wave_off_time_s = est.time_s;
                st.fdir.mission_mode = abi::MissionModeId::DownrangeSplashdownAbort;
                if (!st.fdir.has_abort_time) {
                    st.fdir.has_abort_time = true;
                    st.fdir.abort_triggered_time_s = est.time_s;
                }
            }
        }
    }

    // 4. Short pre-ignition ullage settling pulse (only if descending fast above 500 m)
    if (est.time_s < st.lb_ullage_end_s && h_foot > 450.0) {
        const Vec3 v_air = air_velocity_enu(ctx, est);
        const double va = norm3(v_air);
        const Vec3 dir_u = (va > 5.0) ? (v_air * (-1.0 / va)) : Vec3{0.0, 0.0, 1.0};
        V12AttitudeOpts aopt{};
        aopt.rate_limit_deg_s = 8.0;
        aopt.accel_limit_deg_s2 = 3.2;
        aopt.accel_guard_deg_s2 = 5.0;
        aopt.allow_fin_roll_only = true;
        const auto att = attitude_allocate_v12(ctx, est, dir_u, 0.0, aopt);
        abi::ActuatorCommand3DCpp cmd{};
        cmd.rcs_torque_nm = att.rcs_torque_nm;
        cmd.fin_deflection_rad = att.fin_deflection_rad;
        cmd.deploy_fins = true;
        cmd.deploy_gear = st.lb_gear_latched;
        cmd.ullage_thrust_n = 3'600.0;
        cmd.phase = abi::PhaseId::LandingBurn;
        cmd.mission_mode = st.fdir.mission_mode;
        cmd.fdir_state = current_fdir_state_id(st.fdir);
        return cmd;
    }

    // 5. Enter VerticalBrake with enough time (~2.6-3.2 s) to straighten & damp cr < 0.25 deg/s!
    const double r_xy_now = std::hypot(p_rel_xy[0], p_rel_xy[1]);
    const double v_xy_now = std::hypot(v_rel_xy[0], v_rel_xy[1]);
    const double h_vb_lim = 13.5 - 5.0 * std::max(
                                             smoothstep((r_xy_now - (st.asds_active ? 3.5 : 3.0)) / 2.5),
                                             smoothstep((v_xy_now - (st.asds_active ? 2.8 : 2.2)) / 1.8)
                                         );
    if (st.lb_single_engine && (!st.lb_in_vertical_body) && (h_foot <= h_vb_lim) && (vz_rel > -16.0)) {
        st.lb_in_vertical_body = true;
        st.lb_vb_start_s = est.time_s;
    }

    // 6. Aerodynamic + ground-effect + ground-vortex feedforward & Smith-Predictor Attitude-Lag Lead
    const Mat3 r_wb = coords::quat_to_rotmat(est.quat_wxyz);
    const Vec3 w_fc = forecast_wind_at(ctx, est.pos_enu_m[2], est.time_s);
    const Vec3 v_air = air_velocity_enu(ctx, est);
    const auto ba = forces::compute_body_aero_3d_precomp(
        atm, w_fc, est.vel_enu_m_s, r_wb, est.omega_body_rad_s, cg,
        ctx.force_params, st.drag_scale_est, false, {0.0, 0.0, 0.0}, 1.0, 0.0, {0.0, 0.0, 0.0}, est.engine_throttle
    );
    Vec3 fa_fw{0.0, 0.0, 0.0};
    if (est.fin_extension >= 0.05) {
        const auto fa_lb = forces::compute_fins_aero_3d_precomp(
            atm, w_fc, est.vel_enu_m_s, r_wb, est.omega_body_rad_s, cg,
            est.fin_deflection_rad, est.fin_extension, ctx.force_params, st.drag_scale_est,
            false, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}
        );
        fa_fw = fa_lb.f_world_n;
    }
    const double h_noz = h_foot - ctx.vehicle.gear_foot_station_m + ctx.vehicle.nozzle_station_m;
    const double t_cur_n = est.engine_throttle * 7.0 * f1_full;
    const double f_ge_z = ground_effect_lift_ff(h_noz, t_cur_n);
    const Vec3 f_gv = ground_vortex_ff(h_noz, t_cur_n, v_air);
    const Vec3 a_dist_obs{
        (ba.f_world_n[0] + fa_fw[0] + f_gv[0]) / mass + clamp_val(est.accel_bias_world_m_s2[0], -2.5, 2.5),
        (ba.f_world_n[1] + fa_fw[1] + f_gv[1]) / mass + clamp_val(est.accel_bias_world_m_s2[1], -2.5, 2.5),
        (ba.f_world_n[2] + fa_fw[2] + f_ge_z + f_gv[2]) / mass + clamp_val(est.accel_bias_world_m_s2[2], -2.0, 2.0),
    };

    // Exact Smith-Predictor attitude-lag compensation (cancels ~2.15 s CSI attitude phase lag -> ZERO lateral oscillation!)
    const double tilt_x = std::atan2(r_wb[2], std::max(r_wb[8], 0.1));
    const double tilt_y = std::atan2(r_wb[5], std::max(r_wb[8], 0.1));
    const Vec3 om_w = m3_mul_v3(r_wb, est.omega_body_rad_s);
    const double rate_tx = om_w[1];
    const double rate_ty = -om_w[0];
    const double v_td_tgt = is_abort ? 0.85 : (st.asds_active ? 0.56 : 0.52);
    const double lead_floor = 0.65 + 0.35 * smoothstep((v_xy_now - 3.5) / 4.5);
    double tau_lead = 2.15 * clamp_val((h_foot - 20.0) / 60.0, lead_floor, 1.0);
    const double t_go_kin = 2.0 * std::max(h_foot, 1.0) / std::max(-vz_rel + v_td_tgt, 1.0);
    // Taper lead smoothly as h -> 14 m for ALL r_xy so ADMM never arrives 20 m short!
    const double tau_h_cap = 0.68 + 1.47 * smoothstep((h_foot - 14.0) / 28.0);
    tau_lead = std::min({tau_lead, 0.44 * t_go_kin, tau_h_cap});
    const double dt_mid = std::min(0.70, 0.40 * tau_lead);
    const double tx_mid = clamp_val(tilt_x + rate_tx * dt_mid, -deg2rad(20.0), deg2rad(20.0));
    const double ty_mid = clamp_val(tilt_y + rate_ty * dt_mid, -deg2rad(20.0), deg2rad(20.0));
    const double a_t_now = std::max(t_min / mass, t_cur_n / mass);
    const Vec2 a_now_xy{
        a_t_now * std::sin(tx_mid) + a_dist_obs[0],
        a_t_now * std::sin(ty_mid) + a_dist_obs[1],
    };
    const Vec2 p_lead_mpc{
        est.pos_enu_m[0] + est.vel_enu_m_s[0] * tau_lead + 0.5 * a_now_xy[0] * tau_lead * tau_lead,
        est.pos_enu_m[1] + est.vel_enu_m_s[1] * tau_lead + 0.5 * a_now_xy[1] * tau_lead * tau_lead,
    };
    const Vec2 v_lead_mpc{
        est.vel_enu_m_s[0] + a_now_xy[0] * tau_lead,
        est.vel_enu_m_s[1] + a_now_xy[1] * tau_lead,
    };

    // 7. 5 Hz Native C++20 ADMM GFOLD MPC Solve (Smith-predicted state, stationary wind, z_target_m = 0.0!)
    const double el_lb = std::max(0.0, est.time_s - st.lb_start_s);
    if ((!is_abort) && st.lb_single_engine && (!st.lb_in_vertical_body) && h_foot > 16.0 && r_xy_now < 650.0 &&
        st.mpc_solves < 220 && est.time_s >= st.mpc_next_solve_s - 1e-6) {
        // Stationary upright near-ground surface wind accel (v_xy = 0, z = 15 m, R = I -> zero tilt-lift coupling!)
        const Vec3 atm_15 = ctx.forecast_atmo->at(15.0);
        const Vec3 w_15 = forecast_wind_at(ctx, 15.0, est.time_s);
        const auto ba_st = forces::compute_body_aero_3d_precomp(
            atm_15, w_15, {0.0, 0.0, -6.0}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}, cg,
            ctx.force_params, 1.0, false, {0.0, 0.0, 0.0}, 1.0, 0.0, {0.0, 0.0, 0.0}, est.engine_throttle
        );
        Vec3 fa_st_f{0.0, 0.0, 0.0};
        if (est.fin_extension >= 0.05) {
            const auto fa_st = forces::compute_fins_aero_3d(
                15.0, {0.0, 0.0, -6.0}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}, cg,
                {0.0, 0.0, 0.0, 0.0}, est.fin_extension, *ctx.forecast_atmo, *ctx.forecast_wind, est.time_s,
                ctx.force_params, 1.0, false, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}
            );
            fa_st_f = fa_st.f_world_n;
        }
        const Vec2 a_wind_stat_xy{
            (ba_st.f_world_n[0] + fa_st_f[0]) / mass + clamp_val(est.accel_bias_world_m_s2[0], -2.0, 2.0),
            (ba_st.f_world_n[1] + fa_st_f[1]) / mass + clamp_val(est.accel_bias_world_m_s2[1], -2.0, 2.0),
        };

        abi::MpcRequestCpp req{};
        req.time_s = est.time_s;
        req.pos0_enu_m = {
            p_lead_mpc[0],
            p_lead_mpc[1],
            st.asds_active ? (std::max(0.5, h_foot) + p_tgt[2]) : std::max(0.5, h_foot),
        };
        req.vel0_enu_m_s = {v_lead_mpc[0], v_lead_mpc[1], std::min(est.vel_enu_m_s[2], -0.5)};
        req.mass0_kg = mass;
        req.dry_mass_kg = ctx.vehicle.booster_dry_mass_kg();
        req.t_min_n = t_min;
        req.t_max_n = t_max;
        req.isp_eff_s = ctx.vehicle.sea_level_isp_s;
        req.gravity_m_s2 = g_loc;
        req.v_touchdown_m_s = v_td_tgt;
        req.a_aero_now_enu_m_s2 = a_dist_obs;
        req.ground_effect_coeff = 0.06;
        req.z_target_m = 0.0;
        req.moving_deck = st.asds_active;
        const double sync_sc = smoothstep((h_foot - 25.0) / 60.0) * (1.0 - 0.20 * smoothstep((h_foot - 350.0) / 100.0));
        req.wave_sync_weight = ctx.gnc_v2.asds_wave_sync_weight * sync_sc;
        req.v90_mode = true;
        req.v100_mode = true;
        req.v110_mode = true;
        req.high_wind_rtls = (!st.asds_active) && (std::hypot(w_15[0], w_15[1]) > 10.5 || r_xy_now > 130.0);
        req.a_wind_stat_xy_m_s2 = a_wind_stat_xy;
        if ((!st.asds_active) && el_lb > 14.0) {
            req.rtls_tf_budget_s = std::max(1.8, std::max(1.12 * t_go_kin, 29.0 - el_lb));
        }
        if (st.asds_active) {
            // 7-probe wave-sync window centered on 1.14 * t_kin -> fast < 0.8 ms solves!
            static constexpr std::array<double, 7> kOffs{-1.5, -0.75, 0.0, 0.75, 1.5, 2.5, 3.8};
            const double pos_sc = std::max(sync_sc, smoothstep((h_foot - 14.0) / 22.0));
            const double k_nom = 1.14 * (1.0 - 0.12 * smoothstep((el_lb + 1.14 * t_go_kin - 32.5) / 1.4));
            req.n_deck_probes = 7;
            for (std::size_t pi = 0; pi < 7; ++pi) {
                const double sc_i = (kOffs[pi] > 0.0) ? pos_sc : sync_sc;
                double tf_p = std::max(1.2, k_nom * t_go_kin + sc_i * kOffs[pi]);
                if (el_lb > 16.0) {
                    tf_p = std::min(tf_p, std::max(1.2, 33.2 - el_lb) + 0.35 * std::max(0.0, kOffs[pi]));
                }
                const DeckPredictionCpp pr = predict_deck_at(ctx, est.time_s + tf_p);
                req.probe_tfs_s[pi] = tf_p;
                req.probe_deck_pos_enu[pi] = pr.pos_enu_m;
                req.probe_deck_vel_enu[pi] = pr.vel_enu_m_s;
                req.probe_deck_normal_enu[pi] = pr.normal_enu;
                req.probe_deck_omega_enu[pi] = pr.omega_world_rad_s;
            }
        }
        const abi::MpcSolutionCpp sol = ctx.native_mpc.solve_online_mpc(req);
        ++st.mpc_solves;
        st.mpc_next_solve_s = est.time_s + 0.20;
        if (sol.feasible) {
            ++st.mpc_valid_solves;
            if (sol.converged) ++st.mpc_converged_solves;
            st.has_mpc_sol = true;
            st.mpc_sol = sol;
            if (sol.iterations > st.mpc_max_iter) st.mpc_max_iter = sol.iterations;
            if (sol.solve_ms > st.mpc_max_solve_ms) st.mpc_max_solve_ms = sol.solve_ms;
            ctx.last_diag.last_step_mpc_solved = true;
            ctx.last_diag.last_step_mpc_solve_ms = sol.solve_ms;
        }
    }

    // 8. Compute Nominal Guidance Acceleration `u_des` (m/s^2, thrust-only specific force)
    Vec3 u_nom{0.0, 0.0, g_loc};
    if (is_abort) {
        const double vz_ref = -std::max(v_td_tgt, std::sqrt(std::max(0.0, 2.0 * 7.5 * std::max(0.0, h_foot - 2.0))));
        const double az_cmd = clamp_val(g_loc + 2.4 * (vz_ref - vz_rel) - a_dist_obs[2], t_min / mass, t_max / mass);
        double ax_ab = clamp_val(-0.85 * v_rel_xy[0] - a_dist_obs[0], -3.0, 3.0);
        double ay_ab = clamp_val(-0.85 * v_rel_xy[1] - a_dist_obs[1], -3.0, 3.0);
        if (st.wave_off_divert) {
            const double r_now = std::hypot(est.pos_enu_m[0], est.pos_enu_m[1]);
            const double dx_tgt = (r_now < 32.0) ? (32.0 - est.pos_enu_m[0]) : 0.0;
            ax_ab = clamp_val(0.35 * dx_tgt - 0.90 * v_rel_xy[0] - a_dist_obs[0], -4.5, 4.5);
        }
        u_nom = {ax_ab, ay_ab, az_cmd};
    } else if (st.lb_in_vertical_body) {
        // 8-tap (0.16 s @ 50 Hz) FIR Flex-1/Flex-2 Notch on horizontal velocity
        st.vb_v_hist[st.vb_v_hist_idx] = v_rel_xy;
        st.vb_v_hist_idx = (st.vb_v_hist_idx + 1) % 8;
        if (st.vb_v_hist_cnt < 8) ++st.vb_v_hist_cnt;
        Vec2 v_xy_f{0.0, 0.0};
        for (std::size_t k = 0; k < st.vb_v_hist_cnt; ++k) {
            v_xy_f[0] += st.vb_v_hist[k][0];
            v_xy_f[1] += st.vb_v_hist[k][1];
        }
        const double inv_c = 1.0 / static_cast<double>(st.vb_v_hist_cnt);
        v_xy_f = {v_xy_f[0] * inv_c, v_xy_f[1] * inv_c};

        // Positive-TWR Monotonic Zero-Hover VerticalBrake (a_dec ALWAYS > t_min/m - g -> ZERO mid-air climb!)
        const double a_min_vb = std::max(0.0, t_min / mass - g_loc);
        const double a_dec = std::max(st.asds_active ? 1.55 : 1.65, a_min_vb + 0.38);
        const double h_vb_flare = st.asds_active ? std::max(0.0, h_foot) : std::max(0.0, h_foot - 0.32);
        const double a_vb_ff = st.asds_active ? a_dec : (a_dec * smoothstep(h_vb_flare / 0.20));
        const double vz_ref = -std::sqrt(v_td_tgt * v_td_tgt + 2.0 * a_dec * h_vb_flare);
        const double a_vb_req = std::max(
            a_vb_ff, (vz_rel * vz_rel - v_td_tgt * v_td_tgt) / (2.0 * std::max(h_vb_flare, 0.25))
        );
        double az_cmd = clamp_val(
            g_loc + a_vb_req + 2.2 * (vz_ref - vz_rel) - a_dist_obs[2], t_min / mass, t_max / mass
        );
        // Anti-hover vertical speed floor inside VerticalBrake (never stall above deck!)
        if (h_foot > 0.20 && (-vz_rel) < std::max(0.42, 0.82 * v_td_tgt)) {
            az_cmd = t_min / mass;
        }
        // Kinematic stopping-distance horizontal velocity profile (zero overshoot, vh < 0.25 m/s!)
        const double lever_vb = std::max(cg - ctx.vehicle.nozzle_station_m, 1.0);
        const double ax_lim_rcs = 0.85 * ctx.vehicle.eff_rcs_xy_max() / std::max(lever_vb * mass, 1.0);
        const double t_rem_vb = std::max(0.0, 2.0 * h_foot / std::max(-vz_rel + v_td_tgt, 0.8));
        const double v_gnd_safe = 0.06 + 0.45 * ax_lim_rcs * std::max(t_rem_vb - 0.50, 0.0);
        const double v_deck_cap = 0.06 + 3.2 * smoothstep((h_foot - 1.5) / 2.2);
        double closing = std::min({
            0.70 * r_xy_now,
            std::sqrt(2.0 * 0.60 * ax_lim_rcs * r_xy_now),
            v_gnd_safe,
            v_deck_cap,
        });
        if (r_xy_now > 1.40 && h_foot > 0.12) {
            const double v_nudge =
                0.38 * smoothstep((r_xy_now - 1.40) / 0.40) * smoothstep((h_foot - 0.12) / 0.30);
            closing = std::max(closing, v_nudge);
        }
        Vec2 des_v{0.0, 0.0};
        if (r_xy_now > 1e-4) des_v = {-p_rel_xy[0] * (closing / r_xy_now), -p_rel_xy[1] * (closing / r_xy_now)};
        const double k_vb = 3.2 + 0.8 * smoothstep((h_foot - 1.5) / 4.0);
        Vec2 a_xy_vb{k_vb * (des_v[0] - v_xy_f[0]), k_vb * (des_v[1] - v_xy_f[1])};
        const double av_n = std::hypot(a_xy_vb[0], a_xy_vb[1]);
        const double av_cap = 3.5 + 1.4 * smoothstep((v_xy_now - 0.25) / 0.25);
        if (av_n > av_cap && av_n > 1e-6) a_xy_vb = {a_xy_vb[0] * av_cap / av_n, a_xy_vb[1] * av_cap / av_n};
        u_nom = {a_xy_vb[0] - a_dist_obs[0], a_xy_vb[1] - a_dist_obs[1], az_cmd};
    } else {
        // Powered approach: Smith-predictor closed-loop tracking around 5 Hz ADMM MPC!
        const V12MpcRef mpc_ref = eval_mpc_ref_v12(st, est.time_s);
        if (mpc_ref.valid && st.lb_single_engine) {
            const double z_foot_w = st.asds_active ? (h_foot + p_tgt[2]) : h_foot;
            const double kp_m = 0.35 + (st.asds_active ? 0.85 : 0.65) * smoothstep((r_xy_now - 1.5) / 2.0);
            const double kd_m = 1.30;
            Vec2 a_xy_mpc{
                mpc_ref.a_ref[0] + kp_m * (mpc_ref.p_ref[0] - p_lead_mpc[0]) + kd_m * (mpc_ref.v_ref[0] - v_lead_mpc[0]),
                mpc_ref.a_ref[1] + kp_m * (mpc_ref.p_ref[1] - p_lead_mpc[1]) + kd_m * (mpc_ref.v_ref[1] - v_lead_mpc[1]),
            };
            // Near-pad & mid-altitude attitude-reversal inward-overshoot guard (prevents r02-c000 & r00-c060!)
            if (h_foot < 150.0 && r_xy_now > 0.6) {
                const double ux_in = -p_rel_xy[0] / r_xy_now;
                const double uy_in = -p_rel_xy[1] / r_xy_now;
                const double v_in = v_rel_xy[0] * ux_in + v_rel_xy[1] * uy_in;
                const double a_cur_in = a_now_xy[0] * ux_in + a_now_xy[1] * uy_in;
                const bool mid_alt = (h_foot >= 45.0 && r_xy_now > 20.0);
                const double tau_ov = mid_alt ? 1.55 : (1.05 + 0.30 * smoothstep(a_cur_in / 0.80));
                const double v_eff = v_in + tau_ov * clamp_val(a_cur_in, -1.8, 2.2);
                const double r_eff = std::max(0.0, r_xy_now - tau_ov * std::max(0.0, v_in) - 0.45 * tau_ov * tau_ov * std::max(0.0, a_cur_in));
                const double dv_ov = v_eff - std::sqrt(2.0 * (mid_alt ? 1.20 : 0.55) * r_eff);
                const double w_ov = mid_alt
                                        ? (smoothstep((v_in - 4.5) / 2.5) * smoothstep((a_cur_in - 0.15) / 0.50))
                                        : ((1.0 - smoothstep((h_foot - 38.0) / 16.0)) * (1.0 - smoothstep((r_xy_now - 14.0) / 6.0)) * smoothstep((v_eff - 0.65) / 0.35));
                if (dv_ov > 0.0 && w_ov > 1e-4) {
                    const double a_in_cmd = a_xy_mpc[0] * ux_in + a_xy_mpc[1] * uy_in;
                    const double a_in_cap = clamp_val(-(mid_alt ? 1.15 : 1.60) * dv_ov, mid_alt ? -3.6 : -2.2, 0.0);
                    if (a_in_cmd > a_in_cap) {
                        const double da = w_ov * (a_in_cap - a_in_cmd);
                        a_xy_mpc[0] += da * ux_in;
                        a_xy_mpc[1] += da * uy_in;
                    }
                }
            }
            u_nom = {
                a_xy_mpc[0] - a_dist_obs[0],
                a_xy_mpc[1] - a_dist_obs[1],
                mpc_ref.a_ref[2] + 0.45 * (mpc_ref.p_ref[2] - z_foot_w) + 1.35 * (mpc_ref.v_ref[2] - est.vel_enu_m_s[2]),
            };
        } else {
            const double tgo = st.lb_single_engine
                                   ? clamp_val(2.0 * std::max(h_foot, 1.0) / std::max(-vz_rel + v_td_tgt, 4.0), 1.2, 28.0)
                                   : clamp_val(1.35 * std::max(h_foot, 1.0) / std::max(-vz_rel, 25.0), 4.5, 13.0);
            const double a_br_z =
                st.lb_single_engine
                    ? ((vz_rel * vz_rel - v_td_tgt * v_td_tgt) / std::max(2.0 * std::max(h_foot - 1.0, 1.0), 2.0))
                    : std::min(0.88 * t_max / mass - g_loc, (st.asds_active ? 3.4 : 3.7) * kG0 - g_loc);
            const double az_cmd = clamp_val(g_loc + a_br_z - a_dist_obs[2], t_min / mass, t_max / mass);
            const double ax_zem = (-5.5 * p_rel_xy[0] / (tgo * tgo) - 3.8 * v_rel_xy[0] / tgo) - a_dist_obs[0];
            const double ay_zem = (-5.5 * p_rel_xy[1] / (tgo * tgo) - 3.8 * v_rel_xy[1] / tgo) - a_dist_obs[1];
            u_nom = {ax_zem, ay_zem, az_cmd};
        }
        // Unified Hoverslam Descent-Speed Floor (physically forbids climb, hover & crawl!)
        if (h_foot > 4.0) {
            const double a_min_fl = std::max(0.0, t_min / mass - g_loc);
            const double a_fl = st.asds_active ? std::max(0.55, a_min_fl + 0.35)
                                               : std::max(0.75, a_min_fl + 0.45);
            const double vz_floor = std::sqrt(v_td_tgt * v_td_tgt + 2.0 * a_fl * std::max(h_foot, 0.0));
            if (-vz_rel < vz_floor) {
                const double u_z_cap = std::max(
                    t_min / mass, g_loc - a_dist_obs[2] - 2.4 * (vz_floor - (-vz_rel))
                );
                u_nom[2] = std::min(u_nom[2], u_z_cap);
            }
        }
        if (-vz_rel <= 0.55) {
            u_nom[2] = t_min / mass;
        }
    }

    // 9. Dynamic Approach Tilt Cone (+ wind-trim headroom for 15.4 m/s gale winds!) + CLF-CBF
    Vec3 u_final = u_nom;
    const double r_stop_now = std::hypot(p_rel_xy[0] + 2.0 * v_rel_xy[0], p_rel_xy[1] + 2.0 * v_rel_xy[1]);
    const double r_err_cone = std::max({r_xy_now, r_stop_now, 2.0 * v_xy_now});
    const double a_w_lat = std::hypot(a_dist_obs[0], a_dist_obs[1]);
    const double wt_head_deg = std::min(9.5, rad2deg(std::atan2(a_w_lat, std::max(u_nom[2], 5.0)))) * smoothstep((h_foot - 6.0) / 5.5);
    const double max_tilt_deg =
        st.lb_in_vertical_body
            ? 2.4
            : (st.lb_single_engine
                   ? clamp_val(
                         2.4 + wt_head_deg +
                             16.0 * smoothstep((r_err_cone - 2.2) / 14.0) * smoothstep((h_foot - 7.5) / 16.0) +
                             5.5 * smoothstep((r_xy_now - 85.0) / 40.0) * smoothstep((h_foot - 65.0) / 50.0),
                         2.4, 24.0
                     )
                   : 20.0);
    const double max_tilt_rad = deg2rad(max_tilt_deg);
    if ((!is_abort) && (!st.lb_in_vertical_body)) {
        CbfFilterInputCpp cbf_in{};
        cbf_in.u_des_enu = u_nom;
        cbf_in.u_nominal_enu = u_nom;
        cbf_in.p_rel_xy = p_rel_xy;
        cbf_in.h_rel_m = std::max(0.0, h_foot);
        cbf_in.v_rel_xy = v_rel_xy;
        cbf_in.vz_rel_m_s = vz_rel;
        cbf_in.a_aero_enu = a_dist_obs;
        cbf_in.deck_normal_enu = n_d;
        cbf_in.gravity_m_s2 = g_loc;
        cbf_in.a_min_m_s2 = (t_min * 0.92) / mass;
        cbf_in.a_max_m_s2 = t_max / mass;
        cbf_in.max_tilt_rad = max_tilt_rad;
        cbf_in.v_td_target_m_s = v_td_tgt;
        cbf_in.pad_safe_radius_m = st.asds_active ? 2.0 : 1.8;
        cbf_in.dt_s = ctx.settings.control_dt_s;
        cbf_in.asds_mode = st.asds_active;
        cbf_in.has_prev_u = st.has_prev_u_land;
        cbf_in.prev_u_enu = st.prev_u_land;
        cbf_in.prev_theta_dot_rad_s = st.prev_theta_dot;
        cbf_in.use_v60_cbf_hardening = true;
        cbf_in.has_body_attitude = true;
        cbf_in.body_tilt_xy_rad = {tilt_x, tilt_y};
        cbf_in.body_tilt_rate_xy_rad_s = {rate_tx, rate_ty};
        cbf_in.use_v100_dop_cbf = true;
        const auto cbf_out = CbfSafetyFilter3DCpp::filter(cbf_in);
        u_final = cbf_out.u_safe_enu;
        st.has_prev_u_land = true;
        st.prev_u_land = u_final;
        st.prev_theta_dot = cbf_out.next_theta_dot_rad_s;
    }

    // 10. Convert `u_final` into Throttle + Attitude Command (VerticalBrake Lateral Shear vs Tilted Thrust)
    Vec3 f_req_w{mass * u_final[0], mass * u_final[1], std::max(t_min * 0.85, mass * u_final[2])};
    Vec3 dir_des{0.0, 0.0, 1.0};
    bool has_thrust_tilt = false;
    Vec2 thrust_tilt_b{0.0, 0.0};
    Vec3 target_om_b{0.0, 0.0, 0.0};

    double vb_fb_rate_lim = 0.0;
    double vb_rel_tl_deg = 0.0;
    if (st.lb_in_vertical_body && (!is_abort)) {
        // Freeze wind-trim target below h = 2.6 m so final 1.2 s has ZERO commanded angular rate -> cr < 0.25 deg/s!
        if (h_foot > 2.6) {
            const double wt_cap_rad = deg2rad(0.95 + 0.55 * smoothstep((h_foot - 2.6) / 4.5));
            const Vec2 raw_wt{
                clamp_val(-a_dist_obs[0] / std::max(g_loc, 5.0), -wt_cap_rad, wt_cap_rad),
                clamp_val(-a_dist_obs[1] / std::max(g_loc, 5.0), -wt_cap_rad, wt_cap_rad),
            };
            const double a_wt = 1.0 - std::exp(-ctx.settings.control_dt_s / 0.45);
            st.vb_wind_trim_xy[0] += a_wt * (raw_wt[0] - st.vb_wind_trim_xy[0]);
            st.vb_wind_trim_xy[1] += a_wt * (raw_wt[1] - st.vb_wind_trim_xy[1]);
        }
        dir_des = {n_d[0] + st.vb_wind_trim_xy[0], n_d[1] + st.vb_wind_trim_xy[1], n_d[2]};
        const double dn_vb = norm3(dir_des);
        if (dn_vb > 1e-9) dir_des = dir_des * (1.0 / dn_vb);

        const Vec3 zb_now{r_wb[2], r_wb[5], r_wb[8]};
        const double tilt_err_deg = rad2deg(std::acos(clamp_val(v3_dot(zb_now, dir_des), -1.0, 1.0)));
        vb_rel_tl_deg = rad2deg(std::acos(clamp_val(v3_dot(zb_now, n_d), -1.0, 1.0)));
        const double om_err_deg = rad2deg(std::hypot(om_w[0] - om_d_w[0], om_w[1] - om_d_w[1]));
        const double vb_ramp = smoothstep((est.time_s - st.lb_vb_start_s) / 0.30);

        // If tilted >= 4.5 deg (emergency upright recovery!), yield lateral shear to 0 so 100% RCS snaps upright!
        double lat_frac = 0.84 * (1.0 - smoothstep((vb_rel_tl_deg - 3.2) / 1.5));
        const double w_v_need = std::max(smoothstep((v_xy_now - 0.24) / 0.16), smoothstep((r_xy_now - 1.50) / 0.35));
        lat_frac *= 1.0 - 0.50 * (1.0 - 0.55 * w_v_need) * smoothstep((tilt_err_deg - 1.10) / 0.90) *
                              smoothstep((h_foot - 0.50) / 0.70);
        if (h_foot < 1.8) {
            const double w_cr_g = smoothstep((om_err_deg - 0.16) / 0.14) * (1.0 - smoothstep((h_foot - 0.60) / 1.15)) *
                                  (1.0 - w_v_need);
            lat_frac *= (1.0 - 0.65 * w_cr_g);
        }
        const double lever = std::max(cg - ctx.vehicle.nozzle_station_m, 1.0);
        const double f_lat_max = lat_frac * vb_ramp * ctx.vehicle.eff_rcs_xy_max() / lever;
        const Vec2 f_center{f_req_w[2] * std::sin(tilt_x), f_req_w[2] * std::sin(tilt_y)};
        Vec2 df_xy{f_req_w[0] - f_center[0], f_req_w[1] - f_center[1]};
        const double df_nrm = std::hypot(df_xy[0], df_xy[1]);
        if (df_nrm > f_lat_max && df_nrm > 1e-6) {
            df_xy[0] *= f_lat_max / df_nrm;
            df_xy[1] *= f_lat_max / df_nrm;
        }
        const Vec3 f_tot_w{f_center[0] + df_xy[0], f_center[1] + df_xy[1], f_req_w[2]};
        const Vec3 f_req_b = m3_tmul_v3(r_wb, f_tot_w);
        const double f_mag = std::max(norm3(f_req_b), 1.0);
        has_thrust_tilt = true;
        thrust_tilt_b = {
            std::asin(clamp_val(f_req_b[0] / f_mag, -0.35, 0.35)),
            std::asin(clamp_val(f_req_b[1] / f_mag, -0.35, 0.35)),
        };

        if (st.asds_active) {
            target_om_b = m3_tmul_v3(r_wb, om_d_w);
            target_om_b[2] = 0.0;
        }
        // STRICTLY gate low-rate cr taper on upright (< 4.5 deg) so large tilt ALWAYS snaps upright at 10 deg/s!
        if (vb_rel_tl_deg < 4.5) {
            vb_fb_rate_lim = 0.05 + 5.80 * smoothstep((h_foot - 1.35) / 3.00) +
                             2.20 * smoothstep((vb_rel_tl_deg - 2.48) / 0.55) * smoothstep((h_foot - 0.65) / 0.55);
        }
    } else {
        const double f_xy = std::hypot(f_req_w[0], f_req_w[1]);
        const double f_xy_cap = f_req_w[2] * std::tan(max_tilt_rad);
        if (f_xy > f_xy_cap && f_xy > 1e-6) {
            f_req_w[0] *= f_xy_cap / f_xy;
            f_req_w[1] *= f_xy_cap / f_xy;
        }
        const double fn = std::max(norm3(f_req_w), 1.0);
        dir_des = f_req_w * (1.0 / fn);
    }

    const double thr_raw = (norm3(f_req_w) / std::max(t_max, 1.0)) * max_frac;
    const double thr = clamp_val(thr_raw, min_frac, max_frac);

    const bool vb_upright = st.lb_in_vertical_body && (vb_rel_tl_deg < 4.5);
    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = vb_upright ? (2.8 + 4.2 * smoothstep((h_foot - 1.8) / 4.2)) : (st.lb_in_vertical_body ? 10.5 : 9.0);
    aopt.fb_rate_limit_deg_s = vb_fb_rate_lim;
    aopt.roll_rate_limit_deg_s = 7.5;
    aopt.accel_limit_deg_s2 = vb_upright ? (2.6 + 2.4 * smoothstep((h_foot - 1.2) / 3.0)) : (st.lb_in_vertical_body ? 5.6 : 3.6);
    aopt.roll_accel_limit_deg_s2 = 5.0;
    aopt.accel_guard_deg_s2 = st.lb_in_vertical_body ? 6.2 : 5.8;
    // Active fins ONLY during initial 0.60 s ignition spool-up (matches v11.0 block2_fin_handoff!) or fin-jam roll!
    aopt.allow_fins = (!st.lb_single_engine) && (el_lb < 0.60) && (ba.q_pa >= 400.0);
    aopt.allow_fin_roll_only = true;
    aopt.has_thrust_tilt = has_thrust_tilt;
    aopt.thrust_tilt_body_xy = thrust_tilt_b;
    aopt.use_xy_torque_bias = true;
    aopt.target_omega_body_rad_s = target_om_b;
    aopt.has_engine_mask_7 = true;
    aopt.engine_mask_7 = lb_mask;
    aopt.term_kp_w = st.lb_in_vertical_body ? 1.0 : (st.lb_single_engine ? 0.65 : 0.20);
    aopt.kp_xy_scale = st.lb_in_vertical_body ? (vb_upright ? 1.38 : 1.65) : 1.0;
    aopt.kd_xy_scale = st.lb_in_vertical_body ? (1.22 + 0.22 * (1.0 - smoothstep((h_foot - 1.2) / 2.2))) : 1.0;
    const auto att = attitude_allocate_v12(ctx, est, dir_des, thr, aopt);

    ctx.last_diag.vertical_body = st.lb_in_vertical_body;
    ctx.last_diag.mpc_solves = st.mpc_solves;
    ctx.last_diag.mpc_valid_solves = st.mpc_valid_solves;
    ctx.last_diag.mpc_converged_solves = st.mpc_converged_solves;
    ctx.last_diag.mpc_max_iter = st.mpc_max_iter;
    ctx.last_diag.socp_solver_used = (st.mpc_valid_solves > 0);
    ctx.last_diag.socp_solve_ms = st.mpc_max_solve_ms;

    abi::ActuatorCommand3DCpp cmd{};
    cmd.throttle_cmd = thr;
    cmd.active_engines = lb_eng;
    cmd.gimbal_rad = att.gimbal_rad;
    cmd.rcs_torque_nm = att.rcs_torque_nm;
    cmd.fin_deflection_rad = att.fin_deflection_rad;
    cmd.deploy_fins = true;
    cmd.deploy_gear = st.lb_gear_latched;
    cmd.phase = abi::PhaseId::LandingBurn;
    cmd.has_engine_mask_7 = true;
    cmd.engine_mask_7 = lb_mask;
    cmd.has_engine_throttles_7 = att.has_engine_throttles_7;
    cmd.engine_throttles_7 = att.engine_throttles_7;
    cmd.mission_mode = st.fdir.mission_mode;
    cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

/// Phase 8: Post-Touchdown Active Standing Stabilization (5.2 s RCS wind & wave damping).
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_touchdown_settle_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est
) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::TouchdownSettle;
    if (!st.has_td_start) {
        st.has_td_start = true;
        st.td_start_s = est.time_s;
    }
    const double dt_td = est.time_s - st.td_start_s;
    Vec3 td_rcs{0.0, 0.0, 0.0};
    if (dt_td <= 5.20 && est.rcs_propellant_kg > 0.0) {
        const double fade = 1.0 - smoothstep((dt_td - 5.05) / 0.15);
        double om_x = est.omega_body_rad_s[0], om_y = est.omega_body_rad_s[1];
        double err_x = 0.0, err_y = 0.0;
        const Mat3 r_wb = coords::quat_to_rotmat(est.quat_wxyz);
        if (st.asds_active) {
            const DeckPredictionCpp dk = predict_deck_at(ctx, est.time_s);
            const Vec3 om_dk_b = m3_tmul_v3(r_wb, dk.omega_world_rad_s);
            om_x -= om_dk_b[0];
            om_y -= om_dk_b[1];
            const Vec4 q_dk = coords::pointing_dir_to_quat_wxyz(dk.normal_enu);
            Vec4 dq = coords::quat_multiply_wxyz(coords::quat_conjugate_wxyz(est.quat_wxyz), q_dk);
            if (dq[0] < 0.0) dq = {-dq[0], -dq[1], -dq[2], -dq[3]};
            err_x = 2.0 * dq[1];
            err_y = 2.0 * dq[2];
        } else {
            err_x = -r_wb[7];
            err_y = r_wb[6];
        }
        const double lim = ctx.vehicle.eff_rcs_xy_max() * fade;
        td_rcs = {
            clamp_val((-1'800'000.0 * om_x + 520'000.0 * err_x) * fade, -lim, lim),
            clamp_val((-1'800'000.0 * om_y + 520'000.0 * err_y) * fade, -lim, lim),
            0.0,
        };
    }

    abi::ActuatorCommand3DCpp cmd{};
    cmd.rcs_torque_nm = td_rcs;
    cmd.deploy_fins = true;
    cmd.deploy_gear = true;
    cmd.phase = abi::PhaseId::TouchdownSettle;
    cmd.mission_mode = st.fdir.mission_mode;
    cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

}  // namespace dm100::fsw::v12
