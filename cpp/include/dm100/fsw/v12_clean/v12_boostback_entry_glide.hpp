#pragma once

/// DM100-R v12.0 Clean-Sheet Modular GNC — Flip, Boostback, Coast, EntryBurn & Physics-Jacobian AeroGlide.
/// Reuses `trajectory_pred.hpp` RK2 WGS84+Coriolis+SRP IIP predictor with zero wind/lift double-counting.

#include <algorithm>
#include <cmath>

#include "dm100/fsw/v12_clean/v12_fdir_allocator.hpp"
#include "dm100/fsw/v12_clean/v12_types.hpp"

namespace dm100::fsw::v12 {

[[nodiscard]] inline gnc::TrajectoryPredParams make_traj_params_v12(const V12Context& ctx, const abi::EstimatedState3DCpp& est, int bb_eng) noexcept {
    gnc::TrajectoryPredParams tp = ctx.traj_params;
    tp.use_v65_rk2 = true;
    tp.boostback_engines = std::clamp(bb_eng, 1, 3);
    const double ts = clamp_val(est.thrust_scale_est, 0.92, 1.08);
    tp.sea_level_thrust_n *= ts;
    tp.nozzle_exit_area_m2 *= ts;
    tp.use_v100_wind_eso = est.has_ascent_wind_profile || est.has_eso_descent;
    tp.v100_ascent_wind_weight = est.has_ascent_wind_profile ? (ctx.st.asds_active ? 0.35 : 0.80) : 0.0;
    tp.v100_asds_synoptic_only = ctx.st.asds_active;
    if (est.has_ascent_wind_profile) tp.v100_ascent_wind_knots_xy = est.ascent_wind_knots_xy_m_s;
    tp.v100_has_eso_wind = est.has_eso_descent;
    tp.v100_eso_wind_xy = est.eso_wind_resid_xy_m_s;
    tp.v100_eso_wind_alt_m = est.eso_wind_alt_m;
    tp.v100_eso_cd_scale = clamp_val(est.eso_cd_scale_est, 0.72, 1.32);
    ctx.st.drag_scale_est = tp.v100_eso_cd_scale;
    if (est.main_propellant_kg > 3'000.0) tp.entry_q_cutoff_pa = std::min(tp.entry_q_cutoff_pa, ctx.st.asds_active ? 15'800.0 : 16'500.0);
    if (ctx.st.asds_active && ctx.st.phase == abi::PhaseId::EntryBurn) {
        tp.entry_q_trigger_pa = tp.entry_q_cutoff_pa;
        tp.entry_heat_trigger_w_m2 = tp.entry_heat_cutoff_w_m2;
    }
    return tp;
}

[[nodiscard]] inline Vec3 predict_iip_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est, int bb_eng, double burn_dur_s,
    const Vec2& bb_dir_xy, bool include_eb, double handoff_z_m, double dt_s
) noexcept {
    const gnc::TrajectoryPredParams tp = make_traj_params_v12(ctx, est, bb_eng);
    return gnc::predict_rtls_iip_3d(
        est.pos_enu_m, est.vel_enu_m_s, nominal_mass_kg(ctx, est), est.time_s, est.engine_throttle, burn_dur_s,
        bb_dir_xy, ctx.st.eb_done, include_eb, handoff_z_m, dt_s, 0.0, 0.0, ctx.st.drag_scale_est,
        *ctx.forecast_atmo, *ctx.forecast_wind, tp
    );
}

inline void step_boostback_planner_v12(const V12Context& ctx, const abi::EstimatedState3DCpp& est, int bb_eng, bool force_init = false) noexcept {
    auto& st = ctx.st;
    const double az_bb = deg2rad(ctx.gnc_v2.launch_azimuth_deg);
    const bool bb_fault = (count_failed_engines(st.fdir) > 0) || (count_jammed_fins(st.fdir) > 0);
    const double asds_bias = bb_fault ? 165.0 : 220.0, rtls_bias = bb_fault ? 0.0 : 480.0;
    const Vec2 tgt = st.asds_active
                         ? Vec2{ctx.gnc_v2.asds_anchor_xy_m[0] + asds_bias * std::sin(az_bb), ctx.gnc_v2.asds_anchor_xy_m[1] + asds_bias * std::cos(az_bb)}
                         : Vec2{rtls_bias * std::sin(az_bb), rtls_bias * std::cos(az_bb)};
    constexpr double kLoftCos = 0.984807753012208, da_fd = 0.05;
    const double dt_rk = (st.phase == abi::PhaseId::Flip) ? 0.85 : 0.70, max_t = st.asds_active ? 32.0 : 76.0;

    if ((!st.bb_plan_init) || force_init) {
        st.bb_plan_init = true; st.bb_gn_stage = 0;
        const Vec3 iip0 = predict_iip_v12(ctx, est, bb_eng, 0.0, {0.0, 0.0}, true, 1'200.0, 0.80);
        const Vec2 miss0{tgt[0] - iip0[0], tgt[1] - iip0[1]};
        const double mdist0 = std::hypot(miss0[0], miss0[1]);
        if (mdist0 <= (st.asds_active ? 380.0 : 350.0) || est.main_propellant_kg < (st.asds_active ? 5'800.0 : 2'550.0)) {
            st.bb_needed = false; st.bb_burn_rem_s = 0.0; st.bb_last_replan_s = est.time_s;
            return;
        }
        st.bb_needed = true;
        st.bb_dir_xy = {miss0[0] / mdist0, miss0[1] / mdist0};
        st.bb_burn_rem_s = clamp_val(mdist0 / (st.asds_active ? 2'600.0 : 2'900.0), 1.5, max_t);
        st.bb_last_replan_s = est.time_s;
        return;
    }

    const double dt_fd = (st.bb_gn_t0 > 1.5) ? 0.80 : 0.40;
    if (st.bb_gn_stage == 0) {
        if (est.time_s < st.bb_last_replan_s + ((st.phase == abi::PhaseId::Flip) ? 0.60 : 0.65) - 1e-6) return;
        st.bb_gn_t0 = clamp_val(st.bb_burn_rem_s, 0.0, max_t); st.bb_gn_dir0 = st.bb_dir_xy;
        if (st.bb_gn_t0 < 2.2 && st.phase == abi::PhaseId::Boostback) {
            const Vec3 iip0 = predict_iip_v12(ctx, est, bb_eng, 0.0, {0.0, 0.0}, true, 1'200.0, dt_rk);
            const Vec2 e0{tgt[0] - iip0[0], tgt[1] - iip0[1]};
            if (std::hypot(e0[0], e0[1]) <= (st.asds_active ? 240.0 : 220.0) || (e0[0] * st.bb_dir_xy[0] + e0[1] * st.bb_dir_xy[1]) <= 0.0) {
                st.bb_burn_rem_s = 0.0; st.bb_last_replan_s = est.time_s; return;
            }
        }
        const Vec3 p0 = predict_iip_v12(ctx, est, bb_eng, st.bb_gn_t0, {st.bb_gn_dir0[0] * kLoftCos, st.bb_gn_dir0[1] * kLoftCos}, true, 1'200.0, dt_rk);
        st.bb_gn_p0 = {p0[0], p0[1]}; st.bb_gn_stage = 1; return;
    }
    if (st.bb_gn_stage == 1) {
        const Vec3 pt = predict_iip_v12(ctx, est, bb_eng, st.bb_gn_t0 + dt_fd, {st.bb_gn_dir0[0] * kLoftCos, st.bb_gn_dir0[1] * kLoftCos}, true, 1'200.0, dt_rk);
        st.bb_gn_pt = {pt[0], pt[1]}; st.bb_gn_stage = 2; return;
    }
    const double ca = std::cos(da_fd), sa = std::sin(da_fd);
    const Vec2 d_ang{(st.bb_gn_dir0[0] * ca - st.bb_gn_dir0[1] * sa) * kLoftCos, (st.bb_gn_dir0[0] * sa + st.bb_gn_dir0[1] * ca) * kLoftCos};
    const Vec3 pa = predict_iip_v12(ctx, est, bb_eng, std::max(st.bb_gn_t0, 1.0), d_ang, true, 1'200.0, dt_rk);
    const double ex = tgt[0] - st.bb_gn_p0[0], ey = tgt[1] - st.bb_gn_p0[1];
    const double j11 = (st.bb_gn_pt[0] - st.bb_gn_p0[0]) / dt_fd, j21 = (st.bb_gn_pt[1] - st.bb_gn_p0[1]) / dt_fd;
    const double j12 = (pa[0] - st.bb_gn_p0[0]) / da_fd, j22 = (pa[1] - st.bb_gn_p0[1]) / da_fd;
    const double det = j11 * j22 - j12 * j21;
    double step_t = 0.0, step_a = 0.0;
    if (std::abs(det) > 1e-3 * (std::hypot(j11, j21) * std::hypot(j12, j22) + 1.0)) {
        step_t = (j22 * ex - j12 * ey) / det; step_a = (-j21 * ex + j11 * ey) / det;
    } else {
        step_t = (j11 * ex + j21 * ey) / (j11 * j11 + j21 * j21 + 1.0);
    }
    const double damp = (st.phase == abi::PhaseId::Flip) ? 0.90 : 0.80;
    const double da_cmd = clamp_val(damp * step_a, -0.22, 0.22), cn = std::cos(da_cmd), sn = std::sin(da_cmd);
    Vec2 dir_new{st.bb_gn_dir0[0] * cn - st.bb_gn_dir0[1] * sn, st.bb_gn_dir0[0] * sn + st.bb_gn_dir0[1] * cn};
    const double dn = std::hypot(dir_new[0], dir_new[1]);
    if (dn > 1e-9) dir_new = {dir_new[0] / dn, dir_new[1] / dn};
    st.bb_dir_xy = dir_new;
    st.bb_burn_rem_s = clamp_val(st.bb_burn_rem_s + clamp_val(damp * step_t, -9.0, 9.0), 0.0, max_t);
    st.bb_gn_stage = 0; st.bb_last_replan_s = est.time_s;
}

[[nodiscard]] inline abi::ActuatorCommand3DCpp step_flip_v12(const V12Context& ctx, const abi::EstimatedState3DCpp& est) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::Flip;
    const bool allow_bb = (st.fdir.mission_mode != abi::MissionModeId::DownrangeSplashdownAbort);
    const int bb_eng = select_healthy_engine_mask(3, st.fdir.engine_failed).first;
    if (st.flip_start_s < 0.0) { st.flip_start_s = est.time_s; if (allow_bb) step_boostback_planner_v12(ctx, est, bb_eng, true); }
    else if (allow_bb && st.bb_needed) { step_boostback_planner_v12(ctx, est, bb_eng, false); }

    const bool do_bb = allow_bb && st.bb_needed && (st.bb_burn_rem_s > 0.35);
    const double vm = norm3(est.vel_enu_m_s);
    const Vec3 dir_tgt = do_bb ? Vec3{st.bb_dir_xy[0] * 0.98480775, st.bb_dir_xy[1] * 0.98480775, 0.17364818}
                               : ((vm > 10.0) ? (est.vel_enu_m_s * (-1.0 / vm)) : Vec3{0.0, 0.0, 1.0});
    const Mat3 r_wb = coords::quat_to_rotmat(est.quat_wxyz);
    const double align_deg = rad2deg(std::acos(clamp_val(v3_dot({r_wb[2], r_wb[5], r_wb[8]}, dir_tgt), -1.0, 1.0)));
    const double flip_el = est.time_s - st.flip_start_s;
    if (do_bb) {
        if ((flip_el >= 4.0 && align_deg <= 12.0 && rad2deg(norm3(est.omega_body_rad_s)) <= 6.0) || flip_el >= 22.0) {
            st.phase = abi::PhaseId::Boostback; st.bb_start_s = est.time_s;
            st.bb_ullage_end_s = est.time_s + (ctx.gnc_v2.use_ullage_sequencer ? 0.70 : 0.0); st.bb_gn_stage = 0;
        }
    } else if ((flip_el >= 4.0 && align_deg <= 18.0) || flip_el >= 20.0) {
        st.phase = abi::PhaseId::Coast;
    }

    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 11.5; aopt.roll_rate_limit_deg_s = 7.0; aopt.accel_limit_deg_s2 = 3.5;
    aopt.roll_accel_limit_deg_s2 = 3.6; aopt.accel_guard_deg_s2 = 5.0; aopt.roll_rate_damp_only = (est.pos_enu_m[2] > 66'000.0);
    const auto att = attitude_allocate_v12(ctx, est, dir_tgt, 0.0, aopt);
    abi::ActuatorCommand3DCpp cmd{};
    cmd.rcs_torque_nm = att.rcs_torque_nm; cmd.phase = st.phase;
    cmd.mission_mode = st.fdir.mission_mode; cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

[[nodiscard]] inline abi::ActuatorCommand3DCpp step_boostback_v12(const V12Context& ctx, const abi::EstimatedState3DCpp& est) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::Boostback;
    const auto [bb_eng, bb_mask] = select_healthy_engine_mask(3, st.fdir.engine_failed);
    const double bb_el = est.time_s - st.bb_start_s;
    const bool in_ullage = (est.time_s < st.bb_ullage_end_s);
    if (!in_ullage) {
        st.bb_burn_rem_s = std::max(0.0, st.bb_burn_rem_s - ctx.settings.control_dt_s);
        step_boostback_planner_v12(ctx, est, bb_eng, false);
    }
    if ((!in_ullage) && ((st.bb_burn_rem_s <= 0.08 && bb_el > 1.2) || est.main_propellant_kg <= (st.asds_active ? 5'800.0 : 2'450.0) || bb_el >= (st.asds_active ? 32.0 : 78.0))) {
        st.phase = abi::PhaseId::Coast;
        abi::ActuatorCommand3DCpp cmd{};
        cmd.phase = abi::PhaseId::Coast; cmd.mission_mode = st.fdir.mission_mode; cmd.fdir_state = current_fdir_state_id(st.fdir);
        return cmd;
    }

    const Vec3 dir_bb{st.bb_dir_xy[0] * 0.98480775, st.bb_dir_xy[1] * 0.98480775, 0.17364818};
    double thr = 0.0, ullage_n = in_ullage ? 3'600.0 : 0.0;
    if (!in_ullage) {
        const double p_pa = ctx.forecast_atmo->at(est.pos_enu_m[2])[1], mass = nominal_mass_kg(ctx, est);
        const double full_t = ctx.vehicle.sea_level_thrust_n + ctx.vehicle.nozzle_exit_area_m2 * (101'325.0 - p_pa);
        const double max_frac = static_cast<double>(bb_eng) / 7.0, min_frac = ctx.vehicle.single_engine_min_throttle * max_frac;
        const double bb_cap = ctx.traj_params.boostback_throttle_total * (static_cast<double>(bb_eng) / 3.0);
        const double ramp = smoothstep((est.time_s - st.bb_ullage_end_s) / 2.00);
        const double tail = (st.bb_burn_rem_s < 0.60) ? smoothstep(clamp_val(st.bb_burn_rem_s / 0.60, 0.0, 1.0)) : 1.0;
        const double thr_g = (ctx.traj_params.boostback_max_load_g * kG0 * mass / 1.03) / std::max(full_t, 1.0);
        thr = clamp_val(std::min(min_frac + ramp * tail * std::max(0.0, bb_cap - min_frac), thr_g), min_frac, max_frac);
    }

    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 7.0; aopt.roll_rate_limit_deg_s = 7.0; aopt.accel_limit_deg_s2 = 2.6;
    aopt.roll_accel_limit_deg_s2 = 4.0; aopt.accel_guard_deg_s2 = 4.2; aopt.gimbal_soft_limit_rad = deg2rad(4.2);
    aopt.use_xy_torque_bias = (!in_ullage && (est.time_s - st.bb_ullage_end_s) > 1.2);
    aopt.has_engine_mask_7 = !in_ullage; aopt.engine_mask_7 = bb_mask;
    const auto att = attitude_allocate_v12(ctx, est, dir_bb, thr, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.throttle_cmd = thr; cmd.active_engines = in_ullage ? 0 : bb_eng;
    cmd.gimbal_rad = att.gimbal_rad; cmd.rcs_torque_nm = att.rcs_torque_nm;
    cmd.phase = abi::PhaseId::Boostback; cmd.has_engine_mask_7 = !in_ullage; cmd.engine_mask_7 = bb_mask;
    cmd.has_engine_throttles_7 = att.has_engine_throttles_7; cmd.engine_throttles_7 = att.engine_throttles_7;
    cmd.ullage_thrust_n = ullage_n; cmd.mission_mode = st.fdir.mission_mode; cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

[[nodiscard]] inline abi::ActuatorCommand3DCpp step_coast_v12(const V12Context& ctx, const abi::EstimatedState3DCpp& est) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::Coast;
    const double h = est.pos_enu_m[2], vz = est.vel_enu_m_s[2];
    const bool deploy_fins = (vz < 0.0) && (h <= ctx.settings.fin_deploy_altitude_m);
    const Vec3 v_air = air_velocity_enu(ctx, est);
    const double spd = norm3(v_air);
    if (vz < 0.0 && h < 68'000.0 && (!st.eb_done)) {
        const Vec3 atm = ctx.forecast_atmo->at(h);
        const double q = 0.5 * atm[2] * spd * spd;
        const double qdot = forces::compute_stagnation_heat_flux_w_m2(atm[2], spd, ctx.vehicle.body_radius_m);
        const bool is_ab = (st.fdir.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort);
        const double q_min = is_ab ? (0.25 * ctx.settings.entry_min_ignite_q_pa) : ctx.settings.entry_min_ignite_q_pa;
        const double h_min = is_ab ? (0.45 * ctx.settings.entry_min_ignite_heat_w_m2) : ctx.settings.entry_min_ignite_heat_w_m2;
        if (q >= q_min || qdot >= h_min) {
            const gnc::TrajectoryPredParams tp = make_traj_params_v12(ctx, est, 3);
            const auto [pq, pqd] = gnc::predict_unpowered_peak_q_3d(h, est.vel_enu_m_s[0], est.vel_enu_m_s[1], vz,
                                                                    nominal_mass_kg(ctx, est), est.time_s, 0.40, *ctx.forecast_atmo, *ctx.forecast_wind, tp);
            const double q_tr = is_ab ? (0.70 * ctx.settings.entry_q_trigger_pa) : ((count_failed_engines(st.fdir) > 0) ? (0.85 * ctx.settings.entry_q_trigger_pa) : ctx.settings.entry_q_trigger_pa);
            if (pq > q_tr || pqd > ctx.settings.entry_heat_trigger_w_m2) {
                st.phase = abi::PhaseId::EntryBurn; st.eb_start_s = est.time_s;
                st.eb_ullage_end_s = est.time_s + (ctx.gnc_v2.use_ullage_sequencer ? 0.65 : 0.0);
                st.eb_iip_vel_xy = {0.0, 0.0};
            }
        }
    }
    if (vz < 0.0 && h <= 24'000.0 && st.phase == abi::PhaseId::Coast) {
        st.eb_done = true; st.phase = abi::PhaseId::AeroGlide; st.glide_start_s = est.time_s;
    }

    Vec3 dir_des = (vz < 20.0 && spd > 10.0) ? (v_air * (-1.0 / spd)) : Vec3{0.0, 0.0, 1.0};
    if (vz >= 20.0) {
        const double vh = std::hypot(est.vel_enu_m_s[0], est.vel_enu_m_s[1]);
        if (vh > 10.0) dir_des = {-est.vel_enu_m_s[0] / (vh * 1.414), -est.vel_enu_m_s[1] / (vh * 1.414), 0.707};
    }
    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 9.0; aopt.roll_rate_limit_deg_s = 8.0; aopt.accel_limit_deg_s2 = 3.0;
    aopt.roll_accel_limit_deg_s2 = 4.0; aopt.accel_guard_deg_s2 = 4.5;
    const auto att = attitude_allocate_v12(ctx, est, dir_des, 0.0, aopt);
    abi::ActuatorCommand3DCpp cmd{};
    cmd.rcs_torque_nm = att.rcs_torque_nm; cmd.deploy_fins = deploy_fins; cmd.phase = st.phase;
    cmd.mission_mode = st.fdir.mission_mode; cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

[[nodiscard]] inline abi::ActuatorCommand3DCpp step_entry_burn_v12(const V12Context& ctx, const abi::EstimatedState3DCpp& est) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::EntryBurn;
    const double h = est.pos_enu_m[2], mass = nominal_mass_kg(ctx, est);
    const Vec3 atm = ctx.forecast_atmo->at(h), v_air = air_velocity_enu(ctx, est);
    const double spd = norm3(v_air), q = 0.5 * atm[2] * spd * spd, eb_el = est.time_s - st.eb_start_s;
    const bool in_ullage = (est.time_s < st.eb_ullage_end_s);
    const auto [eb_eng, eb_mask] = select_healthy_engine_mask(3, st.fdir.engine_failed);

    double pq = 25'000.0, pqd = 0.0;
    const double q_cut = (est.main_propellant_kg > 3'000.0) ? std::min(ctx.settings.entry_q_cutoff_pa, st.asds_active ? 15'800.0 : 16'500.0) : ctx.settings.entry_q_cutoff_pa;
    if (!in_ullage) {
        const gnc::TrajectoryPredParams tp = make_traj_params_v12(ctx, est, eb_eng);
        const auto pr_eb = gnc::predict_unpowered_peak_q_3d(h, est.vel_enu_m_s[0], est.vel_enu_m_s[1], est.vel_enu_m_s[2],
                                                            mass, est.time_s, 0.40, *ctx.forecast_atmo, *ctx.forecast_wind, tp);
        pq = pr_eb.first; pqd = pr_eb.second;
        const bool prop_fl = (est.main_propellant_kg <= (st.fdir.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort ? 1'200.0 : 2'100.0));
        if (eb_el > 2.5 && ((pq <= q_cut && pqd <= ctx.settings.entry_heat_cutoff_w_m2) || h <= 13'000.0 || prop_fl || eb_el >= 56.0)) {
            st.eb_done = true; st.phase = abi::PhaseId::AeroGlide; st.glide_start_s = est.time_s;
            st.glide_alpha_deg = {clamp_val(st.eb_steer_deg[0], -6.0, 6.0), clamp_val(st.eb_steer_deg[1], -6.0, 6.0)};
            abi::ActuatorCommand3DCpp cmd{};
            cmd.deploy_fins = true; cmd.phase = abi::PhaseId::AeroGlide; cmd.mission_mode = st.fdir.mission_mode; cmd.fdir_state = current_fdir_state_id(st.fdir);
            return cmd;
        }
    }

    double thr = 0.0, ullage_n = in_ullage ? 3'600.0 : 0.0;
    if (!in_ullage) {
        const double full_t = ctx.vehicle.sea_level_thrust_n + ctx.vehicle.nozzle_exit_area_m2 * (101'325.0 - atm[1]);
        const auto [lo_eb, hi_eb] = ctx.vehicle.throttle_bounds(eb_eng);
        const double w_hiq = st.asds_active ? smoothstep((q - 16'500.0) / 3'500.0) : 0.0;
        const double min_m = std::max(ctx.vehicle.booster_dry_mass_kg() - 1'000.0, mass - 0.01 * ctx.vehicle.launch_mass_kg()) * (1.0 - w_hiq) +
                             std::max(ctx.vehicle.booster_dry_mass_kg(), mass - 350.0) * w_hiq;
        const double g_cap = (st.fdir.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort) ? 4.30 : (std::min(ctx.settings.entry_max_load_g, 4.45 + 0.15 * w_hiq));
        const double drag_est = q * kPi * ctx.vehicle.body_radius_m * ctx.vehicle.body_radius_m * 1.45;
        const double max_t = std::max(0.0, (g_cap * kG0 * min_m - (1.15 - 0.07 * w_hiq) * drag_est) / 1.03);
        const double raw_thr = std::min(hi_eb, max_t / std::max(full_t, 1.0));
        thr = ctx.vehicle.quantize_throttle(lo_eb + smoothstep((est.time_s - st.eb_ullage_end_s) / 0.85) * std::max(0.0, raw_thr - lo_eb), eb_eng);
    }

    const Vec3 v_retro = (spd > 10.0) ? (v_air * (-1.0 / spd)) : Vec3{0.0, 0.0, 1.0};
    Vec3 dir_des = v_retro;
    if ((!in_ullage) && st.fdir.mission_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
        if (est.time_s >= st.glide_last_iip_s + 0.40 - 1e-6) {
            const double dt_iip = est.time_s - st.glide_last_iip_s;
            // CRITICAL: include_eb=st.asds_active models remaining ASDS EntryBurn (zero -700m short bias!)
            const Vec3 iip3 = predict_iip_v12(ctx, est, eb_eng, 0.0, {0.0, 0.0}, st.asds_active, 100.0, 0.35);
            if (dt_iip >= 0.05 && dt_iip <= 2.0) {
                const double a_v = 1.0 - std::exp(-dt_iip / 0.65);
                st.eb_iip_vel_xy[0] += a_v * (clamp_val((iip3[0] - st.glide_iip_xy[0]) / dt_iip, -250.0, 250.0) - st.eb_iip_vel_xy[0]);
                st.eb_iip_vel_xy[1] += a_v * (clamp_val((iip3[1] - st.glide_iip_xy[1]) / dt_iip, -250.0, 250.0) - st.eb_iip_vel_xy[1]);
            }
            st.glide_iip_xy = {iip3[0], iip3[1]}; st.glide_last_iip_s = est.time_s;
        }
        const double az_eb = deg2rad(ctx.gnc_v2.launch_azimuth_deg);
        const Vec2 tgt = target_xy_enu(ctx, est.time_s + 55.0);
        const Vec2 err_xy = st.asds_active ? Vec2{st.glide_iip_xy[0] - (tgt[0] + 165.0), st.glide_iip_xy[1] - tgt[1]}
                                           : Vec2{st.glide_iip_xy[0] + 150.0 * std::sin(az_eb), st.glide_iip_xy[1] + 150.0 * std::cos(az_eb)};
        const double eb_ramp = smoothstep((est.time_s - st.eb_ullage_end_s) / 0.85), q_kpa = std::max(q * 1e-3, 1.0);
        const double eb_lim = 9.0 - 3.0 * smoothstep((q - 10'000.0) / 6'000.0) - 2.5 * smoothstep((q - 20'000.0) / 6'000.0);
        double max_st = st.asds_active ? std::min({eb_lim, 9.0, 108.0 / q_kpa}) : std::min({eb_lim, 7.0, 88.0 / q_kpa});
        if ((!st.asds_active) && est.gps_blackout) max_st = std::min(max_st, 3.5);
        const double q_taper = st.asds_active ? smoothstep((pq - (q_cut + 500.0)) / 5'500.0) : smoothstep((pq - (ctx.settings.entry_q_cutoff_pa + 1'500.0)) / 7'500.0);
        const double k_eb = st.asds_active ? -0.024 : -0.015;
        Vec2 raw_st{k_eb * (err_xy[0] + 3.0 * st.eb_iip_vel_xy[0]) * q_taper * eb_ramp, k_eb * (err_xy[1] + 3.0 * st.eb_iip_vel_xy[1]) * q_taper * eb_ramp};
        const double sn = std::hypot(raw_st[0], raw_st[1]);
        if (sn > max_st && sn > 1e-6) raw_st = {raw_st[0] * max_st / sn, raw_st[1] * max_st / sn};
        const double a_eb = 1.0 - std::exp(-ctx.settings.control_dt_s / 0.65);
        st.eb_steer_deg = {st.eb_steer_deg[0] + a_eb * (raw_st[0] - st.eb_steer_deg[0]), st.eb_steer_deg[1] + a_eb * (raw_st[1] - st.eb_steer_deg[1])};
        dir_des = {v_retro[0] + deg2rad(st.eb_steer_deg[0]), v_retro[1] + deg2rad(st.eb_steer_deg[1]), v_retro[2]};
        dir_des = dir_des * (1.0 / std::max(norm3(dir_des), 1e-9));
    }

    V12AttitudeOpts aopt{};
    const double eb_q = smoothstep((q - 12'000.0) / 7'000.0);
    aopt.rate_limit_deg_s = 6.5; aopt.roll_rate_limit_deg_s = 7.0; aopt.roll_accel_limit_deg_s2 = 4.2;
    aopt.accel_limit_deg_s2 = st.asds_active ? (1.80 - 0.50 * eb_q) : 2.10;
    aopt.accel_guard_deg_s2 = st.asds_active ? (2.40 - 0.60 * eb_q) : 2.80;
    aopt.allow_fins = (est.fin_extension > 0.5) && (q >= 450.0);
    aopt.use_xy_torque_bias = (!in_ullage && (est.time_s - st.eb_ullage_end_s) > 1.2);
    aopt.has_engine_mask_7 = !in_ullage; aopt.engine_mask_7 = eb_mask;
    const auto att = attitude_allocate_v12(ctx, est, dir_des, thr, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.throttle_cmd = thr; cmd.active_engines = in_ullage ? 0 : eb_eng;
    cmd.gimbal_rad = att.gimbal_rad; cmd.rcs_torque_nm = att.rcs_torque_nm; cmd.fin_deflection_rad = att.fin_deflection_rad;
    cmd.deploy_fins = true; cmd.phase = abi::PhaseId::EntryBurn; cmd.has_engine_mask_7 = !in_ullage; cmd.engine_mask_7 = eb_mask;
    cmd.has_engine_throttles_7 = att.has_engine_throttles_7; cmd.engine_throttles_7 = att.engine_throttles_7;
    cmd.ullage_thrust_n = ullage_n; cmd.mission_mode = st.fdir.mission_mode; cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

[[nodiscard]] inline abi::ActuatorCommand3DCpp step_aero_glide_v12(const V12Context& ctx, const abi::EstimatedState3DCpp& est, double h_ignite_m) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::AeroGlide;
    const double h = est.pos_enu_m[2], mass = nominal_mass_kg(ctx, est);
    const Vec3 atm = ctx.forecast_atmo->at(h), v_air = air_velocity_enu(ctx, est);
    const double spd = norm3(v_air), q = 0.5 * atm[2] * spd * spd;

    if (est.time_s >= st.glide_last_iip_s + 0.24 - 1e-6) {
        const double dt_gi = est.time_s - st.glide_last_iip_s;
        const Vec3 iip3 = predict_iip_v12(ctx, est, 3, 0.0, {0.0, 0.0}, false, 150.0, 0.40);
        if (st.glide_has_prev_iip && dt_gi >= 0.05 && dt_gi <= 1.5) {
            const double a_v = 1.0 - std::exp(-dt_gi / 0.35);
            st.glide_iip_vel_xy[0] += a_v * (clamp_val((iip3[0] - st.glide_iip_xy[0]) / dt_gi, -120.0, 120.0) - st.glide_iip_vel_xy[0]);
            st.glide_iip_vel_xy[1] += a_v * (clamp_val((iip3[1] - st.glide_iip_xy[1]) / dt_gi, -120.0, 120.0) - st.glide_iip_vel_xy[1]);
        }
        st.glide_iip_xy = {iip3[0], iip3[1]}; st.glide_has_prev_iip = true; st.glide_last_iip_s = est.time_s;
    }
    Vec2 iip_eff = st.glide_iip_xy;
    if (st.glide_has_prev_iip) {
        const double dt_ex = clamp_val(est.time_s - st.glide_last_iip_s, 0.0, 0.24);
        iip_eff = {iip_eff[0] + 0.65 * st.glide_iip_vel_xy[0] * dt_ex, iip_eff[1] + 0.65 * st.glide_iip_vel_xy[1] * dt_ex};
    }
    if (!st.glide_has_iip_filt) {
        st.glide_iip_filt_xy = iip_eff; st.glide_has_iip_filt = true;
    } else {
        const double dx_f = iip_eff[0] - st.glide_iip_filt_xy[0], dy_f = iip_eff[1] - st.glide_iip_filt_xy[1];
        const double tau_iip = (st.glide_prev_blackout && !est.gps_blackout) ? 0.55 : 0.22;
        const double a_f = 1.0 - std::exp(-ctx.settings.control_dt_s / tau_iip);
        double sx = a_f * dx_f, sy = a_f * dy_f;
        const double max_s = ((st.glide_prev_blackout && !est.gps_blackout) || std::hypot(dx_f, dy_f) > 60.0 ? 180.0 : 520.0) * ctx.settings.control_dt_s;
        const double sn = std::hypot(sx, sy);
        if (sn > max_s && sn > 1e-9) { sx *= max_s / sn; sy *= max_s / sn; }
        st.glide_iip_filt_xy[0] += sx; st.glide_iip_filt_xy[1] += sy;
    }
    st.glide_prev_blackout = est.gps_blackout;
    iip_eff = st.glide_iip_filt_xy;

    const Vec3 v_retro = (spd > 5.0) ? (v_air * (-1.0 / spd)) : Vec3{0.0, 0.0, 1.0};
    Vec3 dir_des = v_retro;
    const bool any_fj = count_jammed_fins(st.fdir) > 0;

    if (st.fdir.mission_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
        const double h_above = std::max(h - h_ignite_m, 150.0), vz_dn = std::max(-est.vel_enu_m_s[2], 55.0);
        const double t_rem = clamp_val(h_above / vz_dn, 1.5, 45.0);
        Vec2 tgt = target_xy_enu(ctx, est.time_s + t_rem + 22.0);

        const double w_wl = 1.0 - smoothstep((h - 12'000.0) / 4'000.0);
        if (w_wl > 1e-6) {
            const gnc::TrajectoryPredParams tp_wl = make_traj_params_v12(ctx, est, 3);
            const double dense_w = clamp_val((st.drag_scale_est - 0.85) / 0.15, 0.0, 1.3);
            Vec3 w_gnd = forecast_wind_at(ctx, 150.0, est.time_s), w_mid = forecast_wind_at(ctx, 2'000.0, est.time_s);
            const Vec2 dw_g = gnc::eval_v100_wind_resid_xy(150.0, tp_wl), dw_m = gnc::eval_v100_wind_resid_xy(2'000.0, tp_wl);
            w_gnd[0] += dw_g[0]; w_gnd[1] += dw_g[1]; w_mid[0] += dw_m[0]; w_mid[1] += dw_m[1];
            const double k_wl = st.asds_active ? -3.6 : -2.6, lim_wl = st.asds_active ? 85.0 : 58.0;
            for (std::size_t ax = 0; ax < 2; ++ax) {
                if (w_gnd[ax] * w_mid[ax] > 0.0 || std::abs(w_gnd[ax]) >= 3.0) {
                    const double w_low = (w_gnd[ax] * w_mid[ax] <= 0.0) ? (0.85 * w_gnd[ax]) : (0.70 * w_gnd[ax] + 0.30 * w_mid[ax]);
                    tgt[ax] += w_wl * clamp_val(k_wl * w_low * dense_w, -lim_wl, lim_wl);
                }
            }
        }

        const double t_gl_eff = clamp_val(h_above / vz_dn, 4.0, 17.0);
        const double a_lift_deg = (q * kPi * ctx.vehicle.body_radius_m * ctx.vehicle.body_radius_m * std::max(ctx.vehicle.slender_lift_slope, 1.5) * deg2rad(1.0)) / std::max(mass, 5'000.0);
        const double k_gl = clamp_val(2.85 / std::max(0.5 * a_lift_deg * t_gl_eff * t_gl_eff, 6.0), 0.145, 0.35);
        double ex = iip_eff[0] - tgt[0], ey = iip_eff[1] - tgt[1];
        if ((!any_fj) && (!est.gps_blackout) && st.glide_has_prev_iip) {
            const double tau_zev = clamp_val(0.22 * t_rem, 0.55, 1.80) * (1.0 - smoothstep((q - 10'000.0) / 3'000.0));
            ex += clamp_val(tau_zev * st.glide_iip_vel_xy[0], -80.0, 80.0);
            ey += clamp_val(tau_zev * st.glide_iip_vel_xy[1], -80.0, 80.0);
        }

        const double mach = spd / std::sqrt(1.4 * kRAir * std::max(atm[0], 150.0)), dm = (mach - 1.06) / 0.26;
        const double w_trans = std::exp(-(dm * dm)) * smoothstep((q - 6'000.0) / 3'000.0), w_sup = smoothstep((mach - 0.88) / 0.34);
        const double r_abs = std::abs(rad2deg(coords::roll_angle_rad(est.quat_wxyz)));
        const double om_xy_deg = rad2deg(std::hypot(est.omega_body_rad_s[0], est.omega_body_rad_s[1]));
        const double r_stab = (1.0 - 0.45 * smoothstep((r_abs - 1.8) / 1.5)) * (1.0 - 0.45 * smoothstep((om_xy_deg - 2.0) / 1.5));
        const double hi_z_cap = 6.0 + ((any_fj ? 15.0 : 18.5) - 6.0) * (1.0 - smoothstep((h - 26'500.0) / 8'000.0));
        const double iip_err = std::hypot(st.glide_iip_xy[0] - tgt[0], st.glide_iip_xy[1] - tgt[1]);
        const double alpha_low = st.asds_active ? (7.5 + 7.0 * std::max(smoothstep((h - 2'200.0) / 1'400.0), smoothstep((iip_err - 140.0) / 160.0))) : 15.0;
        const double alpha_env = ((1.0 - w_sup) * 14.5 + w_sup * (st.asds_active ? 4.8 : 6.4)) * (1.0 - 0.88 * w_trans) * r_stab;
        double max_a = std::min({hi_z_cap, alpha_env, (st.asds_active ? 104.0 : 108.0) / std::max(q * 1e-3, 1.0), alpha_low, 15.0}) * smoothstep((h - (h_ignite_m + 280.0)) / 420.0);
        if (est.gps_blackout) max_a = std::min(max_a, 4.2 - 1.8 * smoothstep((q - 5'000.0) / 5'000.0));

        const double ramp = smoothstep((est.time_s - st.glide_start_s) / 1.80);
        Vec2 a_cmd{k_gl * ex * ramp, k_gl * ey * ramp};
        const double an = std::hypot(a_cmd[0], a_cmd[1]);
        if (an > max_a && an > 1e-6) a_cmd = {a_cmd[0] * max_a / an, a_cmd[1] * max_a / an};

        if (any_fj && q >= 400.0) {
            const double hi_q = smoothstep((q - 6'000.0) / 6'500.0), fj_cap = 6.5 - 3.5 * hi_q;
            for (std::size_t j = 0; j < 4; ++j) {
                if (st.fdir.fin_jammed[j]) {
                    const double dj = rad2deg(st.fdir.fin_jam_angles_rad[j]);
                    const std::size_t ax_j = (j < 2) ? 1 : 0;
                    const double lo_c = std::max(-fj_cap, dj - (12.5 - 2.5 * hi_q)), hi_c = std::min(fj_cap, dj + (12.5 - 2.5 * hi_q));
                    a_cmd[ax_j] = (lo_c <= hi_c) ? clamp_val(a_cmd[ax_j], lo_c, hi_c) : clamp_val(dj, -fj_cap, fj_cap);
                }
            }
            const double afn = std::hypot(a_cmd[0], a_cmd[1]);
            if (afn > fj_cap && afn > 1e-6) a_cmd = {a_cmd[0] * fj_cap / afn, a_cmd[1] * fj_cap / afn};
        }
        if (est.engine_throttle > 0.01) a_cmd = {0.0, 0.0};

        const double af = 1.0 - std::exp(-ctx.settings.control_dt_s / (any_fj ? 0.18 : 0.55));
        st.glide_alpha_deg = {st.glide_alpha_deg[0] + af * (a_cmd[0] - st.glide_alpha_deg[0]), st.glide_alpha_deg[1] + af * (a_cmd[1] - st.glide_alpha_deg[1])};
        if (any_fj && q >= 400.0) {
            const double hi_q = smoothstep((q - 6'000.0) / 6'500.0), fj_sc = 6.5 - 3.5 * hi_q;
            const double gn = std::hypot(st.glide_alpha_deg[0], st.glide_alpha_deg[1]);
            if (gn > fj_sc && gn > 1e-6) st.glide_alpha_deg = {st.glide_alpha_deg[0] * fj_sc / gn, st.glide_alpha_deg[1] * fj_sc / gn};
        }

        const double ax_r = deg2rad(st.glide_alpha_deg[0]), ay_r = deg2rad(st.glide_alpha_deg[1]), a_mag = std::hypot(ax_r, ay_r);
        if (a_mag > 1e-6) {
            Vec3 ex_t{1.0 - v_retro[0] * v_retro[0], -v_retro[1] * v_retro[0], -v_retro[2] * v_retro[0]};
            ex_t = ex_t * (1.0 / std::max(norm3(ex_t), 1e-9));
            Vec3 ey_t = v3_cross(v_retro, ex_t);
            ey_t = ey_t * (1.0 / std::max(norm3(ey_t), 1e-9));
            dir_des = v_retro * std::cos(a_mag) + ((ex_t * ax_r + ey_t * ay_r) * (std::sin(a_mag) / a_mag));
        }
    }

    V12AttitudeOpts aopt{};
    const double hi_q_gl = any_fj ? 0.0 : smoothstep((q - 6'000.0) / 7'000.0);
    const double roll_err_gl = std::abs(rad2deg(coords::roll_angle_rad(est.quat_wxyz)));
    const double roll_rate_gl = std::abs(rad2deg(est.omega_body_rad_s[2]));
    const double om_xy_gl = rad2deg(std::hypot(est.omega_body_rad_s[0], est.omega_body_rad_s[1]));
    double gl_acc_lim = 1.12 - (st.asds_active ? 0.42 : 0.34) * hi_q_gl;
    double gl_acc_guard = 1.45 - (st.asds_active ? 0.50 : 0.42) * hi_q_gl;
    if (!any_fj) {
        const double r_urge = std::max(smoothstep((roll_err_gl - 0.25) / 0.65), smoothstep((roll_rate_gl - 0.40) / 0.80));
        gl_acc_guard = std::max(gl_acc_guard, (st.asds_active ? 1.15 : 1.30) + 0.60 * r_urge + 0.85 * smoothstep((roll_rate_gl - 1.50) / 0.80));
    } else if (roll_err_gl > 0.8 || roll_rate_gl > 1.5) {
        gl_acc_guard = std::max(gl_acc_guard, (st.fdir.has_fj_time && (est.time_s - st.fdir.fj_detected_time_s) > 1.0) ? 2.9 : 2.25);
    }
    aopt.rate_limit_deg_s = 8.0; aopt.roll_rate_limit_deg_s = any_fj ? 10.0 : 7.5;
    aopt.accel_limit_deg_s2 = any_fj ? 2.0 : gl_acc_lim;
    aopt.roll_accel_limit_deg_s2 = any_fj ? 9.5 : 5.5;
    aopt.accel_guard_deg_s2 = any_fj ? std::max(gl_acc_guard, 3.2) : gl_acc_guard;
    aopt.rcs_deadband_nm = any_fj ? 3'500.0 : ((q > 1'000.0) ? (5'000.0 * smoothstep((est.fin_extension - 0.10) / 0.35) * (1.0 - std::max(smoothstep((om_xy_gl - 0.50) / 0.50), smoothstep((roll_rate_gl - 0.20) / 0.25)))) : 0.0);
    aopt.allow_fins = true; aopt.use_xy_torque_bias = true;
    const auto att = attitude_allocate_v12(ctx, est, dir_des, 0.0, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.rcs_torque_nm = att.rcs_torque_nm; cmd.fin_deflection_rad = att.fin_deflection_rad;
    cmd.deploy_fins = true; cmd.phase = abi::PhaseId::AeroGlide;
    cmd.mission_mode = st.fdir.mission_mode; cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

}  // namespace dm100::fsw::v12
