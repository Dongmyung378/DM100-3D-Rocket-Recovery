#pragma once

/// DM100-R v12.0 Clean-Sheet Modular GNC — Causal FDIR, Attitude Control & All-Phase Allocator.
/// Zero legacy flags, zero heap, exact fsw_allocator fin-feather / fin-jam contract.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "dm100/fsw/v12_clean/v12_types.hpp"
namespace dm100::fsw::v12 {
struct V12AttitudeOpts {
    double rate_limit_deg_s{10.0}, fb_rate_limit_deg_s{0.0}, roll_rate_limit_deg_s{8.0};
    double accel_limit_deg_s2{4.0}, roll_accel_limit_deg_s2{6.0}, accel_guard_deg_s2{5.0};
    bool allow_fins{false}, force_passive_fins{false}, has_thrust_tilt{false};
    bool use_xy_torque_bias{false}, roll_rate_damp_only{false}, has_engine_mask_7{false};
    Vec2 thrust_tilt_body_xy{0.0, 0.0};
    Vec3 target_omega_body_rad_s{0.0, 0.0, 0.0};
    std::array<bool, 7> engine_mask_7{};
    double gimbal_soft_limit_rad{0.0}, term_kp_w{0.0}, kp_xy_scale{1.0}, kd_xy_scale{1.0};
    double vb_gimbal_max_step_deg{1.0}, rcs_deadband_nm{0.0};
};
struct V12AttitudeOut {
    Vec2 gimbal_rad{0.0, 0.0};
    Vec3 rcs_torque_nm{0.0, 0.0, 0.0};
    Vec4 fin_deflection_rad{0.0, 0.0, 0.0, 0.0};
    bool has_engine_throttles_7{false};
    std::array<double, 7> engine_throttles_7{};
};
inline void fdir_record_command(V12FdirState& fd, const abi::ActuatorCommand3DCpp& cmd) noexcept {
    fd.latest_throttle_cmd = cmd.throttle_cmd;
    if (fd.fifo_count < V12FdirState::kFifoCap) {
        fd.cmd_fifo[(fd.fifo_head + fd.fifo_count) % V12FdirState::kFifoCap] = cmd;
        ++fd.fifo_count;
    } else {
        fd.cmd_fifo[fd.fifo_head] = cmd;
        fd.fifo_head = (fd.fifo_head + 1) % V12FdirState::kFifoCap;
    }
}
inline void fdir_update_latest_fin_cmd(V12FdirState& fd, const Vec4& fin_rad) noexcept {
    if (fd.fifo_count == 0) return;
    fd.cmd_fifo[(fd.fifo_head + fd.fifo_count - 1) % V12FdirState::kFifoCap].fin_deflection_rad = fin_rad;
}
[[nodiscard]] inline const abi::ActuatorCommand3DCpp* fdir_delayed_cmd(const V12FdirState& fd) noexcept {
    const int idx = static_cast<int>(fd.fifo_count) - 1 - fd.delay_steps;
    return (fd.fifo_count == 0 || idx < 0) ? nullptr
                                           : &fd.cmd_fifo[(fd.fifo_head + static_cast<std::size_t>(idx)) % V12FdirState::kFifoCap];
}
[[nodiscard]] inline int count_failed_engines(const V12FdirState& fd) noexcept {
    int c = 0;
    for (bool b : fd.engine_failed) { if (b) ++c; }
    return c;
}
[[nodiscard]] inline int count_jammed_fins(const V12FdirState& fd) noexcept {
    int c = 0;
    for (bool b : fd.fin_jammed) { if (b) ++c; }
    return c;
}
[[nodiscard]] inline abi::FdirStateId current_fdir_state_id(const V12FdirState& fd) noexcept {
    const bool eo = count_failed_engines(fd) > 0, fj = count_jammed_fins(fd) > 0;
    if (eo && fj) return abi::FdirStateId::MultiFault;
    if (fj) return abi::FdirStateId::FinJam;
    if (eo) return (fd.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort) ? abi::FdirStateId::EngineOutAbort : abi::FdirStateId::EngineOutRtls;
    return abi::FdirStateId::Nominal;
}
inline void evaluate_ascent_eo_mode(const V12Context& ctx, const abi::TelemetryPacket3DCpp& pkt, const abi::EstimatedState3DCpp& est) noexcept {
    auto& fd = ctx.st.fdir;
    if (!pkt.upper_attached) return;
    const int n_healthy = 7 - count_failed_engines(fd);
    auto latch_abort = [&]() noexcept {
        fd.mission_mode = abi::MissionModeId::DownrangeSplashdownAbort;
        if (!fd.has_abort_time) { fd.has_abort_time = true; fd.abort_triggered_time_s = pkt.time_s; }
    };
    if (n_healthy <= 4) { latch_abort(); return; }
    const double v_rel = norm3(est.vel_enu_m_s), alt_m = std::max(0.0, est.pos_enu_m[2]);
    const double dv_kin = std::max(0.0, (ctx.st.asds_active ? 1'620.0 : 1'420.0) - v_rel);
    const double dv_pot = std::max(0.0, 58'000.0 - alt_m) * local_gravity_m_s2(ctx, alt_m) / std::max(v_rel + 400.0, 600.0);
    const double dv_rem = dv_kin + 0.5 * dv_pot + ((n_healthy >= 6) ? 0.28 : 0.48) * dv_kin;
    const double isp_eff = ctx.vehicle.sea_level_isp_s + 24.0 * clamp_val(alt_m / 30'000.0, 0.0, 1.0);
    const double m_burn = nominal_mass_kg(ctx, est) * (1.0 - std::exp(-dv_rem / std::max(isp_eff * kG0, 100.0)));
    if ((pkt.main_propellant_kg - m_burn) < (ctx.st.asds_active ? 6'200.0 : 8'400.0)) latch_abort();
}
/// 50 Hz Causal Engine-Out & Hinge-Saturation-Immune Fin-Jam FDIR update (0 EO_FP / 0 FinJamFP).
inline void update_fdir_50hz(const V12Context& ctx, const abi::TelemetryPacket3DCpp& pkt, const abi::EstimatedState3DCpp& est, double q_pa) noexcept {
    auto& fd = ctx.st.fdir;
    if (!fd.has_last_t) {
        fd.has_last_t = true; fd.last_t_s = pkt.time_s;
        fd.fin_fast_rad = fd.fin_slow_rad = fd.prev_fin_meas_rad = pkt.fin_deflection_rad;
        fd.mission_mode = ctx.st.asds_active ? abi::MissionModeId::Asds : abi::MissionModeId::Rtls;
        return;
    }
    const double dt = std::max(0.0, pkt.time_s - fd.last_t_s);
    fd.last_t_s = pkt.time_s;
    if (dt <= 1e-6 || pkt.touchdown_detected) return;
    const auto* cmd = fdir_delayed_cmd(fd);
    if (cmd == nullptr) { fd.prev_fin_meas_rad = pkt.fin_deflection_rad; return; }
    // 1. Engine-Out FDIR (7-engine median Pc + nozzle-lever torque corroboration)
    std::array<bool, 7> act{};
    std::array<double, 7> cmd_per{};
    const bool burning = (cmd->throttle_cmd > 0.04) && (fd.latest_throttle_cmd > 0.04) && (est.engine_throttle > 0.06) &&
                         (pkt.main_propellant_kg > 140.0) && (est.main_propellant_kg > 140.0);
    if (burning) {
        const auto mask = cmd->has_engine_mask_7 ? cmd->engine_mask_7 : abi::default_engine_mask_for_count(cmd->active_engines);
        int n_on = 0;
        for (int i = 0; i < 7; ++i) { if (mask[static_cast<std::size_t>(i)]) ++n_on; }
        if (n_on != fd.prev_n_act_cmd) { fd.restart_wait_s = pkt.upper_attached ? 0.15 : 0.40; fd.prev_n_act_cmd = n_on; }
        if (fd.restart_wait_s > 0.0) {
            fd.restart_wait_s = std::max(0.0, fd.restart_wait_s - dt);
        } else if (n_on > 0) {
            for (std::size_t i = 0; i < 7; ++i) {
                if (mask[i] && !fd.engine_failed[i]) {
                    act[i] = true;
                    cmd_per[i] = cmd->has_engine_throttles_7 ? clamp_val(cmd->engine_throttles_7[i], 0.0, 1.0)
                                                             : clamp_val(cmd->throttle_cmd * (7.0 / n_on), 0.0, 1.0);
                }
            }
        }
    } else {
        fd.prev_n_act_cmd = 0; fd.restart_wait_s = 0.0;
    }

    const double a_eng = 1.0 - std::exp(-dt / std::max(ctx.vehicle.nominal_engine_tau_s, 0.045));
    const double a_pc = 1.0 - std::exp(-dt / 0.030);
    double active_pc[7]{};
    int n_steady = 0;
    for (std::size_t i = 0; i < 7; ++i) {
        fd.eng_on_timer[i] = act[i] ? (fd.eng_on_timer[i] + dt) : 0.0;
        fd.eng_thr_hat[i] += (cmd_per[i] - fd.eng_thr_hat[i]) * a_eng;
        fd.eng_pc_hat[i] += (fd.eng_thr_hat[i] - fd.eng_pc_hat[i]) * a_pc;
        if (pkt.has_chamber_p_7 && act[i] && fd.eng_on_timer[i] >= 0.45 && fd.eng_pc_hat[i] >= 0.28)
            active_pc[n_steady++] = pkt.engine_chamber_pressure_ratio_7[i];
    }
    if (pkt.has_chamber_p_7 && (!pkt.hold_down_clamped) && (!pkt.packet_dropped) && burning) {
        double med_pc = 0.0;
        if (n_steady >= 3) {
            for (int a = 1; a < n_steady; ++a) {
                const double key = active_pc[a];
                int b = a - 1;
                while (b >= 0 && active_pc[b] > key) { active_pc[b + 1] = active_pc[b]; --b; }
                active_pc[b + 1] = key;
            }
            med_pc = active_pc[n_steady / 2];
        }
        const double a_dist = norm3(est.accel_bias_world_m_s2), tb_xy = std::hypot(est.torque_bias_body_nm[0], est.torque_bias_body_nm[1]);
        for (std::size_t i = 0; i < 7; ++i) {
            if (fd.engine_failed[i] || !act[i] || fd.eng_on_timer[i] < 0.45 || fd.eng_pc_hat[i] < 0.28) { fd.eng_low_cnt[i] = 0; continue; }
            const double p_m = pkt.engine_chamber_pressure_ratio_7[i];
            const double r_hat = p_m / std::max(fd.eng_pc_hat[i], 1e-6), r_med = (med_pc >= 0.25) ? (p_m / med_pc) : 1.0;
            bool corrob = (a_dist > 0.28) || (tb_xy > 6'000.0);
            if (i >= 1 && tb_xy > 4'000.0) {
                const double nx = abi::kEngineNozzleXyM[i][0], ny = abi::kEngineNozzleXyM[i][1];
                if (((-ny * est.torque_bias_body_nm[0]) + (nx * est.torque_bias_body_nm[1])) > 0.0) corrob = true;
            }
            if (((r_hat < 0.62) || (n_steady >= 3 && r_med < 0.68)) && (corrob || r_hat < 0.35)) {
                if (++fd.eng_low_cnt[i] >= 2) {
                    fd.engine_failed[i] = true;
                    if (!fd.has_eo_time) { fd.has_eo_time = true; fd.eo_detected_time_s = pkt.time_s; }
                    if (pkt.upper_attached) evaluate_ascent_eo_mode(ctx, pkt, est);
                }
            } else {
                fd.eng_low_cnt[i] = 0;
            }
        }
    }

    // 2. Fast `< 0.12 s` Interval + Roll-Corroborated Fin-Jam FDIR & Live Hardover Angle Tracker (0 FinJamFP)
    if (pkt.upper_attached || pkt.fin_extension < 0.96) {
        fd.fin_fast_rad = fd.fin_slow_rad = fd.prev_fin_meas_rad = pkt.fin_deflection_rad;
        fd.prev_om_z_rad_s = pkt.omega_body_rad_s[2];
        fd.fin_mismatch_cnt = {0, 0, 0, 0}; fd.fin_deploy_ready_s = -1.0;
        return;
    }
    if (fd.fin_deploy_ready_s < 0.0) fd.fin_deploy_ready_s = pkt.time_s;
    const double fin_lim = deg2rad(ctx.vehicle.fin_deflection_limit_deg), fin_rate = deg2rad(ctx.vehicle.fin_deflection_rate_deg_s);
    const double tau_nom = std::max(ctx.vehicle.fin_actuator_tau_s, 0.015);
    const double a_fast = 1.0 - std::exp(-dt / (0.70 * tau_nom)), a_slow = 1.0 - std::exp(-dt / (1.38 * tau_nom));
    const double max_df_f = fin_rate * 1.12 * dt, max_df_s = fin_rate * 0.88 * dt;
    for (std::size_t i = 0; i < 4; ++i) {
        const double u_c = clamp_val(cmd->fin_deflection_rad[i], -fin_lim, fin_lim);
        fd.fin_fast_rad[i] = clamp_val(fd.fin_fast_rad[i] + clamp_val((u_c - fd.fin_fast_rad[i]) * a_fast, -max_df_f, max_df_f), -fin_lim, fin_lim);
        fd.fin_slow_rad[i] = clamp_val(fd.fin_slow_rad[i] + clamp_val((u_c - fd.fin_slow_rad[i]) * a_slow, -max_df_s, max_df_s), -fin_lim, fin_lim);
    }
    if (pkt.packet_dropped) return;  // Never run residual detection against stale dropped telemetry!
    const double om_z_now = pkt.omega_body_rad_s[2];
    const double om_z_acc_deg_s2 = rad2deg((om_z_now - fd.prev_om_z_rad_s) / std::max(dt, 1e-4));
    fd.prev_om_z_rad_s = om_z_now;
    const bool eo_quiet = (!fd.has_eo_time) || ((pkt.time_s - fd.eo_detected_time_s) > 0.80);
    const bool lb_fj_win = (ctx.st.phase == abi::PhaseId::LandingBurn) && (est.pos_enu_m[2] > 250.0) &&
                           (ctx.st.lb_start_s >= 0.0) && ((pkt.time_s - ctx.st.lb_start_s) < 15.0);
    const bool allow_fj = ((ctx.st.phase == abi::PhaseId::AeroGlide) || lb_fj_win) &&
                          ((pkt.time_s - fd.fin_deploy_ready_s) > 0.40) && (q_pa >= 1'200.0) && eo_quiet;

    std::array<double, 4> env_err{0.0, 0.0, 0.0, 0.0}, signed_err{0.0, 0.0, 0.0, 0.0};
    constexpr double kFinRollSgn[4] = {1.0, -1.0, -1.0, 1.0};
    const double lead_jam_s = std::min(2.50, 1.40 + 0.85 * static_cast<double>(fd.delay_steps)) * dt;
    int n_exceed = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const double meas = pkt.fin_deflection_rad[i];
        if (fd.fin_jammed[i]) {
            const double v_raw = clamp_val((meas - fd.prev_fin_meas_rad[i]) / std::max(dt, 1e-4), -fin_rate, fin_rate);
            fd.fin_jam_vel_rad_s[i] = (std::abs(meas - fd.prev_fin_meas_rad[i]) < deg2rad(0.18)) ? (0.30 * fd.fin_jam_vel_rad_s[i]) : (0.55 * fd.fin_jam_vel_rad_s[i] + 0.45 * v_raw);
            fd.fin_jam_angles_rad[i] = clamp_val(meas + fd.fin_jam_vel_rad_s[i] * lead_jam_s, -fin_lim, fin_lim);
            fd.fin_mismatch_cnt[i] = 0;
            continue;
        }
        const double lo = std::min(fd.fin_fast_rad[i], fd.fin_slow_rad[i]) - deg2rad(0.18);
        const double hi = std::max(fd.fin_fast_rad[i], fd.fin_slow_rad[i]) + deg2rad(0.18);
        env_err[i] = (meas < lo) ? (lo - meas) : ((meas > hi) ? (meas - hi) : 0.0);
        signed_err[i] = meas - 0.5 * (fd.fin_fast_rad[i] + fd.fin_slow_rad[i]);
        if (env_err[i] > deg2rad(0.85)) ++n_exceed;
    }
    const int n_already_jam = count_jammed_fins(fd);
    for (std::size_t i = 0; i < 4; ++i) {
        if (fd.fin_jammed[i] || !allow_fj) { fd.fin_mismatch_cnt[i] = fd.fin_frozen_cnt[i] = 0; continue; }
        // Fix #3a: Once 1 fin is jammed, require strict frozen-fin proof below hinge-sat limit so
        // hinge-saturated healthy fins NEVER cascade into [T,T,T,T] (root cause of s2-fj tip_over)!
        if (n_already_jam >= 1) {
            const double meas_i = pkt.fin_deflection_rad[i], cmd_i = clamp_val(cmd->fin_deflection_rad[i], -fin_lim, fin_lim);
            const bool frozen = (std::abs(meas_i - fd.prev_fin_meas_rad[i]) < deg2rad(0.08)) &&
                                (std::abs(cmd_i - meas_i) > deg2rad(3.5)) && (std::abs(meas_i) < deg2rad(12.0));
            fd.fin_frozen_cnt[i] = frozen ? (fd.fin_frozen_cnt[i] + 1) : 0;
            if (fd.fin_frozen_cnt[i] >= 6) { fd.fin_jammed[i] = true; fd.fin_jam_angles_rad[i] = meas_i; fd.fin_jam_vel_rad_s[i] = 0.0; }
            continue;
        }
        if (n_exceed != 1) { fd.fin_mismatch_cnt[i] = 0; continue; }
        double max_other = 0.0;
        for (std::size_t k = 0; k < 4; ++k) { if (k != i && !fd.fin_jammed[k]) max_other = std::max(max_other, env_err[k]); }
        const double u_c_i = clamp_val(cmd->fin_deflection_rad[i], -fin_lim, fin_lim);
        const bool active_track = (std::abs(u_c_i - pkt.fin_deflection_rad[i]) < std::abs(u_c_i - fd.prev_fin_meas_rad[i]) - deg2rad(0.55)) &&
                                  (std::abs(est.omega_body_rad_s[2]) < deg2rad(2.5));
        const bool isolated = (env_err[i] > 2.2 * max_other + deg2rad(0.45));
        const bool roll_corrob = isolated && (!active_track) && (kFinRollSgn[i] * signed_err[i] * om_z_acc_deg_s2 > 0.0) && (std::abs(om_z_acc_deg_s2) > 6.0) && (env_err[i] > deg2rad(0.85));
        const bool strong_iso = isolated && (!active_track) && (env_err[i] > deg2rad(1.25));
        if (roll_corrob || (strong_iso && (++fd.fin_mismatch_cnt[i] >= 2))) {
            fd.fin_jammed[i] = true;
            const double v0 = clamp_val((pkt.fin_deflection_rad[i] - fd.prev_fin_meas_rad[i]) / std::max(dt, 1e-4), -fin_rate, fin_rate);
            fd.fin_jam_vel_rad_s[i] = (std::abs(pkt.fin_deflection_rad[i] - fd.prev_fin_meas_rad[i]) > deg2rad(0.24)) ? v0 : 0.0;
            fd.fin_jam_angles_rad[i] = clamp_val(pkt.fin_deflection_rad[i] + fd.fin_jam_vel_rad_s[i] * lead_jam_s, -fin_lim, fin_lim);
            if (!fd.has_fj_time) { fd.has_fj_time = true; fd.fj_detected_time_s = pkt.time_s; }
        } else if (!strong_iso) {
            fd.fin_mismatch_cnt[i] = std::max(0, fd.fin_mismatch_cnt[i] - 1);
        }
    }
    fd.prev_fin_meas_rad = pkt.fin_deflection_rad;
}

/// 50 Hz CSI-Nyquist-Certified 2-Axis Eigenaxis Attitude Controller + All-Phase Allocator.
[[nodiscard]] inline V12AttitudeOut attitude_allocate_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est, const Vec3& dir_des_enu, double throttle_total, const V12AttitudeOpts& opts
) noexcept {
    const double mass = nominal_mass_kg(ctx, est);
    const auto mp = abi::mass_properties_3d(
        mass, est.gear_extension, ctx.vehicle, est.upper_attached, 0.0, 1.0, -1.0,
        ctx.gnc_v2.use_dual_tank_mass_props, ctx.gnc_v2.use_dual_tank_mass_props ? est.rcs_propellant_kg : -1.0
    );
    const Vec3 I_low{0.97 * mp.inertia_diag_kg_m2[0], 0.97 * mp.inertia_diag_kg_m2[1], 0.97 * mp.inertia_diag_kg_m2[2]};
    const double cg = mp.cg_station_m, lever = std::max(cg - ctx.vehicle.nozzle_station_m, 1.0);
    const Vec3 atm = ctx.forecast_atmo->at(est.pos_enu_m[2]);
    const double t_k = atm[0], p_pa = atm[1], rho = atm[2];
    const Vec3 w_fc = forecast_wind_at(ctx, est.pos_enu_m[2], est.time_s);
    const Vec4 q_est = coords::normalize_quat_wxyz(est.quat_wxyz, true);
    const Mat3 r_wb = coords::quat_to_rotmat(q_est);

    int n_act_m = 0;
    if (opts.has_engine_mask_7) { for (bool b : opts.engine_mask_7) { if (b) ++n_act_m; } }
    if (n_act_m <= 0) n_act_m = (throttle_total > 0.50) ? 7 : ((throttle_total > 0.20) ? 3 : 1);
    const int n_cur_m = (est.active_engines > 0) ? est.active_engines : n_act_m;
    const double f1_full = single_engine_thrust_n(ctx.vehicle, p_pa, 1.0);
    const double cmd_t = (throttle_total > 1e-4) ? (static_cast<double>(n_act_m) * single_engine_thrust_n(ctx.vehicle, p_pa, clamp_val(throttle_total * (7.0 / n_act_m), 0.0, 1.2))) : 0.0;
    const double cur_t = (est.engine_throttle > 1e-4) ? (static_cast<double>(n_cur_m) * single_engine_thrust_n(ctx.vehicle, p_pa, clamp_val(est.engine_throttle * (7.0 / n_cur_m), 0.0, 1.2))) : 0.0;
    const double fut_t = cmd_t + (cur_t - cmd_t) * std::exp(-ctx.settings.control_dt_s / ctx.vehicle.nominal_engine_tau_s);
    const double t_sizing = (throttle_total <= 1e-3 || (est.engine_throttle < 1e-3 && throttle_total > 0.0)) ? 0.0 : std::max(cur_t, fut_t);

    // Match fsw_estimator tau_model 100%: drag_scale=1.0, extra_w=0, exact SRP drag/CP shift!
    double srp_drag_mult = 1.0, srp_cp_shift = 0.0;
    if (ctx.gnc_v2.use_srp_iip_feedforward && (!est.upper_attached) && est.engine_throttle >= 1e-3) {
        const double t_srp_mid = (throttle_total > 1e-3) ? (0.5 * (cur_t + fut_t)) : cur_t;
        if (t_srp_mid > 1.0) {
            const Vec3 v_air_s{est.vel_enu_m_s[0] - w_fc[0], est.vel_enu_m_s[1] - w_fc[1], est.vel_enu_m_s[2] - w_fc[2]};
            const double spd_s = norm3(v_air_s);
            if (spd_s > 1.0) {
                const double q_s = 0.5 * rho * spd_s * spd_s;
                const double mach_s = spd_s / std::sqrt(1.4 * kRAir * std::max(t_k, 150.0));
                const double vz_b_s = r_wb[2] * v_air_s[0] + r_wb[5] * v_air_s[1] + r_wb[8] * v_air_s[2];
                srp_drag_mult = sys::srp_nominal_drag_multiplier(mach_s, vz_b_s, t_srp_mid, q_s, ctx.vehicle.body_radius_m, ctx.gnc_v2.srp_nominal_eta, false);
                srp_cp_shift = sys::srp_nominal_cp_shift_m(mach_s, vz_b_s, t_srp_mid, q_s, ctx.vehicle.body_radius_m, -1.4, 2.0, false);
            }
        }
    }
    const auto ba = forces::compute_body_aero_3d_precomp(
        atm, w_fc, est.vel_enu_m_s, r_wb, est.omega_body_rad_s, cg, ctx.force_params, 1.0,
        est.upper_attached, {0.0, 0.0, 0.0}, srp_drag_mult, srp_cp_shift, {0.0, 0.0, 0.0}, 0.0
    );

    const double dn_des = norm3(dir_des_enu);
    const Vec3 z_des = (dn_des > 1e-9) ? (dir_des_enu * (1.0 / dn_des)) : Vec3{0.0, 0.0, 1.0};
    const Vec3 d_b = m3_tmul_v3(r_wb, z_des);
    const double s_xy = std::hypot(d_b[0], d_b[1]), ang = std::atan2(s_xy, clamp_val(d_b[2], -1.0, 1.0));
    Vec3 e_att{0.0, 0.0, opts.roll_rate_damp_only ? 0.0 : -coords::roll_angle_az_rad(q_est, ctx.gnc_v2.launch_azimuth_deg)};
    if (s_xy > 1e-6) { e_att[0] = ang * (-d_b[1] / s_xy); e_att[1] = ang * (d_b[0] / s_xy); }
    else if (d_b[2] < 0.0) { e_att[1] = kPi; }

    double kp_xy = 0.48, kd_xy = 1.42;
    if (est.upper_attached) {
        const double u_q = clamp_val(ba.q_pa / 34'000.0, 0.0, 1.0);
        kp_xy = (0.35 + 0.37 * u_q) * opts.kp_xy_scale; kd_xy = (1.12 + 0.43 * u_q) * opts.kd_xy_scale;
    } else {
        kp_xy = (0.48 + 0.44 * opts.term_kp_w) * opts.kp_xy_scale;
        const double kd_base = (opts.fb_rate_limit_deg_s > 0.0) ? (ctx.st.asds_active ? 1.85 : 1.80) : 1.42;
        kd_xy = (kd_base + 0.55 * opts.term_kp_w) * opts.kd_xy_scale;
    }
    const double kp_z = opts.roll_rate_damp_only ? 0.0 : 1.10;
    const double kd_z = 2.70;
    const double r_lim_xy = deg2rad(opts.rate_limit_deg_s), r_lim_z = deg2rad(opts.roll_rate_limit_deg_s);
    const double fb_lim_xy = (opts.fb_rate_limit_deg_s > 0.0) ? std::min(r_lim_xy, deg2rad(opts.fb_rate_limit_deg_s)) : r_lim_xy;
    const bool any_fj_a = count_jammed_fins(ctx.st.fdir) > 0;
    double roll_a_lim_deg = opts.roll_accel_limit_deg_s2;
    if (any_fj_a && ctx.st.fdir.has_fj_time && ba.q_pa >= 8'000.0 && ((est.time_s - ctx.st.fdir.fj_detected_time_s) <= 2.50 || ba.q_pa >= 15'500.0)) {
        roll_a_lim_deg = std::min(roll_a_lim_deg, 0.95 + 1.65 * smoothstep((std::abs(rad2deg(e_att[2])) - 1.5) / 1.1) + 2.40 * smoothstep((std::abs(rad2deg(e_att[2])) - 2.3) / 0.9));
    }
    const double a_lim_xy = deg2rad(opts.accel_limit_deg_s2), a_lim_z = deg2rad(roll_a_lim_deg);
    const Vec3 kp_vec{kp_xy, kp_xy, kp_z}, kd_vec{kd_xy, kd_xy, kd_z}, r_lims{r_lim_xy, r_lim_xy, r_lim_z};
    const Vec3 fb_lims{fb_lim_xy, fb_lim_xy, r_lim_z}, a_lims{a_lim_xy, a_lim_xy, a_lim_z};

    Vec3 om_cmd{0.0, 0.0, 0.0};
    for (std::size_t ax = 0; ax < 3; ++ax) {
        const double e = e_att[ax], stop_r = std::sqrt(2.0 * 0.78 * a_lims[ax] * std::abs(e));
        const double fb_r = (e >= 0.0 ? 1.0 : -1.0) * std::min({fb_lims[ax], kp_vec[ax] * std::abs(e), stop_r});
        om_cmd[ax] = clamp_val(opts.target_omega_body_rad_s[ax] + fb_r, -r_lims[ax], r_lims[ax]);
    }
    const double om_xy_n = std::hypot(om_cmd[0], om_cmd[1]);
    if (om_xy_n > r_lim_xy && om_xy_n > 1e-12) { om_cmd[0] *= r_lim_xy / om_xy_n; om_cmd[1] *= r_lim_xy / om_xy_n; }
    Vec3 alpha_des{
        clamp_val(kd_vec[0] * (om_cmd[0] - est.omega_body_rad_s[0]), -a_lim_xy, a_lim_xy),
        clamp_val(kd_vec[1] * (om_cmd[1] - est.omega_body_rad_s[1]), -a_lim_xy, a_lim_xy),
        clamp_val(kd_vec[2] * (om_cmd[2] - est.omega_body_rad_s[2]), -a_lim_z, a_lim_z),
    };
    const double a_xy_n = std::hypot(alpha_des[0], alpha_des[1]);
    if (a_xy_n > a_lim_xy && a_xy_n > 1e-12) { alpha_des[0] *= a_lim_xy / a_xy_n; alpha_des[1] *= a_lim_xy / a_xy_n; }
    const double a_tot_n = norm3(alpha_des);
    const bool any_eo = count_failed_engines(ctx.st.fdir) > 0, any_fj = count_jammed_fins(ctx.st.fdir) > 0;
    const double hi_q_pwr = (!est.upper_attached && throttle_total > 0.05 && ba.q_pa >= 1'500.0) ? smoothstep((ba.q_pa - 1'500.0) / 3'500.0) : 0.0;
    const double vec_cap = deg2rad(std::min(opts.accel_guard_deg_s2, est.upper_attached ? 4.2 : ((opts.has_thrust_tilt && ba.q_pa < 600.0 ? 8.2 : 5.5) - 1.0 * hi_q_pwr)));
    if (a_tot_n > vec_cap && a_tot_n > 1e-12) {
        if (est.upper_attached && std::abs(alpha_des[2]) < 0.85 * vec_cap) {
            const double xy_bud = std::sqrt(std::max(0.0, vec_cap * vec_cap - alpha_des[2] * alpha_des[2]));
            if (a_xy_n > 1e-12) { alpha_des[0] *= xy_bud / a_xy_n; alpha_des[1] *= xy_bud / a_xy_n; }
        } else { alpha_des = alpha_des * (vec_cap / a_tot_n); }
    }
    const Vec3 gyro_ff{
        (I_low[2] - I_low[1]) * est.omega_body_rad_s[1] * est.omega_body_rad_s[2],
        (I_low[0] - I_low[2]) * est.omega_body_rad_s[2] * est.omega_body_rad_s[0],
        (I_low[1] - I_low[0]) * est.omega_body_rad_s[0] * est.omega_body_rad_s[1],
    };

    Vec3 btau_b = ba.tau_body_nm;
    if (opts.has_engine_mask_7 && est.engine_throttle >= 1e-3) {
        const double t_asym = (throttle_total > 1e-3) ? (0.5 * (cur_t + fut_t)) : cur_t;
        int n_live = 0;
        for (std::size_t i = 0; i < 7; ++i) { if (opts.engine_mask_7[i] && (!ctx.st.fdir.engine_failed[i])) ++n_live; }
        if (t_asym > 1.0 && n_live > 0) {
            const double g_lim = deg2rad(ctx.vehicle.gimbal_limit_deg);
            double gy = est.gimbal_rad[0], gx = est.gimbal_rad[1], gm = std::hypot(gy, gx);
            if (gm > g_lim && gm > 1e-12) { gy *= g_lim / gm; gx *= g_lim / gm; gm = g_lim; }
            const double sg = (gm > 1e-12) ? (std::sin(gm) / gm) : 1.0, tp = t_asym / static_cast<double>(n_live);
            const double tx_i = tp * gy * sg, ty_i = tp * gx * sg, tz_i = tp * std::cos(gm);
            for (std::size_t i = 0; i < 7; ++i) {
                if (opts.engine_mask_7[i] && (!ctx.st.fdir.engine_failed[i])) {
                    const double nx = abi::kEngineNozzleXyM[i][0], ny = abi::kEngineNozzleXyM[i][1];
                    btau_b[0] += ny * tz_i; btau_b[1] += -nx * tz_i; btau_b[2] += nx * ty_i - ny * tx_i;
                }
            }
        }
    }

    Vec3 tb = est.torque_bias_body_nm;
    if (!opts.use_xy_torque_bias || (any_eo && ctx.st.fdir.has_eo_time && (est.time_s - ctx.st.fdir.eo_detected_time_s) <= 0.40)) { tb[0] = tb[1] = 0.0; }
    if ((est.upper_attached && (!any_eo)) || (any_fj && ctx.st.fdir.has_fj_time && (est.time_s - ctx.st.fdir.fj_detected_time_s) <= 1.05)) tb[2] = 0.0;

    // Exact fsw_allocator fin contract (ZERO double-counting!): passive_low_q -> btau_b & fin_ext=0; else TRUE 3x4 Jacobian!
    const bool fins_deployed = (!est.upper_attached) && (est.fin_extension >= 0.05);
    const bool passive_low_q = fins_deployed && ((ba.q_pa < ctx.vehicle.fin_control_min_q_pa) || (opts.force_passive_fins && ba.q_pa < 180.0));
    if (passive_low_q) {
        btau_b = btau_b + forces::compute_fins_aero_3d_precomp(atm, w_fc, est.vel_enu_m_s, r_wb, est.omega_body_rad_s, cg,
                                                               est.fin_deflection_rad, est.fin_extension, ctx.force_params, 1.0,
                                                               false, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}).tau_body_nm;
    }
    const bool active_fin_model = fins_deployed && (!passive_low_q) && (ba.q_pa >= ctx.vehicle.fin_control_min_q_pa);

    const Vec3 req_tau{I_low[0] * alpha_des[0] + gyro_ff[0] - btau_b[0] - tb[0], I_low[1] * alpha_des[1] + gyro_ff[1] - btau_b[1] - tb[1], I_low[2] * alpha_des[2] + gyro_ff[2] - btau_b[2] - tb[2]};
    const Vec3 bg_tau{btau_b[0] - gyro_ff[0] + tb[0], btau_b[1] - gyro_ff[1] + tb[1], btau_b[2] - gyro_ff[2] + tb[2]};
    const Vec3 v_air_nom{est.vel_enu_m_s[0] - w_fc[0], est.vel_enu_m_s[1] - w_fc[1], est.vel_enu_m_s[2] - w_fc[2]};
    const Vec3 v_air_b = m3_tmul_v3(r_wb, v_air_nom);
    const double ax_ret = (v_air_b[2] < 0.0) ? std::atan2(v_air_b[0], std::max(-v_air_b[2], 1e-3)) : 0.0;
    const double ay_ret = (v_air_b[2] < 0.0) ? std::atan2(v_air_b[1], std::max(-v_air_b[2], 1e-3)) : 0.0;

    Allocation3DInputCpp inp{};
    inp.requested_torque_body_nm = req_tau; inp.background_torque_body_nm = bg_tau; inp.inertia_diag_kg_m2 = I_low;
    inp.lever_arm_m = lever; inp.sizing_thrust_n = t_sizing; inp.current_thrust_n = cur_t;
    inp.fin_arm_z_m = ctx.vehicle.fin_station_m - cg; inp.dynamic_pressure_pa = ba.q_pa;
    inp.fin_extension = passive_low_q ? 0.0 : est.fin_extension; inp.alpha_retro_xy_rad = {ax_ret, ay_ret};
    inp.rcs_available = (est.rcs_propellant_kg > 0.5); inp.allow_fin_allocation = active_fin_model && opts.allow_fins;
    inp.has_thrust_tilt_cmd = opts.has_thrust_tilt; inp.thrust_tilt_cmd_body_xy = opts.thrust_tilt_body_xy;
    inp.current_gimbal_rad = est.gimbal_rad; inp.control_dt_s = ctx.settings.control_dt_s;
    inp.angular_accel_guard_deg_s2 = opts.accel_guard_deg_s2; inp.rcs_deadband_nm = opts.rcs_deadband_nm;
    inp.use_v65_allocator = true; inp.has_engine_mask_7 = opts.has_engine_mask_7; inp.engine_mask_7 = opts.engine_mask_7;
    inp.base_throttle_total = throttle_total; inp.single_engine_full_thrust_n = f1_full;
    inp.gimbal_soft_limit_rad = opts.gimbal_soft_limit_rad; inp.vb_gimbal_max_step_deg = opts.vb_gimbal_max_step_deg;

    // Delayed gimbal predictor for VerticalBrake RCS-TVC phase matching (eliminates last-meter rocking!)
    if (opts.has_thrust_tilt) {
        Vec2 g_pred = ctx.st.gimbal_model_rad;
        if (ctx.st.gim_q_cnt > 0) {
            const double dt_gp = 0.5 * ctx.settings.control_dt_s;
            const double a_gp = 1.0 - std::exp(-dt_gp / std::max(ctx.vehicle.gimbal_tau_s, 1e-4));
            const double max_gp = deg2rad(ctx.vehicle.gimbal_rate_deg_s) * dt_gp, g_lp = deg2rad(ctx.vehicle.gimbal_limit_deg);
            for (std::size_t qi = 0; qi < ctx.st.gim_q_cnt; ++qi) {
                const Vec2& u_gp = ctx.st.gim_cmd_q[(ctx.st.gim_q_head + qi) % V12State::kActQCap];
                for (int sub = 0; sub < 2; ++sub) {
                    for (std::size_t j = 0; j < 2; ++j) g_pred[j] = clamp_val(g_pred[j] + clamp_val((u_gp[j] - g_pred[j]) * a_gp, -max_gp, max_gp), -g_lp, g_lp);
                    const double gn = std::hypot(g_pred[0], g_pred[1]);
                    if (gn > g_lp && gn > 1e-12) { g_pred[0] *= g_lp / gn; g_pred[1] *= g_lp / gn; }
                }
            }
        }
        inp.has_vb_gimbal_model = true; inp.vb_gimbal_model_rad = g_pred;
        inp.vb_rcs_valve_tau_s = ctx.vehicle.eff_rcs_valve_tau();
    }

    // Central-difference 3x4 Fin Jacobian around clean internal fin_model_rad (zero stall singularity!)
    Vec4 roll_jac_4{0.0, 0.0, 0.0, 0.0};
    if (active_fin_model) {
        const double fl_ref = deg2rad(ctx.vehicle.fin_deflection_limit_deg);
        Vec4 h_fin = ctx.st.fin_model_rad;
        if (any_fj && ctx.st.fin_q_cnt > 0) {
            const double dt_h = 0.5 * ctx.settings.control_dt_s;
            const double a_h = 1.0 - std::exp(-dt_h / std::max(ctx.vehicle.fin_actuator_tau_s, 1e-4));
            const double max_h = deg2rad(ctx.vehicle.fin_deflection_rate_deg_s) * dt_h;
            for (std::size_t qi = 0; qi < ctx.st.fin_q_cnt; ++qi) {
                const Vec4& u_p = ctx.st.fin_cmd_q[(ctx.st.fin_q_head + qi) % V12State::kActQCap];
                for (std::size_t j = 0; j < 4; ++j) {
                    if (ctx.st.fdir.fin_jammed[j]) continue;
                    for (int sub = 0; sub < 2; ++sub) h_fin[j] = clamp_val(h_fin[j] + clamp_val((u_p[j] - h_fin[j]) * a_h, -max_h, max_h), -fl_ref, fl_ref);
                }
            }
        }
        Vec4 f_ref{};
        for (std::size_t j = 0; j < 4; ++j) {
            f_ref[j] = ctx.st.fdir.fin_jammed[j] ? ctx.st.fdir.fin_jam_angles_rad[j]
                                                 : clamp_val(any_fj ? h_fin[j] : ctx.st.fin_model_rad[j], -fl_ref, fl_ref);
        }
        auto eval_fin = [&](const Vec4& d4) noexcept -> Vec3 {
            return forces::compute_fins_aero_3d_precomp(atm, w_fc, est.vel_enu_m_s, r_wb, est.omega_body_rad_s, cg,
                                                        d4, est.fin_extension, ctx.force_params, 1.0,
                                                        false, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}).tau_body_nm;
        };
        const Vec3 t_ref = eval_fin(f_ref);
        std::array<double, 12> jac{};
        const double u_fin = deg2rad(1.0), inv2u = 1.0 / (2.0 * u_fin);
        for (std::size_t j = 0; j < 4; ++j) {
            Vec4 fp = f_ref, fm = f_ref;
            fp[j] += u_fin; fm[j] -= u_fin;
            const Vec3 col = (eval_fin(fp) - eval_fin(fm)) * inv2u;
            jac[0 + j] = col[0]; jac[4 + j] = col[1]; jac[8 + j] = col[2];
            if (!ctx.st.fdir.fin_jammed[j]) roll_jac_4[j] = col[2];
        }
        inp.has_fin_jacobian_3x4 = inp.has_fin_ref = true;
        inp.fin_jacobian_3x4 = jac; inp.fin_ref_deflection_rad = f_ref; inp.fin_ref_torque_body_nm = t_ref;
        inp.has_nominal_fin_deflection = true;
        inp.nominal_fin_deflection_rad = any_fj ? h_fin : ctx.st.fin_model_rad;
        if (any_fj) {
            inp.has_current_fin_deflection = true; inp.current_fin_deflection_rad = est.fin_deflection_rad;
            inp.has_fin_jammed_mask = true; inp.fin_jammed_mask = ctx.st.fdir.fin_jammed;
            inp.fin_jammed_angles_rad = ctx.st.fdir.fin_jam_angles_rad;
            inp.has_fin_jam_elapsed = ctx.st.fdir.has_fj_time;
            inp.fin_jam_elapsed_s = std::max(0.0, est.time_s - ctx.st.fdir.fj_detected_time_s);
        }
    }

    Allocation3DOutputCpp aout = ctx.allocator.allocate(inp);
    double eff_rcs_z_lim = std::min(ctx.vehicle.rcs_roll_torque_limit_nm, 12'000.0);
    if (any_fj && (!est.upper_attached) && inp.has_fin_ref) {
        const double tau_fin_cur_z = inp.fin_ref_torque_body_nm[2];
        double tau_fin_cmd_z = tau_fin_cur_z;
        if (inp.has_fin_jacobian_3x4) {
            for (std::size_t j = 0; j < 4; ++j) tau_fin_cmd_z += inp.fin_jacobian_3x4[8 + j] * (aout.fin_deflection_rad[j] - inp.fin_ref_deflection_rad[j]);
        }
        const double rcs_z = aout.rcs_torque_body_nm[2], sgn_z = (rcs_z >= 0.0) ? 1.0 : -1.0;
        const double fin_same_dir = std::max({0.0, sgn_z * tau_fin_cur_z, sgn_z * tau_fin_cmd_z});
        if (fin_same_dir > 1.0) {
            const double rcs_headroom = std::max(0.0, I_low[2] * deg2rad(3.15) - fin_same_dir);
            if (std::abs(rcs_z) > rcs_headroom) aout.rcs_torque_body_nm[2] = sgn_z * rcs_headroom;
            eff_rcs_z_lim = std::min(eff_rcs_z_lim, rcs_headroom);
        }
    }
    // Fix #3b: Immediate 100% counter-fin cancellation (no uncancelled jam transient!) + controlled RCS roll unlock after 0.35 s!
    if (any_fj && (!est.upper_attached) && opts.allow_fins && est.fin_extension > 0.5 && ba.q_pa > 3'500.0 && ctx.st.fdir.has_fj_time) {
        const double el_fj = std::max(0.0, est.time_s - ctx.st.fdir.fj_detected_time_s);
        if (el_fj < 0.65 || ba.q_pa > 10'000.0) {
            const double w_unlk = (ba.q_pa > 10'000.0)
                                      ? (smoothstep((el_fj - 0.35) / 0.25) * std::max(smoothstep((std::abs(rad2deg(e_att[2])) - 3.2) / 2.5), smoothstep((std::abs(rad2deg(est.omega_body_rad_s[2])) - 6.0) / 4.0)))
                                      : 0.0;
            const double r_cap_fj = (ba.q_pa > 10'000.0) ? (180.0 + 5'820.0 * w_unlk) : 500.0;
            aout.rcs_torque_body_nm[2] = clamp_val(aout.rcs_torque_body_nm[2], -r_cap_fj, r_cap_fj);
            eff_rcs_z_lim = std::min(eff_rcs_z_lim, r_cap_fj);
        }
    }
    // High-q AeroGlide fin-actuator phase-lead compensation (eliminates lag overshoot!)
    if (opts.allow_fins && (!any_fj) && (!est.upper_attached) && ba.q_pa > 6'000.0 && est.fin_extension > 0.5 && est.engine_throttle < 0.12) {
        const double f_lim_ld = deg2rad(ctx.vehicle.fin_deflection_limit_deg), du_cap = deg2rad(2.5);
        double lead_g = 0.55 * (1.0 - 0.50 * smoothstep((ba.q_pa - 12'000.0) / 5'000.0));
        if (ctx.st.asds_active && est.engine_throttle > 0.01) lead_g = 0.0;
        for (std::size_t j = 0; j < 4; ++j) {
            const double du = clamp_val(aout.fin_deflection_rad[j] - ctx.st.fin_model_rad[j], -du_cap, du_cap);
            aout.fin_deflection_rad[j] = clamp_val(aout.fin_deflection_rad[j] + lead_g * du, -f_lim_ld, f_lim_ld);
        }
    }
    auto& in = ctx.st.inner;
    in.valid = true; in.upper_attached = est.upper_attached; in.on_pad = est.on_pad; in.touchdown_detected = est.touchdown_detected;
    in.has_thrust_tilt = opts.has_thrust_tilt; in.fins_active = active_fin_model && opts.allow_fins; in.main_prop_kg = est.main_propellant_kg;
    in.lever_arm_m = lever; in.sizing_thrust_n = t_sizing; in.q_pa = ba.q_pa; in.gimbal_soft_limit_rad = opts.gimbal_soft_limit_rad;
    in.eff_rcs_z_lim = eff_rcs_z_lim; in.rcs_deadband_nm = opts.rcs_deadband_nm; in.any_fj = any_fj;
    in.gyro_bias_body_rad_s = est.gyro_bias_body_rad_s; in.last_om_50hz = est.omega_body_rad_s; in.target_om_body = opts.target_omega_body_rad_s;
    in.i_diag = I_low; in.kd_vec = kd_vec; in.a_lims = a_lims; in.base_alpha_des_xy = {alpha_des[0], alpha_des[1]};
    in.base_gimbal_rad = aout.gimbal_rad; in.base_rcs_nm = aout.rcs_torque_body_nm; in.base_fin_rad = aout.fin_deflection_rad;
    in.fin_jammed = ctx.st.fdir.fin_jammed; in.fin_jam_angles_rad = ctx.st.fdir.fin_jam_angles_rad; in.fin_roll_jac_nm_per_rad = roll_jac_4;
    const double eff_z_200 = inp.has_fin_jacobian_3x4 ? (inp.fin_jacobian_3x4[8] - inp.fin_jacobian_3x4[9] - inp.fin_jacobian_3x4[10] + inp.fin_jacobian_3x4[11]) : 0.0;
    if (opts.allow_fins && (!any_fj) && (!est.upper_attached) && (t_sizing <= 1.0) && (ba.q_pa > 4'000.0) && (est.fin_extension > 0.5) && std::abs(eff_z_200) > 1'000.0) {
        in.aero_roll_200hz_active = true; in.aero_fin_eff_z = eff_z_200; in.aero_dt_gap_s += 0.005;
    } else {
        in.aero_roll_200hz_active = in.aero_om_z_init = false; in.aero_acc_z_filt = in.aero_dt_gap_s = 0.0;
    }

    return {aout.gimbal_rad, aout.rcs_torque_body_nm, aout.fin_deflection_rad, aout.has_engine_throttles_7, aout.engine_throttles_7};
}

/// Clean 200 Hz inner attitude rate-damping, runaway-fin exclusion (5 ms reaction) & roll suppression loop.
inline void step_inner_attitude_v12_200hz(
    const V12Context& ctx, const Vec3& omega_imu_raw_rad_s, double dt_inner_s,
    abi::ActuatorCommand3DCpp& cmd_io, const Vec4* fin_resolver_200hz = nullptr
) noexcept {
    auto& in = ctx.st.inner;
    if (!in.valid || in.on_pad || in.touchdown_detected || dt_inner_s <= 0.0) return;
    ctx.last_diag.inner_loop_ticks = ++ctx.st.inner_ticks;

    Vec3 om{omega_imu_raw_rad_s[0] - in.gyro_bias_body_rad_s[0], omega_imu_raw_rad_s[1] - in.gyro_bias_body_rad_s[1], omega_imu_raw_rad_s[2] - in.gyro_bias_body_rad_s[2]};
    if (ctx.inner_csi_ready) om = ctx.inner_csi_200hz.filter_sample_scheduled(om, in.upper_attached ? 1 : 0, in.main_prop_kg);
    const double om_z_raw = om[2];

    const double dom_cap = deg2rad(3.0);
    Vec3 d_tau{0.0, 0.0, 0.0};
    for (std::size_t ax = 0; ax < 3; ++ax) {
        const double d_om = clamp_val(om[ax] - in.last_om_50hz[ax], -dom_cap, dom_cap), d_lim = 0.25 * in.a_lims[ax];
        d_tau[ax] = in.i_diag[ax] * clamp_val(-0.50 * in.kd_vec[ax] * d_om, -d_lim, d_lim);
    }

    const double t_lev = (in.sizing_thrust_n > 1.0 && cmd_io.throttle_cmd > 1e-3) ? (in.lever_arm_m * in.sizing_thrust_n) : 0.0;
    if (t_lev > 1.0 && (!in.has_thrust_tilt) && (!in.upper_attached)) {
        if (!in.l1_init) {
            in.l1_om_pred = {om[0], om[1]}; in.l1_sigma_hat = {0.0, 0.0}; in.l1_u_filt = {0.0, 0.0};
            in.l1_act_fifo.fill({0.0, 0.0}); in.l1_fifo_idx = 0; in.l1_init = true;
        } else {
            const Vec2 a_del = in.l1_act_fifo[in.l1_fifo_idx];
            const double a_c = 1.0 - std::exp(-5.3407075 * dt_inner_s);
            for (std::size_t ax = 0; ax < 2; ++ax) {
                const double e_om = in.l1_om_pred[ax] - om[ax];
                in.l1_om_pred[ax] += (in.base_alpha_des_xy[ax] + a_del[ax] + in.l1_sigma_hat[ax] - 2.5 * e_om) * dt_inner_s;
                in.l1_sigma_hat[ax] = clamp_val(in.l1_sigma_hat[ax] - 18.0 * e_om * dt_inner_s, -deg2rad(5.0), deg2rad(5.0));
                in.l1_u_filt[ax] += a_c * (-0.65 * in.l1_sigma_hat[ax] - in.l1_u_filt[ax]);
                d_tau[ax] += in.i_diag[ax] * clamp_val(in.l1_u_filt[ax], -0.35 * in.a_lims[ax], 0.35 * in.a_lims[ax]);
            }
        }
    } else {
        in.l1_init = false;
    }

    const double gim_lim = (in.gimbal_soft_limit_rad > 1e-6) ? std::min(deg2rad(ctx.vehicle.gimbal_limit_deg), in.gimbal_soft_limit_rad) : deg2rad(ctx.vehicle.gimbal_limit_deg);
    const double g_step = deg2rad(ctx.vehicle.gimbal_rate_deg_s) * dt_inner_s;
    if (t_lev > 1.0 && (!in.has_thrust_tilt)) {
        double new_gy = in.base_gimbal_rad[0] + clamp_val(-d_tau[1] / t_lev, -g_step, g_step);
        double new_gx = in.base_gimbal_rad[1] + clamp_val(d_tau[0] / t_lev, -g_step, g_step);
        const double gm = std::hypot(new_gy, new_gx);
        if (gm > gim_lim && gm > 1e-12) { new_gy *= gim_lim / gm; new_gx *= gim_lim / gm; }
        if (in.l1_init) {
            in.l1_act_fifo[in.l1_fifo_idx] = {t_lev * (new_gx - in.base_gimbal_rad[1]) / std::max(in.i_diag[0], 1.0),
                                              -t_lev * (new_gy - in.base_gimbal_rad[0]) / std::max(in.i_diag[1], 1.0)};
            in.l1_fifo_idx = (in.l1_fifo_idx + 1u) % 4u;
        }
        cmd_io.gimbal_rad = {new_gy, new_gx};
    } else if ((!in.upper_attached) && (!in.has_thrust_tilt)) {
        // Fix #1c: Honor 50 Hz RCS deadband in 200 Hz inner loop (prevents AeroGlide/Coast noise bypass!)
        const double r_xy = ctx.vehicle.eff_rcs_xy_max(), db_xy = std::max(1'500.0, in.rcs_deadband_nm);
        for (std::size_t ax = 0; ax < 2; ++ax) {
            cmd_io.rcs_torque_nm[ax] = (std::abs(in.base_rcs_nm[ax]) > 1.0 || std::abs(d_tau[ax]) > db_xy)
                                           ? clamp_val(in.base_rcs_nm[ax] + d_tau[ax], -r_xy, r_xy)
                                           : in.base_rcs_nm[ax];
        }
    }

    if (!in.upper_attached) {
        double rem_roll = d_tau[2], j_sq = 0.0;
        for (std::size_t j = 0; j < 4; ++j) { if (!in.fin_jammed[j]) j_sq += in.fin_roll_jac_nm_per_rad[j] * in.fin_roll_jac_nm_per_rad[j]; }
        if (in.fins_active && j_sq > 1.0e6) {
            const double fin_lim = deg2rad(ctx.vehicle.fin_deflection_limit_deg);
            const double df_cap = (in.any_fj && in.q_pa > 10'000.0) ? deg2rad(0.85) : deg2rad(2.5);
            double applied = 0.0;
            for (std::size_t j = 0; j < 4; ++j) {
                if (!in.fin_jammed[j]) {
                    const double df_j = clamp_val(rem_roll * in.fin_roll_jac_nm_per_rad[j] / j_sq, -df_cap, df_cap);
                    cmd_io.fin_deflection_rad[j] = clamp_val(in.base_fin_rad[j] + df_j, -fin_lim, fin_lim);
                    applied += df_j * in.fin_roll_jac_nm_per_rad[j];
                }
            }
            rem_roll -= applied;
        }
        const double r_z = std::min({ctx.vehicle.rcs_roll_torque_limit_nm, 12'000.0, in.eff_rcs_z_lim});
        // Inertia-scaled roll deadband matching fsw_allocator (I_zz / I_xx ~ 0.032 -> ~250 N*m, never 1,750 N*m!)
        const double db_z = std::max(250.0, in.rcs_deadband_nm * std::min(1.0, in.i_diag[2] / std::max(in.i_diag[0], 1.0)));
        cmd_io.rcs_torque_nm[2] = (std::abs(in.base_rcs_nm[2]) > 1.0 || std::abs(rem_roll) > db_z)
                                      ? clamp_val(in.base_rcs_nm[2] + rem_roll, -r_z, r_z)
                                      : clamp_val(in.base_rcs_nm[2], -r_z, r_z);
        // 200 Hz High-Q AeroGlide Roll-Accel Damper + Isolated Runaway-Fin 5 ms Exclusion + FDIR Sync
        if (in.aero_roll_200hz_active && std::abs(in.aero_fin_eff_z) > 1'000.0) {
            constexpr double b0 = 0.7914079055, b1 = -1.2258956893, a2 = 0.5828158109;
            if (!in.aero_om_z_init) {
                in.aero_n22_z2 = (b0 - a2) * om_z_raw; in.aero_n22_z1 = in.aero_n22_z2;
                in.aero_om_z_filt = om_z_raw; in.aero_acc_z_filt = in.aero_dt_gap_s = 0.0; in.aero_om_z_init = true;
            } else {
                const double dt_az = dt_inner_s + in.aero_dt_gap_s; in.aero_dt_gap_s = 0.0;
                const double prev_o = in.aero_om_z_filt, om_n22 = b0 * om_z_raw + in.aero_n22_z1;
                in.aero_n22_z1 = b1 * om_z_raw - b1 * om_n22 + in.aero_n22_z2;
                in.aero_n22_z2 = b0 * om_z_raw - a2 * om_n22;
                in.aero_om_z_filt += 0.55 * (om_n22 - in.aero_om_z_filt);
                in.aero_acc_z_filt += 0.42 * (clamp_val((in.aero_om_z_filt - prev_o) / std::max(dt_az, 1e-4), -deg2rad(16.0), deg2rad(16.0)) - in.aero_acc_z_filt);
                const double az_f = in.aero_acc_z_filt;
                constexpr double kSgnR[4] = {1.0, -1.0, -1.0, 1.0};
                int run_idx = -1;
                if (fin_resolver_200hz != nullptr) {
                    double abs_e[4]{};
                    for (int j = 0; j < 4; ++j) abs_e[j] = std::abs((*fin_resolver_200hz)[j] - in.base_fin_rad[j]);
                    double worst_r = deg2rad(0.92);
                    for (int j = 0; j < 4; ++j) {
                        double max_o = 0.0;
                        for (int k = 0; k < 4; ++k) { if (k != j) max_o = std::max(max_o, abs_e[k]); }
                        if (kSgnR[j] * ((*fin_resolver_200hz)[j] - in.base_fin_rad[j]) * az_f > 0.0 && abs_e[j] > worst_r && abs_e[j] > 2.2 * max_o + deg2rad(0.45)) {
                            worst_r = abs_e[j]; run_idx = j;
                        }
                    }
                }
                const double db_az = (run_idx >= 0) ? deg2rad(2.0) : deg2rad(11.0);
                if (run_idx >= 0 || std::abs(az_f) > db_az) {
                    const double exc = (std::abs(az_f) > db_az) ? ((az_f > 0.0 ? 1.0 : -1.0) * (std::abs(az_f) - db_az)) : 0.0;
                    double d_eff = 0.0;
                    if (run_idx >= 0) {
                        const double w_run_ff = smoothstep((std::abs(az_f) - deg2rad(7.0)) / deg2rad(5.0));
                        const double d_ff = clamp_val(-0.65 * w_run_ff * (kSgnR[run_idx] * ((*fin_resolver_200hz)[run_idx] - in.base_fin_rad[run_idx])) / 3.0, -deg2rad(4.5), deg2rad(4.5));
                        const double d_dp = clamp_val((in.i_diag[2] * clamp_val(-0.55 * exc, -deg2rad(6.0), deg2rad(6.0)) / in.aero_fin_eff_z) * (4.0 / 3.0), -deg2rad(4.0), deg2rad(4.0));
                        d_eff = clamp_val(d_ff + d_dp, -deg2rad(6.0), deg2rad(6.0));
                    } else {
                        d_eff = clamp_val(in.i_diag[2] * clamp_val(-0.75 * exc, -deg2rad(6.0), deg2rad(6.0)) / in.aero_fin_eff_z, -deg2rad(5.5), deg2rad(5.5));
                    }
                    const double fl = deg2rad(ctx.vehicle.fin_deflection_limit_deg);
                    Vec4 sync_f{};
                    for (int j = 0; j < 4; ++j) {
                        cmd_io.fin_deflection_rad[j] = clamp_val((j == run_idx) ? (*fin_resolver_200hz)[j] : (in.base_fin_rad[j] + kSgnR[j] * d_eff), -fl, fl);
                        sync_f[j] = (j == run_idx) ? in.base_fin_rad[j] : cmd_io.fin_deflection_rad[j];
                    }
                    fdir_update_latest_fin_cmd(ctx.st.fdir, sync_f);
                }
            }
        }
    }
}

}  // namespace dm100::fsw::v12
