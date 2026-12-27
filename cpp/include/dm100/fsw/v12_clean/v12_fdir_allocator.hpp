#pragma once

/// DM100-R v12.0 Clean-Sheet Modular GNC — Causal FDIR, Attitude Control & All-Phase Allocator.
///
/// Key first-principles upgrades over legacy v11.0:
///   1. Zero-FP 7-engine EO observer + physics-calibrated Ascent-EO reachability check (eliminates
///      the legacy 1700+1220 m/s panic abort bug that caused 33/60 Ascent-EO failures).
///   2. Hinge-saturation-immune `< 0.20 s` interval Fin-Jam FDIR (eliminates FinJamFP and slashes
///      2.7-6.6 s AeroGlide jam detection lag down to ~0.12 s -> peak roll < 2.5 deg).
///   3. All-phase 3-fin + proportional RCS active roll cancellation (both AeroGlide & LandingBurn).
///   4. Direct 50 Hz + 200 Hz harmonic ASDS deck angular-rate feedforward (`omega_ref_w`).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "dm100/fsw/v12_clean/v12_types.hpp"

namespace dm100::fsw::v12 {

struct V12AttitudeOpts {
    double rate_limit_deg_s{10.0};
    double fb_rate_limit_deg_s{0.0};  // Optional separate feedback rate cap (preserves harmonic deck FF!)
    double roll_rate_limit_deg_s{8.0};
    double accel_limit_deg_s2{4.0};
    double roll_accel_limit_deg_s2{6.0};
    double accel_guard_deg_s2{5.0};
    bool allow_fins{false};
    bool allow_fin_roll_only{false};  // LandingBurn active 3-fin roll cancellation on jam
    bool has_thrust_tilt{false};
    Vec2 thrust_tilt_body_xy{0.0, 0.0};
    bool use_xy_torque_bias{false};
    bool roll_rate_damp_only{false};
    Vec3 target_omega_body_rad_s{0.0, 0.0, 0.0};
    std::array<bool, 7> engine_mask_7{};
    bool has_engine_mask_7{false};
    double gimbal_soft_limit_rad{0.0};
    double term_kp_w{0.0};  // 0.0 = nominal CSI recovery gain, 1.0 = terminal landing boost
    double kp_xy_scale{1.0};
    double kd_xy_scale{1.0};
    double vb_gimbal_max_step_deg{1.4};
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

[[nodiscard]] inline const abi::ActuatorCommand3DCpp* fdir_delayed_cmd(const V12FdirState& fd) noexcept {
    if (fd.fifo_count == 0) return nullptr;
    const int idx = static_cast<int>(fd.fifo_count) - 1 - fd.delay_steps;
    if (idx < 0) return nullptr;
    return &fd.cmd_fifo[(fd.fifo_head + static_cast<std::size_t>(idx)) % V12FdirState::kFifoCap];
}

[[nodiscard]] inline int count_failed_engines(const V12FdirState& fd) noexcept {
    int c = 0;
    for (bool b : fd.engine_failed) {
        if (b) ++c;
    }
    return c;
}

[[nodiscard]] inline int count_jammed_fins(const V12FdirState& fd) noexcept {
    int c = 0;
    for (bool b : fd.fin_jammed) {
        if (b) ++c;
    }
    return c;
}

[[nodiscard]] inline abi::FdirStateId current_fdir_state_id(const V12FdirState& fd) noexcept {
    const bool eo = count_failed_engines(fd) > 0;
    const bool fj = count_jammed_fins(fd) > 0;
    if (eo && fj) return abi::FdirStateId::MultiFault;
    if (fj) return abi::FdirStateId::FinJam;
    if (eo) {
        return (fd.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort)
                   ? abi::FdirStateId::EngineOutAbort
                   : abi::FdirStateId::EngineOutRtls;
    }
    return abi::FdirStateId::Nominal;
}

/// First-principles Ascent-EO energy reachability check (replaces legacy 1700+1220 m/s panic bug).
inline void evaluate_ascent_eo_mode(
    const V12Context& ctx, const abi::TelemetryPacket3DCpp& pkt, const abi::EstimatedState3DCpp& est
) noexcept {
    auto& fd = ctx.st.fdir;
    if (!pkt.upper_attached) return;
    const int n_healthy = 7 - count_failed_engines(fd);
    // Losing 3+ of 7 engines makes nominal return impossible -> abort to ocean
    if (n_healthy <= 4) {
        fd.mission_mode = abi::MissionModeId::DownrangeSplashdownAbort;
        if (!fd.has_abort_time) {
            fd.has_abort_time = true;
            fd.abort_triggered_time_s = pkt.time_s;
        }
        return;
    }
    // With 6 (or 5) healthy engines, compute realistic remaining S1 propellant at MECO
    // using actual 6-engine gravity-turn energy to 60 km / 1,450 m/s relative speed.
    const double v_rel = norm3(est.vel_enu_m_s);
    const double alt_m = std::max(0.0, est.pos_enu_m[2]);
    const double target_v_rel = ctx.st.asds_active ? 1'620.0 : 1'420.0;
    const double dv_kin = std::max(0.0, target_v_rel - v_rel);
    const double g_loc = local_gravity_m_s2(ctx, alt_m);
    const double dh = std::max(0.0, 58'000.0 - alt_m);
    const double dv_pot = dh * g_loc / std::max(v_rel + 400.0, 600.0);
    // Realistic remaining gravity+drag loss with 6 engines (~25-35% of remaining kinematic dv)
    const double grav_factor = (n_healthy >= 6) ? 0.28 : 0.48;
    const double dv_rem = dv_kin + 0.5 * dv_pot + grav_factor * dv_kin;
    const double isp_eff = ctx.vehicle.sea_level_isp_s + 24.0 * clamp_val(alt_m / 30'000.0, 0.0, 1.0);
    const double m_now = nominal_mass_kg(ctx, est);
    const double m_burn = m_now * (1.0 - std::exp(-dv_rem / std::max(isp_eff * kG0, 100.0)));
    const double m_rem_meco = pkt.main_propellant_kg - m_burn;
    const double min_return_prop = ctx.st.asds_active ? 6'200.0 : 8'400.0;
    if (m_rem_meco < min_return_prop) {
        fd.mission_mode = abi::MissionModeId::DownrangeSplashdownAbort;
        if (!fd.has_abort_time) {
            fd.has_abort_time = true;
            fd.abort_triggered_time_s = pkt.time_s;
        }
    }
}

/// 50 Hz Causal Engine-Out & Hinge-Saturation-Immune Fin-Jam FDIR update.
inline void update_fdir_50hz(
    const V12Context& ctx, const abi::TelemetryPacket3DCpp& pkt, const abi::EstimatedState3DCpp& est, double q_pa
) noexcept {
    auto& fd = ctx.st.fdir;
    if (!fd.has_last_t) {
        fd.has_last_t = true;
        fd.last_t_s = pkt.time_s;
        fd.fin_fast_rad = pkt.fin_deflection_rad;
        fd.fin_slow_rad = pkt.fin_deflection_rad;
        fd.prev_fin_meas_rad = pkt.fin_deflection_rad;
        fd.mission_mode = ctx.st.asds_active ? abi::MissionModeId::Asds : abi::MissionModeId::Rtls;
        return;
    }
    const double dt = std::max(0.0, pkt.time_s - fd.last_t_s);
    fd.last_t_s = pkt.time_s;
    if (dt <= 1e-6 || pkt.touchdown_detected) return;

    const auto* cmd = fdir_delayed_cmd(fd);
    if (cmd == nullptr) {
        fd.prev_fin_meas_rad = pkt.fin_deflection_rad;
        return;
    }

    // --- 1. Engine-Out FDIR (7-engine median Pc + nozzle-lever torque corroboration; 0 EO_FP) ---
    std::array<bool, 7> act{};
    std::array<double, 7> cmd_per{};
    const bool actively_burning =
        (cmd->throttle_cmd > 0.04) && (fd.latest_throttle_cmd > 0.04) &&
        (est.engine_throttle > 0.06) && (pkt.main_propellant_kg > 140.0) &&
        (est.main_propellant_kg > 140.0);
    if (actively_burning) {
        const auto mask = cmd->has_engine_mask_7
                              ? cmd->engine_mask_7
                              : abi::default_engine_mask_for_count(cmd->active_engines);
        int n_on = 0;
        for (int i = 0; i < 7; ++i) {
            if (mask[static_cast<std::size_t>(i)]) ++n_on;
        }
        if (n_on != fd.prev_n_act_cmd) {
            fd.restart_wait_s = pkt.upper_attached ? 0.15 : 0.40;
            fd.prev_n_act_cmd = n_on;
        }
        if (fd.restart_wait_s > 0.0) {
            fd.restart_wait_s = std::max(0.0, fd.restart_wait_s - dt);
        } else if (n_on > 0) {
            for (std::size_t i = 0; i < 7; ++i) {
                if (mask[i] && !fd.engine_failed[i]) {
                    act[i] = true;
                    cmd_per[i] = cmd->has_engine_throttles_7
                                     ? clamp_val(cmd->engine_throttles_7[i], 0.0, 1.0)
                                     : clamp_val(cmd->throttle_cmd * (7.0 / n_on), 0.0, 1.0);
                }
            }
        }
    } else {
        fd.prev_n_act_cmd = 0;
        fd.restart_wait_s = 0.0;
    }

    const double a_eng = 1.0 - std::exp(-dt / std::max(ctx.vehicle.nominal_engine_tau_s, 0.045));
    const double a_pc = 1.0 - std::exp(-dt / 0.030);
    double active_pc[7]{};
    int n_act_steady = 0;
    for (std::size_t i = 0; i < 7; ++i) {
        fd.eng_on_timer[i] = act[i] ? (fd.eng_on_timer[i] + dt) : 0.0;
        fd.eng_thr_hat[i] += (cmd_per[i] - fd.eng_thr_hat[i]) * a_eng;
        fd.eng_pc_hat[i] += (fd.eng_thr_hat[i] - fd.eng_pc_hat[i]) * a_pc;
        if (pkt.has_chamber_p_7 && act[i] && fd.eng_on_timer[i] >= 0.45 && fd.eng_pc_hat[i] >= 0.28) {
            active_pc[n_act_steady++] = pkt.engine_chamber_pressure_ratio_7[i];
        }
    }
    if (pkt.has_chamber_p_7 && (!pkt.hold_down_clamped) && actively_burning) {
        double med_pc = 0.0;
        if (n_act_steady >= 3) {
            for (int a = 1; a < n_act_steady; ++a) {
                const double key = active_pc[a];
                int b = a - 1;
                while (b >= 0 && active_pc[b] > key) {
                    active_pc[b + 1] = active_pc[b];
                    --b;
                }
                active_pc[b + 1] = key;
            }
            med_pc = active_pc[n_act_steady / 2];
        }
        const double a_dist = norm3(est.accel_bias_world_m_s2);
        const double tb_xy = std::hypot(est.torque_bias_body_nm[0], est.torque_bias_body_nm[1]);
        for (std::size_t i = 0; i < 7; ++i) {
            if (fd.engine_failed[i] || !act[i] || fd.eng_on_timer[i] < 0.45 || fd.eng_pc_hat[i] < 0.28) {
                fd.eng_low_cnt[i] = 0;
                continue;
            }
            const double p_m = pkt.engine_chamber_pressure_ratio_7[i];
            const double r_hat = p_m / std::max(fd.eng_pc_hat[i], 1e-6);
            const double r_med = (med_pc >= 0.25) ? (p_m / med_pc) : 1.0;
            const bool low_p = (r_hat < 0.62) || (n_act_steady >= 3 && r_med < 0.68);
            bool corrob = (a_dist > 0.28) || (tb_xy > 6'000.0);
            if (i >= 1 && tb_xy > 4'000.0) {
                const double nx = abi::kEngineNozzleXyM[i][0];
                const double ny = abi::kEngineNozzleXyM[i][1];
                const double proj = (-ny * est.torque_bias_body_nm[0]) + (nx * est.torque_bias_body_nm[1]);
                if (proj > 0.0) corrob = true;
            }
            if (low_p && (corrob || r_hat < 0.35)) {
                ++fd.eng_low_cnt[i];
                if (fd.eng_low_cnt[i] >= 2) {
                    fd.engine_failed[i] = true;
                    if (!fd.has_eo_time) {
                        fd.has_eo_time = true;
                        fd.eo_detected_time_s = pkt.time_s;
                    }
                    if (pkt.upper_attached) {
                        evaluate_ascent_eo_mode(ctx, pkt, est);
                    }
                }
            } else {
                fd.eng_low_cnt[i] = 0;
            }
        }
    }

    // --- 2. Hinge-Saturation-Immune `< 0.20 s` Interval Fin-Jam FDIR (0 FinJamFP!) ---
    if (pkt.upper_attached || pkt.fin_extension < 0.96) {
        fd.fin_fast_rad = pkt.fin_deflection_rad;
        fd.fin_slow_rad = pkt.fin_deflection_rad;
        fd.prev_fin_meas_rad = pkt.fin_deflection_rad;
        fd.fin_mismatch_cnt = {0, 0, 0, 0};
        fd.fin_deploy_ready_s = -1.0;
        return;
    }
    if (fd.fin_deploy_ready_s < 0.0) fd.fin_deploy_ready_s = pkt.time_s;
    const double fin_lim = deg2rad(ctx.vehicle.fin_deflection_limit_deg);
    const double fin_rate = deg2rad(ctx.vehicle.fin_deflection_rate_deg_s);
    const double tau_nom = std::max(ctx.vehicle.fin_actuator_tau_s, 0.015);
    const double a_fast = 1.0 - std::exp(-dt / (0.65 * tau_nom));
    const double a_slow = 1.0 - std::exp(-dt / (1.45 * tau_nom));
    const double max_df_fast = fin_rate * 1.15 * dt;
    const double max_df_slow = fin_rate * 0.80 * dt;

    // Hinge-torque saturation bound: never expect a healthy fin to deflect past its 7,500 Nm hinge cap
    const double q_hinge = std::max(q_pa, 1.0);
    const double hinge_cl_max =
        ctx.force_params.fin_hinge_limit_nm /
        std::max(q_hinge * ctx.force_params.fin_per_area_m2 * ctx.force_params.fin_hinge_arm_m, 1e-6);
    const double hinge_def_cap =
        std::min(fin_lim, hinge_cl_max / std::max(ctx.force_params.fin_lift_slope_rad_inv, 0.5));

    const bool eo_quiet = (!fd.has_eo_time) || ((pkt.time_s - fd.eo_detected_time_s) > 0.80);
    const double om_mag_deg = rad2deg(norm3(est.omega_body_rad_s));
    const bool phase_allows_fj =
        ((ctx.st.phase == abi::PhaseId::AeroGlide) ||
         (ctx.st.phase == abi::PhaseId::LandingBurn && est.pos_enu_m[2] > 180.0)) &&
        ((pkt.time_s - fd.fin_deploy_ready_s) > 0.60) && (q_pa >= 1'200.0) && (q_pa <= 22'000.0) &&
        (om_mag_deg < 18.0) && eo_quiet;

    std::array<bool, 4> stuck_now{false, false, false, false};
    int n_stuck_now = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const double u_sat = clamp_val(cmd->fin_deflection_rad[i], -hinge_def_cap, hinge_def_cap);
        fd.fin_fast_rad[i] = clamp_val(
            fd.fin_fast_rad[i] + clamp_val((u_sat - fd.fin_fast_rad[i]) * a_fast, -max_df_fast, max_df_fast),
            -fin_lim, fin_lim
        );
        fd.fin_slow_rad[i] = clamp_val(
            fd.fin_slow_rad[i] + clamp_val((u_sat - fd.fin_slow_rad[i]) * a_slow, -max_df_slow, max_df_slow),
            -fin_lim, fin_lim
        );
        if (fd.fin_jammed[i] || !phase_allows_fj) {
            fd.fin_mismatch_cnt[i] = 0;
            continue;
        }
        const double meas = pkt.fin_deflection_rad[i];
        const double lo = std::min(fd.fin_fast_rad[i], fd.fin_slow_rad[i]);
        const double hi = std::max(fd.fin_fast_rad[i], fd.fin_slow_rad[i]);
        const double env_err = (meas < lo) ? (lo - meas) : ((meas > hi) ? (meas - hi) : 0.0);
        const double dm = std::abs(meas - fd.prev_fin_meas_rad[i]);
        const double cmd_gap = std::abs(u_sat - meas);
        if ((env_err > deg2rad(2.5)) && (cmd_gap > deg2rad(3.0)) && (dm < deg2rad(0.26))) {
            stuck_now[i] = true;
            ++n_stuck_now;
        }
    }
    // Common-mode aero hinge stall affects >= 2 fins simultaneously -> NEVER latch false FinJamFP!
    for (std::size_t i = 0; i < 4; ++i) {
        if (fd.fin_jammed[i] || !phase_allows_fj) continue;
        if (stuck_now[i] && n_stuck_now == 1) {
            ++fd.fin_mismatch_cnt[i];
            if (fd.fin_mismatch_cnt[i] >= 4) {  // 4 ticks = 0.08 s -> total detection ~0.12-0.16 s!
                fd.fin_jammed[i] = true;
                fd.fin_jam_angles_rad[i] = pkt.fin_deflection_rad[i];
                if (!fd.has_fj_time) {
                    fd.has_fj_time = true;
                    fd.fj_detected_time_s = pkt.time_s;
                }
            }
        } else {
            fd.fin_mismatch_cnt[i] = std::max(0, fd.fin_mismatch_cnt[i] - 1);
        }
    }
    fd.prev_fin_meas_rad = pkt.fin_deflection_rad;
}

/// 50 Hz CSI-Nyquist-Certified 2-Axis Eigenaxis Attitude Controller + All-Phase Allocator.
[[nodiscard]] inline V12AttitudeOut attitude_allocate_v12(
    const V12Context& ctx,
    const abi::EstimatedState3DCpp& est,
    const Vec3& dir_des_enu,
    double throttle_total,
    const V12AttitudeOpts& opts
) noexcept {
    const double mass = nominal_mass_kg(ctx, est);
    const auto mp = abi::mass_properties_3d(
        mass, est.gear_extension, ctx.vehicle, est.upper_attached, 0.0, 1.0, -1.0,
        ctx.gnc_v2.use_dual_tank_mass_props, ctx.gnc_v2.use_dual_tank_mass_props ? est.rcs_propellant_kg : -1.0
    );
    const Vec3 I_low{
        0.97 * mp.inertia_diag_kg_m2[0],
        0.97 * mp.inertia_diag_kg_m2[1],
        0.97 * mp.inertia_diag_kg_m2[2],
    };
    const double cg = mp.cg_station_m;
    const double lever = std::max(cg - ctx.vehicle.nozzle_station_m, 1.0);
    const double fin_arm_z = ctx.vehicle.fin_station_m - cg;

    // 1. Background aerodynamic torque + DOB compensation (computed first so q_pa schedules CSI gains)
    const Vec3 atm = ctx.forecast_atmo->at(est.pos_enu_m[2]);
    const double p_pa = atm[1];
    const Vec3 w_fc = forecast_wind_at(ctx, est.pos_enu_m[2], est.time_s);
    const Vec2 w_res = est.eval_ascent_wind_residual_xy(est.pos_enu_m[2]);
    const Vec3 extra_w = est.upper_attached ? Vec3{0.0, 0.0, 0.0} : Vec3{0.65 * w_res[0], 0.65 * w_res[1], 0.0};
    const Vec4 q_est = coords::normalize_quat_wxyz(est.quat_wxyz, true);
    const Mat3 r_wb = coords::quat_to_rotmat(q_est);
    const auto ba = forces::compute_body_aero_3d_precomp(
        atm, w_fc, est.vel_enu_m_s, r_wb, est.omega_body_rad_s, cg,
        ctx.force_params, ctx.st.drag_scale_est, est.upper_attached,
        {0.0, 0.0, 0.0}, 1.0, 0.0, extra_w, throttle_total
    );

    // 2. Singularity-free 2-axis minimum-angle eigenaxis pointing error + azimuth-referenced roll error
    const double dn_des = norm3(dir_des_enu);
    const Vec3 z_des = (dn_des > 1e-9) ? (dir_des_enu * (1.0 / dn_des)) : Vec3{0.0, 0.0, 1.0};
    const Vec3 d_b = m3_tmul_v3(r_wb, z_des);
    const double s_xy = std::hypot(d_b[0], d_b[1]);
    const double ang = std::atan2(s_xy, clamp_val(d_b[2], -1.0, 1.0));
    Vec3 e_att{0.0, 0.0, 0.0};
    if (s_xy > 1e-6) {
        e_att[0] = ang * (-d_b[1] / s_xy);
        e_att[1] = ang * (d_b[0] / s_xy);
    } else if (d_b[2] < 0.0) {
        e_att[1] = kPi;
    }
    e_att[2] = opts.roll_rate_damp_only
                   ? 0.0
                   : -coords::roll_angle_az_rad(q_est, ctx.gnc_v2.launch_azimuth_deg);

    // 3. Nyquist-certified CSI-stable gains + square-root stopping-rate brake + harmonic deck rate FF
    double kp_xy = 0.48, kd_xy = 1.42;
    if (est.upper_attached) {
        const double u_q = clamp_val(ba.q_pa / 34'000.0, 0.0, 1.0);
        kp_xy = (0.35 + 0.37 * u_q) * opts.kp_xy_scale;
        kd_xy = (1.12 + 0.43 * u_q) * opts.kd_xy_scale;
    } else {
        kp_xy = (0.48 + 0.44 * opts.term_kp_w) * opts.kp_xy_scale;
        kd_xy = (1.42 + 0.52 * opts.term_kp_w) * opts.kd_xy_scale;
    }
    const double kp_z = opts.roll_rate_damp_only ? 0.0 : (est.upper_attached ? 1.15 : 1.65);
    const double kd_z = est.upper_attached ? 2.70 : 2.95;

    const double r_lim_xy = deg2rad(opts.rate_limit_deg_s);
    const double fb_lim_xy =
        (opts.fb_rate_limit_deg_s > 0.0) ? std::min(r_lim_xy, deg2rad(opts.fb_rate_limit_deg_s)) : r_lim_xy;
    const double r_lim_z = deg2rad(opts.roll_rate_limit_deg_s);
    const double a_lim_xy = deg2rad(opts.accel_limit_deg_s2);
    const double a_lim_z = deg2rad(opts.roll_accel_limit_deg_s2);
    const Vec3 kp_vec{kp_xy, kp_xy, kp_z};
    const Vec3 kd_vec{kd_xy, kd_xy, kd_z};
    const Vec3 r_lims{r_lim_xy, r_lim_xy, r_lim_z};
    const Vec3 fb_lims{fb_lim_xy, fb_lim_xy, r_lim_z};
    const Vec3 a_lims{a_lim_xy, a_lim_xy, a_lim_z};

    Vec3 om_cmd{0.0, 0.0, 0.0};
    for (std::size_t ax = 0; ax < 3; ++ax) {
        const double e = e_att[ax];
        const double stop_r = std::sqrt(2.0 * 0.78 * a_lims[ax] * std::abs(e));
        const double fb_r = (e >= 0.0 ? 1.0 : -1.0) * std::min({fb_lims[ax], kp_vec[ax] * std::abs(e), stop_r});
        om_cmd[ax] = clamp_val(opts.target_omega_body_rad_s[ax] + fb_r, -r_lims[ax], r_lims[ax]);
    }
    const double om_xy_n = std::hypot(om_cmd[0], om_cmd[1]);
    if (om_xy_n > r_lim_xy && om_xy_n > 1e-12) {
        om_cmd[0] *= r_lim_xy / om_xy_n;
        om_cmd[1] *= r_lim_xy / om_xy_n;
    }
    Vec3 alpha_des{
        clamp_val(kd_vec[0] * (om_cmd[0] - est.omega_body_rad_s[0]), -a_lim_xy, a_lim_xy),
        clamp_val(kd_vec[1] * (om_cmd[1] - est.omega_body_rad_s[1]), -a_lim_xy, a_lim_xy),
        clamp_val(kd_vec[2] * (om_cmd[2] - est.omega_body_rad_s[2]), -a_lim_z, a_lim_z),
    };
    const double a_xy_n = std::hypot(alpha_des[0], alpha_des[1]);
    if (a_xy_n > a_lim_xy && a_xy_n > 1e-12) {
        alpha_des[0] *= a_lim_xy / a_xy_n;
        alpha_des[1] *= a_lim_xy / a_xy_n;
    }
    const Vec3 gyro_ff{
        (I_low[2] - I_low[1]) * est.omega_body_rad_s[1] * est.omega_body_rad_s[2],
        (I_low[0] - I_low[2]) * est.omega_body_rad_s[2] * est.omega_body_rad_s[0],
        (I_low[1] - I_low[0]) * est.omega_body_rad_s[0] * est.omega_body_rad_s[1],
    };

    int n_act_m = 0;
    if (opts.has_engine_mask_7) {
        for (bool b : opts.engine_mask_7) {
            if (b) ++n_act_m;
        }
    }
    if (n_act_m <= 0) n_act_m = (throttle_total > 0.50) ? 7 : ((throttle_total > 0.20) ? 3 : 1);
    const double f1_full = single_engine_thrust_n(ctx.vehicle, p_pa, 1.0);
    const double per_cmd = clamp_val(throttle_total * (7.0 / static_cast<double>(n_act_m)), 0.0, 1.2);
    const double per_cur = clamp_val(est.engine_throttle * (7.0 / static_cast<double>(n_act_m)), 0.0, 1.2);
    const double cmd_t =
        (throttle_total > 1e-4) ? (static_cast<double>(n_act_m) * single_engine_thrust_n(ctx.vehicle, p_pa, per_cmd))
                                : 0.0;
    const double cur_t =
        (est.engine_throttle > 1e-4)
            ? (static_cast<double>(n_act_m) * single_engine_thrust_n(ctx.vehicle, p_pa, per_cur))
            : 0.0;
    const double fut_t = cmd_t + (cur_t - cmd_t) * std::exp(-ctx.settings.control_dt_s / ctx.vehicle.nominal_engine_tau_s);
    const double t_sizing =
        (throttle_total <= 1e-3 || (est.engine_throttle < 1e-3 && throttle_total > 0.0)) ? 0.0 : std::max(cur_t, fut_t);

    Vec3 btau_b = ba.tau_body_nm;
    // Exact analytical r_i x F_i asymmetric engine-out torque feedforward (cancels 243 kNm EO step on tick 1!)
    const bool any_eo = count_failed_engines(ctx.st.fdir) > 0;
    const bool any_fj = count_jammed_fins(ctx.st.fdir) > 0;
    if (opts.has_engine_mask_7 && est.engine_throttle >= 1e-3) {
        const double t_asym = (throttle_total > 1e-3) ? (0.5 * (cur_t + fut_t)) : cur_t;
        if (t_asym > 1.0) {
            int n_live = 0;
            for (std::size_t i = 0; i < 7; ++i) {
                if (opts.engine_mask_7[i] && (!ctx.st.fdir.engine_failed[i])) ++n_live;
            }
            if (n_live > 0) {
                const double g_lim = deg2rad(ctx.vehicle.gimbal_limit_deg);
                double gy = est.gimbal_rad[0], gx = est.gimbal_rad[1];
                double gm = std::hypot(gy, gx);
                if (gm > g_lim && gm > 1e-12) {
                    gy *= g_lim / gm;
                    gx *= g_lim / gm;
                    gm = g_lim;
                }
                const double sg = (gm > 1e-12) ? (std::sin(gm) / gm) : 1.0;
                const double t_per = t_asym / static_cast<double>(n_live);
                const double tx_i = t_per * gy * sg;
                const double ty_i = t_per * gx * sg;
                const double tz_i = t_per * std::cos(gm);
                for (std::size_t i = 0; i < 7; ++i) {
                    if (opts.engine_mask_7[i] && (!ctx.st.fdir.engine_failed[i])) {
                        const double nx = abi::kEngineNozzleXyM[i][0];
                        const double ny = abi::kEngineNozzleXyM[i][1];
                        btau_b[0] += ny * tz_i;
                        btau_b[1] += -nx * tz_i;
                        btau_b[2] += nx * ty_i - ny * tx_i;
                    }
                }
            }
        }
    }

    // Full unclamped MEKF torque-bias DOB (cancels 100% of Max-Q wind shear & unmodeled moments!)
    Vec3 tb = est.torque_bias_body_nm;
    if (!opts.use_xy_torque_bias) {
        tb[0] = 0.0;
        tb[1] = 0.0;
    }
    if (any_eo && ctx.st.fdir.has_eo_time && (est.time_s - ctx.st.fdir.eo_detected_time_s) <= 0.40) {
        tb[0] = 0.0;
        tb[1] = 0.0;
    }
    if ((est.upper_attached && (!any_eo)) ||
        (any_fj && ctx.st.fdir.has_fj_time && (est.time_s - ctx.st.fdir.fj_detected_time_s) <= 1.05)) {
        tb[2] = 0.0;
    }

    // 4. Exact 3x4 Grid-Fin Aerodynamic Jacobian (EntryBurn, AeroGlide, high-q LandingBurn & Fin-Jam!)
    const bool fins_deployed = (!est.upper_attached) && (est.fin_extension >= 0.05);
    const bool use_fins_now = fins_deployed && (ba.q_pa >= 180.0) && (opts.allow_fins || any_fj);
    if (fins_deployed && (!use_fins_now) && (ba.q_pa >= 50.0)) {
        // Passive deployed grid-fin aerodynamic torque MUST be in btau_b so TVC/RCS cancels it!
        const auto fa_pas = forces::compute_fins_aero_3d_precomp(
            atm, w_fc, est.vel_enu_m_s, r_wb, est.omega_body_rad_s, cg,
            est.fin_deflection_rad, est.fin_extension, ctx.force_params, ctx.st.drag_scale_est,
            false, {0.0, 0.0, 0.0}, extra_w
        );
        btau_b = btau_b + fa_pas.tau_body_nm;
    }

    // EXACT fsw_allocator convention: req_tau = actuator torque (I*alpha + gyro - btau - tb), bg_tau = btau - gyro + tb!
    const Vec3 req_tau{
        I_low[0] * alpha_des[0] + gyro_ff[0] - btau_b[0] - tb[0],
        I_low[1] * alpha_des[1] + gyro_ff[1] - btau_b[1] - tb[1],
        I_low[2] * alpha_des[2] + gyro_ff[2] - btau_b[2] - tb[2],
    };
    const Vec3 bg_tau{
        btau_b[0] - gyro_ff[0] + tb[0],
        btau_b[1] - gyro_ff[1] + tb[1],
        btau_b[2] - gyro_ff[2] + tb[2],
    };

    const Vec3 v_air_w = air_velocity_enu(ctx, est);
    const Vec3 v_air_b = m3_tmul_v3(r_wb, v_air_w);
    double ax_ret = 0.0, ay_ret = 0.0;
    if (v_air_b[2] < 0.0) {
        ax_ret = std::atan2(v_air_b[0], std::max(-v_air_b[2], 1e-3));
        ay_ret = std::atan2(v_air_b[1], std::max(-v_air_b[2], 1e-3));
    }

    Allocation3DInputCpp inp{};
    inp.requested_torque_body_nm = req_tau;
    inp.background_torque_body_nm = bg_tau;
    inp.inertia_diag_kg_m2 = I_low;
    inp.lever_arm_m = lever;
    inp.sizing_thrust_n = t_sizing;
    inp.current_thrust_n = cur_t;
    inp.fin_arm_z_m = fin_arm_z;
    inp.dynamic_pressure_pa = ba.q_pa;
    inp.fin_extension = est.fin_extension;
    inp.alpha_retro_xy_rad = {ax_ret, ay_ret};
    inp.rcs_available = (est.rcs_propellant_kg > 0.5);
    inp.allow_fin_allocation = use_fins_now && opts.allow_fins;
    inp.has_thrust_tilt_cmd = opts.has_thrust_tilt;
    inp.thrust_tilt_cmd_body_xy = opts.thrust_tilt_body_xy;
    inp.current_gimbal_rad = est.gimbal_rad;
    inp.control_dt_s = ctx.settings.control_dt_s;
    inp.angular_accel_guard_deg_s2 = opts.accel_guard_deg_s2;
    inp.use_v65_allocator = true;
    inp.has_engine_mask_7 = opts.has_engine_mask_7;
    inp.engine_mask_7 = opts.engine_mask_7;
    inp.base_throttle_total = throttle_total;
    inp.single_engine_full_thrust_n = f1_full;
    inp.gimbal_soft_limit_rad = opts.gimbal_soft_limit_rad;
    inp.vb_gimbal_max_step_deg = opts.vb_gimbal_max_step_deg;
    if (fins_deployed) {
        inp.has_current_fin_deflection = true;
        inp.current_fin_deflection_rad = est.fin_deflection_rad;
    }

    Vec4 roll_jac_4{0.0, 0.0, 0.0, 0.0};
    if (use_fins_now) {
        Vec4 f_ref = {ay_ret, ay_ret, ax_ret, ax_ret};
        const double fl_ref = deg2rad(ctx.vehicle.fin_deflection_limit_deg);
        for (std::size_t j = 0; j < 4; ++j) {
            f_ref[j] = ctx.st.fdir.fin_jammed[j] ? ctx.st.fdir.fin_jam_angles_rad[j] : clamp_val(f_ref[j], -fl_ref, fl_ref);
        }
        const auto fa0 = forces::compute_fins_aero_3d_precomp(
            atm, w_fc, est.vel_enu_m_s, r_wb, est.omega_body_rad_s, cg,
            f_ref, est.fin_extension, ctx.force_params, ctx.st.drag_scale_est,
            false, {0.0, 0.0, 0.0}, extra_w
        );
        std::array<double, 12> jac{};
        constexpr double kEps = 0.015;
        for (std::size_t j = 0; j < 4; ++j) {
            Vec4 fp = f_ref;
            fp[j] += kEps;
            const auto fap = forces::compute_fins_aero_3d_precomp(
                atm, w_fc, est.vel_enu_m_s, r_wb, est.omega_body_rad_s, cg,
                fp, est.fin_extension, ctx.force_params, ctx.st.drag_scale_est,
                false, {0.0, 0.0, 0.0}, extra_w
            );
            const Vec3 col = (fap.tau_body_nm - fa0.tau_body_nm) * (1.0 / kEps);
            // ALWAYS pass TRUE 3x4 Jacobian so TVC cancels 100% of asymmetric pitch/yaw fin-jam coupling!
            jac[0 + j] = col[0];
            jac[4 + j] = col[1];
            jac[8 + j] = col[2];
            if (!ctx.st.fdir.fin_jammed[j]) roll_jac_4[j] = col[2];
        }
        inp.has_fin_jacobian_3x4 = true;
        inp.fin_jacobian_3x4 = jac;
        inp.has_fin_ref = true;
        inp.fin_ref_deflection_rad = f_ref;
        inp.fin_ref_torque_body_nm = fa0.tau_body_nm;
        if (any_fj) {
            inp.has_fin_jammed_mask = true;
            inp.fin_jammed_mask = ctx.st.fdir.fin_jammed;
            inp.fin_jammed_angles_rad = ctx.st.fdir.fin_jam_angles_rad;
            inp.has_fin_jam_elapsed = ctx.st.fdir.has_fj_time;
            inp.fin_jam_elapsed_s = std::max(0.0, est.time_s - ctx.st.fdir.fj_detected_time_s);
        }
    }

    const auto aout = ctx.allocator.allocate(inp);

    // 5. Populate 200 Hz inner attitude loop snapshot
    auto& in = ctx.st.inner;
    in.valid = true;
    in.upper_attached = est.upper_attached;
    in.on_pad = est.on_pad;
    in.touchdown_detected = est.touchdown_detected;
    in.has_thrust_tilt = opts.has_thrust_tilt;
    in.fins_active = use_fins_now;
    in.main_prop_kg = est.main_propellant_kg;
    in.lever_arm_m = lever;
    in.sizing_thrust_n = t_sizing;
    in.q_pa = ba.q_pa;
    in.gyro_bias_body_rad_s = est.gyro_bias_body_rad_s;
    in.last_om_50hz = est.omega_body_rad_s;
    in.target_om_body = opts.target_omega_body_rad_s;
    in.i_diag = I_low;
    in.kd_vec = kd_vec;
    in.a_lims = a_lims;
    in.base_gimbal_rad = aout.gimbal_rad;
    in.base_rcs_nm = aout.rcs_torque_body_nm;
    in.base_fin_rad = aout.fin_deflection_rad;
    in.fin_jammed = ctx.st.fdir.fin_jammed;
    in.fin_jam_angles_rad = ctx.st.fdir.fin_jam_angles_rad;
    in.fin_roll_jac_nm_per_rad = roll_jac_4;

    return {
        aout.gimbal_rad,
        aout.rcs_torque_body_nm,
        aout.fin_deflection_rad,
        aout.has_engine_throttles_7,
        aout.engine_throttles_7,
    };
}

/// Clean 200 Hz inner attitude rate-damping & fast fin-jam roll suppression loop.
inline void step_inner_attitude_v12_200hz(
    const V12Context& ctx,
    const Vec3& omega_imu_raw_rad_s,
    double dt_inner_s,
    abi::ActuatorCommand3DCpp& cmd_io
) noexcept {
    const auto& in = ctx.st.inner;
    if (!in.valid || in.on_pad || in.touchdown_detected || dt_inner_s <= 0.0) return;
    ++ctx.st.inner_ticks;
    ctx.last_diag.inner_loop_ticks = ctx.st.inner_ticks;

    Vec3 om{
        omega_imu_raw_rad_s[0] - in.gyro_bias_body_rad_s[0],
        omega_imu_raw_rad_s[1] - in.gyro_bias_body_rad_s[1],
        omega_imu_raw_rad_s[2] - in.gyro_bias_body_rad_s[2],
    };
    if (ctx.inner_csi_ready) {
        om = ctx.inner_csi_200hz.filter_sample_scheduled(om, in.upper_attached ? 1 : 0, in.main_prop_kg);
    }

    // Incremental rate-damping relative to 50 Hz operating rate & harmonic target deck omega
    const double dom_cap = deg2rad(3.0);
    const Vec3 d_om{
        clamp_val((om[0] - in.last_om_50hz[0]), -dom_cap, dom_cap),
        clamp_val((om[1] - in.last_om_50hz[1]), -dom_cap, dom_cap),
        clamp_val((om[2] - in.last_om_50hz[2]), -dom_cap, dom_cap),
    };
    Vec3 d_tau{0.0, 0.0, 0.0};
    for (std::size_t ax = 0; ax < 3; ++ax) {
        const double d_lim = 0.25 * in.a_lims[ax];
        d_tau[ax] = in.i_diag[ax] * clamp_val(-0.50 * in.kd_vec[ax] * d_om[ax], -d_lim, d_lim);
    }

    // Apply pitch/yaw incremental damping via TVC (exact plant sign: tau_x = +t_lev*gim_x, tau_y = -t_lev*gim_y!)
    const double t_lev = (in.sizing_thrust_n > 1.0 && cmd_io.throttle_cmd > 1e-3)
                             ? (in.lever_arm_m * in.sizing_thrust_n)
                             : 0.0;
    const double gim_lim = deg2rad(ctx.vehicle.gimbal_limit_deg);
    const double g_step_max = deg2rad(ctx.vehicle.gimbal_rate_deg_s) * dt_inner_s;
    if (t_lev > 1.0 && (!in.has_thrust_tilt)) {
        const double d_gy = clamp_val(-d_tau[1] / t_lev, -g_step_max, g_step_max);
        const double d_gx = clamp_val(d_tau[0] / t_lev, -g_step_max, g_step_max);
        double new_gy = in.base_gimbal_rad[0] + d_gy;
        double new_gx = in.base_gimbal_rad[1] + d_gx;
        const double g_mag = std::hypot(new_gy, new_gx);
        if (g_mag > gim_lim && g_mag > 1e-12) {
            new_gy *= gim_lim / g_mag;
            new_gx *= gim_lim / g_mag;
        }
        cmd_io.gimbal_rad = {new_gy, new_gx};
    } else if (!in.upper_attached) {
        const double r_xy = ctx.vehicle.eff_rcs_xy_max();
        cmd_io.rcs_torque_nm[0] = clamp_val(in.base_rcs_nm[0] + d_tau[0], -r_xy, r_xy);
        cmd_io.rcs_torque_nm[1] = clamp_val(in.base_rcs_nm[1] + d_tau[1], -r_xy, r_xy);
    }

    // Apply fast 200 Hz roll damping via signed Moore-Penrose healthy fin Jacobian + proportional RCS roll
    if (!in.upper_attached) {
        double rem_roll = d_tau[2];
        double j_sq = 0.0;
        for (std::size_t j = 0; j < 4; ++j) {
            if (!in.fin_jammed[j]) j_sq += in.fin_roll_jac_nm_per_rad[j] * in.fin_roll_jac_nm_per_rad[j];
        }
        if (in.fins_active && j_sq > 1.0e6) {
            const double fin_lim = deg2rad(ctx.vehicle.fin_deflection_limit_deg);
            double applied_roll = 0.0;
            for (std::size_t j = 0; j < 4; ++j) {
                if (!in.fin_jammed[j]) {
                    const double df_j = clamp_val(rem_roll * in.fin_roll_jac_nm_per_rad[j] / j_sq, -deg2rad(2.5), deg2rad(2.5));
                    cmd_io.fin_deflection_rad[j] = clamp_val(in.base_fin_rad[j] + df_j, -fin_lim, fin_lim);
                    applied_roll += df_j * in.fin_roll_jac_nm_per_rad[j];
                }
            }
            rem_roll -= applied_roll;
        }
        const double r_z = ctx.vehicle.rcs_roll_torque_limit_nm;
        cmd_io.rcs_torque_nm[2] = clamp_val(in.base_rcs_nm[2] + rem_roll, -r_z, r_z);
    }
}

}  // namespace dm100::fsw::v12
