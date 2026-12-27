#pragma once

/// DM100-R v12.0 Clean-Sheet Modular GNC — Top-Level Mission Coordinator (`V12CleanGuidance`).
///
/// Orchestrates all 8 mission phases across 5 clean modules (`v12_types`, `v12_fdir_allocator`,
/// `v12_ascent_peg_alr`, `v12_boostback_entry_glide`, `v12_terminal_landing`) with ZERO legacy
/// version-flag branches, ZERO dynamic heap allocation, and strict SIL/HIL FSW isolation.

#include "dm100/fsw/v12_clean/v12_ascent_peg_alr.hpp"
#include "dm100/fsw/v12_clean/v12_boostback_entry_glide.hpp"
#include "dm100/fsw/v12_clean/v12_fdir_allocator.hpp"
#include "dm100/fsw/v12_clean/v12_terminal_landing.hpp"
#include "dm100/fsw/v12_clean/v12_types.hpp"

namespace dm100::fsw::v12 {

inline void reset_v12_state(V12State& st, const abi::GncV2ConfigCpp& gv2, const abi::SensorConfig3DCpp& sc) noexcept {
    st = V12State{};
    st.asds_active = gv2.use_asds_landing && (!gv2.asds_auto_select);
    st.fdir.delay_steps = std::max(0, sc.observation_delay_steps + sc.action_delay_steps);
    st.fdir.mission_mode = st.asds_active ? abi::MissionModeId::Asds : abi::MissionModeId::Rtls;
}

/// 50 Hz Clean-Sheet Mission Step (`use_v120_clean_gnc == true`).
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_v12_50hz(
    const V12Context& ctx, const abi::TelemetryPacket3DCpp& pkt
) noexcept {
    auto& st = ctx.st;
    ctx.last_diag.last_step_mpc_solved = false;
    ctx.last_diag.last_step_mpc_solve_ms = 0.0;
    ctx.last_diag.has_mpc_traj = false;
    ctx.last_diag.mpc_traj_len = 0;
    st.inner.valid = false;

    // 1. Clean MEKF separation handoff (never teleport to dropped/stale GPS packet)
    if (st.was_upper_attached && (!pkt.upper_attached)) {
        if (pkt.gps_valid && (!pkt.packet_dropped) && pkt.has_gps_pos && pkt.has_gps_vel) {
            ctx.estimator.reset_for_separation(pkt.gps_pos_enu_m, pkt.gps_vel_enu_m_s, pkt.time_s);
        } else {
            ctx.estimator.reset_for_separation(ctx.estimator.p, ctx.estimator.v, pkt.time_s);
        }
        st.was_upper_attached = false;
        st.phase = abi::PhaseId::Flip;
        st.flip_start_s = -1.0;
    }

    // 2. Causal 15-State MEKF + 2-Tier Radar RAIM + Zero-Lag IMU Residual Observe
    abi::EstimatedState3DCpp est = ctx.estimator.observe(pkt);

    // 3. Causal ASDS RF Datalink -> 3-Harmonic + Short-Horizon Angular-Rate Wave Predictor
    if (ctx.gnc_v2.use_asds_landing && pkt.deck_datalink_valid && (!pkt.packet_dropped)) {
        ctx.wave_predictor.observe(
            pkt.deck_datalink_time_s,
            pkt.deck_pos_enu_m,
            pkt.deck_vel_enu_m_s,
            pkt.deck_quat_wxyz,
            pkt.deck_omega_world_rad_s
        );
        st.has_deck_meas = true;
        st.last_deck_t_s = pkt.deck_datalink_time_s;
        st.last_deck_pos = pkt.deck_pos_enu_m;
        st.last_deck_vel = pkt.deck_vel_enu_m_s;
        st.last_deck_om_w = pkt.deck_omega_world_rad_s;
    }

    // 4. Causal Engine-Out & `< 0.20 s` Hinge-Saturation-Immune Fin-Jam FDIR
    const double rho_f = ctx.forecast_atmo->at(est.pos_enu_m[2])[2];
    const Vec3 v_air_f = air_velocity_enu(ctx, est);
    const double q_f = 0.5 * rho_f * v3_dot(v_air_f, v_air_f);
    if (ctx.gnc_v2.use_fdir_v2) {
        update_fdir_50hz(ctx, pkt, est, q_f);
        const int eo_cnt = count_failed_engines(st.fdir);
        if (eo_cnt > st.prev_eo_cnt) {
            ctx.estimator.reset_torque_bias_on_reconfig(est.upper_attached, false);
            est.torque_bias_body_nm[0] = 0.0;
            est.torque_bias_body_nm[1] = 0.0;
            st.prev_eo_cnt = eo_cnt;
        }
        const int fj_cnt = count_jammed_fins(st.fdir);
        if (fj_cnt > st.prev_fj_cnt) {
            ctx.estimator.reset_torque_bias_on_reconfig(est.upper_attached, true);
            est.torque_bias_body_nm[2] = 0.0;
            st.prev_fj_cnt = fj_cnt;
        }
    }

    // 5. Clean 8-Phase Dispatch
    abi::ActuatorCommand3DCpp cmd{};
    if (est.touchdown_detected) {
        cmd = step_touchdown_settle_v12(ctx, est);
    } else if (est.upper_attached) {
        cmd = step_ascent_v12(ctx, pkt, est);
    } else if (st.phase == abi::PhaseId::Flip) {
        cmd = step_flip_v12(ctx, est);
    } else if (st.phase == abi::PhaseId::Boostback) {
        cmd = step_boostback_v12(ctx, est);
    } else if (st.phase == abi::PhaseId::Coast) {
        cmd = step_coast_v12(ctx, est);
    } else if (st.phase == abi::PhaseId::EntryBurn) {
        cmd = step_entry_burn_v12(ctx, est);
    } else if (st.phase == abi::PhaseId::AeroGlide) {
        const double z_surf = st.asds_active ? predict_deck_at(ctx, est.time_s).pos_enu_m[2] : 0.0;
        const double h_ig = compute_hoverslam_ignition_height_v12(ctx, est);
        if ((est.pos_enu_m[2] - z_surf) <= h_ig) {
            cmd = step_landing_burn_v12(ctx, est);
        } else {
            cmd = step_aero_glide_v12(ctx, est, h_ig);
        }
    } else {
        cmd = step_landing_burn_v12(ctx, est);
    }

    // 6. Sync Diagnostics & Record Command into Causal Observers
    ctx.last_diag.phase = cmd.phase;
    ctx.last_diag.roll_deg = rad2deg(coords::roll_angle_rad(est.quat_wxyz));
    ctx.last_diag.active_engines = cmd.active_engines;
    ctx.last_diag.inner_loop_ticks = st.inner_ticks;
    ctx.last_diag.native_mpc_used = (st.mpc_valid_solves > 0);
    ctx.last_diag.sensor_health_mask = ctx.estimator.sensor_health_mask_;
    ctx.last_diag.rtls_to_asds_divert = st.rtls_to_asds_divert;
    ctx.last_diag.wave_off_divert = st.wave_off_divert;
    ctx.last_diag.has_wave_off_time = st.has_wave_off_time;
    ctx.last_diag.wave_off_time_s = st.wave_off_time_s;

    // 7. Advance internal delayed fin & gimbal actuator models (exact plant-lag mirror)
    const std::size_t act_d = static_cast<std::size_t>(std::max(0, ctx.sensor_cfg.action_delay_steps));
    if (st.fin_q_cnt < V12State::kActQCap) {
        st.fin_cmd_q[(st.fin_q_head + st.fin_q_cnt++) % V12State::kActQCap] = cmd.fin_deflection_rad;
    } else {
        st.fin_cmd_q[st.fin_q_head] = cmd.fin_deflection_rad;
        st.fin_q_head = (st.fin_q_head + 1) % V12State::kActQCap;
    }
    Vec4 fin_exec = cmd.fin_deflection_rad;
    if (st.fin_q_cnt > act_d) { fin_exec = st.fin_cmd_q[st.fin_q_head]; st.fin_q_head = (st.fin_q_head + 1) % V12State::kActQCap; --st.fin_q_cnt; }
    else if (act_d > 0) { fin_exec = {0.0, 0.0, 0.0, 0.0}; }
    if (est.upper_attached || est.fin_extension < 0.05) {
        st.fin_model_rad = {0.0, 0.0, 0.0, 0.0};
    } else {
        const double a_f = 1.0 - std::exp(-ctx.settings.control_dt_s / std::max(ctx.vehicle.fin_actuator_tau_s, 1e-4));
        const double max_df = deg2rad(ctx.vehicle.fin_deflection_rate_deg_s) * ctx.settings.control_dt_s, fl = deg2rad(ctx.vehicle.fin_deflection_limit_deg);
        for (std::size_t j = 0; j < 4; ++j) {
            st.fin_model_rad[j] = st.fdir.fin_jammed[j] ? st.fdir.fin_jam_angles_rad[j]
                                                        : clamp_val(st.fin_model_rad[j] + clamp_val((fin_exec[j] - st.fin_model_rad[j]) * a_f, -max_df, max_df), -fl, fl);
        }
    }
    if (st.gim_q_cnt < V12State::kActQCap) {
        st.gim_cmd_q[(st.gim_q_head + st.gim_q_cnt++) % V12State::kActQCap] = cmd.gimbal_rad;
    } else {
        st.gim_cmd_q[st.gim_q_head] = cmd.gimbal_rad;
        st.gim_q_head = (st.gim_q_head + 1) % V12State::kActQCap;
    }
    Vec2 gim_exec = cmd.gimbal_rad;
    if (st.gim_q_cnt > act_d) { gim_exec = st.gim_cmd_q[st.gim_q_head]; st.gim_q_head = (st.gim_q_head + 1) % V12State::kActQCap; --st.gim_q_cnt; }
    else if (act_d > 0) { gim_exec = {0.0, 0.0}; }
    {
        const double dt_h = 0.5 * ctx.settings.control_dt_s, a_g = 1.0 - std::exp(-dt_h / std::max(ctx.vehicle.gimbal_tau_s, 1e-4));
        const double max_dg = deg2rad(ctx.vehicle.gimbal_rate_deg_s) * dt_h, gl = deg2rad(ctx.vehicle.gimbal_limit_deg);
        for (int sub = 0; sub < 2; ++sub) {
            for (std::size_t j = 0; j < 2; ++j) st.gimbal_model_rad[j] = clamp_val(st.gimbal_model_rad[j] + clamp_val((gim_exec[j] - st.gimbal_model_rad[j]) * a_g, -max_dg, max_dg), -gl, gl);
            const double gn = std::hypot(st.gimbal_model_rad[0], st.gimbal_model_rad[1]);
            if (gn > gl && gn > 1e-12) { st.gimbal_model_rad[0] *= gl / gn; st.gimbal_model_rad[1] *= gl / gn; }
        }
    }

    ctx.estimator.record_command(est.time_s, cmd);
    if (ctx.gnc_v2.use_fdir_v2) {
        fdir_record_command(st.fdir, cmd);
    }
    return cmd;
}

}  // namespace dm100::fsw::v12
