#pragma once

/// DM100-R v12.0 Clean-Sheet Modular GNC — Powered Ascent PEG, Pre-Max-Q DOLILU,
/// Zero-Lag IMU Aerodynamic Load Relief (ALR), Dynamic FTS & 6-Engine Ascent-EO.
///
/// Zero legacy flags, zero seed-specific constants, strictly physical closed-loop steering.

#include <algorithm>
#include <cmath>

#include "dm100/fsw/v12_clean/v12_fdir_allocator.hpp"
#include "dm100/fsw/v12_clean/v12_types.hpp"

namespace dm100::fsw::v12 {

struct V12MecoPred { double h_meco_m{60'000.0}, v_iner_m_s{1'800.0}, v_rel_m_s{1'500.0}, t_rem_s{0.0}, bb_req_kg{4'500.0}; };

/// 4-step coupled gravity-turn MECO & finite-burn boostback energy predictor (7-eng or 6-eng EO).
[[nodiscard]] inline V12MecoPred predict_ascent_meco_4step(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est, int n_healthy,
    double m_res_target_kg, double launch_az_rad, double pitch_bias_rad
) noexcept {
    double h = std::max(0.0, est.pos_enu_m[2]);
    const double ux = std::sin(launch_az_rad), uy = std::cos(launch_az_rad);
    double x_dr = est.pos_enu_m[0] * ux + est.pos_enu_m[1] * uy, v_dr = est.vel_enu_m_s[0] * ux + est.vel_enu_m_s[1] * uy, v_z = est.vel_enu_m_s[2];
    double m_prop = std::max(0.0, est.main_propellant_kg);
    const double m_burn_rem = std::max(0.0, m_prop - m_res_target_kg);
    const double v_rot = 465.1 * std::cos(deg2rad(ctx.latitude_deg)) * std::sin(launch_az_rad);
    auto calc_bb = [&](double hm, double xm, double vdm, double vzm) noexcept -> double {
        const double t_bal = (std::max(vzm, 0.0) + std::sqrt(std::max(0.0, vzm * vzm + 2.0 * kG0 * std::max(hm, 1'000.0)))) / kG0;
        const double dv_bb = std::max(0.0, vdm + clamp_val(xm / std::max(t_bal - 22.0, 45.0), 0.0, 900.0));
        const double m_b0 = ctx.vehicle.booster_dry_mass_kg() + std::max(est.rcs_propellant_kg, 0.0) + m_res_target_kg;
        return m_b0 * (1.0 - std::exp(-dv_bb / (334.0 * kG0)));
    };
    if (m_burn_rem <= 10.0 || n_healthy <= 0)
        return {h, std::hypot(v_dr + v_rot, v_z), std::hypot(v_dr, v_z), 0.0, calc_bb(h, x_dr, v_dr, v_z)};

    const double f_sl_tot = (static_cast<double>(n_healthy) / 7.0) * ctx.vehicle.sea_level_thrust_n;
    const double mdot_max = f_sl_tot / std::max(ctx.vehicle.sea_level_isp_s * kG0, 1.0);
    const double dt = clamp_val(m_burn_rem / std::max(mdot_max * 0.92, 1.0), 1.0, 140.0) / 4.0;
    const double m_dry_stack = ctx.vehicle.booster_dry_mass_kg() + std::max(est.rcs_propellant_kg, 0.0) + ctx.vehicle.upper_total_mass_kg;
    double t_acc = 0.0;
    for (int k = 0; k < 4; ++k) {
        if (m_prop <= m_res_target_kg + 1.0) break;
        const Vec3 atm = ctx.forecast_atmo->at(h);
        const double p_pa = atm[1], rho = atm[2], m = m_dry_stack + m_prop;
        const double t_avail = static_cast<double>(n_healthy) * single_engine_thrust_n(ctx.vehicle, p_pa, 1.0);
        const double thr = clamp_val((4.42 * kG0 * m) / std::max(t_avail, 1.0), 0.36, 1.0);
        const double thrust = t_avail * thr, mdot = mdot_max * thr;
        const double step_dt = std::min(dt, (m_prop - m_res_target_kg) / std::max(mdot, 1.0));
        const double v_mag = std::hypot(v_dr, v_z);
        const double fpa = (v_mag > 40.0) ? std::atan2(v_z, std::max(v_dr, 1.0)) : (0.5 * kPi - deg2rad(8.0));
        const double pitch = clamp_val(fpa + pitch_bias_rad, deg2rad(8.0), deg2rad(88.0));
        const double drag = 0.5 * rho * v_mag * v_mag * kPi * ctx.vehicle.body_radius_m * ctx.vehicle.body_radius_m * 0.36;
        const double a_dr = (thrust * std::cos(pitch) - drag * (v_dr / std::max(v_mag, 1.0))) / m;
        const double a_z = (thrust * std::sin(pitch) - drag * (v_z / std::max(v_mag, 1.0))) / m - local_gravity_m_s2(ctx, h) + (v_dr * v_dr) / (kEarthRadiusM + h);
        x_dr += v_dr * step_dt + 0.5 * a_dr * step_dt * step_dt; h += v_z * step_dt + 0.5 * a_z * step_dt * step_dt;
        v_dr += a_dr * step_dt; v_z += a_z * step_dt;
        m_prop = std::max(m_res_target_kg, m_prop - mdot * step_dt); t_acc += step_dt;
    }
    return {h, std::hypot(v_dr + v_rot, v_z), std::hypot(v_dr, v_z), t_acc, calc_bb(h, x_dr, v_dr, v_z)};
}

/// Phase 1: Hold-Down Check / Pad Abort, DOLILU, IMU-ALR, Dynamic FTS & Coupled PEG Ascent.
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_ascent_v12(
    const V12Context& ctx, const abi::TelemetryPacket3DCpp& pkt, const abi::EstimatedState3DCpp& est
) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::Ascent;
    const abi::MissionModeId m_mode = st.fdir.mission_mode;
    const abi::FdirStateId f_state = current_fdir_state_id(st.fdir);

    // --- 1. Hold-Down Health Check & Pad Abort ---
    if (ctx.gnc_v2.use_hold_down_sequencer && (st.pad_abort_latched || pkt.hold_down_clamped)) {
        if ((!st.pad_abort_latched) && pkt.has_chamber_p_7 && est.time_s >= 0.65 &&
            est.time_s < ctx.gnc_v2.hold_down_duration_s - 0.02) {
            bool any_low = false;
            for (int i = 0; i < 7; ++i) {
                if (pkt.engine_chamber_pressure_ratio_7[static_cast<std::size_t>(i)] < 0.72) any_low = true;
            }
            st.hold_down_anom_cnt = any_low ? (st.hold_down_anom_cnt + 1) : 0;
            if (st.hold_down_anom_cnt >= 3) st.pad_abort_latched = true;
        }
        abi::ActuatorCommand3DCpp cmd{};
        cmd.phase = abi::PhaseId::Ascent; cmd.mission_mode = m_mode; cmd.fdir_state = f_state;
        if (st.pad_abort_latched) {
            cmd.throttle_cmd = 0.0; cmd.active_engines = 0;
            cmd.release_hold_down = false; cmd.pad_abort_commanded = true;
            return cmd;
        }
        cmd.throttle_cmd = 1.0; cmd.active_engines = 7; cmd.has_engine_mask_7 = true;
        cmd.engine_mask_7 = {true, true, true, true, true, true, true};
        cmd.release_hold_down = (est.time_s >= ctx.gnc_v2.hold_down_duration_s - 0.015);
        cmd.pad_abort_commanded = false;
        return cmd;
    }

    // --- 2. Pre-Max-Q DOLILU Crosswind Pre-Bias (computed once at liftoff from forecast profile) ---
    const double launch_az_rad = deg2rad(ctx.gnc_v2.launch_azimuth_deg);
    const Vec2 u_dr{std::sin(launch_az_rad), std::cos(launch_az_rad)};
    const Vec2 u_cr{std::cos(launch_az_rad), -std::sin(launch_az_rad)};
    const bool is_polar = (std::abs(ctx.gnc_v2.launch_azimuth_deg - 90.0) > 25.0);
    const double retro_frac = clamp_val(-std::sin(launch_az_rad), 0.0, 0.70);

    if (!st.dolilu_computed) {
        st.dolilu_computed = true;
        const Vec3 w1 = forecast_wind_at(ctx, 1'000.0, 15.0), wj = forecast_wind_at(ctx, 10'500.0, 60.0);
        const double w1_cr = w1[0] * u_cr[0] + w1[1] * u_cr[1], wj_cr = wj[0] * u_cr[0] + wj[1] * u_cr[1];
        const double wj_ex = std::max(0.0, std::abs(wj_cr) - 48.0) * (wj_cr >= 0.0 ? 1.0 : -1.0);
        const double kick_y_deg = clamp_val(0.035 * w1_cr + (ctx.st.asds_active ? 0.0 : (0.052 * wj_ex)), -1.5, 1.5);
        st.dolilu_yaw_bias_rad = deg2rad(kick_y_deg);
        st.asc_kick_deg = ctx.st.asds_active ? 5.10 : (is_polar ? (6.20 + 1.20 * retro_frac) : 5.55);
        st.asc_meco_reserve_kg = ctx.vehicle.ascent_separation_min_main_propellant_kg + 185.0;
    }

    // --- 3. Current atmospheric & dynamic state ---
    const Vec3 atm = ctx.forecast_atmo->at(est.pos_enu_m[2]);
    const double p_pa = atm[1];
    const double rho = atm[2];
    const Vec3 w_fc = forecast_wind_at(ctx, est.pos_enu_m[2], est.time_s);
    const Vec3 v_air = {est.vel_enu_m_s[0] - w_fc[0], est.vel_enu_m_s[1] - w_fc[1], est.vel_enu_m_s[2] - w_fc[2]};
    const double v_air_mag = norm3(v_air);
    const double q_pa = 0.5 * rho * v_air_mag * v_air_mag;
    if (q_pa > st.asc_max_q_seen_pa) st.asc_max_q_seen_pa = q_pa;
    if (st.asc_max_q_seen_pa > 12'000.0 && q_pa < 0.82 * st.asc_max_q_seen_pa) st.asc_past_max_q = true;

    const auto [n_healthy, eng_mask] = select_healthy_engine_mask(7, st.fdir.engine_failed);
    const bool eo_active = (n_healthy < 7);
    const bool abort_mode = (m_mode == abi::MissionModeId::DownrangeSplashdownAbort);

    // --- 4. Coupled 4-Step PEG Target Reserve (STRICTLY obeys episode_runner separation gate!) ---
    const double sep_min_gate =
        abort_mode ? 3'500.0
                   : (eo_active ? std::min(ctx.vehicle.ascent_separation_min_main_propellant_kg, 9'500.0)
                                : ctx.vehicle.ascent_separation_min_main_propellant_kg);
    double base_res = abort_mode ? 4'200.0
                                 : (eo_active ? std::min(ctx.vehicle.ascent_separation_min_main_propellant_kg,
                                                         ctx.st.asds_active ? 8'500.0 : 10'350.0)
                                              : ctx.vehicle.ascent_separation_min_main_propellant_kg);
    const V12MecoPred pred_nom = predict_ascent_meco_4step(
        ctx, est, n_healthy, base_res, launch_az_rad, deg2rad(-st.asc_pitch_trim_deg)
    );
    const double v_iner_floor = ctx.st.asds_active ? 1'950.0 : (is_polar ? 1'510.0 : 1'760.0);
    double m_res_cmd = std::max(base_res, sep_min_gate) + 185.0;
    if ((!abort_mode) && eo_active && pred_nom.v_iner_m_s < v_iner_floor && est.pos_enu_m[2] > 18'000.0) {
        const double dv_short = v_iner_floor - pred_nom.v_iner_m_s;
        const double extra_burn = clamp_val(dv_short * 8.5, 0.0, ctx.st.asds_active ? 950.0 : 650.0);
        m_res_cmd = std::max(sep_min_gate + (ctx.st.asds_active ? 195.0 : 450.0), m_res_cmd - extra_burn);
    }
    st.asc_meco_reserve_kg = m_res_cmd;

    // --- 5. MECO Cutoff & Quiet Separation Alignment (Fix #5: predictive altitude ceiling guard!) ---
    const double h = est.pos_enu_m[2], v_mag = norm3(est.vel_enu_m_s), vz_now = est.vel_enu_m_s[2];
    const double h_cut_lim = eo_active ? 76'000.0 : 74'500.0;
    const bool h_hi_trig = (h >= 64'000.0) && ((h + std::max(0.0, vz_now) * 1.6) >= h_cut_lim);
    const bool ready_meco = st.asc_past_max_q && (h >= 46'500.0) && (v_mag >= 1'320.0) && ((est.main_propellant_kg <= st.asc_meco_reserve_kg + 25.0) || h_hi_trig);
    if (ready_meco && (!st.asc_cutoff_latched)) { st.asc_cutoff_latched = true; st.asc_cutoff_time_s = est.time_s; }

    if (st.asc_cutoff_latched) {
        const Vec3 dir_sep = (v_air_mag > 10.0) ? (v_air * (1.0 / v_air_mag)) : Vec3{0.0, 0.0, 1.0};
        V12AttitudeOpts aopt{};
        aopt.rate_limit_deg_s = 5.0; aopt.roll_rate_limit_deg_s = 5.0;
        aopt.accel_limit_deg_s2 = 2.0; aopt.roll_accel_limit_deg_s2 = 2.0;
        aopt.accel_guard_deg_s2 = 3.0; aopt.roll_rate_damp_only = false;
        const auto att = attitude_allocate_v12(ctx, est, dir_sep, 0.0, aopt);
        abi::ActuatorCommand3DCpp cmd{};
        cmd.throttle_cmd = 0.0; cmd.active_engines = 0; cmd.gimbal_rad = att.gimbal_rad; cmd.rcs_torque_nm = att.rcs_torque_nm;
        cmd.phase = abi::PhaseId::Ascent; cmd.mission_mode = m_mode; cmd.fdir_state = f_state;
        return cmd;
    }

    // --- 6. Inertial Launch-Azimuth Pitchover + DOLILU + Vacuum PEG + FTS + Dynamic q*alpha Clamp ---
    const double t_fly = std::max(0.0, est.time_s - (ctx.gnc_v2.use_hold_down_sequencer ? ctx.gnc_v2.hold_down_duration_s : 0.0));
    const double v_dr = est.vel_enu_m_s[0] * u_dr[0] + est.vel_enu_m_s[1] * u_dr[1];
    const double v_cr = est.vel_enu_m_s[0] * u_cr[0] + est.vel_enu_m_s[1] * u_cr[1];
    const double vz = est.vel_enu_m_s[2];
    const Vec3 v_air_hat = (v_air_mag > 10.0) ? (v_air * (1.0 / v_air_mag)) : Vec3{0.0, 0.0, 1.0};
    Vec3 dir_des{0.0, 0.0, 1.0};
    double kp_asc_sc = 1.0, kd_asc_sc = 1.0, acc_asc_lim = 2.8;

    if (t_fly < 6.0) {
        // Vertical climb with 1.2 deg gentle tower clearance away from -X West tower
        const double tw_w = smoothstep((h - 16.0) / 6.0) * (1.0 - smoothstep((h - 36.0) / 20.0));
        dir_des = {deg2rad(1.2) * tw_w, 0.0, 1.0};
    } else if (t_fly < 16.5) {
        // Smooth pitch-over along launch azimuth + gentle low-thrust loft + downwind DOLILU lead
        const double s_k = smoothstep((t_fly - 6.0) / 10.5);
        const double ts_loft = (!ctx.st.asds_active) ? std::min(2.2, 60.0 * std::max(0.0, 0.985 - est.thrust_scale_est)) : 0.0;
        const double px = deg2rad(clamp_val(st.asc_kick_deg - ts_loft, 2.2, 9.0)) * s_k;
        const double py = st.dolilu_yaw_bias_rad * s_k;
        const double th = std::hypot(px, py);
        if (th > 1e-6) {
            const double st_t = std::sin(th) / th;
            dir_des = {st_t * (px * u_dr[0] + py * u_cr[0]), st_t * (px * u_dr[1] + py * u_cr[1]), std::cos(th)};
        }
    } else {
        // Inertial gravity-turn angles from vertical in (u_dr, u_cr) frame
        const double vz_pos = std::max(vz, 5.0);
        const double flow_x = std::atan2(v_dr, vz_pos), flow_y = std::atan2(v_cr, vz_pos);
        const double gt_blend = smoothstep((t_fly - 16.5) / 4.0);
        double pitch_x = (1.0 - gt_blend) * deg2rad(st.asc_kick_deg) + gt_blend * flow_x;
        double pitch_y = (1.0 - gt_blend) * st.dolilu_yaw_bias_rad + gt_blend * flow_y;

        // Exact Ballistic IIP Cross-Track Error (matches v32::compute_ascent_iip_cross_track_m)
        const double disc_iip = std::max(0.0, vz * vz + 2.0 * kG0 * std::max(0.0, h));
        const double t_iip = (vz + std::sqrt(disc_iip)) / kG0;
        const double iip_cr_m = (est.pos_enu_m[0] + est.vel_enu_m_s[0] * t_iip) * u_cr[0] +
                                (est.pos_enu_m[1] + est.vel_enu_m_s[1] * t_iip) * u_cr[1];
        const double abs_iip_cr = std::abs(iip_cr_m);
        const double q_hqa_min = ctx.vehicle.safety_high_q_alpha_min_q_pa;
        const double q_fts_unlock = q_hqa_min - 800.0;

        // 6a. Propellant-Fraction Gravity Turn + Closed-Loop 4-Step PEG + Over-Flat & Boostback-Energy Guard
        const double rem_prop = std::max(0.0, est.main_propellant_kg - sep_min_gate);
        const double tot_burn = std::max(ctx.vehicle.main_propellant_kg - sep_min_gate, 1.0);
        const double frac = clamp_val(1.0 - rem_prop / tot_burn, 0.0, 1.0);
        const double h_tgt = ctx.st.asds_active ? 66'500.0 : (eo_active ? 62'500.0 : 60'500.0);
        double target_gt_deg = ctx.st.asds_active ? 36.2 : (is_polar ? (40.5 + 5.5 * retro_frac) : 36.8);
        if (eo_active && (!ctx.st.asds_active)) target_gt_deg -= (is_polar ? 9.5 : 5.5);
        const double bb_cap_kg = eo_active ? 6'800.0 : 8'400.0;
        const double bb_loft = (!ctx.st.asds_active) ? std::min(18.0, std::max(0.0, pred_nom.bb_req_kg - bb_cap_kg) / 65.0) : 0.0;
        const double h_err_km = (pred_nom.h_meco_m - h_tgt) / 1'000.0;
        const double hi_z_push = (ctx.st.asds_active ? 9.5 : 22.0) * smoothstep((h - 36'000.0) / 10'000.0) *
                                 smoothstep((vz - (ctx.st.asds_active ? 760.0 : 480.0)) / 220.0) +
                                 (ctx.st.asds_active ? 10.0 : 6.0) * smoothstep((pred_nom.h_meco_m - 69'500.0) / 4'000.0);
        const double trim_raw_deg = clamp_val(0.95 * h_err_km + hi_z_push - bb_loft, -20.0, 20.0);
        st.asc_pitch_trim_deg += 0.14 * (trim_raw_deg - st.asc_pitch_trim_deg);
        if (h > 4'200.0) {
            const double w_gt = smoothstep((h - 4'200.0) / 5'000.0);
            double px_prog = deg2rad(clamp_val(target_gt_deg * frac + st.asc_pitch_trim_deg * smoothstep((frac - 0.22) / 0.18), 4.0, 62.0));
            // Closed-loop over-flat climb-angle guard (prevents low-TWR/high-drag separation_gate_missed!)
            const double px_ceil = ctx.st.asds_active
                                       ? deg2rad(20.0 + 42.0 * smoothstep((h - 4'000.0) / 30'000.0))
                                       : deg2rad((is_polar ? 24.0 : 19.0) + (is_polar ? 32.0 : 21.0) * smoothstep((h - 6'000.0) / 34'000.0));
            if (flow_x > px_ceil) px_prog = std::min(px_prog, px_ceil - 0.65 * (flow_x - px_ceil));
            pitch_x = (1.0 - w_gt) * pitch_x + w_gt * px_prog;
        }

        // 6b. Active Cross-Track IIP-Nulling FTS Controller (actively arrests flow_y + v_cr + iip_cr!)
        if (h > 3'500.0) {
            const double w_fts_h = smoothstep((h - 3'500.0) / 2'500.0);
            const double y_lim = ctx.st.asds_active ? 24.0 : 38.0;
            const double py_rel = clamp_val(-2.40 * flow_y - deg2rad(iip_cr_m / 420.0 + v_cr / 3.2), -deg2rad(y_lim), deg2rad(y_lim));
            pitch_y = flow_y + w_fts_h * py_rel;
        }

        // 6c. Exact Quadratic Slender-Body + Crossflow Zero-Lag IMU-ALR (matches forces_3d.hpp!)
        const Vec3 v_air_hat_alr = v_air_hat;
        Vec3 dir_raw{0.0, 0.0, 1.0};
        {
            const double th_raw = std::min(std::hypot(pitch_x, pitch_y), deg2rad(74.0));
            if (th_raw > 1e-6) {
                const double st_r = std::sin(th_raw) / std::hypot(pitch_x, pitch_y);
                dir_raw = {st_r * (pitch_x * u_dr[0] + pitch_y * u_cr[0]), st_r * (pitch_x * u_dr[1] + pitch_y * u_cr[1]), std::cos(th_raw)};
            }
        }
        Vec3 v_flow_eff = v_air_hat_alr, v_flow_nf = v_air_hat_alr;
        double w_gust_slew = 0.0;
        if (est.has_v110_asc_a_perp && q_pa > 3'500.0 && h >= 500.0 && h <= 22'500.0 && ctx.vehicle.ascent_slender_lift_slope > 0.1) {
            st.asc_ap_hist[st.asc_ap_idx] = est.v110_asc_a_perp_enu_m_s2;
            st.asc_ap_idx = (st.asc_ap_idx + 1) % 14;
            if (st.asc_ap_cnt < 14) ++st.asc_ap_cnt;
            const double w_alr = smoothstep((q_pa - 3'500.0) / 2'500.0) * smoothstep((h - 500.0) / 500.0) *
                                 (1.0 - smoothstep((h - 19'500.0) / 3'000.0));
            if (w_alr > 1e-6) {
                const Mat3 r_wb_a = coords::quat_to_rotmat(est.quat_wxyz);
                const Vec3 bz_a{r_wb_a[2], r_wb_a[5], r_wb_a[8]}, &ap = est.v110_asc_a_perp_enu_m_s2;
                const double bz_dr = bz_a[0] * u_dr[0] + bz_a[1] * u_dr[1], bz_n = std::max(1e-6, std::hypot(bz_dr, bz_a[2]));
                const double m_alr = (v_air_mag > 1.0) ? (v_air_mag / std::sqrt(1.4 * kRAir * std::max(atm[0], 150.0))) : 0.0;
                const double dm1 = (m_alr - 1.05) / 0.22, dms = std::max(0.0, m_alr - 1.15);
                const double corr = 1.0 + 0.35 * std::exp(-(dm1 * dm1)) + (0.12 + 0.14 / std::sqrt(1.0 + dms * dms)) * smoothstep((m_alr - 0.95) / 0.45);
                const double m_a = std::max(nominal_mass_kg(ctx, est), 10'000.0), r_a = ctx.vehicle.body_radius_m;
                const double b_lin = std::max(1.5, q_pa * corr * ctx.vehicle.ascent_slender_lift_slope * kPi * r_a * r_a / m_a);
                const double a_quad = std::max(0.0, q_pa * corr * ctx.vehicle.normal_cd * (2.0 * r_a * ctx.vehicle.body_length_m) / m_a);
                const Vec3 t_p{bz_a[2] * u_dr[0] / bz_n, bz_a[2] * u_dr[1] / bz_n, -bz_dr / bz_n}, t_c{u_cr[0], u_cr[1], 0.0};
                auto shift_flow = [&](const Vec3& a_in, bool fts_atten, double& da_out) noexcept -> Vec3 {
                    const double ap_dr = a_in[0] * u_dr[0] + a_in[1] * u_dr[1], ap_cr = a_in[0] * u_cr[0] + a_in[1] * u_cr[1];
                    const double ap_p = (ap_dr * bz_a[2] - a_in[2] * bz_dr) / bz_n, a_mag = std::hypot(ap_p, ap_cr);
                    const double a_eff = std::max(0.0, a_mag - 0.04);
                    da_out = (a_eff > 1e-9) ? ((2.0 * a_eff) / (b_lin + std::sqrt(b_lin * b_lin + 4.0 * a_quad * a_eff))) : 0.0;
                    if (a_mag <= 1e-9 || da_out <= 0.0) return v_air_hat_alr;
                    const double da_cl = std::min(deg2rad(5.6), 0.96 * da_out) * w_alr;
                    double dy = -(ap_cr / a_mag) * da_cl;
                    if (fts_atten && (!ctx.st.asds_active) && dy * iip_cr_m > 0.0 && abs_iip_cr > 3'500.0)
                        dy *= 1.0 - 0.74 * smoothstep((abs_iip_cr - 3'500.0) / 3'500.0);
                    const Vec3 vf = v_air_hat_alr + t_p * (-(ap_p / a_mag) * da_cl) + t_c * dy;
                    return vf * (1.0 / std::max(norm3(vf), 1e-9));
                };
                double da_raw = 0.0, da_nf = 0.0;
                v_flow_eff = shift_flow(ap, true, da_raw);
                if (da_raw > 0.0) w_gust_slew = smoothstep((q_pa - 10'000.0) / 3'500.0) * smoothstep((rad2deg(da_raw) - 0.50) / 0.95);
                if (q_pa >= q_hqa_min) {
                    Vec3 s_ap{0.0, 0.0, 0.0};
                    for (std::size_t k = 0; k < st.asc_ap_cnt; ++k) s_ap = s_ap + st.asc_ap_hist[k];
                    v_flow_nf = shift_flow(s_ap * (1.0 / static_cast<double>(st.asc_ap_cnt)), false, da_nf);
                }
            }
        }

        // 6d. Exact Max-Q HQA CBF (FTS-safe hold-open + smooth q=14.5kPa ramp) + Immediate Post-Max-Q FTS Unlock
        const double q_kpa = std::max(q_pa * 1e-3, 0.1);
        double alpha_budget_deg = 36.0;
        if (q_pa >= q_hqa_min - 500.0) {
            const double w_div_cr = ((!ctx.st.asds_active) && (iip_cr_m * v_cr > 0.0))
                                        ? (smoothstep((h - 6'500.0) / 2'500.0) * smoothstep((abs_iip_cr - 5'000.0) / 3'000.0))
                                        : 0.0;
            const double fts_hqa_open = (!ctx.st.asds_active)
                                            ? (0.85 * std::max(w_div_cr, smoothstep((h - 9'500.0) / 2'500.0) * smoothstep((abs_iip_cr - 9'000.0) / 3'500.0)))
                                            : 0.0;
            alpha_budget_deg = std::min(1.38 + fts_hqa_open, (45.0 + 24.0 * fts_hqa_open) / q_kpa);
        } else if (q_pa > 14'500.0 && h < 11'500.0 && abs_iip_cr < 12'000.0) {
            alpha_budget_deg = std::min(3.20 - 1.82 * smoothstep((q_pa - 14'500.0) / 5'000.0), 66.0 / q_kpa);
        } else {
            const double u_q = smoothstep((q_pa - 2'500.0) / 12'000.0);
            alpha_budget_deg = std::min((1.0 - u_q) * 36.0 + u_q * 3.8, 110.0 / q_kpa);
        }
        if (q_pa < q_fts_unlock && h > 8'000.0 && abs_iip_cr > 4'000.0) {
            const double w_ul = smoothstep((q_fts_unlock - q_pa) / 1'800.0) * smoothstep((abs_iip_cr - 4'000.0) / 3'000.0);
            alpha_budget_deg = std::max(alpha_budget_deg, std::min(34.0, 128.0 / q_kpa) * w_ul);
            w_gust_slew = std::max(w_gust_slew, w_ul);
        }
        const double cos_a = clamp_val(v3_dot(dir_raw, v_flow_eff), -1.0, 1.0);
        const double ang_a = std::acos(cos_a), max_a_rad = deg2rad(alpha_budget_deg);
        if (ang_a > max_a_rad && ang_a > 1e-6) {
            Vec3 perp = dir_raw - v_flow_eff * cos_a;
            if ((!ctx.st.asds_active) && abs_iip_cr > 8'000.0 && q_pa < q_hqa_min) {
                const double p_cr = perp[0] * u_cr[0] + perp[1] * u_cr[1];
                const Vec3 perp_cr{p_cr * u_cr[0], p_cr * u_cr[1], 0.0};
                perp = perp_cr + (perp - perp_cr) * (1.0 - 0.78 * smoothstep((abs_iip_cr - 8'000.0) / 4'500.0));
            }
            const double pn = norm3(perp);
            dir_des = (pn > 1e-9) ? (v_flow_eff * std::cos(max_a_rad) + perp * (std::sin(max_a_rad) / pn)) : v_flow_eff;
        } else {
            dir_des = dir_raw;
        }
        // Fix #1a: Pre-MECO 4.5 s FREE 7-engine TVC alignment to v_air_hat (FTS-guarded; gentle gains <= 2.8 deg/s^2!)
        if (st.asc_past_max_q && h > 38'000.0) {
            const double w_pm_raw = std::max(
                1.0 - smoothstep((est.main_propellant_kg - (st.asc_meco_reserve_kg + 350.0)) / 2'200.0),
                smoothstep((h + std::max(0.0, vz) * 1.6 - (h_cut_lim - 5'000.0)) / 4'200.0)
            );
            const double w_pm = w_pm_raw * (ctx.st.asds_active ? 1.0 : (1.0 - smoothstep((abs_iip_cr - 14'000.0) / 5'000.0)));
            if (w_pm > 1e-4) {
                dir_des = dir_des * (1.0 - w_pm) + v_air_hat * w_pm;
                dir_des = dir_des * (1.0 / std::max(norm3(dir_des), 1e-9));
                w_gust_slew = std::max(w_gust_slew, 0.70 * w_pm);
                kp_asc_sc = 1.0 + 0.65 * w_pm;
                kd_asc_sc = 1.0 + 0.35 * w_pm;
            }
        }
        // P3-1h: 14-tap (0.28 s @ 50 Hz) FIR Flex-1/2/Pogo-notched surgical High-Q AoA relief (q >= 20 kPa, acc <= 2.8)
        if (q_pa >= q_hqa_min) {
            const Mat3 r_wb_q = coords::quat_to_rotmat(est.quat_wxyz);
            const Vec3 bz_q{r_wb_q[2], r_wb_q[5], r_wb_q[8]};
            const double a_ca_nf = rad2deg(std::acos(clamp_val(v3_dot(bz_q, v_flow_nf), -1.0, 1.0)));
            const double w_hqa = smoothstep((a_ca_nf - 4.25) / 0.55);
            if (w_hqa > 1e-4) {
                w_gust_slew = std::max(w_gust_slew, 0.70 * w_hqa);
                kp_asc_sc = std::max(kp_asc_sc, 1.0 + 0.75 * w_hqa);
                kd_asc_sc = std::max(kd_asc_sc, 1.0 + 0.35 * w_hqa);
            }
        }
        // Causal transonic buffet-rejecting command LPF + gust-adaptive slew limiter (strict <= 2.8 deg/s^2!)
        if (!st.asc_dir_filt_init) { st.asc_dir_filt = dir_des; st.asc_dir_filt_init = true; }
        else {
            const double tau_pf = 0.30 - 0.16 * w_gust_slew;
            const double a_pf = 1.0 - std::exp(-ctx.settings.control_dt_s / tau_pf);
            const double c_df = clamp_val(v3_dot(st.asc_dir_filt, dir_des), -1.0, 1.0), ang_df = std::acos(c_df);
            if (ang_df > 1e-6) {
                const double step_ang = std::min(a_pf * ang_df, deg2rad(5.0 + 13.0 * w_gust_slew) * ctx.settings.control_dt_s);
                const Vec3 d_perp = dir_des - st.asc_dir_filt * c_df;
                const double dpn = norm3(d_perp);
                if (dpn > 1e-9) st.asc_dir_filt = st.asc_dir_filt * std::cos(step_ang) + d_perp * (std::sin(step_ang) / dpn);
                st.asc_dir_filt = st.asc_dir_filt * (1.0 / std::max(norm3(st.asc_dir_filt), 1e-9));
            }
            dir_des = st.asc_dir_filt;
        }
    }

    // --- 7. Throttle Schedule (Max-Q bucket + 4.35 g axial cap + 6-engine full throttle) ---
    const double mass = nominal_mass_kg(ctx, est);
    const double f_avail = static_cast<double>(n_healthy) * single_engine_thrust_n(ctx.vehicle, p_pa, 1.0);
    const double max_thr_frac = static_cast<double>(n_healthy) / 7.0;
    const double min_thr_frac = ctx.vehicle.single_engine_min_throttle * max_thr_frac;
    double thr_req = max_thr_frac;
    if (q_pa > 20'500.0 && (!eo_active)) {
        thr_req = std::min(thr_req, max_thr_frac * (1.0 - 0.30 * smoothstep((q_pa - 20'500.0) / 8'500.0)));
    }
    const double thr_g_cap = (4.35 * kG0 * mass / std::max(f_avail, 1.0)) * max_thr_frac;
    thr_req = clamp_val(std::min(thr_req, thr_g_cap), min_thr_frac, max_thr_frac);

    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 7.0; aopt.roll_rate_limit_deg_s = 7.0;
    aopt.accel_limit_deg_s2 = acc_asc_lim; aopt.roll_accel_limit_deg_s2 = 4.2; aopt.accel_guard_deg_s2 = 4.2;
    aopt.kp_xy_scale = kp_asc_sc; aopt.kd_xy_scale = kd_asc_sc; aopt.rcs_deadband_nm = 250.0;
    aopt.use_xy_torque_bias = (t_fly > 2.0); aopt.has_engine_mask_7 = true; aopt.engine_mask_7 = eng_mask;
    const auto att = attitude_allocate_v12(ctx, est, dir_des, thr_req, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.throttle_cmd = thr_req; cmd.active_engines = n_healthy;
    cmd.gimbal_rad = att.gimbal_rad; cmd.rcs_torque_nm = att.rcs_torque_nm; cmd.phase = abi::PhaseId::Ascent;
    cmd.has_engine_mask_7 = true; cmd.engine_mask_7 = eng_mask;
    cmd.has_engine_throttles_7 = att.has_engine_throttles_7; cmd.engine_throttles_7 = att.engine_throttles_7;
    cmd.mission_mode = m_mode; cmd.fdir_state = f_state;
    return cmd;
}

}  // namespace dm100::fsw::v12
