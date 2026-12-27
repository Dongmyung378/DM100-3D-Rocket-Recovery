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

struct V12MecoPred {
    double h_meco_m{60'000.0};
    double v_iner_m_s{1'800.0};
    double v_rel_m_s{1'500.0};
    double t_rem_s{0.0};
};

/// 4-step coupled gravity-turn MECO predictor (exact 7-engine or 6-engine Ascent-EO thrust).
[[nodiscard]] inline V12MecoPred predict_ascent_meco_4step(
    const V12Context& ctx,
    const abi::EstimatedState3DCpp& est,
    int n_healthy,
    double m_res_target_kg,
    double launch_az_rad,
    double pitch_bias_rad
) noexcept {
    double h = std::max(0.0, est.pos_enu_m[2]);
    const double ux = std::sin(launch_az_rad);
    const double uy = std::cos(launch_az_rad);
    double v_dr = est.vel_enu_m_s[0] * ux + est.vel_enu_m_s[1] * uy;
    double v_z = est.vel_enu_m_s[2];
    double m_prop = std::max(0.0, est.main_propellant_kg);
    const double m_burn_rem = std::max(0.0, m_prop - m_res_target_kg);
    if (m_burn_rem <= 10.0 || n_healthy <= 0) {
        const double v_rot = 465.1 * std::cos(deg2rad(ctx.latitude_deg)) * std::sin(launch_az_rad);
        const double v_rel = std::hypot(v_dr, v_z);
        const double v_iner = std::hypot(v_dr + v_rot, v_z);
        return {h, v_iner, v_rel, 0.0};
    }

    const double f_sl_tot = (static_cast<double>(n_healthy) / 7.0) * ctx.vehicle.sea_level_thrust_n;
    const double mdot_max = f_sl_tot / std::max(ctx.vehicle.sea_level_isp_s * kG0, 1.0);
    const double t_est_tot = clamp_val(m_burn_rem / std::max(mdot_max * 0.92, 1.0), 1.0, 140.0);
    constexpr int kSteps = 4;
    const double dt = t_est_tot / static_cast<double>(kSteps);
    const double m_dry_stack =
        ctx.vehicle.booster_dry_mass_kg() + std::max(est.rcs_propellant_kg, 0.0) + ctx.vehicle.upper_total_mass_kg;

    double t_acc = 0.0;
    for (int k = 0; k < kSteps; ++k) {
        if (m_prop <= m_res_target_kg + 1.0) break;
        const Vec3 atm = ctx.forecast_atmo->at(h);
        const double p_pa = atm[1];
        const double rho = atm[2];
        const double m = m_dry_stack + m_prop;
        const double t_avail = static_cast<double>(n_healthy) * single_engine_thrust_n(ctx.vehicle, p_pa, 1.0);
        const double thr = clamp_val((4.42 * kG0 * m) / std::max(t_avail, 1.0), 0.36, 1.0);
        const double thrust = t_avail * thr;
        const double mdot = mdot_max * thr;
        const double step_dt = std::min(dt, (m_prop - m_res_target_kg) / std::max(mdot, 1.0));

        const double v_mag = std::hypot(v_dr, v_z);
        double fpa = (v_mag > 40.0) ? std::atan2(v_z, std::max(v_dr, 1.0)) : (0.5 * kPi - deg2rad(8.0));
        const double pitch = clamp_val(fpa + pitch_bias_rad, deg2rad(8.0), deg2rad(88.0));
        const double q = 0.5 * rho * v_mag * v_mag;
        const double drag = q * kPi * ctx.vehicle.body_radius_m * ctx.vehicle.body_radius_m * 0.36;
        const double g = local_gravity_m_s2(ctx, h);
        const double a_cent = (v_dr * v_dr) / (kEarthRadiusM + h);

        const double a_dr = (thrust * std::cos(pitch) - drag * (v_dr / std::max(v_mag, 1.0))) / m;
        const double a_z = (thrust * std::sin(pitch) - drag * (v_z / std::max(v_mag, 1.0))) / m - g + a_cent;

        h += v_z * step_dt + 0.5 * a_z * step_dt * step_dt;
        v_dr += a_dr * step_dt;
        v_z += a_z * step_dt;
        m_prop = std::max(m_res_target_kg, m_prop - mdot * step_dt);
        t_acc += step_dt;
    }
    const double v_rot = 465.1 * std::cos(deg2rad(ctx.latitude_deg)) * std::sin(launch_az_rad);
    const double v_rel = std::hypot(v_dr, v_z);
    const double v_iner = std::hypot(v_dr + v_rot, v_z);
    return {h, v_iner, v_rel, t_acc};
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
        cmd.phase = abi::PhaseId::Ascent;
        cmd.mission_mode = m_mode;
        cmd.fdir_state = f_state;
        if (st.pad_abort_latched) {
            cmd.throttle_cmd = 0.0;
            cmd.active_engines = 0;
            cmd.release_hold_down = false;
            cmd.pad_abort_commanded = true;
            return cmd;
        }
        cmd.throttle_cmd = 1.0;
        cmd.active_engines = 7;
        cmd.has_engine_mask_7 = true;
        cmd.engine_mask_7 = {true, true, true, true, true, true, true};
        cmd.release_hold_down = (est.time_s >= ctx.gnc_v2.hold_down_duration_s - 0.015);
        cmd.pad_abort_commanded = false;
        return cmd;
    }

    // --- 2. Pre-Max-Q DOLILU Crosswind Pre-Bias (computed once at liftoff from forecast profile) ---
    const double launch_az_rad = deg2rad(ctx.gnc_v2.launch_azimuth_deg);
    const Vec2 u_cr{std::cos(launch_az_rad), -std::sin(launch_az_rad)};
    const bool is_retro_sso = (ctx.gnc_v2.launch_azimuth_deg > 160.0);

    if (!st.dolilu_computed) {
        st.dolilu_computed = true;
        // Weighted crosswind impulse integral across Max-Q & jetstream altitudes [2..16 km]
        static constexpr std::array<double, 6> kAlts{2'000.0, 5'000.0, 8'000.0, 10'500.0, 13'000.0, 16'000.0};
        static constexpr std::array<double, 6> kWts{0.10, 0.14, 0.22, 0.26, 0.18, 0.10};
        double w_cr_int = 0.0;
        for (std::size_t i = 0; i < 6; ++i) {
            const Vec3 w_k = forecast_wind_at(ctx, kAlts[i], 60.0);
            w_cr_int += kWts[i] * (w_k[0] * u_cr[0] + w_k[1] * u_cr[1]);
        }
        // Pre-bias azimuth upwind before Max-Q so winter jetstreams push IIP toward centerline
        st.dolilu_yaw_bias_rad = deg2rad(clamp_val(-0.075 * w_cr_int, -2.6, 2.6));
        st.asc_kick_deg = ctx.st.asds_active ? 5.10 : (is_retro_sso ? 6.80 : 5.55);
        st.asc_meco_reserve_kg = ctx.vehicle.ascent_separation_min_main_propellant_kg + 120.0;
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
                                                         ctx.st.asds_active ? 8'550.0 : 10'150.0)
                                              : ctx.vehicle.ascent_separation_min_main_propellant_kg);
    const V12MecoPred pred_nom = predict_ascent_meco_4step(
        ctx, est, n_healthy, base_res, launch_az_rad, deg2rad(st.asc_pitch_trim_deg)
    );
    // S1/S2 Energy Handoff on EO: allow burning down toward sep_min_gate + 140 kg (NEVER below gate!)
    const double v_iner_floor = ctx.st.asds_active ? 1'920.0 : (is_retro_sso ? 1'490.0 : 1'760.0);
    double m_res_cmd = std::max(base_res, sep_min_gate) + 120.0;
    if ((!abort_mode) && eo_active && pred_nom.v_iner_m_s < v_iner_floor && est.pos_enu_m[2] > 18'000.0) {
        const double dv_short = v_iner_floor - pred_nom.v_iner_m_s;
        const double extra_burn = clamp_val(dv_short * 9.5, 0.0, 950.0);
        m_res_cmd = std::max(sep_min_gate + 140.0, m_res_cmd - extra_burn);
    }
    st.asc_meco_reserve_kg = m_res_cmd;

    // --- 5. MECO Cutoff & Quiet Separation Alignment ---
    const double h = est.pos_enu_m[2];
    const double v_mag = norm3(est.vel_enu_m_s);
    const double h_hi_cut = ctx.st.asds_active ? 70'500.0 : 70'500.0;
    const bool ready_meco =
        st.asc_past_max_q && (h >= 46'000.0) && (v_mag >= 1'320.0) &&
        ((est.main_propellant_kg <= st.asc_meco_reserve_kg) || (h >= h_hi_cut));
    if (ready_meco && (!st.asc_cutoff_latched)) {
        st.asc_cutoff_latched = true;
        st.asc_cutoff_time_s = est.time_s;
    }

    if (st.asc_cutoff_latched) {
        const Vec3 dir_sep = (v_air_mag > 10.0) ? (v_air * (1.0 / v_air_mag)) : Vec3{0.0, 0.0, 1.0};
        V12AttitudeOpts aopt{};
        aopt.rate_limit_deg_s = 5.0;
        aopt.accel_limit_deg_s2 = 2.0;
        aopt.accel_guard_deg_s2 = 3.0;
        aopt.roll_rate_damp_only = true;
        const auto att = attitude_allocate_v12(ctx, est, dir_sep, 0.0, aopt);
        abi::ActuatorCommand3DCpp cmd{};
        cmd.throttle_cmd = 0.0;
        cmd.active_engines = 0;
        cmd.gimbal_rad = att.gimbal_rad;
        cmd.rcs_torque_nm = att.rcs_torque_nm;
        cmd.phase = abi::PhaseId::Ascent;
        cmd.mission_mode = m_mode;
        cmd.fdir_state = f_state;
        return cmd;
    }

    // --- 6. Desired Thrust Direction: Vertical Tower Clear -> Pitchover + DOLILU -> Gravity Turn + ALR + FTS ---
    const double t_fly = std::max(0.0, est.time_s - (ctx.gnc_v2.use_hold_down_sequencer ? ctx.gnc_v2.hold_down_duration_s : 0.0));
    Vec3 dir_des{0.0, 0.0, 1.0};

    if (h < 180.0 || t_fly < 7.5) {
        // Vertical climb with slight upwind lean to protect tower clearance under 15.4 m/s wind
        const double w_tower = smoothstep((h - 15.0) / 40.0) * (1.0 - smoothstep((h - 140.0) / 40.0));
        const double lean_x = clamp_val(-0.0012 * w_fc[0] * w_tower, -0.025, 0.025);
        const double lean_y = clamp_val(-0.0012 * w_fc[1] * w_tower, -0.025, 0.025);
        dir_des = {lean_x, lean_y, 1.0};
    } else if (t_fly < 22.0) {
        // Smooth pitch-over along DOLILU-prebiased azimuth
        const double az_eff = launch_az_rad + st.dolilu_yaw_bias_rad;
        const double s_k = smoothstep((t_fly - 7.5) / 11.0);
        const double tilt = deg2rad(st.asc_kick_deg) * s_k;
        dir_des = {
            std::sin(tilt) * std::sin(az_eff),
            std::sin(tilt) * std::cos(az_eff),
            std::cos(tilt),
        };
    } else {
        // Base direction = air-relative velocity vector (zero-alpha gravity turn!)
        const Vec3 v_hat = (v_air_mag > 10.0) ? (v_air * (1.0 / v_air_mag)) : Vec3{0.0, 0.0, 1.0};
        const double v_h = std::hypot(v_hat[0], v_hat[1]);
        const double fpa_air = std::atan2(v_hat[2], std::max(v_h, 1e-6));
        const double az_air = (v_h > 1e-4) ? std::atan2(v_hat[0], v_hat[1]) : launch_az_rad;

        // 6a. PEG MECO Altitude Regulator (smoothly gated out during peak q >= 18 kPa!)
        const double h_tgt = ctx.st.asds_active ? 66'500.0 : (is_retro_sso ? 57'500.0 : 62'000.0);
        const double h_err_km = (h_tgt - pred_nom.h_meco_m) / 1'000.0;
        const double w_q_free = 1.0 - smoothstep((q_pa - 12'000.0) / 6'500.0);
        const double w_post_q = st.asc_past_max_q ? 1.0 : (0.35 * w_q_free);
        const double pitch_corr_deg = clamp_val(0.62 * h_err_km * w_post_q, -5.5, 6.5);
        st.asc_pitch_trim_deg += 0.12 * (pitch_corr_deg - st.asc_pitch_trim_deg);

        // 6b. Pre-Max-Q DOLILU + Post-Max-Q Launch-Azimuth Corridor Restoration (FTS <= 25 km!)
        const double g_loc = local_gravity_m_s2(ctx, h);
        const double disc_iip = std::max(0.0, est.vel_enu_m_s[2] * est.vel_enu_m_s[2] + 2.0 * g_loc * std::max(0.0, h));
        const double t_iip = (est.vel_enu_m_s[2] + std::sqrt(disc_iip)) / std::max(g_loc, 1.0);
        const Vec2 iip_xy{est.pos_enu_m[0] + est.vel_enu_m_s[0] * t_iip, est.pos_enu_m[1] + est.vel_enu_m_s[1] * t_iip};
        const double iip_cr_m = iip_xy[0] * u_cr[0] + iip_xy[1] * u_cr[1];
        const double v_cr_m_s = est.vel_enu_m_s[0] * u_cr[0] + est.vel_enu_m_s[1] * u_cr[1];

        const double max_alpha_q_deg =
            (q_pa >= 18'000.0) ? clamp_val(2.0 - 0.8 * smoothstep((q_pa - 22'000.0) / 10'000.0), 0.9, 2.0)
                               : (2.0 + 4.8 * w_q_free);

        double yaw_bias_deg = 0.0;
        if (st.asc_past_max_q || q_pa < 15'000.0) {
            // Pull velocity azimuth smoothly back to launch_az_rad + closed-loop crossrange nulling
            const double cr_corr_deg = clamp_val(-0.48 * (iip_cr_m / 1'000.0) - 0.11 * v_cr_m_s, -15.0, 15.0);
            const double az_tgt = launch_az_rad + deg2rad(cr_corr_deg);
            double d_az = az_tgt - az_air;
            while (d_az > kPi) d_az -= 2.0 * kPi;
            while (d_az < -kPi) d_az += 2.0 * kPi;
            const double w_corr = st.asc_past_max_q ? 1.0 : (0.35 * w_q_free);
            yaw_bias_deg += clamp_val(w_corr * rad2deg(d_az) * std::max(std::cos(fpa_air), 0.35), -max_alpha_q_deg, max_alpha_q_deg);
        }
        if (!st.asc_past_max_q && q_pa < 16'000.0) {
            yaw_bias_deg += rad2deg(st.dolilu_yaw_bias_rad) * (1.0 - smoothstep((q_pa - 10'000.0) / 6'000.0));
        }
        if (!st.asc_past_max_q && std::abs(iip_cr_m) > 11'500.0) {
            const double excess_km = (std::abs(iip_cr_m) - 11'500.0) / 1'000.0;
            const double sign_cr = (iip_cr_m > 0.0) ? -1.0 : 1.0;
            yaw_bias_deg += sign_cr * std::min(max_alpha_q_deg, 0.25 * excess_km);
        }

        // 6c. Zero-Lag IMU Normal-Force Aerodynamic Load Relief (ALR) CBF (q >= 12 kPa)
        double alr_pitch_deg = 0.0;
        double alr_yaw_deg = 0.0;
        if (est.has_v110_asc_a_perp && q_pa >= 12'000.0) {
            const double w_alr = smoothstep((q_pa - 12'000.0) / 6'000.0);
            // Project zero-lag IMU lateral accel onto pitch-up and crossrange axes
            const Vec3 u_pitch_perp{-std::sin(fpa_air) * std::sin(az_air), -std::sin(fpa_air) * std::cos(az_air), std::cos(fpa_air)};
            const Vec3 u_yaw_perp{std::cos(az_air), -std::sin(az_air), 0.0};
            const double a_p = v3_dot(est.v110_asc_a_perp_enu_m_s2, u_pitch_perp);
            const double a_y = v3_dot(est.v110_asc_a_perp_enu_m_s2, u_yaw_perp);
            alr_pitch_deg = clamp_val(-0.45 * w_alr * a_p, -2.2, 2.2);
            alr_yaw_deg = clamp_val(-0.45 * w_alr * a_y, -2.2, 2.2);
        }

        // Combine pitch & yaw offsets and enforce strict total-AoA cap during high-q
        double d_fpa_deg = st.asc_pitch_trim_deg * w_q_free + alr_pitch_deg;
        double d_yaw_deg = yaw_bias_deg + alr_yaw_deg;
        const double d_tot_deg = std::hypot(d_fpa_deg, d_yaw_deg);
        if (d_tot_deg > max_alpha_q_deg && d_tot_deg > 1e-6) {
            const double sc = max_alpha_q_deg / d_tot_deg;
            d_fpa_deg *= sc;
            d_yaw_deg *= sc;
        }
        const double fpa_cmd = clamp_val(fpa_air + deg2rad(d_fpa_deg), deg2rad(10.0), deg2rad(88.0));
        const double az_cmd = az_air + deg2rad(d_yaw_deg) / std::max(std::cos(fpa_cmd), 0.35);
        dir_des = {
            std::cos(fpa_cmd) * std::sin(az_cmd),
            std::cos(fpa_cmd) * std::cos(az_cmd),
            std::sin(fpa_cmd),
        };
    }

    // --- 7. Throttle Schedule (Max-Q bucket + 4.40 g axial cap + 6-engine full throttle) ---
    const double mass = nominal_mass_kg(ctx, est);
    const double f_avail = static_cast<double>(n_healthy) * single_engine_thrust_n(ctx.vehicle, p_pa, 1.0);
    const double max_thr_frac = static_cast<double>(n_healthy) / 7.0;
    const double min_thr_frac = ctx.vehicle.single_engine_min_throttle * max_thr_frac;
    double thr_req = max_thr_frac;
    // Max-Q structural bucket (keep max_q < 36 kPa << 42 kPa limit)
    if (q_pa > 25'000.0 && (!eo_active)) {
        const double q_red = 0.24 * smoothstep((q_pa - 25'000.0) / 9'000.0);
        thr_req = std::min(thr_req, max_thr_frac * (1.0 - q_red));
    }
    // Axial g-load cap (< 4.35 g << 4.50 g limit)
    const double thr_g_cap = (4.35 * kG0 * mass / std::max(f_avail, 1.0)) * max_thr_frac;
    thr_req = clamp_val(std::min(thr_req, thr_g_cap), min_thr_frac, max_thr_frac);

    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 6.0;
    aopt.roll_rate_limit_deg_s = 4.5;
    aopt.accel_limit_deg_s2 = 2.6;
    aopt.roll_accel_limit_deg_s2 = 2.8;
    aopt.accel_guard_deg_s2 = 3.5;
    aopt.use_xy_torque_bias = (t_fly > 2.0);
    aopt.has_engine_mask_7 = true;
    aopt.engine_mask_7 = eng_mask;
    const auto att = attitude_allocate_v12(ctx, est, dir_des, thr_req, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.throttle_cmd = thr_req;
    cmd.active_engines = n_healthy;
    cmd.gimbal_rad = att.gimbal_rad;
    cmd.rcs_torque_nm = att.rcs_torque_nm;
    cmd.phase = abi::PhaseId::Ascent;
    cmd.has_engine_mask_7 = true;
    cmd.engine_mask_7 = eng_mask;
    cmd.has_engine_throttles_7 = att.has_engine_throttles_7;
    cmd.engine_throttles_7 = att.engine_throttles_7;
    cmd.mission_mode = m_mode;
    cmd.fdir_state = f_state;
    return cmd;
}

}  // namespace dm100::fsw::v12
