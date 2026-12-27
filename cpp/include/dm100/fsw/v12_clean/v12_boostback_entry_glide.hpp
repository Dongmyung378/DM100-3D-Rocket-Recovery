#pragma once

/// DM100-R v12.0 Clean-Sheet Modular GNC — Flip, Boostback, Coast, EntryBurn & AeroGlide.
///
/// Reuses `trajectory_pred.hpp` RK2 WGS84+Coriolis+SRP IIP predictor and `v12_fdir_allocator.hpp`.
/// Zero legacy flags, zero seed-specific constants.

#include <algorithm>
#include <cmath>

#include "dm100/fsw/v12_clean/v12_fdir_allocator.hpp"
#include "dm100/fsw/v12_clean/v12_types.hpp"

namespace dm100::fsw::v12 {

/// Update traj_params causal wind/drag fields before calling `gnc::predict_rtls_iip_3d`.
inline void sync_traj_params_v12(const V12Context& ctx, const abi::EstimatedState3DCpp& est, int bb_eng) noexcept {
    auto& tp = ctx.traj_params;
    tp.boostback_engines = std::clamp(bb_eng, 1, 3);
    tp.use_v100_wind_eso = est.has_ascent_wind_profile || est.has_eso_descent;
    tp.v100_ascent_wind_weight = est.has_ascent_wind_profile ? (ctx.st.asds_active ? 0.50 : 0.70) : 0.0;
    tp.v100_asds_synoptic_only = ctx.st.asds_active;
    if (est.has_ascent_wind_profile) tp.v100_ascent_wind_knots_xy = est.ascent_wind_knots_xy_m_s;
    tp.v100_has_eso_wind = est.has_eso_descent;
    tp.v100_eso_wind_xy = est.eso_wind_resid_xy_m_s;
    tp.v100_eso_wind_alt_m = est.eso_wind_alt_m;
    tp.v100_eso_cd_scale = clamp_val(est.eso_cd_scale_est, 0.78, 1.25);
    ctx.st.drag_scale_est = tp.v100_eso_cd_scale;
}

/// Predict 2D IIP [m] at handoff altitude using RK2 trajectory_pred.hpp.
[[nodiscard]] inline Vec3 predict_iip_v12(
    const V12Context& ctx,
    const abi::EstimatedState3DCpp& est,
    double burn_dur_s,
    const Vec2& bb_dir_xy,
    bool include_eb,
    double handoff_z_m,
    double dt_s
) noexcept {
    const double mass = nominal_mass_kg(ctx, est);
    return gnc::predict_rtls_iip_3d(
        est.pos_enu_m,
        est.vel_enu_m_s,
        mass,
        est.time_s,
        est.engine_throttle,
        burn_dur_s,
        bb_dir_xy,
        ctx.st.eb_done,
        include_eb,
        handoff_z_m,
        dt_s,
        clamp_val(est.accel_bias_world_m_s2[0], -1.8, 1.8),
        clamp_val(est.accel_bias_world_m_s2[1], -1.8, 1.8),
        ctx.st.drag_scale_est,
        *ctx.forecast_atmo,
        *ctx.forecast_wind,
        ctx.traj_params
    );
}

/// Solve 3-iteration finite-burn boostback direction & duration to land IIP on RTLS pad (0, 0).
inline void solve_boostback_plan_v12(const V12Context& ctx, const abi::EstimatedState3DCpp& est, int bb_eng) noexcept {
    sync_traj_params_v12(ctx, est, bb_eng);
    const Vec2 tgt{0.0, 0.0};
    // Initial guess: reverse horizontal velocity + point toward pad
    Vec2 d_vec{-est.vel_enu_m_s[0] - 0.0045 * est.pos_enu_m[0], -est.vel_enu_m_s[1] - 0.0045 * est.pos_enu_m[1]};
    double d_nrm = std::hypot(d_vec[0], d_vec[1]);
    Vec2 dir = (d_nrm > 1e-6) ? Vec2{d_vec[0] / d_nrm, d_vec[1] / d_nrm} : Vec2{-1.0, 0.0};

    // Secant/bisection search on burn duration [0..52 s], updating azimuth each outer pass
    double t_best = clamp_val(ctx.st.bb_burn_rem_s > 0.5 ? ctx.st.bb_burn_rem_s : 24.0, 0.0, 52.0);
    for (int outer = 0; outer < 3; ++outer) {
        double lo = 0.0, hi = 50.0;
        const Vec3 iip_lo = predict_iip_v12(ctx, est, lo, dir, true, 1'200.0, 0.45);
        double f_lo = (iip_lo[0] - tgt[0]) * dir[0] + (iip_lo[1] - tgt[1]) * dir[1];
        if (f_lo >= 0.0) {
            t_best = 0.0;
        } else {
            // Coarse scan then binary refine
            for (int it = 0; it < 7; ++it) {
                const double mid = 0.5 * (lo + hi);
                const Vec3 iip_m = predict_iip_v12(ctx, est, mid, dir, true, 1'200.0, 0.45);
                const double f_m = (iip_m[0] - tgt[0]) * dir[0] + (iip_m[1] - tgt[1]) * dir[1];
                if (f_m < 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            t_best = 0.5 * (lo + hi);
        }
        // Refine crossrange direction from predicted IIP residual
        const Vec3 iip_fin = predict_iip_v12(ctx, est, t_best, dir, true, 1'200.0, 0.45);
        const Vec2 err{tgt[0] - iip_fin[0], tgt[1] - iip_fin[1]};
        const double err_perp = err[0] * (-dir[1]) + err[1] * dir[0];
        const double d_ang = clamp_val(err_perp / 95'000.0, -0.35, 0.35);
        const double c = std::cos(d_ang), s = std::sin(d_ang);
        dir = {dir[0] * c - dir[1] * s, dir[0] * s + dir[1] * c};
        const double dn = std::hypot(dir[0], dir[1]);
        if (dn > 1e-9) dir = {dir[0] / dn, dir[1] / dn};
    }
    ctx.st.bb_dir_xy = dir;
    ctx.st.bb_burn_rem_s = t_best;
    ctx.st.bb_last_replan_s = est.time_s;
}

/// Phase 2: Eigenaxis Flip toward boostback (RTLS) or ballistic retrograde (ASDS / Abort).
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_flip_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est
) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::Flip;
    if (st.flip_start_s < 0.0) {
        st.flip_start_s = est.time_s;
        if (!st.asds_active && st.fdir.mission_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
            const int bb_eng = select_healthy_engine_mask(3, st.fdir.engine_failed).first;
            solve_boostback_plan_v12(ctx, est, bb_eng);
        }
    }

    const bool do_bb = (!st.asds_active) && (st.fdir.mission_mode != abi::MissionModeId::DownrangeSplashdownAbort);
    Vec3 dir_tgt{0.0, 0.0, 1.0};
    if (do_bb) {
        // Point horizontally along boostback burn direction (slight 10 deg upward pitch loft)
        dir_tgt = {st.bb_dir_xy[0] * 0.9848, st.bb_dir_xy[1] * 0.9848, 0.1736};
    } else {
        // ASDS or Splashdown Abort: flip smoothly to entry retrograde attitude (-v_hat)
        const double vm = norm3(est.vel_enu_m_s);
        dir_tgt = (vm > 10.0) ? (est.vel_enu_m_s * (-1.0 / vm)) : Vec3{0.0, 0.0, 1.0};
    }

    const Mat3 r_wb = coords::quat_to_rotmat(est.quat_wxyz);
    const Vec3 zb{r_wb[2], r_wb[5], r_wb[8]};
    const double align_deg = rad2deg(std::acos(clamp_val(v3_dot(zb, dir_tgt), -1.0, 1.0)));
    const double flip_el = est.time_s - st.flip_start_s;
    const double om_deg = rad2deg(norm3(est.omega_body_rad_s));

    if (do_bb) {
        if ((flip_el >= 3.0 && align_deg <= 14.0 && om_deg <= 7.0) || flip_el >= 22.0) {
            st.phase = abi::PhaseId::Boostback;
            st.bb_start_s = est.time_s;
            st.bb_ullage_end_s = est.time_s + (ctx.gnc_v2.use_ullage_sequencer ? 0.70 : 0.0);
        }
    } else {
        if ((flip_el >= 4.0 && align_deg <= 18.0) || flip_el >= 20.0) {
            st.phase = abi::PhaseId::Coast;
        }
    }

    const Vec4 q_des = coords::pointing_dir_to_quat_wxyz(dir_tgt);
    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 12.5;
    aopt.roll_rate_limit_deg_s = 5.0;
    aopt.accel_limit_deg_s2 = 5.5;
    aopt.roll_accel_limit_deg_s2 = 4.0;
    aopt.accel_guard_deg_s2 = 7.0;
    aopt.roll_rate_damp_only = true;
    const auto att = attitude_allocate_v12(ctx, est, q_des, 0.0, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.rcs_torque_nm = att.rcs_torque_nm;
    cmd.phase = st.phase;
    cmd.mission_mode = st.fdir.mission_mode;
    cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

/// Phase 3: Closed-Loop RTLS Boostback Burn (3-engine or 2-engine on EO, ullage-settled).
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_boostback_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est
) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::Boostback;
    const auto [bb_eng, bb_mask] = select_healthy_engine_mask(3, st.fdir.engine_failed);
    const double bb_el = est.time_s - st.bb_start_s;
    const bool in_ullage = (est.time_s < st.bb_ullage_end_s);

    // Replan boostback IIP every 0.40 s once engines are lit
    if ((!in_ullage) && (est.time_s >= st.bb_last_replan_s + 0.40 - 1e-6)) {
        solve_boostback_plan_v12(ctx, est, bb_eng);
    }

    // Reserve floor so EntryBurn + LandingBurn always retain >= 3,200 kg
    const bool done_bb =
        (!in_ullage) &&
        ((st.bb_burn_rem_s <= 0.12 && bb_el > 2.0) || est.main_propellant_kg <= 3'400.0 || bb_el >= 56.0);
    if (done_bb) {
        st.phase = abi::PhaseId::Coast;
        abi::ActuatorCommand3DCpp cmd{};
        cmd.phase = abi::PhaseId::Coast;
        cmd.mission_mode = st.fdir.mission_mode;
        cmd.fdir_state = current_fdir_state_id(st.fdir);
        return cmd;
    }

    const Vec3 dir_bb{st.bb_dir_xy[0] * 0.9848, st.bb_dir_xy[1] * 0.9848, 0.1736};
    const Vec4 q_des = coords::pointing_dir_to_quat_wxyz(dir_bb);
    double thr = 0.0;
    double ullage_n = 0.0;
    if (in_ullage) {
        ullage_n = 3'600.0;
    } else {
        const double p_pa = ctx.forecast_atmo->at(est.pos_enu_m[2])[1];
        const double mass = nominal_mass_kg(ctx, est);
        const double f_avail = static_cast<double>(bb_eng) * single_engine_thrust_n(ctx.vehicle, p_pa, 1.0);
        const double max_frac = static_cast<double>(bb_eng) / 7.0;
        const double min_frac = ctx.vehicle.single_engine_min_throttle * max_frac;
        const double ramp = smoothstep((est.time_s - st.bb_ullage_end_s) / 1.2);
        const double thr_g = (4.2 * kG0 * mass / std::max(f_avail, 1.0)) * max_frac;
        const double thr_tail = (st.bb_burn_rem_s < 2.0) ? (min_frac + (max_frac - min_frac) * (st.bb_burn_rem_s / 2.0)) : max_frac;
        thr = clamp_val(std::min({min_frac + ramp * (max_frac - min_frac), thr_g, thr_tail}), min_frac, max_frac);
    }

    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 8.5;
    aopt.roll_rate_limit_deg_s = 4.5;
    aopt.accel_limit_deg_s2 = 4.5;
    aopt.roll_accel_limit_deg_s2 = 4.0;
    aopt.accel_guard_deg_s2 = 6.0;
    aopt.roll_rate_damp_only = true;
    aopt.use_xy_torque_bias = (!in_ullage && (est.time_s - st.bb_ullage_end_s) > 1.0);
    aopt.has_engine_mask_7 = !in_ullage;
    aopt.engine_mask_7 = bb_mask;
    aopt.gimbal_soft_limit_rad = deg2rad(4.5);
    const auto att = attitude_allocate_v12(ctx, est, q_des, thr, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.throttle_cmd = thr;
    cmd.active_engines = in_ullage ? 0 : bb_eng;
    cmd.gimbal_rad = att.gimbal_rad;
    cmd.rcs_torque_nm = att.rcs_torque_nm;
    cmd.phase = abi::PhaseId::Boostback;
    cmd.has_engine_mask_7 = !in_ullage;
    cmd.engine_mask_7 = bb_mask;
    cmd.has_engine_throttles_7 = att.has_engine_throttles_7;
    cmd.engine_throttles_7 = att.engine_throttles_7;
    cmd.ullage_thrust_n = ullage_n;
    cmd.mission_mode = st.fdir.mission_mode;
    cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

/// Phase 4: Ballistic Coast, Grid-Fin Deployment & Load/Thermal EntryBurn Trigger.
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_coast_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est
) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::Coast;
    const double h = est.pos_enu_m[2];
    const double vz = est.vel_enu_m_s[2];
    const bool deploy_fins = (vz < 0.0) && (h <= ctx.settings.fin_deploy_altitude_m);

    if (vz < 0.0 && h < 68'000.0 && (!st.eb_done)) {
        const Vec3 atm = ctx.forecast_atmo->at(h);
        const Vec3 v_air = air_velocity_enu(ctx, est);
        const double spd = norm3(v_air);
        const double q = 0.5 * atm[2] * spd * spd;
        const double qdot = forces::compute_stagnation_heat_flux_w_m2(atm[2], spd, ctx.vehicle.body_radius_m);
        if (q >= ctx.settings.entry_min_ignite_q_pa || qdot >= ctx.settings.entry_min_ignite_heat_w_m2 || h <= 46'000.0) {
            const auto [pq, pqd] = gnc::predict_unpowered_peak_q_3d(
                h, est.vel_enu_m_s[0], est.vel_enu_m_s[1], vz,
                nominal_mass_kg(ctx, est), est.time_s, 0.40, *ctx.forecast_atmo, *ctx.forecast_wind, ctx.traj_params
            );
            if (pq > ctx.settings.entry_q_trigger_pa || pqd > ctx.settings.entry_heat_trigger_w_m2) {
                st.phase = abi::PhaseId::EntryBurn;
                st.eb_start_s = est.time_s;
                st.eb_ullage_end_s = est.time_s + (ctx.gnc_v2.use_ullage_sequencer ? 0.65 : 0.0);
            }
        }
    }
    if (vz < 0.0 && h <= 24'000.0 && st.phase == abi::PhaseId::Coast) {
        st.eb_done = true;
        st.phase = abi::PhaseId::AeroGlide;
        st.glide_start_s = est.time_s;
    }

    // Align smoothly to upcoming retrograde air-relative entry vector
    const Vec3 v_air = air_velocity_enu(ctx, est);
    const double va_m = norm3(v_air);
    Vec3 dir_des = (vz < 20.0 && va_m > 10.0) ? (v_air * (-1.0 / va_m)) : Vec3{0.0, 0.0, 1.0};
    if (vz >= 20.0) {
        // Near apogee, pre-align toward upcoming downward/retrograde direction
        const double vh = std::hypot(est.vel_enu_m_s[0], est.vel_enu_m_s[1]);
        dir_des = (vh > 10.0) ? Vec3{-est.vel_enu_m_s[0] / (vh * 1.414), -est.vel_enu_m_s[1] / (vh * 1.414), 0.707}
                              : Vec3{0.0, 0.0, 1.0};
    }

    const Vec4 q_des = coords::pointing_dir_to_quat_wxyz(dir_des);
    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 10.0;
    aopt.roll_rate_limit_deg_s = 5.0;
    aopt.accel_limit_deg_s2 = 4.5;
    aopt.roll_accel_limit_deg_s2 = 4.0;
    aopt.accel_guard_deg_s2 = 6.0;
    aopt.allow_fins = false;
    const auto att = attitude_allocate_v12(ctx, est, q_des, 0.0, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.rcs_torque_nm = att.rcs_torque_nm;
    cmd.deploy_fins = deploy_fins;
    cmd.phase = st.phase;
    cmd.mission_mode = st.fdir.mission_mode;
    cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

/// Phase 5: Load- & TPS-Bounded EntryBurn with Closed-Loop IIP Corridor Steering.
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_entry_burn_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est
) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::EntryBurn;
    const double h = est.pos_enu_m[2];
    const double mass = nominal_mass_kg(ctx, est);
    const Vec3 atm = ctx.forecast_atmo->at(h);
    const Vec3 v_air = air_velocity_enu(ctx, est);
    const double spd = norm3(v_air);
    const double q = 0.5 * atm[2] * spd * spd;
    const bool in_ullage = (est.time_s < st.eb_ullage_end_s);
    const double eb_el = est.time_s - st.eb_start_s;

    // Check unpowered peak loads for clean EntryBurn cutoff
    if ((!in_ullage) && eb_el > 2.5) {
        const auto [pq, pqd] = gnc::predict_unpowered_peak_q_3d(
            h, est.vel_enu_m_s[0], est.vel_enu_m_s[1], est.vel_enu_m_s[2],
            mass, est.time_s, 0.40, *ctx.forecast_atmo, *ctx.forecast_wind, ctx.traj_params
        );
        const bool safe_loads = (pq <= ctx.settings.entry_q_cutoff_pa) && (pqd <= ctx.settings.entry_heat_cutoff_w_m2);
        const bool prop_floor = (est.main_propellant_kg <= (st.fdir.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort ? 1'200.0 : 2'300.0));
        if (safe_loads || h <= 13'000.0 || prop_floor || eb_el >= 34.0) {
            st.eb_done = true;
            st.phase = abi::PhaseId::AeroGlide;
            st.glide_start_s = est.time_s;
            abi::ActuatorCommand3DCpp cmd{};
            cmd.deploy_fins = true;
            cmd.phase = abi::PhaseId::AeroGlide;
            cmd.mission_mode = st.fdir.mission_mode;
            cmd.fdir_state = current_fdir_state_id(st.fdir);
            return cmd;
        }
    }

    // Load-bounded 3-engine (or 2-engine EO) throttle schedule (keeps flight_load_g < 4.8 g << 5.5 g)
    const auto [eb_eng, eb_mask] = select_healthy_engine_mask(3, st.fdir.engine_failed);
    double thr = 0.0;
    double ullage_n = 0.0;
    if (in_ullage) {
        ullage_n = 3'600.0;
    } else {
        const double f_avail = static_cast<double>(eb_eng) * single_engine_thrust_n(ctx.vehicle, atm[1], 1.0);
        const double max_frac = static_cast<double>(eb_eng) / 7.0;
        const double min_frac = ctx.vehicle.single_engine_min_throttle * max_frac;
        const double drag_est = q * kPi * ctx.vehicle.body_radius_m * ctx.vehicle.body_radius_m * 1.45;
        const double max_t_g = std::max(0.0, 4.70 * kG0 * mass - 1.12 * drag_est);
        const double thr_g = (max_t_g / std::max(f_avail, 1.0)) * max_frac;
        const double ramp = smoothstep((est.time_s - st.eb_ullage_end_s) / 0.85);
        thr = clamp_val(std::min(min_frac + ramp * (max_frac - min_frac), thr_g), min_frac, max_frac);
    }

    // Closed-loop EntryBurn IIP corridor steering (thrust tilts TOWARD target error!)
    Vec3 v_retro = (spd > 10.0) ? (v_air * (-1.0 / spd)) : Vec3{0.0, 0.0, 1.0};
    Vec3 dir_des = v_retro;
    if ((!in_ullage) && st.fdir.mission_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
        if (est.time_s >= st.glide_last_iip_s + 0.35 - 1e-6) {
            sync_traj_params_v12(ctx, est, eb_eng);
            const Vec3 iip3 = predict_iip_v12(ctx, est, 0.0, {0.0, 0.0}, false, 1'000.0, 0.30);
            st.glide_iip_xy = {iip3[0], iip3[1]};
            st.glide_last_iip_s = est.time_s;
        }
        const Vec2 tgt = target_xy_enu(ctx, est.time_s + 55.0);
        const Vec2 err{tgt[0] - st.glide_iip_xy[0], tgt[1] - st.glide_iip_xy[1]};
        // Bounded entry thrust lead (<= 9 deg when low-q, <= 4 deg at high-q)
        const double max_st_deg = 9.0 * (1.0 - 0.55 * smoothstep((q - 12'000.0) / 14'000.0));
        Vec2 raw_st{clamp_val(err[0] / 600.0, -max_st_deg, max_st_deg), clamp_val(err[1] / 600.0, -max_st_deg, max_st_deg)};
        const double sn = std::hypot(raw_st[0], raw_st[1]);
        if (sn > max_st_deg && sn > 1e-6) raw_st = {raw_st[0] * max_st_deg / sn, raw_st[1] * max_st_deg / sn};
        st.eb_steer_deg = {
            st.eb_steer_deg[0] + 0.15 * (raw_st[0] - st.eb_steer_deg[0]),
            st.eb_steer_deg[1] + 0.15 * (raw_st[1] - st.eb_steer_deg[1]),
        };
        const double tx = std::tan(deg2rad(st.eb_steer_deg[0]));
        const double ty = std::tan(deg2rad(st.eb_steer_deg[1]));
        dir_des = {v_retro[0] + tx, v_retro[1] + ty, std::max(v_retro[2], 0.35)};
        const double dn = norm3(dir_des);
        if (dn > 1e-9) dir_des = dir_des * (1.0 / dn);
    }

    const Vec4 q_des = coords::pointing_dir_to_quat_wxyz(dir_des);
    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 7.5;
    aopt.roll_rate_limit_deg_s = 5.0;
    aopt.accel_limit_deg_s2 = 3.5;
    aopt.roll_accel_limit_deg_s2 = 4.5;
    aopt.accel_guard_deg_s2 = 5.0;
    aopt.use_xy_torque_bias = (!in_ullage && (est.time_s - st.eb_ullage_end_s) > 1.2);
    aopt.has_engine_mask_7 = !in_ullage;
    aopt.engine_mask_7 = eb_mask;
    const auto att = attitude_allocate_v12(ctx, est, q_des, thr, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.throttle_cmd = thr;
    cmd.active_engines = in_ullage ? 0 : eb_eng;
    cmd.gimbal_rad = att.gimbal_rad;
    cmd.rcs_torque_nm = att.rcs_torque_nm;
    cmd.deploy_fins = true;
    cmd.phase = abi::PhaseId::EntryBurn;
    cmd.has_engine_mask_7 = !in_ullage;
    cmd.engine_mask_7 = eb_mask;
    cmd.has_engine_throttles_7 = att.has_engine_throttles_7;
    cmd.engine_throttles_7 = att.engine_throttles_7;
    cmd.ullage_thrust_n = ullage_n;
    cmd.mission_mode = st.fdir.mission_mode;
    cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

/// Phase 6: Physics-Jacobian Lifting-Body AeroGlide (unpowered tail-first lift: nose tilts AWAY from err_xy!).
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_aero_glide_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est, double h_ignite_m
) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::AeroGlide;
    const double h = est.pos_enu_m[2];
    const Vec3 atm = ctx.forecast_atmo->at(h);
    const Vec3 v_air = air_velocity_enu(ctx, est);
    const double spd = norm3(v_air);
    const double q = 0.5 * atm[2] * spd * spd;

    // Periodic RK2 IIP update (every 0.16 s)
    if (est.time_s >= st.glide_last_iip_s + 0.16 - 1e-6) {
        sync_traj_params_v12(ctx, est, 3);
        const double z_handoff = std::max(250.0, h_ignite_m * 0.45);
        const Vec3 iip3 = predict_iip_v12(ctx, est, 0.0, {0.0, 0.0}, false, z_handoff, 0.22);
        st.glide_iip_xy = {iip3[0], iip3[1]};
        st.glide_last_iip_s = est.time_s;
    }

    const Vec3 v_retro = (spd > 5.0) ? (v_air * (-1.0 / spd)) : Vec3{0.0, 0.0, 1.0};
    Vec3 dir_des = v_retro;

    if (st.fdir.mission_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
        const double t_rem_glide = clamp_val((h - h_ignite_m) / std::max(-est.vel_enu_m_s[2], 60.0), 1.0, 60.0);
        const Vec2 tgt = target_xy_enu(ctx, est.time_s + t_rem_glide + 24.0);
        const Vec2 err{tgt[0] - st.glide_iip_xy[0], tgt[1] - st.glide_iip_xy[1]};
        const double err_mag = std::hypot(err[0], err[1]);

        // Physics-Jacobian J_alpha = d(IIP)/d(alpha):
        //   F_lift/m = q * S_ref * (C_L_alpha + C_N_eff) / m; d(IIP) ~ 0.5 * (F_lift/m) * t_rem^2
        const double mass = nominal_mass_kg(ctx, est);
        const double s_ref = kPi * ctx.vehicle.body_radius_m * ctx.vehicle.body_radius_m;
        const double a_lift_per_rad = (q * s_ref * (ctx.vehicle.slender_lift_slope + 1.6)) / std::max(mass, 1'000.0);
        const double j_m_per_deg = std::max(
            6.0, 0.48 * a_lift_per_rad * deg2rad(1.0) * t_rem_glide * std::min(t_rem_glide, 32.0)
        );

        // Schedule max AoA safely against dynamic pressure, structural bending & fin hinge limit (< 6,800 Nm)
        const double q_guard = 1.0 - 0.50 * smoothstep((q - 16'000.0) / 14'000.0);
        const double h_taper = smoothstep((h - h_ignite_m - 120.0) / 600.0);
        const double max_a_base = (err_mag > 350.0 && q < 18'000.0) ? 15.5 : 13.5;
        const double max_a_deg = clamp_val(max_a_base * q_guard * (0.25 + 0.75 * h_taper), 2.5, 15.5);

        // CRITICAL AERODYNAMIC SIGN (verified in forces_3d.hpp):
        // Tail-first cylinder body lift pushes OPPOSITE the nose tilt direction -> tilt nose toward -err!
        Vec2 a_cmd_deg{
            -err[0] / j_m_per_deg,
            -err[1] / j_m_per_deg,
        };
        const double an = std::hypot(a_cmd_deg[0], a_cmd_deg[1]);
        if (an > max_a_deg && an > 1e-6) {
            a_cmd_deg = {a_cmd_deg[0] * max_a_deg / an, a_cmd_deg[1] * max_a_deg / an};
        }
        st.glide_alpha_deg = {
            st.glide_alpha_deg[0] + 0.22 * (a_cmd_deg[0] - st.glide_alpha_deg[0]),
            st.glide_alpha_deg[1] + 0.22 * (a_cmd_deg[1] - st.glide_alpha_deg[1]),
        };

        // Construct orthogonal basis around v_retro and tilt by glide_alpha_deg
        const double ax_r = deg2rad(st.glide_alpha_deg[0]);
        const double ay_r = deg2rad(st.glide_alpha_deg[1]);
        dir_des = {
            v_retro[0] + std::tan(ax_r) * std::max(v_retro[2], 0.5),
            v_retro[1] + std::tan(ay_r) * std::max(v_retro[2], 0.5),
            std::max(v_retro[2], 0.45),
        };
        const double dn = norm3(dir_des);
        if (dn > 1e-9) dir_des = dir_des * (1.0 / dn);
    }

    const Vec4 q_des = coords::pointing_dir_to_quat_wxyz(dir_des);
    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 10.5;
    aopt.roll_rate_limit_deg_s = 10.0;
    aopt.accel_limit_deg_s2 = 6.5;
    aopt.roll_accel_limit_deg_s2 = 12.0;
    aopt.accel_guard_deg_s2 = 9.0;
    aopt.allow_fins = true;
    aopt.use_xy_torque_bias = true;
    const auto att = attitude_allocate_v12(ctx, est, q_des, 0.0, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.rcs_torque_nm = att.rcs_torque_nm;
    cmd.fin_deflection_rad = att.fin_deflection_rad;
    cmd.deploy_fins = true;
    cmd.deploy_gear = false;
    cmd.phase = abi::PhaseId::AeroGlide;
    cmd.mission_mode = st.fdir.mission_mode;
    cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

}  // namespace dm100::fsw::v12
