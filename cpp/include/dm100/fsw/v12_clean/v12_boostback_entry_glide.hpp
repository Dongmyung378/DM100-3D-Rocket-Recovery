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

/// Staggered 1-RK2-per-tick 2x2 Gauss-Newton boostback solver (unified RTLS & ASDS; < 0.50 ms/tick!).
inline void step_boostback_planner_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est, int bb_eng, bool force_init = false
) noexcept {
    sync_traj_params_v12(ctx, est, bb_eng);
    auto& st = ctx.st;
    const double az_bb = deg2rad(ctx.gnc_v2.launch_azimuth_deg);
    const Vec2 tgt = st.asds_active
                         ? Vec2{ctx.gnc_v2.asds_anchor_xy_m[0] + 1'045.0 * std::sin(az_bb),
                                ctx.gnc_v2.asds_anchor_xy_m[1] + 1'045.0 * std::cos(az_bb)}
                         : Vec2{350.0 * std::sin(az_bb), 350.0 * std::cos(az_bb)};
    constexpr double kLoftCos = 0.984807753012208;
    const double dt_rk = (st.phase == abi::PhaseId::Flip) ? 0.95 : 0.80;

    if ((!st.bb_plan_init) || force_init) {
        st.bb_plan_init = true;
        st.bb_gn_stage = 0;
        const Vec3 iip0 = predict_iip_v12(ctx, est, 0.0, {0.0, 0.0}, true, 1'200.0, 0.90);
        const Vec2 miss0{tgt[0] - iip0[0], tgt[1] - iip0[1]};
        const double mdist0 = std::hypot(miss0[0], miss0[1]);
        const double skip_tol = st.asds_active ? 380.0 : 350.0;
        const double prop_min = st.asds_active ? 4'200.0 : 4'000.0;
        if (mdist0 <= skip_tol || est.main_propellant_kg < prop_min) {
            st.bb_needed = false;
            st.bb_burn_rem_s = 0.0;
            st.bb_last_replan_s = est.time_s;
            return;
        }
        st.bb_needed = true;
        st.bb_dir_xy = {miss0[0] / mdist0, miss0[1] / mdist0};
        const double max_t = st.asds_active ? 26.0 : 48.0;
        st.bb_burn_rem_s = clamp_val(mdist0 / (st.asds_active ? 2'600.0 : 2'900.0), 1.5, max_t);
        st.bb_last_replan_s = est.time_s;
        return;
    }

    const double max_t = st.asds_active ? 28.0 : 52.0;
    const double dt_fd = (st.bb_gn_t0 > 1.5) ? 0.80 : 0.40;
    constexpr double da_fd = 0.05;

    if (st.bb_gn_stage == 0) {
        const double period = (st.phase == abi::PhaseId::Flip) ? 0.65 : 0.70;
        if (est.time_s < st.bb_last_replan_s + period - 1e-6) return;
        st.bb_gn_t0 = clamp_val(st.bb_burn_rem_s, 0.0, max_t);
        st.bb_gn_dir0 = st.bb_dir_xy;
        if (st.bb_gn_t0 < 2.2 && st.phase == abi::PhaseId::Boostback) {
            const Vec3 iip0 = predict_iip_v12(ctx, est, 0.0, {0.0, 0.0}, true, 1'200.0, dt_rk);
            const Vec2 e0{tgt[0] - iip0[0], tgt[1] - iip0[1]};
            const double along0 = e0[0] * st.bb_dir_xy[0] + e0[1] * st.bb_dir_xy[1];
            if (std::hypot(e0[0], e0[1]) <= (st.asds_active ? 280.0 : 220.0) || along0 <= 0.0) {
                st.bb_burn_rem_s = 0.0;
                st.bb_last_replan_s = est.time_s;
                return;
            }
        }
        const Vec2 d0{st.bb_gn_dir0[0] * kLoftCos, st.bb_gn_dir0[1] * kLoftCos};
        const Vec3 p0 = predict_iip_v12(ctx, est, st.bb_gn_t0, d0, true, 1'200.0, dt_rk);
        st.bb_gn_p0 = {p0[0], p0[1]};
        st.bb_gn_stage = 1;
        return;
    }

    if (st.bb_gn_stage == 1) {
        const Vec2 d0{st.bb_gn_dir0[0] * kLoftCos, st.bb_gn_dir0[1] * kLoftCos};
        const Vec3 pt = predict_iip_v12(ctx, est, st.bb_gn_t0 + dt_fd, d0, true, 1'200.0, dt_rk);
        st.bb_gn_pt = {pt[0], pt[1]};
        st.bb_gn_stage = 2;
        return;
    }

    // Stage 2: 3rd RK2 eval (azimuth perturbation) + closed-form 2x2 Gauss-Newton update
    const double ca = std::cos(da_fd), sa = std::sin(da_fd);
    const Vec2 d_ang{
        (st.bb_gn_dir0[0] * ca - st.bb_gn_dir0[1] * sa) * kLoftCos,
        (st.bb_gn_dir0[0] * sa + st.bb_gn_dir0[1] * ca) * kLoftCos,
    };
    const Vec3 pa = predict_iip_v12(ctx, est, std::max(st.bb_gn_t0, 1.0), d_ang, true, 1'200.0, dt_rk);
    const double ex = tgt[0] - st.bb_gn_p0[0], ey = tgt[1] - st.bb_gn_p0[1];
    const double j11 = (st.bb_gn_pt[0] - st.bb_gn_p0[0]) / dt_fd;
    const double j21 = (st.bb_gn_pt[1] - st.bb_gn_p0[1]) / dt_fd;
    const double j12 = (pa[0] - st.bb_gn_p0[0]) / da_fd;
    const double j22 = (pa[1] - st.bb_gn_p0[1]) / da_fd;
    const double det = j11 * j22 - j12 * j21;

    double step_t = 0.0, step_a = 0.0;
    if (std::abs(det) > 1e-3 * (std::hypot(j11, j21) * std::hypot(j12, j22) + 1.0)) {
        step_t = (j22 * ex - j12 * ey) / det;
        step_a = (-j21 * ex + j11 * ey) / det;
    } else {
        const double jt2 = j11 * j11 + j21 * j21 + 1.0;
        step_t = (j11 * ex + j21 * ey) / jt2;
    }

    const double damp = (st.phase == abi::PhaseId::Flip) ? 0.88 : 0.78;
    const double t_new = clamp_val(st.bb_burn_rem_s + clamp_val(damp * step_t, -7.0, 7.0), 0.0, max_t);
    const double da_cmd = clamp_val(damp * step_a, -0.22, 0.22);
    const double cn = std::cos(da_cmd), sn = std::sin(da_cmd);
    Vec2 dir_new{
        st.bb_gn_dir0[0] * cn - st.bb_gn_dir0[1] * sn,
        st.bb_gn_dir0[0] * sn + st.bb_gn_dir0[1] * cn,
    };
    const double dn = std::hypot(dir_new[0], dir_new[1]);
    if (dn > 1e-9) dir_new = {dir_new[0] / dn, dir_new[1] / dn};

    st.bb_dir_xy = dir_new;
    st.bb_burn_rem_s = t_new;
    st.bb_gn_stage = 0;
    st.bb_last_replan_s = est.time_s;
}

/// Phase 2: Eigenaxis Flip toward unified RTLS/ASDS boostback or ballistic retrograde.
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_flip_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est
) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::Flip;
    const bool allow_bb = (st.fdir.mission_mode != abi::MissionModeId::DownrangeSplashdownAbort);
    const int bb_eng = select_healthy_engine_mask(3, st.fdir.engine_failed).first;
    if (st.flip_start_s < 0.0) {
        st.flip_start_s = est.time_s;
        if (allow_bb) step_boostback_planner_v12(ctx, est, bb_eng, true);
    } else if (allow_bb && st.bb_needed) {
        step_boostback_planner_v12(ctx, est, bb_eng, false);
    }

    const bool do_bb = allow_bb && st.bb_needed && (st.bb_burn_rem_s > 0.35);
    Vec3 dir_tgt{0.0, 0.0, 1.0};
    if (do_bb) {
        dir_tgt = {st.bb_dir_xy[0] * 0.98480775, st.bb_dir_xy[1] * 0.98480775, 0.17364818};
    } else {
        const double vm = norm3(est.vel_enu_m_s);
        dir_tgt = (vm > 10.0) ? (est.vel_enu_m_s * (-1.0 / vm)) : Vec3{0.0, 0.0, 1.0};
    }

    const Mat3 r_wb = coords::quat_to_rotmat(est.quat_wxyz);
    const Vec3 zb{r_wb[2], r_wb[5], r_wb[8]};
    const double align_deg = rad2deg(std::acos(clamp_val(v3_dot(zb, dir_tgt), -1.0, 1.0)));
    const double flip_el = est.time_s - st.flip_start_s;
    const double om_deg = rad2deg(norm3(est.omega_body_rad_s));

    if (do_bb) {
        if ((flip_el >= 4.0 && align_deg <= 12.0 && om_deg <= 6.0) || flip_el >= 22.0) {
            st.phase = abi::PhaseId::Boostback;
            st.bb_start_s = est.time_s;
            st.bb_ullage_end_s = est.time_s + (ctx.gnc_v2.use_ullage_sequencer ? 0.70 : 0.0);
            st.bb_gn_stage = 0;
        }
    } else {
        if ((flip_el >= 4.0 && align_deg <= 18.0) || flip_el >= 20.0) {
            st.phase = abi::PhaseId::Coast;
        }
    }

    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 11.5;
    aopt.roll_rate_limit_deg_s = 7.0;
    aopt.accel_limit_deg_s2 = 3.5;
    aopt.roll_accel_limit_deg_s2 = 3.6;
    aopt.accel_guard_deg_s2 = 5.0;
    aopt.roll_rate_damp_only = (est.pos_enu_m[2] > 66'000.0);
    const auto att = attitude_allocate_v12(ctx, est, dir_tgt, 0.0, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.rcs_torque_nm = att.rcs_torque_nm;
    cmd.phase = st.phase;
    cmd.mission_mode = st.fdir.mission_mode;
    cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

/// Phase 3: Closed-Loop Unified RTLS / ASDS Boostback Burn (exact match to trajectory_pred.hpp).
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_boostback_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est
) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::Boostback;
    const auto [bb_eng, bb_mask] = select_healthy_engine_mask(3, st.fdir.engine_failed);
    const double bb_el = est.time_s - st.bb_start_s;
    const bool in_ullage = (est.time_s < st.bb_ullage_end_s);

    if (!in_ullage) {
        st.bb_burn_rem_s = std::max(0.0, st.bb_burn_rem_s - ctx.settings.control_dt_s);
        step_boostback_planner_v12(ctx, est, bb_eng, false);
    }

    const double prop_floor = st.asds_active ? 5'200.0 : 3'500.0;
    const double max_dur = st.asds_active ? 28.0 : 54.0;
    const bool done_bb =
        (!in_ullage) &&
        ((st.bb_burn_rem_s <= 0.08 && bb_el > 1.2) || est.main_propellant_kg <= prop_floor || bb_el >= max_dur);
    if (done_bb) {
        st.phase = abi::PhaseId::Coast;
        abi::ActuatorCommand3DCpp cmd{};
        cmd.phase = abi::PhaseId::Coast;
        cmd.mission_mode = st.fdir.mission_mode;
        cmd.fdir_state = current_fdir_state_id(st.fdir);
        return cmd;
    }

    const Vec3 dir_bb{st.bb_dir_xy[0] * 0.98480775, st.bb_dir_xy[1] * 0.98480775, 0.17364818};
    double thr = 0.0;
    double ullage_n = 0.0;
    if (in_ullage) {
        ullage_n = 3'600.0;
    } else {
        const double p_pa = ctx.forecast_atmo->at(est.pos_enu_m[2])[1];
        const double mass = nominal_mass_kg(ctx, est);
        const double full_t = ctx.vehicle.sea_level_thrust_n + ctx.vehicle.nozzle_exit_area_m2 * (101'325.0 - p_pa);
        const double max_frac = static_cast<double>(bb_eng) / 7.0;
        const double min_frac = ctx.vehicle.single_engine_min_throttle * max_frac;
        const double bb_cap = ctx.traj_params.boostback_throttle_total * (static_cast<double>(bb_eng) / 3.0);
        const double ramp = smoothstep((est.time_s - st.bb_ullage_end_s) / 2.00);
        const double tail = (st.bb_burn_rem_s < 0.60) ? smoothstep(clamp_val(st.bb_burn_rem_s / 0.60, 0.0, 1.0)) : 1.0;
        const double thr_g = (ctx.traj_params.boostback_max_load_g * kG0 * mass / 1.03) / std::max(full_t, 1.0);
        const double req = min_frac + ramp * tail * std::max(0.0, bb_cap - min_frac);
        thr = clamp_val(std::min(req, thr_g), min_frac, max_frac);
    }

    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 7.0;
    aopt.roll_rate_limit_deg_s = 7.0;
    aopt.accel_limit_deg_s2 = 2.6;
    aopt.roll_accel_limit_deg_s2 = 4.0;
    aopt.accel_guard_deg_s2 = 4.2;
    aopt.roll_rate_damp_only = false;
    aopt.use_xy_torque_bias = (!in_ullage && (est.time_s - st.bb_ullage_end_s) > 1.2);
    aopt.has_engine_mask_7 = !in_ullage;
    aopt.engine_mask_7 = bb_mask;
    aopt.gimbal_soft_limit_rad = deg2rad(4.2);
    const auto att = attitude_allocate_v12(ctx, est, dir_bb, thr, aopt);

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

    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 9.0;
    aopt.roll_rate_limit_deg_s = 8.0;
    aopt.accel_limit_deg_s2 = 3.0;
    aopt.roll_accel_limit_deg_s2 = 4.0;
    aopt.accel_guard_deg_s2 = 4.5;
    aopt.roll_rate_damp_only = false;
    aopt.allow_fins = false;
    const auto att = attitude_allocate_v12(ctx, est, dir_des, 0.0, aopt);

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
        if (est.time_s >= st.glide_last_iip_s + 0.45 - 1e-6) {
            sync_traj_params_v12(ctx, est, eb_eng);
            const Vec3 iip3 = predict_iip_v12(ctx, est, 0.0, {0.0, 0.0}, false, 850.0, 0.50);
            st.glide_iip_xy = {iip3[0], iip3[1]};
            st.glide_last_iip_s = est.time_s;
        }
        const Vec2 tgt = target_xy_enu(ctx, est.time_s + 55.0);
        const Vec2 err{tgt[0] - st.glide_iip_xy[0], tgt[1] - st.glide_iip_xy[1]};
        const double max_st_deg = 14.0 * (1.0 - 0.50 * smoothstep((q - 12'000.0) / 14'000.0));
        const double eb_div = st.asds_active ? 130.0 : 160.0;
        Vec2 raw_st{clamp_val(err[0] / eb_div, -max_st_deg, max_st_deg), clamp_val(err[1] / eb_div, -max_st_deg, max_st_deg)};
        const double sn = std::hypot(raw_st[0], raw_st[1]);
        if (sn > max_st_deg && sn > 1e-6) raw_st = {raw_st[0] * max_st_deg / sn, raw_st[1] * max_st_deg / sn};
        st.eb_steer_deg = {
            st.eb_steer_deg[0] + 0.14 * (raw_st[0] - st.eb_steer_deg[0]),
            st.eb_steer_deg[1] + 0.14 * (raw_st[1] - st.eb_steer_deg[1]),
        };
        const double tx = std::tan(deg2rad(st.eb_steer_deg[0]));
        const double ty = std::tan(deg2rad(st.eb_steer_deg[1]));
        dir_des = {v_retro[0] + tx, v_retro[1] + ty, std::max(v_retro[2], 0.35)};
        const double dn = norm3(dir_des);
        if (dn > 1e-9) dir_des = dir_des * (1.0 / dn);
    }

    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 6.5;
    aopt.roll_rate_limit_deg_s = 7.0;
    const double eb_q_sc = smoothstep((q - 12'000.0) / 7'000.0);
    aopt.accel_limit_deg_s2 = st.asds_active ? (1.60 - 0.55 * eb_q_sc) : 1.80;
    aopt.roll_accel_limit_deg_s2 = 4.2;
    aopt.accel_guard_deg_s2 = st.asds_active ? (2.10 - 0.65 * eb_q_sc) : 2.60;
    aopt.allow_fins = (est.fin_extension > 0.5) && (q >= 450.0);
    aopt.use_xy_torque_bias = (!in_ullage && (est.time_s - st.eb_ullage_end_s) > 1.2);
    aopt.has_engine_mask_7 = !in_ullage;
    aopt.engine_mask_7 = eb_mask;
    const auto att = attitude_allocate_v12(ctx, est, dir_des, thr, aopt);

    abi::ActuatorCommand3DCpp cmd{};
    cmd.throttle_cmd = thr;
    cmd.active_engines = in_ullage ? 0 : eb_eng;
    cmd.gimbal_rad = att.gimbal_rad;
    cmd.rcs_torque_nm = att.rcs_torque_nm;
    cmd.fin_deflection_rad = att.fin_deflection_rad;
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

    // Periodic RK2 IIP update (every 0.24 s, dt=0.40 -> ~0.20 ms!) + IIP velocity lead-damping
    if (est.time_s >= st.glide_last_iip_s + 0.24 - 1e-6) {
        const double dt_gi = est.time_s - st.glide_last_iip_s;
        sync_traj_params_v12(ctx, est, 3);
        const Vec3 iip3 = predict_iip_v12(ctx, est, 0.0, {0.0, 0.0}, false, 150.0, 0.40);
        if (st.glide_has_prev_iip && dt_gi >= 0.05 && dt_gi <= 1.5) {
            const double rvx = clamp_val((iip3[0] - st.glide_iip_xy[0]) / dt_gi, -120.0, 120.0);
            const double rvy = clamp_val((iip3[1] - st.glide_iip_xy[1]) / dt_gi, -120.0, 120.0);
            const double a_v = 1.0 - std::exp(-dt_gi / 0.35);
            st.glide_iip_vel_xy[0] += a_v * (rvx - st.glide_iip_vel_xy[0]);
            st.glide_iip_vel_xy[1] += a_v * (rvy - st.glide_iip_vel_xy[1]);
        }
        st.glide_iip_xy = {iip3[0], iip3[1]};
        st.glide_has_prev_iip = true;
        st.glide_last_iip_s = est.time_s;
    }

    const Vec3 v_retro = (spd > 5.0) ? (v_air * (-1.0 / spd)) : Vec3{0.0, 0.0, 1.0};
    Vec3 dir_des = v_retro;
    const bool any_fj = count_jammed_fins(st.fdir) > 0;

    if (st.fdir.mission_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
        const double t_rem = clamp_val((h - h_ignite_m) / std::max(-est.vel_enu_m_s[2], 45.0), 1.5, 45.0);
        const Vec2 tgt = target_xy_enu(ctx, est.time_s + t_rem + 22.0);
        // iip - tgt (positive when IIP overshoots target -> tilt nose in +err_gl = iip-tgt direction!)
        double ex = st.glide_iip_xy[0] - tgt[0];
        double ey = st.glide_iip_xy[1] - tgt[1];
        if ((!any_fj) && (!est.gps_blackout) && st.glide_has_prev_iip) {
            const double tau_zev = clamp_val(0.22 * t_rem, 0.55, 1.80) * (1.0 - smoothstep((q - 10'000.0) / 3'000.0));
            ex += clamp_val(tau_zev * st.glide_iip_vel_xy[0], -80.0, 80.0);
            ey += clamp_val(tau_zev * st.glide_iip_vel_xy[1], -80.0, 80.0);
        }

        // Calibrated inverse-sensitivity gain (deg per meter of IIP error) + smooth ramp & pre-ignition taper
        const double h_above = std::max(h - h_ignite_m, 150.0);
        const double k_gl = clamp_val(34.0 / std::max(h_above, 350.0), 0.022, 0.090);
        const double ramp = smoothstep((est.time_s - st.glide_start_s) / 1.8);
        const double q_guard = 1.0 - 0.40 * smoothstep((q - 18'000.0) / 14'000.0);
        const double h_taper = smoothstep((h - h_ignite_m - 180.0) / 380.0);
        double max_a_deg = clamp_val((any_fj ? 7.0 : 16.5) * q_guard * (0.25 + 0.75 * h_taper), 2.5, 16.5);
        if (est.gps_blackout) max_a_deg = std::min(max_a_deg, 4.0);

        Vec2 a_cmd_deg{k_gl * ex * ramp, k_gl * ey * ramp};
        const double an = std::hypot(a_cmd_deg[0], a_cmd_deg[1]);
        if (an > max_a_deg && an > 1e-6) {
            a_cmd_deg = {a_cmd_deg[0] * max_a_deg / an, a_cmd_deg[1] * max_a_deg / an};
        }
        const double a_filt = 1.0 - std::exp(-ctx.settings.control_dt_s / (any_fj ? 0.22 : 0.55));
        st.glide_alpha_deg = {
            st.glide_alpha_deg[0] + a_filt * (a_cmd_deg[0] - st.glide_alpha_deg[0]),
            st.glide_alpha_deg[1] + a_filt * (a_cmd_deg[1] - st.glide_alpha_deg[1]),
        };

        // Exact S^2 orthogonal tangent-frame geodesic tilt around v_retro
        const double ax_r = deg2rad(st.glide_alpha_deg[0]);
        const double ay_r = deg2rad(st.glide_alpha_deg[1]);
        const double a_mag = std::hypot(ax_r, ay_r);
        if (a_mag > 1e-6) {
            Vec3 ex_t{1.0 - v_retro[0] * v_retro[0], -v_retro[1] * v_retro[0], -v_retro[2] * v_retro[0]};
            const double ex_n = std::max(norm3(ex_t), 1e-9);
            ex_t = ex_t * (1.0 / ex_n);
            Vec3 ey_t = v3_cross(v_retro, ex_t);
            const double ey_n = std::max(norm3(ey_t), 1e-9);
            ey_t = ey_t * (1.0 / ey_n);
            const Vec3 u_tan = (ex_t * ax_r + ey_t * ay_r) * (1.0 / a_mag);
            dir_des = v_retro * std::cos(a_mag) + u_tan * std::sin(a_mag);
        }
    }

    V12AttitudeOpts aopt{};
    aopt.rate_limit_deg_s = 8.5;
    aopt.roll_rate_limit_deg_s = any_fj ? 10.0 : 7.5;
    aopt.accel_limit_deg_s2 = 3.2;
    aopt.roll_accel_limit_deg_s2 = any_fj ? 9.5 : 6.0;
    aopt.accel_guard_deg_s2 = any_fj ? 9.5 : 5.2;
    aopt.allow_fins = true;
    aopt.use_xy_torque_bias = true;
    const auto att = attitude_allocate_v12(ctx, est, dir_des, 0.0, aopt);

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
