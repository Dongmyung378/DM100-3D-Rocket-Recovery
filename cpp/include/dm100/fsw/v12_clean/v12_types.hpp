#pragma once

/// DM100-R v12.0 Clean-Sheet Modular GNC — Shared Types, State & First-Principles Helpers.
/// Zero legacy flags, zero dynamic heap allocation, strict IEEE-754 float64, strict dm100_fsw isolation.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "dm100/abi/mass_properties.hpp"
#include "dm100/abi/wire_types.hpp"
#include "dm100/atmosphere_wind.hpp"
#include "dm100/coords.hpp"
#include "dm100/earth_wgs84.hpp"
#include "dm100/forces_3d.hpp"
#include "dm100/fsw/cbf_safety_filter.hpp"
#include "dm100/fsw/fsw_allocator.hpp"
#include "dm100/fsw/fsw_estimator.hpp"
#include "dm100/fsw/wave_predictor.hpp"
#include "dm100/gnc/gfold_mpc_admm.hpp"
#include "dm100/gnc/notch_filter.hpp"
#include "dm100/gnc/trajectory_pred.hpp"
#include "dm100/linalg.hpp"
#include "dm100/srp_ge_feed.hpp"

namespace dm100::fsw::v12 {

struct V12InnerState {
    bool valid{false}, upper_attached{true}, on_pad{true}, touchdown_detected{false}, has_thrust_tilt{false}, fins_active{false};
    double main_prop_kg{0.0}, lever_arm_m{10.0}, sizing_thrust_n{0.0}, q_pa{0.0}, gimbal_soft_limit_rad{0.0};
    double eff_rcs_z_lim{12'000.0}, rcs_deadband_nm{0.0};
    bool any_fj{false};
    Vec3 gyro_bias_body_rad_s{0.0, 0.0, 0.0}, last_om_50hz{0.0, 0.0, 0.0}, target_om_body{0.0, 0.0, 0.0};
    Vec3 i_diag{1.0e6, 1.0e6, 2.0e4}, kd_vec{2.5, 2.5, 3.0}, a_lims{deg2rad(6.0), deg2rad(6.0), deg2rad(12.0)};
    Vec2 base_gimbal_rad{0.0, 0.0};
    Vec3 base_rcs_nm{0.0, 0.0, 0.0};
    Vec4 base_fin_rad{0.0, 0.0, 0.0, 0.0};
    std::array<bool, 4> fin_jammed{false, false, false, false};
    Vec4 fin_jam_angles_rad{0.0, 0.0, 0.0, 0.0}, fin_roll_jac_nm_per_rad{0.0, 0.0, 0.0, 0.0};
    Vec2 base_alpha_des_xy{0.0, 0.0};
    bool l1_init{false};
    Vec2 l1_om_pred{0.0, 0.0}, l1_sigma_hat{0.0, 0.0}, l1_u_filt{0.0, 0.0};
    std::array<Vec2, 4> l1_act_fifo{};
    std::size_t l1_fifo_idx{0};
    bool aero_roll_200hz_active{false}, aero_om_z_init{false};
    double aero_fin_eff_z{0.0}, aero_om_z_filt{0.0}, aero_acc_z_filt{0.0}, aero_n22_z1{0.0}, aero_n22_z2{0.0}, aero_dt_gap_s{0.0};
};

struct V12FdirState {
    static constexpr std::size_t kFifoCap = 16;
    std::array<abi::ActuatorCommand3DCpp, kFifoCap> cmd_fifo{};
    std::size_t fifo_head{0}, fifo_count{0};
    int delay_steps{0}, prev_n_act_cmd{0};
    double restart_wait_s{0.0}, latest_throttle_cmd{0.0}, last_t_s{0.0};
    bool has_last_t{false}, has_eo_time{false}, has_fj_time{false}, has_abort_time{false};
    double eo_detected_time_s{0.0}, fj_detected_time_s{0.0}, fin_deploy_ready_s{-1.0}, abort_triggered_time_s{0.0};
    std::array<double, 7> eng_thr_hat{}, eng_pc_hat{}, eng_on_timer{};
    std::array<int, 7> eng_low_cnt{};
    std::array<bool, 7> engine_failed{};
    Vec4 fin_fast_rad{0.0, 0.0, 0.0, 0.0}, fin_slow_rad{0.0, 0.0, 0.0, 0.0}, prev_fin_meas_rad{0.0, 0.0, 0.0, 0.0};
    Vec4 fin_jam_vel_rad_s{0.0, 0.0, 0.0, 0.0};
    double prev_om_z_rad_s{0.0};
    double dt_valid_s{0.0};
    std::array<int, 4> fin_mismatch_cnt{0, 0, 0, 0}, fin_frozen_cnt{0, 0, 0, 0};
    std::array<bool, 4> fin_jammed{false, false, false, false};
    Vec4 fin_jam_angles_rad{0.0, 0.0, 0.0, 0.0};
    abi::MissionModeId mission_mode{abi::MissionModeId::Rtls};
};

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

struct V12State {
    abi::PhaseId phase{abi::PhaseId::Ascent};
    bool was_upper_attached{true}, asds_active{false}, pad_abort_latched{false};
    int hold_down_anom_cnt{0}, prev_eo_cnt{0}, prev_fj_cnt{0}, inner_ticks{0};

    // Ascent PEG + DOLILU + ALR + FTS
    bool dolilu_computed{false}, asc_cutoff_latched{false}, asc_past_max_q{false}, asc_dir_filt_init{false};
    double dolilu_yaw_bias_rad{0.0}, asc_kick_deg{5.5}, asc_pitch_trim_deg{0.0};
    double asc_meco_reserve_kg{10'600.0}, asc_cutoff_time_s{-1.0}, asc_max_q_seen_pa{0.0};
    Vec3 asc_dir_filt{0.0, 0.0, 1.0};

    // Flip, Boostback, Coast, EntryBurn, AeroGlide
    bool bb_needed{false}, bb_plan_init{false}, eb_done{false}, eb_tailoff{false}, glide_has_prev_iip{false};
    bool glide_has_iip_filt{false}, glide_prev_blackout{false};
    double flip_start_s{-1.0}, bb_start_s{-1.0}, bb_ullage_end_s{-1.0}, bb_end_s{0.0};
    double bb_last_replan_s{-1e9}, eb_start_s{-1.0}, eb_ullage_end_s{-1.0}, eb_tailoff_s{-1.0};
    double glide_start_s{-1.0}, glide_last_iip_s{-1e9}, drag_scale_est{1.0};
    Vec2 bb_dir_xy{-1.0, 0.0}, bb_dir_tgt_xy{-1.0, 0.0};
    Vec2 eb_steer_deg{0.0, 0.0}, eb_iip_vel_xy{0.0, 0.0}, glide_iip_xy{0.0, 0.0}, glide_iip_vel_xy{0.0, 0.0};
    Vec2 glide_iip_filt_xy{0.0, 0.0}, glide_alpha_deg{0.0, 0.0};

    // Terminal Landing, ADMM MPC & VerticalBrake
    bool lb_single_engine{false}, has_se_started{false}, lb_in_vertical_body{false}, vb_td_committed{false};
    bool lb_gear_latched{false}, mpc_terminal_latched{false}, has_mpc_sol{false}, has_mpc_prev_sol{false};
    bool has_prev_u_land{false}, has_td_start{false}, wave_off_divert{false}, has_wave_off_time{false}, rtls_to_asds_divert{false};
    int mpc_solves{0}, mpc_valid_solves{0}, mpc_converged_solves{0}, mpc_max_iter{0}, prev_land_mode{0};
    double lb_start_s{-1.0}, lb_ullage_end_s{-1.0}, se_started_s{0.0}, lb_vb_start_s{-1.0};
    double mpc_blend_start_s{-1e9}, mpc_next_solve_s{-1e9}, mpc_max_solve_ms{0.0}, land_bz_smooth{0.0};
    double mode_blend_start_s{-1e9}, td_start_s{0.0}, wave_off_time_s{0.0}, deck_unsafe_timer_s{0.0};
    double lb_gear_start_s{-1.0};
    Vec2 wave_off_target_xy{70.0, 0.0};
    abi::MpcSolutionCpp mpc_sol{}, mpc_prev_sol{};
    Vec2 land_bxy_smooth{0.0, 0.0}, prev_theta_dot{0.0, 0.0}, vb_wind_trim_xy{0.0, 0.0};
    Vec3 prev_u_land{0.0, 0.0, 9.81}, mode_blend_u0{0.0, 0.0, 9.81};
    std::array<Vec2, 8> vb_v_hist{};
    std::size_t vb_v_hist_cnt{0}, vb_v_hist_idx{0};
    double land_rcs_db_filt{0.0};

    // Clean internal delayed actuator models (lag-free fin Jacobian & VerticalBrake gimbal prediction)
    static constexpr std::size_t kActQCap = 16;
    Vec4 fin_model_rad{0.0, 0.0, 0.0, 0.0};
    std::array<Vec4, kActQCap> fin_cmd_q{};
    std::size_t fin_q_head{0}, fin_q_cnt{0};
    Vec2 gimbal_model_rad{0.0, 0.0};
    std::array<Vec2, kActQCap> gim_cmd_q{};
    std::size_t gim_q_head{0}, gim_q_cnt{0};

    // Cached ASDS deck telemetry
    bool has_deck_meas{false};
    double last_deck_t_s{0.0};
    Vec3 last_deck_pos{0.0, 0.0, 4.0}, last_deck_vel{0.0, 0.0, 0.0}, last_deck_om_w{0.0, 0.0, 0.0};

    V12FdirState fdir{};
    V12InnerState inner{};
};

struct V12Context {
    const abi::VehicleConfigCpp& vehicle;
    const forces::VehicleForceParams& force_params;
    const abi::GncV2ConfigCpp& gnc_v2;
    const abi::Guidance3DSettingsCpp& settings;
    const abi::SensorConfig3DCpp& sensor_cfg;
    const atmo::AtmosphereLUTCORE* forecast_atmo;
    const atmo::Wind3DLUTCORE* forecast_wind;
    const double latitude_deg;
    const bool coriolis_enabled, planar_coriolis_only;
    gnc::TrajectoryPredParams& traj_params;
    PriorityControlAllocator3DCpp& allocator;
    CausalEstimator3DCpp& estimator;
    CausalWavePredictor3DCpp& wave_predictor;
    gnc::GfoldMpcAdmmCpp& native_mpc;
    gnc::StructuralFilter3DCpp& inner_csi_200hz;
    bool inner_csi_ready;
    abi::FswDiagnosticsCpp& last_diag;
    V12State& st;
};
[[nodiscard]] inline double nominal_mass_kg(const V12Context& ctx, const abi::EstimatedState3DCpp& est) noexcept {
    double m = ctx.vehicle.booster_dry_mass_kg() + std::max(est.main_propellant_kg, 0.0) + std::max(est.rcs_propellant_kg, 0.0);
    if (est.upper_attached) m += ctx.vehicle.upper_total_mass_kg;
    return std::max(m, ctx.vehicle.booster_dry_mass_kg());
}
[[nodiscard]] inline double local_gravity_m_s2(const V12Context& ctx, double alt_m) noexcept {
    return ctx.gnc_v2.use_wgs84_gravity ? earth::wgs84_normal_gravity(ctx.latitude_deg, alt_m) : earth::fast_gravity(alt_m);
}
[[nodiscard]] inline Vec3 local_coriolis_m_s2(const V12Context& ctx, double alt_m, const Vec3& vel) noexcept {
    return ctx.gnc_v2.use_wgs84_gravity
               ? earth::wgs84_coriolis_and_transport_enu(alt_m, vel, ctx.latitude_deg, ctx.coriolis_enabled, ctx.planar_coriolis_only)
               : forces::compute_coriolis_and_centrifugal_3d(alt_m, vel, ctx.latitude_deg, ctx.coriolis_enabled, ctx.planar_coriolis_only);
}
[[nodiscard]] inline Vec3 forecast_wind_at(const V12Context& ctx, double alt_m, double t_s) noexcept {
    return (ctx.forecast_wind == nullptr) ? Vec3{0.0, 0.0, 0.0} : ctx.forecast_wind->at(alt_m, t_s);
}
[[nodiscard]] inline Vec3 air_velocity_enu(const V12Context& ctx, const abi::EstimatedState3DCpp& est) noexcept {
    const Vec3 w_fc = forecast_wind_at(ctx, est.pos_enu_m[2], est.time_s);
    const Vec2 w_res = est.eval_ascent_wind_residual_xy(est.pos_enu_m[2]);
    const double wr = est.upper_attached ? 0.0 : 0.65;
    return {est.vel_enu_m_s[0] - (w_fc[0] + wr * w_res[0]), est.vel_enu_m_s[1] - (w_fc[1] + wr * w_res[1]), est.vel_enu_m_s[2] - w_fc[2]};
}
[[nodiscard]] inline double single_engine_thrust_n(const abi::VehicleConfigCpp& v, double p_pa, double per_thr = 1.0) noexcept {
    return forces::compute_single_engine_thrust_v60(per_thr, p_pa, v.sea_level_thrust_n, v.nozzle_exit_area_m2, v.sea_level_isp_s, 1.0, 1.0).thrust_n;
}
[[nodiscard]] inline double throttle_for_thrust_v12(const abi::VehicleConfigCpp& v, double thrust_cmd_n, double p_pa, int active_eng) noexcept {
    if (active_eng <= 0 || thrust_cmd_n <= 0.0) return 0.0;
    const auto [lo, hi] = v.throttle_bounds(active_eng);
    const double n_d = static_cast<double>(active_eng);
    auto eval_t = [&](double thr) noexcept { return n_d * single_engine_thrust_n(v, p_pa, clamp_val(thr * (7.0 / n_d), 0.0, 1.2)); };
    if (thrust_cmd_n <= eval_t(lo)) return lo;
    if (thrust_cmd_n >= eval_t(hi)) return hi;
    double a = lo, b = hi;
    for (int it = 0; it < 16; ++it) { const double mid = 0.5 * (a + b); if (eval_t(mid) < thrust_cmd_n) a = mid; else b = mid; }
    return 0.5 * (a + b);
}
[[nodiscard]] inline std::pair<int, std::array<bool, 7>> select_healthy_engine_mask(int desired_count, const std::array<bool, 7>& failed) noexcept {
    std::array<bool, 7> mask{};
    if (desired_count <= 0) return {0, mask};
    if (desired_count >= 7) { int cnt = 0; for (std::size_t i = 0; i < 7; ++i) { mask[i] = !failed[i]; if (mask[i]) ++cnt; } return {cnt, mask}; }
    if (desired_count >= 3) {
        for (const auto& sym : abi::kSymmetric3EngMasks) {
            bool ok = true;
            for (std::size_t i = 0; i < 7; ++i) { if (sym[i] && failed[i]) ok = false; }
            if (ok) return {3, sym};
        }
        static constexpr std::array<std::pair<int, int>, 3> kPairs{{{1, 4}, {2, 5}, {3, 6}}};
        for (const auto& [a, b] : kPairs) {
            if (!failed[static_cast<std::size_t>(a)] && !failed[static_cast<std::size_t>(b)]) {
                mask[static_cast<std::size_t>(a)] = mask[static_cast<std::size_t>(b)] = true;
                int cnt = 2; if (!failed[0]) { mask[0] = true; cnt = 3; }
                return {cnt, mask};
            }
        }
    }
    if (!failed[0]) { mask[0] = true; return {1, mask}; }
    for (std::size_t i = 1; i < 7; ++i) { if (!failed[i]) { mask[i] = true; return {1, mask}; } }
    return {0, mask};
}
[[nodiscard]] inline DeckPredictionCpp predict_deck_at(const V12Context& ctx, double target_t_s) noexcept {
    DeckPredictionCpp pred = ctx.wave_predictor.predict(target_t_s);
    if (!pred.valid) {
        pred.pos_enu_m = {ctx.gnc_v2.asds_anchor_xy_m[0], ctx.gnc_v2.asds_anchor_xy_m[1], ctx.gnc_v2.asds_deck_mean_z_m};
        pred.vel_enu_m_s = pred.omega_world_rad_s = {0.0, 0.0, 0.0};
        pred.normal_enu = {0.0, 0.0, 1.0}; pred.deck_tilt_deg = 0.0;
    }
    return pred;
}
[[nodiscard]] inline Vec2 target_xy_enu(const V12Context& ctx, double t_s) noexcept {
    if (!ctx.st.asds_active) return {0.0, 0.0};
    const DeckPredictionCpp dk = predict_deck_at(ctx, t_s);
    return {dk.pos_enu_m[0], dk.pos_enu_m[1]};
}
[[nodiscard]] inline double ground_effect_lift_ff(double h_noz_m, double thrust_n) noexcept {
    if (thrust_n <= 1.0 || h_noz_m >= 15.0) return 0.0;
    return (1.0 - smoothstep((h_noz_m - 12.0) / 3.0)) * thrust_n * 0.06 * std::exp(-std::max(0.0, h_noz_m) / (2.4 * 1.56));
}
[[nodiscard]] inline Vec3 ground_vortex_ff(double h_noz_m, double thrust_n, const Vec3& v_air) noexcept {
    if (thrust_n <= 1.0 || h_noz_m >= 15.0 || h_noz_m < -1.0) return {0.0, 0.0, 0.0};
    const double h = std::max(0.25, h_noz_m), vc = std::hypot(v_air[0], v_air[1]);
    const double intensity = (1.0 - smoothstep((h - 10.0) / 5.0)) * std::exp(-h / 4.8) * (0.20 + 0.80 * clamp_val(vc / 18.0, 0.0, 1.0));
    if (intensity <= 1e-6) return {0.0, 0.0, 0.0};
    const double f_lat = std::min(0.024 * thrust_n, 4'800.0) * intensity;
    const double ux = (vc > 0.25) ? (-v_air[0] / vc) : 0.0, uy = (vc > 0.25) ? (-v_air[1] / vc) : 0.0;
    return {f_lat * ux, f_lat * uy, -std::min(0.012 * thrust_n, 2'400.0) * intensity * smoothstep((h - 1.5) / 2.5)};
}

}  // namespace dm100::fsw::v12
