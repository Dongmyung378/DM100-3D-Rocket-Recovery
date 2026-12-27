#pragma once

/// DM100-R v12.0 Clean-Sheet Modular GNC — Shared Types, State & First-Principles Helpers.
///
/// Zero legacy version flags, zero dynamic heap allocation, strict IEEE-754 float64.
/// Strictly belongs to `dm100_fsw` (ZERO <mujoco/mujoco.h> or dm100/plant/* dependencies).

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

namespace dm100::fsw::v12 {

/// Clean 200 Hz inner attitude loop shared state (strictly zero-heap POD).
struct V12InnerState {
    bool valid{false};
    bool upper_attached{true};
    bool on_pad{true};
    bool touchdown_detected{false};
    bool has_thrust_tilt{false};
    bool fins_active{false};
    double main_prop_kg{0.0};
    double lever_arm_m{10.0};
    double sizing_thrust_n{0.0};
    double q_pa{0.0};
    Vec3 gyro_bias_body_rad_s{0.0, 0.0, 0.0};
    Vec3 last_om_50hz{0.0, 0.0, 0.0};
    Vec3 target_om_body{0.0, 0.0, 0.0};
    Vec3 i_diag{1.0e6, 1.0e6, 2.0e4};
    Vec3 kd_vec{2.5, 2.5, 3.0};
    Vec3 a_lims{deg2rad(6.0), deg2rad(6.0), deg2rad(12.0)};
    Vec2 base_gimbal_rad{0.0, 0.0};
    Vec3 base_rcs_nm{0.0, 0.0, 0.0};
    Vec4 base_fin_rad{0.0, 0.0, 0.0, 0.0};
    std::array<bool, 4> fin_jammed{false, false, false, false};
    Vec4 fin_jam_angles_rad{0.0, 0.0, 0.0, 0.0};
    Vec4 fin_roll_jac_nm_per_rad{0.0, 0.0, 0.0, 0.0};
};

/// Clean `< 0.20 s` hinge-saturation-immune FDIR state (zero FinJamFP / zero EO_FP).
struct V12FdirState {
    static constexpr std::size_t kFifoCap = 16;
    std::array<abi::ActuatorCommand3DCpp, kFifoCap> cmd_fifo{};
    std::size_t fifo_head{0};
    std::size_t fifo_count{0};
    int delay_steps{0};

    // Engine-out observer
    std::array<double, 7> eng_thr_hat{};
    std::array<double, 7> eng_pc_hat{};
    std::array<double, 7> eng_on_timer{};
    std::array<int, 7> eng_low_cnt{};
    std::array<bool, 7> engine_failed{};
    bool has_eo_time{false};
    double eo_detected_time_s{0.0};
    int prev_n_act_cmd{0};
    double restart_wait_s{0.0};

    // Hinge-saturation-immune interval fin-jam observer
    Vec4 fin_fast_rad{0.0, 0.0, 0.0, 0.0};
    Vec4 fin_slow_rad{0.0, 0.0, 0.0, 0.0};
    Vec4 prev_fin_meas_rad{0.0, 0.0, 0.0, 0.0};
    std::array<int, 4> fin_mismatch_cnt{0, 0, 0, 0};
    std::array<bool, 4> fin_jammed{false, false, false, false};
    Vec4 fin_jam_angles_rad{0.0, 0.0, 0.0, 0.0};
    bool has_fj_time{false};
    double fj_detected_time_s{0.0};
    double fin_deploy_ready_s{-1.0};

    abi::MissionModeId mission_mode{abi::MissionModeId::Rtls};
    bool has_abort_time{false};
    double abort_triggered_time_s{0.0};
    double latest_throttle_cmd{0.0};
    bool has_last_t{false};
    double last_t_s{0.0};
};

/// Complete clean-sheet v12.0 mission state (zero legacy flags, zero heap).
struct V12State {
    abi::PhaseId phase{abi::PhaseId::Ascent};
    bool was_upper_attached{true};
    bool asds_active{false};
    bool pad_abort_latched{false};
    int hold_down_anom_cnt{0};

    // Ascent PEG + DOLILU + ALR + FTS state
    bool dolilu_computed{false};
    double dolilu_yaw_bias_rad{0.0};
    double asc_kick_deg{5.5};
    double asc_pitch_trim_deg{0.0};
    double asc_meco_reserve_kg{10'600.0};
    bool asc_cutoff_latched{false};
    double asc_cutoff_time_s{-1.0};
    double asc_max_q_seen_pa{0.0};
    bool asc_past_max_q{false};

    // Flip, Boostback, Coast, EntryBurn, AeroGlide state
    double flip_start_s{-1.0};
    bool bb_needed{false};
    bool bb_plan_init{false};
    double bb_start_s{-1.0};
    double bb_ullage_end_s{-1.0};
    Vec2 bb_dir_xy{-1.0, 0.0};
    double bb_burn_rem_s{0.0};
    double bb_last_replan_s{-1e9};
    int bb_gn_stage{0};
    double bb_gn_t0{0.0};
    Vec2 bb_gn_dir0{-1.0, 0.0};
    Vec2 bb_gn_p0{0.0, 0.0};
    Vec2 bb_gn_pt{0.0, 0.0};
    bool eb_done{false};
    double eb_start_s{-1.0};
    double eb_ullage_end_s{-1.0};
    Vec2 eb_steer_deg{0.0, 0.0};
    double glide_start_s{-1.0};
    double glide_last_iip_s{-1e9};
    bool glide_has_prev_iip{false};
    Vec2 glide_iip_xy{0.0, 0.0};
    Vec2 glide_iip_vel_xy{0.0, 0.0};
    Vec2 glide_alpha_deg{0.0, 0.0};
    double drag_scale_est{1.0};

    // Terminal Landing, ADMM MPC & VerticalBrake state
    double lb_start_s{-1.0};
    double lb_ullage_end_s{-1.0};
    bool lb_single_engine{false};
    bool lb_in_vertical_body{false};
    double lb_vb_start_s{-1.0};
    bool lb_gear_latched{false};
    bool has_mpc_sol{false};
    abi::MpcSolutionCpp mpc_sol{};
    double mpc_next_solve_s{-1e9};
    int mpc_solves{0};
    int mpc_valid_solves{0};
    int mpc_converged_solves{0};
    int mpc_max_iter{0};
    double mpc_max_solve_ms{0.0};
    bool has_prev_u_land{false};
    Vec3 prev_u_land{0.0, 0.0, 9.81};
    Vec2 prev_theta_dot{0.0, 0.0};
    Vec2 vb_wind_trim_xy{0.0, 0.0};
    std::array<Vec2, 8> vb_v_hist{};
    std::size_t vb_v_hist_cnt{0};
    std::size_t vb_v_hist_idx{0};
    bool has_td_start{false};
    double td_start_s{0.0};
    bool wave_off_divert{false};
    bool has_wave_off_time{false};
    double wave_off_time_s{0.0};
    bool rtls_to_asds_divert{false};
    int inner_ticks{0};

    // Cached ASDS deck telemetry
    bool has_deck_meas{false};
    double last_deck_t_s{0.0};
    Vec3 last_deck_pos{0.0, 0.0, 4.0};
    Vec3 last_deck_vel{0.0, 0.0, 0.0};
    Vec3 last_deck_om_w{0.0, 0.0, 0.0};
    double deck_unsafe_timer_s{0.0};

    V12FdirState fdir{};
    V12InnerState inner{};
    int prev_eo_cnt{0};
    int prev_fj_cnt{0};
};

/// Non-owning view into shared clean FSW infrastructure owned by RtlsController3DCpp.
struct V12Context {
    const abi::VehicleConfigCpp& vehicle;
    const forces::VehicleForceParams& force_params;
    const abi::GncV2ConfigCpp& gnc_v2;
    const abi::Guidance3DSettingsCpp& settings;
    const abi::SensorConfig3DCpp& sensor_cfg;
    const atmo::AtmosphereLUTCORE* forecast_atmo;
    const atmo::Wind3DLUTCORE* forecast_wind;
    double latitude_deg;
    bool coriolis_enabled;
    bool planar_coriolis_only;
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
    double m = ctx.vehicle.booster_dry_mass_kg() + std::max(est.main_propellant_kg, 0.0) +
               std::max(est.rcs_propellant_kg, 0.0);
    if (est.upper_attached) m += ctx.vehicle.upper_total_mass_kg;
    return std::max(m, ctx.vehicle.booster_dry_mass_kg());
}

[[nodiscard]] inline double local_gravity_m_s2(const V12Context& ctx, double alt_m) noexcept {
    return ctx.gnc_v2.use_wgs84_gravity
               ? earth::wgs84_normal_gravity(ctx.latitude_deg, alt_m)
               : earth::fast_gravity(alt_m);
}

[[nodiscard]] inline Vec3 forecast_wind_at(const V12Context& ctx, double alt_m, double t_s) noexcept {
    if (ctx.forecast_wind == nullptr) return {0.0, 0.0, 0.0};
    return ctx.forecast_wind->at(alt_m, t_s);
}

[[nodiscard]] inline Vec3 air_velocity_enu(const V12Context& ctx, const abi::EstimatedState3DCpp& est) noexcept {
    const Vec3 w_fc = forecast_wind_at(ctx, est.pos_enu_m[2], est.time_s);
    const Vec2 w_res = est.eval_ascent_wind_residual_xy(est.pos_enu_m[2]);
    const double wr_gain = est.upper_attached ? 0.0 : 0.65;
    return {
        est.vel_enu_m_s[0] - (w_fc[0] + wr_gain * w_res[0]),
        est.vel_enu_m_s[1] - (w_fc[1] + wr_gain * w_res[1]),
        est.vel_enu_m_s[2] - w_fc[2],
    };
}

[[nodiscard]] inline double single_engine_thrust_n(
    const abi::VehicleConfigCpp& v, double p_pa, double per_eng_thr = 1.0
) noexcept {
    const auto out = forces::compute_single_engine_thrust_v60(
        per_eng_thr, p_pa, v.sea_level_thrust_n, v.nozzle_exit_area_m2, v.sea_level_isp_s, 1.0, 1.0
    );
    return out.thrust_n;
}

[[nodiscard]] inline std::pair<int, std::array<bool, 7>> select_healthy_engine_mask(
    int desired_count, const std::array<bool, 7>& failed
) noexcept {
    std::array<bool, 7> mask{};
    if (desired_count <= 0) return {0, mask};
    if (desired_count >= 7) {
        int cnt = 0;
        for (std::size_t i = 0; i < 7; ++i) {
            mask[i] = !failed[i];
            if (mask[i]) ++cnt;
        }
        return {cnt, mask};
    }
    if (desired_count >= 3) {
        for (const auto& sym : abi::kSymmetric3EngMasks) {
            bool ok = true;
            for (std::size_t i = 0; i < 7; ++i) {
                if (sym[i] && failed[i]) ok = false;
            }
            if (ok) return {3, sym};
        }
        // Center failed or 2+ outer failed -> pick balanced opposite outer pair + center if healthy
        static constexpr std::array<std::pair<int, int>, 3> kPairs{{{1, 4}, {2, 5}, {3, 6}}};
        for (const auto& [a, b] : kPairs) {
            if (!failed[static_cast<std::size_t>(a)] && !failed[static_cast<std::size_t>(b)]) {
                mask[static_cast<std::size_t>(a)] = true;
                mask[static_cast<std::size_t>(b)] = true;
                int cnt = 2;
                if (!failed[0]) {
                    mask[0] = true;
                    cnt = 3;
                }
                return {cnt, mask};
            }
        }
    }
    // Single-engine preferred: center engine 0 first, else first healthy outer engine
    if (!failed[0]) {
        mask[0] = true;
        return {1, mask};
    }
    for (std::size_t i = 1; i < 7; ++i) {
        if (!failed[i]) {
            mask[i] = true;
            return {1, mask};
        }
    }
    return {0, mask};
}

[[nodiscard]] inline DeckPredictionCpp predict_deck_at(const V12Context& ctx, double target_t_s) noexcept {
    DeckPredictionCpp pred = ctx.wave_predictor.predict(target_t_s);
    if (!pred.valid) {
        pred.pos_enu_m = {ctx.gnc_v2.asds_anchor_xy_m[0], ctx.gnc_v2.asds_anchor_xy_m[1], ctx.gnc_v2.asds_deck_mean_z_m};
        pred.vel_enu_m_s = {0.0, 0.0, 0.0};
        pred.normal_enu = {0.0, 0.0, 1.0};
        pred.omega_world_rad_s = {0.0, 0.0, 0.0};
        pred.deck_tilt_deg = 0.0;
    }
    return pred;
}

[[nodiscard]] inline Vec2 target_xy_enu(const V12Context& ctx, double t_s) noexcept {
    if (ctx.st.asds_active) {
        const DeckPredictionCpp dk = predict_deck_at(ctx, t_s);
        return {dk.pos_enu_m[0], dk.pos_enu_m[1]};
    }
    return {0.0, 0.0};
}

[[nodiscard]] inline double ground_effect_lift_ff(double h_noz_m, double thrust_n) noexcept {
    if (thrust_n <= 1.0 || h_noz_m >= 15.0) return 0.0;
    const double w = 1.0 - smoothstep((h_noz_m - 12.0) / 3.0);
    return w * thrust_n * 0.06 * std::exp(-std::max(0.0, h_noz_m) / (2.4 * 1.56));
}

[[nodiscard]] inline Vec3 ground_vortex_ff(double h_noz_m, double thrust_n, const Vec3& v_air) noexcept {
    if (thrust_n <= 1.0 || h_noz_m >= 15.0 || h_noz_m < -1.0) return {0.0, 0.0, 0.0};
    const double h = std::max(0.25, h_noz_m);
    const double w_h = (1.0 - smoothstep((h - 10.0) / 5.0)) * std::exp(-h / 4.8);
    const double vc = std::hypot(v_air[0], v_air[1]);
    const double intensity = w_h * (0.20 + 0.80 * clamp_val(vc / 18.0, 0.0, 1.0));
    if (intensity <= 1e-6) return {0.0, 0.0, 0.0};
    const double f_lat = std::min(0.024 * thrust_n, 4'800.0) * intensity;
    const double ux = (vc > 0.25) ? (-v_air[0] / vc) : 0.0;
    const double uy = (vc > 0.25) ? (-v_air[1] / vc) : 0.0;
    const double fz = -std::min(0.012 * thrust_n, 2'400.0) * intensity * smoothstep((h - 1.5) / 2.5);
    return {f_lat * ux, f_lat * uy, fz};
}

}  // namespace dm100::fsw::v12
