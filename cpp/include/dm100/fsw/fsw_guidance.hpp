#pragma once

/// Pure C++20 8-Phase Causal 6DOF RTLS Guidance & Control Core (`RtlsController3DCpp`).
///
/// Strictly belongs to `dm100_fsw` — ZERO <mujoco/mujoco.h> or dm100/plant/* dependencies.
/// Exact IEEE-754 float64 mirror of `src/dm100_3d/gnc/guidance_3d.py:RtlsController3D` (v2.1.1).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "dm100/abi/mass_properties.hpp"
#include "dm100/abi/wire_types.hpp"
#include "dm100/atmosphere_wind.hpp"
#include "dm100/coords.hpp"
#include "dm100/earth_wgs84.hpp"
#include "dm100/forces_3d.hpp"
#include "dm100/fsw/cbf_safety_filter.hpp"
#include "dm100/fsw/fsw_allocator.hpp"
#include "dm100/fsw/fsw_estimator.hpp"
#include "dm100/fsw/fsw_fdir.hpp"
#include "dm100/fsw/mlp_policy.hpp"
#include "dm100/fsw/rt_platform.hpp"
#include "dm100/fsw/v12_clean/v12_clean_guidance.hpp"
#include "dm100/fsw/wave_predictor.hpp"
#include "dm100/gnc/gfold_mpc_admm.hpp"
#include "dm100/gnc/notch_filter.hpp"
#include "dm100/gnc/trajectory_pred.hpp"
#include "dm100/linalg.hpp"
#include "dm100/srp_ge_feed.hpp"

namespace dm100::fsw {

/// Exact C++20 mirror of `ground_effect_3d.py:ground_effect_nominal_lift_n`.
[[nodiscard]] inline double ground_effect_nominal_lift_n(
    double nozzle_height_m,
    double thrust_n,
    double c_ge_nom = 0.06,
    double d_eff_m = 1.56,
    double taper_start_m = 12.0,
    double taper_end_m = 15.0
) noexcept {
    if (thrust_n <= 1.0 || nozzle_height_m >= taper_end_m) return 0.0;
    const double w_ge =
        1.0 - smoothstep((nozzle_height_m - taper_start_m) / std::max(taper_end_m - taper_start_m, 1e-6));
    if (w_ge <= 1e-9) return 0.0;
    const double h_clamped = std::max(0.0, nozzle_height_m);
    return w_ge * thrust_n * c_ge_nom * std::exp(-h_clamped / (2.4 * d_eff_m));
}

/// v7.0.0 B15: Strictly causal nominal ground-vortex mean force estimate (ENU) for FSW feedforward.
[[nodiscard]] inline Vec3 ground_vortex_nominal_comp_enu(
    double nozzle_height_m,
    double thrust_n,
    const Vec3& vel_air_est_enu_m_s
) noexcept {
    if (thrust_n <= 1.0 || nozzle_height_m >= 15.0 || nozzle_height_m < -1.0) {
        return {0.0, 0.0, 0.0};
    }
    const double h = std::max(0.25, nozzle_height_m);
    const double w_h = (1.0 - smoothstep((h - 10.0) / 5.0)) * std::exp(-h / 4.8);
    const double vx = vel_air_est_enu_m_s[0];
    const double vy = vel_air_est_enu_m_s[1];
    const double v_cross = std::hypot(vx, vy);
    const double u_cross = clamp_val(v_cross / 18.0, 0.0, 1.0);
    const double intensity = w_h * (0.20 + 0.80 * u_cross);
    if (intensity <= 1e-6) {
        return {0.0, 0.0, 0.0};
    }
    const double f_lat = std::min(0.024 * thrust_n, 4'800.0) * intensity;
    const double ux = (v_cross > 0.25) ? (-vx / v_cross) : 0.0;
    const double uy = (v_cross > 0.25) ? (-vy / v_cross) : 0.0;
    const double f_z_suck =
        -std::min(0.012 * thrust_n, 2'400.0) * intensity * smoothstep((h - 1.5) / 2.5);
    return {f_lat * ux, f_lat * uy, f_z_suck};
}

/// Exact C++20 mirror of `socp_gfold.py:_predict_zero_tilt_1d`.
[[nodiscard]] inline std::pair<double, double> predict_zero_tilt_1d(
    double pos,
    double vel,
    double theta,
    double omega,
    double g_eff,
    double a_att,
    double x_horizon_cap_s = 3.2
) noexcept {
    const double a_eff = std::max(a_att * 0.88, 1e-4);
    double t_tot = 0.0;
    double dv = 0.0;
    if (theta * omega > 0.0) {
        const double t1 = std::abs(omega) / a_eff;
        const double th_pk = theta + 0.5 * omega * t1;
        const double dv1 = g_eff * std::sin(0.5 * (theta + th_pk)) * t1;
        const double t2 = 2.0 * std::sqrt(std::abs(th_pk) / a_eff);
        const double dv2 = g_eff * std::sin(0.5 * th_pk) * t2;
        t_tot = t1 + t2;
        dv = dv1 + dv2;
    } else {
        const double stop_ang = 0.5 * omega * omega / a_eff;
        if (stop_ang <= std::abs(theta)) {
            const double v_mid = std::sqrt(0.5 * omega * omega + a_eff * std::abs(theta));
            t_tot = std::max(0.0, (2.0 * v_mid - std::abs(omega)) / a_eff);
            dv = g_eff * std::sin(0.45 * theta) * t_tot;
        } else {
            const double t1 = std::abs(omega) / a_eff;
            const double th_over = theta + 0.5 * omega * t1;
            const double dv1 = g_eff * std::sin(0.5 * (theta + th_over)) * t1;
            const double t2 = 2.0 * std::sqrt(std::abs(th_over) / a_eff);
            const double dv2 = g_eff * std::sin(0.5 * th_over) * t2;
            t_tot = t1 + t2;
            dv = dv1 + dv2;
        }
    }
    const double v_zero = vel + dv;
    const double p_zero = pos + 0.45 * vel + 0.5 * dv * std::min(t_tot, x_horizon_cap_s);
    return {p_zero, v_zero};
}

/// Exact C++20 mirror of `socp_gfold.py:predict_zero_tilt_state_3d`.
[[nodiscard]] inline std::pair<Vec2, Vec2> predict_zero_tilt_state_3d(
    const Vec2& pos_xy_m,
    const Vec2& vel_xy_m_s,
    const Vec2& tilt_xy_rad,
    const Vec2& tilt_rate_xy_rad_s,
    double thrust_accel_m_s2,
    double att_accel_rad_s2,
    double x_horizon_cap_s = 3.2
) noexcept {
    const auto [xz, vxz] = predict_zero_tilt_1d(
        pos_xy_m[0], vel_xy_m_s[0], tilt_xy_rad[0], tilt_rate_xy_rad_s[0],
        thrust_accel_m_s2, att_accel_rad_s2, x_horizon_cap_s
    );
    const auto [yz, vyz] = predict_zero_tilt_1d(
        pos_xy_m[1], vel_xy_m_s[1], tilt_xy_rad[1], tilt_rate_xy_rad_s[1],
        thrust_accel_m_s2, att_accel_rad_s2, x_horizon_cap_s
    );
    return {{xz, yz}, {vxz, vyz}};
}

/// Classic Brent-Dekker root finder mirroring `scipy.optimize.brentq(f, a, b, xtol, maxiter)`.
template <typename Func>
[[nodiscard]] inline double brentq_cpp(
    Func&& f, double a, double b, double fa, double fb, double xtol = 0.02, int maxiter = 20
) noexcept {
    constexpr double rtol = 8.881784197001252e-16;  // 4 * eps
    double xpre = a, xcur = b;
    double fpre = fa, fcur = fb;
    if (fpre == 0.0) return xpre;
    if (fcur == 0.0) return xcur;
    double xblk = 0.0, fblk = 0.0, spre = 0.0, scur = 0.0;
    for (int i = 0; i < maxiter; ++i) {
        if (fpre != 0.0 && fcur != 0.0 &&
            ((fpre < 0.0 && fcur > 0.0) || (fpre > 0.0 && fcur < 0.0))) {
            xblk = xpre;
            fblk = fpre;
            spre = scur = xcur - xpre;
        }
        if (std::abs(fblk) < std::abs(fcur)) {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        const double delta = (xtol + rtol * std::abs(xcur)) * 0.5;
        const double sbis = (xblk - xcur) * 0.5;
        if (fcur == 0.0 || std::abs(sbis) < delta) {
            return xcur;
        }
        if (std::abs(spre) > delta && std::abs(fcur) < std::abs(fpre)) {
            double stry = 0.0;
            if (xpre == xblk) {
                stry = -fcur * (xcur - xpre) / (fcur - fpre);
            } else {
                const double dpre = (fpre - fcur) / (xpre - xcur);
                const double dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
            }
            if (2.0 * std::abs(stry) < std::min(std::abs(spre), 3.0 * std::abs(sbis) - delta)) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if (std::abs(scur) > delta) {
            xcur += scur;
        } else {
            xcur += (sbis > 0.0) ? delta : -delta;
        }
        fcur = f(xcur);
    }
    return xcur;
}

struct AttAllocOpts {
    bool has_rate_limit{false};
    double rate_limit_deg_s{10.0};
    bool has_fb_rate_limit{false};
    double fb_rate_limit_deg_s{10.0};
    bool has_roll_rate_limit{false};
    double roll_rate_limit_deg_s{8.0};
    bool has_accel_limit{false};
    double accel_limit_deg_s2{2.8};
    bool allow_fin{false};
    bool has_thrust_tilt{false};
    Vec2 thrust_tilt_cmd_body_xy{0.0, 0.0};
    double rcs_deadband_nm{0.0};
    bool high_q_guard{true};
    double accel_guard_deg_s2{3.5};
    bool use_xy_torque_bias{false};
    bool has_engine_mask_7{false};
    std::array<bool, 7> engine_mask_7{};
    Vec3 target_omega_body_rad_s{0.0, 0.0, 0.0};
    bool ign_roll_guard{false};
    bool has_vb_gimbal_step{false};
    double vb_gimbal_max_step_deg{1.0};
    bool roll_rate_damp_only{false};
    bool force_passive_fins{false};
    bool has_roll_accel_limit{false};
    double roll_accel_limit_deg_s2{3.0};
    bool use_ign_roll_dom{false};
    bool ign_roll_dom_output{false};
    bool use_3eng_xy_gust_damp{false};
    double gimbal_soft_limit_rad{0.0};
    double xy_kd_boost{0.0};
    Vec3 extra_bg_torque_body_nm{0.0, 0.0, 0.0};
    double subsonic_align_w{0.0};
    double v90_term_kp_w{0.0};
};

class RtlsController3DCpp {
public:
    abi::VehicleConfigCpp vehicle{};
    forces::VehicleForceParams force_params{};
    abi::GncV2ConfigCpp gnc_v2{};
    abi::Guidance3DSettingsCpp settings{};
    abi::SensorConfig3DCpp sensor_config{};

    const atmo::AtmosphereLUTCORE* forecast_atmo{nullptr};
    const atmo::Wind3DLUTCORE* forecast_wind{nullptr};
    double latitude_deg{37.0};
    bool coriolis_enabled{true};
    bool planar_coriolis_only{false};
    gnc::TrajectoryPredParams traj_params{};

    PriorityControlAllocator3DCpp allocator{};
    CausalEstimator3DCpp estimator{};
    bool fdir_enabled{false};
    CausalFdir3DCpp fdir{};
    abi::IMpcSolver* mpc_solver{nullptr};

    // Mission phase state
    abi::PhaseId phase{abi::PhaseId::Ascent};
    bool cutoff_pending{false};
    bool has_sep_align_started{false};
    double sep_align_started_s{0.0};
    bool has_flip_started{false};
    double flip_started_s{0.0};
    bool has_boost_started{false};
    double boost_started_s{0.0};
    Vec2 boost_dir_xy{-1.0, 0.0};
    double boost_end_s{0.0};
    double next_replan_s{0.0};
    bool entry_burn_done{false};
    bool entry_single_engine{false};
    bool has_entry_burn_started{false};
    double entry_burn_started_s{0.0};
    bool has_glide_started{false};
    double glide_started_s{0.0};
    bool has_landing_started{false};
    double landing_started_s{0.0};
    bool landing_single_engine{false};
    bool in_vertical_body{false};
    bool has_vb_started{false};
    double vb_started_s{0.0};
    bool vb_td_committed_{false};

    Vec2 land_bxy_smooth_{0.0, 0.0};
    double land_bz_smooth_{0.0};
    Vec2 vb_wind_trim_xy_{0.0, 0.0};
    std::array<Vec2, 8> vb_v_hist_{};
    std::size_t vb_v_hist_idx_{0};
    std::size_t vb_v_hist_cnt_{0};
    Vec2 eb_steer_xy_deg_{0.0, 0.0};
    Vec2 eb_iip_vel_xy_m_s_{0.0, 0.0};
    Vec2 glide_alpha_xy_deg_{0.0, 0.0};
    double cached_drag_scale{1.0};
    double last_iip_time_s{-1e9};
    double last_peak_q_time_s{-1e9};
    Vec2 cached_iip_xy_m{0.0, 0.0};
    bool has_cached_unpowered_q{false};
    double cached_unpowered_q_pa{0.0};
    double cached_unpowered_qdot_w_m2{0.0};

    // One-shot SOCP & Online 2 Hz MPC cache
    bool has_socp_solution{false};
    abi::SocpOneShotResultCpp socp_solution{};
    // v12.0 Clean-Sheet Modular GNC state (zero effect when use_v120_clean_gnc == false)
    v12::V12State v12_state_{};
    double socp_plan_start_s{0.0};

    bool has_mpc_valid_sol{false};
    abi::MpcSolutionCpp mpc_last_valid_sol{};
    bool has_mpc_prev_sol_{false};
    abi::MpcSolutionCpp mpc_prev_sol_{};
    double mpc_blend_start_s_{-1e9};
    double mpc_last_solve_time_s{-1e9};
    double mpc_last_valid_solve_time_s{-1e9};
    int mpc_total_solves{0};
    int mpc_total_valid_solves{0};
    int mpc_total_converged_solves{0};
    int mpc_max_iterations{0};
    double mpc_max_solve_ms{0.0};
    static constexpr double kMpcReplanPeriodS = 0.50;
    static constexpr double kMpcLeadTimeS = 0.02;
    static constexpr double kMpcMaxFallbackHoldS = 1.50;
    static constexpr double kMpcReplanBlendS = 0.15;

    // v6.5.0 B13/L9.1 Embedded zero-heap pure C++20 5 Hz FOH ADMM GFOLD MPC
    gnc::GfoldMpcAdmmCpp native_mpc_{};

    // v6.5.0 B14 200 Hz inner attitude loop snapshot & 200 Hz mass-scheduled CSI notch
    struct InnerAttitudeStateCpp {
        bool valid{false};
        bool upper_attached{true};
        bool on_pad{true};
        bool touchdown_detected{false};
        bool rcs_available{true};
        bool has_thrust_tilt{false};
        double main_prop_kg{0.0};
        double lever_arm_m{10.0};
        double sizing_thrust_n{0.0};
        double eff_rcs_xy{55'000.0};
        double eff_rcs_z{12'000.0};
        double gimbal_soft_limit_rad{0.0};
        Vec2 base_gimbal_rad{0.0, 0.0};
        Vec3 base_rcs_nm{0.0, 0.0, 0.0};
        Vec3 i_low{1.0, 1.0, 1.0};
        Vec3 kd_vec{1.0, 1.0, 2.0};
        Vec3 a_lims{0.05, 0.05, 0.04};
        Vec3 last_om_50hz{0.0, 0.0, 0.0};
        Vec3 gyro_bias_body_rad_s{0.0, 0.0, 0.0};
        bool ign_roll_fin_active{false};
        bool ign_roll_dom_output{false};
        Vec4 ign_base_fin_xy_rad{0.0, 0.0, 0.0, 0.0};
        Vec4 ign_fin_model_rad{0.0, 0.0, 0.0, 0.0};
        double ign_fin_eff_z{0.0};
        double ign_q_pa{0.0};
        double ign_om_z_filt{0.0};
        double ign_om_z_slow{0.0};
        double ign_om_z_ref{0.0};
        double ign_acc_z_filt{0.0};
        double ign_dt_gap_s{0.0};
        double ign_n22_z1{0.0};
        double ign_n22_z2{0.0};
        bool ign_om_z_init{false};
        bool xy_gust_200hz_active{false};
        Vec2 xy_om_filt{0.0, 0.0};
        Vec2 xy_acc_filt{0.0, 0.0};
        double xy_dt_gap_s{0.0};
        // v10.0 SOTA Phase 4 (Loop 24/25): 200 Hz Delay-Aligned 1st-Order L1 Adaptation
        bool l1_init{false};
        Vec2 base_alpha_des_xy{0.0, 0.0};
        Vec2 l1_om_pred{0.0, 0.0};
        Vec2 l1_sigma_hat{0.0, 0.0};
        Vec2 l1_u_filt{0.0, 0.0};
        std::array<Vec2, 4> l1_act_fifo{};
        std::size_t l1_fifo_idx{0};
        // v10.0 SOTA Phase 5 (Loop 25): 200 Hz Continuous High-Q AeroGlide Roll Damper
        bool aero_roll_200hz_active{false};
        bool aero_om_z_init{false};
        Vec4 aero_base_fin_rad{0.0, 0.0, 0.0, 0.0};
        double aero_fin_eff_z{0.0};
        double aero_om_z_filt{0.0};
        double aero_acc_z_filt{0.0};
        double aero_n22_z1{0.0};
        double aero_n22_z2{0.0};
        double aero_dt_gap_s{0.0};
        bool xy_om_init{false};
    };
    mutable InnerAttitudeStateCpp inner_state_{};
    gnc::StructuralFilter3DCpp inner_csi_200hz_{};
    bool inner_csi_200hz_ready_{false};
    gnc::RollTorsionFilterCpp inner_roll_filter_{};
    int inner_loop_ticks_{0};
    mutable bool has_last_diff_thr_7_{false};
    mutable std::array<double, 7> last_diff_thr_7_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    bool was_upper_attached_{true};
    bool has_sep_detected_time_{false};
    double sep_detected_time_s_{0.0};
    bool has_prop_filt_{false};
    double prop_filt_kg_{0.0};
    bool gear_deploy_latched_{false};
    double land_divert_w_{0.0};
    mutable double last_ig_divert_w_{0.0};
    bool has_hc_started_{false};
    double hc_started_s_{0.0};
    bool has_se_started_{false};
    double se_started_s_{0.0};
    // v8.2 radar/GPS-reacquisition IIP slew filter state (zero heap)
    bool has_glide_iip_filt_{false};
    Vec2 glide_iip_filt_xy_{0.0, 0.0};
    bool prev_gps_blackout_gl_{false};
    double lb_v_mono_cap_{1e9};
    double lb_h_mono_ref_{0.0};
    bool hc_rescue_latched_{false};
    int crisp_no_radar_ticks_{0};
    bool has_fdir_status_{false};
    abi::FdirStatus3DCpp fdir_status_{};
    bool has_land_mask_7_{false};
    std::array<bool, 7> land_mask_7_{};
    bool has_td_started_{false};
    double td_started_s_{0.0};
    int prev_eo_count_{0};
    int prev_fj_count_{0};
    bool mpc_terminal_latched_{false};

    // v2.3.0 ASDS 6DOF moving-deck wave predictor & RTLS/ASDS auto-selector
    CausalWavePredictor3DCpp wave_predictor_{};
    bool asds_mode_active_{false};
    bool asds_mode_selected_{false};
    bool has_last_deck_om_{false};
    double last_deck_om_t_s_{0.0};
    Vec3 last_deck_om_w_{0.0, 0.0, 0.0};
    Vec3 last_deck_pos_enu_{0.0, 0.0, 4.0};
    Vec3 last_deck_vel_enu_{0.0, 0.0, 0.0};
    Vec2 asds_target_xy_{358'000.0, -5'600.0};
    double asds_deck_mean_z_m_{4.0};

    // v3.0.0 AI-Hybrid GNC MLP policy & C++20 CBF-QP safety filter state
    MlpPolicyCpp rl_policy_{};
    bool has_cbf_prev_u_{false};
    Vec3 cbf_prev_u_enu_{0.0, 0.0, 9.81};
    Vec2 cbf_prev_theta_dot_{0.0, 0.0};

    // v3.2.0 Hold-Down Sequencer, Pad Abort & Ullage Settling state (opt-in)
    bool pad_abort_latched_{false};
    int hold_down_anom_count_{0};
    bool has_liftoff_time_{false};
    double liftoff_time_s_{0.0};
    double fsw_zero_g_coast_s_{0.0};
    double ullage_remaining_s_{0.0};

    // v6.5.0 Smooth Ascent, Boostback, Entry, Glide & Terminal Hoverslam state (zero heap)
    bool has_asc_pitch_filt_{false};
    Vec2 asc_pitch_filt_xy_{0.0, 0.0};
    Vec2 asc_a_lat_lpf_xy_{0.0, 0.0};
    Vec2 asc_tb_lpf_xy_{0.0, 0.0};
    double w_qa_lr_filt_{0.0};
    bool has_prev_asc_thr_{false};
    double prev_asc_thr_{0.0};
    int asc_soft_meco_stage_{0};
    bool has_boost_dir_target_{false};
    Vec2 boost_dir_target_xy_{-1.0, 0.0};
    double fsw_base_tps_k_{288.15};
    double fsw_fin_tps_k_{288.15};
    bool eb_tailoff_active_{false};
    double eb_tailoff_start_s_{0.0};
    double eb_tailoff_thr0_{0.0};
    bool has_glide_iip_prev_{false};
    Vec2 glide_iip_prev_xy_{0.0, 0.0};
    Vec2 glide_iip_vel_xy_{0.0, 0.0};
    bool has_prev_land_u_{false};
    Vec3 prev_land_u_enu_{0.0, 0.0, 9.81};
    int prev_land_mode_id_{0};
    double land_mode_blend_start_s_{-1e9};
    Vec3 land_mode_blend_u0_{0.0, 0.0, 9.81};
    double land_rcs_db_filt_{0.0};
    // v6.5.0 Batch 6.5-C Autonomous Diverts (B08 RTLS->ASDS, B09 Terminal Wave-Off)
    bool rtls_to_asds_divert_{false};
    bool wave_off_divert_{false};
    bool has_wave_off_time_{false};
    double wave_off_time_s_{0.0};
    bool has_gear_deploy_start_{false};
    double gear_deploy_start_s_{0.0};
    double wave_off_deck_tilt_s_{0.0};
    Vec2 wave_off_target_xy_{70.0, 0.0};

    void load_rl_policy(const MlpPolicyWeightsCpp& weights) noexcept {
        rl_policy_.load(weights);
    }

    // Healthy-fin causal command delay model
    Vec4 fin_model_rad_{0.0, 0.0, 0.0, 0.0};
    static constexpr std::size_t kFinQueueCap = 16;
    std::array<Vec4, kFinQueueCap> fin_cmd_queue_{};
    std::size_t fin_q_head_{0};
    std::size_t fin_q_count_{0};
    // Causal TVC gimbal command-delay model (zero heap, twin of fin_model_rad_)
    Vec2 gimbal_model_rad_{0.0, 0.0};
    static constexpr std::size_t kGimQueueCap = 16;
    std::array<Vec2, kGimQueueCap> gimbal_cmd_queue_{};
    std::size_t gim_q_head_{0};
    std::size_t gim_q_count_{0};

    // Latest diagnostics snapshot (strictly separate channel)
    abi::FswDiagnosticsCpp last_diag{};

    void init_zero_heap(
        const abi::VehicleConfigCpp& veh,
        const atmo::AtmosphereLUTCORE* atmo_ptr,
        const atmo::Wind3DLUTCORE* wind_ptr,
        double lat_deg,
        bool coriolis,
        bool planar_coriolis,
        const abi::SensorConfig3DCpp& sc,
        const abi::Guidance3DSettingsCpp& gs,
        const abi::GncV2ConfigCpp& gv2,
        const std::array<double, 6>* sos_ascent,
        std::size_t n_sos_ascent,
        const std::array<double, 6>* sos_booster,
        std::size_t n_sos_booster,
        const std::array<double, 2>* zi_unit_ascent,
        std::size_t n_zi_ascent,
        const std::array<double, 2>* zi_unit_booster,
        std::size_t n_zi_booster,
        abi::IMpcSolver* mpc_ptr
    ) noexcept {
        std::destroy_at(this);
        std::construct_at(this);
        vehicle = veh;
        force_params = make_force_params(veh);
        gnc_v2 = gv2;
        settings = gs;
        sensor_config = sc;
        forecast_atmo = atmo_ptr;
        forecast_wind = wind_ptr;
        latitude_deg = lat_deg;
        coriolis_enabled = coriolis;
        planar_coriolis_only = planar_coriolis;
        if (gv2.use_native_cpp_mpc) {
            gnc::GfoldAdmmConfigCpp mcfg{};
            mcfg.moving_deck_enabled = gv2.use_asds_landing;
            mcfg.use_v82_mode = gv2.use_v82_zerohover_glide;
            native_mpc_.reset(mcfg);
            mpc_solver = (gv2.use_online_mpc || gv2.use_native_cpp_mpc || gs.use_socp_reference)
                             ? &native_mpc_
                             : nullptr;
        } else {
            mpc_solver = (gv2.use_online_mpc || gs.use_socp_reference) ? mpc_ptr : nullptr;
        }
        inner_state_ = {};
        if (gv2.use_3rate_avionics) {
            inner_csi_200hz_.init_from_spans(
                sos_ascent, n_sos_ascent, sos_booster, n_sos_booster, zi_unit_ascent, n_zi_ascent,
                zi_unit_booster, n_zi_booster, true
            );
            inner_csi_200hz_.enable_mass_scheduled(veh.main_propellant_kg, 200.0);
            inner_csi_200hz_ready_ = true;
            inner_roll_filter_.init(200.0);
        }

        allocator.init(veh);
        estimator.init_zero_heap(
            veh,
            atmo_ptr,
            wind_ptr,
            lat_deg,
            coriolis,
            planar_coriolis,
            sc,
            gs.control_dt_s,
            gv2,
            sos_ascent,
            n_sos_ascent,
            sos_booster,
            n_sos_booster,
            zi_unit_ascent,
            n_zi_ascent,
            zi_unit_booster,
            n_zi_booster
        );
        fdir_enabled = gv2.use_fdir_v2;
        if (fdir_enabled) {
            fdir.reset(
                veh,
                gs.control_dt_s,
                sc.observation_delay_steps,
                sc.action_delay_steps,
                0.20,
                0.030,
                9000.0,
                gv2.use_block2_margin_hardening,
                gv2.use_asds_landing,
                gv2.use_v100_200hz_sprt_fdir
            );
        }
        asds_target_xy_ = gv2.asds_anchor_xy_m;
        asds_deck_mean_z_m_ = gv2.asds_deck_mean_z_m;
        asds_mode_active_ = gv2.use_asds_landing && (!gv2.asds_auto_select);
        asds_mode_selected_ = false;
        has_last_deck_om_ = false;
        last_deck_om_t_s_ = 0.0;
        last_deck_om_w_ = {0.0, 0.0, 0.0};
        wave_predictor_.reset(
            asds_target_xy_,
            asds_deck_mean_z_m_,
            gnc_v2.use_block2_margin_hardening,
            gnc_v2.use_v82_zerohover_glide
        );

        // Build TrajectoryPredParams once
        traj_params.body_radius_m = veh.body_radius_m;
        traj_params.fin_installed_area_m2 = veh.fin_installed_area_m2;
        traj_params.axial_cd_descent = veh.axial_cd_descent;
        traj_params.fin_base_drag_coeff = veh.fin_base_cd;
        traj_params.transonic_drag_rise = veh.transonic_drag_rise;
        traj_params.sea_level_thrust_n = veh.sea_level_thrust_n;
        traj_params.nozzle_exit_area_m2 = veh.nozzle_exit_area_m2;
        traj_params.sea_level_isp_s = veh.sea_level_isp_s;
        traj_params.engine_count = veh.total_engines;
        traj_params.min_engine_throttle = veh.single_engine_min_throttle;
        traj_params.booster_dry_mass_kg = veh.booster_dry_mass_kg();
        traj_params.launch_mass_kg = veh.launch_mass_kg();
        traj_params.fin_deploy_altitude_m = gs.fin_deploy_altitude_m;
        traj_params.boostback_throttle_total = gs.boostback_throttle_total;
        traj_params.boostback_max_load_g = gs.boostback_max_load_g;
        traj_params.ignition_delay_budget_s = gs.ignition_delay_budget_s;
        traj_params.entry_min_ignite_q_pa = gs.entry_min_ignite_q_pa;
        traj_params.entry_min_ignite_heat_w_m2 = gs.entry_min_ignite_heat_w_m2;
        traj_params.entry_q_trigger_pa = gs.entry_q_trigger_pa;
        traj_params.entry_heat_trigger_w_m2 = gs.entry_heat_trigger_w_m2;
        traj_params.entry_q_cutoff_pa = gs.entry_q_cutoff_pa;
        traj_params.entry_heat_cutoff_w_m2 = gs.entry_heat_cutoff_w_m2;
        traj_params.entry_max_load_g = gs.entry_max_load_g;
        traj_params.latitude_deg = lat_deg;
        traj_params.coriolis_enabled = coriolis;
        traj_params.planar_coriolis_only = planar_coriolis;
        traj_params.use_wgs84_gravity = gv2.use_wgs84_gravity;
        traj_params.use_srp_iip_feedforward = gv2.use_srp_iip_feedforward;
        traj_params.srp_nominal_eta = gv2.srp_nominal_eta;
        traj_params.use_structural_filter = gv2.use_structural_filter;
        traj_params.use_v60_core_physics = veh.use_v60_core_physics;
        traj_params.use_v65_rk2 = gv2.use_v65_smooth_gnc;
        traj_params.boostback_engines = 3;
        gimbal_model_rad_ = {0.0, 0.0};
        gim_q_head_ = 0;
        gim_q_count_ = 0;
        if (gv2.use_v120_clean_gnc) {
            v12::reset_v12_state(v12_state_, gv2, sc);
        }
    }

    void init(
        const abi::VehicleConfigCpp& veh,
        const atmo::AtmosphereLUTCORE* atmo_ptr,
        const atmo::Wind3DLUTCORE* wind_ptr,
        double lat_deg,
        bool coriolis,
        bool planar_coriolis,
        const abi::SensorConfig3DCpp& sc,
        const abi::Guidance3DSettingsCpp& gs,
        const abi::GncV2ConfigCpp& gv2,
        const std::vector<std::array<double, 6>>& sos_ascent,
        const std::vector<std::array<double, 6>>& sos_booster,
        const std::vector<std::array<double, 2>>& zi_unit_ascent,
        const std::vector<std::array<double, 2>>& zi_unit_booster,
        abi::IMpcSolver* mpc_ptr
    ) noexcept {
        init_zero_heap(
            veh,
            atmo_ptr,
            wind_ptr,
            lat_deg,
            coriolis,
            planar_coriolis,
            sc,
            gs,
            gv2,
            sos_ascent.data(),
            sos_ascent.size(),
            sos_booster.data(),
            sos_booster.size(),
            zi_unit_ascent.data(),
            zi_unit_ascent.size(),
            zi_unit_booster.data(),
            zi_unit_booster.size(),
            mpc_ptr
        );
    }

    [[nodiscard]] abi::ActuatorCommand3DCpp step(const abi::TelemetryPacket3DCpp& pkt) {
        if (gnc_v2.use_v120_clean_gnc) {
            v12::V12Context ctx{
                vehicle, force_params, gnc_v2, settings, sensor_config,
                forecast_atmo, forecast_wind, latitude_deg, coriolis_enabled, planar_coriolis_only,
                traj_params, allocator, estimator, wave_predictor_, native_mpc_,
                inner_csi_200hz_, inner_csi_200hz_ready_, last_diag, v12_state_,
            };
            const abi::ActuatorCommand3DCpp cmd = v12::step_v12_50hz(ctx, pkt);
            phase = v12_state_.phase;
            if (fdir_enabled) {
                fdir.has_eo_time = v12_state_.fdir.has_eo_time;
                fdir.engine_out_detected_time_s = v12_state_.fdir.eo_detected_time_s;
                fdir.has_fj_time = v12_state_.fdir.has_fj_time;
                fdir.fin_jam_detected_time_s = v12_state_.fdir.fj_detected_time_s;
                fdir.has_abort_time = v12_state_.fdir.has_abort_time;
                fdir.abort_triggered_time_s = v12_state_.fdir.abort_triggered_time_s;
                fdir.engine_failed = v12_state_.fdir.engine_failed;
                fdir.fin_jammed = v12_state_.fdir.fin_jammed;
                fdir.mission_mode = v12_state_.fdir.mission_mode;
            }
            return cmd;
        }
        last_diag.last_step_mpc_solved = false;
        last_diag.last_step_mpc_solve_ms = 0.0;
        last_diag.has_mpc_traj = false;
        last_diag.mpc_traj_len = 0;
        has_last_diff_thr_7_ = false;
        inner_state_.valid = false;
        inner_state_.ign_roll_fin_active = false;
        inner_state_.ign_roll_dom_output = false;
        inner_state_.xy_gust_200hz_active = false;
        inner_state_.aero_roll_200hz_active = false;

        if (was_upper_attached_ && !pkt.upper_attached) {
            if (vehicle.use_v60_core_physics) {
                // L15.1: Never teleport MEKF to raw packet pos during GPS blackout/drop
                // or between 5 Hz GPS updates (when has_gps_pos/has_gps_vel are false).
                if (pkt.gps_valid && (!pkt.packet_dropped) && pkt.has_gps_pos && pkt.has_gps_vel) {
                    estimator.reset_for_separation(pkt.gps_pos_enu_m, pkt.gps_vel_enu_m_s, pkt.time_s);
                } else {
                    estimator.reset_for_separation(estimator.p, estimator.v, pkt.time_s);
                }
            } else {
                estimator.reset_for_separation(pkt.pos_enu_m, pkt.vel_enu_m_s, pkt.time_s);
            }
            was_upper_attached_ = false;
            inner_roll_filter_.reset(0.0);
            if (gnc_v2.use_asds_landing && !asds_mode_selected_) {
                asds_mode_selected_ = true;
                if (gnc_v2.asds_auto_select) {
                    if (gnc_v2.use_v65_autonomy_fdir) {
                        // B08: Causal propellant-margin & boostback delta-v commit check
                        bool eo_sep = false;
                        if (fdir_enabled) {
                            for (bool ef : fdir.engine_failed) {
                                if (ef) eo_sep = true;
                            }
                        }
                        const double min_rtls_p =
                            gnc_v2.asds_rtls_min_prop_kg + (eo_sep ? 1'200.0 : 0.0);
                        const double v_h_sep = std::hypot(estimator.v[0], estimator.v[1]);
                        const double r_h_sep = std::hypot(estimator.p[0], estimator.p[1]);
                        const double m_sep = vehicle.booster_dry_mass_kg() +
                                             std::max(pkt.main_propellant_kg, 0.0) +
                                             std::max(pkt.rcs_propellant_kg, 0.0);
                        const double ve_vac = (vehicle.sea_level_isp_s + 22.0) * kG0;
                        const double dv_bb_req = v_h_sep + r_h_sep / 240.0;
                        const double m_bb_est =
                            m_sep * (1.0 - std::exp(-dv_bb_req / std::max(ve_vac, 100.0)));
                        const double m_post_bb = pkt.main_propellant_kg - m_bb_est;
                        if (pkt.main_propellant_kg < min_rtls_p || m_post_bb < 5'200.0) {
                            asds_mode_active_ = true;
                            rtls_to_asds_divert_ = true;
                            if (fdir_enabled &&
                                fdir.mission_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
                                fdir.mission_mode = abi::MissionModeId::Asds;
                            }
                        } else {
                            asds_mode_active_ = false;
                        }
                    } else {
                        asds_mode_active_ = (pkt.main_propellant_kg < gnc_v2.asds_rtls_min_prop_kg);
                    }
                } else {
                    asds_mode_active_ = true;
                }
            }
        }

        abi::EstimatedState3DCpp est = estimator.observe(pkt);

        if (gnc_v2.use_asds_landing && pkt.deck_datalink_valid && (!pkt.packet_dropped)) {
            wave_predictor_.observe(
                pkt.deck_datalink_time_s,
                pkt.deck_pos_enu_m,
                pkt.deck_vel_enu_m_s,
                pkt.deck_quat_wxyz,
                pkt.deck_omega_world_rad_s
            );
            has_last_deck_om_ = true;
            last_deck_om_t_s_ = pkt.deck_datalink_time_s;
            last_deck_om_w_ = pkt.deck_omega_world_rad_s;
            last_deck_pos_enu_ = pkt.deck_pos_enu_m;
            last_deck_vel_enu_ = pkt.deck_vel_enu_m_s;
        }

        if (fdir_enabled) {
            const double mass_f = nominal_mass(est);
            const double rho_f = forecast_atmo->at(est.pos_enu_m[2])[2];
            const Vec3 v_air_f = air_vel(est);
            const double q_f = 0.5 * rho_f * v3_dot(v_air_f, v_air_f);
            fdir_status_ = fdir.update(
                pkt,
                q_f,
                est.vel_enu_m_s,
                est.pos_enu_m,
                est.accel_bias_world_m_s2,
                est.torque_bias_body_nm,
                mass_f,
                &est.omega_body_rad_s
            );
            has_fdir_status_ = true;
            if (vehicle.use_v60_core_physics && gnc_v2.use_asds_landing &&
                fdir.mission_mode == abi::MissionModeId::Asds) {
                asds_mode_active_ = true;
                asds_mode_selected_ = true;
                if (gnc_v2.use_v65_autonomy_fdir && gnc_v2.asds_auto_select) {
                    rtls_to_asds_divert_ = true;
                }
            }

            int eo_cnt = 0;
            for (bool b : fdir.engine_failed) {
                if (b) ++eo_cnt;
            }
            if (eo_cnt > prev_eo_count_) {
                estimator.reset_torque_bias_on_reconfig(est.upper_attached, false);
                est.torque_bias_body_nm[0] = 0.0;
                est.torque_bias_body_nm[1] = 0.0;
                prev_eo_count_ = eo_cnt;
            }
            int fj_cnt = 0;
            for (bool b : fdir.fin_jammed) {
                if (b) ++fj_cnt;
            }
            if (vehicle.use_v60_core_physics) {
                if (fj_cnt > prev_fj_count_) {
                    // L10.2: Reset roll DOB once without freezing pitch/yaw DOB!
                    estimator.reset_torque_bias_on_reconfig(est.upper_attached, true);
                    est.torque_bias_body_nm[2] = 0.0;
                    prev_fj_count_ = fj_cnt;
                } else if (fj_cnt > 0 && fdir.has_fj_time &&
                           (est.time_s - fdir.fin_jam_detected_time_s) <= 0.75) {
                    const double damp_r = std::exp(-settings.control_dt_s / 0.15);
                    estimator.damp_roll_torque_bias(damp_r);
                    est.torque_bias_body_nm[2] *= damp_r;
                }
            } else if (fj_cnt > prev_fj_count_ ||
                       (fj_cnt > 0 && fdir.has_fj_time &&
                        (est.time_s - fdir.fin_jam_detected_time_s) <= 0.75)) {
                estimator.reset_torque_bias_on_reconfig(est.upper_attached, true);
                est.torque_bias_body_nm[2] = 0.0;
                prev_fj_count_ = fj_cnt;
            }
        }

        auto finish = [&](abi::ActuatorCommand3DCpp cmd_out) noexcept {
            if (gnc_v2.use_v65_allocator && has_last_diff_thr_7_ && (!cmd_out.has_engine_throttles_7) &&
                cmd_out.throttle_cmd > 1e-3) {
                cmd_out.has_engine_throttles_7 = true;
                cmd_out.engine_throttles_7 = last_diff_thr_7_;
            }
            last_diag.inner_loop_ticks = inner_loop_ticks_;
            last_diag.native_mpc_used = gnc_v2.use_native_cpp_mpc && (mpc_total_valid_solves > 0);
            last_diag.sensor_health_mask = estimator.sensor_health_mask_;
            last_diag.rtls_to_asds_divert = rtls_to_asds_divert_;
            last_diag.wave_off_divert = wave_off_divert_;
            last_diag.has_wave_off_time = has_wave_off_time_;
            last_diag.wave_off_time_s = wave_off_time_s_;
            estimator.record_command(est.time_s, cmd_out);
            if (fdir_enabled) {
                fdir.record_command(cmd_out);
            }
            if (gnc_v2.use_structural_filter) {
                if (est.fin_extension < 0.05) {
                    fin_model_rad_ = {0.0, 0.0, 0.0, 0.0};
                    fin_q_head_ = 0;
                    fin_q_count_ = 0;
                } else {
                    if (fin_q_count_ < kFinQueueCap) {
                        fin_cmd_queue_[(fin_q_head_ + fin_q_count_) % kFinQueueCap] =
                            cmd_out.fin_deflection_rad;
                        ++fin_q_count_;
                    } else {
                        fin_cmd_queue_[fin_q_head_] = cmd_out.fin_deflection_rad;
                        fin_q_head_ = (fin_q_head_ + 1) % kFinQueueCap;
                    }
                    Vec4 u_exec{0.0, 0.0, 0.0, 0.0};
                    if (static_cast<int>(fin_q_count_) > sensor_config.action_delay_steps) {
                        u_exec = fin_cmd_queue_[fin_q_head_];
                        fin_q_head_ = (fin_q_head_ + 1) % kFinQueueCap;
                        --fin_q_count_;
                    }
                    const double dt_f = settings.control_dt_s;
                    const double f_tau = vehicle.fin_actuator_tau_s;
                    const double f_rate = deg2rad(vehicle.fin_deflection_rate_deg_s);
                    const double f_lim = deg2rad(vehicle.fin_deflection_limit_deg);
                    bool any_jam = false;
                    if (fdir_enabled) {
                        for (bool b : fdir.fin_jammed) {
                            if (b) any_jam = true;
                        }
                    }
                    if (any_jam) {
                        const double dt_sub = 0.5 * dt_f;
                        const double a_sub = 1.0 - std::exp(-dt_sub / f_tau);
                        const double max_sub = f_rate * dt_sub;
                        for (std::size_t j = 0; j < 4; ++j) {
                            double v_m = fin_model_rad_[j];
                            for (int sub = 0; sub < 2; ++sub) {
                                const double df =
                                    clamp_val((u_exec[j] - v_m) * a_sub, -max_sub, max_sub);
                                v_m = clamp_val(v_m + df, -f_lim, f_lim);
                            }
                            fin_model_rad_[j] = v_m;
                        }
                    } else {
                        const double a_f = 1.0 - std::exp(-dt_f / f_tau);
                        const double max_df = f_rate * dt_f;
                        for (std::size_t j = 0; j < 4; ++j) {
                            const double df =
                                clamp_val((u_exec[j] - fin_model_rad_[j]) * a_f, -max_df, max_df);
                            fin_model_rad_[j] = clamp_val(fin_model_rad_[j] + df, -f_lim, f_lim);
                        }
                    }
                }
            }
            if (gnc_v2.use_v82_zerohover_glide &&
                (asds_mode_active_ ||
                 (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0))) {
                if (gim_q_count_ < kGimQueueCap) {
                    gimbal_cmd_queue_[(gim_q_head_ + gim_q_count_) % kGimQueueCap] = cmd_out.gimbal_rad;
                    ++gim_q_count_;
                } else {
                    gimbal_cmd_queue_[gim_q_head_] = cmd_out.gimbal_rad;
                    gim_q_head_ = (gim_q_head_ + 1) % kGimQueueCap;
                }
                Vec2 g_exec{0.0, 0.0};
                if (static_cast<int>(gim_q_count_) > sensor_config.action_delay_steps) {
                    g_exec = gimbal_cmd_queue_[gim_q_head_];
                    gim_q_head_ = (gim_q_head_ + 1) % kGimQueueCap;
                    --gim_q_count_;
                }
                const double dt_g = 0.5 * settings.control_dt_s;
                const double a_g = 1.0 - std::exp(-dt_g / std::max(vehicle.gimbal_tau_s, 1e-4));
                const double max_dg = deg2rad(vehicle.gimbal_rate_deg_s) * dt_g;
                const double g_lim_m = deg2rad(vehicle.gimbal_limit_deg);
                for (int sub = 0; sub < 2; ++sub) {
                    for (std::size_t j = 0; j < 2; ++j) {
                        const double dg = clamp_val((g_exec[j] - gimbal_model_rad_[j]) * a_g, -max_dg, max_dg);
                        gimbal_model_rad_[j] = clamp_val(gimbal_model_rad_[j] + dg, -g_lim_m, g_lim_m);
                    }
                    const double gm_n = std::hypot(gimbal_model_rad_[0], gimbal_model_rad_[1]);
                    if (gm_n > g_lim_m && gm_n > 1e-12) {
                        gimbal_model_rad_[0] *= g_lim_m / gm_n;
                        gimbal_model_rad_[1] *= g_lim_m / gm_n;
                    }
                }
            }
            return cmd_out;
        };

        const abi::MissionModeId m_mode = effective_mission_mode();
        const abi::FdirStateId f_state =
            has_fdir_status_ ? fdir_status_.fdir_state : abi::FdirStateId::Nominal;

        // Phase 8: Touchdown Settle
        if (est.touchdown_detected) {
            phase = abi::PhaseId::TouchdownSettle;
            if (!has_td_started_) {
                has_td_started_ = true;
                td_started_s_ = est.time_s;
            }
            Vec3 td_rcs{0.0, 0.0, 0.0};
            const double dt_td = est.time_s - td_started_s_;
            const bool v90_td_settle =
                vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0;
            const double td_rcs_dur =
                asds_mode_active_
                    ? (v90_td_settle ? 5.20 : 4.98)
                    : (v90_td_settle ? 5.20 : (vehicle.rcs_proportional_mode ? 2.60 : 3.50));
            if (gnc_v2.use_online_mpc && dt_td <= td_rcs_dur && est.rcs_propellant_kg > 0.0) {
                const double fade_end =
                    asds_mode_active_
                        ? (1.0 - smoothstep((dt_td - (td_rcs_dur - 0.08)) / 0.08))
                        : (1.0 - smoothstep((dt_td - (td_rcs_dur - 0.25)) / 0.25));
                const double ramp_freeze = smoothstep((dt_td - 1.85) / 0.55);
                double om_rel_x = est.omega_body_rad_s[0];
                double om_rel_y = est.omega_body_rad_s[1];
                double err_att_x = 0.0;
                double err_att_y = 0.0;
                double tilt_td_deg = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
                if (asds_mode_active_) {
                    const DeckPredictionCpp pred_td = current_deck_pred(est.time_s);
                    const Mat3 r_wb_td = coords::quat_to_rotmat(est.quat_wxyz);
                    const Vec3 om_deck_b = m3_tmul_v3(r_wb_td, pred_td.omega_world_rad_s);
                    om_rel_x -= om_deck_b[0];
                    om_rel_y -= om_deck_b[1];
                    const Vec4 q_deck_n = coords::pointing_dir_to_quat_wxyz(pred_td.normal_enu);
                    Vec4 dq_td = coords::quat_multiply_wxyz(
                        coords::quat_conjugate_wxyz(est.quat_wxyz), q_deck_n
                    );
                    if (dq_td[0] < 0.0) {
                        dq_td = {-dq_td[0], -dq_td[1], -dq_td[2], -dq_td[3]};
                    }
                    err_att_x = 2.0 * dq_td[1];
                    err_att_y = 2.0 * dq_td[2];
                    tilt_td_deg = rad2deg(
                        2.0 * std::atan2(std::hypot(dq_td[1], dq_td[2]), std::abs(dq_td[0]))
                    );
                } else if (v90_td_settle) {
                    // Roll-invariant upright tilt error in body frame: z_body x (R_wb^T * z_world)
                    const Mat3 r_wb_td = coords::quat_to_rotmat(est.quat_wxyz);
                    err_att_x = -r_wb_td[7];
                    err_att_y = r_wb_td[6];
                }
                const double om_xy_deg_s = rad2deg(std::hypot(om_rel_x, om_rel_y));
                const double w_guard = std::max({
                    ramp_freeze,
                    smoothstep((om_xy_deg_s - 0.85) / 0.75),
                    smoothstep((tilt_td_deg - 3.30) / 0.70),
                });
                const double k_td_damp =
                    (v90_td_settle ? (1'150'000.0 + 1'550'000.0 * w_guard)
                                   : (850'000.0 + 1'350'000.0 * w_guard)) *
                    fade_end;
                const double k_td_att =
                    asds_mode_active_
                        ? (550'000.0 * fade_end)
                        : (v90_td_settle ? (450'000.0 * fade_end) : 0.0);
                const double td_cap_xy =
                    v90_td_settle
                        ? vehicle.eff_rcs_xy_max()
                        : (vehicle.use_v50_full_thermo_tvc
                               ? std::min(38'000.0, vehicle.rcs_torque_limit_nm)
                               : std::min(45'000.0 + 50'000.0 * w_guard, vehicle.rcs_torque_limit_nm));
                const double td_lim = td_cap_xy * fade_end;
                td_rcs = {
                    clamp_val(-k_td_damp * om_rel_x + k_td_att * err_att_x, -td_lim, td_lim),
                    clamp_val(-k_td_damp * om_rel_y + k_td_att * err_att_y, -td_lim, td_lim),
                    0.0,
                };
            }
            abi::ActuatorCommand3DCpp cmd{};
            cmd.rcs_torque_nm = td_rcs;
            cmd.deploy_fins = true;
            cmd.deploy_gear = !gnc_v2.use_chopstick_catch;
            cmd.phase = abi::PhaseId::TouchdownSettle;
            cmd.mission_mode = m_mode;
            cmd.fdir_state = f_state;

            const bool mpc_used =
            (gnc_v2.use_online_mpc || gnc_v2.use_native_cpp_mpc) && mpc_total_valid_solves > 0;
            last_diag.phase = abi::PhaseId::TouchdownSettle;
            last_diag.roll_deg = rad2deg(coords::roll_angle_rad(est.quat_wxyz));
            last_diag.socp_solver_used = mpc_used || (has_socp_solution && socp_solution.feasible);
            last_diag.socp_solve_ms =
                mpc_used ? mpc_max_solve_ms : (has_socp_solution ? socp_solution.solve_ms : 0.0);
            last_diag.mpc_solves = mpc_total_solves;
            last_diag.mpc_valid_solves = mpc_total_valid_solves;
            last_diag.mpc_converged_solves = mpc_total_converged_solves;
            last_diag.mpc_max_iter = mpc_max_iterations;
            return finish(cmd);
        }

        // Phase 1: Hold-Down Health Check / Pad Abort & Powered Ascent
        if (est.upper_attached) {
            phase = abi::PhaseId::Ascent;
            if (gnc_v2.use_hold_down_sequencer) {
                if (pad_abort_latched_ || pkt.hold_down_clamped) {
                    if ((!pad_abort_latched_) && pkt.has_chamber_p_7 &&
                        est.time_s >= 0.65 && est.time_s < gnc_v2.hold_down_duration_s - 0.02) {
                        bool any_low_pc = false;
                        for (int i = 0; i < 7; ++i) {
                            if (pkt.engine_chamber_pressure_ratio_7[i] < 0.72) {
                                any_low_pc = true;
                            }
                        }
                        if (any_low_pc) {
                            ++hold_down_anom_count_;
                            if (hold_down_anom_count_ >= 3) {
                                pad_abort_latched_ = true;
                            }
                        } else {
                            hold_down_anom_count_ = 0;
                        }
                    }
                    abi::ActuatorCommand3DCpp hd_cmd{};
                    hd_cmd.phase = abi::PhaseId::Ascent;
                    hd_cmd.mission_mode = m_mode;
                    hd_cmd.fdir_state = f_state;
                    if (pad_abort_latched_) {
                        hd_cmd.throttle_cmd = 0.0;
                        hd_cmd.active_engines = 0;
                        hd_cmd.release_hold_down = false;
                        hd_cmd.pad_abort_commanded = true;
                    } else {
                        hd_cmd.throttle_cmd =
                            gnc_v2.use_v65_smooth_gnc
                                ? (0.35 + 0.65 * smoothstep(est.time_s / 0.40))
                                : 1.0;
                        hd_cmd.active_engines = 7;
                        hd_cmd.has_engine_mask_7 = true;
                        hd_cmd.engine_mask_7 = {true, true, true, true, true, true, true};
                        hd_cmd.release_hold_down =
                            (est.time_s >= gnc_v2.hold_down_duration_s - 0.01);
                        hd_cmd.pad_abort_commanded = false;
                    }
                    last_diag.phase = abi::PhaseId::Ascent;
                    last_diag.roll_deg = rad2deg(coords::roll_angle_rad(est.quat_wxyz));
                    return finish(hd_cmd);
                }
                if (!has_liftoff_time_) {
                    has_liftoff_time_ = true;
                    liftoff_time_s_ = est.time_s;
                }
            }
            return finish(ascent_guidance(est));
        }

        const auto& s = settings;
        const double mass = nominal_mass(est);
        const auto mp = mass_props(mass, est.gear_extension, false, est.rcs_propellant_kg);
        const double cg = mp.cg_station_m;
        const double z_surf = asds_mode_active_ ? current_deck_pred(est.time_s).pos_enu_m[2] : 0.0;
        const double h = foot_height_m(est, cg) - z_surf;
        const Mat3 r_wb = coords::quat_to_rotmat(est.quat_wxyz);
        const auto ba_now = forces::compute_body_aero_3d(
            est.pos_enu_m[2],
            est.vel_enu_m_s,
            r_wb,
            est.omega_body_rad_s,
            cg,
            *forecast_atmo,
            *forecast_wind,
            est.time_s,
            force_params,
            1.0,
            false,
            {0.0, 0.0, 0.0},
            1.0,
            0.0,
            {0.0, 0.0, 0.0}
        );
        const double q_pa = ba_now.q_pa;
        if (gnc_v2.use_ullage_sequencer) {
            if (est.engine_throttle < 0.02 && q_pa < 250.0 && (!est.on_pad)) {
                fsw_zero_g_coast_s_ += s.control_dt_s;
            } else if (est.engine_throttle >= 0.05 || q_pa >= 350.0) {
                fsw_zero_g_coast_s_ = 0.0;
            }
        }

        if (phase == abi::PhaseId::Ascent) {
            phase = abi::PhaseId::Flip;
            if (!has_sep_detected_time_) {
                has_sep_detected_time_ = true;
                sep_detected_time_s_ = est.time_s;
            }
        }

        // Phase 2: Low-q 3-Axis RCS Flip
        if (phase == abi::PhaseId::Flip) {
            if (m_mode == abi::MissionModeId::DownrangeSplashdownAbort) {
                phase = abi::PhaseId::Coast;
            } else {
                if (!has_flip_started) {
                    const double sep_el =
                        has_sep_detected_time_ ? (est.time_s - sep_detected_time_s_) : 0.0;
                    const bool in_sep_calm = vehicle.use_v60_core_physics && (sep_el < 0.50);
                    const bool hold_for_sep_clear =
                        vehicle.use_v60_core_physics
                            ? (sep_el < 1.25)
                            : (vehicle.use_v43_hoverslam_sep && (sep_el < 1.0));
                    const double eff_flip_max_q =
                        (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0)
                            ? ((est.vel_enu_m_s[2] > 0.0) ? (asds_mode_active_ ? 240.0 : 800.0)
                                                          : 800.0)
                            : (vehicle.use_v43_hoverslam_sep ? 800.0 : s.flip_max_q_pa);
                    if (hold_for_sep_clear || q_pa > eff_flip_max_q) {
                        const Vec3 v_air = air_vel(est);
                        const Vec3 d_hold =
                            (est.vel_enu_m_s[2] > 0.0) ? v_air : retro_dir(v_air, 260.0);
                        const Vec4 q_des =
                            in_sep_calm
                                ? est.quat_wxyz
                                : (vehicle.use_v60_core_physics
                                       ? coords::pointing_dir_to_quat_az_wxyz(
                                             d_hold, gnc_v2.launch_azimuth_deg
                                         )
                                       : coords::pointing_dir_to_quat_wxyz(d_hold));
                        AttAllocOpts opts_sep{};
                        if (in_sep_calm) {
                            // L6.5: 0.5 s post-sep low-torque pure rate damping (kp=0) while S2 clears
                            opts_sep.has_accel_limit = true;
                            opts_sep.accel_limit_deg_s2 = 1.0;
                            opts_sep.accel_guard_deg_s2 = 1.2;
                            opts_sep.high_q_guard = false;
                            opts_sep.roll_rate_damp_only = true;
                        } else if (vehicle.use_v60_core_physics && hold_for_sep_clear) {
                            opts_sep.has_accel_limit = true;
                            opts_sep.accel_limit_deg_s2 = 1.5;
                            opts_sep.accel_guard_deg_s2 = 1.8;
                            opts_sep.high_q_guard = false;
                            opts_sep.roll_rate_damp_only =
                                (vehicle.rcs_proportional_mode &&
                                 vehicle.ascent_slender_lift_slope > 0.0)
                                    ? (q_pa < 200.0)
                                    : true;
                        } else if (vehicle.rcs_proportional_mode &&
                                   vehicle.ascent_slender_lift_slope > 0.0) {
                            // v9.0 low-q climb hold: stay prograde with active roll control until q <= 240 Pa
                            opts_sep.has_accel_limit = true;
                            opts_sep.accel_limit_deg_s2 = 2.0;
                            opts_sep.accel_guard_deg_s2 = 2.6;
                            opts_sep.high_q_guard = false;
                            opts_sep.roll_rate_damp_only = false;
                        }
                        const auto att = attitude_allocate_3d(est, q_des, 0.0, opts_sep);
                        abi::ActuatorCommand3DCpp cmd{};
                        cmd.gimbal_rad = att.gimbal_rad;
                        cmd.rcs_torque_nm = att.rcs_torque_body_nm;
                        cmd.fin_deflection_rad = att.fin_deflection_rad;
                        cmd.phase = abi::PhaseId::Flip;
                        cmd.mission_mode = m_mode;
                        cmd.fdir_state = f_state;
                        return finish(cmd);
                    }
                    has_flip_started = true;
                    flip_started_s = est.time_s;
                    plan_boostback_3d(est);
                    if (asds_mode_active_ && boost_end_s <= est.time_s + 0.15) {
                        phase = abi::PhaseId::Coast;
                    }
                }

                if (phase == abi::PhaseId::Flip) {
                    const bool use_mer_flip =
                        (!vehicle.use_v60_core_physics) &&
                        (asds_mode_active_ || (std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 1.0));
                    const double b_xy_sq =
                        boost_dir_xy[0] * boost_dir_xy[0] + boost_dir_xy[1] * boost_dir_xy[1];
                    const double b_z = (use_mer_flip && b_xy_sq < 0.999999)
                                           ? std::sqrt(std::max(0.0, 1.0 - b_xy_sq))
                                           : 0.0;
                    const Vec3 flip_dir{boost_dir_xy[0], boost_dir_xy[1], b_z};
                    const Vec4 q_target =
                        vehicle.use_v60_core_physics
                            ? coords::pointing_dir_to_quat_az_wxyz(
                                  flip_dir, gnc_v2.launch_azimuth_deg
                              )
                            : coords::pointing_dir_to_quat_wxyz(flip_dir);
                    double err_ang_deg = 0.0;
                    if (vehicle.use_v60_core_physics) {
                        // L7.1: 2-axis pointing error angle (axisymmetric space flip)
                        const Mat3 r_fl = coords::quat_to_rotmat(est.quat_wxyz);
                        const double fn_fl = std::max(norm3(flip_dir), 1e-12);
                        const double c_fl = clamp_val(
                            (r_fl[2] * flip_dir[0] + r_fl[5] * flip_dir[1] + r_fl[8] * flip_dir[2]) /
                                fn_fl,
                            -1.0,
                            1.0
                        );
                        err_ang_deg = rad2deg(std::acos(c_fl));
                    } else {
                        const Vec4 q_err = coords::quat_multiply_wxyz(
                            coords::quat_conjugate_wxyz(est.quat_wxyz), q_target
                        );
                        err_ang_deg = rad2deg(
                            2.0 * std::atan2(
                                      std::sqrt(
                                          q_err[1] * q_err[1] + q_err[2] * q_err[2] +
                                          q_err[3] * q_err[3]
                                      ),
                                      std::abs(q_err[0])
                                  )
                        );
                    }
                    const double om_mag_deg = rad2deg(norm3(est.omega_body_rad_s));
                    const double flip_el = est.time_s - flip_started_s;
                    if ((err_ang_deg < 2.0 && om_mag_deg < 1.0) ||
                        (use_mer_flip && flip_el > 28.0 && err_ang_deg < 6.0 && om_mag_deg < 2.0)) {
                        if (asds_mode_active_) {
                            plan_boostback_3d(est);
                            if (boost_end_s <=
                                est.time_s +
                                    ((vehicle.rcs_proportional_mode && flip_el > 23.0) ? 1.10
                                                                                       : 0.15)) {
                                phase = abi::PhaseId::Coast;
                            } else {
                                const double b_sq2 = boost_dir_xy[0] * boost_dir_xy[0] +
                                                     boost_dir_xy[1] * boost_dir_xy[1];
                                const double b_z2 =
                                    ((!vehicle.use_v60_core_physics) && b_sq2 < 0.999999)
                                        ? std::sqrt(std::max(0.0, 1.0 - b_sq2))
                                        : 0.0;
                                double chk_deg = 0.0;
                                if (vehicle.use_v60_core_physics) {
                                    const Mat3 r_chk = coords::quat_to_rotmat(est.quat_wxyz);
                                    const Vec3 fd2{boost_dir_xy[0], boost_dir_xy[1], b_z2};
                                    const double fn2 = std::max(norm3(fd2), 1e-12);
                                    const double c2 = clamp_val(
                                        (r_chk[2] * fd2[0] + r_chk[5] * fd2[1] + r_chk[8] * fd2[2]) /
                                            fn2,
                                        -1.0,
                                        1.0
                                    );
                                    chk_deg = rad2deg(std::acos(c2));
                                } else {
                                    const Vec4 q_chk = coords::pointing_dir_to_quat_wxyz(
                                        {boost_dir_xy[0], boost_dir_xy[1], b_z2}
                                    );
                                    const Vec4 qe_chk = coords::quat_multiply_wxyz(
                                        coords::quat_conjugate_wxyz(est.quat_wxyz), q_chk
                                    );
                                    chk_deg = rad2deg(
                                        2.0 * std::atan2(
                                                  std::sqrt(
                                                      qe_chk[1] * qe_chk[1] +
                                                      qe_chk[2] * qe_chk[2] +
                                                      qe_chk[3] * qe_chk[3]
                                                  ),
                                                  std::abs(qe_chk[0])
                                              )
                                    );
                                }
                                if (chk_deg < 2.5 || flip_el > 22.0) {
                                    phase = abi::PhaseId::Boostback;
                                    has_boost_started = true;
                                    boost_started_s = est.time_s;
                                    if (gnc_v2.use_ullage_sequencer && fsw_zero_g_coast_s_ > 1.5) {
                                        ullage_remaining_s_ =
                                            (gnc_v2.use_v82_zerohover_glide && chk_deg >= 2.5) ? 3.00 : 0.85;
                                        fsw_zero_g_coast_s_ = 0.0;
                                    }
                                }
                            }
                        } else {
                            phase = abi::PhaseId::Boostback;
                            has_boost_started = true;
                            boost_started_s = est.time_s;
                            plan_boostback_3d(est);
                            if (gnc_v2.use_ullage_sequencer && fsw_zero_g_coast_s_ > 1.5) {
                                ullage_remaining_s_ = 0.85;
                                fsw_zero_g_coast_s_ = 0.0;
                            }
                        }
                    }
                    if (phase == abi::PhaseId::Flip) {
                        const double b_sq3 = boost_dir_xy[0] * boost_dir_xy[0] +
                                             boost_dir_xy[1] * boost_dir_xy[1];
                        const double b_z3 = (use_mer_flip && b_sq3 < 0.999999)
                                                ? std::sqrt(std::max(0.0, 1.0 - b_sq3))
                                                : 0.0;
                        const Vec3 cmd_dir =
                            use_mer_flip
                                ? zero_roll_carrot_dir(
                                      est.quat_wxyz,
                                      {boost_dir_xy[0], boost_dir_xy[1], b_z3},
                                      deg2rad(16.0)
                                  )
                                : flip_dir;
                        const Vec4 q_des =
                            vehicle.use_v60_core_physics
                                ? coords::pointing_dir_to_quat_az_wxyz(
                                      cmd_dir, gnc_v2.launch_azimuth_deg
                                  )
                                : coords::pointing_dir_to_quat_wxyz(cmd_dir);
                        AttAllocOpts opts{};
                        opts.has_rate_limit = true;
                        opts.rate_limit_deg_s = s.flip_rate_limit_deg_s;
                        opts.has_accel_limit = true;
                        double flip_acc_rtls = 2.40;
                        if (vehicle.rcs_proportional_mode && (!asds_mode_active_) && q_pa > 120.0) {
                            const double w_hiq_fl = smoothstep((q_pa - 120.0) / 140.0);
                            flip_acc_rtls = 2.40 - 0.90 * w_hiq_fl;
                        }
                        opts.accel_limit_deg_s2 =
                            (gnc_v2.use_v70_ground_vortex_ff && (!asds_mode_active_))
                                ? flip_acc_rtls
                                : s.flip_accel_limit_deg_s2;
                        opts.high_q_guard = false;
                        if (vehicle.use_v60_core_physics) {
                            opts.roll_rate_damp_only = true;
                        }
                        if (gnc_v2.use_v70_ground_vortex_ff) {
                            opts.has_roll_accel_limit = true;
                            opts.roll_accel_limit_deg_s2 = 0.65;
                        }
                        if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                            forecast_wind != nullptr && q_pa >= 180.0) {
                            const Vec3 w_fc0_fl = forecast_wind->at(10.0, est.time_s);
                            const Vec3 w_fc10_fl = forecast_wind->at(10'000.0, est.time_s);
                            const double w_fc0_fl_mag = std::hypot(w_fc0_fl[0], w_fc0_fl[1]);
                            const double w_fc10_fl_mag = std::hypot(w_fc10_fl[0], w_fc10_fl[1]);
                            const double w_hw_env_flip = std::max(
                                smoothstep((w_fc0_fl_mag - 11.1) / 1.2),
                                smoothstep((w_fc10_fl_mag - 21.6) / 0.75) *
                                    smoothstep((w_fc0_fl_mag - 6.0) / 1.5)
                            );
                            if (w_hw_env_flip > 1e-6) {
                                opts.roll_rate_damp_only = false;
                                opts.has_roll_rate_limit = true;
                                opts.roll_rate_limit_deg_s = 6.0;
                                opts.has_roll_accel_limit = true;
                                opts.roll_accel_limit_deg_s2 = 1.6;
                            }
                        }
                        if (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                            (!asds_mode_active_) && q_pa >= 180.0) {
                            opts.roll_rate_damp_only = false;
                            opts.has_roll_rate_limit = true;
                            opts.roll_rate_limit_deg_s = 6.5;
                            opts.has_roll_accel_limit = true;
                            opts.roll_accel_limit_deg_s2 = 2.0;
                        }
                        if (use_mer_flip) {
                            const double mer_gain = meridian_roll_gain(est.quat_wxyz);
                            opts.rate_limit_deg_s =
                                std::min(s.flip_rate_limit_deg_s, 3.4 / std::max(0.35, mer_gain));
                            opts.has_roll_rate_limit = true;
                            opts.roll_rate_limit_deg_s = 6.5;
                            opts.target_omega_body_rad_s = {
                                0.0, 0.0, meridian_roll_rate_ff(est.quat_wxyz, est.omega_body_rad_s)
                            };
                        }
                        if (vehicle.rcs_proportional_mode && (!asds_mode_active_) && q_pa > 200.0) {
                            const double om_xy_fl =
                                std::hypot(est.omega_body_rad_s[0], est.omega_body_rad_s[1]);
                            const double tb_xy_fl =
                                std::hypot(est.torque_bias_body_nm[0], est.torque_bias_body_nm[1]);
                            if (om_xy_fl > deg2rad(11.3) || tb_xy_fl > 18'000.0) {
                                // v9.0 high-q RTLS Flip: engage XY momentum DOB when unmodeled
                                // hot-day/dispersion aero pitch-up torque overpowers rate control.
                                opts.use_xy_torque_bias = true;
                            }
                        }
                        const auto att = attitude_allocate_3d(est, q_des, 0.0, opts);
                        abi::ActuatorCommand3DCpp cmd{};
                        cmd.gimbal_rad = att.gimbal_rad;
                        cmd.rcs_torque_nm = att.rcs_torque_body_nm;
                        cmd.fin_deflection_rad = att.fin_deflection_rad;
                        cmd.phase = abi::PhaseId::Flip;
                        cmd.mission_mode = m_mode;
                        cmd.fdir_state = f_state;
                        last_diag.phase = abi::PhaseId::Flip;
                        last_diag.roll_deg = rad2deg(coords::roll_angle_rad(est.quat_wxyz));
                        return finish(cmd);
                    }
                }
            }
        }

        // Phase 3: 3-Engine 3D Boostback Burn
        if (phase == abi::PhaseId::Boostback) {
            if (est.time_s >= boost_end_s - 1e-8) {
                phase = abi::PhaseId::Coast;
            } else {
                if (est.time_s >= next_replan_s && boost_end_s - est.time_s > 0.15) {
                    plan_boostback_3d(est);
                }
                if (est.time_s >= boost_end_s - 1e-8) {
                    phase = abi::PhaseId::Coast;
                } else {
                    if (gnc_v2.use_v65_smooth_gnc && has_boost_dir_target_) {
                        // B06: 50 Hz slew-rate filter on boostback direction (max 18 deg/s)
                        const double bn0 = std::max(std::hypot(boost_dir_xy[0], boost_dir_xy[1]), 1e-9);
                        const double bt0 = std::max(
                            std::hypot(boost_dir_target_xy_[0], boost_dir_target_xy_[1]), 1e-9
                        );
                        const Vec2 bu{boost_dir_xy[0] / bn0, boost_dir_xy[1] / bn0};
                        const Vec2 bt{boost_dir_target_xy_[0] / bt0, boost_dir_target_xy_[1] / bt0};
                        const double dot_s = clamp_val(bu[0] * bt[0] + bu[1] * bt[1], -1.0, 1.0);
                        const double cross_s = bu[0] * bt[1] - bu[1] * bt[0];
                        const double max_step = deg2rad(18.0) * s.control_dt_s;
                        const double da_s = clamp_val(std::atan2(cross_s, dot_s), -max_step, max_step);
                        const double cs = std::cos(da_s), ss = std::sin(da_s);
                        const double nx = cs * bu[0] - ss * bu[1];
                        const double ny = ss * bu[0] + cs * bu[1];
                        const double nn = std::max(std::hypot(nx, ny), 1e-9);
                        boost_dir_xy = {nx / nn, ny / nn};
                    }
                    const bool use_mer_bb =
                        (!vehicle.use_v60_core_physics) &&
                        (asds_mode_active_ || (std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 1.0));
                    const double b_sq_bb =
                        boost_dir_xy[0] * boost_dir_xy[0] + boost_dir_xy[1] * boost_dir_xy[1];
                    const double b_z_bb = (use_mer_bb && b_sq_bb < 0.999999)
                                              ? std::sqrt(std::max(0.0, 1.0 - b_sq_bb))
                                              : 0.0;
                    const Vec4 q_des =
                        vehicle.use_v60_core_physics
                            ? coords::pointing_dir_to_quat_az_wxyz(
                                  {boost_dir_xy[0], boost_dir_xy[1], b_z_bb},
                                  gnc_v2.launch_azimuth_deg
                              )
                            : coords::pointing_dir_to_quat_wxyz(
                                  {boost_dir_xy[0], boost_dir_xy[1], b_z_bb}
                              );
                    const double p_pa = forecast_atmo->at(est.pos_enu_m[2])[1];
                    const double full_t = engine_thrust_n(1.0, p_pa);
                    const double min_m = std::max(
                        vehicle.booster_dry_mass_kg() - 1'000.0,
                        mass - 0.01 * vehicle.launch_mass_kg()
                    );
                    const double max_bb_t = s.boostback_max_load_g * kG0 * min_m / 1.03;
                    bool has_bb_mask = false;
                    std::array<bool, 7> bb_mask_7{};
                    int bb_eng = 3;
                    if (fdir_enabled) {
                        const auto [m_bb, c_bb] = fdir.select_3eng_mask();
                        bb_mask_7 = m_bb;
                        bb_eng = c_bb;
                        has_bb_mask = true;
                    }
                    const bool bb_ullage =
                        gnc_v2.use_ullage_sequencer && ullage_remaining_s_ > 1e-6;
                    double throttle = 0.0;
                    double ullage_n = 0.0;
                    if (bb_ullage) {
                        throttle = 0.0;
                        bb_eng = 0;
                        has_bb_mask = false;
                        ullage_n = 3'600.0;
                        boost_end_s += s.control_dt_s;
                        boost_started_s += s.control_dt_s;
                        ullage_remaining_s_ = std::max(0.0, ullage_remaining_s_ - s.control_dt_s);
                    } else {
                        const double lo3 = vehicle.throttle_bounds(bb_eng).first;
                        const double bb_el =
                            est.time_s - (has_boost_started ? boost_started_s : est.time_s);
                        const double bb_ramp_dur =
                            (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_)) ? 3.0
                                                                                         : 2.0;
                        const double ramp = smoothstep((bb_el - 0.15) / bb_ramp_dur);
                        double eo_bb_spool = 1.0;
                        if (vehicle.rcs_proportional_mode && fdir_enabled && fdir.has_eo_time) {
                            const double dt_eo_bb = est.time_s - fdir.engine_out_detected_time_s;
                            if (dt_eo_bb >= 0.0 && dt_eo_bb < 0.80) {
                                eo_bb_spool = smoothstep((dt_eo_bb - 0.35) / 0.45);
                            }
                        }
                        const double t_rem_bb = boost_end_s - est.time_s;
                        const double bb_tail_dur =
                            (vehicle.rcs_proportional_mode && asds_mode_active_ &&
                             (!rtls_to_asds_divert_) && fdir_enabled &&
                             fdir.any_engine_failed())
                                ? 0.95
                                : 0.60;
                        const double bb_tail_w =
                            (gnc_v2.use_v65_smooth_gnc && t_rem_bb < bb_tail_dur)
                                ? smoothstep(clamp_val(t_rem_bb / bb_tail_dur, 0.0, 1.0))
                                : 1.0;
                        const double bb_thr_tgt =
                            (vehicle.rcs_proportional_mode && (!asds_mode_active_))
                                ? (0.84 * s.boostback_throttle_total)
                                : s.boostback_throttle_total;
                        const double bb_req =
                            lo3 + ramp * eo_bb_spool * bb_tail_w *
                                      std::max(0.0, bb_thr_tgt - lo3);
                        throttle = vehicle.quantize_throttle(
                            std::min(bb_req, max_bb_t / std::max(full_t, 1.0)), bb_eng
                        );
                    }

                    AttAllocOpts opts{};
                    opts.has_rate_limit = true;
                    opts.rate_limit_deg_s = 6.0;
                    opts.has_accel_limit = true;
                    opts.accel_limit_deg_s2 =
                        (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_)) ? 0.70 : 1.0;
                    opts.high_q_guard = false;
                    const double bb_el_opt =
                        est.time_s - (has_boost_started ? boost_started_s : est.time_s);
                    opts.use_xy_torque_bias =
                        gnc_v2.use_structural_filter &&
                        (!gnc_v2.use_block2_margin_hardening) &&
                        ((!asds_mode_active_) || bb_el_opt > 0.60);
                    opts.has_engine_mask_7 = has_bb_mask;
                    opts.engine_mask_7 = bb_mask_7;
                    if (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_)) {
                        opts.accel_guard_deg_s2 = 1.10;
                    }
                    if (asds_mode_active_) {
                        opts.accel_guard_deg_s2 = vehicle.rcs_proportional_mode ? 1.10 : 1.6;
                    }
                    if (vehicle.rcs_proportional_mode &&
                        !(fdir_enabled && fdir.any_engine_failed())) {
                        // ASDS soft ignition gimbal ramp matched to 25 ms FFSC valves & 95 deg/s
                        // electric TVC (0.38 deg floor caps ignition TVC torque <= 28 kNm / 2.9 deg/s2).
                        const double bb_gim_deg =
                            asds_mode_active_
                                ? (0.38 + 3.62 * smoothstep((bb_el_opt - 0.25) / 0.80))
                                : 4.0;
                        opts.gimbal_soft_limit_rad = deg2rad(bb_gim_deg);
                    }
                    if (vehicle.use_v60_core_physics) {
                        opts.roll_rate_damp_only = true;
                    }
                    if (use_mer_bb) {
                        opts.has_roll_rate_limit = true;
                        opts.roll_rate_limit_deg_s = 4.0;
                        opts.target_omega_body_rad_s = {
                            0.0, 0.0, meridian_roll_rate_ff(est.quat_wxyz, est.omega_body_rad_s)
                        };
                    }
                    const auto att = attitude_allocate_3d(est, q_des, throttle, opts);

                    abi::ActuatorCommand3DCpp cmd{};
                    cmd.throttle_cmd = throttle;
                    cmd.active_engines = bb_eng;
                    cmd.gimbal_rad = att.gimbal_rad;
                    cmd.rcs_torque_nm = att.rcs_torque_body_nm;
                    cmd.fin_deflection_rad = att.fin_deflection_rad;
                    cmd.phase = abi::PhaseId::Boostback;
                    cmd.has_engine_mask_7 = has_bb_mask;
                    cmd.engine_mask_7 = bb_mask_7;
                    cmd.mission_mode = m_mode;
                    cmd.fdir_state = f_state;
                    cmd.ullage_thrust_n = ullage_n;
                    last_diag.phase = abi::PhaseId::Boostback;
                    last_diag.roll_deg = rad2deg(coords::roll_angle_rad(est.quat_wxyz));
                    return finish(cmd);
                }
            }
        }

        // Phase 4: Ballistic Coast & Grid-Fin Deployment
        if (phase == abi::PhaseId::Coast) {
            if (gnc_v2.use_v65_smooth_gnc && est.vel_enu_m_s[2] < 0.0 && est.pos_enu_m[2] < 80'000.0) {
                step_fsw_tps_observer(est, q_pa);
            }
            const bool deploy_fins =
                est.vel_enu_m_s[2] < 0.0 && est.pos_enu_m[2] <= s.fin_deploy_altitude_m;
            if (est.vel_enu_m_s[2] < 0.0 && est.pos_enu_m[2] < 68'000.0 && !entry_burn_done) {
                const double rho_now = forecast_atmo->at(est.pos_enu_m[2])[2];
                const Vec3 v_air = air_vel(est);
                const double qdot_now = forces::compute_stagnation_heat_flux_w_m2(
                    rho_now, norm3(v_air), vehicle.body_radius_m
                );
                const bool v90_abort_eb =
                    vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                    m_mode == abi::MissionModeId::DownrangeSplashdownAbort;
                const double eb_min_q_eff =
                    v90_abort_eb ? (0.25 * s.entry_min_ignite_q_pa) : s.entry_min_ignite_q_pa;
                const double eb_min_heat_eff =
                    v90_abort_eb ? (0.45 * s.entry_min_ignite_heat_w_m2)
                                 : s.entry_min_ignite_heat_w_m2;
                if (q_pa >= eb_min_q_eff || qdot_now >= eb_min_heat_eff) {
                    if (!has_cached_unpowered_q || est.time_s >= last_peak_q_time_s + 0.20 - 1e-9) {
                        const gnc::TrajectoryPredParams tp_eb_c =
                            gnc_v2.use_v100_sota_gnc ? make_v100_tp(est, traj_params) : traj_params;
                        const auto [pq, pqd] = gnc::predict_unpowered_peak_q_3d(
                            est.pos_enu_m[2],
                            est.vel_enu_m_s[0],
                            est.vel_enu_m_s[1],
                            est.vel_enu_m_s[2],
                            mass,
                            est.time_s,
                            0.30,
                            *forecast_atmo,
                            *forecast_wind,
                            tp_eb_c
                        );
                        cached_unpowered_q_pa = pq;
                        cached_unpowered_qdot_w_m2 = pqd;
                        has_cached_unpowered_q = true;
                        last_peak_q_time_s = est.time_s;
                    }
                    bool any_eo_eb_trig = false;
                    if (gnc_v2.use_v65_smooth_gnc && fdir_enabled) {
                        for (bool ef : fdir.engine_failed) {
                            if (ef) any_eo_eb_trig = true;
                        }
                    }
                    const double q_trig_eff =
                        v90_abort_eb
                            ? (0.70 * s.entry_q_trigger_pa)
                            : ((gnc_v2.use_v65_smooth_gnc && any_eo_eb_trig)
                                   ? (0.85 * s.entry_q_trigger_pa)
                                   : s.entry_q_trigger_pa);
                    const bool tps_early_trig =
                        gnc_v2.use_v65_smooth_gnc &&
                        (fsw_base_tps_k_ > 920.0 || fsw_fin_tps_k_ > 1'050.0);
                    if (cached_unpowered_q_pa > q_trig_eff ||
                        cached_unpowered_qdot_w_m2 > s.entry_heat_trigger_w_m2 ||
                        tps_early_trig) {
                        phase = abi::PhaseId::EntryBurn;
                        has_entry_burn_started = true;
                        entry_burn_started_s = est.time_s;
                        eb_tailoff_active_ = false;
                        if (gnc_v2.use_ullage_sequencer && fsw_zero_g_coast_s_ > 1.5 &&
                            q_pa < 350.0) {
                            ullage_remaining_s_ = 0.85;
                            fsw_zero_g_coast_s_ = 0.0;
                        }
                    }
                } else if (est.pos_enu_m[2] < 22'000.0) {
                    entry_burn_done = true;
                    phase = abi::PhaseId::AeroGlide;
                    has_glide_started = true;
                    glide_started_s = est.time_s;
                }
            }

            if (phase == abi::PhaseId::Coast) {
                const bool use_mer_coast =
                    (!vehicle.use_v60_core_physics) &&
                    (asds_mode_active_ || (std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 1.0));
                const Vec3 coast_target = retro_dir(air_vel(est), 260.0);
                const Vec3 coast_dir =
                    use_mer_coast
                        ? zero_roll_carrot_dir(est.quat_wxyz, coast_target, deg2rad(16.0))
                        : coast_target;
                const Vec4 q_des =
                    vehicle.use_v60_core_physics
                        ? coords::pointing_dir_to_quat_az_wxyz(
                              coast_dir, gnc_v2.launch_azimuth_deg
                          )
                        : coords::pointing_dir_to_quat_wxyz(coast_dir);
                AttAllocOpts opts{};
                opts.allow_fin = deploy_fins;
                opts.rcs_deadband_nm = (q_pa < 100.0) ? 150.0 : 0.0;
                if (vehicle.use_v60_core_physics) {
                    // L7.1: 2-axis eigenaxis pointing through vacuum ascent/apogee; begin gentle
                    // 5 deg/s roll pre-alignment immediately after apogee (v_z <= -20 m/s) so
                    // even 100..180 deg free-coast roll settles to < 0.5 deg well before 52 km!
                    const bool in_vac_coast =
                        (q_pa < 150.0) &&
                        (gnc_v2.use_v65_smooth_gnc
                             ? (est.vel_enu_m_s[2] >
                                (gnc_v2.use_v82_zerohover_glide ? -160.0 : -20.0))
                             : (est.pos_enu_m[2] > 105'000.0 || est.vel_enu_m_s[2] > -80.0));
                    opts.roll_rate_damp_only = in_vac_coast;
                    if (!in_vac_coast) {
                        opts.has_roll_rate_limit = true;
                        opts.roll_rate_limit_deg_s = gnc_v2.use_v70_ground_vortex_ff ? 7.5 : 5.0;
                    }
                    if (gnc_v2.use_v65_smooth_gnc) {
                        opts.accel_guard_deg_s2 = std::min(opts.accel_guard_deg_s2, 3.5);
                    }
                    if (gnc_v2.use_v70_ground_vortex_ff && q_pa < 250.0) {
                        opts.has_accel_limit = true;
                        opts.accel_limit_deg_s2 = 1.50;
                        opts.accel_guard_deg_s2 = std::min(opts.accel_guard_deg_s2, 2.05);
                        opts.has_roll_accel_limit = true;
                        const double tbz_cst = est.torque_bias_body_nm[2];
                        const double omz_cst_deg = rad2deg(est.omega_body_rad_s[2]);
                        const double w_cst_rp =
                            (gnc_v2.use_v82_zerohover_glide && in_vac_coast &&
                             (omz_cst_deg * tbz_cst > 0.0))
                                ? smoothstep((std::abs(tbz_cst) - 240.0) / 180.0)
                                : 0.0;
                        const double w_cst_om =
                            (gnc_v2.use_v82_zerohover_glide && in_vac_coast)
                                ? smoothstep((std::abs(omz_cst_deg) - 2.8) / 0.8)
                                : 0.0;
                        opts.roll_accel_limit_deg_s2 = 0.85 + 2.15 * std::max(w_cst_rp, w_cst_om);
                    }
                }
                if (use_mer_coast) {
                    const double mer_gain = meridian_roll_gain(est.quat_wxyz);
                    opts.has_rate_limit = true;
                    opts.rate_limit_deg_s =
                        std::min(s.attitude_rate_limit_deg_s, 3.4 / std::max(0.35, mer_gain));
                    opts.has_accel_limit = true;
                    opts.accel_limit_deg_s2 = 1.8;
                    opts.accel_guard_deg_s2 = 2.2;
                    opts.has_roll_rate_limit = true;
                    opts.roll_rate_limit_deg_s = 6.5;
                    opts.target_omega_body_rad_s = {
                        0.0, 0.0, meridian_roll_rate_ff(est.quat_wxyz, est.omega_body_rad_s)
                    };
                }
                const auto att = attitude_allocate_3d(est, q_des, 0.0, opts);
                abi::ActuatorCommand3DCpp cmd{};
                cmd.gimbal_rad = att.gimbal_rad;
                cmd.rcs_torque_nm = att.rcs_torque_body_nm;
                cmd.fin_deflection_rad = att.fin_deflection_rad;
                cmd.deploy_fins = deploy_fins;
                cmd.phase = abi::PhaseId::Coast;
                cmd.mission_mode = m_mode;
                cmd.fdir_state = f_state;
                last_diag.phase = abi::PhaseId::Coast;
                last_diag.roll_deg = rad2deg(coords::roll_angle_rad(est.quat_wxyz));
                return finish(cmd);
            }
        }

        // Phase 5: Entry Burn
        if (phase == abi::PhaseId::EntryBurn) {
            if (gnc_v2.use_v65_smooth_gnc) {
                step_fsw_tps_observer(est, q_pa);
            }
            if (!has_cached_unpowered_q || est.time_s >= last_peak_q_time_s + 0.20 - 1e-9) {
                const gnc::TrajectoryPredParams tp_eb_b =
                    gnc_v2.use_v100_sota_gnc ? make_v100_tp(est, traj_params) : traj_params;
                const auto [pq, pqd] = gnc::predict_unpowered_peak_q_3d(
                    est.pos_enu_m[2],
                    est.vel_enu_m_s[0],
                    est.vel_enu_m_s[1],
                    est.vel_enu_m_s[2],
                    mass,
                    est.time_s,
                    0.30,
                    *forecast_atmo,
                    *forecast_wind,
                    tp_eb_b
                );
                cached_unpowered_q_pa = pq;
                cached_unpowered_qdot_w_m2 = pqd;
                has_cached_unpowered_q = true;
                last_peak_q_time_s = est.time_s;
            }
            const double pq = cached_unpowered_q_pa;
            const double pqd = cached_unpowered_qdot_w_m2;
            const double eff_entry_q_cutoff =
                (asds_mode_active_ &&
                 est.main_propellant_kg > (vehicle.rcs_proportional_mode ? 3'000.0 : 3'800.0))
                    ? (vehicle.rcs_proportional_mode
                           ? std::min(s.entry_q_cutoff_pa, 15'800.0)
                           : (vehicle.use_v50_full_thermo_tvc
                                  ? std::min(s.entry_q_cutoff_pa, 17'000.0)
                                  : std::min(s.entry_q_cutoff_pa, 18'000.0)))
                    : ((vehicle.use_v50_full_thermo_tvc && (!asds_mode_active_) &&
                        est.main_propellant_kg >
                            (vehicle.rcs_proportional_mode
                                 ? 3'000.0
                                 : (gnc_v2.use_v82_zerohover_glide ? 3'800.0 : 5'000.0)))
                           ? std::min(
                                 s.entry_q_cutoff_pa,
                                 (gnc_v2.use_v82_zerohover_glide &&
                                  m_mode != abi::MissionModeId::DownrangeSplashdownAbort)
                                     ? 16'500.0
                                     : (vehicle.rcs_proportional_mode ? 15'000.0 : 19'000.0)
                             )
                           : s.entry_q_cutoff_pa);
            const bool eb_cut_cond =
                (pq <= eff_entry_q_cutoff && pqd <= s.entry_heat_cutoff_w_m2) ||
                est.pos_enu_m[2] <= 11'000.0;
            bool eb_finish_now = false;
            if (gnc_v2.use_v65_smooth_gnc) {
                if (eb_cut_cond && (!eb_tailoff_active_)) {
                    eb_tailoff_active_ = true;
                    eb_tailoff_start_s_ = est.time_s;
                    eb_tailoff_thr0_ = est.engine_throttle;
                }
                if (eb_tailoff_active_ &&
                    ((est.time_s - eb_tailoff_start_s_) >= 0.50 - 1e-9 ||
                     est.pos_enu_m[2] <= 10'000.0)) {
                    eb_finish_now = true;
                }
            } else {
                eb_finish_now = eb_cut_cond;
            }
            if (eb_finish_now) {
                entry_burn_done = true;
                phase = abi::PhaseId::AeroGlide;
                has_glide_started = true;
                glide_started_s = est.time_s;
                if (gnc_v2.use_v65_smooth_gnc) {
                    // L7.3: Bumpless glide alpha seed from final entry-burn steering state
                    glide_alpha_xy_deg_ = {
                        clamp_val(eb_steer_xy_deg_[0], -6.0, 6.0),
                        clamp_val(eb_steer_xy_deg_[1], -6.0, 6.0),
                    };
                    eb_tailoff_active_ = false;
                }
            } else {
                const Vec3 v_air = air_vel(est);
                const Vec3 d_ret = retro_dir(v_air, 20.0);
                if (est.time_s >= last_iip_time_s + 0.40 - 1e-9) {
                    const Vec3 iip3 = predict_rtls_iip_3d(
                        est, 0.0, boost_dir_xy, asds_mode_active_, 100.0, 0.35, false
                    );
                    const double dt_iip = est.time_s - last_iip_time_s;
                    if (dt_iip >= 0.05 && dt_iip <= 2.0) {
                        const double rvx =
                            clamp_val((iip3[0] - cached_iip_xy_m[0]) / dt_iip, -250.0, 250.0);
                        const double rvy =
                            clamp_val((iip3[1] - cached_iip_xy_m[1]) / dt_iip, -250.0, 250.0);
                        const double a_v = 1.0 - std::exp(-dt_iip / 0.65);
                        eb_iip_vel_xy_m_s_[0] += a_v * (rvx - eb_iip_vel_xy_m_s_[0]);
                        eb_iip_vel_xy_m_s_[1] += a_v * (rvy - eb_iip_vel_xy_m_s_[1]);
                    } else {
                        eb_iip_vel_xy_m_s_ = {0.0, 0.0};
                    }
                    cached_iip_xy_m = {iip3[0], iip3[1]};
                    last_iip_time_s = est.time_s;
                }

                const double eb_el =
                    est.time_s - (has_entry_burn_started ? entry_burn_started_s : est.time_s);
                const double eb_ramp = smoothstep(eb_el / 0.85);
                const double eb_lim =
                    gnc_v2.use_v65_smooth_gnc
                        ? (9.0 - 3.0 * smoothstep((q_pa - 10'000.0) / 6'000.0) -
                           2.5 * smoothstep((q_pa - 20'000.0) / 6'000.0))
                        : ((q_pa < 14'000.0) ? 9.0 : ((q_pa < 24'000.0) ? 6.0 : 3.5));
                const bool non_east_eb = (std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 1.0);
                const double az_eb = deg2rad(gnc_v2.launch_azimuth_deg);
                const double asds_eb_bias = vehicle.use_v50_full_thermo_tvc ? 165.0 : 0.0;
                const Vec2 err_xy =
                    asds_mode_active_
                        ? Vec2{cached_iip_xy_m[0] - (asds_target_xy_[0] + asds_eb_bias),
                               cached_iip_xy_m[1] - asds_target_xy_[1]}
                        : (non_east_eb
                               ? Vec2{cached_iip_xy_m[0] + 150.0 * std::sin(az_eb),
                                      cached_iip_xy_m[1] + 150.0 * std::cos(az_eb)}
                               : Vec2{cached_iip_xy_m[0] + 150.0, cached_iip_xy_m[1]});
                Vec2 raw_st{0.0, 0.0};
                double tau_eb_st = 0.70;
                if (m_mode == abi::MissionModeId::DownrangeSplashdownAbort) {
                    raw_st = {0.0, 0.0};
                    tau_eb_st = 0.70;
                } else if (gnc_v2.use_v110_general_gnc && gnc_v2.use_structural_filter) {
                    // v11.0 Pillar 3A: Exact load-bounded EntryBurn IIP pre-steering (replaces
                    // v7.0/v10.1 1.5 deg high-q choke; keeps q*alpha <= 108 kPa*deg ASDS / 88 RTLS).
                    const double q_kpa_eb = std::max(q_pa * 1e-3, 1.0);
                    double eb_lim_v2 =
                        asds_mode_active_
                            ? std::min({eb_lim, 9.0, 108.0 / q_kpa_eb})
                            : std::min({eb_lim, 7.0, 88.0 / q_kpa_eb});
                    if ((!asds_mode_active_) && est.gps_blackout) {
                        eb_lim_v2 = std::min(eb_lim_v2, 3.5);
                    }
                    const double q_taper =
                        asds_mode_active_
                            ? smoothstep((pq - (eff_entry_q_cutoff + 500.0)) / 5'500.0)
                            : smoothstep((pq - (s.entry_q_cutoff_pa + 1'500.0)) / 7'500.0);
                    const double k_eb = asds_mode_active_ ? -0.024 : -0.015;
                    raw_st = {
                        k_eb * (err_xy[0] + 3.0 * eb_iip_vel_xy_m_s_[0]) * q_taper * eb_ramp,
                        k_eb * (err_xy[1] + 3.0 * eb_iip_vel_xy_m_s_[1]) * q_taper * eb_ramp,
                    };
                    const double st_nrm = std::hypot(raw_st[0], raw_st[1]);
                    if (st_nrm > eb_lim_v2 && st_nrm > 1e-9) {
                        raw_st[0] *= eb_lim_v2 / st_nrm;
                        raw_st[1] *= eb_lim_v2 / st_nrm;
                    }
                    tau_eb_st = 0.65;
                } else if (gnc_v2.use_structural_filter) {
                    double eb_lim_v2 =
                        asds_mode_active_
                            ? std::min(
                                  eb_lim,
                                  gnc_v2.use_v70_ground_vortex_ff
                                      ? (9.0 - 3.0 * smoothstep((q_pa - 8'000.0) / 5'000.0) -
                                         4.5 * smoothstep((q_pa - 13'000.0) / 6'000.0))
                                      : (9.0 - 3.0 * smoothstep((q_pa - 8'000.0) / 6'000.0) -
                                         4.8 * smoothstep((q_pa - 19'000.0) / 5'000.0))
                              )
                            : std::min(
                                  eb_lim,
                                  gnc_v2.use_v70_ground_vortex_ff
                                      ? (6.0 - 4.8 * smoothstep((q_pa - 6'000.0) / 7'000.0))
                                      : 6.0
                              );
                    if (gnc_v2.use_v70_ground_vortex_ff && (!asds_mode_active_) && est.gps_blackout) {
                        eb_lim_v2 = std::min(
                            eb_lim_v2, 3.0 - 1.8 * smoothstep((q_pa - 4'000.0) / 4'000.0)
                        );
                    }
                    const double q_taper =
                        asds_mode_active_
                            ? smoothstep((pq - (eff_entry_q_cutoff + 500.0)) / 5'500.0)
                            : smoothstep((pq - (s.entry_q_cutoff_pa + 1'500.0)) / 7'500.0);
                    const double k_eb = asds_mode_active_ ? -0.022 : -0.012;
                    raw_st = {
                        k_eb * (err_xy[0] + 3.2 * eb_iip_vel_xy_m_s_[0]) * q_taper * eb_ramp,
                        k_eb * (err_xy[1] + 3.2 * eb_iip_vel_xy_m_s_[1]) * q_taper * eb_ramp,
                    };
                    const double st_nrm = std::hypot(raw_st[0], raw_st[1]);
                    if (st_nrm > eb_lim_v2 && st_nrm > 1e-9) {
                        raw_st[0] *= eb_lim_v2 / st_nrm;
                        raw_st[1] *= eb_lim_v2 / st_nrm;
                    }
                    tau_eb_st = 0.70;
                } else {
                    const double q_taper = smoothstep((pq - s.entry_q_cutoff_pa) / 6'500.0);
                    raw_st = {
                        clamp_val(-0.040 * err_xy[0], -eb_lim, eb_lim) * q_taper * eb_ramp,
                        clamp_val(-0.040 * err_xy[1], -eb_lim, eb_lim) * q_taper * eb_ramp,
                    };
                    tau_eb_st = 0.45;
                }
                const double a_eb = 1.0 - std::exp(-s.control_dt_s / tau_eb_st);
                eb_steer_xy_deg_[0] += a_eb * (raw_st[0] - eb_steer_xy_deg_[0]);
                eb_steer_xy_deg_[1] += a_eb * (raw_st[1] - eb_steer_xy_deg_[1]);

                const Vec3 d_des{
                    d_ret[0] + deg2rad(eb_steer_xy_deg_[0]),
                    d_ret[1] + deg2rad(eb_steer_xy_deg_[1]),
                    d_ret[2],
                };
                const Vec4 q_des =
                    vehicle.use_v60_core_physics
                        ? coords::pointing_dir_to_quat_az_wxyz(d_des, gnc_v2.launch_azimuth_deg)
                        : coords::pointing_dir_to_quat_wxyz(d_des);

                const double p_pa = forecast_atmo->at(est.pos_enu_m[2])[1];
                const double full_t = engine_thrust_n(1.0, p_pa);
                const double aero_mag = norm3(ba_now.f_world_n);
                const bool v91_eb =
                    vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0;
                const double w_v91_eb_hiq =
                    (v91_eb && asds_mode_active_)
                        ? smoothstep((q_pa - 16'500.0) / 3'500.0)
                        : 0.0;
                const double min_m_base = std::max(
                    vehicle.booster_dry_mass_kg() - 1'000.0,
                    mass - 0.01 * vehicle.launch_mass_kg()
                );
                const double min_m_hiq = std::max(vehicle.booster_dry_mass_kg(), mass - 350.0);
                const double min_m = min_m_base + w_v91_eb_hiq * (min_m_hiq - min_m_base);
                const bool v90_abort_g =
                    v91_eb && m_mode == abi::MissionModeId::DownrangeSplashdownAbort;
                const double entry_g_cap_eff =
                    v90_abort_g
                        ? 4.30
                        : (v91_eb ? std::min(s.entry_max_load_g, 4.45 + 0.15 * w_v91_eb_hiq)
                                  : (vehicle.rcs_proportional_mode
                                         ? std::min(s.entry_max_load_g, 4.45)
                                         : s.entry_max_load_g));
                const double aero_margin_eb = 1.15 - 0.07 * w_v91_eb_hiq;
                const double max_t =
                    std::max(0.0, (entry_g_cap_eff * kG0 * min_m - aero_margin_eb * aero_mag) / 1.03);
                const auto [lo3, hi3] = vehicle.throttle_bounds(3);
                const double raw_thr = std::min(hi3, max_t / std::max(full_t, 1.0));
                if (v91_eb ? (q_pa > 20'000.0 && raw_thr < 0.85 * lo3)
                           : (q_pa > 12'000.0 && raw_thr < lo3)) {
                    entry_single_engine = true;
                }
                bool has_eb_mask = false;
                std::array<bool, 7> eb_mask_7{};
                int eb_eng = entry_single_engine ? 1 : 3;
                if (fdir_enabled) {
                    const auto [m_eb, c_eb] =
                        entry_single_engine ? fdir.select_1eng_mask() : fdir.select_3eng_mask();
                    eb_mask_7 = m_eb;
                    eb_eng = c_eb;
                    has_eb_mask = true;
                }
                const bool eb_ullage =
                    gnc_v2.use_ullage_sequencer && ullage_remaining_s_ > 1e-6;
                double throttle = 0.0;
                double eb_ullage_n = 0.0;
                if (eb_ullage) {
                    throttle = 0.0;
                    eb_eng = 0;
                    has_eb_mask = false;
                    eb_ullage_n = 3'600.0;
                    entry_burn_started_s += s.control_dt_s;
                    ullage_remaining_s_ = std::max(0.0, ullage_remaining_s_ - s.control_dt_s);
                } else {
                    const double lo_eb = vehicle.throttle_bounds(eb_eng).first;
                    double thr_eb_req = lo_eb + eb_ramp * std::max(0.0, raw_thr - lo_eb);
                    if (gnc_v2.use_v65_smooth_gnc && eb_tailoff_active_) {
                        const double w_tail_eb =
                            smoothstep(clamp_val((est.time_s - eb_tailoff_start_s_) / 0.50, 0.0, 1.0));
                        const double t0_eb = std::max(lo_eb, std::min(thr_eb_req, eb_tailoff_thr0_));
                        thr_eb_req = t0_eb + (lo_eb - t0_eb) * w_tail_eb;
                    }
                    throttle = vehicle.quantize_throttle(thr_eb_req, eb_eng);
                }

                AttAllocOpts opts{};
                opts.has_rate_limit = true;
                opts.rate_limit_deg_s = 6.5;
                opts.has_accel_limit = true;
                opts.accel_limit_deg_s2 = 1.6;
                opts.allow_fin = true;
                opts.accel_guard_deg_s2 =
                    gnc_v2.use_structural_filter
                        ? ((asds_mode_active_ && eb_el < 1.5)
                               ? 1.80
                               : (gnc_v2.use_v70_ground_vortex_ff
                                      ? (2.2 - 0.65 * smoothstep((q_pa - 16'000.0) / 9'000.0))
                                      : 2.2))
                        : 3.5;
                if (gnc_v2.use_v82_zerohover_glide && asds_mode_active_ && q_pa > 12'000.0) {
                    const double eb_q_v82 = smoothstep((q_pa - 12'000.0) / 7'000.0);
                    opts.accel_limit_deg_s2 =
                        std::min(opts.accel_limit_deg_s2, 1.28 - 0.62 * eb_q_v82);
                    opts.accel_guard_deg_s2 =
                        std::min(opts.accel_guard_deg_s2, 1.60 - 0.72 * eb_q_v82);
                } else if (gnc_v2.use_v82_zerohover_glide &&
                           m_mode == abi::MissionModeId::DownrangeSplashdownAbort &&
                           q_pa > 17'000.0) {
                    const double eb_q_ab = smoothstep((q_pa - 17'000.0) / 5'000.0);
                    opts.accel_limit_deg_s2 =
                        std::min(opts.accel_limit_deg_s2, 1.35 - 0.40 * eb_q_ab);
                    opts.accel_guard_deg_s2 =
                        std::min(opts.accel_guard_deg_s2, 1.60 - 0.55 * eb_q_ab);
                }
                opts.use_xy_torque_bias = (eb_el > 1.2);
                opts.has_engine_mask_7 = has_eb_mask;
                opts.engine_mask_7 = eb_mask_7;
                const auto att = attitude_allocate_3d(est, q_des, throttle, opts);

                abi::ActuatorCommand3DCpp cmd{};
                cmd.throttle_cmd = throttle;
                cmd.active_engines = eb_eng;
                cmd.gimbal_rad = att.gimbal_rad;
                cmd.rcs_torque_nm = att.rcs_torque_body_nm;
                cmd.fin_deflection_rad = att.fin_deflection_rad;
                cmd.deploy_fins = true;
                cmd.phase = abi::PhaseId::EntryBurn;
                cmd.has_engine_mask_7 = has_eb_mask;
                cmd.engine_mask_7 = eb_mask_7;
                cmd.mission_mode = m_mode;
                cmd.fdir_state = f_state;
                cmd.ullage_thrust_n = eb_ullage_n;
                last_diag.phase = abi::PhaseId::EntryBurn;
                last_diag.roll_deg = rad2deg(coords::roll_angle_rad(est.quat_wxyz));
                return finish(cmd);
            }
        }

        // Phase 6: Unpowered 4-Grid-Fin 3D Aerodynamic Glide
        if (phase == abi::PhaseId::AeroGlide) {
            const double h_ignite = compute_hoverslam_ignition_height(est, mass);
            if (h <= h_ignite) {
                phase = abi::PhaseId::LandingBurn;
                has_landing_started = true;
                landing_started_s = est.time_s;
                if (vehicle.use_v43_hoverslam_sep) {
                    land_divert_w_ = last_ig_divert_w_;
                }
            } else {
                if (est.time_s >= last_iip_time_s + s.glide_iip_period_s - 1e-9) {
                    const Vec3 iip3 = predict_rtls_iip_3d(
                        est, 0.0, boost_dir_xy, false, 100.0, 0.20, true
                    );
                    if (gnc_v2.use_v65_smooth_gnc) {
                        const double dt_gi = est.time_s - last_iip_time_s;
                        if (has_glide_iip_prev_ && dt_gi >= 0.05 && dt_gi <= 1.5) {
                            const double rvx_g =
                                clamp_val((iip3[0] - glide_iip_prev_xy_[0]) / dt_gi, -120.0, 120.0);
                            const double rvy_g =
                                clamp_val((iip3[1] - glide_iip_prev_xy_[1]) / dt_gi, -120.0, 120.0);
                            const double a_gv = 1.0 - std::exp(-dt_gi / 0.35);
                            glide_iip_vel_xy_[0] += a_gv * (rvx_g - glide_iip_vel_xy_[0]);
                            glide_iip_vel_xy_[1] += a_gv * (rvy_g - glide_iip_vel_xy_[1]);
                        } else {
                            glide_iip_vel_xy_ = {0.0, 0.0};
                        }
                        glide_iip_prev_xy_ = {iip3[0], iip3[1]};
                        has_glide_iip_prev_ = true;
                    }
                    cached_iip_xy_m = {iip3[0], iip3[1]};
                    last_iip_time_s = est.time_s;
                }
                Vec2 iip_eff_xy = cached_iip_xy_m;
                if (gnc_v2.use_v65_smooth_gnc && has_glide_iip_prev_) {
                    const double dt_ex =
                        clamp_val(est.time_s - last_iip_time_s, 0.0, s.glide_iip_period_s);
                    iip_eff_xy = {
                        cached_iip_xy_m[0] + 0.65 * glide_iip_vel_xy_[0] * dt_ex,
                        cached_iip_xy_m[1] + 0.65 * glide_iip_vel_xy_[1] * dt_ex,
                    };
                }
                if (gnc_v2.use_v82_zerohover_glide) {
                    // v8.2 radar/GPS-reacquisition IIP slew filter (tau=0.60 s, jump-clamped)
                    if (!has_glide_iip_filt_) {
                        glide_iip_filt_xy_ = iip_eff_xy;
                        has_glide_iip_filt_ = true;
                    } else {
                        const double dx_f = iip_eff_xy[0] - glide_iip_filt_xy_[0];
                        const double dy_f = iip_eff_xy[1] - glide_iip_filt_xy_[1];
                        const double d_jump = std::hypot(dx_f, dy_f);
                        const bool reacq = prev_gps_blackout_gl_ && (!est.gps_blackout);
                        const double a_f = 1.0 - std::exp(-s.control_dt_s / 0.60);
                        double step_x = a_f * dx_f;
                        double step_y = a_f * dy_f;
                        const double max_step_m = (reacq || d_jump > 60.0)
                                                      ? (180.0 * s.control_dt_s)
                                                      : (450.0 * s.control_dt_s);
                        const double step_n = std::hypot(step_x, step_y);
                        if (step_n > max_step_m && step_n > 1e-9) {
                            step_x *= max_step_m / step_n;
                            step_y *= max_step_m / step_n;
                        }
                        glide_iip_filt_xy_[0] += step_x;
                        glide_iip_filt_xy_[1] += step_y;
                    }
                    prev_gps_blackout_gl_ = est.gps_blackout;
                    iip_eff_xy = glide_iip_filt_xy_;
                }

                const Vec3 v_air = air_vel(est);
                const Vec3 d_ret = retro_dir(v_air, 20.0);
                bool has_fj_gl = false;
                bool has_eo_gl = false;
                if (fdir_enabled) {
                    for (bool b : fdir.fin_jammed) {
                        if (b) has_fj_gl = true;
                    }
                    for (bool b : fdir.engine_failed) {
                        if (b) has_eo_gl = true;
                    }
                }
                const bool non_east_gl = (std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 1.0);
                const double r_abs_gl0 = std::abs(rad2deg(coords::roll_angle_rad(est.quat_wxyz)));
                const double r_om_gl0 = std::abs(rad2deg(est.omega_body_rad_s[2]));
                const double r_safe_asds =
                    has_fj_gl ? 0.0
                              : (1.0 - smoothstep((r_abs_gl0 - 0.65) / 0.85)) *
                                    (1.0 - smoothstep((r_om_gl0 - 0.35) / 0.55));
                const double r_safe_rtls =
                    has_fj_gl ? 0.0
                              : (1.0 - smoothstep((r_abs_gl0 - 0.65) / 0.80)) *
                                    (1.0 - smoothstep((r_om_gl0 - 0.35) / 0.50));
                const double q_rtls_0_eff = non_east_gl ? 5'200.0 : 3'600.0;
                const double q_rtls_sp_eff = non_east_gl ? 2'800.0 : 1'300.0;
                const double q_lift_w_rtls =
                    (1.0 - smoothstep((q_pa - q_rtls_0_eff) / q_rtls_sp_eff)) * r_safe_rtls;
                const double q_lift_w_asds =
                    (1.0 - smoothstep((q_pa - 4'800.0) / 2'200.0)) * r_safe_asds;
                const double h_above = std::max(h - h_ignite, 150.0);
                double w_hw_env_gl = 0.0;
                if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                    forecast_wind != nullptr) {
                    const Vec3 w_fc0_hw = forecast_wind->at(10.0, est.time_s);
                    const Vec3 w_fc10_hw = forecast_wind->at(10'000.0, est.time_s);
                    const double w_fc0_hw_mag = std::hypot(w_fc0_hw[0], w_fc0_hw[1]);
                    const double w_fc10_hw_mag = std::hypot(w_fc10_hw[0], w_fc10_hw[1]);
                    w_hw_env_gl = std::max(
                        smoothstep((w_fc0_hw_mag - 11.1) / 1.2),
                        smoothstep((w_fc10_hw_mag - 21.6) / 0.75) *
                            smoothstep((w_fc0_hw_mag - 6.0) / 1.5)
                    );
                }
                const double k_gl_base =
                    gnc_v2.use_v82_zerohover_glide
                        ? (asds_mode_active_ ? 0.228 : (0.180 + 0.085 * w_hw_env_gl))
                        : ((vehicle.use_v50_full_thermo_tvc && (!has_fj_gl) && asds_mode_active_)
                               ? 0.120
                               : 0.11);
                const double k_gl_lo =
                    gnc_v2.use_v82_zerohover_glide
                        ? (has_fj_gl ? 0.165
                                     : (asds_mode_active_ ? 0.172 : (0.148 + 0.052 * w_hw_env_gl)))
                        : (vehicle.use_v50_full_thermo_tvc
                               ? (asds_mode_active_
                                      ? (0.07 + 0.130 * q_lift_w_asds)
                                      : (0.07 + (non_east_gl ? 0.130 : 0.180) * q_lift_w_rtls))
                               : 0.07);
                double k_gl = clamp_val(
                    k_gl_base * (5'000.0 / std::max(h_above, 1'500.0)),
                    k_gl_lo,
                    gnc_v2.use_v82_zerohover_glide ? 0.33
                                                   : (vehicle.use_v50_full_thermo_tvc ? 0.34 : 0.28)
                );
                if (gnc_v2.use_v110_general_gnc) {
                    // v11.0 Pillar 3B: Physics-Jacobian AeroGlide sensitivity gain J_alpha = 0.5*a_lift*t_eff^2
                    // Automatically adapts to air density, mass, drag dispersion, and remaining glide time.
                    const double vz_gl_dn = std::max(-est.vel_enu_m_s[2], 55.0);
                    const double t_gl_eff = clamp_val(h_above / vz_gl_dn, 4.0, 17.0);
                    const double s_ax_gl = kPi * vehicle.body_radius_m * vehicle.body_radius_m;
                    const double a_lift_deg =
                        (q_pa * s_ax_gl * std::max(vehicle.slender_lift_slope, 1.5) * deg2rad(1.0)) /
                        std::max(mass, 5'000.0);
                    const double j_alpha_m_deg = 0.5 * a_lift_deg * t_gl_eff * t_gl_eff;
                    k_gl = clamp_val(2.85 / std::max(j_alpha_m_deg, 6.0), 0.145, 0.35);
                }
                const double iip_err_pre_v82 =
                    gnc_v2.use_v82_zerohover_glide
                        ? (asds_mode_active_
                               ? std::hypot(
                                     cached_iip_xy_m[0] - asds_target_xy_[0],
                                     cached_iip_xy_m[1] - asds_target_xy_[1]
                                 )
                               : std::hypot(cached_iip_xy_m[0], cached_iip_xy_m[1]))
                        : 0.0;
                const double pt_off_asds_v82 =
                    580.0 - 110.0 * smoothstep((iip_err_pre_v82 - 260.0) / 160.0) *
                                smoothstep((6'000.0 - h) / 1'000.0);
                const double w_pt_hw_rtls =
                    w_hw_env_gl * smoothstep((iip_err_pre_v82 - 110.0) / 130.0);
                const double pt_off_rtls_v82 =
                    620.0 - 380.0 * w_pt_hw_rtls * smoothstep((6'000.0 - h) / 1'000.0);
                const double pt_span_rtls_v82 = 520.0 - 160.0 * w_pt_hw_rtls;
                double pre_taper =
                    gnc_v2.use_v82_zerohover_glide
                        ? (asds_mode_active_
                               ? smoothstep((h - (h_ignite + pt_off_asds_v82)) / 520.0)
                               : (has_fj_gl
                                      ? smoothstep((h - (h_ignite + 260.0)) / 360.0)
                                      : smoothstep((h - (h_ignite + pt_off_rtls_v82)) /
                                                   pt_span_rtls_v82)))
                        : (asds_mode_active_
                               ? smoothstep((h - (h_ignite + 120.0)) / 280.0)
                               : smoothstep((h - (h_ignite + 280.0)) / 420.0));
                if (gnc_v2.use_v100_sota_gnc && (!has_fj_gl) && (!est.gps_blackout)) {
                    // v10.0 SOTA Phase 2: Extend boundary-layer steering down to h_ignite + 280 m
                    // (~2.7 s pure zero-AoA retro alignment before landing burn ignition).
                    pre_taper = smoothstep((h - (h_ignite + 280.0)) / 420.0);
                }
                const double gl_max_a_eff =
                    (vehicle.use_v50_full_thermo_tvc && (!has_fj_gl) && (!has_eo_gl))
                        ? 18.5
                        : ((vehicle.use_v50_full_thermo_tvc && (!has_fj_gl))
                               ? 17.5
                               : s.glide_max_alpha_deg);
                const double hi_z0_eff =
                    (vehicle.use_v50_full_thermo_tvc && (!has_fj_gl) && (!has_eo_gl))
                        ? 26'500.0
                        : ((vehicle.use_v50_full_thermo_tvc && (!has_fj_gl)) ? 25'000.0 : 19'000.0);
                const double hi_z_cap =
                    6.0 + (gl_max_a_eff - 6.0) *
                              (1.0 - smoothstep((est.pos_enu_m[2] - hi_z0_eff) / 8'000.0));
                double q_cap = 0.0;
                double w_trans_gl = 0.0;
                double mach_gl = 0.0;
                if (gnc_v2.use_v110_general_gnc && gnc_v2.use_v82_zerohover_glide) {
                    // v11.0 Pillar 3B: Clean Physical-Envelope AeroGlide (replaces stacked triple-counted
                    // q_pa penalties in qa_num_v82; preserves structural q*alpha <= 108 kPa*deg, Mach 1.06
                    // transonic notch, and angular-rate stability margin without starving diverts).
                    const double t_k_gl = forecast_atmo->at(est.pos_enu_m[2])[0];
                    mach_gl = norm3(v_air) / std::sqrt(1.4 * kRAir * std::max(t_k_gl, 150.0));
                    const double dm_gl = (mach_gl - 1.06) / 0.26;
                    w_trans_gl =
                        std::exp(-(dm_gl * dm_gl)) * smoothstep((q_pa - 6'000.0) / 3'000.0);
                    const double w_sup = smoothstep((mach_gl - 0.88) / 0.34);
                    const double alpha_sub = 14.5;
                    const double alpha_sup = asds_mode_active_ ? 4.8 : 6.4;
                    const double om_xy_gl0 =
                        rad2deg(std::hypot(est.omega_body_rad_s[0], est.omega_body_rad_s[1]));
                    const double r_stab =
                        (1.0 - 0.45 * smoothstep((r_abs_gl0 - 1.8) / 1.5)) *
                        (1.0 - 0.45 * smoothstep((om_xy_gl0 - 2.0) / 1.5));
                    double alpha_env =
                        ((1.0 - w_sup) * alpha_sub + w_sup * alpha_sup) *
                        (1.0 - 0.88 * w_trans_gl) * r_stab;
                    const double qa_lim_v110 = asds_mode_active_ ? 104.0 : 108.0;
                    const double alpha_qa = qa_lim_v110 / std::max(q_pa * 1e-3, 1.0);
                    // Smooth low-altitude authority taper before landing-burn ignition (never chokes diverts)
                    const double iip_err_v110 =
                        asds_mode_active_
                            ? std::hypot(
                                  cached_iip_xy_m[0] - asds_target_xy_[0],
                                  cached_iip_xy_m[1] - asds_target_xy_[1]
                              )
                            : std::hypot(cached_iip_xy_m[0], cached_iip_xy_m[1]);
                    const double alpha_low_v110 =
                        asds_mode_active_
                            ? (7.5 + 7.0 * std::max(
                                               smoothstep((h - 2'200.0) / 1'400.0),
                                               smoothstep((iip_err_v110 - 140.0) / 160.0)
                                           ))
                            : 15.0;
                    q_cap = std::min({hi_z_cap, alpha_env, alpha_qa, alpha_low_v110, 15.0});
                } else if (gnc_v2.use_v82_zerohover_glide) {
                    // v8.2 SpaceX Falcon 9-grade lifting-body glide:
                    // 12-15 deg subsonic (Mach < 0.88), 6-8 deg supersonic, clean Mach 1.06 notch,
                    // q*alpha <= 98 kPa*deg for aa <= 5.0 deg/s^2 with 1.20 m^2 fins.
                    const double t_k_gl = forecast_atmo->at(est.pos_enu_m[2])[0];
                    mach_gl = norm3(v_air) / std::sqrt(1.4 * kRAir * std::max(t_k_gl, 150.0));
                    const double dm_gl = (mach_gl - 1.06) / 0.28;
                    w_trans_gl =
                        std::exp(-(dm_gl * dm_gl)) * smoothstep((q_pa - 6'000.0) / 3'000.0);
                    const double r_safe_v82 =
                        has_fj_gl ? 0.0
                                  : (1.0 - smoothstep((r_abs_gl0 - 1.4) / 1.2)) *
                                        (1.0 - smoothstep((r_om_gl0 - 0.9) / 0.8));
                    const double alpha_sub_base = 14.5;
                    const double alpha_sub =
                        alpha_sub_base * (1.0 - 0.24 * smoothstep((q_pa - 9'500.0) / 3'500.0));
                    const double alpha_sup_base = asds_mode_active_ ? 3.2 : 6.0;
                    const double alpha_sup =
                        alpha_sup_base * (1.0 - 0.50 * smoothstep((q_pa - 10'500.0) / 3'800.0));
                    const double w_sup = smoothstep((mach_gl - 0.88) / 0.34);
                    double alpha_env =
                        ((1.0 - w_sup) * alpha_sub + w_sup * alpha_sup) * (1.0 - 0.92 * w_trans_gl);
                    const double iip_err_v82 =
                        asds_mode_active_
                            ? std::hypot(
                                  cached_iip_xy_m[0] - asds_target_xy_[0],
                                  cached_iip_xy_m[1] - asds_target_xy_[1]
                              )
                            : std::hypot(cached_iip_xy_m[0], cached_iip_xy_m[1]);
                    const double om_xy_gl0 =
                        rad2deg(std::hypot(est.omega_body_rad_s[0], est.omega_body_rad_s[1]));
                    const double w_turb_gl_a = std::max({
                        smoothstep((r_abs_gl0 - 0.35) / 0.45),
                        smoothstep((om_xy_gl0 - 0.45) / 0.45) *
                            (1.0 - smoothstep((iip_err_v82 - 120.0) / 100.0)),
                        smoothstep((om_xy_gl0 - 0.75) / 0.45),
                    });
                    const double w_div_v82 =
                        asds_mode_active_
                            ? (smoothstep((iip_err_v82 - 140.0) / 220.0) * (1.0 - w_sup) *
                               (1.0 - smoothstep((q_pa - 11'800.0) / 1'800.0)) *
                               smoothstep((h - 2'600.0) / 1'400.0) * r_safe_v82)
                            : (smoothstep((iip_err_v82 - 70.0) / 150.0) * (1.0 - w_sup) *
                               (1.0 - smoothstep((q_pa - 9'600.0) / 1'500.0)) *
                               smoothstep((h - 2'000.0) / 1'000.0) * r_safe_v82);
                    const double w_big_div_v82 =
                        asds_mode_active_
                            ? (smoothstep((iip_err_v82 - 220.0) / 150.0) * (1.0 - w_sup) *
                               smoothstep((6'200.0 - h) / 1'200.0) *
                               smoothstep((h - 2'800.0) / 1'000.0) *
                               (1.0 - smoothstep((q_pa - 8'200.0) / 1'200.0)) * r_safe_v82)
                            : (smoothstep((iip_err_v82 - 220.0) / 160.0) * (1.0 - w_sup) *
                               smoothstep((6'500.0 - h) / 1'200.0) *
                               smoothstep((h - 2'200.0) / 1'000.0) *
                               (1.0 - smoothstep((q_pa - 8'200.0) / 1'200.0)) * r_safe_v82);
                    const double w_sub_hi_v82 =
                        asds_mode_active_
                            ? (smoothstep((h - 3'000.0) / 1'200.0) * (1.0 - w_sup) *
                               (1.0 - smoothstep((q_pa - 11'800.0) / 1'400.0)) * r_safe_v82)
                            : 0.0;
                    double w_calm_asds_gl = 0.0;
                    if (asds_mode_active_ && (!has_fj_gl) && (!has_eo_gl) &&
                        m_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
                        const Vec3 w_fc_c0 = forecast_wind->at(150.0, est.time_s);
                        const Vec3 w_fc_c1 = forecast_wind->at(10'000.0, est.time_s);
                        const double w_fc_c_max = std::max(
                            std::hypot(w_fc_c0[0], w_fc_c0[1]), std::hypot(w_fc_c1[0], w_fc_c1[1])
                        );
                        w_calm_asds_gl =
                            (1.0 - smoothstep((w_fc_c_max - 0.5) / 0.8)) *
                            r_safe_v82 * (1.0 - w_sup);
                    }
                    const double w_hw_div =
                        (!asds_mode_active_)
                            ? (w_hw_env_gl * smoothstep((iip_err_v82 - 110.0) / 130.0) *
                               (1.0 - w_sup) * (1.0 - smoothstep((q_pa - 16'000.0) / 2'600.0)) *
                               smoothstep((h - 1'400.0) / 800.0) * r_safe_v82 *
                               (1.0 - smoothstep((om_xy_gl0 - 1.4) / 0.8)))
                            : 0.0;
                    const double qa_num_v82 =
                        asds_mode_active_
                            ? (88.0 + 4.0 * w_sub_hi_v82 + 18.0 * w_div_v82 +
                               18.0 * w_big_div_v82 +
                               16.0 * w_calm_asds_gl * smoothstep((h - 2'600.0) / 1'000.0) *
                                   (1.0 - smoothstep((h - 7'200.0) / 1'600.0)) -
                               26.0 * smoothstep((q_pa - 8'200.0) / 1'800.0) -
                               26.0 * w_turb_gl_a * (1.0 - w_calm_asds_gl) *
                                   smoothstep((q_pa - 7'600.0) / 1'200.0) -
                               22.0 * (1.0 - w_calm_asds_gl) *
                                   smoothstep((om_xy_gl0 - 0.55) / 0.30) *
                                   smoothstep((q_pa - 8'200.0) / 600.0) *
                                   (1.0 - smoothstep((h - 3'900.0) / 600.0)) -
                               22.0 * smoothstep((h - 6'000.0) / 1'200.0) *
                                   smoothstep((q_pa - 9'600.0) / 1'400.0) -
                               24.0 * w_sup)
                            : (96.0 + 16.0 * w_div_v82 + 18.0 * w_big_div_v82 +
                               46.0 * w_hw_div -
                               8.0 * w_hw_env_gl * smoothstep((q_pa - 6'500.0) / 1'500.0) -
                               24.0 * smoothstep((q_pa - 8'000.0) / 1'700.0) -
                               28.0 * w_turb_gl_a * smoothstep((q_pa - 7'000.0) / 1'400.0) -
                               28.0 * smoothstep((om_xy_gl0 - 1.65) / 0.55) *
                                   smoothstep((q_pa - 6'200.0) / 900.0) -
                               28.0 * smoothstep((h - 6'500.0) / 1'200.0) *
                                   smoothstep((q_pa - 8'500.0) / 1'400.0) -
                               22.0 * w_sup);
                    double alpha_qa = qa_num_v82 / std::max(q_pa * 1e-3, 1.0);
                    if (w_hw_div > 1e-6) {
                        const double a_hw_fl = std::min(10.8, 140.0 / std::max(q_pa * 1e-3, 1.0));
                        alpha_qa = std::max(alpha_qa, a_hw_fl * w_hw_div);
                        if (q_pa > 7'500.0) {
                            alpha_qa = std::min(alpha_qa, 11.8);
                        }
                    }
                    const double q_hi_lo_v82 = smoothstep((q_pa - 8'800.0) / 1'000.0);
                    const double q_hi2_lo_v82 = smoothstep((q_pa - 9'300.0) / 600.0);
                    const double calm_lo_boost_v82 =
                        1.6 * w_calm_asds_gl * smoothstep((h - 2'600.0) / 1'000.0);
                    const double alpha_low_base_v82 =
                        (6.4 - 2.3 * q_hi_lo_v82) +
                        (4.6 + 2.3 * q_hi_lo_v82) * smoothstep((h - 2'550.0) / 1'200.0) +
                        4.0 * w_big_div_v82 + calm_lo_boost_v82;
                    const double alpha_low_hiq_v82 =
                        (6.0 - 3.2 * q_hi_lo_v82) +
                        (5.0 + 3.2 * q_hi_lo_v82) * smoothstep((h - 3'050.0) / 1'200.0) +
                        4.0 * w_big_div_v82 + calm_lo_boost_v82;
                    const double alpha_low_v82 =
                        asds_mode_active_
                            ? ((1.0 - q_hi2_lo_v82) * alpha_low_base_v82 +
                               q_hi2_lo_v82 * alpha_low_hiq_v82)
                            : 15.0;
                    const double a_fj_floor =
                        (has_fj_gl && (!asds_mode_active_))
                            ? (6.0 + 5.0 * (1.0 - smoothstep((q_pa - 7'500.0) / 2'500.0)))
                            : 6.0;
                    if (alpha_env > a_fj_floor) {
                        alpha_env = a_fj_floor + (alpha_env - a_fj_floor) * r_safe_v82;
                    }
                    q_cap = std::min({hi_z_cap, alpha_env, alpha_qa, alpha_low_v82, 15.0});
                } else if (gnc_v2.use_structural_filter) {
                    const double qcap_asds_base =
                        11.0 - 4.8 * smoothstep((q_pa - 3'200.0) / 4'300.0) -
                        0.8 * smoothstep((q_pa - 7'500.0) / 3'500.0);
                    const double qcap_rtls_base =
                        11.0 - 6.2 * smoothstep((q_pa - 3'200.0) / 4'300.0) -
                        0.8 * smoothstep((q_pa - 7'500.0) / 3'500.0);
                    const double qcap_asds_lift =
                        (has_eo_gl ? 11.5 : 12.2) *
                        (1.0 - smoothstep((q_pa - 5'500.0) / 2'500.0)) * r_safe_asds;
                    const double qcap_rtls_lift = (has_eo_gl ? 13.5 : 14.5) * q_lift_w_rtls;
                    q_cap = std::min(
                        hi_z_cap,
                        asds_mode_active_
                            ? (vehicle.use_v50_full_thermo_tvc
                                   ? std::max(qcap_asds_base, qcap_asds_lift)
                                   : qcap_asds_base)
                            : (vehicle.use_v50_full_thermo_tvc
                                   ? std::max(qcap_rtls_base, qcap_rtls_lift)
                                   : qcap_rtls_base)
                    );
                    if (gnc_v2.use_block2_margin_hardening) {
                        const double t_k_gl = forecast_atmo->at(est.pos_enu_m[2])[0];
                        mach_gl =
                            norm3(v_air) / std::sqrt(1.4 * kRAir * std::max(t_k_gl, 150.0));
                        const double dm_gl = (mach_gl - 1.06) / 0.25;
                        w_trans_gl =
                            std::exp(-(dm_gl * dm_gl)) * smoothstep((q_pa - 9'500.0) / 3'000.0);
                    }
                    if (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_)) {
                        if (vehicle.use_v50_full_thermo_tvc) {
                            q_cap -= 1.85 * smoothstep((q_pa - 10'500.0) / 4'000.0);
                            q_cap = std::max(0.0, q_cap * (1.0 - 0.96 * w_trans_gl));
                            q_cap *= (1.0 - 0.35 * smoothstep((q_pa - 14'500.0) / 3'500.0) *
                                                smoothstep((mach_gl - 1.00) / 0.15));
                            if (h < 7'500.0 && q_pa < (non_east_gl ? 11'500.0 : 9'500.0)) {
                                const double a_sub_floor =
                                    (non_east_gl && mach_gl < 0.78) ? (4.6 + 3.2 * r_safe_rtls)
                                                                    : 4.6;
                                const double a_sub_r =
                                    a_sub_floor + (12.0 - a_sub_floor) * q_lift_w_rtls *
                                                      (1.0 - 0.96 * w_trans_gl);
                                q_cap = std::max(q_cap, std::min(hi_z_cap, a_sub_r));
                            }
                        } else {
                            q_cap -= 1.85 * smoothstep((q_pa - 10'500.0) / 4'000.0);
                            q_cap = std::max(0.0, q_cap * (1.0 - 0.96 * w_trans_gl));
                            if (h < 5'500.0 && q_pa < 9'500.0) {
                                q_cap = std::max(q_cap, std::min(hi_z_cap, 4.6));
                            }
                        }
                        if (std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 1.0 ||
                            (gnc_v2.use_v70_ground_vortex_ff && (!has_fj_gl) &&
                             (!est.gps_blackout))) {
                            const double iip_err_gl =
                                std::hypot(cached_iip_xy_m[0], cached_iip_xy_m[1]);
                            const double divert_boost =
                                2.8 * smoothstep((iip_err_gl - 60.0) / 140.0) *
                                (1.0 - smoothstep((q_pa - 14'500.0) / 4'500.0)) *
                                (1.0 - 0.96 * w_trans_gl);
                            q_cap = std::min(hi_z_cap, q_cap + divert_boost);
                        }
                    } else if (gnc_v2.use_block2_margin_hardening && asds_mode_active_) {
                        q_cap -= 3.65 * smoothstep((q_pa - 9'200.0) / 3'200.0);
                        const double w_tr_asds =
                            w_trans_gl * smoothstep((q_pa - 9'500.0) / 2'500.0);
                        q_cap = std::max(0.0, q_cap * (1.0 - 0.96 * w_tr_asds));
                        if (vehicle.use_v50_full_thermo_tvc) {
                            q_cap *= (1.0 - 0.42 * smoothstep((mach_gl - 1.50) / 0.25)) *
                                     (1.0 - 0.35 * smoothstep((q_pa - 14'500.0) / 3'500.0) *
                                                smoothstep((mach_gl - 1.00) / 0.15));
                            if (h < 7'500.0 && q_pa < 9'000.0) {
                                const double a_sub_a =
                                    5.4 + (10.5 - 5.4) * r_safe_asds *
                                              (1.0 - smoothstep((q_pa - 6'500.0) / 2'500.0));
                                q_cap = std::max(q_cap, std::min(hi_z_cap, a_sub_a));
                            }
                        } else if (h < 5'500.0 && q_pa < 9'500.0) {
                            q_cap = std::max(q_cap, std::min(hi_z_cap, 5.4));
                        }
                        const double iip_err_gl = std::hypot(
                            cached_iip_xy_m[0] - asds_target_xy_[0],
                            cached_iip_xy_m[1] - asds_target_xy_[1]
                        );
                        const double divert_boost =
                            2.6 * smoothstep((iip_err_gl - 350.0) / 550.0) *
                            (1.0 - smoothstep((q_pa - 10'000.0) / 3'500.0)) *
                            (1.0 - 0.96 * w_tr_asds);
                        q_cap = std::min(hi_z_cap, q_cap + divert_boost);
                    }
                } else {
                    q_cap = std::min(
                        hi_z_cap,
                        s.glide_max_alpha_deg - 7.5 * smoothstep((q_pa - 3'500.0) / 6'500.0)
                    );
                }
                const double max_a = q_cap * pre_taper;

                Vec2 glide_target_xy = asds_mode_active_ ? asds_target_xy_ : Vec2{0.0, 0.0};
                if (gnc_v2.use_v82_zerohover_glide && asds_mode_active_ && (!has_fj_gl) &&
                    (!has_eo_gl) && m_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
                    // Falcon 9 ASDS safe-miss water-offset: aim 360 m uprange of barge above
                    // 5.2 km on dead-calm centered approaches, then pull ~8.5-10 deg subsonic glide.
                    const Vec3 w_fc_sm = forecast_wind->at(150.0, est.time_s);
                    const Vec3 w_fc_hi = forecast_wind->at(10'000.0, est.time_s);
                    const double w_fc_sm_max = std::max(
                        std::hypot(w_fc_sm[0], w_fc_sm[1]),
                        std::hypot(w_fc_hi[0], w_fc_hi[1])
                    );
                    const double w_sm_asds =
                        smoothstep((h - 5'100.0) / 950.0) *
                        (1.0 - smoothstep((iip_err_pre_v82 - 620.0) / 200.0)) *
                        (1.0 - smoothstep((w_fc_sm_max - 0.5) / 0.8));
                    const double az_sm = deg2rad(gnc_v2.launch_azimuth_deg);
                    glide_target_xy[0] -= 420.0 * w_sm_asds * std::sin(az_sm);
                    glide_target_xy[1] -= 420.0 * w_sm_asds * std::cos(az_sm);
                } else if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) && (!has_fj_gl) &&
                           (!has_eo_gl) && m_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
                    // Falcon 9 RTLS offshore safe-miss: aim 340 m offshore above 5.2 km on dead-calm
                    // centered approaches, then pull ~10-12 deg subsonic lifting-body glide to pad.
                    const Vec3 w_fc_sm = forecast_wind->at(150.0, est.time_s);
                    const Vec3 w_fc_hi = forecast_wind->at(10'000.0, est.time_s);
                    const double w_fc_sm_max = std::max(
                        std::hypot(w_fc_sm[0], w_fc_sm[1]),
                        std::hypot(w_fc_hi[0], w_fc_hi[1])
                    );
                    const double w_sm_rtls =
                        smoothstep((h - 5'200.0) / 1'400.0) *
                        (1.0 - smoothstep((iip_err_pre_v82 - 360.0) / 140.0)) *
                        (1.0 - smoothstep((w_fc_sm_max - 0.5) / 0.7));
                    const double az_sm = deg2rad(gnc_v2.launch_azimuth_deg);
                    glide_target_xy[0] += 340.0 * w_sm_rtls * std::sin(az_sm);
                    glide_target_xy[1] += 340.0 * w_sm_rtls * std::cos(az_sm);
                }
                const double w_wl_gl =
                    gnc_v2.use_v65_smooth_gnc
                        ? (1.0 - smoothstep((est.pos_enu_m[2] - 12'000.0) / 4'000.0))
                        : ((est.pos_enu_m[2] < 14'000.0) ? 1.0 : 0.0);
                if (w_wl_gl > 1e-6) {
                    const double dense_w = clamp_val((cached_drag_scale - 0.85) / 0.15, 0.0, 1.3);
                    Vec3 w_gnd = forecast_wind->at(150.0, est.time_s);
                    Vec3 w_mid = forecast_wind->at(2'000.0, est.time_s);
                    const Vec3 w_hi = forecast_wind->at(5'000.0, est.time_s);
                    if (gnc_v2.use_v100_sota_gnc) {
                        const gnc::TrajectoryPredParams tp_wl = make_v100_tp(est, traj_params);
                        const Vec2 dw_g = gnc::eval_v100_wind_resid_xy(150.0, tp_wl);
                        const Vec2 dw_m = gnc::eval_v100_wind_resid_xy(2'000.0, tp_wl);
                        w_gnd[0] += dw_g[0];
                        w_gnd[1] += dw_g[1];
                        w_mid[0] += dw_m[0];
                        w_mid[1] += dw_m[1];
                    }
                    for (std::size_t ax_i = 0; ax_i < 2; ++ax_i) {
                        const bool v90_rtls_wl =
                            vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                            (!asds_mode_active_);
                        const bool sign_ok =
                            v90_rtls_wl
                                ? (w_gnd[ax_i] * w_mid[ax_i] > 0.0 || std::abs(w_gnd[ax_i]) >= 3.0)
                                : (gnc_v2.use_block2_margin_hardening
                                       ? (w_gnd[ax_i] * w_mid[ax_i] > 0.0)
                                       : (w_gnd[ax_i] * w_mid[ax_i] > 0.0 &&
                                          w_gnd[ax_i] * w_hi[ax_i] > 0.0));
                        if (sign_ok) {
                            const double w_low =
                                v90_rtls_wl
                                    ? ((w_gnd[ax_i] * w_mid[ax_i] <= 0.0)
                                           ? (0.85 * w_gnd[ax_i])
                                           : (0.70 * w_gnd[ax_i] + 0.30 * w_mid[ax_i]))
                                    : ((0.65 - 0.15 * w_hw_env_gl) * w_gnd[ax_i] +
                                       0.35 * w_mid[ax_i] + 0.15 * w_hw_env_gl * w_hi[ax_i]);
                            const double w_lead_k =
                                v90_rtls_wl
                                    ? (-2.4 - 0.6 * w_hw_env_gl)
                                    : ((vehicle.use_v43_hoverslam_sep ? -3.6 : -4.5) -
                                       1.8 * w_hw_env_gl);
                            const double w_lead_lim =
                                v90_rtls_wl ? (45.0 + 18.0 * w_hw_env_gl)
                                            : (55.0 + 80.0 * w_hw_env_gl);
                            glide_target_xy[ax_i] +=
                                w_wl_gl * clamp_val(w_lead_k * w_low * dense_w, -w_lead_lim, w_lead_lim);
                        }
                    }
                }

                const double gl_ramp_dur =
                    (vehicle.use_v50_full_thermo_tvc && (!has_fj_gl)) ? 1.80 : 2.5;
                const double gl_ramp = smoothstep(
                    (est.time_s - (has_glide_started ? glide_started_s : est.time_s)) / gl_ramp_dur
                );
                Vec2 raw_a_xy{0.0, 0.0};
                if (m_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
                    double err_x_gl = iip_eff_xy[0] - glide_target_xy[0];
                    double err_y_gl = iip_eff_xy[1] - glide_target_xy[1];
                    if (gnc_v2.use_v100_sota_gnc && (!has_fj_gl) && (!est.gps_blackout) &&
                        has_glide_iip_prev_) {
                        // v10.0 SOTA Phase 2 (Loop 8): ZEM/ZEV predictive lead-damping
                        const double t_go_gl = clamp_val(
                            (h - h_ignite) / std::max(-est.vel_enu_m_s[2], 45.0), 1.5, 25.0
                        );
                        const double tau_zev =
                            clamp_val(0.22 * t_go_gl, 0.55, 1.80) *
                            (1.0 - smoothstep((q_pa - 10'000.0) / 3'000.0));
                        err_x_gl += clamp_val(tau_zev * glide_iip_vel_xy_[0], -80.0, 80.0);
                        err_y_gl += clamp_val(tau_zev * glide_iip_vel_xy_[1], -80.0, 80.0);
                    }
                    raw_a_xy = {
                        k_gl * err_x_gl * gl_ramp,
                        k_gl * err_y_gl * gl_ramp,
                    };
                }
                const double a_nrm = std::hypot(raw_a_xy[0], raw_a_xy[1]);
                double max_a_eff =
                    (vehicle.use_v60_core_physics && has_fdir_status_ &&
                     fdir_status_.fdir_state == abi::FdirStateId::MultiFault)
                        ? std::min(max_a, 10.0)
                        : max_a;
                const bool nav_degraded_gl =
                    gnc_v2.use_v70_ground_vortex_ff && est.gps_blackout;
                if (nav_degraded_gl) {
                    const double deg_cap_gl = 4.2 - 1.8 * smoothstep((q_pa - 5'000.0) / 5'000.0);
                    max_a_eff = std::min(max_a_eff, deg_cap_gl);
                }
                if (a_nrm > max_a_eff && a_nrm > 1e-9) {
                    raw_a_xy[0] *= max_a_eff / a_nrm;
                    raw_a_xy[1] *= max_a_eff / a_nrm;
                }

                if (has_fj_gl && q_pa >= 400.0) {
                    const bool v82_rtls_fj =
                        gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_);
                    const double hi_q_w =
                        v82_rtls_fj ? smoothstep((q_pa - 7'500.0) / 6'500.0)
                                    : smoothstep((q_pa - 5'000.0) / 7'000.0);
                    const double w_rcs_fj = smoothstep((est.rcs_propellant_kg - 28.0) / 42.0);
                    const double body_lim_deg =
                        v82_rtls_fj
                            ? ((6.0 - 3.2 * hi_q_w) + w_rcs_fj * (2.6 - 1.6 * hi_q_w))
                            : (6.5 - 4.0 * hi_q_w);
                    const double corridor_half_deg =
                        v82_rtls_fj
                            ? (13.0 - 3.0 * hi_q_w + 1.5 * w_rcs_fj)
                            : (13.0 - 2.6 * hi_q_w);
                    for (std::size_t j = 0; j < 4; ++j) {
                        if (fdir.fin_jammed[j]) {
                            const double d_jam_deg = rad2deg(fdir.fin_jam_angles_rad[j]);
                            const std::size_t ax_j = (j < 2) ? 1 : 0;
                            double lo_c = std::max(-body_lim_deg, d_jam_deg - corridor_half_deg);
                            double hi_c = std::min(body_lim_deg, d_jam_deg + corridor_half_deg);
                            if (lo_c > hi_c) {
                                const double mid_c = clamp_val(d_jam_deg, -body_lim_deg, body_lim_deg);
                                lo_c = hi_c = mid_c;
                            }
                            raw_a_xy[ax_j] = clamp_val(raw_a_xy[ax_j], lo_c, hi_c);
                        }
                    }
                    const double fj_cap =
                        v82_rtls_fj
                            ? ((6.2 - 3.2 * hi_q_w) + w_rcs_fj * (2.8 - 1.7 * hi_q_w))
                            : (7.0 - 4.0 * hi_q_w);
                    const double a_fj_nrm = std::hypot(raw_a_xy[0], raw_a_xy[1]);
                    if (a_fj_nrm > fj_cap && a_fj_nrm > 1e-9) {
                        raw_a_xy[0] *= fj_cap / a_fj_nrm;
                        raw_a_xy[1] *= fj_cap / a_fj_nrm;
                    }
                }
                if (est.engine_throttle > 0.01) {
                    raw_a_xy = {0.0, 0.0};
                }

                const double tau_gl_a =
                    has_fj_gl ? (vehicle.use_v50_full_thermo_tvc ? 0.18 : 0.55)
                              : (gnc_v2.use_v82_zerohover_glide
                                     ? (asds_mode_active_ ? 0.65 : 0.55)
                                     : (gnc_v2.use_structural_filter ? 0.65 : 0.35));
                const double a_gl = 1.0 - std::exp(-s.control_dt_s / tau_gl_a);
                glide_alpha_xy_deg_[0] += a_gl * (raw_a_xy[0] - glide_alpha_xy_deg_[0]);
                glide_alpha_xy_deg_[1] += a_gl * (raw_a_xy[1] - glide_alpha_xy_deg_[1]);
                if (has_fj_gl && vehicle.use_v50_full_thermo_tvc && q_pa >= 400.0) {
                    const bool v82_rtls_fj_c =
                        gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_);
                    const double hi_q_fj_c =
                        v82_rtls_fj_c ? smoothstep((q_pa - 7'500.0) / 6'500.0)
                                      : smoothstep((q_pa - 5'000.0) / 7'000.0);
                    const double w_rcs_fj_c = smoothstep((est.rcs_propellant_kg - 28.0) / 42.0);
                    const double fj_snap_cap =
                        v82_rtls_fj_c
                            ? ((6.2 - 3.2 * hi_q_fj_c) + w_rcs_fj_c * (2.8 - 1.7 * hi_q_fj_c))
                            : (7.0 - 4.0 * hi_q_fj_c);
                    const double g_nrm =
                        std::hypot(glide_alpha_xy_deg_[0], glide_alpha_xy_deg_[1]);
                    if (g_nrm > fj_snap_cap && g_nrm > 1e-9) {
                        glide_alpha_xy_deg_[0] *= fj_snap_cap / g_nrm;
                        glide_alpha_xy_deg_[1] *= fj_snap_cap / g_nrm;
                    }
                }

                Vec3 d_des{
                    d_ret[0] + deg2rad(glide_alpha_xy_deg_[0]),
                    d_ret[1] + deg2rad(glide_alpha_xy_deg_[1]),
                    d_ret[2],
                };
                if (gnc_v2.use_v65_smooth_gnc) {
                    // L7.4: Exact S^2 orthogonal tangent-frame geodesic tilt around d_ret
                    const double ax_r = deg2rad(glide_alpha_xy_deg_[0]);
                    const double ay_r = deg2rad(glide_alpha_xy_deg_[1]);
                    const double a_mag_s2 = std::hypot(ax_r, ay_r);
                    if (a_mag_s2 > 1e-9) {
                        Vec3 ex_t{
                            1.0 - d_ret[0] * d_ret[0], -d_ret[1] * d_ret[0], -d_ret[2] * d_ret[0]
                        };
                        const double ex_n = std::max(norm3(ex_t), 1e-9);
                        ex_t = {ex_t[0] / ex_n, ex_t[1] / ex_n, ex_t[2] / ex_n};
                        Vec3 ey_t = v3_cross(d_ret, ex_t);
                        const double ey_n = std::max(norm3(ey_t), 1e-9);
                        ey_t = {ey_t[0] / ey_n, ey_t[1] / ey_n, ey_t[2] / ey_n};
                        const Vec3 u_tan{
                            (ax_r * ex_t[0] + ay_r * ey_t[0]) / a_mag_s2,
                            (ax_r * ex_t[1] + ay_r * ey_t[1]) / a_mag_s2,
                            (ax_r * ex_t[2] + ay_r * ey_t[2]) / a_mag_s2,
                        };
                        const double ca = std::cos(a_mag_s2), sa = std::sin(a_mag_s2);
                        d_des = {
                            ca * d_ret[0] + sa * u_tan[0],
                            ca * d_ret[1] + sa * u_tan[1],
                            ca * d_ret[2] + sa * u_tan[2],
                        };
                    } else {
                        d_des = d_ret;
                    }
                }
                const Vec4 q_des =
                    vehicle.use_v60_core_physics
                        ? coords::pointing_dir_to_quat_az_wxyz(d_des, gnc_v2.launch_azimuth_deg)
                        : coords::pointing_dir_to_quat_wxyz(d_des);

                const bool deploy_fins_gl =
                    gnc_v2.use_block2_margin_hardening
                        ? true
                        : (h > h_ignite + ((asds_mode_active_ || gnc_v2.use_structural_filter) ? 100.0 : 240.0));
                const double hi_q_gl = (gnc_v2.use_structural_filter && !has_fj_gl)
                                           ? smoothstep((q_pa - 6'000.0) / 7'000.0)
                                           : 0.0;
                double gl_acc_lim =
                    gnc_v2.use_structural_filter
                        ? (asds_mode_active_
                               ? (gnc_v2.use_v82_zerohover_glide
                                      ? (1.12 - 0.42 * hi_q_gl)
                                      : (gnc_v2.use_block2_margin_hardening ? (1.32 - 0.52 * hi_q_gl)
                                                                            : (2.00 - 0.15 * hi_q_gl)))
                               : (gnc_v2.use_v82_zerohover_glide
                                      ? (1.12 - 0.34 * hi_q_gl)
                                      : (gnc_v2.use_block2_margin_hardening ? (1.18 - 0.30 * hi_q_gl)
                                                                            : (1.45 - 0.35 * hi_q_gl))))
                        : 2.2;
                double gl_acc_guard =
                    gnc_v2.use_structural_filter
                        ? (asds_mode_active_
                               ? (gnc_v2.use_v82_zerohover_glide
                                      ? (1.45 - 0.50 * hi_q_gl)
                                      : (gnc_v2.use_block2_margin_hardening ? (1.72 - 0.65 * hi_q_gl)
                                                                            : (2.65 - 0.15 * hi_q_gl)))
                               : (gnc_v2.use_v82_zerohover_glide
                                      ? (1.45 - 0.42 * hi_q_gl)
                                      : (gnc_v2.use_block2_margin_hardening ? (1.55 - 0.38 * hi_q_gl)
                                                                            : (1.85 - 0.45 * hi_q_gl))))
                        : 2.3;
                const double roll_err_gl = std::abs(rad2deg(coords::roll_angle_rad(est.quat_wxyz)));
                const double roll_rate_gl = std::abs(rad2deg(est.omega_body_rad_s[2]));
                if (gnc_v2.use_structural_filter && !has_fj_gl) {
                    const double roll_urge = std::max(
                        smoothstep((roll_err_gl - 0.25) / 0.65),
                        smoothstep((roll_rate_gl - 0.40) / 0.80)
                    );
                    // Only boost aero-glide roll acceleration guard when the causal DOB
                    // confirms a sustained external roll disturbance (|tau_bias_z| > 440 Nm
                    // with omega_z * tau_bias_z > 0); ignore brief gyro-noise/gust blips.
                    const double tbz_gl = est.torque_bias_body_nm[2];
                    const double w_roll_push =
                        (est.omega_body_rad_s[2] * tbz_gl > 0.0)
                            ? smoothstep((std::abs(tbz_gl) - 440.0) / 180.0)
                            : 0.0;
                    const double roll_rate_urge =
                        smoothstep((roll_rate_gl - 0.25) / 0.35) * w_roll_push;
                    if (gnc_v2.use_block2_margin_hardening) {
                        const double bi_roll_boost =
                            (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_))
                                ? (0.85 * smoothstep((roll_rate_gl - 1.50) / 0.80))
                                : 0.0;
                        gl_acc_guard = std::max(
                            gl_acc_guard,
                            asds_mode_active_
                                ? (1.15 + 0.60 * roll_urge)
                                : (1.30 + 0.45 * roll_urge + 0.75 * roll_rate_urge + bi_roll_boost)
                        );
                    } else {
                        gl_acc_guard = std::max(gl_acc_guard, 1.40 + 1.35 * roll_urge);
                    }
                }
                if (has_fj_gl && (roll_err_gl > 0.8 || roll_rate_gl > 1.5)) {
                    const double el_fj_gl =
                        fdir.has_fj_time ? (est.time_s - fdir.fin_jam_detected_time_s) : 0.0;
                    gl_acc_guard = std::max(gl_acc_guard, el_fj_gl > 1.00 ? 2.9 : 2.25);
                }
                const double om_xy_gl =
                    rad2deg(std::hypot(est.omega_body_rad_s[0], est.omega_body_rad_s[1]));
                double rcs_db_gl = 0.0;
                if (has_fj_gl) {
                    rcs_db_gl = 3'500.0;
                } else if (gnc_v2.use_structural_filter && q_pa > 1'000.0) {
                    rcs_db_gl = 5'000.0 * smoothstep((est.fin_extension - 0.10) / 0.35);
                    if (gnc_v2.use_block2_margin_hardening) {
                        const double db_relief = std::max(
                            smoothstep((om_xy_gl - 0.50) / 0.50),
                            smoothstep((roll_rate_gl - 0.20) / 0.25)
                        );
                        rcs_db_gl *= (1.0 - db_relief);
                    }
                } else if (q_pa > 1'000.0 && est.fin_extension >= 0.4) {
                    rcs_db_gl = 5'000.0;
                }
                if (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_) && (!has_fj_gl) &&
                    gnc_v2.use_structural_filter && q_pa > 12'500.0) {
                    const double dm_d = (mach_gl - 1.02) / 0.16;
                    const double w_trans_damp =
                        std::exp(-(dm_d * dm_d)) * smoothstep((q_pa - 12'500.0) / 2'500.0) *
                        smoothstep((om_xy_gl - 0.35) / 0.45) *
                        (1.0 - smoothstep((roll_rate_gl - 0.80) / 0.80));
                    if (w_trans_damp > 1e-4) {
                        const double td_gain =
                            vehicle.use_v50_full_thermo_tvc
                                ? (0.45 * (1.0 - smoothstep((q_pa - 14'500.0) / 2'500.0)))
                                : 1.35;
                        gl_acc_lim += td_gain * w_trans_damp;
                        gl_acc_guard += td_gain * w_trans_damp;
                    }
                    if (vehicle.use_v50_full_thermo_tvc && q_pa > 13'000.0) {
                        const double q_sh_r_gate =
                            gnc_v2.use_v82_zerohover_glide
                                ? (1.0 - smoothstep((roll_rate_gl - 0.35) / 0.45))
                                : 1.0;
                        const double q_shave =
                            q_sh_r_gate * (0.48 * smoothstep((q_pa - 13'000.0) / 3'000.0) +
                                           0.30 * smoothstep((q_pa - 16'000.0) / 3'000.0));
                        gl_acc_lim = std::max(0.36, gl_acc_lim - q_shave);
                        gl_acc_guard = std::max(0.58, gl_acc_guard - q_shave);
                    }
                }
                if (vehicle.use_v50_full_thermo_tvc && gnc_v2.use_block2_margin_hardening &&
                    asds_mode_active_ && (!has_fj_gl) && q_pa > 11'500.0) {
                    const double roll_ok_a = 1.0 - smoothstep((roll_err_gl - 1.4) / 1.0);
                    const double q_shave_a =
                        roll_ok_a * (0.45 * smoothstep((q_pa - 11'500.0) / 3'000.0) +
                                     0.25 * smoothstep((q_pa - 15'500.0) / 3'500.0));
                    gl_acc_lim = std::max(0.38, gl_acc_lim - q_shave_a);
                    gl_acc_guard = std::max(0.62, gl_acc_guard - q_shave_a);
                }
                if (gnc_v2.use_v82_zerohover_glide && (!has_fj_gl) && q_pa > 6'500.0) {
                    const double roll_ok_v82 =
                        (1.0 - smoothstep((roll_err_gl - (asds_mode_active_ ? 1.8 : 1.0)) /
                                          (asds_mode_active_ ? 1.0 : 0.8))) *
                        (asds_mode_active_ ? 1.0 : (1.0 - smoothstep((roll_rate_gl - 0.25) / 0.35)));
                    const double gust_damp_v82 =
                        smoothstep((om_xy_gl - 0.45) / 0.55) *
                        smoothstep((h - 4'200.0) / 800.0) *
                        (1.0 - smoothstep((q_pa - 8'500.0) / 1'800.0));
                    const double q_sh_v82 =
                        roll_ok_v82 * (1.0 - 0.65 * gust_damp_v82) *
                        (0.40 * smoothstep((q_pa - 6'500.0) / 3'000.0) +
                         0.30 * smoothstep((q_pa - 10'500.0) / 3'500.0));
                    const double lo_h_sh_v82 =
                        asds_mode_active_
                            ? (0.54 * roll_ok_v82 * smoothstep((7'600.0 - h) / 1'000.0) *
                               smoothstep((q_pa - 8'800.0) / 1'500.0))
                            : 0.0;
                    const double div_acc_fl =
                        (asds_mode_active_ && rtls_to_asds_divert_)
                            ? (0.48 * smoothstep((iip_err_pre_v82 - 160.0) / 140.0) *
                               (1.0 - smoothstep((om_xy_gl - 0.70) / 0.55)))
                            : 0.0;
                    gl_acc_lim =
                        std::max(0.32 + div_acc_fl, gl_acc_lim - q_sh_v82 - 0.55 * lo_h_sh_v82);
                    gl_acc_guard =
                        std::max(0.46 + 1.25 * div_acc_fl, gl_acc_guard - q_sh_v82 - lo_h_sh_v82);
                }
                if (gnc_v2.use_v65_smooth_gnc && (!has_fj_gl) && est.engine_throttle > 0.005) {
                    gl_acc_lim = std::min(gl_acc_lim, 0.90);
                    gl_acc_guard = std::min(gl_acc_guard, 1.10);
                }
                if (nav_degraded_gl && (!has_fj_gl)) {
                    gl_acc_lim = std::min(gl_acc_lim, 1.25);
                    gl_acc_guard = std::min(gl_acc_guard, 1.75);
                }
                if (vehicle.rcs_proportional_mode && (!has_fj_gl) && (!nav_degraded_gl) &&
                    q_pa < 12'000.0) {
                    // Phase 2 v9.0 (SpaceX 15 deg/s^2 recovery limit): remove legacy 5 deg/s^2
                    // low-q aero-glide choke while staying > 75% below M90 (13.5 deg/s^2).
                    gl_acc_lim = std::max(gl_acc_lim, 1.80);
                    gl_acc_guard = std::max(gl_acc_guard, 2.80);
                }

                AttAllocOpts opts{};
                opts.has_rate_limit = true;
                opts.rate_limit_deg_s = 9.0;
                opts.has_accel_limit = true;
                opts.accel_limit_deg_s2 = gl_acc_lim;
                opts.allow_fin = true;
                opts.rcs_deadband_nm = rcs_db_gl;
                opts.accel_guard_deg_s2 = gl_acc_guard;
                opts.use_xy_torque_bias = true;
                const auto att = attitude_allocate_3d(est, q_des, 0.0, opts);

                abi::ActuatorCommand3DCpp cmd{};
                cmd.gimbal_rad = att.gimbal_rad;
                cmd.rcs_torque_nm = att.rcs_torque_body_nm;
                cmd.fin_deflection_rad = att.fin_deflection_rad;
                cmd.deploy_fins = deploy_fins_gl;
                const double glide_gear_h =
                    vehicle.use_v43_hoverslam_sep
                        ? (asds_mode_active_ ? 46.0 : 36.0)
                        : s.gear_deploy_height_m;
                cmd.deploy_gear = (!gnc_v2.use_chopstick_catch) && (h <= glide_gear_h);
                cmd.phase = abi::PhaseId::AeroGlide;
                cmd.mission_mode = m_mode;
                cmd.fdir_state = f_state;
                last_diag.phase = abi::PhaseId::AeroGlide;
                last_diag.roll_deg = rad2deg(coords::roll_angle_rad(est.quat_wxyz));
                return finish(cmd);
            }
        }

        // Phase 7: 3->1 Center-Engine 3D Hoverslam
        return finish(landing_burn_guidance(est, mass, cg, h));
    }

private:
    void step_fsw_tps_observer(const abi::EstimatedState3DCpp& est, double q_pa) noexcept {
        // L7.3/B17: Lightweight strictly causal 1D FSW Base & Fin TPS temperature observer
        const Vec3 v_air = air_vel(est);
        const double spd = norm3(v_air);
        const double rho = forecast_atmo->at(est.pos_enu_m[2])[2];
        const double qdot_stag =
            forces::compute_stagnation_heat_flux_w_m2(rho, spd, vehicle.body_radius_m);
        const double thr_on = (est.engine_throttle > 0.02) ? 1.0 : 0.0;
        const double q_base_in =
            0.28 * qdot_stag + thr_on * 45'000.0 * smoothstep((q_pa - 500.0) / 4'000.0);
        const double q_fin_in = 0.62 * qdot_stag * est.fin_extension;
        constexpr double kSigmaSB = 5.670374419e-8;
        constexpr double kT0_4 = 288.15 * 288.15 * 288.15 * 288.15;
        const double tb2 = fsw_base_tps_k_ * fsw_base_tps_k_;
        const double tf2 = fsw_fin_tps_k_ * fsw_fin_tps_k_;
        const double q_base_rad = 0.85 * kSigmaSB * (tb2 * tb2 - kT0_4);
        const double q_fin_rad = 0.85 * kSigmaSB * (tf2 * tf2 - kT0_4);
        const double dt = settings.control_dt_s;
        fsw_base_tps_k_ =
            clamp_val(fsw_base_tps_k_ + ((q_base_in - q_base_rad) / 12'000.0) * dt, 220.0, 2'200.0);
        fsw_fin_tps_k_ =
            clamp_val(fsw_fin_tps_k_ + ((q_fin_in - q_fin_rad) / 9'500.0) * dt, 220.0, 2'200.0);
    }

    [[nodiscard]] abi::MissionModeId effective_mission_mode() const noexcept {
        if (wave_off_divert_) {
            return abi::MissionModeId::DownrangeSplashdownAbort;
        }
        if (fdir_enabled && fdir.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort) {
            return abi::MissionModeId::DownrangeSplashdownAbort;
        }
        if (asds_mode_active_) {
            return abi::MissionModeId::Asds;
        }
        return fdir_enabled ? fdir.mission_mode : abi::MissionModeId::Rtls;
    }

    [[nodiscard]] DeckPredictionCpp current_deck_pred(double time_s) const noexcept {
        if (asds_mode_active_) {
            return wave_predictor_.predict(time_s);
        }
        DeckPredictionCpp zero{};
        zero.valid = false;
        zero.target_time_s = time_s;
        zero.pos_enu_m = {0.0, 0.0, 0.0};
        zero.vel_enu_m_s = {0.0, 0.0, 0.0};
        zero.normal_enu = {0.0, 0.0, 1.0};
        zero.omega_world_rad_s = {0.0, 0.0, 0.0};
        zero.sigma_heave_m = 0.0;
        zero.sigma_vz_m_s = 0.0;
        zero.deck_tilt_deg = 0.0;
        return zero;
    }

    [[nodiscard]] double nominal_mass(const abi::EstimatedState3DCpp& est) const noexcept {
        return vehicle.booster_dry_mass_kg() + std::max(est.main_propellant_kg, 0.0) +
               std::max(est.rcs_propellant_kg, 0.0) +
               (est.upper_attached ? vehicle.upper_total_mass_kg : 0.0);
    }

    [[nodiscard]] double gravity_at(double altitude_m) const noexcept {
        if (gnc_v2.use_wgs84_gravity) {
            return earth::wgs84_normal_gravity(latitude_deg, altitude_m);
        }
        return earth::fast_gravity(altitude_m);
    }

    [[nodiscard]] Vec3 coriolis_at(double altitude_m, const Vec3& vel) const noexcept {
        if (gnc_v2.use_wgs84_gravity) {
            return earth::wgs84_coriolis_and_transport_enu(
                altitude_m, vel, latitude_deg, coriolis_enabled, planar_coriolis_only
            );
        }
        return forces::compute_coriolis_and_centrifugal_3d(
            altitude_m, vel, latitude_deg, coriolis_enabled, planar_coriolis_only
        );
    }

    [[nodiscard]] abi::MassProperties3DCpp mass_props(
        double mass, double gear_ext, bool upper_attached, double rcs_kg
    ) const noexcept {
        if (gnc_v2.use_dual_tank_mass_props) {
            return abi::mass_properties_3d(
                mass,
                gear_ext,
                vehicle,
                upper_attached,
                0.0,
                1.0,
                -1.0,
                true,
                rcs_kg,
                &gnc_v2.dual_tank_geometry
            );
        }
        return abi::mass_properties_3d(
            mass, gear_ext, vehicle, upper_attached, 0.0, 1.0, -1.0, false, -1.0, nullptr
        );
    }

    [[nodiscard]] double engine_thrust_n(
        double throttle, double p_pa, int active_eng = 7
    ) const noexcept {
        if (throttle <= 0.0) return 0.0;
        if (vehicle.use_v60_core_physics) {
            const int n_act = std::clamp(active_eng > 0 ? active_eng : 7, 1, 7);
            const double th_per =
                clamp_val(throttle * (7.0 / static_cast<double>(n_act)), 0.0, 1.2);
            return static_cast<double>(n_act) *
                   forces::compute_single_engine_thrust_v60(
                       th_per,
                       p_pa,
                       vehicle.sea_level_thrust_n,
                       vehicle.nozzle_exit_area_m2,
                       vehicle.sea_level_isp_s,
                       1.0,
                       1.0
                   )
                       .thrust_n;
        }
        return throttle * (vehicle.sea_level_thrust_n +
                           vehicle.nozzle_exit_area_m2 * (101'325.0 - p_pa));
    }

    [[nodiscard]] double throttle_for_thrust_n(
        double thrust_cmd_n, double p_pa, int active_eng
    ) const noexcept {
        if (active_eng <= 0 || thrust_cmd_n <= 0.0) return 0.0;
        if (!vehicle.use_v60_core_physics) {
            const double full_t = engine_thrust_n(1.0, p_pa, 7);
            return vehicle.quantize_throttle(thrust_cmd_n / std::max(full_t, 1.0), active_eng);
        }
        const auto [lo, hi] = vehicle.throttle_bounds(active_eng);
        if (thrust_cmd_n <= engine_thrust_n(lo, p_pa, active_eng)) return lo;
        if (thrust_cmd_n >= engine_thrust_n(hi, p_pa, active_eng)) return hi;
        double a = lo, b = hi;
        for (int it = 0; it < 20; ++it) {
            const double mid = 0.5 * (a + b);
            if (engine_thrust_n(mid, p_pa, active_eng) < thrust_cmd_n) {
                a = mid;
            } else {
                b = mid;
            }
        }
        return 0.5 * (a + b);
    }

    [[nodiscard]] double engine_flow_kg_s(double throttle) const noexcept {
        if (throttle <= 0.0) return 0.0;
        return throttle * vehicle.sea_level_thrust_n / (vehicle.sea_level_isp_s * kG0);
    }

    [[nodiscard]] double foot_height_m(
        const abi::EstimatedState3DCpp& est, double cg_m
    ) const noexcept {
        const Mat3 r_wb = coords::quat_to_rotmat(est.quat_wxyz);
        if (gnc_v2.use_chopstick_catch) {
            return (est.pos_enu_m[2] + r_wb[8] * (gnc_v2.chopstick_pin_station_m - cg_m)) -
                   gnc_v2.chopstick_rail_height_m;
        }
        const double dep = clamp_val(est.gear_extension, 0.0, 1.0);
        const double span = vehicle.body_radius_m + dep * (vehicle.gear_half_span_m - vehicle.body_radius_m);
        const double f_st =
            vehicle.gear_anchor_station_m + dep * (vehicle.gear_foot_station_m - vehicle.gear_anchor_station_m);
        const double z_com = est.pos_enu_m[2];
        double min_h = std::numeric_limits<double>::infinity();
        const double dz_b = f_st - cg_m;
        for (const auto& [ux, uy] : abi::kLegUnitDirs) {
            const double hz = z_com + r_wb[6] * (ux * span) + r_wb[7] * (uy * span) + r_wb[8] * dz_b;
            if (hz < min_h) min_h = hz;
        }
        return min_h;
    }

    [[nodiscard]] Vec3 air_vel(const abi::EstimatedState3DCpp& est) const noexcept {
        const Vec3 w = forecast_wind->at(est.pos_enu_m[2], est.time_s);
        return {est.vel_enu_m_s[0] - w[0], est.vel_enu_m_s[1] - w[1], est.vel_enu_m_s[2] - w[2]};
    }

    [[nodiscard]] static Vec3 retro_dir(const Vec3& v_air, double min_vz = 20.0) noexcept {
        const Vec3 d{-v_air[0], -v_air[1], std::max(-v_air[2], min_vz)};
        const double n = std::max(norm3(d), 1e-9);
        return {d[0] / n, d[1] / n, d[2] / n};
    }

    [[nodiscard]] gnc::TrajectoryPredParams make_v100_tp(
        const abi::EstimatedState3DCpp& est, const gnc::TrajectoryPredParams& base
    ) const noexcept {
        gnc::TrajectoryPredParams tp = base;
        tp.use_v100_wind_eso = true;
        if (est.has_ascent_wind_profile) {
            tp.v100_ascent_wind_weight = asds_mode_active_ ? 0.35 : 0.80;
            tp.v100_asds_synoptic_only = asds_mode_active_;
            tp.v100_ascent_wind_knots_xy = est.ascent_wind_knots_xy_m_s;
        }
        if (est.has_eso_descent) {
            tp.v100_has_eso_wind = true;
            tp.v100_eso_wind_xy = est.eso_wind_resid_xy_m_s;
            tp.v100_eso_wind_alt_m = est.eso_wind_alt_m;
            tp.v100_eso_cd_scale = clamp_val(est.eso_cd_scale_est, 0.72, 1.32);
        }
        return tp;
    }

    [[nodiscard]] Vec3 predict_rtls_iip_3d(
        const abi::EstimatedState3DCpp& est,
        double burn_duration_s,
        const Vec2& b_dir_xy,
        bool include_entry_burn,
        double handoff_z_m,
        double dt,
        bool use_nav_bias
    ) noexcept {
        const double x = est.pos_enu_m[0], y = est.pos_enu_m[1], z = est.pos_enu_m[2];
        const double vx = est.vel_enu_m_s[0], vy = est.vel_enu_m_s[1], vz = est.vel_enu_m_s[2];
        const double mass = nominal_mass(est);
        const double t = est.time_s;

        double bx = 0.0, by = 0.0;
        if ((!gnc_v2.use_v100_sota_gnc) && use_nav_bias && est.engine_throttle < 0.02 &&
            z < 10'000.0) {
            const Mat3 r_wb0 = coords::quat_to_rotmat(est.quat_wxyz);
            const Vec3 v_air0 = air_vel(est);
            const Vec3 v_air_b0 = m3_tmul_v3(r_wb0, v_air0);
            const double v_perp0 = std::hypot(v_air_b0[0], v_air_b0[1]);
            const double alpha_b0_deg = rad2deg(std::atan2(v_perp0, std::max(-v_air_b0[2], 1.0)));
            const double zero_aoa_w = std::max(0.0, 1.0 - alpha_b0_deg / 7.0);
            bx = zero_aoa_w * clamp_val(est.accel_bias_world_m_s2[0], -1.6, 1.6);
            by = zero_aoa_w * clamp_val(est.accel_bias_world_m_s2[1], -1.6, 1.6);
        }

        double drag_scale_est = 1.0;
        if (gnc_v2.use_v100_sota_gnc && use_nav_bias && est.has_eso_descent) {
            drag_scale_est = clamp_val(est.eso_cd_scale_est, 0.72, 1.32);
            cached_drag_scale = drag_scale_est;
        } else if (use_nav_bias && est.engine_throttle < 0.02 && z < 22'000.0) {
            const Vec3 atm0 = forecast_atmo->at(z);
            const double t0_k = atm0[0], rho0 = atm0[2];
            const Vec3 w0 = forecast_wind->at(z, t);
            const double dx0 = vx - w0[0], dy0 = vy - w0[1];
            const double spd0 = std::sqrt(dx0 * dx0 + dy0 * dy0 + vz * vz);
            const double q0 = 0.5 * rho0 * spd0 * spd0;
            if (q0 > 1'500.0 && vz < -50.0) {
                const double m0 = spd0 / std::sqrt(1.4 * kRAir * t0_k);
                const double dm0 = (m0 - 1.0) / 0.2;
                const double c0 = 1.0 + vehicle.transonic_drag_rise * std::exp(-(dm0 * dm0));
                const double ax_area = kPi * vehicle.body_radius_m * vehicle.body_radius_m;
                const double fin_area_eff = 0.5 * vehicle.fin_installed_area_m2;
                const double f_nom_z =
                    q0 * (c0 * vehicle.axial_cd_descent * ax_area + fin_area_eff * vehicle.fin_base_cd) *
                    (-vz / spd0);
                const double a_nom_z = f_nom_z / std::max(mass, 1.0);
                if (a_nom_z > 2.5) {
                    drag_scale_est =
                        clamp_val(1.0 + est.accel_bias_world_m_s2[2] / a_nom_z, 0.75, 1.35);
                    cached_drag_scale = drag_scale_est;
                }
            }
        }

        gnc::TrajectoryPredParams tp_eff =
            gnc_v2.use_v100_sota_gnc ? make_v100_tp(est, traj_params) : traj_params;
        if (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0) {
            const double ts_iip = clamp_val(est.thrust_scale_est, 0.92, 1.08);
            tp_eff.sea_level_thrust_n *= ts_iip;
            tp_eff.nozzle_exit_area_m2 *= ts_iip;
        }
        if (gnc_v2.use_v65_smooth_gnc) {
            tp_eff.use_v65_rk2 = true;
            tp_eff.boostback_engines =
                fdir_enabled ? std::clamp(fdir.select_3eng_mask().second, 1, 3) : 3;
        }
        if (asds_mode_active_ &&
            est.main_propellant_kg > (vehicle.rcs_proportional_mode ? 3'000.0 : 3'800.0)) {
            tp_eff.entry_q_cutoff_pa = std::min(
                tp_eff.entry_q_cutoff_pa,
                vehicle.rcs_proportional_mode
                    ? 15'800.0
                    : (vehicle.use_v50_full_thermo_tvc ? 17'000.0 : 18'000.0)
            );
        } else if (vehicle.use_v50_full_thermo_tvc && (!asds_mode_active_) &&
                   est.main_propellant_kg >
                       (vehicle.rcs_proportional_mode
                            ? 3'000.0
                            : (gnc_v2.use_v82_zerohover_glide ? 3'800.0 : 5'000.0))) {
            const double q_rtls_iip =
                (gnc_v2.use_v82_zerohover_glide &&
                 effective_mission_mode() != abi::MissionModeId::DownrangeSplashdownAbort)
                    ? 16'500.0
                    : (vehicle.rcs_proportional_mode ? 17'000.0 : 19'000.0);
            tp_eff.entry_q_cutoff_pa = std::min(tp_eff.entry_q_cutoff_pa, q_rtls_iip);
        }
        if (asds_mode_active_ && phase == abi::PhaseId::EntryBurn) {
            tp_eff.entry_q_trigger_pa = tp_eff.entry_q_cutoff_pa;
            tp_eff.entry_heat_trigger_w_m2 = tp_eff.entry_heat_cutoff_w_m2;
        }
        return gnc::predict_rtls_iip_3d(
            {x, y, z},
            {vx, vy, vz},
            mass,
            t,
            est.engine_throttle,
            burn_duration_s,
            b_dir_xy,
            entry_burn_done,
            include_entry_burn,
            handoff_z_m,
            dt,
            bx,
            by,
            drag_scale_est,
            *forecast_atmo,
            *forecast_wind,
            tp_eff
        );
    }

    [[nodiscard]] static double meridian_roll_gain(const Vec4& cur_quat_wxyz) noexcept {
        const Mat3 r_wb =
            coords::quat_to_rotmat(coords::normalize_quat_wxyz(cur_quat_wxyz, true));
        const double zby = clamp_val(r_wb[5], -0.96, 0.96);
        const double s_mer = std::sqrt(std::max(1e-6, 1.0 - zby * zby));
        return std::abs(zby) / s_mer;
    }

    [[nodiscard]] static double meridian_roll_rate_ff(
        const Vec4& cur_quat_wxyz, const Vec3& om_b
    ) noexcept {
        const Mat3 r_wb =
            coords::quat_to_rotmat(coords::normalize_quat_wxyz(cur_quat_wxyz, true));
        const Vec3 xb{r_wb[0], r_wb[3], r_wb[6]};
        const Vec3 yb{r_wb[1], r_wb[4], r_wb[7]};
        const Vec3 zb{r_wb[2], r_wb[5], r_wb[8]};
        const double zby = zb[1];
        if (std::abs(zby) > 0.96) return 0.0;
        const double s_mer = std::sqrt(std::max(1e-6, 1.0 - zby * zby));
        const Vec3 y0{-zby * zb[0] / s_mer, (1.0 - zby * zby) / s_mer, -zby * zb[2] / s_mer};
        const Vec3 x0 = v3_cross(y0, zb);
        const Vec3 dot_zb{
            om_b[1] * xb[0] - om_b[0] * yb[0],
            om_b[1] * xb[1] - om_b[0] * yb[1],
            om_b[1] * xb[2] - om_b[0] * yb[2],
        };
        return (zby / s_mer) * (dot_zb[0] * x0[0] + dot_zb[1] * x0[1] + dot_zb[2] * x0[2]);
    }

    [[nodiscard]] static Vec3 zero_roll_carrot_dir(
        const Vec4& cur_quat_wxyz, const Vec3& target_dir_enu, double max_step_rad
    ) noexcept {
        const Mat3 r_wb =
            coords::quat_to_rotmat(coords::normalize_quat_wxyz(cur_quat_wxyz, true));
        Vec3 zb{r_wb[2], r_wb[5], r_wb[8]};
        const double zn = norm3(zb);
        zb = (zn > 1e-12) ? Vec3{zb[0] / zn, zb[1] / zn, zb[2] / zn} : Vec3{0.0, 0.0, 1.0};
        const double tn = norm3(target_dir_enu);
        const Vec3 td =
            (tn > 1e-12) ? Vec3{target_dir_enu[0] / tn, target_dir_enu[1] / tn, target_dir_enu[2] / tn}
                         : Vec3{0.0, 0.0, 1.0};
        const double c = clamp_val(zb[0] * td[0] + zb[1] * td[1] + zb[2] * td[2], -1.0, 1.0);
        const double ang = std::acos(c);
        if (ang <= max_step_rad) {
            return td;
        }
        Vec3 d_mid{};
        if (ang > kPi - 1e-4) {
            d_mid = {
                zb[0] * std::cos(max_step_rad),
                zb[1] * std::cos(max_step_rad),
                std::sin(max_step_rad),
            };
        } else {
            const double inv_s = 1.0 / std::sin(ang);
            const double w0 = std::sin(ang - max_step_rad) * inv_s;
            const double w1 = std::sin(max_step_rad) * inv_s;
            d_mid = {w0 * zb[0] + w1 * td[0], w0 * zb[1] + w1 * td[1], w0 * zb[2] + w1 * td[2]};
        }
        if (std::abs(d_mid[1]) > 0.72) {
            d_mid[2] += 0.65 * (std::abs(d_mid[1]) - 0.72);
        }
        const double mn = norm3(d_mid);
        return (mn > 1e-12) ? Vec3{d_mid[0] / mn, d_mid[1] / mn, d_mid[2] / mn} : td;
    }

    void plan_boostback_3d(const abi::EstimatedState3DCpp& est) noexcept {
        const bool non_east_az = (std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 1.0);
        const double az_bb = deg2rad(gnc_v2.launch_azimuth_deg);
        bool bb_fault_active = false;
        if (fdir_enabled) {
            for (bool ef : fdir.engine_failed) {
                if (ef) bb_fault_active = true;
            }
            for (bool fj : fdir.fin_jammed) {
                if (fj) bb_fault_active = true;
            }
        }
        const double asds_bb_bias =
            (gnc_v2.use_v82_zerohover_glide && (!bb_fault_active))
                ? 165.0
                : (vehicle.use_v50_full_thermo_tvc ? 165.0 : 0.0);
        const double rtls_bb_off =
            (gnc_v2.use_v82_zerohover_glide && (!bb_fault_active)) ? 520.0 : -150.0;
        const Vec2 target_xy =
            asds_mode_active_
                ? Vec2{
                      asds_target_xy_[0] + asds_bb_bias * std::sin(az_bb),
                      asds_target_xy_[1] + asds_bb_bias * std::cos(az_bb),
                  }
                : (non_east_az
                       ? Vec2{rtls_bb_off * std::sin(az_bb), rtls_bb_off * std::cos(az_bb)}
                       : Vec2{rtls_bb_off, 0.0});
        const double miss_tol =
            asds_mode_active_
                ? (vehicle.use_v50_full_thermo_tvc
                       ? (has_boost_started
                              ? (gnc_v2.use_v82_zerohover_glide ? 250.0 : 650.0)
                              : 1'200.0)
                       : 1'200.0)
                : settings.boostback_miss_tolerance_m;
        const Vec3 iip0 = predict_rtls_iip_3d(
            est, 0.0, boost_dir_xy, true, settings.glide_handoff_altitude_m, 0.40, false
        );
        const Vec2 miss_vec0{iip0[0] - target_xy[0], iip0[1] - target_xy[1]};
        const double miss_dist0 = std::hypot(miss_vec0[0], miss_vec0[1]);
        if (miss_dist0 <= miss_tol) {
            boost_end_s = est.time_s;
            next_replan_s = est.time_s + settings.boostback_replan_period_s;
            return;
        }

        auto clamp_asds_bdir = [&](Vec2& bd) noexcept {
            if (vehicle.use_v60_core_physics) return;
            if (!asds_mode_active_ && !non_east_az) return;
            const double max_by = asds_mode_active_ ? 0.82 : 0.90;
            if (std::abs(bd[1]) > max_by) {
                const double sc = max_by / std::abs(bd[1]);
                bd[0] *= sc;
                bd[1] *= sc;
            }
        };

        Vec2 b_dir{-miss_vec0[0] / miss_dist0, -miss_vec0[1] / miss_dist0};
        clamp_asds_bdir(b_dir);
        if (gnc_v2.use_v65_smooth_gnc && phase == abi::PhaseId::Boostback) {
            boost_dir_target_xy_ = b_dir;
            has_boost_dir_target_ = true;
        } else {
            boost_dir_xy = b_dir;
            boost_dir_target_xy_ = b_dir;
            has_boost_dir_target_ = true;
        }

        auto eval_proj = [&](double dur) noexcept -> double {
            const Vec3 iip = predict_rtls_iip_3d(
                est, dur, b_dir, true, settings.glide_handoff_altitude_m, 0.40, false
            );
            const double mx = iip[0] - target_xy[0];
            const double my = iip[1] - target_xy[1];
            return mx * (-b_dir[0]) + my * (-b_dir[1]);
        };

        constexpr std::array<double, 7> kLimsRtls = {4.0, 10.0, 18.0, 28.0, 40.0, 54.0, 70.0};
        constexpr std::array<double, 8> kLimsAsds = {1.5, 4.0, 10.0, 18.0, 28.0, 40.0, 54.0, 70.0};
        auto solve_dur = [&]() noexcept -> double {
            double prev_t = 0.0;
            double prev_val = eval_proj(0.0);
            if (!asds_mode_active_) {
                const bool v90_bb =
                    vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0;
                double best_t = 0.0;
                double best_abs = std::abs(prev_val);
                for (double lim : kLimsRtls) {
                    const double val = eval_proj(lim);
                    if (std::abs(val) < best_abs) {
                        best_abs = std::abs(val);
                        best_t = lim;
                    }
                    if (prev_val * val <= 0.0) {
                        return brentq_cpp(eval_proj, prev_t, lim, prev_val, val, 0.02, 20);
                    }
                    prev_t = lim;
                    prev_val = val;
                }
                // v9.0: never return an infinite-loop 28 s fallback when IIP cannot cross zero
                return v90_bb ? best_t : 28.0;
            }
            double best_t = 0.0;
            double best_abs = std::abs(prev_val);
            for (double lim : kLimsAsds) {
                const double val = eval_proj(lim);
                if (std::abs(val) < best_abs) {
                    best_abs = std::abs(val);
                    best_t = lim;
                }
                if (prev_val * val <= 0.0) {
                    return brentq_cpp(eval_proj, prev_t, lim, prev_val, val, 0.02, 20);
                }
                prev_t = lim;
                prev_val = val;
            }
            return std::min(best_t, 12.0);
        };
        double dur = solve_dur();

        const int n_ref_iters =
            (asds_mode_active_ && phase != abi::PhaseId::Boostback) ? 4 : 1;
        Vec2 eff_miss = miss_vec0;
        for (int r_it = 0; r_it < n_ref_iters; ++r_it) {
            const Vec3 iip_r = predict_rtls_iip_3d(
                est, dur, b_dir, true, settings.glide_handoff_altitude_m, 0.40, false
            );
            const Vec2 res_vec{iip_r[0] - target_xy[0], iip_r[1] - target_xy[1]};
            const double res_norm = std::hypot(res_vec[0], res_vec[1]);
            if (dur <= 1.0 || res_norm <= (r_it == 0 ? 40.0 : 180.0)) {
                break;
            }
            eff_miss = {eff_miss[0] + 0.85 * res_vec[0], eff_miss[1] + 0.85 * res_vec[1]};
            const double eff_norm = std::hypot(eff_miss[0], eff_miss[1]);
            if (eff_norm <= 1e-6) {
                break;
            }
            const Vec2 b_new{-eff_miss[0] / eff_norm, -eff_miss[1] / eff_norm};
            const double b_n0 = std::max(std::hypot(b_dir[0], b_dir[1]), 1e-9);
            const Vec2 b_u{b_dir[0] / b_n0, b_dir[1] / b_n0};
            const double dot_b =
                clamp_val(b_u[0] * b_new[0] + b_u[1] * b_new[1], -1.0, 1.0);
            const double cross_b = b_u[0] * b_new[1] - b_u[1] * b_new[0];
            const double max_d_ang =
                asds_mode_active_ ? (phase == abi::PhaseId::Boostback ? 0.04 : 0.80) : 0.30;
            const double d_ang = clamp_val(std::atan2(cross_b, dot_b), -max_d_ang, max_d_ang);
            const double cy = std::cos(d_ang), sy = std::sin(d_ang);
            const double bx_n = cy * b_u[0] - sy * b_u[1];
            const double by_n = sy * b_u[0] + cy * b_u[1];
            const double bn = std::hypot(bx_n, by_n);
            b_dir = {bx_n / bn, by_n / bn};
            clamp_asds_bdir(b_dir);
            if (gnc_v2.use_v65_smooth_gnc && phase == abi::PhaseId::Boostback) {
                boost_dir_target_xy_ = b_dir;
                has_boost_dir_target_ = true;
            } else {
                boost_dir_xy = b_dir;
                boost_dir_target_xy_ = b_dir;
                has_boost_dir_target_ = true;
            }
            if (res_norm > 150.0) {
                dur = solve_dur();
            }
        }
        if (asds_mode_active_ && gnc_v2.use_block2_margin_hardening) {
            // v9.1 ASDS carries 8,500 kg MECO reserve (Loop 10 optimal for fixed 315 km barge);
            // 5,800 kg floor preserves >= 800 kg landing reserve while finishing S5 boostbacks.
            const double bb_prop_floor =
                (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0)
                    ? 5'800.0
                    : (gnc_v2.use_v82_zerohover_glide ? 8'800.0 : 9'600.0);
            if (est.main_propellant_kg < bb_prop_floor) {
                dur = 0.0;
            } else if (has_boost_started) {
                const double bb_used = std::max(0.0, est.time_s - boost_started_s);
                dur = std::min(dur, std::max(0.0, 32.0 - bb_used));
            } else {
                dur = std::min(dur, 32.0);
            }
        } else if ((!asds_mode_active_) && vehicle.rcs_proportional_mode &&
                   vehicle.ascent_slender_lift_slope > 0.0) {
            // v9.1 RTLS: hard recovery propellant reserve floor + 78 s boostback cap
            // so dispersed low-thrust flights complete return without draining Entry+Landing reserve.
            constexpr double kV90RtlsBbPropFloorKg = 2'450.0;
            constexpr double kV90RtlsBbMaxDurS = 78.0;
            if (est.main_propellant_kg < kV90RtlsBbPropFloorKg) {
                dur = 0.0;
            } else if (has_boost_started) {
                const double bb_used = std::max(0.0, est.time_s - boost_started_s);
                dur = std::min(dur, std::max(0.0, kV90RtlsBbMaxDurS - bb_used));
            } else {
                dur = std::min(dur, kV90RtlsBbMaxDurS);
            }
        }
        boost_end_s = est.time_s + dur;
        next_replan_s = est.time_s + settings.boostback_replan_period_s;
    }

    [[nodiscard]] Allocation3DOutputCpp attitude_allocate_3d(
        const abi::EstimatedState3DCpp& est,
        const Vec4& target_quat_wxyz,
        double throttle_cmd,
        const AttAllocOpts& opts = AttAllocOpts{}
    ) const noexcept {
        const auto& s = settings;
        const double mass = nominal_mass(est);
        const auto mp = mass_props(mass, est.gear_extension, est.upper_attached, est.rcs_propellant_kg);
        const double cg = mp.cg_station_m;
        const Vec3 i_low{
            0.97 * mp.inertia_diag_kg_m2[0],
            0.97 * mp.inertia_diag_kg_m2[1],
            0.97 * mp.inertia_diag_kg_m2[2],
        };
        const Vec4 q_est = coords::normalize_quat_wxyz(est.quat_wxyz, true);
        const Mat3 r_wb = coords::quat_to_rotmat(q_est);
        const Vec3& om_b = est.omega_body_rad_s;

        const Vec3 atm_a = forecast_atmo->at(est.pos_enu_m[2]);
        const double t_k_a = atm_a[0], p_pa_a = atm_a[1], rho_a = atm_a[2];
        const int cur_eng_a = est.active_engines > 0 ? est.active_engines : 7;
        int cmd_eng_a = cur_eng_a;
        if (opts.has_engine_mask_7) {
            int cnt = 0;
            for (bool b : opts.engine_mask_7) {
                if (b) ++cnt;
            }
            if (cnt > 0) cmd_eng_a = cnt;
        }
        const double cur_t = engine_thrust_n(est.engine_throttle, p_pa_a, cur_eng_a);
        const double cmd_t = engine_thrust_n(throttle_cmd, p_pa_a, cmd_eng_a);
        const double fut_t =
            cmd_t + (cur_t - cmd_t) * std::exp(-s.control_dt_s / vehicle.nominal_engine_tau_s);

        double srp_drag_mult = 1.0;
        double srp_cp_shift = 0.0;
        if (gnc_v2.use_srp_iip_feedforward && (!est.upper_attached) && est.engine_throttle >= 1e-3) {
            const double t_srp_mid = (throttle_cmd > 1e-3) ? (0.5 * (cur_t + fut_t)) : cur_t;
            if (t_srp_mid > 1.0) {
                const Vec3 v_air_s = air_vel(est);
                const double spd_s = norm3(v_air_s);
                if (spd_s > 1.0) {
                    const double q_s = 0.5 * rho_a * spd_s * spd_s;
                    const double mach_s = spd_s / std::sqrt(1.4 * kRAir * t_k_a);
                    const double vz_b_s =
                        r_wb[2] * v_air_s[0] + r_wb[5] * v_air_s[1] + r_wb[8] * v_air_s[2];
                    srp_drag_mult = sys::srp_nominal_drag_multiplier(
                        mach_s, vz_b_s, t_srp_mid, q_s, vehicle.body_radius_m,
                        gnc_v2.srp_nominal_eta, false
                    );
                    srp_cp_shift = sys::srp_nominal_cp_shift_m(
                        mach_s, vz_b_s, t_srp_mid, q_s, vehicle.body_radius_m, -1.4, 2.0, false
                    );
                }
            }
        }

        const auto ba = forces::compute_body_aero_3d(
            est.pos_enu_m[2],
            est.vel_enu_m_s,
            r_wb,
            om_b,
            cg,
            *forecast_atmo,
            *forecast_wind,
            est.time_s,
            force_params,
            1.0,
            est.upper_attached,
            {0.0, 0.0, 0.0},
            srp_drag_mult,
            srp_cp_shift,
            {0.0, 0.0, 0.0}
        );
        Vec3 btau_b = ba.tau_body_nm;
        const double q_pa = ba.q_pa;
        const bool passive_low_q_fins =
            gnc_v2.use_block2_margin_hardening && (!est.upper_attached) &&
            est.fin_extension >= 0.05 &&
            (q_pa < vehicle.fin_control_min_q_pa || (opts.force_passive_fins && q_pa < 180.0));
        if (passive_low_q_fins) {
            const auto fa_lo = forces::compute_fins_aero_3d(
                est.pos_enu_m[2],
                est.vel_enu_m_s,
                r_wb,
                om_b,
                cg,
                est.fin_deflection_rad,
                est.fin_extension,
                *forecast_atmo,
                *forecast_wind,
                est.time_s,
                force_params,
                1.0,
                false,
                {0.0, 0.0, 0.0},
                {0.0, 0.0, 0.0}
            );
            btau_b = v3_add(btau_b, fa_lo.tau_body_nm);
        }

        const Vec4 q_des = coords::normalize_quat_wxyz(target_quat_wxyz, true);
        Vec3 err_vec{0.0, 0.0, 0.0};
        if (vehicle.use_v60_core_physics && opts.roll_rate_damp_only) {
            // L7.1: Exact minimum-angle 2-axis eigenaxis pointing error + pure omega_z damping
            const Mat3 r_des = coords::quat_to_rotmat(q_des);
            const Vec3 z_des{r_des[2], r_des[5], r_des[8]};
            const Vec3 d_b = m3_tmul_v3(r_wb, z_des);
            const double s_xy = std::hypot(d_b[0], d_b[1]);
            const double ang = std::atan2(s_xy, clamp_val(d_b[2], -1.0, 1.0));
            if (s_xy > 1e-6) {
                err_vec = {ang * (-d_b[1] / s_xy), ang * (d_b[0] / s_xy), 0.0};
            } else if (d_b[2] < 0.0) {
                err_vec = {0.0, kPi, 0.0};
            } else {
                err_vec = {0.0, 0.0, 0.0};
            }
        } else {
            Vec4 q_err = coords::quat_multiply_wxyz(coords::quat_conjugate_wxyz(q_est), q_des);
            if (q_err[0] < 0.0) {
                q_err = {-q_err[0], -q_err[1], -q_err[2], -q_err[3]};
            }
            const double roll_err_now =
                vehicle.use_v60_core_physics
                    ? -coords::roll_angle_az_rad(q_est, gnc_v2.launch_azimuth_deg)
                    : -coords::roll_angle_rad(q_est);
            err_vec = {2.0 * q_err[1], 2.0 * q_err[2], roll_err_now};
        }

        const double r_lim_xy = deg2rad(opts.has_rate_limit ? opts.rate_limit_deg_s : s.attitude_rate_limit_deg_s);
        double a_lim_xy = deg2rad(opts.has_accel_limit ? opts.accel_limit_deg_s2 : s.attitude_accel_limit_deg_s2);
        if (opts.high_q_guard && (!est.upper_attached) && q_pa >= s.high_q_threshold_pa) {
            a_lim_xy = std::min(a_lim_xy, deg2rad(s.high_q_accel_limit_deg_s2));
        }
        const double r_lim_z =
            deg2rad(opts.has_roll_rate_limit ? opts.roll_rate_limit_deg_s : s.roll_rate_limit_deg_s);
        const Vec3 r_lims{r_lim_xy, r_lim_xy, r_lim_z};

        bool any_fj = false;
        bool any_eo = false;
        if (fdir_enabled) {
            for (bool b : fdir.fin_jammed) {
                if (b) any_fj = true;
            }
            for (bool b : fdir.engine_failed) {
                if (b) any_eo = true;
            }
        }
        double roll_a_lim_deg = s.roll_accel_limit_deg_s2;
        if (fdir_enabled && any_fj && fdir.has_fj_time && q_pa >= 8'000.0 &&
            ((est.time_s - fdir.fin_jam_detected_time_s) <=
                 (vehicle.use_v50_full_thermo_tvc ? 2.50 : 1.25) ||
             (vehicle.use_v50_full_thermo_tvc && q_pa >= 15'500.0))) {
            const double roll_urge_fj = smoothstep((std::abs(rad2deg(err_vec[2])) - 1.7) / 1.3);
            roll_a_lim_deg = std::min(roll_a_lim_deg, 0.85 + 1.55 * roll_urge_fj);
        }
        if (opts.ign_roll_guard) {
            const double roll_urge_ign = smoothstep((std::abs(rad2deg(err_vec[2])) - 1.5) / 1.5);
            const double ign_roll_cap =
                (gnc_v2.use_v82_zerohover_glide && q_pa > 6'000.0)
                    ? ((asds_mode_active_
                            ? (vehicle.rcs_proportional_mode ? 0.25 : 0.35)
                            : 0.65) +
                       ((vehicle.rcs_proportional_mode && asds_mode_active_) ? 1.00 : 1.45) *
                           roll_urge_ign)
                    : ((gnc_v2.use_v70_ground_vortex_ff && opts.allow_fin && q_pa > 2'500.0)
                           ? (1.80 + 1.20 * roll_urge_ign)
                           : (0.25 + 2.75 * roll_urge_ign));
            roll_a_lim_deg = std::min(roll_a_lim_deg, ign_roll_cap);
        }
        if (opts.has_roll_accel_limit) {
            roll_a_lim_deg = std::min(roll_a_lim_deg, opts.roll_accel_limit_deg_s2);
        }
        const Vec3 a_lims{a_lim_xy, a_lim_xy, deg2rad(roll_a_lim_deg)};

        const double fb_lim_xy =
            opts.has_fb_rate_limit ? std::min(r_lim_xy, deg2rad(opts.fb_rate_limit_deg_s)) : r_lim_xy;
        const Vec3 fb_lims{fb_lim_xy, fb_lim_xy, r_lim_z};
        Vec3 des_r_vec{0.0, 0.0, 0.0};
        Vec3 des_alpha{0.0, 0.0, 0.0};
        Vec3 kd_used{1.0, 1.0, 2.0};
        for (std::size_t ax = 0; ax < 3; ++ax) {
            const double e = err_vec[ax];
            const double stop_r = std::sqrt(2.0 * 0.78 * a_lims[ax] * std::abs(e));
            double kp = 0.0, kd = 0.0;
            if (gnc_v2.use_structural_filter) {
                if (vehicle.use_v60_core_physics) {
                    // B04: v6.0.0 12-regime honest CSI-certified gains
                    // (all 12 regimes GM>=8.0 dB, PM>=50 deg, Ms<=1.75, F1/F2<=-10 dB)
                    if (ax == 2) {
                        kp = 1.10;
                        kd = 2.70;
                    } else if (est.upper_attached) {
                        if (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0) {
                            // Phase 2 Nyquist-certified q-scheduled ascent gains for statically
                            // unstable nose-CP (25.5 m) + linear lift (C_N_alpha=2.0):
                            // GM_lo>=+10.5 dB (+1.5 dB @ 0% FF), GM_hi>=+7.9 dB, PM>=41.6 deg, F1<=-11.5 dB.
                            const double u_q_asc = clamp_val(q_pa / 34'000.0, 0.0, 1.0);
                            kp = 0.35 + 0.37 * u_q_asc;
                            kd = 1.12 + 0.43 * u_q_asc;
                        } else {
                            // Post-kick-only subsonic alignment boost (strictly t_asc >= t_kick_end-0.3
                            // and q in [6.5, 12.5] kPa, z < 2.2 km): zero gravity-turn perturbation!
                            kp = 0.30 + 0.30 * opts.subsonic_align_w;
                            kd = 1.08 + 0.42 * opts.subsonic_align_w;
                        }
                    } else {
                        kp = 0.48 + 0.44 * opts.v90_term_kp_w;
                        kd = ((gnc_v2.use_block2_margin_hardening && opts.has_fb_rate_limit)
                                  ? (asds_mode_active_
                                         ? (1.85 + opts.xy_kd_boost)
                                         : (1.80 + (gnc_v2.use_v100_sota_gnc ? opts.xy_kd_boost
                                                                           : 0.0)))
                                  : 1.42) +
                             0.55 * opts.v90_term_kp_w;
                    }
                } else if (ax == 2) {
                    kp = gnc_v2.use_block2_margin_hardening ? 1.35 : 1.20;
                    kd = gnc_v2.use_block2_margin_hardening ? 3.10 : 2.50;
                } else if (est.upper_attached) {
                    kp = gnc_v2.use_block2_margin_hardening ? 0.38 : 0.40;
                    kd = gnc_v2.use_block2_margin_hardening ? 1.15 : 1.20;
                } else {
                    kp = 0.55;
                    kd = (gnc_v2.use_block2_margin_hardening && opts.has_fb_rate_limit)
                             ? (asds_mode_active_ ? 2.45 : 2.25)
                             : 1.65;
                }
            } else {
                kp = (ax == 2) ? 3.2 : 1.8;
                kd = (ax == 2) ? 5.5 : 4.2;
            }
            kd_used[ax] = kd;
            const double fb_r =
                (e >= 0.0 ? 1.0 : -1.0) * std::min({fb_lims[ax], kp * std::abs(e), stop_r});
            des_r_vec[ax] =
                clamp_val(opts.target_omega_body_rad_s[ax] + fb_r, -r_lims[ax], r_lims[ax]);
        }
        if (gnc_v2.use_v65_smooth_gnc) {
            const double r_xy_n = std::hypot(des_r_vec[0], des_r_vec[1]);
            if (r_xy_n > r_lim_xy && r_xy_n > 1e-12) {
                const double sc_r = r_lim_xy / r_xy_n;
                des_r_vec[0] *= sc_r;
                des_r_vec[1] *= sc_r;
            }
        }
        for (std::size_t ax = 0; ax < 3; ++ax) {
            des_alpha[ax] =
                clamp_val(kd_used[ax] * (des_r_vec[ax] - om_b[ax]), -a_lims[ax], a_lims[ax]);
        }

        const double xy_norm = std::hypot(des_alpha[0], des_alpha[1]);
        if (xy_norm > a_lim_xy && xy_norm > 1e-12) {
            des_alpha[0] *= a_lim_xy / xy_norm;
            des_alpha[1] *= a_lim_xy / xy_norm;
        }
        const double alpha_norm = norm3(des_alpha);
        double max_vec_acc_deg = std::min(opts.accel_guard_deg_s2, 3.6);
        if (vehicle.rcs_proportional_mode && (!est.upper_attached)) {
            // Phase 2 v9.0 (SpaceX 15 deg/s^2 recovery limit, M90=13.5 deg/s^2): NEVER override
            // phase-specific opts.accel_guard_deg_s2 upward (protects vacuum flip rate <= 13.5 d/s),
            // only remove the legacy 1.7-2.0 deg/s^2 high-q powered-descent choke.
            const double hi_q_pwr_v90 =
                (throttle_cmd > 0.05 && q_pa >= 1'500.0)
                    ? smoothstep((q_pa - 1'500.0) / 3'500.0)
                    : 0.0;
            const double v101_vb_ceil =
                (gnc_v2.use_v100_sota_gnc && opts.has_thrust_tilt && q_pa < 600.0) ? 8.2 : 5.5;
            max_vec_acc_deg = std::min(opts.accel_guard_deg_s2, v101_vb_ceil - 1.0 * hi_q_pwr_v90);
        } else {
            const double thr_hiq_min = vehicle.use_v50_full_thermo_tvc ? 0.05 : 0.20;
            if (gnc_v2.use_block2_margin_hardening && (!est.upper_attached) &&
                throttle_cmd > thr_hiq_min && q_pa >= 1'500.0) {
                const double hi_q_pwr = smoothstep((q_pa - 1'500.0) / 3'500.0);
                if (vehicle.use_v50_full_thermo_tvc) {
                    max_vec_acc_deg = std::min(max_vec_acc_deg, 2.00 - 0.30 * hi_q_pwr);
                } else {
                    max_vec_acc_deg = std::min(max_vec_acc_deg, 2.35 - 0.35 * hi_q_pwr);
                }
            }
        }
        const double max_vec_acc = deg2rad(max_vec_acc_deg);
        if (alpha_norm > max_vec_acc && alpha_norm > 1e-12) {
            const double sc_v = max_vec_acc / alpha_norm;
            des_alpha = {des_alpha[0] * sc_v, des_alpha[1] * sc_v, des_alpha[2] * sc_v};
        }

        const Vec3 gyro_ff{
            (i_low[2] - i_low[1]) * om_b[1] * om_b[2],
            (i_low[0] - i_low[2]) * om_b[2] * om_b[0],
            (i_low[1] - i_low[0]) * om_b[0] * om_b[1],
        };
        Vec3 tb = est.torque_bias_body_nm;
        if (!opts.use_xy_torque_bias) {
            tb[0] = 0.0;
            tb[1] = 0.0;
        }
        if (vehicle.rcs_proportional_mode && est.upper_attached && (!any_eo)) {
            tb[2] = 0.0;
        }
        if ((fdir_enabled && any_fj && fdir.has_fj_time &&
             (est.time_s - fdir.fin_jam_detected_time_s) <= 1.05) ||
            opts.ign_roll_guard) {
            tb[2] = 0.0;
        }
        if (fdir_enabled && any_eo && fdir.has_eo_time &&
            (est.time_s - fdir.engine_out_detected_time_s) <= 0.40) {
            tb[0] = 0.0;
            tb[1] = 0.0;
        }
        if (fdir_enabled && opts.has_engine_mask_7 && est.engine_throttle >= 1e-3) {
            const double t_asym = (throttle_cmd > 1e-3) ? (0.5 * (cur_t + fut_t)) : cur_t;
            const double full_t_a = engine_thrust_n(1.0, p_pa_a);
            if (t_asym > 1.0 || full_t_a > 1.0) {
                const Vec3 asym_ff = fdir.causal_asymmetric_torque_ff_nm(
                    opts.engine_mask_7, t_asym, full_t_a, est.gimbal_rad
                );
                btau_b = v3_add(btau_b, asym_ff);
            }
        }

        if (vehicle.use_v60_core_physics && fdir_enabled && fdir.gimbal_jammed && cur_t > 1.0) {
            // L10.1: Feed forward stuck-gimbal disturbing torque so fins + RCS cancel it cleanly
            const double gy_j = fdir.gimbal_jam_rad[0];
            const double gx_j = fdir.gimbal_jam_rad[1];
            const double gm_j = std::hypot(gy_j, gx_j);
            const double sm_j = (gm_j > 1e-12) ? (std::sin(gm_j) / gm_j) : 1.0;
            const double lev_j = cg - vehicle.nozzle_station_m;
            btau_b[0] += lev_j * cur_t * gx_j * sm_j;
            btau_b[1] += -lev_j * cur_t * gy_j * sm_j;
        }
        btau_b = v3_add(btau_b, opts.extra_bg_torque_body_nm);

        const Vec3 req_tau{
            i_low[0] * des_alpha[0] + gyro_ff[0] - btau_b[0] - tb[0],
            i_low[1] * des_alpha[1] + gyro_ff[1] - btau_b[1] - tb[1],
            i_low[2] * des_alpha[2] + gyro_ff[2] - btau_b[2] - tb[2],
        };
        const Vec3 bg_tau{
            btau_b[0] - gyro_ff[0] + tb[0],
            btau_b[1] - gyro_ff[1] + tb[1],
            btau_b[2] - gyro_ff[2] + tb[2],
        };

        const bool tvc_jammed = vehicle.use_v60_core_physics && fdir_enabled && fdir.gimbal_jammed;
        const double sizing_t =
            (tvc_jammed || throttle_cmd <= 1e-3 ||
             (est.engine_throttle < 1e-3 && throttle_cmd > 0.0))
                ? 0.0
                : std::max(cur_t, fut_t);

        const Vec3 v_air_w = air_vel(est);
        const Vec3 v_air_b = m3_tmul_v3(r_wb, v_air_w);
        double ax_ret = 0.0, ay_ret = 0.0;
        if (v_air_b[2] < 0.0) {
            ax_ret = std::atan2(v_air_b[0], std::max(-v_air_b[2], 1e-3));
            ay_ret = std::atan2(v_air_b[1], std::max(-v_air_b[2], 1e-3));
        }

        Allocation3DInputCpp alloc_in{};
        alloc_in.requested_torque_body_nm = req_tau;
        alloc_in.background_torque_body_nm = bg_tau;
        alloc_in.inertia_diag_kg_m2 = i_low;
        alloc_in.lever_arm_m = cg - vehicle.nozzle_station_m;
        alloc_in.sizing_thrust_n = sizing_t;
        alloc_in.fin_arm_z_m = vehicle.fin_station_m - cg;
        alloc_in.dynamic_pressure_pa = q_pa;
        alloc_in.fin_extension = passive_low_q_fins ? 0.0 : est.fin_extension;
        alloc_in.alpha_retro_xy_rad = {ax_ret, ay_ret};
        alloc_in.rcs_available = (est.rcs_propellant_kg > 0.0);
        alloc_in.allow_fin_allocation =
            opts.allow_fin && (!passive_low_q_fins) && (est.fin_extension >= 0.05);
        alloc_in.has_thrust_tilt_cmd = opts.has_thrust_tilt;
        alloc_in.thrust_tilt_cmd_body_xy = opts.thrust_tilt_cmd_body_xy;
        alloc_in.current_gimbal_rad = est.gimbal_rad;
        alloc_in.current_thrust_n = cur_t;
        alloc_in.control_dt_s = s.control_dt_s;
        alloc_in.angular_accel_guard_deg_s2 = opts.accel_guard_deg_s2;
        alloc_in.rcs_deadband_nm = opts.rcs_deadband_nm;
        alloc_in.gimbal_soft_limit_rad = opts.gimbal_soft_limit_rad;
        alloc_in.vb_gimbal_max_step_deg =
            opts.has_vb_gimbal_step
                ? opts.vb_gimbal_max_step_deg
                : (gnc_v2.use_structural_filter ? 1.0 : 1.6);
        if (gnc_v2.use_v82_zerohover_glide &&
            (asds_mode_active_ ||
             (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0)) &&
            opts.has_thrust_tilt && (!tvc_jammed)) {
            Vec2 g_pred = gimbal_model_rad_;
            if (gim_q_count_ > 0) {
                const double dt_gp = 0.5 * s.control_dt_s;
                const double a_gp = 1.0 - std::exp(-dt_gp / std::max(vehicle.gimbal_tau_s, 1e-4));
                const double max_gp = deg2rad(vehicle.gimbal_rate_deg_s) * dt_gp;
                const double g_lim_p = deg2rad(vehicle.gimbal_limit_deg);
                for (std::size_t qi = 0; qi < gim_q_count_; ++qi) {
                    const Vec2& u_gp = gimbal_cmd_queue_[(gim_q_head_ + qi) % kGimQueueCap];
                    for (int sub = 0; sub < 2; ++sub) {
                        for (std::size_t j = 0; j < 2; ++j) {
                            const double dg = clamp_val((u_gp[j] - g_pred[j]) * a_gp, -max_gp, max_gp);
                            g_pred[j] = clamp_val(g_pred[j] + dg, -g_lim_p, g_lim_p);
                        }
                        const double gn = std::hypot(g_pred[0], g_pred[1]);
                        if (gn > g_lim_p && gn > 1e-12) {
                            g_pred[0] *= g_lim_p / gn;
                            g_pred[1] *= g_lim_p / gn;
                        }
                    }
                }
            }
            alloc_in.has_vb_gimbal_model = true;
            alloc_in.vb_gimbal_model_rad = g_pred;
            alloc_in.vb_rcs_valve_tau_s =
                vehicle.use_v50_full_thermo_tvc ? vehicle.eff_rcs_valve_tau() : 0.0;
        }

        bool has_h_fin_start = false;
        Vec4 h_fin_start{0.0, 0.0, 0.0, 0.0};
        if ((!est.upper_attached) && (!passive_low_q_fins) && est.fin_extension >= 0.05 &&
            q_pa >= vehicle.fin_control_min_q_pa) {
            const double ref_lim_op = gnc_v2.use_v70_ground_vortex_ff
                                          ? deg2rad(vehicle.fin_deflection_limit_deg)
                                          : 0.25;
            const double dx_ref = clamp_val(ax_ret, -ref_lim_op, ref_lim_op);
            const double dy_ref = clamp_val(ay_ret, -ref_lim_op, ref_lim_op);
            const double u_fin = deg2rad(1.0);

            auto eval_fin = [&](const Vec4& d4) noexcept -> Vec3 {
                return forces::compute_fins_aero_3d(
                           est.pos_enu_m[2],
                           est.vel_enu_m_s,
                           r_wb,
                           om_b,
                           cg,
                           d4,
                           est.fin_extension,
                           *forecast_atmo,
                           *forecast_wind,
                           est.time_s,
                           force_params,
                           1.0,
                           false,
                           {0.0, 0.0, 0.0},
                           {0.0, 0.0, 0.0}
                )
                    .tau_body_nm;
            };

            if (any_fj && fdir_enabled) {
                const auto& jam_m = fdir.fin_jammed;
                const auto& jam_a = fdir.fin_jam_angles_rad;
                const double f_lim_op = deg2rad(vehicle.fin_deflection_limit_deg);
                if (gnc_v2.use_structural_filter) {
                    has_h_fin_start = true;
                    h_fin_start = fin_model_rad_;
                    if (fin_q_count_ > 0) {
                        const double dt_h = 0.5 * s.control_dt_s;
                        const double a_h = 1.0 - std::exp(-dt_h / vehicle.fin_actuator_tau_s);
                        const double max_h = deg2rad(vehicle.fin_deflection_rate_deg_s) * dt_h;
                        for (std::size_t qi = 0; qi < fin_q_count_; ++qi) {
                            const Vec4& u_pend = fin_cmd_queue_[(fin_q_head_ + qi) % kFinQueueCap];
                            for (std::size_t j_h = 0; j_h < 4; ++j_h) {
                                if (jam_m[j_h]) continue;
                                double v_h = h_fin_start[j_h];
                                for (int sub = 0; sub < 2; ++sub) {
                                    const double step_h =
                                        clamp_val((u_pend[j_h] - v_h) * a_h, -max_h, max_h);
                                    v_h = clamp_val(v_h + step_h, -f_lim_op, f_lim_op);
                                }
                                h_fin_start[j_h] = v_h;
                            }
                        }
                    }
                }
                Vec4 d_base{};
                for (std::size_t j = 0; j < 4; ++j) {
                    if (jam_m[j]) {
                        d_base[j] = jam_a[j];
                    } else if (has_h_fin_start) {
                        d_base[j] = h_fin_start[j];
                    } else {
                        d_base[j] = clamp_val(est.fin_deflection_rad[j], -f_lim_op, f_lim_op);
                    }
                }
                const Vec3 t_ref = eval_fin(d_base);
                std::array<double, 12> jac{};
                for (std::size_t j = 0; j < 4; ++j) {
                    Vec4 dp = d_base;
                    Vec4 dm = d_base;
                    dp[j] += u_fin;
                    dm[j] -= u_fin;
                    const Vec3 tp = eval_fin(dp);
                    const Vec3 tm = eval_fin(dm);
                    const double inv2u = 1.0 / (2.0 * u_fin);
                    jac[0 * 4 + j] = (tp[0] - tm[0]) * inv2u;
                    jac[1 * 4 + j] = (tp[1] - tm[1]) * inv2u;
                    jac[2 * 4 + j] = (tp[2] - tm[2]) * inv2u;
                }
                alloc_in.has_fin_jacobian_3x4 = true;
                alloc_in.fin_jacobian_3x4 = jac;
                alloc_in.has_fin_ref = true;
                alloc_in.fin_ref_deflection_rad = d_base;
                alloc_in.fin_ref_torque_body_nm = t_ref;
                alloc_in.has_fin_jammed_mask = true;
                alloc_in.fin_jammed_mask = jam_m;
                alloc_in.fin_jammed_angles_rad = jam_a;
            } else if (gnc_v2.use_v82_zerohover_glide && gnc_v2.use_v65_allocator) {
                // v8.2: Exact 3x4 Fin Jacobian around live operating point captures leeward
                // wake-shadowing d(tau_z)/d(delta_j) roll coupling at 12-15 deg lifting glide!
                const double f_lim_op = deg2rad(vehicle.fin_deflection_limit_deg);
                Vec4 d_base{dy_ref, dy_ref, dx_ref, dx_ref};
                if (gnc_v2.use_structural_filter) {
                    for (std::size_t j = 0; j < 4; ++j) {
                        d_base[j] = clamp_val(fin_model_rad_[j], -f_lim_op, f_lim_op);
                    }
                }
                const Vec3 t_ref = eval_fin(d_base);
                std::array<double, 12> jac{};
                const double inv2u = 1.0 / (2.0 * u_fin);
                for (std::size_t j = 0; j < 4; ++j) {
                    Vec4 dp = d_base;
                    Vec4 dm = d_base;
                    dp[j] += u_fin;
                    dm[j] -= u_fin;
                    const Vec3 tp = eval_fin(dp);
                    const Vec3 tm = eval_fin(dm);
                    jac[0 * 4 + j] = (tp[0] - tm[0]) * inv2u;
                    jac[1 * 4 + j] = (tp[1] - tm[1]) * inv2u;
                    jac[2 * 4 + j] = (tp[2] - tm[2]) * inv2u;
                }
                alloc_in.has_fin_jacobian_3x4 = true;
                alloc_in.fin_jacobian_3x4 = jac;
                alloc_in.has_fin_ref = true;
                alloc_in.fin_ref_deflection_rad = d_base;
                alloc_in.fin_ref_torque_body_nm = t_ref;
            } else {
                const Vec3 t_ref = eval_fin({dy_ref, dy_ref, dx_ref, dx_ref});
                const Vec3 t_yp = eval_fin({dy_ref + u_fin, dy_ref + u_fin, dx_ref, dx_ref});
                const Vec3 t_ym = eval_fin({dy_ref - u_fin, dy_ref - u_fin, dx_ref, dx_ref});
                const Vec3 t_pp = eval_fin({dy_ref, dy_ref, dx_ref + u_fin, dx_ref + u_fin});
                const Vec3 t_pm = eval_fin({dy_ref, dy_ref, dx_ref - u_fin, dx_ref - u_fin});
                const Vec3 t_rp = eval_fin({dy_ref + u_fin, dy_ref - u_fin, dx_ref - u_fin, dx_ref + u_fin});
                const Vec3 t_rm = eval_fin({dy_ref - u_fin, dy_ref + u_fin, dx_ref + u_fin, dx_ref - u_fin});
                const double eff_x = (t_yp[0] - t_ym[0]) / (2.0 * u_fin);
                const double eff_y = (t_pp[1] - t_pm[1]) / (2.0 * u_fin);
                const double eff_z = (t_rp[2] - t_rm[2]) / (2.0 * u_fin);
                alloc_in.has_fin_zero_torque = true;
                alloc_in.fin_zero_torque_body_nm = {
                    t_ref[0] - eff_x * dy_ref,
                    t_ref[1] - eff_y * dx_ref,
                    t_ref[2],
                };
                alloc_in.has_fin_axis_eff = true;
                alloc_in.fin_axis_eff_nm_per_rad = {eff_x, eff_y, eff_z};
                if (gnc_v2.use_v70_ground_vortex_ff && gnc_v2.use_v65_allocator) {
                    alloc_in.has_fin_ref = true;
                    alloc_in.fin_ref_deflection_rad = {dy_ref, dy_ref, dx_ref, dx_ref};
                    alloc_in.fin_ref_torque_body_nm = t_ref;
                }
            }
        }

        if (any_fj) {
            alloc_in.has_current_fin_deflection = true;
            alloc_in.current_fin_deflection_rad = est.fin_deflection_rad;
        }
        if (any_fj && has_h_fin_start) {
            alloc_in.has_nominal_fin_deflection = true;
            alloc_in.nominal_fin_deflection_rad = h_fin_start;
        } else if (gnc_v2.use_structural_filter && !any_fj) {
            alloc_in.has_nominal_fin_deflection = true;
            alloc_in.nominal_fin_deflection_rad = fin_model_rad_;
        }
        if (any_fj && fdir_enabled && fdir.has_fj_time) {
            alloc_in.has_fin_jam_elapsed = true;
            alloc_in.fin_jam_elapsed_s = std::max(0.0, est.time_s - fdir.fin_jam_detected_time_s);
        }
        if (gnc_v2.use_v65_allocator) {
            alloc_in.use_v65_allocator = true;
            if (throttle_cmd > 1e-3 && (!tvc_jammed)) {
                alloc_in.has_engine_mask_7 = true;
                alloc_in.engine_mask_7 = opts.has_engine_mask_7
                                             ? opts.engine_mask_7
                                             : abi::default_engine_mask_for_count(cmd_eng_a);
                alloc_in.base_throttle_total = throttle_cmd;
                alloc_in.single_engine_full_thrust_n =
                    engine_thrust_n(1.0, p_pa_a, vehicle.total_engines) /
                    static_cast<double>(std::max(vehicle.total_engines, 1));
            }
        }

        Allocation3DOutputCpp out = allocator.allocate(alloc_in);
        if (gnc_v2.use_v65_allocator && out.has_engine_throttles_7) {
            has_last_diff_thr_7_ = true;
            last_diff_thr_7_ = out.engine_throttles_7;
        }
        if (gnc_v2.use_3rate_avionics) {
            inner_state_.valid = true;
            inner_state_.upper_attached = est.upper_attached;
            inner_state_.on_pad = est.on_pad;
            inner_state_.touchdown_detected = est.touchdown_detected;
            inner_state_.rcs_available = (est.rcs_propellant_kg > 0.0);
            inner_state_.has_thrust_tilt = opts.has_thrust_tilt;
            inner_state_.main_prop_kg = est.main_propellant_kg;
            inner_state_.lever_arm_m = cg - vehicle.nozzle_station_m;
            inner_state_.sizing_thrust_n = sizing_t;
            double inner_eff_rcs_xy = vehicle.eff_rcs_xy_max();
            if (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                alloc_in.allow_fin_allocation && alloc_in.fin_extension >= 0.05 &&
                alloc_in.dynamic_pressure_pa > 500.0 && alloc_in.sizing_thrust_n <= 1.0) {
                inner_eff_rcs_xy = std::min(inner_eff_rcs_xy, 48'000.0);
            }
            inner_state_.eff_rcs_xy = inner_eff_rcs_xy;
            inner_state_.eff_rcs_z = vehicle.use_v50_full_thermo_tvc
                                         ? std::min(vehicle.rcs_roll_torque_limit_nm, 12'000.0)
                                         : vehicle.rcs_roll_torque_limit_nm;
            inner_state_.gimbal_soft_limit_rad = opts.gimbal_soft_limit_rad;
            inner_state_.i_low = i_low;
            inner_state_.kd_vec = kd_used;
            inner_state_.a_lims = a_lims;
            inner_state_.last_om_50hz = om_b;
            inner_state_.gyro_bias_body_rad_s = est.gyro_bias_body_rad_s;
            inner_state_.base_alpha_des_xy = {des_alpha[0], des_alpha[1]};
        }
        if ((asds_mode_active_ || gnc_v2.use_block2_margin_hardening) && opts.allow_fin &&
            (!any_fj) && (!est.upper_attached) && q_pa > 6'000.0 && est.fin_extension > 0.5 &&
            est.engine_throttle < 0.12) {
            const double f_lim_ld = deg2rad(vehicle.fin_deflection_limit_deg);
            const double du_cap = deg2rad(2.5);
            double lead_g =
                gnc_v2.use_block2_margin_hardening
                    ? (0.55 * (1.0 - 0.50 * smoothstep((q_pa - 12'000.0) / 5'000.0)))
                    : (0.55 * (1.0 - smoothstep((q_pa - 12'000.0) / 3'000.0)));
            if (gnc_v2.use_v82_zerohover_glide && asds_mode_active_ &&
                est.engine_throttle > 0.01) {
                lead_g = 0.0;
            } else if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                       est.engine_throttle > 0.01 && q_pa > 17'000.0) {
                lead_g *= (1.0 - smoothstep((q_pa - 17'000.0) / 4'000.0));
            }
            for (std::size_t j = 0; j < 4; ++j) {
                const double u_sol = out.fin_deflection_rad[j];
                const double du = clamp_val(u_sol - fin_model_rad_[j], -du_cap, du_cap);
                out.fin_deflection_rad[j] = clamp_val(u_sol + lead_g * du, -f_lim_ld, f_lim_ld);
            }
        }
        if (est.upper_attached && cutoff_pending) {
            const auto mp_sep = mass_props(
                mass - vehicle.upper_total_mass_kg, est.gear_extension, false, est.rcs_propellant_kg
            );
            for (std::size_t i = 0; i < 3; ++i) {
                const double lim = mp_sep.inertia_diag_kg_m2[i] * deg2rad(2.0);
                out.rcs_torque_body_nm[i] = clamp_val(out.rcs_torque_body_nm[i], -lim, lim);
            }
        }
        const double vac_roll_cap_i = vehicle.eff_rcs_roll_low() - 20.0;
        const double vac_bg_lim_i = vehicle.use_v60_core_physics ? 2'600.0 : 1'700.0;
        const double vac_q_lim_i = gnc_v2.use_v70_ground_vortex_ff ? 350.0 : 250.0;
        const bool apply_vac_roll_cap =
            ((!vehicle.rcs_proportional_mode) || (est.upper_attached && (!any_eo))) &&
            ((!alloc_in.allow_fin_allocation) || q_pa < vac_q_lim_i) &&
            (sizing_t <= 1.0 || est.fin_extension < 0.05) && (!any_fj) &&
            std::abs(bg_tau[2]) < vac_bg_lim_i;
        if (gnc_v2.use_v70_ground_vortex_ff && apply_vac_roll_cap) {
            out.rcs_torque_body_nm[2] =
                clamp_val(out.rcs_torque_body_nm[2], -vac_roll_cap_i, vac_roll_cap_i);
        }
        const bool apply_loq_pwr_roll_cap =
            (!vehicle.rcs_proportional_mode) &&
            gnc_v2.use_v82_zerohover_glide && (!est.upper_attached) && sizing_t > 1.0 &&
            q_pa < 250.0 && (!any_fj) && std::abs(bg_tau[2]) < vac_bg_lim_i;
        const double loq_pwr_roll_cap_i = i_low[2] * deg2rad(3.40);
        if (apply_loq_pwr_roll_cap) {
            out.rcs_torque_body_nm[2] =
                clamp_val(out.rcs_torque_body_nm[2], -loq_pwr_roll_cap_i, loq_pwr_roll_cap_i);
        }
        bool has_fj_rcs_z_cap = false;
        double fj_rcs_z_cap = 0.0;
        if (gnc_v2.use_v82_zerohover_glide && any_fj && (!est.upper_attached) &&
            q_pa < 2'500.0 && alloc_in.has_fin_ref) {
            const double tau_fin_cur_z = alloc_in.fin_ref_torque_body_nm[2];
            double tau_fin_cmd_z = tau_fin_cur_z;
            if (alloc_in.has_fin_jacobian_3x4) {
                for (std::size_t j = 0; j < 4; ++j) {
                    tau_fin_cmd_z +=
                        alloc_in.fin_jacobian_3x4[8 + j] *
                        (out.fin_deflection_rad[j] - alloc_in.fin_ref_deflection_rad[j]);
                }
            }
            const double rcs_z = out.rcs_torque_body_nm[2];
            const double sgn_z = (rcs_z >= 0.0) ? 1.0 : -1.0;
            const double fin_same_dir =
                std::max({0.0, sgn_z * tau_fin_cur_z, sgn_z * tau_fin_cmd_z});
            if (fin_same_dir > 1.0) {
                const double roll_tot_lim = i_low[2] * deg2rad(3.60);
                const double rcs_headroom = std::max(0.0, roll_tot_lim - fin_same_dir);
                if (std::abs(rcs_z) > rcs_headroom) {
                    out.rcs_torque_body_nm[2] = sgn_z * rcs_headroom;
                }
                has_fj_rcs_z_cap = true;
                fj_rcs_z_cap = rcs_headroom;
            }
        }
        if (gnc_v2.use_3rate_avionics) {
            inner_state_.base_gimbal_rad = out.gimbal_rad;
            inner_state_.base_rcs_nm = out.rcs_torque_body_nm;
            if (apply_vac_roll_cap) {
                inner_state_.eff_rcs_z = std::min(inner_state_.eff_rcs_z, vac_roll_cap_i);
            }
            if (apply_loq_pwr_roll_cap) {
                inner_state_.eff_rcs_z = std::min(inner_state_.eff_rcs_z, loq_pwr_roll_cap_i);
            }
            if (has_fj_rcs_z_cap) {
                inner_state_.eff_rcs_z = std::min(inner_state_.eff_rcs_z, fj_rcs_z_cap);
            }
            if (vehicle.rcs_proportional_mode && any_fj && (!est.upper_attached) &&
                opts.allow_fin && est.fin_extension > 0.5 && q_pa > 3'500.0 &&
                alloc_in.has_fin_jam_elapsed && alloc_in.fin_jam_elapsed_s < 0.45) {
                out.rcs_torque_body_nm[2] = clamp_val(out.rcs_torque_body_nm[2], -550.0, 550.0);
                inner_state_.base_rcs_nm[2] = out.rcs_torque_body_nm[2];
                inner_state_.eff_rcs_z = std::min(inner_state_.eff_rcs_z, 550.0);
            }
            const bool v82_ign_dom_on =
                opts.use_ign_roll_dom && opts.allow_fin && (!any_fj) && (!est.upper_attached) &&
                (q_pa > 5'000.0) && (est.fin_extension > 0.5);
            double eff_z_200 = 0.0;
            if (alloc_in.has_fin_jacobian_3x4) {
                eff_z_200 = alloc_in.fin_jacobian_3x4[8] - alloc_in.fin_jacobian_3x4[9] -
                            alloc_in.fin_jacobian_3x4[10] + alloc_in.fin_jacobian_3x4[11];
            } else if (alloc_in.has_fin_axis_eff) {
                eff_z_200 = alloc_in.fin_axis_eff_nm_per_rad[2];
            }
            if (v82_ign_dom_on && std::abs(eff_z_200) > 1'000.0) {
                const Vec4& bf = out.fin_deflection_rad;
                const double bf_roll = 0.25 * (bf[0] - bf[1] - bf[2] + bf[3]);
                const Vec4 bf_xy{bf[0] - bf_roll, bf[1] + bf_roll, bf[2] + bf_roll, bf[3] - bf_roll};
                if (!inner_state_.ign_om_z_init) {
                    inner_state_.ign_fin_model_rad = fin_model_rad_;
                }
                inner_state_.ign_roll_fin_active = true;
                inner_state_.ign_dt_gap_s += 0.005;
                inner_state_.ign_roll_dom_output = opts.ign_roll_dom_output;
                inner_state_.ign_base_fin_xy_rad = bf_xy;
                inner_state_.ign_fin_eff_z = eff_z_200;
                inner_state_.ign_q_pa = q_pa;
                if (opts.ign_roll_dom_output) {
                    out.rcs_torque_body_nm[2] = 0.0;
                    inner_state_.base_rcs_nm[2] = 0.0;
                    if (inner_state_.ign_om_z_init) {
                        apply_ign_dom_roll_fin_step_(0.005, out.fin_deflection_rad);
                    } else {
                        out.fin_deflection_rad = bf_xy;
                    }
                } else {
                    inner_state_.ign_fin_model_rad = fin_model_rad_;
                }
            } else {
                inner_state_.ign_roll_fin_active = false;
                inner_state_.ign_roll_dom_output = false;
                inner_state_.ign_om_z_init = false;
                inner_state_.ign_acc_z_filt = 0.0;
                inner_state_.ign_dt_gap_s = 0.0;
            }
            if (opts.use_3eng_xy_gust_damp && (!any_fj) && (!est.upper_attached) &&
                (q_pa > 2'000.0) && (sizing_t > 1.0) && (!opts.has_thrust_tilt)) {
                inner_state_.xy_gust_200hz_active = true;
                inner_state_.xy_dt_gap_s += 0.005;
            } else {
                inner_state_.xy_gust_200hz_active = false;
                inner_state_.xy_om_init = false;
                inner_state_.xy_dt_gap_s = 0.0;
            }
            // v10.0 SOTA Phase 5 (Loop 25): Arm 200 Hz continuous high-Q AeroGlide roll-accel
            // damper (3.5 deg/s^2 deadband -> 0% effect on nominal glide, -36% peak hardover spike!)
            if (gnc_v2.use_v100_200hz_sprt_fdir && (!v82_ign_dom_on) && opts.allow_fin &&
                (!any_fj) && (!est.upper_attached) && (sizing_t <= 1.0) && (q_pa > 4'000.0) &&
                (est.fin_extension > 0.5) && std::abs(eff_z_200) > 1'000.0) {
                inner_state_.aero_roll_200hz_active = true;
                inner_state_.aero_base_fin_rad = out.fin_deflection_rad;
                inner_state_.aero_fin_eff_z = eff_z_200;
                inner_state_.aero_dt_gap_s += 0.005;
            } else {
                inner_state_.aero_roll_200hz_active = false;
                inner_state_.aero_om_z_init = false;
                inner_state_.aero_acc_z_filt = 0.0;
                inner_state_.aero_dt_gap_s = 0.0;
            }
        }
        return out;
    }

    public:
    /// B14: 200 Hz inner attitude rate-damping loop (5 ms update using causal 200 Hz IMU gyro
    /// + 200 Hz mass-scheduled CSI notch filter). Strictly zero heap, 0% effect when disabled.
    void step_inner_attitude_200hz(
        const Vec3& omega_imu_raw_rad_s,
        double dt_inner_s,
        abi::ActuatorCommand3DCpp& cmd_io,
        const Vec4* fin_resolver_200hz = nullptr
    ) noexcept {
        if (gnc_v2.use_v120_clean_gnc) {
            (void)fin_resolver_200hz;
            v12::V12Context ctx{
                vehicle, force_params, gnc_v2, settings, sensor_config,
                forecast_atmo, forecast_wind, latitude_deg, coriolis_enabled, planar_coriolis_only,
                traj_params, allocator, estimator, wave_predictor_, native_mpc_,
                inner_csi_200hz_, inner_csi_200hz_ready_, last_diag, v12_state_,
            };
            v12::step_inner_attitude_v12_200hz(ctx, omega_imu_raw_rad_s, dt_inner_s, cmd_io);
            return;
        }
        if (!gnc_v2.use_3rate_avionics || !inner_state_.valid || inner_state_.on_pad ||
            inner_state_.touchdown_detected || dt_inner_s <= 0.0) {
            return;
        }
        ++inner_loop_ticks_;
        last_diag.inner_loop_ticks = inner_loop_ticks_;

        Vec3 om_corr{
            omega_imu_raw_rad_s[0] - inner_state_.gyro_bias_body_rad_s[0],
            omega_imu_raw_rad_s[1] - inner_state_.gyro_bias_body_rad_s[1],
            omega_imu_raw_rad_s[2] - inner_state_.gyro_bias_body_rad_s[2],
        };
        if (inner_csi_200hz_ready_) {
            om_corr = inner_csi_200hz_.filter_sample_scheduled(
                om_corr, inner_state_.upper_attached ? 1 : 0, inner_state_.main_prop_kg
            );
        }
        const double om_corr_z_raw = om_corr[2];
        if (vehicle.rcs_proportional_mode) {
            om_corr[2] = inner_roll_filter_.step(om_corr[2], inner_state_.i_low[2]);
        }

        // Fast incremental rate-damping correction relative to 50 Hz operating rate & base command
        // (strictly non-accumulating across 200 Hz sub-ticks; bounded against unvoted raw IMU spikes)
        const double dom_cap = deg2rad(3.0);
        const Vec3 d_om{
            clamp_val(om_corr[0] - inner_state_.last_om_50hz[0], -dom_cap, dom_cap),
            clamp_val(om_corr[1] - inner_state_.last_om_50hz[1], -dom_cap, dom_cap),
            clamp_val(om_corr[2] - inner_state_.last_om_50hz[2], -dom_cap, dom_cap),
        };
        Vec3 d_tau{0.0, 0.0, 0.0};
        for (std::size_t ax = 0; ax < 3; ++ax) {
            const double d_lim = 0.25 * inner_state_.a_lims[ax];
            const double d_alpha =
                clamp_val(-0.50 * inner_state_.kd_vec[ax] * d_om[ax], -d_lim, d_lim);
            d_tau[ax] = inner_state_.i_low[ax] * d_alpha;
        }

        if (inner_state_.xy_gust_200hz_active && (!inner_state_.has_thrust_tilt)) {
            const double dt_xy = dt_inner_s + inner_state_.xy_dt_gap_s;
            inner_state_.xy_dt_gap_s = 0.0;
            if (!inner_state_.xy_om_init) {
                inner_state_.xy_om_filt = {om_corr[0], om_corr[1]};
                inner_state_.xy_acc_filt = {0.0, 0.0};
                inner_state_.xy_om_init = true;
            } else {
                for (std::size_t ax = 0; ax < 2; ++ax) {
                    const double prev_o = inner_state_.xy_om_filt[ax];
                    inner_state_.xy_om_filt[ax] += 0.60 * (om_corr[ax] - prev_o);
                    const double a_raw = clamp_val(
                        (inner_state_.xy_om_filt[ax] - prev_o) / std::max(dt_xy, 1e-4),
                        -deg2rad(10.0), deg2rad(10.0)
                    );
                    inner_state_.xy_acc_filt[ax] +=
                        0.55 * (a_raw - inner_state_.xy_acc_filt[ax]);
                }
                const double am =
                    std::hypot(inner_state_.xy_acc_filt[0], inner_state_.xy_acc_filt[1]);
                const double db_xy = deg2rad(1.25);
                if (am > db_xy) {
                    const double a_opp = std::min(0.58 * (am - db_xy), deg2rad(1.60));
                    const double sc = -a_opp / am;
                    d_tau[0] += inner_state_.i_low[0] * sc * inner_state_.xy_acc_filt[0];
                    d_tau[1] += inner_state_.i_low[1] * sc * inner_state_.xy_acc_filt[1];
                }
            }
        }

        // 1. Apply pitch/yaw rate-damping + v10.0 200 Hz Delay-Aligned 1st-Order L1 Adaptation
        const double t_lev =
            (inner_state_.sizing_thrust_n > 1.0 && cmd_io.throttle_cmd > 1e-3)
                ? (inner_state_.lever_arm_m * inner_state_.sizing_thrust_n)
                : 0.0;
        if (gnc_v2.use_v100_sota_gnc && t_lev > 1.0 && (!inner_state_.has_thrust_tilt) &&
            (!inner_state_.upper_attached)) {
            // Loop 24/25 verified params: 20 ms delay-aligned FIFO (4 ticks @ 200 Hz),
            // A_m = -2.5 rad/s, gamma = 18.0, alpha_L1 = 0.65, fc = 0.85 Hz (PM = 23.9 deg).
            // Strictly residual-based around 50 Hz base_alpha_des_xy -> zero DOB double-cancel!
            if (!inner_state_.l1_init) {
                inner_state_.l1_om_pred = {om_corr[0], om_corr[1]};
                inner_state_.l1_sigma_hat = {0.0, 0.0};
                inner_state_.l1_u_filt = {0.0, 0.0};
                inner_state_.l1_act_fifo.fill({0.0, 0.0});
                inner_state_.l1_fifo_idx = 0;
                inner_state_.l1_init = true;
            } else {
                const Vec2 a_del = inner_state_.l1_act_fifo[inner_state_.l1_fifo_idx];
                const double a_c_l1 = 1.0 - std::exp(-5.3407075 * dt_inner_s);
                for (std::size_t ax = 0; ax < 2; ++ax) {
                    const double e_om = inner_state_.l1_om_pred[ax] - om_corr[ax];
                    const double a_pred =
                        inner_state_.base_alpha_des_xy[ax] + a_del[ax] +
                        inner_state_.l1_sigma_hat[ax] - 2.5 * e_om;
                    inner_state_.l1_om_pred[ax] += a_pred * dt_inner_s;
                    inner_state_.l1_sigma_hat[ax] = clamp_val(
                        inner_state_.l1_sigma_hat[ax] - 18.0 * e_om * dt_inner_s,
                        -deg2rad(5.0),
                        deg2rad(5.0)
                    );
                    inner_state_.l1_u_filt[ax] +=
                        a_c_l1 * (-0.65 * inner_state_.l1_sigma_hat[ax] - inner_state_.l1_u_filt[ax]);
                    const double l1_lim = 0.35 * inner_state_.a_lims[ax];
                    const double u_l1_ax = clamp_val(inner_state_.l1_u_filt[ax], -l1_lim, l1_lim);
                    d_tau[ax] += inner_state_.i_low[ax] * u_l1_ax;
                }
            }
        } else if (gnc_v2.use_v100_sota_gnc) {
            inner_state_.l1_init = false;
        }
        const double g_lim =
            (inner_state_.gimbal_soft_limit_rad > 1e-6)
                ? std::min(deg2rad(vehicle.gimbal_limit_deg), inner_state_.gimbal_soft_limit_rad)
                : deg2rad(vehicle.gimbal_limit_deg);
        const double g_step_max =
            inner_state_.xy_gust_200hz_active
                ? std::max(deg2rad(vehicle.gimbal_rate_deg_s) * dt_inner_s, deg2rad(0.16))
                : (deg2rad(vehicle.gimbal_rate_deg_s) * dt_inner_s);
        Vec2 d_tau_tvc{0.0, 0.0};
        if (t_lev > 1.0 && (!inner_state_.has_thrust_tilt)) {
            const double b_gy = inner_state_.base_gimbal_rad[0];
            const double b_gx = inner_state_.base_gimbal_rad[1];
            const double d_gy = clamp_val(-d_tau[1] / t_lev, -g_step_max, g_step_max);
            const double d_gx = clamp_val(d_tau[0] / t_lev, -g_step_max, g_step_max);
            double new_gy = b_gy + d_gy;
            double new_gx = b_gx + d_gx;
            const double g_mag = std::hypot(new_gy, new_gx);
            if (g_mag > g_lim && g_mag > 1e-12) {
                new_gy *= g_lim / g_mag;
                new_gx *= g_lim / g_mag;
            }
            d_tau_tvc[0] = t_lev * (new_gx - b_gx);
            d_tau_tvc[1] = -t_lev * (new_gy - b_gy);
            cmd_io.gimbal_rad = {new_gy, new_gx};
            if (gnc_v2.use_v100_sota_gnc && inner_state_.l1_init) {
                inner_state_.l1_act_fifo[inner_state_.l1_fifo_idx] = {
                    d_tau_tvc[0] / std::max(inner_state_.i_low[0], 1.0),
                    d_tau_tvc[1] / std::max(inner_state_.i_low[1], 1.0),
                };
                inner_state_.l1_fifo_idx = (inner_state_.l1_fifo_idx + 1u) % 4u;
            }
        }

        // 2. Apply residual delta around 50 Hz base RCS ONLY when unpowered or roll damping
        if (inner_state_.rcs_available && (!inner_state_.upper_attached)) {
            const Vec3 r_lims{
                inner_state_.eff_rcs_xy, inner_state_.eff_rcs_xy, inner_state_.eff_rcs_z
            };
            const Vec3 res_d{d_tau[0] - d_tau_tvc[0], d_tau[1] - d_tau_tvc[1], d_tau[2]};
            for (std::size_t ax = 0; ax < 3; ++ax) {
                const double b_rcs = inner_state_.base_rcs_nm[ax];
                const bool allow_ax =
                    (t_lev <= 1.0) || (ax == 2 && std::abs(b_rcs) > 1.0) ||
                    (inner_state_.has_thrust_tilt && ax < 2);
                if (ax == 2 && inner_state_.ign_roll_fin_active && inner_state_.ign_roll_dom_output) {
                    cmd_io.rcs_torque_nm[2] = 0.0;
                    continue;
                }
                if (!allow_ax) continue;
                const double thresh = (ax < 2) ? 1'500.0 : 250.0;
                if (std::abs(b_rcs) > 1.0 || std::abs(res_d[ax]) > thresh) {
                    cmd_io.rcs_torque_nm[ax] =
                        clamp_val(b_rcs + res_d[ax], -r_lims[ax], r_lims[ax]);
                } else {
                    cmd_io.rcs_torque_nm[ax] = b_rcs;
                }
            }
        }
        if (inner_state_.ign_roll_fin_active && std::abs(inner_state_.ign_fin_eff_z) > 1'000.0) {
            constexpr double kN22B0 = 0.7914079055;
            constexpr double kN22B1 = -1.2258956893;
            constexpr double kN22B2 = 0.7914079055;
            constexpr double kN22A1 = -1.2258956893;
            constexpr double kN22A2 = 0.5828158109;
            if (!inner_state_.ign_om_z_init) {
                inner_state_.ign_n22_z2 = (kN22B2 - kN22A2) * om_corr_z_raw;
                inner_state_.ign_n22_z1 =
                    (kN22B1 - kN22A1) * om_corr_z_raw + inner_state_.ign_n22_z2;
                inner_state_.ign_om_z_filt = om_corr_z_raw;
                inner_state_.ign_om_z_slow = om_corr_z_raw;
                inner_state_.ign_om_z_ref = om_corr_z_raw;
                inner_state_.ign_acc_z_filt = 0.0;
                inner_state_.ign_dt_gap_s = 0.0;
                inner_state_.ign_om_z_init = true;
            } else {
                const double dt_z = dt_inner_s + inner_state_.ign_dt_gap_s;
                inner_state_.ign_dt_gap_s = 0.0;
                const double prev_om_z = inner_state_.ign_om_z_filt;
                const double om_z_n22 = kN22B0 * om_corr_z_raw + inner_state_.ign_n22_z1;
                inner_state_.ign_n22_z1 =
                    kN22B1 * om_corr_z_raw - kN22A1 * om_z_n22 + inner_state_.ign_n22_z2;
                inner_state_.ign_n22_z2 = kN22B2 * om_corr_z_raw - kN22A2 * om_z_n22;
                inner_state_.ign_om_z_filt += 0.55 * (om_z_n22 - inner_state_.ign_om_z_filt);
                inner_state_.ign_om_z_slow += 0.25 * (inner_state_.ign_om_z_filt - inner_state_.ign_om_z_slow);
                const double a_z_raw = clamp_val(
                    (inner_state_.ign_om_z_filt - prev_om_z) / std::max(dt_z, 1e-4),
                    -deg2rad(12.0), deg2rad(12.0)
                );
                const double ign_az_alpha = 0.38;
                inner_state_.ign_acc_z_filt += ign_az_alpha * (a_z_raw - inner_state_.ign_acc_z_filt);
                if (!inner_state_.ign_roll_dom_output) {
                    inner_state_.ign_om_z_ref = inner_state_.ign_om_z_filt;
                }
            }
            if (inner_state_.ign_roll_dom_output) {
                apply_ign_dom_roll_fin_step_(dt_inner_s, cmd_io.fin_deflection_rad);
                if (gnc_v2.use_v100_200hz_sprt_fdir && fdir_enabled) {
                    fdir.update_latest_fin_command(cmd_io.fin_deflection_rad);
                }
            }
        }
        // v10.0 SOTA Phase 5b (Loop 25): 200 Hz Continuous High-Q AeroGlide Roll-Accel Damper
        // + Dedicated 200 Hz Fin-Resolver Bus isolated single-fin hardover exclusion (5 ms reaction)
        // + Causal internal FSW sync with FDIR command FIFO (0% FP on healthy flights).
        if (gnc_v2.use_v100_200hz_sprt_fdir && inner_state_.aero_roll_200hz_active &&
            std::abs(inner_state_.aero_fin_eff_z) > 1'000.0) {
            constexpr double kN22B0 = 0.7914079055;
            constexpr double kN22B1 = -1.2258956893;
            constexpr double kN22B2 = 0.7914079055;
            constexpr double kN22A1 = -1.2258956893;
            constexpr double kN22A2 = 0.5828158109;
            if (!inner_state_.aero_om_z_init) {
                inner_state_.aero_n22_z2 = (kN22B2 - kN22A2) * om_corr_z_raw;
                inner_state_.aero_n22_z1 =
                    (kN22B1 - kN22A1) * om_corr_z_raw + inner_state_.aero_n22_z2;
                inner_state_.aero_om_z_filt = om_corr_z_raw;
                inner_state_.aero_acc_z_filt = 0.0;
                inner_state_.aero_dt_gap_s = 0.0;
                inner_state_.aero_om_z_init = true;
            } else {
                const double dt_az = dt_inner_s + inner_state_.aero_dt_gap_s;
                inner_state_.aero_dt_gap_s = 0.0;
                const double prev_om_az = inner_state_.aero_om_z_filt;
                const double om_z_n22 = kN22B0 * om_corr_z_raw + inner_state_.aero_n22_z1;
                inner_state_.aero_n22_z1 =
                    kN22B1 * om_corr_z_raw - kN22A1 * om_z_n22 + inner_state_.aero_n22_z2;
                inner_state_.aero_n22_z2 = kN22B2 * om_corr_z_raw - kN22A2 * om_z_n22;
                inner_state_.aero_om_z_filt += 0.55 * (om_z_n22 - inner_state_.aero_om_z_filt);
                const double a_z_raw = clamp_val(
                    (inner_state_.aero_om_z_filt - prev_om_az) / std::max(dt_az, 1e-4),
                    -deg2rad(16.0), deg2rad(16.0)
                );
                inner_state_.aero_acc_z_filt += 0.42 * (a_z_raw - inner_state_.aero_acc_z_filt);
                const double az_f = inner_state_.aero_acc_z_filt;
                const Vec4& bf = inner_state_.aero_base_fin_rad;
                constexpr double kSgnR[4] = {1.0, -1.0, -1.0, 1.0};
                int runaway_idx = -1;
                if (fin_resolver_200hz != nullptr) {
                    std::array<double, 4> abs_e{};
                    for (int j = 0; j < 4; ++j) {
                        abs_e[j] = std::abs((*fin_resolver_200hz)[j] - bf[j]);
                    }
                    double worst_r = deg2rad(1.2);
                    for (int j = 0; j < 4; ++j) {
                        double max_oth = 0.0;
                        for (int k = 0; k < 4; ++k) {
                            if (k != j) max_oth = std::max(max_oth, abs_e[k]);
                        }
                        const double e_j = (*fin_resolver_200hz)[j] - bf[j];
                        if (kSgnR[j] * e_j * az_f > 0.0 && abs_e[j] > worst_r &&
                            abs_e[j] > 2.2 * max_oth + deg2rad(0.45)) {
                            worst_r = abs_e[j];
                            runaway_idx = j;
                        }
                    }
                }
                const double db_az = (runaway_idx >= 0) ? deg2rad(2.0) : deg2rad(11.0);
                if (std::abs(az_f) > db_az) {
                    const double az_exc =
                        (az_f > 0.0 ? 1.0 : -1.0) * (std::abs(az_f) - db_az);
                    const double a_cmd_z =
                        (runaway_idx >= 0)
                            ? clamp_val(-1.10 * az_exc, -deg2rad(11.0), deg2rad(11.0))
                            : clamp_val(-0.75 * az_exc, -deg2rad(6.0), deg2rad(6.0));
                    const double tau_cmd_z = inner_state_.i_low[2] * a_cmd_z;
                    const double dr_raw_lim = deg2rad((runaway_idx >= 0) ? 7.5 : 4.5);
                    double d_roll_cmd = clamp_val(
                        tau_cmd_z / inner_state_.aero_fin_eff_z, -dr_raw_lim, dr_raw_lim
                    );
                    const double f_lim_200 = deg2rad(vehicle.fin_deflection_limit_deg);
                    const double healthy_sc = (runaway_idx >= 0) ? (4.0 / 3.0) : 1.0;
                    const double dr_eff_lim = deg2rad((runaway_idx >= 0) ? 9.0 : 5.5);
                    const double dr_eff =
                        clamp_val(d_roll_cmd * healthy_sc, -dr_eff_lim, dr_eff_lim);
                    Vec4 fdir_sync_fin{};
                    for (int j = 0; j < 4; ++j) {
                        if (j == runaway_idx) {
                            cmd_io.fin_deflection_rad[j] =
                                clamp_val((*fin_resolver_200hz)[j], -f_lim_200, f_lim_200);
                            fdir_sync_fin[j] = bf[j];
                        } else {
                            cmd_io.fin_deflection_rad[j] =
                                clamp_val(bf[j] + kSgnR[j] * dr_eff, -f_lim_200, f_lim_200);
                            fdir_sync_fin[j] = cmd_io.fin_deflection_rad[j];
                        }
                    }
                    if (fdir_enabled) {
                        fdir.update_latest_fin_command(fdir_sync_fin);
                    }
                }
            }
        }
    }

private:
    void apply_ign_dom_roll_fin_step_(double dt_sub_s, Vec4& fin_io) const noexcept {
        const double iz = inner_state_.i_low[2];
        const double eff_z_200 = inner_state_.ign_fin_eff_z;
        const double d_om = inner_state_.ign_om_z_filt - inner_state_.ign_om_z_ref;
        const double trend_z = inner_state_.ign_om_z_filt - inner_state_.ign_om_z_slow;
        const double db_om = deg2rad(0.010);
        const double ad_om = std::abs(d_om);
        const double d_om_exc =
            (ad_om > db_om) ? ((d_om > 0.0 ? 1.0 : -1.0) * (ad_om - db_om)) : 0.0;
        double a_des = 0.0;
        double lead_k = 1.10;
        double tau_lim_deg = 3.60;
        if (gnc_v2.use_v82_zerohover_glide) {
            const double w_hiq_ign =
                (vehicle.rcs_proportional_mode && asds_mode_active_)
                    ? smoothstep((inner_state_.ign_q_pa - 9'400.0) / 500.0)
                    : 0.0;
            lead_k = 0.65 + 0.40 * w_hiq_ign;
            tau_lim_deg = 3.40;
            if (inner_state_.sizing_thrust_n > 1.0) {
                const double az_f = inner_state_.ign_acc_z_filt;
                const double db_az = deg2rad(0.85 - 0.50 * w_hiq_ign);
                if (std::abs(az_f) > db_az) {
                    const double az_exc = (az_f > 0.0 ? 1.0 : -1.0) * (std::abs(az_f) - db_az);
                    const double k_ign_az = 0.70 + 0.65 * w_hiq_ign;
                    const double a_ign_lim = deg2rad(2.60 + 0.60 * w_hiq_ign);
                    a_des = clamp_val(-k_ign_az * az_exc, -a_ign_lim, a_ign_lim);
                }
            }
        } else {
            const double a_cap = deg2rad(2.40);
            const double dom_gain = 18.0;
            a_des = clamp_val(-dom_gain * d_om_exc, -a_cap, a_cap);
            if (a_des * trend_z > 0.0) {
                a_des = 0.0;
            }
        }
        const double tau_des = iz * a_des;
        const Vec4& mf = inner_state_.ign_fin_model_rad;
        const double d_roll_cur = 0.25 * (mf[0] - mf[1] - mf[2] + mf[3]);
        const double tau_cur = eff_z_200 * d_roll_cur;
        const double tau_lim = iz * deg2rad(tau_lim_deg);
        const double tau_cmd =
            (std::abs(tau_des) < 1e-6)
                ? 0.0
                : clamp_val(tau_des + lead_k * (tau_des - tau_cur), -tau_lim, tau_lim);
        const double d_roll_lim = deg2rad(3.0);
        const double d_roll_cmd =
            clamp_val(tau_cmd / eff_z_200, -d_roll_lim, d_roll_lim);
        const double f_lim_200 = deg2rad(vehicle.fin_deflection_limit_deg);
        const Vec4& bf_xy = inner_state_.ign_base_fin_xy_rad;
        fin_io = {
            clamp_val(bf_xy[0] + d_roll_cmd, -f_lim_200, f_lim_200),
            clamp_val(bf_xy[1] - d_roll_cmd, -f_lim_200, f_lim_200),
            clamp_val(bf_xy[2] - d_roll_cmd, -f_lim_200, f_lim_200),
            clamp_val(bf_xy[3] + d_roll_cmd, -f_lim_200, f_lim_200),
        };
        const double a_f_200 = 1.0 - std::exp(-dt_sub_s / vehicle.fin_actuator_tau_s);
        const double max_df_200 = deg2rad(vehicle.fin_deflection_rate_deg_s) * dt_sub_s;
        for (std::size_t j = 0; j < 4; ++j) {
            const double df_200 =
                clamp_val((fin_io[j] - inner_state_.ign_fin_model_rad[j]) * a_f_200,
                          -max_df_200, max_df_200);
            inner_state_.ign_fin_model_rad[j] =
                clamp_val(inner_state_.ign_fin_model_rad[j] + df_200, -f_lim_200, f_lim_200);
        }
    }
    [[nodiscard]] double compute_hoverslam_ignition_height(
        const abi::EstimatedState3DCpp& est, double mass
    ) const noexcept {
        const auto& s = settings;
        const double vz_down = std::max(0.0, -est.vel_enu_m_s[2]);
        const double v_td =
            gnc_v2.use_strapdown_mekf ? 0.50 : s.landing_touchdown_speed_m_s;
        if (vz_down <= v_td) return 0.0;

        const double g_loc = gravity_at(est.pos_enu_m[2]);
        const Vec3 atm = forecast_atmo->at(clamp_val(est.pos_enu_m[2], 0.0, 3'000.0));
        const double p_pa = atm[1], rho = atm[2];
        const double r = vehicle.body_radius_m;
        const double drag_eff = clamp_val(cached_drag_scale, 0.75, 1.0);
        const double cda = drag_eff * (vehicle.axial_cd_descent * (kPi * r * r) +
                                       vehicle.fin_base_cd * 0.5 * vehicle.fin_installed_area_m2);

        const double t_lag =
            s.ignition_delay_budget_s +
            static_cast<double>(sensor_config.observation_delay_steps +
                                sensor_config.action_delay_steps) *
                s.control_dt_s;
        const double dt_lag = t_lag / 10.0;
        double v = vz_down;
        double m = mass;
        double dist = 0.0;
        for (int i = 0; i < 10; ++i) {
            const double drag = 0.5 * rho * v * v * cda;
            const double dv = g_loc - drag / m;
            dist += v * dt_lag + 0.5 * dv * dt_lag * dt_lag;
            v = std::max(v_td, v + dv * dt_lag);
        }

        const double full_t = engine_thrust_n(1.0, p_pa);
        const int n_stage_a =
            (vehicle.use_v60_core_physics && fdir_enabled)
                ? std::max(1, fdir.select_3eng_mask().second)
                : 3;
        const int n_stage_b =
            (vehicle.use_v60_core_physics && fdir_enabled)
                ? std::max(1, fdir.select_1eng_mask().second)
                : 1;
        const double hi3 = vehicle.throttle_bounds(n_stage_a).second;
        double thr_3 = vehicle.quantize_throttle(
            std::min(hi3, 3.75 * kG0 * m / std::max(full_t, 1.0)), n_stage_a
        );
        double t_3 = engine_thrust_n(thr_3, p_pa, n_stage_a);
        double f_3 = engine_flow_kg_s(thr_3);
        const auto [lo1, hi1] = vehicle.throttle_bounds(n_stage_b);
        const double t_min_1 = engine_thrust_n(lo1, p_pa, n_stage_b);
        const double t_max_1 = engine_thrust_n(hi1, p_pa, n_stage_b);

        const double m_b = std::max(vehicle.booster_dry_mass_kg(), m - 700.0);
        const double m_light =
            std::max(vehicle.booster_dry_mass_kg(), m_b - 0.011 * vehicle.launch_mass_kg());
        const double a_min_1 =
            std::max((asds_mode_active_ && (!gnc_v2.use_v82_zerohover_glide)) ? 1.35 : 0.35,
                     t_min_1 / m_b - g_loc);
        const double a_min_w = std::max(a_min_1, 1.04 * t_min_1 / m_light - g_loc);
        const double a_max_1 = std::max(a_min_w + 2.5, t_max_1 / m_b - g_loc);
        const double a_lo_safe =
            gnc_v2.use_v82_zerohover_glide
                ? clamp_val(std::max(1.25, a_min_w + 0.35), 1.25, std::max(1.25, a_max_1 - 3.0))
                : std::min(a_max_1 - 3.0, a_min_w + 0.45);
        const double a_hi_safe = std::min(
            a_max_1 - 2.0, std::max(a_lo_safe + 2.0, a_min_1 + 0.58 * (a_max_1 - a_min_1))
        );
        double a_lo = a_lo_safe;
        double a_hi = a_hi_safe;
        double h_shape = 680.0;
        double ign_margin = s.ignition_height_margin_m;
        double v_top = 0.0;
        double v_sw = 0.0;
        if (gnc_v2.use_v82_zerohover_glide) {
            const double p_tx = asds_mode_active_ ? asds_target_xy_[0] : 0.0;
            const double p_ty = asds_mode_active_ ? asds_target_xy_[1] : 0.0;
            const double r_now_ig = std::hypot(est.pos_enu_m[0] - p_tx, est.pos_enu_m[1] - p_ty);
            const double v_now_ig = std::hypot(est.vel_enu_m_s[0], est.vel_enu_m_s[1]);
            const double r_iip_ig = std::hypot(cached_iip_xy_m[0] - p_tx, cached_iip_xy_m[1] - p_ty);
            const double d_err_ig = std::max({r_now_ig, r_iip_ig, 3.0 * v_now_ig});
            bool has_fault_ig = false;
            bool has_fj_ig = false;
            if (fdir_enabled) {
                for (bool ef : fdir.engine_failed) {
                    if (ef) has_fault_ig = true;
                }
                for (bool fj : fdir.fin_jammed) {
                    if (fj) {
                        has_fault_ig = true;
                        has_fj_ig = true;
                    }
                }
            }
            const double wd =
                has_fault_ig ? 1.0 : smoothstep((d_err_ig - (asds_mode_active_ ? 35.0 : 55.0)) / 65.0);
            last_ig_divert_w_ = wd;
            const double thr_3_cap = (0.88 + 0.12 * wd) * hi3;
            const double g_3_cap = (asds_mode_active_ ? 3.45 : 3.80) + 0.35 * wd;
            thr_3 = vehicle.quantize_throttle(
                std::min(thr_3_cap, g_3_cap * kG0 * m / std::max(full_t, 1.0)), n_stage_a
            );
            t_3 = engine_thrust_n(thr_3, p_pa, n_stage_a);
            f_3 = engine_flow_kg_s(thr_3);
            a_lo = vehicle.rcs_proportional_mode
                       ? clamp_val(std::max(1.55, a_lo_safe), 1.55, std::max(1.55, a_max_1 - 3.0))
                       : a_lo_safe;
            const double a_hi_fast = std::min(
                a_max_1 - 1.80,
                std::max(a_lo + 2.8, a_min_1 + 0.56 * (a_max_1 - a_min_1))
            );
            a_hi = (1.0 - wd) * a_hi_fast + wd * a_hi_safe;
            const double h_sh_nom = vehicle.rcs_proportional_mode
                                        ? (asds_mode_active_ ? 560.0 : 530.0)
                                        : (asds_mode_active_ ? 600.0 : 540.0);
            const double h_sh_div =
                vehicle.rcs_proportional_mode
                    ? (asds_mode_active_ ? 600.0 : (has_fault_ig ? 590.0 : 560.0))
                    : ((!asds_mode_active_) ? (has_fj_ig ? 590.0 : (has_fault_ig ? 660.0 : 600.0)) : 660.0);
            h_shape = (1.0 - wd) * h_sh_nom + wd * h_sh_div;
            ign_margin = vehicle.rcs_proportional_mode
                             ? ((asds_mode_active_ ? 90.0 : 82.0) +
                                (has_fault_ig ? 24.0 : 12.0) * wd)
                             : ((asds_mode_active_ ? 95.0 : 88.0) +
                                ((!asds_mode_active_) ? (has_fj_ig ? 14.0 : (has_fault_ig ? 30.0 : 15.0))
                                                      : 30.0) *
                                    wd);
            v_top = std::sqrt(v_td * v_td + (a_lo + a_hi) * h_shape);
            const double v_sw_nom = asds_mode_active_ ? 82.0 : 80.0;
            v_sw = std::min(s.landing_v_switch_m_s, std::max(v_sw_nom, 0.92 * v_top));
        } else if (vehicle.use_v43_hoverslam_sep) {
            const double p_tx = asds_mode_active_ ? asds_target_xy_[0] : 0.0;
            const double p_ty = asds_mode_active_ ? asds_target_xy_[1] : 0.0;
            const double r_now_ig = std::hypot(est.pos_enu_m[0] - p_tx, est.pos_enu_m[1] - p_ty);
            const double v_now_ig = std::hypot(est.vel_enu_m_s[0], est.vel_enu_m_s[1]);
            const double r_iip_ig = std::hypot(cached_iip_xy_m[0] - p_tx, cached_iip_xy_m[1] - p_ty);
            const double d_err_ig = std::max({r_now_ig, r_iip_ig, 3.0 * v_now_ig});
            bool has_fault_ig = false;
            if (fdir_enabled) {
                for (bool ef : fdir.engine_failed) {
                    if (ef) has_fault_ig = true;
                }
                for (bool fj : fdir.fin_jammed) {
                    if (fj) has_fault_ig = true;
                }
            }
            const double d_err_ig_thr = asds_mode_active_ ? 32.0 : 65.0;
            const double d_err_ig_span = asds_mode_active_ ? 40.0 : 75.0;
            const double wd =
                has_fault_ig ? 1.0 : smoothstep((d_err_ig - d_err_ig_thr) / d_err_ig_span);
            last_ig_divert_w_ = wd;
            const double thr_3_cap = (0.86 + 0.14 * wd) * hi3;
            const double g_3_base =
                (vehicle.use_v50_full_thermo_tvc && (!asds_mode_active_)) ? 3.80 : 3.30;
            const double g_3_cap = g_3_base + 0.45 * wd;
            thr_3 = vehicle.quantize_throttle(
                std::min(thr_3_cap, g_3_cap * kG0 * m / std::max(full_t, 1.0)), n_stage_a
            );
            t_3 = engine_thrust_n(thr_3, p_pa, n_stage_a);
            f_3 = engine_flow_kg_s(thr_3);
            const double a_lo_fast = a_lo_safe;
            const double a_hi_fast = std::min(
                a_max_1 - 1.55,
                std::max(a_lo_fast + 3.0, a_min_1 + 0.82 * (a_max_1 - a_min_1))
            );
            a_lo = (1.0 - wd) * a_lo_fast + wd * a_lo_safe;
            a_hi = (1.0 - wd) * a_hi_fast + wd * a_hi_safe;
            const double h_shape_fast =
                asds_mode_active_ ? 330.0 : (vehicle.use_v50_full_thermo_tvc ? 310.0 : 260.0);
            h_shape = (1.0 - wd) * h_shape_fast + wd * 680.0;
            const double ign_margin_fast =
                asds_mode_active_ ? 55.0 : (vehicle.use_v50_full_thermo_tvc ? 45.0 : 40.0);
            ign_margin = (1.0 - wd) * ign_margin_fast + wd * s.ignition_height_margin_m;
            v_top = std::sqrt(v_td * v_td + (a_lo + a_hi) * h_shape);
            const double v_sw_fast = std::min(
                s.landing_v_switch_m_s,
                (vehicle.use_v50_full_thermo_tvc && (!asds_mode_active_)) ? 68.0 : 72.0
            );
            const double v_sw_safe = std::min(
                s.landing_v_switch_m_s, std::sqrt(v_td * v_td + (a_lo_safe + a_hi_safe) * 680.0)
            );
            v_sw = (1.0 - wd) * v_sw_fast + wd * v_sw_safe;
        } else {
            v_top = std::sqrt(v_td * v_td + (a_lo + a_hi) * h_shape);
            v_sw = std::min(s.landing_v_switch_m_s, v_top);
        }

        const double k2 = (a_hi - a_lo) / h_shape;
        const double v_min_sw = std::min(v, v_sw);
        double h_stage_b = 0.0;
        if (v_min_sw <= v_top) {
            const double rhs_v = std::max(0.0, v_min_sw * v_min_sw - v_td * v_td);
            h_stage_b = (k2 > 1e-6) ? ((-a_lo + std::sqrt(a_lo * a_lo + k2 * rhs_v)) / k2)
                                    : (rhs_v / (2.0 * a_lo));
        } else {
            h_stage_b = h_shape + (v_min_sw * v_min_sw - v_top * v_top) / (2.0 * std::max(a_hi, 1.0));
        }

        constexpr double dt = 0.05;
        double h_stage_a = 0.0;
        double z_sim_a = std::max(0.0, est.pos_enu_m[2] - dist);
        for (int iter = 0; iter < kMaxHoverslamSteps && v > v_sw; ++iter) {
            double rho_s = rho;
            double t_3_s = t_3;
            double cda_s = cda;
            if (gnc_v2.use_v65_smooth_gnc) {
                const Vec3 atm_s = forecast_atmo->at(clamp_val(z_sim_a, 0.0, 5'000.0));
                const double p_s = atm_s[1];
                rho_s = atm_s[2];
                t_3_s = engine_thrust_n(thr_3, p_s, n_stage_a);
                if (z_sim_a < 50.0) {
                    cda_s += drag_eff * 1.45 * smoothstep((50.0 - z_sim_a) / 20.0);
                }
            }
            const double drag = 0.5 * rho_s * v * v * cda_s;
            const double a_dec = std::max(2.0, (t_3_s + 0.7 * drag) / m - g_loc);
            const double step_t = std::min(dt, (v - v_sw) / a_dec);
            const double dz_a = v * step_t - 0.5 * a_dec * step_t * step_t;
            h_stage_a += dz_a;
            z_sim_a = std::max(0.0, z_sim_a - dz_a);
            v -= a_dec * step_t;
            m = std::max(vehicle.booster_dry_mass_kg(), m - f_3 * step_t);
        }
        return dist + h_stage_a + h_stage_b + ign_margin;
    }

    [[nodiscard]] abi::ActuatorCommand3DCpp ascent_guidance(
        const abi::EstimatedState3DCpp& est
    ) noexcept {
        const auto& s = settings;
        const double mass = nominal_mass(est);
        const auto mp = mass_props(mass, est.gear_extension, true, est.rcs_propellant_kg);
        const Mat3 r_wb = coords::quat_to_rotmat(est.quat_wxyz);
        const auto ba = forces::compute_body_aero_3d(
            est.pos_enu_m[2],
            est.vel_enu_m_s,
            r_wb,
            est.omega_body_rad_s,
            mp.cg_station_m,
            *forecast_atmo,
            *forecast_wind,
            est.time_s,
            force_params,
            1.0,
            true,
            {0.0, 0.0, 0.0},
            1.0,
            0.0,
            {0.0, 0.0, 0.0}
        );
        const Vec3& bf_w = ba.f_world_n;
        const double q_pa = ba.q_pa;
        const Vec3 v_air = air_vel(est);
        const double speed = norm3(v_air);
        const Vec3 atm = forecast_atmo->at(est.pos_enu_m[2]);
        const double p_pa = atm[1], rho = atm[2];
        const double full_t = engine_thrust_n(1.0, p_pa);
        const double full_flow = engine_flow_kg_s(1.0);

        const double shutdown_delay =
            static_cast<double>(sensor_config.observation_delay_steps +
                                sensor_config.action_delay_steps + 1) *
                s.control_dt_s +
            0.05;
        double prop_est_kg = est.main_propellant_kg;
        double flow_for_res = full_flow;
        double gauge_margin_kg = gnc_v2.use_strapdown_mekf ? 85.0 : 0.0;
        if (vehicle.use_v60_core_physics) {
            // L6.5: Flow-compensated propellant mass predictor-corrector + live-engine flow reserve
            const double live_flow_now =
                engine_flow_kg_s(clamp_val(est.engine_throttle, 0.0, 1.0));
            if (!has_prop_filt_) {
                prop_filt_kg_ = est.main_propellant_kg;
                has_prop_filt_ = true;
            } else {
                const double m_pred =
                    std::max(0.0, prop_filt_kg_ - live_flow_now * s.control_dt_s);
                const double alpha_p = 1.0 - std::exp(-s.control_dt_s / 0.25);
                prop_filt_kg_ = m_pred + alpha_p * (est.main_propellant_kg - m_pred);
            }
            prop_est_kg = prop_filt_kg_;
            flow_for_res = std::max(0.30 * full_flow, live_flow_now);
            gauge_margin_kg = gnc_v2.use_strapdown_mekf ? 35.0 : 0.0;
        }
        const double shutdown_res = flow_for_res * shutdown_delay + 20.0 + gauge_margin_kg;
        bool fdir_eo_ascent = false;
        if (fdir_enabled) {
            for (bool b : fdir.engine_failed) {
                if (b) fdir_eo_ascent = true;
            }
        }
        const bool is_abort_ascent =
            fdir_enabled && (fdir.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort);
        const double base_sep_min_prop = vehicle.ascent_separation_min_main_propellant_kg;
        double sep_min_prop_target = base_sep_min_prop;
        // L6.5: Azimuth-invariant ECI velocity for EO MECO (eliminates 371 m/s polar-SSO ENU bias)
        const double v_earth_e_now =
            kOmegaEarth * (kEarthRadiusM + std::max(0.0, est.pos_enu_m[2])) *
            std::cos(deg2rad(latitude_deg));
        const double v_eci_now = std::sqrt(
            (est.vel_enu_m_s[0] + v_earth_e_now) * (est.vel_enu_m_s[0] + v_earth_e_now) +
            est.vel_enu_m_s[1] * est.vel_enu_m_s[1] + est.vel_enu_m_s[2] * est.vel_enu_m_s[2]
        );
        const double v_eci_ref =
            1'635.0 + kOmegaEarth * (kEarthRadiusM + 50'000.0) * std::cos(deg2rad(37.0));
        const bool eo_vel_reached =
            vehicle.use_v60_core_physics ? (v_eci_now >= v_eci_ref) : (norm3(est.vel_enu_m_s) >= 1'635.0);
        const bool has_custom_az = std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 1e-6;
        const double az_rad = deg2rad(gnc_v2.launch_azimuth_deg);
        const double u_dr_x = has_custom_az ? std::sin(az_rad) : 1.0;
        const double u_dr_y = has_custom_az ? std::cos(az_rad) : 0.0;
        const double u_cr_x = has_custom_az ? std::cos(az_rad) : 0.0;
        const double u_cr_y = has_custom_az ? -std::sin(az_rad) : 1.0;

        const double v_air_dr =
            has_custom_az ? (v_air[0] * u_dr_x + v_air[1] * u_dr_y) : v_air[0];
        const double v_air_cr =
            has_custom_az ? (v_air[0] * u_cr_x + v_air[1] * u_cr_y) : v_air[1];
        const double v_in_dr =
            has_custom_az ? (est.vel_enu_m_s[0] * u_dr_x + est.vel_enu_m_s[1] * u_dr_y)
                          : est.vel_enu_m_s[0];
        const double v_in_cr =
            has_custom_az ? (est.vel_enu_m_s[0] * u_cr_x + est.vel_enu_m_s[1] * u_cr_y)
                          : est.vel_enu_m_s[1];

        const double flow_x =
            (speed > 20.0) ? std::atan2(v_air_dr, std::max(v_air[2], 1.0)) : 0.0;
        const double flow_y =
            (speed > 20.0) ? std::atan2(v_air_cr, std::max(v_air[2], 1.0)) : 0.0;
        const double flow_inert_x =
            (est.vel_enu_m_s[2] > 20.0)
                ? std::atan2(v_in_dr, std::max(est.vel_enu_m_s[2], 1.0))
                : 0.0;
        const double flow_inert_y =
            (est.vel_enu_m_s[2] > 20.0)
                ? std::atan2(v_in_cr, std::max(est.vel_enu_m_s[2], 1.0))
                : 0.0;

        // v11.0 Pillar 1: Live Tsiolkovsky RTLS boostback & Stage 2 ECI MECO state predictor
        // (pure physics, azimuth-invariant, 100% isolated on use_v110_general_gnc).
        bool v110_peg_valid = false;
        double v110_t_go_peg = 0.0;
        double v110_h_meco_pred = est.pos_enu_m[2];
        double v110_vh_eci_meco = 0.0;
        double v110_bb_req_kg = 0.0;
        if (gnc_v2.use_v110_general_gnc && (!is_abort_ascent) && (!fdir_eo_ascent) &&
            est.pos_enu_m[2] > 12'000.0 && est.vel_enu_m_s[2] > 80.0) {
            const double t_vac_nom = engine_thrust_n(1.0, 0.0);
            const double mdot_vac_nom = std::max(engine_flow_kg_s(1.0), 1.0);
            const double ve_vac_est = t_vac_nom / mdot_vac_nom;
            const double ts_peg = clamp_val(est.thrust_scale_est, 0.92, 1.08);
            const double m_meco_tot = std::max(
                10'000.0,
                vehicle.booster_dry_mass_kg() + base_sep_min_prop +
                    std::max(est.rcs_propellant_kg, 0.0) + vehicle.upper_total_mass_kg
            );
            const double m_mid_peg = 0.5 * (mass + m_meco_tot);
            const double t_avg_peg =
                std::min(t_vac_nom * ts_peg, 3.88 * kG0 * m_mid_peg / 1.015);
            const double mdot_avg_peg = std::max(1.0, t_avg_peg / std::max(ve_vac_est, 100.0));
            const double rem_prop_peg =
                std::max(0.0, prop_est_kg - (base_sep_min_prop + shutdown_res));
            v110_t_go_peg = clamp_val(rem_prop_peg / mdot_avg_peg, 0.0, 75.0);
            // Exact 4-step midpoint 2D gravity-turn forward integration to MECO:
            // eliminates constant-pitch altitude (+11 km) & velocity (-240 m/s) bias at z=14..35 km.
            double z_s = est.pos_enu_m[2];
            double rdr_s =
                has_custom_az ? (est.pos_enu_m[0] * u_dr_x + est.pos_enu_m[1] * u_dr_y)
                              : est.pos_enu_m[0];
            double vz_s = est.vel_enu_m_s[2];
            double vdr_s = v_in_dr;
            double m_s = mass;
            const double dt_s = v110_t_go_peg * 0.25;
            if (dt_s > 1e-4) {
                for (int isub = 0; isub < 4; ++isub) {
                    const double g_s = gravity_at(z_s);
                    const double t_s =
                        std::min(t_vac_nom * ts_peg, 3.88 * kG0 * m_s / 1.015);
                    const double mdot_s = std::max(1.0, t_s / std::max(ve_vac_est, 100.0));
                    const double m_mid_s = std::max(m_meco_tot, m_s - 0.5 * mdot_s * dt_s);
                    const double a_s = t_s / std::max(m_mid_s, 1.0);
                    const double spd_s = std::max(1.0, std::hypot(vdr_s, std::max(vz_s, 1.0)));
                    const double sin_p = vdr_s / spd_s;
                    const double cos_p = std::max(vz_s, 1.0) / spd_s;
                    const double az_s = a_s * cos_p - g_s;
                    const double adr_s = a_s * sin_p;
                    z_s += vz_s * dt_s + 0.5 * az_s * dt_s * dt_s;
                    rdr_s += vdr_s * dt_s + 0.5 * adr_s * dt_s * dt_s;
                    vz_s += az_s * dt_s;
                    vdr_s += adr_s * dt_s;
                    m_s = std::max(m_meco_tot, m_s - mdot_s * dt_s);
                }
            }
            const double vz_meco_p = vz_s;
            v110_h_meco_pred = z_s;
            const double vdr_meco_p = vdr_s;
            const double rdr_meco_p = rdr_s;
            const double v_earth_meco =
                kOmegaEarth * (kEarthRadiusM + std::max(0.0, v110_h_meco_pred)) *
                std::cos(deg2rad(latitude_deg));
            const double vm_e = vdr_meco_p * u_dr_x + v_in_cr * u_cr_x + v_earth_meco;
            const double vm_n = vdr_meco_p * u_dr_y + v_in_cr * u_cr_y;
            v110_vh_eci_meco = std::hypot(vm_e, vm_n);
            if (!asds_mode_active_) {
                constexpr double kTFlipEst = 18.0;
                const double z_bb0 = std::max(
                    1'000.0,
                    v110_h_meco_pred + vz_meco_p * kTFlipEst - 0.5 * kG0 * kTFlipEst * kTFlipEst
                );
                const double vz_bb0 = vz_meco_p - kG0 * kTFlipEst;
                const double rdr_bb0 = rdr_meco_p + vdr_meco_p * kTFlipEst;
                const double t_ball = std::max(
                    60.0,
                    (vz_bb0 + std::sqrt(std::max(0.0, vz_bb0 * vz_bb0 + 2.0 * kG0 * z_bb0))) /
                            kG0 -
                        18.0
                );
                const double m_s1_sep =
                    vehicle.booster_dry_mass_kg() + base_sep_min_prop +
                    std::max(est.rcs_propellant_kg, 0.0);
                // 3-iteration finite-burn boostback fixed-point solve (accounts for downrange
                // drift during the 20..65 s 3-engine boostback burn and reentry drag factor).
                const double mdot_bb = std::max(1.0, 0.36 * mdot_vac_nom * ts_peg);
                double m_bb_est = 4'500.0;
                double v_ret_req = -400.0;
                for (int it_bb = 0; it_bb < 3; ++it_bb) {
                    const double t_bb = clamp_val(m_bb_est / mdot_bb, 8.0, 75.0);
                    const double rdr_bb_end =
                        std::max(0.0, rdr_bb0 + 0.5 * (vdr_meco_p + v_ret_req) * t_bb);
                    const double t_rem = std::max(45.0, t_ball - t_bb);
                    v_ret_req = -1.20 * rdr_bb_end / t_rem;
                    const double dv_bb_req =
                        1.06 * std::hypot(std::max(0.0, vdr_meco_p - v_ret_req), v_in_cr);
                    m_bb_est =
                        m_s1_sep * (1.0 - std::exp(-dv_bb_req / std::max(ve_vac_est, 100.0)));
                }
                v110_bb_req_kg = m_bb_est;
            }
            v110_peg_valid = true;
        }

        if (is_abort_ascent) {
            sep_min_prop_target = 3'500.0;
            if (prop_est_kg <= sep_min_prop_target + shutdown_res ||
                (eo_vel_reached && est.pos_enu_m[2] >= 48'000.0) ||
                est.pos_enu_m[2] >= vehicle.ascent_separation_altitude_m + 18'000.0) {
                cutoff_pending = true;
            }
        } else if (fdir_eo_ascent) {
            sep_min_prop_target =
                (vehicle.rcs_proportional_mode && asds_mode_active_)
                    ? std::min(8'500.0, base_sep_min_prop)
                    : 9'500.0;
            if (prop_est_kg <= sep_min_prop_target + shutdown_res ||
                (prop_est_kg <= base_sep_min_prop + shutdown_res && eo_vel_reached) ||
                est.pos_enu_m[2] >=
                    vehicle.ascent_separation_altitude_m + 0.75 * vehicle.ascent_separation_tolerance_m) {
                cutoff_pending = true;
            }
        } else {
            if (gnc_v2.use_v70_ground_vortex_ff && (!vehicle.rcs_proportional_mode) &&
                base_sep_min_prop > 10'000.0) {
                const double east_frac = std::sin(deg2rad(gnc_v2.launch_azimuth_deg));
                if (east_frac > 0.50 && (!gnc_v2.use_asds_landing)) {
                    sep_min_prop_target =
                        base_sep_min_prop + 200.0 * clamp_val((east_frac - 0.50) / 0.50, 0.0, 1.0);
                }
            }
            // v11.0 Pillar 1: Spec-legal upward RTLS boostback fuel protection (only raises
            // MECO prop above base_sep_min_prop when finite-burn boostback > 7,150 kg & S2 spare).
            if (v110_peg_valid && (!asds_mode_active_) && est.pos_enu_m[2] > 32'000.0 &&
                v110_t_go_peg < 12.0 && v110_bb_req_kg > 7'150.0 && v110_vh_eci_meco > 1'240.0) {
                const double extra_bb =
                    clamp_val(v110_bb_req_kg - 7'150.0, 0.0, 1'150.0) *
                    smoothstep((v110_vh_eci_meco - 1'240.0) / 140.0);
                sep_min_prop_target = std::max(sep_min_prop_target, base_sep_min_prop + extra_bb);
            }
            if (prop_est_kg <= sep_min_prop_target + shutdown_res ||
                est.pos_enu_m[2] >=
                    vehicle.ascent_separation_altitude_m + 0.75 * vehicle.ascent_separation_tolerance_m) {
                cutoff_pending = true;
            }
        }

        const Vec3 w1k = forecast_wind->at(1'000.0, 0.0);
        const Vec3 w4k = forecast_wind->at(4'000.0, 0.0);
        const double w1_dr = has_custom_az ? (w1k[0] * u_dr_x + w1k[1] * u_dr_y) : w1k[0];
        const double w4_dr = has_custom_az ? (w4k[0] * u_dr_x + w4k[1] * u_dr_y) : w4k[0];
        const double w1_cr = has_custom_az ? (w1k[0] * u_cr_x + w1k[1] * u_cr_y) : w1k[1];
        const double w4_cr = has_custom_az ? (w4k[0] * u_cr_x + w4k[1] * u_cr_y) : w4k[1];
        const Vec3 w10k = forecast_wind->at(10'000.0, 0.0);
        const double w10_dr = has_custom_az ? (w10k[0] * u_dr_x + w10k[1] * u_dr_y) : w10k[0];
        const double w10_cr = has_custom_az ? (w10k[0] * u_cr_x + w10k[1] * u_cr_y) : w10k[1];
        const bool v90_asc =
            vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0;
        const bool is_polar_kick =
            vehicle.use_v50_full_thermo_tvc && gnc_v2.use_v70_ground_vortex_ff &&
            std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 25.0;
        const double w_tw_asds_raw =
            (gnc_v2.use_v82_zerohover_glide && asds_mode_active_)
                ? smoothstep((w1_dr - 1.0) / 3.0)
                : 0.0;
        // v9.0 ASDS: do not pitch early/flat on surface tailwind when strong headwind sits aloft
        const double w_tw_asds =
            v90_asc ? (w_tw_asds_raw * (1.0 - smoothstep((-w10_dr - 2.0) / 8.0)))
                    : w_tw_asds_raw;
        const double w_tw_rtls =
            (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_))
                ? smoothstep((w10_dr - 18.1) / 8.0)
                : 0.0;
        // v9.0 RTLS: compensate low-speed surface tailwind (> 3.0 m/s) that shifts relative
        // airflow vertical right after liftoff (prevents verticalization & S2 deorbit starvation).
        const double v90_rtls_surf_tw_deg =
            (v90_asc && (!asds_mode_active_)) ? (0.72 * std::max(0.0, w1_dr - 3.0)) : 0.0;
        double kick_deg = 0.0;
        if (is_polar_kick) {
            // DOLILU Polar SSO jet-stream tailwind pitchover lead (> 12 m/s deadband) and
            // headwind loft protection (< -14 m/s deadband): offsets extreme zero-AoA Max-Q
            // steepening/flattening without perturbing nominal or edge flights.
            // v9.0 exact 3D vector reconstruction follows pitchover cleanly without Euler loss,
            // so cap aloft tailwind lead and suppress it under opposing surface headwind.
            const double dolilu_tw_deg =
                v90_asc
                    ? (std::min(3.5, 0.11 * std::max(0.0, w10_dr - 15.0)) *
                       (1.0 - smoothstep((-w1_dr - 1.0) / 5.0)))
                    : (0.33 * std::max(0.0, w10_dr - 12.0));
            const double dolilu_hw_deg =
                gnc_v2.use_v82_zerohover_glide ? (1.00 * std::max(0.0, -w10_dr - 14.0)) : 0.0;
            // v10.0 SOTA Phase 5b: Polar SSO low-thrust gravity-turn loft (mirrors East RTLS
            // v91_ts_loft_deg; 0.000 deg on all ts >= 0.985 flights, saves ~1,500 kg boostback
            // propellant on low-thrust Polar SSO dispersion flights!).
            const double v100_polar_ts_def =
                (gnc_v2.use_v100_sota_gnc && (!asds_mode_active_))
                    ? std::max(0.0, 0.985 - est.thrust_scale_est)
                    : 0.0;
            const double v100_polar_ts_loft_deg = std::min(2.7, 78.0 * v100_polar_ts_def);
            const double polar_kick_min =
                gnc_v2.use_v82_zerohover_glide
                    ? std::max(
                          (v100_polar_ts_loft_deg > 0.5) ? 1.8 : (v90_asc ? 2.8 : 0.7),
                          6.2 - 5.5 * smoothstep((-w10_dr - 14.0) / 8.0) -
                              v100_polar_ts_loft_deg
                      )
                    : 6.2;
            const double polar_kick_max = gnc_v2.use_v82_zerohover_glide ? 20.0 : 11.0;
            kick_deg = clamp_val(
                s.final_pitch_deg + 0.16 * (0.65 * w1_dr + 0.35 * w4_dr) + dolilu_tw_deg +
                    v90_rtls_surf_tw_deg - dolilu_hw_deg - v100_polar_ts_loft_deg,
                polar_kick_min,
                polar_kick_max
            );
        } else {
            // Non-polar RTLS severe jet-stream tailwind lead strictly above edge-v2 max (18.0 m/s).
            const double rtls_tw_lead_deg =
                (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_))
                    ? (0.36 * std::max(0.0, w10_dr - 18.1))
                    : 0.0;
            const double rtls_tw_cap_add =
                (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_))
                    ? (9.5 * smoothstep((w10_dr - 18.1) / 10.0))
                    : 0.0;
            const double v90_asds_hw_loft_deg =
                (v90_asc && asds_mode_active_)
                    ? std::min(2.4, 0.15 * std::max(0.0, -w10_dr - 6.0))
                    : 0.0;
            const double v90_rtls_surf_cap_add =
                (v90_asc && (!asds_mode_active_)) ? (6.0 * smoothstep((w1_dr - 3.5) / 6.0)) : 0.0;
            // v9.1 first-principles gravity-turn TWR_0 compensation: when online IMU thrust_scale
            // observer measures low thrust (< 0.985) during liftoff (t=0..12 s), reduce initial
            // East-RTLS pitchover kick (and suppress surface-tailwind over-pitch under opposing
            // aloft headwind) so the gravity turn naturally lofts to MECO q < 500 Pa with zero
            // high-Q AoA penalty (0.000 deg on all nominal flights!).
            const double v91_ts_def =
                (v90_asc && (!asds_mode_active_))
                    ? std::max(0.0, 0.985 - est.thrust_scale_est)
                    : 0.0;
            const double v91_ts_loft_deg = std::min(4.2, 95.0 * v91_ts_def);
            // v10.0 SOTA Phase 5c: Causal online-KF low-thrust loft for ASDS headwind flights
            // (0.000 deg for ts >= 0.985) and tailwind over-pitch damping on low-thrust East RTLS
            // (prevents MECO q >= 3,000 Pa trap on ts=0.95 extreme dispersion flights).
            const double v100_asds_ts_def =
                (gnc_v2.use_v100_sota_gnc && asds_mode_active_)
                    ? std::max(0.0, 0.985 - est.thrust_scale_est)
                    : 0.0;
            // Gate ASDS low-thrust loft on surface headwind (w1_dr < -3 m/s tilts liftoff v_air
            // downrange and flattens low-TWR gravity turns; tailwind flights stay untouched).
            const double w_asds_hw_surf = smoothstep((-w1_dr - 3.0) / 6.0);
            const double v100_asds_ts_loft_deg =
                (v100_asds_ts_def > 0.0)
                    ? (w_asds_hw_surf *
                       std::min(5.2, 110.0 * v100_asds_ts_def +
                                         1.6 * smoothstep((-w10_dr - 15.0) / 10.0)))
                    : 0.0;
            const double v100_rtls_tw_ts_sc =
                (gnc_v2.use_v100_sota_gnc && (!asds_mode_active_))
                    ? (1.0 - 0.65 * smoothstep((v91_ts_def - 0.015) / 0.015))
                    : 1.0;
            const double v91_surf_tw_scale =
                (1.0 - smoothstep((v91_ts_def - 0.015) / 0.015) *
                           smoothstep((-w10_dr - 2.0) / 8.0)) *
                v100_rtls_tw_ts_sc;
            const double east_kick_min =
                (v91_ts_def > 0.015)
                    ? 0.6
                    : ((v100_asds_ts_loft_deg > 3.5)
                           ? 0.2
                           : ((v100_asds_ts_loft_deg > 0.5)
                                  ? 1.2
                                  : ((v91_ts_loft_deg > 0.1) ? 2.0 : 3.5)));
            // v10.1 Wave 11: Mirror RTLS surface-tailwind pitchover compensation on ASDS so strong
            // eastward surface tailwinds (> 5 m/s) cannot flip the zero-AoA gravity turn
            // backward (westward), while damping to 0 on low-thrust (ts < 0.976) dispersions
            // so low-TWR / high-drag flights (goasds-s6-disp-01, ts=0.95) never over-pitch flat.
            const double v101_asds_tw_ts_sc =
                1.0 - smoothstep((v100_asds_ts_def - 0.022) / 0.016);
            const double v101_asds_surf_tw_deg =
                (gnc_v2.use_v100_sota_gnc && asds_mode_active_)
                    ? (v101_asds_tw_ts_sc * 0.48 * std::max(0.0, w1_dr - 5.0) *
                       (1.0 - smoothstep((-w10_dr - 4.0) / 8.0)))
                    : 0.0;
            const double v101_asds_surf_cap_add =
                (gnc_v2.use_v100_sota_gnc && asds_mode_active_)
                    ? (v101_asds_tw_ts_sc * 4.0 * smoothstep((w1_dr - 5.0) / 6.0) *
                       (1.0 - smoothstep((-w10_dr - 4.0) / 8.0)))
                    : 0.0;
            kick_deg = clamp_val(
                s.final_pitch_deg + (0.16 + 0.22 * w_tw_asds) * (0.65 * w1_dr + 0.35 * w4_dr) +
                    v100_rtls_tw_ts_sc * rtls_tw_lead_deg +
                    v91_surf_tw_scale * v90_rtls_surf_tw_deg + v101_asds_surf_tw_deg -
                    v90_asds_hw_loft_deg - v91_ts_loft_deg - v100_asds_ts_loft_deg,
                east_kick_min,
                9.5 + 2.5 * w_tw_asds + rtls_tw_cap_add + v90_rtls_surf_cap_add +
                    v101_asds_surf_cap_add
            );
        }
        // WinterJet crosswind pitchover lead strictly above edge-v2 max crosswind (18.0 m/s).
        const double jet_cr_excess = std::max(0.0, std::abs(w10_cr) - 18.1);
        const double w_hw_cr_sc = 1.0 - 0.35 * smoothstep((-w10_dr - 6.0) / 10.0);
        const double w_jet_cr_on =
            (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) && jet_cr_excess > 0.0)
                ? smoothstep(jet_cr_excess / 1.5)
                : 0.0;
        const double jet_cr_lead_deg =
            (w_jet_cr_on > 0.0)
                ? std::copysign(0.31 * w_hw_cr_sc * jet_cr_excess, w10_cr)
                : 0.0;
        const double w_wc_coriolis =
            (w_jet_cr_on > 0.0)
                ? (w_jet_cr_on * std::max(
                       (w1_cr < 0.0)
                           ? std::max(
                                 smoothstep((-w1_cr - 5.5) / 1.5),
                                 smoothstep((std::abs(w10_cr) - 30.0) / 3.0)
                             )
                           : 0.0,
                       smoothstep((std::abs(w10_cr) - 30.0) / 3.0) *
                           smoothstep((w1_cr - 8.0) / 2.5)
                   ))
                : 0.0;
        const double low_alt_wc_deg =
            w_wc_coriolis * (0.58 * w1_cr +
                             std::copysign(0.95 * std::max(0.0, std::abs(w4_cr) - 17.5), w4_cr));
        const double v90_cr_pos =
            std::min(0.32 * std::max(0.0, std::abs(w10_cr) - 14.5), 1.15) *
            (1.0 - smoothstep((std::abs(w10_cr) - 26.5) / 5.5));
        const double v90_cr_neg =
            (!is_polar_kick)
                ? std::min(0.032 * std::max(0.0, std::abs(w10_cr) - 32.0), 0.58)
                : 0.0;
        const double v90_polar_jet_cr =
            (vehicle.rcs_proportional_mode && (!asds_mode_active_) && is_polar_kick &&
             std::abs(w10_cr) > 30.0)
                ? std::copysign(
                      std::min(0.30 * (std::abs(w10_cr) - 30.0), 4.0), w10_cr
                  )
                : 0.0;
        const double v90_asds_cr_lead =
            (vehicle.rcs_proportional_mode && asds_mode_active_ && std::abs(w10_cr) > 14.0)
                ? std::copysign(
                      std::min(0.24 * (std::abs(w10_cr) - 14.0), 1.45), w10_cr
                  )
                : 0.0;
        const double v90_cr_lead_deg =
            (vehicle.rcs_proportional_mode && (!asds_mode_active_))
                ? (((w10_cr >= 0.0) ? 1.0 : -1.0) * (v90_cr_pos - v90_cr_neg) + v90_polar_jet_cr)
                : v90_asds_cr_lead;
        const double kick_y_lim =
            (w_jet_cr_on > 1e-6)
                ? ((vehicle.rcs_proportional_mode && is_polar_kick) ? 26.5 : 24.0)
                : ((vehicle.rcs_proportional_mode && (!asds_mode_active_) &&
                    std::abs(w10_cr) > 14.5)
                       ? 4.8
                       : ((vehicle.rcs_proportional_mode && asds_mode_active_ &&
                           std::abs(w10_cr) > 14.0)
                              ? 4.2
                              : 3.0));
        const double v90_same_sign_cr =
            (w1_cr * w10_cr > 0.0)
                ? (0.38 * w1_cr * smoothstep((std::abs(w1_cr) - 5.0) / 3.0) *
                   smoothstep((std::abs(w10_cr) - 35.0) / 6.0))
                : 0.0;
        const double v90_ky_lim =
            14.2 + 1.8 * smoothstep((std::abs(w10_cr) - 43.0) / 5.0);
        const double kick_y_deg =
            (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0)
                ? (asds_mode_active_
                       ? clamp_val(0.32 * w1_cr + 0.12 * w4_cr + 0.08 * w10_cr, -13.0, 13.0)
                       : clamp_val(
                             0.15 * w1_cr + 0.11 * w4_cr + 0.09 * w10_cr + v90_same_sign_cr,
                             -v90_ky_lim,
                             v90_ky_lim
                         ))
                : clamp_val(
                      0.16 * (0.65 * w1_cr + 0.35 * w4_cr) + jet_cr_lead_deg + low_alt_wc_deg +
                          v90_cr_lead_deg,
                      -kick_y_lim,
                      kick_y_lim
                  );
        const double t_asc =
            (gnc_v2.use_hold_down_sequencer && has_liftoff_time_)
                ? std::max(0.0, est.time_s - liftoff_time_s_)
                : est.time_s;
        const double pitch_start_eff =
            s.pitch_start_s - 2.2 * w_tw_asds - 1.1 * w_tw_rtls;
        const double t_kick_end = pitch_start_eff + s.pitch_duration_s;

        double v90_asds_flat_w = 0.0;
        double v101_asds_steep_w = 0.0;
        double pitch_x = 0.0, pitch_y = 0.0;
        if (t_asc < pitch_start_eff) {
            pitch_x = 0.0;
            pitch_y = 0.0;
            if (gnc_v2.use_hold_down_sequencer && est.pos_enu_m[2] > 16.0 &&
                est.pos_enu_m[2] < 58.0) {
                const double tw_in = smoothstep((est.pos_enu_m[2] - 16.0) / 6.0);
                const double tw_out = 1.0 - smoothstep((est.pos_enu_m[2] - 34.0) / 22.0);
                const double tw_pitch = deg2rad(1.2) * tw_in * tw_out;
                // Pitch gently away from the -X West launch tower
                pitch_x = has_custom_az ? (tw_pitch * u_dr_x) : tw_pitch;
                pitch_y = has_custom_az ? (tw_pitch * u_cr_x) : 0.0;
            }
        } else if (t_asc < t_kick_end) {
            const double u_k = smoothstep((t_asc - pitch_start_eff) / s.pitch_duration_s);
            pitch_x = deg2rad(kick_deg) * u_k;
            pitch_y = deg2rad(kick_y_deg) * u_k;
        } else {
            const double gt_blend = smoothstep((t_asc - t_kick_end) / 4.0);
            pitch_x = (1.0 - gt_blend) * deg2rad(kick_deg) + gt_blend * flow_inert_x;
            pitch_y = (1.0 - gt_blend) * deg2rad(kick_y_deg) + gt_blend * flow_inert_y;
            const bool is_polar_gt =
                vehicle.use_v50_full_thermo_tvc &&
                std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 25.0;
            const double gt_alt_start =
                (gnc_v2.use_block2_margin_hardening && asds_mode_active_)
                    ? 3'200.0
                    : ((is_polar_gt && gnc_v2.use_v70_ground_vortex_ff) ? 5'500.0 : 10'000.0);
            if (est.pos_enu_m[2] > gt_alt_start) {
                const double base_px_gt = pitch_x;
                const double base_py_gt = pitch_y;
                const double rem = std::max(
                    0.0, est.main_propellant_kg - vehicle.ascent_separation_min_main_propellant_kg
                );
                const double tot_burn = std::max(
                    vehicle.main_propellant_kg - vehicle.ascent_separation_min_main_propellant_kg, 1.0
                );
                const double frac = clamp_val(1.0 - rem / tot_burn, 0.0, 1.0);
                double w_hw_env_asc = 0.0;
                if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                    forecast_wind != nullptr) {
                    const Vec3 w_fc0_asc = forecast_wind->at(10.0, 0.0);
                    const double w_fc0_asc_mag = std::hypot(w_fc0_asc[0], w_fc0_asc[1]);
                    const double w_fc10_asc_mag = std::hypot(w10k[0], w10k[1]);
                    w_hw_env_asc = std::max(
                        smoothstep((w_fc0_asc_mag - 11.1) / 1.2),
                        smoothstep((w_fc10_asc_mag - 21.6) / 0.75) *
                            smoothstep((w_fc0_asc_mag - 6.0) / 1.5)
                    );
                }
                const double back_v_thr = 40.0 + 45.0 * w_hw_env_asc;
                const double w_back_asc =
                    (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) && v_in_dr < back_v_thr)
                        ? (smoothstep((back_v_thr - v_in_dr) / (60.0 + 10.0 * w_hw_env_asc)) *
                           smoothstep((20'000.0 - q_pa) / 10'000.0))
                        : 0.0;
                double target_gt_deg =
                    is_polar_gt ? (gnc_v2.use_v70_ground_vortex_ff ? 72.0 : 42.0)
                                : (38.5 + 24.0 * w_back_asc);
                double v90_steep_w = 0.0;
                if (v90_asc && (!asds_mode_active_)) {
                    if (is_polar_gt && gnc_v2.use_v70_ground_vortex_ff) {
                        // Scale polar pitchover continuously by Earth-rotation retrograde penalty:
                        // az=180 deg (0 m/s penalty) -> 54 deg; az=212 deg (-190 m/s) -> 72 deg.
                        // Under v11.0 Pillar 1, cap open-loop retrograde pitch at 58 deg and let
                        // closed-loop vacuum PEG balance exact MECO altitude, S2 ECI & boostback.
                        const double retro_frac = clamp_val(-std::sin(az_rad), 0.0, 0.70);
                        target_gt_deg = gnc_v2.use_v110_general_gnc
                                            ? std::min(58.0, 54.0 + 18.0 * retro_frac)
                                            : (54.0 + 34.0 * retro_frac);
                        // Closed-loop altitude-lag & over-flat guard (prevents low-TWR th=0.95
                        // or strong aloft-tailwind flights from flattening past RTLS boostback).
                        const double h_ref_p = 50'000.0 * frac * frac;
                        const double h_lag_w =
                            smoothstep((h_ref_p - est.pos_enu_m[2] - 1'200.0) / 4'500.0) *
                            smoothstep((frac - 0.30) / 0.20);
                        const double px_max_p =
                            deg2rad(25.0 + 35.0 * smoothstep((est.pos_enu_m[2] - 8'000.0) / 32'000.0));
                        const double flat_p_w =
                            smoothstep((rad2deg(flow_inert_x - px_max_p) - 2.0) / 6.0) *
                            smoothstep((frac - 0.30) / 0.20);
                        target_gt_deg -= 22.0 * std::max(h_lag_w, flat_p_w);
                        // Closed-loop polar steep-ascent recovery (surface tailwind -> S2 deorbit)
                        // plus v9.1 high-altitude separation-ceiling guard (prevents z > 78 km overshoot).
                        const double p_steep_def =
                            rad2deg(deg2rad(target_gt_deg) * frac - flow_inert_x);
                        const double p_steep_w =
                            smoothstep((p_steep_def - 3.0) / 8.0) *
                            smoothstep((frac - 0.32) / 0.15) *
                            smoothstep((18'000.0 - q_pa) / 8'000.0);
                        const double p_hi_z_w =
                            smoothstep((est.pos_enu_m[2] - 36'000.0) / 10'000.0) *
                            smoothstep((est.vel_enu_m_s[2] - 460.0) / 220.0);
                        target_gt_deg += 18.0 * p_steep_w + 26.0 * p_hi_z_w;
                    } else if (!is_polar_gt) {
                        // Closed-loop post-Max-Q steep-ascent guard (recovers East RTLS flights
                        // steepened by surface tailwind so S2 always receives full orbital energy).
                        const double steep_def_deg =
                            rad2deg(deg2rad(38.5) * frac - flow_inert_x);
                        v90_steep_w =
                            smoothstep((steep_def_deg - 4.0) / 8.0) *
                            smoothstep((frac - 0.35) / 0.15) *
                            smoothstep((18'000.0 - q_pa) / 8'000.0);
                        target_gt_deg += 16.0 * v90_steep_w;
                        // v9.1 East-RTLS closed-loop altitude-lag & over-flat guard (mirrors Polar
                        // RTLS & ASDS guards: ceiling 18->38 deg matches nominal 38.5 deg target so
                        // zero activation on nominal RTLS while lifting S5 thr=0.95 to q < 400 Pa).
                        const double h_ref_e = 56'000.0 * frac * frac;
                        const double h_lag_e =
                            smoothstep((h_ref_e - est.pos_enu_m[2] - 1'600.0) / 4'500.0) *
                            smoothstep((frac - 0.28) / 0.18);
                        const double px_max_e =
                            deg2rad(18.0 + 20.0 * smoothstep((est.pos_enu_m[2] - 6'000.0) / 34'000.0));
                        const double exc_flat_e = rad2deg(flow_inert_x - px_max_e);
                        const double flat_e_w =
                            smoothstep((exc_flat_e - 1.2) / 4.0) *
                            smoothstep((frac - 0.20) / 0.15);
                        const double v91_rtls_flat_w = std::max(h_lag_e, flat_e_w);
                        if (v91_rtls_flat_w > 1e-6) {
                            target_gt_deg -= 30.0 * v91_rtls_flat_w;
                            v90_asds_flat_w = std::max(v90_asds_flat_w, v91_rtls_flat_w);
                        }
                    }
                }
                double target_gt = deg2rad(target_gt_deg) * frac;
                if (v90_asc && (!asds_mode_active_) && (!is_polar_gt) && v90_asds_flat_w > 1e-6) {
                    const double px_max_e2 =
                        deg2rad(18.0 + 20.0 * smoothstep((est.pos_enu_m[2] - 6'000.0) / 34'000.0));
                    if (flow_inert_x > px_max_e2) {
                        const double pull_e = px_max_e2 - 0.70 * (flow_inert_x - px_max_e2);
                        target_gt = std::min(target_gt, pull_e);
                    }
                }
                const bool asds_b2 = gnc_v2.use_block2_margin_hardening && asds_mode_active_;
                if (v90_asc && asds_b2 && est.pos_enu_m[2] > 4'000.0) {
                    // Closed-loop ASDS climb-angle floor: prevents low-TWR / high-drag / aloft
                    // headwind flights from flattening horizontally into dense atmosphere.
                    const double px_max_a =
                        deg2rad(20.0 + 42.0 * smoothstep((est.pos_enu_m[2] - 4'000.0) / 30'000.0));
                    const double exc_flat_deg = rad2deg(flow_inert_x - px_max_a);
                    if (exc_flat_deg > 0.0) {
                        v90_asds_flat_w = smoothstep((exc_flat_deg - 1.5) / 4.5);
                        const double pull_tgt = px_max_a - 0.60 * (flow_inert_x - px_max_a);
                        target_gt = std::min(target_gt, pull_tgt);
                    }
                    if (gnc_v2.use_v100_sota_gnc) {
                        // v10.1 Wave 12: Headwind-gated, Max-Q-safe ASDS steep-ascent recovery:
                        // - Zero activation under strong surface headwind (w1_dr < -6 m/s -> leaves
                        //   s5-disp-049 off=0 untouched).
                        // - Inside high-Q (q >= 19.5 kPa), caps pull to <= 0.7 deg (well below
                        //   2.96 deg HQA cap -> leaves s5-disp-150 safe) while recovering lofted
                        //   ascents (s5-disp-037, s2-fj-145) cleanly onto the ASDS corridor.
                        const double w_no_hw_a = smoothstep((w1_dr + 6.0) / 5.0);
                        const double px_min_a =
                            deg2rad(3.5 + 22.0 * smoothstep((frac - 0.16) / 0.42));
                        const double def_steep_deg = rad2deg(px_min_a - flow_inert_x);
                        if (def_steep_deg > 0.0 && w_no_hw_a > 1e-6) {
                            const double w_lo_q_a =
                                1.0 - smoothstep((q_pa - 16'500.0) / 3'000.0);
                            v101_asds_steep_w =
                                w_no_hw_a * smoothstep((def_steep_deg - 1.5) / 5.0) *
                                smoothstep((est.pos_enu_m[2] - 4'000.0) / 2'500.0) *
                                w_lo_q_a;
                            target_gt = std::max(
                                target_gt, px_min_a + deg2rad(16.0) * v101_asds_steep_w
                            );
                            v90_steep_w = std::max(v90_steep_w, v101_asds_steep_w);
                        }
                    }
                }
                const double trim_span_deg =
                    (asds_b2 ? 22.7
                             : ((is_polar_gt && gnc_v2.use_v70_ground_vortex_ff) ? 38.0 : 14.7)) +
                    28.0 * w_back_asc + 18.0 * v90_steep_w;
                const double trim_q_top =
                    (is_polar_gt && gnc_v2.use_v70_ground_vortex_ff) ? 16'500.0 : 13'500.0;
                const double trim_q_span =
                    (is_polar_gt && gnc_v2.use_v70_ground_vortex_ff) ? 10'000.0 : 8'500.0;
                double trim_lim =
                    deg2rad(2.3 + trim_span_deg * smoothstep((trim_q_top - q_pa) / trim_q_span));
                if (v90_asds_flat_w > 1e-6) {
                    const double flat_lim_deg =
                        3.15 + 10.85 * smoothstep((20'000.0 - q_pa) / 8'000.0);
                    trim_lim = std::max(trim_lim, deg2rad(flat_lim_deg) * v90_asds_flat_w);
                }
                const double gt_gain =
                    ((asds_b2 && q_pa < 9'500.0)
                         ? 2.60
                         : ((is_polar_gt && gnc_v2.use_v70_ground_vortex_ff && q_pa < 9'500.0)
                                ? 2.80
                                : 1.60)) +
                    2.40 * w_back_asc + 1.40 * v90_steep_w + 1.20 * v90_asds_flat_w;
                pitch_x = flow_inert_x +
                          clamp_val(gt_gain * (target_gt - flow_inert_x), -trim_lim, trim_lim);
                const bool use_asds_fts =
                    asds_b2 && est.pos_enu_m[2] > 8'500.0 && q_pa < 32'000.0;
                const double fts_q_lim = gnc_v2.use_block2_margin_hardening ? 32'000.0 : 18'000.0;
                const double p_cr = has_custom_az
                                        ? (est.pos_enu_m[0] * u_cr_x + est.pos_enu_m[1] * u_cr_y)
                                        : est.pos_enu_m[1];
                const double z_f = std::max(0.0, est.pos_enu_m[2]);
                const double vz_f = est.vel_enu_m_s[2];
                const double t_imp_f =
                    (vz_f + std::sqrt(std::max(0.0, vz_f * vz_f + 2.0 * kG0 * z_f))) / kG0;
                const double iip_cr_now = p_cr + v_in_cr * t_imp_f;
                if ((gnc_v2.use_hold_down_sequencer && q_pa < fts_q_lim) || use_asds_fts) {
                    const double iip_cr = iip_cr_now;
                    const double w_fts_emg_r =
                        (gnc_v2.use_block2_margin_hardening && (!use_asds_fts))
                            ? smoothstep((std::abs(iip_cr) - 10'000.0) / 6'000.0)
                            : 0.0;
                    const double w_fts_cl_hw =
                        (gnc_v2.use_v82_zerohover_glide && (!use_asds_fts) &&
                         std::abs(w10_cr) > 18.1)
                            ? (smoothstep((est.pos_enu_m[2] - 11'500.0) / 3'000.0) *
                               smoothstep((std::abs(iip_cr) - 5'500.0) / 4'000.0) *
                               (1.0 - smoothstep((q_pa - 25'000.0) / 4'000.0)))
                            : 0.0;
                    const double q_fts_unlock =
                        vehicle.rcs_proportional_mode
                            ? (vehicle.safety_high_q_alpha_min_q_pa - 800.0)
                            : 9'850.0;
                    const double fts_v90_loq_thr = v90_asc ? 3'500.0 : 5'500.0;
                    const double w_fts_hi_cr_v90 =
                        (vehicle.rcs_proportional_mode && gnc_v2.use_block2_margin_hardening &&
                         (!use_asds_fts) &&
                         ((!is_polar_gt) ||
                          std::abs(iip_cr) > (q_pa < q_fts_unlock ? fts_v90_loq_thr : 10'000.0)))
                            ? (smoothstep((est.pos_enu_m[2] - 10'000.0) / 2'500.0) *
                               smoothstep((std::abs(iip_cr) - (q_pa < q_fts_unlock ? fts_v90_loq_thr : 9'500.0)) /
                                          3'000.0) *
                               (1.0 - smoothstep((q_pa - 27'000.0) / 4'000.0)))
                            : 0.0;
                    const double w_fts_cl_loq =
                        std::max(w_fts_cl_hw, w_fts_hi_cr_v90) *
                        smoothstep(
                            (q_fts_unlock - q_pa) / (vehicle.rcs_proportional_mode ? 1'800.0 : 1'800.0)
                        );
                    const double w_fts_np_ext =
                        (vehicle.rcs_proportional_mode && (!use_asds_fts))
                            ? (w_fts_cl_loq *
                               smoothstep((std::abs(iip_cr) - (is_polar_gt ? 11'000.0 : 14'000.0)) /
                                          3'500.0))
                            : 0.0;
                    const double w_asds_midq_fts =
                        (vehicle.rcs_proportional_mode && use_asds_fts && q_pa < q_fts_unlock &&
                         q_pa > 2'200.0)
                            ? (smoothstep((q_fts_unlock - q_pa) / 1'800.0) *
                               smoothstep((q_pa - 2'200.0) / 1'500.0) *
                               smoothstep((std::abs(iip_cr) - 6'500.0) / 3'500.0))
                            : 0.0;
                    const double fts_lim_deg =
                        use_asds_fts
                            ? 30.0
                            : (gnc_v2.use_block2_margin_hardening
                                   ? (30.0 + 4.0 * w_fts_emg_r +
                                      (vehicle.rcs_proportional_mode ? 14.0 : 8.0) * w_fts_cl_loq +
                                      4.0 * w_fts_np_ext)
                                   : 12.0);
                    const double fts_div_m =
                        use_asds_fts
                            ? (950.0 - 250.0 * w_asds_midq_fts)
                            : (gnc_v2.use_block2_margin_hardening
                                   ? (550.0 - 100.0 * w_fts_emg_r -
                                      (v90_asc ? 260.0 : 220.0) * w_fts_cl_loq -
                                      160.0 * w_fts_hi_cr_v90)
                                   : 1'800.0);
                    const double fts_trim = clamp_val(
                        -deg2rad(iip_cr / fts_div_m), -deg2rad(fts_lim_deg), deg2rad(fts_lim_deg)
                    );
                    double y_trim_lim =
                        use_asds_fts
                            ? std::max(
                                  trim_lim,
                                  deg2rad(3.6 + 32.4 * smoothstep((18'000.0 - q_pa) / 12'000.0))
                              )
                            : std::max(
                                  trim_lim,
                                  deg2rad(
                                      (gnc_v2.use_block2_margin_hardening ? 3.6 : 3.2) +
                                      (gnc_v2.use_block2_margin_hardening ? 32.4 : 13.8) *
                                          smoothstep(
                                              gnc_v2.use_block2_margin_hardening
                                                  ? ((18'000.0 - q_pa) / 12'000.0)
                                                  : ((16'000.0 - q_pa) / 10'000.0)
                                          )
                                  )
                              );
                    if (w_fts_cl_loq > 1e-6) {
                        y_trim_lim = std::max(
                            y_trim_lim,
                            deg2rad(
                                4.4 + (34.0 + 6.0 * w_fts_np_ext) * smoothstep(
                                                 (q_fts_unlock - q_pa) /
                                                 (vehicle.rcs_proportional_mode ? 1'800.0 : 3'800.0)
                                             )
                            ) *
                                w_fts_cl_loq
                        );
                    }
                    double cmd_y_rel = 2.80 * (0.0 - flow_inert_y) + fts_trim;
                    // v10.0 SOTA Phase 1b (Loop 6): Strictly additive post-Max-Q crossrange
                    // velocity damping. Preserves v9.1 full 34-40 deg restoring turn and only
                    // augments in the same restoring direction when drifting outward.
                    if (gnc_v2.use_v100_sota_gnc && (!use_asds_fts) &&
                        est.pos_enu_m[2] > 8'500.0 && q_pa < vehicle.safety_high_q_alpha_min_q_pa) {
                        const double w_v100_fts =
                            smoothstep((est.pos_enu_m[2] - 8'500.0) / 2'000.0) *
                            smoothstep((std::abs(iip_cr_now) - 3'000.0) / 2'500.0);
                        const double w_v101_hi_cr =
                            smoothstep((std::abs(iip_cr_now) - 6'000.0) / 4'000.0) *
                            smoothstep((19'500.0 - q_pa) / 2'500.0);
                        const double fts_aug_cap = deg2rad(8.0 + 4.5 * w_v101_hi_cr);
                        const double fts_aug_rad =
                            clamp_val(
                                -deg2rad((0.16 + 0.08 * w_v101_hi_cr) * v_in_cr +
                                         (0.0004 + 0.00025 * w_v101_hi_cr) * iip_cr_now),
                                -fts_aug_cap,
                                fts_aug_cap
                            ) *
                            w_v100_fts;
                        if (fts_aug_rad * (-iip_cr_now) > 0.0) {
                            cmd_y_rel += fts_aug_rad;
                        }
                    }
                    pitch_y = flow_inert_y + clamp_val(cmd_y_rel, -y_trim_lim, y_trim_lim);
                } else {
                    pitch_y =
                        flow_inert_y + clamp_val(1.60 * (0.0 - flow_inert_y), -trim_lim, trim_lim);
                }
                if (gnc_v2.use_v65_smooth_gnc) {
                    const double w_gt_alt = smoothstep((est.pos_enu_m[2] - gt_alt_start) / 1'500.0);
                    pitch_x = (1.0 - w_gt_alt) * base_px_gt + w_gt_alt * pitch_x;
                    pitch_y = (1.0 - w_gt_alt) * base_py_gt + w_gt_alt * pitch_y;
                }
            }
            // Early crossrange-only FTS guard strictly for severe jet-stream crosswind (> 18.1 m/s),
            // or closed-loop measured crossrange excursion (> 5.5 km) under v9.1 unforecast S5 shear.
            if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                gnc_v2.use_hold_down_sequencer && (std::abs(w10_cr) > 18.1 || v90_asc) &&
                est.pos_enu_m[2] > 4'500.0 && est.pos_enu_m[2] <= gt_alt_start + 1'500.0 &&
                q_pa < 34'000.0) {
                const double p_cr_e = has_custom_az
                                          ? (est.pos_enu_m[0] * u_cr_x + est.pos_enu_m[1] * u_cr_y)
                                          : est.pos_enu_m[1];
                const double z_e = std::max(0.0, est.pos_enu_m[2]);
                const double vz_e = est.vel_enu_m_s[2];
                const double t_imp_e =
                    (vz_e + std::sqrt(std::max(0.0, vz_e * vz_e + 2.0 * kG0 * z_e))) / kG0;
                const double iip_cr_e = p_cr_e + v_in_cr * t_imp_e;
                const double cr_gate_e = (std::abs(w10_cr) > 18.1) ? 4'500.0 : 5'800.0;
                const double w_early_fts =
                    smoothstep((std::abs(iip_cr_e) - cr_gate_e) / 3'000.0) *
                    smoothstep((est.pos_enu_m[2] - 4'500.0) / 1'200.0) *
                    (1.0 - smoothstep((est.pos_enu_m[2] - gt_alt_start) / 1'500.0));
                if (w_early_fts > 1e-6) {
                    const double fts_e_trim =
                        clamp_val(-deg2rad(iip_cr_e / 950.0), -deg2rad(5.5), deg2rad(5.5));
                    const double target_py_e =
                        flow_inert_y + clamp_val(1.80 * (0.0 - flow_inert_y) + fts_e_trim,
                                                 -deg2rad(6.0), deg2rad(6.0));
                    pitch_y = (1.0 - w_early_fts) * pitch_y + w_early_fts * target_py_e;
                }
            }
            if (gnc_v2.use_v100_sota_gnc && (!asds_mode_active_) &&
                est.pos_enu_m[2] > 4'200.0 && q_pa < 32'000.0) {
                // v10.1 Wave 5: Separate high-crosswind FTS threat (|w10_cr| >= 13 m/s: s5-002/065/066)
                // from low-crosswind high-Q tailwind flights (|w10_cr| <= 10.5 m/s: s5-045/101).
                // Pre-20 kPa bleed runs unconditionally; high-Q bleed (3.40 deg) gates on |w10_cr|.
                const double p_cr_b2 = has_custom_az
                                           ? (est.pos_enu_m[0] * u_cr_x + est.pos_enu_m[1] * u_cr_y)
                                           : est.pos_enu_m[1];
                const double z_b2 = std::max(0.0, est.pos_enu_m[2]);
                const double vz_b2 = est.vel_enu_m_s[2];
                const double t_imp_b2 =
                    (vz_b2 + std::sqrt(std::max(0.0, vz_b2 * vz_b2 + 2.0 * kG0 * z_b2))) / kG0;
                const double iip_cr_b2 = p_cr_b2 + v_in_cr * t_imp_b2;
                const double w_hi_cr_w10_raw = smoothstep((std::abs(w10_cr) - 12.2) / 2.2);
                const double w_div_cr_v110 =
                    (gnc_v2.use_v110_general_gnc && (iip_cr_b2 * v_in_cr > 0.0))
                        ? (smoothstep((std::abs(iip_cr_b2) - 6'500.0) / 3'000.0) *
                           smoothstep((est.pos_enu_m[2] - 8'500.0) / 2'500.0))
                        : 0.0;
                const double w_hi_cr_w10 = std::max(w_hi_cr_w10_raw, w_div_cr_v110);
                const double w_in_hq_b2 = smoothstep((q_pa - 17'200.0) / 2'200.0);
                const double cr_gate_b2 =
                    3'500.0 + (1.0 - w_hi_cr_w10) * (1'500.0 + 6'000.0 * w_in_hq_b2);
                if (std::abs(iip_cr_b2) > cr_gate_b2) {
                    const double z_gate_b2 = 5'500.0 - 1'300.0 * (1.0 - w_in_hq_b2);
                    const double w_early_bleed =
                        smoothstep((est.pos_enu_m[2] - z_gate_b2) / 1'800.0) *
                        smoothstep((std::abs(iip_cr_b2) - cr_gate_b2) / 2'800.0) *
                        (1.0 - smoothstep((q_pa - 29'500.0) / 2'500.0));
                    if (w_early_bleed > 1e-6) {
                        const double bleed_sgn = (iip_cr_b2 > 0.0) ? -1.0 : 1.0;
                        const double bleed_deg =
                            3.40 - (1.0 - w_hi_cr_w10) * 0.70 * w_in_hq_b2;
                        const double py_bleed =
                            flow_y + bleed_sgn * deg2rad(bleed_deg) * w_early_bleed;
                        if ((py_bleed - pitch_y) * bleed_sgn > 0.0) {
                            pitch_y = py_bleed;
                        }
                    }
                }
            }
            // v9.1 early East-RTLS over-flat safety floor (5.5..10 km): zero effect unless
            // low-thrust dispersion pushes climb angle past safe ceiling before 10 km.
            if (v90_asc && (!asds_mode_active_) && (!is_polar_gt) &&
                est.pos_enu_m[2] > 5'500.0 && est.pos_enu_m[2] <= gt_alt_start + 500.0) {
                const double px_max_lo =
                    deg2rad(18.0 + 20.0 * smoothstep((est.pos_enu_m[2] - 6'000.0) / 34'000.0));
                const double exc_lo = rad2deg(flow_inert_x - px_max_lo);
                if (exc_lo > 1.2) {
                    const double w_lo_flat =
                        smoothstep((exc_lo - 1.2) / 3.8) *
                        (1.0 - smoothstep((est.pos_enu_m[2] - gt_alt_start) / 500.0));
                    const double lim_lo =
                        deg2rad(3.2 + 6.8 * smoothstep((22'000.0 - q_pa) / 10'000.0));
                    const double pull_lo = px_max_lo - 0.65 * (flow_inert_x - px_max_lo);
                    const double px_lo_tgt =
                        flow_inert_x + clamp_val(2.4 * (pull_lo - flow_inert_x), -lim_lo, lim_lo);
                    pitch_x = (1.0 - w_lo_flat) * pitch_x + w_lo_flat * px_lo_tgt;
                }
            }
        }

        double v110_peg_ang_open_deg = 0.0;
        double v110_peg_y_w = 0.0;
        double v110_peg_flat_w = 0.0;
        if (v110_peg_valid && t_asc >= t_kick_end && q_pa < 19'800.0 &&
            est.pos_enu_m[2] > 14'000.0 && v110_t_go_peg > 2.5) {
            // v11.0 Pillar 1: Post-Max-Q Closed-Loop Energy-Balance & Cross-Track IIP-Nulling PEG
            // Strictly below 20 kPa HQA gate (zero high-Q AoA penalty), azimuth-invariant.
            const double w_peg = smoothstep((19'800.0 - q_pa) / 5'500.0) *
                                 smoothstep((est.pos_enu_m[2] - 14'500.0) / 5'000.0) *
                                 smoothstep((v110_t_go_peg - 2.5) / 3.5);
            double d_peg_deg = 0.0;
            if (!asds_mode_active_) {
                // 1) Too-flat / finite-burn boostback-starvation loft protection
                const double bb_exc = std::max(0.0, v110_bb_req_kg - 6'900.0);
                const double h_def = std::max(0.0, 55'500.0 - v110_h_meco_pred);
                const double loft_deg = std::min(24.0, bb_exc / 60.0 + h_def / 600.0);
                // 2) Too-steep / Stage-2 ECI energy recovery (exact 4-step gravity-turn prediction:
                //    zero activation on nominal RTLS flights; strong authority strictly when
                //    finite-burn boostback < 5,400 kg & predicted MECO vh_eci < 1,330 m/s).
                const double bb_headroom = smoothstep((5'400.0 - v110_bb_req_kg) / 900.0);
                const double h_headroom = smoothstep((v110_h_meco_pred - 56'000.0) / 3'500.0);
                const double s2_def = std::max(0.0, 1'330.0 - v110_vh_eci_meco);
                const double h_exc = std::max(0.0, v110_h_meco_pred - 63'500.0);
                const double flat_deg =
                    bb_headroom * h_headroom * std::min(46.0, s2_def / 3.0 + h_exc / 420.0);
                v110_peg_flat_w = smoothstep((flat_deg * w_peg - 4.0) / 8.0);
                d_peg_deg = flat_deg - loft_deg;
            } else {
                // ASDS naturally flies a flatter/faster MECO (48..56 km); guard only
                // extreme altitude excursions (< 44 km or > 66 km) under the exact 4-step
                // gravity-turn predictor so nominal/dispersed ASDS ascents stay undisturbed.
                const double h_def_a = std::max(0.0, 44'000.0 - v110_h_meco_pred);
                const double h_exc_a = std::max(0.0, v110_h_meco_pred - 66'000.0);
                d_peg_deg = std::min(14.0, h_exc_a / 750.0) - std::min(16.0, h_def_a / 650.0);
            }
            pitch_x += deg2rad(d_peg_deg) * w_peg;

            // 3) Closed-loop cross-track IIP-nulling PEG (independent of 10 km forecast wind;
            //    unlocks immediately at q < 19.8 kPa to stop post-Max-Q jet-shear FTS excursions).
            double d_peg_y_deg = 0.0;
            if (!asds_mode_active_) {
                const double p_cr_p = has_custom_az
                                          ? (est.pos_enu_m[0] * u_cr_x + est.pos_enu_m[1] * u_cr_y)
                                          : est.pos_enu_m[1];
                const double z_p = std::max(0.0, est.pos_enu_m[2]);
                const double vz_p = est.vel_enu_m_s[2];
                const double t_imp_p =
                    (vz_p + std::sqrt(std::max(0.0, vz_p * vz_p + 2.0 * kG0 * z_p))) / kG0;
                const double iip_cr_p = p_cr_p + v_in_cr * t_imp_p;
                const double abs_iip_p = std::abs(iip_cr_p);
                if (abs_iip_p > 4'500.0) {
                    v110_peg_y_w = smoothstep((19'800.0 - q_pa) / 2'200.0) *
                                   smoothstep((est.pos_enu_m[2] - 12'500.0) / 2'500.0) *
                                   smoothstep((abs_iip_p - 4'500.0) / 3'000.0);
                    const double y_cmd =
                        clamp_val(-(iip_cr_p / 420.0 + v_in_cr / 3.2), -40.0, 40.0);
                    if (y_cmd * (-iip_cr_p) > 0.0 && v110_peg_y_w > 1e-6) {
                        const double py_tgt = flow_inert_y + deg2rad(y_cmd);
                        if ((py_tgt - pitch_y) * (-iip_cr_p) > 0.0) {
                            pitch_y += v110_peg_y_w * (py_tgt - pitch_y);
                        }
                        d_peg_y_deg = std::abs(y_cmd) * v110_peg_y_w;
                    }
                }
            }
            v110_peg_ang_open_deg = std::hypot(d_peg_deg * w_peg, d_peg_y_deg);
        }

        double v90_fts_loq_slew_w = 0.0;
        double v90_lo_align_w = 0.0;
        double v110_gust_slew_w = 0.0;
        if (q_pa > 100.0) {
            const double dep = smoothstep((est.vel_enu_m_s[2] - 40.0) / 60.0);
            const double w_lo_alt =
                (gnc_v2.use_block2_margin_hardening && asds_mode_active_)
                    ? (1.0 - smoothstep((est.pos_enu_m[2] - 2'350.0) / 550.0))
                    : 0.0;
            const double asds_lo_slope =
                (gnc_v2.use_v82_zerohover_glide && asds_mode_active_)
                    ? (13.5 + 1.30 * w_lo_alt)
                    : 13.5;
            double ang_budget =
                (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_))
                    ? (16.0 - (gnc_v2.use_v70_ground_vortex_ff ? 14.6 : 14.3) *
                                  smoothstep((q_pa - 2'500.0) / 5'500.0))
                    : (16.0 - asds_lo_slope * smoothstep((q_pa - 2'500.0) / 5'500.0));
            const double fy_deg_abs = std::abs(rad2deg(flow_y));
            const double w_cr_asds =
                (gnc_v2.use_block2_margin_hardening && asds_mode_active_)
                    ? smoothstep((fy_deg_abs - 2.0) / 1.8)
                    : 1.0;
            const double q_lo_asds_start =
                (gnc_v2.use_v82_zerohover_glide && asds_mode_active_)
                    ? (vehicle.rcs_proportional_mode ? (4'300.0 + 200.0 * w_tw_asds)
                                                     : (6'000.0 + 1'000.0 * w_tw_asds))
                    : 7'500.0;
            if (w_lo_alt > 1e-6 && q_pa > q_lo_asds_start) {
                const double tw_fl_asds =
                    (vehicle.rcs_proportional_mode ? 0.50 : 1.85) * w_tw_asds *
                    (1.0 - smoothstep((rad2deg(flow_x) - 1.5) / 2.5)) *
                    (1.0 - smoothstep((q_pa - 6'800.0) / 1'500.0));
                const double asds_lo_floor = std::max(0.15 + 0.45 * w_cr_asds, tw_fl_asds);
                ang_budget = std::max(
                    asds_lo_floor,
                    ang_budget - (2.50 - asds_lo_floor) * w_lo_alt *
                                     smoothstep((q_pa - q_lo_asds_start) / 2'500.0)
                );
            }
            if (vehicle.rcs_proportional_mode && gnc_v2.use_block2_margin_hardening &&
                t_asc >= t_kick_end - 0.5 && est.pos_enu_m[2] < 2'200.0 && q_pa > 6'500.0) {
                // Smooth post-kick pitch-filter & slew speedup strictly after pitch-over kick ends
                // (zero gravity-turn perturbation, zero kick_y_deg FTS penalty).
                v90_lo_align_w =
                    smoothstep((t_asc - (t_kick_end - 0.5)) / 1.0) *
                    smoothstep((q_pa - 6'500.0) / 1'800.0) *
                    (1.0 - smoothstep((est.pos_enu_m[2] - 1'600.0) / 600.0));
            }
            const double p_cr_b = has_custom_az
                                      ? (est.pos_enu_m[0] * u_cr_x + est.pos_enu_m[1] * u_cr_y)
                                      : est.pos_enu_m[1];
            const double z_fb = std::max(0.0, est.pos_enu_m[2]);
            const double vz_fb = est.vel_enu_m_s[2];
            const double t_imp_fb =
                (vz_fb + std::sqrt(std::max(0.0, vz_fb * vz_fb + 2.0 * kG0 * z_fb))) / kG0;
            const double abs_iip_cr = std::abs(p_cr_b + v_in_cr * t_imp_fb);
            if (vehicle.rcs_proportional_mode && gnc_v2.use_block2_margin_hardening &&
                asds_mode_active_ && est.pos_enu_m[2] < 4'600.0 && q_pa > 12'000.0) {
                // X-Ray Fix #3 (ASDS 3.5 km gt_alt_start transition): trim 2.5->1.35 deg when FTS safe.
                const double w_asds_mid =
                    smoothstep((q_pa - 12'000.0) / 4'000.0) *
                    (1.0 - smoothstep((est.pos_enu_m[2] - 3'800.0) / 800.0)) *
                    (1.0 - smoothstep((abs_iip_cr - 5'000.0) / 3'000.0));
                if (w_asds_mid > 1e-6) {
                    ang_budget = std::min(ang_budget, 2.50 - 1.15 * w_asds_mid);
                }
            }
            if (vehicle.rcs_proportional_mode && gnc_v2.use_block2_margin_hardening &&
                q_pa > 25'500.0) {
                const double w_maxq_tight =
                    smoothstep((q_pa - 25'500.0) / 3'000.0) *
                    (1.0 - smoothstep(
                               (abs_iip_cr - (asds_mode_active_ ? 7'000.0 : 1'400.0)) /
                               (asds_mode_active_ ? 3'000.0 : 800.0)
                           ));
                if (w_maxq_tight > 1e-6) {
                    const double maxq_cap =
                        asds_mode_active_ ? (2.50 - 1.35 * w_maxq_tight * (1.0 - v90_asds_flat_w))
                                          : (1.40 - 0.25 * w_maxq_tight);
                    ang_budget = std::min(ang_budget, maxq_cap);
                }
            }
            if (v90_asds_flat_w > 1e-6) {
                const double flat_ang_deg =
                    3.15 + 10.85 * smoothstep((20'000.0 - q_pa) / 8'000.0);
                ang_budget = std::max(ang_budget, flat_ang_deg * v90_asds_flat_w);
            }
            if (v101_asds_steep_w > 1e-6) {
                const double steep_ang_deg =
                    2.85 + 16.0 * smoothstep((19'000.0 - q_pa) / 7'000.0);
                ang_budget = std::max(ang_budget, steep_ang_deg * v101_asds_steep_w);
            }
            if (gnc_v2.use_v110_general_gnc && v110_peg_ang_open_deg > 1e-3 && q_pa < 19'800.0) {
                ang_budget = std::max(ang_budget, v110_peg_ang_open_deg + 3.5);
            }
            if (gnc_v2.use_v110_general_gnc && q_pa < 19'800.0 &&
                (v110_peg_y_w > 1e-6 || v110_peg_flat_w > 1e-6)) {
                v90_fts_loq_slew_w = std::max({v90_fts_loq_slew_w, v110_peg_y_w, 0.70 * v110_peg_flat_w});
            }
            const bool is_polar_fts =
                vehicle.use_v50_full_thermo_tvc &&
                std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 25.0;
            const double w_fts_emg_b =
                (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_))
                    ? smoothstep((abs_iip_cr - 10'000.0) / 6'000.0)
                    : 0.0;
            const double w_fts_cl_b =
                (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                 gnc_v2.use_hold_down_sequencer && std::abs(w10_cr) > 18.1)
                    ? (smoothstep((est.pos_enu_m[2] - 11'500.0) / 3'000.0) *
                       smoothstep((abs_iip_cr - 5'500.0) / 4'000.0) *
                       (1.0 - smoothstep((q_pa - 25'000.0) / 4'000.0)))
                    : 0.0;
            const double q_fts_unlock_b =
                vehicle.rcs_proportional_mode
                    ? (vehicle.safety_high_q_alpha_min_q_pa - 800.0)
                    : 9'850.0;
            const double w_fts_hi_cr_b =
                (vehicle.rcs_proportional_mode && gnc_v2.use_block2_margin_hardening &&
                 (!asds_mode_active_) && gnc_v2.use_hold_down_sequencer &&
                 ((!is_polar_fts) || abs_iip_cr > (q_pa < q_fts_unlock_b ? 6'000.0 : 10'000.0)))
                    ? (smoothstep((est.pos_enu_m[2] - 10'000.0) / 2'500.0) *
                       smoothstep((abs_iip_cr - (q_pa < q_fts_unlock_b ? 5'500.0 : 9'500.0)) /
                                  3'000.0) *
                       (1.0 - smoothstep((q_pa - 27'000.0) / 4'000.0)))
                    : 0.0;
            const double w_fts_cl_eff_b = std::max(w_fts_cl_b, w_fts_hi_cr_b);
            const double w_fts_cl_loq_b =
                w_fts_cl_eff_b * smoothstep(
                                     (q_fts_unlock_b - q_pa) /
                                     (vehicle.rcs_proportional_mode ? 1'800.0 : 1'400.0)
                                 );
            const double w_fts_np_ext_b =
                (vehicle.rcs_proportional_mode && (!asds_mode_active_))
                    ? (w_fts_cl_loq_b *
                       smoothstep((abs_iip_cr - (is_polar_fts ? 11'000.0 : 14'000.0)) / 3'500.0))
                    : 0.0;
            const double fts_alt_min = gnc_v2.use_block2_margin_hardening ? 8'500.0 : 14'000.0;
            const double fts_q_cap = gnc_v2.use_block2_margin_hardening ? 32'000.0 : 18'000.0;
            const double q_fts_hi = 9'500.0 + 350.0 * w_fts_emg_b;
            if (gnc_v2.use_hold_down_sequencer && est.pos_enu_m[2] > fts_alt_min &&
                q_pa < fts_q_cap) {
                if (gnc_v2.use_block2_margin_hardening && q_pa < q_fts_hi) {
                    const double q_knee_r = 3'000.0 + 4'500.0 * w_fts_emg_b;
                    ang_budget = std::max(
                        ang_budget,
                        (34.0 + 4.0 * w_fts_emg_b) -
                            (29.8 + 4.0 * w_fts_emg_b) *
                                smoothstep((q_pa - q_knee_r) / (q_fts_hi - q_knee_r))
                    );
                } else if (gnc_v2.use_block2_margin_hardening) {
                    const double w_fts_hiq =
                        smoothstep((est.pos_enu_m[2] - 8'500.0) / 3'500.0) *
                        smoothstep((abs_iip_cr - 2'200.0) / 3'800.0);
                    const double hiq_fts_cap =
                        3.55 + 0.65 * smoothstep((28'000.0 - q_pa) / 10'000.0);
                    ang_budget = std::max(ang_budget, hiq_fts_cap * w_fts_hiq);
                    if (est.pos_enu_m[2] > 12'500.0 && q_pa < 21'000.0) {
                        const double hi_z_base = vehicle.rcs_proportional_mode ? 3.45 : 3.65;
                        ang_budget = std::max(
                            ang_budget,
                            hi_z_base + 0.55 * w_fts_emg_b +
                                ((q_pa >= 9'950.0) ? (0.55 * w_fts_hi_cr_b) : 0.0)
                        );
                    }
                } else {
                    ang_budget = std::max(
                        ang_budget, 16.0 - 12.2 * smoothstep((q_pa - 3'000.0) / 8'000.0)
                    );
                }
                if (w_fts_cl_eff_b > 1e-6) {
                    // Strictly stay below M90 high-q alpha ceiling (<= 4.50 deg) while q >= q_hqa_min,
                    // then smoothly unlock below q_fts_unlock_b (bounded by q*alpha <= 108 kPa*deg)
                    // to zero cross-track IIP well inside 22.5 km M90 corridor.
                    const double hiq_cl_deg =
                        vehicle.rcs_proportional_mode
                            ? std::min(3.55, 108.0 / std::max(q_pa * 1e-3, 1.0))
                            : std::min(4.35, 72.0 / std::max(q_pa * 1e-3, 1.0));
                    const double loq_cl_deg =
                        4.35 + (33.65 + 6.0 * w_fts_np_ext_b) * smoothstep(
                                           (q_fts_unlock_b - q_pa) /
                                           (vehicle.rcs_proportional_mode ? 1'800.0 : 4'000.0)
                                       );
                    const double cl_env_deg =
                        (q_pa >= q_fts_unlock_b + 100.0) ? hiq_cl_deg : std::max(hiq_cl_deg, loq_cl_deg);
                    ang_budget = std::max(ang_budget, cl_env_deg * w_fts_cl_eff_b);
                    if (vehicle.rcs_proportional_mode && (!asds_mode_active_) &&
                        ((!is_polar_fts) || abs_iip_cr > 10'000.0)) {
                        v90_fts_loq_slew_w = w_fts_cl_loq_b;
                    }
                }
            }
            if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                gnc_v2.use_hold_down_sequencer && std::abs(w10_cr) > 18.1 &&
                est.pos_enu_m[2] > 4'500.0 && est.pos_enu_m[2] <= fts_alt_min &&
                q_pa < 28'000.0 && abs_iip_cr > 4'000.0) {
                const double w_ej_b =
                    smoothstep((est.pos_enu_m[2] - 4'500.0) / 1'500.0) *
                    smoothstep((abs_iip_cr - 4'000.0) / 3'000.0);
                // Keep strictly below ascent_high_q_alpha ceiling (~98-105 kPa*deg) at high q.
                const double ej_q_cap_deg = 63.0 / std::max(q_pa * 1e-3, 1.0);
                ang_budget = std::max(ang_budget, std::min(3.2, ej_q_cap_deg) * w_ej_b);
            }
            double w_asds_loq_fts_b = 0.0;
            if (gnc_v2.use_block2_margin_hardening && asds_mode_active_ &&
                est.pos_enu_m[2] > 8'500.0 && q_pa < 32'000.0) {
                if (q_pa < 9'500.0) {
                    ang_budget = std::max(
                        ang_budget, 36.0 - 31.8 * smoothstep((q_pa - 3'000.0) / 6'500.0)
                    );
                } else {
                    const double w_fts_hiq_a =
                        smoothstep((est.pos_enu_m[2] - 8'500.0) / 3'500.0) *
                        smoothstep((abs_iip_cr - 5'000.0) / 7'000.0);
                    const double hiq_fts_cap_a =
                        (vehicle.rcs_proportional_mode ? 2.90 : 3.55) +
                        (vehicle.rcs_proportional_mode ? 0.35 : 0.60) *
                            smoothstep((28'000.0 - q_pa) / 10'000.0);
                    ang_budget = std::max(ang_budget, hiq_fts_cap_a * w_fts_hiq_a);
                    if (est.pos_enu_m[2] > 13'000.0 && q_pa < 22'000.0) {
                        ang_budget = std::max(
                            ang_budget, vehicle.rcs_proportional_mode ? 2.85 : 3.55
                        );
                    }
                }
                if (vehicle.rcs_proportional_mode && q_pa < q_fts_unlock_b && abs_iip_cr > 6'500.0) {
                    // Phase 2 ASDS FTS unlock below q_hqa_min (bounded by q*alpha <= 108 kPa*deg).
                    w_asds_loq_fts_b =
                        smoothstep((q_fts_unlock_b - q_pa) / 1'800.0) *
                        smoothstep((abs_iip_cr - 6'500.0) / 3'500.0);
                    ang_budget = std::max(ang_budget, 4.0 + 32.0 * w_asds_loq_fts_b);
                    v90_fts_loq_slew_w = std::max(v90_fts_loq_slew_w, 0.70 * w_asds_loq_fts_b);
                }
            }
            double flow_x_eff = flow_x;
            double flow_y_eff = flow_y;
            if (vehicle.rcs_proportional_mode && gnc_v2.use_block2_margin_hardening &&
                t_asc >= t_kick_end && q_pa > 4'000.0 && est.vel_enu_m_s[2] > 80.0 &&
                est.pos_enu_m[2] > 5'200.0 && est.pos_enu_m[2] < 18'000.0 &&
                forecast_wind != nullptr) {
                // Pure exogenous forecast-wind shear lead gated strictly to sharp jetstream shear
                // layers (|dw/dz| > 3.5 m/s/km above 5.2 km) so gentle linear winds & FTS stay clean.
                const double w_sh_q =
                    smoothstep((q_pa - 4'000.0) / 3'000.0) *
                    smoothstep((est.pos_enu_m[2] - 5'200.0) / 1'200.0) *
                    (1.0 - smoothstep((est.pos_enu_m[2] - 14'500.0) / 3'500.0));
                if (w_sh_q > 1e-6) {
                    const double dz_lead = est.vel_enu_m_s[2] * 1.60;
                    const Vec3 w_now_fc = forecast_wind->at(est.pos_enu_m[2], est.time_s);
                    const Vec3 w_fwd_fc = forecast_wind->at(est.pos_enu_m[2] + dz_lead, est.time_s);
                    const double dw_x = w_fwd_fc[0] - w_now_fc[0];
                    const double dw_y = w_fwd_fc[1] - w_now_fc[1];
                    const double shear_grad = std::hypot(dw_x, dw_y) / std::max(dz_lead, 1.0);
                    const double w_sharp = smoothstep((shear_grad - 0.0032) / 0.0018);
                    if (w_sharp > 1e-6) {
                        const double dw_dr = has_custom_az ? (dw_x * u_dr_x + dw_y * u_dr_y) : dw_x;
                        const double dw_cr = has_custom_az ? (dw_x * u_cr_x + dw_y * u_cr_y) : dw_y;
                        const double vz_ref = std::max(v_air[2], 80.0);
                        const double sh_cap = deg2rad(1.50);
                        const double w_sh_eff = w_sh_q * w_sharp;
                        flow_x_eff += clamp_val(-w_sh_eff * (dw_dr / vz_ref), -sh_cap, sh_cap);
                        flow_y_eff += clamp_val(-w_sh_eff * (dw_cr / vz_ref), -sh_cap, sh_cap);
                    }
                }
            }
            const bool use_v110_alr =
                gnc_v2.use_v110_general_gnc && est.has_v110_asc_a_perp &&
                vehicle.ascent_slender_lift_slope > 0.1;
            const double lr_q_min =
                vehicle.rcs_proportional_mode
                    ? (asds_mode_active_ ? 6'500.0 : 3'800.0)
                    : ((gnc_v2.use_block2_margin_hardening && asds_mode_active_)
                           ? (5'500.0 + 1'500.0 * w_cr_asds)
                           : 7'000.0);
            const double lr_q_span =
                vehicle.rcs_proportional_mode ? (asds_mode_active_ ? 2'500.0 : 1'800.0) : 2'000.0;
            const double lr_z_max =
                (gnc_v2.use_block2_margin_hardening && asds_mode_active_)
                    ? (5'600.0 - 1'000.0 * w_cr_asds)
                    : 4'600.0;
            if ((!use_v110_alr) && gnc_v2.use_block2_margin_hardening && t_asc >= t_kick_end &&
                q_pa > lr_q_min && est.pos_enu_m[2] < lr_z_max) {
                const double w_lr =
                    smoothstep((q_pa - lr_q_min) / lr_q_span) *
                    (1.0 - smoothstep((est.pos_enu_m[2] - (lr_z_max - 1'000.0)) / 1'000.0));
                const Vec3 tb_w =
                    m3_mul_v3(coords::quat_to_rotmat(est.quat_wxyz), est.torque_bias_body_nm);
                double tb_dr =
                    has_custom_az ? (tb_w[1] * u_dr_x - tb_w[0] * u_dr_y) : tb_w[1];
                double tb_cr =
                    has_custom_az ? (tb_w[1] * u_cr_x - tb_w[0] * u_cr_y) : (-tb_w[0]);
                if (vehicle.rcs_proportional_mode) {
                    const double a_tb =
                        1.0 - std::exp(-s.control_dt_s / (asds_mode_active_ ? 0.45 : 0.24));
                    asc_tb_lpf_xy_[0] += a_tb * (tb_dr - asc_tb_lpf_xy_[0]);
                    asc_tb_lpf_xy_[1] += a_tb * (tb_cr - asc_tb_lpf_xy_[1]);
                    tb_dr = asc_tb_lpf_xy_[0];
                    tb_cr = asc_tb_lpf_xy_[1];
                }
                const double tb_db =
                    vehicle.rcs_proportional_mode
                        ? (asds_mode_active_ ? (3'500.0 + 1'000.0 * w_cr_asds) : 3'000.0)
                        : (asds_mode_active_ ? (2'000.0 + 2'000.0 * w_cr_asds) : 4'000.0);
                const double lr_cap_deg =
                    asds_mode_active_
                        ? (vehicle.rcs_proportional_mode
                               ? 1.8
                               : ((gnc_v2.use_v82_zerohover_glide ? 4.4 : 4.0) - 0.8 * w_cr_asds))
                        : 3.2;
                const double lr_gain_deg =
                    asds_mode_active_
                        ? ((gnc_v2.use_v82_zerohover_glide ? 4.7 : 4.2) - 0.4 * w_cr_asds)
                        : 3.8;
                const double lr_dr_floor_base =
                    asds_mode_active_ ? (-4.0 + 2.4 * w_cr_asds) : -1.6;
                const double w_tw_eff = std::max(w_tw_asds, w_tw_rtls);
                const double tw_dr_floor =
                    vehicle.rcs_proportional_mode ? (asds_mode_active_ ? -3.80 : -2.50) : -0.25;
                const double lr_dr_floor =
                    (1.0 - w_tw_eff) * lr_dr_floor_base + w_tw_eff * tw_dr_floor;
                // Phase 2 exact sign rule: weathercock torque sign flips when CP_ascent > CG
                // (nose-ahead static instability, e.g. cp_pot = 25.5 m vs cg = 16.0 m).
                const double tb_cp_sign =
                    (vehicle.pressure_center_ascent_m > mp.cg_station_m) ? -1.0 : 1.0;
                const double tb_scale_nm =
                    (vehicle.ascent_slender_lift_slope > 0.0)
                        ? std::max(
                              25'000.0,
                              q_pa * (kPi * vehicle.body_radius_m * vehicle.body_radius_m) *
                                  vehicle.ascent_slender_lift_slope *
                                  std::abs(vehicle.pressure_center_ascent_m - mp.cg_station_m) *
                                  deg2rad(1.0) * 3.5
                          )
                        : 10'000.0;
                const double lr_dr = std::max(
                    deg2rad(lr_dr_floor),
                    tb_cp_sign * (tb_dr >= 0.0 ? 1.0 : -1.0) *
                        std::min(
                            deg2rad(lr_cap_deg),
                            deg2rad(lr_gain_deg) * std::max(0.0, std::abs(tb_dr) - tb_db) / tb_scale_nm
                        ) *
                        w_lr
                );
                const double lr_cr =
                    tb_cp_sign * (tb_cr >= 0.0 ? 1.0 : -1.0) *
                    std::min(
                        deg2rad(lr_cap_deg),
                        deg2rad(lr_gain_deg) * std::max(0.0, std::abs(tb_cr) - tb_db) / tb_scale_nm
                    ) *
                    w_lr;
                flow_x_eff += lr_dr;
                flow_y_eff += lr_cr;
            }
            if (use_v110_alr && t_asc >= t_kick_end && q_pa > 3'500.0 &&
                est.pos_enu_m[2] >= 500.0 && est.pos_enu_m[2] <= 22'500.0) {
                // v11.0 Pillar 2: Zero-lag, thrust/drag-immune b_z-orthogonal IMU ALR with exact
                // quadratic slender-body + crossflow normal-force inversion (matches forces_3d.hpp).
                const double w_alr_v110 =
                    smoothstep((q_pa - 3'500.0) / 2'500.0) *
                    smoothstep((est.pos_enu_m[2] - 500.0) / 500.0) *
                    (1.0 - smoothstep((est.pos_enu_m[2] - 19'500.0) / 3'000.0));
                if (w_alr_v110 > 1e-6) {
                    const Mat3 r_wb_a = coords::quat_to_rotmat(est.quat_wxyz);
                    const Vec3 bz_a{r_wb_a[2], r_wb_a[5], r_wb_a[8]};
                    const Vec3& ap = est.v110_asc_a_perp_enu_m_s2;
                    const double ap_dr = has_custom_az ? (ap[0] * u_dr_x + ap[1] * u_dr_y) : ap[0];
                    const double ap_cr = has_custom_az ? (ap[0] * u_cr_x + ap[1] * u_cr_y) : ap[1];
                    const double bz_dr =
                        has_custom_az ? (bz_a[0] * u_dr_x + bz_a[1] * u_dr_y) : bz_a[0];
                    const double bz_n = std::max(1e-6, std::hypot(bz_dr, bz_a[2]));
                    const double a_perp_pitch = (ap_dr * bz_a[2] - ap[2] * bz_dr) / bz_n;
                    const double a_perp_cr = ap_cr;
                    const double t_k_alr = std::max(atm[0], 150.0);
                    const double m_alr =
                        (speed > 1.0) ? (speed / std::sqrt(1.4 * kRAir * t_k_alr)) : 0.0;
                    const double dm1_a = (m_alr - 1.05) / 0.22;
                    const double dm_s_a = std::max(0.0, m_alr - 1.15);
                    const double corr_asc_a =
                        1.0 + 0.35 * std::exp(-(dm1_a * dm1_a)) +
                        (0.12 + 0.14 / std::sqrt(1.0 + dm_s_a * dm_s_a)) *
                            smoothstep((m_alr - 0.95) / 0.45);
                    const double m_asc_a = std::max(mass, 10'000.0);
                    const double r_a = vehicle.body_radius_m;
                    const double s_ax_a = kPi * r_a * r_a;
                    const double s_norm_a = 2.0 * r_a * vehicle.body_length_m;
                    const double b_lin =
                        std::max(1.5, q_pa * corr_asc_a * vehicle.ascent_slender_lift_slope *
                                          s_ax_a / m_asc_a);
                    const double a_quad =
                        std::max(0.0, q_pa * corr_asc_a * vehicle.normal_cd * s_norm_a / m_asc_a);
                    const double cap_v110 = deg2rad(5.2);
                    const double a_mag_tot = std::hypot(a_perp_pitch, a_perp_cr);
                    const double a_eff_tot = std::max(0.0, a_mag_tot - 0.04);
                    const double da_tot =
                        (a_eff_tot > 1e-9)
                            ? ((2.0 * a_eff_tot) /
                               (b_lin + std::sqrt(b_lin * b_lin + 4.0 * a_quad * a_eff_tot)))
                            : 0.0;
                    if (a_mag_tot > 1e-9 && da_tot > 0.0) {
                        const double da_cl = std::min(cap_v110, 0.94 * da_tot) * w_alr_v110;
                        const double dx_alr = -(a_perp_pitch / a_mag_tot) * da_cl;
                        double dy_alr = -(a_perp_cr / a_mag_tot) * da_cl;
                        if (!asds_mode_active_) {
                            // FTS-aware crosswind weathercock guard: when IMU crosswind
                            // weathercocking pushes in the SAME sign as growing |iip_cr| > 3.5 km,
                            // attenuate upwind over-steering (prevents +15..20 km FTS drift while
                            // preserving full HQA protection on low-crossrange flights).
                            const double iip_cr_alr = p_cr_b + v_in_cr * t_imp_fb;
                            if (dy_alr * iip_cr_alr > 0.0 && abs_iip_cr > 3'500.0) {
                                const double w_fts_att =
                                    0.74 * smoothstep((abs_iip_cr - 3'500.0) / 3'500.0);
                                dy_alr *= (1.0 - w_fts_att);
                            }
                        }
                        flow_x_eff += dx_alr;
                        flow_y_eff += dy_alr;
                        const double v110_alr_aoa_deg = rad2deg(da_tot);
                        v110_gust_slew_w =
                            smoothstep((q_pa - 12'000.0) / 4'000.0) *
                            smoothstep((v110_alr_aoa_deg - 0.65) / 1.10);
                    }
                }
            } else if (gnc_v2.use_v65_smooth_gnc && t_asc >= t_kick_end && q_pa > 4'000.0 &&
                       est.pos_enu_m[2] <= 22'000.0) {
                // L6.2 + Phase 2: Continuous physical weathercock ALR exploiting ascent linear lift
                // (C_N_alpha = 2.0 from z >= 1.2 km, q >= 6 kPa through 22 km for v9.0).
                const double a_lat_dr_raw =
                    has_custom_az
                        ? (est.accel_bias_world_m_s2[0] * u_dr_x +
                           est.accel_bias_world_m_s2[1] * u_dr_y)
                        : est.accel_bias_world_m_s2[0];
                const double a_lat_cr_raw =
                    has_custom_az
                        ? (est.accel_bias_world_m_s2[0] * u_cr_x +
                           est.accel_bias_world_m_s2[1] * u_cr_y)
                        : est.accel_bias_world_m_s2[1];
                const double tau_alr_lp =
                    (vehicle.ascent_slender_lift_slope > 0.0) ? 0.25 : 0.30;
                const double a_lp = 1.0 - std::exp(-s.control_dt_s / tau_alr_lp);
                asc_a_lat_lpf_xy_[0] += a_lp * (a_lat_dr_raw - asc_a_lat_lpf_xy_[0]);
                asc_a_lat_lpf_xy_[1] += a_lp * (a_lat_cr_raw - asc_a_lat_lpf_xy_[1]);
                const double w_lr_jet =
                    (vehicle.ascent_slender_lift_slope > 0.0)
                        ? (smoothstep((q_pa - 6'000.0) / 3'000.0) *
                           smoothstep((est.pos_enu_m[2] - 1'200.0) / 800.0) *
                           (1.0 - smoothstep((est.pos_enu_m[2] - 19'000.0) / 3'000.0)))
                        : (smoothstep((q_pa - 4'000.0) / 2'500.0) *
                           (vehicle.rcs_proportional_mode
                                ? smoothstep((est.pos_enu_m[2] - 3'200.0) / 1'400.0)
                                : smoothstep((est.pos_enu_m[2] - 4'200.0) / 1'800.0)) *
                           (1.0 - smoothstep((est.pos_enu_m[2] - 19'000.0) / 3'000.0)));
                if (w_lr_jet > 1e-6) {
                    const double s_ref_a = kPi * vehicle.body_radius_m * vehicle.body_radius_m;
                    const double alr_slope_ref =
                        (vehicle.ascent_slender_lift_slope > 0.0)
                            ? vehicle.ascent_slender_lift_slope
                            : (vehicle.rcs_proportional_mode ? 2.0 : vehicle.slender_lift_slope);
                    const double a_per_rad =
                        std::max(1.5, q_pa * s_ref_a * alr_slope_ref / std::max(mass, 1.0));
                    const double db_alr =
                        (vehicle.ascent_slender_lift_slope > 0.0)
                            ? 0.05
                            : (vehicle.rcs_proportional_mode ? 0.08 : 0.15);
                    const double k_alr = vehicle.rcs_proportional_mode ? 0.85 : 0.65;
                    const double cap_alr = deg2rad(vehicle.rcs_proportional_mode ? 3.8 : 3.0);
                    auto deadband_trim = [&](double a_val) noexcept -> double {
                        const double mag = std::max(0.0, std::abs(a_val) - db_alr);
                        const double sgn = (a_val >= 0.0) ? 1.0 : -1.0;
                        return clamp_val(
                            -sgn * (k_alr * mag / a_per_rad) * w_lr_jet, -cap_alr, cap_alr
                        );
                    };
                    flow_x_eff += deadband_trim(asc_a_lat_lpf_xy_[0]);
                    flow_y_eff += deadband_trim(asc_a_lat_lpf_xy_[1]);
                }
            }
            const double qa_boost = 0.25 + 0.08 * w_fts_emg_b;
            const double qa_knee = 4'000.0 + 2'600.0 * w_fts_emg_b;
            const double w_qa_alt =
                gnc_v2.use_v65_smooth_gnc
                    ? smoothstep((est.pos_enu_m[2] - 10'000.0) / 4'000.0)
                    : ((est.pos_enu_m[2] > 12'000.0) ? 1.0 : 0.0);
            const double v90_qa_fts_ceil =
                (v90_asc && (!asds_mode_active_) && q_pa < q_fts_unlock_b &&
                 abs_iip_cr > 8'500.0)
                    ? (0.72 + 0.18 * smoothstep((q_fts_unlock_b - q_pa) / 1'500.0) *
                                  smoothstep((abs_iip_cr - 8'500.0) / 4'000.0))
                    : 0.72;
            const double q_alpha_frac_raw = std::max({
                gnc_v2.use_block2_margin_hardening
                    ? (0.55 + w_qa_alt * qa_boost *
                                  (1.0 - smoothstep((q_pa - qa_knee) / (q_fts_hi - qa_knee))))
                    : 0.55,
                (vehicle.rcs_proportional_mode ? v90_qa_fts_ceil : 0.88) * w_fts_cl_loq_b +
                    (vehicle.rcs_proportional_mode ? 0.0 : 0.25) * w_fts_np_ext_b,
                (vehicle.rcs_proportional_mode ? 0.70 : 0.78) * w_fts_hi_cr_b,
                (vehicle.rcs_proportional_mode ? 0.72 : 0.88) * w_asds_loq_fts_b,
            });
            double q_alpha_frac =
                vehicle.rcs_proportional_mode ? std::min(q_alpha_frac_raw, v90_qa_fts_ceil)
                                              : q_alpha_frac_raw;
            if (gnc_v2.use_v110_general_gnc && q_pa < 19'800.0) {
                if (v110_peg_y_w > 1e-6) {
                    q_alpha_frac = std::max(q_alpha_frac, 0.89 * v110_peg_y_w);
                }
                if (v110_peg_flat_w > 1e-6) {
                    q_alpha_frac = std::max(q_alpha_frac, 0.86 * v110_peg_flat_w);
                }
            }
            if (gnc_v2.use_v110_general_gnc && q_pa >= vehicle.safety_high_q_alpha_min_q_pa) {
                // v11.0 Pillar 2: Unified High-Q Load-Relief CBF strictly at q >= 20 kPa.
                // Never chokes post-Max-Q exit (q < 20 kPa, z > 11.5 km) so FTS & PEG unlock
                // immediately exiting Max-Q!
                const double w_hi_cr_hq = smoothstep((std::abs(w10_cr) - 12.2) / 2.2);
                const double iip_cr_signed = p_cr_b + v_in_cr * t_imp_fb;
                const double w_div_cr_hq =
                    ((!asds_mode_active_) && (iip_cr_signed * v_in_cr > 0.0))
                        ? (smoothstep((est.pos_enu_m[2] - 7'000.0) / 2'500.0) *
                           smoothstep((abs_iip_cr - 5'000.0) / 3'000.0))
                        : 0.0;
                const double fts_hqa_open =
                    (!asds_mode_active_)
                        ? (0.95 *
                           std::max({
                               w_hi_cr_hq * smoothstep((est.pos_enu_m[2] - 5'500.0) / 2'000.0) *
                                   smoothstep((abs_iip_cr - 4'500.0) / 3'000.0),
                               smoothstep((est.pos_enu_m[2] - 10'000.0) / 2'500.0) *
                                   smoothstep((abs_iip_cr - 9'500.0) / 3'500.0),
                               w_div_cr_hq,
                           }))
                        : 0.0;
                ang_budget = std::min(ang_budget, 2.60 + fts_hqa_open);
            } else if (gnc_v2.use_v110_general_gnc && q_pa > 15'500.0 &&
                       est.pos_enu_m[2] < 11'500.0 && abs_iip_cr < 14'000.0) {
                // Smooth pre-20 kPa CBF entry taper strictly while climbing INTO Max-Q (z < 11.5 km).
                const double w_pre_hqa = smoothstep((q_pa - 15'500.0) / 4'500.0);
                ang_budget = std::min(ang_budget, 4.60 - 2.00 * w_pre_hqa);
            } else if (gnc_v2.use_v100_sota_gnc && q_pa >= vehicle.safety_high_q_alpha_min_q_pa) {
                // v10.1 Wave 5: Keep strict 2.96 deg high-Q AoA cap on low-crosswind flights
                // (s5-disp-045/101), opening up to 3.44 deg on high-crosswind FTS flights
                // (|w10_cr| >= 13 m/s or |iip_cr| > 11 km) so both HQA and FTS pass simultaneously.
                const double w_hi_cr_hq = smoothstep((std::abs(w10_cr) - 12.2) / 2.2);
                const double fts_hqa_open =
                    (!asds_mode_active_)
                        ? (0.48 *
                           std::max(
                               w_hi_cr_hq * smoothstep((est.pos_enu_m[2] - 5'500.0) / 2'000.0) *
                                   smoothstep((abs_iip_cr - 4'500.0) / 3'000.0),
                               smoothstep((est.pos_enu_m[2] - 10'500.0) / 2'500.0) *
                                   smoothstep((abs_iip_cr - 11'000.0) / 3'500.0)
                           ))
                        : 0.0;
                ang_budget = std::min(ang_budget, 2.96 + fts_hqa_open);
            } else if (gnc_v2.use_v100_sota_gnc && q_pa > 18'400.0 &&
                       est.pos_enu_m[2] < 10'500.0 && abs_iip_cr < 14'000.0) {
                // Smooth pre-20 kPa AoA entry taper strictly while climbing into Max-Q (z < 10.5 km).
                const double w_pre_hqa = smoothstep((q_pa - 18'400.0) / 1'600.0);
                ang_budget = std::min(ang_budget, 4.60 - 1.64 * w_pre_hqa);
            }
            const double allow = deg2rad(
                std::min(
                    ang_budget,
                    q_alpha_frac * vehicle.safety_max_q_alpha_kpa_deg * 1'000.0 / q_pa
                )
            );
            double dx_a = pitch_x - dep * flow_x_eff;
            double dy_a = pitch_y - dep * flow_y_eff;
            const bool v90_asds_dx = vehicle.rcs_proportional_mode && asds_mode_active_;
            const double dx_q_start = v90_asds_dx ? 4'800.0 : 7'500.0;
            const double dx_q_span = v90_asds_dx ? 1'800.0 : 2'200.0;
            if (gnc_v2.use_block2_margin_hardening && q_pa > dx_q_start &&
                est.pos_enu_m[2] < 2'900.0) {
                const double w_lo_dx =
                    (1.0 - smoothstep((est.pos_enu_m[2] - 2'350.0) / 550.0)) *
                    smoothstep((q_pa - dx_q_start) / dx_q_span);
                const double dx_lim = deg2rad(
                    asds_mode_active_
                        ? (2.50 - (v90_asds_dx ? (2.25 - 0.35 * w_tw_asds)
                                               : (2.15 - 1.50 * w_tw_asds)) *
                                      w_lo_dx)
                        : (1.70 - (1.25 - 0.65 * w_tw_rtls) * w_lo_dx)
                );
                dx_a = clamp_val(dx_a, -dx_lim, dx_lim);
                pitch_x = dep * flow_x_eff + dx_a;
            }
            if (gnc_v2.use_v110_general_gnc && (!asds_mode_active_) && q_pa >= 18'000.0 &&
                est.pos_enu_m[2] > 6'500.0 && abs_iip_cr > 5'000.0) {
                // v11.0 Pillar 2: Anchor high-Q diverging crossrange FTS bleed on exact IMU-observed
                // true airflow flow_y_eff so unforecast upper-jet shear cannot halve FTS turn rate.
                const double iip_cr_s_alr = p_cr_b + v_in_cr * t_imp_fb;
                if (iip_cr_s_alr * v_in_cr > 0.0) {
                    const double w_div_b =
                        smoothstep((est.pos_enu_m[2] - 6'500.0) / 2'200.0) *
                        smoothstep((abs_iip_cr - 5'000.0) / 3'000.0) *
                        (1.0 - smoothstep((q_pa - 29'500.0) / 2'500.0));
                    if (w_div_b > 1e-6) {
                        const double b_sgn = (iip_cr_s_alr > 0.0) ? -1.0 : 1.0;
                        const double py_eff_b = flow_y_eff + b_sgn * deg2rad(3.50) * w_div_b;
                        if ((py_eff_b - pitch_y) * b_sgn > 0.0) {
                            pitch_y = py_eff_b;
                            dy_a = pitch_y - dep * flow_y_eff;
                        }
                    }
                }
            }
            const double d_norm = std::hypot(dx_a, dy_a);
            if (d_norm > allow && d_norm > 1e-12) {
                if (gnc_v2.use_v110_general_gnc && (!asds_mode_active_) && abs_iip_cr > 18'500.0) {
                    // Lexicographic range-safety priority strictly when approaching the 22.5 km
                    // M90 corridor (> 18.5 km) so steep S2-starved flights below 18 km keep full
                    // proportional pitchover authority while severe FTS threats get first priority!
                    const double dy_frac =
                        0.88 + 0.10 * smoothstep((abs_iip_cr - 18'500.0) / 3'000.0);
                    const double dy_cap = dy_frac * allow;
                    const double dy_use = clamp_val(dy_a, -dy_cap, dy_cap);
                    const double dx_rem = std::sqrt(std::max(0.0, allow * allow - dy_use * dy_use));
                    const double dx_use = clamp_val(dx_a, -dx_rem, dx_rem);
                    pitch_x = dep * flow_x_eff + dx_use;
                    pitch_y = dep * flow_y_eff + dy_use;
                } else {
                    const double sc_a = allow / d_norm;
                    pitch_x = dep * flow_x_eff + dx_a * sc_a;
                    pitch_y = dep * flow_y_eff + dy_a * sc_a;
                }
            }
        }

        const double time_to_res =
            (prop_est_kg - sep_min_prop_target - shutdown_res) / std::max(flow_for_res, 1.0);
        if (!has_sep_align_started &&
            ((est.vel_enu_m_s[2] > 100.0 && time_to_res <= s.separation_alignment_preview_s) ||
             (vehicle.use_v60_core_physics && cutoff_pending))) {
            has_sep_align_started = true;
            sep_align_started_s = est.time_s;
        }
        if (has_sep_align_started) {
            const double blend_dur =
                (vehicle.use_v60_core_physics && cutoff_pending)
                    ? std::min(1.0, s.separation_alignment_blend_s)
                    : s.separation_alignment_blend_s;
            const double blend = smoothstep((est.time_s - sep_align_started_s) / blend_dur);
            pitch_x += blend * (flow_x - pitch_x);
            pitch_y += blend * (flow_y - pitch_y);
        }

        if (has_custom_az && (!v90_asc)) {
            const double px_enu = pitch_x * u_dr_x + pitch_y * u_cr_x;
            const double py_enu = pitch_x * u_dr_y + pitch_y * u_cr_y;
            pitch_x = px_enu;
            pitch_y = py_enu;
        }
        if (gnc_v2.use_v65_smooth_gnc && (!est.on_pad)) {
            // L6.1: Bumpless ascent pitch shaping (tau=0.35 s LPF + 4.5 deg/s slew limit)
            if (!has_asc_pitch_filt_) {
                asc_pitch_filt_xy_ = {pitch_x, pitch_y};
                has_asc_pitch_filt_ = true;
            } else {
                const double v90_slew_boost = std::max({
                    v90_fts_loq_slew_w,
                    0.75 * v90_lo_align_w,
                    0.55 * v110_gust_slew_w,
                });
                const double tau_pf = 0.35 - 0.21 * v90_slew_boost;
                const double a_pf = 1.0 - std::exp(-s.control_dt_s / tau_pf);
                double dpx = a_pf * (pitch_x - asc_pitch_filt_xy_[0]);
                double dpy = a_pf * (pitch_y - asc_pitch_filt_xy_[1]);
                const double max_dp = deg2rad(4.5 + 14.0 * v90_slew_boost) * s.control_dt_s;
                const double dp_n = std::hypot(dpx, dpy);
                if (dp_n > max_dp && dp_n > 1e-12) {
                    dpx *= max_dp / dp_n;
                    dpy *= max_dp / dp_n;
                }
                asc_pitch_filt_xy_[0] += dpx;
                asc_pitch_filt_xy_[1] += dpy;
                pitch_x = asc_pitch_filt_xy_[0];
                pitch_y = asc_pitch_filt_xy_[1];
            }
        }
        auto build_ascent_dir_enu = [&](double px, double py) noexcept -> Vec3 {
            if (v90_asc) {
                // Exact 3D tangent reconstruction in launch-azimuth frame rotated orthogonally
                // to ENU: eliminates the 6.4 deg non-commutative Euler distortion at oblique
                // SSO azimuths (az ~ 212 deg) and high pitch angles (pitch ~ 60 deg).
                const double t_dr = std::tan(clamp_val(px, -1.48, 1.48));
                const double t_cr = std::tan(clamp_val(py, -1.48, 1.48));
                const double de = has_custom_az ? (t_dr * u_dr_x + t_cr * u_cr_x) : t_dr;
                const double dn = has_custom_az ? (t_dr * u_dr_y + t_cr * u_cr_y) : t_cr;
                const double du = 1.0;
                const double nrm = std::max(std::sqrt(de * de + dn * dn + du * du), 1e-12);
                return {de / nrm, dn / nrm, du / nrm};
            }
            const Vec3 dv{
                std::sin(px),
                std::sin(py) * std::cos(px),
                std::cos(px) * std::cos(py),
            };
            const double dn = std::max(norm3(dv), 1e-12);
            return {dv[0] / dn, dv[1] / dn, dv[2] / dn};
        };

        const double mach_asc =
            (speed > 1.0) ? (speed / std::sqrt(1.4 * kRAir * std::max(atm[0], 150.0))) : 0.0;
        bool has_ascent_mask = false;
        std::array<bool, 7> ascent_mask_7{};
        double throttle = 0.0;
        int active_engines = 0;
        if (cutoff_pending) {
            if (!vehicle.use_v60_core_physics) {
                pitch_x = has_custom_az ? (flow_x * u_dr_x + flow_y * u_cr_x) : flow_x;
                pitch_y = has_custom_az ? (flow_x * u_dr_y + flow_y * u_cr_y) : flow_y;
            }
            throttle = 0.0;
            active_engines = 0;
            if (fdir_enabled) {
                has_ascent_mask = true;
                ascent_mask_7 = {false, false, false, false, false, false, false};
            }
        } else {
            const double min_m = mass - 0.01 * vehicle.launch_mass_kg();
            const double ts_rls_cap = clamp_val(est.thrust_scale_est, 0.92, 1.08);
            const double g_cap_asc =
                gnc_v2.use_v100_sota_gnc ? 3.88 : (vehicle.use_v50_full_thermo_tvc ? 3.95 : 3.55);
            const double g_div_asc =
                gnc_v2.use_v100_sota_gnc ? (ts_rls_cap * 1.015) : 1.03;
            double thrust = std::min(full_t, g_cap_asc * kG0 * min_m / g_div_asc);
            const double w_q_gate =
                gnc_v2.use_v65_smooth_gnc
                    ? smoothstep((q_pa - 0.40 * vehicle.safety_max_q_pa) /
                                 std::max(0.15 * vehicle.safety_max_q_pa, 1.0))
                    : ((q_pa > 0.55 * vehicle.safety_max_q_pa) ? 1.0 : 0.0);
            if (w_q_gate > 1e-6 && speed > 10.0) {
                const double rho_hi = forecast_atmo->at(est.pos_enu_m[2] + 20.0)[2];
                const double grad =
                    (std::log(std::max(rho_hi, 1e-30)) - std::log(std::max(rho, 1e-30))) / 20.0;
                double q_frac_asc = 0.77;
                if (vehicle.use_v50_full_thermo_tvc) {
                    const double tb_xy_asc =
                        std::hypot(est.torque_bias_body_nm[0], est.torque_bias_body_nm[1]);
                    const Mat3 r_wb_asc = coords::quat_to_rotmat(est.quat_wxyz);
                    const Vec3 b_ax_z{r_wb_asc[2], r_wb_asc[5], r_wb_asc[8]};
                    const double cos_a_est = clamp_val(
                        v3_dot(b_ax_z, v_air) / std::max(speed, 1e-6), -1.0, 1.0);
                    const double qa_est_kpa_deg = (q_pa * 1e-3) * rad2deg(std::acos(cos_a_est));
                    const double tb_bkt_thr =
                        (vehicle.ascent_slender_lift_slope > 0.0) ? 220'000.0 : 30'000.0;
                    const double tb_bkt_span =
                        (vehicle.ascent_slender_lift_slope > 0.0) ? 80'000.0 : 12'000.0;
                    const double w_qa_lr_raw =
                        smoothstep((q_pa - 27'500.0) / 2'000.0) *
                        std::max(
                            smoothstep((qa_est_kpa_deg - 95.0) / 25.0),
                            smoothstep((tb_xy_asc - tb_bkt_thr) / tb_bkt_span));
                    double w_qa_use = w_qa_lr_raw;
                    double w_mach_bucket = 0.0;
                    if (gnc_v2.use_v65_smooth_gnc) {
                        const double a_wq = 1.0 - std::exp(-s.control_dt_s / 0.25);
                        w_qa_lr_filt_ += a_wq * (w_qa_lr_raw - w_qa_lr_filt_);
                        w_qa_use = w_qa_lr_filt_;
                        const double polar_bkt_sc =
                            (std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 25.0) ? 0.0 : 1.0;
                        w_mach_bucket =
                            polar_bkt_sc *
                            smoothstep((mach_asc - 0.78) / 0.14) *
                            (1.0 - smoothstep((mach_asc - 1.24) / 0.16)) *
                            smoothstep((q_pa - 14'000.0) / 6'000.0);
                    }
                    q_frac_asc = 0.84 - 0.14 * w_qa_use - 0.09 * w_mach_bucket;
                }
                const double rob_q = q_frac_asc * vehicle.safety_max_q_pa / 1.10;
                const double cap = std::sqrt(2.0 * rob_q / std::max(rho, 1e-9));
                const double des = -0.5 * cap * grad * est.vel_enu_m_s[2] + 0.7 * (cap - speed);
                const double free_v =
                    ((bf_w[0] / mass) * v_air[0] + (bf_w[1] / mass) * v_air[1] +
                     (bf_w[2] / mass - gravity_at(est.pos_enu_m[2])) * v_air[2]) /
                    speed;
                const Vec3 d_vec = build_ascent_dir_enu(pitch_x, pitch_y);
                const double proj = v3_dot(d_vec, v_air) / speed;
                if (proj > 0.05) {
                    const double min_asc_thr =
                        vehicle.use_v50_full_thermo_tvc ? (1e-3 * full_t) : 0.0;
                    const double thrust_q_cap =
                        std::min(thrust, std::max(min_asc_thr, mass * (des - free_v) / proj));
                    thrust = (1.0 - w_q_gate) * thrust + w_q_gate * thrust_q_cap;
                }
            }
            if (fdir_enabled) {
                has_ascent_mask = true;
                ascent_mask_7 = fdir.healthy_ascent_mask();
                active_engines = 0;
                for (bool b : ascent_mask_7) {
                    if (b) ++active_engines;
                }
            } else {
                active_engines = vehicle.total_engines;
            }
            throttle = vehicle.quantize_throttle(thrust / std::max(full_t, 1.0), active_engines);
            if (gnc_v2.use_v65_smooth_gnc) {
                if ((!gnc_v2.use_hold_down_sequencer) && t_asc < 0.45) {
                    const double lo_asc = vehicle.throttle_bounds(active_engines).first;
                    const double w_lo_r = 0.35 + 0.65 * smoothstep(t_asc / 0.45);
                    throttle = vehicle.quantize_throttle(
                        std::max(lo_asc, throttle * w_lo_r), active_engines
                    );
                }
                // B16: Monotone Staged Soft MECO (7 -> 5 -> 3 -> 0) on nominal 7-engine ascent
                if ((!fdir_eo_ascent) && (!is_abort_ascent) && active_engines == 7 &&
                    est.pos_enu_m[2] > 28'000.0 && est.vel_enu_m_s[2] > 100.0) {
                    const double prop_above_meco = prop_est_kg - sep_min_prop_target - shutdown_res;
                    const double t_rem_full = prop_above_meco / std::max(full_flow, 1.0);
                    const bool is_polar_meco = std::abs(gnc_v2.launch_azimuth_deg - 90.0) > 25.0;
                    const double t_meco_s1 = is_polar_meco ? 0.75 : 1.50;
                    const double t_meco_s2 = is_polar_meco ? 0.35 : 0.65;
                    if (t_rem_full <= t_meco_s2) {
                        asc_soft_meco_stage_ = std::max(asc_soft_meco_stage_, 2);
                    } else if (t_rem_full <= t_meco_s1) {
                        asc_soft_meco_stage_ = std::max(asc_soft_meco_stage_, 1);
                    }
                    if (asc_soft_meco_stage_ == 1) {
                        has_ascent_mask = true;
                        ascent_mask_7 = {true, true, false, true, true, false, true};
                        active_engines = 5;
                        const double frac_s1 = clamp_val(
                            (t_rem_full - t_meco_s2) / std::max(t_meco_s1 - t_meco_s2, 1e-3),
                            0.0, 1.0
                        );
                        const double thr_s1 = 0.56 + 0.154 * smoothstep(frac_s1);
                        throttle = vehicle.quantize_throttle(std::min(throttle, thr_s1), 5);
                    } else if (asc_soft_meco_stage_ == 2) {
                        has_ascent_mask = true;
                        ascent_mask_7 = {true, true, false, false, true, false, false};
                        active_engines = 3;
                        const double frac_s2 = clamp_val(t_rem_full / t_meco_s2, 0.0, 1.0);
                        const double lo3_m = vehicle.throttle_bounds(3).first;
                        const double thr_s2 = lo3_m + (0.428 - lo3_m) * smoothstep(frac_s2);
                        throttle = vehicle.quantize_throttle(std::min(throttle, thr_s2), 3);
                    }
                }
                // L6.4: Causal ascent throttle slew-rate clamp (+/- 0.25 /s in nominal flight)
                if (asc_soft_meco_stage_ == 0 && t_asc >= 0.45 && has_prev_asc_thr_) {
                    const double max_dthr = 0.25 * s.control_dt_s;
                    const double thr_clamped =
                        clamp_val(throttle, prev_asc_thr_ - max_dthr, prev_asc_thr_ + max_dthr);
                    throttle = vehicle.quantize_throttle(thr_clamped, active_engines);
                }
                prev_asc_thr_ = throttle;
                has_prev_asc_thr_ = true;
            }
        }

        const Vec3 dir_des =
            v90_asc ? build_ascent_dir_enu(pitch_x, pitch_y)
                    : Vec3{
                          std::sin(pitch_x),
                          std::sin(pitch_y) * std::cos(pitch_x),
                          std::cos(pitch_x) * std::cos(pitch_y),
                      };
        const Vec4 q_des =
            vehicle.use_v60_core_physics
                ? coords::pointing_dir_to_quat_az_wxyz(dir_des, gnc_v2.launch_azimuth_deg)
                : coords::pointing_dir_to_quat_wxyz(dir_des);
        double asc_rate_lim = 8.0;
        double asc_acc_lim = 2.5;
        if (gnc_v2.use_v65_smooth_gnc && (!est.on_pad)) {
            // L6.3: q/Mach-scheduled ascent attitude rate & accel tapering with AoA safeguard
            const double dm_asc = (mach_asc - 1.05) / 0.25;
            const double w_tq = std::max(
                smoothstep((q_pa - 16'000.0) / 10'000.0),
                std::exp(-(dm_asc * dm_asc)) * smoothstep((q_pa - 8'000.0) / 6'000.0)
            );
            const double b_z_dot = clamp_val(
                (r_wb[2] * v_air[0] + r_wb[5] * v_air[1] + r_wb[8] * v_air[2]) /
                    std::max(speed, 1.0),
                -1.0,
                1.0
            );
            const double aoa_deg = rad2deg(std::acos(b_z_dot));
            const double w_emg_aoa = smoothstep((aoa_deg - 4.0) / 2.5);
            asc_rate_lim = 8.0 - 2.2 * w_tq * (1.0 - w_emg_aoa);
            const double w_lo_acc_boost =
                vehicle.rcs_proportional_mode
                    ? (0.55 * v90_lo_align_w * smoothstep((aoa_deg - 2.6) / 1.4))
                    : 0.0;
            asc_acc_lim = 2.5 - 0.65 * w_tq * (1.0 - w_emg_aoa) +
                          (vehicle.rcs_proportional_mode ? (1.20 * v90_fts_loq_slew_w) : 0.0) +
                          w_lo_acc_boost;
        }
        AttAllocOpts opts{};
        opts.has_rate_limit = true;
        opts.rate_limit_deg_s = asc_rate_lim;
        opts.has_accel_limit = true;
        opts.accel_limit_deg_s2 = asc_acc_lim;
        if (gnc_v2.use_v70_ground_vortex_ff && (!est.on_pad)) {
            opts.accel_guard_deg_s2 = asc_acc_lim;
        }
        if (vehicle.rcs_proportional_mode) {
            opts.has_roll_accel_limit = true;
            opts.roll_accel_limit_deg_s2 = fdir_eo_ascent ? 3.2 : 1.8;
            if (gnc_v2.use_block2_margin_hardening && (!est.on_pad) &&
                t_asc >= t_kick_end - 0.3 && est.pos_enu_m[2] < 2'200.0 &&
                q_pa > 6'500.0 && q_pa < 12'500.0) {
                opts.subsonic_align_w =
                    smoothstep((t_asc - (t_kick_end - 0.3)) / 0.8) *
                    smoothstep((q_pa - 6'500.0) / 1'400.0) *
                    (1.0 - smoothstep((q_pa - 10'200.0) / 2'200.0)) *
                    (1.0 - smoothstep((est.pos_enu_m[2] - 1'600.0) / 600.0));
            }
        }
        opts.allow_fin = false;
        opts.use_xy_torque_bias = gnc_v2.use_structural_filter && (!est.on_pad);
        opts.has_engine_mask_7 = has_ascent_mask;
        opts.engine_mask_7 = ascent_mask_7;
        const auto att = attitude_allocate_3d(est, q_des, throttle, opts);

        last_diag.phase = abi::PhaseId::Ascent;
        last_diag.roll_deg = rad2deg(coords::roll_angle_rad(est.quat_wxyz));

        abi::ActuatorCommand3DCpp cmd{};
        cmd.throttle_cmd = throttle;
        cmd.active_engines = active_engines;
        cmd.gimbal_rad = att.gimbal_rad;
        cmd.rcs_torque_nm = att.rcs_torque_body_nm;
        cmd.fin_deflection_rad = att.fin_deflection_rad;
        cmd.phase = abi::PhaseId::Ascent;
        cmd.has_engine_mask_7 = has_ascent_mask;
        cmd.engine_mask_7 = ascent_mask_7;
        cmd.mission_mode = effective_mission_mode();
        cmd.fdir_state = has_fdir_status_ ? fdir_status_.fdir_state : abi::FdirStateId::Nominal;
        return cmd;
    }

    struct MpcRefSample {
        bool valid{false};
        Vec3 p_ref{};
        Vec3 v_ref{};
        Vec3 a_ref{};
    };

    [[nodiscard]] static MpcRefSample eval_mpc_sol(
        const abi::MpcSolutionCpp& sol, double time_s
    ) noexcept {
        double t_q = (time_s - sol.plan_start_s) + kMpcLeadTimeS;
        if (t_q < 0.0) t_q = 0.0;
        if (t_q >= sol.flight_time_s || sol.n_steps <= 0) return {};
        const int n = sol.n_steps;
        const double dt = std::max(sol.dt_s, 1e-6);
        const int k = std::min(n - 1, std::max(0, static_cast<int>(t_q / dt)));
        const double tau = clamp_val((t_q - static_cast<double>(k) * dt) / dt, 0.0, 1.0);
        const auto k_idx = static_cast<std::size_t>(k);
        const Vec3& p0 = sol.pos_enu_m[k_idx];
        const Vec3& p1 = sol.pos_enu_m[k_idx + 1];
        const Vec3& v0 = sol.vel_enu_m_s[k_idx];
        const Vec3& v1 = sol.vel_enu_m_s[k_idx + 1];
        if (sol.is_foh) {
            const Vec3& a0 = sol.accel_enu_m_s2[k_idx];
            const Vec3& a1 = sol.accel_enu_m_s2[k_idx + 1];
            const double t2 = tau * tau;
            const double t3 = t2 * tau;
            const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            const double h10 = t3 - 2.0 * t2 + tau;
            const double h01 = -2.0 * t3 + 3.0 * t2;
            const double h11 = t3 - t2;
            return {
                true,
                {
                    h00 * p0[0] + h10 * dt * v0[0] + h01 * p1[0] + h11 * dt * v1[0],
                    h00 * p0[1] + h10 * dt * v0[1] + h01 * p1[1] + h11 * dt * v1[1],
                    h00 * p0[2] + h10 * dt * v0[2] + h01 * p1[2] + h11 * dt * v1[2],
                },
                {
                    v0[0] + tau * (v1[0] - v0[0]),
                    v0[1] + tau * (v1[1] - v0[1]),
                    v0[2] + tau * (v1[2] - v0[2]),
                },
                {
                    a0[0] + tau * (a1[0] - a0[0]),
                    a0[1] + tau * (a1[1] - a0[1]),
                    a0[2] + tau * (a1[2] - a0[2]),
                },
            };
        }
        const Vec3& a_ref = sol.accel_enu_m_s2[k_idx];
        return {
            true,
            {p0[0] + tau * (p1[0] - p0[0]), p0[1] + tau * (p1[1] - p0[1]), p0[2] + tau * (p1[2] - p0[2])},
            {v0[0] + tau * (v1[0] - v0[0]), v0[1] + tau * (v1[1] - v0[1]), v0[2] + tau * (v1[2] - v0[2])},
            a_ref,
        };
    }

    [[nodiscard]] MpcRefSample sample_mpc_reference(
        double time_s, double extra_lead_s = 0.0
    ) const noexcept {
        if (!has_mpc_valid_sol || (time_s - mpc_last_valid_solve_time_s) > kMpcMaxFallbackHoldS) {
            return {};
        }
        const MpcRefSample cur = eval_mpc_sol(mpc_last_valid_sol, time_s + extra_lead_s);
        if (!cur.valid) return {};
        if (mpc_last_valid_sol.is_foh && has_mpc_prev_sol_) {
            const double el_b = time_s - mpc_blend_start_s_;
            if (el_b >= 0.0 && el_b < kMpcReplanBlendS) {
                const MpcRefSample prev = eval_mpc_sol(mpc_prev_sol_, time_s + extra_lead_s);
                if (prev.valid) {
                    const double w = smoothstep(el_b / kMpcReplanBlendS);
                    const double ow = 1.0 - w;
                    return {
                        true,
                        {
                            ow * prev.p_ref[0] + w * cur.p_ref[0],
                            ow * prev.p_ref[1] + w * cur.p_ref[1],
                            ow * prev.p_ref[2] + w * cur.p_ref[2],
                        },
                        {
                            ow * prev.v_ref[0] + w * cur.v_ref[0],
                            ow * prev.v_ref[1] + w * cur.v_ref[1],
                            ow * prev.v_ref[2] + w * cur.v_ref[2],
                        },
                        {
                            ow * prev.a_ref[0] + w * cur.a_ref[0],
                            ow * prev.a_ref[1] + w * cur.a_ref[1],
                            ow * prev.a_ref[2] + w * cur.a_ref[2],
                        },
                    };
                }
            }
        }
        return cur;
    }

    [[nodiscard]] abi::ActuatorCommand3DCpp landing_burn_guidance(
        const abi::EstimatedState3DCpp& est, double mass, double cg, double h
    ) {
        const auto& s = settings;
        const double p_pa = forecast_atmo->at(est.pos_enu_m[2])[1];
        const double g_loc = gravity_at(est.pos_enu_m[2]);
        const double h_vref = std::max(0.0, h);
        Vec3 p_d{0.0, 0.0, 0.0};
        Vec3 v_d{0.0, 0.0, 0.0};
        Vec3 n_d{0.0, 0.0, 1.0};
        Vec3 om_d_w{0.0, 0.0, 0.0};
        Vec2 p_rel_xy{est.pos_enu_m[0], est.pos_enu_m[1]};
        Vec2 v_rel_xy{est.vel_enu_m_s[0], est.vel_enu_m_s[1]};
        double vz_eff = est.vel_enu_m_s[2];
        if (asds_mode_active_) {
            const DeckPredictionCpp deck_now = current_deck_pred(est.time_s);
            const double om_lead_s = gnc_v2.use_v82_zerohover_glide
                                         ? 0.30
                                         : (gnc_v2.use_block2_margin_hardening ? 0.38 : 0.58);
            const DeckPredictionCpp deck_lead_om = current_deck_pred(est.time_s + om_lead_s);
            p_d = deck_now.pos_enu_m;
            v_d = deck_now.vel_enu_m_s;
            n_d = deck_now.normal_enu;
            om_d_w = deck_lead_om.omega_world_rad_s;
            if (gnc_v2.use_block2_margin_hardening && has_last_deck_om_) {
                const double dt_om_age = std::max(0.0, est.time_s - last_deck_om_t_s_);
                if (dt_om_age < 2.0) {
                    const DeckPredictionCpp deck_at_meas = current_deck_pred(last_deck_om_t_s_);
                    const double w_anchor = std::exp(-dt_om_age / 1.0);
                    om_d_w[0] += w_anchor * (last_deck_om_w_[0] - deck_at_meas.omega_world_rad_s[0]);
                    om_d_w[1] += w_anchor * (last_deck_om_w_[1] - deck_at_meas.omega_world_rad_s[1]);
                    om_d_w[2] += w_anchor * (last_deck_om_w_[2] - deck_at_meas.omega_world_rad_s[2]);
                    if (gnc_v2.use_v70_ground_vortex_ff && dt_om_age < 1.5) {
                        const double w_apv = std::exp(-dt_om_age / 0.85);
                        p_d[0] += w_apv * (last_deck_pos_enu_[0] - deck_at_meas.pos_enu_m[0]);
                        p_d[1] += w_apv * (last_deck_pos_enu_[1] - deck_at_meas.pos_enu_m[1]);
                        p_d[2] += w_apv * (last_deck_pos_enu_[2] - deck_at_meas.pos_enu_m[2]);
                        v_d[0] += w_apv * (last_deck_vel_enu_[0] - deck_at_meas.vel_enu_m_s[0]);
                        v_d[1] += w_apv * (last_deck_vel_enu_[1] - deck_at_meas.vel_enu_m_s[1]);
                        v_d[2] += w_apv * (last_deck_vel_enu_[2] - deck_at_meas.vel_enu_m_s[2]);
                    }
                }
            }
            const double w_dvel = gnc_v2.use_v70_ground_vortex_ff
                                      ? smoothstep((65.0 - h_vref) / 28.0)
                                      : (gnc_v2.use_block2_margin_hardening
                                             ? smoothstep((45.0 - h_vref) / 22.0)
                                             : smoothstep((35.0 - h_vref) / 20.0));
            p_rel_xy = {est.pos_enu_m[0] - p_d[0], est.pos_enu_m[1] - p_d[1]};
            v_rel_xy = {
                est.vel_enu_m_s[0] - v_d[0] * w_dvel,
                est.vel_enu_m_s[1] - v_d[1] * w_dvel,
            };
            vz_eff = est.vel_enu_m_s[2] - v_d[2] * w_dvel;
            if (gnc_v2.use_v100_sota_gnc) {
                vb_v_hist_[vb_v_hist_idx_] = v_rel_xy;
                vb_v_hist_idx_ = (vb_v_hist_idx_ + 1) % 8;
                if (vb_v_hist_cnt_ < 8) {
                    ++vb_v_hist_cnt_;
                }
            }
        } else if (gnc_v2.use_block2_margin_hardening) {
            vb_v_hist_[vb_v_hist_idx_] = v_rel_xy;
            vb_v_hist_idx_ = (vb_v_hist_idx_ + 1) % 8;
            if (vb_v_hist_cnt_ < 8) {
                ++vb_v_hist_cnt_;
            }
        }
        const double vz_down = std::max(0.0, -vz_eff);

        // B09: Tier-3 Autonomous Terminal Wave-Off Divert (gear fail, extreme deck tilt, 0-eng)
        if (gnc_v2.use_v65_autonomy_fdir && (!wave_off_divert_)) {
            bool gear_stuck = false;
            if ((!gnc_v2.use_chopstick_catch) && has_gear_deploy_start_ && h_vref > 8.0 &&
                h_vref < 250.0) {
                const double el_gd = est.time_s - gear_deploy_start_s_;
                const double gd_fast_t = gnc_v2.use_v70_ground_vortex_ff ? 0.55 : 0.80;
                gear_stuck = (el_gd >= gd_fast_t && est.gear_extension < 0.15) ||
                             (el_gd >= vehicle.gear_deployment_time_s + 0.50 &&
                              est.gear_extension < 0.80);
            }
            bool deck_unsafe = false;
            if (asds_mode_active_ && h_vref > 15.0 && h_vref < 240.0) {
                const double dtilt_wo = rad2deg(std::acos(clamp_val(n_d[2], -1.0, 1.0)));
                if (dtilt_wo > 5.2) {
                    wave_off_deck_tilt_s_ += s.control_dt_s;
                } else {
                    wave_off_deck_tilt_s_ = std::max(0.0, wave_off_deck_tilt_s_ - 2.0 * s.control_dt_s);
                }
                deck_unsafe = (wave_off_deck_tilt_s_ >= 1.20);
            }
            bool no_eng_wo = false;
            bool compound_wo = false;
            if (fdir_enabled) {
                no_eng_wo = (fdir.select_1eng_mask().second == 0) && h_vref > 5.0 && h_vref < 300.0;
                bool eo_wo = false, fj_wo = false;
                for (bool b : fdir.engine_failed) {
                    if (b) eo_wo = true;
                }
                for (bool b : fdir.fin_jammed) {
                    if (b) fj_wo = true;
                }
                compound_wo = eo_wo && fj_wo && h_vref > 10.0 && h_vref < 45.0 &&
                              rad2deg(coords::tilt_angle_rad(est.quat_wxyz)) > 18.0;
            }
            if (gear_stuck || deck_unsafe || no_eng_wo || compound_wo) {
                wave_off_divert_ = true;
                has_wave_off_time_ = true;
                wave_off_time_s_ = est.time_s;
                in_vertical_body = false;
                vb_td_committed_ = false;
                mpc_terminal_latched_ = true;
                wave_off_target_xy_ =
                    asds_mode_active_ ? Vec2{p_d[0] + 75.0, p_d[1] + 45.0} : Vec2{70.0, 0.0};
            }
        }

        const double blend_b = smoothstep((950.0 - h) / 250.0);
        const Vec3& b_vec = est.accel_bias_world_m_s2;
        const double b_norm = norm3(b_vec);
        const double b_sc = std::min(1.0, 3.5 / std::max(b_norm, 1e-9)) * blend_b;
        const Vec2 b_xy{b_sc * b_vec[0], b_sc * b_vec[1]};
        const double b_z = b_sc * b_vec[2];
        const double r_bxy_now = std::hypot(p_rel_xy[0], p_rel_xy[1]);
        const double tau_bxy =
            in_vertical_body
                ? 0.60
                : (gnc_v2.use_v82_zerohover_glide
                       ? (1.45 - 1.00 * smoothstep((r_bxy_now - 1.15) / 1.35))
                       : 1.50);
        const double a_bxy = 1.0 - std::exp(-s.control_dt_s / tau_bxy);
        land_bxy_smooth_[0] += a_bxy * (b_xy[0] - land_bxy_smooth_[0]);
        land_bxy_smooth_[1] += a_bxy * (b_xy[1] - land_bxy_smooth_[1]);
        land_bz_smooth_ += (1.0 - std::exp(-s.control_dt_s / 0.50)) * (b_z - land_bz_smooth_);

        const int n_stage_b =
            (vehicle.use_v60_core_physics && fdir_enabled)
                ? std::max(1, fdir.select_1eng_mask().second)
                : 1;
        const auto [lo1, hi1] = vehicle.throttle_bounds(n_stage_b);
        const double t_min_1 = engine_thrust_n(lo1, p_pa, n_stage_b);
        const double t_max_1 = engine_thrust_n(hi1, p_pa, n_stage_b);
        const double m_light =
            std::max(vehicle.booster_dry_mass_kg(), mass - 0.01 * vehicle.launch_mass_kg());
        const double a_min_1_chk =
            std::max((asds_mode_active_ && (!gnc_v2.use_v82_zerohover_glide)) ? 1.35 : 0.35,
                     t_min_1 / mass - g_loc);
        const double a_min_1_w = std::max(a_min_1_chk, 1.03 * t_min_1 / m_light - g_loc);
        const double a_min_1_eff = a_min_1_w + 0.25;
        const double a_max_1_net = std::max(a_min_1_eff + 2.5, t_max_1 / mass - g_loc);
        const double a_vb_nom_v82 = clamp_val(
            (t_min_1 / mass - g_loc) + 0.55, 1.45, 2.40
        );
        const double a_lo_safe =
            gnc_v2.use_v82_zerohover_glide
                ? a_vb_nom_v82
                : std::min(a_max_1_net - 3.0, a_min_1_eff + 0.16);
        const double a_hi_safe = std::min(
            a_max_1_net - 2.0,
            std::max(a_lo_safe + 2.0, a_min_1_chk + 0.58 * (a_max_1_net - a_min_1_chk))
        );
        const double v90_td_pos_twr_add =
            (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0)
                ? (0.24 * smoothstep(((t_min_1 / mass - g_loc) + 0.15) / 0.25))
                : 0.0;
        const double v_td =
            gnc_v2.use_v82_zerohover_glide
                ? ((asds_mode_active_ ? 0.50 : 0.48) + v90_td_pos_twr_add)
                : (asds_mode_active_
                       ? (vehicle.use_v50_full_thermo_tvc
                              ? (hc_rescue_latched_
                                     ? 0.28
                                     : (0.32 + 0.46 * smoothstep((-v_d[2] - 0.04) / 0.52)))
                              : (gnc_v2.use_block2_margin_hardening ? 0.28 : 0.35))
                       : (gnc_v2.use_online_mpc
                              ? 0.38
                              : (gnc_v2.use_strapdown_mekf ? 0.50 : s.landing_touchdown_speed_m_s)));
        double wd = 1.0;
        double w_crisp = 0.0;
        bool use_v51_hiwind_rtls = false;
        double a_lo_v51 = a_lo_safe;
        double a_hi_v51 = a_hi_safe;
        double h_shape_v51 = 680.0;
        double a_lo = a_lo_safe;
        double a_mid = a_lo_safe;
        double a_hi = a_hi_safe;
        double h_flare = 1.0;
        double h_shape = 680.0;
        if (gnc_v2.use_v82_zerohover_glide) {
            a_lo = a_vb_nom_v82;
            a_mid = std::min(a_max_1_net - 1.8, std::max(a_lo + 2.0, asds_mode_active_ ? 4.2 : 4.6));
            a_hi = std::min(
                a_max_1_net - 1.8,
                std::max(a_mid + 1.5, a_min_1_chk + 0.56 * (a_max_1_net - a_min_1_chk))
            );
            h_flare = 14.0;
            h_shape = asds_mode_active_ ? 600.0 : 540.0;
        } else if (vehicle.use_v43_hoverslam_sep) {
            const double r_div_b = std::hypot(p_rel_xy[0], p_rel_xy[1]);
            const double v_div_b = std::hypot(v_rel_xy[0], v_rel_xy[1]);
            const double r_stop_b = std::hypot(
                p_rel_xy[0] + 2.5 * v_rel_xy[0], p_rel_xy[1] + 2.5 * v_rel_xy[1]
            );
            const double d_err_b = std::max({r_div_b, r_stop_b, 2.8 * v_div_b});
            bool has_fault_b = false;
            if (fdir_enabled) {
                for (bool ef : fdir.engine_failed) {
                    if (ef) has_fault_b = true;
                }
                for (bool fj : fdir.fin_jammed) {
                    if (fj) has_fault_b = true;
                }
            }
            if (has_fault_b) {
                land_divert_w_ = 1.0;
            } else if (h_vref > 18.0) {
                const double d_err_b_thr = asds_mode_active_ ? 24.0 : 48.0;
                const double d_err_b_span = asds_mode_active_ ? 36.0 : 60.0;
                const double w_req_b = smoothstep((d_err_b - d_err_b_thr) / d_err_b_span);
                if (w_req_b > land_divert_w_) {
                    land_divert_w_ = w_req_b;
                }
            }
            wd = land_divert_w_;
            const double a_lo_fast = a_lo_safe;
            const double a_hi_fast = std::min(
                a_max_1_net - 1.55,
                std::max(a_lo_fast + 3.0, a_min_1_chk + 0.82 * (a_max_1_net - a_min_1_chk))
            );
            a_lo_v51 = (1.0 - wd) * a_lo_fast + wd * a_lo_safe;
            a_hi_v51 = (1.0 - wd) * a_hi_fast + wd * a_hi_safe;
            const double h_shape_fast =
                asds_mode_active_ ? 330.0 : (vehicle.use_v50_full_thermo_tvc ? 310.0 : 260.0);
            h_shape_v51 = (1.0 - wd) * h_shape_fast + wd * 680.0;

            // v5.2.0 decoupled terminal convergence gate: crisp Falcon 9 2-zone hoverslam
            // on centered nominal approaches; high-wind RTLS (>6.2 m/s surface forecast wind)
            // preserves the bit-exact v5.1.0 Stage-B profile for 100.00% sloped-pad standing margin.
            const Vec3 w_fc_surf_b = forecast_wind->at(0.0, est.time_s);
            const double w_fc_surf_spd = std::hypot(w_fc_surf_b[0], w_fc_surf_b[1]);
            use_v51_hiwind_rtls =
                vehicle.use_v50_full_thermo_tvc && (!asds_mode_active_) && (w_fc_surf_spd > 6.2);
            if (h_vref > 190.0) {
                crisp_no_radar_ticks_ = 0;
            } else if (h_vref > 16.0) {
                if (est.has_radar_foot_height) {
                    crisp_no_radar_ticks_ = 0;
                } else if (crisp_no_radar_ticks_ < 100) {
                    ++crisp_no_radar_ticks_;
                }
            }
            const bool radar_lost_crisp = (crisp_no_radar_ticks_ >= 8);
            const double tilt_b_deg = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
            const double gb_deg_s = rad2deg(norm3(est.gyro_bias_body_rad_s));
            const double a_lat_dist_b = std::hypot(land_bxy_smooth_[0], land_bxy_smooth_[1]);
            const double h_crisp_top = asds_mode_active_ ? 95.0 : 70.0;
            const double h_crisp_span = asds_mode_active_ ? 30.0 : 25.0;
            const double r_crisp_thr = asds_mode_active_ ? 1.60 : 1.20;
            const double r_crisp_span = asds_mode_active_ ? 1.60 : 1.40;
            const double rs_crisp_thr = asds_mode_active_ ? 1.75 : 1.60;
            const double rs_crisp_span = asds_mode_active_ ? 0.85 : 0.65;
            const double v_crisp_thr = asds_mode_active_ ? 0.95 : 0.82;
            const double v_crisp_span = asds_mode_active_ ? 0.80 : 0.65;
            const double tl_crisp_thr = asds_mode_active_ ? 2.60 : 1.85;
            const double tl_crisp_span = asds_mode_active_ ? 1.50 : 1.15;
            w_crisp =
                (vehicle.use_v50_full_thermo_tvc && (!use_v51_hiwind_rtls) && (!has_fault_b) &&
                 (!hc_rescue_latched_) && (!est.gps_blackout) && (!radar_lost_crisp) &&
                 landing_single_engine)
                    ? ((1.0 - smoothstep((h_vref - h_crisp_top) / h_crisp_span)) *
                       (1.0 - smoothstep((r_div_b - r_crisp_thr) / r_crisp_span)) *
                       (1.0 - smoothstep((r_stop_b - rs_crisp_thr) / rs_crisp_span)) *
                       (1.0 - smoothstep((v_div_b - v_crisp_thr) / v_crisp_span)) *
                       (1.0 - smoothstep((tilt_b_deg - tl_crisp_thr) / tl_crisp_span)) *
                       (1.0 - smoothstep((gb_deg_s - 0.12) / 0.20)) *
                       (1.0 - smoothstep((a_lat_dist_b - 0.65) / 0.55)))
                    : 0.0;
            const double a_lo_crisp = a_lo_safe;
            const double a_hi_crisp = std::min(
                a_max_1_net - 1.45,
                std::max(a_lo_crisp + 3.0, a_min_1_chk + 0.84 * (a_max_1_net - a_min_1_chk))
            );
            const double a_mid_raw = asds_mode_active_ ? 4.2 : 5.6;
            const double a_mid_crisp =
                clamp_val(a_mid_raw, a_lo_crisp, std::max(a_lo_crisp, a_hi_crisp - 0.8));
            const double h_fl_crisp = asds_mode_active_ ? 15.0 : 13.5;
            const double h_shape_crisp = asds_mode_active_ ? 205.0 : 170.0;

            a_lo = (1.0 - w_crisp) * a_lo_v51 + w_crisp * a_lo_crisp;
            a_mid = (1.0 - w_crisp) * a_lo_v51 + w_crisp * a_mid_crisp;
            a_hi = (1.0 - w_crisp) * a_hi_v51 + w_crisp * a_hi_crisp;
            h_flare = (1.0 - w_crisp) * 1.0 + w_crisp * h_fl_crisp;
            h_shape =
                std::max(h_flare + 20.0, (1.0 - w_crisp) * h_shape_v51 + w_crisp * h_shape_crisp);
        }
        const double v_fl_sq_b = v_td * v_td + (a_lo + a_mid) * h_flare;
        const double v_top_sq_b = v_fl_sq_b + (a_mid + a_hi) * (h_shape - h_flare);
        double v_top_b = 0.0;
        double a_ff_2z = 0.0;
        double v_stage_b_cap = 0.0;
        if (use_v51_hiwind_rtls) {
            const double h_c_v51 = std::min(h_vref, h_shape_v51);
            v_stage_b_cap = std::sqrt(
                v_td * v_td + 2.0 * a_lo_v51 * h_vref +
                ((a_hi_v51 - a_lo_v51) / h_shape_v51) * h_c_v51 * h_c_v51 +
                2.0 * a_hi_v51 * std::max(0.0, h_vref - h_shape_v51)
            );
            v_top_b = std::sqrt(v_td * v_td + (a_lo_v51 + a_hi_v51) * h_shape_v51);
            a_ff_2z = a_lo_v51 + (a_hi_v51 - a_lo_v51) * (h_c_v51 / h_shape_v51);
        } else {
            v_top_b = std::sqrt(std::max(v_td * v_td, v_top_sq_b));
            double v_b_sq = 0.0;
            if (h_vref <= h_flare) {
                const double k1_b = (a_mid - a_lo) / std::max(h_flare, 1e-6);
                v_b_sq = v_td * v_td + 2.0 * a_lo * h_vref + k1_b * h_vref * h_vref;
                a_ff_2z = a_lo + k1_b * h_vref;
            } else if (h_vref <= h_shape) {
                const double dh_b = h_vref - h_flare;
                const double k2_b = (a_hi - a_mid) / std::max(h_shape - h_flare, 1e-6);
                v_b_sq = v_fl_sq_b + 2.0 * a_mid * dh_b + k2_b * dh_b * dh_b;
                a_ff_2z = a_mid + k2_b * dh_b;
            } else {
                v_b_sq = v_top_sq_b + 2.0 * a_hi * (h_vref - h_shape);
                a_ff_2z = a_hi;
            }
            v_stage_b_cap = std::sqrt(std::max(v_td * v_td, v_b_sq));
        }
        double v_sw_lim = s.landing_v_switch_m_s;
        if (vehicle.use_v43_hoverslam_sep) {
            const double v_sw_fast = std::min(
                s.landing_v_switch_m_s,
                (vehicle.use_v50_full_thermo_tvc && (!asds_mode_active_)) ? 68.0 : 72.0
            );
            const double v_sw_safe = std::min(
                s.landing_v_switch_m_s, std::sqrt(v_td * v_td + (a_lo_safe + a_hi_safe) * 680.0)
            );
            v_sw_lim = (1.0 - wd) * v_sw_fast + wd * v_sw_safe;
        }

        const bool is_abort =
            fdir_enabled && (fdir.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort);
        bool has_land_mask = false;
        std::array<bool, 7> land_mask_7{};
        if (fdir_enabled && !has_land_mask_7_) {
            land_mask_7_ = fdir.select_3eng_mask().first;
            has_land_mask_7_ = true;
        }

        if (fdir_enabled && (!landing_single_engine) && has_land_mask_7_) {
            bool has_failed_in_mask = false;
            int cnt_m = 0;
            for (int i = 0; i < 7; ++i) {
                if (land_mask_7_[i]) ++cnt_m;
                if (land_mask_7_[i] && fdir.engine_failed[i]) has_failed_in_mask = true;
            }
            const bool in_asym_2eng = (cnt_m == 2 && land_mask_7_[0]);
            if (has_failed_in_mask || in_asym_2eng) {
                const auto [m_sym3, c_sym3] = fdir.select_3eng_mask(&land_mask_7_, false);
                if (gnc_v2.use_v82_zerohover_glide && has_failed_in_mask && (!in_asym_2eng) &&
                    c_sym3 == 3 && vz_down > 55.0 && h > 350.0) {
                    land_mask_7_ = m_sym3;
                } else {
                    const double h_stop_1 =
                        vz_down * vz_down / (2.0 * std::max(a_max_1_net - 1.0, 2.0)) + 60.0;
                    const double margin_1 = in_asym_2eng ? 60.0 : 80.0;
                    if (h > h_stop_1 + margin_1 || h <= 350.0) {
                        landing_single_engine = true;
                        if (!has_se_started_) {
                            has_se_started_ = true;
                            se_started_s_ = est.time_s;
                        }
                    } else if (has_failed_in_mask) {
                        const bool allow_2eng = !gnc_v2.use_v82_zerohover_glide;
                        land_mask_7_ = fdir.select_3eng_mask(&land_mask_7_, allow_2eng).first;
                    }
                }
            }
        }

        if ((!landing_single_engine) &&
            (vz_down <= std::min(v_sw_lim, v_stage_b_cap) || h <= 200.0)) {
            landing_single_engine = true;
            if (!has_se_started_) {
                has_se_started_ = true;
                se_started_s_ = est.time_s;
            }
            if (s.use_socp_reference && (!gnc_v2.use_online_mpc) && (!is_abort) && h > 30.0 &&
                mpc_solver != nullptr) {
                abi::SocpOneShotRequestCpp req{};
                req.pos0_enu_m = {p_rel_xy[0], p_rel_xy[1], std::max(h, 5.0)};
                req.vel0_enu_m_s = {v_rel_xy[0], v_rel_xy[1], std::min(vz_eff, -2.0)};
                req.a_min_m_s2 = t_min_1 / mass;
                req.a_max_m_s2 = t_max_1 / mass;
                req.gravity_m_s2 = g_loc;
                req.v_touchdown_m_s = v_td;
                req.max_tilt_deg = s.landing_divert_max_tilt_deg;
                socp_solution = mpc_solver->solve_oneshot_socp(req);
                has_socp_solution = true;
                socp_plan_start_s = est.time_s;
            }
        }

        int active_engines = landing_single_engine ? 1 : 3;
        if (fdir_enabled) {
            has_land_mask = true;
            if (landing_single_engine) {
                const auto [m_1, c_1] = fdir.select_1eng_mask();
                land_mask_7 = m_1;
                active_engines = c_1;
                land_mask_7_ = land_mask_7;
            } else {
                land_mask_7 = land_mask_7_;
                active_engines = 0;
                for (bool b : land_mask_7) {
                    if (b) ++active_engines;
                }
                if (active_engines <= 0) {
                    const auto [m_1, c_1] = fdir.select_1eng_mask();
                    land_mask_7 = m_1;
                    active_engines = c_1;
                    land_mask_7_ = land_mask_7;
                }
            }
        }

        const auto [lo_a, hi_a] = vehicle.throttle_bounds(active_engines);
        const double t_min = engine_thrust_n(lo_a, p_pa, active_engines);
        const double t_max = engine_thrust_n(hi_a, p_pa, active_engines);
        const double full_t = engine_thrust_n(1.0, p_pa, 7);

        const Mat3 r_wb = coords::quat_to_rotmat(est.quat_wxyz);
        const auto ba = forces::compute_body_aero_3d(
            est.pos_enu_m[2],
            est.vel_enu_m_s,
            r_wb,
            est.omega_body_rad_s,
            cg,
            *forecast_atmo,
            *forecast_wind,
            est.time_s,
            force_params,
            1.0,
            false,
            {0.0, 0.0, 0.0},
            1.0,
            0.0,
            {0.0, 0.0, 0.0}
        );
        const auto fa = forces::compute_fins_aero_3d(
            est.pos_enu_m[2],
            est.vel_enu_m_s,
            r_wb,
            est.omega_body_rad_s,
            cg,
            est.fin_deflection_rad,
            est.fin_extension,
            *forecast_atmo,
            *forecast_wind,
            est.time_s,
            force_params,
            1.0,
            false,
            {0.0, 0.0, 0.0},
            {0.0, 0.0, 0.0}
        );
        const Vec3 aero_f = v3_add(ba.f_world_n, fa.f_world_n);
        const Vec3 tau_aero_b_now = v3_add(ba.tau_body_nm, fa.tau_body_nm);
        const double lever_trim = std::max(cg - vehicle.nozzle_station_m, 1.0);
        const double max_gim_rad = deg2rad(vehicle.gimbal_limit_deg);
        const Vec3 a_cor = coriolis_at(est.pos_enu_m[2], est.vel_enu_m_s);

        const Vec3 zb_w{r_wb[2], r_wb[5], r_wb[8]};
        const Vec3 om_w = m3_mul_v3(r_wb, est.omega_body_rad_s);
        const double tilt_x = std::atan2(zb_w[0], std::max(zb_w[2], 0.1));
        const double tilt_y = std::atan2(zb_w[1], std::max(zb_w[2], 0.1));
        const double rate_tx = om_w[1];
        const double rate_ty = -om_w[0];

        const double a_avg_b = a_lo + 0.5 * (a_hi - a_lo) * std::min(h_vref / h_shape, 1.0);
        bool vertical_body = false;
        bool in_hover_capture = false;
        bool asds_vh_hold = false;
        Vec2 vb_dir_xy{0.0, 0.0};
        MpcRefSample mpc_ref{};
        Vec2 p_lead_mpc{est.pos_enu_m[0], est.pos_enu_m[1]};
        Vec2 v_lead_mpc{est.vel_enu_m_s[0], est.vel_enu_m_s[1]};
        double r_xy_now = std::hypot(p_rel_xy[0], p_rel_xy[1]);

        double az_net = 0.0;
        double a_t_sm = 0.0;
        Vec2 a_xy_cmd{0.0, 0.0};
        double max_tilt = 0.0;

        if (!landing_single_engine) {
            const double v_sw = std::min(v_sw_lim, v_stage_b_cap);
            const double t_go =
                std::max(0.0, (vz_down - v_sw) / 28.0) +
                std::max(1.0, (v_sw - v_td) / std::max(a_avg_b, 1.5));
            const double k2 = (a_hi - a_lo) / h_shape;
            double h_sw = 0.0;
            if (v_sw <= v_top_b) {
                const double rhs_sw = std::max(0.0, v_sw * v_sw - v_td * v_td);
                h_sw = (-a_lo + std::sqrt(a_lo * a_lo + k2 * rhs_sw)) / std::max(k2, 1e-6);
            } else {
                h_sw = h_shape + (v_sw * v_sw - v_top_b * v_top_b) / (2.0 * std::max(a_hi, 1.0));
            }
            const double dh = std::max(h - h_sw, 25.0);
            const double az3_lim =
                (vehicle.use_v50_full_thermo_tvc && (!asds_mode_active_)) ? (3.05 * kG0)
                                                                          : (2.85 * kG0);
            az_net = clamp_val(
                (vz_down * vz_down - v_sw * v_sw) / (2.0 * dh), t_min / mass - g_loc, az3_lim
            );
            a_t_sm = clamp_val(az_net + g_loc, t_min / mass, t_max / mass);
            double w_hw_env_3 = 0.0;
            if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) && active_engines == 3 &&
                forecast_wind != nullptr) {
                const Vec3 w_fc0_3 = forecast_wind->at(10.0, est.time_s);
                const Vec3 w_fc10_3 = forecast_wind->at(10'000.0, est.time_s);
                const double w_fc0_3_mag = std::hypot(w_fc0_3[0], w_fc0_3[1]);
                const double w_fc10_3_mag = std::hypot(w_fc10_3[0], w_fc10_3[1]);
                w_hw_env_3 = std::max(
                    smoothstep((w_fc0_3_mag - 11.1) / 1.2),
                    smoothstep((w_fc10_3_mag - 21.6) / 0.75) *
                        smoothstep((w_fc0_3_mag - 6.0) / 1.5)
                );
            }
            const double r_stop_3 =
                std::hypot(p_rel_xy[0] + 5.0 * v_rel_xy[0], p_rel_xy[1] + 5.0 * v_rel_xy[1]);
            if (is_abort) {
                a_xy_cmd = {-0.45 * est.vel_enu_m_s[0], -0.45 * est.vel_enu_m_s[1]};
            } else {
                const auto [p_lead, v_lead] = predict_zero_tilt_state_3d(
                    p_rel_xy,
                    v_rel_xy,
                    {tilt_x, tilt_y},
                    {rate_tx, rate_ty},
                    a_t_sm,
                    deg2rad(2.8),
                    2.4
                );
                const double el_lb_3 =
                    est.time_s - (has_landing_started ? landing_started_s : est.time_s);
                const double w_v82_3eng =
                    (gnc_v2.use_v82_zerohover_glide && active_engines == 3)
                        ? std::max(
                              smoothstep((r_xy_now - (asds_mode_active_ ? 145.0 : 110.0)) / 30.0) *
                                  smoothstep((el_lb_3 - 0.75) / 0.45),
                              w_hw_env_3 * smoothstep((r_stop_3 - 55.0) / 35.0) *
                                  smoothstep((el_lb_3 - 0.55) / 0.40)
                          )
                        : 0.0;
                const double t_align_base = asds_mode_active_
                                                ? clamp_val(t_go - 6.0, 4.5, 11.5)
                                                : std::max(3.2, t_go - 2.8);
                const double t_align =
                    (1.0 - w_v82_3eng) * t_align_base +
                    w_v82_3eng * clamp_val(t_align_base, 4.5, 6.8);
                a_xy_cmd = {
                    -6.5 * p_lead[0] / (t_align * t_align) - 5.5 * v_lead[0] / t_align,
                    -6.5 * p_lead[1] / (t_align * t_align) - 5.5 * v_lead[1] / t_align,
                };
            }
            const double r_lim_3_eff = std::max(r_xy_now, w_hw_env_3 * r_stop_3);
            const double a_xy_lim_3 =
                (vehicle.use_v50_full_thermo_tvc && active_engines == 2)
                    ? 2.5
                    : (gnc_v2.use_v82_zerohover_glide
                           ? (7.5 +
                              4.5 * smoothstep((r_lim_3_eff - (asds_mode_active_ ? 145.0 : 110.0)) /
                                               35.0))
                           : 7.5);
            const double a_xy_mag = std::hypot(a_xy_cmd[0], a_xy_cmd[1]);
            if (a_xy_mag > a_xy_lim_3) {
                a_xy_cmd[0] *= a_xy_lim_3 / a_xy_mag;
                a_xy_cmd[1] *= a_xy_lim_3 / a_xy_mag;
            }
            max_tilt = deg2rad(
                (vehicle.use_v50_full_thermo_tvc && active_engines == 2)
                    ? 6.0
                    : s.landing_divert_max_tilt_deg
            );
        } else {
            if (h_vref > 70.0) {
                lb_v_mono_cap_ = 1e9;
                lb_h_mono_ref_ = 0.0;
                hc_rescue_latched_ = false;
            }
            const double a_ff = a_ff_2z;
            double v_ref_b = v_stage_b_cap;
            double a_ff_b = a_ff;
            if ((!gnc_v2.use_v82_zerohover_glide) && vehicle.use_v50_full_thermo_tvc &&
                (!is_abort) && (!hc_rescue_latched_) &&
                h_vref <= 52.0 && h_vref > 1.0 && lb_v_mono_cap_ < 1e8 && lb_h_mono_ref_ > 1.0) {
                const double v_td_m = asds_mode_active_ ? std::max(v_td, 0.80) : v_td;
                const double a_mono_min = asds_mode_active_ ? 0.35 : 0.22;
                const double a_mono = std::max(
                    a_mono_min,
                    (lb_v_mono_cap_ * lb_v_mono_cap_ - v_td_m * v_td_m) /
                        std::max(2.0 * lb_h_mono_ref_, 1.0)
                );
                const double v_mono_now =
                    std::sqrt(v_td_m * v_td_m + 2.0 * a_mono * std::max(h_vref, 0.0));
                if (v_mono_now < v_ref_b) {
                    const double w_mc_rel =
                        smoothstep((w_crisp - 0.65) / 0.25) * smoothstep((h_vref - 14.0) / 8.0);
                    const double v_rel_b = std::min(v_ref_b, v_mono_now + 0.22);
                    v_ref_b = (1.0 - w_mc_rel) * v_mono_now + w_mc_rel * v_rel_b;
                    a_ff_b = (1.0 - w_mc_rel) * a_mono + w_mc_rel * a_ff_b;
                }
            }
            if ((!gnc_v2.use_v82_zerohover_glide) && vehicle.use_v50_full_thermo_tvc &&
                asds_mode_active_ && hc_rescue_latched_ && (!is_abort)) {
                const double a_resc = std::min(a_lo_safe, 0.40);
                const double v_resc =
                    std::sqrt(v_td * v_td + 2.0 * a_resc * std::max(h_vref, 0.0));
                if (v_resc < v_ref_b) {
                    v_ref_b = v_resc;
                    a_ff_b = a_resc;
                }
            }
            if (vz_down <= 0.78 * v_td) {
                az_net = -3.5;
            } else {
                const double k_v = (vz_down > v_ref_b)
                                       ? (h <= 15.0 ? 2.7 : 2.1)
                                       : (h > 15.0 ? 1.8 : 1.45);
                az_net = a_ff_b + k_v * (vz_down - v_ref_b);
            }
            az_net = clamp_val(az_net, -3.5, a_max_1_net);
            if (w_crisp > 0.35 && h_vref > 6.0 && vz_down < v_ref_b &&
                (asds_mode_active_ || vz_down > 1.8)) {
                const double w_vz_fl =
                    asds_mode_active_ ? 1.0 : smoothstep((vz_down - 1.8) / 1.2);
                az_net = std::max(az_net, 0.45 * w_vz_fl);
            }

            double w_hold = 0.0;
            const double t_min_eff_ratio =
                (t_min_1 + mass * std::max(0.0, land_bz_smooth_)) / std::max(mass * g_loc, 1.0);
            const double vz_hc_lim =
                vehicle.use_v50_full_thermo_tvc
                    ? (has_hc_started_ ? (asds_mode_active_ ? 1.15 : 1.25) : 0.35)
                    : 0.35;
            const double h_hc_min_gate =
                (gnc_v2.use_v70_ground_vortex_ff && (hc_rescue_latched_ || r_xy_now > 1.75))
                    ? 5.5
                    : (((!asds_mode_active_) && vehicle.use_v50_full_thermo_tvc) ? 8.0 : 12.0);
            const double hc_prop_min_kg =
                gnc_v2.use_v70_ground_vortex_ff ? 1'350.0 : 1'850.0;
            if ((!gnc_v2.use_v82_zerohover_glide) && gnc_v2.use_block2_margin_hardening &&
                (!is_abort) && (!in_vertical_body) &&
                (t_min_eff_ratio < 0.935) && (est.main_propellant_kg > hc_prop_min_kg) &&
                (est.vel_enu_m_s[2] < vz_hc_lim) && (h_vref > h_hc_min_gate && h_vref < 100.0)) {
                const double r_xy_h = std::hypot(p_rel_xy[0], p_rel_xy[1]);
                const double v_xy_h = std::hypot(v_rel_xy[0], v_rel_xy[1]);
                const double r_stop_h = std::hypot(
                    p_rel_xy[0] + 2.5 * v_rel_xy[0], p_rel_xy[1] + 2.5 * v_rel_xy[1]
                );
                const double tilt_h_deg = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
                double tilt_h_eff_deg = tilt_h_deg;
                if (gnc_v2.use_v70_ground_vortex_ff) {
                    const double a_t_hc = std::max(g_loc, 5.0);
                    const double wt_hc_lim = deg2rad(3.5);
                    const double wt_hc_x = clamp_val(
                        -(aero_f[0] / mass + land_bxy_smooth_[0] + a_cor[0]) / a_t_hc,
                        -wt_hc_lim,
                        wt_hc_lim
                    );
                    const double wt_hc_y = clamp_val(
                        -(aero_f[1] / mass + land_bxy_smooth_[1] + a_cor[1]) / a_t_hc,
                        -wt_hc_lim,
                        wt_hc_lim
                    );
                    tilt_h_eff_deg = rad2deg(std::hypot(tilt_x - wt_hc_x, tilt_y - wt_hc_y));
                }
                const double align_err_h = std::max({r_xy_h, r_stop_h, 3.0 * v_xy_h});
                const double w_fuel_h =
                    smoothstep((est.main_propellant_kg - hc_prop_min_kg) / 350.0) *
                    (1.0 - smoothstep((t_min_eff_ratio - 0.895) / 0.040));
                double w_alt_h = 0.0;
                double w_err_h = 0.0;
                if (vehicle.use_v43_hoverslam_sep) {
                    const double h_hc_top =
                        asds_mode_active_ ? (44.0 + 21.0 * wd) : (34.0 + 31.0 * wd);
                    const double h_hc_span =
                        asds_mode_active_ ? (16.0 + 19.0 * wd) : (10.0 + 25.0 * wd);
                    const double err_hc_thr =
                        asds_mode_active_
                            ? (vehicle.use_v50_full_thermo_tvc ? (1.55 - 0.70 * wd)
                                                               : (2.20 - 1.35 * wd))
                            : (vehicle.use_v50_full_thermo_tvc ? (1.40 - 0.55 * wd)
                                                               : (3.20 - 2.35 * wd));
                    const double tl_hc_thr =
                        asds_mode_active_ ? (3.20 - 1.40 * wd) : (4.20 - 2.40 * wd);
                    const bool low_resc_hc =
                        gnc_v2.use_v70_ground_vortex_ff && (hc_rescue_latched_ || r_xy_h > 1.75);
                    const double h_lo_hc =
                        low_resc_hc
                            ? 5.5
                            : (((!asds_mode_active_) && vehicle.use_v50_full_thermo_tvc)
                                   ? (12.0 - 3.5 * smoothstep((r_xy_h - 1.75) / 0.65))
                                   : 12.0);
                    const double h_lo_span = low_resc_hc ? 2.5 : 6.0;
                    w_alt_h = smoothstep((h_vref - h_lo_hc) / h_lo_span) *
                              (1.0 - smoothstep((h_vref - h_hc_top) / h_hc_span));
                    w_err_h = std::max(
                        smoothstep((align_err_h - err_hc_thr) / 1.45),
                        smoothstep((tilt_h_eff_deg - tl_hc_thr) / 1.8)
                    );
                } else {
                    w_alt_h = smoothstep((h_vref - 12.0) / 6.0) *
                              (1.0 - smoothstep((h_vref - 65.0) / 35.0));
                    w_err_h = std::max(
                        smoothstep((align_err_h - 0.85) / 1.45),
                        smoothstep((tilt_h_eff_deg - 1.8) / 1.8)
                    );
                }
                w_hold = w_fuel_h * w_alt_h * w_err_h;
                if (w_hold > 1e-4) {
                    const double v_down_floor =
                        0.75 * smoothstep((t_min_eff_ratio - 0.880) / 0.045);
                    double v_hold_down = 0.0;
                    double v_hold_legacy = 0.0;
                    const double climb_lim_hc =
                        gnc_v2.use_v70_ground_vortex_ff ? -2.0 : -0.8;
                    if (vehicle.use_v43_hoverslam_sep &&
                        (vehicle.use_v50_full_thermo_tvc || (!asds_mode_active_)) &&
                        h_vref < 23.0) {
                        v_hold_legacy = std::max(
                            climb_lim_hc + v_down_floor,
                            std::min(v_stage_b_cap, 0.28 * (h_vref - 23.0))
                        );
                    } else {
                        v_hold_legacy = std::max(
                            -0.8 + v_down_floor,
                            std::min(v_stage_b_cap, std::max(v_down_floor, 0.28 * (h_vref - 25.0)))
                        );
                    }
                    if (vehicle.use_v50_full_thermo_tvc) {
                        const double r_cap_h = std::max(r_xy_h, r_stop_h);
                        const double w_crisp_hc =
                            w_crisp *
                            (1.0 - smoothstep((r_cap_h - 1.60) / 0.50)) *
                            (1.0 - smoothstep((v_xy_h - 0.88) / 0.40)) *
                            (1.0 - smoothstep((tilt_h_eff_deg - 1.8) / 1.1));
                        const double v_hc_lo =
                            asds_mode_active_ ? (vehicle.use_v60_core_physics ? 2.75 : 3.5) : 3.8;
                        const double v_hc_hi = asds_mode_active_ ? 5.8 : 7.8;
                        const double v_hc_base = (1.0 - w_crisp_hc) * v_hc_lo + w_crisp_hc * v_hc_hi;
                        const double v_hc_slp = (1.0 - w_crisp_hc) * 0.14 + w_crisp_hc * 0.22;
                        const double v_hold_cont = std::min(
                            v_ref_b,
                            std::max(v_down_floor, v_hc_base + v_hc_slp * std::max(0.0, h_vref - 18.0))
                        );
                        const double h_latch_top =
                            asds_mode_active_
                                ? (gnc_v2.use_v70_ground_vortex_ff ? 52.0 : 43.0)
                                : 35.0;
                        const double r_latch_c =
                            asds_mode_active_ ? (vehicle.use_v60_core_physics ? 4.6 : 3.4) : 4.3;
                        const double tl_latch_c = asds_mode_active_ ? 4.4 : 4.7;
                        const bool benign_pass_asds =
                            asds_mode_active_ && h_vref > 30.0 && tilt_h_eff_deg < 3.0 &&
                            (r_xy_h < 1.3 || (vehicle.use_v60_core_physics && r_stop_h < 2.6));
                        if (w_hold > 0.20 && h_vref <= h_latch_top && (!benign_pass_asds) &&
                            (r_cap_h > r_latch_c || tilt_h_eff_deg > tl_latch_c)) {
                            hc_rescue_latched_ = true;
                        }
                        const double h_low_c =
                            vehicle.use_v60_core_physics ? 15.5 : (asds_mode_active_ ? 22.5 : 21.0);
                        const double err_low_c =
                            asds_mode_active_ ? (vehicle.use_v60_core_physics ? 2.80 : 1.75)
                                              : (vehicle.use_v60_core_physics ? 2.40 : 1.80);
                        const double w_r_h = smoothstep(
                            (r_cap_h - (asds_mode_active_ && vehicle.use_v60_core_physics ? 4.8 : 4.2)) /
                            2.2
                        );
                        const double w_low_h =
                            smoothstep((h_low_c - h_vref) / 4.0) *
                            smoothstep((align_err_h - err_low_c) / 1.5);
                        const double w_tl_h = smoothstep((tilt_h_eff_deg - 4.6) / 2.0);
                        double w_rescue =
                            hc_rescue_latched_ ? 1.0 : std::max({w_r_h, w_low_h, w_tl_h});
                        if (gnc_v2.use_v70_ground_vortex_ff && hc_rescue_latched_) {
                            const double w_hc_settled =
                                (1.0 - smoothstep((r_cap_h - 1.15) / 0.45)) *
                                (1.0 - smoothstep((v_xy_h - 0.35) / 0.25)) *
                                (1.0 - smoothstep((tilt_h_eff_deg - 1.4) / 0.8));
                            w_rescue = 1.0 - w_hc_settled;
                        }
                        v_hold_down = (1.0 - w_rescue) * v_hold_cont + w_rescue * v_hold_legacy;
                        if (hc_rescue_latched_ || w_rescue > 0.60) {
                            lb_v_mono_cap_ = 1e9;
                            lb_h_mono_ref_ = 0.0;
                        } else if (w_hold > (asds_mode_active_ ? 0.16 : 0.12) &&
                                   w_rescue < 0.45 && vz_down >= 2.2) {
                            lb_v_mono_cap_ = std::max(2.2, std::min(v_hold_down, vz_down));
                            lb_h_mono_ref_ = std::max(h_vref, 6.0);
                        }
                    } else {
                        v_hold_down = v_hold_legacy;
                    }
                    const double vz_hold_des = -v_hold_down;
                    const double k_az_hold =
                        (gnc_v2.use_v70_ground_vortex_ff && hc_rescue_latched_) ? 1.75 : 1.25;
                    const double az_hold =
                        clamp_val(k_az_hold * (vz_hold_des - est.vel_enu_m_s[2]), -2.5, a_max_1_net);
                    az_net = (1.0 - w_hold) * az_net + w_hold * az_hold;
                    in_hover_capture = (w_hold > 0.20) && (h_vref <= 65.0);
                }
            }
            if (in_hover_capture && (!has_hc_started_)) {
                has_hc_started_ = true;
                hc_started_s_ = est.time_s;
            } else if (!in_hover_capture) {
                has_hc_started_ = false;
            }

            a_t_sm = clamp_val(
                (in_hover_capture ? az_net : a_ff_b) + g_loc - aero_f[2] / mass,
                t_min / mass,
                t_max / mass
            );

            const bool allow_online_mpc =
                (gnc_v2.use_online_mpc || gnc_v2.use_native_cpp_mpc) &&
                (gnc_v2.rl_mode != abi::RlModeId::PureRl);
            const double mpc_gate_h_min =
                gnc_v2.use_v82_zerohover_glide
                    ? ((asds_mode_active_ &&
                        !(vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0))
                           ? 10.5
                           : 8.5)
                    : 12.0;
            if (allow_online_mpc && mpc_solver != nullptr && (!in_vertical_body) &&
                (!in_hover_capture) && (!is_abort) && h_vref > mpc_gate_h_min) {
                const double v_xy_lead_now = std::hypot(v_rel_xy[0], v_rel_xy[1]);
                const double lead_floor =
                    (gnc_v2.use_block2_margin_hardening || gnc_v2.use_v82_zerohover_glide)
                        ? (0.65 + 0.35 * smoothstep((v_xy_lead_now - 3.5) / 4.5))
                        : 0.65;
                double tau_lead_mpc =
                    (gnc_v2.use_structural_filter ? 2.15 : 0.55) *
                    clamp_val((h_vref - 20.0) / 60.0, lead_floor, 1.0);
                const double z_tgt_v82 = 0.0;
                const double v_tgt_v82 = v_td;
                if (gnc_v2.use_v82_zerohover_glide) {
                    const double t_go_lead_v82 =
                        2.0 * std::max(h_vref, 1.0) / std::max(vz_down + v_td, 1.0);
                    tau_lead_mpc = std::min(tau_lead_mpc, 0.55 * t_go_lead_v82);
                    if (asds_mode_active_) {
                        const double r_xy_lead_now = std::hypot(p_rel_xy[0], p_rel_xy[1]);
                        const double w_near_lead = 1.0 - smoothstep((r_xy_lead_now - 7.5) / 6.5);
                        const double tau_near_lim =
                            0.85 + 1.30 * smoothstep((h_vref - 15.0) / 18.0);
                        const double tau_asds_cap =
                            (1.0 - w_near_lead) * tau_lead_mpc + w_near_lead * tau_near_lim;
                        tau_lead_mpc = std::min(tau_lead_mpc, tau_asds_cap);
                    } else if (vehicle.rcs_proportional_mode && forecast_wind != nullptr) {
                        // v9.0 high-wind RTLS: Cap near-pad MPC lead time (matching ASDS 0.85s
                        // parity) only inside the high-wind envelope so crossflow wind at
                        // h=15..35m does not hallucinate pad arrival, while keeping calm/shear
                        // RTLS phase lead untouched.
                        const Vec3 w_fc0_ld = forecast_wind->at(10.0, est.time_s);
                        const Vec3 w_fc10_ld = forecast_wind->at(10'000.0, est.time_s);
                        const double w_fc0_ld_mag = std::hypot(w_fc0_ld[0], w_fc0_ld[1]);
                        const double w_fc10_ld_mag = std::hypot(w_fc10_ld[0], w_fc10_ld[1]);
                        const double w_hw_env_ld = std::max(
                            smoothstep((w_fc0_ld_mag - 11.1) / 1.2),
                            smoothstep((w_fc10_ld_mag - 21.6) / 0.75) *
                                smoothstep((w_fc0_ld_mag - 6.0) / 1.5)
                        );
                        if (w_hw_env_ld > 1e-6) {
                            const double r_xy_lead_now = std::hypot(p_rel_xy[0], p_rel_xy[1]);
                            const double w_near_lead =
                                w_hw_env_ld * (1.0 - smoothstep((r_xy_lead_now - 7.5) / 6.5));
                            const double tau_near_lim =
                                0.78 + 1.37 * smoothstep((h_vref - 18.0) / 26.0);
                            const double tau_rtls_cap =
                                (1.0 - w_near_lead) * tau_lead_mpc + w_near_lead * tau_near_lim;
                            tau_lead_mpc = std::min(tau_lead_mpc, tau_rtls_cap);
                        }
                    }
                }
                const double dt_mid = std::min(0.70, 0.40 * tau_lead_mpc);
                const double tx_mid =
                    clamp_val(tilt_x + rate_tx * dt_mid, -deg2rad(20.0), deg2rad(20.0));
                const double ty_mid =
                    clamp_val(tilt_y + rate_ty * dt_mid, -deg2rad(20.0), deg2rad(20.0));
                const Vec2 a_now_xy{
                    a_t_sm * std::sin(tx_mid) + aero_f[0] / mass + land_bxy_smooth_[0] + a_cor[0],
                    a_t_sm * std::sin(ty_mid) + aero_f[1] / mass + land_bxy_smooth_[1] + a_cor[1],
                };
                p_lead_mpc = {
                    est.pos_enu_m[0] + est.vel_enu_m_s[0] * tau_lead_mpc +
                        0.5 * a_now_xy[0] * tau_lead_mpc * tau_lead_mpc,
                    est.pos_enu_m[1] + est.vel_enu_m_s[1] * tau_lead_mpc +
                        0.5 * a_now_xy[1] * tau_lead_mpc * tau_lead_mpc,
                };
                v_lead_mpc = {
                    est.vel_enu_m_s[0] + a_now_xy[0] * tau_lead_mpc,
                    est.vel_enu_m_s[1] + a_now_xy[1] * tau_lead_mpc,
                };
                const double v_xy_pre = std::hypot(v_rel_xy[0], v_rel_xy[1]);
                const double r_stop_pre = std::hypot(
                    p_rel_xy[0] + 2.0 * v_rel_xy[0], p_rel_xy[1] + 2.0 * v_rel_xy[1]
                );
                double mpc_min_h = 22.0;
                if (gnc_v2.use_v82_zerohover_glide) {
                    // v8.2: Continuous 5 Hz Bellman ADMM MPC down to h = 14.0 m (9.0 m on extreme tail)
                    const double r_vb_gate = asds_mode_active_ ? 3.6 : 3.2;
                    const double v_vb_gate = asds_mode_active_ ? 3.0 : 2.2;
                    const double h_vb_lim_v82 =
                        14.0 - 5.0 * std::max(
                                         smoothstep((r_xy_now - r_vb_gate) / 2.2),
                                         smoothstep((v_xy_pre - v_vb_gate) / 1.8)
                                     ) -
                        (asds_mode_active_ ? (2.0 * smoothstep((v_xy_pre - 4.0) / 1.5)) : 0.0);
                    mpc_min_h = h_vb_lim_v82;
                    if (h_vref <= h_vb_lim_v82) {
                        mpc_terminal_latched_ = true;
                    }
                } else if (vehicle.use_v50_full_thermo_tvc) {
                    const double h_lat_v5 = asds_mode_active_ ? 22.0 : 18.0;
                    const double r_lat_v5 = asds_mode_active_ ? 0.85 : 0.95;
                    const double v_lat_v5 = asds_mode_active_ ? 0.58 : 0.75;
                    const double rs_lat_v5 = asds_mode_active_ ? 1.05 : 1.15;
                    const bool tilt_ok_lat =
                        asds_mode_active_ ||
                        (rad2deg(coords::tilt_angle_rad(est.quat_wxyz)) < 2.45);
                    if ((h_vref <= h_lat_v5 && tilt_ok_lat && r_xy_now < r_lat_v5 &&
                         v_xy_pre < v_lat_v5 && r_stop_pre < rs_lat_v5) ||
                        h_vref <= 11.5) {
                        mpc_terminal_latched_ = true;
                    }
                    mpc_min_h = 11.5;
                } else if (gnc_v2.use_block2_margin_hardening) {
                    if ((h_vref <= 40.0 && r_xy_now < 1.30 && v_xy_pre < 1.1 && r_stop_pre < 1.55) ||
                        (h_vref <= 22.0 && r_xy_now < 1.50 && v_xy_pre < 1.1) || h_vref <= 11.5) {
                        mpc_terminal_latched_ = true;
                    }
                    mpc_min_h = 11.5;
                } else {
                    if ((h_vref <= 40.0 && r_xy_now < 4.0) || h_vref <= 22.0) {
                        mpc_terminal_latched_ = true;
                    }
                }
                const double mpc_replan_dt =
                    gnc_v2.use_native_cpp_mpc
                        ? 0.20
                        : (vehicle.use_v50_full_thermo_tvc ? ((h_vref > 120.0) ? 0.20 : 0.50)
                                                           : kMpcReplanPeriodS);
                if (h_vref > mpc_min_h && (!mpc_terminal_latched_) &&
                    est.time_s >= mpc_last_solve_time_s + mpc_replan_dt - 1e-9) {
                    const Vec3 a_aero_est{
                        aero_f[0] / mass + land_bxy_smooth_[0],
                        aero_f[1] / mass + land_bxy_smooth_[1],
                        aero_f[2] / mass + land_bz_smooth_,
                    };
                    const double z_tgt_mpc =
                        gnc_v2.use_v82_zerohover_glide
                            ? z_tgt_v82
                            : (gnc_v2.use_block2_margin_hardening
                                   ? ((h_vref > 40.0) ? 24.0 : std::max(8.0, h_vref - 14.0))
                                   : ((h_vref > 42.0) ? 30.0 : std::max(14.0, h_vref - 12.0)));
                    double v_tgt_raw = 0.0;
                    if (gnc_v2.use_v82_zerohover_glide) {
                        v_tgt_raw = v_tgt_v82;
                    } else if (use_v51_hiwind_rtls) {
                        v_tgt_raw = std::sqrt(
                            v_td * v_td + 2.0 * a_lo_v51 * z_tgt_mpc +
                            ((a_hi_v51 - a_lo_v51) / h_shape_v51) * z_tgt_mpc * z_tgt_mpc
                        );
                    } else {
                        double v_tgt_sq_m = 0.0;
                        if (z_tgt_mpc <= h_flare) {
                            const double k1_m = (a_mid - a_lo) / std::max(h_flare, 1e-6);
                            v_tgt_sq_m = v_td * v_td + 2.0 * a_lo * z_tgt_mpc +
                                         k1_m * z_tgt_mpc * z_tgt_mpc;
                        } else if (z_tgt_mpc <= h_shape) {
                            const double dh_m = z_tgt_mpc - h_flare;
                            const double k2_m =
                                (a_hi - a_mid) / std::max(h_shape - h_flare, 1e-6);
                            v_tgt_sq_m = v_fl_sq_b + 2.0 * a_mid * dh_m + k2_m * dh_m * dh_m;
                        } else {
                            v_tgt_sq_m = v_top_sq_b + 2.0 * a_hi * (z_tgt_mpc - h_shape);
                        }
                        v_tgt_raw = std::sqrt(std::max(v_td * v_td, v_tgt_sq_m));
                    }
                    const double v_tgt_mpc = std::min(v_tgt_raw, std::max(2.5, vz_down + 1.0));
                    const double t_max_mpc =
                        gnc_v2.use_v82_zerohover_glide
                            ? t_max_1
                            : std::max(
                                  t_min_1 + 25'000.0,
                                  std::min(t_max_1, mass * (g_loc + a_hi + 1.0))
                              );

                    abi::MpcRequestCpp req{};
                    req.time_s = est.time_s;
                    req.pos0_enu_m = {
                        p_lead_mpc[0], p_lead_mpc[1], asds_mode_active_ ? (h_vref + p_d[2]) : h_vref
                    };
                    req.vel0_enu_m_s = {
                        v_lead_mpc[0],
                        v_lead_mpc[1],
                        std::min(est.vel_enu_m_s[2], -0.5),
                    };
                    req.mass0_kg = mass;
                    req.dry_mass_kg = vehicle.booster_dry_mass_kg();
                    const double asds_tmin_pad =
                        gnc_v2.use_block2_margin_hardening
                            ? (1.05 * (1.0 - smoothstep((r_xy_now - 15.0) / 30.0)))
                            : 1.05;
                    req.t_min_n =
                        (asds_mode_active_ && (!gnc_v2.use_v82_zerohover_glide))
                            ? std::min(
                                  t_max_mpc - 15'000.0,
                                  std::max(t_min_1, mass * (g_loc + asds_tmin_pad))
                              )
                            : t_min_1;
                    req.t_max_n = t_max_mpc;
                    req.isp_eff_s = vehicle.sea_level_isp_s;
                    req.gravity_m_s2 = g_loc;
                    req.v_touchdown_m_s = v_tgt_mpc;
                    req.a_aero_now_enu_m_s2 = a_aero_est;
                    req.ground_effect_coeff = gnc_v2.use_ground_effect_feedforward
                                                  ? gnc_v2.ground_effect_nominal_coeff
                                                  : 0.0;
                    req.z_target_m = z_tgt_mpc;
                    if (asds_mode_active_) {
                        const double t_kin_m =
                            2.0 * std::max(h_vref - z_tgt_mpc, 1.0) /
                            (std::max(-est.vel_enu_m_s[2], 0.5) + std::max(v_tgt_mpc, 0.2));
                        const double t_vb_est =
                            2.0 * z_tgt_mpc / (std::max(v_tgt_mpc, 0.5) + v_td);
                        if (gnc_v2.use_v82_zerohover_glide) {
                            const double sync_sc =
                                smoothstep((h_vref - 25.0) / 60.0) *
                                (1.0 - 0.20 * smoothstep((h_vref - 350.0) / 100.0));
                            const double a_wind_lat_m = std::hypot(a_aero_est[0], a_aero_est[1]);
                            const double w_wind_asds =
                                smoothstep((a_wind_lat_m - 0.65) / 0.55) *
                                (1.0 - smoothstep((h_vref - 140.0) / 80.0));
                            const double w_far_asds = std::max({
                                smoothstep((r_xy_now - 90.0) / 40.0),
                                smoothstep((r_xy_now / std::max(h_vref, 30.0) - 0.28) / 0.18),
                                w_wind_asds,
                            });
                            const double el_lb_now =
                                has_landing_started
                                    ? std::max(0.0, est.time_s - landing_started_s)
                                    : 0.0;
                            const double v_in_tf_asds =
                                (r_xy_now > 1e-3)
                                    ? (-(p_rel_xy[0] * v_rel_xy[0] + p_rel_xy[1] * v_rel_xy[1]) /
                                       r_xy_now)
                                    : 0.0;
                            const double a_out_tf_asds =
                                (r_xy_now > 1e-3)
                                    ? ((p_rel_xy[0] * a_aero_est[0] +
                                        p_rel_xy[1] * a_aero_est[1]) /
                                       r_xy_now)
                                    : 0.0;
                            const double v_in_eff_tf = std::max(
                                0.0, v_in_tf_asds - 0.40 * std::max(0.0, a_out_tf_asds) * t_kin_m
                            );
                            const double d_def_tf_asds = r_xy_now - 0.50 * v_in_eff_tf * t_kin_m;
                            const double w_off_tf_asds =
                                smoothstep((r_xy_now - 4.2) / 2.8) *
                                smoothstep((d_def_tf_asds - 1.5) / 2.5) *
                                smoothstep((h_vref - 14.0) / 14.0) *
                                (1.0 - smoothstep((h_vref - 75.0) / 25.0)) *
                                smoothstep((vz_down - 3.2) / 1.8);
                            const double t_lb_proj =
                                el_lb_now +
                                (1.14 + 0.21 * w_far_asds + 0.24 * w_off_tf_asds) * t_kin_m +
                                t_vb_est;
                            const double w_lb_cap = smoothstep((t_lb_proj - 32.6) / 1.4);
                            const double k_nom_asds =
                                (1.14 + 0.21 * w_far_asds * smoothstep((h_vref - 28.0) / 32.0) +
                                 0.24 * w_off_tf_asds) *
                                (1.0 - 0.14 * w_lb_cap);
                            const double pos_sc_v82 =
                                std::max(sync_sc, smoothstep((h_vref - 14.0) / 22.0));
                            constexpr std::array<double, 9> kOffsetsV82 = {
                                -2.0, -1.0, -0.5, 0.0, 0.5, 1.25, 2.25, 3.5, 5.2
                            };
                            Vec2 dp_res_xy{0.0, 0.0};
                            if (gnc_v2.use_v70_ground_vortex_ff && has_last_deck_om_) {
                                const double dt_dp_age = std::max(0.0, est.time_s - last_deck_om_t_s_);
                                if (dt_dp_age < 1.5) {
                                    const DeckPredictionCpp dm_dp =
                                        current_deck_pred(last_deck_om_t_s_);
                                    const double w_dp_r = std::exp(-dt_dp_age / 0.85);
                                    dp_res_xy = {
                                        w_dp_r * (last_deck_pos_enu_[0] - dm_dp.pos_enu_m[0]),
                                        w_dp_r * (last_deck_pos_enu_[1] - dm_dp.pos_enu_m[1]),
                                    };
                                }
                            }
                            req.moving_deck = true;
                            req.n_deck_probes = 9;
                            req.wave_sync_weight = gnc_v2.asds_wave_sync_weight * sync_sc;
                            for (std::size_t pi = 0; pi < 9; ++pi) {
                                const double sc_pi =
                                    (kOffsetsV82[pi] > 0.0) ? pos_sc_v82 : sync_sc;
                                double tf_c = std::max(
                                    1.0, k_nom_asds * t_kin_m + sc_pi * kOffsetsV82[pi]
                                );
                                if (el_lb_now > 16.0) {
                                    const double tf_budget =
                                        std::max(1.2, 33.2 - el_lb_now - t_vb_est);
                                    tf_c = std::min(
                                        tf_c,
                                        tf_budget + 0.35 * std::max(0.0, kOffsetsV82[pi])
                                    );
                                }
                                const DeckPredictionCpp pr_c =
                                    wave_predictor_.predict(est.time_s + tf_c + t_vb_est);
                                const double dp_dec = std::exp(-tf_c / 20.0);
                                req.probe_tfs_s[pi] = tf_c;
                                req.probe_deck_pos_enu[pi] = {
                                    pr_c.pos_enu_m[0] + dp_res_xy[0] * dp_dec,
                                    pr_c.pos_enu_m[1] + dp_res_xy[1] * dp_dec,
                                    pr_c.pos_enu_m[2],
                                };
                                req.probe_deck_vel_enu[pi] = pr_c.vel_enu_m_s;
                                req.probe_deck_normal_enu[pi] = pr_c.normal_enu;
                                req.probe_deck_omega_enu[pi] = pr_c.omega_world_rad_s;
                            }
                        } else {
                            const double sync_sc =
                                gnc_v2.use_v65_smooth_gnc
                                    ? (smoothstep((h_vref - 45.0) / 95.0) *
                                       (1.0 - 0.35 * smoothstep((h_vref - 360.0) / 120.0)))
                                    : smoothstep((h_vref - 65.0) / 110.0);
                            constexpr std::array<double, 5> kOffsetsLeg = {
                                -1.5, -0.75, 0.0, 0.75, 1.5
                            };
                            constexpr std::array<double, 5> kOffsetsV65 = {
                                -2.0, -1.0, 0.0, 1.0, 2.0
                            };
                            const auto& kOffsets =
                                gnc_v2.use_v65_smooth_gnc ? kOffsetsV65 : kOffsetsLeg;
                            req.moving_deck = true;
                            req.n_deck_probes = 5;
                            req.wave_sync_weight = gnc_v2.asds_wave_sync_weight * sync_sc;
                            for (std::size_t pi = 0; pi < 5; ++pi) {
                                const double tf_c =
                                    std::max(1.2, t_kin_m + sync_sc * kOffsets[pi]);
                                const DeckPredictionCpp pr_c =
                                    wave_predictor_.predict(est.time_s + tf_c + t_vb_est);
                                req.probe_tfs_s[pi] = tf_c;
                                req.probe_deck_pos_enu[pi] = pr_c.pos_enu_m;
                                req.probe_deck_vel_enu[pi] = pr_c.vel_enu_m_s;
                                req.probe_deck_normal_enu[pi] = pr_c.normal_enu;
                                req.probe_deck_omega_enu[pi] = pr_c.omega_world_rad_s;
                            }
                        }
                    }

                    double w_hw_env_req = 0.0;
                    if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                        forecast_wind != nullptr) {
                        const Vec3 w_fc0_req = forecast_wind->at(10.0, est.time_s);
                        const Vec3 w_fc10_req = forecast_wind->at(10'000.0, est.time_s);
                        const double w_fc0_req_mag = std::hypot(w_fc0_req[0], w_fc0_req[1]);
                        const double w_fc10_req_mag = std::hypot(w_fc10_req[0], w_fc10_req[1]);
                        w_hw_env_req = std::max(
                            smoothstep((w_fc0_req_mag - 11.1) / 1.2),
                            smoothstep((w_fc10_req_mag - 21.6) / 0.75) *
                                smoothstep((w_fc0_req_mag - 6.0) / 1.5)
                        );
                    }
                    req.high_wind_rtls =
                        (!asds_mode_active_) && (w_hw_env_req > 1e-6 || r_xy_now > 130.0);
                    req.v90_mode = vehicle.rcs_proportional_mode;
                    req.v100_mode = gnc_v2.use_v100_sota_gnc;
                    req.v110_mode = gnc_v2.use_v110_general_gnc;
                    if (gnc_v2.use_v100_sota_gnc ||
                        (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                         (!asds_mode_active_))) {
                        // Velocity-independent stationary near-ground wind accel (v_xy = 0, z = 15 m):
                        // eliminates horizontal-airspeed coupling inside ADMM wind-cone dynamics.
                        const auto ba_st = forces::compute_body_aero_3d(
                            15.0,
                            {0.0, 0.0, -6.0},
                            {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
                            {0.0, 0.0, 0.0},
                            cg,
                            *forecast_atmo,
                            *forecast_wind,
                            est.time_s,
                            force_params,
                            1.0,
                            false,
                            {0.0, 0.0, 0.0},
                            1.0,
                            0.0,
                            {0.0, 0.0, 0.0}
                        );
                        Vec3 fa_st_fw{0.0, 0.0, 0.0};
                        if (est.fin_extension >= 0.05) {
                            const auto fa_st = forces::compute_fins_aero_3d(
                                15.0,
                                {0.0, 0.0, -6.0},
                                {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
                                {0.0, 0.0, 0.0},
                                cg,
                                {0.0, 0.0, 0.0, 0.0},
                                est.fin_extension,
                                *forecast_atmo,
                                *forecast_wind,
                                est.time_s,
                                force_params,
                                1.0,
                                false,
                                {0.0, 0.0, 0.0},
                                {0.0, 0.0, 0.0}
                            );
                            fa_st_fw = fa_st.f_world_n;
                        }
                        req.a_wind_stat_xy_m_s2 = {
                            (ba_st.f_world_n[0] + fa_st_fw[0]) / mass + land_bxy_smooth_[0],
                            (ba_st.f_world_n[1] + fa_st_fw[1]) / mass + land_bxy_smooth_[1],
                        };
                    }
                    if (vehicle.rcs_proportional_mode && gnc_v2.use_v82_zerohover_glide &&
                        (!asds_mode_active_) && has_landing_started) {
                        const double el_lb_r = std::max(0.0, est.time_s - landing_started_s);
                        if (el_lb_r > 14.0) {
                            const double t_kin_r =
                                2.0 * std::max(h_vref - z_tgt_mpc, 1.0) /
                                (std::max(-est.vel_enu_m_s[2], 0.5) + std::max(v_tgt_mpc, 0.2));
                            const double bud_r =
                                (vehicle.ascent_slender_lift_slope > 0.0)
                                    ? std::max(1.12 * t_kin_r, 29.0 - el_lb_r)
                                    : std::max(1.8, 28.0 - el_lb_r);
                            req.rtls_tf_budget_s = std::max(1.8, bud_r);
                        }
                    }
                    const auto sol = mpc_solver->solve_online_mpc(req);
                    mpc_last_solve_time_s = est.time_s;
                    mpc_total_solves = sol.total_solves;
                    mpc_total_valid_solves = sol.total_valid_solves;
                    mpc_total_converged_solves = sol.total_converged_solves;
                    mpc_max_iterations = sol.max_iterations;
                    mpc_max_solve_ms = sol.max_solve_ms;
                    last_diag.last_step_mpc_solved = true;
                    if (sol.feasible) {
                        if (has_mpc_valid_sol) {
                            has_mpc_prev_sol_ = true;
                            mpc_prev_sol_ = mpc_last_valid_sol;
                            mpc_blend_start_s_ = est.time_s;
                        }
                        has_mpc_valid_sol = true;
                        mpc_last_valid_sol = sol;
                        mpc_last_valid_solve_time_s = est.time_s;
                        last_diag.last_step_mpc_solve_ms = sol.solve_ms;
                        last_diag.native_mpc_used = gnc_v2.use_native_cpp_mpc;
                        last_diag.has_mpc_traj = true;
                        last_diag.mpc_traj_len = std::min(sol.n_steps + 1, 16);
                        for (int k = 0; k < last_diag.mpc_traj_len; ++k) {
                            last_diag.mpc_traj_enu[static_cast<std::size_t>(k)] =
                                sol.pos_enu_m[static_cast<std::size_t>(k)];
                        }
                    }
                }
                mpc_ref = sample_mpc_reference(est.time_s);
                if (!last_diag.last_step_mpc_solved && has_mpc_valid_sol) {
                    last_diag.last_step_mpc_solve_ms = mpc_last_valid_sol.solve_ms;
                }
            }

            const double v_xy_mag_now = std::hypot(v_rel_xy[0], v_rel_xy[1]);
            const double r_stop_now = std::hypot(
                p_rel_xy[0] + 2.0 * v_rel_xy[0], p_rel_xy[1] + 2.0 * v_rel_xy[1]
            );
            bool vb_trigger = false;
            if ((gnc_v2.use_online_mpc || gnc_v2.use_native_cpp_mpc) && mpc_solver != nullptr &&
                (!is_abort)) {
                const double tilt_now_deg = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
                if (gnc_v2.use_v82_zerohover_glide) {
                    // v8.2: Hand off cleanly from ADMM to monotonic vertical_body at h <= 14.0 m (9.0 m tail)
                    double w_hw_env_tr = 0.0;
                    if ((!asds_mode_active_) && forecast_wind != nullptr) {
                        const Vec3 w_fc0_tr = forecast_wind->at(10.0, est.time_s);
                        const Vec3 w_fc10_tr = forecast_wind->at(10'000.0, est.time_s);
                        const double w_fc0_tr_mag = std::hypot(w_fc0_tr[0], w_fc0_tr[1]);
                        const double w_fc10_tr_mag = std::hypot(w_fc10_tr[0], w_fc10_tr[1]);
                        w_hw_env_tr = std::max(
                            smoothstep((w_fc0_tr_mag - 11.1) / 1.2),
                            smoothstep((w_fc10_tr_mag - 21.6) / 0.75) *
                                smoothstep((w_fc0_tr_mag - 6.0) / 1.5)
                        );
                    }
                    const double r_vb_tr = asds_mode_active_ ? 3.6 : 3.2;
                    const double v_vb_tr = asds_mode_active_ ? 3.0 : 2.2;
                    const double h_vb_fast_vz_asds =
                        asds_mode_active_
                            ? (4.0 * smoothstep((vz_down - 7.5) / 2.0) *
                               smoothstep((v_xy_mag_now - 1.2) / 0.8) *
                               (1.0 - smoothstep((r_xy_now - 4.0) / 2.0)))
                            : 0.0;
                    const double h_vb_lim_tr =
                        14.0 - 5.0 * std::max(
                                         smoothstep((r_xy_now - r_vb_tr) / 2.2),
                                         smoothstep((v_xy_mag_now - v_vb_tr) / 1.8)
                                     ) -
                        (asds_mode_active_
                             ? (2.0 * smoothstep((v_xy_mag_now - 4.0) / 1.5))
                             : (2.0 * w_hw_env_tr * smoothstep((v_xy_mag_now - 3.6) / 1.5))) +
                        h_vb_fast_vz_asds;
                    vb_trigger = (h_vref <= h_vb_lim_tr) ||
                                 (h_vref <= 18.0 && r_xy_now < 1.10 && v_xy_mag_now < 0.55 &&
                                  tilt_now_deg < 2.5) ||
                                 ((!mpc_ref.valid) && h_vref <= 22.0 && r_xy_now < 2.20 &&
                                  tilt_now_deg < 3.2);
                } else if (vehicle.use_v50_full_thermo_tvc) {
                    const double h_vb_v5 = asds_mode_active_ ? 22.0 : 18.0;
                    const double tl_vb_v5 = asds_mode_active_ ? 2.1 : 2.45;
                    const double v_vb_v5 = asds_mode_active_ ? 0.58 : 0.75;
                    const double r_vb_v5 = asds_mode_active_ ? 0.85 : 0.95;
                    const double rs_vb_v5 = asds_mode_active_ ? 1.05 : 1.15;
                    const double h_fb_v5 = asds_mode_active_ ? 32.0 : 28.0;
                    double tilt_vb_chk = tilt_now_deg;
                    if (gnc_v2.use_v70_ground_vortex_ff &&
                        tilt_now_deg < (asds_mode_active_ ? 3.8 : 3.5)) {
                        const double a_t_vb = std::max(g_loc, 5.0);
                        const double wt_vb_lim = deg2rad(3.5);
                        const double wt_vb_x = clamp_val(
                            -(aero_f[0] / mass + land_bxy_smooth_[0] + a_cor[0]) / a_t_vb,
                            -wt_vb_lim,
                            wt_vb_lim
                        );
                        const double wt_vb_y = clamp_val(
                            -(aero_f[1] / mass + land_bxy_smooth_[1] + a_cor[1]) / a_t_vb,
                            -wt_vb_lim,
                            wt_vb_lim
                        );
                        tilt_vb_chk = std::min(
                            tilt_now_deg, rad2deg(std::hypot(tilt_x - wt_vb_x, tilt_y - wt_vb_y))
                        );
                    }
                    const double h_vb_floor =
                        (gnc_v2.use_v70_ground_vortex_ff && in_hover_capture &&
                         (hc_rescue_latched_ || r_xy_now > 1.75) &&
                         est.main_propellant_kg > hc_prop_min_kg)
                            ? 6.0
                            : ((((!asds_mode_active_) || gnc_v2.use_v70_ground_vortex_ff) &&
                                in_hover_capture && r_xy_now > 1.75)
                                   ? 8.2
                                   : 11.5);
                    vb_trigger =
                        ((!in_hover_capture) && h_vref <= h_vb_v5 && tilt_vb_chk < tl_vb_v5 &&
                         v_xy_mag_now < v_vb_v5 && r_xy_now < r_vb_v5 && r_stop_now < rs_vb_v5) ||
                        (h_vref <= h_vb_floor) ||
                        ((!in_hover_capture) && h_vref <= h_fb_v5 && (!mpc_ref.valid) &&
                         tilt_now_deg < (asds_mode_active_ ? 3.8 : 4.2) &&
                         r_xy_now < (asds_mode_active_ ? 1.25 : 2.20));
                } else if (gnc_v2.use_block2_margin_hardening) {
                    vb_trigger =
                        ((!in_hover_capture) && h_vref <= 30.0 && tilt_now_deg < 2.2 &&
                         v_xy_mag_now < 1.0 && r_xy_now < 1.15 && r_stop_now < 1.35) ||
                        (h_vref <= 11.5) ||
                        ((!in_hover_capture) && h_vref <= 36.0 && (!mpc_ref.valid));
                } else {
                    vb_trigger =
                        (h_vref <= 30.0 && tilt_now_deg < 2.5 && v_xy_mag_now < 3.5 &&
                         r_xy_now < 4.0) ||
                        (h_vref <= 14.0) || (h_vref <= 36.0 && (!mpc_ref.valid));
                }
            } else {
                vb_trigger = (h_vref <= 10.0) ||
                             (h_vref <= s.landing_vertical_body_height_m && v_xy_mag_now <= 4.5);
            }
            if (vb_trigger) {
                if (!in_vertical_body) {
                    has_vb_started = true;
                    vb_started_s = est.time_s;
                }
                in_vertical_body = true;
            }
            vertical_body = in_vertical_body;
            if (vertical_body) {
                mpc_ref.valid = false;
            }

            if (vertical_body) {
                const double lever = lever_trim;
                const double t_rem = 2.0 * h_vref / std::max(vz_down + v_td, 1.0);
                const auto ba0 = forces::compute_body_aero_3d(
                    est.pos_enu_m[2],
                    est.vel_enu_m_s,
                    {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
                    {0.0, 0.0, 0.0},
                    cg,
                    *forecast_atmo,
                    *forecast_wind,
                    est.time_s,
                    force_params,
                    1.0,
                    false,
                    {0.0, 0.0, 0.0},
                    1.0,
                    0.0,
                    {0.0, 0.0, 0.0}
                );
                Vec3 fa0_f_w{0.0, 0.0, 0.0};
                if (gnc_v2.use_block2_margin_hardening && est.fin_extension >= 0.05) {
                    const auto fa0 = forces::compute_fins_aero_3d(
                        est.pos_enu_m[2],
                        est.vel_enu_m_s,
                        {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
                        {0.0, 0.0, 0.0},
                        cg,
                        {0.0, 0.0, 0.0, 0.0},
                        est.fin_extension,
                        *forecast_atmo,
                        *forecast_wind,
                        est.time_s,
                        force_params,
                        1.0,
                        false,
                        {0.0, 0.0, 0.0},
                        {0.0, 0.0, 0.0}
                    );
                    fa0_f_w = fa0.f_world_n;
                }
                const Vec2 a_wind_xy{
                    (ba0.f_world_n[0] + fa0_f_w[0]) / mass + land_bxy_smooth_[0] + a_cor[0],
                    (ba0.f_world_n[1] + fa0_f_w[1]) / mass + land_bxy_smooth_[1] + a_cor[1],
                };
                const Vec2 a_pred_xy{
                    a_t_sm * tilt_x + clamp_val(a_wind_xy[0], -2.2, 2.2),
                    a_t_sm * tilt_y + clamp_val(a_wind_xy[1], -2.2, 2.2),
                };
                double w_hw_env_vb = 0.0;
                if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                    forecast_wind != nullptr) {
                    const Vec3 w_fc0_vb = forecast_wind->at(10.0, est.time_s);
                    const Vec3 w_fc10_vb = forecast_wind->at(10'000.0, est.time_s);
                    const double w_fc0_vb_mag = std::hypot(w_fc0_vb[0], w_fc0_vb[1]);
                    const double w_fc10_vb_mag = std::hypot(w_fc10_vb[0], w_fc10_vb[1]);
                    const double w_shear_vb_mag =
                        vehicle.rcs_proportional_mode
                            ? std::hypot(w_fc10_vb[0] - w_fc0_vb[0], w_fc10_vb[1] - w_fc0_vb[1])
                            : 0.0;
                    w_hw_env_vb = std::max({
                        smoothstep((w_fc0_vb_mag - 11.1) / 1.2),
                        smoothstep((w_fc10_vb_mag - 21.6) / 0.75) *
                            smoothstep((w_fc0_vb_mag - 6.0) / 1.5),
                        vehicle.rcs_proportional_mode
                            ? (smoothstep((w_shear_vb_mag - 22.0) / 3.0) *
                               smoothstep((w_fc0_vb_mag - 6.0) / 1.5))
                            : 0.0,
                    });
                }
                const double wt_lim = deg2rad(
                    gnc_v2.use_v82_zerohover_glide
                        ? (asds_mode_active_
                               ? (2.55 + 1.95 * smoothstep((h_vref - 3.5) / 3.5))
                               : (2.15 + w_hw_env_vb * (2.25 * smoothstep((h_vref - 1.8) / 2.8)) +
                                  ((vehicle.rcs_proportional_mode &&
                                    vehicle.ascent_slender_lift_slope > 0.0)
                                       ? (1.80 * smoothstep((h_vref - 3.5) / 3.0) *
                                          smoothstep((r_xy_now - 2.5) / 2.0))
                                       : 0.0)))
                        : (vehicle.use_v50_full_thermo_tvc ? 2.15 : 1.8)
                );
                const Vec2 raw_wt{
                    clamp_val(-a_wind_xy[0] / std::max(a_t_sm, 5.0), -wt_lim, wt_lim),
                    clamp_val(-a_wind_xy[1] / std::max(a_t_sm, 5.0), -wt_lim, wt_lim),
                };
                const bool v90_vb_rtls =
                    vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0;
                const double w_hw_ctrl_vb = v90_vb_rtls ? 1.0 : w_hw_env_vb;
                const double tau_wt =
                    gnc_v2.use_v82_zerohover_glide
                        ? (asds_mode_active_
                               ? (0.45 + 0.40 * smoothstep((h_vref - 2.0) / 4.0))
                               : (0.85 - w_hw_ctrl_vb * (0.40 - 0.40 * smoothstep((h_vref - 2.0) / 4.0))))
                        : 0.85;
                const double a_wt = 1.0 - std::exp(-s.control_dt_s / tau_wt);
                if (vehicle.use_v50_full_thermo_tvc && has_vb_started &&
                    (est.time_s - vb_started_s) < 1e-6) {
                    vb_wind_trim_xy_ = raw_wt;
                } else {
                    vb_wind_trim_xy_[0] += a_wt * (raw_wt[0] - vb_wind_trim_xy_[0]);
                    vb_wind_trim_xy_[1] += a_wt * (raw_wt[1] - vb_wind_trim_xy_[1]);
                }
                const double wt_nrm_deg_r =
                    rad2deg(std::hypot(vb_wind_trim_xy_[0], vb_wind_trim_xy_[1]));
                const double wt_hi_lift_r =
                    (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_))
                        ? (0.96 * w_hw_env_vb * smoothstep((wt_nrm_deg_r - 1.5) / 0.7))
                        : 0.0;

                const Vec2 p_xy{p_rel_xy[0], p_rel_xy[1]};
                const Vec2 v_xy{v_rel_xy[0], v_rel_xy[1]};
                const double r_xy = std::hypot(p_xy[0], p_xy[1]);
                Vec2 p_stop_xy{};
                double r_stop = 0.0;
                double vb_mid_env = 0.0;
                if (gnc_v2.use_structural_filter) {
                    if (gnc_v2.use_block2_margin_hardening) {
                        if (asds_mode_active_) {
                            double p_sc = 1.0;
                            if (!gnc_v2.use_v82_zerohover_glide) {
                                const double p_cap_mid =
                                    0.80 + 1.50 * smoothstep((h_vref - 6.0) / 10.0) +
                                    2.60 * smoothstep((r_xy - 4.5) / 3.5) *
                                        smoothstep((h_vref - 4.5) / 5.5);
                                p_sc = (r_xy > p_cap_mid && r_xy > 1e-6) ? (p_cap_mid / r_xy) : 1.0;
                            }
                            const double v_xy_ks = std::hypot(v_xy[0], v_xy[1]);
                            const double k_v_stop =
                                gnc_v2.use_v82_zerohover_glide
                                    ? (2.35 + 0.75 * smoothstep((v_xy_ks - 1.3) / 1.0))
                                    : 4.20;
                            Vec2 v_stop_eff = v_xy;
                            if (gnc_v2.use_v82_zerohover_glide) {
                                const double w_hi_ps = smoothstep((v_xy_ks - 1.00) / 0.70);
                                const double tau_ps_ld =
                                    (0.95 + 0.45 * w_hi_ps) *
                                    smoothstep((h_vref - 0.50) / 1.35) *
                                    (1.0 - smoothstep((r_xy - 0.90) / 0.45) * (1.0 - w_hi_ps));
                                const double j_ps_w =
                                    0.38 * tau_ps_ld * tau_ps_ld * a_t_sm *
                                    smoothstep((h_vref - 0.50) / 1.25);
                                v_stop_eff = {
                                    v_xy[0] + tau_ps_ld * a_pred_xy[0] + j_ps_w * rate_tx,
                                    v_xy[1] + tau_ps_ld * a_pred_xy[1] + j_ps_w * rate_ty,
                                };
                            }
                            p_stop_xy = {
                                p_xy[0] * p_sc + k_v_stop * v_stop_eff[0],
                                p_xy[1] * p_sc + k_v_stop * v_stop_eff[1]
                            };
                        } else {
                            const double p_cap_mid =
                                gnc_v2.use_v82_zerohover_glide
                                    ? (2.60 + 1.80 * smoothstep((h_vref - 4.0) / 8.0) +
                                       2.40 * smoothstep((r_xy - 5.0) / 3.5) *
                                           smoothstep((h_vref - 4.5) / 5.5))
                                    : (1.15 + 1.80 * smoothstep((h_vref - 6.0) / 10.0) +
                                       2.40 * smoothstep((r_xy - 5.0) / 3.5) *
                                           smoothstep((h_vref - 4.5) / 5.5));
                            const double p_sc =
                                ((!v90_vb_rtls) && r_xy > p_cap_mid && r_xy > 1e-6)
                                    ? (p_cap_mid / r_xy)
                                    : 1.0;
                            const double k_v_stop = gnc_v2.use_v82_zerohover_glide ? 2.60 : 4.00;
                            Vec2 v_stop_r = v_xy;
                            if (gnc_v2.use_v82_zerohover_glide) {
                                const double wt_fl_ps_r = std::max(
                                    0.68 +
                                        0.24 * std::max(
                                                   smoothstep((v_xy_mag_now - 0.18) / 0.25),
                                                   smoothstep((r_xy - 0.85) / 0.65)
                                               ),
                                    wt_hi_lift_r
                                );
                                const double wt_ps_r =
                                    std::max(wt_fl_ps_r, smoothstep((h_vref - 6.8) / 8.5));
                                const double tau_ps_r =
                                    0.72 * smoothstep((h_vref - 0.50) / 1.35) *
                                    (1.0 - smoothstep((r_xy - 0.85) / 0.45));
                                v_stop_r = {
                                    v_xy[0] + tau_ps_r * a_t_sm * (tilt_x - vb_wind_trim_xy_[0] * wt_ps_r),
                                    v_xy[1] + tau_ps_r * a_t_sm * (tilt_y - vb_wind_trim_xy_[1] * wt_ps_r),
                                };
                                if (w_hw_ctrl_vb > 1e-6) {
                                    const double v_xy_ks_r = std::hypot(v_xy[0], v_xy[1]);
                                    const double w_hi_ps_r = smoothstep((v_xy_ks_r - 1.00) / 0.70);
                                    const double tau_ps_hw =
                                        (0.95 + 0.45 * w_hi_ps_r) *
                                        smoothstep((h_vref - 0.50) / 1.35) *
                                        (1.0 - smoothstep((r_xy - 0.90) / 0.45) * (1.0 - w_hi_ps_r));
                                    const double j_ps_hw =
                                        0.38 * tau_ps_hw * tau_ps_hw * a_t_sm *
                                        smoothstep((h_vref - 0.50) / 1.25);
                                    const Vec2 v_stop_hw{
                                        v_xy[0] + tau_ps_hw * a_pred_xy[0] + j_ps_hw * rate_tx,
                                        v_xy[1] + tau_ps_hw * a_pred_xy[1] + j_ps_hw * rate_ty,
                                    };
                                    v_stop_r = {
                                        (1.0 - w_hw_ctrl_vb) * v_stop_r[0] +
                                            w_hw_ctrl_vb * v_stop_hw[0],
                                        (1.0 - w_hw_ctrl_vb) * v_stop_r[1] +
                                            w_hw_ctrl_vb * v_stop_hw[1],
                                    };
                                }
                            }
                            p_stop_xy = {
                                p_xy[0] * p_sc + k_v_stop * v_stop_r[0],
                                p_xy[1] * p_sc + k_v_stop * v_stop_r[1]
                            };
                        }
                    } else {
                        p_stop_xy = {p_xy[0] + 2.40 * v_xy[0], p_xy[1] + 2.40 * v_xy[1]};
                    }
                    r_stop = std::hypot(p_stop_xy[0], p_stop_xy[1]);
                    const double v_xy_spd = std::hypot(v_xy[0], v_xy[1]);
                    const double r_vb_eff =
                        asds_mode_active_
                            ? (gnc_v2.use_block2_margin_hardening
                                   ? std::max({r_xy, 1.05 * r_stop, 3.2 * v_xy_spd})
                                   : std::max(r_xy, 0.75 * r_stop))
                            : (gnc_v2.use_block2_margin_hardening
                                   ? std::max({r_xy, 1.05 * r_stop, 3.2 * v_xy_spd})
                                   : r_xy);
                    const double r_stop_thr =
                        gnc_v2.use_v82_zerohover_glide
                            ? (0.85 - 0.55 * smoothstep((v_xy_spd - 0.25) / 0.25))
                            : (gnc_v2.use_block2_margin_hardening
                                   ? (1.50 - 1.05 * smoothstep((v_xy_spd - 0.25) / 0.25))
                                   : 1.50);
                    const double w_slow_in_asds =
                        1.0 - smoothstep((v_xy_mag_now - 0.46) / 0.24);
                    const double h_mid_env =
                        gnc_v2.use_v82_zerohover_glide
                            ? (asds_mode_active_
                                   ? smoothstep(
                                         (h_vref -
                                          (2.6 - 2.0 * std::max(
                                                           w_slow_in_asds *
                                                               smoothstep((r_xy - 1.40) / 0.40),
                                                           0.65 * smoothstep((r_xy - 2.40) / 1.10)
                                                       ))) /
                                         2.8
                                     )
                                   : smoothstep(
                                         (h_vref -
                                          (3.8 - 1.0 * smoothstep((r_xy - 1.4) / 1.2) -
                                           1.4 * w_slow_in_asds *
                                               smoothstep((r_xy - 2.0) / 1.0))) /
                                         3.4
                                     ))
                            : (vehicle.use_v50_full_thermo_tvc
                                   ? smoothstep((h_vref - 1.6) / 3.2)
                                   : (gnc_v2.use_block2_margin_hardening
                                          ? smoothstep((h_vref - 2.6) / 4.2)
                                          : smoothstep((h_vref - 3.2) / 5.5)));
                    const double r_vb_thr =
                        gnc_v2.use_v82_zerohover_glide
                            ? (asds_mode_active_ ? 0.55 : 1.15)
                            : ((asds_mode_active_ || gnc_v2.use_block2_margin_hardening) ? 1.5
                                                                                        : 2.0);
                    const double r_vb_sp =
                        gnc_v2.use_v82_zerohover_glide
                            ? (asds_mode_active_ ? 1.4 : 1.6)
                            : 2.0;
                    vb_mid_env =
                        h_mid_env *
                        smoothstep((r_vb_eff - r_vb_thr) / r_vb_sp) *
                        smoothstep((r_stop - r_stop_thr) / r_vb_sp);
                    if (gnc_v2.use_v82_zerohover_glide &&
                        (asds_mode_active_ || w_hw_ctrl_vb > 1e-6)) {
                        const double v_in_now =
                            -(p_xy[0] * v_xy[0] + p_xy[1] * v_xy[1]) / std::max(r_xy, 0.25);
                        const double p_dot_ps =
                            p_xy[0] * p_stop_xy[0] + p_xy[1] * p_stop_xy[1];
                        double vb_mid_env_mod = vb_mid_env;
                        if (p_dot_ps > 0.0) {
                            vb_mid_env_mod *=
                                (1.0 - smoothstep((v_in_now - 0.42) / 0.22) *
                                           (1.0 - smoothstep((h_vref - 3.2) / 2.2))) *
                                (1.0 - smoothstep((v_in_now - 2.0) / 1.2) *
                                           (1.0 - smoothstep((r_xy - 9.0) / 5.0)));
                        } else if (v_in_now > 1.2 && h_vref > 1.8) {
                            const double brk_fl =
                                smoothstep((h_vref - 1.8) / 1.4) *
                                smoothstep((v_in_now - 1.2) / 0.8) *
                                smoothstep((r_stop - r_stop_thr) / r_vb_sp);
                            vb_mid_env_mod = std::max(vb_mid_env_mod, brk_fl);
                        }
                        const double w_pd_gate = asds_mode_active_ ? 1.0 : w_hw_ctrl_vb;
                        vb_mid_env = (1.0 - w_pd_gate) * vb_mid_env + w_pd_gate * vb_mid_env_mod;
                    }
                } else {
                    p_stop_xy = {p_xy[0] + 0.95 * v_xy[0], p_xy[1] + 0.95 * v_xy[1]};
                    r_stop = std::hypot(p_stop_xy[0], p_stop_xy[1]);
                    vb_mid_env = smoothstep((h_vref - 2.2) / 3.4) *
                                 smoothstep((r_xy - 2.0) / 2.0) *
                                 smoothstep((r_stop - 1.2) / 1.8);
                }
                const double w_slow_asds_vb =
                    1.0 - smoothstep((v_xy_mag_now - 0.46) / 0.24);
                const double k_mid_deg =
                    gnc_v2.use_v82_zerohover_glide
                        ? (asds_mode_active_
                               ? (1.55 + 1.15 * smoothstep((r_xy - 1.2) / 1.4) +
                                  3.40 * w_slow_asds_vb * smoothstep((r_xy - 1.45) / 0.45))
                               : (1.45 + 1.20 * smoothstep((r_xy - 1.4) / 1.3) +
                                  3.00 * w_slow_asds_vb * smoothstep((r_xy - 1.45) / 0.55)))
                        : (gnc_v2.use_block2_margin_hardening ? 1.05 : 0.75);
                Vec2 th_vb_mid{
                    -deg2rad(k_mid_deg) * p_stop_xy[0] * vb_mid_env,
                    -deg2rad(k_mid_deg) * p_stop_xy[1] * vb_mid_env,
                };
                const double w_hi_ov_asds =
                    (gnc_v2.use_v82_zerohover_glide && asds_mode_active_)
                        ? (smoothstep((v_xy_mag_now - 1.75) / 0.85) *
                           smoothstep((h_vref - 6.2) / 3.2))
                        : 0.0;
                const double w_hi_ov_rtls =
                    (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_))
                        ? (smoothstep((v_xy_mag_now - 1.65) / 0.85) *
                           smoothstep((h_vref - 6.0) / 3.2))
                        : 0.0;
                const double vb_mid_lim_deg =
                    gnc_v2.use_block2_margin_hardening
                        ? (2.40 + 1.00 * smoothstep((std::max(r_xy, r_stop) - 2.5) / 4.0) *
                                      smoothstep((h_vref - 4.0) / 4.0) +
                           (gnc_v2.use_v82_zerohover_glide
                                ? (1.20 * smoothstep((r_xy - 1.85) / 1.5) *
                                       smoothstep((h_vref - 2.5) / 3.0) +
                                   (asds_mode_active_
                                        ? (1.25 *
                                               smoothstep((std::hypot(v_xy[0], v_xy[1]) - 1.6) / 1.0) *
                                               smoothstep((h_vref - 3.5) / 3.0) +
                                           1.80 * w_hi_ov_asds)
                                        : (1.60 * w_hi_ov_rtls +
                                           1.50 * w_hw_env_vb * smoothstep((wt_nrm_deg_r - 2.0) / 0.8) *
                                               smoothstep((h_vref - 2.2) / 2.5))))
                                : 0.0))
                        : 2.40;
                const double mid_nrm = std::hypot(th_vb_mid[0], th_vb_mid[1]);
                if (mid_nrm > deg2rad(vb_mid_lim_deg) && mid_nrm > 1e-12) {
                    th_vb_mid[0] *= deg2rad(vb_mid_lim_deg) / mid_nrm;
                    th_vb_mid[1] *= deg2rad(vb_mid_lim_deg) / mid_nrm;
                }

                Vec2 th_v_brake_v5{0.0, 0.0};
                if (vehicle.use_v50_full_thermo_tvc && (!is_abort)) {
                    Vec2 v_xy_v5 = v_xy;
                    if (gnc_v2.use_v100_sota_gnc && asds_mode_active_ && vb_v_hist_cnt_ > 0) {
                        // v10.1 Wave 6: Full 8-tap (0.16 s @ 50 Hz) FIR notch placing exact zeros
                        // at 6.25 Hz (Flex 1) and 12.5 Hz (Flex 2) on ASDS TVC brake (kills 6.5 Hz
                        // Flex-1 limit cycle & asymmetric rel_cap rectification bias on s3-sens-007).
                        double sx_v5 = 0.0;
                        double sy_v5 = 0.0;
                        for (std::size_t k_v5 = 0; k_v5 < vb_v_hist_cnt_; ++k_v5) {
                            sx_v5 += vb_v_hist_[k_v5][0];
                            sy_v5 += vb_v_hist_[k_v5][1];
                        }
                        const double inv_v5 = 1.0 / static_cast<double>(vb_v_hist_cnt_);
                        v_xy_v5 = {sx_v5 * inv_v5, sy_v5 * inv_v5};
                    }
                    Vec2 v_err_v5 = v_xy_v5;
                    // v10.1 Wave 6: Keep proven h < 7.5 m foot-swing FF horizon (protects r08-028
                    // & r04-021 wave-sync contact_rate) while projecting out any downwind component
                    // under strong wind (|a_wind| > 0.35 m/s^2) so FF never accelerates downwind.
                    if (gnc_v2.use_v100_sota_gnc && asds_mode_active_ && h_vref < 7.5 &&
                        r_xy < 2.20) {
                        const double t_rem_v5 = clamp_val(
                            h_vref / std::max(0.5 * (vz_down + v_td), 0.50), 0.0, 3.0
                        );
                        const DeckPredictionCpp pr_td_v5 =
                            wave_predictor_.predict(est.time_s + t_rem_v5);
                        const Vec3& om_td_v5 = pr_td_v5.omega_world_rad_s;
                        const double arm_ft_v5 = std::max(0.0, cg - vehicle.gear_foot_station_m);
                        const double w_ff_v5 =
                            (1.0 - smoothstep((h_vref - 3.5) / 4.0)) *
                            (1.0 - smoothstep((r_xy - 1.50) / 0.70));
                        double vx_ff_v5 =
                            clamp_val(0.95 * arm_ft_v5 * om_td_v5[1], -0.42, 0.42);
                        double vy_ff_v5 =
                            clamp_val(-0.95 * arm_ft_v5 * om_td_v5[0], -0.42, 0.42);
                        const double a_wnd_v5 = std::hypot(a_wind_xy[0], a_wind_xy[1]);
                        if (a_wnd_v5 > 0.35) {
                            const double ux_w5 = a_wind_xy[0] / a_wnd_v5;
                            const double uy_w5 = a_wind_xy[1] / a_wnd_v5;
                            const double proj_w5 = vx_ff_v5 * ux_w5 + vy_ff_v5 * uy_w5;
                            if (proj_w5 > 0.0) {
                                const double w_prj5 = smoothstep((a_wnd_v5 - 0.35) / 0.20);
                                vx_ff_v5 -= w_prj5 * proj_w5 * ux_w5;
                                vy_ff_v5 -= w_prj5 * proj_w5 * uy_w5;
                            }
                        }
                        v_err_v5[0] -= w_ff_v5 * vx_ff_v5;
                        v_err_v5[1] -= w_ff_v5 * vy_ff_v5;
                    }
                    const double w_far_vb_a_lo = smoothstep((r_xy - 2.45) / 0.85);
                    const double w_far_rtls_v90 =
                        (gnc_v2.use_v82_zerohover_glide && vehicle.rcs_proportional_mode &&
                         (!asds_mode_active_))
                            ? w_hw_env_vb
                            : 0.0;
                    const double w_far_r_lo_gate =
                        w_far_rtls_v90 * smoothstep((r_xy - 2.10) / 0.55);
                    const double h_vin_lo =
                        gnc_v2.use_v82_zerohover_glide
                            ? (asds_mode_active_
                                   ? (4.8 - 4.4 * std::max(
                                                      w_slow_asds_vb *
                                                          smoothstep((r_xy - 1.45) / 0.45),
                                                      0.90 * w_far_vb_a_lo
                                                  ))
                                   : (4.8 - 3.2 * smoothstep((r_xy - 1.45) / 0.55) -
                                      1.05 * w_far_r_lo_gate))
                            : 1.5;
                    const double h_vin_sp =
                        gnc_v2.use_v82_zerohover_glide ? (asds_mode_active_ ? 2.2 : 2.8) : 2.5;
                    if (r_xy > 0.35 && h_vref > h_vin_lo) {
                        const double w_far_vb_a =
                            (gnc_v2.use_v82_zerohover_glide && asds_mode_active_)
                                ? (smoothstep((r_xy - 2.30) / 1.40) *
                                   smoothstep((h_vref - 1.40) / 1.60))
                                : 0.0;
                        const double w_far_lo_a =
                            (gnc_v2.use_v82_zerohover_glide && asds_mode_active_)
                                ? (smoothstep((r_xy - 2.15) / 0.60) *
                                   smoothstep((h_vref - 0.40) / 0.55) *
                                   (1.0 - smoothstep((h_vref - 1.80) / 0.80)))
                                : 0.0;
                        const double w_far_vb_r =
                            w_far_rtls_v90 * smoothstep((r_xy - 2.20) / 1.10) *
                            smoothstep((h_vref - 1.30) / 1.50);
                        const double w_far_lo_r =
                            w_far_r_lo_gate * smoothstep((h_vref - 0.45) / 0.55) *
                            (1.0 - smoothstep((h_vref - 1.80) / 0.80));
                        const double w_far_vb = std::max(w_far_vb_a, w_far_vb_r);
                        const double w_far_lo = std::max(w_far_lo_a, w_far_lo_r);
                        const double v_in_max_cap =
                            1.40 + 1.20 * w_far_vb +
                            0.80 * w_hw_env_vb * smoothstep((h_vref - 3.0) / 2.5) *
                                smoothstep((r_xy - 3.0) / 2.5);
                        const double v_trem_cap =
                            0.35 + 0.34 * w_far_lo +
                            (0.25 + 0.55 * w_far_vb) *
                                std::max(t_rem - (1.0 - 0.55 * w_far_vb), 0.0);
                        double v_in_cap =
                            std::min({0.50 * r_xy, v_trem_cap, v_in_max_cap}) *
                            smoothstep((h_vref - h_vin_lo) / h_vin_sp);
                        if (gnc_v2.use_v82_zerohover_glide && asds_mode_active_) {
                            const double v_in_fl_a =
                                0.34 * std::max(
                                           smoothstep((h_vref - 0.55) / 1.25),
                                           smoothstep((r_xy - 1.15) / 0.50)
                                       ) +
                                0.38 * w_far_lo_a;
                            v_in_cap = std::min(
                                v_in_cap,
                                v_in_fl_a +
                                    0.25 * w_slow_asds_vb * smoothstep((r_xy - 1.60) / 0.45) *
                                        smoothstep((h_vref - 1.1) / 0.8) +
                                    0.90 * smoothstep((h_vref - 2.2) / 2.6) +
                                    1.35 * w_far_vb_a
                            );
                            const double v_in_cut_a = 1.10 + 2.20 * w_far_vb_a;
                            v_in_cap *= (1.0 - smoothstep((v_xy_mag_now - v_in_cut_a) / 0.90));
                            if (gnc_v2.use_v110_general_gnc && r_xy > 1.35 && h_vref > 1.00) {
                                // v11.0 Pillar 4B: Foot-Centric CLF-CBF terminal precision pull
                                // Smoothly closes residual 1.35..2.5 m low-speed off-center drift
                                // strictly above h = 1.0 m so final touchdown contact_rate settles
                                // cleanly while honoring stopping-distance & low-tilt CBF barriers.
                                const double tl_v110_deg =
                                    rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
                                const double v_in_now_a =
                                    -(p_xy[0] * v_xy[0] + p_xy[1] * v_xy[1]) / r_xy;
                                const double v_stop_a =
                                    std::min(0.56 * r_xy, std::sqrt(1.40 * std::max(r_xy - 0.30, 0.0)));
                                const double v_clf_a = std::min({
                                    v_stop_a,
                                    0.28 + 0.38 * std::max(t_rem - 0.70, 0.0),
                                    1.20,
                                });
                                const double w_cbf_ok =
                                    smoothstep((h_vref - 1.00) / 0.80) *
                                    smoothstep((r_xy - 1.35) / 0.45) *
                                    (1.0 - smoothstep((tl_v110_deg - 2.20) / 0.60)) *
                                    (1.0 - smoothstep((v_in_now_a - 0.90 * v_stop_a) / 0.35));
                                v_in_cap = std::max(v_in_cap, v_clf_a * w_cbf_ok);
                            }
                        } else if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_)) {
                            const double hw_vin_add =
                                w_hw_env_vb * 0.90 * smoothstep((h_vref - 2.2) / 2.2) *
                                smoothstep((r_xy - 2.0) / 1.5);
                            v_in_cap = std::min(
                                v_in_cap,
                                0.38 +
                                    0.32 * w_slow_asds_vb * smoothstep((r_xy - 2.0) / 0.8) *
                                        smoothstep((h_vref - 1.4) / 1.0) +
                                    0.85 * smoothstep((h_vref - 3.6) / 3.0) +
                                    hw_vin_add + 1.15 * w_far_vb_r + 0.35 * w_far_lo_r
                            );
                            if (v90_vb_rtls) {
                                // First-principles kinematic stopping-distance guard with inward
                                // acceleration lead: accounts for both current inward speed AND
                                // remaining inward tilt acceleration (0.85 * max(0, a_in_pred))
                                // so high-tilt handoffs begin reversing BEFORE flying past the pad.
                                const double v_in_now =
                                    -(p_xy[0] * v_xy[0] + p_xy[1] * v_xy[1]) / r_xy;
                                const double a_in_pred =
                                    -(p_xy[0] * a_pred_xy[0] + p_xy[1] * a_pred_xy[1]) / r_xy;
                                const double v_in_pred =
                                    v_in_now + 0.85 * std::max(0.0, a_in_pred);
                                const double v_stop_lim =
                                    std::min(0.68 * r_xy, std::sqrt(1.60 * r_xy));
                                const double w_overspd =
                                    smoothstep((v_in_pred - 0.92 * v_stop_lim) / 0.45);
                                v_in_cap = std::min(v_in_cap, v_stop_lim) * (1.0 - w_overspd);
                                if (gnc_v2.use_v100_sota_gnc && h_vref < 3.0 && r_xy < 1.95) {
                                    // v10.1 Wave 18: Do not command inward TVC drift when already
                                    // inside M90 radius and surface wind is blowing padward
                                    // (eliminates r32-c006 h=1.5->0.4 m downwind acceleration).
                                    const double a_wnd_in_vb =
                                        -(p_xy[0] * a_wind_xy[0] + p_xy[1] * a_wind_xy[1]) / r_xy;
                                    const double w_tw_in_vb =
                                        smoothstep((a_wnd_in_vb - 0.22) / 0.20) *
                                        (1.0 - smoothstep((r_xy - 1.65) / 0.30)) *
                                        (1.0 - smoothstep((h_vref - 1.60) / 1.40));
                                    v_in_cap *= (1.0 - w_tw_in_vb);
                                }
                            }
                        }
                        v_err_v5 = {
                            v_xy_v5[0] - (-p_xy[0] / r_xy) * v_in_cap,
                            v_xy_v5[1] - (-p_xy[1] / r_xy) * v_in_cap,
                        };
                    }
                    if (gnc_v2.use_v82_zerohover_glide) {
                        const double wt_fl_ld_r = std::max(
                            0.68 +
                                0.24 * std::max(
                                           smoothstep((v_xy_mag_now - 0.18) / 0.25),
                                           smoothstep((r_xy - 0.85) / 0.65)
                                       ),
                            wt_hi_lift_r
                        );
                        const double wt_lead_taper =
                            asds_mode_active_
                                ? std::max(0.92, smoothstep((h_vref - 12.0) / 10.0))
                                : std::max(wt_fl_ld_r, smoothstep((h_vref - 6.8) / 8.5));
                        const double v_rad_asds =
                            (p_xy[0] * v_xy[0] + p_xy[1] * v_xy[1]) / std::max(r_xy, 0.25);
                        const double r_in_tap =
                            smoothstep((r_xy - 1.30) / 0.55) *
                            (1.0 - smoothstep((v_rad_asds + 0.05) / 0.35)) *
                            (1.0 - smoothstep((v_xy_mag_now - 0.65) / 0.55)) *
                            smoothstep((h_vref - 1.10) / 1.40);
                        const double asds_lead_base =
                            1.18 + 0.38 * smoothstep((h_vref - 2.8) / 3.2) +
                            0.32 * smoothstep((v_xy_mag_now - 0.65) / 0.45) +
                            0.35 * (1.0 - smoothstep((r_xy - 1.2) / 0.8));
                        const double tau_vb_lead =
                            asds_mode_active_
                                ? (asds_lead_base *
                                   (0.35 + 0.65 * smoothstep((h_vref - 0.50) / 1.35)) *
                                   (1.0 - 0.25 * r_in_tap))
                                : (1.02 * smoothstep((h_vref - 0.50) / 1.35) *
                                   (1.0 - 0.40 * smoothstep((r_xy - 1.65) / 0.60)));
                        if (asds_mode_active_) {
                            const double j_lead_w =
                                0.72 * tau_vb_lead * tau_vb_lead * a_t_sm *
                                smoothstep((h_vref - 0.55) / 1.25);
                            v_err_v5[0] += tau_vb_lead * a_pred_xy[0] + j_lead_w * rate_tx;
                            v_err_v5[1] += tau_vb_lead * a_pred_xy[1] + j_lead_w * rate_ty;
                        } else {
                            const Vec2 dv_base{
                                tau_vb_lead * a_t_sm * (tilt_x - vb_wind_trim_xy_[0] * wt_lead_taper),
                                tau_vb_lead * a_t_sm * (tilt_y - vb_wind_trim_xy_[1] * wt_lead_taper),
                            };
                            if (w_hw_ctrl_vb > 1e-6) {
                                const double tau_hw_lead =
                                    asds_lead_base *
                                    (0.35 + 0.65 * smoothstep((h_vref - 0.50) / 1.35)) *
                                    (1.0 - 0.25 * r_in_tap);
                                const double j_lead_hw =
                                    0.72 * tau_hw_lead * tau_hw_lead * a_t_sm *
                                    smoothstep((h_vref - 0.55) / 1.25);
                                const Vec2 dv_hw{
                                    tau_hw_lead * a_pred_xy[0] + j_lead_hw * rate_tx,
                                    tau_hw_lead * a_pred_xy[1] + j_lead_hw * rate_ty,
                                };
                                v_err_v5[0] +=
                                    (1.0 - w_hw_ctrl_vb) * dv_base[0] + w_hw_ctrl_vb * dv_hw[0];
                                v_err_v5[1] +=
                                    (1.0 - w_hw_ctrl_vb) * dv_base[1] + w_hw_ctrl_vb * dv_hw[1];
                            } else {
                                v_err_v5[0] += dv_base[0];
                                v_err_v5[1] += dv_base[1];
                            }
                        }
                    }
                    const double v_vb_nrm = std::hypot(v_err_v5[0], v_err_v5[1]);
                    const double w_v_brk =
                        (asds_mode_active_ || gnc_v2.use_v82_zerohover_glide)
                            ? (smoothstep((v_vb_nrm - 0.10) / 0.18) *
                               smoothstep((h_vref - 0.10) / 1.0))
                            : (smoothstep((v_vb_nrm - 0.12) / 0.22) *
                               smoothstep((h_vref - 0.25) / 1.6));
                    const double w_v_hi =
                        asds_mode_active_ ? smoothstep((v_vb_nrm - 0.20) / 0.24)
                                          : smoothstep((v_vb_nrm - 0.18) / 0.25);
                    const double w_v_emg_r =
                        (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_))
                            ? smoothstep((v_vb_nrm - 0.42) / 0.22)
                            : 0.0;
                    const double k_v_brk_deg =
                        asds_mode_active_
                            ? (gnc_v2.use_v82_zerohover_glide
                                   ? (4.20 + 3.10 * w_v_hi +
                                      (vehicle.rcs_proportional_mode
                                           ? (2.40 * smoothstep((v_vb_nrm - 0.28) / 0.22) *
                                              smoothstep((h_vref - 0.15) / 0.55))
                                           : (2.10 * smoothstep((v_vb_nrm - 0.30) / 0.22) *
                                              smoothstep((h_vref - 0.80) / 0.90))))
                                   : (gnc_v2.use_v70_ground_vortex_ff ? (4.20 + 2.50 * w_v_hi)
                                                                      : (3.20 + 2.05 * w_v_hi)))
                            : (gnc_v2.use_v82_zerohover_glide
                                   ? (4.25 + 3.05 * w_v_hi + 2.00 * w_v_emg_r)
                                   : (2.25 + 1.75 * w_v_hi));
                    th_v_brake_v5 = {
                        -deg2rad(k_v_brk_deg) * v_err_v5[0] * w_v_brk,
                        -deg2rad(k_v_brk_deg) * v_err_v5[1] * w_v_brk,
                    };
                    const double vb_brk_base =
                        asds_mode_active_
                            ? (gnc_v2.use_v82_zerohover_glide
                                   ? (2.85 + 2.40 * w_v_hi)
                                   : (gnc_v2.use_v70_ground_vortex_ff ? (2.45 + 1.35 * w_v_hi)
                                                                      : (1.95 + 1.15 * w_v_hi)))
                            : (gnc_v2.use_v82_zerohover_glide
                                   ? (2.85 + 2.35 * w_v_hi + 1.35 * w_v_emg_r)
                                   : (1.45 + 1.00 * w_v_hi));
                    const double vb_fast_asds_boost =
                        gnc_v2.use_v82_zerohover_glide
                            ? (5.20 * smoothstep((v_xy_mag_now - 1.6) / 1.1) *
                               smoothstep((h_vref - 1.8) / 1.4))
                            : 0.0;
                    const double vb_brk_lim = deg2rad(
                        vb_brk_base + 0.85 * smoothstep((h_vref - 2.5) / 4.0) +
                        1.80 * w_hi_ov_asds + vb_fast_asds_boost + 1.60 * w_hi_ov_rtls
                    );
                    const double brk_nrm = std::hypot(th_v_brake_v5[0], th_v_brake_v5[1]);
                    if (brk_nrm > vb_brk_lim && brk_nrm > 1e-12) {
                        th_v_brake_v5[0] *= vb_brk_lim / brk_nrm;
                        th_v_brake_v5[1] *= vb_brk_lim / brk_nrm;
                    }
                }

                double wt_taper = 1.0;
                if (gnc_v2.use_structural_filter) {
                    wt_taper =
                        (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_))
                            ? smoothstep((h_vref - 6.8) / 8.5)
                            : smoothstep((h_vref - 12.0) / 10.0);
                    if (vehicle.use_v50_full_thermo_tvc) {
                        const double wt_floor =
                            asds_mode_active_
                                ? 0.92
                                : std::max(
                                      0.68 +
                                          0.24 * std::max(
                                                     smoothstep((v_xy_mag_now - 0.18) / 0.25),
                                                     smoothstep((r_xy - 0.85) / 0.65)
                                                 ),
                                      wt_hi_lift_r
                                  );
                        wt_taper = std::max(wt_floor, wt_taper);
                    }
                    const double arm_cp = vehicle.pressure_center_descent_m - vehicle.gear_foot_station_m;
                    const double k_rot = std::max(
                        2.0 * vehicle.gear_per_leg_stiffness_n_m *
                                (vehicle.gear_half_span_m * vehicle.gear_half_span_m) -
                            mass * g_loc * (cg - vehicle.gear_foot_station_m),
                        250'000.0
                    );
                    const Vec2 f_wind_xy{
                        ba0.f_world_n[0] + 0.5 * mass * land_bxy_smooth_[0],
                        ba0.f_world_n[1] + 0.5 * mass * land_bxy_smooth_[1],
                    };
                    const double arm_fin = vehicle.fin_station_m - vehicle.gear_foot_station_m;
                    Vec2 th_eq_xy{
                        (arm_cp * f_wind_xy[0] + arm_fin * fa0_f_w[0]) / k_rot,
                        (arm_cp * f_wind_xy[1] + arm_fin * fa0_f_w[1]) / k_rot,
                    };
                    const double eq_nrm = std::hypot(th_eq_xy[0], th_eq_xy[1]);
                    const double eq_cap = deg2rad(
                        (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_)) ? 0.55 : 1.10
                    );
                    if (eq_nrm > eq_cap && eq_nrm > 1e-12) {
                        th_eq_xy[0] *= eq_cap / eq_nrm;
                        th_eq_xy[1] *= eq_cap / eq_nrm;
                    }
                    if (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_)) {
                        const double v_eq_spd = std::hypot(v_rel_xy[0], v_rel_xy[1]);
                        const double eq_sc = 1.0 - smoothstep((v_eq_spd - 0.14) / 0.30);
                        th_eq_xy[0] *= eq_sc;
                        th_eq_xy[1] *= eq_sc;
                    }
                    double wt_taper_rtls = wt_taper;
                    if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                        w_hw_ctrl_vb > 1e-6) {
                        const double wt_dot_v_r =
                            vb_wind_trim_xy_[0] * v_xy[0] + vb_wind_trim_xy_[1] * v_xy[1];
                        const double p_dot_v_wt_r = p_xy[0] * v_xy[0] + p_xy[1] * v_xy[1];
                        const double p_pred_dot_v_r =
                            (p_xy[0] + 1.8 * v_xy[0]) * v_xy[0] +
                            (p_xy[1] + 1.8 * v_xy[1]) * v_xy[1];
                        const double p_gate_dot_r =
                            v90_vb_rtls ? std::max(p_dot_v_wt_r, p_pred_dot_v_r) : p_dot_v_wt_r;
                        const double v_dot_a_wt_r =
                            v_xy[0] * a_pred_xy[0] + v_xy[1] * a_pred_xy[1];
                        if (wt_dot_v_r > 0.003 &&
                            (v_xy_mag_now > 0.35 ||
                             (v_xy_mag_now > 0.20 && v_dot_a_wt_r > 0.02))) {
                            double fast_wt_gate_r =
                                smoothstep((v_xy_mag_now - 1.25) / 0.55) *
                                smoothstep((h_vref - 3.5) / 1.5);
                            if (v90_vb_rtls) {
                                // Do not suppress upwind wind-trim while far off-pad and still
                                // predicted short of pad (fighting headwind toward pad).
                                fast_wt_gate_r *=
                                    1.0 - smoothstep((r_xy - 3.6) / 1.4) *
                                              (1.0 - smoothstep((p_pred_dot_v_r + 1.5) / 1.5));
                            }
                            const double w_out_gate_r = std::max({
                                smoothstep((p_gate_dot_r - 0.05) / 0.25),
                                1.0 - smoothstep((r_xy - 1.30) / 0.25),
                                fast_wt_gate_r,
                            });
                            const double w_v_wt_r =
                                (v_dot_a_wt_r > 0.02)
                                    ? std::max(
                                          smoothstep((v_xy_mag_now - 0.35) / 0.35),
                                          smoothstep((v_xy_mag_now - 0.20) / 0.22) *
                                              smoothstep((v_dot_a_wt_r - 0.02) / 0.06)
                                      )
                                    : smoothstep((v_xy_mag_now - 0.35) / 0.35);
                            wt_taper_rtls *=
                                1.0 - 0.85 * w_hw_ctrl_vb * w_out_gate_r * w_v_wt_r *
                                          smoothstep((wt_dot_v_r - 0.003) / 0.015);
                        }
                    }
                    vb_dir_xy = {
                        vb_wind_trim_xy_[0] * wt_taper_rtls + th_eq_xy[0] * (1.0 - wt_taper_rtls) +
                            th_vb_mid[0] + th_v_brake_v5[0],
                        vb_wind_trim_xy_[1] * wt_taper_rtls + th_eq_xy[1] * (1.0 - wt_taper_rtls) +
                            th_vb_mid[1] + th_v_brake_v5[1],
                    };
                    if (vehicle.rcs_proportional_mode && (!asds_mode_active_) && h_vref < 8.5) {
                        // Smooth final-8.5m vector-norm verticalization when centered & settled
                        // over pad (floor 1.20 deg by h=2.5m -> M90 tilt & contact_rate margin).
                        // Unchoke above h=1.5m when off-pad (r_xy > 1.55m) or braking excess
                        // horizontal speed (v9.0) so lateral braking is not strangled at h=5..2m.
                        const double w_td_vert =
                            (1.0 - smoothstep((h_vref - 1.4) / 3.8)) *
                            (1.0 - smoothstep((v_xy_mag_now - 0.24) / 0.24));
                        const double w_td_settled =
                            (1.0 - smoothstep((h_vref - 2.5) / 6.0)) *
                            (1.0 - smoothstep((v_xy_mag_now - 0.22) / 0.22)) *
                            (1.0 - smoothstep((r_xy - 0.95) / 0.55));
                        const double w_off_pad =
                            std::max(
                                smoothstep((r_xy - (v90_vb_rtls ? 1.80 : 1.55)) / 0.55),
                                v90_vb_rtls ? smoothstep((v_xy_mag_now - 0.65) / 0.55) : 0.0
                            ) *
                            smoothstep((h_vref - 1.50) / 1.20);
                        const double wt_td_pad_v90 =
                            v90_vb_rtls ? std::min(0.30, 0.25 * wt_nrm_deg_r) : 0.0;
                        const double v101_r_td_open =
                            gnc_v2.use_v100_sota_gnc
                                ? (0.60 * smoothstep((r_xy - 1.65) / 0.45) *
                                   (1.0 - smoothstep(
                                              (rad2deg(coords::tilt_angle_rad(est.quat_wxyz)) -
                                               2.10) /
                                              0.45
                                          )))
                                : 0.0;
                        const double td_tilt_cap = deg2rad(
                            std::min(
                                2.90 - 1.25 * w_td_vert + wt_td_pad_v90 + v101_r_td_open,
                                2.90 - 1.70 * w_td_settled + wt_td_pad_v90 + v101_r_td_open
                            ) +
                            6.0 * w_off_pad
                        );
                        const double vb_nrm_td = std::hypot(vb_dir_xy[0], vb_dir_xy[1]);
                        if (vb_nrm_td > td_tilt_cap && vb_nrm_td > 1e-12) {
                            vb_dir_xy[0] *= td_tilt_cap / vb_nrm_td;
                            vb_dir_xy[1] *= td_tilt_cap / vb_nrm_td;
                        }
                    }
                } else if (gnc_v2.use_dual_tank_mass_props) {
                    wt_taper = smoothstep((h_vref - 2.5) / 6.5);
                    vb_dir_xy = {
                        vb_wind_trim_xy_[0] * wt_taper + th_vb_mid[0] + th_v_brake_v5[0],
                        vb_wind_trim_xy_[1] * wt_taper + th_vb_mid[1] + th_v_brake_v5[1],
                    };
                } else {
                    wt_taper = 1.0;
                    vb_dir_xy = {
                        vb_wind_trim_xy_[0] + th_vb_mid[0] + th_v_brake_v5[0],
                        vb_wind_trim_xy_[1] + th_vb_mid[1] + th_v_brake_v5[1],
                    };
                }
                if (asds_mode_active_) {
                    double w_n_align =
                        gnc_v2.use_v82_zerohover_glide
                            ? smoothstep((5.0 - h_vref) / 3.5)
                            : (vehicle.use_v50_full_thermo_tvc
                                   ? smoothstep((14.0 - h_vref) / 8.0)
                                   : smoothstep((26.0 - h_vref) / 14.0));
                    const Vec2 d_tilt_raw{
                        std::atan2(n_d[0], std::max(n_d[2], 0.5)),
                        std::atan2(n_d[1], std::max(n_d[2], 0.5)),
                    };
                    Vec2 d_tilt = d_tilt_raw;
                    const double v_dn_spd = std::hypot(v_xy[0], v_xy[1]);
                    const double dt_lim_rad = deg2rad(
                        vehicle.use_v50_full_thermo_tvc
                            ? (1.75 - 0.70 * smoothstep((v_dn_spd - 0.16) / 0.14))
                            : 1.80
                    );
                    const double dt_nrm = std::hypot(d_tilt[0], d_tilt[1]);
                    if (dt_nrm > dt_lim_rad && dt_nrm > 1e-12) {
                        d_tilt[0] *= dt_lim_rad / dt_nrm;
                        d_tilt[1] *= dt_lim_rad / dt_nrm;
                    }
                    if (vehicle.use_v50_full_thermo_tvc) {
                        const double steep_wave_rel =
                            gnc_v2.use_v82_zerohover_glide
                                ? smoothstep(
                                      (std::hypot(d_tilt_raw[0], d_tilt_raw[1]) - deg2rad(1.6)) /
                                      deg2rad(0.7)
                                  )
                                : 0.0;
                        w_n_align *=
                            1.0 - 0.85 *
                                      (1.0 - 0.70 * steep_wave_rel *
                                                 (1.0 - smoothstep((v_dn_spd - 0.30) / 0.15))) *
                                      smoothstep((v_dn_spd - 0.12) / 0.20);
                        if (gnc_v2.use_v82_zerohover_glide &&
                            (d_tilt[0] * v_xy[0] + d_tilt[1] * v_xy[1]) > 0.0) {
                            w_n_align *=
                                1.0 - (1.0 - 0.80 * steep_wave_rel *
                                                 (1.0 - smoothstep((v_dn_spd - 0.28) / 0.14))) *
                                          smoothstep((v_dn_spd - 0.14) / 0.16);
                        }
                        const double wt_nrm_al =
                            std::hypot(vb_wind_trim_xy_[0], vb_wind_trim_xy_[1]);
                        if (wt_nrm_al > deg2rad(0.6) &&
                            (d_tilt[0] * vb_wind_trim_xy_[0] + d_tilt[1] * vb_wind_trim_xy_[1]) <
                                0.0) {
                            w_n_align *=
                                1.0 - 0.85 * (1.0 - steep_wave_rel) *
                                          smoothstep((wt_nrm_al - deg2rad(0.6)) / deg2rad(0.9));
                        }
                        if (gnc_v2.use_v100_sota_gnc && v_dn_spd > 0.14) {
                            // v10.1 Wave 3: Never tilt WITH a downwind deck slope while sliding
                            // downwind in high wind (prevents s5-disp-041 downwind tilt trap).
                            const double a_wnd_al = std::hypot(a_wind_xy[0], a_wind_xy[1]);
                            if (a_wnd_al > 0.32 &&
                                (d_tilt[0] * a_wind_xy[0] + d_tilt[1] * a_wind_xy[1]) > 0.002) {
                                w_n_align *=
                                    1.0 - 0.92 * smoothstep((v_dn_spd - 0.14) / 0.14) *
                                              smoothstep((a_wnd_al - 0.32) / 0.25);
                            }
                        }
                    }
                    double wt_taper_asds = wt_taper;
                    if (gnc_v2.use_v82_zerohover_glide) {
                        const double wt_dot_v =
                            vb_wind_trim_xy_[0] * v_xy[0] + vb_wind_trim_xy_[1] * v_xy[1];
                        const double p_dot_v_wt = p_xy[0] * v_xy[0] + p_xy[1] * v_xy[1];
                        const double v_dot_a_wt =
                            v_xy[0] * a_pred_xy[0] + v_xy[1] * a_pred_xy[1];
                        if (wt_dot_v > 0.003 &&
                            (v_xy_mag_now > 0.35 || (v_xy_mag_now > 0.20 && v_dot_a_wt > 0.02))) {
                            const double w_out_gate = std::max({
                                smoothstep((p_dot_v_wt - 0.05) / 0.25),
                                1.0 - smoothstep((r_xy - 1.30) / 0.25),
                                smoothstep((v_xy_mag_now - 1.25) / 0.55) *
                                    smoothstep((h_vref - 3.5) / 1.5),
                            });
                            const double w_v_wt =
                                (v_dot_a_wt > 0.02)
                                    ? std::max(
                                          smoothstep((v_xy_mag_now - 0.35) / 0.35),
                                          smoothstep((v_xy_mag_now - 0.20) / 0.22) *
                                              smoothstep((v_dot_a_wt - 0.02) / 0.06)
                                      )
                                    : smoothstep((v_xy_mag_now - 0.35) / 0.35);
                            wt_taper_asds *=
                                1.0 - 0.85 * w_out_gate * w_v_wt *
                                          smoothstep((wt_dot_v - 0.003) / 0.015);
                        }
                    }
                    Vec2 th_deck_acc{0.0, 0.0};
                    if (gnc_v2.use_v82_zerohover_glide) {
                        const DeckPredictionCpp pr_now = wave_predictor_.predict(est.time_s);
                        const DeckPredictionCpp pr_fwd = wave_predictor_.predict(est.time_s + 0.30);
                        const Vec2 a_deck_xy{
                            (pr_fwd.vel_enu_m_s[0] - pr_now.vel_enu_m_s[0]) / 0.30,
                            (pr_fwd.vel_enu_m_s[1] - pr_now.vel_enu_m_s[1]) / 0.30,
                        };
                        const double w_da =
                            gnc_v2.use_v100_sota_gnc
                                ? (std::max(
                                       smoothstep((h_vref - 0.50) / 1.20),
                                       smoothstep((h_vref - 0.05) / 0.40) *
                                           smoothstep((v_xy_mag_now - 0.16) / 0.14)
                                   ) *
                                   (1.0 - smoothstep((h_vref - 5.5) / 2.5)))
                                : (smoothstep((h_vref - 0.50) / 1.20) *
                                   (1.0 - smoothstep((h_vref - 5.5) / 2.5)));
                        const double da_lim = deg2rad(
                            gnc_v2.use_v100_sota_gnc
                                ? (1.15 + 0.70 * smoothstep((v_xy_mag_now - 0.16) / 0.14))
                                : 1.15
                        );
                        th_deck_acc = {
                            clamp_val(0.85 * a_deck_xy[0] / std::max(a_t_sm, 5.0), -da_lim, da_lim) *
                                w_da,
                            clamp_val(0.85 * a_deck_xy[1] / std::max(a_t_sm, 5.0), -da_lim, da_lim) *
                                w_da,
                        };
                        if ((!is_abort) && h_vref < 5.0 && r_xy < 1.50) {
                            const double t_rem_ft = clamp_val(
                                h_vref / std::max(0.5 * (vz_down + v_td), 0.50), 0.0, 2.20
                            );
                            const DeckPredictionCpp pr_ft =
                                wave_predictor_.predict(est.time_s + t_rem_ft);
                            const Vec3& om_ft = pr_ft.omega_world_rad_s;
                            const double arm_ft_t = std::max(0.0, cg - vehicle.gear_foot_station_m);
                            const double v_ft_pred = std::hypot(
                                v_xy[0] - arm_ft_t * om_ft[1], v_xy[1] + arm_ft_t * om_ft[0]
                            );
                            if (v_ft_pred > 0.25) {
                                const double w_ft_t =
                                    smoothstep((v_ft_pred - 0.25) / 0.14) *
                                    (1.0 - smoothstep((h_vref - 2.4) / 2.6)) *
                                    (1.0 - smoothstep((r_xy - 1.15) / 0.35));
                                const double ft_lim = deg2rad(1.60);
                                const double a_ft_x =
                                    clamp_val(1.25 * (arm_ft_t * om_ft[1] - 0.65 * v_xy[0]), -2.4, 2.4);
                                const double a_ft_y =
                                    clamp_val(1.25 * (-arm_ft_t * om_ft[0] - 0.65 * v_xy[1]), -2.4, 2.4);
                                th_deck_acc[0] +=
                                    clamp_val(a_ft_x / std::max(a_t_sm, 5.0), -ft_lim, ft_lim) * w_ft_t;
                                th_deck_acc[1] +=
                                    clamp_val(a_ft_y / std::max(a_t_sm, 5.0), -ft_lim, ft_lim) * w_ft_t;
                            }
                        }
                    }
                    vb_dir_xy = {
                        vb_wind_trim_xy_[0] * wt_taper_asds + th_vb_mid[0] + th_v_brake_v5[0] +
                            th_deck_acc[0] + d_tilt[0] * w_n_align,
                        vb_wind_trim_xy_[1] * wt_taper_asds + th_vb_mid[1] + th_v_brake_v5[1] +
                            th_deck_acc[1] + d_tilt[1] * w_n_align,
                    };
                    if (vehicle.use_v50_full_thermo_tvc) {
                        const Vec2 rel_d{
                            vb_dir_xy[0] - d_tilt_raw[0], vb_dir_xy[1] - d_tilt_raw[1]
                        };
                        const double rel_nrm = std::hypot(rel_d[0], rel_d[1]);
                        double rel_cap = deg2rad(
                            1.65 + 0.85 * smoothstep((h_vref - 4.5) / 5.0) +
                            0.95 * smoothstep((v_xy_mag_now - 0.18) / 0.24) +
                            (gnc_v2.use_v82_zerohover_glide
                                 ? (2.00 * smoothstep((h_vref - 0.90) / 1.20) + 2.00 * w_hi_ov_asds +
                                    0.90 * smoothstep((v_xy_mag_now - 0.28) / 0.20) *
                                        smoothstep((h_vref - 0.45) / 0.85))
                                 : 0.0)
                        );
                        if (gnc_v2.use_v82_zerohover_glide) {
                            const double dt_raw_deg_r =
                                rad2deg(std::hypot(d_tilt_raw[0], d_tilt_raw[1]));
                            const double steep_rel_w =
                                smoothstep((dt_raw_deg_r - 1.6) / 0.7) *
                                (1.0 - smoothstep((v_xy_mag_now - 0.80) / 0.45));
                            const double rel_fast_emg =
                                3.00 * w_hi_ov_asds +
                                5.20 * smoothstep((v_xy_mag_now - 1.6) / 1.1) *
                                    smoothstep((h_vref - 1.8) / 1.4);
                            const double w_v_brk_rc = smoothstep((v_xy_mag_now - 0.18) / 0.22);
                            double rc_base_deg =
                                (vehicle.rcs_proportional_mode
                                     ? (1.12 + 0.43 * smoothstep((v_xy_mag_now - 0.14) / 0.14) +
                                        0.85 * smoothstep((v_xy_mag_now - 0.36) / 0.20) *
                                            smoothstep((h_vref - 0.18) / 0.42))
                                     : 1.55) +
                                0.70 * w_v_brk_rc;
                            double w_wnd_rc_a = 0.0;
                            if (gnc_v2.use_v100_sota_gnc) {
                                // v10.1 Wave 16: Hold upwind deck-relative trim (up to 2.55 deg,
                                // inside 2.70 deg M90) strictly by wind accel (|a_wind| > 0.44).
                                const double a_wnd_vb_a = std::hypot(a_wind_xy[0], a_wind_xy[1]);
                                w_wnd_rc_a = smoothstep((a_wnd_vb_a - 0.44) / 0.20);
                                rc_base_deg = std::max(rc_base_deg, 1.12 + 1.43 * w_wnd_rc_a);
                            }
                            if (v90_vb_rtls && h_vref < 2.60 && r_xy < 1.50) {
                                const double w_td_rc_a =
                                    (1.0 - smoothstep((h_vref - 1.00) / 1.60)) *
                                    (1.0 - smoothstep((r_xy - 1.15) / 0.35)) *
                                    (1.0 - smoothstep((v_xy_mag_now - 0.90) / 0.60));
                                const double td_rc_floor =
                                    gnc_v2.use_v100_sota_gnc
                                        ? (2.85 - (0.55 - 0.25 * w_wnd_rc_a) * w_td_rc_a)
                                        : (2.85 - 1.00 * w_td_rc_a);
                                rc_base_deg = std::min(rc_base_deg, td_rc_floor);
                            }
                            rel_cap = std::min(
                                rel_cap,
                                deg2rad((rc_base_deg - 0.45 * steep_rel_w * (1.0 - w_v_brk_rc)) +
                                        (4.60 - rc_base_deg) * (1.0 - 0.65 * steep_rel_w) *
                                            smoothstep(
                                                (h_vref - (vehicle.rcs_proportional_mode ? 2.25
                                                                                         : 1.75)) /
                                                (vehicle.rcs_proportional_mode ? 1.50 : 1.35)
                                            ) +
                                        rel_fast_emg)
                            );
                            if (v90_vb_rtls && h_vref < 4.50 && r_xy < 1.45) {
                                const double w_v90_asds_v =
                                    (1.0 - smoothstep((h_vref - 1.80) / 2.70)) *
                                    (1.0 - smoothstep((r_xy - 1.10) / 0.35)) *
                                    (1.0 - smoothstep((v_xy_mag_now - 1.65) / 0.85));
                                const double v90_rel_drop =
                                    gnc_v2.use_v100_sota_gnc ? (2.75 - 0.70 * w_wnd_rc_a) : 2.75;
                                rel_cap = std::min(
                                    rel_cap, deg2rad(4.60 - v90_rel_drop * w_v90_asds_v)
                                );
                            }
                        }
                        if (rel_nrm > rel_cap && rel_nrm > 1e-12) {
                            vb_dir_xy = {
                                d_tilt_raw[0] + rel_d[0] * (rel_cap / rel_nrm),
                                d_tilt_raw[1] + rel_d[1] * (rel_cap / rel_nrm),
                            };
                        }
                    }
                }
                const double vb_v_boost =
                    vehicle.use_v50_full_thermo_tvc
                        ? ((!asds_mode_active_)
                               ? (1.20 * smoothstep((v_xy_mag_now - 0.18) / 0.28))
                               : ((gnc_v2.use_v82_zerohover_glide
                                       ? (0.30 + 0.85 * smoothstep((h_vref - 0.35) / 0.90))
                                       : 0.70) *
                                  smoothstep((v_xy_mag_now - 0.18) / 0.25)))
                        : 0.0;
                const double vb_r_resc =
                    gnc_v2.use_v82_zerohover_glide
                        ? (1.20 * smoothstep((r_xy - 1.85) / 1.5) *
                           smoothstep((h_vref - (asds_mode_active_ ? 3.5 : 2.8)) / 3.2))
                        : 0.0;
                const double vb_fast_cap =
                    gnc_v2.use_v82_zerohover_glide
                        ? ((asds_mode_active_ ? 1.0 : w_hw_ctrl_vb) * 5.20 *
                           smoothstep((v_xy_mag_now - 1.6) / 1.1) *
                           smoothstep((h_vref - 1.8) / 1.4))
                        : 0.0;
                const double vb_wt_pad_rtls =
                    (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_))
                        ? (w_hw_env_vb * (2.40 * smoothstep((wt_nrm_deg_r - 1.8) / 0.8) *
                                          smoothstep((h_vref - 2.3) / 2.2)))
                        : 0.0;
                double vb_cap_deg =
                    (asds_mode_active_ ? 2.65 : 2.55) +
                    (gnc_v2.use_block2_margin_hardening
                         ? (0.95 * smoothstep((std::max(r_xy, r_stop) - 2.5) / 4.0) *
                            smoothstep((h_vref - 4.0) / 4.0))
                         : 0.0) +
                    vb_v_boost + vb_r_resc + 2.00 * w_hi_ov_asds + vb_fast_cap +
                    1.80 * w_hi_ov_rtls + vb_wt_pad_rtls;
                if (gnc_v2.use_v82_zerohover_glide && asds_mode_active_) {
                    const double v101_asds_vb_pad =
                        gnc_v2.use_v100_sota_gnc
                            ? (0.65 *
                               smoothstep((std::hypot(a_wind_xy[0], a_wind_xy[1]) - 0.44) / 0.20))
                            : 0.0;
                    vb_cap_deg = std::min(
                        vb_cap_deg,
                        (vehicle.rcs_proportional_mode
                             ? (2.25 + 0.30 * smoothstep((v_xy_mag_now - 0.15) / 0.15) +
                                v101_asds_vb_pad)
                             : 2.55) +
                            1.50 * smoothstep((h_vref - 0.50) / 0.90) +
                            2.00 * w_hi_ov_asds + 1.50 * smoothstep((h_vref - 2.60) / 2.20) +
                            vb_fast_cap
                    );
                } else if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                           w_hw_env_vb > 1e-6) {
                    const double vb_cap_hw_r =
                        1.70 + 1.80 * smoothstep((h_vref - 1.45) / 1.85) +
                        1.80 * w_hi_ov_rtls + 1.50 * smoothstep((h_vref - 2.60) / 2.20) +
                        vb_fast_cap + vb_wt_pad_rtls;
                    vb_cap_deg = (1.0 - w_hw_env_vb) * vb_cap_deg +
                                 w_hw_env_vb * std::min(vb_cap_deg, vb_cap_hw_r);
                }
                if (vehicle.rcs_proportional_mode && (!asds_mode_active_)) {
                    const double wt_td_cap_v90 =
                        v90_vb_rtls ? std::min(0.30, 0.25 * wt_nrm_deg_r) : 0.0;
                    const double v101_wnd_td_add =
                        gnc_v2.use_v100_sota_gnc
                            ? (0.85 *
                               smoothstep((std::hypot(a_wind_xy[0], a_wind_xy[1]) - 0.45) / 0.30) *
                               std::max(
                                   smoothstep((v_xy_mag_now - 0.10) / 0.16),
                                   smoothstep((r_xy - 1.70) / 0.40)
                               ))
                            : 0.0;
                    const double vb_td_cap_r =
                        1.45 + wt_td_cap_v90 + v101_wnd_td_add +
                        1.95 * smoothstep((h_vref - 1.50) / 1.80) +
                        1.40 * smoothstep((v_xy_mag_now - 0.25) / 0.25) +
                        1.80 * smoothstep((r_xy - 1.90) / 0.70) +
                        (v90_vb_rtls ? (3.80 * smoothstep((v_xy_mag_now - 1.25) / 0.85) *
                                        smoothstep((h_vref - 1.80) / 1.50))
                                     : 0.0);
                    vb_cap_deg = std::min(vb_cap_deg, vb_td_cap_r);
                }
                const double vb_cap_rad = deg2rad(vb_cap_deg);
                const double vb_nrm = std::hypot(vb_dir_xy[0], vb_dir_xy[1]);
                if (vb_nrm > vb_cap_rad && vb_nrm > 1e-12) {
                    vb_dir_xy[0] *= vb_cap_rad / vb_nrm;
                    vb_dir_xy[1] *= vb_cap_rad / vb_nrm;
                }

                const double eff_rcs_xy_vb = vehicle.eff_rcs_xy_max();
                const double ax_lim_rcs = 0.90 * eff_rcs_xy_vb / std::max(lever * mass, 1.0);
                double closing = 0.0;
                if (gnc_v2.use_structural_filter) {
                    const double v_ground_safe =
                        gnc_v2.use_block2_margin_hardening
                            ? (0.06 + 0.42 * ax_lim_rcs * std::max(t_rem - 0.55, 0.0))
                            : (0.10 + 0.65 * ax_lim_rcs * std::max(t_rem - 0.35, 0.0));
                    const double v_deck_cap =
                        gnc_v2.use_v82_zerohover_glide
                            ? (0.05 +
                               (asds_mode_active_
                                    ? (0.55 * w_slow_asds_vb * smoothstep((r_xy - 1.48) / 0.42) *
                                       smoothstep((h_vref - 0.7) / 0.8))
                                    : 0.0) +
                               3.2 * smoothstep((h_vref - 1.8) / 2.4))
                            : (0.08 + 3.2 * smoothstep((h_vref - 0.5) / 1.8));
                    closing = std::min({
                        0.65 * r_xy,
                        std::sqrt(2.0 * 0.55 * ax_lim_rcs * r_xy),
                        v_ground_safe,
                        v_deck_cap,
                    });
                    if (gnc_v2.use_v82_zerohover_glide && asds_mode_active_) {
                        const double w_far_ndg =
                            smoothstep((r_xy - 2.15) / 0.65) *
                            smoothstep((h_vref - 0.35) / 0.50) *
                            (1.0 - smoothstep((h_vref - 1.80) / 0.80));
                        const double v_in_nudge_v82 =
                            (0.42 + 0.28 * w_far_ndg) *
                            (1.0 - smoothstep((v_xy_mag_now - (0.36 + 0.26 * w_far_ndg)) / 0.16)) *
                            smoothstep((r_xy - 1.40) / 0.45) * smoothstep((h_vref - 0.10) / 0.35);
                        closing = std::max(closing, v_in_nudge_v82);
                    }
                    if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) && (!is_abort)) {
                        const double v_in_nudge_rtls =
                            0.38 * (1.0 - smoothstep((v_xy_mag_now - 0.30) / 0.12)) *
                            smoothstep((r_xy - 1.50) / 0.35) * smoothstep((h_vref - 0.12) / 0.35);
                        const double v_in_far_v90 =
                            v90_vb_rtls
                                ? (0.72 * (1.0 - smoothstep((v_xy_mag_now - 0.62) / 0.22)) *
                                   smoothstep((r_xy - 1.70) / 0.45) *
                                   smoothstep((h_vref - 0.30) / 0.55))
                                : 0.0;
                        closing = std::max({closing, v_in_nudge_rtls, v_in_far_v90});
                    }
                    if (gnc_v2.use_v100_sota_gnc && (!is_abort) && r_xy > 1.35 && h_vref > 0.10) {
                        // v10.1 Wave 6/16: Kinematic stopping-distance approach curve without
                        // self-defeating v_xy shutoff; RTLS holds approach down to h=0.35 m
                        // when off-pad (closes r36-c019/r19-c032/r20-c023 cleanly below 1.90 m).
                        const double v_hi_101 =
                            asds_mode_active_
                                ? (1.55 * smoothstep((h_vref - 0.55) / 2.20) *
                                   smoothstep((r_xy - 1.55) / 1.45))
                                : (2.15 * smoothstep((h_vref - 0.35) / 1.65) *
                                   smoothstep((r_xy - 1.55) / 1.35));
                        const double v_lo_101 =
                            (asds_mode_active_
                                 ? 0.34
                                 : (0.38 + 0.06 * smoothstep((r_xy - 1.80) / 0.35))) *
                            smoothstep((h_vref - 0.10) / 0.25);
                        const double v_stop_101 =
                            std::sqrt(2.0 * 0.72 * ax_lim_rcs * std::max(0.0, r_xy - 0.85));
                        double v_close_101 =
                            std::min({0.78 * r_xy, std::max(0.38, v_stop_101), v_lo_101 + v_hi_101}) *
                            smoothstep((r_xy - 1.35) / 0.40);
                        if ((!asds_mode_active_) && h_vref < 3.0 && r_xy < 1.95) {
                            const double a_wnd_in_rc =
                                -(p_xy[0] * a_wind_xy[0] + p_xy[1] * a_wind_xy[1]) / r_xy;
                            const double w_tw_in_rc =
                                smoothstep((a_wnd_in_rc - 0.22) / 0.20) *
                                (1.0 - smoothstep((r_xy - 1.65) / 0.30)) *
                                (1.0 - smoothstep((h_vref - 1.60) / 1.40));
                            v_close_101 *= (1.0 - w_tw_in_rc);
                        }
                        closing = std::max(closing, v_close_101);
                    }
                } else {
                    const double v_ground_safe = 0.14 + 0.85 * ax_lim_rcs * std::max(t_rem - 0.25, 0.0);
                    const double v_deck_cap = 0.08 + 3.4 * smoothstep((h_vref - 0.5) / 1.65);
                    closing = std::min({
                        0.82 * r_xy,
                        std::sqrt(2.0 * 0.85 * ax_lim_rcs * r_xy),
                        v_ground_safe,
                        v_deck_cap,
                    });
                }
                Vec2 des_v_xy{0.0, 0.0};
                if (!is_abort && r_xy > 1e-4) {
                    des_v_xy = {(-p_xy[0] / r_xy) * closing, (-p_xy[1] / r_xy) * closing};
                }
                if (gnc_v2.use_v82_zerohover_glide && asds_mode_active_ && (!is_abort) &&
                    h_vref < (gnc_v2.use_v100_sota_gnc ? 7.5 : 3.0) &&
                    r_xy < (gnc_v2.use_v100_sota_gnc ? 2.20 : 1.50)) {
                    const double t_rem_ff = clamp_val(
                        h_vref / std::max(0.5 * (vz_down + v_td), 0.50),
                        0.0,
                        gnc_v2.use_v100_sota_gnc ? 3.0 : 1.50
                    );
                    const DeckPredictionCpp pr_td = wave_predictor_.predict(est.time_s + t_rem_ff);
                    const Vec3& om_td = pr_td.omega_world_rad_s;
                    const double arm_ft = std::max(0.0, cg - vehicle.gear_foot_station_m);
                    const double w_ff =
                        gnc_v2.use_v100_sota_gnc
                            ? ((1.0 - smoothstep((h_vref - 3.5) / 4.0)) *
                               (1.0 - smoothstep((r_xy - 1.50) / 0.70)))
                            : ((1.0 - smoothstep((h_vref - 1.2) / 1.8)) *
                               (1.0 - smoothstep((r_xy - 1.15) / 0.35)));
                    const double v_ff_cap =
                        gnc_v2.use_v100_sota_gnc ? 0.42 : (v90_vb_rtls ? 0.36 : 0.28);
                    const double k_ff_arm = v90_vb_rtls ? 0.95 : 0.85;
                    double vx_ff = clamp_val(k_ff_arm * arm_ft * om_td[1], -v_ff_cap, v_ff_cap);
                    double vy_ff = clamp_val(-k_ff_arm * arm_ft * om_td[0], -v_ff_cap, v_ff_cap);
                    if (gnc_v2.use_v100_sota_gnc) {
                        // v10.1 Wave 5: Wind-safe foot-swing FF never accelerates downwind into
                        // gale wind (prevents -4.76 m/s^2 downwind slam on s3-sens-007).
                        const double a_wnd_ff = std::hypot(a_wind_xy[0], a_wind_xy[1]);
                        if (a_wnd_ff > 0.35) {
                            const double ux_wf = a_wind_xy[0] / a_wnd_ff;
                            const double uy_wf = a_wind_xy[1] / a_wnd_ff;
                            const double proj_wf = vx_ff * ux_wf + vy_ff * uy_wf;
                            if (proj_wf > 0.0) {
                                const double w_prjf = smoothstep((a_wnd_ff - 0.35) / 0.20);
                                vx_ff -= w_prjf * proj_wf * ux_wf;
                                vy_ff -= w_prjf * proj_wf * uy_wf;
                            }
                        }
                    }
                    des_v_xy[0] += w_ff * vx_ff;
                    des_v_xy[1] += w_ff * vy_ff;
                }
                if (is_abort) {
                    vb_dir_xy = {vb_wind_trim_xy_[0] * wt_taper, vb_wind_trim_xy_[1] * wt_taper};
                }
                const double k_vb =
                    gnc_v2.use_block2_margin_hardening
                        ? (((gnc_v2.use_v70_ground_vortex_ff && asds_mode_active_)
                                ? 4.7
                                : (3.7 + 1.0 * w_hw_ctrl_vb)) +
                           (gnc_v2.use_v82_zerohover_glide
                                ? ((asds_mode_active_ ? 1.0 : w_hw_ctrl_vb) * 3.2 *
                                   smoothstep((v_xy_mag_now - 0.18) / 0.20) *
                                   (1.0 - smoothstep((h_vref - 3.5) / 1.5)) +
                                   ((v90_vb_rtls && asds_mode_active_)
                                        ? ((gnc_v2.use_v100_sota_gnc ? 1.8 : 3.0) *
                                           smoothstep((v_xy_mag_now - 0.14) / 0.14) *
                                           (1.0 - smoothstep((h_vref - 2.0) / 1.5)))
                                        : 0.0))
                                : 0.0) +
                           0.9 * smoothstep((h_vref - 1.5) / 4.0))
                        : (3.2 + 0.8 * smoothstep((h_vref - 1.5) / 4.0));
                Vec2 v_xy_vb = v_xy;
                if (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_) &&
                    vb_v_hist_cnt_ > 0) {
                    // 8-tap (0.16 s @ 50 Hz) FIR notch placing exact zeros at 6.25 Hz (Flex 1)
                    // and 12.5 Hz (Flex 2) so IMU flex bending never drives a VB TVC+RCS cycle.
                    double sx_vb = 0.0;
                    double sy_vb = 0.0;
                    for (std::size_t k_vb_i = 0; k_vb_i < vb_v_hist_cnt_; ++k_vb_i) {
                        sx_vb += vb_v_hist_[k_vb_i][0];
                        sy_vb += vb_v_hist_[k_vb_i][1];
                    }
                    const double inv_cnt_vb = 1.0 / static_cast<double>(vb_v_hist_cnt_);
                    v_xy_vb = {sx_vb * inv_cnt_vb, sy_vb * inv_cnt_vb};
                } else if (gnc_v2.use_v100_sota_gnc && asds_mode_active_ && vb_v_hist_cnt_ > 0) {
                    // v10.1 Wave 6: Full 8-tap (0.16 s @ 50 Hz) FIR notch placing exact zeros at
                    // 6.25 Hz (Flex 1) and 12.5 Hz (Flex 2) on ASDS RCS loop (only 3 deg phase
                    // lag at 0.12 Hz wave frequency; destroys 6.5 Hz Flex-1 limit cycle on s3-007).
                    double sx_a = 0.0;
                    double sy_a = 0.0;
                    for (std::size_t k_a = 0; k_a < vb_v_hist_cnt_; ++k_a) {
                        sx_a += vb_v_hist_[k_a][0];
                        sy_a += vb_v_hist_[k_a][1];
                    }
                    const double inv_a = 1.0 / static_cast<double>(vb_v_hist_cnt_);
                    v_xy_vb = {sx_a * inv_a, sy_a * inv_a};
                }
                a_xy_cmd = {k_vb * (des_v_xy[0] - v_xy_vb[0]), k_vb * (des_v_xy[1] - v_xy_vb[1])};
                const double a_nrm = std::hypot(a_xy_cmd[0], a_xy_cmd[1]);
                const double a_vb_cap =
                    gnc_v2.use_v82_zerohover_glide
                        ? (3.5 + (asds_mode_active_ ? 1.0 : w_hw_ctrl_vb) * 1.6 *
                                     smoothstep((v_xy_mag_now - 0.25) / 0.25))
                        : 3.5;
                if (a_nrm > a_vb_cap) {
                    a_xy_cmd[0] *= a_vb_cap / a_nrm;
                    a_xy_cmd[1] *= a_vb_cap / a_nrm;
                }
                if (gnc_v2.use_v82_zerohover_glide && (!is_abort)) {
                    // v8.2: Crisp monotonic terminal descent (h <= 8.0 m, zero hover / zero climb!)
                    // v9.0 RTLS (4.2 m leg): flare datum 0.34 m with smoothstep a_vb_ff->0 at h_vb_flare=0
                    // so constant-vz final 0.34 m descent never commands +1.45 m/s^2 upward climb!
                    const double h_vb_flare =
                        asds_mode_active_
                            ? h_vref
                            : std::max(0.0, h_vref - (vehicle.rcs_proportional_mode ? 0.34 : 0.16));
                    const double v_vb_ref =
                        std::sqrt(v_td * v_td + 2.0 * a_vb_nom_v82 * h_vb_flare);
                    const double a_vb_ff =
                        (vehicle.rcs_proportional_mode && (!asds_mode_active_))
                            ? (a_vb_nom_v82 * smoothstep(h_vb_flare / 0.20))
                            : a_vb_nom_v82;
                    const double a_vb_req = std::max(
                        a_vb_ff,
                        (vz_down * vz_down - v_td * v_td) / (2.0 * std::max(h_vb_flare, 0.25))
                    );
                    az_net = clamp_val(
                        a_vb_req + 2.2 * (vz_down - v_vb_ref),
                        std::max(-3.0, t_min_1 / mass - g_loc),
                        a_max_1_net
                    );
                    double vz_floor_v82 = std::max(0.85 * v_td, 0.42);
                    if (gnc_v2.use_v100_sota_gnc) {
                        const double a_wnd_cm = std::hypot(a_wind_xy[0], a_wind_xy[1]);
                        const double v_rel_cm = std::hypot(v_xy[0], v_xy[1]);
                        const double tl_cm_deg =
                            asds_mode_active_
                                ? rad2deg(std::acos(clamp_val(
                                      r_wb[2] * n_d[0] + r_wb[5] * n_d[1] + r_wb[8] * n_d[2],
                                      -1.0,
                                      1.0
                                  )))
                                : rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
                        const double om_cm_deg =
                            asds_mode_active_
                                ? rad2deg(std::hypot(om_w[0] - om_d_w[0], om_w[1] - om_d_w[1]))
                                : rad2deg(std::hypot(est.omega_body_rad_s[0],
                                                     est.omega_body_rad_s[1]));
                        const double a_wnd_gate_cm = asds_mode_active_ ? 0.75 : 0.78;
                        const double v_dot_a_run =
                            v_xy[0] * a_pred_xy[0] + v_xy[1] * a_pred_xy[1];
                        const bool wind_runaway =
                            (a_wnd_cm > a_wnd_gate_cm && om_cm_deg < 0.45 && h_vref > 0.55 &&
                             h_vref < 1.45 && r_xy < 1.45 && v_rel_cm > 0.24 &&
                             v_dot_a_run > 0.06 && tl_cm_deg < 2.40);
                        if ((!vb_td_committed_) && a_wnd_cm > a_wnd_gate_cm && om_cm_deg < 0.45 &&
                            h_vref > 0.55 &&
                            ((h_vref < 1.35 && v_rel_cm < 0.20 && r_xy < 1.25 && tl_cm_deg < 2.20) ||
                             wind_runaway)) {
                            vb_td_committed_ = true;
                        } else if (vb_td_committed_ &&
                                   ((h_vref >= 0.85 &&
                                     (r_xy > 1.55 || (v_rel_cm > 0.45 && v_dot_a_run <= 0.02))) ||
                                    (h_vref >= 0.55 && om_cm_deg > 0.65))) {
                            vb_td_committed_ = false;
                        }
                        if (vb_td_committed_) {
                            // v10.1 Wave 22 Commit-to-Touchdown: smooth proportional vz tracking
                            // with vz_floor_v82 kept 0.14 m/s below setpoint so the hard anti-hover
                            // relay never chatters bang-bang against az_cm (fixes s5-disp-119).
                            const double vz_cm_tgt =
                                asds_mode_active_
                                    ? (0.72 + 0.22 * smoothstep((a_wnd_cm - 0.75) / 0.25))
                                    : (0.72 + 0.20 * smoothstep((a_wnd_cm - 0.78) / 0.25));
                            vz_floor_v82 = std::max(vz_floor_v82, vz_cm_tgt - 0.14);
                            const double az_cm = clamp_val(
                                (asds_mode_active_ ? 2.5 : 3.0) * (-vz_cm_tgt - vz_eff),
                                std::max(-3.0, t_min_1 / mass - g_loc),
                                a_max_1_net
                            );
                            az_net = std::min(az_net, az_cm);
                        }
                    }
                    if ((!vb_td_committed_) && h_vref > 0.15 &&
                        h_vref < (asds_mode_active_ ? 4.8 : 4.9) &&
                        est.main_propellant_kg > 1'500.0) {
                        double v_rel_vb_h = std::hypot(v_xy[0], v_xy[1]);
                        if (asds_mode_active_ && r_xy < 1.35 && h_vref < 2.2) {
                            const double t_rem_vm = clamp_val(
                                h_vref / std::max(0.5 * (vz_down + v_td), 0.50), 0.0, 1.80
                            );
                            const DeckPredictionCpp pr_vm =
                                wave_predictor_.predict(est.time_s + t_rem_vm);
                            const Vec3& om_vm = pr_vm.omega_world_rad_s;
                            const double arm_vm = std::max(0.0, cg - vehicle.gear_foot_station_m);
                            const double v_ft_vm = std::hypot(
                                v_xy[0] - arm_vm * om_vm[1], v_xy[1] + arm_vm * om_vm[0]
                            );
                            v_rel_vb_h = std::max(v_rel_vb_h, 0.90 * v_ft_vm);
                        }
                        const double r_pred_1s =
                            std::hypot(p_xy[0] + 1.0 * v_xy[0], p_xy[1] + 1.0 * v_xy[1]);
                        const double p_dot_v_vb = p_xy[0] * v_xy[0] + p_xy[1] * v_xy[1];
                        const double r_p1_thr =
                            asds_mode_active_
                                ? ((p_dot_v_vb > 0.05) ? 1.85 : 2.60)
                                : ((p_dot_v_vb > 0.05) ? 1.82 : 2.40);
                        const double el_lb_vb =
                            has_landing_started
                                ? std::max(0.0, est.time_s - landing_started_s)
                                : 0.0;
                        const double w_lb_ok =
                            asds_mode_active_
                                ? (1.0 - smoothstep((el_lb_vb - 33.40) / 0.80))
                                : (1.0 - smoothstep((el_lb_vb - 29.5) / 0.8));
                        const double w_out_td_stop =
                            smoothstep((r_xy - (asds_mode_active_ ? 1.72 : 1.40)) / 0.35) *
                            smoothstep((p_dot_v_vb - 0.05) / 0.25) *
                            (1.0 - smoothstep((h_vref - 1.05) / 0.65));
                        const double w_vh_mod =
                            smoothstep((v_rel_vb_h - (asds_mode_active_ ? 0.28 : 0.36)) / 0.16) *
                            (1.0 - smoothstep((h_vref - (asds_mode_active_ ? 4.0 : 4.1)) / 0.8)) *
                            (1.0 - smoothstep((r_pred_1s - r_p1_thr) / 0.65)) *
                            (1.0 - w_out_td_stop) *
                            (asds_mode_active_ ? w_lb_ok : 1.0);
                        if (w_vh_mod > 1e-4) {
                            const double w_hi_h = smoothstep((h_vref - 1.24) / 0.22);
                            const double v_fast_thr =
                                asds_mode_active_
                                    ? (0.30 + 0.09 * smoothstep((el_lb_vb - 32.2) / 1.0))
                                    : 0.40;
                            const double v_dot_a_sl =
                                asds_mode_active_
                                    ? (v_xy[0] * a_pred_xy[0] + v_xy[1] * a_pred_xy[1])
                                    : ((1.0 - w_hw_ctrl_vb) *
                                           (v_xy[0] * a_t_sm *
                                                (tilt_x - vb_wind_trim_xy_[0] * 0.92) +
                                            v_xy[1] * a_t_sm *
                                                (tilt_y - vb_wind_trim_xy_[1] * 0.92)) +
                                       w_hw_ctrl_vb *
                                           (v_xy[0] * a_pred_xy[0] + v_xy[1] * a_pred_xy[1]));
                            const double v_dot_a_sl_eff =
                                v_dot_a_sl -
                                0.38 * v_rel_vb_h *
                                    (1.0 - smoothstep((std::hypot(tilt_x, tilt_y) - deg2rad(1.4)) /
                                                      deg2rad(0.8)));
                            const double w_slingshot =
                                (asds_mode_active_ ? 1.0 : w_hw_ctrl_vb) *
                                smoothstep((v_dot_a_sl_eff - 0.04) / 0.12) *
                                (1.0 - smoothstep((h_vref - 1.15) / 0.40));
                            const double w_fast_lo =
                                smoothstep((v_rel_vb_h - v_fast_thr) / 0.11) * (1.0 - w_hi_h) *
                                (1.0 - w_slingshot) * w_lb_ok;
                            const double vz_lo_tgt =
                                asds_mode_active_
                                    ? (-0.56 + 0.34 * w_fast_lo)
                                    : (v90_vb_rtls ? -0.46 : (-0.44 + 0.22 * w_fast_lo));
                            const double vz_hi_tgt = asds_mode_active_ ? -1.32 : -1.26;
                            const double vz_tgt_v82 =
                                (1.0 - w_hi_h) * vz_lo_tgt + w_hi_h * vz_hi_tgt;
                            const double k_az_vh = (w_fast_lo > 0.05) ? 4.5 : 2.6;
                            const double az_vh_v82 = clamp_val(
                                k_az_vh * (vz_tgt_v82 - vz_eff),
                                std::max(-3.0, t_min_1 / mass - g_loc),
                                a_max_1_net
                            );
                            az_net = (1.0 - w_vh_mod) * az_net + w_vh_mod * az_vh_v82;
                            if (w_fast_lo > 0.05 && (!(v90_vb_rtls && (!asds_mode_active_)))) {
                                vz_floor_v82 = std::min(vz_floor_v82, 0.16);
                                asds_vh_hold = true;
                            }
                        }
                        const double pp_lb_add =
                            asds_mode_active_ ? (1.50 * smoothstep((r_xy - 2.15) / 0.45)) : 0.0;
                        if (asds_mode_active_ && h_vref > 0.20 && h_vref < 2.2 && r_xy > 1.75 &&
                            p_dot_v_vb <= 0.15 && el_lb_vb < (32.5 + pp_lb_add)) {
                            const double v_pp_thr =
                                0.42 + 0.65 * smoothstep((r_xy - 2.15) / 0.65);
                            const double w_pp =
                                smoothstep((r_xy - 1.75) / 0.35) *
                                (1.0 - smoothstep((h_vref - 1.50) / 0.70)) *
                                (1.0 - smoothstep((p_dot_v_vb - 0.00) / 0.15)) *
                                (1.0 - smoothstep((v_rel_vb_h - v_pp_thr) / 0.14)) *
                                (1.0 - smoothstep((el_lb_vb - (31.5 + pp_lb_add)) / 1.0));
                            if (w_pp > 1e-4) {
                                const double w_pp_r_wide = smoothstep((r_xy - 2.05) / 0.45);
                                const double h_pp_0 = 1.38 - 0.23 * w_pp_r_wide;
                                const double h_pp_sp = 0.30 + 0.25 * w_pp_r_wide;
                                const double vz_pp_tgt =
                                    -0.42 - 0.72 * smoothstep((h_vref - h_pp_0) / h_pp_sp);
                                const double k_az_pp = 3.0 - 0.9 * w_pp_r_wide;
                                const double az_pp = clamp_val(
                                    k_az_pp * (vz_pp_tgt - vz_eff),
                                    std::max(-3.0, t_min_1 / mass - g_loc),
                                    a_max_1_net
                                );
                                az_net = (1.0 - w_pp) * az_net + w_pp * az_pp;
                            }
                        }
                        if (asds_mode_active_ && h_vref > 1.45 && h_vref < 4.95 && r_xy > 2.45 &&
                            p_dot_v_vb < 0.0 && el_lb_vb < 34.0) {
                            const double w_pp_far =
                                smoothstep((r_xy - 2.45) / 0.75) *
                                smoothstep((h_vref - 1.45) / 0.60) *
                                (1.0 - smoothstep((h_vref - 4.10) / 0.85)) *
                                smoothstep((-p_dot_v_vb - 0.15) / 0.90) *
                                (1.0 - smoothstep((el_lb_vb - 33.0) / 1.0));
                            if (w_pp_far > 1e-4 && vz_eff < -1.16 &&
                                est.vel_enu_m_s[2] < -1.16) {
                                const double az_pp_far = clamp_val(
                                    2.2 * (-1.16 - vz_eff),
                                    std::max(-3.0, t_min_1 / mass - g_loc),
                                    a_max_1_net
                                );
                                az_net = (1.0 - w_pp_far) * az_net + w_pp_far * az_pp_far;
                            }
                        }
                        if ((!asds_mode_active_) && h_vref > 0.25 &&
                            h_vref < (gnc_v2.use_v100_sota_gnc ? 2.4 : 2.6) &&
                            r_xy > (gnc_v2.use_v100_sota_gnc ? 1.65 : 1.75) &&
                            p_dot_v_vb <= 0.15 &&
                            el_lb_vb < (gnc_v2.use_v100_sota_gnc ? 28.5 : 28.0)) {
                            const double v_pp_r_lim =
                                gnc_v2.use_v100_sota_gnc
                                    ? (0.45 + 0.55 * smoothstep((r_xy - 2.00) / 0.80))
                                    : 0.40;
                            const double w_pp_r =
                                smoothstep((r_xy - (gnc_v2.use_v100_sota_gnc ? 1.65 : 1.75)) / 0.30) *
                                (1.0 - smoothstep((h_vref - (gnc_v2.use_v100_sota_gnc ? 1.65 : 1.80)) /
                                                  (gnc_v2.use_v100_sota_gnc ? 0.75 : 0.80))) *
                                (1.0 - smoothstep((p_dot_v_vb - 0.00) / 0.15)) *
                                (1.0 - smoothstep((v_rel_vb_h - v_pp_r_lim) /
                                                  (gnc_v2.use_v100_sota_gnc ? 0.14 : 0.12))) *
                                (1.0 - smoothstep((el_lb_vb - (gnc_v2.use_v100_sota_gnc ? 27.5 : 27.0)) / 1.0));
                            if (w_pp_r > 1e-4) {
                                // v10.1 Wave 3: Mirror ASDS zero-hover ramp: strictly <= -1.30 m/s
                                // whenever h_vref >= 1.40 m (zero hover_duration_s above 1.5 m),
                                // flaring smoothly to -0.42 m/s below h = 1.10 m for final pull.
                                const double vz_pp_r_tgt =
                                    gnc_v2.use_v100_sota_gnc
                                        ? (-0.42 - 0.88 * smoothstep((h_vref - 1.05) / 0.35))
                                        : -0.48;
                                const double az_pp_r = clamp_val(
                                    3.0 * (vz_pp_r_tgt - vz_eff),
                                    std::max(-3.0, t_min_1 / mass - g_loc),
                                    a_max_1_net
                                );
                                az_net = (1.0 - w_pp_r) * az_net + w_pp_r * az_pp_r;
                            }
                        }
                    }
                    if (vz_down <= vz_floor_v82) {
                        az_net = std::min(0.0, t_min_1 / mass - g_loc);
                    }
                } else if (asds_mode_active_ && gnc_v2.use_v70_ground_vortex_ff && (!is_abort) &&
                    h_vref > 0.30 && h_vref < 8.0 && est.main_propellant_kg > 1'500.0 &&
                    has_vb_started && (est.time_s - vb_started_s) < 12.0) {
                    const double v_rel_vb_h = std::hypot(v_xy[0], v_xy[1]);
                    const double t_min_eff_vb =
                        (t_min_1 + mass * std::max(0.0, land_bz_smooth_)) /
                        std::max(mass * g_loc, 1.0);
                    const double w_t_ok = 1.0 - smoothstep((t_min_eff_vb - 0.90) / 0.04);
                    const double w_vh_part =
                        (r_xy < 1.35 && h_vref < 5.0)
                            ? (smoothstep((v_rel_vb_h - 0.32) / 0.14) *
                               smoothstep((h_vref - 0.30) / 0.65) *
                               (1.0 - smoothstep((r_xy - 1.05) / 0.35)))
                            : 0.0;
                    const double w_pos_part =
                        (est.main_propellant_kg > 1'800.0 && (est.time_s - vb_started_s) < 8.0)
                            ? (smoothstep((r_xy - 1.65) / 0.45) *
                               smoothstep((h_vref - 0.80) / 0.80))
                            : 0.0;
                    const double w_vh_hold = std::max(w_vh_part, w_pos_part) * w_t_ok;
                    if (w_vh_hold > 1e-4) {
                        const double vz_tgt_h = (w_pos_part > w_vh_part) ? -0.35 : -0.18;
                        const double az_vh_hold = clamp_val(2.0 * (vz_tgt_h - vz_eff), -1.0, 2.5);
                        az_net = (1.0 - w_vh_hold) * az_net + w_vh_hold * az_vh_hold;
                        asds_vh_hold = (w_vh_hold > 0.20);
                    }
                }
                max_tilt = deg2rad(s.landing_divert_max_tilt_deg);
            } else {
                const double t_kin = 2.0 * h_vref / std::max(vz_down + v_td, 1.0);
                const double a_dec_eff =
                    std::max(1.5, 0.5 * (a_lo + a_ff) + std::max(0.0, 0.55 * land_bz_smooth_));
                const double t_dec = std::max(0.0, vz_down - v_td) / a_dec_eff;
                const double t_rem_b = clamp_val(0.5 * (t_kin + t_dec), 1.0, 28.0);
                const double t_align = std::max(2.75, t_rem_b - 3.85);
                const double a_att_b =
                    gnc_v2.use_structural_filter
                        ? deg2rad(1.40)
                        : deg2rad(2.44 + 0.34 * smoothstep((land_bz_smooth_ - 0.85) / 0.22));

                const double denom_gt = std::max(lever_trim * mass * a_t_sm, 1.0);
                const double lim_gt = 0.85 * std::sin(max_gim_rad);
                const double gim_trim_x =
                    std::asin(clamp_val(tau_aero_b_now[1] / denom_gt, -lim_gt, lim_gt));
                const double gim_trim_y =
                    std::asin(clamp_val(-tau_aero_b_now[0] / denom_gt, -lim_gt, lim_gt));

                const Vec2 th_trim_xy{
                    clamp_val((-aero_f[0] / mass - land_bxy_smooth_[0] - a_cor[0]) / std::max(a_t_sm, 5.0),
                              -0.25, 0.25),
                    clamp_val((-aero_f[1] / mass - land_bxy_smooth_[1] - a_cor[1]) / std::max(a_t_sm, 5.0),
                              -0.25, 0.25),
                };
                const double tx_rel = tilt_x - th_trim_xy[0];
                const double ty_rel = tilt_y - th_trim_xy[1];
                double tx_rel_eff = tx_rel;
                if (tx_rel * gim_trim_x < 0.0) {
                    tx_rel_eff = tx_rel + 0.80 * gim_trim_x;
                    if (tx_rel_eff * tx_rel < 0.0) tx_rel_eff = 0.0;
                }
                double ty_rel_eff = ty_rel;
                if (ty_rel * gim_trim_y < 0.0) {
                    ty_rel_eff = ty_rel + 0.80 * gim_trim_y;
                    if (ty_rel_eff * ty_rel < 0.0) ty_rel_eff = 0.0;
                }

                const auto [p_lead, v_lead] = predict_zero_tilt_state_3d(
                    p_rel_xy,
                    v_rel_xy,
                    {tx_rel_eff, ty_rel_eff},
                    {rate_tx, rate_ty},
                    a_t_sm,
                    a_att_b,
                    gnc_v2.use_structural_filter ? 3.0 : 2.4
                );
                const double r_err = std::max(r_xy_now, std::hypot(p_lead[0], p_lead[1]));
                const double v_err = std::hypot(v_lead[0], v_lead[1]);
                const double tilt_frac = smoothstep(
                    (h_vref - s.landing_vertical_body_height_m) /
                    std::max(s.landing_vertical_align_height_m - s.landing_vertical_body_height_m, 1.0)
                );
                const double tilt_floor = 0.08 + 0.42 * smoothstep((r_err - 1.5) / 7.5) +
                                          0.24 * smoothstep((v_err - 0.6) / 1.5);
                max_tilt = deg2rad(s.landing_divert_max_tilt_deg) * std::max(tilt_floor, tilt_frac);
                double max_lat = 0.0;
                if (is_abort) {
                    a_xy_cmd = {-0.85 * v_lead[0], -0.85 * v_lead[1]};
                    max_tilt = deg2rad(8.0) * smoothstep((h_vref - 32.0) / 45.0);
                    max_lat = a_t_sm * std::sin(max_tilt);
                } else if (in_hover_capture) {
                    const double r_lead_hc = std::hypot(p_lead[0], p_lead[1]);
                    const double v_des_hc =
                        std::min({7.0, 0.35 * r_lead_hc, std::sqrt(2.0 * 0.65 * r_lead_hc)});
                    const double vx_des_hc =
                        (r_lead_hc > 1e-4) ? ((-p_lead[0] / r_lead_hc) * v_des_hc) : 0.0;
                    const double vy_des_hc =
                        (r_lead_hc > 1e-4) ? ((-p_lead[1] / r_lead_hc) * v_des_hc) : 0.0;
                    a_xy_cmd = {
                        0.90 * (vx_des_hc - v_lead[0]), 0.90 * (vy_des_hc - v_lead[1])
                    };
                    max_lat = a_t_sm * std::sin(deg2rad(8.5));
                    const double f_wind_hc = std::hypot(
                        mass * land_bxy_smooth_[0] + aero_f[0],
                        mass * land_bxy_smooth_[1] + aero_f[1]
                    );
                    const double th_wind_hc =
                        std::min(deg2rad(7.0), std::atan2(f_wind_hc, std::max(mass * a_t_sm, 1.0)));
                    max_tilt = std::min(deg2rad(15.5), deg2rad(8.5) + th_wind_hc);
                } else {
                    a_xy_cmd = {
                        -7.4 * p_lead[0] / (t_align * t_align) - 6.2 * v_lead[0] / t_align,
                        -7.4 * p_lead[1] / (t_align * t_align) - 6.2 * v_lead[1] / t_align,
                    };
                    max_lat = a_t_sm * std::sin(max_tilt);
                }
                const double a_nrm = std::hypot(a_xy_cmd[0], a_xy_cmd[1]);
                if (a_nrm > max_lat && a_nrm > 1e-9) {
                    a_xy_cmd[0] *= max_lat / a_nrm;
                    a_xy_cmd[1] *= max_lat / a_nrm;
                }
            }
        }

        // B09: Active terminal wave-off lateral/vertical escape away from pad/tower or ASDS hull
        if (wave_off_divert_) {
            vertical_body = false;
            in_vertical_body = false;
            vb_td_committed_ = false;
            mpc_ref.valid = false;
            const Vec2 dp_wo{
                wave_off_target_xy_[0] - est.pos_enu_m[0],
                wave_off_target_xy_[1] - est.pos_enu_m[1],
            };
            const double d_wo = std::hypot(dp_wo[0], dp_wo[1]);
            const double v_wo_mag = gnc_v2.use_v70_ground_vortex_ff
                                        ? std::min(17.0, 0.55 * d_wo)
                                        : std::min(14.0, 0.45 * d_wo);
            const Vec2 v_wo_des =
                (d_wo > 1e-3) ? Vec2{dp_wo[0] * (v_wo_mag / d_wo), dp_wo[1] * (v_wo_mag / d_wo)}
                              : Vec2{0.0, 0.0};
            a_xy_cmd = {
                0.85 * (v_wo_des[0] - est.vel_enu_m_s[0]),
                0.85 * (v_wo_des[1] - est.vel_enu_m_s[1]),
            };
            max_tilt = deg2rad(18.0);
            const double max_lat_wo = a_t_sm * std::sin(max_tilt);
            const double a_wo_nrm = std::hypot(a_xy_cmd[0], a_xy_cmd[1]);
            if (a_wo_nrm > max_lat_wo && a_wo_nrm > 1e-9) {
                a_xy_cmd[0] *= max_lat_wo / a_wo_nrm;
                a_xy_cmd[1] *= max_lat_wo / a_wo_nrm;
            }
            const double r_clear =
                asds_mode_active_
                    ? std::max(
                          std::abs(est.pos_enu_m[0] - p_d[0]) - 45.0,
                          std::abs(est.pos_enu_m[1] - p_d[1]) - 26.0
                      )
                    : (std::hypot(est.pos_enu_m[0], est.pos_enu_m[1]) - 25.0);
            const double r_clr_thr = gnc_v2.use_v70_ground_vortex_ff ? 22.0 : 15.0;
            const double vz_des_wo =
                (r_clear < r_clr_thr && est.main_propellant_kg > 700.0)
                    ? ((h_vref < 32.0)
                           ? (gnc_v2.use_v70_ground_vortex_ff ? 3.4 : 2.2)
                           : ((h_vref < 45.0) ? (gnc_v2.use_v70_ground_vortex_ff ? 0.5 : 0.2) : -1.0))
                    : -std::max(1.5, std::min(5.0, 0.22 * h_vref));
            const double k_wo_z = gnc_v2.use_v70_ground_vortex_ff ? 1.85 : 1.45;
            az_net = clamp_val(k_wo_z * (vz_des_wo - est.vel_enu_m_s[2]), -3.0, a_max_1_net);
        }

        // Assemble required 3D thrust vector
        Vec2 f_xy_req{0.0, 0.0};
        double fz_req = 0.0;
        double w_mpc_ov_guard = 0.0;
        double w_v90_unwind_acc = 0.0;
        if (mpc_ref.valid && (!vertical_body)) {
            const Vec2 p_err_xy{
                mpc_ref.p_ref[0] - p_lead_mpc[0], mpc_ref.p_ref[1] - p_lead_mpc[1]
            };
            const Vec2 v_err_xy{
                mpc_ref.v_ref[0] - v_lead_mpc[0], mpc_ref.v_ref[1] - v_lead_mpc[1]
            };
            double w_hw_env_mpc = 0.0;
            if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                forecast_wind != nullptr) {
                const Vec3 w_fc0_mpc = forecast_wind->at(10.0, est.time_s);
                const Vec3 w_fc10_mpc = forecast_wind->at(10'000.0, est.time_s);
                const double w_fc0_mpc_mag = std::hypot(w_fc0_mpc[0], w_fc0_mpc[1]);
                const double w_fc10_mpc_mag = std::hypot(w_fc10_mpc[0], w_fc10_mpc[1]);
                w_hw_env_mpc = std::max(
                    smoothstep((w_fc0_mpc_mag - 11.1) / 1.2),
                    smoothstep((w_fc10_mpc_mag - 21.6) / 0.75) *
                        smoothstep((w_fc0_mpc_mag - 6.0) / 1.5)
                );
            }
            const double kp_mpc_xy =
                0.35 + (gnc_v2.use_v82_zerohover_glide
                            ? ((asds_mode_active_ ? 0.95 : (0.65 + 0.35 * w_hw_env_mpc)) *
                               smoothstep((r_xy_now - 1.5) / 2.0))
                            : 0.0);
            const double kd_mpc_xy = 1.30;
            Vec2 a_xy_mpc{
                mpc_ref.a_ref[0] + kp_mpc_xy * p_err_xy[0] + kd_mpc_xy * v_err_xy[0],
                mpc_ref.a_ref[1] + kp_mpc_xy * p_err_xy[1] + kd_mpc_xy * v_err_xy[1],
            };
            const bool v90_rtls_mpc =
                vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                (!asds_mode_active_);
            const double w_hw_ov_mpc = v90_rtls_mpc ? 1.0 : w_hw_env_mpc;
            const double r_ov_min = asds_mode_active_ ? 0.35 : 1.5;
            const double r_ov_max = asds_mode_active_ ? 13.5 : 18.0;
            if (gnc_v2.use_v82_zerohover_glide && (asds_mode_active_ || w_hw_ov_mpc > 1e-6) &&
                h_vref < 55.0 && r_xy_now > r_ov_min && r_xy_now < r_ov_max) {
                const double ux_in = -p_rel_xy[0] / r_xy_now;
                const double uy_in = -p_rel_xy[1] / r_xy_now;
                const double v_in_now = v_rel_xy[0] * ux_in + v_rel_xy[1] * uy_in;
                const double tx_ov = clamp_val(tilt_x + 0.35 * rate_tx, -deg2rad(18.0), deg2rad(18.0));
                const double ty_ov = clamp_val(tilt_y + 0.35 * rate_ty, -deg2rad(18.0), deg2rad(18.0));
                const double a_cur_x =
                    a_t_sm * std::sin(tx_ov) + aero_f[0] / mass + land_bxy_smooth_[0] + a_cor[0];
                const double a_cur_y =
                    a_t_sm * std::sin(ty_ov) + aero_f[1] / mass + land_bxy_smooth_[1] + a_cor[1];
                const double a_cur_in = a_cur_x * ux_in + a_cur_y * uy_in;
                const double ti_ov_deg = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
                const double w_hi_ti_ov =
                    v90_rtls_mpc
                        ? (smoothstep((ti_ov_deg - 6.8) / 3.8) *
                           (1.0 - smoothstep((r_xy_now - 4.35) / 0.85)))
                        : 0.0;
                const double w_near_ov_r =
                    v90_rtls_mpc
                        ? ((1.0 - smoothstep((r_xy_now - 3.2) / 1.0)) *
                           smoothstep((ti_ov_deg - 6.0) / 2.2))
                        : 0.0;
                const double tau_ov =
                    0.95 + 0.30 * smoothstep(a_cur_in / 0.80) +
                    0.95 * w_hi_ti_ov * smoothstep((a_cur_in - 0.35) / 0.35) +
                    1.25 * w_near_ov_r * smoothstep((a_cur_in - 0.55) / 0.30);
                const double v_in_eff = v_in_now + tau_ov * clamp_val(a_cur_in, -1.8, 2.2);
                const double r_eff = std::max(
                    0.0,
                    r_xy_now - tau_ov * std::max(0.0, v_in_now) -
                        0.45 * tau_ov * tau_ov * std::max(0.0, a_cur_in)
                );
                const double v_in_safe = std::sqrt(2.0 * 0.52 * r_eff);
                const double dv_ov = v_in_eff - v_in_safe;
                const double w_h_ov =
                    v90_rtls_mpc ? (1.0 - smoothstep((h_vref - 28.0) / 10.0))
                                 : (1.0 - smoothstep((h_vref - 42.0) / 18.0));
                const double w_r_ov =
                    asds_mode_active_
                        ? (1.0 - smoothstep((r_xy_now - 9.0) / 4.5))
                        : (v90_rtls_mpc ? (1.0 - smoothstep((r_xy_now - 7.5) / 3.0))
                                        : (1.0 - smoothstep((r_xy_now - 12.0) / 6.0)));
                const double v_in_ov_lo = std::min(
                    0.15 - 0.25 * w_hi_ti_ov * smoothstep((a_cur_in - 0.55) / 0.30),
                    0.15 - 0.65 * w_near_ov_r * smoothstep((a_cur_in - 0.60) / 0.25)
                );
                const double w_v_ov =
                    v90_rtls_mpc
                        ? (smoothstep((v_in_now - v_in_ov_lo) / 0.55) *
                           smoothstep((v_in_eff - 1.35) / 0.55) *
                           std::max(
                               smoothstep((a_cur_in - 0.45) / 0.45),
                               smoothstep((v_in_now - 3.25) / 0.60) *
                                   (1.0 - smoothstep((r_xy_now - 7.0) / 1.5))
                           ))
                        : smoothstep((v_in_eff - 0.65) / 0.35);
                if (dv_ov > 0.0 && w_h_ov > 1e-6 && w_r_ov > 1e-6 && w_v_ov > 1e-6) {
                    const double a_cmd_in = a_xy_mpc[0] * ux_in + a_xy_mpc[1] * uy_in;
                    const double a_in_floor_ov =
                        -1.55 - 0.45 * w_near_ov_r * smoothstep((a_cur_in - 0.60) / 0.25);
                    const double k_ov_gain =
                        v90_rtls_mpc ? (1.45 + 0.45 * w_near_ov_r) : 1.75;
                    const double a_in_cap = clamp_val(
                        -k_ov_gain * dv_ov, a_in_floor_ov, 0.0
                    );
                    if (a_cmd_in > a_in_cap) {
                        const double w_ov_blend =
                            w_h_ov * w_r_ov * w_v_ov * (asds_mode_active_ ? 1.0 : w_hw_ov_mpc);
                        const double da_in = w_ov_blend * (a_in_cap - a_cmd_in);
                        a_xy_mpc[0] += da_in * ux_in;
                        a_xy_mpc[1] += da_in * uy_in;
                        w_mpc_ov_guard = w_ov_blend * smoothstep(dv_ov / 0.45);
                    }
                }
            }
            if (gnc_v2.use_v82_zerohover_glide && v90_rtls_mpc && h_vref > 55.0 &&
                r_xy_now > 25.0) {
                // v9.0 RTLS mid-altitude attitude-lag inward overshoot guard: prevents high-tilt
                // inward acceleration bursts from outrunning finite attitude-reversal time.
                const double ux_in_m = -p_rel_xy[0] / r_xy_now;
                const double uy_in_m = -p_rel_xy[1] / r_xy_now;
                const double v_in_m = v_rel_xy[0] * ux_in_m + v_rel_xy[1] * uy_in_m;
                if (v_in_m > 4.5) {
                    const double w_v_in_m =
                        smoothstep((v_in_m - 4.5) / 2.5) *
                        smoothstep((h_vref - 55.0) / 25.0) *
                        smoothstep((r_xy_now - 25.0) / 15.0);
                    if (h_vref > 80.0 && r_xy_now > 30.0) {
                        const double a_cmd_in_c = a_xy_mpc[0] * ux_in_m + a_xy_mpc[1] * uy_in_m;
                        const double a_in_ceil_m =
                            1.95 * (1.0 - smoothstep((v_in_m - 6.0) / 4.5));
                        if (a_cmd_in_c > a_in_ceil_m) {
                            const double w_ceil_m =
                                smoothstep((v_in_m - 4.5) / 2.0) *
                                smoothstep((h_vref - 80.0) / 30.0) *
                                smoothstep((r_xy_now - 30.0) / 15.0);
                            const double da_ceil_m = w_ceil_m * (a_in_ceil_m - a_cmd_in_c);
                            a_xy_mpc[0] += da_ceil_m * ux_in_m;
                            a_xy_mpc[1] += da_ceil_m * uy_in_m;
                        }
                    }
                    const double tx_m =
                        clamp_val(tilt_x + 0.35 * rate_tx, -deg2rad(28.0), deg2rad(28.0));
                    const double ty_m =
                        clamp_val(tilt_y + 0.35 * rate_ty, -deg2rad(28.0), deg2rad(28.0));
                    const double a_cx_m =
                        a_t_sm * std::sin(tx_m) + aero_f[0] / mass + land_bxy_smooth_[0] + a_cor[0];
                    const double a_cy_m =
                        a_t_sm * std::sin(ty_m) + aero_f[1] / mass + land_bxy_smooth_[1] + a_cor[1];
                    const double a_cur_in_m = a_cx_m * ux_in_m + a_cy_m * uy_in_m;
                    if (a_cur_in_m > 0.15) {
                        const double ti_m_deg = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
                        const double tau_rev_m = 1.55 + 0.08 * std::max(0.0, ti_m_deg - 8.0);
                        const double v_in_pred_m = v_in_m + tau_rev_m * a_cur_in_m;
                        const double r_rem_m = std::max(
                            0.0,
                            r_xy_now - tau_rev_m * v_in_m -
                                0.45 * tau_rev_m * tau_rev_m * a_cur_in_m
                        );
                        const double v_safe_m = std::sqrt(2.0 * 1.25 * r_rem_m);
                        const double dv_m = v_in_pred_m - v_safe_m;
                        if (dv_m > 0.0) {
                            const double a_cmd_in_m = a_xy_mpc[0] * ux_in_m + a_xy_mpc[1] * uy_in_m;
                            const double a_in_cap_m = clamp_val(-1.10 * dv_m, -3.8, 0.0);
                            if (a_cmd_in_m > a_in_cap_m) {
                                const double w_m_ov =
                                    w_v_in_m * smoothstep((a_cur_in_m - 0.15) / 0.50);
                                const double da_in_m = w_m_ov * (a_in_cap_m - a_cmd_in_m);
                                a_xy_mpc[0] += da_in_m * ux_in_m;
                                a_xy_mpc[1] += da_in_m * uy_in_m;
                                w_mpc_ov_guard = std::max(
                                    w_mpc_ov_guard, w_m_ov * smoothstep(dv_m / 1.0)
                                );
                            }
                        }
                    }
                }
            }
            const bool v90_mpc_any =
                vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0;
            if (gnc_v2.use_v82_zerohover_glide && v90_mpc_any && h_vref < 52.0 && h_vref > 10.0) {
                // v9.0 2D per-axis over-braking unwind lead (both RTLS and ASDS): release braking
                // tilt early on any horizontal axis (including cross-track) when current lateral
                // accel will reverse velocity past zero near p_j ~ 0 within attitude-unwind horizon.
                const double w_lo_rtls_uw =
                    (!asds_mode_active_) ? (1.0 - smoothstep((h_vref - 24.0) / 6.0)) : 0.0;
                const double tx_uw_base =
                    clamp_val(tilt_x + 0.35 * rate_tx, -deg2rad(18.0), deg2rad(18.0));
                const double ty_uw_base =
                    clamp_val(tilt_y + 0.35 * rate_ty, -deg2rad(18.0), deg2rad(18.0));
                const Vec2 a_cur_uw_base{
                    a_t_sm * std::sin(tx_uw_base) + aero_f[0] / mass + land_bxy_smooth_[0] +
                        a_cor[0],
                    a_t_sm * std::sin(ty_uw_base) + aero_f[1] / mass + land_bxy_smooth_[1] +
                        a_cor[1],
                };
                const double w_rt_x =
                    w_lo_rtls_uw *
                    smoothstep((rad2deg(rate_tx) * (a_cur_uw_base[0] >= 0.0 ? 1.0 : -1.0) - 1.2) /
                               1.4);
                const double w_rt_y =
                    w_lo_rtls_uw *
                    smoothstep((rad2deg(rate_ty) * (a_cur_uw_base[1] >= 0.0 ? 1.0 : -1.0) - 1.2) /
                               1.4);
                const double w_rt_uw[2] = {w_rt_x, w_rt_y};
                const double tx_uw = clamp_val(
                    tilt_x + (0.35 + 0.20 * w_rt_x) * rate_tx, -deg2rad(18.0), deg2rad(18.0)
                );
                const double ty_uw = clamp_val(
                    tilt_y + (0.35 + 0.20 * w_rt_y) * rate_ty, -deg2rad(18.0), deg2rad(18.0)
                );
                const Vec2 a_cur_uw{
                    a_t_sm * std::sin(tx_uw) + aero_f[0] / mass + land_bxy_smooth_[0] + a_cor[0],
                    a_t_sm * std::sin(ty_uw) + aero_f[1] / mass + land_bxy_smooth_[1] + a_cor[1],
                };
                const double v_pred_thr = asds_mode_active_ ? 0.30 : 0.15;
                for (std::size_t j = 0; j < 2; ++j) {
                    const double p_j = p_rel_xy[j];
                    const double v_j = v_rel_xy[j];
                    const double a_j = a_cur_uw[j];
                    const double tau_rel =
                        asds_mode_active_
                            ? 1.85
                            : (1.45 + 0.45 * w_rt_uw[j] *
                                          (1.0 - smoothstep((std::abs(p_j) - 1.2) / 1.0)));
                    const bool brk_or_rev =
                        asds_mode_active_
                            ? (std::abs(a_j) > 1.15 &&
                               ((a_j * v_j < -0.15) ||
                                (std::abs(p_j) < 2.2 && (p_j * a_j > -0.6))))
                            : (a_j * v_j < -0.15);
                    if (brk_or_rev) {
                        const double v_pred_j = v_j + tau_rel * a_j;
                        const double p_pred_j =
                            p_j + tau_rel * v_j + 0.5 * tau_rel * tau_rel * a_j;
                        if (v_pred_j * a_j > v_pred_thr && p_pred_j * a_j > -1.5) {
                            const double w_rel_j =
                                smoothstep((std::abs(v_pred_j) - v_pred_thr) / 0.55) *
                                (1.0 - smoothstep((std::abs(p_j) - 3.5) / 3.0)) *
                                (1.0 - smoothstep((h_vref - (asds_mode_active_ ? 40.0 : 32.0)) /
                                                  12.0));
                            if (w_rel_j > 1e-6) {
                                if (a_xy_mpc[j] * a_j > 0.0) {
                                    a_xy_mpc[j] *= (1.0 - w_rel_j);
                                }
                                if (w_rel_j > 0.25 &&
                                    a_xy_mpc[j] * a_j > -0.35 * std::abs(v_pred_j)) {
                                    const double a_uw = -clamp_val(0.75 * v_pred_j, -1.2, 1.2);
                                    a_xy_mpc[j] = (1.0 - w_rel_j) * a_xy_mpc[j] + w_rel_j * a_uw;
                                }
                                w_v90_unwind_acc = std::max(w_v90_unwind_acc, w_rel_j);
                            }
                        }
                    }
                }
            }
            f_xy_req = {
                mass * (a_xy_mpc[0] - land_bxy_smooth_[0] - a_cor[0]) - aero_f[0],
                mass * (a_xy_mpc[1] - land_bxy_smooth_[1] - a_cor[1]) - aero_f[1],
            };
            const double u_z_mpc = mpc_ref.a_ref[2] + 0.45 * (mpc_ref.p_ref[2] - (h_vref + p_d[2])) +
                                   1.35 * (mpc_ref.v_ref[2] - est.vel_enu_m_s[2]) - a_cor[2];
            double u_z = u_z_mpc;
            if (!gnc_v2.use_v82_zerohover_glide) {
                const double u_z_v1 = std::max(
                    t_min / mass, (az_net + g_loc - b_z - a_cor[2]) - aero_f[2] / mass
                );
                const double w_v1 = 0.25 + 0.75 * smoothstep(
                                                      (0.88 * v_stage_b_cap - vz_down) /
                                                      std::max(0.22 * v_stage_b_cap, 1.0)
                                                  );
                u_z = (1.0 - w_v1) * u_z_mpc + w_v1 * u_z_v1;
            }
            if (gnc_v2.use_v100_sota_gnc && gnc_v2.use_v82_zerohover_glide && (!is_abort) &&
                (!wave_off_divert_) && h_vref > 4.0) {
                // v10.0 SOTA Phase 3b (Loop 22): Unified hoverslam descent-speed floor for
                // RTLS & ASDS (protects light landings against crawl without rushing heavy SS4).
                const double a_min_v100 = std::max(0.0, t_min_1 / std::max(mass, 1.0) - g_loc);
                const double a_fl_v100 =
                    asds_mode_active_
                        ? std::max(0.50, a_min_v100 + 0.35)
                        : std::max(0.70, a_min_v100 + 0.45);
                const double vz_floor_v100 =
                    std::sqrt(v_td * v_td + 2.0 * a_fl_v100 * std::max(h_vref, 0.0));
                if (vz_down < vz_floor_v100) {
                    const double u_z_fl_cap = std::max(
                        t_min / mass,
                        (g_loc - b_z - a_cor[2]) - aero_f[2] / mass -
                            2.4 * (vz_floor_v100 - vz_down)
                    );
                    u_z = std::min(u_z, u_z_fl_cap);
                }
            } else if (gnc_v2.use_v82_zerohover_glide && asds_mode_active_ && h_vref > 5.5) {
                const double vz_crawl_floor = 2.55 + 0.45 * smoothstep((h_vref - 10.0) / 10.0);
                if (vz_down < vz_crawl_floor) {
                    const double u_z_crawl_cap = std::max(
                        t_min / mass,
                        (g_loc - b_z - a_cor[2]) - aero_f[2] / mass -
                            1.6 * (vz_crawl_floor - vz_down)
                    );
                    u_z = std::min(u_z, u_z_crawl_cap);
                }
            } else if (gnc_v2.use_v82_zerohover_glide && vehicle.rcs_proportional_mode &&
                       vehicle.ascent_slender_lift_slope > 0.0 && (!asds_mode_active_) &&
                       (!is_abort) && (!wave_off_divert_) && h_vref > 4.0) {
                // v9.0 RTLS Structural Fix 2 (RC2): exact positive-TWR hoverslam descent-speed
                // floor v_z_floor(h) = sqrt(v_td^2 + 2 * a_fl * h) prevents early deceleration,
                // crawl, m < m_crit hover trap, and propellant exhaustion.
                const double a_min_v90 = std::max(0.0, t_min_1 / std::max(mass, 1.0) - g_loc);
                const double a_fl_v90 = std::max(0.70, a_min_v90 + 0.45);
                const double vz_floor_v90 =
                    std::sqrt(v_td * v_td + 2.0 * a_fl_v90 * std::max(h_vref, 0.0));
                if (vz_down < vz_floor_v90) {
                    const double u_z_fl_cap = std::max(
                        t_min / mass,
                        (g_loc - b_z - a_cor[2]) - aero_f[2] / mass -
                            2.4 * (vz_floor_v90 - vz_down)
                    );
                    u_z = std::min(u_z, u_z_fl_cap);
                }
            }
            if (gnc_v2.use_v82_zerohover_glide && vz_down <= 0.55) {
                fz_req = t_min;
            } else {
                fz_req = std::max(t_min * 0.9, mass * u_z);
            }
            if (gnc_v2.use_v65_smooth_gnc && gnc_v2.use_ground_effect_feedforward &&
                landing_single_engine && h < 18.0) {
                const double h_noz_est = h + (vehicle.nozzle_station_m - vehicle.gear_foot_station_m);
                const double ge_ff = ground_effect_nominal_lift_n(
                    h_noz_est, std::max(t_min, fz_req), gnc_v2.ground_effect_nominal_coeff
                );
                fz_req = std::max(t_min * 0.9, fz_req - ge_ff);
            }
            const double v_xy_mag_mpc = std::hypot(v_rel_xy[0], v_rel_xy[1]);
            const double r_stop_mpc = std::hypot(
                p_rel_xy[0] + 2.0 * v_rel_xy[0], p_rel_xy[1] + 2.0 * v_rel_xy[1]
            );
            const double r_err_mpc = std::max({
                r_xy_now,
                std::hypot(p_lead_mpc[0] - p_d[0], p_lead_mpc[1] - p_d[1]),
                (asds_mode_active_ || gnc_v2.use_block2_margin_hardening)
                    ? std::max(r_stop_mpc, 2.2 * v_xy_mag_mpc)
                    : 0.0,
            });
            double w_hw_env_tilt = 0.0;
            if (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
                forecast_wind != nullptr) {
                const Vec3 w_fc0_t = forecast_wind->at(10.0, est.time_s);
                const Vec3 w_fc10_t = forecast_wind->at(10'000.0, est.time_s);
                const double w_fc0_t_mag = std::hypot(w_fc0_t[0], w_fc0_t[1]);
                const double w_fc10_t_mag = std::hypot(w_fc10_t[0], w_fc10_t[1]);
                w_hw_env_tilt = std::max(
                    smoothstep((w_fc0_t_mag - 11.1) / 1.2),
                    smoothstep((w_fc10_t_mag - 21.6) / 0.75) *
                        smoothstep((w_fc0_t_mag - 6.0) / 1.5)
                );
            }
            double v90_fast_brk_tilt =
                (gnc_v2.use_v82_zerohover_glide && v90_rtls_mpc)
                    ? (5.5 * smoothstep((v_xy_mag_mpc - 11.4) / 2.2) *
                       smoothstep((h_vref - 35.0) / 30.0))
                    : 0.0;
            if (gnc_v2.use_v82_zerohover_glide && v90_rtls_mpc && r_xy_now > 30.0 &&
                h_vref > 55.0 && w_hw_env_tilt > 1e-6 && forecast_wind != nullptr) {
                const Vec3 w_fc0_dw = forecast_wind->at(10.0, est.time_s);
                const double w_fc0_dw_mag = std::hypot(w_fc0_dw[0], w_fc0_dw[1]);
                if (w_fc0_dw_mag > 1e-6) {
                    const double ux_dw = w_fc0_dw[0] / w_fc0_dw_mag;
                    const double uy_dw = w_fc0_dw[1] / w_fc0_dw_mag;
                    const double p_dw_mpc = p_rel_xy[0] * ux_dw + p_rel_xy[1] * uy_dw;
                    const double v_dw_mpc = v_rel_xy[0] * ux_dw + v_rel_xy[1] * uy_dw;
                    if (p_dw_mpc > 8.0 && v_dw_mpc > 0.0) {
                        v90_fast_brk_tilt = std::max(
                            v90_fast_brk_tilt,
                            6.5 * w_hw_env_tilt * smoothstep((p_dw_mpc - 8.0) / 12.0) *
                                smoothstep(v_dw_mpc / 2.2) *
                                smoothstep((h_vref - 55.0) / 35.0)
                        );
                    }
                }
            }
            const double mpc_tilt_hw_rtls =
                (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_))
                    ? (5.5 * smoothstep((r_xy_now - 35.0) / 30.0) *
                           smoothstep((h_vref - 38.0) / 35.0) * w_hw_env_tilt +
                       v90_fast_brk_tilt)
                    : 0.0;
            const double mpc_tilt_span_deg =
                gnc_v2.use_v82_zerohover_glide
                    ? (11.0 +
                       (asds_mode_active_
                            ? (3.2 + 7.5 * smoothstep((r_xy_now - 105.0) / 35.0) *
                                         smoothstep((h_vref - 80.0) / 60.0) +
                               8.4 * smoothstep((r_xy_now - 135.0) / 30.0) *
                                   smoothstep((h_vref - 110.0) / 70.0))
                            : (2.5 + 5.0 * smoothstep((r_xy_now - 45.0) / 35.0) *
                                         smoothstep((h_vref - 45.0) / 45.0) +
                               6.5 * smoothstep((r_xy_now - 130.0) / 35.0) *
                                   smoothstep((h_vref - 75.0) / 55.0))) *
                           smoothstep((r_err_mpc - 55.0) / 65.0) +
                       mpc_tilt_hw_rtls)
                    : ((asds_mode_active_ || gnc_v2.use_block2_margin_hardening)
                           ? (11.5 + 1.8 * smoothstep((r_err_mpc - 80.0) / 80.0))
                           : 9.5);
            const double r_lo_gate = asds_mode_active_ ? 3.6 : (v90_rtls_mpc ? 2.5 : 3.2);
            const double v_lo_gate = asds_mode_active_ ? 3.0 : (v90_rtls_mpc ? 2.0 : 2.2);
            const double mpc_tilt_lo_h =
                gnc_v2.use_v82_zerohover_glide
                    ? ((asds_mode_active_ ? 13.0 : (v90_rtls_mpc ? 12.0 : 14.0)) -
                       (v90_rtls_mpc ? 6.0 : 4.5) *
                           std::max(
                               smoothstep((r_xy_now - r_lo_gate) / 2.2),
                               smoothstep((v_xy_mag_mpc - v_lo_gate) / (v90_rtls_mpc ? 1.4 : 1.8))
                           ))
                    : (gnc_v2.use_block2_margin_hardening ? 13.0 : (asds_mode_active_ ? 16.0 : 22.0));
            const double emg_mpc_span_deg = gnc_v2.use_block2_margin_hardening ? 8.5 : 5.5;
            const double emg_mpc_h_ramp = gnc_v2.use_v82_zerohover_glide
                                              ? (asds_mode_active_ ? 9.0 : 8.0)
                                              : (gnc_v2.use_block2_margin_hardening ? 18.0 : 25.0);
            const double mpc_h_base = gnc_v2.use_v82_zerohover_glide ? 24.0 : 32.0;
            const double mpc_h_span = gnc_v2.use_v82_zerohover_glide ? 52.0 : 55.0;
            const double r_emg_0 =
                gnc_v2.use_v82_zerohover_glide ? (asds_mode_active_ ? 1.0 : 1.6) : 2.5;
            const double r_emg_sp =
                gnc_v2.use_v82_zerohover_glide ? (asds_mode_active_ ? 3.5 : 4.5) : 7.5;
            const double emg_fast_asds_deg =
                (gnc_v2.use_v82_zerohover_glide && asds_mode_active_)
                    ? (4.2 * smoothstep((v_xy_mag_mpc - 3.2) / 1.8) *
                           smoothstep((h_vref - 8.0) / 5.5) +
                       ((vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0)
                            ? (7.2 * smoothstep((v_xy_mag_mpc - 3.2) / 1.5) *
                               smoothstep((h_vref - 6.0) / 3.2))
                            : 0.0))
                    : 0.0;
            max_tilt = std::max(
                deg2rad(2.0) + deg2rad(mpc_tilt_span_deg) * smoothstep((h_vref - mpc_h_base) / mpc_h_span),
                deg2rad(2.0) + deg2rad(emg_mpc_span_deg) * smoothstep((r_err_mpc - r_emg_0) / r_emg_sp) *
                                   smoothstep((h_vref - mpc_tilt_lo_h) / emg_mpc_h_ramp) +
                    deg2rad(emg_fast_asds_deg)
            );
            if (gnc_v2.use_block2_margin_hardening) {
                const double f_wind_lat = std::hypot(
                    mass * land_bxy_smooth_[0] + aero_f[0],
                    mass * land_bxy_smooth_[1] + aero_f[1]
                );
                const double w_wt_h =
                    gnc_v2.use_v100_sota_gnc
                        ? smoothstep((h_vref - 6.0) / 5.5)
                        : (gnc_v2.use_v82_zerohover_glide
                               ? smoothstep((h_vref - 9.0) / 11.0)
                               : smoothstep((h_vref - 16.0) / 18.0));
                const double theta_wind_trim =
                    std::min(
                        deg2rad(gnc_v2.use_v100_sota_gnc
                                    ? 9.5
                                    : (vehicle.rcs_proportional_mode ? 9.0 : 6.5)),
                        std::atan2(f_wind_lat, std::max(fz_req, 1.0))
                    ) * w_wt_h;
                double v101_asds_hw_ceil = 0.0;
                if (gnc_v2.use_v100_sota_gnc && asds_mode_active_ && r_xy_now > 24.0 &&
                    h_vref > 32.0) {
                    const double ux_pad_c = -p_rel_xy[0] / r_xy_now;
                    const double uy_pad_c = -p_rel_xy[1] / r_xy_now;
                    const double a_tail_c =
                        ux_pad_c * (aero_f[0] / std::max(mass, 1.0) + land_bxy_smooth_[0]) +
                        uy_pad_c * (aero_f[1] / std::max(mass, 1.0) + land_bxy_smooth_[1]);
                    if (a_tail_c < -0.55) {
                        v101_asds_hw_ceil =
                            6.5 * smoothstep((-a_tail_c - 0.55) / 0.55) *
                            smoothstep((r_xy_now - 24.0) / 22.0) *
                            smoothstep((h_vref - 32.0) / 35.0);
                    }
                }
                const double v101_asds_ceil_add =
                    (gnc_v2.use_v100_sota_gnc && asds_mode_active_)
                        ? std::max(
                              6.5 * smoothstep((r_err_mpc - 55.0) / 35.0) *
                                  smoothstep((h_vref - 55.0) / 45.0),
                              v101_asds_hw_ceil
                          )
                        : 0.0;
                const double max_tilt_ceil_deg =
                    gnc_v2.use_v82_zerohover_glide
                        ? (asds_mode_active_
                               ? (18.5 + v101_asds_ceil_add +
                                  6.0 * smoothstep((r_xy_now - 105.0) / 35.0) *
                                      smoothstep((h_vref - 80.0) / 60.0) +
                                  7.8 * smoothstep((r_xy_now - 135.0) / 30.0) *
                                      smoothstep((h_vref - 110.0) / 70.0))
                               : (18.5 + 8.5 * smoothstep((r_xy_now - 130.0) / 35.0) *
                                             smoothstep((h_vref - 75.0) / 55.0) +
                                  mpc_tilt_hw_rtls))
                        : 18.5;
                max_tilt = std::min(deg2rad(max_tilt_ceil_deg), max_tilt + theta_wind_trim);
                if (gnc_v2.use_v100_sota_gnc && h_vref < 30.0) {
                    // v10.1 Wave 11: Apply wind-relative upwind tilt floor strictly when projected
                    // stopping point is short (> 4.5 m) or under true gale wind (> 0.75 m/s^2),
                    // preventing h=15->8 m over-acceleration slingshot on near-pad approaches.
                    const double r_stop_u101 = std::hypot(
                        p_rel_xy[0] + 2.0 * v_rel_xy[0], p_rel_xy[1] + 2.0 * v_rel_xy[1]
                    );
                    const double w_u101_need = std::max(
                        smoothstep((r_stop_u101 - 6.5) / 3.5),
                        smoothstep((f_wind_lat / std::max(mass, 1.0) - 0.75) / 0.25) *
                            smoothstep((r_xy_now - 2.5) / 2.2)
                    );
                    const double v101_upwind_fl =
                        theta_wind_trim +
                        deg2rad(5.2) * w_u101_need * smoothstep((h_vref - 6.5) / 3.5);
                    max_tilt =
                        std::min(deg2rad(max_tilt_ceil_deg), std::max(max_tilt, v101_upwind_fl));
                }
                if (v90_rtls_mpc && h_vref < 24.0) {
                    const double v90_upwind_fl =
                        theta_wind_trim +
                        deg2rad(4.2) * smoothstep((r_xy_now - 3.5) / 2.5) *
                            smoothstep((h_vref - 8.5) / 3.5);
                    max_tilt = std::min(
                        deg2rad(max_tilt_ceil_deg), std::max(max_tilt, v90_upwind_fl)
                    );
                    const double v90_ho_cap_deg = std::max(
                        7.2 + 9.0 * smoothstep((h_vref - 12.0) / 12.0) +
                            6.0 * smoothstep((r_xy_now - 6.0) / 5.0) +
                            2.5 * smoothstep((v_xy_mag_mpc - 2.5) / 1.5),
                        rad2deg(theta_wind_trim) +
                            (gnc_v2.use_v100_sota_gnc
                                 ? (5.4 * smoothstep((r_xy_now - 2.2) / 2.0))
                                 : (4.8 * smoothstep((r_xy_now - 2.8) / 2.2)))
                    );
                    max_tilt = std::min(max_tilt, deg2rad(v90_ho_cap_deg));
                }
            }
        } else {
            const Vec2 prop_xy{
                a_xy_cmd[0] - land_bxy_smooth_[0] - a_cor[0],
                a_xy_cmd[1] - land_bxy_smooth_[1] - a_cor[1],
            };
            if (gnc_v2.use_v82_zerohover_glide && landing_single_engine && (!vertical_body) &&
                (!is_abort) && (!wave_off_divert_)) {
                const double v_fb_nom =
                    std::sqrt(v_td * v_td + 2.0 * a_vb_nom_v82 * std::max(h_vref, 0.0));
                double v_fb_ref = v_fb_nom;
                if ((gnc_v2.use_v100_sota_gnc ||
                     (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                      (!asds_mode_active_))) &&
                    h_vref > 4.0) {
                    const double a_min_fb = std::max(0.0, t_min_1 / std::max(mass, 1.0) - g_loc);
                    const double a_fl_fb =
                        asds_mode_active_
                            ? std::max(0.50, a_min_fb + 0.35)
                            : std::max(0.70, a_min_fb + 0.45);
                    v_fb_ref = std::max(
                        v_fb_ref, std::sqrt(v_td * v_td + 2.0 * a_fl_fb * std::max(h_vref, 0.0))
                    );
                }
                const double a_fb_req = std::max(
                    a_vb_nom_v82,
                    (vz_down * vz_down - v_td * v_td) / (2.0 * std::max(h_vref, 0.25))
                );
                az_net = clamp_val(
                    a_fb_req + 1.8 * (vz_down - v_fb_ref),
                    std::max(-3.0, t_min_1 / mass - g_loc),
                    a_max_1_net
                );
                if ((gnc_v2.use_v100_sota_gnc ||
                     (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                      (!asds_mode_active_))) &&
                    h_vref > 4.0 && vz_down < v_fb_ref) {
                    az_net = std::min(
                        az_net,
                        std::max(t_min_1 / mass - g_loc, -2.4 * (v_fb_ref - vz_down))
                    );
                }
            }
            if (landing_single_engine && (!in_hover_capture) && (!asds_vh_hold) &&
                vz_down <= 0.78 * v_td) {
                fz_req = t_min;
            } else {
                const double prop_z = az_net + g_loc - b_z - a_cor[2];
                fz_req = std::max(t_min * 0.9, mass * prop_z - aero_f[2]);
                if (gnc_v2.use_ground_effect_feedforward && landing_single_engine && h < 18.0) {
                    const double h_noz_est = h + (vehicle.nozzle_station_m - vehicle.gear_foot_station_m);
                    const double ge_ff = ground_effect_nominal_lift_n(
                        h_noz_est, std::max(t_min, fz_req), gnc_v2.ground_effect_nominal_coeff
                    );
                    fz_req = std::max(t_min * 0.9, fz_req - ge_ff);
                }
            }
            f_xy_req = {mass * prop_xy[0] - aero_f[0], mass * prop_xy[1] - aero_f[1]};
        }

        // v7.0.0 B15: Strictly causal ground-vortex mean feedforward (h < 15 m, forecast wind only)
        Vec3 tau_vort_ff_b{0.0, 0.0, 0.0};
        if (gnc_v2.use_v70_ground_vortex_ff && landing_single_engine && h < 15.0) {
            const double h_noz_v = h + (vehicle.nozzle_station_m - vehicle.gear_foot_station_m);
            const Vec3 w_fc =
                forecast_wind ? forecast_wind->at(est.pos_enu_m[2], est.time_s) : Vec3{0.0, 0.0, 0.0};
            const Vec3 v_air_est = est.vel_enu_m_s - w_fc;
            const Vec3 f_vort_nom =
                ground_vortex_nominal_comp_enu(h_noz_v, std::max(t_min, fz_req), v_air_est);
            f_xy_req[0] -= 0.85 * f_vort_nom[0];
            f_xy_req[1] -= 0.85 * f_vort_nom[1];
            fz_req = std::max(t_min * 0.9, fz_req - 0.85 * f_vort_nom[2]);
            if (gnc_v2.use_v82_zerohover_glide && asds_mode_active_ && h_vref > 1.8) {
                const double w_vt_h = smoothstep((h_vref - 1.8) / 1.4);
                const Vec3 f_vort_b = m3_tmul_v3(r_wb, f_vort_nom);
                const double r_vz = (vehicle.nozzle_station_m + 0.8) - cg;
                tau_vort_ff_b = {
                    -0.85 * w_vt_h * r_vz * f_vort_b[1],
                    0.85 * w_vt_h * r_vz * f_vort_b[0],
                    0.0,
                };
            }
        }

        // v3.0.0 Causal AI-Hybrid GNC & C++20 CBF-QP Safety Filter (zero-cost no-op when disabled;
        // v10.0 DOp-CBF-QP protects GFOLD descent without interfering with VerticalBrake!)
        if (landing_single_engine &&
            (gnc_v2.rl_mode != abi::RlModeId::None ||
             (gnc_v2.cbf_enabled && ((!gnc_v2.use_v100_sota_gnc) || (!vertical_body)))) &&
            (!is_abort) && (!wave_off_divert_)) {
            const bool fdir_fault_now =
                has_fdir_status_ && (fdir_status_.fdir_state != abi::FdirStateId::Nominal);
            const Vec3 a_dist_obs{
                aero_f[0] / mass + land_bxy_smooth_[0],
                aero_f[1] / mass + land_bxy_smooth_[1],
                aero_f[2] / mass + land_bz_smooth_,
            };
            const double twr_m = (t_max_1 / std::max(mass * g_loc, 1.0)) - 1.0;
            const auto obs_rl = build_terminal_rl_obs(
                p_rel_xy,
                h_vref,
                v_rel_xy,
                vz_eff,
                tilt_x,
                tilt_y,
                est.omega_body_rad_s,
                est.main_propellant_kg,
                twr_m,
                a_dist_obs,
                n_d,
                v_d[2],
                om_d_w,
                asds_mode_active_,
                vertical_body,
                est.gps_blackout,
                fdir_fault_now
            );

            const Vec3 u_nom{f_xy_req[0] / mass, f_xy_req[1] / mass, fz_req / mass};
            Vec3 u_des = u_nom;
            if (gnc_v2.rl_mode == abi::RlModeId::PureRl && rl_policy_.loaded()) {
                // Controller (B): Pure RL PPO directly drives 3D terminal thrust vector
                vertical_body = false;
                const std::uint64_t t0 = rt::monotonic_ns();
                const auto rl_res = rl_policy_.forward(obs_rl);
                const double ms = rt::elapsed_ms(t0, rt::monotonic_ns());
                last_diag.rl_inference_calls += 1;
                last_diag.rl_total_inference_ms += ms;
                if (ms > last_diag.rl_max_inference_ms) last_diag.rl_max_inference_ms = ms;
                if (rl_res.valid) {
                    const double a_lo_rl = t_min / mass;
                    const double a_hi_rl = t_max / mass;
                    const double max_tilt_rl =
                        deg2rad(3.5 + 10.5 * smoothstep((h_vref - 15.0) / 60.0));
                    const double a_xy_lim = a_hi_rl * std::sin(max_tilt_rl);
                    u_des = {
                        rl_res.action[0] * a_xy_lim,
                        rl_res.action[1] * a_xy_lim,
                        a_lo_rl + 0.5 * (rl_res.action[2] + 1.0) * (a_hi_rl - a_lo_rl),
                    };
                    max_tilt = max_tilt_rl;
                }
            } else if (gnc_v2.rl_mode == abi::RlModeId::HybridCbf && rl_policy_.loaded()) {
                // Controller (C): Bounded RL residual correction on top of GFOLD MPC
                const std::uint64_t t0 = rt::monotonic_ns();
                const auto rl_res = rl_policy_.forward(obs_rl);
                const double ms = rt::elapsed_ms(t0, rt::monotonic_ns());
                last_diag.rl_inference_calls += 1;
                last_diag.rl_total_inference_ms += ms;
                if (ms > last_diag.rl_max_inference_ms) last_diag.rl_max_inference_ms = ms;
                if (rl_res.valid) {
                    // Smoothly hand off residual to certified vertical-body flare near deck
                    const double w_rl =
                        vertical_body ? 0.0 : smoothstep((h_vref - 14.0) / 14.0);
                    u_des = {
                        u_nom[0] + w_rl * gnc_v2.rl_residual_xy_max_m_s2 * rl_res.action[0],
                        u_nom[1] + w_rl * gnc_v2.rl_residual_xy_max_m_s2 * rl_res.action[1],
                        u_nom[2] + w_rl * gnc_v2.rl_residual_z_max_m_s2 * rl_res.action[2],
                    };
                }
            }

            Vec3 u_final = u_des;
            if (gnc_v2.cbf_enabled || gnc_v2.rl_mode == abi::RlModeId::HybridCbf) {
                CbfFilterInputCpp cbf_in{};
                cbf_in.u_des_enu = u_des;
                cbf_in.u_nominal_enu = u_nom;
                cbf_in.p_rel_xy = p_rel_xy;
                cbf_in.h_rel_m = h_vref;
                cbf_in.v_rel_xy = v_rel_xy;
                cbf_in.vz_rel_m_s = vz_eff;
                cbf_in.a_aero_enu = a_dist_obs;
                cbf_in.deck_normal_enu = n_d;
                cbf_in.gravity_m_s2 = g_loc;
                cbf_in.a_min_m_s2 = (t_min * 0.9) / mass;
                cbf_in.a_max_m_s2 = t_max / mass;
                cbf_in.max_tilt_rad = max_tilt;
                cbf_in.v_td_target_m_s = v_td;
                cbf_in.pad_safe_radius_m = asds_mode_active_ ? 2.0 : 1.8;
                cbf_in.dt_s = s.control_dt_s;
                cbf_in.asds_mode = asds_mode_active_;
                cbf_in.has_prev_u = has_cbf_prev_u_;
                cbf_in.prev_u_enu = cbf_prev_u_enu_;
                cbf_in.prev_theta_dot_rad_s = cbf_prev_theta_dot_;
                cbf_in.use_v60_cbf_hardening = vehicle.use_v60_core_physics;
                cbf_in.has_body_attitude = vehicle.use_v60_core_physics;
                cbf_in.body_tilt_xy_rad = {tilt_x, tilt_y};
                cbf_in.body_tilt_rate_xy_rad_s = {rate_tx, rate_ty};
                cbf_in.use_v100_dop_cbf = gnc_v2.use_v100_sota_gnc;

                const std::uint64_t tc0 = rt::monotonic_ns();
                const auto cbf_out = CbfSafetyFilter3DCpp::filter(cbf_in);
                const double cbf_ms = rt::elapsed_ms(tc0, rt::monotonic_ns());
                last_diag.cbf_active_steps += 1;
                last_diag.cbf_total_solve_ms += cbf_ms;
                if (cbf_ms > last_diag.cbf_max_solve_ms) last_diag.cbf_max_solve_ms = cbf_ms;
                if (cbf_out.intervened) last_diag.cbf_interventions += 1;
                if (cbf_out.fallback_used) last_diag.cbf_fallbacks += 1;
                if (cbf_out.correction_norm_m_s2 > last_diag.cbf_max_correction_m_s2) {
                    last_diag.cbf_max_correction_m_s2 = cbf_out.correction_norm_m_s2;
                }
                u_final = cbf_out.u_safe_enu;
                has_cbf_prev_u_ = true;
                cbf_prev_u_enu_ = u_final;
                cbf_prev_theta_dot_ = cbf_out.next_theta_dot_rad_s;
            }
            f_xy_req = {mass * u_final[0], mass * u_final[1]};
            fz_req = mass * u_final[2];
        }

        if (gnc_v2.use_v65_smooth_gnc) {
            // L7.5/B07: 0.35 s C^1 crossfade across terminal sub-mode switches
            const int cur_land_mode =
                (!landing_single_engine)
                    ? 1
                    : (vertical_body ? 5 : (in_hover_capture ? 4 : (mpc_ref.valid ? 2 : 3)));
            Vec3 u_cur{f_xy_req[0] / mass, f_xy_req[1] / mass, fz_req / mass};
            if (prev_land_mode_id_ != 0 && cur_land_mode != prev_land_mode_id_ &&
                has_prev_land_u_) {
                land_mode_blend_start_s_ = est.time_s;
                land_mode_blend_u0_ = prev_land_u_enu_;
            }
            const double el_mb = est.time_s - land_mode_blend_start_s_;
            if (el_mb >= 0.0 && el_mb < 0.35 && has_prev_land_u_) {
                const double w_mb = smoothstep(el_mb / 0.35);
                const double ow_mb = 1.0 - w_mb;
                u_cur = {
                    ow_mb * land_mode_blend_u0_[0] + w_mb * u_cur[0],
                    ow_mb * land_mode_blend_u0_[1] + w_mb * u_cur[1],
                    ow_mb * land_mode_blend_u0_[2] + w_mb * u_cur[2],
                };
                f_xy_req = {mass * u_cur[0], mass * u_cur[1]};
                fz_req = std::max(t_min * 0.9, mass * u_cur[2]);
            }
            prev_land_u_enu_ = {f_xy_req[0] / mass, f_xy_req[1] / mass, fz_req / mass};
            has_prev_land_u_ = true;
            prev_land_mode_id_ = cur_land_mode;
        }

        bool has_thrust_tilt = false;
        Vec2 thrust_tilt_body_xy{0.0, 0.0};
        Vec3 dir_des{0.0, 0.0, 1.0};
        if (vertical_body) {
            const double lever = std::max(cg - vehicle.nozzle_station_m, 1.0);
            const double vb_lat_scale =
                gnc_v2.use_structural_filter
                    ? smoothstep((est.time_s - (has_vb_started ? vb_started_s : est.time_s)) / 0.45)
                    : 1.0;
            const double v_rel_vb_lat = std::hypot(v_rel_xy[0], v_rel_xy[1]);
            const double r_rel_vb_lat = std::hypot(p_rel_xy[0], p_rel_xy[1]);
            const double zdn_vb_lat =
                r_wb[2] * n_d[0] + r_wb[5] * n_d[1] + r_wb[8] * n_d[2];
            const double rel_tl_vb_lat = rad2deg(std::acos(clamp_val(zdn_vb_lat, -1.0, 1.0)));
            const bool v90_asds_lat =
                vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                asds_mode_active_;
            const double r_free_cut_a =
                (v90_asds_lat && rel_tl_vb_lat > 2.55)
                    ? (1.35 + 0.70 * (1.0 - smoothstep((h_vref - 0.65) / 0.45)))
                    : 1.35;
            const double w_tl_rcs_free =
                (gnc_v2.use_v82_zerohover_glide && asds_mode_active_)
                    ? (smoothstep((rel_tl_vb_lat - 2.45) / 0.55) *
                       (1.0 - smoothstep((v_rel_vb_lat - (v90_asds_lat ? 0.85 : 0.36)) /
                                         (v90_asds_lat ? 0.40 : 0.14))) *
                       (1.0 - smoothstep((r_rel_vb_lat - r_free_cut_a) / 0.35)))
                    : 0.0;
            const double w_rcs_v82 =
                std::max(
                    smoothstep((v_rel_vb_lat - 0.12) / 0.18),
                    smoothstep((r_rel_vb_lat - 1.40) / 0.45)
                ) *
                (1.0 - w_tl_rcs_free);
            const bool v90_rcs_rtls =
                vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                (!asds_mode_active_);
            const double rcs_xy_base = vehicle.eff_rcs_xy_max();
            const double rcs_xy_cap_v82 =
                (gnc_v2.use_v82_zerohover_glide &&
                 (asds_mode_active_ || gnc_v2.use_v100_sota_gnc))
                    ? (rcs_xy_base + 38'000.0 * w_rcs_v82 * (1.0 - smoothstep((h_vref - 3.2) / 1.8)))
                    : rcs_xy_base;
            const double eff_rcs_xy_lat =
                vehicle.use_v50_full_thermo_tvc
                    ? std::min(vehicle.rcs_torque_limit_nm, rcs_xy_cap_v82)
                    : vehicle.rcs_torque_limit_nm;
            double lat_frac = vehicle.use_v50_full_thermo_tvc ? 0.80 : 0.85;
            if (asds_mode_active_ && gnc_v2.use_block2_margin_hardening) {
                const double om_err_deg =
                    rad2deg(std::hypot(om_w[0] - om_d_w[0], om_w[1] - om_d_w[1]));
                const double v_rel_vb = std::hypot(v_rel_xy[0], v_rel_xy[1]);
                double w_vh_keep = gnc_v2.use_v70_ground_vortex_ff
                                       ? smoothstep((v_rel_vb - 0.12) / 0.12)
                                       : smoothstep((v_rel_vb - 0.22) / 0.16);
                if (gnc_v2.use_v82_zerohover_glide) {
                    w_vh_keep = std::max(w_vh_keep, smoothstep((r_rel_vb_lat - 1.45) / 0.45));
                }
                const double om_lat_start = vehicle.use_v43_hoverslam_sep ? 0.12 : 0.20;
                const double om_lat_span = vehicle.use_v43_hoverslam_sep ? 0.22 : 0.25;
                const double om_lat_cut = vehicle.use_v43_hoverslam_sep ? 0.65 : 0.50;
                const double lat_base_asds =
                    gnc_v2.use_v82_zerohover_glide
                        ? 0.86
                        : (vehicle.use_v50_full_thermo_tvc ? 0.82 : 0.85);
                lat_frac = lat_base_asds + (gnc_v2.use_v82_zerohover_glide ? 0.08 : 0.09) * w_vh_keep -
                           om_lat_cut * (1.0 - 0.85 * w_vh_keep) *
                               (1.0 - smoothstep((h_vref - 0.8) / 2.7)) *
                               smoothstep((om_err_deg - om_lat_start) / om_lat_span);
                if (gnc_v2.use_v82_zerohover_glide) {
                    const double tilt_err_vb_deg =
                        rad2deg(std::hypot(vb_dir_xy[0] - tilt_x, vb_dir_xy[1] - tilt_y));
                    if (gnc_v2.use_v100_sota_gnc) {
                        // v10.1 Wave 13/16: Preserve full lateral braking at high speed (v > 1.1 m/s,
                        // protecting s5-disp-049 off=0), while yielding lateral shear when low-speed
                        // tilt_err > 1.45 deg (protecting s5-disp-106 unwind).
                        const double w_v_lat_a =
                            smoothstep((v_rel_vb - 0.20) / 0.14) *
                            (1.0 - smoothstep((tilt_err_vb_deg - 1.45) / 0.70) *
                                       (1.0 - smoothstep((v_rel_vb - 1.10) / 0.50)));
                        lat_frac *= (1.0 - 0.42 * (1.0 - 0.65 * w_v_lat_a) *
                                               smoothstep((tilt_err_vb_deg - 1.15) / 0.90) *
                                               smoothstep((h_vref - 0.45) / 0.65)) *
                                    (1.0 - 0.50 * w_tl_rcs_free);
                    } else {
                        lat_frac *= (1.0 - 0.45 * smoothstep((tilt_err_vb_deg - 1.0) / 1.0) *
                                               smoothstep((h_vref - 1.6) / 1.0)) *
                                    (1.0 - 0.50 * w_tl_rcs_free);
                    }
                    if (h_vref < 1.5) {
                        const double w_cr_guard =
                            smoothstep((om_err_deg - 0.28) / 0.16) *
                            (1.0 - smoothstep((h_vref - 0.55) / 0.95)) *
                            (1.0 - smoothstep((v_rel_vb - 0.22) / 0.10)) *
                            (1.0 - smoothstep((r_rel_vb_lat - 1.55) / 0.40));
                        lat_frac = std::min(lat_frac, 0.86 - 0.45 * w_cr_guard);
                    }
                }
            } else if (vehicle.use_v50_full_thermo_tvc && (!asds_mode_active_)) {
                const double om_xy_vb_deg =
                    rad2deg(std::hypot(est.omega_body_rad_s[0], est.omega_body_rad_s[1]));
                const double v_rel_vb = std::hypot(v_rel_xy[0], v_rel_xy[1]);
                const double w_vh_keep_r = smoothstep((v_rel_vb - 0.18) / 0.16);
                const double w_vh_hi_r = smoothstep((v_rel_vb - 0.32) / 0.14);
                const double w_om_cut_r = smoothstep((om_xy_vb_deg - 0.14) / 0.18);
                const double w_low_h_r = 1.0 - smoothstep((h_vref - 0.8) / 2.2);
                if (v90_rcs_rtls) {
                    const double w_v_need = std::max(
                        smoothstep((v_rel_vb - 0.14) / 0.16),
                        smoothstep((r_rel_vb_lat - 1.30) / 0.40)
                    );
                    const double w_cr_guard_r =
                        smoothstep((om_xy_vb_deg - 0.22) / 0.16) *
                        (1.0 - smoothstep((h_vref - 0.55) / 0.95)) *
                        (1.0 - smoothstep((v_rel_vb - 0.22) / 0.10)) *
                        (1.0 - smoothstep((r_rel_vb_lat - 1.45) / 0.35));
                    const double tl_rtls_lat = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
                    const double w_tl_rcs_free_r =
                        smoothstep((tl_rtls_lat - 2.10) / 0.55) *
                        (1.0 - smoothstep((h_vref - 1.20) / 1.00)) *
                        (1.0 - smoothstep((v_rel_vb - 0.55) / 0.30));
                    lat_frac =
                        (0.80 + 0.08 * w_v_need - 0.42 * w_cr_guard_r) *
                        (1.0 - 0.60 * w_tl_rcs_free_r);
                } else {
                    lat_frac *= std::max(
                        0.22,
                        1.0 - 0.72 * w_low_h_r * (1.0 - 0.82 * w_vh_hi_r) *
                                  std::max(w_om_cut_r, 0.75 * (1.0 - w_vh_keep_r))
                    );
                }
                if (gnc_v2.use_v82_zerohover_glide) {
                    const double tilt_err_vb_r_deg =
                        rad2deg(std::hypot(vb_dir_xy[0] - tilt_x, vb_dir_xy[1] - tilt_y));
                    if (gnc_v2.use_v100_sota_gnc) {
                        const double w_v_lat_r = smoothstep((v_rel_vb - 0.20) / 0.14);
                        lat_frac *=
                            1.0 - 0.42 * (1.0 - 0.65 * w_v_lat_r) *
                                      smoothstep((tilt_err_vb_r_deg - 1.15) / 0.90) *
                                      smoothstep((h_vref - 0.45) / 0.65);
                    } else {
                        lat_frac *= 1.0 - 0.45 * smoothstep((tilt_err_vb_r_deg - 0.8) / 0.8) *
                                              smoothstep((h_vref - 1.2) / 1.0);
                    }
                }
            }
            const double lat_lim = lat_frac * vb_lat_scale * eff_rcs_xy_lat / lever;
            const Vec2 f_center{fz_req * std::sin(tilt_x), fz_req * std::sin(tilt_y)};
            Vec2 df{f_xy_req[0] - f_center[0], f_xy_req[1] - f_center[1]};
            const double df_nrm = std::hypot(df[0], df[1]);
            if (df_nrm > lat_lim && df_nrm > 1e-9) {
                df[0] *= lat_lim / df_nrm;
                df[1] *= lat_lim / df_nrm;
            }
            f_xy_req = {f_center[0] + df[0], f_center[1] + df[1]};
            const Vec3 f_req_w{f_xy_req[0], f_xy_req[1], fz_req};
            const Vec3 f_req_b = m3_tmul_v3(r_wb, f_req_w);
            const double f_req_nrm = std::max(norm3(f_req_b), 1.0);
            has_thrust_tilt = true;
            thrust_tilt_body_xy = {
                std::asin(clamp_val(f_req_b[0] / f_req_nrm, -0.5, 0.5)),
                std::asin(clamp_val(f_req_b[1] / f_req_nrm, -0.5, 0.5)),
            };
            dir_des = {vb_dir_xy[0], vb_dir_xy[1], 1.0};
        } else {
            const double f_xy_mag = std::hypot(f_xy_req[0], f_xy_req[1]);
            const double max_f_xy = fz_req * std::sin(max_tilt) / std::max(std::cos(max_tilt), 0.5);
            if (f_xy_mag > max_f_xy && f_xy_mag > 1e-9) {
                f_xy_req[0] *= max_f_xy / f_xy_mag;
                f_xy_req[1] *= max_f_xy / f_xy_mag;
            }
            const Vec3 dir_thrust{f_xy_req[0], f_xy_req[1], fz_req};
            const Mat3 r_dir = coords::quat_to_rotmat(coords::pointing_dir_to_quat_wxyz(dir_thrust));
            const auto ba_dir = forces::compute_body_aero_3d(
                est.pos_enu_m[2],
                est.vel_enu_m_s,
                r_dir,
                {0.0, 0.0, 0.0},
                cg,
                *forecast_atmo,
                *forecast_wind,
                est.time_s,
                force_params,
                cached_drag_scale,
                false,
                {0.0, 0.0, 0.0},
                1.0,
                0.0,
                {0.0, 0.0, 0.0}
            );
            const double denom_gd = std::max(lever_trim * mass * a_t_sm, 1.0);
            const double lim_gd = 0.85 * std::sin(max_gim_rad);
            const double g_trim_x =
                std::asin(clamp_val(ba_dir.tau_body_nm[1] / denom_gd, -lim_gd, lim_gd));
            const double g_trim_y =
                std::asin(clamp_val(-ba_dir.tau_body_nm[0] / denom_gd, -lim_gd, lim_gd));
            const double dt_n = std::max(norm3(dir_thrust), 1e-9);
            const Vec3 t_unit{dir_thrust[0] / dt_n, dir_thrust[1] / dt_n, dir_thrust[2] / dt_n};
            double tx_b = std::atan2(t_unit[0], std::max(t_unit[2], 0.1)) - g_trim_x;
            double ty_b = std::atan2(t_unit[1], std::max(t_unit[2], 0.1)) - g_trim_y;
            const double b_tilt_mag = std::hypot(tx_b, ty_b);
            if (b_tilt_mag > max_tilt && b_tilt_mag > 1e-12) {
                const double sc_b = max_tilt / b_tilt_mag;
                tx_b *= sc_b;
                ty_b *= sc_b;
            }
            dir_des = {
                std::sin(tx_b), std::sin(ty_b) * std::cos(tx_b), std::cos(tx_b) * std::cos(ty_b)
            };
        }

        const double f_mag =
            std::sqrt(f_xy_req[0] * f_xy_req[0] + f_xy_req[1] * f_xy_req[1] + fz_req * fz_req);
        double throttle = throttle_for_thrust_n(f_mag, p_pa, active_engines);
        if (vehicle.use_v43_hoverslam_sep && landing_single_engine && (!vertical_body) &&
            est.engine_throttle > 0.02 && active_engines == 1) {
            const double gim_mag_deg = rad2deg(std::hypot(est.gimbal_rad[0], est.gimbal_rad[1]));
            const double w_gim = smoothstep((gim_mag_deg - 0.35) / 0.75);
            const double max_up_dthr = 0.0068 + (1.0 - w_gim) * 0.025;
            if (throttle > est.engine_throttle + max_up_dthr) {
                throttle = vehicle.quantize_throttle(
                    std::max(lo1, est.engine_throttle + max_up_dthr), active_engines
                );
            }
        }

        bool meco3 =
            asds_mode_active_
                ? (landing_single_engine && h_vref <= 0.15 && (est.vel_enu_m_s[2] - v_d[2]) >= 0.20)
                : (landing_single_engine && h_vref <= 0.25 && est.vel_enu_m_s[2] >= 0.05);
        if (meco3 && (!gnc_v2.use_chopstick_catch) && gnc_v2.use_strapdown_mekf &&
            est.has_radar_foot_height && est.radar_foot_height_m > 0.15) {
            meco3 = false;
        }
        if (meco3) {
            throttle = 0.0;
            active_engines = 0;
            has_thrust_tilt = false;
        }

        const double lit_thr = 0.5 * lo1;
        const Vec3 d_ret_lb = retro_dir(air_vel(est), 20.0);
        const double el_lb =
            est.time_s - (has_landing_started ? landing_started_s : est.time_s);
        const bool any_eo_lb =
            fdir_enabled && (fdir.engine_failed[0] || fdir.engine_failed[1] ||
                             fdir.engine_failed[2] || fdir.engine_failed[3] ||
                             fdir.engine_failed[4] || fdir.engine_failed[5] ||
                             fdir.engine_failed[6]);
        bool sym3_healthy_lb = (active_engines == 3);
        if (sym3_healthy_lb && has_land_mask && fdir_enabled) {
            for (int i = 0; i < 7; ++i) {
                if (land_mask_7[i] && fdir.engine_failed[i]) {
                    sym3_healthy_lb = false;
                    break;
                }
            }
        }
        if (vehicle.use_v50_full_thermo_tvc &&
            ((!asds_mode_active_) || gnc_v2.use_v70_ground_vortex_ff) &&
            (!landing_single_engine) && (!vertical_body) && (!meco3) &&
            ((!any_eo_lb) || (gnc_v2.use_v82_zerohover_glide && is_abort && sym3_healthy_lb)) &&
            active_engines == 3 && el_lb < 0.45 &&
            est.engine_throttle <
                ((gnc_v2.use_v82_zerohover_glide && asds_mode_active_)
                     ? 0.180
                     : (gnc_v2.use_v82_zerohover_glide
                            ? 0.210
                            : (gnc_v2.use_v70_ground_vortex_ff ? 0.220 : 0.185)))) {
            const bool v90_fast_spool =
                vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0;
            const double kick_g_lb =
                v90_fast_spool
                    ? 4.05
                    : (gnc_v2.use_v82_zerohover_glide
                           ? (asds_mode_active_ ? 4.90 : 4.75)
                           : (gnc_v2.use_v70_ground_vortex_ff ? 4.10 : 3.90));
            const double kick_cap =
                gnc_v2.use_v82_zerohover_glide
                    ? (asds_mode_active_ ? 0.34 : 0.330)
                    : (gnc_v2.use_v70_ground_vortex_ff ? 0.35 : 0.32);
            const double aero_drag_kick_n =
                v90_fast_spool
                    ? norm3(aero_f)
                    : ((gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_))
                           ? (0.72 * norm3(aero_f))
                           : 0.0);
            const double kick_f_n = std::max(0.0, kick_g_lb * mass * 9.80665 - aero_drag_kick_n);
            const double kick_thr = std::min(kick_cap, kick_f_n / std::max(full_t, 1.0));
            throttle = std::max(throttle, vehicle.quantize_throttle(kick_thr, active_engines));
        }
        Vec4 q_des{};
        if (est.engine_throttle < lit_thr) {
            q_des = coords::pointing_dir_to_quat_wxyz(d_ret_lb);
        } else if (gnc_v2.use_structural_filter && el_lb < 0.90) {
            const double b_ign_t0 = gnc_v2.use_v82_zerohover_glide ? 0.35 : 0.20;
            const double b_ign = smoothstep((el_lb - b_ign_t0) / 0.55);
            const double du_n = std::max(norm3(dir_des), 1e-9);
            const Vec3 d_u{dir_des[0] / du_n, dir_des[1] / du_n, dir_des[2] / du_n};
            q_des = coords::pointing_dir_to_quat_wxyz({
                (1.0 - b_ign) * d_ret_lb[0] + b_ign * d_u[0],
                (1.0 - b_ign) * d_ret_lb[1] + b_ign * d_u[1],
                (1.0 - b_ign) * d_ret_lb[2] + b_ign * d_u[2],
            });
        } else {
            q_des = coords::pointing_dir_to_quat_wxyz(dir_des);
        }

        const double w_td_urg =
            (gnc_v2.use_v82_zerohover_glide && asds_mode_active_ && landing_single_engine &&
             (!vertical_body))
                ? (smoothstep((55.0 - h_vref) / 22.0) *
                   (1.0 - smoothstep((r_xy_now - 14.0) / 3.0)) *
                   std::max(
                       smoothstep((r_xy_now - 1.2) / 1.8),
                       smoothstep((std::hypot(v_rel_xy[0], v_rel_xy[1]) - 1.4) / 1.4)
                   ))
                : 0.0;
        double land_rate_lim =
            (gnc_v2.use_v82_zerohover_glide && asds_mode_active_ && landing_single_engine &&
             (!vertical_body))
                ? (4.6 + 4.4 * smoothstep((h_vref - 95.0) / 55.0) +
                   std::max(2.6 * w_td_urg, 1.8 * w_mpc_ov_guard))
                : 9.0;
        double w_hw_env_rl = 0.0;
        if (vertical_body && gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) &&
            forecast_wind != nullptr) {
            const Vec3 w_fc0_rl = forecast_wind->at(10.0, est.time_s);
            const Vec3 w_fc10_rl = forecast_wind->at(10'000.0, est.time_s);
            const double w_fc0_rl_mag = std::hypot(w_fc0_rl[0], w_fc0_rl[1]);
            const double w_fc10_rl_mag = std::hypot(w_fc10_rl[0], w_fc10_rl[1]);
            w_hw_env_rl = std::max(
                smoothstep((w_fc0_rl_mag - 11.1) / 1.2),
                smoothstep((w_fc10_rl_mag - 21.6) / 0.75) *
                    smoothstep((w_fc0_rl_mag - 6.0) / 1.5)
            );
        }
        bool has_land_fb_rate_lim = false;
        double land_fb_rate_lim = 9.0;
        if (vertical_body &&
            rad2deg(coords::tilt_angle_rad(est.quat_wxyz)) <
                ((asds_mode_active_ || gnc_v2.use_v82_zerohover_glide) ? 4.5 : 2.9)) {
            if (asds_mode_active_) {
                if (gnc_v2.use_block2_margin_hardening) {
                    land_rate_lim = 2.8 + 3.2 * smoothstep((h_vref - 2.00) / 4.50);
                    has_land_fb_rate_lim = true;
                    const double v_fb_gain = gnc_v2.use_v82_zerohover_glide ? 0.20 : 0.32;
                    const double v_fb_h0 = gnc_v2.use_v82_zerohover_glide ? 0.18 : 0.10;
                    const double fb_amp_asds = gnc_v2.use_v82_zerohover_glide ? 5.15 : 3.95;
                    const double fb_h0_asds = gnc_v2.use_v82_zerohover_glide ? 1.10 : 1.35;
                    const double fb_sp_asds = gnc_v2.use_v82_zerohover_glide ? 3.40 : 3.80;
                    land_fb_rate_lim =
                        vehicle.use_v50_full_thermo_tvc
                            ? (0.05 + fb_amp_asds * smoothstep((h_vref - fb_h0_asds) / fb_sp_asds) +
                               v_fb_gain *
                                   smoothstep((std::hypot(v_rel_xy[0], v_rel_xy[1]) - 0.16) / 0.18) *
                                   smoothstep((h_vref - v_fb_h0) / 0.50))
                            : (0.05 + 3.95 * smoothstep((h_vref - 2.00) / 4.50));
                    if (vehicle.use_v50_full_thermo_tvc) {
                        const double zdn_now =
                            r_wb[2] * n_d[0] + r_wb[5] * n_d[1] + r_wb[8] * n_d[2];
                        const double rel_tl_now = rad2deg(std::acos(clamp_val(zdn_now, -1.0, 1.0)));
                        if (rel_tl_now > 2.25) {
                            land_fb_rate_lim +=
                                0.32 * smoothstep((rel_tl_now - 2.25) / 0.45) *
                                smoothstep((h_vref - 0.35) / 0.50);
                        }
                        if (rel_tl_now > 2.75) {
                            land_fb_rate_lim +=
                                1.65 * smoothstep((rel_tl_now - 2.75) / 0.75) *
                                smoothstep((h_vref - 1.15) / 1.15);
                        }
                        if (gnc_v2.use_v82_zerohover_glide && rel_tl_now > 2.20) {
                            const double w_tl_safe =
                                smoothstep((rel_tl_now - 2.20) / 0.85) *
                                smoothstep((h_vref - 0.75) / 0.65);
                            const double w_tl_emg =
                                smoothstep((rel_tl_now - 2.40) / 0.50) *
                                smoothstep((h_vref - 0.35) / 0.50);
                            land_fb_rate_lim += 3.00 * std::max(w_tl_safe, w_tl_emg);
                            if (vehicle.rcs_proportional_mode &&
                                vehicle.ascent_slender_lift_slope > 0.0) {
                                land_fb_rate_lim +=
                                    1.65 * smoothstep((rel_tl_now - 2.30) / 0.45) *
                                    smoothstep((h_vref - 0.20) / 0.30);
                            }
                        }
                    }
                    if (gnc_v2.use_v82_zerohover_glide && h_vref > 0.22) {
                        const double wt_rec_tp =
                            std::max(0.92, smoothstep((h_vref - 12.0) / 10.0));
                        const double dtx_wt = tilt_x - vb_wind_trim_xy_[0] * wt_rec_tp;
                        const double dty_wt = tilt_y - vb_wind_trim_xy_[1] * wt_rec_tp;
                        const double e_wt_rad = std::hypot(dtx_wt, dty_wt);
                        const double ax_rec =
                            a_t_sm * tilt_x +
                            clamp_val(aero_f[0] / mass + land_bxy_smooth_[0] + a_cor[0], -2.2, 2.2);
                        const double ay_rec =
                            a_t_sm * tilt_y +
                            clamp_val(aero_f[1] / mass + land_bxy_smooth_[1] + a_cor[1], -2.2, 2.2);
                        const double v_dot_a = v_rel_xy[0] * ax_rec + v_rel_xy[1] * ay_rec;
                        const double v_rel_r = std::hypot(v_rel_xy[0], v_rel_xy[1]);
                        const double v_dot_t_a =
                            v_rel_xy[0] * tilt_x + v_rel_xy[1] * tilt_y;
                        land_fb_rate_lim +=
                            1.65 * smoothstep((v_dot_a - 0.03) / 0.12) *
                            smoothstep((v_rel_r - 0.22) / 0.18) *
                            smoothstep((h_vref - 0.25) / 0.55) +
                            2.60 * smoothstep((v_dot_t_a - 0.005) / 0.012) *
                            smoothstep((v_rel_r - 0.22) / 0.16) *
                            smoothstep((h_vref - 0.22) / 0.55) +
                            1.10 * smoothstep((e_wt_rad - deg2rad(0.85)) / deg2rad(0.75)) *
                            smoothstep((h_vref - 1.15) / 0.70) +
                            1.00 * smoothstep((r_xy_now - 1.65) / 0.55) *
                            smoothstep((h_vref - 1.15) / 0.70);
                    }
                    if (gnc_v2.use_v100_sota_gnc && h_vref > 0.12) {
                        // v10.1 Wave 11: Unchoke ASDS feedback rate limit below h = 1.1 m strictly
                        // in strong wind (a_wnd > 0.52) when drifting and lagging upwind vb_dir_xy,
                        // keeping s3-sens-007 & s5-066 sharp without exciting calm contact_rate.
                        const double a_wnd_rl101 =
                            std::hypot(aero_f[0] / mass + land_bxy_smooth_[0],
                                       aero_f[1] / mass + land_bxy_smooth_[1]);
                        const double v_rel_r101 = std::hypot(v_rel_xy[0], v_rel_xy[1]);
                        const double e_vb_a_deg =
                            rad2deg(std::hypot(vb_dir_xy[0] - tilt_x, vb_dir_xy[1] - tilt_y));
                        land_fb_rate_lim +=
                            1.95 * smoothstep((a_wnd_rl101 - 0.52) / 0.22) *
                            smoothstep((v_rel_r101 - 0.26) / 0.18) *
                            smoothstep((e_vb_a_deg - 0.45) / 0.55) *
                            smoothstep((h_vref - 0.12) / 0.35);
                    }
                } else {
                    land_rate_lim = 2.2 + 3.8 * smoothstep((h_vref - 2.00) / 4.50);
                    has_land_fb_rate_lim = true;
                    land_fb_rate_lim = 0.05 + 3.95 * smoothstep((h_vref - 2.00) / 4.50);
                }
            } else if (gnc_v2.use_structural_filter) {
                const double h_rl_r =
                    vehicle.rcs_proportional_mode ? std::max(0.0, h_vref - 0.14) : h_vref;
                land_rate_lim =
                    gnc_v2.use_v82_zerohover_glide
                        ? (0.06 + 5.94 * smoothstep((h_rl_r - 0.72) / 3.10))
                        : (0.06 + 5.94 * smoothstep((h_vref - 2.00) / 4.50));
                if (gnc_v2.use_v82_zerohover_glide) {
                    const double tl_rtls_vb = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
                    const double tl_rec_floor =
                        2.6 * smoothstep((tl_rtls_vb - 2.20) / 1.00) *
                        smoothstep((h_rl_r - 1.20) / 2.20);
                    const double v_rtls_vb = std::hypot(v_rel_xy[0], v_rel_xy[1]);
                    const double v_rec_floor =
                        0.16 * smoothstep((v_rtls_vb - 0.22) / 0.18) *
                        smoothstep((h_rl_r - 0.35) / 0.50);
                    double ww_rtls_boost = 0.0;
                    if (h_rl_r > 0.25) {
                        const double wt_fl_rec_r =
                            0.68 +
                            0.24 * std::max(
                                       smoothstep((v_rtls_vb - 0.18) / 0.25),
                                       smoothstep((r_xy_now - 0.85) / 0.65)
                                   );
                        const double wt_rec_r =
                            std::max(wt_fl_rec_r, smoothstep((h_vref - 6.8) / 8.5));
                        const double dtx_wt_r = tilt_x - vb_wind_trim_xy_[0] * wt_rec_r;
                        const double dty_wt_r = tilt_y - vb_wind_trim_xy_[1] * wt_rec_r;
                        const double e_wt_rad_r = std::hypot(dtx_wt_r, dty_wt_r);
                        const double ax_rec_r = a_t_sm * dtx_wt_r;
                        const double ay_rec_r = a_t_sm * dty_wt_r;
                        const double v_dot_a_r = v_rel_xy[0] * ax_rec_r + v_rel_xy[1] * ay_rec_r;
                        const double v_dot_t_r = v_rel_xy[0] * tilt_x + v_rel_xy[1] * tilt_y;
                        ww_rtls_boost =
                            1.35 * smoothstep((v_dot_a_r - 0.03) / 0.12) *
                            smoothstep((v_rtls_vb - 0.16) / 0.16) *
                            smoothstep((h_rl_r - 0.25) / 0.55) +
                            1.25 * smoothstep((e_wt_rad_r - deg2rad(0.60)) / deg2rad(0.65)) *
                            smoothstep((h_rl_r - 0.35) / 0.60) +
                            1.15 * smoothstep((v_rtls_vb - 0.38) / 0.18) *
                            smoothstep((h_rl_r - 0.40) / 0.50) *
                            (1.0 - smoothstep((tl_rtls_vb - 2.35) / 0.55)) +
                            0.85 * smoothstep((v_rtls_vb - 0.45) / 0.20) *
                            smoothstep((h_rl_r - 0.35) / 0.45) *
                            (1.0 - smoothstep((tl_rtls_vb - 2.35) / 0.55)) +
                            2.40 * smoothstep((v_dot_t_r - 0.005) / 0.012) *
                            smoothstep((v_rtls_vb - 0.24) / 0.16) *
                            smoothstep((h_rl_r - 0.25) / 0.45);
                    }
                    land_rate_lim = std::max({land_rate_lim + ww_rtls_boost, tl_rec_floor, v_rec_floor});
                    const double w_hw_rl_eff =
                        (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0)
                            ? 1.0
                            : w_hw_env_rl;
                    if (w_hw_rl_eff > 1e-6) {
                        const double w_tl_safe_r =
                            smoothstep((tl_rtls_vb - 2.05) / 0.80) *
                            smoothstep((h_rl_r - 0.65) / 0.65);
                        const double w_tl_emg_r =
                            smoothstep((tl_rtls_vb - 2.25) / 0.50) *
                            smoothstep((h_rl_r - 0.30) / 0.45);
                        land_rate_lim +=
                            w_hw_rl_eff * (1.80 * std::max(w_tl_safe_r, w_tl_emg_r));
                        if (vehicle.rcs_proportional_mode &&
                            vehicle.ascent_slender_lift_slope > 0.0) {
                            if (gnc_v2.use_v100_sota_gnc) {
                                // v10.1 Wave 2: Lift 0.08 -> 0.55 m so final 0.5 m settles cleanly
                                // (eliminates s5-disp-016 & r39-c020 contact_rate spikes), while
                                // gating downwind-freeze recovery strictly to downwind tilt/small-tilt.
                                land_rate_lim +=
                                    1.15 * smoothstep((tl_rtls_vb - 2.25) / 0.45) *
                                    smoothstep((h_rl_r - 0.55) / 0.45) *
                                    (1.0 - smoothstep((r_xy_now - 2.4) / 0.8)) +
                                    1.85 * smoothstep((tl_rtls_vb - 2.55) / 0.40) *
                                    smoothstep((h_rl_r - 0.08) / 0.22);
                                const double tl_err_lo_r = rad2deg(
                                    std::hypot(vb_dir_xy[0] - tilt_x, vb_dir_xy[1] - tilt_y)
                                );
                                const double v_dot_t_lo =
                                    v_rel_xy[0] * tilt_x + v_rel_xy[1] * tilt_y;
                                if (h_rl_r > 0.35 && tl_err_lo_r > 1.1 && v_rtls_vb > 0.20 &&
                                    (v_dot_t_lo > 0.002 || tl_rtls_vb < 1.25)) {
                                    land_rate_lim = std::max(
                                        land_rate_lim,
                                        1.50 * smoothstep((tl_err_lo_r - 1.1) / 0.9) *
                                            smoothstep((v_rtls_vb - 0.20) / 0.14) *
                                            smoothstep((h_rl_r - 0.35) / 0.40)
                                    );
                                }
                                if (h_rl_r > 0.14 && tl_err_lo_r > 0.85 && tl_rtls_vb < 1.55 &&
                                    (v_rtls_vb > 0.32 || r_xy_now > 1.85)) {
                                    // v10.1 Wave 13: Prevent 0.06 deg/s low-tilt freeze below
                                    // h = 0.5 m when braking fast drift or off-pad (r32-c006,
                                    // r31-c057), bounded <= 0.42 deg/s near touchdown.
                                    const double lo_rl_cap =
                                        0.42 + 0.90 * smoothstep((h_rl_r - 0.24) / 0.24);
                                    land_rate_lim = std::max(
                                        land_rate_lim,
                                        lo_rl_cap * smoothstep((tl_err_lo_r - 0.85) / 0.60) *
                                            std::max(smoothstep((v_rtls_vb - 0.32) / 0.18),
                                                     smoothstep((r_xy_now - 1.85) / 0.35)) *
                                            smoothstep((h_rl_r - 0.14) / 0.14)
                                    );
                                }
                                if (h_rl_r < 0.55 && tl_rtls_vb < 2.35 && v_rtls_vb < 0.25) {
                                    const double w_td_q_r =
                                        (1.0 - smoothstep((h_rl_r - 0.18) / 0.37)) *
                                        (1.0 - smoothstep((tl_rtls_vb - 1.90) / 0.45)) *
                                        (1.0 - smoothstep((v_rtls_vb - 0.15) / 0.10));
                                    land_rate_lim =
                                        (1.0 - w_td_q_r) * land_rate_lim + w_td_q_r * 0.24;
                                }
                                // v10.1 Wave 6: Smooth terminal kinematic rate cap on RTLS strictly
                                // when tl_rtls_vb < 2.60 deg (so heavily tilted rockets like r07-c042
                                // unwind at full speed before capping, while r39-c020 settles < 0.3 d/s).
                                if (h_rl_r < 1.55 && tl_rtls_vb < 2.60) {
                                    const double low_tl_need = std::max(
                                        smoothstep((v_rtls_vb - 0.18) / 0.16),
                                        smoothstep((r_xy_now - 1.70) / 0.35)
                                    );
                                    const double rtls_td_rl_cap =
                                        0.26 + 2.40 * smoothstep((h_rl_r - 0.35) / 1.10) +
                                        1.20 * smoothstep((tl_rtls_vb - 2.15) / 0.45) *
                                            smoothstep((h_rl_r - 0.25) / 0.45) +
                                        1.25 * low_tl_need *
                                            (1.0 - smoothstep((tl_rtls_vb - 1.95) / 0.45)) *
                                            smoothstep((h_rl_r - 0.14) / 0.25);
                                    land_rate_lim = std::min(land_rate_lim, rtls_td_rl_cap);
                                }
                            } else {
                                land_rate_lim +=
                                    1.15 * smoothstep((tl_rtls_vb - 2.25) / 0.45) *
                                    smoothstep((h_rl_r - 0.08) / 0.25) *
                                    (1.0 - smoothstep((r_xy_now - 2.4) / 0.8));
                            }
                        }
                    }
                }
                if (gnc_v2.use_block2_margin_hardening &&
                    h_vref < (gnc_v2.use_v82_zerohover_glide ? 7.5 : 7.0)) {
                    has_land_fb_rate_lim = true;
                    land_fb_rate_lim = land_rate_lim;
                }
            } else {
                land_rate_lim = 0.25 + 5.75 * smoothstep((h_vref - 0.65) / 3.1);
            }
        }
        const bool v90_vb_acc_mode =
            vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0;
        double w_vb_urgent = 0.0;
        double tl_err_vb_deg = 0.0;
        if (vertical_body && gnc_v2.use_v82_zerohover_glide &&
            (asds_mode_active_ || v90_vb_acc_mode) && h_vref > (v90_vb_acc_mode ? 1.0 : 4.5)) {
            tl_err_vb_deg =
                rad2deg(std::hypot(vb_dir_xy[0] - tilt_x, vb_dir_xy[1] - tilt_y));
            const double v_vb_now = std::hypot(v_rel_xy[0], v_rel_xy[1]);
            w_vb_urgent =
                smoothstep((h_vref - (v90_vb_acc_mode ? 1.0 : 4.5)) /
                           (v90_vb_acc_mode ? 1.5 : 2.5)) *
                std::max(
                    smoothstep((tl_err_vb_deg - (v90_vb_acc_mode ? 2.0 : 2.8)) /
                               (v90_vb_acc_mode ? 1.6 : 1.8)),
                    smoothstep((v_vb_now - 1.55) / 0.85)
                );
        }
        const double vb_blend_tau =
            (gnc_v2.use_v82_zerohover_glide && asds_mode_active_)
                ? (0.48 - 0.20 * w_vb_urgent)
                : 0.28;
        const double vb_blend =
            vertical_body
                ? smoothstep((est.time_s - (has_vb_started ? vb_started_s : est.time_s)) / vb_blend_tau)
                : 1.0;
        const double v90_asds_tl_acc =
            (vertical_body && v90_vb_acc_mode && asds_mode_active_)
                ? (1.20 *
                   smoothstep(
                       (rad2deg(std::acos(clamp_val(
                            r_wb[2] * n_d[0] + r_wb[5] * n_d[1] + r_wb[8] * n_d[2], -1.0, 1.0
                        ))) -
                        2.10) /
                       0.60
                   ) *
                   (1.0 - smoothstep((h_vref - 2.6) / 1.5)))
                : 0.0;
        const double v91_asds_vb_hi_acc =
            (vertical_body && v90_vb_acc_mode && asds_mode_active_ &&
             vehicle.gimbal_limit_deg >= 11.5)
                ? (2.25 * smoothstep((h_vref - 3.0) / 3.0) *
                   smoothstep((tl_err_vb_deg - 6.0) / 3.5))
                : 0.0;
        const double om_xy_vb_deg =
            rad2deg(std::hypot(est.omega_body_rad_s[0], est.omega_body_rad_s[1]));
        const double v101_rtls_rate_brk_acc =
            (gnc_v2.use_v100_sota_gnc && vertical_body && (!asds_mode_active_))
                ? (2.40 * smoothstep((om_xy_vb_deg - 0.45) / 0.65) *
                   (1.0 - smoothstep((h_vref - 2.2) / 1.4)))
                : 0.0;
        double w_v101_vb_ov = 0.0;
        if (gnc_v2.use_v100_sota_gnc && vertical_body && h_vref > 1.25) {
            // v10.1 Wave 19: First-principles VerticalBrake overshoot arrest & high-tilt unwind
            // authority strictly above h = 1.25 m: requires actual overshoot rate (> 1.8 deg/s)
            // OR high existing body tilt (> 3.0 deg) with large unwind error (> 3.2 deg).
            // Strictly 0.0 on low-tilt calm approaches (mcasdswet2k-r04-021, tilt <= 1.5 deg).
            const double e_ld_x = vb_dir_xy[0] - (tilt_x + 0.40 * rate_tx);
            const double e_ld_y = vb_dir_xy[1] - (tilt_y + 0.40 * rate_ty);
            const double ov_rx = (e_ld_x * rate_tx < 0.0) ? std::abs(rate_tx) : 0.0;
            const double ov_ry = (e_ld_y * rate_ty < 0.0) ? std::abs(rate_ty) : 0.0;
            const double ov_rate_deg = rad2deg(std::hypot(ov_rx, ov_ry));
            const double tl_err_v101 =
                rad2deg(std::hypot(vb_dir_xy[0] - tilt_x, vb_dir_xy[1] - tilt_y));
            const double tl_now_v101 = rad2deg(std::hypot(tilt_x, tilt_y));
            w_v101_vb_ov =
                smoothstep((h_vref - 1.25) / 1.00) *
                std::max(
                    smoothstep((ov_rate_deg - 1.8) / 1.8),
                    smoothstep((tl_now_v101 - 3.0) / 1.6) * smoothstep((tl_err_v101 - 3.2) / 2.5)
                );
        }
        const double vb_acc =
            (gnc_v2.use_v82_zerohover_glide && asds_mode_active_)
                ? (2.00 + 0.35 * vb_blend + 0.50 * w_vb_urgent +
                   0.62 * (1.0 - smoothstep((h_vref - 0.80) / 1.40)) + v90_asds_tl_acc +
                   v91_asds_vb_hi_acc + 4.20 * w_v101_vb_ov)
                : (2.30 + 0.50 * vb_blend + (v90_vb_acc_mode ? (1.80 * w_vb_urgent) : 0.0) +
                   v101_rtls_rate_brk_acc + 3.80 * w_v101_vb_ov);
        double land_acc_lim = 3.05;
        if (vertical_body) {
            land_acc_lim = vb_acc;
        } else if (gnc_v2.use_structural_filter) {
            const double ign_acc_ramp = smoothstep((el_lb - 0.42) / 0.55);
            land_acc_lim =
                0.85 + 1.95 * ign_acc_ramp * smoothstep((est.engine_throttle - lit_thr) / 0.030) +
                (v90_vb_acc_mode
                     ? std::max(1.80 * w_v90_unwind_acc,
                                (!asds_mode_active_) ? (2.20 * w_mpc_ov_guard) : 0.0)
                     : 0.0);
        }

        const bool pre_ign =
            (asds_mode_active_ || gnc_v2.use_structural_filter) && (est.engine_throttle < lit_thr);
        if (pre_ign) {
            land_acc_lim =
                std::min(land_acc_lim, gnc_v2.use_block2_margin_hardening ? 0.55 : 0.65);
        }
        bool rtls_hiq_ign = false;
        const double el_ig_lim =
            gnc_v2.use_v82_zerohover_glide ? (asds_mode_active_ ? 1.15 : 1.00) : 0.45;
        if (((vehicle.use_v50_full_thermo_tvc && (!asds_mode_active_)) ||
             gnc_v2.use_v82_zerohover_glide) &&
            (!vertical_body) && (el_lb < el_ig_lim)) {
            const double rho_ig = forecast_atmo->at(est.pos_enu_m[2])[2];
            const double v2_ig = est.vel_enu_m_s[0] * est.vel_enu_m_s[0] +
                                 est.vel_enu_m_s[1] * est.vel_enu_m_s[1] +
                                 est.vel_enu_m_s[2] * est.vel_enu_m_s[2];
            const double q_lb_ig = 0.5 * rho_ig * v2_ig;
            const double q_ig_thr =
                gnc_v2.use_v82_zerohover_glide
                    ? 6'000.0
                    : (gnc_v2.use_v70_ground_vortex_ff ? 6'500.0 : 7'500.0);
            if (q_lb_ig > q_ig_thr) {
                const double q_ig_w = smoothstep((q_lb_ig - q_ig_thr) / 1'500.0);
                const double t_ig_w =
                    gnc_v2.use_v82_zerohover_glide
                        ? (asds_mode_active_
                               ? (1.0 - smoothstep((el_lb - 0.85) / 0.30))
                               : (1.0 - smoothstep((el_lb - 0.72) / 0.28)))
                        : (gnc_v2.use_v70_ground_vortex_ff
                               ? (1.0 - smoothstep((el_lb - 0.30) / 0.20))
                               : (1.0 - smoothstep((el_lb - 0.18) / 0.27)));
                const double ig_q_base =
                    gnc_v2.use_v82_zerohover_glide
                        ? (asds_mode_active_ ? 0.14 : 0.16)
                        : (gnc_v2.use_v70_ground_vortex_ff ? 0.35 : 0.55);
                const double ig_q_cap = ig_q_base + (1.0 - q_ig_w * t_ig_w) * (2.80 - ig_q_base);
                land_acc_lim = std::min(land_acc_lim, ig_q_cap);
                rtls_hiq_ign =
                    gnc_v2.use_v82_zerohover_glide
                        ? ((el_lb < (asds_mode_active_ ? 1.05 : 0.90)) && (q_lb_ig > 6'800.0))
                        : (gnc_v2.use_v70_ground_vortex_ff
                               ? ((el_lb < 0.45) && (q_lb_ig > 6'800.0))
                               : ((el_lb < 0.35) && (q_lb_ig > 8'000.0)));
            }
        }
        double w_v90_trk_err = 0.0;
        double w_v90_asds_trk = 0.0;
        if (gnc_v2.use_v82_zerohover_glide && (!vertical_body)) {
            const double rho_lb_q = forecast_atmo->at(est.pos_enu_m[2])[2];
            const double v2_lb_q = est.vel_enu_m_s[0] * est.vel_enu_m_s[0] +
                                   est.vel_enu_m_s[1] * est.vel_enu_m_s[1] +
                                   est.vel_enu_m_s[2] * est.vel_enu_m_s[2];
            const double q_lb_now = 0.5 * rho_lb_q * v2_lb_q;
            if (v90_vb_acc_mode && (!asds_mode_active_) && landing_single_engine && (!pre_ign) &&
                el_lb > 1.0) {
                const Mat3 r_des_tr = coords::quat_to_rotmat(q_des);
                const double z_dot_tr =
                    r_wb[2] * r_des_tr[2] + r_wb[5] * r_des_tr[5] + r_wb[8] * r_des_tr[8];
                const double tl_err_mpc_deg = rad2deg(std::acos(clamp_val(z_dot_tr, -1.0, 1.0)));
                const double tcmd_x_tr = std::atan2(r_des_tr[2], std::max(r_des_tr[8], 1e-6));
                const double tcmd_y_tr = std::atan2(r_des_tr[5], std::max(r_des_tr[8], 1e-6));
                const double tl_err_pred_deg = rad2deg(std::hypot(
                    (tilt_x + 0.45 * rate_tx) - tcmd_x_tr,
                    (tilt_y + 0.45 * rate_ty) - tcmd_y_tr
                ));
                const double tl_err_eff_deg = std::max(tl_err_mpc_deg, tl_err_pred_deg);
                w_v90_trk_err = smoothstep((tl_err_eff_deg - 3.3) / 4.2) *
                                smoothstep((el_lb - 1.0) / 0.6) *
                                (1.0 - smoothstep((q_lb_now - 3'800.0) / 1'400.0));
                land_acc_lim += 2.60 * w_v90_trk_err;
            }
            if (v90_vb_acc_mode && asds_mode_active_ && landing_single_engine && (!pre_ign) &&
                el_lb > 1.0 && h_vref < 45.0) {
                const double v_asds_tr = std::hypot(v_rel_xy[0], v_rel_xy[1]);
                if (v_asds_tr > 3.5) {
                    const Mat3 r_des_at = coords::quat_to_rotmat(q_des);
                    const double z_dot_at =
                        r_wb[2] * r_des_at[2] + r_wb[5] * r_des_at[5] + r_wb[8] * r_des_at[8];
                    const double tl_err_at_deg = rad2deg(std::acos(clamp_val(z_dot_at, -1.0, 1.0)));
                    w_v90_asds_trk = smoothstep((tl_err_at_deg - 2.0) / 2.5) *
                                     smoothstep((v_asds_tr - 3.5) / 1.5) *
                                     (1.0 - smoothstep((q_lb_now - 1'200.0) / 800.0));
                    land_acc_lim += 1.60 * w_v90_asds_trk;
                }
            }
            const double w_td_acc_u =
                (asds_mode_active_ && landing_single_engine && (q_lb_now < 400.0))
                    ? std::max(w_td_urg, w_mpc_ov_guard)
                    : 0.0;
            const double w_ov_acc_u =
                (asds_mode_active_ && landing_single_engine && (q_lb_now < 400.0)) ? w_mpc_ov_guard
                                                                                   : 0.0;
            const double v90_uw_asds_pad =
                (v90_vb_acc_mode && landing_single_engine && (q_lb_now < 400.0))
                    ? std::max(2.60 * w_v90_unwind_acc, 1.60 * w_v90_asds_trk)
                    : 0.0;
            if (asds_mode_active_) {
                land_acc_lim = std::min(
                    land_acc_lim, 2.35 + 0.40 * w_td_acc_u + 0.20 * w_ov_acc_u + v90_uw_asds_pad
                );
            }
            if (asds_mode_active_ && h_vref < 25.0) {
                const double lo_asds_cap =
                    vehicle.rcs_proportional_mode
                        ? (std::min(2.20, 1.98 + 0.40 * w_td_acc_u + 0.25 * w_ov_acc_u) +
                           v90_uw_asds_pad)
                        : (1.98 + 0.62 * w_td_acc_u + 0.35 * w_ov_acc_u);
                land_acc_lim = std::min(land_acc_lim, lo_asds_cap);
            }
            if (asds_mode_active_ && est.gear_extension > 0.05 && est.gear_extension < 0.95) {
                land_acc_lim = std::min(land_acc_lim, 2.25 + v90_uw_asds_pad);
            }
            if (q_lb_now > 2'000.0) {
                const double q_mid_cap =
                    asds_mode_active_
                        ? (2.25 - 0.85 * smoothstep((q_lb_now - 2'000.0) / 2'000.0) -
                           0.55 * smoothstep((q_lb_now - 5'500.0) / 2'000.0))
                        : (2.45 - 0.95 * smoothstep((q_lb_now - 2'200.0) / 2'200.0) +
                           1.80 * w_v90_trk_err);
                land_acc_lim = std::min(land_acc_lim, q_mid_cap);
            }
            if (has_se_started_ && q_lb_now > 2'000.0) {
                const double dt_se = est.time_s - se_started_s_;
                if (dt_se >= 0.0 && dt_se < 0.85) {
                    const double se_cap =
                        asds_mode_active_
                            ? (0.72 + 1.55 * smoothstep((dt_se - 0.35) / 0.55))
                            : (1.10 + 1.70 * smoothstep((dt_se - 0.30) / 0.55));
                    land_acc_lim = std::min(land_acc_lim, se_cap);
                }
            }
        }
        if (vehicle.use_v43_hoverslam_sep && in_hover_capture && (!vertical_body) &&
            has_hc_started_) {
            const double dt_hc_lb = est.time_s - hc_started_s_;
            if (dt_hc_lb >= 0.0 && dt_hc_lb < 0.30) {
                const double hc_acc_cap = 2.15 + 0.65 * smoothstep(dt_hc_lb / 0.30);
                land_acc_lim = std::min(land_acc_lim, hc_acc_cap);
            }
        }
        if (vehicle.use_v43_hoverslam_sep && (!vertical_body) && fdir_enabled && fdir.has_eo_time) {
            const double dt_eo_lb = est.time_s - fdir.engine_out_detected_time_s;
            if (dt_eo_lb >= 0.0 && dt_eo_lb < 2.6) {
                const double eo_acc_cap = 1.85 + 0.95 * smoothstep((dt_eo_lb - 1.6) / 1.0);
                land_acc_lim = std::min(land_acc_lim, eo_acc_cap);
            }
        }
        AttAllocOpts opts{};
        opts.has_rate_limit = true;
        opts.rate_limit_deg_s = land_rate_lim;
        opts.has_fb_rate_limit = has_land_fb_rate_lim;
        opts.fb_rate_limit_deg_s = land_fb_rate_lim;
        if (gnc_v2.use_structural_filter && vertical_body) {
            opts.has_roll_rate_limit = true;
            double vb_roll_lim = has_land_fb_rate_lim ? land_fb_rate_lim : land_rate_lim;
            if (gnc_v2.use_block2_margin_hardening && (!asds_mode_active_)) {
                const double roll_abs_vb = std::abs(rad2deg(coords::roll_angle_rad(est.quat_wxyz)));
                const double roll_emer_vb =
                    smoothstep((roll_abs_vb - 2.2) / 1.4) * smoothstep((h_vref - 0.8) / 1.4);
                vb_roll_lim = std::max(vb_roll_lim, 3.0 * roll_emer_vb);
            }
            opts.roll_rate_limit_deg_s = std::min(s.roll_rate_limit_deg_s, vb_roll_lim);
        }
        opts.has_accel_limit = true;
        opts.accel_limit_deg_s2 = land_acc_lim;
        const bool has_fj_land =
            fdir_enabled && (fdir.fin_jammed[0] || fdir.fin_jammed[1] ||
                             fdir.fin_jammed[2] || fdir.fin_jammed[3]);
        if (gnc_v2.use_v82_zerohover_glide && (!has_fj_land)) {
            if ((!landing_single_engine) && (!vertical_body) && (el_lb <= 0.48)) {
                opts.use_ign_roll_dom = true;
                opts.ign_roll_dom_output = (el_lb >= 0.12);
            }
            if (asds_mode_active_) {
                if ((!is_abort) && (!any_eo_lb)) {
                    const double asds_gim_soft =
                        (vehicle.rcs_proportional_mode && landing_single_engine && h_vref < 25.0)
                            ? ((vehicle.ascent_slender_lift_slope > 0.0 &&
                                vehicle.gimbal_limit_deg >= 11.5)
                                   ? (4.30 + 1.15 * smoothstep((h_vref - 2.0) / 2.5) *
                                                 smoothstep((tl_err_vb_deg - 6.0) / 3.0) +
                                      (gnc_v2.use_v100_sota_gnc ? (2.40 * w_v101_vb_ov) : 0.0))
                                   : 4.30)
                            : (vehicle.rcs_proportional_mode ? 5.20 : 5.22);
                    opts.gimbal_soft_limit_rad = deg2rad(asds_gim_soft);
                }
                const double roll_abs_lb = std::abs(rad2deg(coords::roll_angle_rad(est.quat_wxyz)));
                opts.has_roll_accel_limit = true;
                if ((!landing_single_engine) && (!vertical_body) && (el_lb >= 0.14)) {
                    opts.use_3eng_xy_gust_damp = true;
                }
                const double s_roll_lb = smoothstep((roll_abs_lb - 2.2) / 1.0);
                opts.roll_accel_limit_deg_s2 =
                    (landing_single_engine && (!vertical_body) && (h_vref <= 1'200.0))
                        ? (1.15 + 0.35 * s_roll_lb)
                        : (1.65 + 0.75 * s_roll_lb);
            } else if ((!is_abort) && (!any_eo_lb) && vehicle.gimbal_limit_deg > 7.0) {
                opts.gimbal_soft_limit_rad = deg2rad(std::min(7.50, 0.85 * vehicle.gimbal_limit_deg));
            }
        }
        if (vehicle.rcs_proportional_mode && wave_off_divert_) {
            opts.has_roll_accel_limit = true;
            opts.roll_accel_limit_deg_s2 = 1.6;
        }
        if (gnc_v2.use_chopstick_catch) {
            opts.gimbal_soft_limit_rad = deg2rad(5.20);
        }
        const double fin_ho_thr = gnc_v2.use_v82_zerohover_glide ? 0.215 : 0.18;
        const double fin_ho_el_max = gnc_v2.use_v82_zerohover_glide ? 8.0 : 1.8;
        const bool block2_fin_handoff =
            (!landing_single_engine) && (el_lb < fin_ho_el_max) &&
            ((est.engine_throttle < fin_ho_thr) ||
             (vehicle.use_v50_full_thermo_tvc && (!asds_mode_active_) &&
              (el_lb < (gnc_v2.use_v82_zerohover_glide ? 0.55 : 0.85))) ||
             (gnc_v2.use_v82_zerohover_glide && asds_mode_active_ && rtls_hiq_ign &&
              (el_lb < 0.65)));
        const bool block2_1eng_fin_trim =
            landing_single_engine && (!vertical_body) &&
            ((!gnc_v2.use_v65_smooth_gnc) ||
             h_vref > (gnc_v2.use_v82_zerohover_glide ? 1'200.0 : 650.0));
        opts.allow_fin = gnc_v2.use_block2_margin_hardening
                             ? ((block2_fin_handoff || block2_1eng_fin_trim || has_fj_land) &&
                                est.fin_extension >= 0.05)
                             : (est.fin_extension >= 0.05 && h > 300.0);
        opts.has_thrust_tilt = has_thrust_tilt;
        opts.thrust_tilt_cmd_body_xy = thrust_tilt_body_xy;
        opts.high_q_guard = pre_ign || rtls_hiq_ign;
        double rcs_db_raw =
            (gnc_v2.use_v82_zerohover_glide && (!asds_mode_active_) && rtls_hiq_ign &&
             (block2_fin_handoff || el_lb < 0.65) && (!has_fj_land) && (el_lb < 0.85))
                ? 25'000.0
                : ((pre_ign || (gnc_v2.use_block2_margin_hardening && block2_fin_handoff))
                       ? 5'000.0
                       : 0.0);
        if (gnc_v2.use_v82_zerohover_glide && asds_mode_active_ && (!vertical_body) &&
            (!has_fj_land) && has_se_started_) {
            const double dt_se_rcs = est.time_s - se_started_s_;
            if (dt_se_rcs >= 0.0 && dt_se_rcs < 0.25) {
                const double rho_se_r = forecast_atmo->at(est.pos_enu_m[2])[2];
                const double v2_se_r = est.vel_enu_m_s[0] * est.vel_enu_m_s[0] +
                                       est.vel_enu_m_s[1] * est.vel_enu_m_s[1] +
                                       est.vel_enu_m_s[2] * est.vel_enu_m_s[2];
                if (0.5 * rho_se_r * v2_se_r > 1'500.0) {
                    rcs_db_raw = std::max(rcs_db_raw, 25'000.0);
                }
            }
        }
        if (gnc_v2.use_v65_smooth_gnc) {
            if (rcs_db_raw > land_rcs_db_filt_) {
                land_rcs_db_filt_ = rcs_db_raw;
            } else {
                const double a_db = 1.0 - std::exp(-s.control_dt_s / 0.14);
                land_rcs_db_filt_ += a_db * (rcs_db_raw - land_rcs_db_filt_);
                if (land_rcs_db_filt_ < 25.0) land_rcs_db_filt_ = 0.0;
            }
            opts.rcs_deadband_nm = land_rcs_db_filt_;
        } else {
            opts.rcs_deadband_nm = rcs_db_raw;
        }
        opts.accel_guard_deg_s2 = land_acc_lim;
        opts.use_xy_torque_bias =
            (gnc_v2.use_block2_margin_hardening || (!pre_ign)) &&
            ((!vertical_body) || gnc_v2.use_structural_filter);
        opts.has_engine_mask_7 = has_land_mask;
        opts.engine_mask_7 = land_mask_7;
        opts.ign_roll_guard =
            gnc_v2.use_block2_margin_hardening && (!vertical_body) && (!has_fj_land) &&
            (((!landing_single_engine) && (el_lb <= 0.45)) ||
             (gnc_v2.use_v82_zerohover_glide && rtls_hiq_ign && (el_lb <= 0.65)));
        opts.force_passive_fins =
            gnc_v2.use_v70_ground_vortex_ff && (vertical_body || (landing_single_engine && h_vref < 35.0));
        const bool has_eo_land = fdir_enabled && fdir.has_eo_time;
        if (v90_vb_acc_mode && vertical_body && h_vref < 4.5 && r_xy_now < 2.25) {
            const double tl_kp_deg =
                asds_mode_active_
                    ? rad2deg(std::acos(clamp_val(
                          r_wb[2] * n_d[0] + r_wb[5] * n_d[1] + r_wb[8] * n_d[2], -1.0, 1.0
                      )))
                    : rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
            opts.v90_term_kp_w =
                smoothstep((tl_kp_deg - 2.35) / 0.65) *
                (1.0 - smoothstep((r_xy_now - 1.90) / 0.35)) *
                (1.0 - smoothstep((std::hypot(v_rel_xy[0], v_rel_xy[1]) - 1.50) / 0.70));
        }
        if (v90_vb_acc_mode && asds_mode_active_ && landing_single_engine && (!vertical_body)) {
            opts.v90_term_kp_w = std::max({
                opts.v90_term_kp_w, w_v90_unwind_acc, 0.85 * w_v90_asds_trk
            });
        }
        if (v90_vb_acc_mode && (!asds_mode_active_) && landing_single_engine) {
            if (!vertical_body) {
                opts.v90_term_kp_w = std::max({
                    opts.v90_term_kp_w,
                    w_mpc_ov_guard,
                    w_v90_unwind_acc,
                    0.85 * w_v90_trk_err,
                });
            } else if (h_vref > 2.5) {
                const double tl_err_kp_r =
                    rad2deg(std::hypot(vb_dir_xy[0] - tilt_x, vb_dir_xy[1] - tilt_y));
                opts.v90_term_kp_w = std::max(
                    opts.v90_term_kp_w,
                    smoothstep((tl_err_kp_r - 2.5) / 2.0) * smoothstep((h_vref - 2.5) / 2.5)
                );
            } else if (gnc_v2.use_v100_sota_gnc) {
                // v10.1 Wave 5/17: Crisp low-altitude attitude kp when off-pad (r > 1.65 m) or
                // drifting with low tilt (v > 0.30 m/s, h > 0.35 m) so RTLS tracks upwind
                // vb_dir_xy without 2.1 s kp=0.48 lag (fixes r32-c006 & r36-c019).
                const double tl_kp_r101 = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
                const double v_kp_r101 = std::hypot(v_rel_xy[0], v_rel_xy[1]);
                const double e_kp_r101 =
                    rad2deg(std::hypot(vb_dir_xy[0] - tilt_x, vb_dir_xy[1] - tilt_y));
                const double w_off_r101 =
                    0.60 * smoothstep((r_xy_now - 1.65) / 0.40) *
                    (1.0 - smoothstep((tl_kp_r101 - 2.20) / 0.40));
                const double w_vbrk_r101 =
                    0.85 *
                    std::max(
                        smoothstep((v_kp_r101 - 0.25) / 0.20),
                        smoothstep((e_kp_r101 - 1.50) / 0.80) *
                            std::max(
                                smoothstep((v_kp_r101 - 0.20) / 0.14),
                                smoothstep((r_xy_now - 1.20) / 0.35)
                            ) *
                            smoothstep((h_vref - 0.70) / 0.50)
                    ) *
                    (1.0 - smoothstep((tl_kp_r101 - 1.80) / 0.40)) *
                    smoothstep((h_vref - 0.35) / 0.45);
                opts.v90_term_kp_w = std::max({opts.v90_term_kp_w, w_off_r101, w_vbrk_r101});
            }
        }
        if (gnc_v2.use_v100_sota_gnc && vertical_body && w_v101_vb_ov > 1e-6) {
            opts.v90_term_kp_w = std::max(opts.v90_term_kp_w, w_v101_vb_ov);
        }
        if (vehicle.use_v50_full_thermo_tvc && vertical_body && (!asds_mode_active_)) {
            opts.has_vb_gimbal_step = true;
            opts.vb_gimbal_max_step_deg =
                v90_vb_acc_mode
                    ? (0.45 + 0.85 * smoothstep((h_vref - 0.6) / 1.8))
                    : (0.18 + 0.82 * smoothstep((h_vref - 0.9) / 2.1));
            if (gnc_v2.use_v100_sota_gnc) {
                // v10.1 Wave 4: Mirror ASDS terminal xy_kd_boost on RTLS strictly when angular
                // rate > 0.35 deg/s so fast spins (r39-c020) damp cleanly without freezing
                // low-tilt rockets (r30-c017 / r36-c019).
                const double tl_rtls_kd = rad2deg(coords::tilt_angle_rad(est.quat_wxyz));
                const double kd_tl_rel_r =
                    1.0 - smoothstep((tl_rtls_kd - 2.30) / 0.55) *
                              smoothstep((h_vref - 0.45) / 0.45);
                opts.xy_kd_boost =
                    0.95 * smoothstep((om_xy_vb_deg - 0.35) / 0.45) *
                    (1.0 - smoothstep((h_vref - 0.95) / 1.50)) * kd_tl_rel_r;
            }
        } else if ((!gnc_v2.use_v82_zerohover_glide) && vehicle.use_v50_full_thermo_tvc &&
                   landing_single_engine && (!vertical_body) &&
                   (!asds_mode_active_) && (!has_fj_land) && (!has_eo_land) && (h_vref < 150.0)) {
            opts.has_vb_gimbal_step = true;
            opts.vb_gimbal_max_step_deg = 0.65;
        }
        if (asds_mode_active_ && vertical_body) {
            const double zdn_om0 = r_wb[2] * n_d[0] + r_wb[5] * n_d[1] + r_wb[8] * n_d[2];
            const double rel_tl_om0 = rad2deg(std::acos(clamp_val(zdn_om0, -1.0, 1.0)));
            const double v_rel_om0 = std::hypot(v_rel_xy[0], v_rel_xy[1]);
            if (gnc_v2.use_v82_zerohover_glide) {
                const double kd_tl_rel =
                    v90_vb_acc_mode
                        ? (1.0 - smoothstep((rel_tl_om0 - 2.15) / 0.55) *
                                     smoothstep((h_vref - 0.45) / 0.45))
                        : 1.0;
                const double v101_asds_kd_add =
                    gnc_v2.use_v100_sota_gnc
                        ? (0.65 * (1.0 - smoothstep((h_vref - 0.55) / 0.65)) *
                           (1.0 - smoothstep((rel_tl_om0 - 1.85) / 0.45)) *
                           (1.0 - smoothstep((v_rel_om0 - 0.26) / 0.18)))
                        : 0.0;
                opts.xy_kd_boost =
                    (0.80 + v101_asds_kd_add) *
                    (1.0 - smoothstep((h_vref - 0.90) / 1.50)) * kd_tl_rel;
            }
            const double w_om_ff =
                gnc_v2.use_v100_sota_gnc
                    ? smoothstep((4.4 - h_vref) / 2.4)
                    : (gnc_v2.use_v82_zerohover_glide
                           ? smoothstep((3.8 - h_vref) / 2.2)
                           : (vehicle.use_v50_full_thermo_tvc
                                  ? smoothstep((10.0 - h_vref) / 6.0)
                                  : smoothstep((26.0 - h_vref) / 14.0)));
            Vec3 om_d_use = om_d_w;
            const double a_wnd_om101 =
                std::hypot(aero_f[0] / mass + land_bxy_smooth_[0],
                           aero_f[1] / mass + land_bxy_smooth_[1]);
            if (gnc_v2.use_v82_zerohover_glide &&
                (h_vref > 0.55 || (v90_vb_acc_mode && h_vref > 0.18 && rel_tl_om0 > 2.35) ||
                 (gnc_v2.use_v100_sota_gnc && a_wnd_om101 > 0.52 && h_vref > 0.14 &&
                  v_rel_om0 > 0.32))) {
                const double e_tx_om = vb_dir_xy[0] - tilt_x;
                const double e_ty_om = vb_dir_xy[1] - tilt_y;
                const double rel_tl_om = rel_tl_om0;
                const double v_rel_om = v_rel_om0;
                const double h_opp_w = std::max({
                    smoothstep((h_vref - 1.05) / 0.85),
                    0.65 * smoothstep((rel_tl_om - 2.45) / 0.40) *
                        smoothstep((h_vref - 0.65) / 0.50),
                    (v90_vb_acc_mode ? (0.95 * smoothstep((rel_tl_om - 2.25) / 0.45) *
                                        smoothstep((h_vref - 0.55) / 0.45))
                                     : 0.0),
                    (v90_vb_acc_mode ? (0.95 * smoothstep((rel_tl_om - 2.35) / 0.40) *
                                        smoothstep((h_vref - 0.18) / 0.30))
                                     : 0.0),
                    0.65 * smoothstep((v_rel_om - 0.26) / 0.18) *
                        smoothstep((h_vref - 0.55) / 0.60),
                    (gnc_v2.use_v100_sota_gnc
                         ? (0.92 * smoothstep((a_wnd_om101 - 0.52) / 0.22) *
                            smoothstep((v_rel_om - 0.32) / 0.18) *
                            smoothstep((h_vref - 0.14) / 0.30))
                         : 0.0),
                });
                if (h_opp_w > 1e-6) {
                    if ((-om_d_use[0]) * e_ty_om < 0.0) {
                        om_d_use[0] *=
                            1.0 - h_opp_w *
                                      smoothstep((std::abs(e_ty_om) - deg2rad(0.30)) / deg2rad(0.50));
                    }
                    if (om_d_use[1] * e_tx_om < 0.0) {
                        om_d_use[1] *=
                            1.0 - h_opp_w *
                                      smoothstep((std::abs(e_tx_om) - deg2rad(0.30)) / deg2rad(0.50));
                    }
                }
            }
            const Vec3 om_dk_b = m3_tmul_v3(r_wb, om_d_use);
            const double om_ff_lim =
                gnc_v2.use_block2_margin_hardening ? deg2rad(2.35) : deg2rad(1.18);
            opts.target_omega_body_rad_s = {
                clamp_val(om_dk_b[0] * w_om_ff, -om_ff_lim, om_ff_lim),
                clamp_val(om_dk_b[1] * w_om_ff, -om_ff_lim, om_ff_lim),
                gnc_v2.use_block2_margin_hardening
                    ? clamp_val(om_dk_b[2] * w_om_ff, -om_ff_lim, om_ff_lim)
                    : 0.0,
            };
        }
        opts.extra_bg_torque_body_nm = tau_vort_ff_b;
        auto att = attitude_allocate_3d(est, q_des, throttle, opts);
        if (est.engine_throttle < lit_thr) {
            att.gimbal_rad = {0.0, 0.0};
        }

        const bool mpc_used =
            (gnc_v2.use_online_mpc || gnc_v2.use_native_cpp_mpc) && mpc_total_valid_solves > 0;
        last_diag.phase = abi::PhaseId::LandingBurn;
        last_diag.roll_deg = rad2deg(coords::roll_angle_rad(est.quat_wxyz));
        last_diag.socp_solver_used = mpc_used || (has_socp_solution && socp_solution.feasible);
        last_diag.socp_solve_ms =
            mpc_used ? mpc_max_solve_ms : (has_socp_solution ? socp_solution.solve_ms : 0.0);
        last_diag.active_engines = active_engines;
        last_diag.vertical_body = vertical_body;
        last_diag.mpc_solves = mpc_total_solves;
        last_diag.mpc_valid_solves = mpc_total_valid_solves;
        last_diag.mpc_converged_solves = mpc_total_converged_solves;
        last_diag.mpc_max_iter = mpc_max_iterations;
        {
            const Mat3 r_des_d = coords::quat_to_rotmat(q_des);
            last_diag.lb_tcmd_x_deg = rad2deg(std::atan2(r_des_d[2], std::max(r_des_d[8], 1e-6)));
            last_diag.lb_tcmd_y_deg = rad2deg(std::atan2(r_des_d[5], std::max(r_des_d[8], 1e-6)));
            last_diag.lb_max_tilt_deg =
                vertical_body ? rad2deg(std::hypot(vb_dir_xy[0], vb_dir_xy[1])) : rad2deg(max_tilt);
            last_diag.lb_a_mpc_x = mpc_ref.valid ? mpc_ref.a_ref[0] : a_xy_cmd[0];
            last_diag.lb_a_mpc_y = mpc_ref.valid ? mpc_ref.a_ref[1] : a_xy_cmd[1];
            const double inv_m_d = 1.0 / std::max(mass, 1.0);
            last_diag.lb_a_aero_x = aero_f[0] * inv_m_d + land_bxy_smooth_[0];
            last_diag.lb_a_aero_y = aero_f[1] * inv_m_d + land_bxy_smooth_[1];
        }

        abi::ActuatorCommand3DCpp cmd{};
        cmd.throttle_cmd = throttle;
        cmd.active_engines = active_engines;
        cmd.gimbal_rad = att.gimbal_rad;
        cmd.rcs_torque_nm = att.rcs_torque_body_nm;
        cmd.fin_deflection_rad = att.fin_deflection_rad;
        cmd.deploy_fins = gnc_v2.use_block2_margin_hardening;
        if (gnc_v2.use_v82_zerohover_glide) {
            // v8.2: Falcon 9-style 4.5-6.5 s pre-TD leg deploy (ADMM targets z=0 -> flight_time_s is full t_go)
            const double t_go_kin = 2.0 * std::max(h_vref, 0.0) / std::max(vz_down + v_td, 1.0);
            const double t_go_td =
                (mpc_ref.valid && has_mpc_valid_sol)
                    ? std::max(
                          0.0,
                          mpc_last_valid_sol.flight_time_s -
                              (est.time_s - mpc_last_valid_sol.plan_start_s)
                      )
                    : t_go_kin;
            if ((h_vref <= 40.0) || (h_vref <= 135.0 && t_go_td <= 5.6)) {
                gear_deploy_latched_ = true;
            }
            cmd.deploy_gear = (!gnc_v2.use_chopstick_catch) && gear_deploy_latched_;
        } else if (vehicle.use_v43_hoverslam_sep) {
            const double t_go_gear = 2.0 * std::max(h, 0.0) / std::max(vz_down + v_td, 1.0);
            const double t_need_gear =
                vehicle.gear_deployment_time_s + (asds_mode_active_ ? 2.3 : 1.9);
            const double h_floor_gear =
                gnc_v2.use_v70_ground_vortex_ff
                    ? (asds_mode_active_ ? 56.0 : 52.0)
                    : (asds_mode_active_ ? 46.0 : 36.0);
            if ((h <= h_floor_gear) || (h <= 150.0 && t_go_gear <= t_need_gear)) {
                gear_deploy_latched_ = true;
            }
            cmd.deploy_gear = (!gnc_v2.use_chopstick_catch) && gear_deploy_latched_;
        } else {
            cmd.deploy_gear = (!gnc_v2.use_chopstick_catch) && (h <= s.gear_deploy_height_m);
        }
        if (cmd.deploy_gear && (!has_gear_deploy_start_)) {
            has_gear_deploy_start_ = true;
            gear_deploy_start_s_ = est.time_s;
        }
        cmd.phase = abi::PhaseId::LandingBurn;
        cmd.has_engine_mask_7 = has_land_mask || meco3;
        cmd.engine_mask_7 =
            meco3 ? std::array<bool, 7>{false, false, false, false, false, false, false} : land_mask_7;
        cmd.mission_mode = effective_mission_mode();
        cmd.fdir_state = has_fdir_status_ ? fdir_status_.fdir_state : abi::FdirStateId::Nominal;
        return cmd;
    }
};

}  // namespace dm100::fsw
