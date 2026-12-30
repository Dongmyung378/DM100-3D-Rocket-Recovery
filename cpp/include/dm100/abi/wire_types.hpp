#pragma once

/// Pure C++20 POD wire ABI bridging DM100 3D Plant and Flight Software (FSW).
///
/// Architectural invariant (SIL/HIL isolation):
///   - ZERO dependency on <mujoco/mujoco.h> or any dm100/plant/* header.
///   - TelemetryPacket3DCpp carries strictly sensor-observable, delayed, noisy values.
///   - ActuatorCommand3DCpp carries strictly controller outputs.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>

#include "dm100/linalg.hpp"

namespace dm100::abi {

/// Canonical 8-phase RTLS mission state machine enumeration.
enum class PhaseId : std::uint8_t {
    Ascent = 0,
    Flip = 1,
    Boostback = 2,
    Coast = 3,
    EntryBurn = 4,
    AeroGlide = 5,
    LandingBurn = 6,
    TouchdownSettle = 7,
};

enum class MissionModeId : std::uint8_t {
    Rtls = 0,
    DownrangeSplashdownAbort = 1,
    Asds = 2,
};

enum class FdirStateId : std::uint8_t {
    Nominal = 0,
    EngineOutRtls = 1,
    EngineOutAbort = 2,
    FinJam = 3,
    MultiFault = 4,
};

/// v3.0.0 AI-Hybrid GNC controller mode (default None = 100% bit-exact v2.3.0 GFOLD MPC).
enum class RlModeId : std::uint8_t {
    None = 0,
    PureRl = 1,
    HybridCbf = 2,
};

/// Exact body-frame (x_b, y_b) nozzle centers [m]: 0=center, 1..6=60 deg*(i-1) @ r=0.92 m.
inline constexpr double kEngineRingRadiusM = 0.92;
inline constexpr std::array<std::array<double, 2>, 7> kEngineNozzleXyM{{
    {0.0, 0.0},
    {0.92, 0.0},
    {0.46, 0.7967433714816835},    // 0.92 * cos/sin(60 deg)
    {-0.46, 0.7967433714816835},   // 0.92 * cos/sin(120 deg)
    {-0.92, 0.0},                  // 0.92 * cos/sin(180 deg)
    {-0.46, -0.7967433714816835},  // 0.92 * cos/sin(240 deg)
    {0.46, -0.7967433714816835},   // 0.92 * cos/sin(300 deg)
}};

inline constexpr std::array<std::array<bool, 7>, 3> kSymmetric3EngMasks{{
    {true, true, false, false, true, false, false},  // [0, 1, 4]
    {true, false, true, false, false, true, false},  // [0, 2, 5]
    {true, false, false, true, false, false, true},  // [0, 3, 6]
}};

inline constexpr std::array<std::array<double, 2>, 4> kLegUnitDirs{{
    {1.0, 0.0},
    {-1.0, 0.0},
    {0.0, 1.0},
    {0.0, -1.0},
}};

inline constexpr std::array<std::array<double, 2>, 4> kFinUnitDirs{{
    {1.0, 0.0},
    {-1.0, 0.0},
    {0.0, 1.0},
    {0.0, -1.0},
}};

[[nodiscard]] inline std::array<bool, 7> default_engine_mask_for_count(int active_engines) noexcept {
    if (active_engines >= 7) return {true, true, true, true, true, true, true};
    if (active_engines >= 3) return kSymmetric3EngMasks[0];
    if (active_engines >= 1) return {true, false, false, false, false, false, false};
    return {false, false, false, false, false, false, false};
}

/// Strictly causal 6DOF telemetry delivered from Plant/Sensors to FSW.
struct TelemetryPacket3DCpp {
    double time_s{0.0};
    double measurement_time_s{0.0};
    Vec3 pos_enu_m{0.0, 0.0, 0.0};
    Vec3 vel_enu_m_s{0.0, 0.0, 0.0};
    Vec4 quat_wxyz{1.0, 0.0, 0.0, 0.0};
    Vec3 omega_body_rad_s{0.0, 0.0, 0.0};
    Vec3 accel_body_m_s2{0.0, 0.0, 0.0};
    double main_propellant_kg{0.0};
    double rcs_propellant_kg{0.0};
    double gear_extension{0.0};
    Vec4 fin_deflection_rad{0.0, 0.0, 0.0, 0.0};
    double fin_extension{0.0};
    Vec2 gimbal_rad{0.0, 0.0};
    double engine_throttle{0.0};
    bool upper_attached{true};
    bool on_pad{true};
    bool touchdown_detected{false};
    int active_engines{0};
    int restarts_used{0};
    bool packet_dropped{false};

    // DM100 3D v2 causal multi-sensor telemetry channels
    bool gps_valid{true};
    bool has_gps_pos{false};
    Vec3 gps_pos_enu_m{0.0, 0.0, 0.0};
    bool has_gps_vel{false};
    Vec3 gps_vel_enu_m_s{0.0, 0.0, 0.0};
    bool attitude_valid{true};
    bool star_tracker_valid{false};
    bool has_star_tracker_quat{false};
    Vec4 star_tracker_quat_wxyz{1.0, 0.0, 0.0, 0.0};
    bool radar_alt_valid{false};
    double radar_range_m{0.0};
    double radar_range_rate_m_s{0.0};
    bool has_chamber_p_7{false};
    std::array<double, 7> engine_chamber_pressure_ratio_7{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // DM100 3D v2.3 causal ASDS barge RF datalink (delayed, noisy, dropout-prone)
    bool deck_datalink_valid{false};
    double deck_datalink_time_s{0.0};
    Vec3 deck_pos_enu_m{0.0, 0.0, 0.0};
    Vec3 deck_vel_enu_m_s{0.0, 0.0, 0.0};
    Vec4 deck_quat_wxyz{1.0, 0.0, 0.0, 0.0};
    Vec3 deck_omega_world_rad_s{0.0, 0.0, 0.0};

    // DM100 3D v3.2 causal hold-down discrete, TMR IMU strings & barometric altimeter
    bool hold_down_clamped{false};
    bool has_tmr_imu{false};
    Vec3 gyro_ch2_body_rad_s{0.0, 0.0, 0.0};
    Vec3 gyro_ch3_body_rad_s{0.0, 0.0, 0.0};
    bool baro_alt_valid{false};
    double baro_alt_m{0.0};
};

/// 6DOF actuator commands issued by FSW to the Plant.
struct ActuatorCommand3DCpp {
    double throttle_cmd{0.0};
    int active_engines{0};
    Vec2 gimbal_rad{0.0, 0.0};
    Vec3 rcs_torque_nm{0.0, 0.0, 0.0};
    Vec4 fin_deflection_rad{0.0, 0.0, 0.0, 0.0};
    bool deploy_fins{false};
    bool deploy_gear{false};
    PhaseId phase{PhaseId::Ascent};
    bool has_engine_mask_7{false};
    std::array<bool, 7> engine_mask_7{false, false, false, false, false, false, false};
    bool has_engine_throttles_7{false};
    std::array<double, 7> engine_throttles_7{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    MissionModeId mission_mode{MissionModeId::Rtls};
    FdirStateId fdir_state{FdirStateId::Nominal};
    // DM100 3D v3.2 hold-down release, pad abort & axial RCS ullage settling
    bool release_hold_down{true};
    bool pad_abort_commanded{false};
    double ullage_thrust_n{0.0};
};

/// Estimated 6DOF state produced by CausalEstimator3DCpp for FSW consumption.
struct EstimatedState3DCpp {
    double time_s{0.0};
    Vec3 pos_enu_m{0.0, 0.0, 0.0};
    Vec3 vel_enu_m_s{0.0, 0.0, 0.0};
    Vec4 quat_wxyz{1.0, 0.0, 0.0, 0.0};
    Vec3 omega_body_rad_s{0.0, 0.0, 0.0};
    Vec3 accel_bias_world_m_s2{0.0, 0.0, 0.0};
    Vec3 gyro_bias_body_rad_s{0.0, 0.0, 0.0};
    Vec3 torque_bias_body_nm{0.0, 0.0, 0.0};
    double main_propellant_kg{0.0};
    double rcs_propellant_kg{0.0};
    double gear_extension{0.0};
    Vec4 fin_deflection_rad{0.0, 0.0, 0.0, 0.0};
    double fin_extension{0.0};
    Vec2 gimbal_rad{0.0, 0.0};
    double engine_throttle{0.0};
    bool upper_attached{true};
    bool on_pad{true};
    bool touchdown_detected{false};
    int active_engines{0};
    int restarts_used{0};
    bool gps_blackout{false};
    bool has_radar_foot_height{false};
    double radar_foot_height_m{0.0};
    double thrust_scale_est{1.0};
    // v10.0 SOTA: Causal Ascent RLS & 3D Descent ESO outputs (zero-heap, fixed-size)
    double mass_bias_est_kg{0.0};
    bool has_ascent_wind_profile{false};
    std::array<Vec2, 16> ascent_wind_knots_xy_m_s{};
    bool has_eso_descent{false};
    Vec2 eso_wind_resid_xy_m_s{0.0, 0.0};
    double eso_wind_alt_m{0.0};
    double eso_cd_scale_est{1.0};
    // v11.0 Pillar 2: Zero-lag thrust-immune b_z-orthogonal ascent IMU normal-accel residual [m/s^2]
    bool has_v110_asc_a_perp{false};
    Vec3 v110_asc_a_perp_enu_m_s2{0.0, 0.0, 0.0};

    /// Piecewise-linear evaluation of causal ascent-learned unforecast wind residual [m/s] (z in [0, 22.5 km]).
    [[nodiscard]] Vec2 eval_ascent_wind_residual_xy(double alt_m) const noexcept {
        if (!has_ascent_wind_profile) return {0.0, 0.0};
        if (alt_m <= 0.0) return ascent_wind_knots_xy_m_s[0];
        constexpr double kDz = 1'500.0;
        constexpr double kMaxZ = 15.0 * kDz;
        if (alt_m >= kMaxZ) return ascent_wind_knots_xy_m_s[15];
        const double u = alt_m / kDz;
        const auto idx = static_cast<std::size_t>(u);
        const double f = u - static_cast<double>(idx);
        const Vec2& w0 = ascent_wind_knots_xy_m_s[idx];
        const Vec2& w1 = ascent_wind_knots_xy_m_s[idx + 1u];
        return {w0[0] + f * (w1[0] - w0[0]), w0[1] + f * (w1[1] - w0[1])};
    }
};

/// Unified causal Sensor FDIR health bitmask (`L10.3`).
inline constexpr std::uint32_t kShGyroCh0Fault = 1u << 0;
inline constexpr std::uint32_t kShGyroCh1Fault = 1u << 1;
inline constexpr std::uint32_t kShGyroCh2Fault = 1u << 2;
inline constexpr std::uint32_t kShGyroCusumDrift = 1u << 3;
inline constexpr std::uint32_t kShGyro2ChLoss = 1u << 4;
inline constexpr std::uint32_t kShAccelAnomaly = 1u << 5;
inline constexpr std::uint32_t kShRadarFault = 1u << 6;
inline constexpr std::uint32_t kShRadarClampIso = 1u << 7;
inline constexpr std::uint32_t kShPyroShockIso = 1u << 8;
inline constexpr std::uint32_t kShPlumeMultipath = 1u << 9;

/// Pure POD FDIR status snapshot.
struct FdirStatus3DCpp {
    FdirStateId fdir_state{FdirStateId::Nominal};
    MissionModeId mission_mode{MissionModeId::Rtls};
    std::array<bool, 7> engine_failed_7{false, false, false, false, false, false, false};
    std::array<bool, 4> fin_jammed_4{false, false, false, false};
    Vec4 fin_jam_angles_rad_4{0.0, 0.0, 0.0, 0.0};
    bool has_eo_time{false};
    double engine_out_detected_time_s{0.0};
    bool has_fj_time{false};
    double fin_jam_detected_time_s{0.0};
    bool has_abort_time{false};
    double abort_triggered_time_s{0.0};
    std::uint32_t sensor_health_mask{0u};
};

/// Online 2 Hz GFOLD MPC solve request (FSW -> external Clarabel or native solver).
struct MpcRequestCpp {
    double time_s{0.0};
    Vec3 pos0_enu_m{0.0, 0.0, 0.0};
    Vec3 vel0_enu_m_s{0.0, 0.0, 0.0};
    double mass0_kg{0.0};
    double dry_mass_kg{0.0};
    double t_min_n{0.0};
    double t_max_n{0.0};
    double isp_eff_s{325.0};
    double gravity_m_s2{9.80665};
    double v_touchdown_m_s{0.38};
    Vec3 a_aero_now_enu_m_s2{0.0, 0.0, 0.0};
    double ground_effect_coeff{0.0};
    double z_target_m{30.0};
    // v2.3.0 / v8.2 Moving-Deck GFOLD MPC fields (up to 9 monotonic wave-sync probes)
    bool moving_deck{false};
    int n_deck_probes{0};
    std::array<double, 9> probe_tfs_s{};
    std::array<Vec3, 9> probe_deck_pos_enu{};
    std::array<Vec3, 9> probe_deck_vel_enu{};
    std::array<Vec3, 9> probe_deck_normal_enu{};
    double wave_sync_weight{12.0};
    bool high_wind_rtls{false};
    double rtls_tf_budget_s{0.0};
    bool v90_mode{false};
    Vec2 a_wind_stat_xy_m_s2{0.0, 0.0};
    // v10.0 SOTA Phase 3: Unified ASDS/RTLS non-crawl + wind-cone + minimax wave-sync
    bool v100_mode{false};
    std::array<Vec3, 9> probe_deck_omega_enu{};
    // v11.0 Generalization-First Closed-Loop GNC (opt-in; default false == bit-exact v10.1)
    bool v110_mode{false};
    // v12.4 4-State Attitude-Aware FOH ADMM MPC & RTLS Slew (opt-in; default false == bit-exact legacy/v12.3)
    bool use_v124_att_mpc{false};
    bool use_v124_rtls_slew{false};
    Vec2 a_body_now_xy_m_s2{0.0, 0.0};
    Vec2 adot_body_now_xy_m_s3{0.0, 0.0};
    double att_omega_n_rad_s{1.05};
    double att_zeta{0.82};
};

/// Online GFOLD MPC solve result returned into FSW (max N=16 nodes).
struct MpcSolutionCpp {
    bool feasible{false};
    bool converged{false};
    double solve_ms{0.0};
    int iterations{0};
    double plan_start_s{0.0};
    double flight_time_s{0.0};
    double dt_s{0.0};
    int n_steps{0};  // number of control intervals (pos/vel have n_steps + 1)
    bool is_foh{false};  // v6.5.0 L9.1: true => accel_enu_m_s2 stores n_steps+1 FOH nodes
    bool has_body_accel{false};  // v12.4: true => a_body_xy_m_s2 stores predicted body lateral accel
    std::array<Vec3, 17> pos_enu_m{};
    std::array<Vec3, 17> vel_enu_m_s{};
    std::array<Vec3, 16> accel_enu_m_s2{};
    std::array<Vec2, 17> a_body_xy_m_s2{};
    int total_solves{0};
    int total_valid_solves{0};
    int total_converged_solves{0};
    int max_iterations{0};
    double max_solve_ms{0.0};
};

/// One-shot 3->1 switch 3D GFOLD SOCP request (for v1/v2 diagnostics parity).
struct SocpOneShotRequestCpp {
    Vec3 pos0_enu_m{0.0, 0.0, 0.0};
    Vec3 vel0_enu_m_s{0.0, 0.0, 0.0};
    double a_min_m_s2{0.0};
    double a_max_m_s2{0.0};
    double gravity_m_s2{9.80665};
    double v_touchdown_m_s{0.65};
    double max_tilt_deg{20.0};
};

struct SocpOneShotResultCpp {
    bool feasible{false};
    double solve_ms{0.0};
    int status_code{0};  // 0=unused, 1=optimal, 2=infeasible
};

/// Abstract MPC solver callback injected into FSW (keeps Clarabel out of dm100_fsw).
class IMpcSolver {
public:
    virtual ~IMpcSolver() = default;
    [[nodiscard]] virtual MpcSolutionCpp solve_online_mpc(const MpcRequestCpp& req) = 0;
    [[nodiscard]] virtual SocpOneShotResultCpp solve_oneshot_socp(
        const SocpOneShotRequestCpp& req
    ) = 0;
};

/// Separate FSW diagnostics channel (eliminates Plant peeking at private FSW attributes).
struct FswDiagnosticsCpp {
    PhaseId phase{PhaseId::Ascent};
    double roll_deg{0.0};
    bool socp_solver_used{false};
    double socp_solve_ms{0.0};
    int active_engines{0};
    bool vertical_body{false};
    int mpc_solves{0};
    int mpc_valid_solves{0};
    int mpc_converged_solves{0};
    int mpc_max_iter{0};
    bool last_step_mpc_solved{false};
    double last_step_mpc_solve_ms{0.0};
    bool has_mpc_traj{false};
    int mpc_traj_len{0};
    std::array<Vec3, 16> mpc_traj_enu{};
    // v3.0.0 AI-Hybrid GNC & CBF-QP safety filter diagnostics
    int rl_inference_calls{0};
    double rl_total_inference_ms{0.0};
    double rl_max_inference_ms{0.0};
    int cbf_active_steps{0};
    int cbf_interventions{0};
    int cbf_fallbacks{0};
    double cbf_total_solve_ms{0.0};
    double cbf_max_solve_ms{0.0};
    double cbf_max_correction_m_s2{0.0};
    // v6.5.0 3-Rate Avionics (B14) & Native C++20 ADMM MPC (B13) diagnostics
    int inner_loop_ticks{0};
    bool native_mpc_used{false};
    // v6.5.0 Batch 6.5-C Autonomy (B08/B09) & Unified Sensor Health Bitmask (L10.3)
    std::uint32_t sensor_health_mask{0u};
    bool rtls_to_asds_divert{false};
    bool wave_off_divert{false};
    bool has_wave_off_time{false};
    double wave_off_time_s{0.0};
    // Read-only landing-burn forensic telemetry snapshot (zero control effect)
    double lb_tcmd_x_deg{0.0};
    double lb_tcmd_y_deg{0.0};
    double lb_max_tilt_deg{0.0};
    double lb_a_mpc_x{0.0};
    double lb_a_mpc_y{0.0};
    double lb_a_aero_x{0.0};
    double lb_a_aero_y{0.0};
    // v12.0 Gate 6 real-time FSW execution timing (read-only telemetry; zero control impact)
    int fsw_step_calls{0};
    double fsw_step_total_ms{0.0};
    double fsw_step_max_ms{0.0};
    std::array<int, 32> fsw_step_hist_100us{};
    int fsw_inner_calls{0};
    double fsw_inner_total_ms{0.0};
    double fsw_inner_max_ms{0.0};
    std::array<int, 32> fsw_inner_hist_50us{};
};

/// Dual-tank geometry parameters matching config.py:DualTankGeometry.
struct DualTankGeomCpp {
    double tank_inner_radius_m{1.50};
    double of_ratio{3.6};
    double lox_density_kg_m3{1141.0};
    double ch4_density_kg_m3{422.0};
    double ch4_bottom_m{2.60};
    double lox_bottom_m{9.20};
    double ch4_tank_volume_m3{39.0};
    double lox_tank_volume_m3{52.0};
    double common_bulkhead_dome_depth_m{1.061};
    double ring_baffle_zeta0{0.080};
    double ring_baffle_kb{0.08};
    double ring_baffle_eps_rad{1e-3};

    [[nodiscard]] double lox_mass_fraction() const noexcept {
        return of_ratio / (1.0 + of_ratio);
    }
};

/// Complete immutable vehicle physical/geometry specification shared by ABI.
struct VehicleConfigCpp {
    // Geometry
    double body_length_m{24.0};
    double body_radius_m{1.55};
    double nozzle_radius_m{0.78};
    double nozzle_station_m{-0.2};
    double engine_station_m{0.8};
    double engine_mass_kg{1050.0};
    double airframe_mass_kg{3750.0};
    double airframe_station_m{11.5};
    double gear_mass_kg{800.0};
    double gear_retracted_station_m{2.0};
    double gear_deployed_station_m{0.3};
    double tank_bottom_m{3.0};
    double propellant_density_kg_m3{830.0};
    double rcs_station_m{22.4};
    double rcs_arm_m{9.5};
    double upper_station_m{28.0};
    double upper_length_m{9.0};
    double skin_eq_thickness_m{0.0052};
    double fatigue_shell_thickness_m{0.0038};

    // Propellant
    double main_propellant_kg{69500.0};
    double rcs_propellant_kg{300.0};
    double upper_total_mass_kg{24000.0};
    double upper_dry_mass_kg{1550.0};
    double upper_fairing_mass_kg{0.0};
    double upper_fairing_jettison_alt_m{110000.0};
    double upper_propellant_mass_kg{20650.0};
    double upper_payload_mass_kg{1800.0};
    double upper_vacuum_thrust_n{240000.0};
    double upper_vacuum_isp_s{380.0};
    double upper_ignition_coast_s{4.0};
    double upper_sep_rel_speed_m_s{0.5};
    bool upper_plume_impingement_enabled{false};
    bool use_v43_hoverslam_sep{false};
    bool use_v50_full_thermo_tvc{false};
    bool use_v60_core_physics{false};

    // Propulsion
    int total_engines{7};
    double sea_level_thrust_n{1550000.0};
    double nozzle_exit_area_m2{1.4113};
    double sea_level_isp_s{325.0};
    double single_engine_min_throttle{0.36};
    double nominal_engine_tau_s{0.04};
    double gimbal_limit_deg{6.0};
    double gimbal_rate_deg_s{60.0};
    double gimbal_tau_s{0.06};
    double rcs_torque_limit_nm{100000.0};
    double rcs_roll_torque_limit_nm{18000.0};
    double rcs_xy_high_bank_nm{0.0};
    double rcs_xy_low_bank_nm{12000.0};
    double rcs_roll_low_bank_nm{0.0};
    double rcs_valve_tau_s{0.025};
    bool rcs_proportional_mode{false};
    double rcs_isp_s{260.0};

    [[nodiscard]] double eff_rcs_xy_max() const noexcept {
        if (rcs_xy_high_bank_nm > 1.0) {
            return std::min(rcs_torque_limit_nm, rcs_xy_high_bank_nm);
        }
        return use_v50_full_thermo_tvc ? std::min(rcs_torque_limit_nm, 55'000.0)
                                       : rcs_torque_limit_nm;
    }
    [[nodiscard]] double eff_rcs_xy_low() const noexcept {
        return (rcs_xy_low_bank_nm > 1.0) ? rcs_xy_low_bank_nm : 12'000.0;
    }
    [[nodiscard]] double eff_rcs_roll_low() const noexcept {
        if (rcs_roll_low_bank_nm > 1.0) return rcs_roll_low_bank_nm;
        return use_v60_core_physics ? 2'400.0 : 1'500.0;
    }
    [[nodiscard]] double eff_rcs_valve_tau() const noexcept {
        return (rcs_valve_tau_s > 1e-4) ? rcs_valve_tau_s : 0.025;
    }

    // Aerodynamics
    double axial_cd_ascent{0.40};
    double axial_cd_descent{1.65};
    double normal_cd{0.80};
    double transonic_drag_rise{0.20};
    double pressure_center_ascent_m{11.5};
    double pressure_center_descent_m{11.0};
    double slender_lift_slope{2.0};
    double ascent_slender_lift_slope{0.0};
    double rotation_damping{0.30};
    double roll_damping{0.08};

    // Fins
    double fin_mass_kg{600.0};
    double fin_station_m{22.4};
    double fin_mean_mass_radius_m{1.55};
    double fin_radial_center_m{2.15};
    double fin_installed_area_m2{6.0};
    double fin_per_area_m2{1.5};
    double fin_lift_slope_rad_inv{2.8};
    double fin_max_cl{1.0};
    double fin_base_cd{0.35};
    double fin_induced_drag_factor{0.50};
    double fin_deflection_limit_deg{20.0};
    double fin_deflection_rate_deg_s{60.0};
    double fin_actuator_tau_s{0.08};
    double fin_deployment_time_s{2.0};
    double fin_retraction_time_s{2.0};
    double fin_control_min_q_pa{80.0};
    double fin_control_max_alpha_deg{25.0};
    double fin_hinge_arm_m{0.12};
    double fin_per_hinge_limit_nm{7500.0};

    // Landing gear
    double gear_half_span_m{4.0};
    double gear_foot_station_m{-1.0};
    double gear_anchor_station_m{1.2};
    double gear_deployment_time_s{2.0};
    double gear_per_leg_stiffness_n_m{80000.0};
    double gear_per_leg_damping_n_s_m{22500.0};
    double gear_max_leg_stroke_m{0.90};
    double gear_max_leg_force_n{250000.0};
    double gear_settle_duration_s{5.0};

    // Flight safety & ascent gate limits (read-only vehicle spec)
    double safety_max_q_pa{42000.0};
    double safety_max_q_alpha_kpa_deg{150.0};
    double safety_high_q_alpha_min_q_pa{10000.0};
    double ascent_separation_altitude_m{60000.0};
    double ascent_separation_tolerance_m{16000.0};
    double ascent_separation_min_main_propellant_kg{12300.0};
    double ascent_separation_min_speed_m_s{1600.0};

    // Dual tank geometry
    DualTankGeomCpp dual_tank_geom{};

    [[nodiscard]] double booster_dry_mass_kg() const noexcept {
        return engine_mass_kg + airframe_mass_kg + gear_mass_kg + fin_mass_kg;
    }
    [[nodiscard]] double booster_wet_mass_kg() const noexcept {
        return booster_dry_mass_kg() + main_propellant_kg + rcs_propellant_kg;
    }
    [[nodiscard]] double launch_mass_kg() const noexcept {
        return booster_wet_mass_kg() + upper_total_mass_kg;
    }
    [[nodiscard]] std::pair<double, double> throttle_bounds(int active_engines) const noexcept {
        if (active_engines <= 0) return {0.0, 0.0};
        const double frac = static_cast<double>(std::min(active_engines, total_engines)) /
                            static_cast<double>(total_engines);
        return {single_engine_min_throttle * frac, frac};
    }
    [[nodiscard]] double quantize_throttle(
        double requested_total, int active_engines
    ) const noexcept {
        if (active_engines <= 0 || requested_total <= 1e-6) return 0.0;
        const auto [lo, hi] = throttle_bounds(active_engines);
        return clamp_val(requested_total, lo, hi);
    }
};

/// Guidance settings matching guidance_3d.py:Guidance3DSettings.
struct Guidance3DSettingsCpp {
    double control_dt_s{0.02};
    double pitch_start_s{8.0};
    double pitch_duration_s{10.0};
    double final_pitch_deg{6.4};
    double separation_alignment_preview_s{8.0};
    double separation_alignment_blend_s{4.0};
    double flip_max_q_pa{250.0};
    double flip_rate_limit_deg_s{11.0};
    double flip_accel_limit_deg_s2{2.8};
    double attitude_rate_limit_deg_s{10.0};
    double attitude_accel_limit_deg_s2{2.8};
    double high_q_accel_limit_deg_s2{1.5};
    double high_q_threshold_pa{5000.0};
    double roll_rate_limit_deg_s{8.0};
    double roll_accel_limit_deg_s2{2.4};
    double boostback_throttle_total{3.0 / 7.0};
    double boostback_max_load_g{3.85};
    double boostback_replan_period_s{0.40};
    double boostback_miss_tolerance_m{70.0};
    double entry_q_trigger_pa{26500.0};
    double entry_q_cutoff_pa{25500.0};
    double entry_heat_trigger_w_m2{62000.0};
    double entry_heat_cutoff_w_m2{58000.0};
    double entry_min_ignite_q_pa{350.0};
    double entry_min_ignite_heat_w_m2{10000.0};
    double entry_max_load_g{4.10};
    double fin_deploy_altitude_m{58000.0};
    double glide_iip_period_s{0.25};
    double glide_max_alpha_deg{16.0};
    double glide_handoff_altitude_m{950.0};
    double landing_v_switch_m_s{100.0};
    double landing_touchdown_speed_m_s{0.65};
    double landing_divert_max_tilt_deg{20.0};
    double landing_vertical_align_height_m{48.0};
    double landing_vertical_body_height_m{20.0};
    double gear_deploy_height_m{400.0};
    bool use_socp_reference{true};
    double ignition_delay_budget_s{0.28};
    double ignition_height_margin_m{80.0};
};

/// GNC v2 feature toggles & strictly causal nominal feedforward constants (config.py:GncV2Config).
struct GncV2ConfigCpp {
    bool use_wgs84_gravity{false};
    bool use_dual_tank_mass_props{false};
    bool use_srp_iip_feedforward{false};
    bool use_ground_effect_feedforward{false};
    bool use_structural_filter{false};
    bool use_strapdown_mekf{false};
    bool use_online_mpc{false};
    bool use_fdir_v2{false};
    double srp_nominal_eta{0.40};
    double ground_effect_nominal_coeff{0.06};
    DualTankGeomCpp dual_tank_geometry{};
    bool strict_fsw_isolation{false};
    // v2.3.0 ASDS moving-deck landing configuration
    bool use_asds_landing{false};
    bool asds_auto_select{false};
    Vec2 asds_anchor_xy_m{358'000.0, -5'600.0};
    double asds_deck_mean_z_m{4.0};
    double asds_rtls_min_prop_kg{11'800.0};
    double asds_wave_sync_weight{12.0};
    // v3.0.0 AI-Hybrid GNC & C++20 CBF-QP safety filter (opt-in; default None/false)
    RlModeId rl_mode{RlModeId::None};
    bool cbf_enabled{false};
    double rl_residual_xy_max_m_s2{1.8};
    double rl_residual_z_max_m_s2{1.2};
    // v3.1.0 Block 2 high-margin GNC hardening (opt-in; default false == bit-exact v3.0.0)
    bool use_block2_margin_hardening{false};
    // v3.2.0 Hold-Down/Ullage sequencers, Integrated Sensor FDIR & Multi-Azimuth (opt-in)
    bool use_hold_down_sequencer{false};
    double hold_down_duration_s{1.6};
    bool use_ullage_sequencer{false};
    bool use_sensor_fdir{false};
    double launch_azimuth_deg{90.0};
    // v4.0.0 Next-Gen Track A Mechazilla Chopstick Tower Catch (opt-in)
    bool use_chopstick_catch{false};
    double chopstick_rail_height_m{32.0};
    double chopstick_pin_station_m{23.2};
    // v6.5.0 Native C++20 5 Hz FOH ADMM MPC, 3-Rate Avionics, L9.3 Allocator & L15.4 Hardening
    bool use_native_cpp_mpc{false};
    bool use_3rate_avionics{false};
    bool use_v65_allocator{false};
    bool use_v65_numerical_hardening{false};
    // v6.5.0 Batch 6.5-B Propulsion/Pressurization (L1.3/L2.1/B19/B20) & Ultra-Smooth GNC/MEKF
    bool use_v65_thermo_prop{false};
    bool use_v65_smooth_gnc{false};
    // v6.5.0 Batch 6.5-C Autonomous Diverts (B08/B09) & Hardened Sensor FDIR (L10.3)
    bool use_v65_autonomy_fdir{false};
    // v7.0.0 Batch 7.0-B Strictly Causal Ground Vortex Feedforward (B15)
    bool use_v70_ground_vortex_ff{false};
    // v8.2.0 True Zero-Hover Monotonic Hoverslam, 3-Axis Schur ADMM & 12-15 deg Lifting Glide
    bool use_v82_zerohover_glide{false};
    // v10.0 SOTA opt-in stack (all default false == 100% bit-identical v8.2 / v9.0 / v9.1 isolation)
    bool use_v100_sota_gnc{false};
    bool use_v100_mr_gear{false};
    bool use_v100_200hz_sprt_fdir{false};
    // v11.0 Generalization-First Closed-Loop GNC (default false == 100% bit-identical v8.2 & v10.1)
    bool use_v110_general_gnc{false};
    // v12.0 Clean-Sheet Modular GNC (default false == 100% bit-identical v8.2, v10.1 & v11.0)
    bool use_v120_clean_gnc{false};
};

/// Sensor noise, bias, and delay configuration matching mekf.py:SensorConfig3D.
struct SensorConfig3DCpp {
    double position_noise_m{0.0};
    double velocity_noise_m_s{0.0};
    double attitude_noise_deg{0.0};
    double gyro_noise_deg_s{0.0};
    double accel_noise_m_s2{0.0};
    Vec3 gyro_bias_deg_s{0.0, 0.0, 0.0};
    Vec3 accel_bias_m_s2{0.0, 0.0, 0.0};
    double dropout_rate{0.0};
    int observation_delay_steps{0};
    int action_delay_steps{0};
};

}  // namespace dm100::abi
