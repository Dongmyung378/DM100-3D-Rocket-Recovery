#pragma once

/// Full C++20 50 Hz Closed-Loop Simulation Episode Runner (`EpisodeRunnerCpp`).
///
/// Strictly belongs to `dm100_plant` — calls `dm100_fsw` ONLY through the strict
/// `TelemetryPacket3DCpp -> ActuatorCommand3DCpp` ABI boundary.
/// Executes all ~28,600 ticks (575 s @ 50 Hz) in ONE C++20 call, returning to Python ONLY for:
///   - 2 Hz Clarabel GFOLD MPC (~38 calls during landing_burn)
///   - 1-shot Stage-2 orbit integration at stage separation (1 call per flight)
///   - Chunked 4096-double NumPy PCG64 RNG buffer refills (~100 calls per flight)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "dm100/abi/mass_properties.hpp"
#include "dm100/abi/wire_types.hpp"
#include "dm100/asds_wave.hpp"
#include "dm100/physics/barge_cummins_6dof.hpp"
#include "dm100/atmosphere_wind.hpp"
#include "dm100/coords.hpp"
#include "dm100/earth_wgs84.hpp"
#include "dm100/flex_3d.hpp"
#include "dm100/forces_3d.hpp"
#include "dm100/fsw/fsw_estimator.hpp"
#include "dm100/fsw/fsw_guidance.hpp"
#include "dm100/fsw/rt_platform.hpp"
#include "dm100/linalg.hpp"
#include "dm100/plant/mujoco_c_bridge.hpp"
#include "dm100/plant/plant_physics_v2.hpp"
#include "dm100/slosh_3d.hpp"
#include "dm100/srp_ge_feed.hpp"
#include "dm100/v32_realism.hpp"
#include "dm100/v40_nextgen.hpp"

namespace dm100::plant {

/// Callback executed ONCE at stage separation to integrate Stage 2 orbit in Python.
class ISeparationOrbitCallback {
public:
    virtual ~ISeparationOrbitCallback() = default;
    virtual void on_separation(
        double sep_time_s,
        const Vec3& upper_pos_enu_m,
        const Vec3& upper_vel_enu_m_s
    ) = 0;
};

struct FeedSettingsCpp {
    double main_tank_volume_m3{15.0 * kPi * 1.55 * 1.55};
    double liquid_density_kg_m3{830.0};
    double buffer_capacity_kg{1'500.0};
    double maximum_flow_kg_s{650.0};
    double buffer_fill_time_s{0.5};
    double flow_emptying_time_s{0.05};
    double acquisition_time_s{0.35};
    double acquisition_loss_time_s{8.0};
    double settled_acceleration_m_s2{0.3};
    double regulated_pressure_pa{350'000.0};
    double minimum_pressure_pa{220'000.0};
    double bottle_volume_m3{1.5};
    double helium_total_mass_kg{75.0};
    double gas_temperature_k{290.0};
    double helium_specific_gas_constant_j_kg_k{2'077.1};
    double regulator_time_s{0.1};
    double regulator_maximum_flow_kg_s{0.6};
    double regulator_head_pa{50'000.0};
};

struct FeedStateCpp {
    double buffer_kg{1'500.0};
    double acquisition{1.0};
    double tank_gas_kg{0.0};
    double bottle_gas_kg{75.0};
};

struct FlexSettingsCpp {
    double dt_flex_s{0.002};
    double imu_station_m{21.8};
    double freq_mode1_scale{1.0};
    double freq_mode2_scale{1.0};
    double damping_scale{1.0};
    double ascent_f1_full_hz{2.4};
    double ascent_f1_meco_hz{4.2};
    double ascent_f2_full_hz{6.2};
    double ascent_f2_meco_hz{10.5};
    double ascent_zeta1{0.008};
    double ascent_zeta2{0.012};
    double booster_f1_sep_hz{4.5};
    double booster_f1_empty_hz{6.8};
    double booster_f2_sep_hz{10.5};
    double booster_f2_empty_hz{12.5};
    double booster_zeta1{0.010};
    double booster_zeta2{0.015};
    std::array<double, 4> sep_proj_33_to_24{};  // row-major 2x2
};

struct SloshV1SettingsCpp {
    double modal_mass_fraction{0.03};
    double tank_radius_m{1.5};
    double tank_length_m{13.0};
    double pendulum_length_m{0.8};
    double liquid_density_kg_m3{826.0};
    double surface_tension_n_m{0.025};
    double damping_ratio{0.12};
    double viscous_decay_rate_s_inv{0.08};
    double maximum_mode_force_n{100'000.0};
};

struct DisturbancesCpp {
    double thrust_scale{1.0};
    double drag_scale{1.0};
    double inertia_scale{1.0};
    double inertia_roll_scale{-1.0};  // < 0 means None (use inertia_scale)
    double roll_disturbance_torque_nm{0.0};
    double roll_disturbance_start_s{260.0};
    double roll_disturbance_duration_s{6.0};
};

struct PlantPhysicsFlagsCpp {
    bool earth_wgs84_j2{false};
    bool dual_tank_slosh{false};
    bool srp_interference{false};
    bool ground_effect{false};
    bool flex_body{false};
    bool dryden_turbulence{false};
    bool sloped_pad{false};
    bool sensors_v2{false};
    bool faults_v2{false};
    bool asds_enabled{false};
    bool use_crush_core_gear{false};
    bool use_hydraulic_lockout{false};
    bool gnc_v2_any{false};
    bool strict_fsw_isolation{false};

    double ground_effect_coeff{0.07};
    double ground_effect_lat_coeff{0.25};
    double ground_effect_d_eff_m{1.56};
    double ground_effect_taper_start_m{12.0};
    double ground_effect_taper_end_m{15.0};
    double ground_effect_blend_inner_m{14.0};
    double ground_effect_blend_outer_m{16.0};
    double asds_deck_mean_z_m{4.0};
    double asds_deck_half_x_m{45.0};
    double asds_deck_half_y_m{26.0};
    double asds_deck_friction_mu{0.35};

    // v3.2.0 Full Real-World Launch, Propulsion, Aero-Thermal, Sensor Faults & FTS (opt-in)
    bool hold_down_enabled{false};
    double hold_down_duration_s{1.6};
    bool tower_clearance_enabled{false};
    Vec2 tower_pos_xy_m{-17.5, 0.0};
    double tower_height_m{36.0};
    double tower_radius_m{3.0};
    bool ullage_enabled{false};
    double ullage_min_dv_m_s{0.12};
    bool pogo_enabled{false};
    double pogo_freq_hz{17.5};
    double pogo_damping_zeta{0.065};
    double pogo_coupling_gain{0.025};
    bool transonic_cp_jump_enabled{false};
    double transonic_cp_shift_m{1.35};
    bool tps_thermal_enabled{false};
    double tps_max_temp_k{1'550.0};
    // v3.2.0 Sensor Fault Injection (plant-only) & auxiliary TMR/baro channel enable
    bool use_v32_sensor_channels{false};
    std::uint64_t sensor_seed{1378};
    bool has_sensor_fault_radar_stuck{false};
    double sensor_fault_radar_stuck_time_s{0.0};
    bool has_sensor_fault_radar_bias{false};
    double sensor_fault_radar_bias_time_s{0.0};
    double sensor_fault_radar_bias_m{0.0};
    bool sensor_fault_plume_multipath_enabled{false};
    bool sensor_fault_pyro_imu_sat_enabled{false};
    bool has_sensor_fault_gyro_ramp{false};
    double sensor_fault_gyro_ramp_time_s{0.0};
    int sensor_fault_gyro_ramp_axis{0};
    double sensor_fault_gyro_ramp_deg_s2{0.0};
    double launch_azimuth_deg{90.0};
    bool fts_corridor_enabled{false};
    double fts_corridor_half_width_m{25'000.0};
    // v4.0.0 Next-Gen Track A: Mechazilla Chopstick Tower Catch (opt-in)
    bool chopstick_catch_enabled{false};
    double chopstick_rail_height_m{32.0};
    double chopstick_pin_station_m{23.2};
    double chopstick_capture_radius_m{2.40};
    // v6.5.0 3-Rate 200 Hz Avionics (B14), Numerical Hardening (L15.4) & Thermo-Prop (L1.3/L2.1/B19/B20)
    bool use_3rate_avionics{false};
    bool use_v65_numerical_hardening{false};
    bool use_v65_thermo_prop{false};
    // v6.5.0 Batch 6.5-C Hardware Gear Deployment Fault Injection (B09 wave-off testing)
    bool gear_deploy_fail{false};
    // v7.0.0 Batch 7.0-A Global Geodesy, NRLMSISE-00, Wind-Frame Dryden, 24m Pusher & Philox RNG
    bool use_v70_global_env{false};
    double launch_longitude_deg{0.0};
    double epoch_gmst_rad{0.0};
    double f107_sfu{150.0};
    double ap_index{15.0};
    bool use_philox_rng{false};
    // v7.0.0 Batch 7.0-B Ocean/Barge Cummins 6DOF + DP, Stribeck, B15 Ground Vortex,
    // L1.4 Rubin POGO, L2.3 Mode-2 Slosh, L3.3/L3.4 SRP/4-Leg Aero, L4.3-L4.5 TPS, L5.3/L5.4
    bool use_v70_ocean_physics{false};
    Vec2 asds_ocean_current_xy_m_s{0.45, -0.20};
    int asds_dp_thruster_fault_index{-1};
    bool pogo_accumulator_enabled{true};
    Vec4 leg_deploy_scale_4{1.0, 1.0, 1.0, 1.0};

    [[nodiscard]] bool any_physics_v2() const noexcept {
        return earth_wgs84_j2 || dual_tank_slosh || srp_interference || ground_effect ||
               flex_body || dryden_turbulence || sloped_pad || sensors_v2 || faults_v2 ||
               asds_enabled || use_crush_core_gear || use_hydraulic_lockout ||
               hold_down_enabled || tower_clearance_enabled || ullage_enabled ||
               pogo_enabled || transonic_cp_jump_enabled || tps_thermal_enabled ||
               fts_corridor_enabled || chopstick_catch_enabled || use_v70_global_env ||
               use_v70_ocean_physics;
    }

    [[nodiscard]] bool any_v32_sensor_channels() const noexcept {
        return use_v32_sensor_channels || has_sensor_fault_radar_stuck ||
               has_sensor_fault_radar_bias || sensor_fault_plume_multipath_enabled ||
               sensor_fault_pyro_imu_sat_enabled || has_sensor_fault_gyro_ramp;
    }
};

struct SimTimingCpp {
    double integration_dt_s{0.01};
    double control_dt_s{0.02};
    double contact_dt_s{0.002};
    double deadline_s{680.0};
    double replay_hz{50.0};
    bool record_replay{false};
    double latitude_deg{37.0};
    bool coriolis_enabled{true};
    bool planar_coriolis_only{false};
    int max_restarts{3};
    double ign_delay_s{0.2};
    double ign_min_buffer_kg{350.0};
    double ign_min_pressure_pa{280'000.0};
    double pad_radius_gear_m{10.0};
    double max_standing_tilt_deg{5.0};
    double max_standing_speed_m_s{0.08};
    double max_standing_rate_deg_s{0.5};
    // Separation gate limits
    double sep_min_speed_m_s{1'600.0};
    double sep_max_q_pa{3'000.0};
    double sep_max_rate_deg_s{5.0};
    double sep_max_alpha_deg{5.0};
    // First-contact safety limits
    double max_position_error_m{2.0};
    double max_horizontal_contact_speed_m_s{0.5};
    double max_vertical_foot_speed_m_s{1.5};
    double max_contact_tilt_deg{3.0};
    double max_contact_rate_deg_s{0.5};
};

struct PhaseStatCpp {
    bool seen{false};
    double start_s{0.0};
    double end_s{0.0};
    double max_throttle{0.0};
    double max_throttle_cmd{0.0};
    int steps{0};
    double start_prop_kg{-1.0};
    double end_prop_kg{-1.0};
    double start_q_pa{0.0};
    double max_q_pa{0.0};
};

struct SeparationRecordCpp {
    bool occurred{false};
    double time_s{0.0};
    double altitude_m{0.0};
    double speed_m_s{0.0};
    double main_propellant_kg{0.0};
    double linear_momentum_residual_kg_m_s{0.0};
    Vec3 pos_enu_m{0.0, 0.0, 0.0};
    Vec3 vel_enu_m_s{0.0, 0.0, 0.0};
    std::array<bool, 8> checks{};  // alt, spd, q, rate, alpha, reserve, eng_off, max_q
};

struct FirstContactRecordCpp {
    bool occurred{false};
    double time_s{0.0};
    Vec2 pos_xy_m{0.0, 0.0};
    double position_error_m{0.0};
    double vertical_foot_speed_m_s{0.0};
    double horizontal_foot_speed_m_s{0.0};
    double pad_normal_speed_m_s{0.0};
    double pad_tangent_speed_m_s{0.0};
    double tilt_deg{0.0};
    double tilt_pad_deg{0.0};
    double contact_rate_deg_s{0.0};
    bool is_abort_criteria{false};
    std::array<bool, 9> criteria{};  // pos, v_vert, v_hor, tilt, rate, main_p, rcs_p, gear, feet
};

struct ReplayFrameCpp {
    double time_s{0.0};
    abi::PhaseId phase{abi::PhaseId::Ascent};
    Vec3 pos_enu_m{};
    Vec4 quat_wxyz{};
    Vec3 vel_enu_m_s{};
    Vec3 omega_body_rad_s{};
    double throttle{0.0};
    int active_engines{0};
    Vec2 gimbal_rad{};
    Vec3 rcs_torque_nm{};
    double fin_extension{0.0};
    Vec4 fin_deflection_rad{};
    double gear_extension{0.0};
    Vec4 leg_stroke_m{};
    double dynamic_pressure_pa{0.0};
    double mach{0.0};
    double alpha_deg{0.0};
    double main_propellant_kg{0.0};
    double rcs_propellant_kg{0.0};
    bool upper_attached{true};
    Vec3 base_pos_enu_m{};
    double cg_station_m{0.0};
    double heat_flux_w_m2{0.0};
    std::array<double, 7> engine_throttles_7{};
    Vec2 flex_tip_deflection_m{};
    bool gps_blackout{false};
    abi::FdirStateId fdir_state{abi::FdirStateId::Nominal};
    double mpc_solve_ms{0.0};
    double ground_effect_force_n{0.0};
    bool has_mpc_traj{false};
    int mpc_traj_len{0};
    std::array<Vec3, 16> mpc_traj_enu{};
    bool has_deck_state{false};
    Vec3 deck_pos_enu_m{0.0, 0.0, 0.0};
    Vec4 deck_quat_wxyz{1.0, 0.0, 0.0, 0.0};
    Vec3 deck_vel_enu_m_s{0.0, 0.0, 0.0};
    Vec3 deck_omega_enu_rad_s{0.0, 0.0, 0.0};
    bool has_leg_plastic_crush{false};
    Vec4 leg_plastic_crush_m{0.0, 0.0, 0.0, 0.0};
    bool has_tps_temp{false};
    double tps_temp_k{288.15};
    bool has_octagrabber{false};
    bool octagrabber_engaged{false};
    bool has_b18_telemetry{false};
    double foot_agl_m{0.0};
    bool adc_aoa_valid{false};
};

struct EpisodeResultCpp {
    std::string outcome{"running"};
    abi::PhaseId phase{abi::PhaseId::Ascent};
    abi::MissionModeId mission_mode{abi::MissionModeId::Rtls};
    abi::FdirStateId fdir_state{abi::FdirStateId::Nominal};
    double time_s{0.0};
    bool upper_attached{true};
    bool on_pad{true};
    double main_prop_kg{0.0};
    double rcs_prop_kg{0.0};
    double gear_extension{0.0};
    double fin_extension{0.0};
    Vec4 fin_deflection{0.0, 0.0, 0.0, 0.0};
    Vec2 gimbal{0.0, 0.0};
    double engine_throttle{0.0};
    int active_engines{0};
    int restarts_used{0};

    // Extrema & safety audit
    double max_q_pa{0.0};
    double max_heat_flux_w_m2{0.0};
    double max_q_alpha_kpa_deg{0.0};
    double max_ascent_high_q_alpha_deg{0.0};
    double max_hqa_time_s{0.0};
    double max_hqa_alt_m{0.0};
    double max_hqa_q_pa{0.0};
    double max_hqa_mach{0.0};
    double max_hqa_vz_m_s{0.0};
    double max_fts_time_s{0.0};
    double max_fts_alt_m{0.0};
    double max_fts_q_pa{0.0};
    double max_ascent_axial_g{0.0};
    double max_recovery_g{0.0};
    double max_rate_deg_s{0.0};
    double max_accel_deg_s2{0.0};
    double max_accel_time_s{0.0};
    abi::PhaseId max_accel_phase{abi::PhaseId::Ascent};
    double max_accel_q_pa{0.0};
    double max_accel_alt_m{0.0};
    Vec3 max_accel_axes_deg_s2{};
    Vec3 max_accel_omega_deg_s{};
    Vec3 max_accel_tau_total_nm{};
    Vec3 max_accel_tau_fin_nm{};
    Vec3 max_accel_tau_rcs_nm{};
    Vec4 max_accel_fin_deg{};
    Vec4 max_accel_cmd_fin_deg{};
    double max_accel_roll_deg{0.0};
    std::array<bool, 8> phase_max_accel_seen{};
    std::array<double, 8> phase_max_accel_deg_s2{};

    double max_roll_deg{0.0};
    double max_gimbal_deg{0.0};
    double max_fin_hinge_nm{0.0};
    double max_leg_stroke_m{0.0};
    double max_leg_force_n{0.0};
    double max_contact_load_g{0.0};
    bool body_ground_collision{false};
    double post_contact_max_tilt_deg{0.0};
    int standing_stable{-1};  // -1=None, 0=False, 1=True
    bool feed_inventory_ok{true};
    bool slosh_domain_ok{true};

    // Physics v2 metrics
    double peak_srp_drag_reduction{0.0};
    double peak_ground_effect_n{0.0};
    double peak_dual_slosh_force_n{0.0};
    double max_flex_tip_deflection_m{0.0};
    double max_bending_moment_nm{0.0};
    double min_buckling_ms{10.0};
    double peak_mode_accel_bending_nm{0.0};
    double gps_blackout_total_s{0.0};
    double fault_transient_peak_accel_deg_s2{0.0};
    bool has_eo_triggered{false};
    double engine_out_triggered_time_s{0.0};
    bool has_fj_triggered{false};
    double fin_jam_triggered_time_s{0.0};
    bool has_tv_fault_triggered{false};
    double tv_fault_triggered_time_s{0.0};
    bool has_ts_triggered{false};
    double ts_triggered_time_s{0.0};
    double asds_touchdown_deck_tilt_deg{0.0};
    double asds_touchdown_heave_m{0.0};
    double asds_touchdown_heave_vel_m_s{0.0};
    bool asds_ocean_contact{false};
    bool octagrabber_engaged{false};
    double octagrabber_engage_time_s{0.0};

    // v3.2.0 realism & causal sensor FDIR metrics
    bool hold_down_clamped{false};
    bool pad_abort_triggered{false};
    double min_tower_clearance_m{1e6};
    int ullage_burns_completed{0};
    int ullage_vapor_ingestion_events{0};
    double peak_pogo_g{0.0};
    double peak_tps_temp_k{288.15};
    double total_heat_load_mj_m2{0.0};
    double max_fts_corridor_err_m{0.0};
    bool sensor_fdir_radar_fault{false};
    bool sensor_fdir_gyro_fault{false};
    bool sensor_fdir_pyro_isolated{false};
    bool sensor_fdir_plume_mitigated{false};
    std::uint32_t sensor_health_mask{0u};
    bool sensor_fdir_cusum_gyro{false};
    bool sensor_fdir_gyro_2ch{false};
    bool sensor_fdir_accel_anomaly{false};
    bool sensor_fdir_radar_clamp_isolated{false};

    // v4.0.0 Next-Gen Track A: Mechazilla Chopstick Catch metrics
    bool chopstick_engaged{false};
    bool chopstick_caught_stable{false};
    double chopstick_max_arm_stroke_m{0.0};
    double chopstick_max_pin_load_n{0.0};
    double chopstick_contact_pos_err_m{0.0};
    double chopstick_contact_vz_m_s{0.0};
    double chopstick_contact_tilt_deg{0.0};

    // v4.3.0 Stage-2 cold separation clearance & plume impingement telemetry
    double sep_clearance_at_s2_ignition_m{0.0};
    double peak_stage2_plume_force_n{0.0};
    double peak_rcs_xy_nm{0.0};
    double peak_landing_rcs_xy_nm{0.0};
    int rcs_pwm_pulse_count{0};
    double peak_leg_aero_drag_n{0.0};
    double peak_tps_nozzle_k{288.15};
    double peak_tps_fin_le_k{288.15};
    double peak_tps_interstage_k{288.15};
    double peak_tps_tank_wall_k{288.15};
    double total_cryo_boiloff_kg{0.0};
    double min_ullage_temp_k{290.0};
    double total_chilldown_bleed_kg{0.0};
    double peak_iop_force_n{0.0};
    double peak_summerfield_sideload_n{0.0};
    double peak_plasma_freq_ghz{0.0};
    double peak_s2_plume_heat_w_m2{0.0};
    double min_ground_rho_ratio{1.0};
    // v6.5.0 Batch 6.5-B L1.3/L2.1/B19/B20 propulsion & 2-tank autogenous press telemetry
    double peak_p_lox_bar{3.80};
    double min_p_lox_bar{3.80};
    double peak_p_ch4_bar{3.75};
    double min_p_ch4_bar{3.75};
    double final_p_lox_bar{3.80};
    double final_p_ch4_bar{3.75};
    double min_npsha_m{25.0};
    int cavitation_events{0};
    double total_vented_kg{0.0};
    bool passivation_completed{false};
    // v7.0.0 Batch 7.0-B Ocean/Barge DP, Ground Vortex, 2-Node TPS, Slosh Mode-2, A-Frame & Fatigue
    double peak_ali_inner_wall_k{288.15};
    double cork_pyrolysis_absorbed_mj_m2{0.0};
    double peak_s2_sidewall_heat_w_m2{0.0};
    double peak_ground_vortex_n{0.0};
    double max_radial_scrub_m{0.0};
    double max_strut_binding_ratio{0.0};
    double flight_fatigue_damage_d{0.0};
    double peak_torsion_deg{0.0};
    double barge_dp_drift_m{0.0};
    double barge_dp_power_kw{0.0};
    double barge_peak_impact_heave_dip_m{0.0};
    double barge_peak_impact_heel_deg{0.0};
    double peak_slosh_mode2_freq_hz{0.0};
    bool srp_spm_active{false};
    // v8.2.0 Hard Certification Gate telemetry (zero-hover hoverslam & lifting-body glide)
    double climb_duration_s{0.0};
    double hover_duration_s{0.0};
    double crawl_duration_s{0.0};
    double landing_burn_duration_s{0.0};
    bool has_leg_deploy_start{false};
    double leg_deploy_start_time_s{0.0};
    double peak_glide_alpha_deg{0.0};
    double subsonic_glide_alpha_sum{0.0};
    int subsonic_glide_ticks{0};
    // Read-only forensic diagnostics (LandingBurn ignition & ADMM->vertical_body handoff)
    bool has_lb_ign_diag{false};
    double lb_ign_time_s{0.0};
    double lb_ign_h_m{0.0};
    Vec2 lb_ign_pos_xy_m{0.0, 0.0};
    Vec3 lb_ign_vel_enu_m_s{0.0, 0.0, 0.0};
    double lb_ign_prop_kg{0.0};
    bool has_vb_handoff_diag{false};
    double vb_handoff_time_s{0.0};
    double vb_handoff_h_m{0.0};
    Vec2 vb_handoff_pos_xy_m{0.0, 0.0};
    Vec3 vb_handoff_vel_enu_m_s{0.0, 0.0, 0.0};
    double vb_handoff_tilt_deg{0.0};
    double vb_handoff_prop_kg{0.0};
    static constexpr int kNumLbGates = 8;
    int lb_gate_count{0};
    std::array<std::array<double, 11>, kNumLbGates> lb_gates{};
    std::vector<std::array<double, 21>> lb_trace{};

    // Records
    bool has_separation_time{false};
    double separation_time_s{0.0};
    SeparationRecordCpp separation_record{};
    bool has_touchdown_time{false};
    double touchdown_time_s{0.0};
    FirstContactRecordCpp first_contact_record{};
    std::array<PhaseStatCpp, 8> phase_stats{};

    // Controller / FDIR / MPC diagnostics (from strictly separate FSW channel)
    abi::FswDiagnosticsCpp fsw_diag{};
    bool socp_has_solution{false};
    int socp_status_code{0};
    bool fdir_has_eo_detect{false};
    double fdir_eo_detect_time_s{0.0};
    bool fdir_has_fj_detect{false};
    double fdir_fj_detect_time_s{0.0};
    bool fdir_has_abort{false};
    double fdir_abort_time_s{0.0};
    std::array<bool, 7> fdir_engine_failed_7{};
    std::array<bool, 4> fdir_fin_jammed_4{};

    std::vector<ReplayFrameCpp> replay_frames{};
};

class EpisodeRunnerCpp {
public:
    MuJoCoBodyBridge body{};
    abi::VehicleConfigCpp vehicle{};
    forces::VehicleForceParams force_params{};
    PlantPhysicsFlagsCpp flags{};
    SimTimingCpp timing{};
    DisturbancesCpp dist{};
    abi::SensorConfig3DCpp plant_sensor_cfg{};
    FeedSettingsCpp feed_settings{};
    SloshV1SettingsCpp slosh_v1_settings{};
    slosh::DualSloshParams dual_slosh_params{};
    SrpSettingsCpp srp_settings{};
    FlexSettingsCpp flex_settings{};

    const atmo::AtmosphereLUTCORE* plant_atmo{nullptr};
    const atmo::Wind3DLUTCORE* plant_wind{nullptr};
    fsw::RtlsController3DCpp* ctrl{nullptr};
    IRngStream* sensor_rng{nullptr};
    ISeparationOrbitCallback* orbit_cb{nullptr};

    // Optional v2 plant sub-models
    bool has_dryden{false};
    DrydenTurbulence3DCpp dryden{};
    bool has_srp_buffet{false};
    SrpBuffetFilterCpp srp_buffet{};
    bool has_fault_model{false};
    EngineClusterFaultModel3DCpp fault_model{};
    bool has_sensors_v2{false};
    SensorSuiteV2Cpp sensors_v2{};
    bool has_asds{false};
    asds::AsdsWaveModelCpp asds_wave{};
    asds::AsdsDatalinkCpp asds_datalink{};

    // Dynamic state (initialized from MuJoCoPlant3D)
    double airframe_mass_offset_kg{0.0};
    double actual_dry_mass_kg{0.0};
    double engine_tau_s{0.04};
    double main_prop_kg{69'500.0};
    double rcs_prop_kg{300.0};
    FeedStateCpp feed_state{};
    Vec4 slosh_v1_state{0.0, 0.0, 0.0, 0.0};  // qx, qy, qxd, qyd
    Vec4 dual_lox_state{0.0, 0.0, 0.0, 0.0};
    Vec4 dual_ch4_state{0.0, 0.0, 0.0, 0.0};
    Vec2 flex_eta_x{0.0, 0.0}, flex_etad_x{0.0, 0.0};
    Vec2 flex_eta_y{0.0, 0.0}, flex_etad_y{0.0, 0.0};
    bool has_cached_flex_props{false};
    flex::FlexModalPropsOut cached_flex_props{};
    // v8.2 T1.2/T1.4/T1.5: Per-episode zero-heap caches (0-ULP bit-exact)
    mutable flex::FlexStationCache flex_cache_{};
    double launch_r_m0_{-1.0};
    bool last_mp_valid_{false};
    double last_mp_total_mass_{-1.0};
    double last_mp_gear_ext_{-1.0};
    bool last_mp_upper_{true};
    bool last_mp_struts_{false};
    double last_mp_rcs_{-1.0};
    double last_mp_lox_{-1.0};
    double last_mp_ch4_{-1.0};

    double gear_extension{0.0};
    double fin_extension{0.0};
    Vec4 fin_deflection{0.0, 0.0, 0.0, 0.0};
    Vec2 gimbal{0.0, 0.0};
    double engine_throttle{0.0};
    int active_engines{0};
    int restarts_used{0};
    bool engine_lit_before_{false};
    bool ignition_requested_{false};
    double ignition_ready_s_{std::numeric_limits<double>::infinity()};

    bool upper_attached{true};
    bool on_pad{true};
    double time_s{0.0};
    std::int64_t sim_tick_us_{0};
    abi::PhaseId phase{abi::PhaseId::Ascent};
    abi::MissionModeId mission_mode{abi::MissionModeId::Rtls};
    abi::FdirStateId fdir_state{abi::FdirStateId::Nominal};
    std::string outcome{"running"};

    std::array<double, 7> last_engine_throttles_7{};
    std::array<double, 7> last_chamber_ratios_7{};

    // Delay queues (ring buffers)
    static constexpr std::size_t kQueueCap = 32;
    std::array<abi::TelemetryPacket3DCpp, kQueueCap> obs_queue_{};
    std::size_t obs_head_{0}, obs_count_{0}, obs_maxlen_{1};
    std::array<abi::ActuatorCommand3DCpp, kQueueCap> act_queue_{};
    std::size_t act_head_{0}, act_count_{0}, act_maxlen_{1};
    bool has_last_pkt_{false};
    abi::TelemetryPacket3DCpp last_pkt_{};

    Vec3 last_accel_body_{0.0, 0.0, kG0};
    ContactSampleCpp last_contact_{};
    double last_ft_q_pa_{0.0};
    double last_ft_heat_w_m2_{0.0};
    double last_ft_thrust_n_{0.0};
    Vec3 last_gps_pos_{0.0, 0.0, 0.0};
    Vec3 last_gps_vel_{0.0, 0.0, 0.0};
    bool observed_max_q_passed_{false};
    double peak_ascent_q_{0.0};
    Vec3 prev_omega_b_{0.0, 0.0, 0.0};
    double last_mass_update_s_{-1.0};
    bool last_struts_on_{false};
    Vec3 last_applied_rcs_nm_{0.0, 0.0, 0.0};
    Vec2 last_flex_tip_xy_m_{0.0, 0.0};
    double last_ge_force_n_{0.0};
    bool last_gps_blackout_{false};
    double step_mpc_solve_ms_{0.0};
    bool step_has_mpc_traj_{false};
    int step_mpc_traj_len_{0};
    std::array<Vec3, 16> step_mpc_traj_enu_{};
    double next_replay_s_{0.0};
    double replay_dt_s_{0.02};

    // v3.2.0 runtime state
    bool hold_down_clamped_{false};
    double pad_abort_hold_s_{0.0};
    v32::PogoOscillatorCpp pogo_osc_{};
    v32::TpsThermalModelCpp tps_model_{};
    v32::UllageSettlingCpp ullage_state_{};
    v32::RcsPwmActuatorCpp rcs_pwm_{};
    v32::CryoTankThermoCpp cryo_thermo_{};
    v32::MultiZoneTpsModelCpp tps_5zone_{};
    v32::AutogenousPressSystemCpp auto_press_{};
    double pump_temp_k_{115.0};
    double min_npsha_m_{100.0};
    int cavitation_events_{0};
    bool has_plant_liftoff_time_{false};
    double plant_liftoff_time_s_{0.0};
    bool last_saha_blackout_{false};
    // v12.0 Gate 6 read-only FSW timing accumulators (zero control/physics impact)
    int rt_fsw_step_calls_{0};
    double rt_fsw_step_total_ms_{0.0};
    double rt_fsw_step_max_ms_{0.0};
    std::array<int, 32> rt_fsw_step_hist_100us_{};
    int rt_fsw_inner_calls_{0};
    double rt_fsw_inner_total_ms_{0.0};
    double rt_fsw_inner_max_ms_{0.0};
    std::array<int, 32> rt_fsw_inner_hist_50us_{};
    Stage2PlumeStateCpp stage2_plume_state_{};
    std::uint64_t v32_aux_rng_state_{0};
    bool radar_stuck_latched_{false};
    double radar_stuck_val_m_{0.0};
    // v4.0.0 Track A Chopstick Catch arms state
    v40::ChopstickCatchArmsCpp chopstick_arms_{};
    // v5.1.0 Causal ASDS Octagrabber post-touchdown hold-down capture state
    bool octagrabber_engaged_{false};
    double octagrabber_engage_time_s_{0.0};
    Vec2 octagrabber_anchor_loc_xy_{0.0, 0.0};
    // v6.0.0 L1.2 Independent LOX/CH4 Propellant Utilization (PU) state
    double m_lox_kg_{0.0};
    double m_ch4_kg_{0.0};
    double pu_cstar_eff_{1.0};
    double last_of_actual_{3.6};
    bool single_prop_dryout_{false};
    Vec2 last_slosh_lat_f_xy_{0.0, 0.0};
    // v7.0.0 Batch 7.0-B zero-heap runtime state
    asds::BargeCummins6DofCpp barge_cummins_{};
    asds::DeckStateCpp last_cummins_deck_{};
    bool barge_cummins_active_{false};
    double plume_dry_state_{0.0};
    double last_deck_mu_live_{0.40};
    slosh::SloshMode2StateCpp slosh_mode2_state_{};
    flex::MinerFatigueTrackerCpp fatigue_tracker_{};
    double last_torsion_omega_z_{0.0};
    double last_step_bending_nm_{0.0};
    Vec3 last_ge_force_w_{0.0, 0.0, 0.0};
    bool last_ge_over_deck_{false};

    [[nodiscard]] asds::DeckStateCpp current_deck_state(double t_s) const noexcept {
        return barge_cummins_active_ ? last_cummins_deck_ : asds_wave.evaluate(t_s);
    }

    EpisodeResultCpp res{};

    [[nodiscard]] double v32_next_normal() noexcept {
        const double u1 = std::max(asds::splitmix64_uniform01(v32_aux_rng_state_), 1e-12);
        const double u2 = asds::splitmix64_uniform01(v32_aux_rng_state_);
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }

    void prepare_queues_and_init_state(const Vec3& p0_com, double g0_pad) noexcept {
        force_params = fsw::make_force_params(vehicle);
        flex_cache_.invalidate();
        launch_r_m0_ = earth::wgs84_radii_of_curvature(timing.latitude_deg).first;
        last_mp_valid_ = false;
        hold_down_clamped_ = flags.hold_down_enabled;
        pad_abort_hold_s_ = 0.0;
        pogo_osc_.reset(
            flags.pogo_freq_hz,
            flags.pogo_damping_zeta,
            flags.pogo_coupling_gain,
            flags.use_v70_ocean_physics,
            flags.pogo_accumulator_enabled
        );
        dual_slosh_params.use_v70_slosh_v2 = flags.use_v70_ocean_physics;
        srp_settings.use_v70_asym_srp = flags.use_v70_ocean_physics;
        slosh_mode2_state_ = slosh::SloshMode2StateCpp{};
        fatigue_tracker_.reset();
        plume_dry_state_ = 0.0;
        last_deck_mu_live_ = flags.asds_deck_friction_mu;
        last_torsion_omega_z_ = 0.0;
        last_step_bending_nm_ = 0.0;
        last_ge_force_w_ = {0.0, 0.0, 0.0};
        last_ge_over_deck_ = false;
        barge_cummins_active_ = has_asds && flags.use_v70_ocean_physics;
        if (barge_cummins_active_) {
            asds::BargeCumminsConfigCpp bcfg{};
            bcfg.enabled = true;
            bcfg.length_m = 2.0 * flags.asds_deck_half_x_m;
            bcfg.beam_m = 2.0 * flags.asds_deck_half_y_m;
            bcfg.freeboard_z_m =
                (asds_wave.cfg.freeboard_z_m > 0.5) ? asds_wave.cfg.freeboard_z_m : 4.0;
            bcfg.ocean_current_xy_m_s = flags.asds_ocean_current_xy_m_s;
            bcfg.thruster_fault_index = flags.asds_dp_thruster_fault_index;
            bcfg.dp_enabled = true;
            barge_cummins_.init(bcfg, asds_wave);
            last_cummins_deck_ = asds_wave.evaluate(0.0);
        }
        tps_model_.reset(288.15);
        ullage_state_.reset(flags.ullage_min_dv_m_s);
        rcs_pwm_.reset(
            vehicle.eff_rcs_xy_max(),
            std::min(vehicle.rcs_roll_torque_limit_nm, 12'000.0),
            vehicle.eff_rcs_roll_low(),
            vehicle.eff_rcs_xy_low(),
            vehicle.eff_rcs_valve_tau(),
            vehicle.rcs_proportional_mode
        );
        cryo_thermo_.reset(feed_settings.gas_temperature_k);
        tps_5zone_.reset(288.15);
        has_plant_liftoff_time_ = false;
        plant_liftoff_time_s_ = 0.0;
        last_saha_blackout_ = false;
        res.min_ullage_temp_k = cryo_thermo_.ullage_temp_k;
        res.min_ground_rho_ratio = 1.0;
        v40::ChopstickCatchConfigCpp ch_cfg{};
        ch_cfg.enabled = flags.chopstick_catch_enabled;
        ch_cfg.rail_height_m = flags.chopstick_rail_height_m;
        ch_cfg.pin_station_m = flags.chopstick_pin_station_m;
        ch_cfg.capture_radius_m = flags.chopstick_capture_radius_m;
        chopstick_arms_.reset(ch_cfg);
        octagrabber_engaged_ = false;
        octagrabber_engage_time_s_ = 0.0;
        octagrabber_anchor_loc_xy_ = {0.0, 0.0};
        m_lox_kg_ = main_prop_kg * vehicle.dual_tank_geom.lox_mass_fraction();
        m_ch4_kg_ = std::max(0.0, main_prop_kg - m_lox_kg_);
        auto_press_.reset(
            m_lox_kg_,
            m_ch4_kg_,
            vehicle.dual_tank_geom.lox_tank_volume_m3,
            vehicle.dual_tank_geom.ch4_tank_volume_m3,
            vehicle.dual_tank_geom.lox_density_kg_m3,
            vehicle.dual_tank_geom.ch4_density_kg_m3
        );
        pump_temp_k_ = 115.0;
        min_npsha_m_ = 100.0;
        cavitation_events_ = 0;
        pu_cstar_eff_ = 1.0;
        last_of_actual_ = vehicle.dual_tank_geom.of_ratio;
        single_prop_dryout_ = false;
        last_slosh_lat_f_xy_ = {0.0, 0.0};
        v32_aux_rng_state_ = flags.sensor_seed ^ 0x56333200ULL;
        radar_stuck_latched_ = false;
        radar_stuck_val_m_ = 0.0;
        obs_maxlen_ = static_cast<std::size_t>(std::max(1, plant_sensor_cfg.observation_delay_steps + 1));
        obs_head_ = 0;
        obs_count_ = 0;
        act_maxlen_ = static_cast<std::size_t>(std::max(1, plant_sensor_cfg.action_delay_steps + 1));
        act_head_ = 0;
        act_count_ = act_maxlen_;
        for (std::size_t i = 0; i < act_maxlen_; ++i) {
            act_queue_[i] = abi::ActuatorCommand3DCpp{};
            act_queue_[i].release_hold_down = !flags.hold_down_enabled;
        }
        last_accel_body_ = {0.0, 0.0, g0_pad};
        last_gps_pos_ = p0_com;
        last_gps_vel_ = {0.0, 0.0, 0.0};
        replay_dt_s_ = 1.0 / std::max(timing.replay_hz, 1.0);
        next_replay_s_ = 0.0;
        if (timing.record_replay) {
            res.replay_frames.reserve(32'000);
        }
    }

    EpisodeResultCpp run() {
        const double dt_ctrl = timing.control_dt_s;
        const bool v2_replay =
            timing.record_replay && (flags.any_physics_v2() || flags.gnc_v2_any);
        const char* lb_trace_env = std::getenv("DM100_LB_TRACE_ENABLE");
        const bool lb_trace_on =
            vehicle.rcs_proportional_mode && (lb_trace_env != nullptr) && (lb_trace_env[0] == '1');
        double next_lb_trace_s = -1.0;
        if (lb_trace_on) {
            res.lb_trace.reserve(300);
        }

        while (outcome == "running") {
            const abi::TelemetryPacket3DCpp pkt = build_telemetry();
            const std::uint64_t t_step0 = fsw::rt::monotonic_ns();
            const abi::ActuatorCommand3DCpp cmd = ctrl->step(pkt);
            const double step_ms = fsw::rt::elapsed_ms(t_step0, fsw::rt::monotonic_ns());
            ++rt_fsw_step_calls_;
            rt_fsw_step_total_ms_ += step_ms;
            if (step_ms > rt_fsw_step_max_ms_) rt_fsw_step_max_ms_ = step_ms;
            const int sbin = std::clamp(static_cast<int>(step_ms * 10.0), 0, 31);
            ++rt_fsw_step_hist_100us_[static_cast<std::size_t>(sbin)];
            if (v2_replay) {
                step_mpc_solve_ms_ = ctrl->last_diag.last_step_mpc_solve_ms;
                step_has_mpc_traj_ =
                    ctrl->last_diag.last_step_mpc_solved && ctrl->last_diag.has_mpc_traj;
                step_mpc_traj_len_ = step_has_mpc_traj_ ? ctrl->last_diag.mpc_traj_len : 0;
                if (step_has_mpc_traj_) {
                    step_mpc_traj_enu_ = ctrl->last_diag.mpc_traj_enu;
                }
            }
            if (ctrl->last_diag.vertical_body && (!res.has_vb_handoff_diag)) {
                Vec3 p_vb{}, v_vb{}, om_vb{};
                Vec4 q_vb{};
                body.get_com_state(p_vb, v_vb, q_vb, om_vb);
                double z_surf_vb = 0.0;
                Vec2 p_rel_vb{p_vb[0], p_vb[1]};
                Vec3 v_rel_vb = v_vb;
                if (has_asds && mission_mode == abi::MissionModeId::Asds) {
                    const asds::DeckStateCpp dk_vb = current_deck_state(time_s);
                    z_surf_vb = dk_vb.pos_enu_m[2];
                    p_rel_vb = {p_vb[0] - dk_vb.pos_enu_m[0], p_vb[1] - dk_vb.pos_enu_m[1]};
                    v_rel_vb = v_vb - dk_vb.vel_enu_m_s;
                }
                res.has_vb_handoff_diag = true;
                res.vb_handoff_time_s = time_s;
                res.vb_handoff_h_m =
                    (p_vb[2] - body.current_mp.cg_station_m + vehicle.gear_foot_station_m) -
                    z_surf_vb;
                res.vb_handoff_pos_xy_m = p_rel_vb;
                res.vb_handoff_vel_enu_m_s = v_rel_vb;
                res.vb_handoff_tilt_deg = rad2deg(coords::tilt_angle_rad(q_vb));
                res.vb_handoff_prop_kg = main_prop_kg;
            }
            if (vehicle.rcs_proportional_mode && cmd.phase == abi::PhaseId::LandingBurn &&
                res.lb_gate_count < EpisodeResultCpp::kNumLbGates) {
                static constexpr std::array<double, EpisodeResultCpp::kNumLbGates> kGateH{
                    200.0, 100.0, 50.0, 25.0, 15.0, 8.0, 3.0, 1.0
                };
                Vec3 p_g{}, v_g{}, om_g{};
                Vec4 q_g{};
                body.get_com_state(p_g, v_g, q_g, om_g);
                double z_surf_g = 0.0;
                Vec2 p_rel_g{p_g[0], p_g[1]};
                Vec3 v_rel_g = v_g;
                if (has_asds && mission_mode == abi::MissionModeId::Asds) {
                    const asds::DeckStateCpp dk_g = current_deck_state(time_s);
                    z_surf_g = dk_g.pos_enu_m[2];
                    p_rel_g = {p_g[0] - dk_g.pos_enu_m[0], p_g[1] - dk_g.pos_enu_m[1]};
                    v_rel_g = v_g - dk_g.vel_enu_m_s;
                }
                const double h_g =
                    (p_g[2] - body.current_mp.cg_station_m + vehicle.gear_foot_station_m) -
                    z_surf_g;
                while (res.lb_gate_count < EpisodeResultCpp::kNumLbGates &&
                       h_g <= kGateH[static_cast<std::size_t>(res.lb_gate_count)]) {
                    const Mat3 r_g = coords::quat_to_rotmat(q_g);
                    const double tx_deg = rad2deg(std::atan2(r_g[2], std::max(r_g[8], 1e-6)));
                    const double ty_deg = rad2deg(std::atan2(r_g[5], std::max(r_g[8], 1e-6)));
                    const double t_lb_rel =
                        res.has_lb_ign_diag ? (time_s - res.lb_ign_time_s) : 0.0;
                    res.lb_gates[static_cast<std::size_t>(res.lb_gate_count)] = {
                        t_lb_rel, h_g, p_rel_g[0], p_rel_g[1],
                        v_rel_g[0], v_rel_g[1], v_rel_g[2],
                        tx_deg, ty_deg, cmd.throttle_cmd,
                        ctrl->last_diag.vertical_body ? 1.0 : 0.0
                    };
                    ++res.lb_gate_count;
                }
            }
            if (lb_trace_on && cmd.phase == abi::PhaseId::LandingBurn) {
                Vec3 p_tr{}, v_tr{}, om_tr{};
                Vec4 q_tr{};
                body.get_com_state(p_tr, v_tr, q_tr, om_tr);
                double z_surf_tr = 0.0;
                Vec2 p_rel_tr{p_tr[0], p_tr[1]};
                Vec3 v_rel_tr = v_tr;
                if (has_asds && mission_mode == abi::MissionModeId::Asds) {
                    const asds::DeckStateCpp dk_tr = current_deck_state(time_s);
                    z_surf_tr = dk_tr.pos_enu_m[2];
                    p_rel_tr = {p_tr[0] - dk_tr.pos_enu_m[0], p_tr[1] - dk_tr.pos_enu_m[1]};
                    v_rel_tr = v_tr - dk_tr.vel_enu_m_s;
                }
                const double h_tr =
                    (p_tr[2] - body.current_mp.cg_station_m + vehicle.gear_foot_station_m) -
                    z_surf_tr;
                const double dt_tr = (h_tr <= 25.0) ? 0.10 : 0.20;
                if (next_lb_trace_s < 0.0 || time_s >= next_lb_trace_s - 1e-6) {
                    const Mat3 r_tr = coords::quat_to_rotmat(q_tr);
                    const double tx_tr = rad2deg(std::atan2(r_tr[2], std::max(r_tr[8], 1e-6)));
                    const double ty_tr = rad2deg(std::atan2(r_tr[5], std::max(r_tr[8], 1e-6)));
                    const double t_lb_tr =
                        res.has_lb_ign_diag ? (time_s - res.lb_ign_time_s) : 0.0;
                    const auto& ld = ctrl->last_diag;
                    const double gimb_tr =
                        rad2deg(std::hypot(cmd.gimbal_rad[0], cmd.gimbal_rad[1]));
                    res.lb_trace.push_back({
                        t_lb_tr, h_tr, p_rel_tr[0], p_rel_tr[1],
                        v_rel_tr[0], v_rel_tr[1], v_rel_tr[2],
                        tx_tr, ty_tr, rad2deg(om_tr[0]), rad2deg(om_tr[1]),
                        ld.lb_tcmd_x_deg, ld.lb_tcmd_y_deg, ld.lb_max_tilt_deg,
                        ld.lb_a_mpc_x, ld.lb_a_mpc_y,
                        ld.lb_a_aero_x, ld.lb_a_aero_y,
                        cmd.throttle_cmd, gimb_tr,
                        ld.vertical_body ? 1.0 : 0.0
                    });
                    next_lb_trace_s = time_s + dt_tr;
                }
            }
            step_plant(cmd, dt_ctrl);
        }
        // v8.2 T2.1A: Always restore full MuJoCo model/data before returning to Python
        body.set_freeflight_mode(false);

        // Pack final result snapshot
        res.outcome = outcome;
        res.phase = phase;
        res.mission_mode = mission_mode;
        res.fdir_state = fdir_state;
        res.time_s = time_s;
        res.upper_attached = upper_attached;
        res.on_pad = on_pad;
        res.main_prop_kg = main_prop_kg;
        res.rcs_prop_kg = rcs_prop_kg;
        res.gear_extension = gear_extension;
        res.fin_extension = fin_extension;
        res.fin_deflection = fin_deflection;
        res.gimbal = gimbal;
        res.engine_throttle = engine_throttle;
        res.active_engines = active_engines;
        res.restarts_used = restarts_used;
        if (has_fault_model) {
            res.has_eo_triggered = fault_model.has_eo_triggered;
            res.engine_out_triggered_time_s = fault_model.engine_out_triggered_time_s;
            res.has_fj_triggered = fault_model.has_fj_triggered;
            res.fin_jam_triggered_time_s = fault_model.fin_jam_triggered_time_s;
            res.has_tv_fault_triggered = fault_model.has_tv_fault_triggered;
            res.tv_fault_triggered_time_s = fault_model.tv_fault_triggered_time_s;
            res.has_ts_triggered = fault_model.has_ts_triggered;
            res.ts_triggered_time_s = fault_model.ts_triggered_time_s;
        }
        res.fsw_diag = ctrl->last_diag;
        res.fsw_diag.fsw_step_calls = rt_fsw_step_calls_;
        res.fsw_diag.fsw_step_total_ms = rt_fsw_step_total_ms_;
        res.fsw_diag.fsw_step_max_ms = rt_fsw_step_max_ms_;
        res.fsw_diag.fsw_step_hist_100us = rt_fsw_step_hist_100us_;
        res.fsw_diag.fsw_inner_calls = rt_fsw_inner_calls_;
        res.fsw_diag.fsw_inner_total_ms = rt_fsw_inner_total_ms_;
        res.fsw_diag.fsw_inner_max_ms = rt_fsw_inner_max_ms_;
        res.fsw_diag.fsw_inner_hist_50us = rt_fsw_inner_hist_50us_;
        res.hold_down_clamped = hold_down_clamped_;
        res.ullage_burns_completed = ullage_state_.ullage_burns_completed;
        res.ullage_vapor_ingestion_events = ullage_state_.vapor_ingestion_events;
        res.peak_pogo_g = pogo_osc_.peak_pogo_g;
        if (vehicle.use_v50_full_thermo_tvc && flags.tps_thermal_enabled) {
            res.peak_tps_temp_k = tps_5zone_.peak_base_k;
            res.total_heat_load_mj_m2 = tps_5zone_.total_heat_load_j_m2 * 1e-6;
            res.peak_tps_nozzle_k = tps_5zone_.peak_nozzle_k;
            res.peak_tps_fin_le_k = tps_5zone_.peak_fin_le_k;
            res.peak_tps_interstage_k = tps_5zone_.peak_interstage_k;
            res.peak_tps_tank_wall_k = tps_5zone_.peak_tank_wall_k;
            if (flags.use_v70_ocean_physics) {
                res.peak_ali_inner_wall_k = tps_5zone_.peak_ali_inner_wall_k;
                res.cork_pyrolysis_absorbed_mj_m2 = tps_5zone_.cork_pyrolysis_absorbed_mj_m2;
            }
        } else {
            res.peak_tps_temp_k = tps_model_.peak_temp_k;
            res.total_heat_load_mj_m2 = tps_model_.total_heat_load_j_m2 * 1e-6;
        }
        res.total_cryo_boiloff_kg =
            (flags.use_v65_thermo_prop && flags.dual_tank_slosh)
                ? auto_press_.total_boiloff_conserved_kg
                : cryo_thermo_.total_boiloff_kg;
        res.min_ullage_temp_k = cryo_thermo_.min_ullage_temp_k;
        res.peak_p_lox_bar = auto_press_.peak_p_lox_bar;
        res.min_p_lox_bar = auto_press_.min_p_lox_bar;
        res.peak_p_ch4_bar = auto_press_.peak_p_ch4_bar;
        res.min_p_ch4_bar = auto_press_.min_p_ch4_bar;
        res.final_p_lox_bar = auto_press_.p_lox_pa * 1e-5;
        res.final_p_ch4_bar = auto_press_.p_ch4_pa * 1e-5;
        res.min_npsha_m = (min_npsha_m_ < 99.0) ? min_npsha_m_ : 25.0;
        res.cavitation_events = cavitation_events_;
        res.total_vented_kg = auto_press_.total_vented_kg;
        res.passivation_completed = auto_press_.passivation_completed;
        if (flags.use_v70_ocean_physics) {
            res.flight_fatigue_damage_d = fatigue_tracker_.total_flight_damage_d();
            res.peak_torsion_deg = fatigue_tracker_.peak_torsion_deg_;
            if (barge_cummins_active_) {
                res.barge_dp_drift_m = barge_cummins_.diag.dp_drift_m;
                res.barge_dp_power_kw = barge_cummins_.diag.dp_power_kw;
                res.barge_peak_impact_heave_dip_m = barge_cummins_.diag.peak_impact_heave_dip_m;
                res.barge_peak_impact_heel_deg = barge_cummins_.diag.peak_impact_heel_deg;
            }
        }
        res.peak_rcs_xy_nm = rcs_pwm_.peak_xy_nm;
        res.peak_landing_rcs_xy_nm = rcs_pwm_.peak_landing_xy_nm;
        res.rcs_pwm_pulse_count = rcs_pwm_.pulse_count;
        res.sensor_fdir_radar_fault = ctrl->estimator.sensor_fdir_radar_fault;
        res.sensor_fdir_gyro_fault = ctrl->estimator.sensor_fdir_gyro_fault;
        res.sensor_fdir_pyro_isolated = ctrl->estimator.sensor_fdir_pyro_isolated;
        res.sensor_fdir_plume_mitigated = ctrl->estimator.sensor_fdir_plume_mitigated;
        res.sensor_health_mask = ctrl->estimator.sensor_health_mask_;
        res.sensor_fdir_cusum_gyro = ctrl->estimator.sensor_fdir_cusum_gyro;
        res.sensor_fdir_gyro_2ch = ctrl->estimator.sensor_fdir_gyro_2ch;
        res.sensor_fdir_accel_anomaly = ctrl->estimator.sensor_fdir_accel_anomaly;
        res.sensor_fdir_radar_clamp_isolated = ctrl->estimator.radar_clamp_isolated_;
        res.socp_has_solution = ctrl->has_socp_solution;
        res.socp_status_code = ctrl->socp_solution.status_code;
        if (ctrl->fdir_enabled) {
            res.fdir_has_eo_detect = ctrl->fdir.has_eo_time;
            res.fdir_eo_detect_time_s = ctrl->fdir.engine_out_detected_time_s;
            res.fdir_has_fj_detect = ctrl->fdir.has_fj_time;
            res.fdir_fj_detect_time_s = ctrl->fdir.fin_jam_detected_time_s;
            res.fdir_has_abort = ctrl->fdir.has_abort_time;
            res.fdir_abort_time_s = ctrl->fdir.abort_triggered_time_s;
            res.fdir_engine_failed_7 = ctrl->fdir.engine_failed;
            res.fdir_fin_jammed_4 = ctrl->fdir.fin_jammed;
        }
        return res;
    }

private:
    [[nodiscard]] double total_mass() const noexcept {
        return actual_dry_mass_kg + std::max(main_prop_kg, 0.0) + std::max(rcs_prop_kg, 0.0) +
               (upper_attached ? vehicle.upper_total_mass_kg : 0.0);
    }

    [[nodiscard]] abi::TelemetryPacket3DCpp build_telemetry() {
        if (has_sensors_v2) return build_telemetry_v2();

        const auto& sc = plant_sensor_cfg;
        Vec3 p_com{}, v_com{}, om_b{};
        Vec4 q{};
        body.get_com_state(p_com, v_com, q, om_b);

        const bool dropped =
            has_last_pkt_ && sc.dropout_rate > 0.0 && (sensor_rng->next_uniform() < sc.dropout_rate);
        abi::TelemetryPacket3DCpp pkt{};
        if (dropped) {
            pkt = last_pkt_;
            pkt.time_s = time_s;
            pkt.main_propellant_kg = main_prop_kg;
            pkt.rcs_propellant_kg = rcs_prop_kg;
            pkt.gear_extension = gear_extension;
            pkt.fin_deflection_rad = fin_deflection;
            pkt.fin_extension = fin_extension;
            pkt.gimbal_rad = gimbal;
            pkt.engine_throttle = engine_throttle;
            pkt.upper_attached = upper_attached;
            pkt.on_pad = on_pad;
            pkt.touchdown_detected = res.has_touchdown_time;
            pkt.active_engines = active_engines;
            pkt.restarts_used = restarts_used;
            pkt.packet_dropped = true;
        } else {
            const Vec3 p_m{
                p_com[0] + sensor_rng->next_normal() * sc.position_noise_m,
                p_com[1] + sensor_rng->next_normal() * sc.position_noise_m,
                p_com[2] + sensor_rng->next_normal() * sc.position_noise_m,
            };
            const Vec3 v_m{
                v_com[0] + sensor_rng->next_normal() * sc.velocity_noise_m_s,
                v_com[1] + sensor_rng->next_normal() * sc.velocity_noise_m_s,
                v_com[2] + sensor_rng->next_normal() * sc.velocity_noise_m_s,
            };
            Vec4 q_m = q;
            if (sc.attitude_noise_deg > 0.0) {
                const double s_a = deg2rad(sc.attitude_noise_deg);
                const Vec3 ang_n{
                    sensor_rng->next_normal() * s_a,
                    sensor_rng->next_normal() * s_a,
                    sensor_rng->next_normal() * s_a,
                };
                q_m = coords::normalize_quat_wxyz(
                    coords::quat_multiply_wxyz(q, coords::axis_angle_to_quat_wxyz(ang_n, norm3(ang_n))),
                    true
                );
            }
            const double s_g = deg2rad(sc.gyro_noise_deg_s);
            const Vec3 om_m{
                om_b[0] + deg2rad(sc.gyro_bias_deg_s[0]) + sensor_rng->next_normal() * s_g,
                om_b[1] + deg2rad(sc.gyro_bias_deg_s[1]) + sensor_rng->next_normal() * s_g,
                om_b[2] + deg2rad(sc.gyro_bias_deg_s[2]) + sensor_rng->next_normal() * s_g,
            };
            const Vec3 acc_m{
                last_accel_body_[0] + sc.accel_bias_m_s2[0] + sensor_rng->next_normal() * sc.accel_noise_m_s2,
                last_accel_body_[1] + sc.accel_bias_m_s2[1] + sensor_rng->next_normal() * sc.accel_noise_m_s2,
                last_accel_body_[2] + sc.accel_bias_m_s2[2] + sensor_rng->next_normal() * sc.accel_noise_m_s2,
            };
            pkt.time_s = time_s;
            pkt.measurement_time_s = time_s;
            pkt.pos_enu_m = p_m;
            pkt.vel_enu_m_s = v_m;
            pkt.quat_wxyz = q_m;
            pkt.omega_body_rad_s = om_m;
            pkt.accel_body_m_s2 = acc_m;
            pkt.main_propellant_kg = main_prop_kg;
            pkt.rcs_propellant_kg = rcs_prop_kg;
            pkt.gear_extension = gear_extension;
            pkt.fin_deflection_rad = fin_deflection;
            pkt.fin_extension = fin_extension;
            pkt.gimbal_rad = gimbal;
            pkt.engine_throttle = engine_throttle;
            pkt.upper_attached = upper_attached;
            pkt.on_pad = on_pad;
            pkt.hold_down_clamped = hold_down_clamped_;
            pkt.touchdown_detected = res.has_touchdown_time;
            pkt.active_engines = active_engines;
            pkt.restarts_used = restarts_used;
            pkt.packet_dropped = false;
            last_pkt_ = pkt;
            has_last_pkt_ = true;
        }

        if (obs_count_ < obs_maxlen_) {
            obs_queue_[(obs_head_ + obs_count_) % obs_maxlen_] = pkt;
            ++obs_count_;
        } else {
            obs_queue_[obs_head_] = pkt;
            obs_head_ = (obs_head_ + 1) % obs_maxlen_;
        }
        abi::TelemetryPacket3DCpp delayed = obs_queue_[obs_head_];
        delayed.time_s = time_s;
        if (!vehicle.use_v60_core_physics) {
            delayed.upper_attached = upper_attached;
            delayed.on_pad = on_pad;
            delayed.hold_down_clamped = hold_down_clamped_;
            delayed.touchdown_detected = res.has_touchdown_time;
            delayed.active_engines = active_engines;
            delayed.restarts_used = restarts_used;
        }
        return delayed;
    }

    [[nodiscard]] abi::TelemetryPacket3DCpp build_telemetry_v2() {
        const auto& sc = plant_sensor_cfg;
        Vec3 p_com{}, v_com{}, om_unused{};
        Vec4 q{};
        body.get_com_state(p_com, v_com, q, om_unused);
        const Mat3 r_wb = coords::quat_to_rotmat(q);

        std::array<double, 7> ratios_7{};
        if (has_fault_model) {
            ratios_7 = last_chamber_ratios_7;
        } else {
            const double eng_thr =
                (active_engines > 0)
                    ? std::min(1.0, engine_throttle * (7.0 / static_cast<double>(active_engines)))
                    : 0.0;
            if (active_engines == 7) {
                ratios_7 = {eng_thr, eng_thr, eng_thr, eng_thr, eng_thr, eng_thr, eng_thr};
            } else if (active_engines == 3) {
                ratios_7 = {eng_thr, eng_thr, 0.0, 0.0, eng_thr, 0.0, 0.0};
            } else if (active_engines == 1) {
                ratios_7 = {eng_thr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            }
        }

        asds::DeckStateCpp deck_now{};
        asds::DeckDatalinkPacketCpp dl_pkt{};
        if (has_asds) {
            deck_now = current_deck_state(time_s);
            dl_pkt = asds_datalink.sample(deck_now);
        }

        const auto s_out = sensors_v2.sample_50hz(
            time_s,
            p_com,
            v_com,
            q,
            r_wb,
            body.current_mp.cg_station_m,
            last_ft_q_pa_,
            last_ft_heat_w_m2_,
            last_ft_thrust_n_,
            upper_attached,
            on_pad,
            body.pad_normal_enu,
            flags.sloped_pad,
            fin_deflection,
            main_prop_kg,
            ratios_7,
            timing.control_dt_s,
            has_asds,
            deck_now.pos_enu_m,
            deck_now.vel_enu_m_s,
            has_asds ? &deck_now.rot_wb : nullptr,
            flags.asds_deck_half_x_m,
            flags.asds_deck_half_y_m,
            vehicle.use_v50_full_thermo_tvc ? last_saha_blackout_ : false
        );
        if (sensors_v2.gps_blackout_active) {
            res.gps_blackout_total_s += timing.control_dt_s;
        }
        last_gps_blackout_ = sensors_v2.gps_blackout_active;
        if (s_out.has_gps_pos && s_out.has_gps_vel) {
            last_gps_pos_ = s_out.gps_pos_enu_m;
            last_gps_vel_ = s_out.gps_vel_enu_m_s;
        }

        // Under strict_fsw_isolation=true (Phase B), derive sensed throttle purely from chamber pressure!
        double sensed_throttle = engine_throttle;
        if (flags.strict_fsw_isolation) {
            double pc_sum = 0.0;
            for (double pc : s_out.chamber_pressure_ratio_7) pc_sum += pc;
            sensed_throttle = clamp_val(pc_sum / 7.0, 0.0, 1.0);
        }

        // v3.2.0 Causal TMR 3-String Gyro, Baro Altimeter & Plant-Only Sensor Fault Injection
        Vec3 om_out = s_out.omega_body_rad_s;
        Vec3 acc_out = s_out.accel_body_m_s2;
        bool has_tmr = false;
        Vec3 gyro_ch2{0.0, 0.0, 0.0};
        Vec3 gyro_ch3{0.0, 0.0, 0.0};
        bool baro_valid = false;
        double baro_alt = 0.0;
        bool rad_valid = s_out.radar_alt_valid;
        double rad_range = s_out.radar_range_m;
        double rad_rate = s_out.radar_range_rate_m_s;

        if (flags.any_v32_sensor_channels()) {
            has_tmr = true;
            const double sig_diff = deg2rad(0.03);
            gyro_ch2 = {
                om_out[0] + sig_diff * v32_next_normal(),
                om_out[1] + sig_diff * v32_next_normal(),
                om_out[2] + sig_diff * v32_next_normal(),
            };
            gyro_ch3 = {
                om_out[0] + sig_diff * v32_next_normal(),
                om_out[1] + sig_diff * v32_next_normal(),
                om_out[2] + sig_diff * v32_next_normal(),
            };
            if (flags.has_sensor_fault_gyro_ramp && time_s >= flags.sensor_fault_gyro_ramp_time_s) {
                const int ax = std::clamp(flags.sensor_fault_gyro_ramp_axis, 0, 2);
                const double ramp_rad_s =
                    deg2rad(flags.sensor_fault_gyro_ramp_deg_s2 *
                            (time_s - flags.sensor_fault_gyro_ramp_time_s));
                om_out[static_cast<std::size_t>(ax)] += ramp_rad_s;
            }
            if (flags.sensor_fault_pyro_imu_sat_enabled && res.has_separation_time) {
                const double dt_sep = time_s - res.separation_time_s;
                if (dt_sep >= -1e-9 && dt_sep <= 0.06) {
                    acc_out[2] = 140.0;
                    om_out[0] = 6.0;
                    gyro_ch2[0] = 6.0;
                    gyro_ch3[0] = 6.0;
                }
            }
            if (p_com[2] <= 30'000.0) {
                baro_valid = true;
                baro_alt = p_com[2] + 1.2 * v32_next_normal();
            }
            if (rad_valid) {
                if (flags.has_sensor_fault_radar_stuck &&
                    time_s >= flags.sensor_fault_radar_stuck_time_s) {
                    if (!radar_stuck_latched_) {
                        radar_stuck_latched_ = true;
                        radar_stuck_val_m_ = rad_range;
                    }
                    rad_range = radar_stuck_val_m_;
                    rad_rate = 0.0;
                }
                if (flags.has_sensor_fault_radar_bias &&
                    time_s >= flags.sensor_fault_radar_bias_time_s) {
                    rad_range += flags.sensor_fault_radar_bias_m;
                }
                if (flags.sensor_fault_plume_multipath_enabled && (!upper_attached) &&
                    (!res.has_touchdown_time) && engine_throttle > 0.05 && rad_range < 9.5) {
                    rad_range += 0.8 + 1.4 * std::abs(v32_next_normal());
                }
            }
        }

        const bool dropped =
            has_last_pkt_ && sc.dropout_rate > 0.0 && (sensor_rng->next_uniform() < sc.dropout_rate);
        abi::TelemetryPacket3DCpp pkt{};
        if (dropped) {
            pkt.time_s = time_s;
            pkt.measurement_time_s = last_pkt_.measurement_time_s;
            pkt.pos_enu_m = last_pkt_.pos_enu_m;
            pkt.vel_enu_m_s = last_pkt_.vel_enu_m_s;
            pkt.quat_wxyz = last_pkt_.quat_wxyz;
            pkt.omega_body_rad_s = om_out;
            pkt.accel_body_m_s2 = acc_out;
            pkt.main_propellant_kg = s_out.main_propellant_kg;
            pkt.rcs_propellant_kg = rcs_prop_kg;
            pkt.gear_extension = gear_extension;
            pkt.fin_deflection_rad = s_out.fin_deflection_rad;
            pkt.fin_extension = fin_extension;
            pkt.gimbal_rad = gimbal;
            pkt.engine_throttle = sensed_throttle;
            pkt.upper_attached = upper_attached;
            pkt.on_pad = on_pad;
            pkt.hold_down_clamped = hold_down_clamped_;
            pkt.touchdown_detected = res.has_touchdown_time;
            pkt.active_engines = active_engines;
            pkt.restarts_used = restarts_used;
            pkt.packet_dropped = true;
            pkt.gps_valid = false;
            pkt.has_gps_pos = false;
            pkt.has_gps_vel = false;
            pkt.attitude_valid = false;
            pkt.star_tracker_valid = false;
            pkt.has_star_tracker_quat = false;
            pkt.radar_alt_valid = false;
            pkt.radar_range_m = 0.0;
            pkt.has_chamber_p_7 = true;
            pkt.engine_chamber_pressure_ratio_7 = s_out.chamber_pressure_ratio_7;
            pkt.has_tmr_imu = has_tmr;
            pkt.gyro_ch2_body_rad_s = gyro_ch2;
            pkt.gyro_ch3_body_rad_s = gyro_ch3;
            pkt.baro_alt_valid = false;
            pkt.baro_alt_m = 0.0;
        } else {
            pkt.time_s = time_s;
            pkt.measurement_time_s = time_s;
            pkt.pos_enu_m = last_gps_pos_;
            pkt.vel_enu_m_s = last_gps_vel_;
            pkt.quat_wxyz = s_out.quat_wxyz;
            pkt.omega_body_rad_s = om_out;
            pkt.accel_body_m_s2 = acc_out;
            pkt.main_propellant_kg = s_out.main_propellant_kg;
            pkt.rcs_propellant_kg = rcs_prop_kg;
            pkt.gear_extension = gear_extension;
            pkt.fin_deflection_rad = s_out.fin_deflection_rad;
            pkt.fin_extension = fin_extension;
            pkt.gimbal_rad = gimbal;
            pkt.engine_throttle = sensed_throttle;
            pkt.upper_attached = upper_attached;
            pkt.on_pad = on_pad;
            pkt.hold_down_clamped = hold_down_clamped_;
            pkt.touchdown_detected = res.has_touchdown_time;
            pkt.active_engines = active_engines;
            pkt.restarts_used = restarts_used;
            pkt.packet_dropped = false;
            pkt.gps_valid = s_out.gps_valid;
            pkt.has_gps_pos = s_out.has_gps_pos;
            pkt.gps_pos_enu_m = s_out.gps_pos_enu_m;
            pkt.has_gps_vel = s_out.has_gps_vel;
            pkt.gps_vel_enu_m_s = s_out.gps_vel_enu_m_s;
            pkt.attitude_valid = s_out.attitude_valid;
            pkt.star_tracker_valid = s_out.star_tracker_valid;
            pkt.has_star_tracker_quat = s_out.has_star_tracker_quat;
            pkt.star_tracker_quat_wxyz = s_out.star_tracker_quat_wxyz;
            pkt.radar_alt_valid = rad_valid;
            pkt.radar_range_m = rad_range;
            pkt.radar_range_rate_m_s = rad_rate;
            pkt.has_chamber_p_7 = true;
            pkt.engine_chamber_pressure_ratio_7 = s_out.chamber_pressure_ratio_7;
            pkt.has_tmr_imu = has_tmr;
            pkt.gyro_ch2_body_rad_s = gyro_ch2;
            pkt.gyro_ch3_body_rad_s = gyro_ch3;
            pkt.baro_alt_valid = baro_valid;
            pkt.baro_alt_m = baro_alt;
            last_pkt_ = pkt;
            has_last_pkt_ = true;
        }

        if (obs_count_ < obs_maxlen_) {
            obs_queue_[(obs_head_ + obs_count_) % obs_maxlen_] = pkt;
            ++obs_count_;
        } else {
            obs_queue_[obs_head_] = pkt;
            obs_head_ = (obs_head_ + 1) % obs_maxlen_;
        }
        abi::TelemetryPacket3DCpp delayed = obs_queue_[obs_head_];
        delayed.time_s = time_s;
        if (!vehicle.use_v60_core_physics) {
            delayed.upper_attached = upper_attached;
            delayed.on_pad = on_pad;
            delayed.hold_down_clamped = hold_down_clamped_;
            delayed.touchdown_detected = res.has_touchdown_time;
            delayed.active_engines = active_engines;
            delayed.restarts_used = restarts_used;
        }
        if (has_asds) {
            delayed.deck_datalink_valid = dl_pkt.valid;
            delayed.deck_datalink_time_s = dl_pkt.time_s;
            delayed.deck_pos_enu_m = dl_pkt.pos_enu_m;
            delayed.deck_vel_enu_m_s = dl_pkt.vel_enu_m_s;
            delayed.deck_quat_wxyz = dl_pkt.quat_wxyz;
            delayed.deck_omega_world_rad_s = dl_pkt.omega_world_rad_s;
        }
        return delayed;
    }

    [[nodiscard]] sys::FeedRatesOut eval_feed_rates(
        double main_p, double dem_flow, double ax_proper
    ) const noexcept {
        const auto& fs = feed_settings;
        return sys::feed_rates(
            main_p,
            dem_flow,
            ax_proper,
            feed_state.buffer_kg,
            feed_state.acquisition,
            feed_state.tank_gas_kg,
            feed_state.bottle_gas_kg,
            fs.main_tank_volume_m3,
            fs.liquid_density_kg_m3,
            fs.buffer_capacity_kg,
            fs.maximum_flow_kg_s,
            fs.buffer_fill_time_s,
            fs.flow_emptying_time_s,
            fs.acquisition_time_s,
            fs.acquisition_loss_time_s,
            fs.settled_acceleration_m_s2,
            fs.regulated_pressure_pa,
            fs.minimum_pressure_pa,
            fs.bottle_volume_m3,
            fs.helium_total_mass_kg,
            vehicle.use_v50_full_thermo_tvc ? cryo_thermo_.ullage_temp_k : fs.gas_temperature_k,
            fs.helium_specific_gas_constant_j_kg_k,
            fs.regulator_time_s,
            fs.regulator_maximum_flow_kg_s,
            fs.regulator_head_pa
        );
    }

    [[nodiscard]] flex::FlexModalPropsOut compute_flex_props(double tot_m) const noexcept {
        const auto& v = vehicle;
        const auto& dtg = v.dual_tank_geom;
        const auto& fs = flex_settings;
        const double l_cur = upper_attached ? (v.body_length_m + v.upper_length_m) : v.body_length_m;
        flex_cache_.ensure(
            l_cur,
            v.body_length_m,
            v.nozzle_station_m,
            v.fin_station_m,
            v.rcs_station_m,
            fs.imu_station_m,
            v.engine_station_m
        );
        return flex::compute_flex_modal_properties(
            tot_m,
            main_prop_kg,
            rcs_prop_kg,
            gear_extension,
            upper_attached,
            v.body_length_m,
            v.upper_length_m,
            v.engine_mass_kg,
            v.engine_station_m,
            v.airframe_mass_kg,
            v.gear_mass_kg,
            v.gear_retracted_station_m,
            v.gear_deployed_station_m,
            v.fin_mass_kg,
            v.fin_station_m,
            v.rcs_station_m,
            v.upper_total_mass_kg,
            dtg.tank_inner_radius_m,
            dtg.lox_mass_fraction(),
            dtg.lox_density_kg_m3,
            dtg.ch4_density_kg_m3,
            dtg.lox_bottom_m,
            dtg.ch4_bottom_m,
            fs.freq_mode1_scale,
            fs.freq_mode2_scale,
            fs.damping_scale,
            fs.ascent_f1_full_hz,
            fs.ascent_f1_meco_hz,
            fs.ascent_f2_full_hz,
            fs.ascent_f2_meco_hz,
            fs.ascent_zeta1,
            fs.ascent_zeta2,
            fs.booster_f1_sep_hz,
            fs.booster_f1_empty_hz,
            fs.booster_f2_sep_hz,
            fs.booster_f2_empty_hz,
            fs.booster_zeta1,
            fs.booster_zeta2,
            v.use_v60_core_physics ? v.main_propellant_kg : 69'500.0,
            v.use_v60_core_physics ? (0.177 * v.main_propellant_kg) : 12'300.0,
            &flex_cache_
        );
    }

    void check_separation(double q_pa, double alpha_deg) {
        if (!upper_attached) return;
        if (q_pa > peak_ascent_q_) {
            peak_ascent_q_ = q_pa;
        } else if (peak_ascent_q_ > 10'000.0 && q_pa < 0.85 * peak_ascent_q_) {
            observed_max_q_passed_ = true;
        }

        Vec3 p_com{}, v_com{}, om_b{};
        Vec4 q_wxyz{};
        body.get_com_state(p_com, v_com, q_wxyz, om_b);
        const double spd = norm3(v_com);
        const bool eo_active = has_fault_model && fault_model.any_engine_failed();
        double sep_min_prop = vehicle.ascent_separation_min_main_propellant_kg;
        double sep_alt_tol = vehicle.ascent_separation_tolerance_m;
        if (mission_mode == abi::MissionModeId::DownrangeSplashdownAbort) {
            sep_min_prop = 3'500.0;
            sep_alt_tol = 24'000.0;
        } else if (eo_active) {
            sep_min_prop = std::min(sep_min_prop, 9'500.0);
            sep_alt_tol = 20'000.0;
        }

        const std::array<bool, 8> checks = {
            std::abs(p_com[2] - vehicle.ascent_separation_altitude_m) <= sep_alt_tol,
            spd >= timing.sep_min_speed_m_s,
            q_pa <= timing.sep_max_q_pa,
            rad2deg(norm3(om_b)) <= timing.sep_max_rate_deg_s,
            std::abs(alpha_deg) <= timing.sep_max_alpha_deg,
            main_prop_kg >= sep_min_prop,
            engine_throttle <= 0.01,
            observed_max_q_passed_,
        };
        bool all_ok = true;
        for (bool c : checks) {
            if (!c) all_ok = false;
        }
        if (!all_ok) {
            if (p_com[2] > vehicle.ascent_separation_altitude_m + sep_alt_tol) {
                outcome = "separation_gate_missed";
            }
            return;
        }

        const double tot_m = total_mass();
        const double u_m = vehicle.upper_total_mass_kg;
        const double b_m = tot_m - u_m;
        const auto mp_b = abi::mass_properties_3d(
            b_m,
            gear_extension,
            vehicle,
            false,
            airframe_mass_offset_kg,
            dist.inertia_scale,
            flags.use_v65_numerical_hardening ? dist.inertia_roll_scale : -1.0,
            flags.dual_tank_slosh,
            flags.dual_tank_slosh ? rcs_prop_kg : -1.0,
            nullptr,
            (vehicle.use_v60_core_physics && flags.dual_tank_slosh) ? m_lox_kg_ : -1.0,
            (vehicle.use_v60_core_physics && flags.dual_tank_slosh) ? m_ch4_kg_ : -1.0
        );
        const auto imp = separation_event_3d_cpp(
            p_com,
            v_com,
            q_wxyz,
            om_b,
            b_m,
            u_m,
            mp_b.cg_station_m,
            vehicle.upper_station_m,
            mp_b.inertia_diag_kg_m2,
            vehicle.upper_sep_rel_speed_m_s,
            flags.use_v70_global_env ? 24.0 : 20.0
        );

        upper_attached = false;
        res.has_separation_time = true;
        res.separation_time_s = time_s;
        if (vehicle.upper_plume_impingement_enabled) {
            init_stage2_plume_state_cpp(
                stage2_plume_state_,
                imp.upper_pos_enu_m,
                imp.upper_vel_enu_m_s,
                vehicle.upper_propellant_mass_kg
            );
        }
        if (flags.flex_body) {
            const auto& P = flex_settings.sep_proj_33_to_24;
            const Vec2 ex_n{P[0] * flex_eta_x[0] + P[1] * flex_eta_x[1], P[2] * flex_eta_x[0] + P[3] * flex_eta_x[1]};
            const Vec2 edx_n{P[0] * flex_etad_x[0] + P[1] * flex_etad_x[1], P[2] * flex_etad_x[0] + P[3] * flex_etad_x[1]};
            const Vec2 ey_n{P[0] * flex_eta_y[0] + P[1] * flex_eta_y[1], P[2] * flex_eta_y[0] + P[3] * flex_eta_y[1]};
            const Vec2 edy_n{P[0] * flex_etad_y[0] + P[1] * flex_etad_y[1], P[2] * flex_etad_y[0] + P[3] * flex_etad_y[1]};
            flex_eta_x = ex_n;
            flex_etad_x = edx_n;
            flex_eta_y = ey_n;
            flex_etad_y = edy_n;
            has_cached_flex_props = false;
            flex_cache_.invalidate();
        }
        last_mp_valid_ = false;
        if (flags.sloped_pad) {
            body.update_ground_surface(false, imp.booster_pos_enu_m[0], imp.booster_pos_enu_m[1]);
        }
        (void)body.update_mass_properties(
            b_m,
            gear_extension,
            false,
            airframe_mass_offset_kg,
            dist.inertia_scale,
            dist.inertia_roll_scale,
            flags.dual_tank_slosh,
            flags.dual_tank_slosh ? rcs_prop_kg : -1.0,
            0,  // struts_active = False
            (vehicle.use_v60_core_physics && flags.dual_tank_slosh) ? m_lox_kg_ : -1.0,
            (vehicle.use_v60_core_physics && flags.dual_tank_slosh) ? m_ch4_kg_ : -1.0
        );
        body.set_pose_from_com(
            imp.booster_pos_enu_m, imp.booster_vel_enu_m_s, q_wxyz, imp.booster_omega_body_rad_s, fin_deflection
        );
        if (orbit_cb != nullptr) {
            orbit_cb->on_separation(time_s, imp.upper_pos_enu_m, imp.upper_vel_enu_m_s);
        }
        res.separation_record.occurred = true;
        res.separation_record.time_s = time_s;
        res.separation_record.altitude_m = imp.booster_pos_enu_m[2];
        res.separation_record.speed_m_s = norm3(imp.booster_vel_enu_m_s);
        res.separation_record.main_propellant_kg = main_prop_kg;
        res.separation_record.linear_momentum_residual_kg_m_s = imp.linear_momentum_residual_kg_m_s;
        res.separation_record.pos_enu_m = imp.booster_pos_enu_m;
        res.separation_record.vel_enu_m_s = imp.booster_vel_enu_m_s;
        res.separation_record.checks = checks;
    }

    void record_first_contact() noexcept {
        Vec3 p_com{}, v_com{}, om_b{};
        Vec4 q{};
        body.get_com_state(p_com, v_com, q, om_b);
        const Mat3 r_wb = coords::quat_to_rotmat(q);
        const double cg = body.current_mp.cg_station_m;

        double foot_v_vert_max = 0.0;
        double foot_v_horiz_max = 0.0;
        bool feet_on_pad = true;
        for (const auto& [ux, uy] : abi::kLegUnitDirs) {
            const Vec3 r_f_b{ux * vehicle.gear_half_span_m, uy * vehicle.gear_half_span_m, vehicle.gear_foot_station_m - cg};
            const Vec3 p_f = p_com + mat3_vec(r_wb, r_f_b);
            const Vec3 v_f = v_com + mat3_vec(r_wb, cross3(om_b, r_f_b));
            foot_v_vert_max = std::max(foot_v_vert_max, std::max(0.0, -v_f[2]));
            foot_v_horiz_max = std::max(foot_v_horiz_max, std::hypot(v_f[0], v_f[1]));
            if (std::hypot(p_f[0], p_f[1]) > timing.pad_radius_gear_m) feet_on_pad = false;
        }

        const double pos_err = std::hypot(p_com[0], p_com[1]);
        const double tilt_deg = rad2deg(coords::tilt_angle_rad(q));
        const double rate_deg_s = rad2deg(norm3(om_b));

        double z_surf = 0.0;
        Vec3 n_surf{0.0, 0.0, 1.0};
        body.surface_height_and_normal(p_com[0], p_com[1], upper_attached, z_surf, n_surf);
        double v_pad_norm_max = 0.0;
        double v_pad_tan_max = 0.0;
        for (const auto& [ux, uy] : abi::kLegUnitDirs) {
            const Vec3 r_f_b{ux * vehicle.gear_half_span_m, uy * vehicle.gear_half_span_m, vehicle.gear_foot_station_m - cg};
            const Vec3 v_f = v_com + mat3_vec(r_wb, cross3(om_b, r_f_b));
            const double vdotn = v3_dot(v_f, n_surf);
            const double vn = -vdotn;
            const Vec3 v_tan{v_f[0] - vdotn * n_surf[0], v_f[1] - vdotn * n_surf[1], v_f[2] - vdotn * n_surf[2]};
            v_pad_norm_max = std::max(v_pad_norm_max, std::max(0.0, vn));
            v_pad_tan_max = std::max(v_pad_tan_max, norm3(v_tan));
        }
        const double zb_dot_n = r_wb[2] * n_surf[0] + r_wb[5] * n_surf[1] + r_wb[8] * n_surf[2];
        const double tilt_pad_deg = rad2deg(std::acos(clamp_val(zb_dot_n, -1.0, 1.0)));

        auto& fc = res.first_contact_record;
        fc.occurred = true;
        fc.time_s = time_s;
        fc.pos_xy_m = {p_com[0], p_com[1]};
        fc.position_error_m = pos_err;
        fc.vertical_foot_speed_m_s = foot_v_vert_max;
        fc.horizontal_foot_speed_m_s = foot_v_horiz_max;
        fc.pad_normal_speed_m_s = v_pad_norm_max;
        fc.pad_tangent_speed_m_s = v_pad_tan_max;
        fc.tilt_deg = tilt_deg;
        fc.tilt_pad_deg = tilt_pad_deg;
        fc.contact_rate_deg_s = rate_deg_s;

        if (mission_mode == abi::MissionModeId::Asds && has_asds) {
            const asds::DeckStateCpp deck = current_deck_state(time_s);
            res.asds_touchdown_deck_tilt_deg = deck.tilt_deg;
            res.asds_touchdown_heave_m = deck.heave_m;
            res.asds_touchdown_heave_vel_m_s = deck.vel_enu_m_s[2];
            const Vec3 dp_com = p_com - deck.pos_enu_m;
            const Vec3 dp_loc = mat3_t_vec(deck.rot_wb, dp_com);
            const double rel_pos_err = std::hypot(dp_loc[0], dp_loc[1]);
            const double hx_guard = flags.asds_deck_half_x_m - 1.5;
            const double hy_guard = flags.asds_deck_half_y_m - 1.5;
            bool deck_feet_ok = true;
            double v_dn_max = 0.0;
            double v_dt_max = 0.0;
            for (const auto& [ux, uy] : abi::kLegUnitDirs) {
                const Vec3 r_f_b{
                    ux * vehicle.gear_half_span_m,
                    uy * vehicle.gear_half_span_m,
                    vehicle.gear_foot_station_m - cg,
                };
                const Vec3 p_f = p_com + mat3_vec(r_wb, r_f_b);
                const Vec3 v_f = v_com + mat3_vec(r_wb, cross3(om_b, r_f_b));
                const Vec3 v_df = deck.vel_enu_m_s + cross3(deck.omega_world_rad_s, p_f - deck.pos_enu_m);
                const Vec3 v_rel = v_f - v_df;
                const double vd = v3_dot(v_rel, deck.normal_enu);
                const double vn = -vd;
                const Vec3 vt_v = v_rel - deck.normal_enu * vd;
                v_dn_max = std::max(v_dn_max, std::max(0.0, vn));
                v_dt_max = std::max(v_dt_max, norm3(vt_v));
                const Vec3 fp_loc = mat3_t_vec(deck.rot_wb, p_f - deck.pos_enu_m);
                if (std::abs(fp_loc[0]) > hx_guard || std::abs(fp_loc[1]) > hy_guard) {
                    deck_feet_ok = false;
                }
            }
            const double zb_dn =
                r_wb[2] * deck.normal_enu[0] + r_wb[5] * deck.normal_enu[1] + r_wb[8] * deck.normal_enu[2];
            const double rel_tilt_deg = rad2deg(std::acos(clamp_val(zb_dn, -1.0, 1.0)));
            const Vec3 om_rel_b = om_b - mat3_t_vec(r_wb, deck.omega_world_rad_s);
            const double rel_rate_deg_s = rad2deg(norm3(om_rel_b));

            fc.position_error_m = rel_pos_err;
            fc.vertical_foot_speed_m_s = v_dn_max;
            fc.horizontal_foot_speed_m_s = v_dt_max;
            fc.pad_normal_speed_m_s = v_dn_max;
            fc.pad_tangent_speed_m_s = v_dt_max;
            fc.tilt_deg = rel_tilt_deg;
            fc.tilt_pad_deg = rel_tilt_deg;
            fc.contact_rate_deg_s = rel_rate_deg_s;
            fc.is_abort_criteria = false;
            fc.criteria = {
                rel_pos_err <= timing.max_position_error_m,
                v_dn_max <= timing.max_vertical_foot_speed_m_s,
                v_dt_max <= timing.max_horizontal_contact_speed_m_s,
                rel_tilt_deg <= timing.max_contact_tilt_deg,
                rel_rate_deg_s <= timing.max_contact_rate_deg_s,
                main_prop_kg > 0.0,
                rcs_prop_kg >= 0.0,
                gear_extension >= 0.99,
                deck_feet_ok && (!last_contact_.ocean_ground_contact),
            };
        } else if (mission_mode == abi::MissionModeId::DownrangeSplashdownAbort) {
            fc.is_abort_criteria = true;
            fc.criteria = {
                true,  // unused pos
                foot_v_vert_max <= timing.max_vertical_foot_speed_m_s,
                foot_v_horiz_max <= 0.8,
                tilt_deg <= 5.0,
                rate_deg_s <= 2.0,
                main_prop_kg > 0.0,
                rcs_prop_kg >= 0.0,
                gear_extension >= 0.99,
                true,  // unused feet_on_pad
            };
        } else {
            fc.is_abort_criteria = false;
            fc.criteria = {
                pos_err <= timing.max_position_error_m,
                foot_v_vert_max <= timing.max_vertical_foot_speed_m_s,
                foot_v_horiz_max <= timing.max_horizontal_contact_speed_m_s,
                tilt_deg <= timing.max_contact_tilt_deg,
                rate_deg_s <= timing.max_contact_rate_deg_s,
                main_prop_kg > 0.0,
                rcs_prop_kg >= 0.0,
                gear_extension >= 0.99,
                feet_on_pad,
            };
        }
    }

    void step_plant(const abi::ActuatorCommand3DCpp& command, double duration_s) {
        if (outcome != "running") return;

        // Action delay queue
        if (act_count_ < act_maxlen_) {
            act_queue_[(act_head_ + act_count_) % act_maxlen_] = command;
            ++act_count_;
        } else {
            act_queue_[act_head_] = command;
            act_head_ = (act_head_ + 1) % act_maxlen_;
        }
        const abi::ActuatorCommand3DCpp cmd_base = act_queue_[act_head_];
        abi::ActuatorCommand3DCpp cmd = cmd_base;
        phase = cmd.phase;
        if (cmd.mission_mode == abi::MissionModeId::DownrangeSplashdownAbort) {
            mission_mode = abi::MissionModeId::DownrangeSplashdownAbort;
        } else if (cmd.mission_mode == abi::MissionModeId::Asds &&
                   mission_mode != abi::MissionModeId::DownrangeSplashdownAbort) {
            mission_mode = abi::MissionModeId::Asds;
        }
        fdir_state = cmd.fdir_state;

        // v3.2.0 Launchpad Hold-Down Clamps & Pad Abort Gate
        if (hold_down_clamped_) {
            if (cmd.pad_abort_commanded) {
                res.pad_abort_triggered = true;
            } else if (cmd.release_hold_down) {
                hold_down_clamped_ = false;
            }
        }

        double req_thr = vehicle.quantize_throttle(cmd.throttle_cmd, cmd.active_engines);
        int cmd_engines = 0;
        if (res.has_touchdown_time || res.pad_abort_triggered) {
            req_thr = 0.0;
            cmd_engines = 0;
        } else {
            cmd_engines = (req_thr > 0.0) ? cmd.active_engines : 0;
        }

        if (req_thr > 0.0 && main_prop_kg > 0.0) {
            if (!engine_lit_before_) {
                engine_lit_before_ = true;
                active_engines = cmd_engines;
            } else if (active_engines == 0) {
                if (!ignition_requested_ && restarts_used < timing.max_restarts) {
                    const auto fr_chk = eval_feed_rates(main_prop_kg, 0.0, 0.0);
                    if (feed_state.buffer_kg >= timing.ign_min_buffer_kg &&
                        fr_chk.tank_pressure_pa >= timing.ign_min_pressure_pa) {
                        ignition_requested_ = true;
                        ignition_ready_s_ = time_s + timing.ign_delay_s;
                    }
                }
                if (ignition_requested_ && time_s >= ignition_ready_s_ - 1e-9) {
                    ++restarts_used;
                    if (vehicle.use_v50_full_thermo_tvc && (!flags.use_v65_thermo_prop)) {
                        const double bleed_kg = std::min(14.0, std::max(0.0, main_prop_kg - 10.0));
                        main_prop_kg -= bleed_kg;
                        if (vehicle.use_v60_core_physics && flags.dual_tank_slosh) {
                            const double dm_l =
                                std::min(m_lox_kg_, bleed_kg * vehicle.dual_tank_geom.lox_mass_fraction());
                            const double dm_c = std::min(m_ch4_kg_, std::max(0.0, bleed_kg - dm_l));
                            m_lox_kg_ = std::max(0.0, m_lox_kg_ - dm_l);
                            m_ch4_kg_ = std::max(0.0, m_ch4_kg_ - dm_c);
                            main_prop_kg = m_lox_kg_ + m_ch4_kg_;
                        }
                        res.total_chilldown_bleed_kg += bleed_kg;
                        feed_state.buffer_kg = std::min(feed_state.buffer_kg, main_prop_kg);
                    }
                    active_engines = cmd_engines;
                    ignition_requested_ = false;
                    ignition_ready_s_ = std::numeric_limits<double>::infinity();
                } else {
                    req_thr = 0.0;
                }
            } else {
                active_engines = cmd_engines;
            }
        } else {
            active_engines = 0;
            ignition_requested_ = false;
            ignition_ready_s_ = std::numeric_limits<double>::infinity();
            req_thr = 0.0;
        }

        Vec3 p_c0{}, v_u0{}, om_u0{};
        Vec4 q_u0{};
        body.get_com_state(p_c0, v_u0, q_u0, om_u0);
        const double z_zone_off =
            flags.asds_enabled
                ? (flags.asds_deck_mean_z_m + 5.0)
                : (flags.chopstick_catch_enabled ? (flags.chopstick_rail_height_m + 10.0) : 0.0);
        const bool in_contact_zone = (!upper_attached) && (p_c0[2] < 35.0 + z_zone_off);
        const double gear_strut_thr = vehicle.use_v43_hoverslam_sep ? 0.999 : 0.85;
        const bool struts_on =
            (!upper_attached) && (gear_extension >= gear_strut_thr) && (p_c0[2] < 45.0 + z_zone_off);
        const bool block2_gear_on =
            (flags.use_crush_core_gear || flags.use_hydraulic_lockout) && struts_on;
        double sub_dt =
            (in_contact_zone || block2_gear_on) ? timing.contact_dt_s : timing.integration_dt_s;
        if (flags.use_3rate_avionics && sub_dt > 0.005) {
            // v8.2 T2.4: 5 ms plant sub-step (4x per 20 ms): exact 200 Hz inner loop (zero jitter)
            // + exact {2,3,2,3} = 10x 500 Hz IMU/flex accumulator
            sub_dt = 0.005;
        }
        const int n_sub = std::max(1, static_cast<int>(std::llround(duration_s / sub_dt)));
        const double dt = duration_s / static_cast<double>(n_sub);
        if (flags.use_v65_numerical_hardening) {
            body.set_contact_solver_guard(in_contact_zone && block2_gear_on, dt);
        }
        // v8.2 T1.4 + T2.1A: Pure 6-DOF MuJoCo free-flight mjModel above 100 m with gear stowed
        // (gated on use_3rate_avionics so legacy v1-v6.0 regression tests stay bit-exact)
        const bool use_ff =
            flags.use_3rate_avionics && (!on_pad) && (!in_contact_zone) && (p_c0[2] > 100.0) &&
            (gear_extension <= 0.0) && (!struts_on) && (!flags.chopstick_catch_enabled);
        body.set_freeflight_mode(use_ff);
        body.set_contact_enabled(
            on_pad || in_contact_zone || (p_c0[2] <= 100.0) || flags.chopstick_catch_enabled
        );

        abi::MassProperties3DCpp mp = body.current_mp;
        if (vehicle.use_v60_core_physics ||
            time_s >= last_mass_update_s_ + 0.10 - 1e-9 || struts_on != last_struts_on_ ||
            (gear_extension > 0.0 && gear_extension < 1.0)) {
            const double cur_tot_m = total_mass();
            const double cur_rcs_arg = flags.dual_tank_slosh ? rcs_prop_kg : -1.0;
            const double cur_lox_arg =
                (vehicle.use_v60_core_physics && flags.dual_tank_slosh) ? m_lox_kg_ : -1.0;
            const double cur_ch4_arg =
                (vehicle.use_v60_core_physics && flags.dual_tank_slosh) ? m_ch4_kg_ : -1.0;
            const bool mp_dirty =
                (!last_mp_valid_) || struts_on || (cur_tot_m != last_mp_total_mass_) ||
                (gear_extension != last_mp_gear_ext_) || (upper_attached != last_mp_upper_) ||
                (struts_on != last_mp_struts_) || (cur_rcs_arg != last_mp_rcs_) ||
                (cur_lox_arg != last_mp_lox_) || (cur_ch4_arg != last_mp_ch4_);
            if (mp_dirty) {
                mp = body.update_mass_properties(
                    cur_tot_m,
                    gear_extension,
                    upper_attached,
                    airframe_mass_offset_kg,
                    dist.inertia_scale,
                    dist.inertia_roll_scale,
                    flags.dual_tank_slosh,
                    cur_rcs_arg,
                    struts_on ? 1 : 0,
                    cur_lox_arg,
                    cur_ch4_arg
                );
                last_mp_valid_ = true;
                last_mp_total_mass_ = cur_tot_m;
                last_mp_gear_ext_ = gear_extension;
                last_mp_upper_ = upper_attached;
                last_mp_struts_ = struts_on;
                last_mp_rcs_ = cur_rcs_arg;
                last_mp_lox_ = cur_lox_arg;
                last_mp_ch4_ = cur_ch4_arg;
                last_mass_update_s_ = time_s;
                last_struts_on_ = struts_on;
                if (flags.flex_body) {
                    cached_flex_props = compute_flex_props(cur_tot_m);
                    has_cached_flex_props = true;
                }
            }
        }

        const double f_rate = deg2rad(vehicle.fin_deflection_rate_deg_s);
        const double f_tau = vehicle.fin_actuator_tau_s;
        const double f_lim = deg2rad(vehicle.fin_deflection_limit_deg);
        const double g_rate = deg2rad(vehicle.gimbal_rate_deg_s);
        const double g_tau = vehicle.gimbal_tau_s;
        const double g_lim = deg2rad(vehicle.gimbal_limit_deg);
        const double a_gim = 1.0 - std::exp(-dt / g_tau);
        const double a_eng = 1.0 - std::exp(-dt / engine_tau_s);
        const double a_fin = 1.0 - std::exp(-dt / f_tau);

        bool has_last_ft = false;
        forces::ForcesTorquesOut last_ft{};
        const bool pv2_any = flags.any_physics_v2();
        double inner_acc_s = 0.0;
        double imu_flex_acc_s = 0.0;
        bool cummins_stepped_tick = false;

        for (int sub_i = 0; sub_i < n_sub; ++sub_i) {
            int n_500hz = 1;
            int n_flex_override = 0;
            if (flags.use_3rate_avionics) {
                imu_flex_acc_s += dt;
                n_500hz =
                    std::max(1, static_cast<int>(std::floor((imu_flex_acc_s + 1e-9) / 0.002)));
                imu_flex_acc_s -= 0.002 * static_cast<double>(n_500hz);
                n_flex_override = n_500hz;
            } else {
                n_500hz = std::max(1, static_cast<int>(std::llround(dt / 0.002)));
            }
            // B14: 200 Hz inner attitude loop sub-tick using strictly causal IMU angular rate
            if (flags.use_3rate_avionics && ctrl != nullptr && sub_i > 0) {
                inner_acc_s += dt;
                if (inner_acc_s >= 0.005 - 1e-9) {
                    inner_acc_s -= 0.005;
                    Vec3 om_imu_200{};
                    if (has_sensors_v2) {
                        om_imu_200 = sensors_v2.imu_filter_.last_gyro();
                    } else {
                        Vec3 pc_tmp{}, vc_tmp{};
                        Vec4 qc_tmp{};
                        body.get_com_state(pc_tmp, vc_tmp, qc_tmp, om_imu_200);
                    }
                    const Vec4* fin_res_200 =
                        ctrl->gnc_v2.use_v100_200hz_sprt_fdir ? &fin_deflection : nullptr;
                    const std::uint64_t t_in0 = fsw::rt::monotonic_ns();
                    ctrl->step_inner_attitude_200hz(om_imu_200, 0.005, cmd, fin_res_200);
                    const double in_ms = fsw::rt::elapsed_ms(t_in0, fsw::rt::monotonic_ns());
                    ++rt_fsw_inner_calls_;
                    rt_fsw_inner_total_ms_ += in_ms;
                    if (in_ms > rt_fsw_inner_max_ms_) rt_fsw_inner_max_ms_ = in_ms;
                    const int ibin = std::clamp(static_cast<int>(in_ms * 20.0), 0, 31);
                    ++rt_fsw_inner_hist_50us_[static_cast<std::size_t>(ibin)];
                }
            }
            // 1. Actuator dynamics
            for (std::size_t i = 0; i < 2; ++i) {
                const double dg = cmd.gimbal_rad[i] - gimbal[i];
                const double step_g = clamp_val(dg * a_gim, -g_rate * dt, g_rate * dt);
                gimbal[i] = clamp_val(gimbal[i] + step_g, -g_lim, g_lim);
            }
            const double g_mag = std::hypot(gimbal[0], gimbal[1]);
            if (g_mag > g_lim && g_mag > 1e-12) {
                gimbal[0] *= g_lim / g_mag;
                gimbal[1] *= g_lim / g_mag;
            }

            if (has_fault_model) {
                fault_model.apply_fin_jam_dynamics(
                    time_s, dt, phase, fin_deflection, cmd.fin_deflection_rad,
                    f_rate, f_tau, f_lim, last_ft_q_pa_
                );
            } else {
                engine_throttle += (req_thr - engine_throttle) * a_eng;
                if (main_prop_kg <= 0.0 || res.has_touchdown_time) engine_throttle = 0.0;
                for (std::size_t i = 0; i < 4; ++i) {
                    const double df = cmd.fin_deflection_rad[i] - fin_deflection[i];
                    const double step_f = clamp_val(df * a_fin, -f_rate * dt, f_rate * dt);
                    fin_deflection[i] = clamp_val(fin_deflection[i] + step_f, -f_lim, f_lim);
                }
            }

            if (cmd.deploy_fins && !upper_attached) {
                fin_extension = std::min(1.0, fin_extension + dt / vehicle.fin_deployment_time_s);
            } else if (!cmd.deploy_fins && fin_extension > 0.0) {
                fin_extension = std::max(0.0, fin_extension - dt / vehicle.fin_retraction_time_s);
            }
            if (cmd.deploy_gear && !upper_attached && !flags.gear_deploy_fail) {
                gear_extension = std::min(1.0, gear_extension + dt / vehicle.gear_deployment_time_s);
            }
            body.sync_kinematic_fins(fin_deflection);

            // 2. Forces, slosh, flex, Dryden, SRP, GE
            Vec3 p_com{}, v_com{}, om_b{};
            Vec4 q_wxyz{};
            body.get_com_state(p_com, v_com, q_wxyz, om_b);
            const Mat3 r_wb = coords::quat_to_rotmat(q_wxyz);
            const double tot_m = total_mass();
            if (flags.sloped_pad) {
                body.update_ground_surface(upper_attached, p_com[0], p_com[1]);
            }
            const Vec3 atm_cur = plant_atmo->at(p_com[2]);
            const double t_k_cur = atm_cur[0], p_pa = atm_cur[1], rho_cur = atm_cur[2];

            Vec3 b_off{};
            if (flags.dual_tank_slosh) {
                b_off = slosh::dual_slosh_body_offset_3d(
                    tot_m, main_prop_kg, dual_lox_state[0], dual_lox_state[1],
                    dual_ch4_state[0], dual_ch4_state[1], dual_slosh_params
                );
            } else {
                b_off = slosh::slosh_body_offset_3d(
                    tot_m, main_prop_kg, slosh_v1_state[0], slosh_v1_state[1],
                    slosh_v1_settings.modal_mass_fraction, slosh_v1_settings.pendulum_length_m
                );
            }

            Vec3 cluster_asym_tau{0.0, 0.0, 0.0};
            Vec3 cluster_side_f_b{0.0, 0.0, 0.0};
            Vec3 cluster_side_tau{0.0, 0.0, 0.0};
            if (has_fault_model) {
                const auto cl_out = fault_model.step_cluster(
                    time_s, dt, phase, req_thr, active_engines,
                    cmd.has_engine_mask_7, cmd.engine_mask_7,
                    cmd.has_engine_throttles_7, cmd.engine_throttles_7,
                    engine_tau_s, p_pa, mp.cg_station_m, gimbal,
                    dist.thrust_scale, 1.0, main_prop_kg, res.has_touchdown_time, b_off,
                    flags.use_v65_thermo_prop
                );
                engine_throttle = cl_out.total_throttle_equiv;
                last_engine_throttles_7 = cl_out.engine_throttles_7;
                last_chamber_ratios_7 = cl_out.chamber_pressure_ratios_7;
                cluster_asym_tau = cl_out.asymmetric_torque_body_nm;
                cluster_side_f_b = cl_out.side_load_force_body_n;
                cluster_side_tau = cl_out.side_load_torque_body_nm;
            }

            const double dem_flow =
                engine_throttle > 0.0
                    ? engine_throttle * vehicle.sea_level_thrust_n * dist.thrust_scale /
                          (vehicle.sea_level_isp_s * kG0)
                    : 0.0;
            const double ax_proper = last_accel_body_[2];
            const auto fr = eval_feed_rates(main_prop_kg, dem_flow, ax_proper);
            if (!fr.inventory_valid) res.feed_inventory_ok = false;
            const double delivered_ratio =
                (dem_flow > 1e-6) ? (fr.delivered_flow_kg_s / dem_flow) : 1.0;
            if (has_fault_model && delivered_ratio < 1.0) {
                cluster_asym_tau = cluster_asym_tau * delivered_ratio;
                for (double& cr : last_chamber_ratios_7) cr *= delivered_ratio;
            }

            const double td_rcs_lim_s =
                (has_asds && cmd.mission_mode == abi::MissionModeId::Asds) ? 4.75 : 3.5;
            const bool td_rcs_ok =
                pv2_any && res.has_touchdown_time && ((time_s - res.touchdown_time_s) <= td_rcs_lim_s);
            Vec3 rcs_cmd =
                (rcs_prop_kg > 0.0 && (!res.has_touchdown_time || td_rcs_ok))
                    ? cmd.rcs_torque_nm
                    : Vec3{0.0, 0.0, 0.0};
            if (vehicle.use_v50_full_thermo_tvc) {
                rcs_cmd = rcs_pwm_.step(
                    dt,
                    rcs_cmd,
                    sub_i,
                    n_sub,
                    rcs_prop_kg,
                    phase == abi::PhaseId::LandingBurn
                );
            }
            last_applied_rcs_nm_ = rcs_cmd;

            const Vec3 w_base_cur = plant_wind->at(p_com[2], time_s);
            Vec3 extra_wind{0.0, 0.0, 0.0};
            if (flags.use_v70_global_env) {
                const Vec3 w_sp = plant_wind->at_spatial(p_com, time_s);
                extra_wind = w_sp - w_base_cur;
                if (has_dryden) {
                    const Vec3 v_rel0 = v_com - w_sp;
                    extra_wind = extra_wind + dryden.step(p_com[2], norm3(v_rel0), dt, &v_rel0);
                }
            } else if (has_dryden) {
                const double v_air0 = norm3(v_com - w_base_cur);
                extra_wind = dryden.step(p_com[2], v_air0, dt);
            }
            const Vec3 w_tot_cur = w_base_cur + extra_wind;

            double srp_drag_mult = 1.0;
            double srp_cp_shift = 0.0;
            Vec3 srp_buffet_tau{0.0, 0.0, 0.0};
            if (flags.srp_interference && (!upper_attached) && engine_throttle > 1e-6) {
                const Vec3 v_rel_s = v_com - w_tot_cur;
                const double spd_s = norm3(v_rel_s);
                if (spd_s > 1.0) {
                    const double q_s = 0.5 * rho_cur * spd_s * spd_s;
                    const double mach_s = spd_s / std::sqrt(1.4 * kRAir * t_k_cur);
                    const double vz_b_s =
                        r_wb[2] * v_rel_s[0] + r_wb[5] * v_rel_s[1] + r_wb[8] * v_rel_s[2];
                    double t_est_s = 0.0;
                    if (vehicle.use_v60_core_physics) {
                        const int n_act_s = std::clamp(active_engines > 0 ? active_engines : 7, 1, 7);
                        const double th_per_s = clamp_val(
                            engine_throttle * (7.0 / static_cast<double>(n_act_s)), 0.0, 1.2
                        );
                        t_est_s = static_cast<double>(n_act_s) *
                                  forces::compute_single_engine_thrust_v60(
                                      th_per_s,
                                      p_pa,
                                      vehicle.sea_level_thrust_n,
                                      vehicle.nozzle_exit_area_m2,
                                      vehicle.sea_level_isp_s,
                                      dist.thrust_scale,
                                      1.0
                                  )
                                      .thrust_n;
                    } else {
                        t_est_s = engine_throttle *
                                  (vehicle.sea_level_thrust_n +
                                   vehicle.nozzle_exit_area_m2 * (101'325.0 - p_pa)) *
                                  dist.thrust_scale;
                    }
                    const Vec2 v_air_xy_s{
                        r_wb[0] * v_rel_s[0] + r_wb[3] * v_rel_s[1] + r_wb[6] * v_rel_s[2],
                        r_wb[1] * v_rel_s[0] + r_wb[4] * v_rel_s[1] + r_wb[7] * v_rel_s[2],
                    };
                    const auto srp_eff = compute_srp_effects_cpp(
                        mach_s, vz_b_s, t_est_s * delivered_ratio, q_s,
                        vehicle.body_radius_m, dt, upper_attached, srp_settings,
                        has_srp_buffet ? &srp_buffet : nullptr,
                        v_air_xy_s, active_engines
                    );
                    srp_drag_mult = srp_eff.drag_multiplier;
                    srp_cp_shift = srp_eff.delta_z_cp_m;
                    srp_buffet_tau = srp_eff.buffet_torque_body_nm;
                    if (srp_eff.spm_mode) res.srp_spm_active = true;
                    res.peak_srp_drag_reduction =
                        std::max(res.peak_srp_drag_reduction, 1.0 - srp_drag_mult);
                }
            }

            double ullage_thr_now = 0.0;
            double ullage_thrust_mult = 1.0;
            double ullage_flow_kg_s = 0.0;
            if (flags.ullage_enabled) {
                if ((!upper_attached) && (!res.has_touchdown_time) && rcs_prop_kg > 0.0) {
                    ullage_thr_now = clamp_val(cmd.ullage_thrust_n, 0.0, 5'000.0);
                }
                const double a_settle_in =
                    std::max(last_accel_body_[2], ullage_thr_now / std::max(tot_m, 1.0));
                const auto u_out = ullage_state_.step(
                    dt, a_settle_in, engine_throttle, last_ft_q_pa_, on_pad, ullage_thr_now
                );
                ullage_thrust_mult = u_out.thrust_mult;
                if (ullage_thr_now > 0.0) {
                    ullage_flow_kg_s = ullage_thr_now / (vehicle.rcs_isp_s * kG0);
                }
            }

            double transonic_cp_shift = 0.0;
            Vec3 transonic_buffet_tau{0.0, 0.0, 0.0};
            if (flags.transonic_cp_jump_enabled && (!on_pad)) {
                const Vec3 v_rel_tr = v_com - w_tot_cur;
                const double spd_tr = norm3(v_rel_tr);
                if (spd_tr > 1.0) {
                    const double q_tr = 0.5 * rho_cur * spd_tr * spd_tr;
                    const double mach_tr = spd_tr / std::sqrt(1.4 * kRAir * t_k_cur);
                    transonic_cp_shift = v32::compute_transonic_cp_shift_m(
                        mach_tr, flags.transonic_cp_shift_m, upper_attached
                    );
                    transonic_buffet_tau = v32::compute_transonic_buffet_torque_nm(
                        mach_tr,
                        q_tr,
                        vehicle.body_radius_m,
                        vehicle.body_length_m,
                        time_s,
                        flags.transonic_cp_shift_m
                    );
                }
            }

            const double pu_mult =
                (vehicle.use_v60_core_physics && flags.dual_tank_slosh)
                    ? (single_prop_dryout_ ? 0.0 : pu_cstar_eff_)
                    : 1.0;
            const double delivered_ratio_eff = delivered_ratio * ullage_thrust_mult * pu_mult;
            const auto ft = forces::compute_forces_and_torques_3d_precomp(
                atm_cur,
                w_base_cur,
                r_wb,
                v_com,
                om_b,
                mp.cg_station_m,
                engine_throttle,
                gimbal,
                rcs_cmd,
                fin_deflection,
                fin_extension,
                force_params,
                upper_attached,
                dist.thrust_scale,
                dist.drag_scale,
                delivered_ratio_eff,
                b_off,
                srp_drag_mult,
                srp_cp_shift + transonic_cp_shift,
                extra_wind,
                active_engines
            );
            last_ft = ft;
            has_last_ft = true;
            last_ft_q_pa_ = ft.dynamic_pressure_pa;
            last_ft_heat_w_m2_ = ft.heat_flux_w_m2;
            last_ft_thrust_n_ = ft.thrust_n;

            Vec3 tau_b =
                ft.torque_body_nm + cluster_asym_tau + cluster_side_tau + srp_buffet_tau +
                transonic_buffet_tau;
            if (dist.roll_disturbance_torque_nm != 0.0 &&
                time_s >= dist.roll_disturbance_start_s &&
                time_s <= dist.roll_disturbance_start_s + dist.roll_disturbance_duration_s) {
                const double t_in = time_s - dist.roll_disturbance_start_s;
                const double t_left = dist.roll_disturbance_duration_s - t_in;
                const double u_env = clamp_val(std::min(t_in, t_left) / 0.5, 0.0, 1.0);
                tau_b[2] += dist.roll_disturbance_torque_nm * (u_env * u_env * (3.0 - 2.0 * u_env));
            }

            Vec3 f_w_ext = ft.force_world_n;
            Vec3 iop_f_b{0.0, 0.0, 0.0};
            Vec3 iop_tau_b{0.0, 0.0, 0.0};
            Vec3 sum_f_b{0.0, 0.0, 0.0};
            Vec3 sum_tau_b{0.0, 0.0, 0.0};
            double h_noz_cur = 100.0;
            double rho_ratio_ge = 1.0;
            if (vehicle.use_v50_full_thermo_tvc) {
                double z_surf_ge = 0.0;
                if (has_asds && (!upper_attached) && p_com[2] < 40.0 + z_zone_off) {
                    z_surf_ge = current_deck_state(time_s).pos_enu_m[2];
                }
                h_noz_cur =
                    std::max(0.0, p_com[2] - z_surf_ge - (mp.cg_station_m - vehicle.nozzle_station_m));
                rho_ratio_ge = v32::compute_ground_hotgas_density_ratio(
                    h_noz_cur, engine_throttle, t_k_cur, upper_attached
                );
                if (rho_ratio_ge < res.min_ground_rho_ratio) {
                    res.min_ground_rho_ratio = rho_ratio_ge;
                }
                if (rho_ratio_ge < 1.0 - 1e-9) {
                    f_w_ext = f_w_ext + ft.aero_force_world_n * (rho_ratio_ge - 1.0);
                }
                if (upper_attached && (!hold_down_clamped_) && has_plant_liftoff_time_) {
                    const auto iop_o = v32::compute_liftoff_iop_3d(
                        time_s - plant_liftoff_time_s_,
                        std::max(0.0, p_com[2] - mp.cg_station_m),
                        engine_throttle,
                        mp.cg_station_m,
                        vehicle.nozzle_station_m,
                        r_wb,
                        upper_attached,
                        hold_down_clamped_
                    );
                    if (iop_o.mag_n > 0.0) {
                        f_w_ext = f_w_ext + iop_o.force_world_n;
                        tau_b = tau_b + iop_o.torque_body_nm;
                        iop_f_b = mat3_t_vec(r_wb, iop_o.force_world_n);
                        iop_tau_b = iop_o.torque_body_nm;
                        if (iop_o.mag_n > res.peak_iop_force_n) {
                            res.peak_iop_force_n = iop_o.mag_n;
                        }
                    }
                }
                const auto sum_o = v32::compute_summerfield_sideload_3d(
                    time_s,
                    p_pa,
                    ft.thrust_n,
                    engine_throttle,
                    active_engines,
                    mp.cg_station_m,
                    vehicle.nozzle_station_m,
                    r_wb
                );
                if (sum_o.mag_n > 0.0) {
                    f_w_ext = f_w_ext + sum_o.force_world_n;
                    tau_b = tau_b + sum_o.torque_body_nm;
                    sum_f_b = mat3_t_vec(r_wb, sum_o.force_world_n);
                    sum_tau_b = sum_o.torque_body_nm;
                    if (sum_o.mag_n > res.peak_summerfield_sideload_n) {
                        res.peak_summerfield_sideload_n = sum_o.mag_n;
                    }
                }
            }
            if (vehicle.use_v50_full_thermo_tvc && (!upper_attached) && gear_extension > 0.005) {
                const Vec3 v_air_lg = v_com - w_tot_cur;
                const auto leg_a = v32::compute_leg_deploy_aero_3d(
                    v_air_lg,
                    r_wb,
                    rho_cur * rho_ratio_ge,
                    gear_extension,
                    mp.cg_station_m,
                    upper_attached,
                    flags.use_v70_ocean_physics,
                    flags.leg_deploy_scale_4,
                    engine_throttle
                );
                if (leg_a.drag_mag_n > 0.0) {
                    f_w_ext = f_w_ext + leg_a.force_world_n;
                    tau_b = tau_b + leg_a.torque_body_nm;
                    if (leg_a.drag_mag_n > res.peak_leg_aero_drag_n) {
                        res.peak_leg_aero_drag_n = leg_a.drag_mag_n;
                    }
                }
            }
            if (cluster_side_f_b[0] != 0.0 || cluster_side_f_b[1] != 0.0 || cluster_side_f_b[2] != 0.0) {
                f_w_ext = f_w_ext + mat3_vec(r_wb, cluster_side_f_b);
            }
            if (ullage_thr_now > 0.0) {
                f_w_ext = f_w_ext + mat3_vec(r_wb, {0.0, 0.0, ullage_thr_now});
            }
            double s2_q_now = 0.0;
            double s2_side_q_now = 0.0;
            if ((!upper_attached) && stage2_plume_state_.active) {
                const auto s2p = step_stage2_plume_impingement_3d_cpp(
                    stage2_plume_state_,
                    dt,
                    p_com,
                    r_wb,
                    mp.cg_station_m,
                    vehicle.body_length_m,
                    vehicle.body_radius_m,
                    vehicle.upper_ignition_coast_s,
                    vehicle.upper_vacuum_thrust_n,
                    vehicle.upper_vacuum_isp_s,
                    vehicle.upper_dry_mass_kg,
                    vehicle.upper_payload_mass_kg,
                    vehicle.upper_fairing_mass_kg,
                    vehicle.upper_fairing_jettison_alt_m,
                    timing.latitude_deg,
                    flags.earth_wgs84_j2,
                    vehicle.use_v50_full_thermo_tvc,
                    flags.use_v70_ocean_physics
                );
                if (s2p.force_world_n[0] != 0.0 || s2p.force_world_n[1] != 0.0 ||
                    s2p.force_world_n[2] != 0.0) {
                    f_w_ext = f_w_ext + s2p.force_world_n;
                    tau_b = tau_b + s2p.torque_body_nm;
                }
                if (stage2_plume_state_.has_clearance_at_ign) {
                    res.sep_clearance_at_s2_ignition_m =
                        stage2_plume_state_.clearance_at_ignition_m;
                }
                res.peak_stage2_plume_force_n = stage2_plume_state_.peak_force_n;
                s2_q_now = stage2_plume_state_.last_heat_flux_w_m2;
                s2_side_q_now = stage2_plume_state_.last_sidewall_heat_w_m2;
                res.peak_s2_plume_heat_w_m2 = stage2_plume_state_.peak_heat_flux_w_m2;
                res.peak_s2_sidewall_heat_w_m2 = stage2_plume_state_.peak_sidewall_heat_w_m2;
            }
            double vort_q_now = 0.0;
            if (flags.use_v70_ocean_physics && (!upper_attached) && ft.thrust_n > 1.0 &&
                p_com[2] < 35.0 + z_zone_off) {
                const double z_vort_surf =
                    has_asds ? current_deck_state(time_s).pos_enu_m[2] : 0.0;
                const double h_noz_vort =
                    p_com[2] - z_vort_surf - (mp.cg_station_m - vehicle.nozzle_station_m);
                const auto vort = sys::compute_ground_vortex_3d(
                    h_noz_vort,
                    ft.thrust_n,
                    v_com - w_tot_cur,
                    r_wb,
                    mp.cg_station_m,
                    vehicle.nozzle_station_m,
                    time_s,
                    upper_attached
                );
                if (vort.vortex_intensity > 0.0) {
                    f_w_ext = f_w_ext + vort.force_world_n;
                    tau_b = tau_b + vort.torque_body_nm;
                    vort_q_now = vort.heat_flux_surge_w_m2;
                    res.peak_ground_vortex_n =
                        std::max(res.peak_ground_vortex_n, norm3(vort.force_world_n));
                }
            }
            if (flags.tps_thermal_enabled) {
                const double fin_defl_max_rad = std::max(
                    std::max(std::abs(fin_deflection[0]), std::abs(fin_deflection[1])),
                    std::max(std::abs(fin_deflection[2]), std::abs(fin_deflection[3]))
                );
                v32::TpsStepOut tps_out{};
                if (vehicle.use_v50_full_thermo_tvc) {
                    const double cw_tps =
                        flags.use_v70_ocean_physics
                            ? std::hypot(w_tot_cur[0], w_tot_cur[1])
                            : 0.0;
                    const bool wet_evap =
                        flags.use_v70_ocean_physics && has_asds &&
                        (mission_mode == abi::MissionModeId::Asds);
                    if (flags.use_v65_numerical_hardening && dt > 0.005 + 1e-9) {
                        // L15.4: 2-substep midpoint thermal ODE refinement when dt > 5 ms
                        (void)tps_5zone_.step(
                            0.5 * dt, ft.heat_flux_w_m2, t_k_cur, p_pa, ft.dynamic_pressure_pa,
                            ft.mach, engine_throttle, upper_attached, fin_extension, h_noz_cur,
                            s2_q_now, ft.total_alpha_deg, fin_defl_max_rad, active_engines,
                            flags.use_v70_ocean_physics, cw_tps, wet_evap, s2_side_q_now, vort_q_now
                        );
                        tps_out = tps_5zone_.step(
                            0.5 * dt, ft.heat_flux_w_m2, t_k_cur, p_pa, ft.dynamic_pressure_pa,
                            ft.mach, engine_throttle, upper_attached, fin_extension, h_noz_cur,
                            s2_q_now, ft.total_alpha_deg, fin_defl_max_rad, active_engines,
                            flags.use_v70_ocean_physics, cw_tps, wet_evap, s2_side_q_now, vort_q_now
                        );
                    } else {
                        tps_out = tps_5zone_.step(
                            dt, ft.heat_flux_w_m2, t_k_cur, p_pa, ft.dynamic_pressure_pa, ft.mach,
                            engine_throttle, upper_attached, fin_extension, h_noz_cur, s2_q_now,
                            ft.total_alpha_deg, fin_defl_max_rad, active_engines,
                            flags.use_v70_ocean_physics, cw_tps, wet_evap, s2_side_q_now, vort_q_now
                        );
                    }
                } else {
                    tps_out = tps_model_.step(
                        dt, ft.heat_flux_w_m2, t_k_cur, ft.dynamic_pressure_pa, ft.mach,
                        engine_throttle, upper_attached
                    );
                }
                const double fin_df = tps_out.fin_thermal_scale - 1.0;
                if (std::abs(fin_df) > 1e-12) {
                    f_w_ext = f_w_ext + ft.fin_force_world_n * fin_df;
                    tau_b = tau_b + ft.fin_torque_body_nm * fin_df;
                }
            }
            if (vehicle.use_v50_full_thermo_tvc) {
                if ((!upper_attached) && ft.mach > 2.0) {
                    const auto saha_o = v32::compute_saha_plasma_freq_hz(ft.mach, t_k_cur, p_pa);
                    const double f_ghz = saha_o.f_plasma_hz * 1e-9;
                    if (f_ghz > res.peak_plasma_freq_ghz) {
                        res.peak_plasma_freq_ghz = f_ghz;
                    }
                    last_saha_blackout_ = (saha_o.f_plasma_hz >= v32::kGpsL1FreqHz);
                } else {
                    last_saha_blackout_ = false;
                }
            }
            double pogo_accel_axial = 0.0;
            double pogo_g_now = 0.0;
            if (flags.pogo_enabled && (!on_pad || !hold_down_clamped_)) {
                const auto pogo_out =
                    pogo_osc_.step(dt, ft.thrust_n, tot_m, engine_throttle, time_s);
                if (std::abs(pogo_out.delta_thrust_n) > 1e-12) {
                    f_w_ext = f_w_ext + mat3_vec(r_wb, {0.0, 0.0, pogo_out.delta_thrust_n});
                }
                pogo_accel_axial = pogo_out.accel_axial_m_s2;
                pogo_g_now = pogo_out.pogo_g;
            }

            double ge_force_sub = 0.0;
            last_ge_force_w_ = {0.0, 0.0, 0.0};
            last_ge_over_deck_ = false;
            if (flags.ground_effect && (!upper_attached) && ft.thrust_n > 1.0 &&
                p_com[2] < 35.0 + z_zone_off) {
                sys::GroundEffectOut ge{};
                if (has_asds) {
                    const asds::DeckStateCpp deck_ge = current_deck_state(time_s);
                    const double ocean_z_ge =
                        flags.use_v70_ocean_physics
                            ? asds_wave.wave_elevation_at(p_com[0], p_com[1], time_s)
                            : 0.0;
                    ge = sys::compute_ground_effect_asds_3d(
                        p_com,
                        r_wb,
                        mp.cg_station_m,
                        vehicle.nozzle_station_m,
                        ft.thrust_n,
                        upper_attached,
                        deck_ge.pos_enu_m,
                        deck_ge.rot_wb,
                        flags.asds_deck_half_x_m,
                        flags.asds_deck_half_y_m,
                        flags.ground_effect_coeff,
                        flags.ground_effect_lat_coeff,
                        flags.ground_effect_d_eff_m,
                        flags.ground_effect_taper_start_m,
                        flags.ground_effect_taper_end_m,
                        ocean_z_ge
                    );
                    const Vec3 dp_ge_loc = mat3_t_vec(deck_ge.rot_wb, p_com - deck_ge.pos_enu_m);
                    last_ge_over_deck_ =
                        (std::abs(dp_ge_loc[0]) <= flags.asds_deck_half_x_m + 2.0) &&
                        (std::abs(dp_ge_loc[1]) <= flags.asds_deck_half_y_m + 2.0);
                } else {
                    ge = sys::compute_ground_effect_3d(
                        p_com, r_wb, mp.cg_station_m, vehicle.nozzle_station_m, ft.thrust_n,
                        upper_attached, body.pad_normal_enu, {0.0, 0.0, 0.0},
                        flags.ground_effect_coeff, flags.ground_effect_lat_coeff,
                        flags.ground_effect_d_eff_m, flags.ground_effect_taper_start_m,
                        flags.ground_effect_taper_end_m, flags.ground_effect_blend_inner_m,
                        flags.ground_effect_blend_outer_m
                    );
                }
                if (ge.cushion_force_n > 0.0) {
                    f_w_ext = f_w_ext + ge.force_world_n;
                    tau_b = tau_b + ge.torque_body_nm;
                    ge_force_sub = ge.cushion_force_n;
                    last_ge_force_w_ = ge.force_world_n;
                    res.peak_ground_effect_n = std::max(res.peak_ground_effect_n, ge.cushion_force_n);
                }
            }
            last_ge_force_n_ = ge_force_sub;

            // Multi-rate 500 Hz flexible-body dynamics (L15.4: zero-heap stack buffer)
            flex::FlexSubBuffer flex_samples{};
            if (flags.flex_body && (!(on_pad && upper_attached))) {
                if (!has_cached_flex_props) {
                    cached_flex_props = compute_flex_props(tot_m);
                    has_cached_flex_props = true;
                }
                const double gy_f = gimbal[0], gx_f = gimbal[1];
                const double g_mag_f = std::hypot(gy_f, gx_f);
                const double s_gf = (g_mag_f > 1e-12) ? (std::sin(g_mag_f) / g_mag_f) : 1.0;
                const Vec2 tvc_lat_xy{ft.thrust_n * gy_f * s_gf, ft.thrust_n * gx_f * s_gf};
                const Vec3 fin_f_b = mat3_t_vec(r_wb, ft.fin_force_world_n);
                const Vec3 body_aero_b = mat3_t_vec(r_wb, ft.aero_force_world_n - ft.fin_force_world_n);
                const double cp_nom =
                    upper_attached
                        ? (vehicle.pressure_center_ascent_m + transonic_cp_shift)
                        : (vehicle.pressure_center_descent_m + srp_cp_shift + transonic_cp_shift);
                Vec2 flex_noz_xy = tvc_lat_xy;
                Vec2 flex_eo_xy{0.0, 0.0};
                Vec2 flex_buf_xy{srp_buffet_tau[0], srp_buffet_tau[1]};
                Vec2 flex_slosh_xy{0.0, 0.0};
                if (vehicle.use_v60_core_physics) {
                    Vec3 cont_b{0.0, 0.0, 0.0};
                    if (in_contact_zone && last_contact_.any_contact) {
                        cont_b = mat3_t_vec(r_wb, last_contact_.force_world_n);
                    }
                    flex_noz_xy = {
                        tvc_lat_xy[0] + cluster_side_f_b[0] + iop_f_b[0] + sum_f_b[0] + cont_b[0],
                        tvc_lat_xy[1] + cluster_side_f_b[1] + iop_f_b[1] + sum_f_b[1] + cont_b[1],
                    };
                    flex_eo_xy = {
                        cluster_asym_tau[0] + cluster_side_tau[0] + iop_tau_b[0] + sum_tau_b[0],
                        cluster_asym_tau[1] + cluster_side_tau[1] + iop_tau_b[1] + sum_tau_b[1],
                    };
                    flex_buf_xy = {
                        srp_buffet_tau[0] + transonic_buffet_tau[0],
                        srp_buffet_tau[1] + transonic_buffet_tau[1],
                    };
                    flex_slosh_xy = last_slosh_lat_f_xy_;
                }
                flex_cache_.ensure(
                    cached_flex_props.length_m,
                    vehicle.body_length_m,
                    vehicle.nozzle_station_m,
                    vehicle.fin_station_m,
                    vehicle.rcs_station_m,
                    flex_settings.imu_station_m,
                    vehicle.engine_station_m
                );
                flex_samples = flex::step_flex_body_3d_noheap(
                    flex_eta_x, flex_etad_x, flex_eta_y, flex_etad_y,
                    dt, flex_settings.dt_flex_s, flex_settings.imu_station_m,
                    cached_flex_props.length_m, cached_flex_props.freq_hz,
                    cached_flex_props.zeta, cached_flex_props.gen_mass_kg,
                    cached_flex_props.ei_eff_nm2, mp.cg_station_m, ft.thrust_n,
                    flex_noz_xy, {fin_f_b[0], fin_f_b[1]}, {body_aero_b[0], body_aero_b[1]},
                    {rcs_cmd[0], rcs_cmd[1]}, cp_nom,
                    vehicle.nozzle_station_m, vehicle.fin_station_m, vehicle.rcs_station_m,
                    flex_eo_xy, flex_buf_xy, flex_slosh_xy, &flex_cache_, n_flex_override
                );
                const auto& last_fs = flex_samples.back();
                flex_eta_x = last_fs.eta_x;
                flex_etad_x = last_fs.etad_x;
                flex_eta_y = last_fs.eta_y;
                flex_etad_y = last_fs.etad_y;
                if (vehicle.use_v60_core_physics && (sub_i == n_sub - 1)) {
                    const double p_ull_eff =
                        (flags.use_v65_thermo_prop && flags.dual_tank_slosh)
                            ? std::min(auto_press_.p_lox_pa, auto_press_.p_ch4_pa)
                            : fr.tank_pressure_pa;
                    const double p_ull_g = std::max(0.0, p_ull_eff - p_pa);
                    const double t_wall_k =
                        vehicle.use_v50_full_thermo_tvc ? tps_5zone_.temp_tank_wall_k : 288.15;
                    const double aero_ax_comp = std::max(0.0, -body_aero_b[2]);
                    const auto buck = flex::compute_sp8007_buckling_envelope(
                        cached_flex_props.length_m,
                        vehicle.body_length_m,
                        vehicle.body_radius_m,
                        cached_flex_props.ei_eff_nm2,
                        cached_flex_props.freq_hz,
                        cached_flex_props.gen_mass_kg,
                        flex_eta_x,
                        flex_eta_y,
                        mp.cg_station_m,
                        ft.thrust_n,
                        aero_ax_comp,
                        flex_noz_xy,
                        {fin_f_b[0], fin_f_b[1]},
                        {body_aero_b[0], body_aero_b[1]},
                        {rcs_cmd[0], rcs_cmd[1]},
                        flex_slosh_xy,
                        flex_eo_xy,
                        flex_buf_xy,
                        cp_nom,
                        vehicle.nozzle_station_m,
                        vehicle.fin_station_m,
                        vehicle.rcs_station_m,
                        p_ull_g,
                        t_wall_k,
                        vehicle.engine_mass_kg / std::max(tot_m, 1.0),
                        vehicle.skin_eq_thickness_m,
                        &flex_cache_
                    );
                    if (buck.min_buckling_ms < res.min_buckling_ms) {
                        res.min_buckling_ms = buck.min_buckling_ms;
                    }
                    if (buck.max_bending_nm > res.peak_mode_accel_bending_nm) {
                        res.peak_mode_accel_bending_nm = buck.max_bending_nm;
                    }
                    last_step_bending_nm_ = buck.max_bending_nm;
                }
                double sx_t = 0.0, sy_t = 0.0, sz_t = 0.0;
                double sx_f = 0.0, sy_f = 0.0, sz_f = 0.0;
                for (int fi = 0; fi < flex_samples.size(); ++fi) {
                    const auto& fs = flex_samples[fi];
                    sx_t += fs.rigid_torque_delta_body_nm[0];
                    sy_t += fs.rigid_torque_delta_body_nm[1];
                    sz_t += fs.rigid_torque_delta_body_nm[2];
                    sx_f += fs.rigid_force_delta_body_n[0];
                    sy_f += fs.rigid_force_delta_body_n[1];
                    sz_f += fs.rigid_force_delta_body_n[2];
                    if (fs.tip_deflection_norm_m > res.max_flex_tip_deflection_m) {
                        res.max_flex_tip_deflection_m = fs.tip_deflection_norm_m;
                    }
                    if (fs.max_bending_moment_nm > res.max_bending_moment_nm) {
                        res.max_bending_moment_nm = fs.max_bending_moment_nm;
                    }
                    if (fs.max_bending_moment_nm > last_step_bending_nm_) {
                        last_step_bending_nm_ = fs.max_bending_moment_nm;
                    }
                }
                const double inv_nfs = 1.0 / static_cast<double>(flex_samples.size());
                tau_b = tau_b + Vec3{sx_t * inv_nfs, sy_t * inv_nfs, sz_t * inv_nfs};
                f_w_ext = f_w_ext + mat3_vec(r_wb, Vec3{sx_f * inv_nfs, sy_f * inv_nfs, sz_f * inv_nfs});
                last_flex_tip_xy_m_ = last_fs.tip_deflection_xy_m;
            } else {
                last_flex_tip_xy_m_ = {0.0, 0.0};
                last_step_bending_nm_ = 0.0;
            }
            if (flags.use_v70_ocean_physics && (!on_pad)) {
                last_torsion_omega_z_ = fatigue_tracker_.step(
                    dt,
                    last_step_bending_nm_,
                    vehicle.body_radius_m,
                    pogo_g_now,
                    tau_b[2],
                    mp.inertia_diag_kg_m2[2],
                    vehicle.use_v50_full_thermo_tvc ? tps_5zone_.temp_nozzle_k : 288.15,
                    vehicle.use_v50_full_thermo_tvc ? tps_5zone_.temp_fin_le_k : 288.15,
                    vehicle.fatigue_shell_thickness_m
                );
            } else {
                last_torsion_omega_z_ = 0.0;
            }

            // Proper acceleration & slosh
            Vec3 f_proper_w = f_w_ext;
            if ((flags.dual_tank_slosh || flags.sensors_v2) && in_contact_zone && last_contact_.any_contact) {
                f_proper_w = f_w_ext + last_contact_.force_world_n;
            }
            const Vec3 a_proper_b = mat3_t_vec(r_wb, f_proper_w * (1.0 / std::max(tot_m, 1.0)));
            last_accel_body_ = a_proper_b;

            if (flags.dual_tank_slosh) {
                const auto dsl = slosh::dual_slosh_3d_response(
                    tot_m, mp.inertia_diag_kg_m2, main_prop_kg, mp.cg_station_m,
                    a_proper_b, tau_b, om_b, dual_lox_state, dual_ch4_state, dual_slosh_params
                );
                if (!dsl.valid) res.slosh_domain_ok = false;
                res.peak_dual_slosh_force_n =
                    std::max(res.peak_dual_slosh_force_n, dsl.constraint_force_n);
                const Vec3 tau_b_pre_slosh = tau_b;
                tau_b = tau_b + dsl.slosh_torque_body_nm;
                last_slosh_lat_f_xy_ = {
                    clamp_val(dsl.slosh_torque_body_nm[1] / 4.0, -dsl.constraint_force_n, dsl.constraint_force_n),
                    clamp_val(-dsl.slosh_torque_body_nm[0] / 4.0, -dsl.constraint_force_n, dsl.constraint_force_n),
                };
                if (flags.use_v70_ocean_physics) {
                    const auto m2_o = slosh::step_slosh_mode2_v70(
                        slosh_mode2_state_, dt, main_prop_kg, mp.cg_station_m, a_proper_b, om_b[2],
                        dual_slosh_params
                    );
                    tau_b = tau_b + m2_o.torque_body_nm;
                    last_slosh_lat_f_xy_[0] += m2_o.lateral_force_xy_n[0];
                    last_slosh_lat_f_xy_[1] += m2_o.lateral_force_xy_n[1];
                    if (m2_o.mode2_freq_hz > res.peak_slosh_mode2_freq_hz) {
                        res.peak_slosh_mode2_freq_hz = m2_o.mode2_freq_hz;
                    }
                }

                if (flags.use_v65_numerical_hardening) {
                    const double h_half = 0.5 * dt;
                    const Vec4 lox_mid{
                        dual_lox_state[0] + h_half * dual_lox_state[2],
                        dual_lox_state[1] + h_half * dual_lox_state[3],
                        dual_lox_state[2] + h_half * dsl.lox_qdd_m_s2[0],
                        dual_lox_state[3] + h_half * dsl.lox_qdd_m_s2[1],
                    };
                    const Vec4 ch4_mid{
                        dual_ch4_state[0] + h_half * dual_ch4_state[2],
                        dual_ch4_state[1] + h_half * dual_ch4_state[3],
                        dual_ch4_state[2] + h_half * dsl.ch4_qdd_m_s2[0],
                        dual_ch4_state[3] + h_half * dsl.ch4_qdd_m_s2[1],
                    };
                    const auto dsl_m = slosh::dual_slosh_3d_response(
                        tot_m, mp.inertia_diag_kg_m2, main_prop_kg, mp.cg_station_m,
                        a_proper_b, tau_b_pre_slosh, om_b, lox_mid, ch4_mid, dual_slosh_params
                    );
                    dual_lox_state = {
                        dual_lox_state[0] + dt * lox_mid[2],
                        dual_lox_state[1] + dt * lox_mid[3],
                        dual_lox_state[2] + dt * dsl_m.lox_qdd_m_s2[0],
                        dual_lox_state[3] + dt * dsl_m.lox_qdd_m_s2[1],
                    };
                    dual_ch4_state = {
                        dual_ch4_state[0] + dt * ch4_mid[2],
                        dual_ch4_state[1] + dt * ch4_mid[3],
                        dual_ch4_state[2] + dt * dsl_m.ch4_qdd_m_s2[0],
                        dual_ch4_state[3] + dt * dsl_m.ch4_qdd_m_s2[1],
                    };
                } else {
                    const double lox_qxd = dual_lox_state[2] + dsl.lox_qdd_m_s2[0] * dt;
                    const double lox_qyd = dual_lox_state[3] + dsl.lox_qdd_m_s2[1] * dt;
                    dual_lox_state = {
                        dual_lox_state[0] + 0.5 * (dual_lox_state[2] + lox_qxd) * dt,
                        dual_lox_state[1] + 0.5 * (dual_lox_state[3] + lox_qyd) * dt,
                        lox_qxd,
                        lox_qyd,
                    };
                    const double ch4_qxd = dual_ch4_state[2] + dsl.ch4_qdd_m_s2[0] * dt;
                    const double ch4_qyd = dual_ch4_state[3] + dsl.ch4_qdd_m_s2[1] * dt;
                    dual_ch4_state = {
                        dual_ch4_state[0] + 0.5 * (dual_ch4_state[2] + ch4_qxd) * dt,
                        dual_ch4_state[1] + 0.5 * (dual_ch4_state[3] + ch4_qyd) * dt,
                        ch4_qxd,
                        ch4_qyd,
                    };
                }
            } else {
                const double tank_st = vehicle.tank_bottom_m + 0.5 * mp.fuel_height_m;
                const auto sl_resp = slosh::slosh_3d_response(
                    tot_m, mp.inertia_diag_kg_m2, main_prop_kg, tank_st - mp.cg_station_m,
                    a_proper_b, tau_b, om_b,
                    slosh_v1_state[0], slosh_v1_state[1], slosh_v1_state[2], slosh_v1_state[3],
                    slosh_v1_settings.modal_mass_fraction, slosh_v1_settings.tank_radius_m,
                    slosh_v1_settings.tank_length_m, slosh_v1_settings.pendulum_length_m,
                    slosh_v1_settings.liquid_density_kg_m3, slosh_v1_settings.surface_tension_n_m,
                    slosh_v1_settings.damping_ratio, slosh_v1_settings.viscous_decay_rate_s_inv,
                    slosh_v1_settings.maximum_mode_force_n
                );
                if (!sl_resp.valid) res.slosh_domain_ok = false;
                tau_b = tau_b + sl_resp.slosh_torque_body_nm;
                const double qxd_n = slosh_v1_state[2] + sl_resp.qdd_m_s2[0] * dt;
                const double qyd_n = slosh_v1_state[3] + sl_resp.qdd_m_s2[1] * dt;
                slosh_v1_state = {
                    slosh_v1_state[0] + 0.5 * (slosh_v1_state[2] + qxd_n) * dt,
                    slosh_v1_state[1] + 0.5 * (slosh_v1_state[3] + qyd_n) * dt,
                    qxd_n,
                    qyd_n,
                };
            }

            if (vehicle.use_v60_core_physics && flags.dual_tank_slosh) {
                const auto& dtg = vehicle.dual_tank_geom;
                const auto pu_o = sys::step_propellant_utilization(
                    m_lox_kg_,
                    m_ch4_kg_,
                    fr.delivered_flow_kg_s,
                    fr.tank_pressure_pa,
                    a_proper_b[2],
                    dt,
                    dtg.of_ratio,
                    dtg.lox_density_kg_m3,
                    dtg.ch4_density_kg_m3,
                    dtg.tank_inner_radius_m,
                    dtg.common_bulkhead_dome_depth_m
                );
                m_lox_kg_ = pu_o.m_lox_next_kg;
                m_ch4_kg_ = pu_o.m_ch4_next_kg;
                last_of_actual_ = pu_o.of_actual;
                pu_cstar_eff_ = pu_o.cstar_eff;
                if (pu_o.single_prop_dryout) single_prop_dryout_ = true;
                main_prop_kg = m_lox_kg_ + m_ch4_kg_;
            } else {
                main_prop_kg = std::max(0.0, main_prop_kg - fr.delivered_flow_kg_s * dt);
            }
            if (flags.use_v65_thermo_prop && vehicle.use_v50_full_thermo_tvc) {
                // L1.3: Continuous pump-node bleed chilldown (zero -14 kg single-tick step!)
                if (ignition_requested_ && (!on_pad) && main_prop_kg > 10.0) {
                    const double warm_f = clamp_val((pump_temp_k_ - 110.0) / 140.0, 0.15, 1.0);
                    const double dm_ch =
                        std::min(main_prop_kg - 10.0, 62.0 * warm_f * dt);
                    pump_temp_k_ =
                        std::max(110.0, pump_temp_k_ - 620.0 * warm_f * dt);
                    if (vehicle.use_v60_core_physics && flags.dual_tank_slosh) {
                        const double dm_l =
                            std::min(m_lox_kg_, dm_ch * vehicle.dual_tank_geom.lox_mass_fraction());
                        const double dm_c = std::min(m_ch4_kg_, std::max(0.0, dm_ch - dm_l));
                        m_lox_kg_ = std::max(0.0, m_lox_kg_ - dm_l);
                        m_ch4_kg_ = std::max(0.0, m_ch4_kg_ - dm_c);
                        main_prop_kg = m_lox_kg_ + m_ch4_kg_;
                    } else {
                        main_prop_kg = std::max(0.0, main_prop_kg - dm_ch);
                    }
                    res.total_chilldown_bleed_kg += dm_ch;
                    feed_state.buffer_kg = std::min(feed_state.buffer_kg, main_prop_kg);
                } else if (active_engines > 0) {
                    pump_temp_k_ = std::max(108.0, pump_temp_k_ + (108.0 - pump_temp_k_) * (dt / 0.5));
                } else if (!on_pad) {
                    pump_temp_k_ = clamp_val(pump_temp_k_ + (255.0 - pump_temp_k_) * (dt / 55.0), 108.0, 260.0);
                }
            }
            if (flags.use_v65_thermo_prop && flags.dual_tank_slosh) {
                // L2.1 + B19 + B20: 2-tank LOX/CH4 autogenous pressurization + passivation + NPSHa
                const auto& dtg = vehicle.dual_tank_geom;
                const double sl_l_amp = std::hypot(dual_lox_state[0], dual_lox_state[1]);
                const double sl_c_amp = std::hypot(dual_ch4_state[0], dual_ch4_state[1]);
                const double t_wall_ap =
                    vehicle.use_v50_full_thermo_tvc ? tps_5zone_.temp_tank_wall_k : 288.15;
                const double t_td_el =
                    res.has_touchdown_time ? std::max(0.0, time_s - res.touchdown_time_s) : 0.0;
                const auto ap_o = auto_press_.step(
                    dt,
                    m_lox_kg_,
                    m_ch4_kg_,
                    dtg.lox_tank_volume_m3,
                    dtg.ch4_tank_volume_m3,
                    dtg.lox_density_kg_m3,
                    dtg.ch4_density_kg_m3,
                    dtg.tank_inner_radius_m,
                    fr.delivered_flow_kg_s,
                    t_wall_ap,
                    sl_l_amp,
                    sl_c_amp,
                    on_pad,
                    res.has_touchdown_time,
                    t_td_el
                );
                m_lox_kg_ = std::max(0.0, m_lox_kg_ - ap_o.dm_liq_lox_net_kg);
                m_ch4_kg_ = std::max(0.0, m_ch4_kg_ - ap_o.dm_liq_ch4_net_kg);
                main_prop_kg = m_lox_kg_ + m_ch4_kg_;
                if (fr.delivered_flow_kg_s > 2.0) {
                    const double f_l_n = dtg.lox_mass_fraction();
                    const auto np_l = sys::compute_npsha_3d(
                        ap_o.p_lox_pa, ap_o.t_liq_lox_k, m_lox_kg_, dtg.lox_density_kg_m3,
                        dtg.tank_inner_radius_m, dtg.common_bulkhead_dome_depth_m,
                        a_proper_b[2], fr.delivered_flow_kg_s * f_l_n, true
                    );
                    const auto np_c = sys::compute_npsha_3d(
                        ap_o.p_ch4_pa, ap_o.t_liq_ch4_k, m_ch4_kg_, dtg.ch4_density_kg_m3,
                        dtg.tank_inner_radius_m, dtg.common_bulkhead_dome_depth_m,
                        a_proper_b[2], fr.delivered_flow_kg_s * (1.0 - f_l_n), false
                    );
                    const double np_min = std::min(np_l.npsha_m, np_c.npsha_m);
                    if (np_min < min_npsha_m_) min_npsha_m_ = np_min;
                    if (np_l.cavitating || np_c.cavitating) ++cavitation_events_;
                }
            } else if (vehicle.use_v50_full_thermo_tvc) {
                const auto cryo_o = cryo_thermo_.step(
                    dt,
                    main_prop_kg,
                    fr.delivered_flow_kg_s,
                    fr.tank_gas_derivative_kg_s,
                    feed_state.tank_gas_kg,
                    tps_5zone_.temp_tank_wall_k,
                    feed_settings.main_tank_volume_m3,
                    feed_settings.liquid_density_kg_m3,
                    on_pad
                );
                if (cryo_o.dm_boil_kg > 0.0) {
                    if (vehicle.use_v60_core_physics && flags.dual_tank_slosh) {
                        const double dm_lb = std::min(m_lox_kg_, 0.65 * cryo_o.dm_boil_kg);
                        const double dm_cb =
                            std::min(m_ch4_kg_, std::max(0.0, cryo_o.dm_boil_kg - dm_lb));
                        m_lox_kg_ = std::max(0.0, m_lox_kg_ - dm_lb);
                        m_ch4_kg_ = std::max(0.0, m_ch4_kg_ - dm_cb);
                        main_prop_kg = m_lox_kg_ + m_ch4_kg_;
                    } else {
                        main_prop_kg = std::max(0.0, main_prop_kg - cryo_o.dm_boil_kg);
                    }
                }
            }
            rcs_prop_kg = std::max(0.0, rcs_prop_kg - (ft.rcs_flow_kg_s + ullage_flow_kg_s) * dt);
            if (flags.use_v65_numerical_hardening) {
                const FeedStateCpp fs0 = feed_state;
                feed_state.buffer_kg =
                    clamp_val(fs0.buffer_kg + 0.5 * fr.buffer_derivative_kg_s * dt, 0.0, main_prop_kg);
                feed_state.acquisition =
                    clamp_val(fs0.acquisition + 0.5 * fr.acquisition_derivative_s_inv * dt, 0.0, 1.0);
                feed_state.tank_gas_kg =
                    std::max(0.0, fs0.tank_gas_kg + 0.5 * fr.tank_gas_derivative_kg_s * dt);
                feed_state.bottle_gas_kg =
                    std::max(0.0, fs0.bottle_gas_kg + 0.5 * fr.bottle_gas_derivative_kg_s * dt);
                const auto fr_mid = eval_feed_rates(main_prop_kg, dem_flow, ax_proper);
                feed_state.buffer_kg =
                    clamp_val(fs0.buffer_kg + fr_mid.buffer_derivative_kg_s * dt, 0.0, main_prop_kg);
                feed_state.acquisition =
                    clamp_val(fs0.acquisition + fr_mid.acquisition_derivative_s_inv * dt, 0.0, 1.0);
                feed_state.tank_gas_kg =
                    std::max(0.0, fs0.tank_gas_kg + fr_mid.tank_gas_derivative_kg_s * dt);
                feed_state.bottle_gas_kg =
                    std::max(0.0, fs0.bottle_gas_kg + fr_mid.bottle_gas_derivative_kg_s * dt);
            } else {
                feed_state.buffer_kg = clamp_val(
                    feed_state.buffer_kg + fr.buffer_derivative_kg_s * dt, 0.0, main_prop_kg
                );
                feed_state.acquisition = clamp_val(
                    feed_state.acquisition + fr.acquisition_derivative_s_inv * dt, 0.0, 1.0
                );
                feed_state.tank_gas_kg =
                    std::max(0.0, feed_state.tank_gas_kg + fr.tank_gas_derivative_kg_s * dt);
                feed_state.bottle_gas_kg =
                    std::max(0.0, feed_state.bottle_gas_kg + fr.bottle_gas_derivative_kg_s * dt);
            }

            // Pad hold-down, Coriolis & gravity
            Vec3 a_cor{};
            bool has_g_step = false;
            double g_step = 0.0;
            if (flags.use_v70_global_env) {
                const auto lv = earth::wgs84_local_vertical_j2_j4_and_transport(
                    p_com,
                    v_com,
                    timing.latitude_deg,
                    flags.launch_longitude_deg,
                    timing.coriolis_enabled,
                    timing.planar_coriolis_only,
                    launch_r_m0_
                );
                a_cor = lv.transport_coriolis_enu_m_s2;
                has_g_step = true;
                g_step = lv.gravity_down_m_s2;
            } else if (flags.earth_wgs84_j2) {
                a_cor = earth::wgs84_coriolis_and_transport_enu(
                    p_com[2], v_com, timing.latitude_deg, timing.coriolis_enabled, timing.planar_coriolis_only
                );
                has_g_step = true;
                g_step = earth::wgs84_normal_gravity(timing.latitude_deg, p_com[2]);
            } else {
                a_cor = forces::compute_coriolis_and_centrifugal_3d(
                    p_com[2], v_com, timing.latitude_deg, timing.coriolis_enabled, timing.planar_coriolis_only
                );
            }

            if (on_pad && upper_attached) {
                const double g_pad = has_g_step ? g_step : earth::fast_gravity(p_com[2]);
                if ((!hold_down_clamped_) && (f_w_ext[2] > tot_m * g_pad)) {
                    on_pad = false;
                    if (!has_plant_liftoff_time_) {
                        has_plant_liftoff_time_ = true;
                        plant_liftoff_time_s_ = time_s;
                    }
                } else {
                    if (has_sensors_v2) {
                        for (int k = 0; k < n_500hz; ++k) {
                            sensors_v2.step_imu_500hz_single(
                                {0.0, 0.0, 0.0}, {0.0, 0.0, g_pad}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0},
                                engine_throttle
                            );
                        }
                    }
                    if (flags.use_v65_numerical_hardening) {
                        sim_tick_us_ += static_cast<std::int64_t>(std::llround(dt * 1e6));
                        time_s = static_cast<double>(sim_tick_us_) * 1e-6;
                    } else {
                        time_s += dt;
                    }
                    if (res.pad_abort_triggered) {
                        pad_abort_hold_s_ += dt;
                        if (pad_abort_hold_s_ >= 0.40 && engine_throttle <= 0.05) {
                            outcome = "pad_abort";
                            return;
                        }
                    }
                    if (time_s >= timing.deadline_s) {
                        outcome = "timeout";
                        return;
                    }
                    continue;
                }
            }

            if (has_sensors_v2) {
                if (!flex_samples.empty()) {
                    for (int fi = 0; fi < flex_samples.size(); ++fi) {
                        const auto& fs = flex_samples[fi];
                        const Vec3 a_delta_imu{
                            fs.imu_accel_delta_m_s2[0],
                            fs.imu_accel_delta_m_s2[1],
                            fs.imu_accel_delta_m_s2[2] + pogo_accel_axial,
                        };
                        const Vec3 om_delta_imu{
                            fs.imu_omega_delta_rad_s[0],
                            fs.imu_omega_delta_rad_s[1],
                            fs.imu_omega_delta_rad_s[2] + last_torsion_omega_z_,
                        };
                        sensors_v2.step_imu_500hz_single(
                            om_b, a_proper_b, om_delta_imu, a_delta_imu,
                            engine_throttle
                        );
                    }
                } else {
                    const Vec3 a_delta_imu{0.0, 0.0, pogo_accel_axial};
                    const Vec3 om_delta_imu{0.0, 0.0, last_torsion_omega_z_};
                    for (int k = 0; k < n_500hz; ++k) {
                        sensors_v2.step_imu_500hz_single(
                            om_b, a_proper_b, om_delta_imu, a_delta_imu, engine_throttle
                        );
                    }
                }
            }

            if (barge_cummins_active_) {
                const bool barge_far_field = (!in_contact_zone) && (p_c0[2] > 150.0);
                if (!barge_far_field || !cummins_stepped_tick) {
                    Vec3 f_on_barge{0.0, 0.0, 0.0};
                    Vec3 tau_on_barge{0.0, 0.0, 0.0};
                    if ((!upper_attached) && in_contact_zone) {
                        if (last_contact_.asds_deck_contact) {
                            f_on_barge = f_on_barge - last_contact_.force_world_n;
                        }
                        if (last_ge_over_deck_ && last_ge_force_n_ > 1.0) {
                            f_on_barge = f_on_barge - last_ge_force_w_;
                        }
                        if (norm3(f_on_barge) > 1.0) {
                            const Vec3 r_arm = p_com - last_cummins_deck_.pos_enu_m;
                            tau_on_barge = cross3(r_arm, f_on_barge);
                        }
                    }
                    const Vec3 w_barge = plant_wind->at(4.0, time_s);
                    const double dt_barge = barge_far_field ? duration_s : dt;
                    last_cummins_deck_ = barge_cummins_.step(
                        time_s, dt_barge, asds_wave, f_on_barge, tau_on_barge, w_barge
                    );
                    cummins_stepped_tick = true;
                }
            }

            if (has_asds && (!upper_attached) && in_contact_zone) {
                const asds::DeckStateCpp deck_sub = current_deck_state(time_s);
                if (barge_cummins_active_) {
                    // L13.4: Stribeck static-to-kinetic wet-deck friction with hot-plume flash-drying
                    const Vec3 dp_st = p_com - deck_sub.pos_enu_m;
                    const Vec3 v_dk_st =
                        deck_sub.vel_enu_m_s + cross3(deck_sub.omega_world_rad_s, dp_st);
                    const Vec3 v_rel_st = mat3_t_vec(deck_sub.rot_wb, v_com - v_dk_st);
                    const double v_slip = std::hypot(v_rel_st[0], v_rel_st[1]);
                    if (last_ge_over_deck_ && last_ge_force_n_ > 200.0) {
                        plume_dry_state_ =
                            std::max(plume_dry_state_, clamp_val(last_ge_force_n_ / 12'000.0, 0.0, 1.0));
                    } else {
                        plume_dry_state_ = std::max(0.0, plume_dry_state_ - dt / 18.0);
                    }
                    const double mu_st = std::max(0.28, flags.asds_deck_friction_mu);
                    const double mu_kin = std::max(0.18, 0.60 * mu_st);
                    last_deck_mu_live_ = asds::compute_stribeck_deck_friction(
                        v_slip, mu_st, mu_kin, 0.18, plume_dry_state_
                    );
                    body.set_asds_friction_mu(last_deck_mu_live_);
                }
                body.set_asds_state(
                    deck_sub.pos_enu_m,
                    deck_sub.vel_enu_m_s,
                    deck_sub.accel_enu_m_s2,
                    deck_sub.quat_wxyz,
                    deck_sub.omega_world_rad_s,
                    deck_sub.alpha_world_rad_s2,
                    upper_attached,
                    true,
                    p_com[0],
                    p_com[1]
                );
                // v5.1.0 Causal ASDS Octagrabber post-touchdown hold-down capture (DM100-R only;
                // activates strictly >= 1.8 s after touchdown so first-contact criteria are untouched)
                if (vehicle.use_v50_full_thermo_tvc &&
                    mission_mode == abi::MissionModeId::Asds &&
                    res.has_touchdown_time &&
                    (time_s - res.touchdown_time_s >= 1.8)) {
                    const Vec3 dp_dk = p_com - deck_sub.pos_enu_m;
                    const Vec3 v_dk_com =
                        deck_sub.vel_enu_m_s + cross3(deck_sub.omega_world_rad_s, dp_dk);
                    const Vec3 v_rel = v_com - v_dk_com;
                    if (!octagrabber_engaged_) {
                        const bool all_legs =
                            last_contact_.leg_in_contact[0] && last_contact_.leg_in_contact[1] &&
                            last_contact_.leg_in_contact[2] && last_contact_.leg_in_contact[3];
                        const double zdn = r_wb[2] * deck_sub.normal_enu[0] +
                                           r_wb[5] * deck_sub.normal_enu[1] +
                                           r_wb[8] * deck_sub.normal_enu[2];
                        const double tilt_rel_deg = rad2deg(std::acos(clamp_val(zdn, -1.0, 1.0)));
                        const double rel_spd = norm3(v_rel);
                        if (all_legs && tilt_rel_deg <= 3.5 && rel_spd <= 0.45 &&
                            engine_throttle <= 1e-3) {
                            octagrabber_engaged_ = true;
                            octagrabber_engage_time_s_ = time_s;
                            const Vec3 dp_loc0 = mat3_t_vec(deck_sub.rot_wb, dp_dk);
                            octagrabber_anchor_loc_xy_ = {dp_loc0[0], dp_loc0[1]};
                            res.octagrabber_engaged = true;
                            res.octagrabber_engage_time_s = time_s;
                        }
                    }
                    if (octagrabber_engaged_) {
                        const Vec3 dp_loc = mat3_t_vec(deck_sub.rot_wb, dp_dk);
                        const Vec3 v_rel_loc = mat3_t_vec(deck_sub.rot_wb, v_rel);
                        const double og_ramp =
                            clamp_val((time_s - octagrabber_engage_time_s_) / 0.40, 0.0, 1.0);
                        double fx_loc =
                            -45'000.0 * (dp_loc[0] - octagrabber_anchor_loc_xy_[0]) -
                            18'000.0 * v_rel_loc[0];
                        double fy_loc =
                            -45'000.0 * (dp_loc[1] - octagrabber_anchor_loc_xy_[1]) -
                            18'000.0 * v_rel_loc[1];
                        const double fxy_norm = std::hypot(fx_loc, fy_loc);
                        const double f_og_cap =
                            vehicle.use_v60_core_physics
                                ? std::min(
                                      35'000.0,
                                      std::max(0.05, flags.asds_deck_friction_mu) *
                                          (10'000.0 * kG0 + 8'000.0)
                                  )
                                : 35'000.0;
                        if (fxy_norm > f_og_cap) {
                            const double sc_og = f_og_cap / fxy_norm;
                            fx_loc *= sc_og;
                            fy_loc *= sc_og;
                        }
                        const Vec3 f_og_loc{
                            fx_loc * og_ramp, fy_loc * og_ramp, -8'000.0 * og_ramp
                        };
                        const Vec3 f_og_w = mat3_vec(deck_sub.rot_wb, f_og_loc);
                        f_w_ext = f_w_ext + f_og_w;
                        if (vehicle.use_v60_core_physics) {
                            // L13.5: True hull-base Octagrabber hold-down lug wrench (z_lug = 1.0 m)
                            const Vec3 f_og_b = mat3_t_vec(r_wb, f_og_w);
                            const Vec3 r_lug_b{0.0, 0.0, 1.0 - mp.cg_station_m};
                            tau_b = tau_b + cross3(r_lug_b, f_og_b);
                        }
                    }
                }
            }

            if (in_contact_zone && (!flags.chopstick_catch_enabled)) {
                body.step_block2_gear_mechanics(
                    res.has_touchdown_time,
                    res.has_touchdown_time ? (time_s - res.touchdown_time_s) : 0.0
                );
            }

            if (flags.chopstick_catch_enabled && (!upper_attached)) {
                const bool desc_term =
                    (phase == abi::PhaseId::LandingBurn ||
                     phase == abi::PhaseId::TouchdownSettle ||
                     phase == abi::PhaseId::AeroGlide);
                const auto ch_out = chopstick_arms_.step(
                    dt,
                    time_s,
                    p_com,
                    v_com,
                    r_wb,
                    om_b,
                    mp.cg_station_m,
                    tot_m,
                    desc_term
                );
                if (ch_out.engaged) {
                    f_w_ext = f_w_ext + ch_out.force_world_n;
                    tau_b = tau_b + ch_out.torque_body_nm;
                    res.chopstick_engaged = true;
                    res.chopstick_max_arm_stroke_m = chopstick_arms_.max_arm_stroke_m;
                    res.chopstick_max_pin_load_n = chopstick_arms_.max_pin_load_n;
                    res.chopstick_contact_pos_err_m = chopstick_arms_.contact_pos_err_m;
                    res.chopstick_contact_vz_m_s = chopstick_arms_.contact_vz_m_s;
                    res.chopstick_contact_tilt_deg = chopstick_arms_.contact_tilt_deg;
                    res.max_contact_load_g =
                        std::max(res.max_contact_load_g, chopstick_arms_.max_contact_load_g);
                    if (chopstick_arms_.engine_cutoff_latched && (!res.has_touchdown_time)) {
                        res.has_touchdown_time = true;
                        res.touchdown_time_s = chopstick_arms_.first_contact_time_s;
                        auto& fc = res.first_contact_record;
                        fc.occurred = true;
                        fc.time_s = chopstick_arms_.first_contact_time_s;
                        fc.pos_xy_m = {p_com[0], p_com[1]};
                        fc.position_error_m = chopstick_arms_.contact_pos_err_m;
                        fc.vertical_foot_speed_m_s = chopstick_arms_.contact_vz_m_s;
                        fc.horizontal_foot_speed_m_s = chopstick_arms_.contact_vh_m_s;
                        fc.pad_normal_speed_m_s = chopstick_arms_.contact_vz_m_s;
                        fc.pad_tangent_speed_m_s = chopstick_arms_.contact_vh_m_s;
                        fc.tilt_deg = chopstick_arms_.contact_tilt_deg;
                        fc.tilt_pad_deg = chopstick_arms_.contact_tilt_deg;
                        fc.contact_rate_deg_s = chopstick_arms_.contact_rate_deg_s;
                        fc.is_abort_criteria = false;
                        fc.criteria = {
                            fc.position_error_m <= 1.50,
                            fc.vertical_foot_speed_m_s <= 1.50,
                            fc.horizontal_foot_speed_m_s <= 0.50,
                            fc.tilt_deg <= 3.0,
                            fc.contact_rate_deg_s <= 1.50,
                            main_prop_kg >= 0.0,
                            rcs_prop_kg >= 0.0,
                            true,
                            true,
                        };
                    }
                }
            }

            if (vehicle.use_v60_core_physics) {
                // L15.2 / L15.3: True mjcb_passive RK4 k1..k4 wrench eval + variable-mass jet damping
                const Vec3 ge_aero_0 =
                    (rho_ratio_ge < 1.0 - 1e-9)
                        ? (ft.aero_force_world_n * (rho_ratio_ge - 1.0))
                        : Vec3{0.0, 0.0, 0.0};
                const double arm_noz = vehicle.nozzle_station_m - mp.cg_station_m;
                const double jet_damp_c =
                    (fr.delivered_flow_kg_s > 0.0) ? (fr.delivered_flow_kg_s * arm_noz * arm_noz)
                                                   : 0.0;
                PassiveRk4EvalContextCpp pctx{};
                pctx.force_params = &force_params;
                pctx.atmo_lut = plant_atmo;
                pctx.wind_lut = plant_wind;
                pctx.t0_s = time_s;
                pctx.throttle_actual = engine_throttle;
                pctx.delivered_ratio_eff = delivered_ratio_eff;
                pctx.thrust_scale = dist.thrust_scale;
                pctx.drag_scale = dist.drag_scale;
                pctx.fin_extension = fin_extension;
                pctx.srp_drag_mult = srp_drag_mult;
                pctx.cp_shift_total = srp_cp_shift + transonic_cp_shift;
                pctx.active_engines = active_engines;
                pctx.upper_attached = upper_attached;
                pctx.earth_wgs84_j2 = flags.earth_wgs84_j2;
                pctx.use_v70_global_env = flags.use_v70_global_env;
                pctx.coriolis_enabled = timing.coriolis_enabled;
                pctx.planar_coriolis_only = timing.planar_coriolis_only;
                pctx.latitude_deg = timing.latitude_deg;
                pctx.launch_longitude_deg = flags.launch_longitude_deg;
                pctx.launch_r_m0 = launch_r_m0_;
                pctx.total_mass_kg = tot_m;
                pctx.rho_ratio_ge = rho_ratio_ge;
                pctx.jet_damp_coeff = jet_damp_c;
                pctx.gimbal_rad = gimbal;
                pctx.rcs_torque_body_nm = rcs_cmd;
                pctx.fin_deflection_rad = fin_deflection;
                pctx.b_off = b_off;
                pctx.extra_wind = extra_wind;
                pctx.fixed_force_world_n = f_w_ext - ft.force_world_n - ge_aero_0;
                pctx.fixed_torque_body_nm = tau_b - ft.torque_body_nm;
                // v8.2 T1.3: Reuse exact k1 wrench (already evaluated at t0, q0, v0)
                const Vec3 f_w_k1 = f_w_ext + a_cor * tot_m;
                const Vec3 tau_b_k1 = tau_b + Vec3{-jet_damp_c * om_b[0], -jet_damp_c * om_b[1], 0.0};
                const Vec3 f_b_k1 = mat3_t_vec(r_wb, f_w_k1);
                pctx.has_k1_cache = true;
                pctx.k1_qfrc_passive = {
                    f_w_k1[0],
                    f_w_k1[1],
                    f_w_k1[2],
                    tau_b_k1[0] - mp.cg_station_m * f_b_k1[1],
                    tau_b_k1[1] + mp.cg_station_m * f_b_k1[0],
                    tau_b_k1[2],
                };
                body.step_physics_rk4_passive(dt, pctx, has_g_step, g_step, p_com);
            } else {
                const Vec3 f_tot_w = f_w_ext + a_cor * tot_m;
                const Vec3 tau_w = mat3_vec(r_wb, tau_b);
                body.step_physics(dt, f_tot_w, tau_w, has_g_step, g_step, p_com);
            }
            if (flags.use_v65_numerical_hardening) {
                sim_tick_us_ += static_cast<std::int64_t>(std::llround(dt * 1e6));
                time_s = static_cast<double>(sim_tick_us_) * 1e-6;
            } else {
                time_s += dt;
            }

            // 3. Monitor contacts, extrema, separation, standing stability
            Vec3 p_after{}, v_after{}, om_after{};
            Vec4 q_after{};
            body.get_com_state(p_after, v_after, q_after, om_after);
            if (!std::isfinite(p_after[0]) || !std::isfinite(p_after[1]) ||
                !std::isfinite(p_after[2]) || !std::isfinite(q_after[0])) {
                outcome = "numerical_divergence";
                return;
            }

            if (upper_attached && (!on_pad)) {
                if (flags.tower_clearance_enabled && p_after[2] <= flags.tower_height_m + 35.0) {
                    const Mat3 r_wb_tw = coords::quat_to_rotmat(q_after);
                    const Vec3 p_base_tw{
                        p_after[0] - r_wb_tw[2] * mp.cg_station_m,
                        p_after[1] - r_wb_tw[5] * mp.cg_station_m,
                        p_after[2] - r_wb_tw[8] * mp.cg_station_m,
                    };
                    if (p_base_tw[2] <= flags.tower_height_m + 6.0) {
                        const double clr = v32::compute_tower_clearance_m(
                            p_base_tw,
                            r_wb_tw,
                            vehicle.body_radius_m,
                            vehicle.body_length_m,
                            flags.tower_pos_xy_m,
                            flags.tower_height_m,
                            flags.tower_radius_m
                        );
                        if (clr < res.min_tower_clearance_m) {
                            res.min_tower_clearance_m = clr;
                        }
                    }
                }
                if (flags.fts_corridor_enabled && time_s > 12.0) {
                    const double fts_err = v32::compute_ascent_iip_cross_track_m(
                        p_after, v_after, flags.launch_azimuth_deg
                    );
                    if (fts_err > res.max_fts_corridor_err_m) {
                        res.max_fts_corridor_err_m = fts_err;
                        res.max_fts_time_s = time_s;
                        res.max_fts_alt_m = p_after[2];
                        res.max_fts_q_pa = ft.dynamic_pressure_pa;
                    }
                }
            }

            double z_surf_after = 0.0;
            Vec3 n_tmp{};
            if (flags.sloped_pad) {
                body.surface_height_and_normal(p_after[0], p_after[1], upper_attached, z_surf_after, n_tmp);
            }
            bool in_ground_contact = false;
            if (pv2_any && in_contact_zone) {
                const auto cs_pre = body.sample_contact();
                const Mat3 r_wb_a = coords::quat_to_rotmat(q_after);
                double min_foot_clear = std::numeric_limits<double>::infinity();
                for (const auto& [ux, uy] : abi::kLegUnitDirs) {
                    const Vec3 rf{
                        ux * vehicle.gear_half_span_m,
                        uy * vehicle.gear_half_span_m,
                        vehicle.gear_foot_station_m - mp.cg_station_m,
                    };
                    const double fz = p_after[2] + r_wb_a[6] * rf[0] + r_wb_a[7] * rf[1] + r_wb_a[8] * rf[2];
                    const double fx_s =
                        p_after[0] + (r_wb_a[0] * ux + r_wb_a[1] * uy) * vehicle.gear_half_span_m;
                    const double fy_s =
                        p_after[1] + (r_wb_a[3] * ux + r_wb_a[4] * uy) * vehicle.gear_half_span_m;
                    double z_s = 0.0;
                    body.surface_height_and_normal(fx_s, fy_s, upper_attached, z_s, n_tmp);
                    min_foot_clear = std::min(min_foot_clear, fz - z_s);
                }
                bool any_stroke = false;
                for (double st : cs_pre.leg_stroke_m) {
                    if (st > 1e-6) any_stroke = true;
                }
                in_ground_contact =
                    res.has_touchdown_time || chopstick_arms_.first_contact_recorded ||
                    cs_pre.any_contact || any_stroke || (min_foot_clear <= 0.05);
            } else {
                in_ground_contact =
                    res.has_touchdown_time ||
                    (in_contact_zone &&
                     (body.sample_contact().any_contact ||
                      (p_after[2] - mp.cg_station_m - z_surf_after <= -vehicle.gear_foot_station_m + 0.05)));
            }

            res.max_q_pa = std::max(res.max_q_pa, ft.dynamic_pressure_pa);
            res.max_heat_flux_w_m2 = std::max(res.max_heat_flux_w_m2, ft.heat_flux_w_m2);
            if (upper_attached) {
                const double qa = (ft.dynamic_pressure_pa / 1'000.0) * std::abs(ft.total_alpha_deg);
                res.max_q_alpha_kpa_deg = std::max(res.max_q_alpha_kpa_deg, qa);
                if (ft.dynamic_pressure_pa >= vehicle.safety_high_q_alpha_min_q_pa) {
                    const double abs_a_hqa = std::abs(ft.total_alpha_deg);
                    if (abs_a_hqa > res.max_ascent_high_q_alpha_deg) {
                        res.max_ascent_high_q_alpha_deg = abs_a_hqa;
                        res.max_hqa_time_s = time_s;
                        res.max_hqa_alt_m = p_after[2];
                        res.max_hqa_q_pa = ft.dynamic_pressure_pa;
                        res.max_hqa_mach = ft.mach;
                        res.max_hqa_vz_m_s = v_after[2];
                    }
                }
                res.max_ascent_axial_g = std::max(res.max_ascent_axial_g, norm3(a_proper_b) / kG0);
                if (pv2_any) {
                    const double r_now_deg =
                        vehicle.use_v60_core_physics
                            ? std::abs(rad2deg(
                                  coords::roll_angle_az_rad(q_after, flags.launch_azimuth_deg)
                              ))
                            : std::abs(rad2deg(coords::roll_angle_rad(q_after)));
                    res.max_roll_deg = std::max(res.max_roll_deg, r_now_deg);
                }
            } else if (!in_ground_contact) {
                res.max_recovery_g = std::max(res.max_recovery_g, norm3(a_proper_b) / kG0);
                if (vehicle.use_v60_core_physics) {
                    // L7.1: Evaluate aerodynamic roll stability in atmospheric flight (q>=250 Pa or z<=52 km)
                    if (ft.dynamic_pressure_pa >= 250.0 || p_after[2] <= 52'000.0) {
                        const double r_now_deg = std::abs(
                            rad2deg(coords::roll_angle_az_rad(q_after, flags.launch_azimuth_deg))
                        );
                        res.max_roll_deg = std::max(res.max_roll_deg, r_now_deg);
                    }
                } else {
                    res.max_roll_deg =
                        std::max(res.max_roll_deg, std::abs(rad2deg(coords::roll_angle_rad(q_after))));
                }
            }

            const Vec3 ang_acc_vec = (om_after - prev_omega_b_) * (1.0 / dt);
            const double ang_acc = rad2deg(norm3(ang_acc_vec));
            if (!in_ground_contact) {
                res.max_rate_deg_s = std::max(res.max_rate_deg_s, rad2deg(norm3(om_after)));
                const bool in_fault_window =
                    has_fault_model && fault_model.in_any_fault_window(time_s, 0.35);
                if (in_fault_window) {
                    res.fault_transient_peak_accel_deg_s2 =
                        std::max(res.fault_transient_peak_accel_deg_s2, ang_acc);
                } else if (!res.has_separation_time || time_s > res.separation_time_s + 0.20) {
                    const auto ph_i = static_cast<std::size_t>(phase);
                    if (ph_i < 8) {
                        res.phase_max_accel_seen[ph_i] = true;
                        res.phase_max_accel_deg_s2[ph_i] =
                            std::max(res.phase_max_accel_deg_s2[ph_i], ang_acc);
                    }
                    if (ang_acc > res.max_accel_deg_s2) {
                        res.max_accel_deg_s2 = ang_acc;
                        res.max_accel_time_s = time_s;
                        res.max_accel_phase = phase;
                        res.max_accel_q_pa = ft.dynamic_pressure_pa;
                        res.max_accel_alt_m = p_after[2];
                        res.max_accel_axes_deg_s2 = {
                            rad2deg(ang_acc_vec[0]), rad2deg(ang_acc_vec[1]), rad2deg(ang_acc_vec[2])
                        };
                        res.max_accel_omega_deg_s = {
                            rad2deg(om_after[0]), rad2deg(om_after[1]), rad2deg(om_after[2])
                        };
                        res.max_accel_tau_total_nm = tau_b;
                        res.max_accel_tau_fin_nm = ft.fin_torque_body_nm;
                        res.max_accel_tau_rcs_nm = rcs_cmd;
                        res.max_accel_fin_deg = {
                            rad2deg(fin_deflection[0]), rad2deg(fin_deflection[1]),
                            rad2deg(fin_deflection[2]), rad2deg(fin_deflection[3])
                        };
                        res.max_accel_cmd_fin_deg = {
                            rad2deg(cmd.fin_deflection_rad[0]), rad2deg(cmd.fin_deflection_rad[1]),
                            rad2deg(cmd.fin_deflection_rad[2]), rad2deg(cmd.fin_deflection_rad[3])
                        };
                        res.max_accel_roll_deg = rad2deg(coords::roll_angle_rad(q_after));
                    }
                }
            }
            prev_omega_b_ = om_after;
            res.max_gimbal_deg =
                std::max(res.max_gimbal_deg, rad2deg(std::hypot(gimbal[0], gimbal[1])));
            for (double fh : ft.fin_hinge_nm) {
                res.max_fin_hinge_nm = std::max(res.max_fin_hinge_nm, fh);
            }

            check_separation(ft.dynamic_pressure_pa, ft.total_alpha_deg);
            if (outcome != "running") return;
            if (vehicle.use_v60_core_physics) {
                mp = body.current_mp;
            }

            if (in_contact_zone) {
                const auto cs = body.sample_contact();
                last_contact_ = cs;
                if (cs.body_ground_collision) {
                    res.body_ground_collision = true;
                    res.standing_stable = 0;
                    outcome = "body_ground_collision";
                    return;
                }
                if (cs.ocean_ground_contact && mission_mode == abi::MissionModeId::Asds) {
                    res.asds_ocean_contact = true;
                    res.body_ground_collision = true;
                    res.standing_stable = 0;
                    outcome = "ocean_miss";
                    return;
                }
                if (barge_cummins_active_ && mission_mode == abi::MissionModeId::Asds &&
                    (!upper_attached) && gear_extension > 0.1) {
                    // L13.4: Per-footpad 4-leg overhang ocean wave surface contact check
                    const asds::DeckStateCpp dk_ov = current_deck_state(time_s);
                    const Mat3 r_ov = coords::quat_to_rotmat(q_after);
                    for (const auto& [ux, uy] : abi::kLegUnitDirs) {
                        const Vec3 r_f_b{
                            ux * vehicle.gear_half_span_m * gear_extension,
                            uy * vehicle.gear_half_span_m * gear_extension,
                            vehicle.gear_foot_station_m - mp.cg_station_m,
                        };
                        const Vec3 p_f = p_after + mat3_vec(r_ov, r_f_b);
                        const Vec3 p_loc = mat3_t_vec(dk_ov.rot_wb, p_f - dk_ov.pos_enu_m);
                        const bool overhang =
                            (std::abs(p_loc[0]) > flags.asds_deck_half_x_m + 0.15) ||
                            (std::abs(p_loc[1]) > flags.asds_deck_half_y_m + 0.15);
                        if (overhang) {
                            const double eta_f = asds_wave.wave_elevation_at(p_f[0], p_f[1], time_s);
                            if (p_f[2] <= eta_f + 0.15) {
                                res.asds_ocean_contact = true;
                                res.body_ground_collision = true;
                                res.standing_stable = 0;
                                outcome = "ocean_miss";
                                return;
                            }
                        }
                    }
                }
                if (cs.any_contact) {
                    if (!res.has_touchdown_time) {
                        res.has_touchdown_time = true;
                        res.touchdown_time_s = time_s;
                        record_first_contact();
                    }
                    double max_fn_step = 0.0;
                    for (double st : cs.leg_stroke_m) res.max_leg_stroke_m = std::max(res.max_leg_stroke_m, st);
                    for (double fn : cs.leg_normal_n) {
                        res.max_leg_force_n = std::max(res.max_leg_force_n, fn);
                        max_fn_step = std::max(max_fn_step, fn);
                    }
                    res.max_contact_load_g = std::max(res.max_contact_load_g, cs.contact_load_g);
                    if (flags.use_v70_ocean_physics) {
                        // L5.3: A-frame inclined landing leg radial scrub & telescoping strut binding
                        const double vh_now = std::hypot(v_after[0], v_after[1]);
                        const auto af = flex::compute_aframe_leg_kinematics_and_binding(
                            cs.leg_stroke_m, max_fn_step, vh_now, last_deck_mu_live_
                        );
                        if (af.max_radial_scrub_m > res.max_radial_scrub_m) {
                            res.max_radial_scrub_m = af.max_radial_scrub_m;
                        }
                        if (af.max_binding_ratio > res.max_strut_binding_ratio) {
                            res.max_strut_binding_ratio = af.max_binding_ratio;
                        }
                    }
                    if (mission_mode == abi::MissionModeId::DownrangeSplashdownAbort) {
                        bool fc_ok = res.first_contact_record.occurred;
                        for (bool c : res.first_contact_record.criteria) {
                            if (!c) fc_ok = false;
                        }
                        const bool splash_ok = fc_ok && (!res.body_ground_collision);
                        res.standing_stable = splash_ok ? 1 : 0;
                        outcome = splash_ok ? "splashdown_abort" : "hard_splashdown";
                        return;
                    }
                }
                if (res.has_touchdown_time) {
                    double tilt_now = rad2deg(coords::tilt_angle_rad(q_after));
                    asds::DeckStateCpp deck_chk{};
                    Mat3 r_wb_chk{};
                    const bool is_asds_td = (mission_mode == abi::MissionModeId::Asds && has_asds);
                    if (is_asds_td) {
                        deck_chk = current_deck_state(time_s);
                        r_wb_chk = coords::quat_to_rotmat(q_after);
                        const double zdn = r_wb_chk[2] * deck_chk.normal_enu[0] +
                                           r_wb_chk[5] * deck_chk.normal_enu[1] +
                                           r_wb_chk[8] * deck_chk.normal_enu[2];
                        tilt_now = rad2deg(std::acos(clamp_val(zdn, -1.0, 1.0)));
                    }
                    res.post_contact_max_tilt_deg = std::max(res.post_contact_max_tilt_deg, tilt_now);
                    if (tilt_now > 35.0) {
                        res.standing_stable = 0;
                        outcome = "tip_over";
                        return;
                    }
                    if (flags.chopstick_catch_enabled) {
                        if (chopstick_arms_.caught_stable ||
                            (time_s - res.touchdown_time_s >= chopstick_arms_.cfg.settle_duration_s + 0.5)) {
                            const bool stable = (!res.body_ground_collision) &&
                                                chopstick_arms_.caught_stable &&
                                                (engine_throttle <= 1e-3);
                            res.chopstick_caught_stable = stable;
                            res.standing_stable = stable ? 1 : 0;
                            outcome = stable ? "caught" : "catch_unstable";
                            return;
                        }
                    } else if (time_s - res.touchdown_time_s >= vehicle.gear_settle_duration_s) {
                        double spd = norm3(v_after);
                        double rate = rad2deg(norm3(om_after));
                        bool on_deck_ok = true;
                        bool on_deck_geom_ok = true;
                        double spd_lim = timing.max_standing_speed_m_s;
                        double rate_lim = timing.max_standing_rate_deg_s;
                        if (is_asds_td) {
                            const Vec3 dp_dk = p_after - deck_chk.pos_enu_m;
                            const Vec3 dp_loc = mat3_t_vec(deck_chk.rot_wb, dp_dk);
                            const Vec3 v_dk_com =
                                deck_chk.vel_enu_m_s + cross3(deck_chk.omega_world_rad_s, dp_dk);
                            spd = norm3(v_after - v_dk_com);
                            rate = rad2deg(
                                norm3(om_after - mat3_t_vec(r_wb_chk, deck_chk.omega_world_rad_s))
                            );
                            const bool inside_deck =
                                (std::abs(dp_loc[0]) <= flags.asds_deck_half_x_m - 1.5) &&
                                (std::abs(dp_loc[1]) <= flags.asds_deck_half_y_m - 1.5);
                            on_deck_geom_ok = (!cs.ocean_ground_contact) && inside_deck;
                            on_deck_ok = cs.asds_deck_contact && on_deck_geom_ok;
                            // Moving 6DOF ocean ship elastic-strut wave-heave standing envelope
                            spd_lim = 0.45;
                            rate_lim = 1.80;
                        }
                        int legs_down = 0;
                        double max_grounded_stroke = 0.0;
                        for (std::size_t li = 0; li < 4; ++li) {
                            if (cs.leg_in_contact[li]) {
                                ++legs_down;
                                max_grounded_stroke =
                                    std::max(max_grounded_stroke, cs.leg_stroke_m[li]);
                            }
                        }
                        const double collet_tilt_lim = is_asds_td ? 2.5 : 3.5;
                        const bool v91_stand =
                            vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0;
                        const bool legs_grounded_ok =
                            (legs_down == 4) ||
                            (vehicle.use_v60_core_physics && flags.use_hydraulic_lockout &&
                             legs_down >= 3 && max_grounded_stroke >= 0.05 &&
                             tilt_now <= collet_tilt_lim) ||
                            (vehicle.use_v60_core_physics && flags.use_hydraulic_lockout &&
                             ((!is_asds_td) || octagrabber_engaged_) && legs_down >= 2 &&
                             max_grounded_stroke >= 0.05 && tilt_now <= collet_tilt_lim &&
                             spd <= (v91_stand && is_asds_td ? 0.35 : 0.15) &&
                             rate <= (v91_stand && is_asds_td ? 1.2 : 0.8)) ||
                            (vehicle.use_v60_core_physics && flags.use_hydraulic_lockout &&
                             ((!is_asds_td) || (v91_stand && octagrabber_engaged_)) &&
                             legs_down >= 1 && max_grounded_stroke >= 0.05 &&
                             tilt_now <= 2.0 &&
                             spd <= (v91_stand && is_asds_td ? 0.35 : 0.05) &&
                             rate <= (v91_stand && is_asds_td ? 1.2 : 0.25));
                        const bool stable =
                            (!res.body_ground_collision) && on_deck_ok &&
                            (engine_throttle <= 1e-3) &&
                            (tilt_now <= timing.max_standing_tilt_deg) &&
                            (spd <= spd_lim) && (rate <= rate_lim) && legs_grounded_ok;
                        const double flicker_tilt_lim = v91_stand ? 2.5 : 2.0;
                        const double flicker_spd_lim = v91_stand ? spd_lim : 0.05;
                        const double flicker_rate_lim = v91_stand ? rate_lim : 0.25;
                        // When a dead-still collet-locked ASDS booster experiences a 1-tick MuJoCo
                        // LCP micro-gap flicker (legs_down == 0), cs.asds_deck_contact is briefly
                        // false on that tick; check geometric on-deck containment for the <=0.15 s
                        // flicker wait while keeping the full stable pass check strictly unchanged.
                        const bool flicker_deck_ok =
                            body.use_v100_mr_gear ? on_deck_geom_ok : on_deck_ok;
                        if ((!stable) && (!res.body_ground_collision) && flicker_deck_ok &&
                            (engine_throttle <= 1e-3) && (tilt_now <= flicker_tilt_lim) &&
                            (spd <= flicker_spd_lim) && (rate <= flicker_rate_lim) &&
                            (!legs_grounded_ok) &&
                            (time_s - res.touchdown_time_s < vehicle.gear_settle_duration_s + 0.15)) {
                            // Dead-still collet-locked vehicle experiencing a 1-tick micro-gap
                            // contact flicker: wait up to 0.15 s before finalizing standing check.
                        } else {
                            res.standing_stable = stable ? 1 : 0;
                            outcome = stable ? "landed" : "standing_unstable";
                            return;
                        }
                    }
                }
            }

            const double eff_deadline =
                (mission_mode == abi::MissionModeId::DownrangeSplashdownAbort)
                    ? std::max(timing.deadline_s, 800.0)
                    : timing.deadline_s;
            if (time_s >= eff_deadline) {
                outcome = "timeout";
                return;
            }
        }

        // Per-phase stats
        const auto ph_idx = static_cast<std::size_t>(phase);
        if (ph_idx < 8) {
            auto& ps = res.phase_stats[ph_idx];
            if (!ps.seen) {
                ps.seen = true;
                ps.start_s = time_s - duration_s;
                ps.start_prop_kg = main_prop_kg;
                ps.start_q_pa = has_last_ft ? last_ft.dynamic_pressure_pa : 0.0;
            }
            ps.end_s = time_s;
            ps.end_prop_kg = main_prop_kg;
            if (has_last_ft) {
                ps.max_q_pa = std::max(ps.max_q_pa, last_ft.dynamic_pressure_pa);
            }
            ps.max_throttle = std::max(ps.max_throttle, engine_throttle);
            ps.max_throttle_cmd = std::max(ps.max_throttle_cmd, cmd.throttle_cmd);
            ++ps.steps;
        }

        // v8.2 Hard Certification Gate telemetry (zero-hover hoverslam & lifting-body glide)
        if ((!res.has_leg_deploy_start) && gear_extension > 0.01) {
            res.has_leg_deploy_start = true;
            res.leg_deploy_start_time_s = time_s;
        }
        if (has_last_ft) {
            Vec3 p_m{}, v_m{}, om_m{};
            Vec4 q_m{};
            body.get_com_state(p_m, v_m, q_m, om_m);
            if (phase == abi::PhaseId::AeroGlide && last_ft.dynamic_pressure_pa >= 150.0) {
                if (last_ft.total_alpha_deg > res.peak_glide_alpha_deg) {
                    res.peak_glide_alpha_deg = last_ft.total_alpha_deg;
                }
                if (last_ft.mach < 0.90 && last_ft.dynamic_pressure_pa >= 1'000.0 &&
                    p_m[2] < 14'000.0) {
                    res.subsonic_glide_alpha_sum += last_ft.total_alpha_deg;
                    ++res.subsonic_glide_ticks;
                }
            } else if (phase == abi::PhaseId::LandingBurn && (!res.has_touchdown_time)) {
                res.landing_burn_duration_s += duration_s;
                double z_surf_m = 0.0;
                double vz_surf_m = 0.0;
                Vec2 p_rel_lb{p_m[0], p_m[1]};
                Vec3 v_rel_lb = v_m;
                if (has_asds && mission_mode == abi::MissionModeId::Asds) {
                    const asds::DeckStateCpp dk_m = current_deck_state(time_s);
                    z_surf_m = dk_m.pos_enu_m[2];
                    vz_surf_m = dk_m.vel_enu_m_s[2];
                    p_rel_lb = {p_m[0] - dk_m.pos_enu_m[0], p_m[1] - dk_m.pos_enu_m[1]};
                    v_rel_lb = v_m - dk_m.vel_enu_m_s;
                }
                const double h_agl_rel =
                    (p_m[2] - body.current_mp.cg_station_m + vehicle.gear_foot_station_m) - z_surf_m;
                if (!res.has_lb_ign_diag) {
                    res.has_lb_ign_diag = true;
                    res.lb_ign_time_s = time_s;
                    res.lb_ign_h_m = h_agl_rel;
                    res.lb_ign_pos_xy_m = p_rel_lb;
                    res.lb_ign_vel_enu_m_s = v_rel_lb;
                    res.lb_ign_prop_kg = main_prop_kg;
                }
                const double vz_rel = v_m[2] - vz_surf_m;
                if (h_agl_rel < 150.0) {
                    if (vz_rel > 0.05) {
                        res.climb_duration_s += duration_s;
                    }
                    if (h_agl_rel > 1.5 && vz_rel > -1.0) {
                        res.hover_duration_s += duration_s;
                    }
                    if (h_agl_rel > 5.0 && vz_rel > -2.5) {
                        res.crawl_duration_s += duration_s;
                    }
                }
            }
        }

        // Optional 50 Hz replay frame capture
        if (timing.record_replay && time_s >= next_replay_s_ - 1e-9 && has_last_ft) {
            const mjtNum* qp = body.d->qpos + body.booster_qpos_adr;
            const Vec3 p_base{qp[0], qp[1], qp[2]};
            const Vec4 q_b = coords::normalize_quat_wxyz({qp[3], qp[4], qp[5], qp[6]}, true);
            Vec3 p_com{}, v_com{}, om_b{};
            Vec4 q_unused{};
            body.get_com_state(p_com, v_com, q_unused, om_b);

            ReplayFrameCpp rf{};
            rf.time_s = time_s;
            rf.phase = phase;
            rf.pos_enu_m = p_com;
            rf.quat_wxyz = q_b;
            rf.vel_enu_m_s = v_com;
            rf.omega_body_rad_s = om_b;
            rf.throttle = engine_throttle;
            rf.active_engines = active_engines;
            rf.gimbal_rad = gimbal;
            rf.rcs_torque_nm = last_applied_rcs_nm_;
            rf.fin_extension = fin_extension;
            rf.fin_deflection_rad = fin_deflection;
            rf.gear_extension = gear_extension;
            rf.leg_stroke_m = last_contact_.leg_stroke_m;
            rf.dynamic_pressure_pa = last_ft.dynamic_pressure_pa;
            rf.mach = last_ft.mach;
            const bool adc_aoa_ok =
                (last_ft.dynamic_pressure_pa >= 150.0) && (norm3(v_com) >= 15.0);
            rf.alpha_deg =
                vehicle.use_v60_core_physics
                    ? (adc_aoa_ok ? last_ft.total_alpha_deg : 0.0)
                    : last_ft.total_alpha_deg;
            rf.main_propellant_kg = main_prop_kg;
            rf.rcs_propellant_kg = rcs_prop_kg;
            rf.upper_attached = upper_attached;
            rf.base_pos_enu_m = p_base;
            rf.cg_station_m = body.current_mp.cg_station_m;
            rf.heat_flux_w_m2 = last_ft.heat_flux_w_m2;
            if (has_fault_model) {
                rf.engine_throttles_7 = last_engine_throttles_7;
            } else {
                const auto m7 = default_engine_mask_for_count(active_engines);
                const double per_e =
                    (active_engines > 0)
                        ? std::min(1.0, engine_throttle * (7.0 / static_cast<double>(active_engines)))
                        : 0.0;
                for (std::size_t i = 0; i < 7; ++i) rf.engine_throttles_7[i] = m7[i] ? per_e : 0.0;
            }
            rf.flex_tip_deflection_m = last_flex_tip_xy_m_;
            rf.gps_blackout = last_gps_blackout_;
            rf.fdir_state = fdir_state;
            rf.mpc_solve_ms = step_mpc_solve_ms_;
            rf.ground_effect_force_n = last_ge_force_n_;
            rf.has_mpc_traj = step_has_mpc_traj_;
            rf.mpc_traj_len = step_mpc_traj_len_;
            rf.mpc_traj_enu = step_mpc_traj_enu_;
            if (has_asds) {
                const asds::DeckStateCpp dk_rep = current_deck_state(time_s);
                rf.has_deck_state = true;
                rf.deck_pos_enu_m = dk_rep.pos_enu_m;
                rf.deck_quat_wxyz = dk_rep.quat_wxyz;
                rf.deck_vel_enu_m_s = dk_rep.vel_enu_m_s;
                rf.deck_omega_enu_rad_s = dk_rep.omega_world_rad_s;
            }
            if (flags.use_crush_core_gear) {
                rf.has_leg_plastic_crush = true;
                rf.leg_plastic_crush_m = body.leg_plastic_crush_m;
            }
            if (flags.tps_thermal_enabled) {
                rf.has_tps_temp = true;
                rf.tps_temp_k =
                    vehicle.use_v50_full_thermo_tvc ? tps_5zone_.temp_base_k : tps_model_.temp_k;
            }
            if (has_asds && vehicle.use_v50_full_thermo_tvc) {
                rf.has_octagrabber = true;
                rf.octagrabber_engaged = octagrabber_engaged_;
            }
            if (vehicle.use_v60_core_physics) {
                rf.has_b18_telemetry = true;
                rf.adc_aoa_valid = adc_aoa_ok;
                if (on_pad || last_contact_.any_contact) {
                    rf.foot_agl_m = 0.0;
                } else {
                    const Mat3 r_wb_rep = coords::quat_to_rotmat(q_b);
                    const double z_foot_rep =
                        p_base[2] +
                        r_wb_rep[8] * (vehicle.gear_foot_station_m * gear_extension) -
                        (std::abs(r_wb_rep[6]) + std::abs(r_wb_rep[7])) *
                            (vehicle.gear_half_span_m * gear_extension);
                    const double z_ref_rep =
                        (rf.has_deck_state && (!upper_attached) && p_base[2] < 5'000.0)
                            ? rf.deck_pos_enu_m[2]
                            : 0.0;
                    rf.foot_agl_m = std::max(0.0, z_foot_rep - z_ref_rep);
                }
            }
            res.replay_frames.push_back(rf);
            next_replay_s_ += replay_dt_s_;
        }
    }
};

}  // namespace dm100::plant
