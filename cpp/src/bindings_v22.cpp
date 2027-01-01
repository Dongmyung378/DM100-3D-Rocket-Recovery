#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "dm100/abi/mass_properties.hpp"
#include "dm100/abi/wire_types.hpp"
#include "dm100/asds_wave.hpp"
#include "dm100/atmosphere_wind.hpp"
#include "dm100/flex_3d.hpp"
#include "dm100/physics/barge_cummins_6dof.hpp"
#include "dm100/fsw/fsw_allocator.hpp"
#include "dm100/fsw/fsw_estimator.hpp"
#include "dm100/fsw/fsw_fdir.hpp"
#include "dm100/fsw/fsw_guidance.hpp"
#include "dm100/fsw/rt_host_os.hpp"
#include "dm100/fsw/wave_predictor.hpp"
#include "dm100/gnc/gfold_mpc_admm.hpp"
#include "dm100/plant/episode_runner.hpp"
#include "dm100/plant/mujoco_c_bridge.hpp"
#include "dm100/plant/plant_physics_v2.hpp"
#include "dm100/slosh_3d.hpp"
#include "dm100/srp_ge_feed.hpp"
#include "dm100/v32_realism.hpp"

namespace nb = nanobind;
using namespace dm100;

namespace dm100::fsw {
int fsw_abi_version() noexcept;
}

namespace {

template <std::size_t N>
std::array<double, N> read_vec_v22(nb::handle obj) {
    nb::ndarray<const double, nb::c_contig, nb::device::cpu> arr;
    if (nb::try_cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(obj, arr) &&
        arr.size() == N) {
        std::array<double, N> out{};
        const double* ptr = arr.data();
        for (std::size_t i = 0; i < N; ++i) out[i] = ptr[i];
        return out;
    }
    nb::sequence seq = nb::cast<nb::sequence>(obj);
    std::array<double, N> out{};
    for (std::size_t i = 0; i < N; ++i) out[i] = nb::cast<double>(seq[i]);
    return out;
}

const char* phase_to_str(abi::PhaseId ph) noexcept {
    switch (ph) {
        case abi::PhaseId::Ascent: return "ascent";
        case abi::PhaseId::Flip: return "flip";
        case abi::PhaseId::Boostback: return "boostback";
        case abi::PhaseId::Coast: return "coast";
        case abi::PhaseId::EntryBurn: return "entry_burn";
        case abi::PhaseId::AeroGlide: return "aero_glide";
        case abi::PhaseId::LandingBurn: return "landing_burn";
        case abi::PhaseId::TouchdownSettle: return "touchdown_settle";
    }
    return "ascent";
}

abi::PhaseId str_to_phase(const std::string& s) noexcept {
    if (s == "ascent") return abi::PhaseId::Ascent;
    if (s == "flip") return abi::PhaseId::Flip;
    if (s == "boostback") return abi::PhaseId::Boostback;
    if (s == "coast") return abi::PhaseId::Coast;
    if (s == "entry_burn") return abi::PhaseId::EntryBurn;
    if (s == "aero_glide") return abi::PhaseId::AeroGlide;
    if (s == "landing_burn") return abi::PhaseId::LandingBurn;
    if (s == "touchdown_settle") return abi::PhaseId::TouchdownSettle;
    return abi::PhaseId::Ascent;
}

const char* mission_mode_to_str(abi::MissionModeId m) noexcept {
    if (m == abi::MissionModeId::DownrangeSplashdownAbort) return "DOWNRANGE_SPLASHDOWN_ABORT";
    if (m == abi::MissionModeId::Asds) return "ASDS";
    return "RTLS";
}

const char* fdir_state_to_str(abi::FdirStateId st) noexcept {
    switch (st) {
        case abi::FdirStateId::Nominal: return "NOMINAL";
        case abi::FdirStateId::EngineOutRtls: return "ENGINE_OUT_RTLS";
        case abi::FdirStateId::EngineOutAbort: return "ENGINE_OUT_ABORT";
        case abi::FdirStateId::FinJam: return "FIN_JAM";
        case abi::FdirStateId::MultiFault: return "MULTI_FAULT";
    }
    return "NOMINAL";
}

abi::DualTankGeomCpp extract_dual_tank_geom(nb::handle dtg_obj) {
    abi::DualTankGeomCpp d{};
    d.tank_inner_radius_m = nb::cast<double>(dtg_obj.attr("tank_inner_radius_m"));
    d.of_ratio = nb::cast<double>(dtg_obj.attr("of_ratio"));
    d.lox_density_kg_m3 = nb::cast<double>(dtg_obj.attr("lox_density_kg_m3"));
    d.ch4_density_kg_m3 = nb::cast<double>(dtg_obj.attr("ch4_density_kg_m3"));
    d.ch4_bottom_m = nb::cast<double>(dtg_obj.attr("ch4_bottom_m"));
    d.lox_bottom_m = nb::cast<double>(dtg_obj.attr("lox_bottom_m"));
    d.ch4_tank_volume_m3 = nb::cast<double>(dtg_obj.attr("ch4_tank_volume_m3"));
    d.lox_tank_volume_m3 = nb::cast<double>(dtg_obj.attr("lox_tank_volume_m3"));
    d.common_bulkhead_dome_depth_m = nb::cast<double>(dtg_obj.attr("common_bulkhead_dome_depth_m"));
    d.ring_baffle_zeta0 = nb::cast<double>(dtg_obj.attr("ring_baffle_zeta0"));
    d.ring_baffle_kb = nb::cast<double>(dtg_obj.attr("ring_baffle_kb"));
    d.ring_baffle_eps_rad = nb::cast<double>(dtg_obj.attr("ring_baffle_eps_rad"));
    return d;
}

abi::VehicleConfigCpp extract_vehicle_config(nb::handle v_obj, nb::handle dtg_override = nb::none()) {
    abi::VehicleConfigCpp v{};
    nb::object g = v_obj.attr("geometry");
    v.body_length_m = nb::cast<double>(g.attr("body_length_m"));
    v.body_radius_m = nb::cast<double>(g.attr("body_radius_m"));
    v.nozzle_radius_m = nb::cast<double>(g.attr("nozzle_radius_m"));
    v.nozzle_station_m = nb::cast<double>(g.attr("nozzle_station_m"));
    v.engine_station_m = nb::cast<double>(g.attr("engine_station_m"));
    v.engine_mass_kg = nb::cast<double>(g.attr("engine_mass_kg"));
    v.airframe_mass_kg = nb::cast<double>(g.attr("airframe_mass_kg"));
    v.airframe_station_m = nb::cast<double>(g.attr("airframe_station_m"));
    v.gear_mass_kg = nb::cast<double>(g.attr("gear_mass_kg"));
    v.gear_retracted_station_m = nb::cast<double>(g.attr("gear_retracted_station_m"));
    v.gear_deployed_station_m = nb::cast<double>(g.attr("gear_deployed_station_m"));
    v.tank_bottom_m = nb::cast<double>(g.attr("tank_bottom_m"));
    v.propellant_density_kg_m3 = nb::cast<double>(g.attr("propellant_density_kg_m3"));
    v.rcs_station_m = nb::cast<double>(g.attr("rcs_station_m"));
    v.rcs_arm_m = nb::cast<double>(g.attr("rcs_arm_m"));
    v.upper_station_m = nb::cast<double>(g.attr("upper_station_m"));
    v.upper_length_m = nb::cast<double>(g.attr("upper_length_m"));
    v.skin_eq_thickness_m = nb::cast<double>(g.attr("skin_eq_thickness_m"));
    v.fatigue_shell_thickness_m = nb::cast<double>(g.attr("fatigue_shell_thickness_m"));

    nb::object prop = v_obj.attr("propellant");
    v.main_propellant_kg = nb::cast<double>(prop.attr("main_propellant_kg"));
    v.rcs_propellant_kg = nb::cast<double>(prop.attr("rcs_propellant_kg"));

    nb::object up = v_obj.attr("upper_stage");
    v.upper_total_mass_kg = nb::cast<double>(up.attr("total_mass_kg"));
    v.upper_dry_mass_kg = nb::cast<double>(up.attr("dry_mass_kg"));
    v.upper_fairing_mass_kg = nb::cast<double>(up.attr("fairing_mass_kg"));
    v.upper_fairing_jettison_alt_m = nb::cast<double>(up.attr("fairing_jettison_alt_m"));
    v.upper_propellant_mass_kg = nb::cast<double>(up.attr("propellant_mass_kg"));
    v.upper_payload_mass_kg = nb::cast<double>(up.attr("payload_mass_kg"));
    v.upper_vacuum_thrust_n = nb::cast<double>(up.attr("vacuum_thrust_n"));
    v.upper_vacuum_isp_s = nb::cast<double>(up.attr("vacuum_isp_s"));
    v.upper_ignition_coast_s = nb::cast<double>(up.attr("ignition_coast_s"));
    v.upper_sep_rel_speed_m_s = nb::cast<double>(up.attr("separation_rel_speed_m_s"));
    v.upper_plume_impingement_enabled = nb::cast<bool>(up.attr("stage2_plume_impingement_enabled"));
    v.use_v43_hoverslam_sep = nb::cast<bool>(v_obj.attr("use_v43_hoverslam_sep"));
    v.use_v50_full_thermo_tvc = nb::cast<bool>(v_obj.attr("use_v50_full_thermo_tvc"));
    v.use_v60_core_physics = nb::cast<bool>(v_obj.attr("use_v60_core_physics"));

    nb::object eng = v_obj.attr("propulsion");
    v.total_engines = nb::cast<int>(eng.attr("engine_count"));
    v.sea_level_thrust_n = nb::cast<double>(eng.attr("sea_level_thrust_n"));
    v.nozzle_exit_area_m2 = nb::cast<double>(eng.attr("nozzle_exit_area_m2"));
    v.sea_level_isp_s = nb::cast<double>(eng.attr("sea_level_isp_s"));
    v.single_engine_min_throttle = nb::cast<double>(eng.attr("min_engine_throttle"));
    v.nominal_engine_tau_s = nb::cast<double>(eng.attr("nominal_engine_tau_s"));
    v.gimbal_limit_deg = nb::cast<double>(eng.attr("gimbal_limit_deg"));
    v.gimbal_rate_deg_s = nb::cast<double>(eng.attr("gimbal_rate_deg_s"));
    v.gimbal_tau_s = nb::cast<double>(eng.attr("gimbal_tau_s"));
    v.rcs_torque_limit_nm = nb::cast<double>(eng.attr("rcs_torque_limit_nm"));
    v.rcs_roll_torque_limit_nm = nb::cast<double>(eng.attr("rcs_roll_torque_limit_nm"));
    v.rcs_xy_high_bank_nm = nb::cast<double>(eng.attr("rcs_xy_high_bank_nm"));
    v.rcs_xy_low_bank_nm = nb::cast<double>(eng.attr("rcs_xy_low_bank_nm"));
    v.rcs_roll_low_bank_nm = nb::cast<double>(eng.attr("rcs_roll_low_bank_nm"));
    v.rcs_valve_tau_s = nb::cast<double>(eng.attr("rcs_valve_tau_s"));
    v.rcs_proportional_mode = nb::cast<bool>(eng.attr("rcs_proportional_mode"));
    v.rcs_isp_s = nb::cast<double>(eng.attr("rcs_isp_s"));

    nb::object aero = v_obj.attr("aerodynamics");
    v.axial_cd_ascent = nb::cast<double>(aero.attr("axial_cd_ascent"));
    v.axial_cd_descent = nb::cast<double>(aero.attr("axial_cd_descent"));
    v.normal_cd = nb::cast<double>(aero.attr("normal_cd"));
    v.transonic_drag_rise = nb::cast<double>(aero.attr("transonic_drag_rise"));
    v.pressure_center_ascent_m = nb::cast<double>(aero.attr("pressure_center_ascent_m"));
    v.pressure_center_descent_m = nb::cast<double>(aero.attr("pressure_center_descent_m"));
    v.slender_lift_slope = nb::cast<double>(aero.attr("slender_lift_slope"));
    v.ascent_slender_lift_slope = nb::cast<double>(aero.attr("ascent_slender_lift_slope"));
    v.rotation_damping = nb::cast<double>(aero.attr("rotation_damping"));
    v.roll_damping = nb::cast<double>(aero.attr("roll_damping"));

    nb::object fins = v_obj.attr("fins");
    v.fin_mass_kg = nb::cast<double>(fins.attr("mass_kg"));
    v.fin_station_m = nb::cast<double>(fins.attr("station_m"));
    v.fin_mean_mass_radius_m = nb::cast<double>(fins.attr("mean_mass_radius_m"));
    v.fin_radial_center_m = nb::cast<double>(fins.attr("radial_center_m"));
    v.fin_installed_area_m2 = nb::cast<double>(fins.attr("installed_area_m2"));
    v.fin_per_area_m2 = nb::cast<double>(fins.attr("per_fin_area_m2"));
    v.fin_lift_slope_rad_inv = nb::cast<double>(fins.attr("lift_slope_rad_inv"));
    v.fin_max_cl = nb::cast<double>(fins.attr("max_lift_coefficient"));
    v.fin_base_cd = nb::cast<double>(fins.attr("base_drag_coefficient"));
    v.fin_induced_drag_factor = nb::cast<double>(fins.attr("induced_drag_factor"));
    v.fin_deflection_limit_deg = nb::cast<double>(fins.attr("deflection_limit_deg"));
    v.fin_deflection_rate_deg_s = nb::cast<double>(fins.attr("deflection_rate_deg_s"));
    v.fin_actuator_tau_s = nb::cast<double>(fins.attr("actuator_time_constant_s"));
    v.fin_deployment_time_s = nb::cast<double>(fins.attr("deployment_time_s"));
    v.fin_retraction_time_s = nb::cast<double>(fins.attr("retraction_time_s"));
    v.fin_control_min_q_pa = nb::cast<double>(fins.attr("control_min_q_pa"));
    v.fin_control_max_alpha_deg = nb::cast<double>(fins.attr("control_max_alpha_deg"));
    v.fin_hinge_arm_m = nb::cast<double>(fins.attr("hinge_arm_m"));
    v.fin_per_hinge_limit_nm = nb::cast<double>(fins.attr("per_fin_hinge_limit_nm"));

    nb::object gear = v_obj.attr("landing_gear");
    v.gear_half_span_m = nb::cast<double>(gear.attr("half_span_m"));
    v.gear_foot_station_m = nb::cast<double>(gear.attr("foot_station_m"));
    v.gear_anchor_station_m = nb::cast<double>(gear.attr("anchor_station_m"));
    v.gear_deployment_time_s = nb::cast<double>(gear.attr("deployment_time_s"));
    v.gear_per_leg_stiffness_n_m = nb::cast<double>(gear.attr("per_leg_stiffness_n_m"));
    v.gear_per_leg_damping_n_s_m = nb::cast<double>(gear.attr("per_leg_damping_n_s_m"));
    v.gear_max_leg_stroke_m = nb::cast<double>(gear.attr("max_leg_stroke_m"));
    v.gear_max_leg_force_n = nb::cast<double>(gear.attr("max_leg_force_n"));
    v.gear_settle_duration_s = nb::cast<double>(gear.attr("settle_duration_s"));

    nb::object saf = v_obj.attr("safety");
    v.safety_max_q_pa = nb::cast<double>(saf.attr("max_q_pa"));
    v.safety_max_q_alpha_kpa_deg = nb::cast<double>(saf.attr("max_q_alpha_kpa_deg"));
    v.safety_high_q_alpha_min_q_pa = nb::cast<double>(saf.attr("high_q_alpha_min_q_pa"));

    nb::object ag = v_obj.attr("ascent_gate");
    v.ascent_separation_altitude_m = nb::cast<double>(ag.attr("separation_altitude_m"));
    v.ascent_separation_tolerance_m = nb::cast<double>(ag.attr("separation_tolerance_m"));
    v.ascent_separation_min_main_propellant_kg =
        nb::cast<double>(ag.attr("separation_min_main_propellant_kg"));
    v.ascent_separation_min_speed_m_s = nb::cast<double>(ag.attr("separation_min_speed_m_s"));

    if (!dtg_override.is_none()) {
        v.dual_tank_geom = extract_dual_tank_geom(dtg_override);
    }
    return v;
}

abi::SensorConfig3DCpp extract_sensor_config(nb::handle sc_obj) {
    abi::SensorConfig3DCpp sc{};
    sc.position_noise_m = nb::cast<double>(sc_obj.attr("position_noise_m"));
    sc.velocity_noise_m_s = nb::cast<double>(sc_obj.attr("velocity_noise_m_s"));
    sc.attitude_noise_deg = nb::cast<double>(sc_obj.attr("attitude_noise_deg"));
    sc.gyro_noise_deg_s = nb::cast<double>(sc_obj.attr("gyro_noise_deg_s"));
    sc.accel_noise_m_s2 = nb::cast<double>(sc_obj.attr("accel_noise_m_s2"));
    sc.gyro_bias_deg_s = read_vec_v22<3>(sc_obj.attr("gyro_bias_deg_s"));
    sc.accel_bias_m_s2 = read_vec_v22<3>(sc_obj.attr("accel_bias_m_s2"));
    sc.dropout_rate = nb::cast<double>(sc_obj.attr("dropout_rate"));
    sc.observation_delay_steps = nb::cast<int>(sc_obj.attr("observation_delay_steps"));
    sc.action_delay_steps = nb::cast<int>(sc_obj.attr("action_delay_steps"));
    return sc;
}

abi::GncV2ConfigCpp extract_gnc_v2(nb::handle gv2_obj, bool strict_isolation) {
    abi::GncV2ConfigCpp g{};
    g.use_wgs84_gravity = nb::cast<bool>(gv2_obj.attr("use_wgs84_gravity"));
    g.use_dual_tank_mass_props = nb::cast<bool>(gv2_obj.attr("use_dual_tank_mass_props"));
    g.use_srp_iip_feedforward = nb::cast<bool>(gv2_obj.attr("use_srp_iip_feedforward"));
    g.use_ground_effect_feedforward = nb::cast<bool>(gv2_obj.attr("use_ground_effect_feedforward"));
    g.use_structural_filter = nb::cast<bool>(gv2_obj.attr("use_structural_filter"));
    g.use_strapdown_mekf = nb::cast<bool>(gv2_obj.attr("use_strapdown_mekf"));
    g.use_online_mpc = nb::cast<bool>(gv2_obj.attr("use_online_mpc"));
    g.use_fdir_v2 = nb::cast<bool>(gv2_obj.attr("use_fdir_v2"));
    g.srp_nominal_eta = nb::cast<double>(gv2_obj.attr("srp_nominal_eta"));
    g.ground_effect_nominal_coeff = nb::cast<double>(gv2_obj.attr("ground_effect_nominal_coeff"));
    g.dual_tank_geometry = extract_dual_tank_geom(gv2_obj.attr("dual_tank_geometry"));
    g.use_asds_landing = nb::cast<bool>(gv2_obj.attr("use_asds_landing"));
    g.asds_auto_select = nb::cast<bool>(gv2_obj.attr("asds_auto_select"));
    g.asds_rtls_min_prop_kg = nb::cast<double>(gv2_obj.attr("asds_rtls_min_prop_kg"));
    g.asds_wave_sync_weight = nb::cast<double>(gv2_obj.attr("asds_wave_sync_weight"));
    g.asds_anchor_xy_m = read_vec_v22<2>(gv2_obj.attr("asds_anchor_xy_m"));
    g.asds_deck_mean_z_m = nb::cast<double>(gv2_obj.attr("asds_deck_mean_z_m"));
    g.strict_fsw_isolation = strict_isolation;
    const std::string rl_m = nb::cast<std::string>(gv2_obj.attr("rl_mode"));
    if (rl_m == "pure_rl") {
        g.rl_mode = abi::RlModeId::PureRl;
    } else if (rl_m == "hybrid_cbf") {
        g.rl_mode = abi::RlModeId::HybridCbf;
    } else {
        g.rl_mode = abi::RlModeId::None;
    }
    g.cbf_enabled = nb::cast<bool>(gv2_obj.attr("cbf_enabled"));
    g.rl_residual_xy_max_m_s2 = nb::cast<double>(gv2_obj.attr("rl_residual_xy_max_m_s2"));
    g.rl_residual_z_max_m_s2 = nb::cast<double>(gv2_obj.attr("rl_residual_z_max_m_s2"));
    g.use_block2_margin_hardening = nb::cast<bool>(gv2_obj.attr("use_block2_margin_hardening"));
    g.use_hold_down_sequencer = nb::cast<bool>(gv2_obj.attr("use_hold_down_sequencer"));
    g.hold_down_duration_s = nb::cast<double>(gv2_obj.attr("hold_down_duration_s"));
    g.use_ullage_sequencer = nb::cast<bool>(gv2_obj.attr("use_ullage_sequencer"));
    g.use_sensor_fdir = nb::cast<bool>(gv2_obj.attr("use_sensor_fdir"));
    g.launch_azimuth_deg = nb::cast<double>(gv2_obj.attr("launch_azimuth_deg"));
    g.use_chopstick_catch = nb::cast<bool>(gv2_obj.attr("use_chopstick_catch"));
    g.chopstick_rail_height_m = nb::cast<double>(gv2_obj.attr("chopstick_rail_height_m"));
    g.chopstick_pin_station_m = nb::cast<double>(gv2_obj.attr("chopstick_pin_station_m"));
    g.use_native_cpp_mpc = nb::cast<bool>(gv2_obj.attr("use_native_cpp_mpc"));
    g.use_3rate_avionics = nb::cast<bool>(gv2_obj.attr("use_3rate_avionics"));
    g.use_v65_allocator = nb::cast<bool>(gv2_obj.attr("use_v65_allocator"));
    g.use_v65_numerical_hardening = nb::cast<bool>(gv2_obj.attr("use_v65_numerical_hardening"));
    g.use_v65_thermo_prop = nb::cast<bool>(gv2_obj.attr("use_v65_thermo_prop"));
    g.use_v65_smooth_gnc = nb::cast<bool>(gv2_obj.attr("use_v65_smooth_gnc"));
    g.use_v65_autonomy_fdir = nb::cast<bool>(gv2_obj.attr("use_v65_autonomy_fdir"));
    g.use_v70_ground_vortex_ff = nb::cast<bool>(gv2_obj.attr("use_v70_ground_vortex_ff"));
    g.use_v82_zerohover_glide = nb::cast<bool>(gv2_obj.attr("use_v82_zerohover_glide"));
    g.use_v100_sota_gnc = nb::cast<bool>(gv2_obj.attr("use_v100_sota_gnc"));
    g.use_v100_mr_gear = nb::cast<bool>(gv2_obj.attr("use_v100_mr_gear"));
    g.use_v100_200hz_sprt_fdir = nb::cast<bool>(gv2_obj.attr("use_v100_200hz_sprt_fdir"));
    g.use_v110_general_gnc = nb::cast<bool>(gv2_obj.attr("use_v110_general_gnc"));
    g.use_v120_clean_gnc = nb::cast<bool>(gv2_obj.attr("use_v120_clean_gnc"));
    return g;
}

std::unique_ptr<fsw::MlpPolicyWeightsCpp> extract_mlp_weights(nb::handle w_obj) {
    auto w = std::make_unique<fsw::MlpPolicyWeightsCpp>();
    auto copy_flat = [](nb::handle arr_h, double* dst, std::size_t cap) -> std::size_t {
        auto arr = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(
            nb::module_::import_("numpy").attr("ascontiguousarray")(arr_h, nb::arg("dtype") = "float64")
        );
        const std::size_t n = std::min(static_cast<std::size_t>(arr.size()), cap);
        std::copy_n(arr.data(), n, dst);
        return n;
    };
    w->obs_dim = nb::cast<std::size_t>(w_obj.attr("obs_dim"));
    w->hidden1 = nb::cast<std::size_t>(w_obj.attr("hidden1"));
    w->hidden2 = nb::cast<std::size_t>(w_obj.attr("hidden2"));
    w->act_dim = nb::cast<std::size_t>(w_obj.attr("act_dim"));
    copy_flat(w_obj.attr("obs_mean"), w->obs_mean.data(), w->obs_mean.size());
    copy_flat(w_obj.attr("obs_std"), w->obs_std.data(), w->obs_std.size());
    copy_flat(w_obj.attr("w1"), w->w1.data(), w->w1.size());
    copy_flat(w_obj.attr("b1"), w->b1.data(), w->b1.size());
    copy_flat(w_obj.attr("w2"), w->w2.data(), w->w2.size());
    copy_flat(w_obj.attr("b2"), w->b2.data(), w->b2.size());
    copy_flat(w_obj.attr("w3"), w->w3.data(), w->w3.size());
    copy_flat(w_obj.attr("b3"), w->b3.data(), w->b3.size());
    return w;
}

abi::Guidance3DSettingsCpp extract_guidance_settings(nb::handle gs_obj) {
    abi::Guidance3DSettingsCpp s{};
    s.control_dt_s = nb::cast<double>(gs_obj.attr("control_dt_s"));
    s.pitch_start_s = nb::cast<double>(gs_obj.attr("pitch_start_s"));
    s.pitch_duration_s = nb::cast<double>(gs_obj.attr("pitch_duration_s"));
    s.final_pitch_deg = nb::cast<double>(gs_obj.attr("final_pitch_deg"));
    s.separation_alignment_preview_s = nb::cast<double>(gs_obj.attr("separation_alignment_preview_s"));
    s.separation_alignment_blend_s = nb::cast<double>(gs_obj.attr("separation_alignment_blend_s"));
    s.flip_max_q_pa = nb::cast<double>(gs_obj.attr("flip_max_q_pa"));
    s.flip_rate_limit_deg_s = nb::cast<double>(gs_obj.attr("flip_rate_limit_deg_s"));
    s.flip_accel_limit_deg_s2 = nb::cast<double>(gs_obj.attr("flip_accel_limit_deg_s2"));
    s.attitude_rate_limit_deg_s = nb::cast<double>(gs_obj.attr("attitude_rate_limit_deg_s"));
    s.attitude_accel_limit_deg_s2 = nb::cast<double>(gs_obj.attr("attitude_accel_limit_deg_s2"));
    s.high_q_accel_limit_deg_s2 = nb::cast<double>(gs_obj.attr("high_q_accel_limit_deg_s2"));
    s.high_q_threshold_pa = nb::cast<double>(gs_obj.attr("high_q_threshold_pa"));
    s.roll_rate_limit_deg_s = nb::cast<double>(gs_obj.attr("roll_rate_limit_deg_s"));
    s.roll_accel_limit_deg_s2 = nb::cast<double>(gs_obj.attr("roll_accel_limit_deg_s2"));
    s.boostback_throttle_total = nb::cast<double>(gs_obj.attr("boostback_throttle_total"));
    s.boostback_max_load_g = nb::cast<double>(gs_obj.attr("boostback_max_load_g"));
    s.boostback_replan_period_s = nb::cast<double>(gs_obj.attr("boostback_replan_period_s"));
    s.boostback_miss_tolerance_m = nb::cast<double>(gs_obj.attr("boostback_miss_tolerance_m"));
    s.entry_q_trigger_pa = nb::cast<double>(gs_obj.attr("entry_q_trigger_pa"));
    s.entry_q_cutoff_pa = nb::cast<double>(gs_obj.attr("entry_q_cutoff_pa"));
    s.entry_heat_trigger_w_m2 = nb::cast<double>(gs_obj.attr("entry_heat_trigger_w_m2"));
    s.entry_heat_cutoff_w_m2 = nb::cast<double>(gs_obj.attr("entry_heat_cutoff_w_m2"));
    s.entry_min_ignite_q_pa = nb::cast<double>(gs_obj.attr("entry_min_ignite_q_pa"));
    s.entry_min_ignite_heat_w_m2 = nb::cast<double>(gs_obj.attr("entry_min_ignite_heat_w_m2"));
    s.entry_max_load_g = nb::cast<double>(gs_obj.attr("entry_max_load_g"));
    s.fin_deploy_altitude_m = nb::cast<double>(gs_obj.attr("fin_deploy_altitude_m"));
    s.glide_iip_period_s = nb::cast<double>(gs_obj.attr("glide_iip_period_s"));
    s.glide_max_alpha_deg = nb::cast<double>(gs_obj.attr("glide_max_alpha_deg"));
    s.glide_handoff_altitude_m = nb::cast<double>(gs_obj.attr("glide_handoff_altitude_m"));
    s.landing_v_switch_m_s = nb::cast<double>(gs_obj.attr("landing_v_switch_m_s"));
    s.landing_touchdown_speed_m_s = nb::cast<double>(gs_obj.attr("landing_touchdown_speed_m_s"));
    s.landing_divert_max_tilt_deg = nb::cast<double>(gs_obj.attr("landing_divert_max_tilt_deg"));
    s.landing_vertical_align_height_m = nb::cast<double>(gs_obj.attr("landing_vertical_align_height_m"));
    s.landing_vertical_body_height_m = nb::cast<double>(gs_obj.attr("landing_vertical_body_height_m"));
    s.gear_deploy_height_m = nb::cast<double>(gs_obj.attr("gear_deploy_height_m"));
    s.use_socp_reference = nb::cast<bool>(gs_obj.attr("use_socp_reference"));
    s.ignition_delay_budget_s = nb::cast<double>(gs_obj.attr("ignition_delay_budget_s"));
    s.ignition_height_margin_m = nb::cast<double>(gs_obj.attr("ignition_height_margin_m"));
    return s;
}

void bind_body_bridge_from_python(
    plant::MuJoCoBodyBridge& br, nb::handle body_obj, nb::handle dtg_override = nb::none()
) {
    br.vehicle = extract_vehicle_config(body_obj.attr("vehicle"), dtg_override);
    br.booster_bid = nb::cast<int>(body_obj.attr("booster_bid"));
    br.ground_gid = nb::cast<int>(body_obj.attr("ground_gid"));
    br.sloped_pad_gid = nb::cast<int>(body_obj.attr("sloped_pad_gid"));
    br.sloped_pad_collar_count = 0;
    if (nb::hasattr(body_obj, "sloped_pad_collar_gids")) {
        nb::sequence cg_seq = nb::cast<nb::sequence>(body_obj.attr("sloped_pad_collar_gids"));
        const int n_cg = std::min(
            static_cast<int>(nb::len(cg_seq)), plant::MuJoCoBodyBridge::kMaxPadCollarGeoms
        );
        for (int i = 0; i < n_cg; ++i) {
            br.sloped_pad_collar_gids[static_cast<std::size_t>(i)] = nb::cast<int>(cg_seq[i]);
        }
        br.sloped_pad_collar_count = n_cg;
    }
    br.sloped_pad_enabled = nb::cast<bool>(body_obj.attr("sloped_pad_enabled"));
    br.pad_radius_m = nb::cast<double>(body_obj.attr("pad_radius_m"));
    br.pad_normal_enu = read_vec_v22<3>(body_obj.attr("pad_normal_enu"));
    br.leg_stiffness_scale_4 = read_vec_v22<4>(body_obj.attr("leg_stiffness_scale_4"));
    br.use_crush_core_gear = nb::cast<bool>(body_obj.attr("use_crush_core_gear"));
    br.gear_crush_yield_m = nb::cast<double>(body_obj.attr("gear_crush_yield_m"));
    br.gear_crush_max_plastic_m = nb::cast<double>(body_obj.attr("gear_crush_max_plastic_m"));
    br.use_hydraulic_lockout = nb::cast<bool>(body_obj.attr("use_hydraulic_lockout"));
    br.gear_lockout_delay_s = nb::cast<double>(body_obj.attr("gear_lockout_delay_s"));
    br.gear_lockout_stiffness_mult = nb::cast<double>(body_obj.attr("gear_lockout_stiffness_mult"));
    br.gear_lockout_damping_mult = nb::cast<double>(body_obj.attr("gear_lockout_damping_mult"));
    br.leg_plastic_crush_m = read_vec_v22<4>(body_obj.attr("leg_plastic_crush_m"));
    br.lockout_blend = nb::cast<double>(body_obj.attr("lockout_blend"));
    br.asds_enabled = nb::cast<bool>(body_obj.attr("asds_enabled"));
    br.asds_bid = nb::cast<int>(body_obj.attr("asds_bid"));
    br.asds_gid = nb::cast<int>(body_obj.attr("asds_gid"));
    br.asds_qpos_adr = nb::cast<int>(body_obj.attr("asds_qpos_adr"));
    br.asds_dof_adr = nb::cast<int>(body_obj.attr("asds_dof_adr"));
    br.asds_half_x_m = nb::cast<double>(body_obj.attr("asds_half_x_m"));
    br.asds_half_y_m = nb::cast<double>(body_obj.attr("asds_half_y_m"));
    br.asds_pos_enu = read_vec_v22<3>(body_obj.attr("asds_pos_enu"));
    br.asds_vel_enu = read_vec_v22<3>(body_obj.attr("asds_vel_enu"));
    br.asds_accel_enu = read_vec_v22<3>(body_obj.attr("asds_accel_enu"));
    br.asds_quat_wxyz = read_vec_v22<4>(body_obj.attr("asds_quat_wxyz"));
    br.asds_omega_world = read_vec_v22<3>(body_obj.attr("asds_omega_world"));
    br.asds_alpha_world = read_vec_v22<3>(body_obj.attr("asds_alpha_world"));
    br.asds_normal_enu = read_vec_v22<3>(body_obj.attr("asds_normal_enu"));
    br.asds_rot_wb = coords::quat_to_rotmat(br.asds_quat_wxyz);
    br.upper_vis_gid = nb::cast<int>(body_obj.attr("upper_vis_gid"));

    nb::object hull_set = body_obj.attr("hull_gids");
    std::vector<int> hull_sorted;
    for (nb::handle item : hull_set) {
        hull_sorted.push_back(nb::cast<int>(item));
    }
    std::sort(hull_sorted.begin(), hull_sorted.end());
    if (hull_sorted.size() > 0) br.hull_gid_0 = hull_sorted[0];
    if (hull_sorted.size() > 1) br.hull_gid_1 = hull_sorted[1];
    auto read_i4 = [](nb::handle obj) {
        nb::sequence seq = nb::cast<nb::sequence>(obj);
        return std::array<int, 4>{
            nb::cast<int>(seq[0]), nb::cast<int>(seq[1]), nb::cast<int>(seq[2]), nb::cast<int>(seq[3])
        };
    };
    br.leg_bids = read_i4(body_obj.attr("leg_bids"));
    br.leg_gids = read_i4(body_obj.attr("leg_gids"));
    br.leg_jids = read_i4(body_obj.attr("leg_jids"));
    br.leg_qpos_adrs = read_i4(body_obj.attr("leg_qpos_adrs"));
    br.leg_dof_adrs = read_i4(body_obj.attr("leg_dof_adrs"));
    br.fin_bids = read_i4(body_obj.attr("fin_bids"));
    br.fin_qpos_adrs = read_i4(body_obj.attr("fin_qpos_adrs"));
    br.fin_dof_adrs = read_i4(body_obj.attr("fin_dof_adrs"));
    br.gear_extension = nb::cast<double>(body_obj.attr("gear_extension"));
    br.upper_attached = nb::cast<bool>(body_obj.attr("upper_attached"));
    br.struts_active = nb::cast<bool>(body_obj.attr("struts_active"));

    nb::object mp_obj = body_obj.attr("current_mass_props");
    br.current_mp.total_mass_kg = nb::cast<double>(mp_obj.attr("total_mass_kg"));
    br.current_mp.cg_station_m = nb::cast<double>(mp_obj.attr("cg_station_m"));
    br.current_mp.inertia_diag_kg_m2 = read_vec_v22<3>(mp_obj.attr("inertia_diag_kg_m2"));
    br.current_mp.fuel_height_m = nb::cast<double>(mp_obj.attr("fuel_height_m"));

    const auto m_addr = nb::cast<std::uintptr_t>(body_obj.attr("model").attr("_address"));
    const auto d_addr = nb::cast<std::uintptr_t>(body_obj.attr("data").attr("_address"));
    const auto cd_addr = nb::cast<std::uintptr_t>(body_obj.attr("_const_data").attr("_address"));
    br.bind(m_addr, d_addr, cd_addr);
    const int jnt_adr = br.m->body_jntadr[br.booster_bid];
    if (jnt_adr >= 0) {
        br.booster_qpos_adr = br.m->jnt_qposadr[jnt_adr];
        br.booster_dof_adr = br.m->jnt_dofadr[jnt_adr];
    }
    br.full_booster_bid = br.booster_bid;
    br.full_booster_qpos_adr = br.booster_qpos_adr;
    br.full_booster_dof_adr = br.booster_dof_adr;
    if (nb::hasattr(body_obj, "ff_model")) {
        const auto ffm_addr = nb::cast<std::uintptr_t>(body_obj.attr("ff_model").attr("_address"));
        const auto ffd_addr = nb::cast<std::uintptr_t>(body_obj.attr("ff_data").attr("_address"));
        const auto ffcd_addr =
            nb::cast<std::uintptr_t>(body_obj.attr("_ff_const_data").attr("_address"));
        const int ff_bid = nb::cast<int>(body_obj.attr("ff_booster_bid"));
        br.bind_freeflight(ffm_addr, ffd_addr, ffcd_addr, ff_bid);
    }
}

/// Bit-exact NumPy PCG64 RNG stream using 4096-double chunk refills (or direct mode for mixed v1).
class ChunkedNumpyRng final : public plant::IRngStream {
public:
    ChunkedNumpyRng(nb::object rng_obj, bool mixed_direct = false)
        : rng_(std::move(rng_obj)), direct_(mixed_direct) {}

    double next_normal() override {
        if (direct_) {
            return nb::cast<double>(rng_.attr("standard_normal")());
        }
        if (n_pos_ >= n_buf_.size()) {
            nb::object arr_obj = rng_.attr("standard_normal")(kChunk);
            auto arr = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(arr_obj);
            n_buf_.assign(arr.data(), arr.data() + arr.size());
            n_pos_ = 0;
        }
        return n_buf_[n_pos_++];
    }

    double next_uniform() override {
        if (direct_) {
            return nb::cast<double>(rng_.attr("random")());
        }
        if (u_pos_ >= u_buf_.size()) {
            nb::object arr_obj = rng_.attr("random")(kChunk);
            auto arr = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(arr_obj);
            u_buf_.assign(arr.data(), arr.data() + arr.size());
            u_pos_ = 0;
        }
        return u_buf_[u_pos_++];
    }

private:
    static constexpr int kChunk = 4096;
    nb::object rng_;
    bool direct_{false};
    std::vector<double> n_buf_;
    std::size_t n_pos_{0};
    std::vector<double> u_buf_;
    std::size_t u_pos_{0};
};

/// Bridges C++20 FSW to Python Clarabel 2 Hz OnlineGfoldMpc3D + 1-shot solve_gfold_3d_socp.
class PythonMpcSolverAdapter final : public abi::IMpcSolver {
public:
    PythonMpcSolverAdapter(nb::object ctrl_obj) : ctrl_(std::move(ctrl_obj)) {
        online_mpc_ = ctrl_.attr("online_mpc");
        socp_mod_ = nb::module_::import_("dm100_3d.gnc.socp_gfold");
    }

    abi::MpcSolutionCpp solve_online_mpc(const abi::MpcRequestCpp& req) override {
        abi::MpcSolutionCpp out{};
        if (online_mpc_.is_none()) return out;
        nb::object sol;
        if (req.n_deck_probes > 0) {
            nb::list probes;
            const int np = std::min(req.n_deck_probes, 9);
            for (int i = 0; i < np; ++i) {
                const auto ui = static_cast<std::size_t>(i);
                probes.append(std::make_tuple(
                    req.probe_tfs_s[ui],
                    std::make_tuple(
                        req.probe_deck_pos_enu[ui][0],
                        req.probe_deck_pos_enu[ui][1],
                        req.probe_deck_pos_enu[ui][2]
                    ),
                    std::make_tuple(
                        req.probe_deck_vel_enu[ui][0],
                        req.probe_deck_vel_enu[ui][1],
                        req.probe_deck_vel_enu[ui][2]
                    ),
                    std::make_tuple(
                        req.probe_deck_normal_enu[ui][0],
                        req.probe_deck_normal_enu[ui][1],
                        req.probe_deck_normal_enu[ui][2]
                    )
                ));
            }
            sol = online_mpc_.attr("solve")(
                nb::arg("time_s") = req.time_s,
                nb::arg("pos0_enu_m") = std::make_tuple(req.pos0_enu_m[0], req.pos0_enu_m[1], req.pos0_enu_m[2]),
                nb::arg("vel0_enu_m_s") = std::make_tuple(req.vel0_enu_m_s[0], req.vel0_enu_m_s[1], req.vel0_enu_m_s[2]),
                nb::arg("mass0_kg") = req.mass0_kg,
                nb::arg("dry_mass_kg") = req.dry_mass_kg,
                nb::arg("t_min_n") = req.t_min_n,
                nb::arg("t_max_n") = req.t_max_n,
                nb::arg("isp_eff_s") = req.isp_eff_s,
                nb::arg("gravity_m_s2") = req.gravity_m_s2,
                nb::arg("v_touchdown_m_s") = req.v_touchdown_m_s,
                nb::arg("a_aero_now_enu_m_s2") = std::make_tuple(
                    req.a_aero_now_enu_m_s2[0], req.a_aero_now_enu_m_s2[1], req.a_aero_now_enu_m_s2[2]
                ),
                nb::arg("ground_effect_coeff") = req.ground_effect_coeff,
                nb::arg("z_target_m") = req.z_target_m,
                nb::arg("p_target_enu_m") = std::make_tuple(
                    req.probe_deck_pos_enu[0][0],
                    req.probe_deck_pos_enu[0][1],
                    req.probe_deck_pos_enu[0][2]
                ),
                nb::arg("v_target_enu_m_s") = std::make_tuple(
                    req.probe_deck_vel_enu[0][0],
                    req.probe_deck_vel_enu[0][1],
                    req.probe_deck_vel_enu[0][2]
                ),
                nb::arg("n_target_enu") = std::make_tuple(
                    req.probe_deck_normal_enu[0][0],
                    req.probe_deck_normal_enu[0][1],
                    req.probe_deck_normal_enu[0][2]
                ),
                nb::arg("deck_probes") = probes,
                nb::arg("wave_sync_weight") = req.wave_sync_weight
            );
        } else {
            sol = online_mpc_.attr("solve")(
                nb::arg("time_s") = req.time_s,
                nb::arg("pos0_enu_m") = std::make_tuple(req.pos0_enu_m[0], req.pos0_enu_m[1], req.pos0_enu_m[2]),
                nb::arg("vel0_enu_m_s") = std::make_tuple(req.vel0_enu_m_s[0], req.vel0_enu_m_s[1], req.vel0_enu_m_s[2]),
                nb::arg("mass0_kg") = req.mass0_kg,
                nb::arg("dry_mass_kg") = req.dry_mass_kg,
                nb::arg("t_min_n") = req.t_min_n,
                nb::arg("t_max_n") = req.t_max_n,
                nb::arg("isp_eff_s") = req.isp_eff_s,
                nb::arg("gravity_m_s2") = req.gravity_m_s2,
                nb::arg("v_touchdown_m_s") = req.v_touchdown_m_s,
                nb::arg("a_aero_now_enu_m_s2") = std::make_tuple(
                    req.a_aero_now_enu_m_s2[0], req.a_aero_now_enu_m_s2[1], req.a_aero_now_enu_m_s2[2]
                ),
                nb::arg("ground_effect_coeff") = req.ground_effect_coeff,
                nb::arg("z_target_m") = req.z_target_m
            );
        }
        out.total_solves = nb::cast<int>(online_mpc_.attr("total_solves"));
        out.total_valid_solves = nb::cast<int>(online_mpc_.attr("total_valid_solves"));
        out.max_iterations = nb::cast<int>(online_mpc_.attr("max_iterations"));
        out.max_solve_ms = nb::cast<double>(online_mpc_.attr("max_solve_ms"));
        if (!sol.is_none()) {
            out.feasible = nb::cast<bool>(sol.attr("feasible"));
            out.solve_ms = nb::cast<double>(sol.attr("solve_ms"));
            out.iterations = nb::cast<int>(sol.attr("iterations"));
            out.plan_start_s = nb::cast<double>(sol.attr("plan_start_s"));
            out.flight_time_s = nb::cast<double>(sol.attr("flight_time_s"));
            out.dt_s = nb::cast<double>(sol.attr("dt_s"));
            if (out.feasible) {
                nb::sequence pos_seq = nb::cast<nb::sequence>(sol.attr("pos_enu_m"));
                nb::sequence vel_seq = nb::cast<nb::sequence>(sol.attr("vel_enu_m_s"));
                nb::sequence acc_seq = nb::cast<nb::sequence>(sol.attr("accel_enu_m_s2"));
                const int n_acc = std::min<int>(static_cast<int>(nb::len(acc_seq)), 16);
                out.n_steps = n_acc;
                for (int k = 0; k <= n_acc; ++k) {
                    out.pos_enu_m[static_cast<std::size_t>(k)] = read_vec_v22<3>(pos_seq[k]);
                    out.vel_enu_m_s[static_cast<std::size_t>(k)] = read_vec_v22<3>(vel_seq[k]);
                }
                for (int k = 0; k < n_acc; ++k) {
                    out.accel_enu_m_s2[static_cast<std::size_t>(k)] = read_vec_v22<3>(acc_seq[k]);
                }
            }
        }
        return out;
    }

    abi::SocpOneShotResultCpp solve_oneshot_socp(const abi::SocpOneShotRequestCpp& req) override {
        nb::object prob = socp_mod_.attr("Gfold3DProblem")(
            nb::arg("pos0_enu_m") = std::make_tuple(req.pos0_enu_m[0], req.pos0_enu_m[1], req.pos0_enu_m[2]),
            nb::arg("vel0_enu_m_s") = std::make_tuple(req.vel0_enu_m_s[0], req.vel0_enu_m_s[1], req.vel0_enu_m_s[2]),
            nb::arg("a_min_m_s2") = req.a_min_m_s2,
            nb::arg("a_max_m_s2") = req.a_max_m_s2,
            nb::arg("gravity_m_s2") = req.gravity_m_s2,
            nb::arg("v_touchdown_m_s") = req.v_touchdown_m_s,
            nb::arg("max_tilt_deg") = req.max_tilt_deg
        );
        nb::object sol = socp_mod_.attr("solve_gfold_3d_socp")(prob);
        ctrl_.attr("socp_solution") = sol;
        abi::SocpOneShotResultCpp out{};
        out.feasible = nb::cast<bool>(sol.attr("feasible"));
        out.solve_ms = nb::cast<double>(sol.attr("solve_ms"));
        const std::string st = nb::cast<std::string>(sol.attr("status"));
        out.status_code = (st == "optimal") ? 1 : (st == "infeasible" ? 2 : 0);
        return out;
    }

private:
    nb::object ctrl_;
    nb::object online_mpc_;
    nb::object socp_mod_;
};

/// Bridges 1-shot Stage-2 orbit integration at stage separation back to Python.
class PythonSepOrbitAdapter final : public plant::ISeparationOrbitCallback {
public:
    PythonSepOrbitAdapter(nb::object plant_obj) : plant_(std::move(plant_obj)) {
        phys_mod_ = nb::module_::import_("dm100_3d.physics");
    }

    void on_separation(
        double sep_time_s, const Vec3& up_pos, const Vec3& up_vel
    ) override {
        nb::object pv2 = plant_.attr("physics_v2");
        nb::object orb = phys_mod_.attr("evaluate_upper_stage_orbit_3d")(
            nb::arg("pos_sep_enu_m") = std::make_tuple(up_pos[0], up_pos[1], up_pos[2]),
            nb::arg("vel_sep_enu_m_s") = std::make_tuple(up_vel[0], up_vel[1], up_vel[2]),
            nb::arg("latitude_deg") = plant_.attr("scenario").attr("atmosphere").attr("latitude_deg"),
            nb::arg("settings") = plant_.attr("vehicle").attr("upper_stage"),
            nb::arg("replay_hz") = plant_.attr("config").attr("replay_hz"),
            nb::arg("use_wgs84_j2") = pv2.attr("earth_wgs84_j2"),
            nb::arg("launch_longitude_deg") = pv2.attr("launch_longitude_deg"),
            nb::arg("epoch_gmst_rad") = pv2.attr("epoch_gmst_rad"),
            nb::arg("f107_sfu") = pv2.attr("f107_sfu"),
            nb::arg("ap_index") = pv2.attr("ap_index")
        );
        plant_.attr("separation_time_s") = sep_time_s;
        plant_.attr("upper_orbit_result") = orb;
    }

private:
    nb::object plant_;
    nb::object phys_mod_;
};

void run_episode_cpp_impl(nb::object plant_obj, nb::object ctrl_obj, bool strict_fsw_isolation) {
    nb::object pv2 = plant_obj.attr("physics_v2");
    nb::object scfg = plant_obj.attr("config");
    nb::object scen = plant_obj.attr("scenario");
    nb::object veh_obj = plant_obj.attr("vehicle");
    nb::object dist_obj = scen.attr("disturbances");
    nb::object atmo_s = scen.attr("atmosphere");
    nb::object gv2_obj = ctrl_obj.attr("gnc_v2");

    const abi::VehicleConfigCpp veh =
        extract_vehicle_config(veh_obj, pv2.attr("dual_tank_geometry"));

    // 1. Setup C++20 FSW controller (dm100_fsw)
    const abi::GncV2ConfigCpp gnc_v2 = extract_gnc_v2(gv2_obj, strict_fsw_isolation);
    const abi::Guidance3DSettingsCpp gs = extract_guidance_settings(ctrl_obj.attr("settings"));
    abi::SensorConfig3DCpp fsw_sc = extract_sensor_config(ctrl_obj.attr("sensor_config"));
    if (strict_fsw_isolation) {
        // Phase B strict SIL isolation: FSW uses fixed nominal sensor specs (never perturbed plant specs)
        // while preserving known communication latency & nominal noise floors.
        fsw_sc.gyro_bias_deg_s = {0.0, 0.0, 0.0};
        fsw_sc.accel_bias_m_s2 = {0.0, 0.0, 0.0};
    }

    const auto* fsw_atmo =
        nb::cast<const atmo::AtmosphereLUTCORE*>(ctrl_obj.attr("forecast_atmo").attr("_cpp_lut"));
    const auto* fsw_wind =
        nb::cast<const atmo::Wind3DLUTCORE*>(ctrl_obj.attr("forecast_wind").attr("_cpp_lut"));

    std::vector<std::array<double, 6>> sos_asc, sos_bst;
    std::vector<std::array<double, 2>> zi_asc, zi_bst;
    nb::object csi_obj = ctrl_obj.attr("estimator").attr("_csi_omega_filter");
    if (!csi_obj.is_none()) {
        auto read_mat6 = [](nb::handle m) {
            std::vector<std::array<double, 6>> out;
            nb::sequence rows = nb::cast<nb::sequence>(m);
            for (std::size_t r = 0; r < nb::len(rows); ++r) {
                out.push_back(read_vec_v22<6>(rows[r]));
            }
            return out;
        };
        auto read_mat2 = [](nb::handle m) {
            std::vector<std::array<double, 2>> out;
            nb::sequence rows = nb::cast<nb::sequence>(m);
            for (std::size_t r = 0; r < nb::len(rows); ++r) {
                out.push_back(read_vec_v22<2>(rows[r]));
            }
            return out;
        };
        sos_asc = read_mat6(csi_obj.attr("sos_ascent"));
        sos_bst = read_mat6(csi_obj.attr("sos_booster"));
        zi_asc = read_mat2(csi_obj.attr("_zi_unit_ascent"));
        zi_bst = read_mat2(csi_obj.attr("_zi_unit_booster"));
    }

    std::unique_ptr<PythonMpcSolverAdapter> mpc_adapter_ptr{};
    if (!gnc_v2.use_native_cpp_mpc) {
        mpc_adapter_ptr = std::make_unique<PythonMpcSolverAdapter>(ctrl_obj);
    }
    nb::object fsw_fa = ctrl_obj.attr("forecast_atmo_settings");

    auto cpp_ctrl_ptr = std::make_unique<fsw::RtlsController3DCpp>();
    auto& cpp_ctrl = *cpp_ctrl_ptr;
    cpp_ctrl.init(
        veh,
        fsw_atmo,
        fsw_wind,
        nb::cast<double>(fsw_fa.attr("latitude_deg")),
        nb::cast<bool>(fsw_fa.attr("coriolis_enabled")),
        nb::cast<bool>(fsw_fa.attr("planar_coriolis_only")),
        fsw_sc,
        gs,
        gnc_v2,
        sos_asc,
        sos_bst,
        zi_asc,
        zi_bst,
        mpc_adapter_ptr.get()
    );
    nb::object rl_w_obj = ctrl_obj.attr("_rl_weights");
    if (!rl_w_obj.is_none()) {
        auto rl_w_ptr = extract_mlp_weights(rl_w_obj);
        cpp_ctrl.load_rl_policy(*rl_w_ptr);
    }

    // 2. Setup C++20 Plant episode runner (dm100_plant)
    auto runner_ptr = std::make_unique<plant::EpisodeRunnerCpp>();
    auto& runner = *runner_ptr;
    runner.vehicle = veh;
    bind_body_bridge_from_python(runner.body, plant_obj.attr("body"), pv2.attr("dual_tank_geometry"));
    runner.plant_atmo =
        nb::cast<const atmo::AtmosphereLUTCORE*>(plant_obj.attr("atmo_lut").attr("_cpp_lut"));
    runner.plant_wind =
        nb::cast<const atmo::Wind3DLUTCORE*>(plant_obj.attr("wind_lut").attr("_cpp_lut"));
    runner.ctrl = &cpp_ctrl;

    runner.flags.earth_wgs84_j2 = nb::cast<bool>(pv2.attr("earth_wgs84_j2"));
    runner.flags.dual_tank_slosh = nb::cast<bool>(pv2.attr("dual_tank_slosh"));
    runner.flags.srp_interference = nb::cast<bool>(pv2.attr("srp_interference"));
    runner.flags.ground_effect = nb::cast<bool>(pv2.attr("ground_effect"));
    runner.flags.flex_body = nb::cast<bool>(pv2.attr("flex_body"));
    runner.flags.dryden_turbulence = nb::cast<bool>(pv2.attr("dryden_turbulence"));
    runner.flags.sloped_pad = nb::cast<bool>(pv2.attr("sloped_pad"));
    runner.flags.sensors_v2 = nb::cast<bool>(pv2.attr("sensors_v2"));
    runner.flags.faults_v2 = nb::cast<bool>(pv2.attr("faults_v2"));
    runner.flags.asds_enabled = nb::cast<bool>(pv2.attr("asds_enabled"));
    runner.flags.use_crush_core_gear = nb::cast<bool>(pv2.attr("use_crush_core_gear"));
    runner.flags.use_hydraulic_lockout = nb::cast<bool>(pv2.attr("use_hydraulic_lockout"));
    runner.body.use_v100_mr_gear =
        nb::cast<bool>(pv2.attr("use_v100_mr_gear")) ||
        nb::cast<bool>(gv2_obj.attr("use_v100_mr_gear"));
    runner.flags.asds_deck_mean_z_m = nb::cast<double>(pv2.attr("asds_deck_mean_z_m"));
    runner.flags.asds_deck_half_x_m = nb::cast<double>(pv2.attr("asds_deck_half_x_m"));
    runner.flags.asds_deck_half_y_m = nb::cast<double>(pv2.attr("asds_deck_half_y_m"));
    runner.flags.gnc_v2_any = nb::cast<bool>(gv2_obj.attr("any_enabled")());
    runner.flags.strict_fsw_isolation = strict_fsw_isolation;
    runner.flags.hold_down_enabled = nb::cast<bool>(pv2.attr("hold_down_enabled"));
    runner.flags.hold_down_duration_s = nb::cast<double>(pv2.attr("hold_down_duration_s"));
    runner.flags.tower_clearance_enabled = nb::cast<bool>(pv2.attr("tower_clearance_enabled"));
    runner.flags.tower_pos_xy_m = read_vec_v22<2>(pv2.attr("tower_pos_xy_m"));
    runner.flags.tower_height_m = nb::cast<double>(pv2.attr("tower_height_m"));
    runner.flags.tower_radius_m = nb::cast<double>(pv2.attr("tower_radius_m"));
    runner.flags.ullage_enabled = nb::cast<bool>(pv2.attr("ullage_enabled"));
    runner.flags.ullage_min_dv_m_s = nb::cast<double>(pv2.attr("ullage_min_dv_m_s"));
    runner.flags.pogo_enabled = nb::cast<bool>(pv2.attr("pogo_enabled"));
    runner.flags.pogo_freq_hz = nb::cast<double>(pv2.attr("pogo_freq_hz"));
    runner.flags.pogo_damping_zeta = nb::cast<double>(pv2.attr("pogo_damping_zeta"));
    runner.flags.pogo_coupling_gain = nb::cast<double>(pv2.attr("pogo_coupling_gain"));
    runner.flags.transonic_cp_jump_enabled = nb::cast<bool>(pv2.attr("transonic_cp_jump_enabled"));
    runner.flags.transonic_cp_shift_m = nb::cast<double>(pv2.attr("transonic_cp_shift_m"));
    runner.flags.tps_thermal_enabled = nb::cast<bool>(pv2.attr("tps_thermal_enabled"));
    runner.flags.tps_max_temp_k = nb::cast<double>(pv2.attr("tps_max_temp_k"));
    runner.flags.use_v32_sensor_channels = gnc_v2.use_sensor_fdir;
    runner.flags.sensor_seed =
        static_cast<std::uint64_t>(nb::cast<std::int64_t>(scfg.attr("sensor_seed")));
    if (!pv2.attr("sensor_fault_radar_stuck_time_s").is_none()) {
        runner.flags.has_sensor_fault_radar_stuck = true;
        runner.flags.sensor_fault_radar_stuck_time_s =
            nb::cast<double>(pv2.attr("sensor_fault_radar_stuck_time_s"));
    }
    if (!pv2.attr("sensor_fault_radar_bias_time_s").is_none()) {
        runner.flags.has_sensor_fault_radar_bias = true;
        runner.flags.sensor_fault_radar_bias_time_s =
            nb::cast<double>(pv2.attr("sensor_fault_radar_bias_time_s"));
        runner.flags.sensor_fault_radar_bias_m =
            nb::cast<double>(pv2.attr("sensor_fault_radar_bias_m"));
    }
    runner.flags.sensor_fault_plume_multipath_enabled =
        nb::cast<bool>(pv2.attr("sensor_fault_plume_multipath_enabled"));
    runner.flags.sensor_fault_pyro_imu_sat_enabled =
        nb::cast<bool>(pv2.attr("sensor_fault_pyro_imu_sat_enabled"));
    if (!pv2.attr("sensor_fault_gyro_ramp_time_s").is_none()) {
        runner.flags.has_sensor_fault_gyro_ramp = true;
        runner.flags.sensor_fault_gyro_ramp_time_s =
            nb::cast<double>(pv2.attr("sensor_fault_gyro_ramp_time_s"));
        runner.flags.sensor_fault_gyro_ramp_axis =
            nb::cast<int>(pv2.attr("sensor_fault_gyro_ramp_axis"));
        runner.flags.sensor_fault_gyro_ramp_deg_s2 =
            nb::cast<double>(pv2.attr("sensor_fault_gyro_ramp_deg_s2"));
    }
    runner.flags.launch_azimuth_deg = nb::cast<double>(pv2.attr("launch_azimuth_deg"));
    runner.flags.fts_corridor_enabled = nb::cast<bool>(pv2.attr("fts_corridor_enabled"));
    runner.flags.fts_corridor_half_width_m =
        nb::cast<double>(pv2.attr("fts_corridor_half_width_m"));
    runner.flags.chopstick_catch_enabled = nb::cast<bool>(pv2.attr("chopstick_catch_enabled"));
    runner.flags.chopstick_rail_height_m = nb::cast<double>(pv2.attr("chopstick_rail_height_m"));
    runner.flags.chopstick_pin_station_m = nb::cast<double>(pv2.attr("chopstick_pin_station_m"));
    runner.flags.chopstick_capture_radius_m =
        nb::cast<double>(pv2.attr("chopstick_capture_radius_m"));
    runner.flags.use_3rate_avionics = gnc_v2.use_3rate_avionics;
    runner.flags.use_v65_numerical_hardening = gnc_v2.use_v65_numerical_hardening;
    runner.flags.use_v65_thermo_prop = gnc_v2.use_v65_thermo_prop;
    runner.flags.gear_deploy_fail = nb::cast<bool>(pv2.attr("gear_deploy_fail"));
    runner.flags.use_v70_global_env = nb::cast<bool>(pv2.attr("use_v70_global_env"));
    runner.flags.launch_longitude_deg = nb::cast<double>(pv2.attr("launch_longitude_deg"));
    runner.flags.epoch_gmst_rad = nb::cast<double>(pv2.attr("epoch_gmst_rad"));
    runner.flags.f107_sfu = nb::cast<double>(pv2.attr("f107_sfu"));
    runner.flags.ap_index = nb::cast<double>(pv2.attr("ap_index"));
    runner.flags.use_philox_rng = nb::cast<bool>(pv2.attr("use_philox_rng"));
    runner.flags.use_v70_ocean_physics = nb::cast<bool>(pv2.attr("use_v70_ocean_physics"));
    runner.flags.asds_ocean_current_xy_m_s = read_vec_v22<2>(pv2.attr("asds_ocean_current_xy_m_s"));
    runner.flags.asds_dp_thruster_fault_index =
        nb::cast<int>(pv2.attr("asds_dp_thruster_fault_index"));
    runner.flags.pogo_accumulator_enabled = nb::cast<bool>(pv2.attr("pogo_accumulator_enabled"));
    runner.flags.leg_deploy_scale_4 = read_vec_v22<4>(pv2.attr("leg_deploy_scale_4"));
    if (runner.flags.asds_enabled) {
        runner.has_asds = true;
        asds::AsdsWaveConfigCpp wc{};
        wc.enabled = true;
        wc.sea_state = nb::cast<int>(pv2.attr("asds_sea_state"));
        wc.hs_m = nb::cast<double>(pv2.attr("asds_hs_m"));
        wc.tp_s = nb::cast<double>(pv2.attr("asds_tp_s"));
        wc.gamma = nb::cast<double>(pv2.attr("asds_gamma"));
        wc.wave_heading_deg = nb::cast<double>(pv2.attr("asds_wave_heading_deg"));
        wc.barge_heading_deg = nb::cast<double>(pv2.attr("asds_barge_heading_deg"));
        wc.anchor_xy_m = read_vec_v22<2>(pv2.attr("asds_anchor_xy_m"));
        wc.deck_mean_z_m = nb::cast<double>(pv2.attr("asds_deck_mean_z_m"));
        wc.deck_half_x_m = nb::cast<double>(pv2.attr("asds_deck_half_x_m"));
        wc.deck_half_y_m = nb::cast<double>(pv2.attr("asds_deck_half_y_m"));
        wc.deck_half_thickness_m = nb::cast<double>(pv2.attr("asds_deck_half_thickness_m"));
        wc.seed = static_cast<std::uint64_t>(nb::cast<std::int64_t>(pv2.attr("asds_wave_seed")));
        wc.rao_scale = nb::cast<double>(pv2.attr("asds_rao_scale"));
        wc.directional_spread_deg = nb::cast<double>(pv2.attr("asds_directional_spread_deg"));
        wc.dp_drift_amp_m = nb::cast<double>(pv2.attr("asds_dp_drift_amp_m"));
        wc.dp_drift_period_s = nb::cast<double>(pv2.attr("asds_dp_drift_period_s"));
        if (runner.vehicle.use_v60_core_physics) {
            wc.freeboard_z_m = wc.deck_mean_z_m;
            wc.use_dynamic_yaw = true;
        }
        if (runner.flags.use_v70_ocean_physics) {
            wc.use_v70_ocean_v2 = true;
            wc.swell_hs_m = nb::cast<double>(pv2.attr("asds_swell_hs_m"));
            wc.swell_tp_s = nb::cast<double>(pv2.attr("asds_swell_tp_s"));
            wc.swell_heading_deg = nb::cast<double>(pv2.attr("asds_swell_heading_deg"));
            wc.water_depth_m = nb::cast<double>(pv2.attr("asds_water_depth_m"));
            wc.use_stokes_2nd_order = nb::cast<bool>(pv2.attr("asds_use_stokes_2nd_order"));
        }
        runner.flags.asds_deck_friction_mu =
            nb::cast<double>(plant_obj.attr("body").attr("asds_deck_friction_mu"));
        runner.asds_wave.init(wc);
        runner.asds_datalink.init(
            static_cast<std::uint64_t>(nb::cast<std::int64_t>(scfg.attr("sensor_seed"))),
            nb::cast<int>(pv2.attr("asds_datalink_delay_steps")),
            nb::cast<double>(pv2.attr("asds_datalink_pos_noise_m")),
            nb::cast<double>(pv2.attr("asds_datalink_vel_noise_m_s")),
            nb::cast<double>(pv2.attr("asds_datalink_att_noise_deg")),
            nb::cast<double>(pv2.attr("asds_datalink_omega_noise_deg_s")),
            nb::cast<double>(pv2.attr("asds_datalink_dropout_rate"))
        );
    }

    nb::object ge_s = plant_obj.attr("ground_effect_settings");
    runner.flags.ground_effect_coeff = nb::cast<double>(ge_s.attr("c_ge"));
    runner.flags.ground_effect_lat_coeff = nb::cast<double>(ge_s.attr("c_lat"));
    runner.flags.ground_effect_d_eff_m = nb::cast<double>(ge_s.attr("d_eff_m"));
    runner.flags.ground_effect_taper_start_m = nb::cast<double>(ge_s.attr("taper_start_m"));
    runner.flags.ground_effect_taper_end_m = nb::cast<double>(ge_s.attr("taper_end_m"));
    runner.flags.ground_effect_blend_inner_m = nb::cast<double>(ge_s.attr("pad_blend_inner_m"));
    runner.flags.ground_effect_blend_outer_m = nb::cast<double>(ge_s.attr("pad_blend_outer_m"));

    runner.timing.integration_dt_s = nb::cast<double>(scfg.attr("integration_dt_s"));
    runner.timing.control_dt_s = nb::cast<double>(scfg.attr("control_dt_s"));
    runner.timing.contact_dt_s = nb::cast<double>(scfg.attr("contact_dt_s"));
    runner.timing.deadline_s = nb::cast<double>(scfg.attr("deadline_s"));
    runner.timing.replay_hz = nb::cast<double>(scfg.attr("replay_hz"));
    runner.timing.record_replay = nb::cast<bool>(scfg.attr("record_replay"));
    runner.timing.latitude_deg = nb::cast<double>(atmo_s.attr("latitude_deg"));
    runner.timing.coriolis_enabled = nb::cast<bool>(atmo_s.attr("coriolis_enabled"));
    runner.timing.planar_coriolis_only = nb::cast<bool>(atmo_s.attr("planar_coriolis_only"));
    runner.timing.max_restarts = nb::cast<int>(veh_obj.attr("propulsion").attr("max_restarts"));

    nb::object ign_s = plant_obj.attr("ignition_settings");
    runner.timing.ign_delay_s = nb::cast<double>(ign_s.attr("delay_s"));
    runner.timing.ign_min_buffer_kg = nb::cast<double>(ign_s.attr("minimum_buffer_kg"));
    runner.timing.ign_min_pressure_pa = nb::cast<double>(ign_s.attr("minimum_pressure_pa"));

    nb::object gear = veh_obj.attr("landing_gear");
    runner.timing.pad_radius_gear_m = nb::cast<double>(gear.attr("pad_radius_m"));
    runner.timing.max_standing_tilt_deg = nb::cast<double>(gear.attr("max_standing_tilt_deg"));
    runner.timing.max_standing_speed_m_s = nb::cast<double>(gear.attr("max_standing_speed_m_s"));
    runner.timing.max_standing_rate_deg_s = nb::cast<double>(gear.attr("max_standing_rate_deg_s"));

    nb::object ag = veh_obj.attr("ascent_gate");
    runner.timing.sep_min_speed_m_s = nb::cast<double>(ag.attr("separation_min_speed_m_s"));
    runner.timing.sep_max_q_pa = nb::cast<double>(ag.attr("separation_max_q_pa"));
    runner.timing.sep_max_rate_deg_s = nb::cast<double>(ag.attr("separation_max_rate_deg_s"));
    runner.timing.sep_max_alpha_deg = nb::cast<double>(ag.attr("separation_max_alpha_deg"));

    nb::object saf = veh_obj.attr("safety");
    runner.timing.max_position_error_m = nb::cast<double>(saf.attr("max_position_error_m"));
    runner.timing.max_horizontal_contact_speed_m_s =
        nb::cast<double>(saf.attr("max_horizontal_contact_speed_m_s"));
    runner.timing.max_vertical_foot_speed_m_s =
        nb::cast<double>(saf.attr("max_vertical_foot_speed_m_s"));
    runner.timing.max_contact_tilt_deg = nb::cast<double>(saf.attr("max_contact_tilt_deg"));
    runner.timing.max_contact_rate_deg_s = nb::cast<double>(saf.attr("max_contact_rate_deg_s"));

    runner.dist.thrust_scale = nb::cast<double>(dist_obj.attr("thrust_scale"));
    runner.dist.drag_scale = nb::cast<double>(dist_obj.attr("drag_scale"));
    runner.dist.inertia_scale = nb::cast<double>(dist_obj.attr("inertia_scale"));
    nb::object irs = dist_obj.attr("inertia_roll_scale");
    runner.dist.inertia_roll_scale = irs.is_none() ? -1.0 : nb::cast<double>(irs);
    runner.dist.roll_disturbance_torque_nm =
        nb::cast<double>(dist_obj.attr("roll_disturbance_torque_nm"));
    runner.dist.roll_disturbance_start_s =
        nb::cast<double>(dist_obj.attr("roll_disturbance_start_s"));
    runner.dist.roll_disturbance_duration_s =
        nb::cast<double>(dist_obj.attr("roll_disturbance_duration_s"));

    runner.plant_sensor_cfg = extract_sensor_config(scen.attr("sensors"));

    nb::object fs_obj = plant_obj.attr("feed_settings");
    runner.feed_settings.main_tank_volume_m3 = nb::cast<double>(fs_obj.attr("main_tank_volume_m3"));
    runner.feed_settings.liquid_density_kg_m3 = nb::cast<double>(fs_obj.attr("liquid_density_kg_m3"));
    runner.feed_settings.buffer_capacity_kg = nb::cast<double>(fs_obj.attr("buffer_capacity_kg"));
    runner.feed_settings.maximum_flow_kg_s = nb::cast<double>(fs_obj.attr("maximum_flow_kg_s"));
    runner.feed_settings.buffer_fill_time_s = nb::cast<double>(fs_obj.attr("buffer_fill_time_s"));
    runner.feed_settings.flow_emptying_time_s = nb::cast<double>(fs_obj.attr("flow_emptying_time_s"));
    runner.feed_settings.acquisition_time_s = nb::cast<double>(fs_obj.attr("acquisition_time_s"));
    runner.feed_settings.acquisition_loss_time_s =
        nb::cast<double>(fs_obj.attr("acquisition_loss_time_s"));
    runner.feed_settings.settled_acceleration_m_s2 =
        nb::cast<double>(fs_obj.attr("settled_acceleration_m_s2"));
    runner.feed_settings.regulated_pressure_pa =
        nb::cast<double>(fs_obj.attr("regulated_pressure_pa"));
    runner.feed_settings.minimum_pressure_pa = nb::cast<double>(fs_obj.attr("minimum_pressure_pa"));
    runner.feed_settings.bottle_volume_m3 = nb::cast<double>(fs_obj.attr("bottle_volume_m3"));
    runner.feed_settings.helium_total_mass_kg = nb::cast<double>(fs_obj.attr("helium_total_mass_kg"));
    runner.feed_settings.gas_temperature_k = nb::cast<double>(fs_obj.attr("gas_temperature_k"));
    runner.feed_settings.helium_specific_gas_constant_j_kg_k =
        nb::cast<double>(fs_obj.attr("helium_specific_gas_constant_j_kg_k"));
    runner.feed_settings.regulator_time_s = nb::cast<double>(fs_obj.attr("regulator_time_s"));
    runner.feed_settings.regulator_maximum_flow_kg_s =
        nb::cast<double>(fs_obj.attr("regulator_maximum_flow_kg_s"));
    runner.feed_settings.regulator_head_pa = nb::cast<double>(fs_obj.attr("regulator_head_pa"));

    nb::object fst_obj = plant_obj.attr("feed_state");
    runner.feed_state.buffer_kg = nb::cast<double>(fst_obj.attr("buffer_kg"));
    runner.feed_state.acquisition = nb::cast<double>(fst_obj.attr("acquisition"));
    runner.feed_state.tank_gas_kg = nb::cast<double>(fst_obj.attr("tank_gas_kg"));
    runner.feed_state.bottle_gas_kg = nb::cast<double>(fst_obj.attr("bottle_gas_kg"));

    nb::object sl1 = plant_obj.attr("slosh_settings");
    runner.slosh_v1_settings.modal_mass_fraction = nb::cast<double>(sl1.attr("modal_mass_fraction"));
    runner.slosh_v1_settings.tank_radius_m = nb::cast<double>(sl1.attr("tank_radius_m"));
    runner.slosh_v1_settings.tank_length_m = nb::cast<double>(sl1.attr("tank_length_m"));
    runner.slosh_v1_settings.pendulum_length_m = nb::cast<double>(sl1.attr("pendulum_length_m"));
    runner.slosh_v1_settings.liquid_density_kg_m3 = nb::cast<double>(sl1.attr("liquid_density_kg_m3"));
    runner.slosh_v1_settings.surface_tension_n_m = nb::cast<double>(sl1.attr("surface_tension_n_m"));
    runner.slosh_v1_settings.damping_ratio = nb::cast<double>(sl1.attr("damping_ratio"));
    runner.slosh_v1_settings.viscous_decay_rate_s_inv =
        nb::cast<double>(sl1.attr("viscous_decay_rate_s_inv"));
    runner.slosh_v1_settings.maximum_mode_force_n =
        nb::cast<double>(sl1.attr("maximum_mode_force_n"));

    nb::object dsl = plant_obj.attr("dual_slosh_settings");
    const auto& dtg = veh.dual_tank_geom;
    runner.dual_slosh_params.tank_inner_radius_m = dtg.tank_inner_radius_m;
    runner.dual_slosh_params.lox_mass_fraction = dtg.lox_mass_fraction();
    runner.dual_slosh_params.lox_density_kg_m3 = dtg.lox_density_kg_m3;
    runner.dual_slosh_params.ch4_density_kg_m3 = dtg.ch4_density_kg_m3;
    runner.dual_slosh_params.lox_bottom_m = dtg.lox_bottom_m;
    runner.dual_slosh_params.ch4_bottom_m = dtg.ch4_bottom_m;
    runner.dual_slosh_params.ring_baffle_zeta0 = dtg.ring_baffle_zeta0;
    runner.dual_slosh_params.ring_baffle_kb = dtg.ring_baffle_kb;
    runner.dual_slosh_params.ring_baffle_eps_rad = dtg.ring_baffle_eps_rad;
    runner.dual_slosh_params.damping_scale = nb::cast<double>(dsl.attr("damping_scale"));
    runner.dual_slosh_params.surface_tension_lox_n_m =
        nb::cast<double>(dsl.attr("surface_tension_lox_n_m"));
    runner.dual_slosh_params.surface_tension_ch4_n_m =
        nb::cast<double>(dsl.attr("surface_tension_ch4_n_m"));
    runner.dual_slosh_params.viscous_decay_rate_s_inv =
        nb::cast<double>(dsl.attr("viscous_decay_rate_s_inv"));
    runner.dual_slosh_params.zero_g_wall_drag_s_inv =
        nb::cast<double>(dsl.attr("zero_g_wall_drag_s_inv"));
    runner.dual_slosh_params.wall_confinement_angle_rad =
        nb::cast<double>(dsl.attr("wall_confinement_angle_rad"));
    runner.dual_slosh_params.wall_confinement_radius_frac =
        nb::cast<double>(dsl.attr("wall_confinement_radius_frac"));
    runner.dual_slosh_params.wall_stiffness_s_inv2 =
        nb::cast<double>(dsl.attr("wall_stiffness_s_inv2"));
    runner.dual_slosh_params.wall_damping_s_inv = nb::cast<double>(dsl.attr("wall_damping_s_inv"));
    runner.dual_slosh_params.wall_ramp_width_m = nb::cast<double>(dsl.attr("wall_ramp_width_m"));
    runner.dual_slosh_params.maximum_mode_force_n =
        nb::cast<double>(dsl.attr("maximum_mode_force_n"));
    runner.dual_slosh_params.min_pendulum_length_m =
        nb::cast<double>(dsl.attr("min_pendulum_length_m"));
    runner.dual_slosh_params.max_pendulum_length_m =
        nb::cast<double>(dsl.attr("max_pendulum_length_m"));
    runner.dual_slosh_params.dome_depth_m =
        runner.vehicle.use_v60_core_physics ? dtg.common_bulkhead_dome_depth_m : 0.0;

    nb::object srp_s = plant_obj.attr("srp_settings");
    runner.srp_settings.mach_low = nb::cast<double>(srp_s.attr("mach_low"));
    runner.srp_settings.mach_high = nb::cast<double>(srp_s.attr("mach_high"));
    runner.srp_settings.retro_speed_low_m_s = nb::cast<double>(srp_s.attr("retro_speed_low_m_s"));
    runner.srp_settings.retro_speed_high_m_s = nb::cast<double>(srp_s.attr("retro_speed_high_m_s"));
    runner.srp_settings.eta_min = nb::cast<double>(srp_s.attr("eta_min"));
    runner.srp_settings.eta_max = nb::cast<double>(srp_s.attr("eta_max"));
    runner.srp_settings.ct_drag_knee = nb::cast<double>(srp_s.attr("ct_drag_knee"));
    runner.srp_settings.ct_cp_knee = nb::cast<double>(srp_s.attr("ct_cp_knee"));
    runner.srp_settings.max_cp_shift_m = nb::cast<double>(srp_s.attr("max_cp_shift_m"));
    runner.srp_settings.shield_scale = nb::cast<double>(srp_s.attr("shield_scale"));
    runner.srp_settings.buffet_enabled = nb::cast<bool>(srp_s.attr("buffet_enabled"));
    runner.srp_settings.cm_rms_peak = nb::cast<double>(srp_s.attr("cm_rms_peak"));
    runner.srp_settings.buffet_f_low_hz = nb::cast<double>(srp_s.attr("buffet_f_low_hz"));
    runner.srp_settings.buffet_f_high_hz = nb::cast<double>(srp_s.attr("buffet_f_high_hz"));

    nb::object flex_s = plant_obj.attr("flex_settings");
    runner.flex_settings.dt_flex_s = nb::cast<double>(flex_s.attr("dt_flex_s"));
    runner.flex_settings.imu_station_m = nb::cast<double>(flex_s.attr("imu_station_m"));
    runner.flex_settings.freq_mode1_scale = nb::cast<double>(flex_s.attr("freq_mode1_scale"));
    runner.flex_settings.freq_mode2_scale = nb::cast<double>(flex_s.attr("freq_mode2_scale"));
    runner.flex_settings.damping_scale = nb::cast<double>(flex_s.attr("damping_scale"));
    runner.flex_settings.ascent_f1_full_hz = nb::cast<double>(flex_s.attr("ascent_f1_full_hz"));
    runner.flex_settings.ascent_f1_meco_hz = nb::cast<double>(flex_s.attr("ascent_f1_meco_hz"));
    runner.flex_settings.ascent_f2_full_hz = nb::cast<double>(flex_s.attr("ascent_f2_full_hz"));
    runner.flex_settings.ascent_f2_meco_hz = nb::cast<double>(flex_s.attr("ascent_f2_meco_hz"));
    runner.flex_settings.ascent_zeta1 = nb::cast<double>(flex_s.attr("ascent_zeta1"));
    runner.flex_settings.ascent_zeta2 = nb::cast<double>(flex_s.attr("ascent_zeta2"));
    runner.flex_settings.booster_f1_sep_hz = nb::cast<double>(flex_s.attr("booster_f1_sep_hz"));
    runner.flex_settings.booster_f1_empty_hz = nb::cast<double>(flex_s.attr("booster_f1_empty_hz"));
    runner.flex_settings.booster_f2_sep_hz = nb::cast<double>(flex_s.attr("booster_f2_sep_hz"));
    runner.flex_settings.booster_f2_empty_hz = nb::cast<double>(flex_s.attr("booster_f2_empty_hz"));
    runner.flex_settings.booster_zeta1 = nb::cast<double>(flex_s.attr("booster_zeta1"));
    runner.flex_settings.booster_zeta2 = nb::cast<double>(flex_s.attr("booster_zeta2"));
    if (runner.flags.flex_body) {
        nb::object flex_mod = nb::module_::import_("dm100_3d.physics.flex_3d");
        nb::object pmat_obj =
            runner.vehicle.use_v60_core_physics
                ? flex_mod.attr("get_stage_sep_projection")(
                      runner.vehicle.body_length_m + runner.vehicle.upper_length_m,
                      runner.vehicle.body_length_m
                  )
                : flex_mod.attr("_SEP_PROJ_33_TO_24");
        auto pmat = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(pmat_obj);
        const double* pp = pmat.data();
        runner.flex_settings.sep_proj_33_to_24 = {pp[0], pp[1], pp[2], pp[3]};
    }

    // Bind RNG streams (L15.5 pure C++20 Philox4x64-10 when use_philox_rng=True; else chunked NumPy PCG64)
    const bool use_philox = runner.flags.use_philox_rng;
    const auto plant_seed_u64 =
        static_cast<std::uint64_t>(nb::cast<std::int64_t>(scfg.attr("seed")));
    const auto sensor_seed_u64 =
        static_cast<std::uint64_t>(nb::cast<std::int64_t>(scfg.attr("sensor_seed")));
    const bool v1_mixed = (!runner.flags.sensors_v2) && (runner.plant_sensor_cfg.dropout_rate > 0.0);
    std::unique_ptr<plant::IRngStream> sensor_rng_stream;
    if (use_philox) {
        sensor_rng_stream = std::make_unique<plant::PhiloxRngStream>(sensor_seed_u64, 1ULL);
    } else {
        sensor_rng_stream =
            std::make_unique<ChunkedNumpyRng>(plant_obj.attr("sensor_rng"), v1_mixed);
    }
    runner.sensor_rng = sensor_rng_stream.get();

    std::unique_ptr<plant::IRngStream> dryden_rng_stream;
    nb::object dry_obj = plant_obj.attr("dryden_turbulence");
    if (!dry_obj.is_none()) {
        runner.has_dryden = true;
        if (use_philox) {
            dryden_rng_stream = std::make_unique<plant::PhiloxRngStream>(plant_seed_u64, 2ULL);
        } else {
            dryden_rng_stream = std::make_unique<ChunkedNumpyRng>(dry_obj.attr("_rng"), false);
        }
        nb::object ds = dry_obj.attr("settings");
        plant::DrydenSettingsCpp dsc{};
        dsc.sigma_m_s = nb::cast<double>(ds.attr("sigma_m_s"));
        dsc.min_altitude_m = nb::cast<double>(ds.attr("min_altitude_m"));
        dsc.min_airspeed_m_s = nb::cast<double>(ds.attr("min_airspeed_m_s"));
        dsc.taper_start_alt_m = nb::cast<double>(ds.attr("taper_start_alt_m"));
        dsc.taper_end_alt_m = nb::cast<double>(ds.attr("taper_end_alt_m"));
        dsc.sigma_clip_mult = nb::cast<double>(ds.attr("sigma_clip_mult"));
        dsc.jet_shear_peak_m_s = nb::cast<double>(ds.attr("jet_shear_peak_m_s"));
        dsc.jet_shear_azimuth_deg = nb::cast<double>(ds.attr("jet_shear_azimuth_deg"));
        dsc.jet_shear_alt_m = nb::cast<double>(ds.attr("jet_shear_alt_m"));
        dsc.jet_shear_thickness_m = nb::cast<double>(ds.attr("jet_shear_thickness_m"));
        dsc.use_wind_frame_v70 =
            runner.flags.use_v70_global_env || nb::cast<bool>(ds.attr("use_wind_frame_v70"));
        dsc.ref_span_m = nb::cast<double>(ds.attr("ref_span_m"));
        runner.dryden.init(dsc, dryden_rng_stream.get());
    }

    std::unique_ptr<plant::IRngStream> srp_rng_stream;
    nb::object srp_buf_obj = plant_obj.attr("srp_buffet_filter");
    if (!srp_buf_obj.is_none()) {
        runner.has_srp_buffet = true;
        if (use_philox) {
            srp_rng_stream = std::make_unique<plant::PhiloxRngStream>(plant_seed_u64, 3ULL);
        } else {
            srp_rng_stream = std::make_unique<ChunkedNumpyRng>(srp_buf_obj.attr("_rng"), false);
        }
        runner.srp_buffet.init(
            srp_rng_stream.get(),
            runner.srp_settings.buffet_f_low_hz,
            runner.srp_settings.buffet_f_high_hz
        );
    }

    nb::object fm_obj = plant_obj.attr("fault_model");
    if (!fm_obj.is_none()) {
        runner.has_fault_model = true;
        nb::object fms = fm_obj.attr("settings");
        plant::FaultSettingsCpp fsc{};
        fsc.engine_thrust_bias_7 = read_vec_v22<7>(fms.attr("engine_thrust_bias_7"));
        fsc.engine_ign_delay_s_7 = read_vec_v22<7>(fms.attr("engine_ign_delay_s_7"));
        fsc.side_load_peak_n = nb::cast<double>(fms.attr("side_load_peak_n"));
        fsc.side_load_duration_s = nb::cast<double>(fms.attr("side_load_duration_s"));
        if (!fms.attr("engine_out_index").is_none()) {
            fsc.engine_out_index = nb::cast<int>(fms.attr("engine_out_index"));
        }
        if (!fms.attr("engine_out_time_s").is_none()) {
            fsc.has_engine_out_time = true;
            fsc.engine_out_time_s = nb::cast<double>(fms.attr("engine_out_time_s"));
        }
        if (!fms.attr("engine_out_phase").is_none()) {
            fsc.has_engine_out_phase = true;
            fsc.engine_out_phase = str_to_phase(nb::cast<std::string>(fms.attr("engine_out_phase")));
        }
        fsc.engine_out_phase_elapsed_s = nb::cast<double>(fms.attr("engine_out_phase_elapsed_s"));
        fsc.engine_out_spindown_tau_s = nb::cast<double>(fms.attr("engine_out_spindown_tau_s"));
        if (!fms.attr("fin_jam_index").is_none()) {
            fsc.fin_jam_index = nb::cast<int>(fms.attr("fin_jam_index"));
        }
        if (!fms.attr("fin_jam_time_s").is_none()) {
            fsc.has_fin_jam_time = true;
            fsc.fin_jam_time_s = nb::cast<double>(fms.attr("fin_jam_time_s"));
        }
        if (!fms.attr("fin_jam_phase").is_none()) {
            fsc.has_fin_jam_phase = true;
            fsc.fin_jam_phase = str_to_phase(nb::cast<std::string>(fms.attr("fin_jam_phase")));
        }
        fsc.fin_jam_phase_elapsed_s = nb::cast<double>(fms.attr("fin_jam_phase_elapsed_s"));
        if (!fms.attr("fin_jam_angle_deg").is_none()) {
            fsc.has_fin_jam_angle = true;
            fsc.fin_jam_angle_deg = nb::cast<double>(fms.attr("fin_jam_angle_deg"));
        }
        fsc.throttle_valve_tau_scale = nb::cast<double>(fms.attr("throttle_valve_tau_scale"));
        if (!fms.attr("throttle_valve_fault_time_s").is_none()) {
            fsc.has_tv_fault_time = true;
            fsc.tv_fault_time_s = nb::cast<double>(fms.attr("throttle_valve_fault_time_s"));
        }
        if (!fms.attr("throttle_valve_fault_phase").is_none()) {
            fsc.has_tv_fault_phase = true;
            fsc.tv_fault_phase = str_to_phase(nb::cast<std::string>(fms.attr("throttle_valve_fault_phase")));
        }
        fsc.tv_fault_phase_elapsed_s = nb::cast<double>(fms.attr("throttle_valve_fault_phase_elapsed_s"));
        fsc.tv_fault_tau_scale = nb::cast<double>(fms.attr("throttle_valve_fault_tau_scale"));
        if (!fms.attr("throttle_stuck_index").is_none()) {
            fsc.throttle_stuck_index = nb::cast<int>(fms.attr("throttle_stuck_index"));
        }
        if (!fms.attr("throttle_stuck_time_s").is_none()) {
            fsc.has_ts_time = true;
            fsc.ts_time_s = nb::cast<double>(fms.attr("throttle_stuck_time_s"));
        }
        if (!fms.attr("throttle_stuck_phase").is_none()) {
            fsc.has_ts_phase = true;
            fsc.ts_phase = str_to_phase(nb::cast<std::string>(fms.attr("throttle_stuck_phase")));
        }
        fsc.ts_phase_elapsed_s = nb::cast<double>(fms.attr("throttle_stuck_phase_elapsed_s"));
        if (!fms.attr("throttle_stuck_value").is_none()) {
            fsc.has_ts_value = true;
            fsc.ts_value = nb::cast<double>(fms.attr("throttle_stuck_value"));
        }
        const auto az7 = read_vec_v22<7>(fm_obj.attr("_eng_pulse_az"));
        runner.fault_model.init(veh, fsc, az7);
    }

    std::unique_ptr<plant::IRngStream> sv2_rng_stream;
    nb::object sv2_obj = plant_obj.attr("sensors_v2");
    if (!sv2_obj.is_none()) {
        runner.has_sensors_v2 = true;
        if (use_philox) {
            sv2_rng_stream = std::make_unique<plant::PhiloxRngStream>(sensor_seed_u64, 4ULL);
        } else {
            sv2_rng_stream = std::make_unique<ChunkedNumpyRng>(sv2_obj.attr("_rng"), false);
        }
        nb::object ss = sv2_obj.attr("settings");
        plant::SensorV2SettingsCpp svs{};
        svs.imu_rate_hz = nb::cast<double>(ss.attr("imu_rate_hz"));
        svs.aa_cutoff_hz = nb::cast<double>(ss.attr("aa_cutoff_hz"));
        svs.gyro_arw_scale = nb::cast<double>(ss.attr("gyro_arw_scale"));
        svs.accel_vrw_scale = nb::cast<double>(ss.attr("accel_vrw_scale"));
        svs.thrust_vib_rms_m_s2 = nb::cast<double>(ss.attr("thrust_vib_rms_m_s2"));
        svs.gps_blackout_duration_s = nb::cast<double>(ss.attr("gps_blackout_duration_s"));
        svs.gps_blackout_heat_flux_w_m2 = nb::cast<double>(ss.attr("gps_blackout_heat_flux_w_m2"));
        svs.gps_blackout_alt_min_m = nb::cast<double>(ss.attr("gps_blackout_alt_min_m"));
        svs.gps_blackout_alt_max_m = nb::cast<double>(ss.attr("gps_blackout_alt_max_m"));
        svs.star_tracker_noise_deg = nb::cast<double>(ss.attr("star_tracker_noise_deg"));
        svs.radar_max_alt_m = nb::cast<double>(ss.attr("radar_max_alt_m"));
        svs.radar_max_tilt_deg = nb::cast<double>(ss.attr("radar_max_tilt_deg"));
        svs.radar_sigma_m = nb::cast<double>(ss.attr("radar_sigma_m"));
        svs.radar_alt_noise_scale = nb::cast<double>(ss.attr("radar_alt_noise_scale"));
        svs.chamber_p_tau_s = nb::cast<double>(ss.attr("chamber_p_tau_s"));
        svs.chamber_p_noise_std = nb::cast<double>(ss.attr("chamber_p_noise_std"));
        svs.fin_resolver_noise_deg = nb::cast<double>(ss.attr("fin_resolver_noise_deg"));
        svs.prop_gauge_noise_kg = nb::cast<double>(ss.attr("prop_gauge_noise_kg"));
        svs.pad_radius_m = nb::cast<double>(ss.attr("pad_radius_m"));
        const auto* imu_cpp = nb::cast<const sys::ImuFilter500HzCpp*>(sv2_obj.attr("_cpp_imu"));
        runner.sensors_v2.init(svs, runner.plant_sensor_cfg, *imu_cpp, sv2_rng_stream.get());
    }

    runner.airframe_mass_offset_kg = nb::cast<double>(plant_obj.attr("airframe_mass_offset_kg"));
    runner.actual_dry_mass_kg = nb::cast<double>(plant_obj.attr("actual_dry_mass_kg"));
    runner.engine_tau_s = nb::cast<double>(plant_obj.attr("engine_tau_s"));
    runner.main_prop_kg = nb::cast<double>(plant_obj.attr("main_prop_kg"));
    runner.rcs_prop_kg = nb::cast<double>(plant_obj.attr("rcs_prop_kg"));

    PythonSepOrbitAdapter orbit_adapter(plant_obj);
    runner.orbit_cb = &orbit_adapter;

    const Vec3 p0_com = read_vec_v22<3>(plant_obj.attr("_last_gps_pos"));
    const Vec3 acc0 = read_vec_v22<3>(plant_obj.attr("_last_accel_body"));
    runner.prepare_queues_and_init_state(p0_com, acc0[2]);

    // 3. Execute entire 50 Hz closed-loop mission in pure C++20!
    const plant::EpisodeResultCpp r = runner.run();

    // 4. Sync final state back to Python `plant_obj`, `plant_obj.body`, and `ctrl_obj`
    nb::object cfg_mod = nb::module_::import_("dm100_3d.config");
    nb::object body_obj = plant_obj.attr("body");
    body_obj.attr("gear_extension") = runner.body.gear_extension;
    body_obj.attr("upper_attached") = runner.body.upper_attached;
    body_obj.attr("struts_active") = runner.body.struts_active;
    body_obj.attr("current_mass_props") = cfg_mod.attr("MassProperties3D")(
        nb::arg("total_mass_kg") = runner.body.current_mp.total_mass_kg,
        nb::arg("cg_station_m") = runner.body.current_mp.cg_station_m,
        nb::arg("inertia_diag_kg_m2") = std::make_tuple(
            runner.body.current_mp.inertia_diag_kg_m2[0],
            runner.body.current_mp.inertia_diag_kg_m2[1],
            runner.body.current_mp.inertia_diag_kg_m2[2]
        ),
        nb::arg("fuel_height_m") = runner.body.current_mp.fuel_height_m
    );

    plant_obj.attr("outcome") = r.outcome;
    plant_obj.attr("phase") = phase_to_str(r.phase);
    plant_obj.attr("mission_mode") = mission_mode_to_str(r.mission_mode);
    plant_obj.attr("fdir_state") = fdir_state_to_str(r.fdir_state);
    plant_obj.attr("time_s") = r.time_s;
    plant_obj.attr("upper_attached") = r.upper_attached;
    plant_obj.attr("on_pad") = r.on_pad;
    plant_obj.attr("main_prop_kg") = r.main_prop_kg;
    plant_obj.attr("rcs_prop_kg") = r.rcs_prop_kg;
    plant_obj.attr("gear_extension") = r.gear_extension;
    plant_obj.attr("fin_extension") = r.fin_extension;
    plant_obj.attr("fin_deflection") =
        std::vector<double>{r.fin_deflection[0], r.fin_deflection[1], r.fin_deflection[2], r.fin_deflection[3]};
    plant_obj.attr("gimbal") = std::vector<double>{r.gimbal[0], r.gimbal[1]};
    plant_obj.attr("engine_throttle") = r.engine_throttle;
    plant_obj.attr("active_engines") = r.active_engines;
    plant_obj.attr("restarts_used") = r.restarts_used;

    plant_obj.attr("max_q_pa") = r.max_q_pa;
    plant_obj.attr("max_heat_flux_w_m2") = r.max_heat_flux_w_m2;
    plant_obj.attr("max_q_alpha_kpa_deg") = r.max_q_alpha_kpa_deg;
    plant_obj.attr("max_ascent_high_q_alpha_deg") = r.max_ascent_high_q_alpha_deg;
    plant_obj.attr("max_hqa_time_s") = r.max_hqa_time_s;
    plant_obj.attr("max_hqa_alt_m") = r.max_hqa_alt_m;
    plant_obj.attr("max_hqa_q_pa") = r.max_hqa_q_pa;
    plant_obj.attr("max_hqa_mach") = r.max_hqa_mach;
    plant_obj.attr("max_hqa_vz_m_s") = r.max_hqa_vz_m_s;
    plant_obj.attr("max_fts_time_s") = r.max_fts_time_s;
    plant_obj.attr("max_fts_alt_m") = r.max_fts_alt_m;
    plant_obj.attr("max_fts_q_pa") = r.max_fts_q_pa;
    plant_obj.attr("max_ascent_axial_g") = r.max_ascent_axial_g;
    plant_obj.attr("max_recovery_g") = r.max_recovery_g;
    plant_obj.attr("max_rate_deg_s") = r.max_rate_deg_s;
    plant_obj.attr("max_accel_deg_s2") = r.max_accel_deg_s2;
    plant_obj.attr("max_accel_time_s") = r.max_accel_time_s;
    plant_obj.attr("max_accel_phase") = phase_to_str(r.max_accel_phase);
    plant_obj.attr("max_accel_q_pa") = r.max_accel_q_pa;
    plant_obj.attr("max_accel_alt_m") = r.max_accel_alt_m;
    plant_obj.attr("max_accel_axes_deg_s2") = std::make_tuple(
        r.max_accel_axes_deg_s2[0], r.max_accel_axes_deg_s2[1], r.max_accel_axes_deg_s2[2]
    );
    plant_obj.attr("max_accel_omega_deg_s") = std::make_tuple(
        r.max_accel_omega_deg_s[0], r.max_accel_omega_deg_s[1], r.max_accel_omega_deg_s[2]
    );
    plant_obj.attr("max_accel_tau_total_nm") = std::make_tuple(
        r.max_accel_tau_total_nm[0], r.max_accel_tau_total_nm[1], r.max_accel_tau_total_nm[2]
    );
    plant_obj.attr("max_accel_tau_fin_nm") = std::make_tuple(
        r.max_accel_tau_fin_nm[0], r.max_accel_tau_fin_nm[1], r.max_accel_tau_fin_nm[2]
    );
    plant_obj.attr("max_accel_tau_rcs_nm") = std::make_tuple(
        r.max_accel_tau_rcs_nm[0], r.max_accel_tau_rcs_nm[1], r.max_accel_tau_rcs_nm[2]
    );
    plant_obj.attr("max_accel_fin_deg") = std::make_tuple(
        r.max_accel_fin_deg[0], r.max_accel_fin_deg[1], r.max_accel_fin_deg[2], r.max_accel_fin_deg[3]
    );
    plant_obj.attr("max_accel_cmd_fin_deg") = std::make_tuple(
        r.max_accel_cmd_fin_deg[0],
        r.max_accel_cmd_fin_deg[1],
        r.max_accel_cmd_fin_deg[2],
        r.max_accel_cmd_fin_deg[3]
    );
    plant_obj.attr("max_accel_roll_deg") = r.max_accel_roll_deg;
    nb::dict ph_acc;
    for (int i = 0; i < 8; ++i) {
        if (r.phase_max_accel_seen[static_cast<std::size_t>(i)]) {
            ph_acc[phase_to_str(static_cast<abi::PhaseId>(i))] =
                r.phase_max_accel_deg_s2[static_cast<std::size_t>(i)];
        }
    }
    plant_obj.attr("phase_max_accel_deg_s2") = ph_acc;

    plant_obj.attr("max_roll_deg") = r.max_roll_deg;
    plant_obj.attr("max_gimbal_deg") = r.max_gimbal_deg;
    plant_obj.attr("max_fin_hinge_nm") = r.max_fin_hinge_nm;
    plant_obj.attr("max_leg_stroke_m") = r.max_leg_stroke_m;
    plant_obj.attr("max_leg_force_n") = r.max_leg_force_n;
    plant_obj.attr("max_contact_load_g") = r.max_contact_load_g;
    plant_obj.attr("body_ground_collision") = r.body_ground_collision;
    plant_obj.attr("post_contact_max_tilt_deg") = r.post_contact_max_tilt_deg;
    if (r.standing_stable < 0) {
        plant_obj.attr("standing_stable") = nb::none();
    } else {
        plant_obj.attr("standing_stable") = (r.standing_stable != 0);
    }
    plant_obj.attr("feed_inventory_ok") = r.feed_inventory_ok;
    plant_obj.attr("slosh_domain_ok") = r.slosh_domain_ok;

    plant_obj.attr("peak_srp_drag_reduction") = r.peak_srp_drag_reduction;
    plant_obj.attr("peak_ground_effect_n") = r.peak_ground_effect_n;
    plant_obj.attr("peak_dual_slosh_force_n") = r.peak_dual_slosh_force_n;
    plant_obj.attr("max_flex_tip_deflection_m") = r.max_flex_tip_deflection_m;
    plant_obj.attr("max_bending_moment_nm") = r.max_bending_moment_nm;
    plant_obj.attr("min_buckling_ms") = r.min_buckling_ms;
    plant_obj.attr("peak_mode_accel_bending_nm") = r.peak_mode_accel_bending_nm;
    plant_obj.attr("gps_blackout_total_s") = r.gps_blackout_total_s;
    plant_obj.attr("fault_transient_peak_accel_deg_s2") = r.fault_transient_peak_accel_deg_s2;
    plant_obj.attr("asds_touchdown_deck_tilt_deg") = r.asds_touchdown_deck_tilt_deg;
    plant_obj.attr("asds_touchdown_heave_m") = r.asds_touchdown_heave_m;
    plant_obj.attr("asds_touchdown_heave_vel_m_s") = r.asds_touchdown_heave_vel_m_s;
    plant_obj.attr("asds_ocean_contact") = r.asds_ocean_contact;
    plant_obj.attr("octagrabber_engaged") = r.octagrabber_engaged;
    plant_obj.attr("octagrabber_engage_time_s") =
        r.octagrabber_engaged ? nb::cast(r.octagrabber_engage_time_s) : nb::none();
    plant_obj.attr("hold_down_clamped") = r.hold_down_clamped;
    plant_obj.attr("pad_abort_triggered") = r.pad_abort_triggered;
    plant_obj.attr("min_tower_clearance_m") = r.min_tower_clearance_m;
    plant_obj.attr("ullage_burns_completed") = r.ullage_burns_completed;
    plant_obj.attr("ullage_vapor_ingestion_events") = r.ullage_vapor_ingestion_events;
    plant_obj.attr("peak_pogo_g") = r.peak_pogo_g;
    plant_obj.attr("peak_tps_temp_k") = r.peak_tps_temp_k;
    plant_obj.attr("total_heat_load_mj_m2") = r.total_heat_load_mj_m2;
    plant_obj.attr("max_fts_corridor_err_m") = r.max_fts_corridor_err_m;
    plant_obj.attr("chopstick_engaged") = r.chopstick_engaged;
    plant_obj.attr("chopstick_caught_stable") = r.chopstick_caught_stable;
    plant_obj.attr("chopstick_max_arm_stroke_m") = r.chopstick_max_arm_stroke_m;
    plant_obj.attr("chopstick_max_pin_load_n") = r.chopstick_max_pin_load_n;
    plant_obj.attr("chopstick_contact_pos_err_m") = r.chopstick_contact_pos_err_m;
    plant_obj.attr("chopstick_contact_vz_m_s") = r.chopstick_contact_vz_m_s;
    plant_obj.attr("chopstick_contact_tilt_deg") = r.chopstick_contact_tilt_deg;
    plant_obj.attr("sep_clearance_at_s2_ignition_m") = r.sep_clearance_at_s2_ignition_m;
    plant_obj.attr("peak_stage2_plume_force_n") = r.peak_stage2_plume_force_n;
    plant_obj.attr("peak_rcs_xy_nm") = r.peak_rcs_xy_nm;
    plant_obj.attr("peak_landing_rcs_xy_nm") = r.peak_landing_rcs_xy_nm;
    plant_obj.attr("rcs_pwm_pulse_count") = r.rcs_pwm_pulse_count;
    plant_obj.attr("peak_leg_aero_drag_n") = r.peak_leg_aero_drag_n;
    plant_obj.attr("peak_tps_nozzle_k") = r.peak_tps_nozzle_k;
    plant_obj.attr("peak_tps_fin_le_k") = r.peak_tps_fin_le_k;
    plant_obj.attr("peak_tps_interstage_k") = r.peak_tps_interstage_k;
    plant_obj.attr("peak_tps_tank_wall_k") = r.peak_tps_tank_wall_k;
    plant_obj.attr("total_cryo_boiloff_kg") = r.total_cryo_boiloff_kg;
    plant_obj.attr("min_ullage_temp_k") = r.min_ullage_temp_k;
    plant_obj.attr("total_chilldown_bleed_kg") = r.total_chilldown_bleed_kg;
    plant_obj.attr("peak_iop_force_n") = r.peak_iop_force_n;
    plant_obj.attr("peak_summerfield_sideload_n") = r.peak_summerfield_sideload_n;
    plant_obj.attr("peak_plasma_freq_ghz") = r.peak_plasma_freq_ghz;
    plant_obj.attr("peak_s2_plume_heat_w_m2") = r.peak_s2_plume_heat_w_m2;
    plant_obj.attr("min_ground_rho_ratio") = r.min_ground_rho_ratio;
    plant_obj.attr("peak_p_lox_bar") = r.peak_p_lox_bar;
    plant_obj.attr("min_p_lox_bar") = r.min_p_lox_bar;
    plant_obj.attr("peak_p_ch4_bar") = r.peak_p_ch4_bar;
    plant_obj.attr("min_p_ch4_bar") = r.min_p_ch4_bar;
    plant_obj.attr("final_p_lox_bar") = r.final_p_lox_bar;
    plant_obj.attr("final_p_ch4_bar") = r.final_p_ch4_bar;
    plant_obj.attr("min_npsha_m") = r.min_npsha_m;
    plant_obj.attr("cavitation_events") = r.cavitation_events;
    plant_obj.attr("total_vented_kg") = r.total_vented_kg;
    plant_obj.attr("passivation_completed") = r.passivation_completed;
    plant_obj.attr("peak_ali_inner_wall_k") = r.peak_ali_inner_wall_k;
    plant_obj.attr("cork_pyrolysis_absorbed_mj_m2") = r.cork_pyrolysis_absorbed_mj_m2;
    plant_obj.attr("peak_s2_sidewall_heat_w_m2") = r.peak_s2_sidewall_heat_w_m2;
    plant_obj.attr("peak_ground_vortex_n") = r.peak_ground_vortex_n;
    plant_obj.attr("max_radial_scrub_m") = r.max_radial_scrub_m;
    plant_obj.attr("max_strut_binding_ratio") = r.max_strut_binding_ratio;
    plant_obj.attr("flight_fatigue_damage_d") = r.flight_fatigue_damage_d;
    plant_obj.attr("peak_torsion_deg") = r.peak_torsion_deg;
    plant_obj.attr("barge_dp_drift_m") = r.barge_dp_drift_m;
    plant_obj.attr("barge_dp_power_kw") = r.barge_dp_power_kw;
    plant_obj.attr("barge_peak_impact_heave_dip_m") = r.barge_peak_impact_heave_dip_m;
    plant_obj.attr("barge_peak_impact_heel_deg") = r.barge_peak_impact_heel_deg;
    plant_obj.attr("peak_slosh_mode2_freq_hz") = r.peak_slosh_mode2_freq_hz;
    plant_obj.attr("srp_spm_active") = r.srp_spm_active;
    plant_obj.attr("climb_duration_s") = r.climb_duration_s;
    plant_obj.attr("hover_duration_s") = r.hover_duration_s;
    plant_obj.attr("crawl_duration_s") = r.crawl_duration_s;
    plant_obj.attr("landing_burn_duration_s") = r.landing_burn_duration_s;
    plant_obj.attr("leg_deploy_start_time_s") =
        r.has_leg_deploy_start ? nb::cast(r.leg_deploy_start_time_s) : nb::none();
    plant_obj.attr("peak_glide_alpha_deg") = r.peak_glide_alpha_deg;
    plant_obj.attr("subsonic_glide_alpha_sum") = r.subsonic_glide_alpha_sum;
    plant_obj.attr("subsonic_glide_ticks") = r.subsonic_glide_ticks;
    {
        nb::object body_py = plant_obj.attr("body");
        nb::list crush_l;
        for (int i = 0; i < 4; ++i) crush_l.append(runner.body.leg_plastic_crush_m[i]);
        body_py.attr("leg_plastic_crush_m") = crush_l;
        body_py.attr("lockout_blend") = runner.body.lockout_blend;
    }

    if (!fm_obj.is_none()) {
        if (r.has_eo_triggered) fm_obj.attr("engine_out_triggered_time_s") = r.engine_out_triggered_time_s;
        if (r.has_fj_triggered) fm_obj.attr("fin_jam_triggered_time_s") = r.fin_jam_triggered_time_s;
        if (r.has_tv_fault_triggered) fm_obj.attr("throttle_valve_fault_triggered_time_s") = r.tv_fault_triggered_time_s;
        if (r.has_ts_triggered) fm_obj.attr("throttle_stuck_triggered_time_s") = r.ts_triggered_time_s;
    }

    if (r.separation_record.occurred) {
        nb::dict ch;
        ch["altitude"] = r.separation_record.checks[0];
        ch["speed"] = r.separation_record.checks[1];
        ch["dynamic_pressure"] = r.separation_record.checks[2];
        ch["angular_rate"] = r.separation_record.checks[3];
        ch["alpha"] = r.separation_record.checks[4];
        ch["main_reserve"] = r.separation_record.checks[5];
        ch["main_engine_off"] = r.separation_record.checks[6];
        ch["after_observed_max_q"] = r.separation_record.checks[7];
        nb::dict sr;
        sr["time_s"] = r.separation_record.time_s;
        sr["altitude_m"] = r.separation_record.altitude_m;
        sr["speed_m_s"] = r.separation_record.speed_m_s;
        sr["main_propellant_kg"] = r.separation_record.main_propellant_kg;
        sr["pos_enu_m"] = std::make_tuple(
            r.separation_record.pos_enu_m[0],
            r.separation_record.pos_enu_m[1],
            r.separation_record.pos_enu_m[2]
        );
        sr["vel_enu_m_s"] = std::make_tuple(
            r.separation_record.vel_enu_m_s[0],
            r.separation_record.vel_enu_m_s[1],
            r.separation_record.vel_enu_m_s[2]
        );
        sr["checks_before_separation"] = ch;
        sr["linear_momentum_residual_kg_m_s"] = r.separation_record.linear_momentum_residual_kg_m_s;
        plant_obj.attr("separation_record") = sr;
        plant_obj.attr("separation_time_s") = r.separation_time_s;
    }

    if (r.has_touchdown_time) {
        plant_obj.attr("touchdown_time_s") = r.touchdown_time_s;
    }
    if (r.first_contact_record.occurred) {
        const auto& fc = r.first_contact_record;
        nb::dict crit;
        if (fc.is_abort_criteria) {
            crit["vertical_foot_speed"] = fc.criteria[1];
            crit["horizontal_foot_speed"] = fc.criteria[2];
            crit["tilt"] = fc.criteria[3];
            crit["angular_rate"] = fc.criteria[4];
            crit["main_propellant"] = fc.criteria[5];
            crit["rcs_propellant"] = fc.criteria[6];
            crit["gear_deployed"] = fc.criteria[7];
        } else {
            crit["position"] = fc.criteria[0];
            crit["vertical_foot_speed"] = fc.criteria[1];
            crit["horizontal_foot_speed"] = fc.criteria[2];
            crit["tilt"] = fc.criteria[3];
            crit["angular_rate"] = fc.criteria[4];
            crit["main_propellant"] = fc.criteria[5];
            crit["rcs_propellant"] = fc.criteria[6];
            crit["gear_deployed"] = fc.criteria[7];
            crit["feet_on_pad"] = fc.criteria[8];
        }
        nb::dict fcd;
        fcd["time_s"] = fc.time_s;
        fcd["pos_xy_m"] = std::make_tuple(fc.pos_xy_m[0], fc.pos_xy_m[1]);
        fcd["position_error_m"] = fc.position_error_m;
        fcd["vertical_foot_speed_m_s"] = fc.vertical_foot_speed_m_s;
        fcd["horizontal_foot_speed_m_s"] = fc.horizontal_foot_speed_m_s;
        fcd["pad_normal_speed_m_s"] = fc.pad_normal_speed_m_s;
        fcd["pad_tangent_speed_m_s"] = fc.pad_tangent_speed_m_s;
        fcd["tilt_deg"] = fc.tilt_deg;
        fcd["tilt_pad_deg"] = fc.tilt_pad_deg;
        fcd["contact_rate_deg_s"] = fc.contact_rate_deg_s;
        fcd["criteria"] = crit;
        plant_obj.attr("first_contact_record") = fcd;
    }

    nb::dict pstats;
    for (int i = 0; i < 8; ++i) {
        const auto& ps = r.phase_stats[static_cast<std::size_t>(i)];
        if (ps.seen) {
            nb::dict d;
            d["start_s"] = ps.start_s;
            d["end_s"] = ps.end_s;
            d["max_throttle"] = ps.max_throttle;
            d["max_throttle_cmd"] = ps.max_throttle_cmd;
            d["steps"] = ps.steps;
            d["start_prop_kg"] = ps.start_prop_kg;
            d["end_prop_kg"] = ps.end_prop_kg;
            d["start_q_pa"] = ps.start_q_pa;
            d["max_q_pa"] = ps.max_q_pa;
            pstats[phase_to_str(static_cast<abi::PhaseId>(i))] = d;
        }
    }
    plant_obj.attr("phase_stats") = pstats;
    if (r.has_lb_ign_diag || r.has_vb_handoff_diag) {
        nb::dict fd;
        if (r.has_lb_ign_diag) {
            fd["lb_ign_time_s"] = r.lb_ign_time_s;
            fd["lb_ign_h_m"] = r.lb_ign_h_m;
            fd["lb_ign_pos_xy_m"] = std::make_tuple(r.lb_ign_pos_xy_m[0], r.lb_ign_pos_xy_m[1]);
            fd["lb_ign_vel_enu_m_s"] = std::make_tuple(
                r.lb_ign_vel_enu_m_s[0], r.lb_ign_vel_enu_m_s[1], r.lb_ign_vel_enu_m_s[2]
            );
            fd["lb_ign_prop_kg"] = r.lb_ign_prop_kg;
        }
        if (r.has_vb_handoff_diag) {
            fd["vb_handoff_time_s"] = r.vb_handoff_time_s;
            fd["vb_handoff_h_m"] = r.vb_handoff_h_m;
            fd["vb_handoff_pos_xy_m"] =
                std::make_tuple(r.vb_handoff_pos_xy_m[0], r.vb_handoff_pos_xy_m[1]);
            fd["vb_handoff_vel_enu_m_s"] = std::make_tuple(
                r.vb_handoff_vel_enu_m_s[0], r.vb_handoff_vel_enu_m_s[1], r.vb_handoff_vel_enu_m_s[2]
            );
            fd["vb_handoff_tilt_deg"] = r.vb_handoff_tilt_deg;
            fd["vb_handoff_prop_kg"] = r.vb_handoff_prop_kg;
        }
        if (r.lb_gate_count > 0) {
            nb::list gl;
            for (int gi = 0; gi < r.lb_gate_count; ++gi) {
                const auto& row = r.lb_gates[static_cast<std::size_t>(gi)];
                nb::list rlist;
                for (std::size_t gj = 0; gj < row.size(); ++gj) {
                    rlist.append(row[gj]);
                }
                gl.append(rlist);
            }
            fd["lb_gates"] = gl;
        }
        if (!r.lb_trace.empty()) {
            nb::list tl;
            for (const auto& row : r.lb_trace) {
                nb::list rlist;
                for (std::size_t gj = 0; gj < row.size(); ++gj) {
                    rlist.append(row[gj]);
                }
                tl.append(rlist);
            }
            fd["lb_trace"] = tl;
        }
        plant_obj.attr("v90_flight_diag") = fd;
    }

    // Optional 50 Hz replay frames
    if (!r.replay_frames.empty()) {
        nb::object iface_mod = nb::module_::import_("dm100_3d.interfaces");
        nb::object rf_cls = iface_mod.attr("ReplayFrame3D");
        nb::list frames;
        const bool v2_replay = runner.flags.any_physics_v2() || runner.flags.gnc_v2_any;
        nb::object upper_pose_fn = plant_obj.attr("_upper_stage_pose_at");
        for (const auto& rf : r.replay_frames) {
            nb::tuple up_pair = nb::cast<nb::tuple>(upper_pose_fn(rf.time_s));
            nb::object eng_t7 = nb::none();
            nb::object flex_tip = nb::none();
            nb::object gps_blk = nb::none();
            nb::object fdir_st = nb::none();
            nb::object mpc_ms = nb::none();
            nb::object ge_f = nb::none();
            nb::object mpc_traj = nb::none();
            if (v2_replay) {
                eng_t7 = nb::cast(std::make_tuple(
                    rf.engine_throttles_7[0], rf.engine_throttles_7[1], rf.engine_throttles_7[2],
                    rf.engine_throttles_7[3], rf.engine_throttles_7[4], rf.engine_throttles_7[5],
                    rf.engine_throttles_7[6]
                ));
                flex_tip = nb::cast(std::make_tuple(rf.flex_tip_deflection_m[0], rf.flex_tip_deflection_m[1]));
                gps_blk = nb::cast(rf.gps_blackout);
                fdir_st = nb::cast(fdir_state_to_str(rf.fdir_state));
                mpc_ms = nb::cast(rf.mpc_solve_ms);
                ge_f = nb::cast(rf.ground_effect_force_n);
                if (rf.has_mpc_traj && rf.mpc_traj_len > 0) {
                    nb::list tlist;
                    for (int k = 0; k < rf.mpc_traj_len; ++k) {
                        const auto& pt = rf.mpc_traj_enu[static_cast<std::size_t>(k)];
                        tlist.append(std::make_tuple(pt[0], pt[1], pt[2]));
                    }
                    mpc_traj = nb::tuple(tlist);
                }
            }
            frames.append(rf_cls(
                nb::arg("time_s") = rf.time_s,
                nb::arg("phase") = phase_to_str(rf.phase),
                nb::arg("pos_enu_m") = std::make_tuple(rf.pos_enu_m[0], rf.pos_enu_m[1], rf.pos_enu_m[2]),
                nb::arg("quat_wxyz") = std::make_tuple(rf.quat_wxyz[0], rf.quat_wxyz[1], rf.quat_wxyz[2], rf.quat_wxyz[3]),
                nb::arg("vel_enu_m_s") = std::make_tuple(rf.vel_enu_m_s[0], rf.vel_enu_m_s[1], rf.vel_enu_m_s[2]),
                nb::arg("omega_body_rad_s") = std::make_tuple(rf.omega_body_rad_s[0], rf.omega_body_rad_s[1], rf.omega_body_rad_s[2]),
                nb::arg("throttle") = rf.throttle,
                nb::arg("active_engines") = rf.active_engines,
                nb::arg("gimbal_rad") = std::make_tuple(rf.gimbal_rad[0], rf.gimbal_rad[1]),
                nb::arg("rcs_torque_nm") = std::make_tuple(rf.rcs_torque_nm[0], rf.rcs_torque_nm[1], rf.rcs_torque_nm[2]),
                nb::arg("fin_extension") = rf.fin_extension,
                nb::arg("fin_deflection_rad") = std::make_tuple(
                    rf.fin_deflection_rad[0], rf.fin_deflection_rad[1], rf.fin_deflection_rad[2], rf.fin_deflection_rad[3]
                ),
                nb::arg("gear_extension") = rf.gear_extension,
                nb::arg("leg_stroke_m") = std::make_tuple(
                    rf.leg_stroke_m[0], rf.leg_stroke_m[1], rf.leg_stroke_m[2], rf.leg_stroke_m[3]
                ),
                nb::arg("dynamic_pressure_pa") = rf.dynamic_pressure_pa,
                nb::arg("mach") = rf.mach,
                nb::arg("alpha_deg") = rf.alpha_deg,
                nb::arg("main_propellant_kg") = rf.main_propellant_kg,
                nb::arg("rcs_propellant_kg") = rf.rcs_propellant_kg,
                nb::arg("upper_attached") = rf.upper_attached,
                nb::arg("upper_pos_enu_m") = up_pair[0],
                nb::arg("upper_quat_wxyz") = up_pair[1],
                nb::arg("base_pos_enu_m") = std::make_tuple(rf.base_pos_enu_m[0], rf.base_pos_enu_m[1], rf.base_pos_enu_m[2]),
                nb::arg("cg_station_m") = rf.cg_station_m,
                nb::arg("heat_flux_w_m2") = rf.heat_flux_w_m2,
                nb::arg("engine_throttles_7") = eng_t7,
                nb::arg("flex_tip_deflection_m") = flex_tip,
                nb::arg("gps_blackout") = gps_blk,
                nb::arg("fdir_state") = fdir_st,
                nb::arg("mpc_solve_ms") = mpc_ms,
                nb::arg("ground_effect_force_n") = ge_f,
                nb::arg("mpc_predicted_traj_enu") = mpc_traj,
                nb::arg("deck_pos_enu_m") =
                    rf.has_deck_state
                        ? nb::cast(std::make_tuple(
                              rf.deck_pos_enu_m[0], rf.deck_pos_enu_m[1], rf.deck_pos_enu_m[2]
                          ))
                        : nb::none(),
                nb::arg("deck_quat_wxyz") =
                    rf.has_deck_state
                        ? nb::cast(std::make_tuple(
                              rf.deck_quat_wxyz[0],
                              rf.deck_quat_wxyz[1],
                              rf.deck_quat_wxyz[2],
                              rf.deck_quat_wxyz[3]
                          ))
                        : nb::none(),
                nb::arg("deck_vel_enu_m_s") =
                    rf.has_deck_state
                        ? nb::cast(std::make_tuple(
                              rf.deck_vel_enu_m_s[0], rf.deck_vel_enu_m_s[1], rf.deck_vel_enu_m_s[2]
                          ))
                        : nb::none(),
                nb::arg("deck_omega_enu_rad_s") =
                    rf.has_deck_state
                        ? nb::cast(std::make_tuple(
                              rf.deck_omega_enu_rad_s[0],
                              rf.deck_omega_enu_rad_s[1],
                              rf.deck_omega_enu_rad_s[2]
                          ))
                        : nb::none(),
                nb::arg("leg_plastic_crush_m") =
                    rf.has_leg_plastic_crush
                        ? nb::cast(std::make_tuple(
                              rf.leg_plastic_crush_m[0],
                              rf.leg_plastic_crush_m[1],
                              rf.leg_plastic_crush_m[2],
                              rf.leg_plastic_crush_m[3]
                          ))
                        : nb::none(),
                nb::arg("tps_temp_k") =
                    rf.has_tps_temp ? nb::cast(rf.tps_temp_k) : nb::none(),
                nb::arg("octagrabber_engaged") =
                    rf.has_octagrabber ? nb::cast(rf.octagrabber_engaged) : nb::none(),
                nb::arg("foot_agl_m") =
                    rf.has_b18_telemetry ? nb::cast(rf.foot_agl_m) : nb::none(),
                nb::arg("adc_aoa_valid") =
                    rf.has_b18_telemetry ? nb::cast(rf.adc_aoa_valid) : nb::none()
            ));
        }
        plant_obj.attr("replay_frames") = frames;
    }

    // Sync FSW diagnostics channel & FDIR metrics back to `ctrl_obj`
    nb::object iface_mod = nb::module_::import_("dm100_3d.interfaces");
    const bool mpc_used =
        (gnc_v2.use_online_mpc || gnc_v2.use_native_cpp_mpc) && r.fsw_diag.mpc_valid_solves > 0;
    const char* socp_st_str =
        mpc_used ? "mpc_optimal"
                 : (r.socp_has_solution ? (r.socp_status_code == 1 ? "optimal" : "infeasible")
                                        : "unused");
    ctrl_obj.attr("last_diag") = iface_mod.attr("GuidanceDiagnostics3D")(
        nb::arg("phase") = phase_to_str(r.fsw_diag.phase),
        nb::arg("roll_deg") = r.fsw_diag.roll_deg,
        nb::arg("socp_solver_used") = r.fsw_diag.socp_solver_used,
        nb::arg("socp_solver_status") = socp_st_str,
        nb::arg("socp_solve_ms") = r.fsw_diag.socp_solve_ms
    );
    ctrl_obj.attr("_inner_loop_ticks") = r.fsw_diag.inner_loop_ticks;
    {
        auto hist_p99 = [](const std::array<int, 32>& h, int total, double bin_w_ms, double max_ms) -> double {
            if (total <= 0) return 0.0;
            const int target = (99 * total + 99) / 100;
            int cum = 0;
            for (std::size_t i = 0; i < 32; ++i) {
                cum += h[i];
                if (cum >= target) {
                    return (i == 31) ? max_ms : std::min(max_ms, static_cast<double>(i + 1) * bin_w_ms);
                }
            }
            return max_ms;
        };
        nb::dict tm;
        const int sc = r.fsw_diag.fsw_step_calls;
        const int ic = r.fsw_diag.fsw_inner_calls;
        tm["step_calls"] = sc;
        tm["step_mean_ms"] = (sc > 0) ? (r.fsw_diag.fsw_step_total_ms / static_cast<double>(sc)) : 0.0;
        tm["step_p99_ms"] = hist_p99(r.fsw_diag.fsw_step_hist_100us, sc, 0.1, r.fsw_diag.fsw_step_max_ms);
        tm["step_max_ms"] = r.fsw_diag.fsw_step_max_ms;
        tm["inner_calls"] = ic;
        tm["inner_mean_ms"] = (ic > 0) ? (r.fsw_diag.fsw_inner_total_ms / static_cast<double>(ic)) : 0.0;
        tm["inner_p99_ms"] = hist_p99(r.fsw_diag.fsw_inner_hist_50us, ic, 0.05, r.fsw_diag.fsw_inner_max_ms);
        tm["inner_max_ms"] = r.fsw_diag.fsw_inner_max_ms;
        ctrl_obj.attr("_fsw_timing_metrics") = tm;
    }
    ctrl_obj.attr("rtls_to_asds_divert") = r.fsw_diag.rtls_to_asds_divert;
    ctrl_obj.attr("wave_off_divert") = r.fsw_diag.wave_off_divert;
    ctrl_obj.attr("wave_off_time_s") =
        r.fsw_diag.has_wave_off_time ? nb::cast(r.fsw_diag.wave_off_time_s) : nb::none();
    if (gnc_v2.use_native_cpp_mpc) {
        nb::object mpc_obj = ctrl_obj.attr("online_mpc");
        if (!mpc_obj.is_none()) {
            mpc_obj.attr("total_solves") = r.fsw_diag.mpc_solves;
            mpc_obj.attr("total_valid_solves") = r.fsw_diag.mpc_valid_solves;
            mpc_obj.attr("total_converged_solves") = r.fsw_diag.mpc_converged_solves;
            mpc_obj.attr("max_iterations") = r.fsw_diag.mpc_max_iter;
            mpc_obj.attr("max_solve_ms") = r.fsw_diag.socp_solve_ms;
        }
    }
    if (gnc_v2.rl_mode != abi::RlModeId::None || gnc_v2.cbf_enabled) {
        nb::dict ai_m;
        ai_m["rl_mode"] =
            gnc_v2.rl_mode == abi::RlModeId::PureRl
                ? "pure_rl"
                : (gnc_v2.rl_mode == abi::RlModeId::HybridCbf ? "hybrid_cbf" : "none");
        ai_m["cbf_enabled"] =
            bool(gnc_v2.cbf_enabled || gnc_v2.rl_mode == abi::RlModeId::HybridCbf);
        ai_m["rl_inference_calls"] = r.fsw_diag.rl_inference_calls;
        ai_m["rl_total_inference_ms"] = r.fsw_diag.rl_total_inference_ms;
        ai_m["rl_max_inference_ms"] = r.fsw_diag.rl_max_inference_ms;
        ai_m["cbf_active_steps"] = r.fsw_diag.cbf_active_steps;
        ai_m["cbf_interventions"] = r.fsw_diag.cbf_interventions;
        ai_m["cbf_fallbacks"] = r.fsw_diag.cbf_fallbacks;
        ai_m["cbf_total_solve_ms"] = r.fsw_diag.cbf_total_solve_ms;
        ai_m["cbf_max_solve_ms"] = r.fsw_diag.cbf_max_solve_ms;
        ai_m["cbf_max_correction_m_s2"] = r.fsw_diag.cbf_max_correction_m_s2;
        ctrl_obj.attr("_v3_ai_metrics") = ai_m;
    }
    nb::object fdir_obj = ctrl_obj.attr("fdir");
    if (!fdir_obj.is_none()) {
        fdir_obj.attr("engine_out_detected_time_s") =
            r.fdir_has_eo_detect ? nb::cast(r.fdir_eo_detect_time_s) : nb::none();
        fdir_obj.attr("fin_jam_detected_time_s") =
            r.fdir_has_fj_detect ? nb::cast(r.fdir_fj_detect_time_s) : nb::none();
        fdir_obj.attr("abort_triggered_time_s") =
            r.fdir_has_abort ? nb::cast(r.fdir_abort_time_s) : nb::none();
        fdir_obj.attr("engine_failed") = std::vector<bool>(
            r.fdir_engine_failed_7.begin(), r.fdir_engine_failed_7.end()
        );
        fdir_obj.attr("fin_jammed") = std::vector<bool>(
            r.fdir_fin_jammed_4.begin(), r.fdir_fin_jammed_4.end()
        );
        fdir_obj.attr("mission_mode") = mission_mode_to_str(r.mission_mode);
    }
    nb::object est_obj = ctrl_obj.attr("estimator");
    est_obj.attr("sensor_fdir_radar_fault") = r.sensor_fdir_radar_fault;
    est_obj.attr("sensor_fdir_gyro_fault") = r.sensor_fdir_gyro_fault;
    est_obj.attr("sensor_fdir_pyro_isolated") = r.sensor_fdir_pyro_isolated;
    est_obj.attr("sensor_fdir_plume_mitigated") = r.sensor_fdir_plume_mitigated;
    est_obj.attr("sensor_health_mask") = r.sensor_health_mask;
    est_obj.attr("sensor_fdir_cusum_gyro") = r.sensor_fdir_cusum_gyro;
    est_obj.attr("sensor_fdir_gyro_2ch") = r.sensor_fdir_gyro_2ch;
    est_obj.attr("sensor_fdir_accel_anomaly") = r.sensor_fdir_accel_anomaly;
    est_obj.attr("sensor_fdir_radar_clamp_isolated") = r.sensor_fdir_radar_clamp_isolated;
}

}  // namespace

void register_v22_bindings(nb::module_& m) {
    fsw::rt_os::install_host_steady_clock();
    m.def("fsw_abi_version", &fsw::fsw_abi_version);
    m.def("mujoco_bridge_version", []() {
        nb::module_::import_("mujoco");
        return plant::MuJoCoApi::instance().mj_version();
    });

    m.def(
        "run_episode_cpp",
        &run_episode_cpp_impl,
        nb::arg("plant"),
        nb::arg("controller"),
        nb::arg("strict_fsw_isolation") = false
    );

    m.def(
        "mass_properties_3d_cpp",
        [](double total_mass_kg,
           double gear_extension,
           nb::handle vehicle_obj,
           bool upper_attached,
           double airframe_mass_offset_kg,
           double inertia_scale,
           nb::object inertia_roll_scale_obj,
           bool dual_tank,
           nb::object rcs_prop_obj) {
            const auto v = extract_vehicle_config(vehicle_obj);
            const double roll_sc =
                inertia_roll_scale_obj.is_none() ? -1.0 : nb::cast<double>(inertia_roll_scale_obj);
            const double rcs_kg = rcs_prop_obj.is_none() ? -1.0 : nb::cast<double>(rcs_prop_obj);
            const auto mp = abi::mass_properties_3d(
                total_mass_kg,
                gear_extension,
                v,
                upper_attached,
                airframe_mass_offset_kg,
                inertia_scale,
                roll_sc,
                dual_tank,
                rcs_kg
            );
            return std::make_tuple(
                mp.total_mass_kg,
                mp.cg_station_m,
                std::make_tuple(
                    mp.inertia_diag_kg_m2[0], mp.inertia_diag_kg_m2[1], mp.inertia_diag_kg_m2[2]
                ),
                mp.fuel_height_m
            );
        },
        nb::arg("total_mass_kg"),
        nb::arg("gear_extension"),
        nb::arg("vehicle"),
        nb::arg("upper_attached") = false,
        nb::arg("airframe_mass_offset_kg") = 0.0,
        nb::arg("inertia_scale") = 1.0,
        nb::arg("inertia_roll_scale") = nb::none(),
        nb::arg("dual_tank") = false,
        nb::arg("rcs_propellant_kg") = nb::none()
    );

    nb::class_<plant::MuJoCoBodyBridge>(m, "MuJoCoBodyBridgeCpp")
        .def(nb::init<>())
        .def("bind_from_body", [](plant::MuJoCoBodyBridge& self, nb::handle body_obj) {
            bind_body_bridge_from_python(self, body_obj);
        })
        .def(
            "step_physics",
            [](plant::MuJoCoBodyBridge& self,
               double dt_s,
               nb::handle force_w,
               nb::handle torque_w,
               bool has_g,
               double g_mag,
               nb::handle p_com) {
                self.step_physics(
                    dt_s,
                    read_vec_v22<3>(force_w),
                    read_vec_v22<3>(torque_w),
                    has_g,
                    g_mag,
                    read_vec_v22<3>(p_com)
                );
            }
        )
        .def(
            "sample_contact_tuple",
            [](const plant::MuJoCoBodyBridge& self) {
                const auto c = self.sample_contact();
                return std::make_tuple(
                    c.force_world_n,
                    c.torque_body_nm,
                    c.leg_normal_n,
                    c.leg_stroke_m,
                    c.leg_in_contact,
                    c.any_contact,
                    c.body_ground_collision,
                    c.contact_load_g
                );
            }
        )
        .def("get_com_state_tuple", [](const plant::MuJoCoBodyBridge& self) {
            Vec3 p{}, v{}, om{};
            Vec4 q{};
            self.get_com_state(p, v, q, om);
            return std::make_tuple(p, v, q, om);
        });

    // v2.3.0 ASDS 6DOF Ocean Wave Model & Strictly Causal Wave Predictor bindings
    nb::class_<asds::AsdsWaveModelCpp>(m, "AsdsWaveModelCpp")
        .def(
            "__init__",
            [](asds::AsdsWaveModelCpp* self,
               bool enabled,
               int sea_state,
               double hs_m,
               double tp_s,
               double gamma,
               double wave_heading_deg,
               double barge_heading_deg,
               nb::handle anchor_xy,
               double deck_mean_z_m,
               double deck_half_x_m,
               double deck_half_y_m,
               double deck_half_thickness_m,
               int seed,
               double rao_scale,
               double directional_spread_deg,
               double dp_drift_amp_m,
               double dp_drift_period_s,
               double freeboard_z_m,
               bool use_dynamic_yaw,
               bool use_v70_ocean_v2,
               double swell_hs_m,
               double swell_tp_s,
               double swell_heading_deg,
               double water_depth_m,
               bool use_stokes_2nd_order) {
                new (self) asds::AsdsWaveModelCpp();
                asds::AsdsWaveConfigCpp c{};
                c.enabled = enabled;
                c.sea_state = sea_state;
                c.hs_m = hs_m;
                c.tp_s = tp_s;
                c.gamma = gamma;
                c.wave_heading_deg = wave_heading_deg;
                c.barge_heading_deg = barge_heading_deg;
                c.anchor_xy_m = read_vec_v22<2>(anchor_xy);
                c.deck_mean_z_m = deck_mean_z_m;
                c.deck_half_x_m = deck_half_x_m;
                c.deck_half_y_m = deck_half_y_m;
                c.deck_half_thickness_m = deck_half_thickness_m;
                c.seed = seed;
                c.rao_scale = rao_scale;
                c.directional_spread_deg = directional_spread_deg;
                c.dp_drift_amp_m = dp_drift_amp_m;
                c.dp_drift_period_s = dp_drift_period_s;
                c.freeboard_z_m = freeboard_z_m;
                c.use_dynamic_yaw = use_dynamic_yaw;
                c.use_v70_ocean_v2 = use_v70_ocean_v2;
                c.swell_hs_m = swell_hs_m;
                c.swell_tp_s = swell_tp_s;
                c.swell_heading_deg = swell_heading_deg;
                c.water_depth_m = water_depth_m;
                c.use_stokes_2nd_order = use_stokes_2nd_order;
                self->init(c);
            },
            nb::arg("enabled"),
            nb::arg("sea_state"),
            nb::arg("hs_m"),
            nb::arg("tp_s"),
            nb::arg("gamma"),
            nb::arg("wave_heading_deg"),
            nb::arg("barge_heading_deg"),
            nb::arg("anchor_xy"),
            nb::arg("deck_mean_z_m"),
            nb::arg("deck_half_x_m"),
            nb::arg("deck_half_y_m"),
            nb::arg("deck_half_thickness_m"),
            nb::arg("seed"),
            nb::arg("rao_scale"),
            nb::arg("directional_spread_deg") = 0.0,
            nb::arg("dp_drift_amp_m") = 0.0,
            nb::arg("dp_drift_period_s") = 65.0,
            nb::arg("freeboard_z_m") = 0.0,
            nb::arg("use_dynamic_yaw") = false,
            nb::arg("use_v70_ocean_v2") = false,
            nb::arg("swell_hs_m") = 0.0,
            nb::arg("swell_tp_s") = 14.0,
            nb::arg("swell_heading_deg") = -55.0,
            nb::arg("water_depth_m") = 250.0,
            nb::arg("use_stokes_2nd_order") = false
        )
        .def_ro("n_comp", &asds::AsdsWaveModelCpp::n_comp_)
        .def("wave_elevation_at", &asds::AsdsWaveModelCpp::wave_elevation_at)
        .def("evaluate_tuple", [](const asds::AsdsWaveModelCpp& self, double t_s) {
            const auto d = self.evaluate(t_s);
            return std::make_tuple(
                d.pos_enu_m,
                d.vel_enu_m_s,
                d.accel_enu_m_s2,
                d.quat_wxyz,
                d.omega_world_rad_s,
                d.alpha_world_rad_s2,
                d.normal_enu,
                d.rot_wb,
                d.roll_rad,
                d.pitch_rad,
                d.yaw_rad,
                d.heave_m,
                d.tilt_deg
            );
        })
        .def("evaluate_at_offset_tuple", [](const asds::AsdsWaveModelCpp& self, double t_s, double dx, double dy) {
            const auto d = self.evaluate_at_offset(t_s, dx, dy);
            return std::make_tuple(
                d.pos_enu_m,
                d.vel_enu_m_s,
                d.heave_m,
                d.roll_rad,
                d.pitch_rad,
                d.tilt_deg
            );
        });

    nb::class_<fsw::CausalWavePredictor3DCpp>(m, "CausalWavePredictor3DCpp")
        .def(
            "__init__",
            [](fsw::CausalWavePredictor3DCpp* self,
               nb::handle anchor_xy,
               double deck_mean_z_m,
               bool dp_drift_basis,
               bool v82_kinematic_xy) {
                new (self) fsw::CausalWavePredictor3DCpp();
                self->reset(
                    read_vec_v22<2>(anchor_xy), deck_mean_z_m, dp_drift_basis, v82_kinematic_xy
                );
            },
            nb::arg("anchor_xy"),
            nb::arg("deck_mean_z_m"),
            nb::arg("dp_drift_basis") = false,
            nb::arg("v82_kinematic_xy") = false
        )
        .def(
            "reset",
            [](fsw::CausalWavePredictor3DCpp& self,
               nb::handle anchor_xy,
               double deck_mean_z_m,
               bool dp_drift_basis,
               bool v82_kinematic_xy) {
                self.reset(
                    read_vec_v22<2>(anchor_xy), deck_mean_z_m, dp_drift_basis, v82_kinematic_xy
                );
            },
            nb::arg("anchor_xy"),
            nb::arg("deck_mean_z_m"),
            nb::arg("dp_drift_basis") = false,
            nb::arg("v82_kinematic_xy") = false
        )
        .def(
            "observe",
            [](fsw::CausalWavePredictor3DCpp& self,
               double t_meas_s,
               nb::handle pos,
               nb::handle vel,
               nb::handle quat,
               nb::handle om) {
                self.observe(
                    t_meas_s,
                    read_vec_v22<3>(pos),
                    read_vec_v22<3>(vel),
                    read_vec_v22<4>(quat),
                    read_vec_v22<3>(om)
                );
            }
        )
        .def("predict_tuple", [](const fsw::CausalWavePredictor3DCpp& self, double target_time_s) {
            const auto p = self.predict(target_time_s);
            return std::make_tuple(
                p.valid,
                p.pos_enu_m,
                p.vel_enu_m_s,
                p.normal_enu,
                p.omega_world_rad_s,
                p.sigma_heave_m,
                p.sigma_vz_m_s,
                p.deck_tilt_deg
            );
        });

    // v3.0.0 Pure C++20 MLP Policy & CBF-QP Safety Filter bindings (zero PyTorch/MuJoCo)
    nb::class_<fsw::MlpPolicyCpp>(m, "MlpPolicyCpp")
        .def(nb::init<>())
        .def("load_from_weights", [](fsw::MlpPolicyCpp& self, nb::handle w_obj) {
            auto w_ptr = extract_mlp_weights(w_obj);
            self.load(*w_ptr);
        })
        .def("loaded", &fsw::MlpPolicyCpp::loaded)
        .def("forward_tuple", [](const fsw::MlpPolicyCpp& self, nb::handle obs_h) {
            std::array<double, fsw::kRlObsDim> obs{};
            nb::sequence seq = nb::cast<nb::sequence>(obs_h);
            const std::size_t n = std::min<std::size_t>(nb::len(seq), fsw::kRlObsDim);
            for (std::size_t i = 0; i < n; ++i) {
                obs[i] = nb::cast<double>(seq[i]);
            }
            const auto r = self.forward(obs);
            return std::make_tuple(r.action, r.valid);
        });

    m.def(
        "cbf_filter_3d_cpp",
        [](nb::handle u_des,
           nb::handle u_nom,
           nb::handle p_rel_xy,
           double h_rel_m,
           nb::handle v_rel_xy,
           double vz_rel_m_s,
           nb::handle a_aero_enu,
           nb::handle deck_normal_enu,
           double gravity_m_s2,
           double a_min_m_s2,
           double a_max_m_s2,
           double max_tilt_rad,
           double v_td_target_m_s,
           double pad_safe_radius_m,
           double dt_s,
           bool asds_mode,
           bool has_prev_u,
           nb::handle prev_u_enu,
           nb::handle prev_theta_dot_rad_s) {
            fsw::CbfFilterInputCpp in{};
            in.u_des_enu = read_vec_v22<3>(u_des);
            in.u_nominal_enu = read_vec_v22<3>(u_nom);
            in.p_rel_xy = read_vec_v22<2>(p_rel_xy);
            in.h_rel_m = h_rel_m;
            in.v_rel_xy = read_vec_v22<2>(v_rel_xy);
            in.vz_rel_m_s = vz_rel_m_s;
            in.a_aero_enu = read_vec_v22<3>(a_aero_enu);
            in.deck_normal_enu = read_vec_v22<3>(deck_normal_enu);
            in.gravity_m_s2 = gravity_m_s2;
            in.a_min_m_s2 = a_min_m_s2;
            in.a_max_m_s2 = a_max_m_s2;
            in.max_tilt_rad = max_tilt_rad;
            in.v_td_target_m_s = v_td_target_m_s;
            in.pad_safe_radius_m = pad_safe_radius_m;
            in.dt_s = dt_s;
            in.asds_mode = asds_mode;
            in.has_prev_u = has_prev_u;
            in.prev_u_enu = read_vec_v22<3>(prev_u_enu);
            in.prev_theta_dot_rad_s = read_vec_v22<2>(prev_theta_dot_rad_s);
            const auto out = fsw::CbfSafetyFilter3DCpp::filter(in);
            return std::make_tuple(
                out.u_safe_enu,
                out.intervened,
                out.fallback_used,
                out.vert_barrier_active,
                out.lat_barrier_active,
                out.cone_barrier_active,
                out.rot_barrier_active,
                out.correction_norm_m_s2,
                out.h_vert_m,
                out.h_lat_m,
                out.next_theta_dot_rad_s,
                out.dykstra_iters
            );
        }
    );

    m.def(
        "cbf_filter_3d_v60_cpp",
        [](nb::handle u_des,
           nb::handle u_nom,
           nb::handle p_rel_xy,
           double h_rel_m,
           nb::handle v_rel_xy,
           double vz_rel_m_s,
           nb::handle a_aero_enu,
           nb::handle deck_normal_enu,
           double gravity_m_s2,
           double a_min_m_s2,
           double a_max_m_s2,
           double max_tilt_rad,
           double v_td_target_m_s,
           double pad_safe_radius_m,
           double dt_s,
           bool asds_mode,
           bool has_prev_u,
           nb::handle prev_u_enu,
           nb::handle prev_theta_dot_rad_s,
           bool use_v60_cbf_hardening,
           bool has_body_attitude,
           nb::handle body_tilt_xy_rad,
           nb::handle body_tilt_rate_xy_rad_s) {
            fsw::CbfFilterInputCpp in{};
            in.u_des_enu = read_vec_v22<3>(u_des);
            in.u_nominal_enu = read_vec_v22<3>(u_nom);
            in.p_rel_xy = read_vec_v22<2>(p_rel_xy);
            in.h_rel_m = h_rel_m;
            in.v_rel_xy = read_vec_v22<2>(v_rel_xy);
            in.vz_rel_m_s = vz_rel_m_s;
            in.a_aero_enu = read_vec_v22<3>(a_aero_enu);
            in.deck_normal_enu = read_vec_v22<3>(deck_normal_enu);
            in.gravity_m_s2 = gravity_m_s2;
            in.a_min_m_s2 = a_min_m_s2;
            in.a_max_m_s2 = a_max_m_s2;
            in.max_tilt_rad = max_tilt_rad;
            in.v_td_target_m_s = v_td_target_m_s;
            in.pad_safe_radius_m = pad_safe_radius_m;
            in.dt_s = dt_s;
            in.asds_mode = asds_mode;
            in.has_prev_u = has_prev_u;
            in.prev_u_enu = read_vec_v22<3>(prev_u_enu);
            in.prev_theta_dot_rad_s = read_vec_v22<2>(prev_theta_dot_rad_s);
            in.use_v60_cbf_hardening = use_v60_cbf_hardening;
            in.has_body_attitude = has_body_attitude;
            in.body_tilt_xy_rad = read_vec_v22<2>(body_tilt_xy_rad);
            in.body_tilt_rate_xy_rad_s = read_vec_v22<2>(body_tilt_rate_xy_rad_s);
            const auto out = fsw::CbfSafetyFilter3DCpp::filter(in);
            return std::make_tuple(
                out.u_safe_enu,
                out.intervened,
                out.fallback_used,
                out.vert_barrier_active,
                out.lat_barrier_active,
                out.cone_barrier_active,
                out.rot_barrier_active,
                out.correction_norm_m_s2,
                out.h_vert_m,
                out.h_lat_m,
                out.next_theta_dot_rad_s,
                out.dykstra_iters
            );
        }
    );

    // v3.2.0 Pure C++20 Real-World Launch, Propulsion, Aero-Thermal & FTS Kernels
    m.def(
        "compute_transonic_cp_shift_m_cpp",
        &v32::compute_transonic_cp_shift_m,
        nb::arg("mach"),
        nb::arg("shift_amplitude_m"),
        nb::arg("upper_attached")
    );
    m.def(
        "compute_transonic_buffet_torque_nm_cpp",
        &v32::compute_transonic_buffet_torque_nm,
        nb::arg("mach"),
        nb::arg("q_pa"),
        nb::arg("body_radius_m"),
        nb::arg("body_length_m"),
        nb::arg("time_s"),
        nb::arg("shift_amplitude_m")
    );
    m.def(
        "compute_tower_clearance_m_cpp",
        [](nb::handle pos_base,
           nb::handle rot_wb_flat,
           double body_radius_m,
           double body_length_m,
           nb::handle tower_xy,
           double tower_height_m,
           double tower_radius_m) {
            return v32::compute_tower_clearance_m(
                read_vec_v22<3>(pos_base),
                read_vec_v22<9>(rot_wb_flat),
                body_radius_m,
                body_length_m,
                read_vec_v22<2>(tower_xy),
                tower_height_m,
                tower_radius_m
            );
        }
    );
    m.def(
        "compute_ascent_iip_cross_track_m_cpp",
        [](nb::handle pos_enu, nb::handle vel_enu, double launch_azimuth_deg) {
            return v32::compute_ascent_iip_cross_track_m(
                read_vec_v22<3>(pos_enu), read_vec_v22<3>(vel_enu), launch_azimuth_deg
            );
        }
    );
    nb::class_<v32::PogoOscillatorCpp>(m, "PogoOscillatorCpp")
        .def(nb::init<>())
        .def("reset", &v32::PogoOscillatorCpp::reset,
             nb::arg("freq_hz") = 17.5, nb::arg("damping_zeta") = 0.065, nb::arg("coupling_gain") = 0.025,
             nb::arg("rubin_v70") = false, nb::arg("acc_enabled") = true)
        .def_ro("last_struct_freq_hz", &v32::PogoOscillatorCpp::last_struct_freq_hz)
        .def("step_tuple", [](v32::PogoOscillatorCpp& self, double dt_s, double thrust_n, double mass_kg, double throttle, double time_s) {
            const auto o = self.step(dt_s, thrust_n, mass_kg, throttle, time_s);
            return std::make_tuple(o.delta_thrust_n, o.accel_axial_m_s2, o.pogo_g, self.peak_pogo_g);
        });
    nb::class_<v32::TpsThermalModelCpp>(m, "TpsThermalModelCpp")
        .def(nb::init<>())
        .def("reset", &v32::TpsThermalModelCpp::reset, nb::arg("t_init_k") = 288.15)
        .def(
            "step_tuple",
            [](v32::TpsThermalModelCpp& self,
               double dt_s,
               double heat_flux_w_m2,
               double t_amb_k,
               double q_pa,
               double mach,
               double throttle_total,
               bool upper_attached) {
                const auto o = self.step(
                    dt_s, heat_flux_w_m2, t_amb_k, q_pa, mach, throttle_total, upper_attached
                );
                return std::make_tuple(
                    o.temp_k, o.total_heat_load_mj_m2, o.fin_thermal_scale, self.peak_temp_k
                );
            },
            nb::arg("dt_s"),
            nb::arg("heat_flux_w_m2"),
            nb::arg("t_amb_k"),
            nb::arg("q_pa"),
            nb::arg("mach") = 0.0,
            nb::arg("throttle_total") = 0.0,
            nb::arg("upper_attached") = true
        );
    nb::class_<v32::UllageSettlingCpp>(m, "UllageSettlingCpp")
        .def(nb::init<>())
        .def("reset", &v32::UllageSettlingCpp::reset, nb::arg("min_dv_m_s") = 0.12)
        .def("step_tuple", [](v32::UllageSettlingCpp& self, double dt_s, double a_ax, double thr_cmd, double q_pa, bool on_pad, double ullage_thr_n) {
            const auto o = self.step(dt_s, a_ax, thr_cmd, q_pa, on_pad, ullage_thr_n);
            return std::make_tuple(o.settled_fraction, o.thrust_mult, o.vapor_ingestion_events, self.ullage_burns_completed);
        });

    // v4.0.0 Next-Gen Missions (Track A Chopstick Catch + Track B Mars 0.38g SRP)
    nb::class_<v40::ChopstickCatchArmsCpp>(m, "ChopstickCatchArmsCpp")
        .def(nb::init<>())
        .def(
            "reset",
            [](v40::ChopstickCatchArmsCpp& self,
               bool enabled,
               double rail_height_m,
               double pin_station_m,
               double capture_radius_m) {
                v40::ChopstickCatchConfigCpp cfg{};
                cfg.enabled = enabled;
                cfg.rail_height_m = rail_height_m;
                cfg.pin_station_m = pin_station_m;
                cfg.capture_radius_m = capture_radius_m;
                self.reset(cfg);
            },
            nb::arg("enabled") = true,
            nb::arg("rail_height_m") = 32.0,
            nb::arg("pin_station_m") = 23.2,
            nb::arg("capture_radius_m") = 2.40
        )
        .def(
            "step_tuple",
            [](v40::ChopstickCatchArmsCpp& self,
               double dt,
               double time_s,
               nb::handle pos_com,
               nb::handle vel_com,
               nb::handle r_wb_flat,
               nb::handle omega_b,
               double cg_m,
               double mass_kg,
               bool descending_terminal) {
                const auto o = self.step(
                    dt,
                    time_s,
                    read_vec_v22<3>(pos_com),
                    read_vec_v22<3>(vel_com),
                    read_vec_v22<9>(r_wb_flat),
                    read_vec_v22<3>(omega_b),
                    cg_m,
                    mass_kg,
                    descending_terminal
                );
                return std::make_tuple(
                    o.force_world_n,
                    o.torque_body_nm,
                    o.arm_closure,
                    o.arm_stroke_m,
                    o.total_vertical_load_n,
                    o.engaged,
                    self.engine_cutoff_latched,
                    self.caught_stable
                );
            }
        );

    m.def(
        "mars_atmosphere_at_cpp",
        [](double altitude_m, double density_scale) {
            const auto a = v40::mars_atmosphere_at(altitude_m, density_scale);
            return std::make_tuple(a.density_kg_m3, a.pressure_pa, a.temperature_k, a.speed_of_sound_m_s);
        },
        nb::arg("altitude_m"),
        nb::arg("density_scale") = 1.0
    );
    m.def("mars_gravity_at_cpp", &v40::mars_gravity_at, nb::arg("altitude_m"));
    m.def(
        "mars_srp_drag_multiplier_cpp",
        &v40::mars_srp_drag_multiplier,
        nb::arg("mach"),
        nb::arg("thrust_coeff")
    );
    m.def(
        "run_mars_srp_episode_cpp",
        [](nb::handle sc_obj, bool record_trace) {
            v40::MarsSrpScenarioCpp sc{};
            sc.seed = static_cast<std::uint64_t>(nb::cast<std::int64_t>(sc_obj.attr("seed")));
            sc.init_pos_enu_m = read_vec_v22<3>(sc_obj.attr("init_pos_enu_m"));
            sc.init_vel_enu_m_s = read_vec_v22<3>(sc_obj.attr("init_vel_enu_m_s"));
            sc.init_propellant_kg = nb::cast<double>(sc_obj.attr("init_propellant_kg"));
            sc.dry_mass_kg = nb::cast<double>(sc_obj.attr("dry_mass_kg"));
            sc.density_scale = nb::cast<double>(sc_obj.attr("density_scale"));
            sc.dust_opacity_tau = nb::cast<double>(sc_obj.attr("dust_opacity_tau"));
            sc.wind_x_m_s = nb::cast<double>(sc_obj.attr("wind_x_m_s"));
            sc.wind_y_m_s = nb::cast<double>(sc_obj.attr("wind_y_m_s"));
            sc.gust_amp_m_s = nb::cast<double>(sc_obj.attr("gust_amp_m_s"));
            sc.regolith_slope_deg = nb::cast<double>(sc_obj.attr("regolith_slope_deg"));
            sc.latitude_deg = nb::cast<double>(sc_obj.attr("latitude_deg"));
            sc.thrust_scale = nb::cast<double>(sc_obj.attr("thrust_scale"));
            sc.sensor_noise_scale = nb::cast<double>(sc_obj.attr("sensor_noise_scale"));
            std::vector<std::array<double, 15>> trace;
            const auto r = v40::run_mars_srp_episode_cpp(sc, record_trace ? &trace : nullptr);
            nb::dict d;
            d["version"] = "dm100_3d_mars_srp_v40";
            d["scenario"] = nb::cast<std::string>(sc_obj.attr("name"));
            d["mission_mode"] = "MARS_SRP";
            d["requirements_passed"] = r.passed;
            d["catastrophic_failure"] = r.catastrophic;
            d["outcome"] = r.outcome;
            d["flight_time_s"] = r.flight_time_s;
            d["position_error_m"] = r.touchdown_pos_err_m;
            d["vertical_foot_speed_m_s"] = r.touchdown_vz_m_s;
            d["horizontal_foot_speed_m_s"] = r.touchdown_vh_m_s;
            d["tilt_deg"] = r.touchdown_tilt_deg;
            d["contact_rate_deg_s"] = r.touchdown_rate_deg_s;
            d["main_remaining_kg"] = r.propellant_remaining_kg;
            d["propellant_used_fraction"] = r.propellant_used_fraction;
            d["srp_ignition_mach"] = r.srp_ignition_mach;
            d["srp_ignition_alt_m"] = r.srp_ignition_alt_m;
            d["peak_mach"] = r.peak_mach;
            d["peak_dynamic_pressure_pa"] = r.peak_dynamic_pressure_pa;
            d["peak_recovery_g"] = r.peak_decel_g;
            d["peak_tps_temp_k"] = r.peak_tps_temp_k;
            d["peak_heat_flux_w_m2"] = r.peak_heat_flux_w_m2;
            d["min_srp_drag_mult"] = r.min_srp_drag_mult;
            nb::list fp;
            fp.append(r.final_pos_enu_m[0]);
            fp.append(r.final_pos_enu_m[1]);
            fp.append(r.final_pos_enu_m[2]);
            d["final_pos_enu_m"] = fp;
            d["regolith_slope_deg"] = sc.regolith_slope_deg;
            d["dust_opacity_tau"] = sc.dust_opacity_tau;
            d["suite_metadata"] = sc_obj.attr("metadata");
            nb::list tr_py;
            for (const auto& row : trace) {
                nb::list r_py;
                for (double v : row) r_py.append(v);
                tr_py.append(r_py);
            }
            return std::make_tuple(d, tr_py);
        },
        nb::arg("scenario"),
        nb::arg("record_trace") = false
    );

    // v6.5.0 B13/L9.1 Native Pure C++20 Zero-Heap 5 Hz FOH ADMM GFOLD MPC direct binding
    nb::class_<gnc::GfoldMpcAdmmCpp>(m, "GfoldMpcAdmmCpp")
        .def(nb::init<>())
        .def(
            "reset",
            [](gnc::GfoldMpcAdmmCpp& self,
               double max_tilt_deg,
               double glide_slope_max_deg,
               double rho_u,
               double w_du,
               int admm_iters_pass0,
               int admm_iters_pass1,
               bool moving_deck_enabled,
               bool use_v82_mode) {
                gnc::GfoldAdmmConfigCpp cfg{};
                cfg.max_tilt_deg = max_tilt_deg;
                cfg.glide_slope_max_deg = glide_slope_max_deg;
                cfg.rho_u = rho_u;
                cfg.w_du = w_du;
                cfg.admm_iters_pass0 = admm_iters_pass0;
                cfg.admm_iters_pass1 = admm_iters_pass1;
                cfg.moving_deck_enabled = moving_deck_enabled;
                cfg.use_v82_mode = use_v82_mode;
                self.reset(cfg);
            },
            nb::arg("max_tilt_deg") = 11.5,
            nb::arg("glide_slope_max_deg") = 65.0,
            nb::arg("rho_u") = 1.8,
            nb::arg("w_du") = 0.08,
            nb::arg("admm_iters_pass0") = 55,
            nb::arg("admm_iters_pass1") = 30,
            nb::arg("moving_deck_enabled") = false,
            nb::arg("use_v82_mode") = false
        )
        .def(
            "solve_tuple",
            [](gnc::GfoldMpcAdmmCpp& self,
               double time_s,
               nb::handle pos0,
               nb::handle vel0,
               double mass0_kg,
               double dry_mass_kg,
               double t_min_n,
               double t_max_n,
               double isp_eff_s,
               double gravity_m_s2,
               double v_touchdown_m_s,
               nb::handle a_aero_now,
               double ground_effect_coeff,
               double z_target_m,
               nb::object deck_probes_obj,
               double wave_sync_weight) {
                abi::MpcRequestCpp req{};
                req.time_s = time_s;
                req.pos0_enu_m = read_vec_v22<3>(pos0);
                req.vel0_enu_m_s = read_vec_v22<3>(vel0);
                req.mass0_kg = mass0_kg;
                req.dry_mass_kg = dry_mass_kg;
                req.t_min_n = t_min_n;
                req.t_max_n = t_max_n;
                req.isp_eff_s = isp_eff_s;
                req.gravity_m_s2 = gravity_m_s2;
                req.v_touchdown_m_s = v_touchdown_m_s;
                req.a_aero_now_enu_m_s2 = read_vec_v22<3>(a_aero_now);
                req.ground_effect_coeff = ground_effect_coeff;
                req.z_target_m = z_target_m;
                req.wave_sync_weight = wave_sync_weight;
                if (!deck_probes_obj.is_none()) {
                    nb::sequence seq = nb::cast<nb::sequence>(deck_probes_obj);
                    const int np = std::min<int>(static_cast<int>(nb::len(seq)), 9);
                    req.moving_deck = (np > 0);
                    req.n_deck_probes = np;
                    for (int i = 0; i < np; ++i) {
                        nb::sequence pr = nb::cast<nb::sequence>(seq[i]);
                        const auto ui = static_cast<std::size_t>(i);
                        req.probe_tfs_s[ui] = nb::cast<double>(pr[0]);
                        req.probe_deck_pos_enu[ui] = read_vec_v22<3>(pr[1]);
                        req.probe_deck_vel_enu[ui] = read_vec_v22<3>(pr[2]);
                        req.probe_deck_normal_enu[ui] = read_vec_v22<3>(pr[3]);
                    }
                }
                const auto sol = self.solve_online_mpc(req);
                nb::list pos_l, vel_l, acc_l;
                if (sol.feasible) {
                    for (int k = 0; k <= sol.n_steps; ++k) {
                        const auto uk = static_cast<std::size_t>(k);
                        pos_l.append(std::make_tuple(
                            sol.pos_enu_m[uk][0], sol.pos_enu_m[uk][1], sol.pos_enu_m[uk][2]
                        ));
                        vel_l.append(std::make_tuple(
                            sol.vel_enu_m_s[uk][0], sol.vel_enu_m_s[uk][1], sol.vel_enu_m_s[uk][2]
                        ));
                        acc_l.append(std::make_tuple(
                            sol.accel_enu_m_s2[uk][0],
                            sol.accel_enu_m_s2[uk][1],
                            sol.accel_enu_m_s2[uk][2]
                        ));
                    }
                }
                return std::make_tuple(
                    sol.feasible,
                    sol.solve_ms,
                    sol.iterations,
                    sol.plan_start_s,
                    sol.flight_time_s,
                    sol.dt_s,
                    sol.n_steps,
                    sol.is_foh,
                    pos_l,
                    vel_l,
                    acc_l
                );
            },
            nb::arg("time_s"),
            nb::arg("pos0_enu_m"),
            nb::arg("vel0_enu_m_s"),
            nb::arg("mass0_kg"),
            nb::arg("dry_mass_kg"),
            nb::arg("t_min_n"),
            nb::arg("t_max_n"),
            nb::arg("isp_eff_s"),
            nb::arg("gravity_m_s2"),
            nb::arg("v_touchdown_m_s"),
            nb::arg("a_aero_now_enu_m_s2") = std::make_tuple(0.0, 0.0, 0.0),
            nb::arg("ground_effect_coeff") = 0.0,
            nb::arg("z_target_m") = 10.6,
            nb::arg("deck_probes") = nb::none(),
            nb::arg("wave_sync_weight") = 12.0
        )
        .def_ro("total_solves", &gnc::GfoldMpcAdmmCpp::total_solves)
        .def_ro("total_valid_solves", &gnc::GfoldMpcAdmmCpp::total_valid_solves)
        .def_ro("total_converged_solves", &gnc::GfoldMpcAdmmCpp::total_converged_solves)
        .def_ro("max_iterations", &gnc::GfoldMpcAdmmCpp::max_iterations)
        .def_ro("max_solve_ms", &gnc::GfoldMpcAdmmCpp::max_solve_ms);

    // v7.0.0 Batch 7.0-B Standalone Physics & Ocean Kernels
    m.def("asds_solve_dispersion_k", &asds::solve_dispersion_k, nb::arg("omega"), nb::arg("depth_m"));
    m.def("asds_tma_depth_factor", &asds::tma_depth_factor, nb::arg("omega"), nb::arg("depth_m"));
    m.def(
        "compute_stribeck_deck_friction_cpp",
        &asds::compute_stribeck_deck_friction,
        nb::arg("slip_speed_m_s"),
        nb::arg("mu_static") = 0.40,
        nb::arg("mu_kinetic") = 0.24,
        nb::arg("v_stribeck_m_s") = 0.18,
        nb::arg("plume_dry_factor") = 0.0
    );

    nb::class_<asds::BargeCummins6DofCpp>(m, "BargeCummins6DofCpp")
        .def(nb::init<>())
        .def(
            "init_from_wave",
            [](asds::BargeCummins6DofCpp& self,
               const asds::AsdsWaveModelCpp& wave,
               nb::handle ocean_current_xy,
               int thruster_fault_index,
               bool dp_enabled) {
                asds::BargeCumminsConfigCpp c{};
                c.enabled = true;
                c.length_m = 2.0 * wave.cfg.deck_half_x_m;
                c.beam_m = 2.0 * wave.cfg.deck_half_y_m;
                c.freeboard_z_m = (wave.cfg.freeboard_z_m > 0.5) ? wave.cfg.freeboard_z_m : 4.0;
                c.ocean_current_xy_m_s = read_vec_v22<2>(ocean_current_xy);
                c.thruster_fault_index = thruster_fault_index;
                c.dp_enabled = dp_enabled;
                self.init(c, wave);
            },
            nb::arg("wave"),
            nb::arg("ocean_current_xy") = std::make_tuple(0.45, -0.20),
            nb::arg("thruster_fault_index") = -1,
            nb::arg("dp_enabled") = true
        )
        .def(
            "step_tuple",
            [](asds::BargeCummins6DofCpp& self,
               double t_s,
               double dt_s,
               const asds::AsdsWaveModelCpp& wave,
               nb::handle ext_force_w,
               nb::handle ext_torque_w,
               nb::handle wind_enu) {
                const auto d = self.step(
                    t_s,
                    dt_s,
                    wave,
                    read_vec_v22<3>(ext_force_w),
                    read_vec_v22<3>(ext_torque_w),
                    read_vec_v22<3>(wind_enu)
                );
                return std::make_tuple(
                    d.pos_enu_m,
                    d.vel_enu_m_s,
                    d.heave_m,
                    d.roll_rad,
                    d.pitch_rad,
                    d.yaw_rad,
                    d.tilt_deg
                );
            },
            nb::arg("t_s"),
            nb::arg("dt_s"),
            nb::arg("wave"),
            nb::arg("ext_force_world_n") = std::make_tuple(0.0, 0.0, 0.0),
            nb::arg("ext_torque_world_nm") = std::make_tuple(0.0, 0.0, 0.0),
            nb::arg("wind_enu_m_s") = std::make_tuple(0.0, 0.0, 0.0)
        )
        .def("diag_dict", [](const asds::BargeCummins6DofCpp& self) {
            nb::dict d;
            d["dp_drift_m"] = self.diag.dp_drift_m;
            d["dp_power_kw"] = self.diag.dp_power_kw;
            d["dp_saturated"] = self.diag.dp_saturated;
            d["thruster_force_n"] = self.diag.thruster_force_n;
            d["peak_impact_heave_dip_m"] = self.diag.peak_impact_heave_dip_m;
            d["peak_impact_heel_deg"] = self.diag.peak_impact_heel_deg;
            d["newman_wave_drift_n"] = self.diag.newman_wave_drift_n;
            return d;
        });

    m.def(
        "compute_ground_vortex_3d_cpp",
        [](double h_noz_m,
           double thrust_n,
           nb::handle vel_air_enu,
           nb::handle rot_wb,
           double cg_m,
           double z_noz,
           double time_s,
           bool upper_attached) {
            const auto o = sys::compute_ground_vortex_3d(
                h_noz_m,
                thrust_n,
                read_vec_v22<3>(vel_air_enu),
                read_vec_v22<9>(rot_wb),
                cg_m,
                z_noz,
                time_s,
                upper_attached
            );
            return std::make_tuple(
                o.force_world_n, o.torque_body_nm, o.heat_flux_surge_w_m2, o.vortex_intensity
            );
        },
        nb::arg("h_noz_m"),
        nb::arg("thrust_n"),
        nb::arg("vel_air_enu"),
        nb::arg("rot_wb"),
        nb::arg("cg_station_m"),
        nb::arg("nozzle_station_m"),
        nb::arg("time_s"),
        nb::arg("upper_attached") = false
    );
    m.def(
        "ground_vortex_nominal_comp_enu_cpp",
        [](double nozzle_height_m, double thrust_n, nb::handle vel_air_est) {
            return fsw::ground_vortex_nominal_comp_enu(
                nozzle_height_m, thrust_n, read_vec_v22<3>(vel_air_est)
            );
        }
    );
    m.def("miles_discrete_baffle_factor_cpp", &slosh::miles_discrete_baffle_factor, nb::arg("liquid_depth_m"));
    m.def(
        "step_slosh_mode2_v70_cpp",
        [](double dt_s,
           double main_prop_kg,
           double cg_m,
           nb::handle a_b,
           double omega_z,
           const slosh::DualSloshParams& p,
           int n_steps) {
            slosh::SloshMode2StateCpp st{};
            slosh::SloshMode2OutCpp last{};
            for (int k = 0; k < std::max(1, n_steps); ++k) {
                last = slosh::step_slosh_mode2_v70(
                    st, dt_s, main_prop_kg, cg_m, read_vec_v22<3>(a_b), omega_z, p
                );
            }
            return std::make_tuple(
                last.torque_body_nm, last.lateral_force_xy_n, last.mode2_freq_hz
            );
        },
        nb::arg("dt_s"),
        nb::arg("main_propellant_kg"),
        nb::arg("cg_station_m"),
        nb::arg("a_b"),
        nb::arg("omega_z_rad_s"),
        nb::arg("params"),
        nb::arg("n_steps") = 1
    );
    m.def(
        "compute_aframe_leg_kinematics_and_binding_cpp",
        [](nb::handle leg_stroke_4,
           double max_leg_force_n,
           double horiz_speed_m_s,
           double deck_mu,
           double incl_deg,
           double strut_len_m) {
            const auto o = flex::compute_aframe_leg_kinematics_and_binding(
                read_vec_v22<4>(leg_stroke_4),
                max_leg_force_n,
                horiz_speed_m_s,
                deck_mu,
                incl_deg,
                strut_len_m
            );
            return std::make_tuple(
                o.max_radial_scrub_m, o.max_strut_lateral_moment_nm, o.max_binding_ratio
            );
        },
        nb::arg("leg_stroke_m"),
        nb::arg("max_leg_force_n"),
        nb::arg("horiz_contact_speed_m_s"),
        nb::arg("deck_friction_mu") = 0.35,
        nb::arg("aframe_inclination_deg") = 28.0,
        nb::arg("leg_strut_length_m") = 5.4
    );
    nb::class_<flex::MinerFatigueTrackerCpp>(m, "MinerFatigueTrackerCpp")
        .def(nb::init<>())
        .def("reset", &flex::MinerFatigueTrackerCpp::reset)
        .def("step", &flex::MinerFatigueTrackerCpp::step)
        .def("total_flight_damage_d", &flex::MinerFatigueTrackerCpp::total_flight_damage_d)
        .def_ro("hcf_damage", &flex::MinerFatigueTrackerCpp::hcf_damage_)
        .def_ro("lcf_thermal_damage", &flex::MinerFatigueTrackerCpp::lcf_thermal_damage_)
        .def_ro("peak_stress_mpa", &flex::MinerFatigueTrackerCpp::peak_stress_mpa_)
        .def_ro("peak_torsion_deg", &flex::MinerFatigueTrackerCpp::peak_torsion_deg_);
    m.def(
        "compute_4leg_aero_v70_cpp",
        [](nb::handle vel_air,
           nb::handle rot_wb,
           double rho,
           double gear_ext,
           double cg_m,
           bool upper_attached,
           nb::handle scale_4,
           double engine_throttle) {
            const auto o = v32::compute_leg_deploy_aero_3d(
                read_vec_v22<3>(vel_air),
                read_vec_v22<9>(rot_wb),
                rho,
                gear_ext,
                cg_m,
                upper_attached,
                true,
                read_vec_v22<4>(scale_4),
                engine_throttle
            );
            return std::make_tuple(o.force_world_n, o.torque_body_nm, o.drag_mag_n);
        }
    );
    nb::class_<v32::MultiZoneTpsModelCpp>(m, "MultiZoneTpsModelCpp")
        .def(nb::init<>())
        .def("reset", &v32::MultiZoneTpsModelCpp::reset, nb::arg("t_init_k") = 288.15)
        .def(
            "step_v70_tuple",
            [](v32::MultiZoneTpsModelCpp& self,
               double dt_s,
               double heat_flux_w_m2,
               double t_amb_k,
               double p_amb_pa,
               double q_dyn_pa,
               double mach,
               double throttle_total,
               bool upper_attached,
               double fin_extension,
               double h_noz_m,
               double s2_plume_heat_w_m2,
               double alpha_deg,
               double fin_defl_max_rad,
               int active_engines,
               bool use_v70_2node,
               double crosswind_speed_m_s,
               bool wet_asds_evap,
               double s2_sidewall_heat_w_m2,
               double ground_vortex_heat_w_m2) {
                const auto o = self.step(
                    dt_s,
                    heat_flux_w_m2,
                    t_amb_k,
                    p_amb_pa,
                    q_dyn_pa,
                    mach,
                    throttle_total,
                    upper_attached,
                    fin_extension,
                    h_noz_m,
                    s2_plume_heat_w_m2,
                    alpha_deg,
                    fin_defl_max_rad,
                    active_engines,
                    use_v70_2node,
                    crosswind_speed_m_s,
                    wet_asds_evap,
                    s2_sidewall_heat_w_m2,
                    ground_vortex_heat_w_m2
                );
                return std::make_tuple(
                    o.temp_k,
                    self.temp_base_back_k,
                    self.temp_tank_wall_k,
                    self.temp_tank_inner_k,
                    self.peak_ali_inner_wall_k,
                    self.cork_pyrolysis_absorbed_mj_m2
                );
            },
            nb::arg("dt_s"),
            nb::arg("heat_flux_w_m2"),
            nb::arg("t_amb_k"),
            nb::arg("p_amb_pa"),
            nb::arg("q_dyn_pa"),
            nb::arg("mach"),
            nb::arg("throttle_total"),
            nb::arg("upper_attached"),
            nb::arg("fin_extension") = 0.0,
            nb::arg("h_noz_m") = 100.0,
            nb::arg("s2_plume_heat_w_m2") = 0.0,
            nb::arg("alpha_deg") = 0.0,
            nb::arg("fin_defl_max_rad") = 0.0,
            nb::arg("active_engines") = 7,
            nb::arg("use_v70_2node") = true,
            nb::arg("crosswind_speed_m_s") = 0.0,
            nb::arg("wet_asds_evap") = false,
            nb::arg("s2_sidewall_heat_w_m2") = 0.0,
            nb::arg("ground_vortex_heat_w_m2") = 0.0
        );
    m.def(
        "eval_srp_asym_v70_cpp",
        [](double mach,
           double vz_b,
           double thrust_n,
           double q_pa,
           double r_body,
           double dt_s,
           nb::handle v_air_xy_b,
           int active_engines,
           bool spm_init) {
            plant::SrpSettingsCpp s{};
            s.buffet_enabled = false;
            s.use_v70_asym_srp = true;
            plant::SrpBuffetFilterCpp bf{};
            bf.lpm_spm_state_ = spm_init;
            const auto o = plant::compute_srp_effects_cpp(
                mach,
                vz_b,
                thrust_n,
                q_pa,
                r_body,
                dt_s,
                false,
                s,
                &bf,
                read_vec_v22<2>(v_air_xy_b),
                active_engines
            );
            return std::make_tuple(
                o.thrust_coeff_ct, o.drag_multiplier, o.buffet_torque_body_nm, o.spm_mode
            );
        },
        nb::arg("mach"),
        nb::arg("vz_b_m_s"),
        nb::arg("thrust_n"),
        nb::arg("q_pa"),
        nb::arg("body_radius_m") = 1.55,
        nb::arg("dt_s") = 0.01,
        nb::arg("v_air_xy_b") = std::make_tuple(0.0, 0.0),
        nb::arg("active_engines") = 3,
        nb::arg("spm_init") = false
    );
}
