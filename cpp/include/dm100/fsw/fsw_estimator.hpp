#pragma once

/// Pure C++20 15-State Multiplicative EKF (MEKF) & Causal Estimator.
///
/// Strictly belongs to `dm100_fsw` — ZERO <mujoco/mujoco.h> or dm100/plant/* dependencies.
/// Exact IEEE-754 float64 mirror of `src/dm100_3d/gnc/mekf.py:CausalEstimator3D`.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "dm100/abi/mass_properties.hpp"
#include "dm100/abi/wire_types.hpp"
#include "dm100/atmosphere_wind.hpp"
#include "dm100/coords.hpp"
#include "dm100/earth_wgs84.hpp"
#include "dm100/forces_3d.hpp"
#include "dm100/gnc/mekf.hpp"
#include "dm100/gnc/notch_filter.hpp"
#include "dm100/linalg.hpp"
#include "dm100/srp_ge_feed.hpp"

namespace dm100::fsw {

[[nodiscard]] inline forces::VehicleForceParams make_force_params(
    const abi::VehicleConfigCpp& v
) noexcept {
    forces::VehicleForceParams p{};
    p.body_radius_m = v.body_radius_m;
    p.body_length_m = v.body_length_m;
    p.nozzle_station_m = v.nozzle_station_m;
    p.rcs_arm_m = v.rcs_arm_m;
    p.axial_cd_ascent = v.axial_cd_ascent;
    p.axial_cd_descent = v.axial_cd_descent;
    p.normal_cd = v.normal_cd;
    p.transonic_drag_rise = v.transonic_drag_rise;
    p.pressure_center_ascent_m = v.pressure_center_ascent_m;
    p.pressure_center_descent_m = v.pressure_center_descent_m;
    p.slender_lift_slope = v.slender_lift_slope;
    p.ascent_slender_lift_slope = v.ascent_slender_lift_slope;
    p.rotation_damping = v.rotation_damping;
    p.roll_damping = v.roll_damping;
    p.sea_level_thrust_n = v.sea_level_thrust_n;
    p.nozzle_exit_area_m2 = v.nozzle_exit_area_m2;
    p.sea_level_isp_s = v.sea_level_isp_s;
    p.rcs_isp_s = v.rcs_isp_s;
    p.gimbal_limit_deg = v.gimbal_limit_deg;
    p.fin_station_m = v.fin_station_m;
    p.fin_radial_center_m = v.fin_radial_center_m;
    p.fin_per_area_m2 = v.fin_per_area_m2;
    p.fin_control_max_alpha_deg = v.fin_control_max_alpha_deg;
    p.fin_base_drag_coeff = v.fin_base_cd;
    p.fin_lift_slope_rad_inv = v.fin_lift_slope_rad_inv;
    p.fin_max_lift_coeff = v.fin_max_cl;
    p.fin_induced_drag_factor = v.fin_induced_drag_factor;
    p.fin_hinge_arm_m = v.fin_hinge_arm_m;
    p.fin_hinge_limit_nm = v.fin_per_hinge_limit_nm;
    p.use_v60_core_physics = v.use_v60_core_physics;
    return p;
}

class CausalEstimator3DCpp {
public:
    abi::VehicleConfigCpp vehicle{};
    forces::VehicleForceParams force_params{};
    const atmo::AtmosphereLUTCORE* forecast_atmo{nullptr};
    const atmo::Wind3DLUTCORE* forecast_wind{nullptr};
    double latitude_deg{37.0};
    bool coriolis_enabled{true};
    bool planar_coriolis_only{false};
    abi::SensorConfig3DCpp sensor_config{};
    double control_dt_s{0.02};
    abi::GncV2ConfigCpp gnc_v2{};

    // Nominal MEKF state
    bool initialized{false};
    double last_meas_t{0.0};
    Vec3 p{0.0, 0.0, 0.0};
    Vec3 v{0.0, 0.0, 0.0};
    Vec4 q{1.0, 0.0, 0.0, 0.0};
    Vec3 b_a{0.0, 0.0, 0.0};
    Vec3 b_g{0.0, 0.0, 0.0};
    gnc::Mat15 P{};

    // Measurement matrices
    double H_meas[9 * 15]{};
    double R_meas[9 * 9]{};
    double H_gps[6 * 15]{};
    double R_gps[6 * 6]{};
    double H_att[3 * 15]{};
    double R_att_pad[3 * 3]{};
    double R_att_st[3 * 3]{};

    // Fixed-capacity ring buffer for command history (maxlen = 64)
    static constexpr std::size_t kCmdHistCap = 64;
    struct CmdEntry {
        double exec_end{0.0};
        abi::ActuatorCommand3DCpp cmd{};
    };
    std::array<CmdEntry, kCmdHistCap> cmd_hist_{};
    std::size_t cmd_head_{0};
    std::size_t cmd_count_{0};

    Vec3 torque_bias_body_nm{0.0, 0.0, 0.0};
    Vec3 last_omega_filt_{0.0, 0.0, 0.0};
    Vec3 dob_rcs_valve_nm_{0.0, 0.0, 0.0};

    struct AngSample {
        double t{0.0};
        Vec3 om_b{};
        Vec3 i_vec{};
        Vec4 q{};
        Vec3 p{};
        Vec3 v{};
        double thr{0.0};
        Vec2 gim{};
        Vec4 fin{};
        double fext{0.0};
    };
    bool has_prev_ang_{false};
    AngSample prev_ang_{};

    bool has_sep_time_{false};
    double sep_time_s_{0.0};

    // DM100 3D v2 Strapdown INS + Elliptic CSI Filter + Matched DOB state
    Vec3 a_dist_world_{0.0, 0.0, 0.0};
    std::optional<gnc::StructuralFilter3DCpp> csi_omega_filter_;
    std::optional<gnc::StructuralFilter3DCpp> csi_dob_torque_filter_;
    gnc::RollTorsionFilterCpp roll_om_filter_{};
    gnc::RollTorsionFilterCpp roll_dob_filter_{};

    double gps_outage_s_{0.0};
    bool in_gps_blackout_{false};
    struct GpsInnov {
        Vec3 dp{};
        Vec3 dv{};
    };
    std::array<GpsInnov, 3> gps_reacq_buf_{};
    std::size_t gps_reacq_head_{0};
    std::size_t gps_reacq_count_{0};
    bool has_gps_reacq_start_{false};
    double gps_reacq_start_s_{0.0};
    bool gps_reacq_slewing_{false};
    bool has_radar_foot_height_{false};
    double radar_foot_height_m_{0.0};

    // v2.3.0 causal ASDS barge datalink latch for moving-deck radar plane fusion
    bool has_deck_state_{false};
    double last_deck_t_{0.0};
    Vec3 last_deck_p_{0.0, 0.0, 0.0};
    Vec3 last_deck_v_{0.0, 0.0, 0.0};
    Vec4 last_deck_q_{1.0, 0.0, 0.0, 0.0};
    Vec3 last_deck_om_{0.0, 0.0, 0.0};

    // v3.2.0 Integrated Causal Sensor FDIR state (strictly gated on gnc_v2.use_sensor_fdir)
    bool sensor_fdir_radar_fault{false};
    int radar_stuck_count_{0};
    int radar_raim_count_{0};
    bool has_prev_radar_range_{false};
    double prev_radar_range_m_{0.0};
    bool sensor_fdir_gyro_fault{false};
    int gyro_fault_channel_{-1};
    std::array<int, 3> gyro_disagree_count_{0, 0, 0};
    bool sensor_fdir_pyro_isolated{false};
    int pyro_isolated_ticks_{0};
    bool prev_upper_attached_{true};
    double sep_detect_time_s_{-1e9};
    Vec3 last_clean_accel_b_{0.0, 0.0, 0.0};
    Vec3 last_clean_omega_b_{0.0, 0.0, 0.0};
    bool sensor_fdir_plume_mitigated{false};
    int plume_mitigated_ticks_{0};
    // v6.5.0 L10.3 Hardened Sensor FDIR (CUSUM gyro, 2-ch parity, accel AR, radar clamp iso)
    int gyro_fault_channel2_{-1};
    int gyro_2ch_disagree_count_{0};
    std::array<double, 3> gyro_cusum_{0.0, 0.0, 0.0};
    bool sensor_fdir_cusum_gyro{false};
    bool sensor_fdir_gyro_2ch{false};
    int accel_anom_count_{0};
    bool sensor_fdir_accel_anomaly{false};
    int radar_clamp_consec_{0};
    bool radar_clamp_isolated_{false};
    std::uint32_t sensor_health_mask_{0u};

    // v6.5.0 L8.3/L8.4 NIS monitor, 2-state Mass/Thrust-Scale KF, 4-band Wind/Rho & Momentum DOB
    double last_gps_nis_{0.0};
    double last_st_nis_{0.0};
    int gps_chi2_rejects_{0};
    int st_chi2_rejects_{0};
    bool has_m_kf_{false};
    double m_kf_kg_{0.0};
    double p_m_kf_{400.0};
    double thrust_scale_kf_{1.0};
    std::array<Vec2, 4> wind_est_xy_4_{};
    double rho_scale_est_{1.0};
    bool has_mom_dob_{false};
    Vec3 l_hat_body_{0.0, 0.0, 0.0};
    Vec3 prev_dob_tau_{0.16, 0.16, 0.22};
    bool has_acc_gust_{false};
    Vec2 acc_gust_df_fast_{0.0, 0.0};
    Vec2 acc_gust_df_slow_{0.0, 0.0};
    Vec2 acc_gust_tau_nm_{0.0, 0.0};

    // v10.0 SOTA Phase 1b (Loop 24): Zero-heap exact-physics 1-state Thrust-Scale KF + 16-knot wind RLS
    bool v100_ts_rls_init_{false};
    double v100_ts_hat_{1.0};
    double v100_dm_hat_kg_{0.0};
    double v100_last_thr_{-1.0};
    std::array<double, 4> v100_ts_p_{0.035 * 0.035, 0.0, 0.0, 1.0};
    bool v100_wind_rls_init_{false};
    bool v100_wind_has_obs_{false};
    std::array<Vec2, 16> v100_wind_knots_{};
    std::array<double, 256> v100_wind_p_{};
    // v10.0 SOTA Phase 2 (Loop 7/24): Causal 3D Descent ESO (alpha-orthogonal wind residual & Cd scale)
    bool v100_eso_has_obs_{false};
    double v100_eso_cd_scale_{1.0};
    Vec2 v100_eso_wind_xy_{0.0, 0.0};
    double v100_eso_wind_alt_m_{0.0};
    double eso_cd_warmup_s_{0.0};
    // v11.0 Pillar 2: Zero-lag thrust-immune b_z-orthogonal ascent normal-accel residual
    bool v110_asc_a_perp_valid_{false};
    Vec3 v110_asc_a_perp_enu_{0.0, 0.0, 0.0};

    [[nodiscard]] static double med3(double a, double b, double c) noexcept {
        return std::max(std::min(a, b), std::min(std::max(a, b), c));
    }

    void init_zero_heap(
        const abi::VehicleConfigCpp& veh,
        const atmo::AtmosphereLUTCORE* atmo_ptr,
        const atmo::Wind3DLUTCORE* wind_ptr,
        double lat_deg,
        bool coriolis,
        bool planar_coriolis,
        const abi::SensorConfig3DCpp& sc,
        double dt_s,
        const abi::GncV2ConfigCpp& gv2,
        const std::array<double, 6>* sos_ascent,
        std::size_t n_sos_ascent,
        const std::array<double, 6>* sos_booster,
        std::size_t n_sos_booster,
        const std::array<double, 2>* zi_unit_ascent,
        std::size_t n_zi_ascent,
        const std::array<double, 2>* zi_unit_booster,
        std::size_t n_zi_booster
    ) noexcept {
        std::destroy_at(this);
        std::construct_at(this);
        vehicle = veh;
        force_params = make_force_params(veh);
        forecast_atmo = atmo_ptr;
        forecast_wind = wind_ptr;
        latitude_deg = lat_deg;
        coriolis_enabled = coriolis;
        planar_coriolis_only = planar_coriolis;
        sensor_config = sc;
        control_dt_s = dt_s;
        gnc_v2 = gv2;

        // Initial covariance P
        P = gnc::Mat15{};
        if (gnc_v2.use_strapdown_mekf) {
            const double d_att = deg2rad(0.10);
            const double d_bg = deg2rad(0.03);
            const double diag[15] = {
                0.25, 0.25, 0.25,
                0.05, 0.05, 0.05,
                d_att * d_att, d_att * d_att, d_att * d_att,
                0.08 * 0.08, 0.08 * 0.08, 0.08 * 0.08,
                d_bg * d_bg, d_bg * d_bg, d_bg * d_bg,
            };
            for (std::size_t i = 0; i < 15; ++i) P(i, i) = diag[i];
        } else {
            const double diag[15] = {
                1.0, 1.0, 1.0,
                0.5, 0.5, 0.5,
                1e-3, 1e-3, 1e-3,
                0.5, 0.5, 0.5,
                1e-5, 1e-5, 1e-5,
            };
            for (std::size_t i = 0; i < 15; ++i) P(i, i) = diag[i];
        }

        const double sig_p = std::max(sc.position_noise_m, 0.05);
        const double sig_v = std::max(sc.velocity_noise_m_s, 0.03);
        const double sig_att = std::max(deg2rad(sc.attitude_noise_deg), deg2rad(0.015));

        for (int i = 0; i < 9; ++i) H_meas[i * 15 + i] = 1.0;
        for (int i = 0; i < 3; ++i) R_meas[i * 9 + i] = sig_p * sig_p;
        for (int i = 3; i < 6; ++i) R_meas[i * 9 + i] = sig_v * sig_v;
        for (int i = 6; i < 9; ++i) R_meas[i * 9 + i] = sig_att * sig_att;

        for (int i = 0; i < 6; ++i) H_gps[i * 15 + i] = 1.0;
        for (int i = 0; i < 3; ++i) R_gps[i * 6 + i] = sig_p * sig_p;
        for (int i = 3; i < 6; ++i) R_gps[i * 6 + i] = sig_v * sig_v;

        for (int i = 0; i < 3; ++i) {
            H_att[i * 15 + (6 + i)] = 1.0;
            R_att_pad[i * 3 + i] = sig_att * sig_att;
            const double s_st = deg2rad(0.025);
            R_att_st[i * 3 + i] = s_st * s_st;
        }

        if (gnc_v2.use_structural_filter && n_sos_ascent > 0 && n_sos_booster > 0) {
            csi_omega_filter_.emplace(
                sos_ascent,
                n_sos_ascent,
                sos_booster,
                n_sos_booster,
                zi_unit_ascent,
                n_zi_ascent,
                zi_unit_booster,
                n_zi_booster,
                true
            );
            csi_dob_torque_filter_.emplace(
                sos_ascent,
                n_sos_ascent,
                sos_booster,
                n_sos_booster,
                zi_unit_ascent,
                n_zi_ascent,
                zi_unit_booster,
                n_zi_booster,
                true
            );
            if (vehicle.use_v60_core_physics) {
                const double fs_hz = 1.0 / std::max(control_dt_s, 1e-4);
                csi_omega_filter_->enable_mass_scheduled(vehicle.main_propellant_kg, fs_hz);
                csi_dob_torque_filter_->enable_mass_scheduled(vehicle.main_propellant_kg, fs_hz);
            }
        }
        roll_om_filter_.init(1.0 / std::max(control_dt_s, 1e-4));
        roll_dob_filter_.init(1.0 / std::max(control_dt_s, 1e-4));
    }

    void init(
        const abi::VehicleConfigCpp& veh,
        const atmo::AtmosphereLUTCORE* atmo_ptr,
        const atmo::Wind3DLUTCORE* wind_ptr,
        double lat_deg,
        bool coriolis,
        bool planar_coriolis,
        const abi::SensorConfig3DCpp& sc,
        double dt_s,
        const abi::GncV2ConfigCpp& gv2,
        const std::vector<std::array<double, 6>>& sos_ascent,
        const std::vector<std::array<double, 6>>& sos_booster,
        const std::vector<std::array<double, 2>>& zi_unit_ascent,
        const std::vector<std::array<double, 2>>& zi_unit_booster
    ) noexcept {
        init_zero_heap(
            veh,
            atmo_ptr,
            wind_ptr,
            lat_deg,
            coriolis,
            planar_coriolis,
            sc,
            dt_s,
            gv2,
            sos_ascent.data(),
            sos_ascent.size(),
            sos_booster.data(),
            sos_booster.size(),
            zi_unit_ascent.data(),
            zi_unit_ascent.size(),
            zi_unit_booster.data(),
            zi_unit_booster.size()
        );
    }

    void record_command(double time_s, const abi::ActuatorCommand3DCpp& cmd) noexcept {
        const double exec_end =
            time_s + static_cast<double>(sensor_config.action_delay_steps + 1) * control_dt_s;
        if (cmd_count_ < kCmdHistCap) {
            cmd_hist_[(cmd_head_ + cmd_count_) % kCmdHistCap] = {exec_end, cmd};
            ++cmd_count_;
        } else {
            cmd_hist_[cmd_head_] = {exec_end, cmd};
            cmd_head_ = (cmd_head_ + 1) % kCmdHistCap;
        }
    }

    void reset_torque_bias_on_reconfig(bool upper_attached, bool reset_roll = false) noexcept {
        if (reset_roll) {
            torque_bias_body_nm[2] = 0.0;
            roll_dob_filter_.reset(0.0);
            if (has_mom_dob_ && has_prev_ang_) {
                l_hat_body_[2] = prev_ang_.i_vec[2] * prev_ang_.om_b[2];
            }
            if (vehicle.use_v60_core_physics) {
                // L10.2: Keep has_prev_ang_ intact so pitch/yaw DOB is never frozen on Fin-Jam!
                return;
            }
        } else {
            torque_bias_body_nm[0] = 0.0;
            torque_bias_body_nm[1] = 0.0;
            if (csi_dob_torque_filter_.has_value()) {
                csi_dob_torque_filter_->reset(0.0, 0.0, upper_attached ? 1 : 0);
            }
            has_mom_dob_ = false;
        }
        has_prev_ang_ = false;
    }

    void damp_roll_torque_bias(double factor) noexcept {
        const double f = clamp_val(factor, 0.0, 1.0);
        torque_bias_body_nm[2] *= f;
        if (has_mom_dob_ && has_prev_ang_) {
            const double l_z = prev_ang_.i_vec[2] * prev_ang_.om_b[2];
            l_hat_body_[2] = l_z - (l_z - l_hat_body_[2]) * f;
        }
    }

    void reset_for_separation(const Vec3& p_new, const Vec3& v_new, double time_s = 0.0) noexcept {
        if (!gnc_v2.use_strapdown_mekf) {
            p = p_new;
            v = v_new;
            b_a = {0.0, 0.0, 0.0};
        } else {
            if (!in_gps_blackout_) {
                p = p_new;
                v = v_new;
            }
            for (std::size_t r = 0; r < 6; ++r) {
                for (std::size_t c = 6; c < 15; ++c) {
                    P(r, c) = 0.0;
                    P(c, r) = 0.0;
                }
            }
            for (std::size_t r = 0; r < 3; ++r) {
                for (std::size_t c = 0; c < 3; ++c) {
                    P(r, c) = (r == c) ? 0.5 : 0.0;
                    P(3 + r, 3 + c) = (r == c) ? 0.25 : 0.0;
                }
            }
            a_dist_world_ = {0.0, 0.0, 0.0};
            if (csi_omega_filter_.has_value()) {
                if (vehicle.use_v60_core_physics) {
                    // L9.4: Bumpless steady-state initialization at separation (no zero-reset bump)
                    csi_omega_filter_->set_regime(
                        false, csi_omega_filter_->last_out_x(), csi_omega_filter_->last_out_y()
                    );
                } else {
                    csi_omega_filter_->set_regime(false, 0.0, 0.0);
                }
            }
            if (csi_dob_torque_filter_.has_value()) {
                csi_dob_torque_filter_->reset(0.0, 0.0, 0);
            }
        }
        torque_bias_body_nm = {0.0, 0.0, 0.0};
        dob_rcs_valve_nm_ = {0.0, 0.0, 0.0};
        roll_dob_filter_.reset(0.0);
        has_prev_ang_ = false;
        has_mom_dob_ = false;
        has_sep_time_ = true;
        sep_time_s_ = time_s;
        if (gnc_v2.use_v120_clean_gnc && time_s > 0.0) {
            // Fix #E1: Prevent 34-44 m double-step & 7-9 s GPS chi2 lockout right after separation
            last_meas_t = time_s;
        }
    }

    [[nodiscard]] abi::EstimatedState3DCpp observe(const abi::TelemetryPacket3DCpp& pkt) noexcept {
        if (gnc_v2.use_strapdown_mekf) {
            return observe_strapdown_v2(pkt);
        }
        return observe_v1(pkt);
    }

private:
    [[nodiscard]] double nominal_mass(const abi::TelemetryPacket3DCpp& pkt) const noexcept {
        return vehicle.booster_dry_mass_kg() + std::max(pkt.main_propellant_kg, 0.0) +
               std::max(pkt.rcs_propellant_kg, 0.0) +
               (pkt.upper_attached ? vehicle.upper_total_mass_kg : 0.0);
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

    [[nodiscard]] std::pair<double, double> nominal_srp_terms(
        double altitude_m,
        const Vec3& vel_enu,
        const Vec4& q_wxyz,
        double throttle,
        bool upper_attached,
        double time_s,
        int active_engines = 7
    ) const noexcept {
        if ((!gnc_v2.use_srp_iip_feedforward) || upper_attached || throttle <= 1e-6) {
            return {1.0, 0.0};
        }
        const Vec3 atm = forecast_atmo->at(altitude_m);
        const double t_k = atm[0], p_pa = atm[1], rho = atm[2];
        const Vec3 w = forecast_wind->at(altitude_m, time_s);
        const Vec3 v_rel{vel_enu[0] - w[0], vel_enu[1] - w[1], vel_enu[2] - w[2]};
        const double spd = norm3(v_rel);
        if (spd <= 1.0) return {1.0, 0.0};
        const double q_pa = 0.5 * rho * spd * spd;
        const double mach = spd / std::sqrt(1.4 * kRAir * t_k);
        const Mat3 r_wb = coords::quat_to_rotmat(q_wxyz);
        const double vz_b = r_wb[2] * v_rel[0] + r_wb[5] * v_rel[1] + r_wb[8] * v_rel[2];
        double t_nom = 0.0;
        if (throttle > 0.0) {
            if (vehicle.use_v60_core_physics) {
                const int n_act = (gnc_v2.use_v120_clean_gnc && active_engines > 0)
                                      ? std::clamp(active_engines, 1, 7)
                                      : 7;
                const double th_per =
                    clamp_val(throttle * (7.0 / static_cast<double>(n_act)), 0.0, 1.2);
                const auto eo = forces::compute_single_engine_thrust_v60(
                    th_per,
                    p_pa,
                    vehicle.sea_level_thrust_n,
                    vehicle.nozzle_exit_area_m2,
                    vehicle.sea_level_isp_s,
                    1.0,
                    1.0
                );
                t_nom = static_cast<double>(n_act) * eo.thrust_n;
            } else {
                t_nom = throttle * (vehicle.sea_level_thrust_n +
                                    vehicle.nozzle_exit_area_m2 * (101'325.0 - p_pa));
            }
        }
        const double r_body = vehicle.body_radius_m;
        const double drag_mult = sys::srp_nominal_drag_multiplier(
            mach, vz_b, t_nom, q_pa, r_body, gnc_v2.srp_nominal_eta, false
        );
        const double cp_shift =
            sys::srp_nominal_cp_shift_m(mach, vz_b, t_nom, q_pa, r_body, -1.4, 2.0, false);
        return {drag_mult, cp_shift};
    }

    [[nodiscard]] double nominal_transonic_cp_shift_m(
        double altitude_m, const Vec3& vel_enu, bool upper_attached, double time_s
    ) const noexcept {
        if (!gnc_v2.use_v65_smooth_gnc) return 0.0;
        const Vec3 atm = forecast_atmo->at(altitude_m);
        const double t_k = atm[0];
        const Vec3 w = forecast_wind->at(altitude_m, time_s);
        const Vec3 v_rel{vel_enu[0] - w[0], vel_enu[1] - w[1], vel_enu[2] - w[2]};
        const double spd = norm3(v_rel);
        if (spd <= 1.0) return 0.0;
        const double mach = spd / std::sqrt(1.4 * kRAir * std::max(t_k, 150.0));
        if (mach < 0.65 || mach > 1.65) return 0.0;
        const double dm = (mach - 1.02) / 0.14;
        const double env = std::exp(-(dm * dm));
        // L6.3: Causal nominal transonic CP feedforward (0.85 m nominal design schedule)
        return (upper_attached ? -1.0 : 0.55) * 0.85 * env;
    }

    [[nodiscard]] Vec3 nominal_world_accel(
        const abi::TelemetryPacket3DCpp& pkt, const Vec4& q_wxyz, const Vec3& omega_b
    ) const noexcept {
        const double mass = nominal_mass(pkt);
        const auto mp = mass_props(mass, pkt.gear_extension, pkt.upper_attached, pkt.rcs_propellant_kg);
        const double thr_cl = clamp_val(pkt.engine_throttle, 0.0, 1.0);
        // Fix #E2: Pass pkt.active_engines so 1-eng / 3-eng thrust model matches plant (no -11.9/-52.2 kN fake bias!)
        const int n_eng_nom =
            (gnc_v2.use_v120_clean_gnc && pkt.active_engines > 0) ? pkt.active_engines : 7;
        const auto [srp_drag_mult, srp_cp_shift] = nominal_srp_terms(
            p[2], v, q_wxyz, thr_cl, pkt.upper_attached, pkt.measurement_time_s, n_eng_nom
        );
        const double tr_cp =
            nominal_transonic_cp_shift_m(p[2], v, pkt.upper_attached, pkt.measurement_time_s);
        const auto ft = forces::compute_forces_and_torques_3d(
            p[2],
            v,
            q_wxyz,
            omega_b,
            mp.cg_station_m,
            thr_cl,
            pkt.gimbal_rad,
            {0.0, 0.0, 0.0},
            pkt.fin_deflection_rad,
            pkt.fin_extension,
            *forecast_atmo,
            *forecast_wind,
            pkt.measurement_time_s,
            force_params,
            pkt.upper_attached,
            1.0,
            1.0,
            1.0,
            {0.0, 0.0, 0.0},
            srp_drag_mult,
            srp_cp_shift + tr_cp,
            {0.0, 0.0, 0.0},
            n_eng_nom
        );
        double g_loc = 0.0;
        Vec3 a_cor{};
        if (gnc_v2.use_wgs84_gravity) {
            g_loc = earth::wgs84_normal_gravity(latitude_deg, p[2]);
            a_cor = earth::wgs84_coriolis_and_transport_enu(
                p[2], v, latitude_deg, coriolis_enabled, planar_coriolis_only
            );
        } else {
            g_loc = earth::fast_gravity(p[2]);
            a_cor = forces::compute_coriolis_and_centrifugal_3d(
                p[2], v, latitude_deg, coriolis_enabled, planar_coriolis_only
            );
        }
        if (pkt.on_pad && pkt.upper_attached && ft.force_world_n[2] < mass * g_loc) {
            return {0.0, 0.0, 0.0};
        }
        Vec3 f_w_nom = ft.force_world_n;
        if (gnc_v2.use_v120_clean_gnc && (!pkt.upper_attached) && (!pkt.on_pad) &&
            (!pkt.touchdown_detected) && n_eng_nom == 1 && ft.thrust_n > 1.0) {
            // Fix #E2b: Match plant nominal ground-effect & ground-vortex so a_dist_world_
            // does NOT double-count f_ge_z / f_gv with v12_terminal_landing feedforward!
            const double z_surf =
                gnc_v2.use_asds_landing
                    ? (has_deck_state_ ? last_deck_p_[2] : gnc_v2.asds_deck_mean_z_m)
                    : 0.0;
            const Mat3 r_wb_n = coords::quat_to_rotmat(q_wxyz);
            const double h_noz_n =
                (p[2] + (vehicle.nozzle_station_m - mp.cg_station_m) * r_wb_n[8]) - z_surf;
            if (h_noz_n < 15.0 && h_noz_n > -2.0) {
                const double w_ge = 1.0 - smoothstep((h_noz_n - 12.0) / 3.0);
                f_w_nom[2] +=
                    w_ge * ft.thrust_n * gnc_v2.ground_effect_nominal_coeff *
                    std::exp(-std::max(0.0, h_noz_n) / (2.4 * 1.56));
                if (gnc_v2.use_v70_ground_vortex_ff && h_noz_n > -1.0) {
                    const Vec3 w_gv = forecast_wind->at(p[2], pkt.measurement_time_s);
                    const Vec3 va_gv{v[0] - w_gv[0], v[1] - w_gv[1], v[2] - w_gv[2]};
                    const double h_gv = std::max(0.25, h_noz_n);
                    const double vc_gv = std::hypot(va_gv[0], va_gv[1]);
                    const double inten_gv =
                        (1.0 - smoothstep((h_gv - 10.0) / 5.0)) * std::exp(-h_gv / 4.8) *
                        (0.20 + 0.80 * clamp_val(vc_gv / 18.0, 0.0, 1.0));
                    if (inten_gv > 1e-6) {
                        const double f_lat = std::min(0.024 * ft.thrust_n, 4'800.0) * inten_gv;
                        const double ux = (vc_gv > 0.25) ? (-va_gv[0] / vc_gv) : 0.0;
                        const double uy = (vc_gv > 0.25) ? (-va_gv[1] / vc_gv) : 0.0;
                        f_w_nom[0] += 0.85 * f_lat * ux;
                        f_w_nom[1] += 0.85 * f_lat * uy;
                        f_w_nom[2] -= 0.85 * std::min(0.012 * ft.thrust_n, 2'400.0) * inten_gv *
                                      smoothstep((h_gv - 1.5) / 2.5);
                    }
                }
            }
        }
        return {
            f_w_nom[0] / mass + a_cor[0],
            f_w_nom[1] / mass + a_cor[1],
            f_w_nom[2] / mass + a_cor[2] - g_loc,
        };
    }

    struct StrapdownAccelOut {
        Vec3 a_w;
        Mat3 r_wb;
        Vec3 a_b_corr;
    };

    [[nodiscard]] StrapdownAccelOut strapdown_world_accel(
        const abi::TelemetryPacket3DCpp& pkt, const Vec4& q_wxyz, const Vec3& a_meas_b
    ) const noexcept {
        const Mat3 r_wb = coords::quat_to_rotmat(q_wxyz);
        const Vec3 a_b_corr = v3_sub(a_meas_b, b_a);
        if (pkt.on_pad && pkt.upper_attached) {
            return {{0.0, 0.0, 0.0}, r_wb, a_b_corr};
        }
        double g_loc = 0.0;
        Vec3 a_cor{};
        if (gnc_v2.use_wgs84_gravity) {
            g_loc = earth::wgs84_normal_gravity(latitude_deg, p[2]);
            a_cor = earth::wgs84_coriolis_and_transport_enu(
                p[2], v, latitude_deg, coriolis_enabled, planar_coriolis_only
            );
        } else {
            g_loc = earth::fast_gravity(p[2]);
            a_cor = forces::compute_coriolis_and_centrifugal_3d(
                p[2], v, latitude_deg, coriolis_enabled, planar_coriolis_only
            );
        }
        const Vec3 aw_spec = m3_mul_v3(r_wb, a_b_corr);
        return {
            {aw_spec[0] + a_cor[0], aw_spec[1] + a_cor[1], aw_spec[2] + a_cor[2] - g_loc},
            r_wb,
            a_b_corr,
        };
    }

    struct PredActuatorsOut {
        Vec2 gim;
        double thr;
        Vec4 fins;
    };

    [[nodiscard]] PredActuatorsOut predict_actuators(
        const abi::TelemetryPacket3DCpp& pkt
    ) const noexcept {
        Vec2 gim = pkt.gimbal_rad;
        double thr = pkt.engine_throttle;
        Vec4 fins = pkt.fin_deflection_rad;
        double begin = pkt.measurement_time_s;
        const double g_tau = vehicle.gimbal_tau_s;
        const double e_tau = vehicle.nominal_engine_tau_s;
        const double f_tau = vehicle.fin_actuator_tau_s;

        for (std::size_t idx = 0; idx < cmd_count_; ++idx) {
            const auto& entry = cmd_hist_[(cmd_head_ + idx) % kCmdHistCap];
            if (entry.exec_end <= begin + 1e-12) continue;
            const double dur = std::min(entry.exec_end, pkt.time_s) - begin;
            if (dur <= 0.0) continue;
            if ((!gnc_v2.use_strapdown_mekf) || (pkt.engine_throttle >= 1e-3)) {
                thr = entry.cmd.throttle_cmd + (thr - entry.cmd.throttle_cmd) * std::exp(-dur / e_tau);
            }
            const double eg = std::exp(-dur / g_tau);
            gim[0] = entry.cmd.gimbal_rad[0] + (gim[0] - entry.cmd.gimbal_rad[0]) * eg;
            gim[1] = entry.cmd.gimbal_rad[1] + (gim[1] - entry.cmd.gimbal_rad[1]) * eg;
            const double ef = std::exp(-dur / f_tau);
            for (std::size_t i = 0; i < 4; ++i) {
                fins[i] =
                    entry.cmd.fin_deflection_rad[i] + (fins[i] - entry.cmd.fin_deflection_rad[i]) * ef;
            }
            begin += dur;
        }
        return {gim, clamp_val(thr, 0.0, 1.0), fins};
    }

    gnc::MekfJosephOut joseph_update(
        const double* h_mat,
        const double* r_mat,
        const double* y_innov,
        int m,
        double gain_scale = 1.0,
        double ba_clip = 0.45,
        bool mask_roll_schmidt = false,
        double chi2_gate = 0.0
    ) noexcept {
        const auto out = gnc::mekf_joseph_update(
            p, v, q, b_a, b_g, P, h_mat, r_mat, y_innov, m, gain_scale, ba_clip,
            mask_roll_schmidt, chi2_gate
        );
        p = out.p;
        v = out.v;
        q = out.q;
        b_a = out.b_a;
        b_g = out.b_g;
        P = out.P;
        return out;
    }

    void update_torque_bias_3d(
        const abi::TelemetryPacket3DCpp& pkt, const Vec4& q_wxyz, const Vec3& om_b
    ) noexcept {
        const bool matched_dob = gnc_v2.use_structural_filter;
        if (((!matched_dob) && pkt.upper_attached) || pkt.on_pad || pkt.touchdown_detected ||
            (has_sep_time_ && pkt.measurement_time_s < sep_time_s_ + 0.35)) {
            has_prev_ang_ = false;
            has_mom_dob_ = false;
            has_acc_gust_ = false;
            acc_gust_df_fast_ = {0.0, 0.0};
            acc_gust_df_slow_ = {0.0, 0.0};
            acc_gust_tau_nm_ = {0.0, 0.0};
            torque_bias_body_nm = {0.0, 0.0, 0.0};
            dob_rcs_valve_nm_ = {0.0, 0.0, 0.0};
            roll_dob_filter_.reset(0.0);
            if (csi_dob_torque_filter_.has_value()) {
                csi_dob_torque_filter_->reset(0.0, 0.0, pkt.upper_attached ? 1 : 0);
            }
            return;
        }
        if (pkt.packet_dropped) return;

        const double mass = nominal_mass(pkt);
        const auto mp = mass_props(mass, pkt.gear_extension, pkt.upper_attached, pkt.rcs_propellant_kg);
        const Vec3 i_vec = mp.inertia_diag_kg_m2;
        const AngSample cur{
            pkt.measurement_time_s,
            om_b,
            i_vec,
            q_wxyz,
            p,
            v,
            clamp_val(pkt.engine_throttle, 0.0, 1.0),
            pkt.gimbal_rad,
            pkt.fin_deflection_rad,
            pkt.fin_extension,
        };
        if (has_prev_ang_ && pkt.measurement_time_s <= prev_ang_.t + 1e-9) {
            return;
        }
        const bool had_prev = has_prev_ang_;
        const AngSample prev = prev_ang_;
        prev_ang_ = cur;
        has_prev_ang_ = true;
        if (!had_prev) return;

        const double dt = pkt.measurement_time_s - prev.t;
        if (dt <= 1e-5 || dt > 0.25) return;

        Vec3 rcs_avg{0.0, 0.0, 0.0};
        bool has_mask_exec = false;
        std::array<bool, 7> mask_exec{};
        if (cmd_count_ > 0) {
            for (std::size_t rev = 0; rev < cmd_count_; ++rev) {
                const std::size_t idx = (cmd_head_ + cmd_count_ - 1 - rev) % kCmdHistCap;
                const auto& entry = cmd_hist_[idx];
                if (entry.exec_end - control_dt_s <= pkt.measurement_time_s + 1e-9) {
                    if (pkt.rcs_propellant_kg > 0.0) {
                        rcs_avg = entry.cmd.rcs_torque_nm;
                    }
                    has_mask_exec = entry.cmd.has_engine_mask_7;
                    mask_exec = entry.cmd.engine_mask_7;
                    break;
                }
            }
        }

        const Vec3 om_mid{
            0.5 * (prev.om_b[0] + om_b[0]),
            0.5 * (prev.om_b[1] + om_b[1]),
            0.5 * (prev.om_b[2] + om_b[2]),
        };
        const double q_dot = prev.q[0] * q_wxyz[0] + prev.q[1] * q_wxyz[1] +
                             prev.q[2] * q_wxyz[2] + prev.q[3] * q_wxyz[3];
        const double q_sgn = (q_dot >= 0.0) ? 1.0 : -1.0;
        const Vec4 q_mid = coords::normalize_quat_wxyz(
            {
                prev.q[0] + q_sgn * q_wxyz[0],
                prev.q[1] + q_sgn * q_wxyz[1],
                prev.q[2] + q_sgn * q_wxyz[2],
                prev.q[3] + q_sgn * q_wxyz[3],
            },
            true
        );
        const Vec3 p_mid{
            0.5 * (prev.p[0] + p[0]), 0.5 * (prev.p[1] + p[1]), 0.5 * (prev.p[2] + p[2])
        };
        const Vec3 v_mid{
            0.5 * (prev.v[0] + v[0]), 0.5 * (prev.v[1] + v[1]), 0.5 * (prev.v[2] + v[2])
        };
        const double thr_mid = 0.5 * (prev.thr + cur.thr);
        const Vec2 gim_mid{0.5 * (prev.gim[0] + cur.gim[0]), 0.5 * (prev.gim[1] + cur.gim[1])};
        const Vec4 fin_mid{
            0.5 * (prev.fin[0] + cur.fin[0]),
            0.5 * (prev.fin[1] + cur.fin[1]),
            0.5 * (prev.fin[2] + cur.fin[2]),
            0.5 * (prev.fin[3] + cur.fin[3]),
        };
        const double fext_mid = 0.5 * (prev.fext + cur.fext);
        const double t_mid = 0.5 * (prev.t + pkt.measurement_time_s);

        if (vehicle.rcs_proportional_mode) {
            // Exact proportional vernier RCS deadband + analytical 1st-order valve-lag average
            const double b_xy = vehicle.eff_rcs_xy_max();
            const double b_z = std::min(vehicle.rcs_roll_torque_limit_nm, 12'000.0);
            const double v_tau = vehicle.eff_rcs_valve_tau();
            const double e_v = std::exp(-dt / std::max(v_tau, 1e-4));
            const double tau_over_dt = v_tau / std::max(dt, 1e-4);
            for (std::size_t ax = 0; ax < 3; ++ax) {
                const double b_max = (ax < 2) ? b_xy : b_z;
                const double db_p = (ax < 2) ? 15.0 : 5.0;
                double u_p = clamp_val(rcs_avg[ax], -b_max, b_max);
                if (std::abs(u_p) < db_p) {
                    u_p = 0.0;
                }
                const double y0 = dob_rcs_valve_nm_[ax];
                const double y1 = u_p + (y0 - u_p) * e_v;
                dob_rcs_valve_nm_[ax] = y1;
                rcs_avg[ax] = u_p + tau_over_dt * (y0 - y1);
            }
        } else if (gnc_v2.use_v65_smooth_gnc && gnc_v2.use_v65_allocator) {
            // L8.4: PWM RCS quantization awareness for sub-MIB deadband
            for (std::size_t ax = 0; ax < 3; ++ax) {
                const double lo_pwm = (ax < 2) ? 250.0 : 60.0;
                const double w_pwm = smoothstep((std::abs(rcs_avg[ax]) - 0.5 * lo_pwm) / lo_pwm);
                rcs_avg[ax] *= w_pwm;
            }
        }
        const int n_eng_dob =
            (vehicle.use_v60_core_physics && gnc_v2.use_v70_ground_vortex_ff &&
             pkt.active_engines > 0)
                ? pkt.active_engines
                : 7;
        const auto [srp_drag_mid, srp_cp_mid] = nominal_srp_terms(
            p_mid[2],
            v_mid,
            q_mid,
            thr_mid,
            pkt.upper_attached,
            t_mid,
            gnc_v2.use_v120_clean_gnc ? n_eng_dob : 7
        );
        const double tr_cp_mid =
            nominal_transonic_cp_shift_m(p_mid[2], v_mid, pkt.upper_attached, t_mid);
        const auto ft = forces::compute_forces_and_torques_3d(
            p_mid[2],
            v_mid,
            q_mid,
            om_mid,
            mp.cg_station_m,
            thr_mid,
            gim_mid,
            rcs_avg,
            fin_mid,
            fext_mid,
            *forecast_atmo,
            *forecast_wind,
            t_mid,
            force_params,
            pkt.upper_attached,
            1.0,
            1.0,
            1.0,
            {0.0, 0.0, 0.0},
            srp_drag_mid,
            srp_cp_mid + tr_cp_mid,
            {0.0, 0.0, 0.0},
            n_eng_dob
        );
        Vec3 tau_model = ft.torque_body_nm;
        if (gnc_v2.use_fdir_v2 && has_mask_exec && ft.thrust_n > 1.0) {
            int n_act = 0;
            for (int i = 0; i < 7; ++i) {
                if (mask_exec[i]) ++n_act;
            }
            if (n_act > 0) {
                const double g_lim_m = deg2rad(vehicle.gimbal_limit_deg);
                double gy_m = gim_mid[0], gx_m = gim_mid[1];
                double g_mag_m = std::hypot(gy_m, gx_m);
                if (g_mag_m > g_lim_m && g_mag_m > 1e-12) {
                    const double sc_gm = g_lim_m / g_mag_m;
                    gy_m *= sc_gm;
                    gx_m *= sc_gm;
                    g_mag_m = g_lim_m;
                }
                double ux_m = 0.0, uy_m = 0.0, uz_m = 1.0;
                if (g_mag_m > 1e-12) {
                    const double s_gm = std::sin(g_mag_m) / g_mag_m;
                    ux_m = gy_m * s_gm;
                    uy_m = gx_m * s_gm;
                    uz_m = std::cos(g_mag_m);
                }
                const double t_per = ft.thrust_n / static_cast<double>(n_act);
                const double tx_m = t_per * ux_m, ty_m = t_per * uy_m, tz_m = t_per * uz_m;
                double ax_t = 0.0, ay_t = 0.0, az_t = 0.0;
                for (int i = 0; i < 7; ++i) {
                    if (!mask_exec[i]) continue;
                    const double nx = abi::kEngineNozzleXyM[i][0];
                    const double ny = abi::kEngineNozzleXyM[i][1];
                    ax_t += ny * tz_m;
                    ay_t += -nx * tz_m;
                    az_t += nx * ty_m - ny * tx_m;
                }
                tau_model[0] += ax_t;
                tau_model[1] += ay_t;
                tau_model[2] += az_t;
            }
        }
        if (matched_dob && csi_dob_torque_filter_.has_value()) {
            if (vehicle.use_v60_core_physics) {
                tau_model = csi_dob_torque_filter_->filter_sample_scheduled(
                    tau_model, pkt.upper_attached ? 1 : 0, pkt.main_propellant_kg
                );
            } else {
                tau_model =
                    csi_dob_torque_filter_->filter_sample(tau_model, pkt.upper_attached ? 1 : 0);
            }
        }
        if (matched_dob && vehicle.rcs_proportional_mode) {
            tau_model[2] = roll_dob_filter_.step(tau_model[2], i_vec[2]);
        }

        const Vec3 i_mid{
            0.5 * (prev.i_vec[0] + i_vec[0]),
            0.5 * (prev.i_vec[1] + i_vec[1]),
            0.5 * (prev.i_vec[2] + i_vec[2]),
        };
        const double om0 = om_mid[0], om1 = om_mid[1], om2 = om_mid[2];
        const double im0 = i_mid[0], im1 = i_mid[1], im2 = i_mid[2];
        const double gyro_x = (im2 - im1) * om1 * om2;
        const double gyro_y = (im0 - im2) * om2 * om0;
        const double gyro_z = (im1 - im0) * om0 * om1;
        const Vec3 d_l_dt{
            (i_vec[0] * om_b[0] - prev.i_vec[0] * prev.om_b[0]) / dt + gyro_x,
            (i_vec[1] * om_b[1] - prev.i_vec[1] * prev.om_b[1]) / dt + gyro_y,
            (i_vec[2] * om_b[2] - prev.i_vec[2] * prev.om_b[2]) / dt + gyro_z,
        };
        const Vec3 res_3 = v3_sub(d_l_dt, tau_model);

        double tau_xy = 0.0, tau_z = 0.0;
        bool is_glide_dob = false;
        bool is_eb_idle_dob = false;
        bool is_land_lowq_dob = false;
        bool is_vac_coast_dob = false;
        Vec3 bounds{};
        if (matched_dob) {
            const bool asds_glide_dob =
                (gnc_v2.use_asds_landing || gnc_v2.use_block2_margin_hardening) &&
                (!pkt.upper_attached) && (pkt.engine_throttle < 0.01) && (pkt.fin_extension > 0.5);
            is_glide_dob = asds_glide_dob;
            const bool asds_eb_idle_dob =
                (gnc_v2.use_asds_landing ||
                 (gnc_v2.use_v70_ground_vortex_ff && (!sensor_fdir_gyro_fault) &&
                  (!sensor_fdir_cusum_gyro))) &&
                (!pkt.upper_attached) && (pkt.engine_throttle >= 0.01) &&
                (pkt.engine_throttle < 0.12) && (pkt.fin_extension > 0.5) &&
                ((!gnc_v2.use_block2_margin_hardening) || (p[2] > 5'000.0));
            is_eb_idle_dob = asds_eb_idle_dob;
            const bool block2_ign_dob =
                gnc_v2.use_block2_margin_hardening && (!pkt.upper_attached) &&
                (pkt.engine_throttle >= 0.01) && (ft.dynamic_pressure_pa > 3'500.0);
            const bool land_low_q_dob =
                gnc_v2.use_v70_ground_vortex_ff && (!pkt.upper_attached) &&
                (pkt.engine_throttle >= 0.01) && (p[2] < 3'500.0) &&
                (ft.dynamic_pressure_pa > 80.0);
            is_land_lowq_dob = land_low_q_dob;
            is_vac_coast_dob =
                gnc_v2.use_v70_ground_vortex_ff && (!pkt.upper_attached) &&
                (pkt.engine_throttle < 0.01) && (ft.dynamic_pressure_pa < 350.0) &&
                (p[2] > 35'000.0) && (pkt.time_s > 155.0);
            const double u_q_gl = clamp_val((ft.dynamic_pressure_pa - 12'000.0) / 3'000.0, 0.0, 1.0);
            const double s_q_gl = u_q_gl * u_q_gl * (3.0 - 2.0 * u_q_gl);
            const double tau_gl =
                gnc_v2.use_block2_margin_hardening
                    ? (gnc_v2.use_asds_landing
                           ? (0.08 - 0.022 * s_q_gl)
                           : (vehicle.use_v50_full_thermo_tvc
                                  ? (0.08 - 0.015 * s_q_gl)
                                  : (vehicle.use_v43_hoverslam_sep ? (0.08 + 0.22 * s_q_gl)
                                                                   : (0.08 + 0.04 * s_q_gl))))
                    : (0.08 + 0.10 * s_q_gl);
            tau_xy = asds_eb_idle_dob
                         ? 0.08
                         : (asds_glide_dob
                                ? tau_gl
                                : (block2_ign_dob ? 0.14 : (land_low_q_dob ? 0.095 : 0.50)));
            tau_z = 0.25;
            bounds = asds_eb_idle_dob ? Vec3{700'000.0, 700'000.0, 18'000.0}
                                      : (asds_glide_dob ? Vec3{680'000.0, 680'000.0, 18'000.0}
                                                        : Vec3{300'000.0, 300'000.0, 18'000.0});
        } else {
            tau_xy = (sensor_config.gyro_noise_deg_s > 0.0) ? 0.26 : 0.14;
            tau_z = 0.10;
            bounds = {120'000.0, 120'000.0, 12'000.0};
        }
        if (gnc_v2.use_v65_smooth_gnc) {
            // L8.4: Angular-Momentum-Domain PWM-Aware DOB (zero 1/dt gyro differentiation!)
            const double u_q_gl_v82 = clamp_val((ft.dynamic_pressure_pa - 7'500.0) / 2'500.0, 0.0, 1.0);
            const double s_q_gl_v82 = u_q_gl_v82 * u_q_gl_v82 * (3.0 - 2.0 * u_q_gl_v82);
            const double tau_gl_v82 = 0.085 - 0.041 * s_q_gl_v82;
            const bool v82_rtls_dob =
                gnc_v2.use_v82_zerohover_glide && (!gnc_v2.use_asds_landing);
            const double tau_xy_m =
                (gnc_v2.use_v82_zerohover_glide &&
                 (is_glide_dob || (v82_rtls_dob && is_eb_idle_dob)))
                    ? tau_gl_v82
                    : ((is_glide_dob || is_eb_idle_dob)
                           ? std::max(tau_xy, 0.085)
                           : (is_land_lowq_dob ? std::max(tau_xy, 0.095)
                                               : std::max(tau_xy, 0.16)));
            double tau_z_m = is_vac_coast_dob ? 0.10 : 0.22;
            if ((!is_vac_coast_dob) && gnc_v2.use_v82_zerohover_glide && gnc_v2.use_asds_landing &&
                is_land_lowq_dob) {
                const double w_lq_z =
                    smoothstep((2'200.0 - ft.dynamic_pressure_pa) / 500.0) *
                    smoothstep((1'000.0 - p[2]) / 200.0);
                tau_z_m = 0.22 - 0.13 * w_lq_z;
            }
            const Vec3 tau_obs{tau_xy_m, tau_xy_m, tau_z_m};
            const Vec3 l_meas{i_vec[0] * om_b[0], i_vec[1] * om_b[1], i_vec[2] * om_b[2]};
            if (!has_mom_dob_) {
                l_hat_body_ = {
                    prev.i_vec[0] * prev.om_b[0],
                    prev.i_vec[1] * prev.om_b[1],
                    prev.i_vec[2] * prev.om_b[2],
                };
                prev_dob_tau_ = tau_obs;
                has_mom_dob_ = true;
            } else if (gnc_v2.use_v82_zerohover_glide && ft.dynamic_pressure_pa > 500.0) {
                // Bumpless tau_obs continuity ONLY when tau_obs changes (0-ULP bit-exact when constant)
                for (std::size_t ax_i = 0; ax_i < 3; ++ax_i) {
                    if (std::abs(tau_obs[ax_i] - prev_dob_tau_[ax_i]) > 1e-6 &&
                        prev_dob_tau_[ax_i] > 1e-6) {
                        const double prev_l = prev.i_vec[ax_i] * prev.om_b[ax_i];
                        const double ratio = tau_obs[ax_i] / prev_dob_tau_[ax_i];
                        l_hat_body_[ax_i] = prev_l - ratio * (prev_l - l_hat_body_[ax_i]);
                    }
                }
            }
            prev_dob_tau_ = tau_obs;
            const Vec3 gyro_v{gyro_x, gyro_y, gyro_z};
            for (std::size_t ax_i = 0; ax_i < 3; ++ax_i) {
                l_hat_body_[ax_i] += dt * (tau_model[ax_i] - gyro_v[ax_i] + torque_bias_body_nm[ax_i]);
                const double d_raw = (l_meas[ax_i] - l_hat_body_[ax_i]) / tau_obs[ax_i];
                const double d_clamped = clamp_val(d_raw, -bounds[ax_i], bounds[ax_i]);
                torque_bias_body_nm[ax_i] = d_clamped;
                if (d_clamped != d_raw) {
                    l_hat_body_[ax_i] = l_meas[ax_i] - tau_obs[ax_i] * d_clamped;
                }
            }
            if (vehicle.rcs_proportional_mode && pkt.upper_attached) {
                torque_bias_body_nm[2] = 0.0;
                l_hat_body_[2] = l_meas[2];
            }
            const double w_acc_g =
                smoothstep((p[2] - 1'900.0) / 400.0) *
                smoothstep((15'500.0 - p[2]) / 1'500.0) *
                smoothstep((ft.dynamic_pressure_pa - 6'500.0) / 1'500.0);
            double tgt_tx = 0.0, tgt_ty = 0.0;
            if (gnc_v2.use_v82_zerohover_glide && gnc_v2.use_asds_landing && is_glide_dob &&
                (!is_vac_coast_dob) && w_acc_g > 1e-4) {
                const double ax_b = pkt.accel_body_m_s2[0] - b_a[0];
                const double ay_b = pkt.accel_body_m_s2[1] - b_a[1];
                const Mat3 r_mid = coords::quat_to_rotmat(q_mid);
                const double f_mod_x =
                    r_mid[0] * ft.aero_force_world_n[0] + r_mid[3] * ft.aero_force_world_n[1] +
                    r_mid[6] * ft.aero_force_world_n[2];
                const double f_mod_y =
                    r_mid[1] * ft.aero_force_world_n[0] + r_mid[4] * ft.aero_force_world_n[1] +
                    r_mid[7] * ft.aero_force_world_n[2];
                const double df_x = mass * ax_b - f_mod_x;
                const double df_y = mass * ay_b - f_mod_y;
                if (!has_acc_gust_) {
                    acc_gust_df_fast_ = {df_x, df_y};
                    acc_gust_df_slow_ = {df_x, df_y};
                    has_acc_gust_ = true;
                } else {
                    const double a_fast = 1.0 - std::exp(-dt / 0.035);
                    const double a_slow = 1.0 - std::exp(-dt / 0.135);
                    acc_gust_df_fast_[0] += a_fast * (df_x - acc_gust_df_fast_[0]);
                    acc_gust_df_fast_[1] += a_fast * (df_y - acc_gust_df_fast_[1]);
                    acc_gust_df_slow_[0] += a_slow * (df_x - acc_gust_df_slow_[0]);
                    acc_gust_df_slow_[1] += a_slow * (df_y - acc_gust_df_slow_[1]);
                    const double df_hp_x = acc_gust_df_fast_[0] - acc_gust_df_slow_[0];
                    const double df_hp_y = acc_gust_df_fast_[1] - acc_gust_df_slow_[1];
                    const double tx_raw = -7.00 * df_hp_y;
                    const double ty_raw = 7.00 * df_hp_x;
                    const double tm = std::hypot(tx_raw, ty_raw);
                    const double db_t = 2200.0;
                    if (tm > db_t) {
                        const double t_eff = w_acc_g * std::min(tm - db_t, 18500.0);
                        tgt_tx = (t_eff / tm) * tx_raw;
                        tgt_ty = (t_eff / tm) * ty_raw;
                    }
                }
            } else {
                has_acc_gust_ = false;
                acc_gust_df_fast_ = {0.0, 0.0};
                acc_gust_df_slow_ = {0.0, 0.0};
            }
            if (gnc_v2.use_v82_zerohover_glide && gnc_v2.use_asds_landing && is_glide_dob &&
                (!is_vac_coast_dob)) {
                const double dtx = tgt_tx - acc_gust_tau_nm_[0];
                const double dty = tgt_ty - acc_gust_tau_nm_[1];
                const double dn = std::hypot(dtx, dty);
                const double max_step = 300000.0 * dt;
                if (dn > max_step && dn > 1e-9) {
                    acc_gust_tau_nm_[0] += dtx * (max_step / dn);
                    acc_gust_tau_nm_[1] += dty * (max_step / dn);
                } else {
                    acc_gust_tau_nm_ = {tgt_tx, tgt_ty};
                }
            } else {
                acc_gust_tau_nm_ = {0.0, 0.0};
            }
            return;
        }
        const Vec3 alphas{
            1.0 - std::exp(-dt / tau_xy),
            1.0 - std::exp(-dt / tau_xy),
            1.0 - std::exp(-dt / tau_z),
        };
        for (std::size_t ax_i = 0; ax_i < 3; ++ax_i) {
            const double r_c = clamp_val(res_3[ax_i], -bounds[ax_i], bounds[ax_i]);
            const double upd =
                torque_bias_body_nm[ax_i] + alphas[ax_i] * (r_c - torque_bias_body_nm[ax_i]);
            torque_bias_body_nm[ax_i] = clamp_val(upd, -bounds[ax_i], bounds[ax_i]);
        }
    }

    [[nodiscard]] abi::EstimatedState3DCpp observe_strapdown_v2(
        const abi::TelemetryPacket3DCpp& pkt
    ) noexcept {
        Vec3 om_meas = pkt.omega_body_rad_s;
        Vec3 a_meas = pkt.accel_body_m_s2;
        if (gnc_v2.use_sensor_fdir) {
            if (pkt.has_tmr_imu) {
                const std::array<Vec3, 3> gs{
                    pkt.omega_body_rad_s, pkt.gyro_ch2_body_rad_s, pkt.gyro_ch3_body_rad_s
                };
                if (gyro_fault_channel_ >= 0) {
                    if (gnc_v2.use_v65_autonomy_fdir) {
                        if (gyro_fault_channel2_ >= 0) {
                            const int sole =
                                std::clamp(3 - gyro_fault_channel_ - gyro_fault_channel2_, 0, 2);
                            om_meas = gs[static_cast<std::size_t>(sole)];
                        } else {
                            const int ca = (gyro_fault_channel_ == 0) ? 1 : 0;
                            const int cb = (gyro_fault_channel_ == 2) ? 1 : 2;
                            const Vec3& ga = gs[static_cast<std::size_t>(ca)];
                            const Vec3& gb = gs[static_cast<std::size_t>(cb)];
                            const double d_ab = norm3(v3_sub(ga, gb));
                            if (d_ab > 0.012) {
                                ++gyro_2ch_disagree_count_;
                            } else {
                                gyro_2ch_disagree_count_ = 0;
                            }
                            if (gyro_2ch_disagree_count_ >= 4) {
                                const double da = norm3(v3_sub(ga, last_clean_omega_b_));
                                const double db = norm3(v3_sub(gb, last_clean_omega_b_));
                                const int bad_ch = (da > db) ? ca : cb;
                                const int good_ch = (bad_ch == ca) ? cb : ca;
                                gyro_fault_channel2_ = bad_ch;
                                sensor_fdir_gyro_2ch = true;
                                sensor_health_mask_ |=
                                    abi::kShGyro2ChLoss | (1u << static_cast<unsigned>(bad_ch));
                                om_meas = gs[static_cast<std::size_t>(good_ch)];
                            } else {
                                om_meas = {
                                    0.5 * (ga[0] + gb[0]),
                                    0.5 * (ga[1] + gb[1]),
                                    0.5 * (ga[2] + gb[2]),
                                };
                            }
                        }
                    } else if (gyro_fault_channel_ == 0) {
                        om_meas = {
                            0.5 * (gs[1][0] + gs[2][0]),
                            0.5 * (gs[1][1] + gs[2][1]),
                            0.5 * (gs[1][2] + gs[2][2]),
                        };
                    } else if (gyro_fault_channel_ == 1) {
                        om_meas = {
                            0.5 * (gs[0][0] + gs[2][0]),
                            0.5 * (gs[0][1] + gs[2][1]),
                            0.5 * (gs[0][2] + gs[2][2]),
                        };
                    } else {
                        om_meas = {
                            0.5 * (gs[0][0] + gs[1][0]),
                            0.5 * (gs[0][1] + gs[1][1]),
                            0.5 * (gs[0][2] + gs[1][2]),
                        };
                    }
                } else {
                    const Vec3& g0 = gs[0];
                    const Vec3& g1 = gs[1];
                    const Vec3& g2 = gs[2];
                    const double d01 = norm3(v3_sub(g0, g1));
                    const double d12 = norm3(v3_sub(g1, g2));
                    const double d02 = norm3(v3_sub(g0, g2));
                    constexpr double kThresh = 0.007853981633974483;  // 0.45 deg/s
                    if (d01 > kThresh && d02 > kThresh && d12 <= kThresh) {
                        ++gyro_disagree_count_[0];
                        gyro_disagree_count_[1] = 0;
                        gyro_disagree_count_[2] = 0;
                    } else if (d01 > kThresh && d12 > kThresh && d02 <= kThresh) {
                        ++gyro_disagree_count_[1];
                        gyro_disagree_count_[0] = 0;
                        gyro_disagree_count_[2] = 0;
                    } else if (d02 > kThresh && d12 > kThresh && d01 <= kThresh) {
                        ++gyro_disagree_count_[2];
                        gyro_disagree_count_[0] = 0;
                        gyro_disagree_count_[1] = 0;
                    } else {
                        gyro_disagree_count_ = {0, 0, 0};
                    }
                    for (int ch = 0; ch < 3; ++ch) {
                        if (gyro_disagree_count_[static_cast<std::size_t>(ch)] >= 4) {
                            gyro_fault_channel_ = ch;
                            sensor_fdir_gyro_fault = true;
                            sensor_health_mask_ |= (1u << static_cast<unsigned>(ch));
                        }
                    }
                    if (gnc_v2.use_v65_autonomy_fdir && gyro_fault_channel_ < 0) {
                        // L10.3: Page's CUSUM slow-drift detector on TMR pairwise disagreement
                        const double exc[3] = {
                            std::min(d01, d02) - d12,
                            std::min(d01, d12) - d02,
                            std::min(d02, d12) - d01,
                        };
                        constexpr double kDrift = 0.0022;
                        constexpr double kHCusum = 0.035;
                        for (int ch = 0; ch < 3; ++ch) {
                            const auto idx = static_cast<std::size_t>(ch);
                            gyro_cusum_[idx] = std::max(0.0, gyro_cusum_[idx] + exc[ch] - kDrift);
                            if (gyro_cusum_[idx] >= kHCusum) {
                                gyro_fault_channel_ = ch;
                                sensor_fdir_gyro_fault = true;
                                sensor_fdir_cusum_gyro = true;
                                sensor_health_mask_ |=
                                    abi::kShGyroCusumDrift | (1u << static_cast<unsigned>(ch));
                                break;
                            }
                        }
                    }
                    const double d_max_tmr = std::max({d01, d12, d02});
                    if (gnc_v2.use_asds_landing && gnc_v2.use_v82_zerohover_glide &&
                        d_max_tmr <= 0.5 * kThresh) {
                        om_meas = g0;
                    } else {
                        om_meas = {
                            med3(g0[0], g1[0], g2[0]),
                            med3(g0[1], g1[1], g2[1]),
                            med3(g0[2], g1[2], g2[2]),
                        };
                    }
                }
            }
            if (prev_upper_attached_ && (!pkt.upper_attached)) {
                sep_detect_time_s_ = pkt.measurement_time_s;
            }
            prev_upper_attached_ = pkt.upper_attached;
            const double dt_sep = pkt.measurement_time_s - sep_detect_time_s_;
            if (initialized && dt_sep >= 0.0 && dt_sep <= 0.16 &&
                (norm3(a_meas) > 85.0 || norm3(om_meas) > 4.0)) {
                a_meas = last_clean_accel_b_;
                om_meas = last_clean_omega_b_;
                sensor_fdir_pyro_isolated = true;
                ++pyro_isolated_ticks_;
                sensor_health_mask_ |= abi::kShPyroShockIso;
                if (gnc_v2.use_v65_autonomy_fdir) {
                    // L10.3: Pyro/separation shock Q inflation on velocity & attitude covariance
                    const double q_att_pyro = deg2rad(0.25) * deg2rad(0.25);
                    for (std::size_t idx = 3; idx < 6; ++idx) P(idx, idx) += 0.04;
                    for (std::size_t idx = 6; idx < 9; ++idx) P(idx, idx) += q_att_pyro;
                }
            } else {
                last_clean_accel_b_ = a_meas;
                if (!(gnc_v2.use_v65_autonomy_fdir && gyro_2ch_disagree_count_ > 0 &&
                      gyro_fault_channel2_ < 0)) {
                    last_clean_omega_b_ = om_meas;
                }
            }
        }
        const Vec3 p_meas = pkt.has_gps_pos ? pkt.gps_pos_enu_m : pkt.pos_enu_m;
        const Vec3 v_meas = pkt.has_gps_vel ? pkt.gps_vel_enu_m_s : pkt.vel_enu_m_s;

        if (!initialized) {
            p = p_meas;
            v = v_meas;
            q = coords::normalize_quat_wxyz(pkt.quat_wxyz, true);
            last_meas_t = pkt.measurement_time_s;
            last_omega_filt_ = om_meas;
            if (csi_omega_filter_.has_value()) {
                csi_omega_filter_->reset(om_meas[0], om_meas[1], pkt.upper_attached ? 1 : 0);
            }
            initialized = true;
        } else {
            const double dt = pkt.measurement_time_s - last_meas_t;
            if (dt > 1e-9) {
                const auto prop = gnc::mekf_strapdown_propagate(
                    p,
                    v,
                    q,
                    b_a,
                    b_g,
                    P,
                    om_meas,
                    a_meas,
                    dt,
                    latitude_deg,
                    coriolis_enabled,
                    planar_coriolis_only,
                    gnc_v2.use_wgs84_gravity,
                    pkt.on_pad && pkt.upper_attached,
                    pkt.gps_valid,
                    sensor_config.gyro_noise_deg_s,
                    gnc_v2.use_block2_margin_hardening,
                    gnc_v2.use_v65_smooth_gnc
                );
                p = prop.p;
                v = prop.v;
                q = prop.q;
                P = prop.P;
                last_meas_t = pkt.measurement_time_s;
            }

            // 1. GPS measurement update with Innovation 3-Fix Reacquisition Validator
            if (!pkt.packet_dropped) {
                if (!pkt.gps_valid) {
                    in_gps_blackout_ = true;
                    gps_outage_s_ += std::max(dt, 0.0);
                    gps_reacq_count_ = 0;
                    gps_reacq_head_ = 0;
                } else {
                    const Vec3 dp_inn = v3_sub(p_meas, p);
                    const Vec3 dv_inn = v3_sub(v_meas, v);
                    bool allow_gps = true;
                    double gain_scale = 1.0;

                    if (in_gps_blackout_ && gps_outage_s_ > 2.0) {
                        if (gps_reacq_count_ < 3) {
                            gps_reacq_buf_[(gps_reacq_head_ + gps_reacq_count_) % 3] = {
                                dp_inn, dv_inn
                            };
                            ++gps_reacq_count_;
                        } else {
                            gps_reacq_buf_[gps_reacq_head_] = {dp_inn, dv_inn};
                            gps_reacq_head_ = (gps_reacq_head_ + 1) % 3;
                        }
                        if (gps_reacq_count_ < 3) {
                            allow_gps = false;
                        } else {
                            double max_dp = 0.0, max_dv = 0.0;
                            for (std::size_t i = 0; i < 3; ++i) {
                                const auto& bi = gps_reacq_buf_[(gps_reacq_head_ + i) % 3];
                                for (std::size_t j = i + 1; j < 3; ++j) {
                                    const auto& bj = gps_reacq_buf_[(gps_reacq_head_ + j) % 3];
                                    max_dp = std::max(max_dp, norm3(v3_sub(bi.dp, bj.dp)));
                                    max_dv = std::max(max_dv, norm3(v3_sub(bi.dv, bj.dv)));
                                }
                            }
                            if (max_dp <= 5.0 && max_dv <= 2.0) {
                                in_gps_blackout_ = false;
                                gps_outage_s_ = 0.0;
                                gps_reacq_count_ = 0;
                                gps_reacq_head_ = 0;
                                has_gps_reacq_start_ = true;
                                gps_reacq_start_s_ = pkt.measurement_time_s;
                                if (gnc_v2.use_v120_clean_gnc) {
                                    gps_reacq_slewing_ = (norm3(dp_inn) > 4.0);
                                }
                                gain_scale = 0.015;
                            } else {
                                allow_gps = false;
                            }
                        }
                    } else if (in_gps_blackout_) {
                        in_gps_blackout_ = false;
                        gps_outage_s_ = 0.0;
                    }

                    if (has_gps_reacq_start_) {
                        const double el_r = pkt.measurement_time_s - gps_reacq_start_s_;
                        if (el_r < 4.0) {
                            const double u_r = std::max(0.0, el_r / 4.0);
                            gain_scale = std::min(1.0, 0.015 + 0.985 * u_r * u_r);
                            if (gnc_v2.use_v120_clean_gnc && el_r >= 0.6 && norm3(dp_inn) <= 4.0) {
                                gps_reacq_slewing_ = false;
                            }
                        } else {
                            has_gps_reacq_start_ = false;
                            gps_reacq_slewing_ = false;
                        }
                    }

                    if (allow_gps) {
                        const bool dec_roll_gps =
                            vehicle.use_v43_hoverslam_sep && gnc_v2.use_block2_margin_hardening &&
                            (!pkt.upper_attached) &&
                            ((!gnc_v2.use_asds_landing) || vehicle.use_v50_full_thermo_tvc ||
                             (pkt.engine_throttle > 0.01 && p[2] < 2500.0));
                        if (dec_roll_gps && (!gnc_v2.use_v65_smooth_gnc)) {
                            for (std::size_t r_idx : {std::size_t{8}, std::size_t{14}}) {
                                for (std::size_t c_idx = 0; c_idx < 15; ++c_idx) {
                                    if (c_idx != 8 && c_idx != 14) {
                                        P(r_idx, c_idx) = 0.0;
                                        P(c_idx, r_idx) = 0.0;
                                    }
                                }
                            }
                        }
                        const double y_gps[6] = {
                            dp_inn[0], dp_inn[1], dp_inn[2], dv_inn[0], dv_inn[1], dv_inn[2]
                        };
                        const double gps_chi2 =
                            (gnc_v2.use_v65_smooth_gnc && (!has_gps_reacq_start_) && (!pkt.on_pad))
                                ? 22.46
                                : 0.0;
                        const auto g_out = joseph_update(
                            H_gps,
                            R_gps,
                            y_gps,
                            6,
                            gain_scale,
                            0.45,
                            gnc_v2.use_v65_smooth_gnc && dec_roll_gps,
                            gps_chi2
                        );
                        if (gnc_v2.use_v65_smooth_gnc) {
                            last_gps_nis_ = g_out.nis;
                            if (g_out.rejected) ++gps_chi2_rejects_;
                        }
                    }
                }

                // 2. Strictly causal attitude update (launchpad or vacuum star tracker only)
                if (pkt.attitude_valid) {
                    const Vec4 q_pad = coords::normalize_quat_wxyz(pkt.quat_wxyz, true);
                    Vec4 dq_err = coords::quat_multiply_wxyz(coords::quat_conjugate_wxyz(q), q_pad);
                    if (dq_err[0] < 0.0) {
                        dq_err = {-dq_err[0], -dq_err[1], -dq_err[2], -dq_err[3]};
                    }
                    const double y_att[3] = {2.0 * dq_err[1], 2.0 * dq_err[2], 2.0 * dq_err[3]};
                    joseph_update(H_att, R_att_pad, y_att, 3, 1.0, 0.45);
                } else if (pkt.star_tracker_valid && pkt.has_star_tracker_quat) {
                    const Vec4 q_st = coords::normalize_quat_wxyz(pkt.star_tracker_quat_wxyz, true);
                    Vec4 dq_err = coords::quat_multiply_wxyz(coords::quat_conjugate_wxyz(q), q_st);
                    if (dq_err[0] < 0.0) {
                        dq_err = {-dq_err[0], -dq_err[1], -dq_err[2], -dq_err[3]};
                    }
                    const double y_att[3] = {2.0 * dq_err[1], 2.0 * dq_err[2], 2.0 * dq_err[3]};
                    const double st_chi2 = gnc_v2.use_v65_smooth_gnc ? 16.27 : 0.0;
                    const auto st_out =
                        joseph_update(H_att, R_att_st, y_att, 3, 1.0, 0.45, false, st_chi2);
                    if (gnc_v2.use_v65_smooth_gnc) {
                        last_st_nis_ = st_out.nis;
                        if (st_out.rejected) ++st_chi2_rejects_;
                    }
                }

                // 2b. Latch causal ASDS barge datalink packet when valid
                if (pkt.deck_datalink_valid) {
                    has_deck_state_ = true;
                    last_deck_t_ = pkt.deck_datalink_time_s;
                    last_deck_p_ = pkt.deck_pos_enu_m;
                    last_deck_v_ = pkt.deck_vel_enu_m_s;
                    last_deck_q_ = coords::normalize_quat_wxyz(pkt.deck_quat_wxyz, true);
                    last_deck_om_ = pkt.deck_omega_world_rad_s;
                }

                // 3. Base-mounted slant radar altimeter with ray-intersection gating
                has_radar_foot_height_ = false;
                bool radar_fused_this_step = false;
                if (pkt.radar_alt_valid && (!pkt.upper_attached) && (!pkt.on_pad)) {
                    bool radar_allowed = true;
                    if (gnc_v2.use_sensor_fdir && (!pkt.touchdown_detected)) {
                        if (sensor_fdir_radar_fault ||
                            (gnc_v2.use_v65_autonomy_fdir && radar_clamp_isolated_)) {
                            radar_allowed = false;
                        } else {
                            if (has_prev_radar_range_ && std::abs(v[2]) > 2.0 &&
                                std::abs(pkt.radar_range_m - prev_radar_range_m_) < 1e-4) {
                                ++radar_stuck_count_;
                            } else {
                                radar_stuck_count_ = 0;
                            }
                            prev_radar_range_m_ = pkt.radar_range_m;
                            has_prev_radar_range_ = true;
                            if (radar_stuck_count_ >= 4) {
                                sensor_fdir_radar_fault = true;
                                sensor_health_mask_ |= abi::kShRadarFault;
                                radar_allowed = false;
                            }
                        }
                    }
                    if ((!vehicle.use_v60_core_physics) && (!radar_allowed) &&
                        gnc_v2.use_sensor_fdir && pkt.baro_alt_valid && p[2] < 500.0) {
                        const double y_baro = pkt.baro_alt_m - p[2];
                        const double r_baro = 4.0;
                        double h_baro[15]{};
                        h_baro[2] = 1.0;
                        const double s_baro = P(2, 2) + r_baro;
                        if (std::abs(y_baro) <= 4.0 * std::sqrt(std::max(s_baro, 1e-9))) {
                            joseph_update(
                                h_baro,
                                &r_baro,
                                &y_baro,
                                1,
                                1.0,
                                0.45,
                                gnc_v2.use_v65_smooth_gnc && (!pkt.upper_attached)
                            );
                        }
                    }
                    if (radar_allowed) {
                    const double mass_r = nominal_mass(pkt);
                    const auto mp_r = mass_props(mass_r, pkt.gear_extension, false, pkt.rcs_propellant_kg);
                    const Mat3 r_wb_r = coords::quat_to_rotmat(q);
                    const double cos_th = clamp_val(r_wb_r[8], -1.0, 1.0);
                    const double tilt_rad = std::acos(cos_th);
                    const Vec3 p_base_est{
                        p[0] - r_wb_r[2] * mp_r.cg_station_m,
                        p[1] - r_wb_r[5] * mp_r.cg_station_m,
                        p[2] - r_wb_r[8] * mp_r.cg_station_m,
                    };
                    const Vec3 d_ray{-r_wb_r[2], -r_wb_r[5], -r_wb_r[8]};

                    if (gnc_v2.use_asds_landing) {
                        if (has_deck_state_) {
                            const double dt_d = clamp_val(pkt.measurement_time_s - last_deck_t_, 0.0, 0.5);
                            const Vec3 p_d_est{
                                last_deck_p_[0] + last_deck_v_[0] * dt_d,
                                last_deck_p_[1] + last_deck_v_[1] * dt_d,
                                last_deck_p_[2] + last_deck_v_[2] * dt_d,
                            };
                            Vec4 q_d_est = last_deck_q_;
                            const double om_d_norm = norm3(last_deck_om_);
                            if (om_d_norm > 1e-12 && dt_d > 0.0) {
                                const Vec4 dq_d =
                                    coords::axis_angle_to_quat_wxyz(last_deck_om_, om_d_norm * dt_d);
                                q_d_est = coords::normalize_quat_wxyz(
                                    coords::quat_multiply_wxyz(dq_d, last_deck_q_), true
                                );
                            }
                            const Mat3 r_d_est = coords::quat_to_rotmat(q_d_est);
                            const Vec3 n_deck{r_d_est[2], r_d_est[5], r_d_est[8]};
                            const double denom = v3_dot(n_deck, d_ray);
                            if (denom < -0.5) {
                                const double neg_denom = -denom;
                                const double rad_fh_cand_asds =
                                    pkt.radar_range_m * std::max(neg_denom, 0.5) -
                                    (0.0 - vehicle.gear_foot_station_m);
                                if (!gnc_v2.use_v120_clean_gnc) {
                                    has_radar_foot_height_ = true;
                                    radar_foot_height_m_ = rad_fh_cand_asds;
                                }
                                const Vec3 dp_bd = v3_sub(p_base_est, p_d_est);
                                const double t_deck = v3_dot(n_deck, dp_bd) / neg_denom;
                                if (t_deck >= 0.0) {
                                    const Vec3 dh{
                                        p_base_est[0] + t_deck * d_ray[0] - p_d_est[0],
                                        p_base_est[1] + t_deck * d_ray[1] - p_d_est[1],
                                        p_base_est[2] + t_deck * d_ray[2] - p_d_est[2],
                                    };
                                    const double lx =
                                        r_d_est[0] * dh[0] + r_d_est[3] * dh[1] + r_d_est[6] * dh[2];
                                    const double ly =
                                        r_d_est[1] * dh[0] + r_d_est[4] * dh[1] + r_d_est[7] * dh[2];
                                    if (std::abs(lx) <= 43.0 && std::abs(ly) <= 24.0 &&
                                        (p_base_est[2] - p_d_est[2]) < 300.0 &&
                                        rad2deg(tilt_rad) < 15.0) {
                                        const double y_rad = pkt.radar_range_m - t_deck;
                                        const double sig_th = std::max(
                                            deg2rad(0.15),
                                            std::sqrt(std::max(P(6, 6) + P(7, 7), 1e-8))
                                        );
                                        const double term_t =
                                            std::max(t_deck, 0.0) * std::tan(tilt_rad) * sig_th;
                                        const double term_t_eff =
                                            vehicle.use_v60_core_physics ? (0.15 * term_t) : term_t;
                                        double r_rad =
                                            0.10 * 0.10 + term_t_eff * term_t_eff + 0.05 * 0.05 +
                                            (0.25 * dt_d) * (0.25 * dt_d);
                                        double h_rad[15]{};
                                        h_rad[0] = n_deck[0] / neg_denom;
                                        h_rad[1] = n_deck[1] / neg_denom;
                                        h_rad[2] = n_deck[2] / neg_denom;
                                        if (vehicle.use_v60_core_physics) {
                                            // L8.2: Analytical slant-radar pitch/yaw attitude Jacobian
                                            const double t_tot =
                                                std::max(t_deck, 0.0) + mp_r.cg_station_m;
                                            const double n_dot_xb =
                                                n_deck[0] * r_wb_r[0] + n_deck[1] * r_wb_r[3] +
                                                n_deck[2] * r_wb_r[6];
                                            const double n_dot_yb =
                                                n_deck[0] * r_wb_r[1] + n_deck[1] * r_wb_r[4] +
                                                n_deck[2] * r_wb_r[7];
                                            h_rad[6] = (t_tot / neg_denom) * n_dot_yb;
                                            h_rad[7] = -(t_tot / neg_denom) * n_dot_xb;
                                            h_rad[8] = 0.0;
                                        }
                                        auto hpht_asds = [&]() noexcept -> double {
                                            double val = 0.0;
                                            static constexpr std::size_t kIdx[5] = {0, 1, 2, 6, 7};
                                            const std::size_t n_k =
                                                vehicle.use_v60_core_physics ? 5 : 3;
                                            for (std::size_t ia = 0; ia < n_k; ++ia) {
                                                const std::size_t a = kIdx[ia];
                                                for (std::size_t ib = 0; ib < n_k; ++ib) {
                                                    const std::size_t b = kIdx[ib];
                                                    val += h_rad[a] * P(a, b) * h_rad[b];
                                                }
                                            }
                                            return val;
                                        };
                                        double y_rad_eff = y_rad;
                                        bool allow_upd = true;
                                        bool plume_hit = false;
                                        if (vehicle.use_v60_core_physics &&
                                            gnc_v2.use_sensor_fdir && (!pkt.touchdown_detected)) {
                                            // L8.2: Unified ASDS plume multipath & RAIM chi2 check
                                            const double h_est_base = v3_dot(n_deck, dp_bd);
                                            if (h_est_base < 12.0 && pkt.engine_throttle > 0.02) {
                                                const double pw =
                                                    smoothstep((12.0 - h_est_base) / 8.0);
                                                r_rad += (0.55 * pw) * (0.55 * pw);
                                                if (std::abs(y_rad_eff) > 0.35) {
                                                    y_rad_eff = clamp_val(y_rad_eff, -0.35, 0.35);
                                                    sensor_fdir_plume_mitigated = true;
                                                    ++plume_mitigated_ticks_;
                                                    sensor_health_mask_ |= abi::kShPlumeMultipath;
                                                    has_radar_foot_height_ = false;
                                                    plume_hit = true;
                                                    if (gnc_v2.use_v65_autonomy_fdir) {
                                                        ++radar_clamp_consec_;
                                                        if (radar_clamp_consec_ > 5 ||
                                                            (gnc_v2.use_v120_clean_gnc &&
                                                             std::abs(y_rad) > 2.2)) {
                                                            if (radar_clamp_consec_ > 5) {
                                                                radar_clamp_isolated_ = true;
                                                                sensor_health_mask_ |=
                                                                    abi::kShRadarClampIso;
                                                            }
                                                            allow_upd = false;
                                                        }
                                                    }
                                                } else if (gnc_v2.use_v65_autonomy_fdir) {
                                                    radar_clamp_consec_ = 0;
                                                }
                                                radar_raim_count_ = 0;
                                            } else {
                                                const double s_chk = hpht_asds() + r_rad;
                                                const double chi2 =
                                                    (y_rad * y_rad) / std::max(s_chk, 1e-9);
                                                if (chi2 > 16.0) {
                                                    allow_upd = false;
                                                    has_radar_foot_height_ = false;
                                                    if (gnc_v2.use_v110_general_gnc) {
                                                        // v11.0 Two-Tier RAIM: gate EKF at 4-sigma
                                                        // (chi2 > 16), declare permanent fault only
                                                        // on sustained 5-sigma + >2.0 m physical
                                                        // bias (8 ticks = 0.16 s) to eliminate FP.
                                                        if (chi2 > 25.0 && std::abs(y_rad) > 2.0) {
                                                            ++radar_raim_count_;
                                                            if (radar_raim_count_ >= 8) {
                                                                sensor_fdir_radar_fault = true;
                                                                sensor_health_mask_ |=
                                                                    abi::kShRadarFault;
                                                            }
                                                        } else {
                                                            radar_raim_count_ = 0;
                                                        }
                                                    } else {
                                                        ++radar_raim_count_;
                                                        if (radar_raim_count_ >= 3) {
                                                            sensor_fdir_radar_fault = true;
                                                            sensor_health_mask_ |=
                                                                abi::kShRadarFault;
                                                        }
                                                    }
                                                } else {
                                                    radar_raim_count_ = 0;
                                                }
                                            }
                                        }
                                        const double s_rad = hpht_asds() + r_rad;
                                        if (allow_upd &&
                                            std::abs(y_rad_eff) <=
                                                5.0 * std::sqrt(std::max(s_rad, 1e-9))) {
                                            joseph_update(
                                                h_rad,
                                                &r_rad,
                                                &y_rad_eff,
                                                1,
                                                1.0,
                                                0.45,
                                                gnc_v2.use_v65_smooth_gnc && (!pkt.upper_attached)
                                            );
                                            radar_fused_this_step = true;
                                            if (gnc_v2.use_v120_clean_gnc && (!plume_hit) &&
                                                (!sensor_fdir_radar_fault) &&
                                                (!radar_clamp_isolated_)) {
                                                // Fix #E3: Latch ASDS radar foot height ONLY after barge geom + RAIM pass!
                                                has_radar_foot_height_ = true;
                                                radar_foot_height_m_ = rad_fh_cand_asds;
                                            }
                                            // L8.1: Doppler radar range-rate fusion (ASDS)
                                            if (vehicle.use_v60_core_physics && (!plume_hit) &&
                                                (!pkt.touchdown_detected)) {
                                                const Vec3 dv_rr{
                                                    v[0] - last_deck_v_[0],
                                                    v[1] - last_deck_v_[1],
                                                    v[2] - last_deck_v_[2],
                                                };
                                                const double rr_pred =
                                                    v3_dot(n_deck, dv_rr) / neg_denom;
                                                if (std::abs(pkt.radar_range_rate_m_s) > 1e-6 ||
                                                    std::abs(rr_pred) < 0.5) {
                                                    const double y_rr =
                                                        pkt.radar_range_rate_m_s - rr_pred;
                                                    const double term_rr =
                                                        std::abs(rr_pred) * std::tan(tilt_rad) *
                                                        sig_th;
                                                    const double r_rr =
                                                        0.25 * 0.25 + term_rr * term_rr +
                                                        (0.30 * dt_d) * (0.30 * dt_d);
                                                    double h_rr[15]{};
                                                    h_rr[3] = n_deck[0] / neg_denom;
                                                    h_rr[4] = n_deck[1] / neg_denom;
                                                    h_rr[5] = n_deck[2] / neg_denom;
                                                    double s_rr = r_rr;
                                                    for (std::size_t a = 3; a < 6; ++a) {
                                                        for (std::size_t b = 3; b < 6; ++b) {
                                                            s_rr += h_rr[a] * P(a, b) * h_rr[b];
                                                        }
                                                    }
                                                    if (std::abs(y_rr) <=
                                                        4.0 * std::sqrt(std::max(s_rr, 1e-9))) {
                                                        joseph_update(
                                                            h_rr,
                                                            &r_rr,
                                                            &y_rr,
                                                            1,
                                                            1.0,
                                                            0.45,
                                                            gnc_v2.use_v65_smooth_gnc &&
                                                                (!pkt.upper_attached)
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else if (!gnc_v2.use_v120_clean_gnc) {
                            has_radar_foot_height_ = true;
                            radar_foot_height_m_ =
                                pkt.radar_range_m * std::max(cos_th, 0.5) -
                                (0.0 - vehicle.gear_foot_station_m);
                        }
                    } else {
                        const double rad_fh_cand_rtls =
                            pkt.radar_range_m * std::max(cos_th, 0.5) -
                            (0.0 - vehicle.gear_foot_station_m);
                        if (!gnc_v2.use_v120_clean_gnc) {
                            has_radar_foot_height_ = true;
                            radar_foot_height_m_ = rad_fh_cand_rtls;
                        }
                        if (d_ray[2] < -0.5) {
                            const double t_hit = std::max(0.0, -p_base_est[2] / d_ray[2]);
                            const double r_hit_est = std::hypot(
                                p_base_est[0] + t_hit * d_ray[0], p_base_est[1] + t_hit * d_ray[1]
                            );
                            if ((r_hit_est <= 12.0 || r_hit_est >= 25.0) && p[2] < 300.0 &&
                                rad2deg(tilt_rad) < 15.0) {
                                const double inv_c = 1.0 / std::max(cos_th, 0.5);
                                const double h_pred = (p[2] - mp_r.cg_station_m * cos_th) * inv_c;
                                const double y_rad = pkt.radar_range_m - h_pred;
                                const double sig_th = std::max(
                                    deg2rad(0.15), std::sqrt(std::max(P(6, 6) + P(7, 7), 1e-8))
                                );
                                const double slope_var =
                                    (r_hit_est <= 15.0)
                                        ? (r_hit_est * std::tan(deg2rad(2.5))) *
                                              (r_hit_est * std::tan(deg2rad(2.5)))
                                        : 0.0;
                                const double term_t =
                                    std::max(h_pred, 0.0) * std::tan(tilt_rad) * sig_th;
                                const double term_t_eff =
                                    vehicle.use_v60_core_physics ? (0.15 * term_t) : term_t;
                                double r_rad = 0.10 * 0.10 + term_t_eff * term_t_eff + slope_var;
                                double h_rad[15]{};
                                h_rad[2] = inv_c;
                                if (vehicle.use_v60_core_physics) {
                                    // L8.2: Analytical slant-radar pitch/yaw attitude Jacobian
                                    const double t_tot =
                                        std::max(h_pred, 0.0) + mp_r.cg_station_m;
                                    h_rad[6] = (t_tot * inv_c) * r_wb_r[7];
                                    h_rad[7] = -(t_tot * inv_c) * r_wb_r[6];
                                    h_rad[8] = 0.0;
                                }
                                auto hpht_rtls = [&]() noexcept -> double {
                                    if (!vehicle.use_v60_core_physics) {
                                        return inv_c * inv_c * P(2, 2);
                                    }
                                    double val = 0.0;
                                    static constexpr std::size_t kIdx[3] = {2, 6, 7};
                                    for (std::size_t ia = 0; ia < 3; ++ia) {
                                        const std::size_t a = kIdx[ia];
                                        for (std::size_t ib = 0; ib < 3; ++ib) {
                                            const std::size_t b = kIdx[ib];
                                            val += h_rad[a] * P(a, b) * h_rad[b];
                                        }
                                    }
                                    return val;
                                };
                                double y_rad_eff = y_rad;
                                bool allow_upd = true;
                                bool plume_hit = false;
                                if (gnc_v2.use_sensor_fdir && (!pkt.touchdown_detected)) {
                                    const double h_est_base = p[2] - mp_r.cg_station_m * cos_th;
                                    if (h_est_base < 12.0 && pkt.engine_throttle > 0.02) {
                                        const double pw = smoothstep((12.0 - h_est_base) / 8.0);
                                        r_rad += (0.55 * pw) * (0.55 * pw);
                                        if (std::abs(y_rad_eff) > 0.35) {
                                            y_rad_eff = clamp_val(y_rad_eff, -0.35, 0.35);
                                            sensor_fdir_plume_mitigated = true;
                                            ++plume_mitigated_ticks_;
                                            sensor_health_mask_ |= abi::kShPlumeMultipath;
                                            has_radar_foot_height_ = false;
                                            plume_hit = true;
                                            if (gnc_v2.use_v65_autonomy_fdir) {
                                                ++radar_clamp_consec_;
                                                if (radar_clamp_consec_ > 5 ||
                                                    (gnc_v2.use_v120_clean_gnc &&
                                                     std::abs(y_rad) > 2.2)) {
                                                    if (radar_clamp_consec_ > 5) {
                                                        radar_clamp_isolated_ = true;
                                                        sensor_health_mask_ |=
                                                            abi::kShRadarClampIso;
                                                    }
                                                    allow_upd = false;
                                                }
                                            }
                                        } else if (gnc_v2.use_v65_autonomy_fdir) {
                                            radar_clamp_consec_ = 0;
                                        }
                                        radar_raim_count_ = 0;
                                    } else {
                                        const double s_chk = hpht_rtls() + r_rad;
                                        const double chi2 =
                                            (y_rad * y_rad) / std::max(s_chk, 1e-9);
                                        if (chi2 > 16.0) {
                                            allow_upd = false;
                                            has_radar_foot_height_ = false;
                                            if (gnc_v2.use_v110_general_gnc) {
                                                // v11.0 Two-Tier RAIM: gate EKF at 4-sigma
                                                // (chi2 > 16), declare permanent fault only
                                                // on sustained 5-sigma + >2.0 m physical
                                                // bias (8 ticks = 0.16 s) to eliminate FP.
                                                if (chi2 > 25.0 && std::abs(y_rad) > 2.0) {
                                                    ++radar_raim_count_;
                                                    if (radar_raim_count_ >= 8) {
                                                        sensor_fdir_radar_fault = true;
                                                        sensor_health_mask_ |= abi::kShRadarFault;
                                                    }
                                                } else {
                                                    radar_raim_count_ = 0;
                                                }
                                            } else {
                                                ++radar_raim_count_;
                                                if (radar_raim_count_ >= 3) {
                                                    sensor_fdir_radar_fault = true;
                                                    sensor_health_mask_ |= abi::kShRadarFault;
                                                }
                                            }
                                        } else {
                                            radar_raim_count_ = 0;
                                        }
                                    }
                                }
                                const double s_rad = hpht_rtls() + r_rad;
                                if (allow_upd &&
                                    std::abs(y_rad_eff) <= 5.0 * std::sqrt(std::max(s_rad, 1e-9))) {
                                    joseph_update(
                                        h_rad,
                                        &r_rad,
                                        &y_rad_eff,
                                        1,
                                        1.0,
                                        0.45,
                                        gnc_v2.use_v65_smooth_gnc && (!pkt.upper_attached)
                                    );
                                    radar_fused_this_step = true;
                                    if (gnc_v2.use_v120_clean_gnc && (!plume_hit) &&
                                        (!sensor_fdir_radar_fault) && (!radar_clamp_isolated_)) {
                                        // Fix #E3: Latch RTLS radar foot height ONLY after RAIM & pad geom pass!
                                        has_radar_foot_height_ = true;
                                        radar_foot_height_m_ = rad_fh_cand_rtls;
                                    }
                                    // L8.1: Doppler radar range-rate fusion (RTLS)
                                    if (vehicle.use_v60_core_physics && (!plume_hit) &&
                                        (!pkt.touchdown_detected)) {
                                        const double rr_pred = v[2] * inv_c;
                                        if (std::abs(pkt.radar_range_rate_m_s) > 1e-6 ||
                                            std::abs(rr_pred) < 0.5) {
                                            const double y_rr = pkt.radar_range_rate_m_s - rr_pred;
                                            const double term_rr =
                                                std::abs(rr_pred) * std::tan(tilt_rad) * sig_th;
                                            const double r_rr = 0.20 * 0.20 + term_rr * term_rr;
                                            double h_rr[15]{};
                                            h_rr[5] = inv_c;
                                            const double s_rr = inv_c * inv_c * P(5, 5) + r_rr;
                                            if (std::abs(y_rr) <=
                                                4.0 * std::sqrt(std::max(s_rr, 1e-9))) {
                                                joseph_update(
                                                    h_rr,
                                                    &r_rr,
                                                    &y_rr,
                                                    1,
                                                    1.0,
                                                    0.45,
                                                    gnc_v2.use_v65_smooth_gnc &&
                                                        (!pkt.upper_attached)
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    }  // if (radar_allowed)
                }

                // 3b. L8.1: Decoupled Barometric Altimeter Fusion (blackout z <= 30 km & radar loss)
                if (vehicle.use_v60_core_physics && pkt.baro_alt_valid && (!pkt.on_pad) &&
                    (!pkt.touchdown_detected) && p[2] <= 30'000.0 &&
                    ((!pkt.gps_valid) ||
                     ((sensor_fdir_radar_fault ||
                       (gnc_v2.use_v65_autonomy_fdir && radar_clamp_isolated_)) &&
                      p[2] < 500.0) ||
                     ((!radar_fused_this_step) && (!pkt.radar_alt_valid) && p[2] < 500.0))) {
                    const double y_baro = pkt.baro_alt_m - p[2];
                    const double sig_baro = 2.0 + 10.0 * clamp_val(p[2] / 30'000.0, 0.0, 1.0);
                    const double r_baro = sig_baro * sig_baro;
                    double h_baro[15]{};
                    h_baro[2] = 1.0;
                    const double s_baro = P(2, 2) + r_baro;
                    if (std::abs(y_baro) <= 4.0 * std::sqrt(std::max(s_baro, 1e-9))) {
                        joseph_update(
                            h_baro,
                            &r_baro,
                            &y_baro,
                            1,
                            1.0,
                            0.45,
                            gnc_v2.use_v65_smooth_gnc && (!pkt.upper_attached)
                        );
                    }
                }
            }

            // 4. Separate causal world aerodynamic/thrust disturbance observer
            if (pkt.on_pad || pkt.touchdown_detected) {
                a_dist_world_ = {0.0, 0.0, 0.0};
                v110_asc_a_perp_valid_ = false;
                v110_asc_a_perp_enu_ = {0.0, 0.0, 0.0};
            } else if (dt > 1e-9) {
                const auto sw = strapdown_world_accel(pkt, q, a_meas);
                const Vec3 a_w_nom = nominal_world_accel(pkt, q, v3_sub(om_meas, b_g));
                if (gnc_v2.use_sensor_fdir && gnc_v2.use_v65_autonomy_fdir) {
                    // L10.3: Accelerometer analytical redundancy FDIR
                    const double dt_sep_a = pkt.measurement_time_s - sep_detect_time_s_;
                    if (dt_sep_a > 0.25 || dt_sep_a < 0.0) {
                        const double a_res_nrm = norm3(v3_sub(sw.a_w, a_w_nom));
                        if (a_res_nrm > 16.0) {
                            ++accel_anom_count_;
                        } else {
                            accel_anom_count_ = 0;
                        }
                        if (accel_anom_count_ >= 5) {
                            sensor_fdir_accel_anomaly = true;
                            sensor_health_mask_ |= abi::kShAccelAnomaly;
                            for (std::size_t idx = 3; idx < 6; ++idx) P(idx, idx) += 0.04 * dt;
                        }
                    }
                }
                const double a_lpf = 1.0 - std::exp(-dt / 0.28);
                for (std::size_t i = 0; i < 3; ++i) {
                    const double raw_d = clamp_val(sw.a_w[i] - a_w_nom[i], -4.5, 4.5);
                    a_dist_world_[i] = clamp_val(
                        a_dist_world_[i] + a_lpf * (raw_d - a_dist_world_[i]), -4.5, 4.5
                    );
                }
                if (gnc_v2.use_v65_smooth_gnc) {
                    // L8.4: 2-state Mass & Thrust-Scale KF + 4-band Altitude Wind & Density Estimator
                    const double full_fl =
                        vehicle.sea_level_thrust_n / std::max(vehicle.sea_level_isp_s * kG0, 1.0);
                    const double flow_nom = clamp_val(pkt.engine_throttle, 0.0, 1.0) * full_fl;
                    if (!has_m_kf_) {
                        m_kf_kg_ = pkt.main_propellant_kg;
                        p_m_kf_ = 400.0;
                        thrust_scale_kf_ = 1.0;
                        has_m_kf_ = true;
                    } else {
                        m_kf_kg_ = std::max(0.0, m_kf_kg_ - flow_nom * thrust_scale_kf_ * dt);
                        p_m_kf_ += 16.0 * dt;
                        const double r_gauge = 25.0 * 25.0;
                        const double k_m = p_m_kf_ / (p_m_kf_ + r_gauge);
                        m_kf_kg_ = clamp_val(
                            m_kf_kg_ + k_m * (pkt.main_propellant_kg - m_kf_kg_),
                            std::max(0.0, pkt.main_propellant_kg - 120.0),
                            pkt.main_propellant_kg + 120.0
                        );
                        p_m_kf_ = (1.0 - k_m) * p_m_kf_;
                    }
                    const Vec3 atm_e = forecast_atmo->at(p[2]);
                    const double p_e = atm_e[1], rho_e = atm_e[2];
                    const Vec3 w_e = forecast_wind->at(p[2], pkt.measurement_time_s);
                    const Vec3 v_rel_e{v[0] - w_e[0], v[1] - w_e[1], v[2] - w_e[2]};
                    const double spd_e = norm3(v_rel_e);
                    const double q_e = 0.5 * rho_e * spd_e * spd_e;
                    const bool v91_ts_obs =
                        vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0;
                    if ((q_e < 250.0 || (v91_ts_obs && pkt.upper_attached && q_e < 4'000.0)) &&
                        pkt.engine_throttle > 0.25) {
                        const double m_tot_kf =
                            vehicle.booster_dry_mass_kg() + std::max(m_kf_kg_, 0.0) +
                            std::max(pkt.rcs_propellant_kg, 0.0) +
                            (pkt.upper_attached ? vehicle.upper_total_mass_kg : 0.0);
                        const double t_nom_e =
                            pkt.engine_throttle *
                            (vehicle.sea_level_thrust_n +
                             vehicle.nozzle_exit_area_m2 * (101'325.0 - p_e));
                        const double a_pred_z = t_nom_e / std::max(m_tot_kf, 1.0);
                        if (a_pred_z > 5.0) {
                            const double a_drag_asc =
                                (v91_ts_obs && pkt.upper_attached && q_e >= 250.0)
                                    ? (q_e * vehicle.axial_cd_ascent * kPi *
                                       vehicle.body_radius_m * vehicle.body_radius_m /
                                       std::max(m_tot_kf, 1.0))
                                    : 0.0;
                            const double meas_ratio = clamp_val(
                                (a_meas[2] - b_a[2] + a_drag_asc) / a_pred_z, 0.90, 1.10
                            );
                            const double a_ts = 1.0 - std::exp(-dt / 1.8);
                            thrust_scale_kf_ = clamp_val(
                                thrust_scale_kf_ + a_ts * (meas_ratio - thrust_scale_kf_),
                                0.92,
                                1.08
                            );
                        }
                    } else if (q_e > 1'500.0 && pkt.engine_throttle < 0.02 && p[2] < 30'000.0) {
                        const std::size_t band =
                            (p[2] < 3'000.0) ? 0 : ((p[2] < 8'000.0) ? 1 : ((p[2] < 16'000.0) ? 2 : 3));
                        const double a_w4 = 1.0 - std::exp(-dt / 1.5);
                        const double m_e = std::max(nominal_mass(pkt), 1.0);
                        const double s_ax = kPi * vehicle.body_radius_m * vehicle.body_radius_m;
                        const double a_drag_nom =
                            (q_e * vehicle.axial_cd_descent * s_ax) / m_e;
                        if (a_drag_nom > 1.5 && v[2] < -40.0) {
                            const double r_meas =
                                clamp_val(1.0 + a_dist_world_[2] / a_drag_nom, 0.75, 1.30);
                            rho_scale_est_ += a_w4 * (r_meas - rho_scale_est_);
                            const double k_w =
                                std::max(spd_e, 40.0) / std::max(2.0 * a_drag_nom, 3.0);
                            wind_est_xy_4_[band][0] = clamp_val(
                                wind_est_xy_4_[band][0] +
                                    a_w4 * (clamp_val(a_dist_world_[0] * k_w, -35.0, 35.0) -
                                            wind_est_xy_4_[band][0]),
                                -35.0,
                                35.0
                            );
                            wind_est_xy_4_[band][1] = clamp_val(
                                wind_est_xy_4_[band][1] +
                                    a_w4 * (clamp_val(a_dist_world_[1] * k_w, -35.0, 35.0) -
                                            wind_est_xy_4_[band][1]),
                                -35.0,
                                35.0
                            );
                        }
                    }
                    // v10.0 SOTA Phase 1b (Loop 24): Exact-physics 1-state Thrust-Scale KF & 16-knot Ascent Wind RLS
                    if (gnc_v2.use_v100_sota_gnc && (!pkt.packet_dropped) && (!pkt.on_pad)) {
                        if (!v100_ts_rls_init_) {
                            v100_ts_hat_ = 1.0;
                            v100_dm_hat_kg_ = 0.0;
                            v100_last_thr_ = -1.0;
                            v100_ts_p_ = {0.035 * 0.035, 0.0, 0.0, 1.0};
                            v100_ts_rls_init_ = true;
                        }
                        if (!v100_wind_rls_init_) {
                            for (std::size_t i = 0; i < 16; ++i) {
                                v100_wind_knots_[i] = {0.0, 0.0};
                                for (std::size_t j = 0; j < 16; ++j) {
                                    const double dz_ij =
                                        std::abs(static_cast<double>(i) - static_cast<double>(j)) *
                                        1'500.0;
                                    v100_wind_p_[i * 16 + j] =
                                        (8.0 * 8.0) * std::exp(-dz_ij / 3'000.0);
                                }
                            }
                            v100_wind_has_obs_ = false;
                            v100_wind_rls_init_ = true;
                        }
                        // A. Exact-physics 1-state thrust_scale KF (matches compute_single_engine_thrust_v60
                        // to 0.00% model bias; active during steady post-liftoff t=1..12s & high-alt q<4kPa,
                        // frozen after MECO and rejects unisolated engine-out outliers).
                        const bool thr_steady =
                            (v100_last_thr_ >= 0.0) &&
                            (std::abs(pkt.engine_throttle - v100_last_thr_) < 0.03);
                        v100_last_thr_ = pkt.engine_throttle;
                        if (pkt.upper_attached && thr_steady && v[2] > 6.0 &&
                            pkt.engine_throttle > 0.40 && q_e < 4'000.0) {
                            const double m_nom_r =
                                vehicle.booster_dry_mass_kg() + std::max(m_kf_kg_, 0.0) +
                                std::max(pkt.rcs_propellant_kg, 0.0) + vehicle.upper_total_mass_kg;
                            const int n_act_r =
                                std::clamp(pkt.active_engines > 0 ? pkt.active_engines : 7, 1, 7);
                            const double th_per_r = clamp_val(
                                pkt.engine_throttle * (7.0 / static_cast<double>(n_act_r)),
                                0.0,
                                1.2
                            );
                            const auto eng_nom = forces::compute_single_engine_thrust_v60(
                                th_per_r,
                                p_e,
                                vehicle.sea_level_thrust_n,
                                vehicle.nozzle_exit_area_m2,
                                vehicle.sea_level_isp_s,
                                1.0,
                                1.0
                            );
                            const double t_nom_r = static_cast<double>(n_act_r) * eng_nom.thrust_n;
                            const double g_mag_r = std::min(
                                deg2rad(vehicle.gimbal_limit_deg),
                                std::hypot(pkt.gimbal_rad[0], pkt.gimbal_rad[1])
                            );
                            const double a_pred_z =
                                (t_nom_r * std::cos(g_mag_r)) / std::max(m_nom_r, 1.0);
                            if (a_pred_z > 8.0) {
                                const double s_ax_r =
                                    kPi * vehicle.body_radius_m * vehicle.body_radius_m;
                                const double t_k_e = std::max(atm_e[0], 150.0);
                                const double m_asc_e =
                                    (spd_e > 1.0)
                                        ? (spd_e / std::sqrt(1.4 * kRAir * t_k_e))
                                        : 0.0;
                                const double dm1_e = (m_asc_e - 1.05) / 0.22;
                                const double dm_s_e = std::max(0.0, m_asc_e - 1.15);
                                const double corr_asc_e =
                                    1.0 + 0.35 * std::exp(-(dm1_e * dm1_e)) +
                                    (0.12 + 0.14 / std::sqrt(1.0 + dm_s_e * dm_s_e)) *
                                        smoothstep((m_asc_e - 0.95) / 0.45);
                                const double base_red_e =
                                    1.0 - 0.38 * smoothstep(pkt.engine_throttle / 0.30) *
                                              (1.0 - 0.50 * smoothstep((m_asc_e - 2.0) / 2.5));
                                const double a_drag_r =
                                    q_e * (vehicle.axial_cd_ascent * corr_asc_e * base_red_e) *
                                    s_ax_r / std::max(m_nom_r, 1.0);
                                const double fz_m = a_meas[2] - b_a[2];
                                const double raw_ratio = (fz_m + a_drag_r) / a_pred_z;
                                // Strictly reject unisolated engine-out / ramp outliers
                                if (raw_ratio >= 0.91 && raw_ratio <= 1.09) {
                                    v100_ts_p_[0] += 1e-6 * dt;
                                    const double q_frac_r = q_e / 4'000.0;
                                    const double r_ts =
                                        0.045 * 0.045 + (0.020 * q_frac_r) * (0.020 * q_frac_r);
                                    const double k_ts = v100_ts_p_[0] / (v100_ts_p_[0] + r_ts);
                                    v100_ts_hat_ = clamp_val(
                                        v100_ts_hat_ + k_ts * (raw_ratio - v100_ts_hat_),
                                        0.93,
                                        1.07
                                    );
                                    v100_ts_p_[0] = std::max(1e-6, (1.0 - k_ts) * v100_ts_p_[0]);
                                }
                            }
                        }
                        // B. 16-knot Ascent Wind Profile RLS (b_z-orthogonal projection: 100% thrust-error immune!)
                        if (pkt.upper_attached && q_e >= 2'500.0 && p[2] >= 400.0 &&
                            p[2] <= 23'200.0 && spd_e >= 60.0 &&
                            vehicle.ascent_slender_lift_slope > 0.1) {
                            const Mat3 r_wb_w = coords::quat_to_rotmat(q);
                            const Vec3 bz{r_wb_w[2], r_wb_w[5], r_wb_w[8]};
                            const Vec3 a_res{
                                sw.a_w[0] - a_w_nom[0],
                                sw.a_w[1] - a_w_nom[1],
                                sw.a_w[2] - a_w_nom[2],
                            };
                            const double a_par = v3_dot(a_res, bz);
                            const Vec2 a_perp_xy{a_res[0] - a_par * bz[0], a_res[1] - a_par * bz[1]};
                            if (gnc_v2.use_v110_general_gnc) {
                                const double a_p_lpf = 1.0 - std::exp(-dt / 0.09);
                                for (std::size_t ip = 0; ip < 3; ++ip) {
                                    const double raw_p =
                                        clamp_val(a_res[ip] - a_par * bz[ip], -6.0, 6.0);
                                    v110_asc_a_perp_enu_[ip] +=
                                        a_p_lpf * (raw_p - v110_asc_a_perp_enu_[ip]);
                                }
                                v110_asc_a_perp_valid_ = true;
                            }
                            const double m_asc_w = std::max(nominal_mass(pkt), 10'000.0);
                            const double s_ref_w = kPi * vehicle.body_radius_m * vehicle.body_radius_m;
                            const double k_w_asc =
                                (q_e * s_ref_w * vehicle.ascent_slender_lift_slope) /
                                std::max(m_asc_w * spd_e, 1.0);
                            // Effective horizontal observability factor (1 - bz_xy^2) >= 0.35
                            const double hor_obs =
                                std::max(0.35, 1.0 - (bz[0] * bz[0] + bz[1] * bz[1]));
                            // Fix #E7a: Exact anisotropic inverse M^{-1} = I + (1/bz_z^2) bz_xy bz_xy^T
                            // eliminates 1.5-2.0x cross-track wind overestimate for any launch azimuth!
                            double k_eff = k_w_asc * hor_obs;
                            Vec2 a_perp_obs = a_perp_xy;
                            double r_var_obs = 0.12 * 0.12 + (k_eff * 2.2) * (k_eff * 2.2);
                            if (gnc_v2.use_v120_clean_gnc) {
                                const double inv_bzz2 = 1.0 / hor_obs;
                                const double bz_dot_a = bz[0] * a_perp_xy[0] + bz[1] * a_perp_xy[1];
                                a_perp_obs = {
                                    a_perp_xy[0] + inv_bzz2 * bz_dot_a * bz[0],
                                    a_perp_xy[1] + inv_bzz2 * bz_dot_a * bz[1],
                                };
                                k_eff = k_w_asc;
                                r_var_obs =
                                    0.12 * 0.12 * inv_bzz2 + (k_eff * 2.2) * (k_eff * 2.2);
                            }
                            if (k_eff > 0.005) {
                                const double u_z = clamp_val(p[2] / 1'500.0, 0.0, 14.9999);
                                const auto i0 = static_cast<std::size_t>(u_z);
                                const std::size_t i1 = i0 + 1u;
                                const double f1 = u_z - static_cast<double>(i0);
                                const double f0 = 1.0 - f1;
                                const double h_i0 = k_eff * f0;
                                const double h_i1 = k_eff * f1;
                                const double r_var = r_var_obs;
                                double ph[16]{};
                                for (std::size_t kr_i = 0; kr_i < 16; ++kr_i) {
                                    ph[kr_i] = v100_wind_p_[kr_i * 16 + i0] * h_i0 +
                                               v100_wind_p_[kr_i * 16 + i1] * h_i1;
                                }
                                const double s_w = h_i0 * ph[i0] + h_i1 * ph[i1] + r_var;
                                if (s_w > 1e-9) {
                                    const double inv_s = 1.0 / s_w;
                                    const double pred_e =
                                        h_i0 * v100_wind_knots_[i0][0] +
                                        h_i1 * v100_wind_knots_[i1][0];
                                    const double pred_n =
                                        h_i0 * v100_wind_knots_[i0][1] +
                                        h_i1 * v100_wind_knots_[i1][1];
                                    const double inn_e =
                                        clamp_val(a_perp_obs[0] - pred_e, -2.5, 2.5);
                                    const double inn_n =
                                        clamp_val(a_perp_obs[1] - pred_n, -2.5, 2.5);
                                    for (std::size_t kr_i = 0; kr_i < 16; ++kr_i) {
                                        const double kr = ph[kr_i] * inv_s;
                                        v100_wind_knots_[kr_i][0] = clamp_val(
                                            v100_wind_knots_[kr_i][0] + kr * inn_e, -22.0, 22.0
                                        );
                                        v100_wind_knots_[kr_i][1] = clamp_val(
                                            v100_wind_knots_[kr_i][1] + kr * inn_n, -22.0, 22.0
                                        );
                                        for (std::size_t kc_i = kr_i; kc_i < 16; ++kc_i) {
                                            const double p_new =
                                                v100_wind_p_[kr_i * 16 + kc_i] - kr * ph[kc_i];
                                            const double p_cl =
                                                (kr_i == kc_i) ? std::max(0.25, p_new) : p_new;
                                            v100_wind_p_[kr_i * 16 + kc_i] = p_cl;
                                            v100_wind_p_[kc_i * 16 + kr_i] = p_cl;
                                        }
                                    }
                                    v100_wind_has_obs_ = true;
                                }
                            }
                        } else if (gnc_v2.use_v110_general_gnc &&
                                   ((!pkt.upper_attached) || q_e < 2'000.0)) {
                            v110_asc_a_perp_valid_ = false;
                            v110_asc_a_perp_enu_ = {0.0, 0.0, 0.0};
                        }
                        // C. Causal 3D Descent ESO (Phase 2): Drag/density scale & alpha-orthogonal wind residual
                        if ((!pkt.upper_attached) && pkt.engine_throttle < 0.02 && q_e > 1'400.0 &&
                            v[2] < -35.0 && p[2] < 32'000.0 &&
                            ((!gnc_v2.use_v120_clean_gnc) ||
                             ((!in_gps_blackout_) && (!gps_reacq_slewing_)))) {
                            const double g_loc_eso =
                                gnc_v2.use_wgs84_gravity
                                    ? earth::wgs84_normal_gravity(latitude_deg, p[2])
                                    : earth::fast_gravity(p[2]);
                            const Vec3 a_aero_nom{
                                a_w_nom[0], a_w_nom[1], a_w_nom[2] + g_loc_eso
                            };
                            const Vec3 a_res_eso{
                                sw.a_w[0] - a_w_nom[0],
                                sw.a_w[1] - a_w_nom[1],
                                sw.a_w[2] - a_w_nom[2],
                            };
                            const double t_k_eso = std::max(atm_e[0], 150.0);
                            const double mach_eso =
                                (spd_e > 1.0) ? (spd_e / std::sqrt(1.4 * kRAir * t_k_eso)) : 0.0;
                            const double dm_eso = (mach_eso - 1.02) / 0.16;
                            const Vec3 om_corr_eso = v3_sub(om_meas, b_g);
                            const double om_xy_deg_eso =
                                rad2deg(std::hypot(om_corr_eso[0], om_corr_eso[1]));
                            const double trans_notch = gnc_v2.use_v120_clean_gnc ? 0.45 : 0.70;
                            const double w_eso_rel =
                                (1.0 - trans_notch * std::exp(-(dm_eso * dm_eso))) *
                                (1.0 - smoothstep((om_xy_deg_eso - 4.0) / 4.0));
                            if (w_eso_rel > 0.05) {
                                if (a_aero_nom[2] > 2.5) {
                                    const double cd_meas =
                                        clamp_val(1.0 + a_res_eso[2] / a_aero_nom[2], 0.72, 1.32);
                                    const double tau_cd = gnc_v2.use_v120_clean_gnc ? 0.45 : 0.85;
                                    const double a_cd_eso =
                                        (1.0 - std::exp(-dt / tau_cd)) * w_eso_rel;
                                    v100_eso_cd_scale_ = clamp_val(
                                        v100_eso_cd_scale_ + a_cd_eso * (cd_meas - v100_eso_cd_scale_),
                                        0.72,
                                        1.32
                                    );
                                    eso_cd_warmup_s_ += dt * w_eso_rel;
                                }
                                // Orthogonalize lateral residual against drag/density scale error
                                // (valid even at 14-15 deg AeroGlide AoA since a_w_nom includes lift!)
                                const double d_cd_eso = v100_eso_cd_scale_ - 1.0;
                                const double aw_x = a_res_eso[0] - d_cd_eso * a_aero_nom[0];
                                const double aw_y = a_res_eso[1] - d_cd_eso * a_aero_nom[1];
                                const double m_eso = std::max(nominal_mass(pkt), 3'000.0);
                                const double s_ax_eso =
                                    kPi * vehicle.body_radius_m * vehicle.body_radius_m;
                                const double dm_cd = (mach_eso - 1.02) / 0.22;
                                const double corr_desc_eso =
                                    1.0 + 0.22 * std::exp(-(dm_cd * dm_cd)) +
                                    0.16 * smoothstep((mach_eso - 1.05) / 1.10);
                                const double fin_ext_eso = clamp_val(pkt.fin_extension, 0.0, 1.0);
                                const double s_fin_lat =
                                    fin_ext_eso *
                                    (2.0 * vehicle.fin_per_area_m2 * vehicle.fin_lift_slope_rad_inv +
                                     0.5 * vehicle.fin_installed_area_m2 * vehicle.fin_base_cd);
                                const double eff_area_w =
                                    v100_eso_cd_scale_ *
                                    (corr_desc_eso * s_ax_eso *
                                         (vehicle.axial_cd_descent + vehicle.slender_lift_slope) +
                                     s_fin_lat);
                                const double j_w =
                                    (q_e * eff_area_w) / std::max(m_eso * std::max(spd_e, 45.0), 1.0);
                                const double w_cd_ready =
                                    gnc_v2.use_v120_clean_gnc
                                        ? smoothstep((eso_cd_warmup_s_ - 0.35) / 0.50)
                                        : 1.0;
                                if (j_w > 0.015 && w_cd_ready > 0.02) {
                                    const double dw_mx = clamp_val(aw_x / j_w, -22.0, 22.0);
                                    const double dw_my = clamp_val(aw_y / j_w, -22.0, 22.0);
                                    const double tau_w = gnc_v2.use_v120_clean_gnc ? 0.35 : 0.65;
                                    const double a_w_eso =
                                        (1.0 - std::exp(-dt / tau_w)) * w_eso_rel * w_cd_ready;
                                    v100_eso_wind_xy_[0] = clamp_val(
                                        v100_eso_wind_xy_[0] +
                                            a_w_eso * (dw_mx - v100_eso_wind_xy_[0]),
                                        -22.0,
                                        22.0
                                    );
                                    v100_eso_wind_xy_[1] = clamp_val(
                                        v100_eso_wind_xy_[1] +
                                            a_w_eso * (dw_my - v100_eso_wind_xy_[1]),
                                        -22.0,
                                        22.0
                                    );
                                    v100_eso_wind_alt_m_ = p[2];
                                    v100_eso_has_obs_ = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Single-path CSI filter on Pitch/Yaw (Roll bypassed)
        const Vec3 om_now = v3_sub(om_meas, b_g);
        Vec3 om_out{};
        if (csi_omega_filter_.has_value()) {
            if (vehicle.use_v60_core_physics) {
                om_out = csi_omega_filter_->filter_sample_scheduled(
                    om_now, pkt.upper_attached ? 1 : 0, pkt.main_propellant_kg
                );
            } else {
                om_out = csi_omega_filter_->filter_sample(om_now, pkt.upper_attached ? 1 : 0);
            }
        } else {
            const double alpha_om = (sensor_config.gyro_noise_deg_s > 0.0) ? 0.65 : 1.0;
            for (std::size_t i = 0; i < 3; ++i) {
                last_omega_filt_[i] += alpha_om * (om_now[i] - last_omega_filt_[i]);
            }
            om_out = last_omega_filt_;
        }
        if (vehicle.rcs_proportional_mode) {
            const double izz_r =
                mass_props(nominal_mass(pkt), pkt.gear_extension, pkt.upper_attached,
                           pkt.rcs_propellant_kg)
                    .inertia_diag_kg_m2[2];
            om_out[2] = roll_om_filter_.step(om_out[2], izz_r);
        }

        // Matched DOB
        update_torque_bias_3d(pkt, q, om_out);

        // Forward-propagate over observation delay
        const double delay = std::max(0.0, pkt.time_s - pkt.measurement_time_s);
        Vec3 p_now = p;
        Vec3 v_now = v;
        Vec4 q_now = q;
        if (delay > 1e-9) {
            const auto sw = strapdown_world_accel(pkt, q, a_meas);
            for (std::size_t i = 0; i < 3; ++i) {
                p_now[i] = p[i] + v[i] * delay + 0.5 * sw.a_w[i] * (delay * delay);
                v_now[i] = v[i] + sw.a_w[i] * delay;
            }
            const Vec4 dq_lat = coords::axis_angle_to_quat_wxyz(om_out, norm3(om_out) * delay);
            q_now = coords::normalize_quat_wxyz(coords::quat_multiply_wxyz(q, dq_lat), true);
        }

        const auto act = predict_actuators(pkt);
        abi::EstimatedState3DCpp out{};
        out.time_s = pkt.time_s;
        out.pos_enu_m = p_now;
        out.vel_enu_m_s = v_now;
        out.quat_wxyz = q_now;
        out.omega_body_rad_s = om_out;
        out.accel_bias_world_m_s2 = a_dist_world_;
        out.gyro_bias_body_rad_s = b_g;
        out.torque_bias_body_nm = {
            torque_bias_body_nm[0] + acc_gust_tau_nm_[0],
            torque_bias_body_nm[1] + acc_gust_tau_nm_[1],
            torque_bias_body_nm[2],
        };
        out.main_propellant_kg =
            (gnc_v2.use_v65_smooth_gnc && has_m_kf_ && (!pkt.on_pad)) ? m_kf_kg_
                                                                      : pkt.main_propellant_kg;
        out.rcs_propellant_kg = pkt.rcs_propellant_kg;
        out.gear_extension = pkt.gear_extension;
        out.fin_deflection_rad = act.fins;
        out.fin_extension = pkt.fin_extension;
        out.gimbal_rad = act.gim;
        out.engine_throttle = act.thr;
        out.upper_attached = pkt.upper_attached;
        out.on_pad = pkt.on_pad;
        out.touchdown_detected = pkt.touchdown_detected;
        out.active_engines = pkt.active_engines;
        out.restarts_used = pkt.restarts_used;
        // Fix #E4: Keep gps_reacq_slewing_ internal to Descent ESO gate only; do NOT clamp AeroGlide AoA!
        out.gps_blackout = in_gps_blackout_;
        out.has_radar_foot_height = has_radar_foot_height_;
        out.radar_foot_height_m = radar_foot_height_m_;
        out.thrust_scale_est =
            (gnc_v2.use_v100_sota_gnc && v100_ts_rls_init_)
                ? v100_ts_hat_
                : (has_m_kf_ ? thrust_scale_kf_ : 1.0);
        if (gnc_v2.use_v100_sota_gnc) {
            out.mass_bias_est_kg = v100_ts_rls_init_ ? v100_dm_hat_kg_ : 0.0;
            out.has_ascent_wind_profile = v100_wind_has_obs_;
            if (v100_wind_has_obs_) {
                out.ascent_wind_knots_xy_m_s = v100_wind_knots_;
            }
            out.has_eso_descent = v100_eso_has_obs_;
            out.eso_wind_resid_xy_m_s = v100_eso_wind_xy_;
            out.eso_wind_alt_m = v100_eso_wind_alt_m_;
            out.eso_cd_scale_est = v100_eso_cd_scale_;
        }
        if (gnc_v2.use_v110_general_gnc) {
            out.has_v110_asc_a_perp = v110_asc_a_perp_valid_;
            out.v110_asc_a_perp_enu_m_s2 = v110_asc_a_perp_enu_;
        }
        return out;
    }

    [[nodiscard]] abi::EstimatedState3DCpp observe_v1(
        const abi::TelemetryPacket3DCpp& pkt
    ) noexcept {
        const Vec3 p_meas = pkt.pos_enu_m;
        const Vec3 v_meas = pkt.vel_enu_m_s;
        const Vec4 q_meas = coords::normalize_quat_wxyz(pkt.quat_wxyz, true);
        const Vec3 om_meas = pkt.omega_body_rad_s;

        if (!initialized) {
            p = p_meas;
            v = v_meas;
            q = q_meas;
            last_meas_t = pkt.measurement_time_s;
            last_omega_filt_ = om_meas;
            initialized = true;
        } else {
            const double dt = pkt.measurement_time_s - last_meas_t;
            if (dt > 1e-9) {
                const Vec3 om_corr = v3_sub(om_meas, b_g);
                const Vec3 a_nom = nominal_world_accel(pkt, q, om_corr);
                const Vec3 a_eff = v3_add(a_nom, b_a);
                for (std::size_t i = 0; i < 3; ++i) {
                    p[i] = p[i] + v[i] * dt + 0.5 * a_eff[i] * (dt * dt);
                    v[i] = v[i] + a_eff[i] * dt;
                }
                const Vec4 dq = coords::axis_angle_to_quat_wxyz(om_corr, norm3(om_corr) * dt);
                q = coords::normalize_quat_wxyz(coords::quat_multiply_wxyz(q, dq), true);
                P = gnc::mekf_v1_propagate_cov(P, om_corr, dt);
                last_meas_t = pkt.measurement_time_s;
            }
            if (!pkt.packet_dropped) {
                const Vec3 dp = v3_sub(p_meas, p);
                const Vec3 dv = v3_sub(v_meas, v);
                Vec4 dq_err = coords::quat_multiply_wxyz(coords::quat_conjugate_wxyz(q), q_meas);
                if (dq_err[0] < 0.0) {
                    dq_err = {-dq_err[0], -dq_err[1], -dq_err[2], -dq_err[3]};
                }
                const double y_innov[9] = {
                    dp[0], dp[1], dp[2],
                    dv[0], dv[1], dv[2],
                    2.0 * dq_err[1], 2.0 * dq_err[2], 2.0 * dq_err[3],
                };
                joseph_update(H_meas, R_meas, y_innov, 9, 1.0, 4.5);
            }
        }

        const Vec3 om_now = v3_sub(om_meas, b_g);
        Vec3 om_out{};
        if (csi_omega_filter_.has_value()) {
            if (vehicle.use_v60_core_physics) {
                om_out = csi_omega_filter_->filter_sample_scheduled(
                    om_now, pkt.upper_attached ? 1 : 0, pkt.main_propellant_kg
                );
            } else {
                om_out = csi_omega_filter_->filter_sample(om_now, pkt.upper_attached ? 1 : 0);
            }
        } else {
            const double alpha_om = (sensor_config.gyro_noise_deg_s > 0.0) ? 0.65 : 1.0;
            for (std::size_t i = 0; i < 3; ++i) {
                last_omega_filt_[i] += alpha_om * (om_now[i] - last_omega_filt_[i]);
            }
            om_out = last_omega_filt_;
        }
        if (vehicle.rcs_proportional_mode) {
            const double izz_r =
                mass_props(nominal_mass(pkt), pkt.gear_extension, pkt.upper_attached,
                           pkt.rcs_propellant_kg)
                    .inertia_diag_kg_m2[2];
            om_out[2] = roll_om_filter_.step(om_out[2], izz_r);
        }

        update_torque_bias_3d(pkt, q, om_out);

        const double delay = std::max(0.0, pkt.time_s - pkt.measurement_time_s);
        Vec3 p_now = p;
        Vec3 v_now = v;
        Vec4 q_now = q;
        if (delay > 1e-9) {
            const Vec3 a_pred = v3_add(nominal_world_accel(pkt, q, om_out), b_a);
            for (std::size_t i = 0; i < 3; ++i) {
                p_now[i] = p[i] + v[i] * delay + 0.5 * a_pred[i] * (delay * delay);
                v_now[i] = v[i] + a_pred[i] * delay;
            }
            const Vec4 dq_lat = coords::axis_angle_to_quat_wxyz(om_out, norm3(om_out) * delay);
            q_now = coords::normalize_quat_wxyz(coords::quat_multiply_wxyz(q, dq_lat), true);
        }

        const auto act = predict_actuators(pkt);
        abi::EstimatedState3DCpp out{};
        out.time_s = pkt.time_s;
        out.pos_enu_m = p_now;
        out.vel_enu_m_s = v_now;
        out.quat_wxyz = q_now;
        out.omega_body_rad_s = om_out;
        out.accel_bias_world_m_s2 = b_a;
        out.gyro_bias_body_rad_s = b_g;
        out.torque_bias_body_nm = torque_bias_body_nm;
        out.main_propellant_kg =
            (gnc_v2.use_v65_smooth_gnc && has_m_kf_ && (!pkt.on_pad)) ? m_kf_kg_
                                                                      : pkt.main_propellant_kg;
        out.rcs_propellant_kg = pkt.rcs_propellant_kg;
        out.gear_extension = pkt.gear_extension;
        out.fin_deflection_rad = act.fins;
        out.fin_extension = pkt.fin_extension;
        out.gimbal_rad = act.gim;
        out.engine_throttle = act.thr;
        out.upper_attached = pkt.upper_attached;
        out.on_pad = pkt.on_pad;
        out.touchdown_detected = pkt.touchdown_detected;
        out.active_engines = pkt.active_engines;
        out.restarts_used = pkt.restarts_used;
        out.gps_blackout = false;
        out.has_radar_foot_height = false;
        return out;
    }
};

}  // namespace dm100::fsw
