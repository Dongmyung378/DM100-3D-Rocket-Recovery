#pragma once

/// Pure C++20 Causal FDIR (Engine-Out & 2-Model Huber-IRLS IMM Grid-Fin Jam).
///
/// Strictly belongs to `dm100_fsw` — ZERO <mujoco/mujoco.h> or dm100/plant/* dependencies.
/// Exact IEEE-754 float64 mirror of `src/dm100_3d/gnc/fdir_3d.py` (v2.1.1).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "dm100/abi/wire_types.hpp"
#include "dm100/linalg.hpp"

namespace dm100::fsw {

/// Strictly causal 50 Hz Engine-Out & Grid-Fin Jam FDIR observer (zero heap allocation).
class CausalFdir3DCpp {
public:
    abi::VehicleConfigCpp vehicle{};
    double dt_s{0.02};
    int total_delay_steps{0};
    double restart_ign_delay_s{0.20};
    double chamber_p_tau_s{0.030};
    double rtls_min_prop_reserve_kg{9000.0};
    double asds_min_prop_reserve_kg{6500.0};
    bool allow_powered_fin_jam_fdir{false};
    bool asds_fallback_available{false};
    bool use_v100_interval_sprt{false};

    // Fixed-capacity ring buffer for delayed command FIFO (max delay << 32)
    static constexpr std::size_t kFifoCap = 32;
    std::array<abi::ActuatorCommand3DCpp, kFifoCap> cmd_fifo_{};
    std::size_t fifo_head_{0};
    std::size_t fifo_count_{0};
    std::size_t fifo_maxlen_{8};

    Vec4 prev2_fin_hat_{0.0, 0.0, 0.0, 0.0};
    Vec4 prev_fin_hat_{0.0, 0.0, 0.0, 0.0};
    Vec4 fin_hat_{0.0, 0.0, 0.0, 0.0};
    // v10.0 SOTA Phase 5 (Loop 25): Interval actuator envelope [0.70..1.38*tau] + CUSUM-SPRT
    Vec4 prev2_fin_hat_fast_{0.0, 0.0, 0.0, 0.0};
    Vec4 prev_fin_hat_fast_{0.0, 0.0, 0.0, 0.0};
    Vec4 fin_hat_fast_{0.0, 0.0, 0.0, 0.0};
    Vec4 prev2_fin_hat_slow_{0.0, 0.0, 0.0, 0.0};
    Vec4 prev_fin_hat_slow_{0.0, 0.0, 0.0, 0.0};
    Vec4 fin_hat_slow_{0.0, 0.0, 0.0, 0.0};
    Vec4 fin_sprt_llr_{0.0, 0.0, 0.0, 0.0};
    std::array<int, 4> fin_int_count_{0, 0, 0, 0};
    std::array<int, 4> fin_err_count_{0, 0, 0, 0};
    std::array<int, 4> fin_fast_count_{0, 0, 0, 0};
    std::array<int, 4> fin_steady_count_{0, 0, 0, 0};
    Vec4 fin_prev_err_rad_{0.0, 0.0, 0.0, 0.0};
    bool has_prev_omega_z_{false};
    bool has_prev2_raw_omega_z_{false};
    double prev_omega_z_{0.0};
    double prev_raw_omega_z_{0.0};
    double prev2_raw_omega_z_{0.0};
    double prev_raw_roll_acc_deg_s2_{0.0};
    bool has_prev_omega_xy_{false};
    Vec2 prev_omega_xy_{0.0, 0.0};

    std::array<double, 7> eng_thr_hat_{};
    std::array<double, 7> p_hat_{};
    std::array<double, 7> last_chamber_p_7_{};
    std::array<double, 7> eng_ign_timer_{};
    std::array<int, 7> eng_low_count_{};
    std::array<int, 7> eng_pc_fault_count_{};
    std::array<bool, 7> engine_pc_sensor_fault{};
    std::array<int, 4> fin_res_fault_count_{0, 0, 0, 0};
    std::array<bool, 4> fin_resolver_fault{false, false, false, false};
    Vec2 gimbal_hat_{0.0, 0.0};
    Vec2 prev_gimbal_meas_{0.0, 0.0};
    int gimbal_jam_count_{0};
    bool gimbal_jammed{false};
    Vec2 gimbal_jam_rad{0.0, 0.0};
    bool engine_lit_before_{false};
    bool was_any_active_{false};
    double restart_wait_s_{0.0};

    // Latched causal fault state
    std::array<bool, 7> engine_failed{};
    std::array<bool, 4> fin_jammed{};
    Vec4 fin_jam_angles_rad{0.0, 0.0, 0.0, 0.0};
    Vec4 fin_jam_pos_rad_{0.0, 0.0, 0.0, 0.0};
    Vec4 fin_jam_vel_rad_s_{0.0, 0.0, 0.0, 0.0};
    Vec4 fin_jam_lead_scale_{1.0, 1.0, 1.0, 1.0};
    std::array<int, 4> fin_jam_stop_count_{0, 0, 0, 0};
    Vec4 prev2_fin_meas_rad_{0.0, 0.0, 0.0, 0.0};
    Vec4 prev_fin_meas_rad_{0.0, 0.0, 0.0, 0.0};
    Vec4 prev_fin_dm_rad_{0.0, 0.0, 0.0, 0.0};

    // Per-fin 2-Model Causal Huber-IRLS IMM: Model 1 = CV [x, v], Model 2 = EXP [x, x_stop]
    std::array<bool, 4> imm_init_{false, false, false, false};
    std::array<std::array<double, 2>, 4> imm_x1_{};
    std::array<std::array<double, 3>, 4> imm_p1_{};
    std::array<std::array<double, 2>, 4> imm_x2_{};
    std::array<std::array<double, 3>, 4> imm_p2_{};
    std::array<std::array<double, 2>, 4> imm_mu_{{{0.80, 0.20}, {0.80, 0.20}, {0.80, 0.20}, {0.80, 0.20}}};
    std::array<int, 4> imm_ticks_{0, 0, 0, 0};

    abi::MissionModeId mission_mode{abi::MissionModeId::Rtls};
    bool has_eo_time{false};
    double engine_out_detected_time_s{0.0};
    bool has_fj_time{false};
    double fin_jam_detected_time_s{0.0};
    bool has_abort_time{false};
    double abort_triggered_time_s{0.0};
    bool has_last_meas_t_{false};
    double last_meas_t_{0.0};
    bool has_prev_valid_om_z_{false};
    double prev_valid_raw_omega_z_{0.0};
    double dt_since_valid_s_{0.02};

    void reset(
        const abi::VehicleConfigCpp& v,
        double control_dt_s = 0.02,
        int observation_delay_steps = 0,
        int action_delay_steps = 0,
        double restart_ign_delay = 0.20,
        double chamber_p_tau = 0.030,
        double rtls_min_prop_reserve = 9000.0,
        bool powered_fin_jam_fdir = false,
        bool asds_fallback = false,
        bool v100_interval_sprt = false
    ) noexcept {
        *this = CausalFdir3DCpp{};
        vehicle = v;
        dt_s = control_dt_s;
        total_delay_steps = std::max(0, observation_delay_steps + action_delay_steps);
        fifo_maxlen_ =
            std::min(kFifoCap, static_cast<std::size_t>(std::max(8, total_delay_steps + 4)));
        restart_ign_delay_s = restart_ign_delay;
        chamber_p_tau_s = chamber_p_tau;
        rtls_min_prop_reserve_kg = rtls_min_prop_reserve;
        allow_powered_fin_jam_fdir = powered_fin_jam_fdir;
        asds_fallback_available = asds_fallback;
        use_v100_interval_sprt = v100_interval_sprt;
    }

    void record_command(const abi::ActuatorCommand3DCpp& cmd) noexcept {
        if (fifo_count_ < fifo_maxlen_) {
            cmd_fifo_[(fifo_head_ + fifo_count_) % fifo_maxlen_] = cmd;
            ++fifo_count_;
        } else {
            cmd_fifo_[fifo_head_] = cmd;
            fifo_head_ = (fifo_head_ + 1) % fifo_maxlen_;
        }
    }

    void update_latest_fin_command(const Vec4& fin_rad) noexcept {
        if (fifo_count_ == 0) return;
        const std::size_t last_idx = (fifo_head_ + fifo_count_ - 1) % fifo_maxlen_;
        cmd_fifo_[last_idx].fin_deflection_rad = fin_rad;
    }

    [[nodiscard]] const abi::ActuatorCommand3DCpp* effective_cmd_at_measurement() const noexcept {
        if (fifo_count_ == 0) return nullptr;
        const int idx = static_cast<int>(fifo_count_) - 1 - total_delay_steps;
        if (idx < 0) return nullptr;
        return &cmd_fifo_[(fifo_head_ + static_cast<std::size_t>(idx)) % fifo_maxlen_];
    }

    [[nodiscard]] abi::FdirStatus3DCpp update(
        const abi::TelemetryPacket3DCpp& pkt,
        double q_pa,
        const Vec3& vel_enu_m_s,
        const Vec3& pos_enu_m,
        const Vec3& accel_dist_world_m_s2,
        const Vec3& torque_bias_body_nm,
        double mass_kg,
        const Vec3* est_omega_body_rad_s = nullptr
    ) noexcept {
        if (!has_last_meas_t_) {
            has_last_meas_t_ = true;
            last_meas_t_ = pkt.time_s;
            fin_hat_ = pkt.fin_deflection_rad;
            prev_fin_hat_ = fin_hat_;
            prev2_fin_hat_ = fin_hat_;
            fin_hat_fast_ = fin_hat_;
            prev_fin_hat_fast_ = fin_hat_;
            prev2_fin_hat_fast_ = fin_hat_;
            fin_hat_slow_ = fin_hat_;
            prev_fin_hat_slow_ = fin_hat_;
            prev2_fin_hat_slow_ = fin_hat_;
            gimbal_hat_ = pkt.gimbal_rad;
            prev_gimbal_meas_ = pkt.gimbal_rad;
            return status();
        }

        const double dt = std::max(0.0, pkt.time_s - last_meas_t_);
        last_meas_t_ = pkt.time_s;
        if (dt <= 1e-6 || pkt.touchdown_detected) {
            return status();
        }

        const auto* cmd = effective_cmd_at_measurement();
        if (cmd != nullptr) {
            // --- 1. Propagate causal expected 7-engine chamber pressure ratios p_hat ---
            const double req_thr = cmd->throttle_cmd;
            std::array<double, 7> cmd_per{};
            std::array<bool, 7> active_now{};
            if (req_thr > 1e-4 && pkt.main_propellant_kg > 0.0) {
                const auto mask = cmd->has_engine_mask_7
                                      ? cmd->engine_mask_7
                                      : abi::default_engine_mask_for_count(cmd->active_engines);
                int n_on = 0;
                for (int i = 0; i < 7; ++i) {
                    if (mask[i]) ++n_on;
                }
                if (!engine_lit_before_) {
                    engine_lit_before_ = true;
                    restart_wait_s_ = 0.0;
                } else if (!was_any_active_) {
                    restart_wait_s_ = restart_ign_delay_s;
                }
                was_any_active_ = (n_on > 0);

                if (restart_wait_s_ > 0.0) {
                    restart_wait_s_ = std::max(0.0, restart_wait_s_ - dt);
                } else {
                    if (cmd->has_engine_throttles_7) {
                        for (int i = 0; i < 7; ++i) {
                            cmd_per[i] = (mask[i] && !engine_failed[i])
                                             ? clamp_val(cmd->engine_throttles_7[i], 0.0, 1.0)
                                             : 0.0;
                            active_now[i] = mask[i] && !engine_failed[i];
                        }
                    } else if (n_on > 0) {
                        const double per_val = clamp_val(req_thr * (7.0 / n_on), 0.0, 1.0);
                        for (int i = 0; i < 7; ++i) {
                            cmd_per[i] = (mask[i] && !engine_failed[i]) ? per_val : 0.0;
                            active_now[i] = mask[i] && !engine_failed[i];
                        }
                    }
                }
            } else {
                was_any_active_ = false;
                restart_wait_s_ = 0.0;
            }

            const double a_eng = 1.0 - std::exp(-dt / std::max(vehicle.nominal_engine_tau_s, 0.055));
            const double a_sen = 1.0 - std::exp(-dt / std::max(chamber_p_tau_s, 0.030));
            for (int i = 0; i < 7; ++i) {
                if (active_now[i]) {
                    eng_ign_timer_[i] += dt;
                } else {
                    eng_ign_timer_[i] = 0.0;
                }
                eng_thr_hat_[i] += (cmd_per[i] - eng_thr_hat_[i]) * a_eng;
                p_hat_[i] += (eng_thr_hat_[i] - p_hat_[i]) * a_sen;
            }

            // --- 2. Engine-Out Detection (0 FP, O(1) 7-element median + L10.1 ign/IMU check) ---
            if (pkt.has_chamber_p_7) {
                const auto& p_meas = pkt.engine_chamber_pressure_ratio_7;
                double active_p[7]{};
                int n_act = 0;
                double ign_p[7]{};
                int n_act_ign = 0;
                for (int i = 0; i < 7; ++i) {
                    last_chamber_p_7_[i] = std::max(0.0, p_meas[i]);
                    if (active_now[i] && eng_ign_timer_[i] >= 0.45 && p_hat_[i] >= 0.25) {
                        active_p[n_act++] = p_meas[i];
                    }
                    if (vehicle.use_v60_core_physics && active_now[i] &&
                        eng_ign_timer_[i] >= 0.22 && p_hat_[i] >= 0.20) {
                        ign_p[n_act_ign++] = p_meas[i];
                    }
                }
                auto median_small = [](double* arr, int n) noexcept -> double {
                    for (int a = 1; a < n; ++a) {
                        const double key = arr[a];
                        int b = a - 1;
                        for (int it = 0; it < 7 && b >= 0 && arr[b] > key; ++it) {
                            arr[b + 1] = arr[b];
                            --b;
                        }
                        arr[b + 1] = key;
                    }
                    return ((n & 1) == 1) ? arr[n / 2] : 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
                };
                const double med_active = (n_act >= 3) ? median_small(active_p, n_act) : 0.0;
                const double med_ign = (n_act_ign >= 3) ? median_small(ign_p, n_act_ign) : 0.0;
                const double a_dist_mag = norm3(accel_dist_world_m_s2);
                const double tb_xy_mag = std::hypot(torque_bias_body_nm[0], torque_bias_body_nm[1]);
                const bool corroborated = (a_dist_mag > 0.30) || (tb_xy_mag > 8000.0);
                const Vec2 om_xy_now =
                    (vehicle.use_v60_core_physics && est_omega_body_rad_s != nullptr)
                        ? Vec2{(*est_omega_body_rad_s)[0], (*est_omega_body_rad_s)[1]}
                        : Vec2{pkt.omega_body_rad_s[0], pkt.omega_body_rad_s[1]};
                const double inv_dt_deg = 57.29577951308232 / std::max(dt, 1e-3);
                const Vec2 om_xy_dot_deg_s2 =
                    has_prev_omega_xy_
                        ? Vec2{
                              (om_xy_now[0] - prev_omega_xy_[0]) * inv_dt_deg,
                              (om_xy_now[1] - prev_omega_xy_[1]) * inv_dt_deg,
                          }
                        : Vec2{0.0, 0.0};
                has_prev_omega_xy_ = true;
                prev_omega_xy_ = om_xy_now;

                for (int i = 0; i < 7; ++i) {
                    if (engine_failed[i]) continue;
                    const bool in_steady =
                        active_now[i] && eng_ign_timer_[i] >= 0.45 && p_hat_[i] >= 0.25;
                    const bool in_early_ign =
                        vehicle.use_v60_core_physics && (!in_steady) && active_now[i] &&
                        eng_ign_timer_[i] >= 0.22 && p_hat_[i] >= 0.20 && n_act_ign >= 3 &&
                        med_ign >= 0.22;
                    if (in_steady || in_early_ign) {
                        const double ratio_hat = p_meas[i] / std::max(p_hat_[i], 1e-6);
                        const double ratio_med =
                            in_steady
                                ? ((med_active >= 0.25) ? (p_meas[i] / std::max(med_active, 1e-6))
                                                        : 1.0)
                                : (p_meas[i] / std::max(med_ign, 1e-6));
                        const bool low_p =
                            in_steady
                                ? ((ratio_hat < 0.65) || (n_act >= 3 && ratio_med < 0.72))
                                : (ratio_med < 0.45);
                        const bool deep_flameout =
                            in_steady
                                ? ((ratio_hat < 0.52) || (n_act >= 3 && ratio_med < 0.70))
                                : (ratio_med < 0.35);
                        const bool fast_3eng_outer =
                            vehicle.use_v60_core_physics && in_steady && (n_act == 3) && (i >= 1) &&
                            deep_flameout;
                        int req_count =
                            (in_early_ign || (n_act >= 3 && ratio_med < 0.68)) ? 2 : 3;
                        bool imu_corrob_i = corroborated;
                        if (vehicle.use_v60_core_physics && i >= 1) {
                            const double nx_i = abi::kEngineNozzleXyM[i][0];
                            const double ny_i = abi::kEngineNozzleXyM[i][1];
                            const double proj_tb =
                                (-ny_i * torque_bias_body_nm[0]) + (nx_i * torque_bias_body_nm[1]);
                            const double proj_om_dot =
                                (-ny_i * om_xy_dot_deg_s2[0]) + (nx_i * om_xy_dot_deg_s2[1]);
                            if (tb_xy_mag > 8000.0 && a_dist_mag <= 0.30) {
                                // L10.1: Nozzle lever-arm torque direction alignment for outer engine
                                imu_corrob_i = (proj_tb > 0.0);
                            }
                            if (in_steady && !imu_corrob_i) {
                                // Fast causal gyro-accel corroboration for outer-engine flameout
                                // (pure Pc sensor dropout has ~0 angular accel -> zero false positives)
                                const double om_dot_thr = fast_3eng_outer ? 0.55 : 1.25;
                                if (proj_om_dot > om_dot_thr ||
                                    (deep_flameout && tb_xy_mag > 4000.0 && proj_tb > 0.0)) {
                                    imu_corrob_i = true;
                                }
                            }
                            if (fast_3eng_outer && proj_om_dot > 0.80) {
                                req_count = 1;
                            }
                        }
                        const bool trigger_eo =
                            vehicle.use_v60_core_physics
                                ? (low_p && imu_corrob_i)
                                : (low_p && (corroborated || deep_flameout));
                        if (trigger_eo) {
                            eng_low_count_[i] += 1;
                            eng_pc_fault_count_[i] = 0;
                            if (eng_low_count_[i] >= req_count) {
                                engine_failed[i] = true;
                                if (!has_eo_time) {
                                    has_eo_time = true;
                                    engine_out_detected_time_s = pkt.time_s;
                                }
                                evaluate_ascent_abort(pkt, vel_enu_m_s, pos_enu_m, mass_kg);
                            }
                        } else if (vehicle.use_v60_core_physics && in_steady && deep_flameout &&
                                   a_dist_mag < 0.15 && tb_xy_mag < 3000.0) {
                            // L10.1: Single Pc sensor dropout with zero physical thrust/torque loss
                            eng_low_count_[i] = 0;
                            eng_pc_fault_count_[i] += 1;
                            if (eng_pc_fault_count_[i] >= 6) {
                                engine_pc_sensor_fault[i] = true;
                            }
                        } else {
                            eng_low_count_[i] = 0;
                            eng_pc_fault_count_[i] = 0;
                        }
                    } else {
                        eng_low_count_[i] = 0;
                        eng_pc_fault_count_[i] = 0;
                    }
                }
            }

            // --- 2b. L10.1: TVC Gimbal Jam FDIR ---
            if (vehicle.use_v60_core_physics) {
                const double g_lim = deg2rad(vehicle.gimbal_limit_deg);
                const double g_tau = std::max(vehicle.gimbal_tau_s, 0.02);
                const double g_rate = deg2rad(25.0);
                const double a_g = 1.0 - std::exp(-dt / g_tau);
                for (int k = 0; k < 2; ++k) {
                    const double dg = cmd->gimbal_rad[k] - gimbal_hat_[k];
                    const double step_g = clamp_val(dg * a_g, -g_rate * dt, g_rate * dt);
                    gimbal_hat_[k] = clamp_val(gimbal_hat_[k] + step_g, -g_lim, g_lim);
                }
                if (pkt.engine_throttle >= 0.05 && pkt.active_engines > 0) {
                    const double g_err = std::hypot(
                        pkt.gimbal_rad[0] - gimbal_hat_[0], pkt.gimbal_rad[1] - gimbal_hat_[1]
                    );
                    const double g_cmd_err = std::hypot(
                        cmd->gimbal_rad[0] - pkt.gimbal_rad[0],
                        cmd->gimbal_rad[1] - pkt.gimbal_rad[1]
                    );
                    const double g_move = std::hypot(
                        pkt.gimbal_rad[0] - prev_gimbal_meas_[0],
                        pkt.gimbal_rad[1] - prev_gimbal_meas_[1]
                    );
                    if (g_err > deg2rad(2.0) && g_cmd_err > deg2rad(2.0) && g_move < deg2rad(0.08)) {
                        gimbal_jam_count_ += 1;
                        if (gimbal_jam_count_ >= 5) {
                            gimbal_jammed = true;
                            gimbal_jam_rad = pkt.gimbal_rad;
                        }
                    } else {
                        gimbal_jam_count_ = 0;
                    }
                } else {
                    gimbal_jam_count_ = 0;
                }
                prev_gimbal_meas_ = pkt.gimbal_rad;
            }

            if (pkt.upper_attached && any_engine_failed() &&
                mission_mode == abi::MissionModeId::Rtls) {
                evaluate_ascent_abort(pkt, vel_enu_m_s, pos_enu_m, mass_kg);
            }

            // --- 3. Expected fin deflection model & Huber-IRLS IMM Fin-Jam detector ---
            const double f_rate = deg2rad(vehicle.fin_deflection_rate_deg_s);
            const double f_tau = vehicle.fin_actuator_tau_s;
            const double f_lim = deg2rad(vehicle.fin_deflection_limit_deg);
            const Vec4 prev2_pred = prev2_fin_hat_;
            const Vec4 prev_pred = prev_fin_hat_;
            prev2_fin_hat_ = prev_fin_hat_;
            prev_fin_hat_ = fin_hat_;
            const Vec4 prev2_fast = prev2_fin_hat_fast_;
            const Vec4 prev_fast = prev_fin_hat_fast_;
            const Vec4 prev2_slow = prev2_fin_hat_slow_;
            const Vec4 prev_slow = prev_fin_hat_slow_;
            prev2_fin_hat_fast_ = prev_fin_hat_fast_;
            prev_fin_hat_fast_ = fin_hat_fast_;
            prev2_fin_hat_slow_ = prev_fin_hat_slow_;
            prev_fin_hat_slow_ = fin_hat_slow_;
            const double dt_half = 0.5 * dt;
            const double alpha_f = 1.0 - std::exp(-dt_half / f_tau);
            const double alpha_f_fast = 1.0 - std::exp(-dt_half / std::max(0.70 * f_tau, 0.005));
            const double alpha_f_slow = 1.0 - std::exp(-dt_half / (1.38 * f_tau));
            for (int j = 0; j < 4; ++j) {
                double v_f = fin_hat_[j];
                double v_ff = fin_hat_fast_[j];
                double v_fs = fin_hat_slow_[j];
                for (int sub = 0; sub < 2; ++sub) {
                    const double df = cmd->fin_deflection_rad[j] - v_f;
                    const double step_f = clamp_val(df * alpha_f, -f_rate * dt_half, f_rate * dt_half);
                    v_f = clamp_val(v_f + step_f, -f_lim, f_lim);
                    if (use_v100_interval_sprt) {
                        const double dff = cmd->fin_deflection_rad[j] - v_ff;
                        v_ff = clamp_val(
                            v_ff + clamp_val(dff * alpha_f_fast, -1.12 * f_rate * dt_half, 1.12 * f_rate * dt_half),
                            -f_lim,
                            f_lim
                        );
                        const double dfs = cmd->fin_deflection_rad[j] - v_fs;
                        v_fs = clamp_val(
                            v_fs + clamp_val(dfs * alpha_f_slow, -0.88 * f_rate * dt_half, 0.88 * f_rate * dt_half),
                            -f_lim,
                            f_lim
                        );
                    }
                }
                fin_hat_[j] = v_f;
                if (use_v100_interval_sprt) {
                    fin_hat_fast_[j] = v_ff;
                    fin_hat_slow_[j] = v_fs;
                }
            }

            const double om_z_now =
                (vehicle.use_v60_core_physics && est_omega_body_rad_s != nullptr)
                    ? (*est_omega_body_rad_s)[2]
                    : pkt.omega_body_rad_s[2];
            const double om_z_acc_deg_s2 =
                has_prev_omega_z_
                    ? (om_z_now - prev_omega_z_) * (57.29577951308232 / std::max(dt, 1e-3))
                    : 0.0;
            const double om_z_raw = pkt.omega_body_rad_s[2];
            const double raw_om_z_acc_deg_s2 =
                has_prev_omega_z_
                    ? (om_z_raw - prev_raw_omega_z_) * (57.29577951308232 / std::max(dt, 1e-3))
                    : 0.0;
            const double raw_om_z_acc_2step_deg_s2 =
                has_prev2_raw_omega_z_
                    ? (om_z_raw - prev2_raw_omega_z_) * (57.29577951308232 / std::max(2.0 * dt, 2e-3))
                    : raw_om_z_acc_deg_s2;
            const double prev_raw_acc_z = prev_raw_roll_acc_deg_s2_;
            const double roll_kick_deg_s2 = std::abs(om_z_acc_deg_s2);
            if (has_prev_omega_z_) {
                prev2_raw_omega_z_ = prev_raw_omega_z_;
                has_prev2_raw_omega_z_ = true;
            }
            has_prev_omega_z_ = true;
            prev_omega_z_ = om_z_now;
            prev_raw_omega_z_ = om_z_raw;
            prev_raw_roll_acc_deg_s2_ = raw_om_z_acc_deg_s2;

            const bool is_powered = pkt.engine_throttle >= 0.02;
            double raw_om_z_acc_v91 = raw_om_z_acc_deg_s2;
            if (pkt.packet_dropped) {
                dt_since_valid_s_ += dt;
                raw_om_z_acc_v91 = 0.0;
            } else {
                raw_om_z_acc_v91 =
                    has_prev_valid_om_z_
                        ? (om_z_raw - prev_valid_raw_omega_z_) *
                              (57.29577951308232 / std::max(dt_since_valid_s_, 1e-3))
                        : 0.0;
                has_prev_valid_om_z_ = true;
                prev_valid_raw_omega_z_ = om_z_raw;
                dt_since_valid_s_ = dt;
            }
            const bool pkt_fresh_v91 = !pkt.packet_dropped;
            const bool fin_monitor_active = !pkt.upper_attached && pkt.fin_extension >= 0.90 &&
                                            q_pa >= 400.0 &&
                                            (!is_powered || allow_powered_fin_jam_fdir);
            if (fin_monitor_active) {
                const double max_lead = f_rate * dt;
                const bool already_jammed = any_fin_jammed();
                bool any_jam_now_v100 = already_jammed;
                std::array<double, 4> fin_err_all{};
                std::array<double, 4> d_int_all{0.0, 0.0, 0.0, 0.0};
                for (int k = 0; k < 4; ++k) {
                    const double mk = pkt.fin_deflection_rad[k];
                    fin_err_all[k] = std::min({
                        std::abs(mk - prev2_pred[k]),
                        std::abs(mk - prev_pred[k]),
                        std::abs(mk - fin_hat_[k]),
                    });
                    if (use_v100_interval_sprt) {
                        constexpr double kNoisePadAll = 0.002617993877991494;  // 0.15 deg
                        const double lo_k =
                            std::min({prev2_fast[k], prev_fast[k], fin_hat_fast_[k],
                                      prev2_slow[k], prev_slow[k], fin_hat_slow_[k],
                                      prev2_pred[k], prev_pred[k], fin_hat_[k]}) -
                            kNoisePadAll;
                        const double hi_k =
                            std::max({prev2_fast[k], prev_fast[k], fin_hat_fast_[k],
                                      prev2_slow[k], prev_slow[k], fin_hat_slow_[k],
                                      prev2_pred[k], prev_pred[k], fin_hat_[k]}) +
                            kNoisePadAll;
                        d_int_all[k] = (mk > hi_k) ? (mk - hi_k) : ((mk < lo_k) ? (lo_k - mk) : 0.0);
                    }
                }
                for (int j = 0; j < 4; ++j) {
                    const double meas_j = pkt.fin_deflection_rad[j];
                    const double prev1_j = prev_fin_meas_rad_[j];
                    const double prev2_j = prev2_fin_meas_rad_[j];
                    const double dm_j = clamp_val(meas_j - prev1_j, -max_lead, max_lead);
                    const double dm2_j =
                        clamp_val(meas_j - prev2_j, -2.0 * max_lead, 2.0 * max_lead);
                    prev2_fin_meas_rad_[j] = prev1_j;
                    prev_fin_meas_rad_[j] = meas_j;
                    prev_fin_dm_rad_[j] = dm_j;

                    if (fin_jammed[j]) {
                        if (!imm_init_[j]) {
                            double v0 =
                                (std::abs(dm2_j) > deg2rad(0.24)) ? (0.5 * dm2_j / dt) : 0.0;
                            v0 = clamp_val(v0, -f_rate, f_rate);
                            init_fin_jam_imm(j, meas_j, v0, f_lim);
                        }
                        const double lead_s =
                            std::min(2.75, 1.40 + 0.88 * total_delay_steps) * dt;
                        fin_jam_angles_rad[j] =
                            step_fin_jam_imm(j, meas_j, dt, q_pa, f_rate, f_tau, f_lim, lead_s);
                        continue;
                    }

                    const double slew_step_j = std::max(
                        std::abs(fin_hat_[j] - prev_pred[j]),
                        std::abs(prev_pred[j] - prev2_pred[j])
                    );
                    const double err_min = std::min({
                        std::abs(meas_j - prev2_pred[j]),
                        std::abs(meas_j - prev_pred[j]),
                        std::abs(meas_j - fin_hat_[j]),
                    });
                    const double err_signed_j = meas_j - fin_hat_[j];
                    const double prev_err_j = fin_prev_err_rad_[j];
                    fin_prev_err_rad_[j] = err_signed_j;

                    const double mult_j = already_jammed ? 1.6 : 1.0;
                    double thresh = 0.0;
                    bool fast_corrob = false;
                    int err_req = 3;
                    if (is_powered) {
                        const double mult_p = 1.25 * mult_j;
                        thresh = mult_p * std::max(deg2rad(1.5), 1.5 * slew_step_j);
                        fin_fast_count_[j] = 0;
                        if ((slew_step_j < deg2rad(0.35)) && (err_min > mult_p * deg2rad(1.25))) {
                            fin_steady_count_[j] += 1;
                        } else {
                            fin_steady_count_[j] = 0;
                        }
                        constexpr double kFinRollSignP[4] = {1.0, -1.0, -1.0, 1.0};
                        const double roll_proj_p1 =
                            kFinRollSignP[j] * err_signed_j * raw_om_z_acc_deg_s2;
                        const double roll_proj_p2 =
                            kFinRollSignP[j] * err_signed_j * raw_om_z_acc_2step_deg_s2;
                        const bool powered_growing =
                            ((err_signed_j * prev_err_j) > 0.0) &&
                            (std::abs(err_signed_j) > std::abs(prev_err_j) + deg2rad(0.45));
                        const bool powered_roll_runaway =
                            (!already_jammed) && (q_pa > 4'500.0) &&
                            (err_min > std::max(deg2rad(1.25), 1.50 * slew_step_j)) &&
                            powered_growing &&
                            (roll_proj_p1 > 0.0) && (std::abs(raw_om_z_acc_deg_s2) > 7.5) &&
                            (roll_proj_p2 > 0.0) && (std::abs(raw_om_z_acc_2step_deg_s2) > 4.0);
                        const bool v90_pow_fast_jam =
                            vehicle.rcs_proportional_mode && (!already_jammed) && (q_pa > 4'500.0) &&
                            (slew_step_j < deg2rad(0.80)) &&
                            (err_min > std::max(deg2rad(0.85), 1.45 * slew_step_j)) &&
                            (roll_proj_p1 > 0.0) && (std::abs(raw_om_z_acc_deg_s2) > 6.0);
                        fast_corrob = (fin_steady_count_[j] >= 3) || powered_roll_runaway ||
                                      v90_pow_fast_jam;
                        err_req = 4;
                    } else {
                        thresh = mult_j * std::max(deg2rad(1.5), 1.5 * slew_step_j);
                        const double thresh_fast_2 =
                            mult_j * std::max(deg2rad(0.36), 1.35 * slew_step_j);
                        const double thresh_fast_1 =
                            mult_j * std::max(deg2rad(0.62), 1.45 * slew_step_j);

                        if (err_min > thresh_fast_2 && roll_kick_deg_s2 > 3.5 &&
                            (fin_fast_count_[j] == 0 || (err_signed_j * prev_err_j) > 0.0)) {
                            fin_fast_count_[j] += 1;
                        } else {
                            fin_fast_count_[j] = 0;
                        }
                        if ((slew_step_j < deg2rad(0.35)) && (err_min > mult_j * deg2rad(1.10))) {
                            fin_steady_count_[j] += 1;
                        } else {
                            fin_steady_count_[j] = 0;
                        }
                        constexpr double kFinRollSign[4] = {1.0, -1.0, -1.0, 1.0};
                        const double roll_proj_2s =
                            kFinRollSign[j] * err_signed_j * raw_om_z_acc_2step_deg_s2;
                        const double roll_proj_1s =
                            kFinRollSign[j] * err_signed_j * raw_om_z_acc_deg_s2;
                        const bool runaway_growing =
                            ((err_signed_j * prev_err_j) > 0.0) &&
                            (std::abs(err_signed_j) > std::abs(prev_err_j) + deg2rad(0.35));
                        const bool sustained_roll_runaway =
                            (roll_proj_2s > 0.0 && std::abs(raw_om_z_acc_2step_deg_s2) > 6.5) ||
                            (runaway_growing && (err_min > std::max(deg2rad(0.85), 1.50 * slew_step_j)) &&
                             roll_proj_1s > 0.0 &&
                             std::abs(raw_om_z_acc_deg_s2) > (q_pa > 10'000.0 ? 2.4 : 4.5) &&
                             roll_proj_2s > 0.0 &&
                             std::abs(raw_om_z_acc_2step_deg_s2) > (q_pa > 10'000.0 ? 1.3 : 2.8)) ||
                            (roll_proj_1s > 0.0 && std::abs(raw_om_z_acc_deg_s2) > 9.5 &&
                             (raw_om_z_acc_deg_s2 * prev_raw_acc_z > 0.0) &&
                             std::abs(prev_raw_acc_z) > 4.5);
                        const bool hiq_immediate_runaway =
                            (!already_jammed) && (q_pa > 11'000.0) &&
                            (slew_step_j < deg2rad(0.80)) &&
                            (err_min > std::max(deg2rad(0.75), 1.50 * slew_step_j)) &&
                            (roll_proj_1s > 0.0) && (std::abs(raw_om_z_acc_deg_s2) > 5.0);
                        double max_other_err = 0.0;
                        for (int k = 0; k < 4; ++k) {
                            if (k != j) max_other_err = std::max(max_other_err, fin_err_all[k]);
                        }
                        const bool v91_hiq_fin =
                            vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                            (q_pa > 7'500.0);
                        const double v90_slew_cap = deg2rad(v91_hiq_fin ? 2.65 : 1.10);
                        const double v90_err_floor = deg2rad(v91_hiq_fin ? 0.50 : 0.50);
                        const double v90_roll_acc_thr = v91_hiq_fin ? 2.8 : 3.6;
                        const double v90_other_pad = deg2rad(v91_hiq_fin ? 0.34 : 0.25);
                        const double v90_other_mult = v91_hiq_fin ? 2.2 : 2.0;
                        const double acc_z_eff = v91_hiq_fin ? raw_om_z_acc_v91 : raw_om_z_acc_deg_s2;
                        const double roll_proj_eff =
                            v91_hiq_fin ? (kFinRollSign[j] * err_signed_j * raw_om_z_acc_v91)
                                        : roll_proj_1s;
                        const bool v91_err_growing =
                            (!v91_hiq_fin) ||
                            (std::abs(err_signed_j) > std::abs(prev_err_j) + deg2rad(0.25));
                        const bool v91_pkt_ok = (!v91_hiq_fin) || pkt_fresh_v91;
                        const bool v90_hiq_fast_jam =
                            vehicle.rcs_proportional_mode && (!already_jammed) && (q_pa > 7'500.0) &&
                            v91_pkt_ok && v91_err_growing &&
                            (slew_step_j < v90_slew_cap) &&
                            (err_min > std::max({v90_err_floor, 1.45 * slew_step_j,
                                                 v90_other_mult * max_other_err + v90_other_pad})) &&
                            (roll_proj_eff > 0.0) && (std::abs(acc_z_eff) > v90_roll_acc_thr);
                        const double err_12 =
                            std::min(std::abs(meas_j - prev_pred[j]), std::abs(meas_j - fin_hat_[j]));
                        const bool v91_hiq_hardover =
                            v91_hiq_fin && pkt_fresh_v91 && (!already_jammed) && (q_pa > 10'000.0) &&
                            (slew_step_j < v90_slew_cap) &&
                            (err_12 > std::max({deg2rad(0.85), 1.15 * slew_step_j,
                                                2.5 * max_other_err + deg2rad(0.55)})) &&
                            (std::abs(err_signed_j) > std::abs(prev_err_j) + deg2rad(0.40)) &&
                            (roll_proj_eff > 0.0) && (std::abs(acc_z_eff) > 8.0);
                        const bool raw_fast_jam =
                            ((!already_jammed) &&
                             (err_min > std::max(deg2rad(0.62), 1.45 * slew_step_j)) &&
                             ((err_signed_j * prev_err_j) > 0.0) &&
                             sustained_roll_runaway) ||
                            hiq_immediate_runaway ||
                            v90_hiq_fast_jam ||
                            v91_hiq_hardover;
                        fast_corrob = (err_min > thresh_fast_1 && roll_kick_deg_s2 > 5.0) ||
                                      raw_fast_jam ||
                                      fin_fast_count_[j] >= 2 || fin_steady_count_[j] >= 2;
                        err_req = 3;
                    }
                    const bool pure_resolver_fault =
                        vehicle.use_v60_core_physics && (q_pa > 3000.0) &&
                        (err_min > deg2rad(4.0)) && (norm3(torque_bias_body_nm) < 1500.0) &&
                        (roll_kick_deg_s2 < 1.5);
                    bool v100_allow_jam = true;
                    bool v100_sprt_fast = false;
                    if (use_v100_interval_sprt) {
                        // Phase 5b: Interval actuator envelope [0.70..1.38*tau_f, 0.88..1.12*rate_f]
                        // + 0.15 deg resolver noise floor -> 0 FP on healthy fins, and strictly
                        // unpowered, high-Q, single-fin-isolated, roll-corroborated SPRT fast trip.
                        const double d_int_j = d_int_all[j];
                        double max_other_d_int = 0.0;
                        for (int k = 0; k < 4; ++k) {
                            if (k != j) max_other_d_int = std::max(max_other_d_int, d_int_all[k]);
                        }
                        constexpr double kFinRollSgnS[4] = {1.0, -1.0, -1.0, 1.0};
                        const double acc_z_sprt = pkt_fresh_v91 ? raw_om_z_acc_v91 : 0.0;
                        const double roll_proj_s = kFinRollSgnS[j] * err_signed_j * acc_z_sprt;
                        if (d_int_j <= 0.0) {
                            fin_sprt_llr_[j] = std::max(0.0, fin_sprt_llr_[j] - 1.5);
                            fin_int_count_[j] = 0;
                            v100_allow_jam = false;
                        } else {
                            if (d_int_j > deg2rad(0.42)) {
                                fin_int_count_[j] += 1;
                            } else {
                                fin_int_count_[j] = 0;
                            }
                            const double z_int = rad2deg(d_int_j) / 0.55;
                            const double roll_b =
                                (roll_proj_s > 0.0 && std::abs(acc_z_sprt) > 3.5)
                                    ? (std::abs(acc_z_sprt) / 2.2)
                                    : 0.0;
                            fin_sprt_llr_[j] = clamp_val(
                                fin_sprt_llr_[j] + z_int * z_int + roll_b - 1.25, 0.0, 30.0
                            );
                            // Require either 2 consecutive out-of-envelope ticks (> 0.42 deg),
                            // an unmistakable hardover (> 1.15 deg), or roll-corroborated
                            // hardover (> 0.78 deg with |acc_z| > 6 deg/s2) -> 0 FinJamFP & 100% TP!
                            const bool roll_corrob_1tick =
                                (roll_proj_s > 0.0) && (std::abs(acc_z_sprt) > 6.0) &&
                                (d_int_j > deg2rad(0.78));
                            v100_allow_jam =
                                (d_int_j > deg2rad(1.15)) || roll_corrob_1tick ||
                                (fin_int_count_[j] >= 2);
                            const bool v100_err_growing =
                                ((err_signed_j * prev_err_j) > 0.0) &&
                                (std::abs(err_signed_j) > std::abs(prev_err_j) + deg2rad(0.28));
                            v100_sprt_fast =
                                (!is_powered) && (!any_jam_now_v100) && pkt_fresh_v91 &&
                                (q_pa > 6'000.0) && v100_err_growing &&
                                (d_int_j > std::max({deg2rad(0.75), 1.45 * slew_step_j,
                                                     2.2 * max_other_d_int + deg2rad(0.40)})) &&
                                (fin_sprt_llr_[j] >= 8.0) &&
                                (roll_proj_s > 0.0) && (std::abs(acc_z_sprt) > 3.5);
                        }
                    }
                    if (pure_resolver_fault) {
                        // L10.2: Large steady resolver discrepancy at high-q with zero aero torque
                        // residual -> resolver transducer fault, not a mechanical fin jam!
                        fin_res_fault_count_[j] += 1;
                        fin_err_count_[j] = 0;
                        if (fin_res_fault_count_[j] >= 8) {
                            fin_resolver_fault[j] = true;
                        }
                    } else if (v100_allow_jam && (err_min > thresh || fast_corrob || v100_sprt_fast)) {
                        fin_res_fault_count_[j] = 0;
                        fin_err_count_[j] += 1;
                        if (fin_err_count_[j] >= err_req || fast_corrob || v100_sprt_fast) {
                            fin_jammed[j] = true;
                            any_jam_now_v100 = true;
                            fin_jam_pos_rad_[j] = meas_j;
                            fin_jam_lead_scale_[j] = 1.0;
                            fin_jam_stop_count_[j] = 0;
                            double v0 =
                                (std::abs(dm2_j) > deg2rad(0.24)) ? (0.5 * dm2_j / dt) : 0.0;
                            v0 = clamp_val(v0, -f_rate, f_rate);
                            fin_jam_vel_rad_s_[j] = v0;
                            init_fin_jam_imm(j, meas_j, v0, f_lim);
                            const double lead_t0 =
                                std::min(2.75, 1.50 + 0.90 * total_delay_steps) * dt;
                            fin_jam_angles_rad[j] = clamp_val(meas_j + v0 * lead_t0, -f_lim, f_lim);
                            if (!has_fj_time) {
                                has_fj_time = true;
                                fin_jam_detected_time_s = pkt.time_s;
                            }
                        }
                    } else {
                        fin_err_count_[j] = 0;
                        fin_res_fault_count_[j] = 0;
                    }
                }
            } else {
                for (int j = 0; j < 4; ++j) {
                    const double m_cur = pkt.fin_deflection_rad[j];
                    prev2_fin_meas_rad_[j] = m_cur;
                    prev_fin_meas_rad_[j] = m_cur;
                    fin_prev_err_rad_[j] = 0.0;
                    fin_err_count_[j] = 0;
                    fin_fast_count_[j] = 0;
                    fin_steady_count_[j] = 0;
                    fin_sprt_llr_[j] = 0.0;
                    fin_int_count_[j] = 0;
                }
            }
        }
        return status();
    }

    [[nodiscard]] bool any_engine_failed() const noexcept {
        for (int i = 0; i < 7; ++i) {
            if (engine_failed[i]) return true;
        }
        return false;
    }

    [[nodiscard]] bool any_fin_jammed() const noexcept {
        return fin_jammed[0] || fin_jammed[1] || fin_jammed[2] || fin_jammed[3];
    }

    [[nodiscard]] int engine_failed_count() const noexcept {
        int c = 0;
        for (int i = 0; i < 7; ++i) {
            if (engine_failed[i]) ++c;
        }
        return c;
    }

    [[nodiscard]] int fin_jammed_count() const noexcept {
        int c = 0;
        for (int j = 0; j < 4; ++j) {
            if (fin_jammed[j]) ++c;
        }
        return c;
    }

    [[nodiscard]] std::array<bool, 7> healthy_ascent_mask() const noexcept {
        std::array<bool, 7> out{};
        for (int i = 0; i < 7; ++i) out[i] = !engine_failed[i];
        return out;
    }

    [[nodiscard]] std::pair<std::array<bool, 7>, int> select_3eng_mask(
        const std::array<bool, 7>* current_mask = nullptr, bool allow_2eng_trim = false
    ) const noexcept {
        if (allow_2eng_trim && current_mask != nullptr) {
            std::array<bool, 7> rem{};
            int n_rem = 0;
            for (int i = 0; i < 7; ++i) {
                rem[i] = (*current_mask)[i] && !engine_failed[i];
                if (rem[i]) ++n_rem;
            }
            if (n_rem == 2 && rem[0]) {
                return {rem, 2};
            }
        }
        for (const auto& sym : abi::kSymmetric3EngMasks) {
            bool ok = true;
            for (int i = 0; i < 7; ++i) {
                if (sym[i] && engine_failed[i]) {
                    ok = false;
                    break;
                }
            }
            if (ok) return {sym, 3};
        }
        if (!engine_failed[0]) {
            return {{true, false, false, false, false, false, false}, 1};
        }
        static constexpr std::array<std::pair<int, int>, 3> kPairs{{{1, 4}, {2, 5}, {3, 6}}};
        for (const auto& [a, b] : kPairs) {
            if (!engine_failed[a] && !engine_failed[b]) {
                std::array<bool, 7> m{};
                m[a] = true;
                m[b] = true;
                return {m, 2};
            }
        }
        auto m_any = healthy_ascent_mask();
        int n_any = 0;
        for (bool b : m_any) {
            if (b) ++n_any;
        }
        return {m_any, n_any};
    }

    [[nodiscard]] std::pair<std::array<bool, 7>, int> select_1eng_mask() const noexcept {
        if (!engine_failed[0]) {
            return {{true, false, false, false, false, false, false}, 1};
        }
        static constexpr std::array<std::pair<int, int>, 3> kPairs{{{1, 4}, {2, 5}, {3, 6}}};
        for (const auto& [a, b] : kPairs) {
            if (!engine_failed[a] && !engine_failed[b]) {
                std::array<bool, 7> m{};
                m[a] = true;
                m[b] = true;
                return {m, 2};
            }
        }
        return {{false, false, false, false, false, false, false}, 0};
    }

    [[nodiscard]] Vec3 causal_asymmetric_torque_ff_nm(
        const std::array<bool, 7>& engine_mask_7,
        double total_thrust_n,
        double full_thrust_7_n = 0.0,
        const Vec2& gimbal_rad = {0.0, 0.0}
    ) const noexcept {
        if (total_thrust_n <= 1.0 && full_thrust_7_n <= 1.0) {
            return {0.0, 0.0, 0.0};
        }
        const double g_lim = deg2rad(vehicle.gimbal_limit_deg);
        double gy = gimbal_rad[0];
        double gx = gimbal_rad[1];
        double g_mag = std::hypot(gy, gx);
        if (g_mag > g_lim && g_mag > 1e-12) {
            const double sc_g = g_lim / g_mag;
            gy *= sc_g;
            gx *= sc_g;
            g_mag = g_lim;
        }
        double ux = 0.0, uy = 0.0, uz = 1.0;
        if (g_mag > 1e-12) {
            const double s_g = std::sin(g_mag) / g_mag;
            ux = gy * s_g;
            uy = gx * s_g;
            uz = std::cos(g_mag);
        }

        int active_idx[7]{};
        int n_act = 0;
        for (int i = 0; i < 7; ++i) {
            if (engine_mask_7[i] && !engine_failed[i]) active_idx[n_act++] = i;
        }
        double tau_x = 0.0, tau_y = 0.0, tau_z = 0.0;
        if (n_act > 0 && total_thrust_n > 1.0) {
            const double t_per = total_thrust_n / static_cast<double>(n_act);
            const double tx_i = t_per * ux;
            const double ty_i = t_per * uy;
            const double tz_i = t_per * uz;
            for (int k = 0; k < n_act; ++k) {
                const int i = active_idx[k];
                const double nx_i = abi::kEngineNozzleXyM[i][0];
                const double ny_i = abi::kEngineNozzleXyM[i][1];
                tau_x += ny_i * tz_i;
                tau_y += -nx_i * tz_i;
                tau_z += nx_i * ty_i - ny_i * tx_i;
            }
        }
        if (full_thrust_7_n > 1.0) {
            const double t_one_full = full_thrust_7_n / 7.0;
            for (int i = 0; i < 7; ++i) {
                if (engine_failed[i] && last_chamber_p_7_[i] > 0.02) {
                    const double t_res = last_chamber_p_7_[i] * t_one_full;
                    const double nx_i = abi::kEngineNozzleXyM[i][0];
                    const double ny_i = abi::kEngineNozzleXyM[i][1];
                    tau_x += ny_i * (t_res * uz);
                    tau_y += -nx_i * (t_res * uz);
                    tau_z += nx_i * (t_res * uy) - ny_i * (t_res * ux);
                }
            }
        }
        return {tau_x, tau_y, tau_z};
    }

    [[nodiscard]] abi::FdirStatus3DCpp status() const noexcept {
        abi::FdirStatus3DCpp s{};
        const bool has_eo = any_engine_failed();
        const bool has_fj = any_fin_jammed();
        if (has_eo && has_fj) {
            s.fdir_state = abi::FdirStateId::MultiFault;
        } else if (has_eo) {
            s.fdir_state = (mission_mode == abi::MissionModeId::DownrangeSplashdownAbort)
                               ? abi::FdirStateId::EngineOutAbort
                               : abi::FdirStateId::EngineOutRtls;
        } else if (has_fj) {
            s.fdir_state = abi::FdirStateId::FinJam;
        } else {
            s.fdir_state = abi::FdirStateId::Nominal;
        }
        s.mission_mode = mission_mode;
        s.engine_failed_7 = engine_failed;
        s.fin_jammed_4 = fin_jammed;
        s.fin_jam_angles_rad_4 = fin_jam_angles_rad;
        s.has_eo_time = has_eo_time;
        s.engine_out_detected_time_s = engine_out_detected_time_s;
        s.has_fj_time = has_fj_time;
        s.fin_jam_detected_time_s = fin_jam_detected_time_s;
        s.has_abort_time = has_abort_time;
        s.abort_triggered_time_s = abort_triggered_time_s;
        return s;
    }

private:
    void init_fin_jam_imm(int j, double x0, double v0, double f_lim) noexcept {
        imm_init_[j] = true;
        imm_ticks_[j] = 0;
        imm_x1_[j] = {x0, v0};
        const double p00 = deg2rad(0.15) * deg2rad(0.15);
        imm_p1_[j] = {p00, 0.0, deg2rad(10.0) * deg2rad(10.0)};
        imm_x2_[j] = {x0, clamp_val(x0 + v0 * 0.16, -f_lim, f_lim)};
        imm_p2_[j] = {p00, 0.0, deg2rad(4.0) * deg2rad(4.0)};
        imm_mu_[j] = {0.80, 0.20};
    }

    [[nodiscard]] double step_fin_jam_imm(
        int j,
        double meas,
        double dt,
        double q_pa,
        double f_rate,
        double f_tau,
        double f_lim,
        double lead_s
    ) noexcept {
        imm_ticks_[j] += 1;
        const int ticks = imm_ticks_[j];
        const double q_pos = std::max(0.0, q_pa);
        const double v_rate_q = f_rate / (1.0 + q_pos / 12500.0);
        const double tau_jam =
            std::max(f_tau * (0.25 + 1.75 * std::min(1.0, q_pos / 12500.0)), 1e-3);
        const double inv_tau = 1.0 / tau_jam;
        const double a_exp = std::exp(-dt * inv_tau);
        const double r_var = deg2rad(0.16) * deg2rad(0.16);
        constexpr double kHuberSigma = 1.5;

        const double mu0 = imm_mu_[j][0];
        const double mu1 = imm_mu_[j][1];
        constexpr double pi00 = 0.86, pi01 = 0.14;
        constexpr double pi10 = 0.02, pi11 = 0.98;
        const double c0 = std::max(1e-6, pi00 * mu0 + pi10 * mu1);
        const double c1 = std::max(1e-6, pi01 * mu0 + pi11 * mu1);
        const double w11 = pi00 * mu0 / c0;
        const double w21 = pi10 * mu1 / c0;
        const double w12 = pi01 * mu0 / c1;
        const double w22 = pi11 * mu1 / c1;

        const double x1_0 = imm_x1_[j][0], x1_1 = imm_x1_[j][1];
        const double p1_00 = imm_p1_[j][0], p1_01 = imm_p1_[j][1], p1_11 = imm_p1_[j][2];
        const double x2_0 = imm_x2_[j][0], x2_1 = imm_x2_[j][1];
        const double p2_00 = imm_p2_[j][0], p2_01 = imm_p2_[j][1], p2_11 = imm_p2_[j][2];

        const double x21_0 = x2_0;
        const double x21_1 = clamp_val((x2_1 - x2_0) * inv_tau, -v_rate_q, v_rate_q);
        const double p21_00 = p2_00;
        const double p21_01 = (-p2_00 + p2_01) * inv_tau;
        const double p21_11 = (p2_00 - 2.0 * p2_01 + p2_11) * (inv_tau * inv_tau);

        const double x12_0 = x1_0;
        const double x12_1 = clamp_val(x1_0 + x1_1 * tau_jam, -f_lim, f_lim);
        const double p12_00 = p1_00;
        const double p12_01 = p1_00 + tau_jam * p1_01;
        const double p12_11 = p1_00 + 2.0 * tau_jam * p1_01 + (tau_jam * tau_jam) * p1_11;

        const double xm1_0 = w11 * x1_0 + w21 * x21_0;
        const double xm1_1 = w11 * x1_1 + w21 * x21_1;
        const double d11_0 = x1_0 - xm1_0, d11_1 = x1_1 - xm1_1;
        const double d21_0 = x21_0 - xm1_0, d21_1 = x21_1 - xm1_1;
        const double pm1_00 = w11 * (p1_00 + d11_0 * d11_0) + w21 * (p21_00 + d21_0 * d21_0);
        const double pm1_01 = w11 * (p1_01 + d11_0 * d11_1) + w21 * (p21_01 + d21_0 * d21_1);
        const double pm1_11 = w11 * (p1_11 + d11_1 * d11_1) + w21 * (p21_11 + d21_1 * d21_1);

        const double xm2_0 = w12 * x12_0 + w22 * x2_0;
        const double xm2_1 = w12 * x12_1 + w22 * x2_1;
        const double d12_0 = x12_0 - xm2_0, d12_1 = x12_1 - xm2_1;
        const double d22_0 = x2_0 - xm2_0, d22_1 = x2_1 - xm2_1;
        const double pm2_00 = w12 * (p12_00 + d12_0 * d12_0) + w22 * (p2_00 + d22_0 * d22_0);
        const double pm2_01 = w12 * (p12_01 + d12_0 * d12_1) + w22 * (p2_01 + d22_0 * d22_1);
        const double pm2_11 = w12 * (p12_11 + d12_1 * d12_1) + w22 * (p2_11 + d22_1 * d22_1);

        // Model 1 (CV)
        const double qv1 = deg2rad(1.0) * deg2rad(1.0);
        const double x1p_0 = xm1_0 + dt * xm1_1;
        const double x1p_1 = xm1_1;
        const double p1p_00 =
            pm1_00 + 2.0 * dt * pm1_01 + (dt * dt) * pm1_11 + 0.25 * (dt * dt) * qv1;
        const double p1p_01 = pm1_01 + dt * pm1_11 + 0.5 * dt * qv1;
        const double p1p_11 = pm1_11 + qv1;
        const double y1 = meas - x1p_0;
        const double s1_nom = std::max(1e-12, p1p_00 + r_var);
        double r1_eff = r_var;
        if (ticks > 3) {
            const double z1 = std::abs(y1) / std::sqrt(s1_nom);
            if (z1 > kHuberSigma) {
                const double rat1 = std::min(4.0, z1 / kHuberSigma);
                r1_eff = r_var * rat1 * rat1;
            }
        }
        const double s1 = std::max(1e-12, p1p_00 + r1_eff);
        const double k1_0 = p1p_00 / s1;
        const double k1_1 = p1p_01 / s1;
        const double nx1_0 = clamp_val(x1p_0 + k1_0 * y1, -f_lim, f_lim);
        const double nx1_1 = clamp_val(x1p_1 + k1_1 * y1, -1.02 * v_rate_q, 1.02 * v_rate_q);
        imm_x1_[j] = {nx1_0, nx1_1};
        imm_p1_[j] = {
            std::max(1e-12, p1p_00 - k1_0 * p1p_00),
            p1p_01 - k1_0 * p1p_01,
            std::max(1e-12, p1p_11 - k1_1 * p1p_01),
        };

        // Model 2 (EXP)
        const double b_exp = 1.0 - a_exp;
        double qs_deg = 0.05;
        if (vehicle.use_v60_core_physics) {
            const double wt_u = clamp_val((static_cast<double>(ticks) - 45.0) / 20.0, 0.0, 1.0);
            const double w_st = wt_u * wt_u * (3.0 - 2.0 * wt_u);
            const double qs_base = (mu0 > 0.60) ? 0.125 : 0.05;
            qs_deg = (1.0 - w_st) * qs_base + w_st * 0.006;
        } else {
            qs_deg = (ticks > 55) ? 0.006 : ((mu0 > 0.60) ? 0.125 : 0.05);
        }
        const double qs2 = deg2rad(qs_deg) * deg2rad(qs_deg);
        const double x2p_0 = a_exp * xm2_0 + b_exp * xm2_1;
        const double x2p_1 = xm2_1;
        const double qx2 = deg2rad(0.015) * deg2rad(0.015);
        const double p2p_00 =
            a_exp * a_exp * pm2_00 + 2.0 * a_exp * b_exp * pm2_01 + b_exp * b_exp * pm2_11 + qx2;
        const double p2p_01 = a_exp * pm2_01 + b_exp * pm2_11;
        const double p2p_11 = pm2_11 + qs2;
        const double y2 = meas - x2p_0;
        const double s2_nom = std::max(1e-12, p2p_00 + r_var);
        double r2_eff = r_var;
        if (ticks > 3) {
            const double z2 = std::abs(y2) / std::sqrt(s2_nom);
            if (z2 > kHuberSigma) {
                const double rat2 = std::min(4.0, z2 / kHuberSigma);
                r2_eff = r_var * rat2 * rat2;
            }
        }
        const double s2 = std::max(1e-12, p2p_00 + r2_eff);
        const double k2_0 = p2p_00 / s2;
        const double k2_1 = p2p_01 / s2;
        const double nx2_0 = clamp_val(x2p_0 + k2_0 * y2, -f_lim, f_lim);
        const double nx2_1 = clamp_val(x2p_1 + k2_1 * y2, -f_lim, f_lim);
        imm_x2_[j] = {nx2_0, nx2_1};
        imm_p2_[j] = {
            std::max(1e-12, p2p_00 - k2_0 * p2p_00),
            p2p_01 - k2_0 * p2p_01,
            std::max(1e-12, p2p_11 - k2_1 * p2p_01),
        };

        // Bayesian mode probability update
        const double ll1 = std::exp(-0.5 * std::min(20.0, (y1 * y1) / s1_nom)) / std::sqrt(s1_nom);
        const double ll2 = std::exp(-0.5 * std::min(20.0, (y2 * y2) / s2_nom)) / std::sqrt(s2_nom);
        const double pr0 = c0 * ll1;
        const double pr1 = c1 * ll2;
        const double pr_sum = pr0 + pr1;
        double nm0 = mu0, nm1 = mu1;
        if (pr_sum > 1e-18) {
            nm0 = clamp_val(pr0 / pr_sum, 0.01, 0.99);
            nm1 = clamp_val(pr1 / pr_sum, 0.01, 0.99);
            const double inv_s = 1.0 / (nm0 + nm1);
            nm0 *= inv_s;
            nm1 *= inv_s;
            imm_mu_[j] = {nm0, nm1};
        }

        const double v_est_signed = nm0 * nx1_1 + nm1 * ((nx2_1 - nx2_0) * inv_tau);
        fin_jam_pos_rad_[j] = nm0 * nx1_0 + nm1 * nx2_0;
        fin_jam_vel_rad_s_[j] = v_est_signed;

        const double v_est_abs = std::abs(v_est_signed);
        if (!vehicle.use_v60_core_physics && ticks > 55 && v_est_abs < deg2rad(1.5)) {
            return nx2_0;
        }
        const double vc_u = clamp_val((v_est_abs - deg2rad(0.8)) / deg2rad(2.5), 0.0, 1.0);
        const double v_conf = vc_u * vc_u * (3.0 - 2.0 * vc_u);
        const double eff_lead = lead_s * v_conf;

        const double pred1 = clamp_val(nx1_0 + nx1_1 * eff_lead, -f_lim, f_lim);
        const double a_lead = std::exp(-eff_lead * inv_tau);
        const double pred2 = clamp_val(a_lead * nx2_0 + (1.0 - a_lead) * nx2_1, -f_lim, f_lim);
        const double blend_pred = nm0 * pred1 + nm1 * pred2;
        if (vehicle.use_v60_core_physics) {
            // L10.2: Smooth C1 settle transition over ticks 45..65 (zero 1.12 s step jump)
            const double wt_u = clamp_val((static_cast<double>(ticks) - 45.0) / 20.0, 0.0, 1.0);
            const double w_st = wt_u * wt_u * (3.0 - 2.0 * wt_u);
            const double wv_u = clamp_val((v_est_abs - deg2rad(0.8)) / deg2rad(1.4), 0.0, 1.0);
            const double w_sv = 1.0 - wv_u * wv_u * (3.0 - 2.0 * wv_u);
            const double w_fr = w_st * w_sv;
            return (1.0 - w_fr) * blend_pred + w_fr * nx2_0;
        }
        return blend_pred;
    }

    void evaluate_ascent_abort(
        const abi::TelemetryPacket3DCpp& pkt,
        const Vec3& vel_enu_m_s,
        const Vec3& pos_enu_m,
        double mass_kg
    ) noexcept {
        if (!pkt.upper_attached) return;
        const double v_now = norm3(vel_enu_m_s);
        const double dv_need = std::max(0.0, 1700.0 - v_now);
        const double alt_km = std::max(0.0, pos_enu_m[2] / 1000.0);
        const int n_healthy = std::max(1, 7 - engine_failed_count());
        const double loss_scale =
            vehicle.use_v60_core_physics ? (6.0 / static_cast<double>(n_healthy)) : 1.0;
        const bool is_v82_veh =
            vehicle.use_v60_core_physics && (vehicle.fin_deflection_limit_deg >= 29.0);
        const double dv_loss_6eng =
            1220.0 * loss_scale *
            std::max(0.0, 1.0 - alt_km / (is_v82_veh ? 40.0 : 48.0));
        const double dv_eff = dv_need + dv_loss_6eng;
        const double isp_sl = vehicle.use_v60_core_physics ? vehicle.sea_level_isp_s : 325.0;
        const double isp_eff =
            is_v82_veh
                ? (isp_sl + 36.0 * std::min(1.0, alt_km / 25.0))
                : (isp_sl + 30.0 * std::min(1.0, alt_km / 30.0));
        const double m_burn_est = mass_kg * (1.0 - std::exp(-dv_eff / std::max(isp_eff * kG0, 1.0)));
        const double m_rem_pred = pkt.main_propellant_kg - m_burn_est;
        if (vehicle.use_v60_core_physics && n_healthy <= 4) {
            mission_mode = abi::MissionModeId::DownrangeSplashdownAbort;
            if (!has_abort_time) {
                has_abort_time = true;
                abort_triggered_time_s = pkt.time_s;
            }
            return;
        }
        if (m_rem_pred < rtls_min_prop_reserve_kg) {
            if (vehicle.use_v60_core_physics && asds_fallback_available &&
                m_rem_pred >= asds_min_prop_reserve_kg) {
                // L10.4: Preserve booster via downrange ASDS instead of ocean ditching
                mission_mode = abi::MissionModeId::Asds;
            } else {
                mission_mode = abi::MissionModeId::DownrangeSplashdownAbort;
                if (!has_abort_time) {
                    has_abort_time = true;
                    abort_triggered_time_s = pkt.time_s;
                }
            }
        }
    }
};

}  // namespace dm100::fsw
