#pragma once

/// Pure C++20 3x9 Priority Control Allocator (4 Grid Fins -> 2-Axis TVC -> 3-Axis RCS).
///
/// Strictly belongs to `dm100_fsw` — ZERO <mujoco/mujoco.h> or dm100/plant/* dependencies.
/// Exact IEEE-754 float64 mirror of `src/dm100_3d/gnc/allocation_3d.py` (v2.1.1).

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include "dm100/abi/wire_types.hpp"
#include "dm100/gnc/allocation_3d.hpp"
#include "dm100/linalg.hpp"

namespace dm100::fsw {

struct Allocation3DInputCpp {
    Vec3 requested_torque_body_nm{0.0, 0.0, 0.0};
    Vec3 background_torque_body_nm{0.0, 0.0, 0.0};
    Vec3 inertia_diag_kg_m2{1.0, 1.0, 1.0};
    double lever_arm_m{10.0};
    double sizing_thrust_n{0.0};
    double fin_arm_z_m{10.0};
    double dynamic_pressure_pa{0.0};
    double fin_extension{0.0};
    Vec2 alpha_retro_xy_rad{0.0, 0.0};
    bool rcs_available{true};
    bool allow_fin_allocation{false};

    bool has_thrust_tilt_cmd{false};
    Vec2 thrust_tilt_cmd_body_xy{0.0, 0.0};
    Vec2 current_gimbal_rad{0.0, 0.0};
    double current_thrust_n{0.0};
    double control_dt_s{0.02};
    double angular_accel_guard_deg_s2{3.8};
    double rcs_deadband_nm{0.0};

    bool has_fin_zero_torque{false};
    Vec3 fin_zero_torque_body_nm{0.0, 0.0, 0.0};
    bool has_fin_axis_eff{false};
    Vec3 fin_axis_eff_nm_per_rad{0.0, 0.0, 0.0};

    bool has_fin_jacobian_3x4{false};
    std::array<double, 12> fin_jacobian_3x4{};  // row-major 3x4
    bool has_fin_ref{false};
    Vec4 fin_ref_deflection_rad{0.0, 0.0, 0.0, 0.0};
    Vec3 fin_ref_torque_body_nm{0.0, 0.0, 0.0};

    bool has_fin_jammed_mask{false};
    std::array<bool, 4> fin_jammed_mask{false, false, false, false};
    Vec4 fin_jammed_angles_rad{0.0, 0.0, 0.0, 0.0};

    bool has_current_fin_deflection{false};
    Vec4 current_fin_deflection_rad{0.0, 0.0, 0.0, 0.0};
    bool has_nominal_fin_deflection{false};
    Vec4 nominal_fin_deflection_rad{0.0, 0.0, 0.0, 0.0};
    bool has_fin_jam_elapsed{false};
    double fin_jam_elapsed_s{0.0};
    double vb_gimbal_max_step_deg{1.6};
    bool has_vb_gimbal_model{false};
    Vec2 vb_gimbal_model_rad{0.0, 0.0};
    double vb_rcs_valve_tau_s{0.0};
    // v6.5.0 L9.3 unified 3x4 Fin Box QP, PWM-aware RCS modulator & outer diff-throttling
    bool use_v65_allocator{false};
    bool has_engine_mask_7{false};
    std::array<bool, 7> engine_mask_7{false, false, false, false, false, false, false};
    double base_throttle_total{0.0};
    double single_engine_full_thrust_n{0.0};
    double gimbal_soft_limit_rad{0.0};
};

struct Allocation3DOutputCpp {
    Vec2 gimbal_rad{0.0, 0.0};
    Vec3 rcs_torque_body_nm{0.0, 0.0, 0.0};
    Vec4 fin_deflection_rad{0.0, 0.0, 0.0, 0.0};
    Vec3 allocated_torque_body_nm{0.0, 0.0, 0.0};
    bool has_engine_throttles_7{false};
    std::array<double, 7> engine_throttles_7{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    Vec3 diff_throttle_torque_nm{0.0, 0.0, 0.0};
};

class PriorityControlAllocator3DCpp {
public:
    abi::VehicleConfigCpp vehicle{};
    double gim_lim_{0.0};
    double fin_lim_{0.0};
    mutable Vec3 rcs_sd_err_nm_{0.0, 0.0, 0.0};
    mutable std::array<bool, 3> rcs_hi_bank_{false, false, false};

    void init(const abi::VehicleConfigCpp& v) noexcept {
        vehicle = v;
        gim_lim_ = deg2rad(v.gimbal_limit_deg);
        fin_lim_ = deg2rad(v.fin_deflection_limit_deg);
        rcs_sd_err_nm_ = {0.0, 0.0, 0.0};
        rcs_hi_bank_ = {false, false, false};
    }

    [[nodiscard]] std::pair<double, double> per_fin_bounds(
        double q_pa, double fin_ext, double alpha_retro
    ) const noexcept {
        if (fin_ext < 0.05 || q_pa < vehicle.fin_control_min_q_pa) {
            return {0.0, 0.0};
        }
        const double max_lift =
            vehicle.fin_per_hinge_limit_nm / std::max(vehicle.fin_hinge_arm_m, 1e-6);
        const double denom = std::max(q_pa * vehicle.fin_per_area_m2 * fin_ext, 1e-6);
        const double cl_lim = std::min(vehicle.fin_max_cl, 0.90 * max_lift / denom);
        const double eff_lim = std::min(
            deg2rad(vehicle.fin_control_max_alpha_deg),
            cl_lim / std::max(vehicle.fin_lift_slope_rad_inv, 1e-6)
        );
        const double lo = std::max(-fin_lim_, alpha_retro - eff_lim);
        const double hi = std::min(fin_lim_, alpha_retro + eff_lim);
        if (lo > hi) {
            const double mid = clamp_val(alpha_retro, -fin_lim_, fin_lim_);
            return {mid, mid};
        }
        return {lo, hi};
    }

    [[nodiscard]] Allocation3DOutputCpp allocate(const Allocation3DInputCpp& inp) const noexcept {
        const Vec3& req = inp.requested_torque_body_nm;
        const Vec3& bg = inp.background_torque_body_nm;
        const Vec3& i_vec = inp.inertia_diag_kg_m2;

        // Build 3x4 fin effectiveness submatrix b_fin (row-major 3x4)
        std::array<double, 12> b_fin{};
        const double q_eff = (inp.fin_extension >= 0.05) ? inp.dynamic_pressure_pa : 0.0;
        const double f_gain =
            q_eff * vehicle.fin_per_area_m2 * inp.fin_extension * vehicle.fin_lift_slope_rad_inv;
        const double az = inp.fin_arm_z_m;
        const double rc = vehicle.fin_radial_center_m;

        if (inp.has_fin_jacobian_3x4) {
            b_fin = inp.fin_jacobian_3x4;
        } else if (inp.has_fin_axis_eff) {
            const double ex = inp.fin_axis_eff_nm_per_rad[0];
            const double ey = inp.fin_axis_eff_nm_per_rad[1];
            const double ez = inp.fin_axis_eff_nm_per_rad[2];
            b_fin[0] = 0.5 * ex;
            b_fin[1] = 0.5 * ex;
            b_fin[6] = 0.5 * ey;
            b_fin[7] = 0.5 * ey;
            b_fin[8] = 0.25 * ez;
            b_fin[9] = -0.25 * ez;
            b_fin[10] = -0.25 * ez;
            b_fin[11] = 0.25 * ez;
        } else if (f_gain > 1.0) {
            b_fin[0] = -az * f_gain;
            b_fin[1] = -az * f_gain;
            b_fin[6] = az * f_gain;
            b_fin[7] = az * f_gain;
            b_fin[8] = rc * f_gain;
            b_fin[9] = -rc * f_gain;
            b_fin[10] = -rc * f_gain;
            b_fin[11] = rc * f_gain;
        }

        auto mul_bfin = [&](const Vec4& u) noexcept -> Vec3 {
            return {
                b_fin[0] * u[0] + b_fin[1] * u[1] + b_fin[2] * u[2] + b_fin[3] * u[3],
                b_fin[4] * u[0] + b_fin[5] * u[1] + b_fin[6] * u[2] + b_fin[7] * u[3],
                b_fin[8] * u[0] + b_fin[9] * u[1] + b_fin[10] * u[2] + b_fin[11] * u[3],
            };
        };

        const double t_lev =
            (inp.sizing_thrust_n > 1.0) ? (inp.lever_arm_m * inp.sizing_thrust_n) : 0.0;

        // Clamp requested torque inside 3D angular-acceleration safety ball
        const double guard_rad_s2 = deg2rad(inp.angular_accel_guard_deg_s2);
        Vec3 net_req_acc{
            (req[0] + bg[0]) / i_vec[0],
            (req[1] + bg[1]) / i_vec[1],
            (req[2] + bg[2]) / i_vec[2],
        };
        const double acc_norm = norm3(net_req_acc);
        if (acc_norm > guard_rad_s2 && acc_norm > 1e-12) {
            net_req_acc = net_req_acc * (guard_rad_s2 / acc_norm);
        }
        const Vec3 req_guarded{
            net_req_acc[0] * i_vec[0] - bg[0],
            net_req_acc[1] * i_vec[1] - bg[1],
            net_req_acc[2] * i_vec[2] - bg[2],
        };

        // --- Stage 1: 4 Independent Grid Fins ---
        const double ax_ret = inp.alpha_retro_xy_rad[0];
        const double ay_ret = inp.alpha_retro_xy_rad[1];
        const auto [lo_x, hi_x] = per_fin_bounds(inp.dynamic_pressure_pa, inp.fin_extension, ax_ret);
        const auto [lo_y, hi_y] = per_fin_bounds(inp.dynamic_pressure_pa, inp.fin_extension, ay_ret);

        Vec4 fin_cmd{0.0, 0.0, 0.0, 0.0};
        Vec3 fin_tau{0.0, 0.0, 0.0};
        Vec3 fin_tau_for_rcs{0.0, 0.0, 0.0};
        bool active_fin_slew = false;

        const bool has_jam = inp.has_fin_jammed_mask &&
                             (inp.fin_jammed_mask[0] || inp.fin_jammed_mask[1] ||
                              inp.fin_jammed_mask[2] || inp.fin_jammed_mask[3]);

        if (has_jam && (f_gain > 1.0 || inp.has_fin_jacobian_3x4)) {
            Vec4 u_ref{};
            Vec3 t_ref{};
            if (inp.has_fin_ref) {
                u_ref = inp.fin_ref_deflection_rad;
                t_ref = inp.fin_ref_torque_body_nm;
            } else {
                u_ref = {ay_ret, ay_ret, ax_ret, ax_ret};
                t_ref = inp.has_fin_zero_torque ? (inp.fin_zero_torque_body_nm + mul_bfin(u_ref))
                                                : Vec3{0.0, 0.0, 0.0};
            }
            const std::array<std::pair<double, double>, 4> bounds_4{{
                {lo_y, hi_y}, {lo_y, hi_y}, {lo_x, hi_x}, {lo_x, hi_x},
            }};
            const Vec4 feather_4{ay_ret, ay_ret, ax_ret, ax_ret};
            Vec4 u_sol = feather_4;
            int free_idx[4]{};
            int n_free = 0;
            Vec3 tau_jam_delta{0.0, 0.0, 0.0};
            for (int j = 0; j < 4; ++j) {
                if (inp.fin_jammed_mask[j]) {
                    const double u_j = clamp_val(inp.fin_jammed_angles_rad[j], -fin_lim_, fin_lim_);
                    u_sol[j] = u_j;
                    const double du = u_j - u_ref[j];
                    tau_jam_delta[0] += b_fin[0 * 4 + j] * du;
                    tau_jam_delta[1] += b_fin[1 * 4 + j] * du;
                    tau_jam_delta[2] += b_fin[2 * 4 + j] * du;
                } else {
                    free_idx[n_free++] = j;
                    u_sol[j] = clamp_val(feather_4[j], bounds_4[j].first, bounds_4[j].second);
                }
            }

            if (n_free > 0 && n_free <= 3) {
                const Vec3 inv_i{
                    1.0 / std::max(i_vec[0], 1.0),
                    1.0 / std::max(i_vec[1], 1.0),
                    1.0 / std::max(i_vec[2], 1.0),
                };
                const Vec3 rhs_tau = req_guarded - t_ref - tau_jam_delta;
                const Vec3 w_vec = inp.allow_fin_allocation
                                       ? Vec3{inv_i[0], inv_i[1], 10.0 * inv_i[2]}
                                       : Vec3{0.05 * inv_i[0], 0.05 * inv_i[1], 10.0 * inv_i[2]};
                const double reg_scale = inp.allow_fin_allocation ? 1e-5 : 1e-3;

                double wb[3][3]{};
                double max_wb = 0.0;
                double u_f_lo[3]{}, u_f_hi[3]{}, u_f_feath[3]{};
                for (int k = 0; k < n_free; ++k) {
                    const int j = free_idx[k];
                    u_f_lo[k] = bounds_4[j].first - u_ref[j];
                    u_f_hi[k] = bounds_4[j].second - u_ref[j];
                    u_f_feath[k] = feather_4[j] - u_ref[j];
                    for (int r = 0; r < 3; ++r) {
                        const double val = b_fin[r * 4 + j] * w_vec[r];
                        wb[r][k] = val;
                        max_wb = std::max(max_wb, std::abs(val));
                    }
                }
                const double reg_w = reg_scale * std::max(max_wb * max_wb, 1e-12);
                double h_mat[9]{};
                double g_vec[3]{};
                const Vec3 w_rhs{w_vec[0] * rhs_tau[0], w_vec[1] * rhs_tau[1], w_vec[2] * rhs_tau[2]};
                for (int r = 0; r < n_free; ++r) {
                    double gv = reg_w * u_f_feath[r];
                    for (int ax = 0; ax < 3; ++ax) gv += wb[ax][r] * w_rhs[ax];
                    g_vec[r] = gv;
                    for (int c = 0; c < n_free; ++c) {
                        double hv = (r == c) ? reg_w : 0.0;
                        for (int ax = 0; ax < 3; ++ax) hv += wb[ax][r] * wb[ax][c];
                        h_mat[r * n_free + c] = hv;
                    }
                }

                // Stack-only exact 3x3 active-set box QP (zero std::vector heap allocation!)
                double u_f_sol[3]{};
                solve_small_box_qp_stack(h_mat, g_vec, u_f_lo, u_f_hi, n_free, u_f_sol);
                for (int k = 0; k < n_free; ++k) {
                    const int j = free_idx[k];
                    u_sol[j] = u_ref[j] + u_f_sol[k];
                }
            }

            fin_cmd = u_sol;
            fin_tau = t_ref + mul_bfin(u_sol - u_ref);

            if (inp.has_nominal_fin_deflection) {
                const double f_rate = deg2rad(vehicle.fin_deflection_rate_deg_s);
                const double f_tau_act = vehicle.fin_actuator_tau_s;
                const double dt_half = 0.5 * inp.control_dt_s;
                const double alpha_sub = 1.0 - std::exp(-dt_half / f_tau_act);
                const double max_sub = f_rate * dt_half;
                const double el_j = inp.has_fin_jam_elapsed ? inp.fin_jam_elapsed_s : 0.0;
                const double w_el = clamp_val((el_j - 0.70) / 0.60, 0.0, 1.0);
                const double gate_lo = deg2rad(0.10 + 0.55 * w_el);
                Vec4 u_mid{};
                for (int j = 0; j < 4; ++j) {
                    if (inp.fin_jammed_mask[j]) {
                        u_mid[j] = u_sol[j];
                    } else {
                        const double cur_j = inp.nominal_fin_deflection_rad[j];
                        const double df_lead = u_sol[j] - cur_j;
                        const double lo_j = bounds_4[j].first;
                        const double hi_j = bounds_4[j].second;
                        double u_cmd_j = u_sol[j];
                        if (el_j <= 0.90 && std::abs(df_lead) > deg2rad(0.10)) {
                            const double lead_taper = clamp_val((0.90 - el_j) / 0.22, 0.0, 1.0);
                            const bool v91_fj_damp =
                                vehicle.rcs_proportional_mode &&
                                vehicle.ascent_slender_lift_slope > 0.0 &&
                                el_j < 0.45 && inp.dynamic_pressure_pa > 8'000.0;
                            const double lead_k =
                                v91_fj_damp
                                    ? ((el_j < 0.06 && vehicle.rcs_roll_torque_limit_nm >= 11'500.0)
                                           ? 0.30
                                           : 0.0)
                                    : (vehicle.rcs_proportional_mode
                                           ? 0.15
                                           : ((vehicle.fin_per_area_m2 > 1.05) ? 0.85 : 1.20));
                            const double lead_gain = 1.0 + lead_k * lead_taper;
                            u_cmd_j = clamp_val(cur_j + lead_gain * df_lead, lo_j, hi_j);
                            fin_cmd[j] = u_cmd_j;
                        }
                        const double s1 = clamp_val((u_cmd_j - cur_j) * alpha_sub, -max_sub, max_sub);
                        const double p1 = clamp_val(cur_j + s1, -fin_lim_, fin_lim_);
                        const double s2 = clamp_val((u_cmd_j - p1) * alpha_sub, -max_sub, max_sub);
                        const double p2 = clamp_val(p1 + s2, -fin_lim_, fin_lim_);
                        u_mid[j] = 0.5 * (p1 + p2);
                        if (el_j <= 1.15 || std::abs(u_sol[j] - u_mid[j]) > gate_lo) {
                            active_fin_slew = true;
                        }
                    }
                }
                fin_tau_for_rcs = t_ref + mul_bfin(u_mid - u_ref);
            } else if (inp.has_current_fin_deflection) {
                const double f_rate = deg2rad(vehicle.fin_deflection_rate_deg_s);
                const double f_tau_act = vehicle.fin_actuator_tau_s;
                const double dt_pred = 2.0 * inp.control_dt_s;
                const double el_j = inp.has_fin_jam_elapsed ? inp.fin_jam_elapsed_s : 0.0;
                const double w_el = clamp_val((el_j - 0.70) / 0.60, 0.0, 1.0);
                const double gate_lo = deg2rad(0.15 + 0.60 * w_el);
                const double gate_hi = deg2rad(0.45 + 1.00 * w_el);
                const double a_pred = 1.0 - std::exp(-dt_pred / f_tau_act);
                Vec4 u_mid{};
                for (int j = 0; j < 4; ++j) {
                    if (inp.fin_jammed_mask[j]) {
                        u_mid[j] = u_sol[j];
                    } else {
                        const double cur_j = inp.current_fin_deflection_rad[j];
                        const double df_lead = u_sol[j] - cur_j;
                        const double lo_j = bounds_4[j].first;
                        const double hi_j = bounds_4[j].second;
                        double u_cmd_j = u_sol[j];
                        if (el_j <= 0.70 && std::abs(df_lead) > deg2rad(0.30)) {
                            const double lead_taper = clamp_val((0.70 - el_j) / 0.18, 0.0, 1.0);
                            const double lead_gain = 1.0 + 0.60 * lead_taper;
                            u_cmd_j = clamp_val(cur_j + lead_gain * df_lead, lo_j, hi_j);
                            fin_cmd[j] = u_cmd_j;
                        }
                        const double step_j = clamp_val(
                            (u_cmd_j - cur_j) * a_pred, -f_rate * dt_pred, f_rate * dt_pred
                        );
                        const double u_pred_j = cur_j + step_j;
                        const double err_j = std::abs(u_sol[j] - u_pred_j);
                        if (err_j <= gate_lo) {
                            u_mid[j] = u_sol[j];
                        } else if (err_j >= gate_hi) {
                            active_fin_slew = true;
                            u_mid[j] = u_pred_j;
                        } else {
                            const double w_s = (err_j - gate_lo) / (gate_hi - gate_lo);
                            if (w_s > 0.25) active_fin_slew = true;
                            u_mid[j] = (1.0 - w_s) * u_sol[j] + w_s * u_pred_j;
                        }
                    }
                }
                fin_tau_for_rcs = t_ref + mul_bfin(u_mid - u_ref);
            } else {
                fin_tau_for_rcs = fin_tau;
            }
        } else if (f_gain > 1.0 || inp.has_fin_axis_eff || inp.has_fin_jacobian_3x4) {
            Vec3 tau0{};
            double eff_yaw = 0.0, eff_pitch = 0.0, eff_roll = 0.0;
            if (inp.has_fin_zero_torque && inp.has_fin_axis_eff) {
                tau0 = inp.fin_zero_torque_body_nm;
                eff_yaw = inp.fin_axis_eff_nm_per_rad[0];
                eff_pitch = inp.fin_axis_eff_nm_per_rad[1];
                eff_roll = inp.fin_axis_eff_nm_per_rad[2];
            } else {
                tau0 = {2.0 * az * f_gain * ay_ret, -2.0 * az * f_gain * ax_ret, 0.0};
                eff_yaw = -2.0 * az * f_gain;
                eff_pitch = 2.0 * az * f_gain;
                eff_roll = 4.0 * rc * f_gain;
            }
            if (inp.use_v65_allocator) {
                // L9.3: Unified always-ON zero-heap 3x4 Fin Box QP with 10x roll priority,
                // hinge/thermal stiffness weighting, and rate-slew protection (zero roll kick!)
                const std::array<std::pair<double, double>, 4> base_b4{{
                    {lo_y, hi_y}, {lo_y, hi_y}, {lo_x, hi_x}, {lo_x, hi_x},
                }};
                const Vec4 feather_4 = inp.has_fin_ref
                                           ? Vec4{clamp_val(ay_ret, -fin_lim_, fin_lim_),
                                                  clamp_val(ay_ret, -fin_lim_, fin_lim_),
                                                  clamp_val(ax_ret, -fin_lim_, fin_lim_),
                                                  clamp_val(ax_ret, -fin_lim_, fin_lim_)}
                                           : Vec4{ay_ret, ay_ret, ax_ret, ax_ret};
                const Vec4 u_ref = inp.has_fin_ref ? inp.fin_ref_deflection_rad : feather_4;
                const Vec3 t_ref = inp.has_fin_ref ? inp.fin_ref_torque_body_nm
                                                   : (tau0 + mul_bfin(u_ref));
                const Vec3 rhs_tau = req_guarded - t_ref;
                const Vec3 inv_i{
                    1.0 / std::max(i_vec[0], 1.0),
                    1.0 / std::max(i_vec[1], 1.0),
                    1.0 / std::max(i_vec[2], 1.0),
                };
                const Vec3 w_vec = inp.allow_fin_allocation
                                       ? Vec3{inv_i[0], inv_i[1], 10.0 * inv_i[2]}
                                       : Vec3{0.05 * inv_i[0], 0.05 * inv_i[1], 10.0 * inv_i[2]};
                const double q_therm_w =
                    1.0 + 0.50 * clamp_val(inp.dynamic_pressure_pa / 25'000.0, 0.0, 1.5);
                const double reg_scale = (inp.allow_fin_allocation ? 2e-5 : 1e-3) * q_therm_w;

                const double slew_step =
                    2.5 * deg2rad(vehicle.fin_deflection_rate_deg_s) * inp.control_dt_s;
                double wb[3][4]{};
                double max_wb = 0.0;
                double u_lo[4]{}, u_hi[4]{}, u_feath[4]{};
                for (int j = 0; j < 4; ++j) {
                    double lj = base_b4[static_cast<std::size_t>(j)].first;
                    double hj = base_b4[static_cast<std::size_t>(j)].second;
                    if (inp.allow_fin_allocation && inp.has_nominal_fin_deflection) {
                        const double cur_j = inp.nominal_fin_deflection_rad[static_cast<std::size_t>(j)];
                        const double sl_lo = cur_j - slew_step;
                        const double sl_hi = cur_j + slew_step;
                        if (sl_lo <= hj && sl_hi >= lj) {
                            lj = std::max(lj, sl_lo);
                            hj = std::min(hj, sl_hi);
                        }
                    } else if (!inp.allow_fin_allocation) {
                        const double f4 = feather_4[static_cast<std::size_t>(j)];
                        const double cap_r = deg2rad(4.0);
                        lj = std::max(lj, f4 - cap_r);
                        hj = std::min(hj, f4 + cap_r);
                        if (inp.has_fin_ref && inp.has_nominal_fin_deflection) {
                            const double cur_j =
                                inp.nominal_fin_deflection_rad[static_cast<std::size_t>(j)];
                            const double sl_lo = cur_j - slew_step;
                            const double sl_hi = cur_j + slew_step;
                            if (sl_lo <= hj && sl_hi >= lj) {
                                lj = std::max(lj, sl_lo);
                                hj = std::min(hj, sl_hi);
                            }
                        }
                        if (lj > hj) {
                            const double m_j = clamp_val(f4, base_b4[static_cast<std::size_t>(j)].first,
                                                         base_b4[static_cast<std::size_t>(j)].second);
                            lj = m_j;
                            hj = m_j;
                        }
                    }
                    u_lo[j] = lj - u_ref[static_cast<std::size_t>(j)];
                    u_hi[j] = hj - u_ref[static_cast<std::size_t>(j)];
                    u_feath[j] = feather_4[static_cast<std::size_t>(j)] - u_ref[static_cast<std::size_t>(j)];
                    for (int r = 0; r < 3; ++r) {
                        const auto r_idx = static_cast<std::size_t>(r);
                        const double val =
                            b_fin[r_idx * 4u + static_cast<std::size_t>(j)] * w_vec[r_idx];
                        wb[r][j] = val;
                        max_wb = std::max(max_wb, std::abs(val));
                    }
                }
                const double reg_w = reg_scale * std::max(max_wb * max_wb, 1e-12);
                double h_mat[16]{};
                double g_vec[4]{};
                const Vec3 w_rhs{w_vec[0] * rhs_tau[0], w_vec[1] * rhs_tau[1], w_vec[2] * rhs_tau[2]};
                for (int r = 0; r < 4; ++r) {
                    double gv = reg_w * u_feath[r];
                    for (int ax = 0; ax < 3; ++ax) gv += wb[ax][r] * w_rhs[static_cast<std::size_t>(ax)];
                    g_vec[r] = gv;
                    for (int c = 0; c < 4; ++c) {
                        double hv = (r == c) ? reg_w : 0.0;
                        for (int ax = 0; ax < 3; ++ax) hv += wb[ax][r] * wb[ax][c];
                        h_mat[r * 4 + c] = hv;
                    }
                }
                double u_sol4[4]{};
                solve_small_box_qp_stack(h_mat, g_vec, u_lo, u_hi, 4, u_sol4);
                fin_cmd = {
                    u_ref[0] + u_sol4[0],
                    u_ref[1] + u_sol4[1],
                    u_ref[2] + u_sol4[2],
                    u_ref[3] + u_sol4[3],
                };
                fin_tau = t_ref + mul_bfin(fin_cmd - u_ref);
            } else if (inp.allow_fin_allocation) {
                double d_roll = (std::abs(eff_roll) > 1e-6)
                                    ? ((req_guarded[2] - tau0[2]) / eff_roll)
                                    : 0.0;
                d_roll = clamp_val(d_roll, -0.5 * fin_lim_, 0.5 * fin_lim_);
                const double d_yaw =
                    (std::abs(eff_yaw) > 1e-6) ? ((req_guarded[0] - tau0[0]) / eff_yaw) : 0.0;
                const double d_pitch =
                    (std::abs(eff_pitch) > 1e-6) ? ((req_guarded[1] - tau0[1]) / eff_pitch) : 0.0;
                fin_cmd = {
                    clamp_val(d_yaw + d_roll, lo_y, hi_y),
                    clamp_val(d_yaw - d_roll, lo_y, hi_y),
                    clamp_val(d_pitch - d_roll, lo_x, hi_x),
                    clamp_val(d_pitch + d_roll, lo_x, hi_x),
                };
            } else {
                double d_roll = (std::abs(eff_roll) > 1e-6)
                                    ? ((req_guarded[2] - tau0[2]) / eff_roll)
                                    : 0.0;
                d_roll = clamp_val(d_roll, -deg2rad(4.0), deg2rad(4.0));
                fin_cmd = {
                    clamp_val(ay_ret + d_roll, lo_y, hi_y),
                    clamp_val(ay_ret - d_roll, lo_y, hi_y),
                    clamp_val(ax_ret - d_roll, lo_x, hi_x),
                    clamp_val(ax_ret + d_roll, lo_x, hi_x),
                };
            }
            if (!inp.use_v65_allocator) {
                fin_tau = tau0 + mul_bfin(fin_cmd);
            }
            fin_tau_for_rcs = fin_tau;
            if (inp.has_nominal_fin_deflection &&
                (inp.allow_fin_allocation ||
                 (inp.use_v65_allocator && inp.has_fin_ref && inp.dynamic_pressure_pa > 2'000.0))) {
                const double f_rate = deg2rad(vehicle.fin_deflection_rate_deg_s);
                const double f_tau_act = vehicle.fin_actuator_tau_s;
                const double alpha_mid = 1.0 - std::exp(-0.5 * inp.control_dt_s / f_tau_act);
                const double max_step_mid = 0.5 * f_rate * inp.control_dt_s;
                Vec4 u_mid{};
                for (int j = 0; j < 4; ++j) {
                    const double u_c = inp.nominal_fin_deflection_rad[j];
                    u_mid[j] = u_c + clamp_val((fin_cmd[j] - u_c) * alpha_mid, -max_step_mid, max_step_mid);
                }
                if (inp.use_v65_allocator && inp.has_fin_ref) {
                    const Vec4 du_mid = u_mid - inp.fin_ref_deflection_rad;
                    if (!inp.allow_fin_allocation) {
                        // High-q fin feather handoff: account for real fin actuator lag on all 3 axes
                        // so RCS never double-fires on top of still-unfeathered physical fins.
                        fin_tau_for_rcs = inp.fin_ref_torque_body_nm + mul_bfin(du_mid);
                    } else {
                        fin_tau_for_rcs[2] =
                            inp.fin_ref_torque_body_nm[2] + b_fin[8] * du_mid[0] + b_fin[9] * du_mid[1] +
                            b_fin[10] * du_mid[2] + b_fin[11] * du_mid[3];
                    }
                } else {
                    fin_tau_for_rcs[2] =
                        tau0[2] + b_fin[8] * u_mid[0] + b_fin[9] * u_mid[1] +
                        b_fin[10] * u_mid[2] + b_fin[11] * u_mid[3];
                }
            }
        }

        Vec3 res_after_fin = req_guarded - fin_tau;

        // --- Stage 1.5 (L9.3): Active Outer-Engine Differential Throttling ---
        bool has_diff_thr_7 = false;
        std::array<double, 7> diff_thr_7{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        Vec3 diff_tau{0.0, 0.0, 0.0};
        if (inp.use_v65_allocator && inp.has_engine_mask_7 && (!inp.has_thrust_tilt_cmd) &&
            inp.base_throttle_total > 1e-3 && inp.single_engine_full_thrust_n > 1.0) {
            int n_on = 0;
            double x_mean = 0.0, y_mean = 0.0;
            for (std::size_t i = 0; i < 7; ++i) {
                if (inp.engine_mask_7[i]) {
                    ++n_on;
                    x_mean += abi::kEngineNozzleXyM[i][0];
                    y_mean += abi::kEngineNozzleXyM[i][1];
                }
            }
            if (n_on >= 3) {
                x_mean /= static_cast<double>(n_on);
                y_mean /= static_cast<double>(n_on);
                const double eta_min = vehicle.single_engine_min_throttle;
                const double eta0 = clamp_val(
                    inp.base_throttle_total * (7.0 / static_cast<double>(n_on)), eta_min, 1.0
                );
                const double max_d_eta =
                    std::min({0.12, std::max(0.0, eta0 - eta_min), std::max(0.0, 1.0 - eta0)});
                const double f1 = inp.single_engine_full_thrust_n;
                // Compute 2x2 centered Gram matrix: tau_x = sum (y_i - ym)*f1*d_i, tau_y = -sum (x_i - xm)*f1*d_i
                double g00 = 0.0, g01 = 0.0, g11 = 0.0;
                for (std::size_t i = 0; i < 7; ++i) {
                    if (!inp.engine_mask_7[i]) continue;
                    const double cx = abi::kEngineNozzleXyM[i][0] - x_mean;
                    const double cy = abi::kEngineNozzleXyM[i][1] - y_mean;
                    const double bx = cy * f1;
                    const double by = -cx * f1;
                    g00 += bx * bx;
                    g01 += bx * by;
                    g11 += by * by;
                }
                const double det_g = g00 * g11 - g01 * g01;
                if (max_d_eta > 1e-4 && det_g > 1e-6) {
                    // Allocate 20% nominal torque relief + 100% of torque exceeding 75% TVC authority
                    const double tvc_cap = t_lev * std::sin(gim_lim_);
                    const double r_xy_nrm = std::hypot(res_after_fin[0], res_after_fin[1]);
                    double share = 0.20;
                    if (tvc_cap > 1.0 && r_xy_nrm > 0.75 * tvc_cap) {
                        const double excess = (r_xy_nrm - 0.75 * tvc_cap) / std::max(r_xy_nrm, 1.0);
                        share = std::min(1.0, share + excess);
                    }
                    const double tx_des = share * res_after_fin[0];
                    const double ty_des = share * res_after_fin[1];
                    const double inv_dg = 1.0 / det_g;
                    const double lam0 = (g11 * tx_des - g01 * ty_des) * inv_dg;
                    const double lam1 = (-g01 * tx_des + g00 * ty_des) * inv_dg;

                    std::array<double, 7> d_eta{};
                    double max_abs_d = 0.0;
                    for (std::size_t i = 0; i < 7; ++i) {
                        if (!inp.engine_mask_7[i]) continue;
                        const double cx = abi::kEngineNozzleXyM[i][0] - x_mean;
                        const double cy = abi::kEngineNozzleXyM[i][1] - y_mean;
                        const double di = f1 * (cy * lam0 - cx * lam1);
                        d_eta[i] = di;
                        if (std::abs(di) > max_abs_d) max_abs_d = std::abs(di);
                    }
                    const double sc_d =
                        (max_abs_d > max_d_eta && max_abs_d > 1e-12) ? (max_d_eta / max_abs_d) : 1.0;
                    double mean_d = 0.0;
                    for (std::size_t i = 0; i < 7; ++i) {
                        if (!inp.engine_mask_7[i]) continue;
                        d_eta[i] *= sc_d;
                        mean_d += d_eta[i];
                    }
                    mean_d /= static_cast<double>(n_on);
                    for (std::size_t i = 0; i < 7; ++i) {
                        if (!inp.engine_mask_7[i]) {
                            diff_thr_7[i] = 0.0;
                            continue;
                        }
                        d_eta[i] -= mean_d;
                        const double eta_i = clamp_val(eta0 + d_eta[i], eta_min, 1.0);
                        diff_thr_7[i] = eta_i;
                        const double act_d = eta_i - eta0;
                        diff_tau[0] += abi::kEngineNozzleXyM[i][1] * f1 * act_d;
                        diff_tau[1] += -abi::kEngineNozzleXyM[i][0] * f1 * act_d;
                    }
                    has_diff_thr_7 = true;
                    res_after_fin = res_after_fin - diff_tau;
                }
            }
        }

        // --- Stage 2: 2-Axis Conical TVC Gimbal ---
        const double g_lim_eff =
            (inp.gimbal_soft_limit_rad > 1e-6)
                ? std::min(gim_lim_, inp.gimbal_soft_limit_rad)
                : gim_lim_;
        double gim_y = 0.0, gim_x = 0.0;
        Vec3 tvc_tau{0.0, 0.0, 0.0};
        if (t_lev > 1.0) {
            double gy_raw = std::asin(clamp_val(-res_after_fin[1] / t_lev, -1.0, 1.0));
            double gx_raw = std::asin(clamp_val(res_after_fin[0] / t_lev, -1.0, 1.0));
            if (inp.has_thrust_tilt_cmd) {
                const double rcs_lim =
                    (vehicle.rcs_proportional_mode && inp.dynamic_pressure_pa > 500.0)
                        ? std::min(vehicle.eff_rcs_xy_max(), 48'000.0)
                        : vehicle.eff_rcs_xy_max();
                const double des_gy = inp.thrust_tilt_cmd_body_xy[0];
                const double des_gx = inp.thrust_tilt_cmd_body_xy[1];
                const double max_step = deg2rad(inp.vb_gimbal_max_step_deg);
                const double lo_gy = std::max({
                    -g_lim_eff,
                    std::asin(clamp_val((-rcs_lim - res_after_fin[1]) / t_lev, -1.0, 1.0)),
                    inp.current_gimbal_rad[0] - max_step,
                });
                const double hi_gy = std::min({
                    g_lim_eff,
                    std::asin(clamp_val((rcs_lim - res_after_fin[1]) / t_lev, -1.0, 1.0)),
                    inp.current_gimbal_rad[0] + max_step,
                });
                const double lo_gx = std::max({
                    -g_lim_eff,
                    std::asin(clamp_val((-rcs_lim + res_after_fin[0]) / t_lev, -1.0, 1.0)),
                    inp.current_gimbal_rad[1] - max_step,
                });
                const double hi_gx = std::min({
                    g_lim_eff,
                    std::asin(clamp_val((rcs_lim + res_after_fin[0]) / t_lev, -1.0, 1.0)),
                    inp.current_gimbal_rad[1] + max_step,
                });
                if (lo_gy <= hi_gy) gy_raw = clamp_val(des_gy, lo_gy, hi_gy);
                if (lo_gx <= hi_gx) gx_raw = clamp_val(des_gx, lo_gx, hi_gx);
            }
            double g_mag = std::hypot(gy_raw, gx_raw);
            if (g_mag > g_lim_eff && g_mag > 1e-12) {
                const double sc = g_lim_eff / g_mag;
                gim_y = gy_raw * sc;
                gim_x = gx_raw * sc;
                g_mag = g_lim_eff;
            } else {
                gim_y = gy_raw;
                gim_x = gx_raw;
            }
            if (g_mag > 1e-12) {
                const double s_g = std::sin(g_mag) / g_mag;
                tvc_tau = {t_lev * gim_x * s_g, -t_lev * gim_y * s_g, 0.0};
            }
        }

        // --- Stage 3: 3-Axis RCS ---
        Vec3 rcs_cmd{0.0, 0.0, 0.0};
        if (inp.rcs_available) {
            const double dt = inp.control_dt_s;
            const double g_rate = deg2rad(vehicle.gimbal_rate_deg_s);
            const double g_tau = vehicle.gimbal_tau_s;
            const double a_gm = 1.0 - std::exp(-0.5 * dt / g_tau);
            const double max_gm = 0.5 * g_rate * dt;
            const Vec2 g_ref_rcs =
                (inp.has_thrust_tilt_cmd && inp.has_vb_gimbal_model) ? inp.vb_gimbal_model_rad
                                                                     : inp.current_gimbal_rad;
            double g_mid_y =
                g_ref_rcs[0] + clamp_val((gim_y - g_ref_rcs[0]) * a_gm, -max_gm, max_gm);
            double g_mid_x =
                g_ref_rcs[1] + clamp_val((gim_x - g_ref_rcs[1]) * a_gm, -max_gm, max_gm);
            if (inp.has_thrust_tilt_cmd && inp.vb_rcs_valve_tau_s > 0.0) {
                const double pz_w = clamp_val(inp.vb_rcs_valve_tau_s / std::max(g_tau, 1e-3), 0.0, 0.65);
                g_mid_y += pz_w * (gim_y - g_mid_y);
                g_mid_x += pz_w * (gim_x - g_mid_x);
            }
            const double t_cur = (inp.current_thrust_n > 0.0) ? inp.current_thrust_n : inp.sizing_thrust_n;
            const double t_fut =
                (inp.sizing_thrust_n > 1.0)
                    ? inp.sizing_thrust_n
                    : (t_cur * std::exp(-dt / vehicle.nominal_engine_tau_s));
            const double t_mid = 0.5 * (t_cur + t_fut);
            const double g_mid_mag = std::hypot(g_mid_y, g_mid_x);
            Vec3 tvc_tau_mid{0.0, 0.0, 0.0};
            if (g_mid_mag > 1e-12 && t_mid > 1.0) {
                const double sm = std::sin(g_mid_mag) / g_mid_mag;
                tvc_tau_mid = {
                    inp.lever_arm_m * t_mid * g_mid_x * sm,
                    -inp.lever_arm_m * t_mid * g_mid_y * sm,
                    0.0,
                };
            }

            const bool use_mid = inp.has_thrust_tilt_cmd ||
                                 (inp.sizing_thrust_n <= 1.0 && t_cur > 1.0) ||
                                 (inp.sizing_thrust_n > 1.0 && t_cur < 0.85 * inp.sizing_thrust_n);
            const Vec3 eff_tvc = use_mid ? tvc_tau_mid : tvc_tau;
            const bool xy_spool_guard =
                vehicle.rcs_proportional_mode && use_mid && (inp.dynamic_pressure_pa > 500.0);
            Vec3 tvc_tau_cur = tvc_tau_mid;
            Vec3 tvc_tau_end = tvc_tau_mid;
            if (xy_spool_guard) {
                const double g_cur_mag = std::hypot(g_ref_rcs[0], g_ref_rcs[1]);
                if (g_cur_mag > 1e-12 && t_cur > 1.0) {
                    const double sc_c = std::sin(g_cur_mag) / g_cur_mag;
                    tvc_tau_cur = {
                        inp.lever_arm_m * t_cur * g_ref_rcs[1] * sc_c,
                        -inp.lever_arm_m * t_cur * g_ref_rcs[0] * sc_c,
                        0.0,
                    };
                } else {
                    tvc_tau_cur = {0.0, 0.0, 0.0};
                }
                const double a_g_end = 1.0 - std::exp(-dt / g_tau);
                const double max_g_end = g_rate * dt;
                const double g_end_y =
                    g_ref_rcs[0] + clamp_val((gim_y - g_ref_rcs[0]) * a_g_end, -max_g_end, max_g_end);
                const double g_end_x =
                    g_ref_rcs[1] + clamp_val((gim_x - g_ref_rcs[1]) * a_g_end, -max_g_end, max_g_end);
                const double g_end_mag = std::hypot(g_end_y, g_end_x);
                if (g_end_mag > 1e-12 && t_fut > 1.0) {
                    const double sc_e = std::sin(g_end_mag) / g_end_mag;
                    tvc_tau_end = {
                        inp.lever_arm_m * t_fut * g_end_x * sc_e,
                        -inp.lever_arm_m * t_fut * g_end_y * sc_e,
                        0.0,
                    };
                } else {
                    tvc_tau_end = {0.0, 0.0, 0.0};
                }
            }
            const Vec3 res_after_tvc = req_guarded - (fin_tau_for_rcs + diff_tau + eff_tvc);
            // v9.1 Loop 7 phase gating: protect high-q AeroGlide fin-jam transient accel
            // at <= 48 kN*m while unlocking full 85 kN*m XY RCS during Flip, Boostback & Landing.
            double eff_rcs_xy = vehicle.eff_rcs_xy_max();
            if (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                inp.allow_fin_allocation && inp.fin_extension >= 0.05 &&
                inp.dynamic_pressure_pa > 500.0 && inp.sizing_thrust_n <= 1.0) {
                const bool v91_fj_xy_damp =
                    has_jam && inp.has_fin_jam_elapsed && inp.fin_jam_elapsed_s < 0.45 &&
                    inp.dynamic_pressure_pa > 8'000.0;
                eff_rcs_xy = std::min(eff_rcs_xy, v91_fj_xy_damp ? 28'000.0 : 48'000.0);
            }
            double eff_rcs_z =
                vehicle.use_v50_full_thermo_tvc
                    ? std::min(vehicle.rcs_roll_torque_limit_nm, 12'000.0)
                    : vehicle.rcs_roll_torque_limit_nm;
            if (has_jam && vehicle.fin_per_area_m2 > 1.05 && inp.has_fin_jam_elapsed &&
                inp.fin_jam_elapsed_s < (vehicle.rcs_proportional_mode ? 0.45 : 0.30)) {
                double fj_rcs_lim =
                    vehicle.rcs_proportional_mode
                        ? ((inp.dynamic_pressure_pa > 3'500.0) ? 550.0 : 3'500.0)
                        : 7'500.0;
                if (vehicle.rcs_proportional_mode && vehicle.ascent_slender_lift_slope > 0.0 &&
                    vehicle.rcs_roll_torque_limit_nm >= 11'500.0 && active_fin_slew &&
                    inp.dynamic_pressure_pa > 3'500.0 && inp.fin_jam_elapsed_s < 0.14) {
                    // v9.1 fast 12 ms proportional roll RCS arrest during initial fin-slew lag
                    const double w_fj_z =
                        1.0 - clamp_val((inp.fin_jam_elapsed_s - 0.07) / 0.07, 0.0, 1.0);
                    fj_rcs_lim = std::max(fj_rcs_lim, 550.0 + 3'250.0 * w_fj_z);
                }
                eff_rcs_z = std::min(eff_rcs_z, fj_rcs_lim);
            }
            if (vehicle.rcs_proportional_mode && (!has_jam) && inp.allow_fin_allocation &&
                inp.fin_extension >= 0.05 && inp.has_nominal_fin_deflection &&
                inp.dynamic_pressure_pa > 4'000.0) {
                eff_rcs_z = std::min(eff_rcs_z, 850.0);
            }
            const Vec3 lims{eff_rcs_xy, eff_rcs_xy, eff_rcs_z};
            const double i_ref = std::max(i_vec[0], 1.0);
            const double eff_deadband =
                (has_jam && active_fin_slew)
                    ? 0.0
                    : (has_jam ? std::min(inp.rcs_deadband_nm, 3500.0) : inp.rcs_deadband_nm);

            const bool hiq_ign_xy_mute = (inp.rcs_deadband_nm >= 20'000.0) && (!has_jam);
            for (int ax_i = 0; ax_i < 3; ++ax_i) {
                double val = res_after_tvc[ax_i];
                double db_i = eff_deadband * std::min(1.0, i_vec[ax_i] / i_ref);
                if (hiq_ign_xy_mute && ax_i == 2) {
                    db_i = std::min(db_i, 80.0);
                }
                if (ax_i == 2 && inp.has_nominal_fin_deflection && !has_jam) {
                    db_i *= 0.35;
                }
                if (db_i > 0.0) {
                    const double aval = std::abs(val);
                    if (aval <= db_i) {
                        val = 0.0;
                    } else if (aval < 1.5 * db_i) {
                        val *= (aval - db_i) / (0.5 * db_i);
                    }
                }
                if (hiq_ign_xy_mute && ax_i < 2 && val == 0.0) {
                    rcs_cmd[ax_i] = 0.0;
                    continue;
                }
                const double g_tau_i = i_vec[ax_i] * guard_rad_s2;
                const double sup = fin_tau_for_rcs[ax_i] + diff_tau[ax_i] + eff_tvc[ax_i];
                double lo = std::max(-lims[ax_i], -g_tau_i - bg[ax_i] - sup);
                double hi = std::min(lims[ax_i], g_tau_i - bg[ax_i] - sup);
                if (ax_i < 2 && xy_spool_guard) {
                    // Prevent fast proportional XY RCS from stacking on start/end TVC torque during ignition/spool
                    const double sup_cur = fin_tau_for_rcs[ax_i] + diff_tau[ax_i] + tvc_tau_cur[ax_i];
                    const double sup_end = fin_tau[ax_i] + diff_tau[ax_i] + tvc_tau_end[ax_i];
                    lo = std::max({lo, -g_tau_i - bg[ax_i] - sup_cur, -g_tau_i - bg[ax_i] - sup_end});
                    hi = std::min({hi, g_tau_i - bg[ax_i] - sup_cur, g_tau_i - bg[ax_i] - sup_end});
                }
                if (inp.use_v65_allocator && ax_i == 2 &&
                    ((!has_jam) || vehicle.rcs_proportional_mode)) {
                    // Prevent roll RCS lag-relief from stacking on top of incoming end-of-step fin torque
                    const double sup_end = fin_tau[2] + diff_tau[2] + eff_tvc[2];
                    lo = std::max(lo, -g_tau_i - bg[2] - sup_end);
                    hi = std::min(hi, g_tau_i - bg[2] - sup_end);
                }
                rcs_cmd[ax_i] = (lo > hi)
                                    ? clamp_val(-bg[ax_i] - sup, -lims[ax_i], lims[ax_i])
                                    : clamp_val(val, lo, hi);
            }

            if (inp.use_v65_allocator && (!vehicle.rcs_proportional_mode)) {
                // L9.3: PWM-aware dual-bank hysteresis + Sigma-Delta sub-MIB modulator
                // Aligned to plant low-bank thresholds (12 kN-m XY / 2.4 kN-m v6.0 or 1.5 kN-m legacy roll)
                const double b_xy_lo = vehicle.eff_rcs_xy_low();
                const double b_xy_up = b_xy_lo * (12'800.0 / 12'000.0);
                const double b_xy_dn = b_xy_lo * (10'800.0 / 12'000.0);
                const double b_r_lo_raw = vehicle.eff_rcs_roll_low();
                const double roll_lo = b_r_lo_raw - 50.0;
                const double roll_up = b_r_lo_raw + 50.0;
                const double roll_dn = std::max(100.0, b_r_lo_raw - 200.0);
                const double vac_roll_cap = b_r_lo_raw - 20.0;
                const double vac_bg_lim = vehicle.use_v60_core_physics ? 5'000.0 : 1'700.0;
                const bool low_bank_roll_ok =
                    ((!inp.allow_fin_allocation) || inp.dynamic_pressure_pa < 250.0) &&
                    (inp.sizing_thrust_n <= 1.0 || inp.fin_extension < 0.05) &&
                    (!has_jam) && std::abs(bg[2]) < vac_bg_lim;
                for (int ax_i = 0; ax_i < 3; ++ax_i) {
                    const auto ai = static_cast<std::size_t>(ax_i);
                    const double b_lo = (ax_i < 2) ? b_xy_lo : roll_lo;
                    const double h_up = (ax_i < 2) ? b_xy_up : roll_up;
                    const double h_dn = (ax_i < 2) ? b_xy_dn : roll_dn;
                    const double mib =
                        (ax_i < 2) ? 600.0 : std::min(120.0, std::max(40.0, 0.06 * b_r_lo_raw));
                    double u_r = rcs_cmd[ai];
                    const double au_r = std::abs(u_r);
                    if (rcs_hi_bank_[ai]) {
                        if (au_r < h_dn) rcs_hi_bank_[ai] = false;
                    } else {
                        if (au_r > h_up) {
                            rcs_hi_bank_[ai] = true;
                        } else if (au_r > b_lo) {
                            u_r = (u_r >= 0.0) ? b_lo : -b_lo;
                        }
                    }
                    if (std::abs(u_r) < mib && !(has_jam && active_fin_slew)) {
                        const double acc =
                            clamp_val(rcs_sd_err_nm_[ai] + u_r, -1.5 * mib, 1.5 * mib);
                        if (std::abs(acc) >= mib) {
                            const double pulse = (acc >= 0.0) ? mib : -mib;
                            u_r = pulse;
                            rcs_sd_err_nm_[ai] = acc - pulse;
                        } else {
                            u_r = 0.0;
                            rcs_sd_err_nm_[ai] = 0.92 * acc;
                        }
                    } else {
                        rcs_sd_err_nm_[ai] *= 0.50;
                    }
                    if (ax_i == 2 && low_bank_roll_ok) {
                        u_r = clamp_val(u_r, -vac_roll_cap, vac_roll_cap);
                    }
                    rcs_cmd[ai] = clamp_val(u_r, -lims[ai], lims[ai]);
                }
            }

            const Vec3 tot_acc{
                (bg[0] + fin_tau_for_rcs[0] + diff_tau[0] + eff_tvc[0] + rcs_cmd[0]) / i_vec[0],
                (bg[1] + fin_tau_for_rcs[1] + diff_tau[1] + eff_tvc[1] + rcs_cmd[1]) / i_vec[1],
                (bg[2] + fin_tau_for_rcs[2] + diff_tau[2] + eff_tvc[2] + rcs_cmd[2]) / i_vec[2],
            };
            const double tot_acc_norm = norm3(tot_acc);
            if (tot_acc_norm > guard_rad_s2 && tot_acc_norm > 1e-12) {
                const double sc_a = guard_rad_s2 / tot_acc_norm;
                const int max_ax = (has_jam && std::abs(tot_acc[2]) <= guard_rad_s2) ? 2 : 3;
                for (int ax_i = 0; ax_i < max_ax; ++ax_i) {
                    if (hiq_ign_xy_mute && ax_i < 2 && rcs_cmd[ax_i] == 0.0) {
                        continue;
                    }
                    const double des_tot_i = tot_acc[ax_i] * sc_a * i_vec[ax_i];
                    const double rcs_s =
                        des_tot_i - (bg[ax_i] + fin_tau_for_rcs[ax_i] + diff_tau[ax_i] + eff_tvc[ax_i]);
                    rcs_cmd[ax_i] = clamp_val(rcs_s, -lims[ax_i], lims[ax_i]);
                }
            }
            const double b_lo_p = vehicle.eff_rcs_roll_low();
            const double v_tau_p = vehicle.eff_rcs_valve_tau();
            const double vac_roll_cap_end = b_lo_p - 20.0;
            const double vac_bg_lim_end = vehicle.use_v60_core_physics ? 5'000.0 : 1'700.0;
            if (inp.use_v65_allocator && (!vehicle.rcs_proportional_mode) &&
                ((!inp.allow_fin_allocation) || inp.dynamic_pressure_pa < 250.0) &&
                (inp.sizing_thrust_n <= 1.0 || inp.fin_extension < 0.05) &&
                (!has_jam) && std::abs(bg[2]) < vac_bg_lim_end) {
                rcs_cmd[2] = clamp_val(rcs_cmd[2], -vac_roll_cap_end, vac_roll_cap_end);
                // Exact PWM front-loaded pulse peak ripple guard in vacuum coast
                const double au_z = std::abs(rcs_cmd[2]);
                if (vehicle.use_v60_core_physics && au_z > 80.0 && au_z <= b_lo_p) {
                    const double e_per = 1.0 - std::exp(-0.020 / v_tau_p);
                    const double k_on_z = std::floor(clamp_val(au_z / b_lo_p, 0.0, 1.0) * 20.0 + 0.5);
                    const double peak_z =
                        b_lo_p * (1.0 - std::exp(-(0.001 * k_on_z) / v_tau_p)) / e_per;
                    const double sgn_z = (rcs_cmd[2] >= 0.0) ? 1.0 : -1.0;
                    double max_peak_z = 1e18;
                    if (std::abs(bg[2]) < 350.0) {
                        max_peak_z =
                            std::max(0.0, i_vec[2] * std::min(guard_rad_s2 * 1.18, deg2rad(4.35)) -
                                              std::abs(bg[2]));
                    } else if (au_z < (b_lo_p - 50.0) && (sgn_z * bg[2] < 0.0)) {
                        max_peak_z = 0.55 * std::abs(bg[2]) + i_vec[2] * deg2rad(4.20);
                    }
                    if (peak_z > max_peak_z && peak_z > 1e-6) {
                        const double f_lim_z =
                            clamp_val((max_peak_z / b_lo_p) * e_per, 0.0, 0.999999);
                        const double k_safe =
                            std::max(0.0, std::floor(-(1000.0 * v_tau_p) * std::log(1.0 - f_lim_z)));
                        const double u_safe = b_lo_p * (k_safe / 20.0);
                        if (au_z > u_safe) {
                            rcs_cmd[2] = sgn_z * u_safe;
                        }
                    }
                }
            }
        }

        const Vec3 alloc_tau = fin_tau + diff_tau + tvc_tau + rcs_cmd;
        return {{gim_y, gim_x}, rcs_cmd, fin_cmd, alloc_tau, has_diff_thr_7, diff_thr_7, diff_tau};
    }

private:
    static void solve_small_box_qp_stack(
        const double* H, const double* g, const double* lo, const double* hi, int m, double* out
    ) noexcept {
        if (m <= 0 || m > 4) return;
        auto eval_obj = [&](const double* u) noexcept -> double {
            double quad = 0.0;
            double lin = 0.0;
            for (int i = 0; i < m; ++i) {
                double hu = 0.0;
                for (int j = 0; j < m; ++j) hu += H[i * m + j] * u[j];
                quad += u[i] * hu;
                lin += g[i] * u[i];
            }
            return 0.5 * quad - lin;
        };

        double u_unc[4]{};
        if (gnc::solve_small_sys(H, g, m, u_unc)) {
            bool ok = true;
            for (int i = 0; i < m; ++i) {
                if (u_unc[i] < lo[i] - 1e-12 || u_unc[i] > hi[i] + 1e-12) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                for (int i = 0; i < m; ++i) out[i] = clamp_val(u_unc[i], lo[i], hi[i]);
                return;
            }
        }

        double best_u[4]{};
        for (int i = 0; i < m; ++i) best_u[i] = clamp_val(0.0, lo[i], hi[i]);
        double best_obj = eval_obj(best_u);

        int n_states = 1;
        for (int k = 0; k < m; ++k) n_states *= 3;

        for (int code = 0; code < n_states; ++code) {
            int c = code;
            double u_cand[4]{};
            int free_i[4]{};
            int fixed_i[4]{};
            int nf = 0, nx = 0;
            for (int k = 0; k < m; ++k) {
                const int st = c % 3;
                c /= 3;
                if (st == 0) {
                    free_i[nf++] = k;
                } else if (st == 1) {
                    u_cand[k] = lo[k];
                    fixed_i[nx++] = k;
                } else {
                    u_cand[k] = hi[k];
                    fixed_i[nx++] = k;
                }
            }
            if (nf > 0) {
                double h_ff[16]{};
                double rhs[4]{};
                for (int r = 0; r < nf; ++r) {
                    const int ri = free_i[r];
                    double val = g[ri];
                    for (int j = 0; j < nx; ++j) {
                        val -= H[ri * m + fixed_i[j]] * u_cand[fixed_i[j]];
                    }
                    rhs[r] = val;
                    for (int col = 0; col < nf; ++col) {
                        h_ff[r * nf + col] = H[ri * m + free_i[col]];
                    }
                }
                double u_ff[4]{};
                if (!gnc::solve_small_sys(h_ff, rhs, nf, u_ff)) continue;
                bool feas = true;
                for (int r = 0; r < nf; ++r) {
                    const int ri = free_i[r];
                    if (u_ff[r] < lo[ri] - 1e-10 || u_ff[r] > hi[ri] + 1e-10) {
                        feas = false;
                        break;
                    }
                    u_cand[ri] = clamp_val(u_ff[r], lo[ri], hi[ri]);
                }
                if (!feas) continue;
            }
            const double obj = eval_obj(u_cand);
            if (obj < best_obj) {
                best_obj = obj;
                for (int i = 0; i < m; ++i) best_u[i] = u_cand[i];
            }
        }
        for (int i = 0; i < m; ++i) out[i] = best_u[i];
    }
};

}  // namespace dm100::fsw
