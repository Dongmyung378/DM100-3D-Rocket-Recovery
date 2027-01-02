#pragma once

/// DM100-R v12.0 Clean-Sheet Modular GNC — Dual-Actuator CLF-CBF VerticalBrake & TouchdownSettle.
/// Combines smooth body-tilt horizontal braking (`vb_dir_xy`), proportional RCS lateral shear,
/// 8-tap FIR flex notch, ASDS deck-normal / deck-accel / foot-swing feedforward, and zero-hover
/// positive-TWR touchdown control. Zero legacy flags, zero heap.

#include <algorithm>
#include <cmath>

#include "dm100/fsw/v12_clean/v12_fdir_allocator.hpp"
#include "dm100/fsw/v12_clean/v12_types.hpp"

namespace dm100::fsw::v12 {

struct V12VbIn {
    double mass{20'000.0}, cg{10.0}, g_loc{9.80665}, h_foot{10.0}, v_td_tgt{0.52}, t_min{150'000.0}, t_max{300'000.0};
    double tilt_x{0.0}, tilt_y{0.0}, rate_tx{0.0}, rate_ty{0.0}, el_lb{15.0};
    Vec2 p_rel_xy{0.0, 0.0}, v_rel_xy{0.0, 0.0};
    double vz_rel{-5.0};
    Vec3 a_dist_obs{0.0, 0.0, 0.0}, n_d{0.0, 0.0, 1.0}, om_d_w{0.0, 0.0, 0.0}, om_w{0.0, 0.0, 0.0};
    Mat3 r_wb{};
};

struct V12VbOut {
    Vec3 f_req_w{0.0, 0.0, 200'000.0}, dir_des{0.0, 0.0, 1.0};
    Vec2 thrust_tilt_b{0.0, 0.0};
    Vec3 target_om_b{0.0, 0.0, 0.0};
    double rate_limit_deg_s{6.0}, fb_rate_limit_deg_s{0.0}, accel_limit_deg_s2{2.6}, accel_guard_deg_s2{4.5};
    double term_kp_w{0.0}, kp_xy_scale{1.0}, kd_xy_scale{1.0};
};

/// Compute complete dual-actuator VerticalBrake thrust, body-tilt target, RCS shear & rate limits.
[[nodiscard]] inline V12VbOut compute_vertical_brake_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est, const V12VbIn& in
) noexcept {
    auto& st = ctx.st;
    const double h = std::max(0.0, in.h_foot);
    const double vz_dn = std::max(0.0, -in.vz_rel);
    const double r_xy = std::hypot(in.p_rel_xy[0], in.p_rel_xy[1]);
    const double v_xy = std::hypot(in.v_rel_xy[0], in.v_rel_xy[1]);
    const double lever = std::max(in.cg - ctx.vehicle.nozzle_station_m, 1.0);
    const double a_min_net = in.t_min / in.mass - in.g_loc;
    const double a_max_net = std::max(2.5, in.t_max / in.mass - in.g_loc);
    const double a_vb_nom = clamp_val(a_min_net + 0.55, 1.45, 2.40);
    const double a_t_sm = clamp_val(a_vb_nom + in.g_loc - in.a_dist_obs[2], in.t_min / in.mass, in.t_max / in.mass);
    const double t_rem = 2.0 * h / std::max(vz_dn + in.v_td_tgt, 1.0);

    // 1. 8-tap (0.16 s @ 50 Hz) FIR Flex-1/Flex-2 notch on horizontal velocity
    st.vb_v_hist[st.vb_v_hist_idx] = in.v_rel_xy;
    st.vb_v_hist_idx = (st.vb_v_hist_idx + 1) % 8;
    if (st.vb_v_hist_cnt < 8) ++st.vb_v_hist_cnt;
    Vec2 v_xy_f{0.0, 0.0};
    for (std::size_t k = 0; k < st.vb_v_hist_cnt; ++k) {
        v_xy_f[0] += st.vb_v_hist[k][0];
        v_xy_f[1] += st.vb_v_hist[k][1];
    }
    v_xy_f = {v_xy_f[0] / static_cast<double>(st.vb_v_hist_cnt), v_xy_f[1] / static_cast<double>(st.vb_v_hist_cnt)};

    // 2. Stationary upwind body-tilt wind trim (tapered near ground so RCS+TVC shear carries 15.4 m/s!)
    const Vec2 a_wind_xy{clamp_val(in.a_dist_obs[0], -2.2, 2.2), clamp_val(in.a_dist_obs[1], -2.2, 2.2)};
    const double a_wnd_mag = std::hypot(a_wind_xy[0], a_wind_xy[1]);
    const Vec2 a_pred_xy{a_t_sm * in.tilt_x + a_wind_xy[0], a_t_sm * in.tilt_y + a_wind_xy[1]};
    const double wt_lim = deg2rad((st.asds_active ? 1.48 : 1.50) + (st.asds_active ? (2.55 * smoothstep((h - 2.4) / 3.4)) : (2.45 * smoothstep((h - 1.6) / 3.0))));
    const Vec2 raw_wt{
        clamp_val(-a_wind_xy[0] / std::max(a_t_sm, 5.0), -wt_lim, wt_lim),
        clamp_val(-a_wind_xy[1] / std::max(a_t_sm, 5.0), -wt_lim, wt_lim),
    };
    const double tau_wt = 0.45 + 0.40 * smoothstep((h - 2.0) / 4.0);
    const double a_wt = 1.0 - std::exp(-ctx.settings.control_dt_s / tau_wt);
    if ((est.time_s - st.lb_vb_start_s) < 1e-6) {
        st.vb_wind_trim_xy = raw_wt;
    } else {
        st.vb_wind_trim_xy[0] += a_wt * (raw_wt[0] - st.vb_wind_trim_xy[0]);
        st.vb_wind_trim_xy[1] += a_wt * (raw_wt[1] - st.vb_wind_trim_xy[1]);
    }
    // Suppress wind-trim if already moving upwind past pad (prevents upwind overshoot)
    double wt_taper = st.asds_active ? std::max(0.92, smoothstep((h - 12.0) / 10.0))
                                     : std::max(0.75 + 0.20 * smoothstep((r_xy - 0.85) / 0.65), smoothstep((h - 6.8) / 8.5));
    const double wt_dot_v = st.vb_wind_trim_xy[0] * in.v_rel_xy[0] + st.vb_wind_trim_xy[1] * in.v_rel_xy[1];
    const double p_dot_v = in.p_rel_xy[0] * in.v_rel_xy[0] + in.p_rel_xy[1] * in.v_rel_xy[1];
    if (wt_dot_v > 0.003 && v_xy > 0.30 && (p_dot_v > 0.05 || r_xy < 1.35)) {
        wt_taper *= 1.0 - 0.80 * smoothstep((v_xy - 0.30) / 0.35) * smoothstep((wt_dot_v - 0.003) / 0.015);
    }

    // 3. Body-tilt position & lead-velocity braking (`th_vb_mid` + `th_v_brake`)
    const double w_hi_v = smoothstep((v_xy - 1.0) / 0.70);
    const double tau_ps = (0.95 + 0.45 * w_hi_v) * smoothstep((h - 0.50) / 1.35) *
                          (1.0 - smoothstep((r_xy - 0.90) / 0.45) * (1.0 - w_hi_v));
    const double j_ps = 0.38 * tau_ps * tau_ps * a_t_sm * smoothstep((h - 0.50) / 1.25);
    const Vec2 v_stop{
        in.v_rel_xy[0] + tau_ps * a_pred_xy[0] + j_ps * in.rate_tx,
        in.v_rel_xy[1] + tau_ps * a_pred_xy[1] + j_ps * in.rate_ty,
    };
    const double k_vstop = st.asds_active ? (2.35 + 0.75 * smoothstep((v_xy - 1.3) / 1.0)) : 2.60;
    const Vec2 p_stop{in.p_rel_xy[0] + k_vstop * v_stop[0], in.p_rel_xy[1] + k_vstop * v_stop[1]};
    const double r_stop = std::hypot(p_stop[0], p_stop[1]);
    const double w_slow = 1.0 - smoothstep((v_xy - 0.46) / 0.24);
    const double h_mid = smoothstep((h - (2.6 - 1.6 * w_slow * smoothstep((r_xy - 1.45) / 0.45))) / 2.8);
    double vb_mid_env = h_mid * smoothstep((std::max({r_xy, 1.05 * r_stop, 3.2 * v_xy}) - 0.85) / 1.5) *
                        smoothstep((r_stop - (0.85 - 0.55 * smoothstep((v_xy - 0.25) / 0.25))) / 1.5);
    const double v_in_now = (r_xy > 0.25) ? (-(in.p_rel_xy[0] * in.v_rel_xy[0] + in.p_rel_xy[1] * in.v_rel_xy[1]) / r_xy) : 0.0;
    if ((in.p_rel_xy[0] * p_stop[0] + in.p_rel_xy[1] * p_stop[1]) > 0.0) {
        vb_mid_env *= (1.0 - smoothstep((v_in_now - 0.45) / 0.25) * (1.0 - smoothstep((h - 3.2) / 2.2)));
    }
    const double k_mid = 1.50 + 1.15 * smoothstep((r_xy - 1.25) / 1.35) + 3.0 * w_slow * smoothstep((r_xy - 1.45) / 0.50);
    Vec2 th_mid{-deg2rad(k_mid) * p_stop[0] * vb_mid_env, -deg2rad(k_mid) * p_stop[1] * vb_mid_env};
    const double mid_lim = deg2rad(2.4 + 1.4 * smoothstep((std::max(r_xy, r_stop) - 2.0) / 3.0) * smoothstep((h - 2.5) / 3.0) +
                                   2.2 * smoothstep((v_xy - 1.6) / 0.9) * smoothstep((h - 4.0) / 3.0));
    const double mn = std::hypot(th_mid[0], th_mid[1]);
    if (mn > mid_lim && mn > 1e-12) th_mid = {th_mid[0] * mid_lim / mn, th_mid[1] * mid_lim / mn};

    // Velocity-brake target (FIR-notched v_xy_f - safe padward closing speed + ASDS foot-swing FF + accel lead)
    Vec2 v_err = v_xy_f;
    Vec2 v_foot_ff{0.0, 0.0};
    if (st.asds_active && h < 7.5 && r_xy < 2.2) {
        const double t_rf = clamp_val(h / std::max(0.5 * (vz_dn + in.v_td_tgt), 0.50), 0.0, 3.0);
        const DeckPredictionCpp pr_td = predict_deck_at(ctx, est.time_s + t_rf);
        const double arm_ft = std::max(0.0, in.cg - ctx.vehicle.gear_foot_station_m);
        const double w_ff = (1.0 - smoothstep((h - 3.5) / 4.0)) * (1.0 - smoothstep((r_xy - 1.50) / 0.70));
        double vx_f = clamp_val(0.95 * arm_ft * pr_td.omega_world_rad_s[1], -0.42, 0.42);
        double vy_f = clamp_val(-0.95 * arm_ft * pr_td.omega_world_rad_s[0], -0.42, 0.42);
        if (a_wnd_mag > 0.35) {
            const double proj = (vx_f * a_wind_xy[0] + vy_f * a_wind_xy[1]) / a_wnd_mag;
            if (proj > 0.0) {
                const double wp = smoothstep((a_wnd_mag - 0.35) / 0.20);
                vx_f -= wp * proj * (a_wind_xy[0] / a_wnd_mag);
                vy_f -= wp * proj * (a_wind_xy[1] / a_wnd_mag);
            }
        }
        v_foot_ff = {w_ff * vx_f, w_ff * vy_f};
        v_err = {v_err[0] - v_foot_ff[0], v_err[1] - v_foot_ff[1]};
    }
    if (r_xy > 0.35 && h > 0.45) {
        const double v_stop_lim = std::min(0.65 * r_xy, std::sqrt(1.50 * std::max(r_xy - 0.25, 0.0)));
        const double a_in_pred = -(in.p_rel_xy[0] * a_pred_xy[0] + in.p_rel_xy[1] * a_pred_xy[1]) / r_xy;
        const double w_ov_in = smoothstep((v_in_now + 0.85 * std::max(0.0, a_in_pred) - 0.90 * v_stop_lim) / 0.45);
        double v_in_cap = std::min({v_stop_lim, 0.34 + 0.38 * std::max(t_rem - 0.70, 0.0), 1.45 + 1.15 * smoothstep((r_xy - 2.2) / 1.2) * smoothstep((h - 1.4) / 1.6)}) *
                          smoothstep((h - 0.45) / 1.2) * (1.0 - w_ov_in);
        if ((!st.asds_active) && h < 3.0 && r_xy < 1.95) {
            const double a_w_in = -(in.p_rel_xy[0] * a_wind_xy[0] + in.p_rel_xy[1] * a_wind_xy[1]) / r_xy;
            v_in_cap *= 1.0 - smoothstep((a_w_in - 0.22) / 0.20) * (1.0 - smoothstep((r_xy - 1.65) / 0.30)) * (1.0 - smoothstep((h - 1.6) / 1.4));
        }
        v_err[0] += (in.p_rel_xy[0] / r_xy) * v_in_cap;
        v_err[1] += (in.p_rel_xy[1] / r_xy) * v_in_cap;
    }
    const double tau_vbl = (1.15 + 0.35 * smoothstep((h - 2.8) / 3.2) + 0.30 * smoothstep((v_xy - 0.65) / 0.45)) *
                           (0.35 + 0.65 * smoothstep((h - 0.50) / 1.35));
    const double j_vbl = 0.68 * tau_vbl * tau_vbl * a_t_sm * smoothstep((h - 0.55) / 1.25);
    v_err[0] += tau_vbl * a_pred_xy[0] + j_vbl * in.rate_tx;
    v_err[1] += tau_vbl * a_pred_xy[1] + j_vbl * in.rate_ty;

    const double ve_n = std::hypot(v_err[0], v_err[1]);
    const double w_vb = smoothstep((ve_n - 0.10) / 0.18) * smoothstep((h - 0.10) / 1.0);
    const double w_vhi = smoothstep((ve_n - 0.20) / 0.24);
    const double k_vb_deg = 4.25 + 3.05 * w_vhi + 2.00 * smoothstep((ve_n - 0.35) / 0.22) * smoothstep((h - 0.15) / 0.55);
    Vec2 th_vbrk{-deg2rad(k_vb_deg) * v_err[0] * w_vb, -deg2rad(k_vb_deg) * v_err[1] * w_vb};
    const double w_vb_emg = st.asds_active ? smoothstep((v_xy - 4.5) / 1.5) : 0.0;
    const double vb_emg_deg = 4.5 * w_vb_emg * smoothstep((h - 1.0) / 1.2);
    const double vbrk_lim = deg2rad(2.85 + 2.35 * w_vhi + 0.85 * smoothstep((h - 2.5) / 4.0) +
                                    5.0 * smoothstep((v_xy - 1.6) / 1.1) * smoothstep((h - 1.8) / 1.4) + vb_emg_deg);
    const double vbn = std::hypot(th_vbrk[0], th_vbrk[1]);
    if (vbn > vbrk_lim && vbn > 1e-12) th_vbrk = {th_vbrk[0] * vbrk_lim / vbn, th_vbrk[1] * vbrk_lim / vbn};

    // 4. Assemble `vb_dir_xy` (+ ASDS exact deck-relative cap AFTER inertial clamp + RTLS final-meter upright cap!)
    Vec2 vb_dir_xy{
        st.vb_wind_trim_xy[0] * wt_taper + th_mid[0] + th_vbrk[0],
        st.vb_wind_trim_xy[1] * wt_taper + th_mid[1] + th_vbrk[1],
    };
    const double h_tilt_gate = smoothstep((h - 0.75) / 1.15);
    if (st.asds_active) {
        const Vec2 d_tilt_raw{std::atan2(in.n_d[0], std::max(in.n_d[2], 0.2)), std::atan2(in.n_d[1], std::max(in.n_d[2], 0.2))};
        double w_na = (1.0 - smoothstep((h - 2.6) / 3.2)) * (1.0 - 0.55 * smoothstep((v_xy - 0.75) / 0.55) * h_tilt_gate);
        if (h > 1.2 && v_xy > 0.20 && a_wnd_mag > 0.35 && (d_tilt_raw[0] * a_wind_xy[0] + d_tilt_raw[1] * a_wind_xy[1]) > 0.002) {
            w_na *= 1.0 - 0.65 * smoothstep((v_xy - 0.20) / 0.16) * smoothstep((a_wnd_mag - 0.35) / 0.25) * smoothstep((h - 1.2) / 1.2);
        }
        const DeckPredictionCpp p0_d = predict_deck_at(ctx, est.time_s), p1_d = predict_deck_at(ctx, est.time_s + 0.30);
        const double w_da = std::max(smoothstep((h - 0.50) / 1.20), smoothstep((h - 0.05) / 0.40) * smoothstep((v_xy - 0.16) / 0.14)) *
                            (1.0 - smoothstep((h - 5.5) / 2.5));
        const double da_lim = deg2rad(1.10 + 0.65 * smoothstep((v_xy - 0.16) / 0.14));
        const Vec2 th_da{
            clamp_val(0.85 * ((p1_d.vel_enu_m_s[0] - p0_d.vel_enu_m_s[0]) / 0.30) / std::max(a_t_sm, 5.0), -da_lim, da_lim) * w_da,
            clamp_val(0.85 * ((p1_d.vel_enu_m_s[1] - p0_d.vel_enu_m_s[1]) / 0.30) / std::max(a_t_sm, 5.0), -da_lim, da_lim) * w_da,
        };
        vb_dir_xy[0] += d_tilt_raw[0] * w_na + th_da[0];
        vb_dir_xy[1] += d_tilt_raw[1] * w_na + th_da[1];
        // Enforce deck-relative touchdown tilt cap STRICTLY LAST (never pull away from deck normal!)
        const Vec2 rel_d{vb_dir_xy[0] - d_tilt_raw[0], vb_dir_xy[1] - d_tilt_raw[1]};
        const double rc_td = 1.30 + 0.36 * std::max(smoothstep((a_wnd_mag - 0.48) / 0.24), smoothstep((v_xy - 0.22) / 0.24));
        const double rel_cap = deg2rad(rc_td + (4.40 - rc_td) * smoothstep((h - 2.15) / 2.65) +
                                       1.20 * smoothstep((r_xy - 1.85) / 0.70) * h_tilt_gate +
                                       4.80 * smoothstep((v_xy - 1.50) / 1.00) * smoothstep((h - 1.80) / 1.40) + vb_emg_deg);
        const double rn = std::hypot(rel_d[0], rel_d[1]);
        if (rn > rel_cap && rn > 1e-12) vb_dir_xy = {d_tilt_raw[0] + rel_d[0] * rel_cap / rn, d_tilt_raw[1] + rel_d[1] * rel_cap / rn};
        const double abs_cap = deg2rad(4.60 + 4.50 * smoothstep((h - 2.0) / 2.0) + vb_emg_deg);
        const double abn = std::hypot(vb_dir_xy[0], vb_dir_xy[1]);
        if (abn > abs_cap && abn > 1e-12) vb_dir_xy = {vb_dir_xy[0] * abs_cap / abn, vb_dir_xy[1] * abs_cap / abn};
    } else {
        // v12.4 RTLS crisp upright funnel: starts tightening at h=2.15m -> smooth unwind before h=1m
        const double h_r_gate = smoothstep((h - 2.15) / 1.55);
        const double vb_cap_deg =
            (1.36 + 0.50 * smoothstep((a_wnd_mag - 0.48) / 0.26)) +
            2.10 * smoothstep((h - 2.25) / 1.90) +
            (1.50 * smoothstep((v_xy - 0.25) / 0.25) + 1.85 * smoothstep((r_xy - 1.75) / 0.70)) * h_r_gate +
            4.50 * smoothstep((v_xy - 1.35) / 0.90) * smoothstep((h - 2.45) / 1.55);
        const double vbc_r = deg2rad(vb_cap_deg), vbd_n = std::hypot(vb_dir_xy[0], vb_dir_xy[1]);
        if (vbd_n > vbc_r && vbd_n > 1e-12) vb_dir_xy = {vb_dir_xy[0] * vbc_r / vbd_n, vb_dir_xy[1] * vbc_r / vbd_n};
    }

    // 5. Monotonic Zero-Hover Vertical Control + Gale Commit-to-Touchdown + Gentle vh Modulation
    const double h_fl = st.asds_active ? h : std::max(0.0, h - 0.34);
    const double v_vb_ref = std::sqrt(in.v_td_tgt * in.v_td_tgt + 2.0 * a_vb_nom * h_fl);
    const double a_vb_ff = st.asds_active ? a_vb_nom : (a_vb_nom * smoothstep(h_fl / 0.20));
    const double a_vb_req = std::max(a_vb_ff, (vz_dn * vz_dn - in.v_td_tgt * in.v_td_tgt) / (2.0 * std::max(h_fl, 0.25)));
    double az_net = clamp_val(a_vb_req + 2.2 * (vz_dn - v_vb_ref), std::max(-3.0, a_min_net), a_max_net);
    double vz_floor = std::max(0.85 * in.v_td_tgt, 0.42);

    const Vec3 zb_now{in.r_wb[2], in.r_wb[5], in.r_wb[8]};
    const double rel_tl_deg = rad2deg(std::acos(clamp_val(v3_dot(zb_now, in.n_d), -1.0, 1.0)));
    const double om_err_deg = rad2deg(std::hypot(in.om_w[0] - in.om_d_w[0], in.om_w[1] - in.om_d_w[1]));
    if ((!st.vb_td_committed) && a_wnd_mag > 0.76 && om_err_deg < 0.45 && h > 0.55 && h < 1.35 && r_xy < 1.35 &&
        rel_tl_deg < 2.25 && (v_xy < 0.22 || (v_xy > 0.24 && (in.v_rel_xy[0] * a_pred_xy[0] + in.v_rel_xy[1] * a_pred_xy[1]) > 0.06))) {
        st.vb_td_committed = true;
    } else if (st.vb_td_committed && ((h >= 0.85 && (r_xy > 1.55 || v_xy > 0.45)) || (h >= 0.55 && om_err_deg > 0.65))) {
        st.vb_td_committed = false;
    }
    if (st.vb_td_committed) {
        const double vz_cm = 0.72 + 0.20 * smoothstep((a_wnd_mag - 0.76) / 0.25);
        vz_floor = std::max(vz_floor, vz_cm - 0.14);
        az_net = std::min(az_net, clamp_val(2.8 * (-vz_cm - in.vz_rel), std::max(-3.0, a_min_net), a_max_net));
    } else if (h > 0.20 && h < 3.8 && est.main_propellant_kg > 1'500.0 && in.el_lb < (st.asds_active ? 32.5 : 28.0)) {
        // Zero-hover descent modulation (keeps vz <= -1.30 m/s for h >= 1.40 m -> 0 hover_duration_s!)
        const double w_need = std::max(smoothstep((v_xy - 0.34) / 0.16), smoothstep((r_xy - 1.65) / 0.35) * (1.0 - smoothstep((p_dot_v - 0.05) / 0.20)));
        const double w_mod = w_need * (1.0 - smoothstep((h - 2.4) / 1.4));
        if (w_mod > 1e-4) {
            const double vz_tgt_m = -0.44 - 0.86 * smoothstep((h - 1.05) / 0.35);
            const double az_m = clamp_val(2.8 * (vz_tgt_m - in.vz_rel), std::max(-3.0, a_min_net), a_max_net);
            az_net = (1.0 - w_mod) * az_net + w_mod * az_m;
        }
    }
    if (vz_dn <= vz_floor) az_net = std::min(0.0, a_min_net);
    const double fz_req = std::max(in.t_min * 0.90, in.mass * (az_net + in.g_loc - in.a_dist_obs[2]));

    // 6. Proportional RCS Lateral Shear (carries 15.4 m/s crosswind at <2 deg tilt + frees unwind if rel_tl > 2.25!)
    const double ax_rcs = 0.90 * ctx.vehicle.eff_rcs_xy_max() / std::max(lever * in.mass, 1.0);
    const double v_gnd = 0.06 + 0.45 * ax_rcs * std::max(t_rem - 0.50, 0.0);
    const double v_dk = 0.06 + 3.4 * smoothstep((h - 1.5) / 2.2);
    double closing = std::min({0.84 * r_xy, std::sqrt(2.0 * 0.68 * ax_rcs * r_xy), v_gnd, v_dk});
    if (r_xy > 1.25 && h > 0.12) {
        const double v_ndg = std::min(0.88 * r_xy, 0.42 + 1.65 * smoothstep((h - 0.40) / 1.8) * smoothstep((r_xy - 1.45) / 1.35)) *
                             smoothstep((r_xy - 1.25) / 0.40) * smoothstep((h - 0.12) / 0.28);
        closing = std::max(closing, v_ndg);
    }
    Vec2 des_v = (r_xy > 1e-4) ? Vec2{-in.p_rel_xy[0] * (closing / r_xy), -in.p_rel_xy[1] * (closing / r_xy)} : Vec2{0.0, 0.0};
    des_v = {des_v[0] + v_foot_ff[0], des_v[1] + v_foot_ff[1]};
    const double k_rcs = 4.8 + 2.4 * smoothstep((v_xy - 0.16) / 0.20) * (1.0 - smoothstep((h - 3.4) / 1.5)) +
                         ((!st.asds_active) ? (1.2 * smoothstep((r_xy - 1.40) / 0.80)) : 0.0);
    Vec2 a_xy_rcs{k_rcs * (des_v[0] - v_xy_f[0]), k_rcs * (des_v[1] - v_xy_f[1])};
    const double arn = std::hypot(a_xy_rcs[0], a_xy_rcs[1]);
    const double ar_cap = 3.8 + 1.6 * smoothstep((v_xy - 0.25) / 0.25);
    if (arn > ar_cap && arn > 1e-6) a_xy_rcs = {a_xy_rcs[0] * ar_cap / arn, a_xy_rcs[1] * ar_cap / arn};
    const Vec2 f_xy_des{in.mass * (a_xy_rcs[0] - in.a_dist_obs[0]), in.mass * (a_xy_rcs[1] - in.a_dist_obs[1])};

    const double tl_err_deg = rad2deg(std::hypot(vb_dir_xy[0] - in.tilt_x, vb_dir_xy[1] - in.tilt_y));
    const double vb_ramp = smoothstep((est.time_s - st.lb_vb_start_s) / 0.35);
    const double w_v_need = std::max({smoothstep((v_xy - 0.14) / 0.16), smoothstep((r_xy - 1.30) / 0.40), smoothstep((a_wnd_mag - 0.45) / 0.25)});
    const double w_tl_free = smoothstep((rel_tl_deg - (st.asds_active ? 2.05 : 2.00)) / 0.55) *
                             (1.0 - smoothstep((h - (st.asds_active ? 1.65 : 1.40)) / 1.00)) *
                             (1.0 - smoothstep((v_xy - 0.55) / 0.30));
    double lat_frac = (0.82 + 0.08 * w_v_need) * (1.0 - smoothstep((rel_tl_deg - 3.4) / 1.4)) * (1.0 - 0.55 * w_tl_free);
    lat_frac *= 1.0 - 0.42 * (1.0 - 0.68 * w_v_need) * smoothstep((tl_err_deg - 1.15) / 0.90) * smoothstep((h - 0.45) / 0.65);
    if (h < 1.5) {
        lat_frac *= 1.0 - 0.45 * smoothstep((om_err_deg - 0.24) / 0.16) * (1.0 - smoothstep((h - 0.55) / 0.95)) * (1.0 - w_v_need);
    }
    const double f_lat_max = lat_frac * vb_ramp * ctx.vehicle.eff_rcs_xy_max() / lever;
    const Vec2 f_center{fz_req * std::sin(in.tilt_x), fz_req * std::sin(in.tilt_y)};
    Vec2 df{f_xy_des[0] - f_center[0], f_xy_des[1] - f_center[1]};
    const double dfn = std::hypot(df[0], df[1]);
    if (dfn > f_lat_max && dfn > 1e-6) df = {df[0] * f_lat_max / dfn, df[1] * f_lat_max / dfn};
    const Vec3 f_req_w{f_center[0] + df[0], f_center[1] + df[1], fz_req};
    const Vec3 f_req_b = m3_tmul_v3(in.r_wb, f_req_w);
    const double f_mag = std::max(norm3(f_req_b), 1.0);

    // 7. Upright-gated rate/accel shaping -> crisp tilt < 2.0 deg & cr < 0.25 deg/s!
    V12VbOut out{};
    out.f_req_w = f_req_w;
    out.dir_des = {vb_dir_xy[0], vb_dir_xy[1], 1.0};
    out.dir_des = out.dir_des * (1.0 / std::max(norm3(out.dir_des), 1e-9));
    out.thrust_tilt_b = {
        std::asin(clamp_val(f_req_b[0] / f_mag, -0.45, 0.45)),
        std::asin(clamp_val(f_req_b[1] / f_mag, -0.45, 0.45)),
    };
    const double w_asds_cr = st.asds_active ? ((1.0 - smoothstep((h / std::max(vz_dn, 0.42) - 0.28) / 0.24)) * smoothstep((om_err_deg - 0.48) / 0.24)) : 0.0;
    if (st.asds_active) {
        Vec3 om_d_tgt = in.om_d_w;
        if (w_asds_cr > 1e-3) {
            const Vec3 om_a = predict_deck_at(ctx, est.time_s + 0.30).omega_world_rad_s, om_b = predict_deck_at(ctx, est.time_s + 0.52).omega_world_rad_s;
            const double lag_dot = (in.om_d_w[0] - in.om_w[0]) * (om_b[0] - om_a[0]) + (in.om_d_w[1] - in.om_w[1]) * (om_b[1] - om_a[1]);
            if (lag_dot > 0.0) for (std::size_t i = 0; i < 3; ++i) om_d_tgt[i] += w_asds_cr * (om_b[i] - om_a[i]);
        }
        out.target_om_b = m3_tmul_v3(in.r_wb, om_d_tgt);
        out.target_om_b[2] = 0.0;
    }
    const double w_hi_tl = smoothstep((rel_tl_deg - 3.7) / 1.4) * smoothstep((h - 0.72) / 1.20);
    const double w_urg = smoothstep((h - 1.0) / 1.5) * std::max(smoothstep((tl_err_deg - 2.0) / 1.6), smoothstep((v_xy - 1.55) / 0.85));
    const double h_clr = st.asds_active ? h : std::max(0.0, h - 5.3 * std::sin(deg2rad(rel_tl_deg)));
    const double rl_up = st.asds_active ? (2.8 + 3.2 * smoothstep((h - 2.0) / 4.5)) : (0.20 + 5.80 * smoothstep((h_clr - 0.65) / 3.10));
    const double h_unw_gate = st.asds_active ? smoothstep((h - 0.58) / 0.65) : smoothstep((h_clr - 0.34) / 0.52);
    const double unw_gain = st.asds_active ? 2.40 : (1.20 + 1.20 * smoothstep((h_clr - 0.50) / 0.55));
    const double rtls_tl_rescue = (!st.asds_active) ? (0.95 * smoothstep((rel_tl_deg - 2.55) / 0.45) * smoothstep((h_clr - 0.10) / 0.28) * (1.0 - smoothstep((h_clr - 0.40) / 0.45)) * (1.0 - smoothstep((v_xy - 0.55) / 0.30))) : 0.0;
    out.fb_rate_limit_deg_s =
        0.05 + 5.15 * smoothstep((h - 1.10) / 3.40) +
        0.22 * smoothstep((v_xy - 0.16) / 0.18) * smoothstep((h - 0.25) / 0.50) +
        unw_gain * smoothstep((rel_tl_deg - 2.35) / 0.60) * h_unw_gate + rtls_tl_rescue +
        1.40 * smoothstep((tl_err_deg - 0.90) / 0.70) * smoothstep((v_xy - 0.22) / 0.16) * smoothstep((h - 0.45) / 0.55) +
        3.80 * w_hi_tl;
    out.rate_limit_deg_s = rl_up + (9.0 - rl_up) * w_hi_tl + 3.0 * w_vb_emg;
    if (!st.asds_active) out.rate_limit_deg_s = std::max(out.rate_limit_deg_s, out.fb_rate_limit_deg_s);
    const double cr_kd = st.asds_active ? (0.55 * w_asds_cr * (1.0 - w_hi_tl))
                                        : (0.45 * (1.0 - smoothstep((h_clr - 0.25) / 0.60)) * (1.0 - w_hi_tl));
    const double cr_acc = st.asds_active ? (1.60 * w_asds_cr)
                                         : (1.20 * smoothstep((om_err_deg - 0.40) / 0.55) * (1.0 - smoothstep((h_clr - 0.40) / 0.55)));
    out.kd_xy_scale = 1.0 + 0.35 * (1.0 - smoothstep((h - 0.60) / 0.80)) * (1.0 - w_hi_tl) + cr_kd;
    out.accel_limit_deg_s2 = 2.20 + 0.50 * vb_ramp + 1.80 * w_urg + 1.80 * smoothstep((rel_tl_deg - 2.40) / 1.00) + cr_acc;
    out.accel_guard_deg_s2 = out.accel_limit_deg_s2 + 1.2;
    out.term_kp_w = std::max({
        smoothstep((rel_tl_deg - 2.35) / 0.65),
        0.75 * smoothstep((tl_err_deg - 1.6) / 1.2) * smoothstep((h - 0.70) / 0.60),
        w_hi_tl,
    });
    return out;
}

/// Phase 8: Post-Touchdown Active Standing Stabilization (5.2 s RCS wind & wave damping).
[[nodiscard]] inline abi::ActuatorCommand3DCpp step_touchdown_settle_v12(
    const V12Context& ctx, const abi::EstimatedState3DCpp& est
) noexcept {
    auto& st = ctx.st;
    st.phase = abi::PhaseId::TouchdownSettle;
    if (!st.has_td_start) { st.has_td_start = true; st.td_start_s = est.time_s; }
    const double dt_td = est.time_s - st.td_start_s;
    Vec3 td_rcs{0.0, 0.0, 0.0};
    if (dt_td <= 5.20 && est.rcs_propellant_kg > 0.0) {
        const double fade = 1.0 - smoothstep((dt_td - 5.05) / 0.15);
        double om_x = est.omega_body_rad_s[0], om_y = est.omega_body_rad_s[1], err_x = 0.0, err_y = 0.0;
        const Mat3 r_wb = coords::quat_to_rotmat(est.quat_wxyz);
        if (st.asds_active) {
            const DeckPredictionCpp dk = predict_deck_at(ctx, est.time_s);
            const Vec3 om_dk_b = m3_tmul_v3(r_wb, dk.omega_world_rad_s);
            om_x -= om_dk_b[0]; om_y -= om_dk_b[1];
            const Vec4 q_dk = coords::pointing_dir_to_quat_wxyz(dk.normal_enu);
            Vec4 dq = coords::quat_multiply_wxyz(coords::quat_conjugate_wxyz(est.quat_wxyz), q_dk);
            if (dq[0] < 0.0) dq = {-dq[0], -dq[1], -dq[2], -dq[3]};
            err_x = 2.0 * dq[1]; err_y = 2.0 * dq[2];
        } else { err_x = -r_wb[7]; err_y = r_wb[6]; }
        const double lim = ctx.vehicle.eff_rcs_xy_max() * fade;
        td_rcs = {clamp_val((-1'800'000.0 * om_x + 520'000.0 * err_x) * fade, -lim, lim),
                  clamp_val((-1'800'000.0 * om_y + 520'000.0 * err_y) * fade, -lim, lim), 0.0};
    }

    abi::ActuatorCommand3DCpp cmd{};
    cmd.rcs_torque_nm = td_rcs; cmd.deploy_fins = cmd.deploy_gear = true;
    cmd.phase = abi::PhaseId::TouchdownSettle; cmd.mission_mode = st.fdir.mission_mode; cmd.fdir_state = current_fdir_state_id(st.fdir);
    return cmd;
}

}  // namespace dm100::fsw::v12
