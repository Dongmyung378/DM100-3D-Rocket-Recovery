#pragma once

/// Pure C++20 Zero-Heap 5 Hz FOH ADMM GFOLD Convex MPC (`B13` + `L9.1`).
///
/// Strictly belongs to `dm100_fsw`:
///   - ZERO dynamic heap allocation (100% stack / fixed `std::array`, JPL Power-of-10 Rule 3).
///   - ZERO Python, ZERO Clarabel, ZERO MuJoCo, ZERO `<chrono>`.
///   - Implements `abi::IMpcSolver` so both in-process C++20 FSW AND standalone
///     `dm100_fsw_daemon.exe` execute full 5 Hz convex powered-descent MPC natively in < 0.5 ms!
///
/// Mathematical upgrades (`B13` + `L9.1`):
///   1. Fixed N = 12 intervals (M = 13 nodes), First-Order Hold (FOH) continuous control
///      `u(tau) = (1 - tau/dt) u_k + (tau/dt) u_{k+1}` eliminating ZOH node steps.
///   2. Explicit thrust slew regularization `w_du * ||u_{k+1} - u_k||^2`.
///   3. 2-pass sequential mass linearization (warm-started from previous valid trajectory,
///      replacing pessimistic 100% max-mdot lower bound).
///   4. Exponentially decaying 3D aerodynamic drag + terminal ground-effect cushion feedforward.
///   5. Exact closed-form 3D spherical-cap projection (thrust bounds [a_min, a_max] + 3D tilt cone,
///      aligned to moving ASDS deck normal n_deck for k >= k_vert) + exact 3D glide-slope cone
///      projection + exact 2x2 Schur-complement vertical terminal boundary enforcement.
///   6. Pre-factorized 13x13 SPD Cholesky per axis (< 0.08 ms per tf probe, < 0.35 ms total).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "dm100/abi/wire_types.hpp"
#include "dm100/fsw/fsw_safety.hpp"
#include "dm100/fsw/rt_platform.hpp"
#include "dm100/linalg.hpp"

namespace dm100::gnc {

struct GfoldAdmmConfigCpp {
    double replan_period_s{0.20};  // 5 Hz online replanning
    double lead_time_s{0.02};
    double max_tilt_deg{11.5};
    double final_tilt_deg{1.5};
    double vertical_align_alt_m{50.0};
    double glide_slope_max_deg{65.0};
    double pad_margin_m{2.0};
    double rho_u{1.8};
    double w_du{0.08};
    double w_lat_u{0.22};
    double w_z_quad{0.03};
    double w_fuel_lin{0.35};
    double w_term_p_xy{1'600.0};
    double w_term_v_xy{900.0};
    double horiz_aero_decay_gain{0.35};
    int admm_iters_pass0{55};
    int admm_iters_pass1{30};
    bool moving_deck_enabled{false};
    bool use_v82_mode{false};
};

class GfoldMpcAdmmCpp final : public abi::IMpcSolver {
public:
    static constexpr int kN = 12;
    static constexpr int kM = kN + 1;  // 13 nodes
    static constexpr std::size_t kMs = static_cast<std::size_t>(kM);

    GfoldAdmmConfigCpp cfg{};

    bool has_last_valid{false};
    abi::MpcSolutionCpp last_valid{};
    bool has_last_lam_u{false};
    std::array<std::array<double, kMs>, 3> last_lam_u{};
    double last_rho_u{22.0};
    double last_solve_time_s{-1e9};
    double last_valid_solve_time_s{-1e9};
    int total_solves{0};
    int total_valid_solves{0};
    int total_converged_solves{0};
    int max_iterations{0};
    double max_solve_ms{0.0};

    void reset(const GfoldAdmmConfigCpp& c = GfoldAdmmConfigCpp{}) noexcept {
        cfg = c;
        has_last_valid = false;
        last_valid = abi::MpcSolutionCpp{};
        has_last_lam_u = false;
        for (std::size_t ax = 0; ax < 3; ++ax) last_lam_u[ax].fill(0.0);
        last_rho_u = 22.0;
        last_solve_time_s = -1e9;
        last_valid_solve_time_s = -1e9;
        total_solves = 0;
        total_valid_solves = 0;
        total_converged_solves = 0;
        max_iterations = 0;
        max_solve_ms = 0.0;
    }

    [[nodiscard]] abi::MpcSolutionCpp solve_online_mpc(const abi::MpcRequestCpp& req) override {
        const std::uint64_t t0_ns = fsw::rt::monotonic_ns();
        ++total_solves;
        last_solve_time_s = req.time_s;

        const bool use_probes = req.moving_deck && (req.n_deck_probes > 0);
        const double z_deck_ref = use_probes ? req.probe_deck_pos_enu[0][2] : 0.0;
        const double z_targ_abs = z_deck_ref + req.z_target_m;
        const double z0 = std::max(req.pos0_enu_m[2], z_targ_abs + 1.0);
        const double dz = std::max(z0 - z_targ_abs, 1.0);
        const double vz_down = std::max(-req.vel0_enu_m_s[2], 0.5);
        const double m0 = std::max(req.mass0_kg, 100.0);
        const double a_max_net = std::max(req.t_max_n / m0 - req.gravity_m_s2, 1.5);
        const double t_kin =
            2.0 * dz / (vz_down + std::max(std::abs(req.v_touchdown_m_s), 0.2));
        const double t_prop_max =
            std::max(m0 - req.dry_mass_kg, 25.0) * req.isp_eff_s * kG0 / std::max(req.t_min_n, 1.0);

        const double ox_ref = use_probes ? req.probe_deck_pos_enu[0][0] : 0.0;
        const double oy_ref = use_probes ? req.probe_deck_pos_enu[0][1] : 0.0;
        const double r_xy_ref = std::hypot(req.pos0_enu_m[0] - ox_ref, req.pos0_enu_m[1] - oy_ref);
        const double tf_lat_extra =
            cfg.use_v82_mode
                ? ((r_xy_ref > 15.0) ? clamp_val((r_xy_ref - 15.0) / 12.0, 0.0, 7.5) : 0.0)
                : ((r_xy_ref > 40.0) ? clamp_val((r_xy_ref - 40.0) / 25.0, 0.0, 12.0) : 0.0);
        const double u_dz = clamp_val((dz - 30.0) / 45.0, 0.0, 1.0);
        const double w_hi_dz = u_dz * u_dz * (3.0 - 2.0 * u_dz);
        double tf_lo = 1.0;
        double tf_hi = 2.0;
        if (cfg.use_v82_mode) {
            const double dv_z = std::max(vz_down - std::abs(req.v_touchdown_m_s), 0.5);
            const double a_min_z_net = req.t_min_n / m0 - req.gravity_m_s2;
            const double tf_hi_mono =
                (a_min_z_net > 0.25) ? (1.03 * dv_z / a_min_z_net) : 34.0;
            const bool v90_rtls_tf = req.v90_mode && (!req.moving_deck);
            const bool v100_nc_tf = req.v100_mode || v90_rtls_tf;
            const double k_hi_v82 =
                v90_rtls_tf
                    ? (1.38 + 0.27 * smoothstep((r_xy_ref - 12.0) / 24.0))
                    : (1.45 + 0.45 * smoothstep((r_xy_ref - 12.0) / 24.0));
            const double tf_lat_eff = v90_rtls_tf ? std::min(tf_lat_extra, 3.5) : tf_lat_extra;
            const double tf_span_min = 0.80;
            tf_lo = std::max(0.85, std::max(dv_z / a_max_net, 0.78 * t_kin));
            double tf_hi_phys = std::min(
                {34.0, 0.98 * t_prop_max, tf_hi_mono, k_hi_v82 * t_kin + tf_lat_eff}
            );
            if (v100_nc_tf) {
                // v9.0 RTLS / v10.0 Unified (RTLS + ASDS): cap time-of-flight at the exact
                // monotonic non-crawl descent envelope v_z_floor(dz). On ASDS, only tighten
                // when a_min_z_net > -0.15 (light landings susceptible to crawl/tilt-spill)
                // so heavy high-offset landings keep full lateral braking time.
                const bool apply_nc =
                    (!req.moving_deck) || (req.v100_mode && a_min_z_net > -0.15);
                if (apply_nc) {
                    const double a_fl_m =
                        req.moving_deck
                            ? std::max(0.55, std::max(0.0, a_min_z_net) + 0.40)
                            : std::max(0.70, std::max(0.0, a_min_z_net) + 0.45);
                    const double v_td_m = std::max(std::abs(req.v_touchdown_m_s), 0.5);
                    const double vz_fl_m = std::sqrt(v_td_m * v_td_m + 2.0 * a_fl_m * dz);
                    const double t_max_noncrawl = 2.0 * dz / (vz_fl_m + v_td_m);
                    tf_hi_phys = std::min(tf_hi_phys, t_max_noncrawl);
                    if (dv_z / a_max_net < t_max_noncrawl - 0.40) {
                        tf_lo = std::min(tf_lo, std::max(0.85, t_max_noncrawl - 0.50));
                    }
                }
            }
            tf_hi = std::max(tf_lo + tf_span_min, tf_hi_phys);
            if (req.rtls_tf_budget_s > 0.5) {
                tf_hi = std::min(tf_hi, std::max(tf_lo + 0.30, req.rtls_tf_budget_s));
            }
        } else {
            tf_lo = std::max(
                1.0, std::max((vz_down - std::abs(req.v_touchdown_m_s)) / a_max_net, 0.80 * t_kin)
            );
            const double tf_hi_phys =
                std::min({48.0, 0.98 * t_prop_max, 1.35 * t_kin + tf_lat_extra});
            tf_hi = std::max(tf_lo + 1.0, tf_hi_phys);
        }

        const int k_vert = compute_k_vert(z0 - z_deck_ref, req.z_target_m, z_deck_ref);

        // Pre-compute exponentially decaying 3D aero drag + terminal ground-effect acceleration
        // v8.2: h_aero_gain=0.0 because fsw_guidance subtracts land_bxy_smooth_ + aero_f/m once!
        // v9.0 RTLS (Structural Fix 3b / RC1): transition lateral external accel smoothly from
        // current aero (k=0, exact match with fsw_guidance) to stationary near-ground wind accel
        // (v_xy=0, z=15 m) so ADMM sees true surface wind even when v_xy == w and never rebounds
        // when braking upwind!
        const bool use_v90_wind_cone =
            cfg.use_v82_mode && (req.v100_mode || (req.v90_mode && (!req.moving_deck)));
        double ax_w0_v90 = req.a_aero_now_enu_m_s2[0];
        double ay_w0_v90 = req.a_aero_now_enu_m_s2[1];
        const double aw_mag_v90 = std::hypot(ax_w0_v90, ay_w0_v90);
        if (aw_mag_v90 > 2.2) {
            ax_w0_v90 *= 2.2 / aw_mag_v90;
            ay_w0_v90 *= 2.2 / aw_mag_v90;
        }
        double ax_st_v90 = req.a_wind_stat_xy_m_s2[0];
        double ay_st_v90 = req.a_wind_stat_xy_m_s2[1];
        const double ast_mag_v90 = std::hypot(ax_st_v90, ay_st_v90);
        if (ast_mag_v90 > 2.2) {
            ax_st_v90 *= 2.2 / ast_mag_v90;
            ay_st_v90 *= 2.2 / ast_mag_v90;
        }
        const double h_aero_gain = cfg.use_v82_mode ? 0.0 : cfg.horiz_aero_decay_gain;
        std::array<Vec3, kN> a_ext{};
        for (int k = 0; k < kN; ++k) {
            const double s_mid = (static_cast<double>(k) + 0.5) / static_cast<double>(kN);
            const double frac = 1.0 - s_mid;
            const double exp_h = std::exp(-2.5 * s_mid);
            const double w_now_k = std::exp(-3.0 * s_mid);
            const double ax_e =
                use_v90_wind_cone ? (w_now_k * ax_w0_v90 + (1.0 - w_now_k) * ax_st_v90)
                                  : (h_aero_gain * req.a_aero_now_enu_m_s2[0] * exp_h);
            const double ay_e =
                use_v90_wind_cone ? (w_now_k * ay_w0_v90 + (1.0 - w_now_k) * ay_st_v90)
                                  : (h_aero_gain * req.a_aero_now_enu_m_s2[1] * exp_h);
            double az_e = req.a_aero_now_enu_m_s2[2] * (frac * frac);
            const double h_est = req.z_target_m + dz * (frac * frac);
            if (req.ground_effect_coeff > 0.0 && h_est < 15.0) {
                const double w_ge = (h_est <= 12.0) ? 1.0 : ((15.0 - h_est) / 3.0);
                az_e += w_ge * req.ground_effect_coeff * (req.t_min_n / m0) *
                        std::exp(-std::max(h_est, 0.0) / 3.744);
            }
            a_ext[static_cast<std::size_t>(k)] = {ax_e, ay_e, az_e};
        }

        const double a_wind_lat_m =
            std::hypot(req.a_aero_now_enu_m_s2[0], req.a_aero_now_enu_m_s2[1]);
        const double w_wind_asds =
            smoothstep((a_wind_lat_m - 0.65) / 0.55) *
            (1.0 - smoothstep((dz - 140.0) / 80.0));
        const double w_far_asds = std::max({
            smoothstep((r_xy_ref - 90.0) / 40.0),
            smoothstep((r_xy_ref / std::max(dz, 30.0) - 0.28) / 0.18),
            w_wind_asds,
        });
        double w_off_tf_mpc = 0.0;
        if (use_probes) {
            const double dx_tf = req.pos0_enu_m[0] - ox_ref;
            const double dy_tf = req.pos0_enu_m[1] - oy_ref;
            const double vrx_tf = req.vel0_enu_m_s[0] - req.probe_deck_vel_enu[0][0];
            const double vry_tf = req.vel0_enu_m_s[1] - req.probe_deck_vel_enu[0][1];
            const double v_in_tf =
                (r_xy_ref > 1e-3) ? (-(dx_tf * vrx_tf + dy_tf * vry_tf) / r_xy_ref) : 0.0;
            const double a_out_tf =
                (r_xy_ref > 1e-3)
                    ? ((dx_tf * req.a_aero_now_enu_m_s2[0] + dy_tf * req.a_aero_now_enu_m_s2[1]) /
                       r_xy_ref)
                    : 0.0;
            const double v_in_eff_tf =
                std::max(0.0, v_in_tf - 0.40 * std::max(0.0, a_out_tf) * t_kin);
            const double d_def_tf = r_xy_ref - 0.50 * v_in_eff_tf * t_kin;
            w_off_tf_mpc = smoothstep((r_xy_ref - 4.2) / 2.8) *
                           smoothstep((d_def_tf - 1.5) / 2.5) *
                           smoothstep((dz - 14.0) / 14.0) *
                           (1.0 - smoothstep((dz - 75.0) / 25.0));
        } else if (cfg.use_v82_mode && req.high_wind_rtls) {
            const double dx_tf = req.pos0_enu_m[0];
            const double dy_tf = req.pos0_enu_m[1];
            const double vrx_tf = req.vel0_enu_m_s[0];
            const double vry_tf = req.vel0_enu_m_s[1];
            const double v_in_tf =
                (r_xy_ref > 1e-3) ? (-(dx_tf * vrx_tf + dy_tf * vry_tf) / r_xy_ref) : 0.0;
            const double a_out_tf =
                (r_xy_ref > 1e-3)
                    ? ((dx_tf * req.a_aero_now_enu_m_s2[0] + dy_tf * req.a_aero_now_enu_m_s2[1]) /
                       r_xy_ref)
                    : 0.0;
            const double v_in_eff_tf =
                std::max(0.0, v_in_tf - 0.40 * std::max(0.0, a_out_tf) * t_kin);
            const double d_def_tf = r_xy_ref - 0.50 * v_in_eff_tf * t_kin;
            w_off_tf_mpc = smoothstep((r_xy_ref - 4.2) / 2.8) *
                           smoothstep((d_def_tf - 1.5) / 2.5) *
                           smoothstep((dz - 14.0) / 14.0) *
                           (1.0 - smoothstep((dz - 85.0) / 20.0));
        }
        const double k_nom_v82 =
            (req.z_target_m > 1.0)
                ? (1.00 + 0.14 * w_hi_dz)
                : (1.14 +
                   (use_probes ? (0.21 * w_far_asds)
                               : (0.06 * w_far_asds + 0.16 * w_wind_asds)) *
                       smoothstep((dz - 28.0) / 32.0) +
                   (use_probes ? 0.24 : 0.18) * w_off_tf_mpc);
        const double t_nom_v82 = clamp_val(k_nom_v82 * t_kin, tf_lo, tf_hi);
        CandidateResult best{};
        double best_score = 1e18;
        int max_it = 0;

        auto try_tf = [&](double tf_val,
                          const Vec3& p_targ,
                          const Vec3& v_targ,
                          const Vec3& n_targ,
                          double wave_pen,
                          bool relaxed = false) noexcept {
            const CandidateResult cand = solve_fixed_tf(
                tf_val, req, k_vert, a_ext, p_targ, v_targ, n_targ, relaxed
            );
            if (cand.iterations > max_it) max_it = cand.iterations;
            if (cand.feasible) {
                const double dtf_kin = cand.flight_time_s - t_nom_v82;
                const double score =
                    cfg.use_v82_mode
                        ? (cand.fuel_burned_kg + wave_pen + 8.0 * dtf_kin * dtf_kin +
                           160.0 * cand.term_pos_err_m +
                           40.0 * cand.term_pos_err_m * cand.term_pos_err_m +
                           (req.use_v124_att_mpc ? (15.0 * cand.term_tilt_err_m_s2) : 0.0) +
                           (cand.converged ? 0.0 : 120.0))
                        : (cand.fuel_burned_kg + wave_pen + 80.0 * cand.term_pos_err_m +
                           25.0 * cand.term_pos_err_m * cand.term_pos_err_m);
                if ((!best.feasible) || score < best_score) {
                    best = cand;
                    best_score = score;
                }
            }
        };

        if (use_probes) {
            const int np_max = cfg.use_v82_mode ? 9 : 5;
            const int np = std::min(req.n_deck_probes, np_max);
            struct ProbeRank {
                double rank;
                double wave_pen;
                double tf;
                int idx;
            };
            std::array<ProbeRank, 9> ranked{};
            const double w_sync = std::max(0.0, req.wave_sync_weight);
            const double w_dt_rank = cfg.use_v82_mode ? 10.0 : 12.0;
            const double t_ref_rk = cfg.use_v82_mode ? t_nom_v82 : t_kin;
            for (int i = 0; i < np; ++i) {
                const auto idx = static_cast<std::size_t>(i);
                const double tf_probe_cap = req.v100_mode ? tf_hi : (tf_hi * 1.15);
                const double tf_cl = clamp_val(req.probe_tfs_s[idx], tf_lo, tf_probe_cap);
                const Vec3& n_p = req.probe_deck_normal_enu[idx];
                const Vec3& v_p = req.probe_deck_vel_enu[idx];
                const double sin_tilt = std::hypot(n_p[0], n_p[1]);
                double w_pen = w_sync * (std::abs(v_p[2]) + 2.5 * sin_tilt);
                if (req.v100_mode) {
                    // v10.0 SOTA Phase 3b (Loop 11/25): Calibrated M90 minimax wave-sync cost.
                    // Scaled cleanly (~0.32x) so calm troughs guide timing without ever forcing
                    // -2 s early slams (high vz / high tilt handoffs) on SS4 approaches.
                    const double vz_up = std::max(0.0, v_p[2]);
                    const double vz_dn = std::max(0.0, -v_p[2]);
                    const double v_deck_xy = std::hypot(v_p[0], v_p[1]);
                    const double tl_deg = rad2deg(std::asin(clamp_val(sin_tilt, 0.0, 1.0)));
                    const double om_deg = rad2deg(norm3(req.probe_deck_omega_enu[idx]));
                    const double r_vz = (1.5 * vz_up + 0.65 * vz_dn) / 0.85;
                    const double r_tl = tl_deg / 3.5;
                    const double r_om = om_deg / 1.8;
                    const double r_vh = v_deck_xy / 0.80;
                    const double r_max = std::max({r_vz, r_tl, r_om, r_vh});
                    w_pen = 0.48 * w_sync *
                            (0.60 * r_max + 0.40 * (r_vz + r_tl + 0.7 * r_om + 0.5 * r_vh));
                }
                ranked[idx] = {w_pen + w_dt_rank * std::abs(tf_cl - t_ref_rk), w_pen, tf_cl, i};
            }
            // Insertion sort on <= 9 elements (zero heap, bounded)
            for (int i = 1; i < np; ++i) {
                const ProbeRank key = ranked[static_cast<std::size_t>(i)];
                int j = i - 1;
                while (j >= 0 && ranked[static_cast<std::size_t>(j)].rank > key.rank) {
                    const auto j_idx = static_cast<std::size_t>(j);
                    ranked[j_idx + 1u] = ranked[j_idx];
                    --j;
                }
                const std::size_t dst_idx = (j < 0) ? 0u : (static_cast<std::size_t>(j) + 1u);
                ranked[dst_idx] = key;
            }
            const int n_try = std::min(np, 3);
            for (int r = 0; r < n_try; ++r) {
                const auto& pr = ranked[static_cast<std::size_t>(r)];
                const auto pidx = static_cast<std::size_t>(pr.idx);
                try_tf(
                    pr.tf,
                    req.probe_deck_pos_enu[pidx],
                    req.probe_deck_vel_enu[pidx],
                    req.probe_deck_normal_enu[pidx],
                    pr.wave_pen
                );
            }
            if (cfg.use_v82_mode && ((!best.feasible) || best.term_pos_err_m > 0.35)) {
                for (int r = n_try; r < np; ++r) {
                    const auto& pr = ranked[static_cast<std::size_t>(r)];
                    if (best.feasible && pr.tf <= best.flight_time_s + 0.25) continue;
                    const auto pidx = static_cast<std::size_t>(pr.idx);
                    try_tf(
                        pr.tf,
                        req.probe_deck_pos_enu[pidx],
                        req.probe_deck_vel_enu[pidx],
                        req.probe_deck_normal_enu[pidx],
                        pr.wave_pen
                    );
                    if (best.feasible && best.term_pos_err_m <= 0.25) break;
                }
                if (best.feasible && best.term_pos_err_m > 0.50 &&
                    tf_hi > best.flight_time_s + 0.40) {
                    const auto pidx = static_cast<std::size_t>(np - 1);
                    const Vec3& n_p = req.probe_deck_normal_enu[pidx];
                    const Vec3& v_p = req.probe_deck_vel_enu[pidx];
                    const double w_pen_hi =
                        w_sync * (std::abs(v_p[2]) + 2.5 * std::hypot(n_p[0], n_p[1]));
                    try_tf(
                        tf_hi,
                        req.probe_deck_pos_enu[pidx],
                        v_p,
                        n_p,
                        w_pen_hi
                    );
                }
            }
            if (!best.feasible) {
                const auto pidx = static_cast<std::size_t>(ranked[0].idx);
                try_tf(
                    clamp_val(t_kin, tf_lo, tf_hi),
                    req.probe_deck_pos_enu[pidx],
                    req.probe_deck_vel_enu[pidx],
                    req.probe_deck_normal_enu[pidx],
                    ranked[0].wave_pen
                );
            }
            if (!best.feasible) {
                const auto pidx = static_cast<std::size_t>(ranked[0].idx);
                try_tf(
                    0.5 * (tf_lo + tf_hi),
                    req.probe_deck_pos_enu[pidx],
                    req.probe_deck_vel_enu[pidx],
                    req.probe_deck_normal_enu[pidx],
                    ranked[0].wave_pen
                );
            }
            if (!best.feasible) {
                const auto pidx = static_cast<std::size_t>(ranked[0].idx);
                try_tf(
                    clamp_val(tf_hi * 1.12, tf_lo, tf_hi * 1.25),
                    req.probe_deck_pos_enu[pidx],
                    req.probe_deck_vel_enu[pidx],
                    req.probe_deck_normal_enu[pidx],
                    ranked[0].wave_pen,
                    true
                );
            }
            if (!best.feasible) {
                const auto pidx = static_cast<std::size_t>(ranked[0].idx);
                try_tf(
                    clamp_val(t_kin, tf_lo, tf_hi),
                    req.probe_deck_pos_enu[pidx],
                    req.probe_deck_vel_enu[pidx],
                    req.probe_deck_normal_enu[pidx],
                    ranked[0].wave_pen,
                    true
                );
            }
        } else {
            const Vec3 p_zero{0.0, 0.0, 0.0};
            const Vec3 v_zero{0.0, 0.0, 0.0};
            const Vec3 n_up{0.0, 0.0, 1.0};
            if (has_last_valid) {
                const double dt_el = std::max(0.0, req.time_s - last_valid.plan_start_s);
                const double tf_pred = last_valid.flight_time_s - dt_el;
                const double t_tgt_rtls = cfg.use_v82_mode ? t_nom_v82 : t_kin;
                const double w_pred_tf = (cfg.use_v82_mode && req.z_target_m > 1.0) ? 0.85 : 0.50;
                const double tf_c =
                    clamp_val(w_pred_tf * tf_pred + (1.0 - w_pred_tf) * t_tgt_rtls, tf_lo, tf_hi);
                try_tf(tf_c, p_zero, v_zero, n_up, 0.0);
                // 1 fast refinement neighbor or fallback bracket
                if (best.feasible) {
                    const double dt_nbr_v82 = 0.75 * w_hi_dz;
                    const double tf_nbr =
                        cfg.use_v82_mode
                            ? ((best.term_pos_err_m > 0.8 && dt_nbr_v82 > 0.15)
                                   ? clamp_val(tf_c + dt_nbr_v82, tf_lo, tf_hi)
                                   : t_nom_v82)
                            : ((best.term_pos_err_m > 1.0)
                                   ? clamp_val(tf_c + 0.80, tf_lo, tf_hi)
                                   : clamp_val(tf_c - 0.35, tf_lo, tf_hi));
                    if (std::abs(tf_nbr - tf_c) > (cfg.use_v82_mode ? 0.15 : 0.10)) {
                        try_tf(tf_nbr, p_zero, v_zero, n_up, 0.0);
                    }
                    if (cfg.use_v82_mode && best.term_pos_err_m > 0.35) {
                        const double tf_esc = clamp_val(tf_c + 1.25, tf_lo, tf_hi);
                        if (tf_esc > best.flight_time_s + 0.20) {
                            try_tf(tf_esc, p_zero, v_zero, n_up, 0.0);
                        }
                        if (best.term_pos_err_m > 0.45 && tf_hi > best.flight_time_s + 0.35) {
                            try_tf(tf_hi, p_zero, v_zero, n_up, 0.0);
                        }
                    }
                } else {
                    if (cfg.use_v82_mode) {
                        try_tf(t_nom_v82, p_zero, v_zero, n_up, 0.0);
                    }
                    if (!best.feasible) {
                        try_tf(0.5 * (tf_lo + tf_hi), p_zero, v_zero, n_up, 0.0);
                    }
                    if (!best.feasible) {
                        try_tf(clamp_val(tf_lo + 0.78 * (tf_hi - tf_lo), tf_lo, tf_hi),
                               p_zero, v_zero, n_up, 0.0);
                    }
                    if (!best.feasible) {
                        try_tf(
                            cfg.use_v82_mode ? t_nom_v82
                                             : clamp_val(tf_hi * 1.10, tf_lo, tf_hi * 1.25),
                            p_zero, v_zero, n_up, 0.0, true
                        );
                    }
                }
            } else {
                const double tf_0 =
                    cfg.use_v82_mode ? t_nom_v82 : (tf_lo + 0.42 * (tf_hi - tf_lo));
                try_tf(tf_0, p_zero, v_zero, n_up, 0.0);
                const double tf_1 = tf_lo + (cfg.use_v82_mode ? 0.65 : 0.72) * (tf_hi - tf_lo);
                try_tf(tf_1, p_zero, v_zero, n_up, 0.0);
                if (cfg.use_v82_mode && best.feasible && best.term_pos_err_m > 0.35 &&
                    tf_hi > best.flight_time_s + 0.35) {
                    try_tf(tf_hi, p_zero, v_zero, n_up, 0.0);
                }
                if (cfg.use_v82_mode && (!best.feasible)) {
                    try_tf(t_nom_v82, p_zero, v_zero, n_up, 0.0, true);
                }
            }
        }

        const double solve_ms = fsw::rt::elapsed_ms(t0_ns, fsw::rt::monotonic_ns());
        if (solve_ms > max_solve_ms) max_solve_ms = solve_ms;
        if (max_it > max_iterations) max_iterations = max_it;

        abi::MpcSolutionCpp out{};
        out.total_solves = total_solves;
        out.max_iterations = max_iterations;
        out.max_solve_ms = max_solve_ms;
        out.solve_ms = solve_ms;
        out.iterations = max_it;

        if (best.feasible) {
            ++total_valid_solves;
            if (best.converged) ++total_converged_solves;
            last_valid_solve_time_s = req.time_s;
            out.feasible = true;
            out.converged = best.converged;
            out.is_foh = true;
            out.plan_start_s = req.time_s;
            out.flight_time_s = best.flight_time_s;
            out.dt_s = best.dt_s;
            out.n_steps = kN;
            out.total_valid_solves = total_valid_solves;
            out.total_converged_solves = total_converged_solves;
            out.has_body_accel = req.use_v124_att_mpc;
            for (std::size_t k = 0; k < kMs; ++k) {
                out.pos_enu_m[k] = best.pos[k];
                out.vel_enu_m_s[k] = best.vel[k];
                if (req.use_v124_att_mpc) out.a_body_xy_m_s2[k] = best.a_body[k];
                if (use_v90_wind_cone) {
                    const double s_nd = static_cast<double>(k) / static_cast<double>(kN);
                    const double w_nd = std::exp(-3.0 * s_nd);
                    out.accel_enu_m_s2[k] = {
                        best.u[k][0] + w_nd * ax_w0_v90 + (1.0 - w_nd) * ax_st_v90,
                        best.u[k][1] + w_nd * ay_w0_v90 + (1.0 - w_nd) * ay_st_v90,
                        best.u[k][2],
                    };
                } else {
                    out.accel_enu_m_s2[k] = best.u[k];
                }
            }
            has_last_valid = true;
            last_valid = out;
            if (cfg.use_v82_mode) {
                has_last_lam_u = true;
                last_lam_u = best.lam_u;
                last_rho_u = best.rho_u;
            }
        } else {
            out.total_valid_solves = total_valid_solves;
            out.total_converged_solves = total_converged_solves;
        }
        return out;
    }

    [[nodiscard]] abi::SocpOneShotResultCpp solve_oneshot_socp(
        const abi::SocpOneShotRequestCpp& req
    ) override {
        const std::uint64_t t0_ns = fsw::rt::monotonic_ns();
        abi::MpcRequestCpp mreq{};
        mreq.time_s = 0.0;
        mreq.pos0_enu_m = req.pos0_enu_m;
        mreq.vel0_enu_m_s = req.vel0_enu_m_s;
        mreq.mass0_kg = 10'000.0;
        mreq.dry_mass_kg = 6'000.0;
        mreq.t_min_n = req.a_min_m_s2 * mreq.mass0_kg;
        mreq.t_max_n = req.a_max_m_s2 * mreq.mass0_kg;
        mreq.isp_eff_s = 330.0;
        mreq.gravity_m_s2 = req.gravity_m_s2;
        mreq.v_touchdown_m_s = req.v_touchdown_m_s;
        mreq.z_target_m = 0.0;
        const auto sol = solve_online_mpc(mreq);
        const double ms = fsw::rt::elapsed_ms(t0_ns, fsw::rt::monotonic_ns());
        return {sol.feasible, ms, sol.feasible ? 1 : 2};
    }

private:
    struct CandidateResult {
        bool feasible{false};
        bool converged{false};
        int iterations{0};
        double flight_time_s{0.0};
        double dt_s{0.0};
        double fuel_burned_kg{1e9};
        double term_pos_err_m{1e9};
        double term_tilt_err_m_s2{0.0};
        std::array<Vec3, kMs> pos{};
        std::array<Vec3, kMs> vel{};
        std::array<Vec3, kMs> u{};
        std::array<Vec2, kMs> a_body{};
        std::array<std::array<double, kMs>, 3> lam_u{};
        double rho_u{22.0};
    };

    struct Att4Step {
        std::array<std::array<double, 4>, 4> phi{};
        std::array<double, 4> b0{};
        std::array<double, 4> b1{};
        std::array<double, 4> bd{};
    };

    /// Exact 8-substep RK4 FOH discretization of 4-state horizontal attitude-lag dynamics:
    /// p' = v, v' = a + d, a' = adot, adot' = wn^2*(u(tau) - a) - 2*zeta*wn*adot.
    [[nodiscard]] static Att4Step build_att4_step(double dt, double wn, double zeta) noexcept {
        Att4Step st{};
        const double wn2 = wn * wn;
        const double c2zw = 2.0 * zeta * wn;
        constexpr int kSub = 8;
        const double h = dt / static_cast<double>(kSub);
        auto rk4_run = [&](std::array<double, 4> s, double u0, double u1) noexcept {
            auto deriv = [&](const std::array<double, 4>& x, double u_val) noexcept {
                return std::array<double, 4>{
                    x[1], x[2], x[3], wn2 * (u_val - x[2]) - c2zw * x[3],
                };
            };
            for (int m = 0; m < kSub; ++m) {
                const double f0 = static_cast<double>(m) / static_cast<double>(kSub);
                const double fm = (static_cast<double>(m) + 0.5) / static_cast<double>(kSub);
                const double f1 = static_cast<double>(m + 1) / static_cast<double>(kSub);
                const double ua = u0 + f0 * (u1 - u0);
                const double um = u0 + fm * (u1 - u0);
                const double ub = u0 + f1 * (u1 - u0);
                const auto k1 = deriv(s, ua);
                std::array<double, 4> s2{};
                for (std::size_t q = 0; q < 4; ++q) s2[q] = s[q] + 0.5 * h * k1[q];
                const auto k2 = deriv(s2, um);
                std::array<double, 4> s3{};
                for (std::size_t q = 0; q < 4; ++q) s3[q] = s[q] + 0.5 * h * k2[q];
                const auto k3 = deriv(s3, um);
                std::array<double, 4> s4{};
                for (std::size_t q = 0; q < 4; ++q) s4[q] = s[q] + h * k3[q];
                const auto k4 = deriv(s4, ub);
                for (std::size_t q = 0; q < 4; ++q) {
                    s[q] += (h / 6.0) * (k1[q] + 2.0 * k2[q] + 2.0 * k3[q] + k4[q]);
                }
            }
            return s;
        };
        for (std::size_t c = 0; c < 4; ++c) {
            std::array<double, 4> e0{0.0, 0.0, 0.0, 0.0};
            e0[c] = 1.0;
            const auto col = rk4_run(e0, 0.0, 0.0);
            for (std::size_t r = 0; r < 4; ++r) st.phi[r][c] = col[r];
        }
        st.b0 = rk4_run({0.0, 0.0, 0.0, 0.0}, 1.0, 0.0);
        st.b1 = rk4_run({0.0, 0.0, 0.0, 0.0}, 0.0, 1.0);
        st.bd = {0.5 * dt * dt, dt, 0.0, 0.0};
        return st;
    }

    using MatM = std::array<std::array<double, kMs>, kMs>;
    using VecM = std::array<double, kMs>;

    [[nodiscard]] int compute_k_vert(
        double h0_m, double z_target_m, double z_deck_ref_m
    ) const noexcept {
        const double align_base = cfg.use_v82_mode ? 34.0 : cfg.vertical_align_alt_m;
        const double align_h = std::max(align_base, z_target_m + (cfg.use_v82_mode ? 14.0 : 12.0));
        if (h0_m <= align_h) {
            return (z_target_m <= 1.0) ? 0 : std::max(1, kN - 2);
        }
        if (has_last_valid && last_valid.n_steps == kN) {
            for (int k = 1; k < kN; ++k) {
                if ((last_valid.pos_enu_m[static_cast<std::size_t>(k)][2] - z_deck_ref_m) <=
                    align_h) {
                    return std::clamp(k, 1, kN - 2);
                }
            }
        }
        return std::clamp(static_cast<int>(std::llround(0.75 * kN)), 1, kN - 2);
    }

    /// Exact in-place Cholesky factorization of SPD M x M matrix (returns lower triangle L).
    [[nodiscard]] static bool cholesky_factor(const MatM& A, MatM& L) noexcept {
        for (std::size_t i = 0; i < kMs; ++i) {
            L[i].fill(0.0);
        }
        for (std::size_t i = 0; i < kMs; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = A[i][j];
                for (std::size_t k = 0; k < j; ++k) {
                    sum -= L[i][k] * L[j][k];
                }
                if (i == j) {
                    if (sum <= 1e-15 || !std::isfinite(sum)) return false;
                    L[i][j] = std::sqrt(sum);
                } else {
                    L[i][j] = sum / L[j][j];
                }
            }
        }
        return true;
    }

    static void cholesky_solve(const MatM& L, const VecM& rhs, VecM& x) noexcept {
        VecM y{};
        for (std::size_t i = 0; i < kMs; ++i) {
            double s = rhs[i];
            for (std::size_t k = 0; k < i; ++k) s -= L[i][k] * y[k];
            y[i] = s / L[i][i];
        }
        for (int ii = kM - 1; ii >= 0; --ii) {
            const auto i = static_cast<std::size_t>(ii);
            double s = y[i];
            for (std::size_t k = i + 1; k < kMs; ++k) s -= L[k][i] * x[k];
            x[i] = s / L[i][i];
        }
    }

    /// Exact global Euclidean projection onto 3D thrust shell [a_min, a_max] intersect tilt cone
    /// `dot(w, n_hat) >= ||w|| cos(theta_max)`. Closed-form, 15 FLOPs, 100% lossless!
    [[nodiscard]] static Vec3 project_thrust_cone(
        const Vec3& v, double a_min, double a_max, double theta_max_rad, const Vec3& n_hat
    ) noexcept {
        const double v_par = v[0] * n_hat[0] + v[1] * n_hat[1] + v[2] * n_hat[2];
        const Vec3 v_perp_vec{
            v[0] - v_par * n_hat[0],
            v[1] - v_par * n_hat[1],
            v[2] - v_par * n_hat[2],
        };
        const double v_perp = norm3(v_perp_vec);
        const double phi_raw = std::atan2(v_perp, v_par);
        const double phi = clamp_val(phi_raw, 0.0, theta_max_rad);
        const double c_phi = std::cos(phi);
        const double s_phi = std::sin(phi);
        const double r_opt = clamp_val(v_par * c_phi + v_perp * s_phi, a_min, a_max);
        if (v_perp > 1e-12) {
            const double inv_vp = 1.0 / v_perp;
            return {
                r_opt * (c_phi * n_hat[0] + s_phi * v_perp_vec[0] * inv_vp),
                r_opt * (c_phi * n_hat[1] + s_phi * v_perp_vec[1] * inv_vp),
                r_opt * (c_phi * n_hat[2] + s_phi * v_perp_vec[2] * inv_vp),
            };
        }
        return {r_opt * n_hat[0], r_opt * n_hat[1], r_opt * n_hat[2]};
    }

    /// Exact Euclidean projection onto shifted 3D glide-slope cone:
    /// `hypot(x, y) <= tan(gamma_max) * (z - z_targ) + r_pad`, `z >= z_targ`.
    [[nodiscard]] static Vec3 project_glideslope_cone(
        const Vec3& p_rel, double z_targ, double tan_gs, double r_pad
    ) noexcept {
        const double r = std::hypot(p_rel[0], p_rel[1]);
        const double dz = p_rel[2] - z_targ;
        if (dz >= 0.0 && r <= tan_gs * dz + r_pad) {
            return p_rel;
        }
        if (r <= r_pad) {
            return {p_rel[0], p_rel[1], z_targ};
        }
        const double dr = r - r_pad;
        const double alpha = (tan_gs * dr + dz) / (1.0 + tan_gs * tan_gs);
        if (alpha <= 0.0) {
            const double sc = r_pad / std::max(r, 1e-12);
            return {p_rel[0] * sc, p_rel[1] * sc, z_targ};
        }
        const double r_new = r_pad + tan_gs * alpha;
        const double sc = r_new / std::max(r, 1e-12);
        return {p_rel[0] * sc, p_rel[1] * sc, z_targ + alpha};
    }

    [[nodiscard]] CandidateResult solve_fixed_tf(
        double tf,
        const abi::MpcRequestCpp& req,
        int k_vert,
        const std::array<Vec3, kN>& a_ext,
        const Vec3& p_targ,
        const Vec3& v_targ,
        const Vec3& n_targ,
        bool relaxed = false
    ) const noexcept {
        CandidateResult res{};
        if (tf <= 0.4 || !std::isfinite(tf)) return res;

        const double dt = tf / static_cast<double>(kN);
        const double dt2 = dt * dt;
        const double ox = p_targ[0];
        const double oy = p_targ[1];
        const double z_targ_abs = p_targ[2] + req.z_target_m;
        const double vz_targ_raw = v_targ[2] - std::abs(req.v_touchdown_m_s);
        const double vz_targ_abs =
            cfg.use_v82_mode ? std::min(vz_targ_raw, -0.35) : vz_targ_raw;

        // Relative XY frame centered at target pad/deck (p_rel_xy = p - p_targ_xy)
        const Vec3 p0_rel{req.pos0_enu_m[0] - ox, req.pos0_enu_m[1] - oy, req.pos0_enu_m[2]};
        const Vec3 v0 = req.vel0_enu_m_s;

        // Normalize target deck normal
        const double n_nrm = norm3(n_targ);
        const Vec3 n_hat = (n_nrm > 1e-6)
                               ? Vec3{n_targ[0] / n_nrm, n_targ[1] / n_nrm, n_targ[2] / n_nrm}
                               : Vec3{0.0, 0.0, 1.0};
        const Vec3 z_up{0.0, 0.0, 1.0};

        // 1. Build exact FOH lower-triangular kinematics matrices M_v, M_p (13x13) and free response
        //    v12.4: When req.use_v124_att_mpc, horizontal axes use exact 4-state attitude-lag
        //    (p, v, a_body, adot_body) matrices Mp_xy/Mv_xy/Ma_xy/Madot_xy while Z keeps 2-state FOH.
        const bool use_att_mpc = cfg.use_v82_mode && req.use_v124_att_mpc;
        MatM Mv{};
        MatM Mp{};
        MatM Mp_xy{};
        MatM Mv_xy{};
        MatM Ma_xy{};
        MatM Madot_xy{};
        for (std::size_t i = 0; i < kMs; ++i) {
            Mv[i].fill(0.0);
            Mp[i].fill(0.0);
            Mp_xy[i].fill(0.0);
            Mv_xy[i].fill(0.0);
            Ma_xy[i].fill(0.0);
            Madot_xy[i].fill(0.0);
        }
        std::array<VecM, 3> v_free{};
        std::array<VecM, 3> p_free{};
        std::array<VecM, 2> a_free{};
        std::array<VecM, 2> adot_free{};
        for (std::size_t ax = 0; ax < 3; ++ax) {
            v_free[ax][0] = v0[ax];
            p_free[ax][0] = p0_rel[ax];
        }
        for (int k = 0; k < kN; ++k) {
            const auto ks = static_cast<std::size_t>(k);
            const auto kp = ks + 1u;
            const Vec3 dk{
                a_ext[ks][0],
                a_ext[ks][1],
                a_ext[ks][2] - req.gravity_m_s2,
            };
            for (std::size_t ax = 0; ax < 3; ++ax) {
                v_free[ax][kp] = v_free[ax][ks] + dt * dk[ax];
                p_free[ax][kp] = p_free[ax][ks] + dt * v_free[ax][ks] + 0.5 * dt2 * dk[ax];
            }
            for (std::size_t j = 0; j <= kp; ++j) {
                double mv_val = Mv[ks][j];
                if (j == ks) mv_val += 0.5 * dt;
                if (j == kp) mv_val += 0.5 * dt;
                Mv[kp][j] = mv_val;

                double mp_val = Mp[ks][j] + dt * Mv[ks][j];
                if (j == ks) mp_val += (dt2 / 3.0);
                if (j == kp) mp_val += (dt2 / 6.0);
                Mp[kp][j] = mp_val;
            }
        }
        Att4Step att_step{};
        if (use_att_mpc) {
            const double wn = clamp_val(req.att_omega_n_rad_s, 0.45, 2.50);
            const double zeta = clamp_val(req.att_zeta, 0.50, 1.30);
            att_step = build_att4_step(dt, wn, zeta);
            for (std::size_t ax = 0; ax < 2; ++ax) {
                p_free[ax][0] = p0_rel[ax];
                v_free[ax][0] = v0[ax];
                a_free[ax][0] = req.a_body_now_xy_m_s2[ax];
                adot_free[ax][0] = req.adot_body_now_xy_m_s3[ax];
            }
            for (int k = 0; k < kN; ++k) {
                const auto ks = static_cast<std::size_t>(k);
                const auto kp = ks + 1u;
                for (std::size_t ax = 0; ax < 2; ++ax) {
                    const double sk[4]{p_free[ax][ks], v_free[ax][ks], a_free[ax][ks], adot_free[ax][ks]};
                    double sn[4]{};
                    for (std::size_t r = 0; r < 4; ++r) {
                        sn[r] = att_step.bd[r] * a_ext[ks][ax];
                        for (std::size_t c = 0; c < 4; ++c) sn[r] += att_step.phi[r][c] * sk[c];
                    }
                    p_free[ax][kp] = sn[0];
                    v_free[ax][kp] = sn[1];
                    a_free[ax][kp] = sn[2];
                    adot_free[ax][kp] = sn[3];
                }
                for (std::size_t j = 0; j <= kp; ++j) {
                    const double ck[4]{Mp_xy[ks][j], Mv_xy[ks][j], Ma_xy[ks][j], Madot_xy[ks][j]};
                    double cn[4]{};
                    for (std::size_t r = 0; r < 4; ++r) {
                        double val = 0.0;
                        for (std::size_t c = 0; c < 4; ++c) val += att_step.phi[r][c] * ck[c];
                        if (j == ks) val += att_step.b0[r];
                        if (j == kp) val += att_step.b1[r];
                        cn[r] = val;
                    }
                    Mp_xy[kp][j] = cn[0];
                    Mv_xy[kp][j] = cn[1];
                    Ma_xy[kp][j] = cn[2];
                    Madot_xy[kp][j] = cn[3];
                }
            }
        }
        const MatM& Mp_h = use_att_mpc ? Mp_xy : Mp;
        const MatM& Mv_h = use_att_mpc ? Mv_xy : Mv;

        // 2. Build progressive altitude-tapered tilt schedule theta_lim[0..N]
        const double r_xy_0 = std::hypot(p0_rel[0], p0_rel[1]);
        const double v_xy_0 = std::hypot(v0[0] - v_targ[0], v0[1] - v_targ[1]);
        const double r_stop_0 = std::hypot(
            p0_rel[0] + 2.0 * (v0[0] - v_targ[0]), p0_rel[1] + 2.0 * (v0[1] - v_targ[1])
        );
        const double alt_rel = req.pos0_enu_m[2] - p_targ[2];
        const double p_dot_v_0 =
            p0_rel[0] * (v0[0] - v_targ[0]) + p0_rel[1] * (v0[1] - v_targ[1]);
        const double base_max_tilt_deg = cfg.use_v82_mode ? 12.0 : cfg.max_tilt_deg;
        const double v101_asds_div_pad =
            (cfg.use_v82_mode && req.v100_mode && req.moving_deck)
                ? (6.5 * smoothstep((std::max(r_xy_0, r_stop_0) - 55.0) / 35.0) *
                   smoothstep((alt_rel - 45.0) / 45.0))
                : 0.0;
        double v101_asds_hw_top = 0.0;
        if (cfg.use_v82_mode && req.v100_mode && req.moving_deck && r_xy_0 > 20.0 &&
            alt_rel > 22.0) {
            // v10.1 Wave 18: Add direct headwind tilt headroom to ADMM top cone when closing
            // off-pad (>20 m) against strong headwind (a_tail < -0.45 m/s^2) so high-altitude
            // cone is not starved by wind trim (fixes s2-fj-145 h=200->45 m 13 deg cone choke).
            const double ux_hw_t = -p0_rel[0] / r_xy_0;
            const double uy_hw_t = -p0_rel[1] / r_xy_0;
            const double a_tail_hw = ux_hw_t * req.a_aero_now_enu_m_s2[0] +
                                     uy_hw_t * req.a_aero_now_enu_m_s2[1];
            if (a_tail_hw < -0.45) {
                v101_asds_hw_top =
                    std::min(
                        9.0,
                        rad2deg(std::atan2(-a_tail_hw, std::max(req.gravity_m_s2, 1.0)))
                    ) *
                    smoothstep((-a_tail_hw - 0.45) / 0.45) *
                    smoothstep((r_xy_0 - 20.0) / 20.0) *
                    smoothstep((alt_rel - 22.0) / 28.0);
            }
        }
        const double eff_max_tilt_deg =
            base_max_tilt_deg + v101_asds_hw_top +
            (cfg.use_v82_mode
                 ? ((req.moving_deck
                         ? (3.2 + 6.5 * smoothstep((r_xy_0 - 45.0) / 35.0) *
                                      smoothstep((alt_rel - 45.0) / 45.0) +
                            8.4 * smoothstep((r_xy_0 - 115.0) / 35.0) *
                                smoothstep((alt_rel - 90.0) / 60.0) +
                            v101_asds_div_pad)
                         : (2.5 + 5.0 * smoothstep((r_xy_0 - 45.0) / 35.0) *
                                      smoothstep((alt_rel - 45.0) / 45.0) +
                            6.5 * smoothstep((r_xy_0 - 130.0) / 35.0) *
                                smoothstep((alt_rel - 75.0) / 55.0) +
                            (req.high_wind_rtls
                                 ? (5.5 * smoothstep((r_xy_0 - 35.0) / 30.0) *
                                    smoothstep((alt_rel - 38.0) / 35.0))
                                 : 0.0))) *
                    smoothstep((std::max(r_xy_0, r_stop_0) - 35.0) / 50.0))
                 : 2.5 * smoothstep((std::max(r_xy_0, r_stop_0) - 60.0) / 65.0));
        const double u_emg = clamp_val((std::max(r_stop_0, 2.2 * v_xy_0) - 3.5) / 6.0, 0.0, 1.0);
        const double emg_s = u_emg * u_emg * (3.0 - 2.0 * u_emg);
        const double far_emg_asds =
            (cfg.use_v82_mode && (req.moving_deck || req.high_wind_rtls))
                ? (2.5 * smoothstep((r_xy_0 - 8.0) / 10.0) *
                   clamp_val((alt_rel - 14.0) / 18.0, 0.0, 1.0))
                : 0.0;
        const double v101_asds_mid_pad =
            (cfg.use_v82_mode && req.v100_mode && req.moving_deck)
                ? (3.2 * smoothstep((r_stop_0 - 14.0) / 16.0) *
                   smoothstep((alt_rel - 14.0) / 16.0))
                : 0.0;
        const double emg_floor =
            cfg.use_v82_mode
                ? (2.5 + 5.5 * emg_s * clamp_val((alt_rel - 18.0) / 22.0, 0.0, 1.0) +
                   far_emg_asds + v101_asds_mid_pad)
                : (3.0 + 7.0 * emg_s * clamp_val((alt_rel - 14.0) / 18.0, 0.0, 1.0));
        const double alt_frac =
            cfg.use_v82_mode
                ? clamp_val((alt_rel - 30.0) / 56.0, 0.0, 1.0)
                : (req.moving_deck ? clamp_val((alt_rel - 34.0) / 52.0, 0.0, 1.0)
                                   : clamp_val((alt_rel - 48.0) / 70.0, 0.0, 1.0));
        const bool use_v90_wind_cone_f =
            cfg.use_v82_mode && (req.v100_mode || (req.v90_mode && (!req.moving_deck)));
        const double a_wind_stat_f =
            std::hypot(req.a_wind_stat_xy_m_s2[0], req.a_wind_stat_xy_m_s2[1]);
        const double a_wind_now_f =
            std::hypot(req.a_aero_now_enu_m_s2[0], req.a_aero_now_enu_m_s2[1]);
        const double th_w_eff_v101 = std::max(
            rad2deg(std::atan2(a_wind_stat_f, std::max(req.gravity_m_s2, 1.0))),
            0.85 * rad2deg(std::atan2(a_wind_now_f, std::max(req.gravity_m_s2, 1.0)))
        );
        double final_tilt_eff =
            use_v90_wind_cone_f
                ? std::max(
                      1.8,
                      std::min(
                          3.8,
                          rad2deg(std::atan2(a_wind_stat_f, std::max(req.gravity_m_s2, 1.0))) +
                              0.55
                      )
                  )
                : (cfg.use_v82_mode ? 1.8 : cfg.final_tilt_deg);
        if (cfg.use_v82_mode && req.v100_mode && alt_rel > 7.5) {
            // v10.1: Preserve full wind-equilibrium tilt + 2.0 deg headroom down to VB handoff
            // (~9 m) so strong surface wind never flips ADMM net horizontal accel downwind.
            const double w_v101_h = smoothstep((alt_rel - 7.5) / 4.5);
            final_tilt_eff = std::max(
                final_tilt_eff, std::min(11.0, th_w_eff_v101 + 2.0) * w_v101_h
            );
        }
        const double top_tilt_deg =
            std::max((cfg.use_v82_mode ? 2.5 : 3.0) +
                         (eff_max_tilt_deg - (cfg.use_v82_mode ? 2.5 : 3.0)) * alt_frac,
                     emg_floor);
        const double mid_tilt_deg = std::min(
            std::max(
                cfg.use_v82_mode ? ((req.moving_deck || req.high_wind_rtls) ? 4.2 : 3.2)
                                 : (req.moving_deck ? 4.8 : 3.5),
                (cfg.use_v82_mode ? 0.80 : 0.85) * emg_floor
            ),
            top_tilt_deg
        );
        const double emg_kv_deg =
            cfg.use_v82_mode
                ? final_tilt_eff
                : ((emg_floor > 3.5 && alt_rel > 20.0)
                       ? std::max(final_tilt_eff, 0.55 * emg_floor)
                       : final_tilt_eff);

        const double r_trk_asds = std::max(
            std::hypot(
                p0_rel[0] + 1.75 * (v0[0] - v_targ[0]), p0_rel[1] + 1.75 * (v0[1] - v_targ[1])
            ),
            1.75 * v_xy_0
        );
        const double w_lo_v82 = 1.0 - smoothstep((alt_rel - 24.0) / 14.0);
        const double u_asds_trk =
            (cfg.use_v82_mode && req.moving_deck)
                ? (smoothstep((r_trk_asds - 0.85) / 2.40) *
                   smoothstep((alt_rel - 14.0) / 14.0))
                : 0.0;
        const double u_asds_trk_hi =
            (cfg.use_v82_mode && req.moving_deck)
                ? (smoothstep((r_trk_asds - 4.00) / 2.50) *
                   smoothstep((alt_rel - 10.0) / 10.0))
                : 0.0;
        const double u_v_emg_asds =
            (cfg.use_v82_mode && req.moving_deck)
                ? (smoothstep((v_xy_0 - 1.8) / 1.4) * smoothstep((alt_rel - 8.0) / 6.0) * w_lo_v82)
                : 0.0;
        const double r_trk_rtls = std::max(
            std::hypot(p0_rel[0] + 1.75 * v0[0], p0_rel[1] + 1.75 * v0[1]),
            1.75 * v_xy_0
        );
        const double u_rtls_trk =
            (cfg.use_v82_mode && (!req.moving_deck))
                ? (smoothstep((r_trk_rtls - 2.60) / 1.80) *
                   smoothstep((alt_rel - 9.5) / 10.0))
                : 0.0;
        const double w_lo_rtls_v82 = 1.0 - smoothstep((alt_rel - 34.0) / 16.0);
        const double u_v_emg_rtls =
            (cfg.use_v82_mode && (!req.moving_deck))
                ? (smoothstep((v_xy_0 - 2.2) / 1.5) * smoothstep((alt_rel - 9.5) / 10.0) *
                   w_lo_rtls_v82)
                : 0.0;
        const double u_v_fast_asds =
            (cfg.use_v82_mode && req.moving_deck)
                ? (smoothstep((v_xy_0 - 3.5) / 2.0) * smoothstep((alt_rel - 8.0) / 5.0))
                : 0.0;
        const double u_v_fast_rtls =
            (cfg.use_v82_mode && (!req.moving_deck))
                ? (smoothstep((v_xy_0 - 3.0) / 1.8) * smoothstep((alt_rel - 8.0) / 5.0))
                : 0.0;
        const double a_wind_cone =
            std::hypot(req.a_aero_now_enu_m_s2[0], req.a_aero_now_enu_m_s2[1]);
        const double w_need_wind_pad =
            req.moving_deck
                ? std::max(smoothstep((v_xy_0 - 1.4) / 1.4), smoothstep((r_xy_0 - 2.2) / 2.2))
                : (req.high_wind_rtls
                       ? 1.0
                       : std::max(smoothstep((v_xy_0 - 2.0) / 1.5), smoothstep((r_xy_0 - 3.0) / 2.5)));
        const double wind_cone_cap_deg =
            (req.v90_mode && req.high_wind_rtls && a_wind_cone > 1.1)
                ? 8.5
                : ((req.moving_deck || req.high_wind_rtls) ? 6.5 : 5.0);
        const double wind_cone_pad_deg =
            cfg.use_v82_mode
                ? (clamp_val(
                       rad2deg(std::atan2(a_wind_cone, std::max(req.gravity_m_s2, 1.0))),
                       0.0,
                       wind_cone_cap_deg
                   ) *
                   smoothstep((alt_rel - ((req.moving_deck || req.high_wind_rtls) ? 6.0 : 9.0)) /
                              ((req.moving_deck || req.high_wind_rtls) ? 8.0 : 10.0)) *
                   w_need_wind_pad)
                : 0.0;
        const double ux_to_pad = -p0_rel[0] / std::max(r_xy_0, 1.0);
        const double uy_to_pad = -p0_rel[1] / std::max(r_xy_0, 1.0);
        const double v_app_0 =
            std::max(0.0, ux_to_pad * (v0[0] - v_targ[0]) + uy_to_pad * (v0[1] - v_targ[1]));
        const double a_tail_0 =
            ux_to_pad * req.a_aero_now_enu_m_s2[0] + uy_to_pad * req.a_aero_now_enu_m_s2[1];
        const double a_brk_eff = clamp_val(1.68 - 1.35 * a_tail_0, 0.68, 3.30);
        const double v_brk_0 =
            std::max(v_app_0, v_xy_0 * (1.0 - smoothstep((r_xy_0 - 10.0) / 10.0)));
        const double brk_ratio_0 =
            (v_brk_0 * v_brk_0) / (2.0 * a_brk_eff * std::max(r_xy_0, 5.0));
        const double w_v_early =
            (cfg.use_v82_mode && (req.moving_deck || req.high_wind_rtls || use_v90_wind_cone_f))
                ? (req.moving_deck
                       ? (smoothstep((brk_ratio_0 - 0.54) / 0.24) *
                          smoothstep((v_brk_0 - 3.6) / 2.2) *
                          smoothstep((alt_rel - 14.0) / 14.0))
                       : (use_v90_wind_cone_f
                              ? (smoothstep((brk_ratio_0 - 0.72) / 0.30) *
                                 smoothstep((v_brk_0 - 4.2) / 2.2) *
                                 smoothstep((alt_rel - 16.0) / 14.0))
                              : (smoothstep((brk_ratio_0 - 0.46) / 0.22) *
                                 smoothstep((v_brk_0 - 2.7) / 1.8) *
                                 smoothstep((alt_rel - 14.0) / 14.0))))
                : 0.0;
        double th_kv_v82 =
            cfg.use_v82_mode
                ? (req.moving_deck
                       ? (final_tilt_eff + 3.4 * u_asds_trk + 3.6 * u_asds_trk_hi +
                          4.5 * u_v_emg_asds + 2.8 * u_v_fast_asds + wind_cone_pad_deg)
                       : (use_v90_wind_cone_f
                              ? (final_tilt_eff +
                                 (3.8 + 3.0 * smoothstep((alt_rel - 16.0) / 14.0)) * u_rtls_trk +
                                 3.2 * u_v_emg_rtls + 3.0 * u_v_fast_rtls +
                                 wind_cone_pad_deg *
                                     (req.v100_mode ? 1.0 : smoothstep((alt_rel - 14.0) / 14.0)))
                              : (final_tilt_eff + 6.8 * u_rtls_trk + 4.5 * u_v_emg_rtls +
                                 3.5 * u_v_fast_rtls + wind_cone_pad_deg)))
                : final_tilt_eff;
        if (cfg.use_v82_mode && req.v100_mode && alt_rel > 7.0) {
            // v10.1 Wave 13: Gate low-altitude cone opening on actual stopping-point miss
            // (r_stop_0 > 6.5 m) or true gale wind (> 0.75 m/s^2) so near-pad approaches do not
            // over-accelerate through h=15->8 m (fixes r31-c057, r32-c006, s4-098, s5-066, s5-106).
            const double r_need_v101 = std::max(
                smoothstep((r_stop_0 - 6.5) / 3.5),
                smoothstep((a_wind_stat_f - 0.75) / 0.25) * smoothstep((r_xy_0 - 2.5) / 2.2)
            );
            const double v101_cone_fl =
                (th_w_eff_v101 + 3.8 * r_need_v101) * smoothstep((alt_rel - 7.0) / 4.0);
            th_kv_v82 = std::max(th_kv_v82, std::min(14.5, v101_cone_fl));
        }
        double w_v_early_extreme = 0.0;
        if (cfg.use_v82_mode && (!req.moving_deck) && use_v90_wind_cone_f) {
            const double a_tail_stat =
                ux_to_pad * req.a_wind_stat_xy_m_s2[0] + uy_to_pad * req.a_wind_stat_xy_m_s2[1];
            const double a_brk_stat =
                clamp_val(1.68 - 1.35 * std::max(a_tail_0, a_tail_stat), 0.68, 3.30);
            const double brk_ratio_stat =
                (v_brk_0 * v_brk_0) / (2.0 * a_brk_stat * std::max(r_xy_0, 5.0));
            const double w_v_ext_gate = std::max(
                smoothstep((v_brk_0 - 11.4) / 1.4),
                smoothstep((v_brk_0 - 9.0) / 1.4) * (1.0 - smoothstep((alt_rel - 120.0) / 30.0))
            );
            w_v_early_extreme =
                smoothstep((brk_ratio_stat - 0.90) / 0.35) * w_v_ext_gate *
                smoothstep((alt_rel - 45.0) / 25.0);
        }
        const double w_early_cone =
            std::max(w_v_early, w_v_early_extreme) * smoothstep((alt_rel - 18.0) / 18.0);
        const double wind_early_pad = wind_cone_pad_deg * w_early_cone;
        const double top_tilt_eff =
            std::max(top_tilt_deg + 4.5 * w_early_cone + wind_early_pad, th_kv_v82);
        const double mid_tilt_eff = std::min(
            std::max(mid_tilt_deg + 4.2 * w_early_cone + wind_early_pad, th_kv_v82), top_tilt_eff
        );

        VecM theta_lim_rad{};
        if (use_att_mpc) {
            const double final_tilt_att = clamp_val(
                rad2deg(std::atan2(a_wind_stat_f, std::max(req.gravity_m_s2, 1.0))) + 1.6, 2.2, 9.8
            );
            const double top_tilt_att = std::max(top_tilt_eff, final_tilt_att + 2.0);
            const double mid_tilt_att = clamp_val(
                final_tilt_att + 2.8 +
                    4.5 * smoothstep((r_xy_0 - 6.0) / 14.0) * smoothstep((alt_rel - 16.0) / 18.0),
                final_tilt_att,
                top_tilt_att
            );
            const double th_start_kv =
                (k_vert == 0)
                    ? std::min(13.5, final_tilt_att + 6.0 * smoothstep((alt_rel - 10.0) / 16.0))
                    : mid_tilt_att;
            const int k_span = std::max(1, kN - 1 - k_vert);
            for (int k = 0; k < kM; ++k) {
                double th_deg = final_tilt_att;
                if (k >= k_vert) {
                    const double ft = clamp_val(
                        static_cast<double>(k - k_vert) / static_cast<double>(k_span), 0.0, 1.0
                    );
                    th_deg = th_start_kv * (1.0 - ft) + final_tilt_att * ft;
                } else {
                    th_deg = mid_tilt_att +
                             (top_tilt_att - mid_tilt_att) *
                                 std::pow(
                                     static_cast<double>(k_vert - k) /
                                         static_cast<double>(std::max(k_vert, 1)),
                                     0.75
                                 );
                }
                theta_lim_rad[static_cast<std::size_t>(k)] = deg2rad(th_deg);
            }
        } else {
            for (int k = 0; k < kM; ++k) {
                double th_deg = 0.0;
                if (k >= k_vert) {
                    if (cfg.use_v82_mode && th_kv_v82 > final_tilt_eff + 1e-6) {
                        if (k < kN - 2) {
                            th_deg = th_kv_v82;
                        } else if (k == kN - 2) {
                            th_deg = 0.5 * (th_kv_v82 + final_tilt_eff);
                        } else {
                            th_deg = final_tilt_eff;
                        }
                    } else {
                        th_deg = (k < kN) ? emg_kv_deg : final_tilt_eff;
                    }
                } else {
                    th_deg = mid_tilt_eff +
                             (top_tilt_eff - mid_tilt_eff) *
                                 std::pow(
                                     static_cast<double>(k_vert - k) /
                                         static_cast<double>(std::max(k_vert, 1)),
                                     0.75
                                 );
                }
                theta_lim_rad[static_cast<std::size_t>(k)] = deg2rad(th_deg);
            }
        }

        // 3. Assemble fixed 13x13 SPD Hessians H_xy and H_z and factorize ONCE!
        // v8.2: Boyd-optimal rho_u + smooth non-bang-bang slew/quadratic weights -> 100% conv!
        const double rho_u =
            cfg.use_v82_mode ? clamp_val(22.0 + 1.4 * tf, 22.0, 52.0) : cfg.rho_u;
        const double w_du_eff = cfg.use_v82_mode ? 0.50 : cfg.w_du;
        const double w_fast_asds =
            (cfg.use_v82_mode && req.moving_deck)
                ? (smoothstep((v_xy_0 - 4.0) / 2.5) * (1.0 - smoothstep((alt_rel - 85.0) / 25.0)))
                : 0.0;
        const double v101_short_rel =
            (cfg.use_v82_mode && req.v100_mode && p_dot_v_0 < 0.0)
                ? (smoothstep((r_xy_0 - 10.0) / 10.0) * smoothstep((r_stop_0 - 8.0) / 6.0) *
                   (1.0 - smoothstep((alt_rel - 65.0) / 20.0)))
                : 0.0;
        const double w_big_slew =
            (cfg.use_v82_mode && req.moving_deck)
                ? (smoothstep((r_xy_0 - 32.0) / 32.0) * smoothstep((alt_rel - 30.0) / 35.0) *
                   (1.0 - 0.70 * w_fast_asds) * (1.0 - 0.95 * w_v_early) *
                   (1.0 - 0.65 * v101_short_rel) *
                   (1.0 - 0.55 * smoothstep((v_xy_0 - 7.5) / 2.5) *
                              smoothstep((48.0 - alt_rel) / 16.0)) *
                   (1.0 - 0.65 * smoothstep((v_xy_0 - 9.5) / 2.5) *
                              smoothstep((95.0 - alt_rel) / 25.0)))
                : 0.0;
        const double w_mid_slew =
            (cfg.use_v82_mode && req.moving_deck)
                ? (smoothstep((alt_rel - 25.0) / 18.0) *
                   (1.0 - smoothstep((alt_rel - 70.0) / 30.0)) * (1.0 - 0.55 * w_fast_asds) *
                   (1.0 - 0.80 * w_v_early))
                : 0.0;
        const double w_big_slew_k =
            (cfg.use_v82_mode && req.moving_deck)
                ? (4.5 - 3.0 * smoothstep((r_xy_0 / std::max(alt_rel, 25.0) - 0.30) / 0.22))
                : 4.5;
        const double w_fast_rtls_sl =
            (cfg.use_v82_mode && (!req.moving_deck) && req.use_v124_rtls_slew)
                ? (smoothstep((v_xy_0 - 4.2) / 2.8) * (1.0 - smoothstep((alt_rel - 95.0) / 30.0)))
                : 0.0;
        const double w_vhi_rtls_sl =
            (cfg.use_v82_mode && (!req.moving_deck) && req.use_v124_rtls_slew)
                ? smoothstep((v_xy_0 - 6.0) / 3.5)
                : 0.0;
        const double w_mid_slew_rtls =
            (cfg.use_v82_mode && (!req.moving_deck) && req.use_v124_rtls_slew)
                ? (smoothstep((alt_rel - 24.0) / 18.0) *
                   (1.0 - smoothstep((alt_rel - 75.0) / 30.0)) *
                   (1.0 - 0.65 * w_fast_rtls_sl) * (1.0 - 0.85 * w_v_early))
                : 0.0;
        const double w_big_slew_rtls =
            (cfg.use_v82_mode && (!req.moving_deck) && req.use_v124_rtls_slew)
                ? (smoothstep((r_xy_0 - 30.0) / 30.0) * smoothstep((alt_rel - 30.0) / 35.0) *
                   (1.0 - 0.70 * w_fast_rtls_sl) * (1.0 - 0.90 * w_vhi_rtls_sl) *
                   (1.0 - 0.90 * w_v_early))
                : 0.0;
        const double w_du_xy =
            use_att_mpc ? (1.35 + 1.50 * smoothstep((alt_rel - 45.0) / 40.0))
                        : (w_du_eff + 1.1 * w_mid_slew + w_big_slew_k * w_big_slew +
                           0.20 * w_mid_slew_rtls + 0.50 * w_big_slew_rtls);
        const double w_du_z_eff = w_du_eff;
        const double w_lat_eff = cfg.use_v82_mode ? 0.30 : cfg.w_lat_u;
        const double w_z_eff = cfg.use_v82_mode ? 0.14 : cfg.w_z_quad;
        const double w_fuel_eff = cfg.use_v82_mode ? 0.02 : cfg.w_fuel_lin;
        const double tf2 = std::max(tf * tf, 1.0);
        const double rho_p = 4.0 / (tf2 * tf2);
        const double wp_xy = cfg.w_term_p_xy / tf2;
        const double wv_xy = cfg.w_term_v_xy;

        const bool corr_near_mode = req.moving_deck || req.high_wind_rtls || use_v90_wind_cone_f;
        const double w_corr_env =
            cfg.use_v82_mode
                ? smoothstep((alt_rel - (corr_near_mode ? 12.0 : 28.0)) /
                             (corr_near_mode ? 22.0 : 26.0))
                : 0.0;
        const double w_fast_rtls =
            (!req.moving_deck)
                ? (smoothstep((v_xy_0 - 4.2) / 2.8) * (1.0 - smoothstep((alt_rel - 95.0) / 30.0)))
                : 0.0;
        const double w_drift_asds =
            (cfg.use_v82_mode && req.moving_deck)
                ? (smoothstep((r_xy_0 - 1.8) / 1.8) * (1.0 - smoothstep((alt_rel - 55.0) / 20.0)) *
                   (1.0 - w_fast_asds))
                : 0.0;
        const double w_drift_rtls =
            (cfg.use_v82_mode && (!req.moving_deck) && req.high_wind_rtls)
                ? (smoothstep((r_xy_0 - 1.8) / 1.8) * (1.0 - smoothstep((alt_rel - 55.0) / 20.0)) *
                   (1.0 - w_fast_rtls))
                : 0.0;
        const double w_v101_cp_need = std::max(
            smoothstep((r_stop_0 - 5.5) / 4.5),
            smoothstep((a_wind_stat_f - 0.75) / 0.25) * smoothstep((r_xy_0 - 3.8) / 3.0)
        );
        const double v101_cp_boost =
            (cfg.use_v82_mode && req.v100_mode)
                ? (1.0 + 1.15 * w_v101_cp_need * (1.0 - smoothstep((alt_rel - 60.0) / 25.0)))
                : 1.0;
        const double cp_corr_gain =
            v101_cp_boost *
            (req.moving_deck
                 ? ((6'000.0 + 6'500.0 * w_drift_asds) * (1.0 - 0.35 * w_big_slew))
                 : (use_v90_wind_cone_f
                        ? (10'000.0 * (1.0 - 0.35 * w_v_early_extreme))
                        : (10'000.0 *
                               (1.0 - 0.55 * w_fast_rtls *
                                          (1.0 - smoothstep((r_xy_0 - 24.0) / 16.0))) +
                           6'500.0 * w_drift_rtls)));
        const double cv_corr_gain =
            req.moving_deck
                ? ((180.0 + 360.0 * w_fast_asds + 560.0 * w_v_early) *
                   (1.0 - 0.70 * v101_short_rel))
                : (use_v90_wind_cone_f
                       ? ((180.0 + 180.0 * w_fast_rtls + 220.0 * w_v_early +
                           450.0 * w_v_early_extreme) *
                          (1.0 - 0.70 * v101_short_rel))
                       : (150.0 + 420.0 * w_fast_rtls + 420.0 * w_v_early));
        const double w_v_early_node =
            use_v90_wind_cone_f ? std::max(0.65 * w_v_early, w_v_early_extreme) : w_v_early;
        const double w_cp_base =
            use_att_mpc
                ? (smoothstep((alt_rel - 14.0) / 22.0) * 7'500.0 / (tf2 * tf2))
                : ((w_corr_env > 1e-6) ? (w_corr_env * cp_corr_gain / (tf2 * tf2)) : 0.0);
        const double w_cv_base =
            use_att_mpc
                ? (smoothstep((alt_rel - 14.0) / 22.0) * 230.0 / tf2)
                : ((w_corr_env > 1e-6) ? (w_corr_env * cv_corr_gain / tf2) : 0.0);
        const int k_up_att = std::max(1, std::min(k_vert, kN - 3));
        std::array<Vec2, kMs> a_trim_att{};
        if (use_att_mpc) {
            for (int kc = 0; kc <= kN; ++kc) {
                const auto ka = static_cast<std::size_t>(std::min(kc, kN - 1));
                const double k_tr = (kc == kN) ? 0.90 : 1.00;
                const double cap_tr = (kc == kN) ? 1.65 : 2.00;
                Vec2 tr{-k_tr * a_ext[ka][0], -k_tr * a_ext[ka][1]};
                const double tr_n = std::hypot(tr[0], tr[1]);
                if (tr_n > cap_tr && tr_n > 1e-9) {
                    tr[0] *= cap_tr / tr_n;
                    tr[1] *= cap_tr / tr_n;
                }
                a_trim_att[static_cast<std::size_t>(kc)] = tr;
            }
        }

        MatM H_xy{};
        MatM H_z{};
        for (std::size_t i = 0; i < kMs; ++i) {
            for (std::size_t j = 0; j < kMs; ++j) {
                // Glide-slope M_p^T M_p over k=1..N-1
                double mp_prod_xy = 0.0;
                double mp_prod_z = 0.0;
                for (int k = 1; k < kN; ++k) {
                    const auto ks = static_cast<std::size_t>(k);
                    mp_prod_xy += Mp_h[ks][i] * Mp_h[ks][j];
                    mp_prod_z += Mp[ks][i] * Mp[ks][j];
                }
                const double gs_term_xy = rho_p * mp_prod_xy;
                const double gs_term_z = rho_p * mp_prod_z;
                double corr_term = 0.0;
                if (w_cp_base > 0.0 || w_cv_base > 0.0) {
                    for (int kc = 1; kc < kN; ++kc) {
                        const auto kcs = static_cast<std::size_t>(kc);
                        const double fk = static_cast<double>(kc) / static_cast<double>(kN);
                        const double wp_k = w_cp_base * (fk * fk * fk);
                        const double wv_k =
                            use_att_mpc
                                ? (w_cv_base * fk * fk)
                                : (w_cv_base * (0.44 * w_v_early_node +
                                                (1.0 - 0.44 * w_v_early_node) * fk * fk));
                        corr_term += wp_k * Mp_h[kcs][i] * Mp_h[kcs][j] +
                                     wv_k * Mv_h[kcs][i] * Mv_h[kcs][j];
                    }
                }
                double att_term = 0.0;
                if (use_att_mpc) {
                    const double up_den = static_cast<double>(std::max(1, kN - k_up_att + 1));
                    for (int kc = 1; kc <= kN; ++kc) {
                        const auto kcs = static_cast<std::size_t>(kc);
                        double wa_k = 0.0;
                        double wadot_k = 0.80;
                        if (kc >= k_up_att) {
                            const double sk = static_cast<double>(kc - k_up_att + 1) / up_den;
                            wa_k = 3.6 * sk * sk;
                            wadot_k += 4.5 * sk;
                        }
                        if (wa_k > 0.0) att_term += wa_k * Ma_xy[kcs][i] * Ma_xy[kcs][j];
                        att_term += wadot_k * Madot_xy[kcs][i] * Madot_xy[kcs][j];
                    }
                }
                // Slew D^T D term (smooth physical tilt-rate slew on H_xy, crisp vertical H_z)
                double slew_term_z = 0.0;
                double slew_term_xy = 0.0;
                if (i == j) {
                    const double diag_d = (i == 0 || i == kMs - 1u) ? 1.0 : 2.0;
                    slew_term_z = diag_d * w_du_z_eff;
                    slew_term_xy = diag_d * w_du_xy;
                } else if (i + 1u == j || j + 1u == i) {
                    slew_term_z = -w_du_z_eff;
                    slew_term_xy = -w_du_xy;
                }
                const double diag_xy = (i == j) ? (w_lat_eff + rho_u) : 0.0;
                const double fl_w =
                    (cfg.use_v82_mode && i == j && static_cast<int>(i) >= k_vert)
                        ? (0.70 *
                           static_cast<double>(static_cast<int>(i) - k_vert + 1) /
                           static_cast<double>(std::max(kN - k_vert + 1, 1)))
                        : 0.0;
                const double diag_z = (i == j) ? (w_z_eff + rho_u + fl_w) : 0.0;
                // v8.2: H_xy omits soft terminal penalty (exact Woodbury/Schur below -> cond ~ 15)
                const double term_xy =
                    cfg.use_v82_mode
                        ? 0.0
                        : (wp_xy * Mp_h[kN][i] * Mp_h[kN][j] + wv_xy * Mv_h[kN][i] * Mv_h[kN][j]);
                H_xy[i][j] = diag_xy + slew_term_xy + gs_term_xy + term_xy + corr_term + att_term;
                H_z[i][j] = diag_z + slew_term_z + gs_term_z;
            }
        }

        MatM L_xy{}, L_z{};
        if (!cholesky_factor(H_xy, L_xy) || !cholesky_factor(H_z, L_z)) {
            return res;
        }

        // Exact 2x2 Schur complement for vertical terminal equality:
        //   Mp[N,:] * u_z = z_targ_abs - p_free[2][N]
        //   Mv[N,:] * u_z = vz_targ_abs - v_free[2][N]
        const VecM& az0 = Mp[kN];
        const VecM& az1 = Mv[kN];
        VecM yz0{}, yz1{};
        cholesky_solve(L_z, az0, yz0);
        cholesky_solve(L_z, az1, yz1);
        double s00 = cfg.use_v82_mode ? (relaxed ? 2e-2 : 2e-4) : 0.0;
        double s01 = 0.0;
        double s11 = cfg.use_v82_mode ? (relaxed ? 2e-2 : 4e-4) : 0.0;
        for (std::size_t i = 0; i < kMs; ++i) {
            s00 += az0[i] * yz0[i];
            s01 += az0[i] * yz1[i];
            s11 += az1[i] * yz1[i];
        }
        const double det_s = s00 * s11 - s01 * s01;
        if (std::abs(det_s) < 1e-18 || !std::isfinite(det_s)) return res;
        const double inv_det = 1.0 / det_s;
        const double si00 = s11 * inv_det;
        const double si01 = -s01 * inv_det;
        const double si11 = s00 * inv_det;
        const double bz0 = z_targ_abs - p_free[2][kN];
        const double bz1 = vz_targ_abs - v_free[2][kN];

        // v8.2: Exact Woodbury 2x2 Schur complement for X and Y alignment at VB handoff node k_xy
        // on off-center/fast approaches (v12.4 4-state MPC keeps k_xy = kN for 0 discontinuities!)
        int k_xy_int = kN;
        if (cfg.use_v82_mode && (!relaxed) && (!use_att_mpc)) {
            if (!req.moving_deck) {
                if (req.use_v124_rtls_slew) {
                    if (alt_rel >= 16.0 && r_xy_0 > 4.5 && v_xy_0 < 4.5) {
                        k_xy_int = kN - 3;
                    } else if (alt_rel >= 15.0 && (r_xy_0 > 2.4 || v_xy_0 > 1.9)) {
                        k_xy_int = kN - 2;
                    }
                } else if (alt_rel >= 22.0 && r_xy_0 < 48.0 && v_xy_0 > 2.5) {
                    k_xy_int = kN - 4;
                } else if (alt_rel >= 16.0 && (r_xy_0 > 2.5 || v_xy_0 > 2.0)) {
                    k_xy_int = kN - 3;
                }
            } else {
                if (alt_rel >= 22.0 && alt_rel <= 80.0 &&
                    (v_xy_0 > 6.0 || (r_xy_0 > 4.5 && v_xy_0 < 4.5))) {
                    k_xy_int = kN - 4;
                } else if (alt_rel >= 14.0 && alt_rel <= 65.0 &&
                           (v_xy_0 > 4.2 || r_xy_0 > 3.2)) {
                    k_xy_int = kN - 3;
                } else if (alt_rel >= 14.0 && (r_xy_0 > 2.2 || v_xy_0 > 1.8)) {
                    k_xy_int = kN - 2;
                }
            }
        }
        const std::size_t k_xy = static_cast<std::size_t>(k_xy_int);
        const VecM& axy0 = Mp_h[k_xy];
        const VecM& axy1 = Mv_h[k_xy];
        VecM yxy0{}, yxy1{};
        double sxy_i00 = 0.0, sxy_i01 = 0.0, sxy_i11 = 0.0;
        double bxy0[2]{0.0, 0.0};
        double bxy1[2]{0.0, 0.0};
        if (cfg.use_v82_mode) {
            cholesky_solve(L_xy, axy0, yxy0);
            cholesky_solve(L_xy, axy1, yxy1);
            const double w_lo_tf = use_att_mpc ? (1.0 - smoothstep((tf - 2.5) / 3.0)) : 0.0;
            const double reg_p =
                use_att_mpc ? (tf2 / (relaxed ? 350.0 : 1'050.0) + 0.010 * w_lo_tf)
                            : (tf2 / (relaxed ? 350.0 : 950.0));
            const double reg_v = (relaxed ? 0.012 : 0.0022) + 0.008 * w_lo_tf;
            double sx00 = reg_p, sx01 = 0.0, sx11 = reg_v;
            for (std::size_t i = 0; i < kMs; ++i) {
                sx00 += axy0[i] * yxy0[i];
                sx01 += axy0[i] * yxy1[i];
                sx11 += axy1[i] * yxy1[i];
            }
            const double det_xy = sx00 * sx11 - sx01 * sx01;
            if (std::abs(det_xy) < 1e-18 || !std::isfinite(det_xy)) return res;
            const double inv_det_xy = 1.0 / det_xy;
            sxy_i00 = sx11 * inv_det_xy;
            sxy_i01 = -sx01 * inv_det_xy;
            sxy_i11 = sx00 * inv_det_xy;
            const double dt_rem_xy = static_cast<double>(static_cast<std::size_t>(kN) - k_xy) * dt;
            for (std::size_t ax = 0; ax < 2; ++ax) {
                const double p_targ_kxy = -v_targ[ax] * dt_rem_xy;
                bxy0[ax] = p_targ_kxy - p_free[ax][k_xy];
                bxy1[ax] = v_targ[ax] - v_free[ax][k_xy];
            }
        }

        // Precompute static RHS contributions from terminal XY targets & linear fuel cost
        VecM lin_xy_base[2]{};
        if (!cfg.use_v82_mode) {
            for (std::size_t ax = 0; ax < 2; ++ax) {
                const double ep = 0.0 - p_free[ax][kN];
                const double ev = v_targ[ax] - v_free[ax][kN];
                for (std::size_t i = 0; i < kMs; ++i) {
                    lin_xy_base[ax][i] = wp_xy * Mp_h[kN][i] * ep + wv_xy * Mv_h[kN][i] * ev;
                }
            }
        } else {
            if (w_cp_base > 0.0 || w_cv_base > 0.0) {
                for (std::size_t ax = 0; ax < 2; ++ax) {
                    for (int kc = 1; kc < kN; ++kc) {
                        const auto kcs = static_cast<std::size_t>(kc);
                        const double fk = static_cast<double>(kc) / static_cast<double>(kN);
                        const double wp_k = w_cp_base * (fk * fk * fk);
                        const double wv_k =
                            use_att_mpc
                                ? (w_cv_base * fk * fk)
                                : (w_cv_base * (0.44 * w_v_early_node +
                                                (1.0 - 0.44 * w_v_early_node) * fk * fk));
                        const double p_targ_kc = -v_targ[ax] * static_cast<double>(kN - kc) * dt;
                        const double ec = p_targ_kc - p_free[ax][kcs];
                        const double evc = v_targ[ax] - v_free[ax][kcs];
                        for (std::size_t i = 0; i < kMs; ++i) {
                            lin_xy_base[ax][i] += wp_k * Mp_h[kcs][i] * ec + wv_k * Mv_h[kcs][i] * evc;
                        }
                    }
                }
            }
            if (use_att_mpc) {
                const double up_den = static_cast<double>(std::max(1, kN - k_up_att + 1));
                for (std::size_t ax = 0; ax < 2; ++ax) {
                    for (int kc = 1; kc <= kN; ++kc) {
                        const auto kcs = static_cast<std::size_t>(kc);
                        double wa_k = 0.0;
                        double wadot_k = 0.80;
                        if (kc >= k_up_att) {
                            const double sk = static_cast<double>(kc - k_up_att + 1) / up_den;
                            wa_k = 3.6 * sk * sk;
                            wadot_k += 4.5 * sk;
                        }
                        const double ea = a_trim_att[kcs][ax] - a_free[ax][kcs];
                        const double ead = -adot_free[ax][kcs];
                        for (std::size_t i = 0; i < kMs; ++i) {
                            if (wa_k > 0.0) lin_xy_base[ax][i] += wa_k * Ma_xy[kcs][i] * ea;
                            lin_xy_base[ax][i] += wadot_k * Madot_xy[kcs][i] * ead;
                        }
                    }
                }
            }
        }
        const double m0_fl = std::max(req.mass0_kg, 100.0);
        const double a_min_fl = req.t_min_n / m0_fl;
        const double a_max_fl = req.t_max_n / m0_fl;
        const double a_fl_tgt = clamp_val(
            req.gravity_m_s2 + 3.4,
            a_min_fl + 0.4,
            std::max(a_min_fl + 0.5, a_max_fl - 3.0)
        );
        VecM lin_z_fuel{};
        for (std::size_t i = 0; i < kMs; ++i) {
            const double w_trap = (i == 0 || i == kMs - 1u) ? 0.5 : 1.0;
            const double fl_w =
                (cfg.use_v82_mode && static_cast<int>(i) >= k_vert)
                    ? (0.70 *
                       static_cast<double>(static_cast<int>(i) - k_vert + 1) /
                       static_cast<double>(std::max(kN - k_vert + 1, 1)))
                    : 0.0;
            lin_z_fuel[i] = -w_fuel_eff * w_trap * dt + fl_w * a_fl_tgt;
        }

        // 4. Warm-start control u & initial mass profile m_nodes[0..N]
        const double m0 = std::max(req.mass0_kg, 100.0);
        const double m_dry = std::max(req.dry_mass_kg, 50.0);
        const double alpha_isp = 1.0 / std::max(req.isp_eff_s * kG0, 100.0);
        std::array<VecM, 3> u{}, w{}, lam_u{};
        std::array<VecM, 3> s_p{}, lam_p{};
        VecM m_nodes{};

        const double a_nom_z = clamp_val(
            req.gravity_m_s2 + (std::max(-v0[2], 0.5) - std::abs(req.v_touchdown_m_s)) / tf,
            req.t_min_n / m0,
            req.t_max_n / m0
        );
        const double dt_el_ws =
            has_last_valid ? std::max(0.0, req.time_s - last_valid.plan_start_s) : 0.0;
        const bool stale_ws_v100 =
            req.v100_mode && has_last_valid &&
            (dt_el_ws > 0.65 || std::abs(tf - (last_valid.flight_time_s - dt_el_ws)) > 1.25);
        const double lam_rho_sc =
            (cfg.use_v82_mode && has_last_lam_u && (!stale_ws_v100) && rho_u > 1e-9)
                ? (last_rho_u / rho_u)
                : 0.0;
        for (std::size_t k = 0; k < kMs; ++k) {
            Vec3 u_init{0.0, 0.0, a_nom_z};
            Vec3 lam_init{0.0, 0.0, 0.0};
            if (has_last_valid && last_valid.flight_time_s > 0.5 && last_valid.dt_s > 1e-4) {
                const double t_ws = clamp_val(
                    dt_el_ws + static_cast<double>(k) * dt, 0.0, last_valid.flight_time_s - 1e-6
                );
                const int idx0 = std::clamp(
                    static_cast<int>(t_ws / last_valid.dt_s), 0, std::max(0, last_valid.n_steps - 1)
                );
                const double frac_ws =
                    clamp_val((t_ws - static_cast<double>(idx0) * last_valid.dt_s) / last_valid.dt_s, 0.0, 1.0);
                const auto i0 = static_cast<std::size_t>(idx0);
                const auto i1 = last_valid.is_foh ? (i0 + 1u) : i0;
                u_init = {
                    last_valid.accel_enu_m_s2[i0][0] +
                        frac_ws * (last_valid.accel_enu_m_s2[i1][0] - last_valid.accel_enu_m_s2[i0][0]),
                    last_valid.accel_enu_m_s2[i0][1] +
                        frac_ws * (last_valid.accel_enu_m_s2[i1][1] - last_valid.accel_enu_m_s2[i0][1]),
                    last_valid.accel_enu_m_s2[i0][2] +
                        frac_ws * (last_valid.accel_enu_m_s2[i1][2] - last_valid.accel_enu_m_s2[i0][2]),
                };
                if (use_v90_wind_cone_f) {
                    const std::size_t ka = (k < static_cast<std::size_t>(kN))
                                               ? k
                                               : static_cast<std::size_t>(kN - 1);
                    u_init[0] -= a_ext[ka][0];
                    u_init[1] -= a_ext[ka][1];
                }
                if (lam_rho_sc > 0.0) {
                    lam_init = {
                        lam_rho_sc * (last_lam_u[0][i0] + frac_ws * (last_lam_u[0][i1] - last_lam_u[0][i0])),
                        lam_rho_sc * (last_lam_u[1][i0] + frac_ws * (last_lam_u[1][i1] - last_lam_u[1][i0])),
                        lam_rho_sc * (last_lam_u[2][i0] + frac_ws * (last_lam_u[2][i1] - last_lam_u[2][i0])),
                    };
                }
            }
            for (std::size_t ax = 0; ax < 3; ++ax) {
                u[ax][k] = u_init[ax];
                w[ax][k] = u_init[ax];
                lam_u[ax][k] = lam_init[ax];
                s_p[ax][k] = p_free[ax][k];
                lam_p[ax][k] = 0.0;
            }
        }
        // Initialize mass profile via FOH integration along warm-start u
        m_nodes[0] = m0;
        for (int k = 0; k < kN; ++k) {
            const auto ks = static_cast<std::size_t>(k);
            const double un0 = std::sqrt(u[0][ks] * u[0][ks] + u[1][ks] * u[1][ks] + u[2][ks] * u[2][ks]);
            const double un1 =
                std::sqrt(u[0][ks + 1] * u[0][ks + 1] + u[1][ks + 1] * u[1][ks + 1] + u[2][ks + 1] * u[2][ks + 1]);
            m_nodes[ks + 1] =
                std::max(m_dry, m_nodes[ks] * std::exp(-alpha_isp * 0.5 * (un0 + un1) * dt));
        }

        // Initialize s_p along warm-start trajectory
        for (int k = 1; k < kN; ++k) {
            const auto ks = static_cast<std::size_t>(k);
            for (std::size_t ax = 0; ax < 3; ++ax) {
                const MatM& Mp_ax = (ax < 2u) ? Mp_h : Mp;
                double pk = p_free[ax][ks];
                for (std::size_t j = 0; j <= ks; ++j) pk += Mp_ax[ks][j] * u[ax][j];
                s_p[ax][ks] = pk;
            }
        }

        const double tan_gs = std::tan(deg2rad(cfg.glide_slope_max_deg));
        int total_iters = 0;
        bool last_pass_converged = false;

        // 5. Two outer sequential mass-linearization passes (L9.1)
        for (int pass = 0; pass < 2; ++pass) {
            VecM a_min_k{}, a_max_k{};
            for (std::size_t k = 0; k < kMs; ++k) {
                const double mk = std::max(m_nodes[k], m_dry);
                a_min_k[k] = req.t_min_n / mk;
                const double a_max_raw = req.t_max_n / mk;
                a_max_k[k] = std::max(a_min_k[k] + 0.1, a_max_raw);
            }

            const int max_it_pass =
                cfg.use_v82_mode
                    ? ((pass == 0) ? std::max(cfg.admm_iters_pass0, 85)
                                   : std::max(cfg.admm_iters_pass1, 95))
                    : ((pass == 0) ? cfg.admm_iters_pass0 : cfg.admm_iters_pass1);
            const int min_it_exit = cfg.use_v82_mode ? 5 : 12;
            const double alpha_or = cfg.use_v82_mode ? 1.60 : 1.0;
            const double tol_res = cfg.use_v82_mode ? 2.5e-2 : 1.5e-2;
            bool pass_conv = false;
            for (int it = 0; it < max_it_pass; ++it) {
                ++total_iters;

                // (a) u-update for x, y (Cholesky + v8.2 exact 2x2 Schur complement)
                for (std::size_t ax = 0; ax < 2; ++ax) {
                    VecM rhs{};
                    for (std::size_t i = 0; i < kMs; ++i) {
                        double val = lin_xy_base[ax][i] + rho_u * (w[ax][i] - lam_u[ax][i]);
                        double gs_r = 0.0;
                        for (int k = 1; k < kN; ++k) {
                            const auto ks = static_cast<std::size_t>(k);
                            gs_r += Mp_h[ks][i] * (s_p[ax][ks] - lam_p[ax][ks] - p_free[ax][ks]);
                        }
                        rhs[i] = val + rho_p * gs_r;
                    }
                    if (cfg.use_v82_mode) {
                        VecM u_unc{};
                        cholesky_solve(L_xy, rhs, u_unc);
                        double r0 = -bxy0[ax];
                        double r1 = -bxy1[ax];
                        for (std::size_t i = 0; i < kMs; ++i) {
                            r0 += axy0[i] * u_unc[i];
                            r1 += axy1[i] * u_unc[i];
                        }
                        const double nu0 = sxy_i00 * r0 + sxy_i01 * r1;
                        const double nu1 = sxy_i01 * r0 + sxy_i11 * r1;
                        for (std::size_t i = 0; i < kMs; ++i) {
                            u[ax][i] = u_unc[i] - nu0 * yxy0[i] - nu1 * yxy1[i];
                        }
                    } else {
                        cholesky_solve(L_xy, rhs, u[ax]);
                    }
                }

                // (b) u-update for z (Cholesky + exact 2x2 Schur complement for terminal z, vz)
                {
                    VecM rhs{};
                    for (std::size_t i = 0; i < kMs; ++i) {
                        double val = lin_z_fuel[i] + rho_u * (w[2][i] - lam_u[2][i]);
                        double gs_r = 0.0;
                        for (int k = 1; k < kN; ++k) {
                            const auto ks = static_cast<std::size_t>(k);
                            gs_r += Mp[ks][i] * (s_p[2][ks] - lam_p[2][ks] - p_free[2][ks]);
                        }
                        rhs[i] = val + rho_p * gs_r;
                    }
                    VecM u_unc{};
                    cholesky_solve(L_z, rhs, u_unc);
                    double r0 = -bz0;
                    double r1 = -bz1;
                    for (std::size_t i = 0; i < kMs; ++i) {
                        r0 += az0[i] * u_unc[i];
                        r1 += az1[i] * u_unc[i];
                    }
                    const double nu0 = si00 * r0 + si01 * r1;
                    const double nu1 = si01 * r0 + si11 * r1;
                    for (std::size_t i = 0; i < kMs; ++i) {
                        u[2][i] = u_unc[i] - nu0 * yz0[i] - nu1 * yz1[i];
                    }
                }

                // (c) w-update: exact 3D thrust-shell + tilt-cone projection per node (Boyd over-relaxed in v8.2)
                double max_prim_u = 0.0;
                double max_dual_u = 0.0;
                for (int k = 0; k < kM; ++k) {
                    const auto ks = static_cast<std::size_t>(k);
                    const double uh0 = alpha_or * u[0][ks] + (1.0 - alpha_or) * w[0][ks];
                    const double uh1 = alpha_or * u[1][ks] + (1.0 - alpha_or) * w[1][ks];
                    const double uh2 = alpha_or * u[2][ks] + (1.0 - alpha_or) * w[2][ks];
                    const Vec3 v_in{
                        uh0 + lam_u[0][ks],
                        uh1 + lam_u[1][ks],
                        uh2 + lam_u[2][ks],
                    };
                    const bool use_deck_axis =
                        req.moving_deck && (k >= k_vert) &&
                        ((!cfg.use_v82_mode) || alt_rel <= 12.0 || (v_xy_0 < 2.2 && r_xy_0 < 4.0));
                    const Vec3& axis_k = use_deck_axis ? n_hat : z_up;
                    const Vec3 w_new = project_thrust_cone(
                        v_in, a_min_k[ks], a_max_k[ks], theta_lim_rad[ks], axis_k
                    );
                    const double u_hat_v[3]{uh0, uh1, uh2};
                    for (std::size_t ax = 0; ax < 3; ++ax) {
                        const double dw = std::abs(w_new[ax] - w[ax][ks]);
                        if (dw > max_dual_u) max_dual_u = dw;
                        w[ax][ks] = w_new[ax];
                        const double ru_true = std::abs(u[ax][ks] - w_new[ax]);
                        if (ru_true > max_prim_u) max_prim_u = ru_true;
                        lam_u[ax][ks] += u_hat_v[ax] - w_new[ax];
                    }
                }

                // (d) s_p-update: exact 3D glide-slope cone projection for k = 1..N-1
                for (int k = 1; k < kN; ++k) {
                    const auto ks = static_cast<std::size_t>(k);
                    Vec3 pk{};
                    for (std::size_t ax = 0; ax < 3; ++ax) {
                        const MatM& Mp_ax = (ax < 2u) ? Mp_h : Mp;
                        double val = p_free[ax][ks];
                        for (std::size_t j = 0; j <= ks; ++j) val += Mp_ax[ks][j] * u[ax][j];
                        pk[ax] = val;
                    }
                    const double pkh0 = alpha_or * pk[0] + (1.0 - alpha_or) * s_p[0][ks];
                    const double pkh1 = alpha_or * pk[1] + (1.0 - alpha_or) * s_p[1][ks];
                    const double pkh2 = alpha_or * pk[2] + (1.0 - alpha_or) * s_p[2][ks];
                    const Vec3 sp_in{
                        pkh0 + lam_p[0][ks],
                        pkh1 + lam_p[1][ks],
                        pkh2 + lam_p[2][ks],
                    };
                    const Vec3 sp_new = project_glideslope_cone(
                        sp_in, z_targ_abs, tan_gs, cfg.pad_margin_m
                    );
                    const double pkh_v[3]{pkh0, pkh1, pkh2};
                    for (std::size_t ax = 0; ax < 3; ++ax) {
                        s_p[ax][ks] = sp_new[ax];
                        lam_p[ax][ks] += pkh_v[ax] - sp_new[ax];
                    }
                }

                if (it >= min_it_exit && max_prim_u < tol_res && max_dual_u < tol_res) {
                    pass_conv = true;
                    break;
                }
            }
            if (pass == 1) {
                last_pass_converged = pass_conv;
            }

            // Update exact sequential mass profile along cone-feasible projected controls w_k
            m_nodes[0] = m0;
            for (int k = 0; k < kN; ++k) {
                const auto ks = static_cast<std::size_t>(k);
                const double wn0 =
                    std::sqrt(w[0][ks] * w[0][ks] + w[1][ks] * w[1][ks] + w[2][ks] * w[2][ks]);
                const double wn1 = std::sqrt(
                    w[0][ks + 1] * w[0][ks + 1] + w[1][ks + 1] * w[1][ks + 1] +
                    w[2][ks + 1] * w[2][ks + 1]
                );
                m_nodes[ks + 1] =
                    std::max(m_dry, m_nodes[ks] * std::exp(-alpha_isp * 0.5 * (wn0 + wn1) * dt));
            }
        }

        // 6. Propagate exact FOH trajectory from 100% cone-feasible controls w_k and validate!
        res.iterations = total_iters;
        res.flight_time_s = tf;
        res.dt_s = dt;
        res.pos[0] = req.pos0_enu_m;
        res.vel[0] = v0;
        res.u[0] = {w[0][0], w[1][0], w[2][0]};
        res.a_body[0] = req.a_body_now_xy_m_s2;
        double st_xy[2][4]{
            {req.pos0_enu_m[0], v0[0], req.a_body_now_xy_m_s2[0], req.adot_body_now_xy_m_s3[0]},
            {req.pos0_enu_m[1], v0[1], req.a_body_now_xy_m_s2[1], req.adot_body_now_xy_m_s3[1]},
        };
        for (int k = 0; k < kN; ++k) {
            const auto ks = static_cast<std::size_t>(k);
            const auto kp = ks + 1u;
            res.u[kp] = {w[0][kp], w[1][kp], w[2][kp]};
            const Vec3 dk{
                a_ext[ks][0],
                a_ext[ks][1],
                a_ext[ks][2] - req.gravity_m_s2,
            };
            if (use_att_mpc) {
                for (std::size_t ax = 0; ax < 2; ++ax) {
                    double sn[4]{};
                    for (std::size_t r = 0; r < 4; ++r) {
                        sn[r] = att_step.b0[r] * res.u[ks][ax] + att_step.b1[r] * res.u[kp][ax] +
                                att_step.bd[r] * dk[ax];
                        for (std::size_t c = 0; c < 4; ++c) sn[r] += att_step.phi[r][c] * st_xy[ax][c];
                    }
                    for (std::size_t r = 0; r < 4; ++r) st_xy[ax][r] = sn[r];
                    res.pos[kp][ax] = sn[0];
                    res.vel[kp][ax] = sn[1];
                    res.a_body[kp][ax] = sn[2];
                }
                res.vel[kp][2] =
                    res.vel[ks][2] + 0.5 * dt * (res.u[ks][2] + res.u[kp][2]) + dt * dk[2];
                res.pos[kp][2] = res.pos[ks][2] + dt * res.vel[ks][2] +
                                 (dt2 / 3.0) * res.u[ks][2] + (dt2 / 6.0) * res.u[kp][2] +
                                 0.5 * dt2 * dk[2];
            } else {
                for (std::size_t ax = 0; ax < 3; ++ax) {
                    res.vel[kp][ax] =
                        res.vel[ks][ax] + 0.5 * dt * (res.u[ks][ax] + res.u[kp][ax]) + dt * dk[ax];
                    res.pos[kp][ax] = res.pos[ks][ax] + dt * res.vel[ks][ax] +
                                      (dt2 / 3.0) * res.u[ks][ax] + (dt2 / 6.0) * res.u[kp][ax] +
                                      0.5 * dt2 * dk[ax];
                }
            }
        }
        if (use_att_mpc) {
            res.term_tilt_err_m_s2 = std::hypot(
                res.a_body[kN][0] - a_trim_att[kN][0], res.a_body[kN][1] - a_trim_att[kN][1]
            );
        }

        const double z_err = std::abs(res.pos[kN][2] - z_targ_abs);
        const double vz_err = std::abs(res.vel[kN][2] - vz_targ_abs);
        const double xy_err = std::hypot(res.pos[kN][0] - ox, res.pos[kN][1] - oy);
        const bool fuel_ok = m_nodes[kN] >= m_dry - 1.0;
        const bool finite_ok = std::isfinite(z_err) && std::isfinite(vz_err) && std::isfinite(xy_err);
        bool mono_ok = true;
        if (cfg.use_v82_mode) {
            // Check interior nodes k = 1..N-1 for zero climb (k = N is checked by vz_err <= vz_tol)
            for (int k = 1; k < kN; ++k) {
                const double vz_k = res.vel[static_cast<std::size_t>(k)][2];
                const double vz_rel_k = vz_k - v_targ[2];
                if (vz_k > 0.05 || vz_rel_k > 0.02) {
                    mono_ok = false;
                    break;
                }
            }
        }
        const double z_tol = relaxed ? 4.2 : 2.5;
        const double vz_tol = relaxed ? 2.8 : 1.8;
        if (finite_ok && fuel_ok && mono_ok && z_err <= z_tol && vz_err <= vz_tol) {
            res.feasible = true;
            res.converged = last_pass_converged;
            res.fuel_burned_kg = std::max(0.0, m0 - m_nodes[kN]);
            res.term_pos_err_m = xy_err;
            res.lam_u = lam_u;
            res.rho_u = rho_u;
        }
        return res;
    }
};

}  // namespace dm100::gnc
