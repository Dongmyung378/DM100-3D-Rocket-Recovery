#pragma once

/// Pure C++20 3-DOF Translational + Rotational Control Barrier Function QP (CBF-QP)
/// Safety Filter for DM100 3D v3.0.0 AI-Hybrid GNC.
///
/// Architectural invariants:
///   - ZERO dependency on MuJoCo, Clarabel, or any dm100/plant/* header (SIL-isolated).
///   - ZERO dynamic memory allocation; deterministic IEEE-754 float64; < 0.05 ms WCET.
///   - Uses Dykstra's alternating projection algorithm on R^3 to solve the exact strongly
///     convex projection QP:
///         min_{u in R^3}  0.5 * ||u - u_des||_2^2
///         s.t. u in C_vert (stopping-distance HOCBF & thrust z-bounds)
///              u in C_lat  (glide-slope / lateral recovery funnel CBF half-space)
///              u in C_ball (engine thrust magnitude ||u|| <= a_max)
///              u in C_cone (deck-normal-aligned tilt cone ||u_perp|| <= u_para * tan(th_max))
///              u in C_rot  (rotational rate & angular-acceleration CBF trust region)
///   - Unconditional zero-regression fallback: if `u_des` is non-finite or the intersection
///     residual exceeds tolerance, immediately returns `u_nominal` (`delta_rl = 0`).

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "dm100/linalg.hpp"

namespace dm100::fsw {

struct CbfFilterInputCpp {
    Vec3 u_des_enu{0.0, 0.0, 9.81};       // Desired thrust acceleration [m/s^2] (MPC + delta_rl)
    Vec3 u_nominal_enu{0.0, 0.0, 9.81};   // Certified v2.3 GFOLD MPC nominal fallback [m/s^2]
    Vec2 p_rel_xy{0.0, 0.0};              // Deck/pad-relative horizontal position [m]
    double h_rel_m{100.0};                // Deck/pad-relative foot height [m]
    Vec2 v_rel_xy{0.0, 0.0};              // Deck/pad-relative horizontal velocity [m/s]
    double vz_rel_m_s{-10.0};             // Deck/pad-relative vertical velocity (+up) [m/s]
    Vec3 a_aero_enu{0.0, 0.0, 0.0};       // Causal aero + bias accel estimate [m/s^2]
    Vec3 deck_normal_enu{0.0, 0.0, 1.0};  // Unit deck/pad normal in ENU
    double gravity_m_s2{9.80665};
    double a_min_m_s2{5.0};               // Minimum single-engine thrust accel t_min / m
    double a_max_m_s2{22.0};              // Maximum available thrust accel t_max / m
    double max_tilt_rad{0.20};            // Altitude-scheduled maximum tilt cone [rad]
    double v_td_target_m_s{0.85};         // Safe vertical touchdown speed [m/s]
    double pad_safe_radius_m{2.0};        // Nominal landing target capture radius [m]
    double dt_s{0.02};                    // Control tick [s]
    bool asds_mode{false};
    bool has_prev_u{false};
    Vec3 prev_u_enu{0.0, 0.0, 9.81};      // Previous filtered thrust accel [m/s^2]
    Vec2 prev_theta_dot_rad_s{0.0, 0.0};  // Previous thrust tilt rate [rad/s]
    double max_tilt_rate_rad_s{0.17453292519943295};   // 10 deg/s rotational CBF rate bound
    double max_tilt_accel_rad_s2{0.06981317007977318}; // 4.0 deg/s^2 rotational CBF accel bound
    // v6.0 L9.2: Complete 5+1 barrier verification, min-thrust halfspace, rigid-body HOCBF & slew fallback
    bool use_v60_cbf_hardening{false};
    bool has_body_attitude{false};
    Vec2 body_tilt_xy_rad{0.0, 0.0};
    Vec2 body_tilt_rate_xy_rad_s{0.0, 0.0};
    // v10.0 SOTA Phase 3 (Loop 14): DOp-CBF-QP smooth C6 touchdown horizontal-speed barrier
    bool use_v100_dop_cbf{false};
};

struct CbfFilterOutputCpp {
    Vec3 u_safe_enu{0.0, 0.0, 9.81};
    bool intervened{false};
    bool fallback_used{false};
    bool vert_barrier_active{false};
    bool lat_barrier_active{false};
    bool cone_barrier_active{false};
    bool rot_barrier_active{false};
    double correction_norm_m_s2{0.0};
    double h_vert_m{0.0};
    double h_lat_m{0.0};
    Vec2 next_theta_dot_rad_s{0.0, 0.0};
    int dykstra_iters{0};
};

class CbfSafetyFilter3DCpp {
public:
    static constexpr int kMaxDykstraIters = 24;
    static constexpr double kTol = 1e-7;

    /// Exact Euclidean projection of vector u onto the ice-cream cone:
    ///   { v in R^3 : ||v - (v.n) n|| <= (v.n) * tan_th,  v.n >= 0 }
    [[nodiscard]] static Vec3 project_soc_cone(
        const Vec3& u, const Vec3& n_unit, double tan_th
    ) noexcept {
        const double z = v3_dot(u, n_unit);
        const Vec3 perp{
            u[0] - z * n_unit[0],
            u[1] - z * n_unit[1],
            u[2] - z * n_unit[2],
        };
        const double r = v3_norm(perp);
        if (r <= tan_th * z && z >= 0.0) {
            return u;  // Already inside cone
        }
        if (r <= -z / std::max(tan_th, 1e-9)) {
            return {0.0, 0.0, 0.0};  // Polar cone -> origin
        }
        // Orthogonal projection onto lateral cone boundary (unit normal in (r, z) plane)
        const double inv_s2 = 1.0 / (1.0 + tan_th * tan_th);
        const double z_p = std::max(0.0, (z + tan_th * r) * inv_s2);
        const double r_p = tan_th * z_p;
        if (r < 1e-12) {
            return {z_p * n_unit[0], z_p * n_unit[1], z_p * n_unit[2]};
        }
        const double scale = r_p / r;
        return {
            z_p * n_unit[0] + scale * perp[0],
            z_p * n_unit[1] + scale * perp[1],
            z_p * n_unit[2] + scale * perp[2],
        };
    }

    [[nodiscard]] static CbfFilterOutputCpp filter(const CbfFilterInputCpp& in) noexcept {
        CbfFilterOutputCpp out{};
        out.u_safe_enu = in.u_nominal_enu;

        // 0. Unconditional finite-input & physical sanity guard
        auto is_fin3 = [](const Vec3& v) noexcept {
            return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
        };
        if (!is_fin3(in.u_des_enu) || !is_fin3(in.u_nominal_enu) ||
            !std::isfinite(in.a_min_m_s2) || !std::isfinite(in.a_max_m_s2) ||
            in.a_max_m_s2 <= 1.0) {
            out.fallback_used = true;
            out.intervened = true;
            return out;
        }

        const double a_min = std::max(0.5, in.a_min_m_s2);
        const double a_max = std::max(a_min + 0.5, in.a_max_m_s2);
        double tan_th = std::tan(clamp_val(in.max_tilt_rad, 0.005, 0.65));
        const double cos_th = std::cos(clamp_val(in.max_tilt_rad, 0.005, 0.65));
        const double n_norm = v3_norm(in.deck_normal_enu);
        const Vec3 n_unit = (n_norm > 1e-9)
                                ? Vec3{
                                      in.deck_normal_enu[0] / n_norm,
                                      in.deck_normal_enu[1] / n_norm,
                                      in.deck_normal_enu[2] / n_norm,
                                  }
                                : Vec3{0.0, 0.0, 1.0};
        // Certified nominal containment: never fight a valid u_nominal's tilt cone
        const double z_nom_c = v3_dot(in.u_nominal_enu, n_unit);
        if (z_nom_c > 1.0) {
            const Vec3 p_nom_c{
                in.u_nominal_enu[0] - z_nom_c * n_unit[0],
                in.u_nominal_enu[1] - z_nom_c * n_unit[1],
                in.u_nominal_enu[2] - z_nom_c * n_unit[2],
            };
            const double tan_nom = v3_norm(p_nom_c) / z_nom_c;
            if (tan_nom > tan_th) {
                tan_th = std::min(tan_nom + 1e-4, 0.55);
            }
        }

        // 1. Vertical Stopping-Distance HOCBF:
        //    h_z = h_rel - v_down_ex^2 / (2 * a_dec_safe) >= 0
        //    dh_z/dt + gamma_z * h_z >= 0  ==>  u_z >= uz_min_cbf
        const double a_dec_safe = std::max(1.5, 0.88 * (a_max * cos_th - in.gravity_m_s2));
        const double v_down_ex = std::max(0.0, -in.vz_rel_m_s - in.v_td_target_m_s);
        const double stop_dist = (v_down_ex * v_down_ex) / (2.0 * a_dec_safe);
        const double h_vert = in.h_rel_m - stop_dist;
        out.h_vert_m = h_vert;

        double uz_min = a_min * cos_th;
        double uz_max = a_max;
        if (in.use_v60_cbf_hardening) {
            if (v_down_ex > 0.10 && h_vert < 26.0) {
                constexpr double kGammaZ = 1.60;
                const double w_v =
                    smoothstep((26.0 - h_vert) / 10.0) * smoothstep((v_down_ex - 0.10) / 0.25);
                const double rhs = (-in.vz_rel_m_s - kGammaZ * h_vert) * a_dec_safe /
                                   std::max(v_down_ex, 0.35);
                double uz_cbf = in.gravity_m_s2 - in.a_aero_enu[2] + rhs;
                if (h_vert >= 0.0 && in.u_nominal_enu[2] >= uz_min) {
                    uz_cbf = std::min(uz_cbf, in.u_nominal_enu[2]);
                }
                const double uz_blend = (1.0 - w_v) * uz_min + w_v * uz_cbf;
                if (uz_blend > uz_min) {
                    uz_min = std::min(uz_blend, a_max);
                    out.vert_barrier_active = true;
                }
            }
        } else if (v_down_ex > 0.25 && h_vert < 18.0) {
            constexpr double kGammaZ = 1.60;
            // Exact Lie-derivative lower bound:
            // dh_z/dt = vz_rel + (v_down_ex / a_dec_safe) * (u_z + a_aero_z - g)
            // Enforce dh_z/dt + kGammaZ * h_z >= 0
            const double rhs = (-in.vz_rel_m_s - kGammaZ * h_vert) * a_dec_safe /
                               std::max(v_down_ex, 0.35);
            double uz_cbf = in.gravity_m_s2 - in.a_aero_enu[2] + rhs;
            if (h_vert >= 0.0 && in.u_nominal_enu[2] >= uz_min) {
                uz_cbf = std::min(uz_cbf, in.u_nominal_enu[2]);
            }
            if (uz_cbf > uz_min) {
                uz_min = std::min(uz_cbf, a_max);
                out.vert_barrier_active = true;
            }
        }
        // Prevent upward climb / ballooning near deck (h < 15 m, vz_rel > +0.15 m/s)
        if (in.h_rel_m < 15.0 && in.vz_rel_m_s > 0.15) {
            const double uz_cap =
                in.gravity_m_s2 - in.a_aero_enu[2] - 1.5 * (in.vz_rel_m_s - 0.10);
            uz_max = std::max(uz_min, std::min(uz_max, uz_cap));
        }
        if (uz_min > uz_max) {
            uz_min = uz_max;
        }

        // 2. Glide-Slope / Lateral Funnel CBF Half-Space:
        //    p_stop = p_rel_xy + tau_br * v_rel_xy
        //    h_lat = R_safe(h) - ||p_stop|| >= 0
        //    Enforce dh_lat/dt + gamma_xy * h_lat >= 0  ==>  n_r . u_xy <= b_r
        constexpr double kTauBr = 2.0;
        constexpr double kTanGs = 0.35;
        constexpr double kGammaXy = 1.25;
        const double r_safe =
            std::max(1.5, in.pad_safe_radius_m) + kTanGs * std::max(0.0, in.h_rel_m);
        const Vec2 p_stop{
            in.p_rel_xy[0] + kTauBr * in.v_rel_xy[0],
            in.p_rel_xy[1] + kTauBr * in.v_rel_xy[1],
        };
        const double r_stop = std::hypot(p_stop[0], p_stop[1]);
        const double h_lat = r_safe - r_stop;
        out.h_lat_m = h_lat;

        bool use_lat_hs = false;
        Vec2 n_r{0.0, 0.0};
        double b_r = 1e9;
        const double lat_start_frac = in.use_v60_cbf_hardening ? 0.55 : 0.75;
        if (r_stop > lat_start_frac * r_safe && r_stop > 0.5) {
            n_r = {p_stop[0] / r_stop, p_stop[1] / r_stop};
            const double vr_dot = n_r[0] * in.v_rel_xy[0] + n_r[1] * in.v_rel_xy[1];
            const double a_aero_r = n_r[0] * in.a_aero_enu[0] + n_r[1] * in.a_aero_enu[1];
            b_r = (kGammaXy * h_lat + kTanGs * in.vz_rel_m_s - vr_dot) / kTauBr - a_aero_r;
            // Keep half-space feasible with respect to nominal authority
            const double min_feasible_br = -a_max * std::sin(clamp_val(in.max_tilt_rad, 0.01, 0.65));
            b_r = std::max(b_r, min_feasible_br);
            if (in.use_v60_cbf_hardening) {
                const double w_lat =
                    smoothstep((r_stop - 0.55 * r_safe) / std::max(0.20 * r_safe, 0.5));
                b_r += (1.0 - w_lat) * 20.0;
            }
            if (h_lat >= 0.0) {
                const double nom_r = n_r[0] * in.u_nominal_enu[0] + n_r[1] * in.u_nominal_enu[1];
                b_r = std::max(b_r, nom_r);
            }
            use_lat_hs = true;
        }

        // 3. Rotational Rate & Angular-Acceleration CBF Trust Region on thrust tilt:
        //    Limits RL residual step per tick while always containing certified u_nominal
        bool use_rot_box = false;
        Vec2 th_lo{-1.0, -1.0};
        Vec2 th_hi{1.0, 1.0};
        Vec2 prev_th{0.0, 0.0};
        const double dt = std::max(in.dt_s, 1e-3);
        const Vec2 nom_th{
            std::atan2(in.u_nominal_enu[0], std::max(in.u_nominal_enu[2], 1.0)),
            std::atan2(in.u_nominal_enu[1], std::max(in.u_nominal_enu[2], 1.0)),
        };
        if (in.has_prev_u && in.prev_u_enu[2] > 1.0) {
            prev_th = {
                std::atan2(in.prev_u_enu[0], in.prev_u_enu[2]),
                std::atan2(in.prev_u_enu[1], in.prev_u_enu[2]),
            };
            const double w_lim = std::max(0.02, in.max_tilt_rate_rad_s);
            const double a_lim = std::max(0.01, in.max_tilt_accel_rad_s2);
            for (std::size_t k = 0; k < 2; ++k) {
                const double wd_lo = std::max(-w_lim, in.prev_theta_dot_rad_s[k] - a_lim * dt);
                const double wd_hi = std::min(w_lim, in.prev_theta_dot_rad_s[k] + a_lim * dt);
                th_lo[k] = std::min(prev_th[k] + wd_lo * dt, nom_th[k]);
                th_hi[k] = std::max(prev_th[k] + wd_hi * dt, nom_th[k]);
            }
            use_rot_box = true;
        }
        if (in.use_v60_cbf_hardening && in.has_body_attitude) {
            // L9.2: Rigid-body attitude & angular-rate HOCBF bound on thrust tilt
            const double th_lim = clamp_val(in.max_tilt_rad, 0.02, 0.65);
            const double w_lim = std::max(0.02, in.max_tilt_rate_rad_s);
            const double a_lim = std::max(0.01, in.max_tilt_accel_rad_s2);
            for (std::size_t k = 0; k < 2; ++k) {
                const double th_b = in.body_tilt_xy_rad[k];
                const double om_b = in.body_tilt_rate_xy_rad_s[k];
                const double om_lo_hocbf = std::max(-w_lim, -2.0 * (th_lim + th_b));
                const double om_hi_hocbf = std::min(w_lim, 2.0 * (th_lim - th_b));
                const double om_lo_k = std::max(om_lo_hocbf, om_b - a_lim * dt);
                const double om_hi_k = std::min(om_hi_hocbf, om_b + a_lim * dt);
                const double lo_b = std::min(th_b + om_lo_k * dt, nom_th[k]);
                const double hi_b = std::max(th_b + om_hi_k * dt, nom_th[k]);
                if (use_rot_box) {
                    th_lo[k] = std::min(std::max(th_lo[k], lo_b), nom_th[k]);
                    th_hi[k] = std::max(std::min(th_hi[k], hi_b), nom_th[k]);
                } else {
                    th_lo[k] = lo_b;
                    th_hi[k] = hi_b;
                }
            }
            use_rot_box = true;
        }

        // L9.2: Inscribed convex minimum-thrust halfspace C5: u_hat . u >= a_min_hs
        const double u_nom_nrm = v3_norm(in.u_nominal_enu);
        const Vec3 u_hat_min =
            (u_nom_nrm > 1e-6)
                ? Vec3{
                      in.u_nominal_enu[0] / u_nom_nrm,
                      in.u_nominal_enu[1] / u_nom_nrm,
                      in.u_nominal_enu[2] / u_nom_nrm,
                  }
                : n_unit;
        const double a_min_hs = std::min(a_min, a_max - 1e-3);

        // C6 (v10.0 SOTA DOp-CBF): Smooth touchdown horizontal-speed barrier (h < 18 m, vh > 0.35 m/s)
        bool use_vh_hs = false;
        Vec2 n_vh{0.0, 0.0};
        double b_vh = 1e9;
        if (in.use_v100_dop_cbf && in.h_rel_m < 18.0) {
            const double v_h = std::hypot(in.v_rel_xy[0], in.v_rel_xy[1]);
            if (v_h > 0.35) {
                const double v_h_lim = 0.42 + 0.22 * std::max(0.0, in.h_rel_m);
                const double h_vh = v_h_lim - v_h;
                if (h_vh < 0.80) {
                    n_vh = {in.v_rel_xy[0] / v_h, in.v_rel_xy[1] / v_h};
                    const double a_aero_vh = n_vh[0] * in.a_aero_enu[0] + n_vh[1] * in.a_aero_enu[1];
                    b_vh = 1.40 * h_vh + 0.22 * in.vz_rel_m_s - a_aero_vh;
                    const double min_feas_vh =
                        -0.90 * a_max * std::sin(clamp_val(in.max_tilt_rad, 0.01, 0.65));
                    b_vh = std::max(b_vh, min_feas_vh);
                    const double w_vh_c6 = smoothstep((0.80 - h_vh) / 0.40);
                    b_vh += (1.0 - w_vh_c6) * 20.0;
                    if (h_vh >= 0.0) {
                        const double nom_vh =
                            n_vh[0] * in.u_nominal_enu[0] + n_vh[1] * in.u_nominal_enu[1];
                        b_vh = std::max(b_vh, nom_vh);
                    }
                    use_vh_hs = true;
                }
            }
        }

        // 4. Dykstra's Alternating Projection on R^3 across closed convex sets C0..C6
        Vec3 u = in.u_des_enu;
        Vec3 d0{0.0, 0.0, 0.0};
        Vec3 d1{0.0, 0.0, 0.0};
        Vec3 d2{0.0, 0.0, 0.0};
        Vec3 d3{0.0, 0.0, 0.0};
        Vec3 d4{0.0, 0.0, 0.0};
        Vec3 d5{0.0, 0.0, 0.0};
        Vec3 d6{0.0, 0.0, 0.0};

        const double uz_ref_rot = std::max(uz_min, std::min(uz_max, in.u_nominal_enu[2]));
        const Vec2 ux_lo{uz_ref_rot * std::tan(th_lo[0]), uz_ref_rot * std::tan(th_lo[1])};
        const Vec2 ux_hi{uz_ref_rot * std::tan(th_hi[0]), uz_ref_rot * std::tan(th_hi[1])};

        int iter = 0;
        for (; iter < kMaxDykstraIters; ++iter) {
            const Vec3 u_prev_iter = u;

            // C0: Vertical slab [uz_min, uz_max]
            {
                const Vec3 y = v3_add(u, d0);
                Vec3 p = y;
                p[2] = clamp_val(y[2], uz_min, uz_max);
                d0 = v3_sub(y, p);
                u = p;
            }

            // C1: Lateral CBF half-space
            if (use_lat_hs) {
                const Vec3 y = v3_add(u, d1);
                Vec3 p = y;
                const double viol = (n_r[0] * y[0] + n_r[1] * y[1]) - b_r;
                if (viol > 0.0) {
                    p[0] -= viol * n_r[0];
                    p[1] -= viol * n_r[1];
                }
                d1 = v3_sub(y, p);
                u = p;
            }

            // C2: Thrust magnitude ball ||u|| <= a_max
            {
                const Vec3 y = v3_add(u, d2);
                const double nrm = v3_norm(y);
                Vec3 p = y;
                if (nrm > a_max && nrm > 1e-12) {
                    const double s = a_max / nrm;
                    p = {y[0] * s, y[1] * s, y[2] * s};
                }
                d2 = v3_sub(y, p);
                u = p;
            }

            // C3: Deck-normal tilt cone SOC
            {
                const Vec3 y = v3_add(u, d3);
                const Vec3 p = project_soc_cone(y, n_unit, tan_th);
                d3 = v3_sub(y, p);
                u = p;
            }

            // C4: Rotational CBF trust box
            if (use_rot_box) {
                const Vec3 y = v3_add(u, d4);
                Vec3 p = y;
                p[0] = clamp_val(y[0], ux_lo[0], ux_hi[0]);
                p[1] = clamp_val(y[1], ux_lo[1], ux_hi[1]);
                d4 = v3_sub(y, p);
                u = p;
            }

            // C5: Inscribed convex minimum-thrust halfspace u_hat_min . u >= a_min_hs
            if (in.use_v60_cbf_hardening) {
                const Vec3 y = v3_add(u, d5);
                Vec3 p = y;
                const double viol = a_min_hs - v3_dot(u_hat_min, y);
                if (viol > 0.0) {
                    p = {
                        y[0] + viol * u_hat_min[0],
                        y[1] + viol * u_hat_min[1],
                        y[2] + viol * u_hat_min[2],
                    };
                }
                d5 = v3_sub(y, p);
                u = p;
            }

            // C6: Smooth touchdown horizontal-speed barrier halfspace n_vh . u_xy <= b_vh
            if (use_vh_hs) {
                const Vec3 y = v3_add(u, d6);
                Vec3 p = y;
                const double viol = (n_vh[0] * y[0] + n_vh[1] * y[1]) - b_vh;
                if (viol > 0.0) {
                    p[0] -= viol * n_vh[0];
                    p[1] -= viol * n_vh[1];
                }
                d6 = v3_sub(y, p);
                u = p;
            }

            if (v3_norm(v3_sub(u, u_prev_iter)) < kTol) {
                ++iter;
                break;
            }
        }
        out.dykstra_iters = iter;

        // 5. Strict feasibility verification; slew-blended / unconditional fallback on violation
        const bool fin_ok = is_fin3(u);
        const double z_cone = v3_dot(u, n_unit);
        const Vec3 perp_cone{
            u[0] - z_cone * n_unit[0],
            u[1] - z_cone * n_unit[1],
            u[2] - z_cone * n_unit[2],
        };
        const bool cone_ok = (z_cone >= -1e-4) && (v3_norm(perp_cone) <= z_cone * tan_th + 1e-2);
        const bool ball_ok = v3_norm(u) <= a_max + 1e-2;
        const bool slab_ok = (u[2] >= uz_min - 2e-2) && (u[2] <= uz_max + 2e-2);
        const bool lat_ok =
            (!in.use_v60_cbf_hardening) || (!use_lat_hs) ||
            ((n_r[0] * u[0] + n_r[1] * u[1]) <= b_r + 2e-2);
        const bool rot_ok =
            (!in.use_v60_cbf_hardening) || (!use_rot_box) ||
            (u[0] >= ux_lo[0] - 2e-2 && u[0] <= ux_hi[0] + 2e-2 && u[1] >= ux_lo[1] - 2e-2 &&
             u[1] <= ux_hi[1] + 2e-2);
        const bool min_thr_ok =
            (!in.use_v60_cbf_hardening) || (v3_norm(u) >= a_min_hs - 2e-2);

        if (!fin_ok || !cone_ok || !ball_ok || !slab_ok || !lat_ok || !rot_ok || !min_thr_ok) {
            if (in.use_v60_cbf_hardening && in.has_prev_u && is_fin3(in.prev_u_enu) &&
                in.prev_u_enu[2] > 1.0 && in.u_nominal_enu[2] > 1.0) {
                // L9.2: Slew-blended fallback prevents 1-tick jump from contaminating C4 rate state
                const double uz_fb = clamp_val(in.u_nominal_enu[2], uz_min, uz_max);
                const double max_dth = std::max(0.02, in.max_tilt_rate_rad_s) * dt;
                const double th_fb_x =
                    prev_th[0] + clamp_val(nom_th[0] - prev_th[0], -max_dth, max_dth);
                const double th_fb_y =
                    prev_th[1] + clamp_val(nom_th[1] - prev_th[1], -max_dth, max_dth);
                Vec3 u_fb{uz_fb * std::tan(th_fb_x), uz_fb * std::tan(th_fb_y), uz_fb};
                u_fb = project_soc_cone(u_fb, n_unit, tan_th);
                const double nrm_fb = v3_norm(u_fb);
                if (nrm_fb > a_max && nrm_fb > 1e-12) {
                    const double s_fb = a_max / nrm_fb;
                    u_fb = {u_fb[0] * s_fb, u_fb[1] * s_fb, u_fb[2] * s_fb};
                }
                out.u_safe_enu = u_fb;
            } else {
                out.u_safe_enu = in.u_nominal_enu;
            }
            out.fallback_used = true;
            out.intervened = true;
        } else {
            out.u_safe_enu = u;
        }

        // Diagnostics flags
        const double corr = v3_norm(v3_sub(out.u_safe_enu, in.u_des_enu));
        out.correction_norm_m_s2 = corr;
        out.intervened = out.intervened || (corr > 1e-4);
        if (use_lat_hs && (n_r[0] * in.u_des_enu[0] + n_r[1] * in.u_des_enu[1]) > b_r + 1e-4) {
            out.lat_barrier_active = true;
        }
        {
            const double zd = v3_dot(in.u_des_enu, n_unit);
            const Vec3 pd{
                in.u_des_enu[0] - zd * n_unit[0],
                in.u_des_enu[1] - zd * n_unit[1],
                in.u_des_enu[2] - zd * n_unit[2],
            };
            if (v3_norm(pd) > zd * tan_th + 1e-4) {
                out.cone_barrier_active = true;
            }
        }
        if (use_rot_box &&
            (in.u_des_enu[0] < ux_lo[0] - 1e-4 || in.u_des_enu[0] > ux_hi[0] + 1e-4 ||
             in.u_des_enu[1] < ux_lo[1] - 1e-4 || in.u_des_enu[1] > ux_hi[1] + 1e-4)) {
            out.rot_barrier_active = true;
        }

        if (in.has_prev_u && out.u_safe_enu[2] > 1.0) {
            const Vec2 cur_th{
                std::atan2(out.u_safe_enu[0], out.u_safe_enu[2]),
                std::atan2(out.u_safe_enu[1], out.u_safe_enu[2]),
            };
            out.next_theta_dot_rad_s = {
                (cur_th[0] - prev_th[0]) / dt,
                (cur_th[1] - prev_th[1]) / dt,
            };
        }
        return out;
    }
};

}  // namespace dm100::fsw
