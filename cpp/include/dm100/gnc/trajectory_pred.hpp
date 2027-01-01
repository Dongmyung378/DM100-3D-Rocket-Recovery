#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include "dm100/atmosphere_wind.hpp"
#include "dm100/earth_wgs84.hpp"
#include "dm100/forces_3d.hpp"
#include "dm100/fsw/fsw_safety.hpp"
#include "dm100/linalg.hpp"
#include "dm100/srp_ge_feed.hpp"

namespace dm100::gnc {

struct TrajectoryPredParams {
    double body_radius_m;
    double fin_installed_area_m2;
    double axial_cd_descent;
    double fin_base_drag_coeff;
    double transonic_drag_rise;
    double sea_level_thrust_n;
    double nozzle_exit_area_m2;
    double sea_level_isp_s;
    int engine_count;
    double min_engine_throttle;
    double booster_dry_mass_kg;
    double launch_mass_kg;
    // Guidance settings
    double fin_deploy_altitude_m;
    double boostback_throttle_total;
    double boostback_max_load_g;
    double ignition_delay_budget_s;
    double entry_min_ignite_q_pa;
    double entry_min_ignite_heat_w_m2;
    double entry_q_trigger_pa;
    double entry_heat_trigger_w_m2;
    double entry_q_cutoff_pa;
    double entry_heat_cutoff_w_m2;
    double entry_max_load_g;
    // Environment & v2 flags
    double latitude_deg;
    bool coriolis_enabled;
    bool planar_coriolis_only;
    bool use_wgs84_gravity;
    bool use_srp_iip_feedforward;
    double srp_nominal_eta;
    bool use_structural_filter;
    bool use_v60_core_physics{false};
    bool use_v65_rk2{false};
    int boostback_engines{3};
    // v10.0 SOTA Phase 2: Causal Ascent-Wind + Descent-ESO fused wind & Cd predictor
    bool use_v100_wind_eso{false};
    double v100_ascent_wind_weight{0.0};
    bool v100_asds_synoptic_only{false};
    std::array<Vec2, 16> v100_ascent_wind_knots_xy{};
    bool v100_has_eso_wind{false};
    Vec2 v100_eso_wind_xy{0.0, 0.0};
    double v100_eso_wind_alt_m{0.0};
    double v100_eso_cd_scale{1.0};
};

[[nodiscard]] inline Vec2 eval_v100_wind_resid_xy(
    double z_s, const TrajectoryPredParams& p
) noexcept {
    if (!p.use_v100_wind_eso) return {0.0, 0.0};
    double dwx = 0.0, dwy = 0.0;
    if (p.v100_ascent_wind_weight > 1e-6 && z_s >= 0.0 && z_s < 26'000.0) {
        const double fade_top = 1.0 - smoothstep((z_s - 21'000.0) / 4'500.0);
        const double syn_gate =
            p.v100_asds_synoptic_only ? smoothstep((z_s - 4'500.0) / 4'000.0) : 1.0;
        const double u = clamp_val(z_s / 1'500.0, 0.0, 14.9999);
        const auto i0 = static_cast<std::size_t>(u);
        const double f = u - static_cast<double>(i0);
        const double ax = p.v100_ascent_wind_knots_xy[i0][0] +
                          f * (p.v100_ascent_wind_knots_xy[i0 + 1u][0] -
                               p.v100_ascent_wind_knots_xy[i0][0]);
        const double ay = p.v100_ascent_wind_knots_xy[i0][1] +
                          f * (p.v100_ascent_wind_knots_xy[i0 + 1u][1] -
                               p.v100_ascent_wind_knots_xy[i0][1]);
        const double wa = p.v100_ascent_wind_weight * fade_top * syn_gate;
        dwx += wa * ax;
        dwy += wa * ay;
    }
    if (p.v100_has_eso_wind) {
        const double dz = std::abs(z_s - p.v100_eso_wind_alt_m);
        const double w_eso = std::exp(-dz / 3'200.0);
        dwx = (1.0 - w_eso) * dwx + w_eso * p.v100_eso_wind_xy[0];
        dwy = (1.0 - w_eso) * dwy + w_eso * p.v100_eso_wind_xy[1];
    }
    return {clamp_val(dwx, -22.0, 22.0), clamp_val(dwy, -22.0, 22.0)};
}

[[nodiscard]] inline double quantize_throttle_cpp(
    double requested_total, int active_engines, int engine_count, double min_engine_throttle
) noexcept {
    if (active_engines <= 0 || requested_total <= 1e-6) return 0.0;
    const double frac =
        static_cast<double>(std::min(active_engines, engine_count)) / static_cast<double>(engine_count);
    const double lo = min_engine_throttle * frac;
    return clamp_val(requested_total, lo, frac);
}

[[nodiscard]] inline std::pair<double, double> predict_unpowered_peak_q_3d(
    double z0,
    double vx0,
    double vy0,
    double vz0,
    double mass0,
    double time0,
    double dt,
    const atmo::AtmosphereLUTCORE& atmo_lut,
    const atmo::Wind3DLUTCORE& wind_lut,
    const TrajectoryPredParams& p,
    double stop_q_pa = 1e30,
    double stop_qdot_w_m2 = 1e30
) noexcept {
    double z = z0, vx = vx0, vy = vy0, vz = vz0, t = time0;
    double peak_q = 0.0, best_rv6 = 0.0;
    const double r = p.body_radius_m;
    const double r_nose = std::max(r, 0.1);
    const double stop_rv6 =
        (stop_qdot_w_m2 < 1e29)
            ? ((stop_qdot_w_m2 / kSuttonGravesK) * (stop_qdot_w_m2 / kSuttonGravesK) * r_nose)
            : 1e300;
    const double ax_area = kPi * r * r;
    const double fin_area_eff = 0.5 * p.fin_installed_area_m2;
    const double inv_mass0 = 1.0 / mass0;
    const double lat = p.latitude_deg * kDegToRad;
    const double om_y = p.coriolis_enabled ? kOmegaEarth * std::cos(lat) : 0.0;
    const double om_z =
        (!p.coriolis_enabled || p.planar_coriolis_only) ? 0.0 : kOmegaEarth * std::sin(lat);
    const auto [r_m_w, r_n_w] = earth::wgs84_radii_of_curvature(p.latitude_deg);
    const auto [g0_wgs, reff_wgs] = earth::wgs84_gravity_params(p.latitude_deg);
    const double cd_sc_q = p.use_v100_wind_eso ? p.v100_eso_cd_scale : 1.0;
    int declining = 0;

    for (int step_i = 0; step_i < 700; ++step_i) {
        if (z <= 800.0) break;
        const Vec2 atm = atmo_lut.at_rho_inva(z);
        const double rho = atm[0];
        const double inv_a = atm[1];
        const Vec3 w = wind_lut.at(z, t);
        const Vec2 dw_v100 = eval_v100_wind_resid_xy(z, p);
        const double rx = vx - (w[0] + dw_v100[0]), ry = vy - (w[1] + dw_v100[1]), rz = vz;
        const double spd2 = rx * rx + ry * ry + rz * rz;
        const double spd = std::sqrt(spd2);
        const double q = 0.5 * rho * spd2;
        if (rho > 0.0 && spd > 0.0) {
            const double v3 = spd2 * spd;
            const double rv6 = rho * v3 * v3;
            if (rv6 > best_rv6) best_rv6 = rv6;
        }
        if (q > peak_q) {
            peak_q = q;
            declining = 0;
        } else if (z < 18'000.0 && q < 0.85 * peak_q) {
            ++declining;
            if (declining >= 6) break;
        }
        // 0-ULP exact threshold early-exit for boolean trigger/cutoff queries inside IIP predictor.
        if (peak_q > stop_q_pa || best_rv6 > stop_rv6) {
            const double pqd_hit =
                (best_rv6 > 0.0) ? (kSuttonGravesK * std::sqrt(best_rv6 / r_nose)) : 0.0;
            return {peak_q, pqd_hit};
        }

        const double mach = spd > 1.0 ? (spd * inv_a) : 0.0;
        const double dm = (mach - 1.0) * 5.0;
        const double corr =
            (std::abs(dm) <= 6.5) ? (1.0 + p.transonic_drag_rise * std::exp(-(dm * dm))) : 1.0;
        const double fin_d =
            (z < p.fin_deploy_altitude_m && vz < 0.0) ? (fin_area_eff * p.fin_base_drag_coeff) : 0.0;
        const double drag = cd_sc_q * q * (corr * p.axial_cd_descent * ax_area + fin_d);
        const double inv_s = 1.0 / std::max(spd, 1.0);
        const double h_c = z > 0.0 ? z : 0.0;
        const double a_cent_z = p.use_wgs84_gravity
                                    ? ((vx * vx) / (r_n_w + h_c) + (vy * vy) / (r_m_w + h_c))
                                    : ((vx * vx + vy * vy) / (kEarthRadiusM + h_c));
        const double g_loc = p.use_wgs84_gravity
                                 ? (g0_wgs * (reff_wgs / (reff_wgs + h_c)) * (reff_wgs / (reff_wgs + h_c)))
                                 : earth::fast_gravity(z);
        const double d_over_m = drag * inv_s * inv_mass0;
        const double ax = -d_over_m * rx - 2.0 * (om_y * vz - om_z * vy);
        const double ay = -d_over_m * ry - 2.0 * (om_z * vx);
        const double az = -d_over_m * rz - g_loc + 2.0 * om_y * vx + a_cent_z;

        z += vz * dt + 0.5 * az * dt * dt;
        vx += ax * dt;
        vy += ay * dt;
        vz += az * dt;
        t += dt;
    }
    const double peak_qdot =
        (best_rv6 > 0.0) ? (kSuttonGravesK * std::sqrt(best_rv6 / std::max(r, 0.1))) : 0.0;
    return {peak_q, peak_qdot};
}

[[nodiscard]] inline Vec3 predict_rtls_iip_3d(
    const Vec3& pos0,
    const Vec3& vel0,
    double mass0,
    double time0,
    double engine_throttle0,
    double burn_duration_s,
    const Vec2& boost_dir_xy,
    bool entry_burn_done_init,
    bool include_entry_burn,
    double handoff_z_m,
    double dt,
    double bx,
    double by,
    double drag_scale_est,
    const atmo::AtmosphereLUTCORE& atmo_lut,
    const atmo::Wind3DLUTCORE& wind_lut,
    const TrajectoryPredParams& p
) noexcept {
    double x = pos0[0], y = pos0[1], z = pos0[2];
    double vx = vel0[0], vy = vel0[1], vz = vel0[2];
    double mass = mass0;
    double t = time0;
    double elapsed = 0.0;
    double peak_q = 0.0;

    const double r = p.body_radius_m;
    const double ax_area = kPi * r * r;
    const double fin_area_eff = 0.5 * p.fin_installed_area_m2;
    const double lat = p.latitude_deg * kDegToRad;
    const double om_y = p.coriolis_enabled ? kOmegaEarth * std::cos(lat) : 0.0;
    const double om_z =
        (!p.coriolis_enabled || p.planar_coriolis_only) ? 0.0 : kOmegaEarth * std::sin(lat);
    const auto [r_m_w, r_n_w] = earth::wgs84_radii_of_curvature(p.latitude_deg);
    const auto [g0_wgs, reff_wgs] = earth::wgs84_gravity_params(p.latitude_deg);

    bool entry_active = false;
    bool entry_done = entry_burn_done_init || (!include_entry_burn);
    struct EbCkpt {
        bool valid{false};
        int step_i{0};
        double x{0.0}, y{0.0}, z{0.0}, vx{0.0}, vy{0.0}, vz{0.0};
        double mass{0.0}, t{0.0}, elapsed{0.0}, peak_q{0.0};
    } eb_ckpt{};
    int eb_skip_rem = 0;
    int eb_stride = 12;
    bool save_eb_ckpt_after_step = false;
    const double ign_wait =
        (burn_duration_s > 0.0 && engine_throttle0 < 0.05) ? p.ignition_delay_budget_s : 0.0;
    const double lo3 =
        p.min_engine_throttle *
        (static_cast<double>(std::min(3, p.engine_count)) / static_cast<double>(p.engine_count));
    const double bias_alt_m = p.use_structural_filter ? 7'000.0 : 14'000.0;

    const double b_xy_sq = boost_dir_xy[0] * boost_dir_xy[0] + boost_dir_xy[1] * boost_dir_xy[1];
    const double b_dir_z = (b_xy_sq < 0.999999) ? std::sqrt(std::max(0.0, 1.0 - b_xy_sq)) : 0.0;
    const int bb_eng_v65 = std::clamp(p.boostback_engines, 1, 3);
    const double lo_bb_v65 =
        p.min_engine_throttle *
        (static_cast<double>(std::min(bb_eng_v65, p.engine_count)) /
         static_cast<double>(p.engine_count));

    struct IipDeriv {
        double ax{0.0};
        double ay{0.0};
        double az{0.0};
        double flow{0.0};
        double q{0.0};
    };
    auto eval_deriv_rk2 = [&](double z_s,
                              double vx_s,
                              double vy_s,
                              double vz_s,
                              double m_s,
                              double t_s,
                              double el_s,
                              bool boosting_s,
                              bool entry_act_s) noexcept -> IipDeriv {
        double p_pas = 0.0, rho_s = 0.0, inv_as = 0.0;
        if (boosting_s || entry_act_s) {
            const Vec3 atm_s = atmo_lut.at(z_s);
            p_pas = atm_s[1]; rho_s = atm_s[2];
            inv_as = 1.0 / std::sqrt(1.4 * kRAir * std::max(atm_s[0], 50.0));
        } else {
            const Vec2 atm_s = atmo_lut.at_rho_inva(z_s);
            rho_s = atm_s[0]; inv_as = atm_s[1];
        }
        const Vec3 ws = wind_lut.at(z_s, t_s);
        const Vec2 dws_v100 = eval_v100_wind_resid_xy(z_s, p);
        const double rxs = vx_s - (ws[0] + dws_v100[0]), rys = vy_s - (ws[1] + dws_v100[1]),
                     rzs = vz_s;
        const double spds = std::sqrt(rxs * rxs + rys * rys + rzs * rzs);
        const double qs = 0.5 * rho_s * spds * spds;
        const double machs = spds > 1.0 ? (spds * inv_as) : 0.0;
        const double dms = (machs - 1.0) * 5.0;
        const double corrs =
            (std::abs(dms) <= 6.5) ? (1.0 + p.transonic_drag_rise * std::exp(-(dms * dms))) : 1.0;
        const double fin_ds = (!boosting_s && z_s < p.fin_deploy_altitude_m && vz_s < 0.0)
                                  ? (fin_area_eff * p.fin_base_drag_coeff)
                                  : 0.0;
        const double drags = drag_scale_est * qs * (corrs * p.axial_cd_descent * ax_area + fin_ds);
        const double inv_ss = 1.0 / std::max(spds, 1.0);
        double fxs = -drags * (rxs * inv_ss);
        double fys = -drags * (rys * inv_ss);
        double fzs = -drags * (rzs * inv_ss);
        double flows = 0.0;

        if (boosting_s) {
            if (el_s >= ign_wait) {
                const double full_ts =
                    p.sea_level_thrust_n + p.nozzle_exit_area_m2 * (101'325.0 - p_pas);
                const double min_ms =
                    std::max(p.booster_dry_mass_kg - 1'000.0, m_s - 0.01 * p.launch_mass_kg);
                const double max_bb_ts = p.boostback_max_load_g * kG0 * min_ms / 1.03;
                const double ramps =
                    engine_throttle0 < 0.05 ? smoothstep((el_s - ign_wait) / 2.00) : 1.0;
                const double t_rem_bb = burn_duration_s - el_s;
                const double tail_w =
                    (t_rem_bb < 0.60) ? smoothstep(clamp_val(t_rem_bb / 0.60, 0.0, 1.0)) : 1.0;
                const double bb_cap_eng =
                    p.boostback_throttle_total * (static_cast<double>(bb_eng_v65) / 3.0);
                const double bb_req_s =
                    lo_bb_v65 + ramps * tail_w * std::max(0.0, bb_cap_eng - lo_bb_v65);
                const double bb_thrs = quantize_throttle_cpp(
                    std::min(bb_req_s, max_bb_ts / std::max(full_ts, 1.0)),
                    bb_eng_v65,
                    p.engine_count,
                    p.min_engine_throttle
                );
                double thrusts = bb_thrs * full_ts;
                flows = bb_thrs * p.sea_level_thrust_n / (p.sea_level_isp_s * kG0);
                if (p.use_v60_core_physics && bb_thrs > 0.0) {
                    const double th_per =
                        clamp_val(bb_thrs * (7.0 / static_cast<double>(bb_eng_v65)), 0.0, 1.2);
                    const auto eo = forces::compute_single_engine_thrust_v60(
                        th_per, p_pas, p.sea_level_thrust_n, p.nozzle_exit_area_m2,
                        p.sea_level_isp_s, 1.0, 1.0
                    );
                    thrusts = static_cast<double>(bb_eng_v65) * eo.thrust_n;
                    flows = static_cast<double>(bb_eng_v65) * eo.flow_kg_s;
                }
                fxs += boost_dir_xy[0] * thrusts;
                fys += boost_dir_xy[1] * thrusts;
                fzs += b_dir_z * thrusts;
            }
        } else if (entry_act_s) {
            const double full_ts =
                p.sea_level_thrust_n + p.nozzle_exit_area_m2 * (101'325.0 - p_pas);
            const double min_ms =
                std::max(p.booster_dry_mass_kg - 1'000.0, m_s - 0.01 * p.launch_mass_kg);
            const double max_ts =
                std::max(0.0, (p.entry_max_load_g * kG0 * min_ms - 1.15 * drags) / 1.03);
            const double raw_thrs = std::max(0.0, max_ts / std::max(full_ts, 1.0));
            const int eb_engs = (qs > 12'000.0 && raw_thrs < lo_bb_v65) ? 1 : bb_eng_v65;
            const double e_thrs =
                quantize_throttle_cpp(raw_thrs, eb_engs, p.engine_count, p.min_engine_throttle);
            double thrusts = e_thrs > 0.0 ? (e_thrs * full_ts) : 0.0;
            flows = e_thrs > 0.0 ? (e_thrs * p.sea_level_thrust_n / (p.sea_level_isp_s * kG0)) : 0.0;
            if (p.use_v60_core_physics && e_thrs > 0.0) {
                const int n_e = std::clamp(eb_engs, 1, 7);
                const double th_per = clamp_val(e_thrs * (7.0 / static_cast<double>(n_e)), 0.0, 1.2);
                const auto eo = forces::compute_single_engine_thrust_v60(
                    th_per, p_pas, p.sea_level_thrust_n, p.nozzle_exit_area_m2,
                    p.sea_level_isp_s, 1.0, 1.0
                );
                thrusts = static_cast<double>(n_e) * eo.thrust_n;
                flows = static_cast<double>(n_e) * eo.flow_kg_s;
            }
            if (p.use_srp_iip_feedforward) {
                const double body_drag_only =
                    drag_scale_est * qs * corrs * p.axial_cd_descent * ax_area;
                const double srp_mult = sys::srp_nominal_drag_multiplier(
                    machs, -spds, thrusts, qs, r, p.srp_nominal_eta, false
                );
                const double delta_drag = body_drag_only * (1.0 - srp_mult);
                fxs += delta_drag * (rxs * inv_ss);
                fys += delta_drag * (rys * inv_ss);
                fzs += delta_drag * (rzs * inv_ss);
            }
            fxs += thrusts * (-rxs * inv_ss);
            fys += thrusts * (-rys * inv_ss);
            fzs += thrusts * (-rzs * inv_ss);
        }

        const double m_eff = std::max(p.booster_dry_mass_kg, m_s);
        const double h_cs = z_s > 0.0 ? z_s : 0.0;
        const double a_cent_zs = p.use_wgs84_gravity
                                     ? ((vx_s * vx_s) / (r_n_w + h_cs) + (vy_s * vy_s) / (r_m_w + h_cs))
                                     : ((vx_s * vx_s + vy_s * vy_s) / (kEarthRadiusM + h_cs));
        const double g_locs =
            p.use_wgs84_gravity
                ? (g0_wgs * (reff_wgs / (reff_wgs + h_cs)) * (reff_wgs / (reff_wgs + h_cs)))
                : earth::fast_gravity(z_s);
        return {
            fxs / m_eff - 2.0 * (om_y * vz_s - om_z * vy_s) + (z_s < bias_alt_m ? bx : 0.0),
            fys / m_eff - 2.0 * (om_z * vx_s) + (z_s < bias_alt_m ? by : 0.0),
            fzs / m_eff - g_locs + 2.0 * om_y * vx_s + a_cent_zs,
            flows,
            qs,
        };
    };

    for (int step_i = 0;
         step_i < fsw::kMaxIipPredSteps && z > handoff_z_m && elapsed < 580.0;
         ++step_i) {
        double step = dt;
        const bool boosting = elapsed < burn_duration_s - 1e-9;
        if (boosting && elapsed + step > burn_duration_s) {
            step = std::max(1e-4, burn_duration_s - elapsed);
        }

        if (p.use_v65_rk2) {
            save_eb_ckpt_after_step = false;
            if (!boosting && !entry_done && vz < 0.0 && z < 68'000.0) {
                if (!entry_active) {
                    const double rho0 = atmo_lut.at_rho_inva(z)[0];
                    const Vec3 w0 = wind_lut.at(z, t);
                    const double rx0 = vx - w0[0], ry0 = vy - w0[1];
                    const double spd0 = std::sqrt(rx0 * rx0 + ry0 * ry0 + vz * vz);
                    const double q0 = 0.5 * rho0 * spd0 * spd0;
                    const double qdot0 = forces::compute_stagnation_heat_flux_w_m2(rho0, spd0, r);
                    if (q0 > p.entry_q_trigger_pa || qdot0 > p.entry_heat_trigger_w_m2) {
                        entry_active = true;
                        eb_skip_rem = 0;
                        eb_stride = 12;
                        eb_ckpt.valid = false;
                    } else if (q0 >= p.entry_min_ignite_q_pa || qdot0 >= p.entry_min_ignite_heat_w_m2) {
                        const auto [pq, pqd] = predict_unpowered_peak_q_3d(
                            z, vx, vy, vz, mass, t, 0.45, atmo_lut, wind_lut, p,
                            p.entry_q_trigger_pa, p.entry_heat_trigger_w_m2
                        );
                        if (pq > p.entry_q_trigger_pa || pqd > p.entry_heat_trigger_w_m2) {
                            entry_active = true;
                            eb_skip_rem = 0;
                            eb_stride = 12;
                            eb_ckpt.valid = false;
                        } else if ((pq < 0.92 * p.entry_q_trigger_pa &&
                                    pqd < 0.92 * p.entry_heat_trigger_w_m2) ||
                                   z < 11'000.0) {
                            entry_done = true;
                        }
                    }
                } else {
                    if (eb_skip_rem > 0 && z >= 11'000.0) {
                        --eb_skip_rem;
                    } else {
                        bool trigger_cutoff = (z < 11'000.0);
                        if (!trigger_cutoff) {
                            const double rho0 = atmo_lut.at_rho_inva(z)[0];
                            const Vec3 w0 = wind_lut.at(z, t);
                            const double rx0 = vx - w0[0], ry0 = vy - w0[1];
                            const double spd0 = std::sqrt(rx0 * rx0 + ry0 * ry0 + vz * vz);
                            const double q0 = 0.5 * rho0 * spd0 * spd0;
                            const double qdot0 =
                                forces::compute_stagnation_heat_flux_w_m2(rho0, spd0, r);
                            if (q0 <= p.entry_q_cutoff_pa && qdot0 <= p.entry_heat_cutoff_w_m2) {
                                const auto [pq, pqd] = predict_unpowered_peak_q_3d(
                                    z, vx, vy, vz, mass, t, 0.45, atmo_lut, wind_lut, p,
                                    p.entry_q_cutoff_pa, p.entry_heat_cutoff_w_m2
                                );
                                if (pq <= p.entry_q_cutoff_pa && pqd <= p.entry_heat_cutoff_w_m2) {
                                    trigger_cutoff = true;
                                }
                            }
                        }
                        if (trigger_cutoff) {
                            if (eb_ckpt.valid && eb_stride > 1) {
                                step_i = eb_ckpt.step_i;
                                x = eb_ckpt.x;
                                y = eb_ckpt.y;
                                z = eb_ckpt.z;
                                vx = eb_ckpt.vx;
                                vy = eb_ckpt.vy;
                                vz = eb_ckpt.vz;
                                mass = eb_ckpt.mass;
                                t = eb_ckpt.t;
                                elapsed = eb_ckpt.elapsed;
                                peak_q = eb_ckpt.peak_q;
                                eb_ckpt.valid = false;
                                eb_skip_rem = 0;
                                eb_stride = (eb_stride > 3) ? 3 : 1;
                                continue;
                            }
                            entry_active = false;
                            entry_done = true;
                        } else if (eb_stride > 1) {
                            save_eb_ckpt_after_step = true;
                        }
                    }
                }
            }
            const IipDeriv d1 = eval_deriv_rk2(z, vx, vy, vz, mass, t, elapsed, boosting, entry_active);
            if (d1.q > peak_q) peak_q = d1.q;
            const double half = 0.5 * step;
            const double zm = z + vz * half;
            const double vxm = vx + d1.ax * half;
            const double vym = vy + d1.ay * half;
            const double vzm = vz + d1.az * half;
            const double mm = std::max(p.booster_dry_mass_kg, mass - d1.flow * half);
            const IipDeriv d2 = eval_deriv_rk2(
                zm, vxm, vym, vzm, mm, t + half, elapsed + half, boosting, entry_active
            );
            if (d2.q > peak_q) peak_q = d2.q;
            x += vxm * step;
            y += vym * step;
            z += vzm * step;
            vx += d2.ax * step;
            vy += d2.ay * step;
            vz += d2.az * step;
            mass = std::max(p.booster_dry_mass_kg, mass - d2.flow * step);
            t += step;
            elapsed += step;
            if (save_eb_ckpt_after_step) {
                eb_ckpt = {true, step_i, x, y, z, vx, vy, vz, mass, t, elapsed, peak_q};
                eb_skip_rem = eb_stride - 1;
            }
            continue;
        }

        const Vec3 atm = atmo_lut.at(z);
        const double t_k = atm[0], p_pa = atm[1], rho = atm[2];
        const Vec3 w = wind_lut.at(z, t);
        const double rx = vx - w[0], ry = vy - w[1], rz = vz;
        const double spd = std::sqrt(rx * rx + ry * ry + rz * rz);
        const double q = 0.5 * rho * spd * spd;
        if (q > peak_q) peak_q = q;
        const double qdot = forces::compute_stagnation_heat_flux_w_m2(rho, spd, r);
        const double mach = spd > 1.0 ? spd / std::sqrt(1.4 * kRAir * t_k) : 0.0;
        const double dm = (mach - 1.0) / 0.2;
        const double corr = 1.0 + p.transonic_drag_rise * std::exp(-(dm * dm));
        const double fin_d = (!boosting && z < p.fin_deploy_altitude_m && vz < 0.0)
                                 ? (fin_area_eff * p.fin_base_drag_coeff)
                                 : 0.0;
        const double drag = drag_scale_est * q * (corr * p.axial_cd_descent * ax_area + fin_d);
        const double inv_s = 1.0 / std::max(spd, 1.0);
        double fx = -drag * (rx * inv_s);
        double fy = -drag * (ry * inv_s);
        double fz = -drag * (rz * inv_s);
        double flow = 0.0;

        if (boosting) {
            if (elapsed >= ign_wait) {
                const double full_t =
                    p.sea_level_thrust_n + p.nozzle_exit_area_m2 * (101'325.0 - p_pa);
                const double min_m =
                    std::max(p.booster_dry_mass_kg - 1'000.0, mass - 0.01 * p.launch_mass_kg);
                const double max_bb_t = p.boostback_max_load_g * kG0 * min_m / 1.03;
                const double ramp =
                    engine_throttle0 < 0.05 ? smoothstep((elapsed - ign_wait) / 2.00) : 1.0;
                const double bb_req = lo3 + ramp * std::max(0.0, p.boostback_throttle_total - lo3);
                const double bb_thr = quantize_throttle_cpp(
                    std::min(bb_req, max_bb_t / std::max(full_t, 1.0)),
                    3,
                    p.engine_count,
                    p.min_engine_throttle
                );
                double thrust = bb_thr * full_t;
                flow = bb_thr * p.sea_level_thrust_n / (p.sea_level_isp_s * kG0);
                if (p.use_v60_core_physics && bb_thr > 0.0) {
                    const double th_per = clamp_val(bb_thr * (7.0 / 3.0), 0.0, 1.2);
                    const auto eo = forces::compute_single_engine_thrust_v60(
                        th_per, p_pa, p.sea_level_thrust_n, p.nozzle_exit_area_m2,
                        p.sea_level_isp_s, 1.0, 1.0
                    );
                    thrust = 3.0 * eo.thrust_n;
                    flow = 3.0 * eo.flow_kg_s;
                }
                fx += boost_dir_xy[0] * thrust;
                fy += boost_dir_xy[1] * thrust;
                fz += b_dir_z * thrust;
            }
        } else if (!entry_done && vz < 0.0 && z < 68'000.0) {
            if (!entry_active) {
                if (q >= p.entry_min_ignite_q_pa || qdot >= p.entry_min_ignite_heat_w_m2) {
                    const auto [pq, pqd] =
                        predict_unpowered_peak_q_3d(z, vx, vy, vz, mass, t, 0.45, atmo_lut, wind_lut, p);
                    if (pq > p.entry_q_trigger_pa || pqd > p.entry_heat_trigger_w_m2) {
                        entry_active = true;
                    }
                }
            } else {
                const auto [pq, pqd] =
                    predict_unpowered_peak_q_3d(z, vx, vy, vz, mass, t, 0.45, atmo_lut, wind_lut, p);
                if ((pq <= p.entry_q_cutoff_pa && pqd <= p.entry_heat_cutoff_w_m2) || z < 11'000.0) {
                    entry_active = false;
                    entry_done = true;
                }
            }
            if (entry_active) {
                const double full_t =
                    p.sea_level_thrust_n + p.nozzle_exit_area_m2 * (101'325.0 - p_pa);
                const double min_m =
                    std::max(p.booster_dry_mass_kg - 1'000.0, mass - 0.01 * p.launch_mass_kg);
                const double max_t =
                    std::max(0.0, (p.entry_max_load_g * kG0 * min_m - 1.15 * drag) / 1.03);
                const double raw_thr = std::max(0.0, max_t / std::max(full_t, 1.0));
                const int eb_eng = (q > 12'000.0 && raw_thr < lo3) ? 1 : 3;
                const double e_thr =
                    quantize_throttle_cpp(raw_thr, eb_eng, p.engine_count, p.min_engine_throttle);
                double thrust = e_thr > 0.0 ? (e_thr * full_t) : 0.0;
                flow = e_thr > 0.0 ? (e_thr * p.sea_level_thrust_n / (p.sea_level_isp_s * kG0)) : 0.0;
                if (p.use_v60_core_physics && e_thr > 0.0) {
                    const int n_e = std::clamp(eb_eng, 1, 7);
                    const double th_per = clamp_val(e_thr * (7.0 / static_cast<double>(n_e)), 0.0, 1.2);
                    const auto eo = forces::compute_single_engine_thrust_v60(
                        th_per, p_pa, p.sea_level_thrust_n, p.nozzle_exit_area_m2,
                        p.sea_level_isp_s, 1.0, 1.0
                    );
                    thrust = static_cast<double>(n_e) * eo.thrust_n;
                    flow = static_cast<double>(n_e) * eo.flow_kg_s;
                }
                if (p.use_srp_iip_feedforward) {
                    const double body_drag_only = drag_scale_est * q * corr * p.axial_cd_descent * ax_area;
                    const double srp_mult = sys::srp_nominal_drag_multiplier(
                        mach, -spd, thrust, q, r, p.srp_nominal_eta, false
                    );
                    const double delta_drag = body_drag_only * (1.0 - srp_mult);
                    fx += delta_drag * (rx * inv_s);
                    fy += delta_drag * (ry * inv_s);
                    fz += delta_drag * (rz * inv_s);
                }
                fx += thrust * (-rx * inv_s);
                fy += thrust * (-ry * inv_s);
                fz += thrust * (-rz * inv_s);
            }
        }

        const double mid_m = std::max(p.booster_dry_mass_kg, mass - 0.5 * flow * step);
        const double h_c = z > 0.0 ? z : 0.0;
        const double a_cent_z = p.use_wgs84_gravity
                                    ? ((vx * vx) / (r_n_w + h_c) + (vy * vy) / (r_m_w + h_c))
                                    : ((vx * vx + vy * vy) / (kEarthRadiusM + h_c));
        const double g_loc =
            p.use_wgs84_gravity ? earth::wgs84_normal_gravity(p.latitude_deg, z) : earth::fast_gravity(z);
        const double ax = fx / mid_m - 2.0 * (om_y * vz - om_z * vy) + (z < bias_alt_m ? bx : 0.0);
        const double ay = fy / mid_m - 2.0 * (om_z * vx) + (z < bias_alt_m ? by : 0.0);
        const double az = fz / mid_m - g_loc + 2.0 * om_y * vx + a_cent_z;

        x += vx * step + 0.5 * ax * step * step;
        y += vy * step + 0.5 * ay * step * step;
        z += vz * step + 0.5 * az * step * step;
        vx += ax * step;
        vy += ay * step;
        vz += az * step;
        mass = std::max(p.booster_dry_mass_kg, mass - flow * step);
        t += step;
        elapsed += step;
    }

    const double rem_h = std::max(0.0, z);
    const double scale_rem = (rem_h / std::max(-vz, 30.0)) * 0.55;
    return {x + vx * scale_rem, y + vy * scale_rem, peak_q};
}

/// Zero-heap hard-realtime incremental (1 IIP eval per 50 Hz tick) Boostback shooting solver.
/// Mathematically mirrors the synchronous bracket + Brent + vector-refinement loop while keeping
/// worst-case 50 Hz frame latency strictly below the 20 ms avionics deadline.
struct BoostbackPlannerJobCpp {
    static constexpr std::array<double, 8> kLims{1.5, 4.0, 10.0, 18.0, 28.0, 40.0, 54.0, 72.0};
    int stage{0};  // 0=Idle, 1=Bracket, 2=Brent, 3=RefineEval
    bool ready{false};
    bool asds_active{false};
    bool in_boostback{false};
    bool bb_needed{false};
    double t0_s{0.0};
    Vec3 pos0{0.0, 0.0, 0.0};
    Vec3 vel0{0.0, 0.0, 0.0};
    double mass0{0.0};
    double thr0{0.0};
    double drag_scale_est{1.0};
    double handoff_z_m{150.0};
    double dt_rk{0.40};
    double max_dur_s{78.0};
    Vec2 tgt{0.0, 0.0};
    Vec2 m0_init{0.0, 0.0};
    Vec2 b_dir{-1.0, 0.0};
    Vec2 eff_m{0.0, 0.0};
    TrajectoryPredParams tp{};

    int lim_idx{0};
    double pt{0.0}, pv{0.0}, bt{0.0}, ba{1e18};
    double a{0.0}, b{0.0}, c{0.0}, fa{0.0}, fb{0.0}, fc{0.0}, d{0.0}, e{0.0};
    int brent_it{0};
    double dur{0.0};
    int ref_it{0};
    int n_ref{1};

    [[nodiscard]] bool active() const noexcept { return stage != 0; }
    void reset() noexcept { stage = 0; ready = false; }

    [[nodiscard]] double eval_proj(
        double trial_dur,
        const atmo::AtmosphereLUTCORE& atmo_lut,
        const atmo::Wind3DLUTCORE& wind_lut
    ) const noexcept {
        const Vec3 p = predict_rtls_iip_3d(
            pos0, vel0, mass0, t0_s, thr0, trial_dur, b_dir, false, true,
            handoff_z_m, dt_rk, 0.0, 0.0, drag_scale_est, atmo_lut, wind_lut, tp
        );
        return (p[0] - tgt[0]) * (-b_dir[0]) + (p[1] - tgt[1]) * (-b_dir[1]);
    }

    void finalize() noexcept {
        dur = clamp_val(dur, 0.0, max_dur_s);
        bb_needed = (dur > 0.15);
        stage = 0;
        ready = true;
    }

    /// Start job with exactly 1 IIP evaluation (dur = 0.0) to obtain instant initial direction & need.
    void start(
        const Vec3& pos_in,
        const Vec3& vel_in,
        double mass_in,
        double time_in,
        double thr_in,
        double prop_kg_in,
        double drag_est_in,
        const Vec2& cur_dir_in,
        const Vec2& tgt_in,
        double miss_tol_m,
        double handoff_z_in,
        bool is_asds,
        bool is_bb_phase,
        double max_dur_in,
        const TrajectoryPredParams& tp_in,
        const atmo::AtmosphereLUTCORE& atmo_lut,
        const atmo::Wind3DLUTCORE& wind_lut
    ) noexcept {
        stage = 0;
        ready = false;
        asds_active = is_asds;
        in_boostback = is_bb_phase;
        t0_s = time_in;
        pos0 = pos_in;
        vel0 = vel_in;
        mass0 = mass_in;
        thr0 = thr_in;
        drag_scale_est = drag_est_in;
        handoff_z_m = handoff_z_in;
        dt_rk = 0.40;
        max_dur_s = max_dur_in;
        tgt = tgt_in;
        tp = tp_in;
        n_ref = (is_asds && (!is_bb_phase)) ? 3 : 1;
        ref_it = 0;

        const Vec3 iip0 = predict_rtls_iip_3d(
            pos0, vel0, mass0, t0_s, thr0, 0.0, cur_dir_in, false, true,
            handoff_z_m, dt_rk, 0.0, 0.0, drag_scale_est, atmo_lut, wind_lut, tp
        );
        m0_init = {iip0[0] - tgt[0], iip0[1] - tgt[1]};
        const double md0 = std::hypot(m0_init[0], m0_init[1]);
        if (md0 <= miss_tol_m || prop_kg_in < (is_asds ? 5'800.0 : 2'450.0)) {
            b_dir = cur_dir_in;
            dur = 0.0;
            bb_needed = is_bb_phase;
            stage = 0;
            ready = true;
            return;
        }
        b_dir = {-m0_init[0] / md0, -m0_init[1] / md0};
        eff_m = m0_init;
        bb_needed = true;
        pt = 0.0;
        pv = md0;  // Exact (iip0 - tgt) . (-b_dir) without redundant dur=0 eval
        bt = 0.0;
        ba = md0;
        lim_idx = 0;
        stage = 1;
    }

    /// Advance solver by at most 1 IIP evaluation on the current 50 Hz tick.
    void tick_one_eval(
        const atmo::AtmosphereLUTCORE& atmo_lut,
        const atmo::Wind3DLUTCORE& wind_lut
    ) noexcept {
        if (stage == 0) return;

        if (stage == 1) {
            const double lim = kLims[static_cast<std::size_t>(lim_idx)];
            const double val = eval_proj(lim, atmo_lut, wind_lut);
            if (std::abs(val) < ba) {
                ba = std::abs(val);
                bt = lim;
            }
            if (pv * val <= 0.0) {
                if (std::abs(pv) <= 1e-9) {
                    dur = pt;
                    stage = 3;
                } else if (std::abs(val) <= 1e-9) {
                    dur = lim;
                    stage = 3;
                } else {
                    a = pt; b = lim; fa = pv; fb = val;
                    c = a; fc = fa; d = b - a; e = d;
                    brent_it = 0;
                    stage = 2;
                }
                return;
            }
            pt = lim;
            pv = val;
            ++lim_idx;
            if (lim_idx >= static_cast<int>(kLims.size())) {
                dur = asds_active ? std::min(bt, 12.0) : bt;
                stage = 3;
            }
            return;
        }

        if (stage == 2) {
            constexpr double kTol = 0.02;
            if (brent_it >= 18) {
                dur = b;
                stage = 3;
            } else {
                if (fb * fc > 0.0) {
                    c = a; fc = fa; d = e = b - a;
                }
                if (std::abs(fc) < std::abs(fb)) {
                    a = b; b = c; c = a;
                    fa = fb; fb = fc; fc = fa;
                }
                const double m = 0.5 * (c - b);
                if (std::abs(m) <= kTol || std::abs(fb) <= 1e-9) {
                    dur = b;
                    stage = 3;
                } else {
                    if (std::abs(e) >= kTol && std::abs(fa) > std::abs(fb)) {
                        const double s = fb / fa;
                        double p_num = 0.0, q_den = 0.0;
                        if (a == c) {
                            p_num = 2.0 * m * s;
                            q_den = 1.0 - s;
                        } else {
                            const double q0 = fa / fc;
                            const double r_val = fb / fc;
                            p_num = s * (2.0 * m * q0 * (q0 - r_val) - (b - a) * (r_val - 1.0));
                            q_den = (q0 - 1.0) * (r_val - 1.0) * (s - 1.0);
                        }
                        if (p_num > 0.0) q_den = -q_den;
                        else p_num = -p_num;
                        if (2.0 * p_num <
                            std::min(3.0 * m * q_den - std::abs(kTol * q_den), std::abs(e * q_den))) {
                            e = d;
                            d = p_num / q_den;
                        } else {
                            d = e = m;
                        }
                    } else {
                        d = e = m;
                    }
                    a = b;
                    fa = fb;
                    b += (std::abs(d) > kTol) ? d : ((m > 0.0) ? kTol : -kTol);
                    fb = eval_proj(b, atmo_lut, wind_lut);
                    ++brent_it;
                    return;
                }
            }
        }

        if (stage == 3) {
            if (ref_it >= n_ref || dur <= 1.0) {
                finalize();
                return;
            }
            const Vec3 pr = predict_rtls_iip_3d(
                pos0, vel0, mass0, t0_s, thr0, dur, b_dir, false, true,
                handoff_z_m, dt_rk, 0.0, 0.0, drag_scale_est, atmo_lut, wind_lut, tp
            );
            const Vec2 rv{pr[0] - tgt[0], pr[1] - tgt[1]};
            const double rn = std::hypot(rv[0], rv[1]);
            if (rn <= (ref_it == 0 ? 40.0 : 180.0)) {
                finalize();
                return;
            }
            eff_m = {eff_m[0] + 0.85 * rv[0], eff_m[1] + 0.85 * rv[1]};
            const double en = std::hypot(eff_m[0], eff_m[1]);
            if (en <= 1e-6) {
                finalize();
                return;
            }
            const Vec2 bn{-eff_m[0] / en, -eff_m[1] / en};
            const double max_rot = asds_active ? (in_boostback ? 0.04 : 0.80) : 0.30;
            const double da = clamp_val(
                std::atan2(
                    b_dir[0] * bn[1] - b_dir[1] * bn[0],
                    clamp_val(b_dir[0] * bn[0] + b_dir[1] * bn[1], -1.0, 1.0)
                ),
                -max_rot,
                max_rot
            );
            const double cs = std::cos(da), sn = std::sin(da);
            const Vec2 b2{cs * b_dir[0] - sn * b_dir[1], sn * b_dir[0] + cs * b_dir[1]};
            const double n2 = std::max(std::hypot(b2[0], b2[1]), 1e-9);
            b_dir = {b2[0] / n2, b2[1] / n2};
            ++ref_it;
            if (rn > 150.0) {
                pt = 0.0;
                pv = m0_init[0] * (-b_dir[0]) + m0_init[1] * (-b_dir[1]);
                bt = 0.0;
                ba = std::abs(pv);
                lim_idx = 0;
                stage = 1;
            } else if (ref_it >= n_ref) {
                finalize();
            }
        }
    }
};

}  // namespace dm100::gnc
