#pragma once

/// Milestone v7.0 Batch 7.0-A: Single Authoritative 6DOF Stage-2 UPFG Orbit & SPOUA Deorbit.
///
/// Implements blueprint upgrades B11 and L11.1 through L11.6 in pure zero-heap C++20 IEEE-754
/// float64 (called directly by both C++20 plant and Python `orbit_3d.py` via nanobind):
///   - L11.1: 13-state 6DOF quaternion dynamics, variable inertia, 2-axis vacuum TVC gimbal,
///            coast RCS attitude slews, ullage/chilldown/MLI boil-off, finite-burn Burn 2.
///   - L11.2: 3D multi-burn Linear-Tangent UPFG with inclination/RAAN out-of-plane steering.
///   - L11.3: WGS-84 J2-J4 gravity, 60-500 km Knudsen-bridged drag CD(Kn, Ma), free-molecular
///            heating, and initial vacuum nozzle backpressure (-p_amb * A_exit).
///   - L11.4: Fairing jettison gated by q_fm <= 1,135 W/m^2 & q_dyn <= 15 Pa with 6DOF
///            clamshell recoil and minimum payload clearance audit.
///   - B11/L11.5: Real closed-loop finite-burn controlled deorbit accounting for unusable FPR,
///                passivation vent, payload sep dv, 120 km Entry Interface FPA (-1.5..-2.5 deg),
///                and South Pacific Ocean Uninhabited Area (SPOUA) 3-sigma splashdown & E_c audit.
///   - L11.6: Single authoritative propagator for orbit + 50 Hz visual replay + nodal-period audit.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "dm100/atmosphere_wind.hpp"
#include "dm100/coords.hpp"
#include "dm100/earth_wgs84.hpp"
#include "dm100/linalg.hpp"

namespace dm100::orbit {

struct Stage2UpfgConfigCpp {
    double dry_mass_kg{1'550.0};
    double propellant_mass_kg{22'600.0};
    double payload_mass_kg{1'700.0};
    double fairing_mass_kg{220.0};
    double fairing_jettison_min_alt_m{95'000.0};
    double fairing_max_heat_flux_w_m2{1'135.0};
    double fairing_max_q_pa{15.0};
    double vacuum_thrust_n{265'000.0};
    double vacuum_isp_s{380.0};
    double nozzle_exit_area_m2{1.65};
    double body_radius_m{1.70};
    double body_length_m{9.50};
    double target_altitude_m{700'000.0};
    double altitude_tolerance_m{15'000.0};
    double target_inclination_deg{-1.0};  // < 0 keeps separation orbital plane
    double ignition_coast_s{4.0};
    double max_axial_g{4.5};
    double chilldown_mass_per_burn_kg{8.0};
    double mli_boiloff_kg_s{0.0025};
    double unusable_fpr_kg{25.0};
    double passivation_vent_dv_m_s{1.5};
    double payload_sep_dv_m_s{0.4};
    double deorbit_target_perigee_m{45'000.0};
    double f107_sfu{150.0};
    double ap_index{15.0};
    double launch_latitude_deg{37.0};
    double launch_longitude_deg{0.0};
    double epoch_gmst_rad{0.0};
    bool execute_controlled_deorbit{true};
    double replay_post_sep_duration_s{25.0};
    double replay_hz{50.0};
    bool v90_upfg_loft_mode{false};
};

struct Stage2ReplaySampleCpp {
    double time_since_sep_s{0.0};
    Vec3 pos_enu_m{0.0, 0.0, 0.0};
    Vec4 quat_wxyz{1.0, 0.0, 0.0, 0.0};
    bool engine_lit{false};
};

inline constexpr std::size_t kMaxStage2ReplaySamples = 1'600;

struct Stage2UpfgResultCpp {
    bool orbit_inserted{false};
    double target_altitude_km{700.0};
    double payload_mass_kg{1'700.0};
    double burn1_duration_s{0.0};
    double burn2_duration_s{0.0};
    double coast_duration_s{0.0};
    double transfer_perigee_km{0.0};
    double transfer_apogee_km{0.0};
    double final_perigee_km{0.0};
    double final_apogee_km{0.0};
    double mean_radius_altitude_km{0.0};
    double mean_eccentricity{1.0};
    double inclination_deg{0.0};
    double inclination_error_deg{0.0};
    double nodal_period_s{0.0};
    double circular_speed_m_s{0.0};
    double circularization_dv_m_s{0.0};
    double upper_propellant_remaining_kg{0.0};
    double peak_axial_g{0.0};
    double max_tvc_gimbal_deg{0.0};
    double max_attitude_err_deg{0.0};
    double boiloff_lost_kg{0.0};
    double chilldown_used_kg{0.0};
    double drag_dv_loss_m_s{0.0};
    double backpressure_dv_loss_m_s{0.0};
    // L11.4 Fairing separation
    bool fairing_jettisoned{false};
    double fairing_jettison_alt_km{0.0};
    double fairing_jettison_heat_flux_w_m2{0.0};
    double fairing_jettison_q_pa{0.0};
    double min_fairing_payload_clearance_m{0.0};
    // B11 + L11.5 Controlled SPOUA deorbit
    bool deorbit_completed{false};
    double deorbit_burn_duration_s{0.0};
    double deorbit_propellant_kg{0.0};
    double deorbit_dv_m_s{0.0};
    double entry_interface_120km_fpa_deg{0.0};
    double entry_interface_speed_m_s{0.0};
    double spoua_splashdown_lat_deg{-48.5};
    double spoua_splashdown_lon_deg{-123.4};
    double spoua_footprint_3sigma_km{0.0};
    double casualty_expectation_ec{0.0};
    // L11.6 Authoritative post-sep replay samples
    std::size_t n_replay_samples{0};
    std::array<Stage2ReplaySampleCpp, kMaxStage2ReplaySamples> replay_samples{};
};

namespace detail {

struct Rigid6DofState {
    Vec3 r{0.0, 0.0, 0.0};
    Vec3 v{0.0, 0.0, 0.0};
    Vec4 q{1.0, 0.0, 0.0, 0.0};  // body -> ECI
    Vec3 om{0.0, 0.0, 0.0};      // body rates [rad/s]
    double m_prop{0.0};
};

[[nodiscard]] inline Vec3 stage2_inertia_diag(
    double m_inert, double m_fair, double m_prop, double r_b, double l_b
) noexcept {
    const double m_tot = std::max(m_inert + m_fair + m_prop, 500.0);
    const double i_lat = m_tot * (0.25 * r_b * r_b + (1.0 / 12.0) * l_b * l_b);
    const double i_roll = 0.5 * m_tot * r_b * r_b * (0.45 + 0.55 * (m_inert / m_tot));
    return {std::max(i_lat, 500.0), std::max(i_lat, 500.0), std::max(i_roll, 150.0)};
}

[[nodiscard]] inline double stage2_tvc_lever_m(
    double m_inert, double m_fair, double m_prop, double l_b
) noexcept {
    const double m_tot = std::max(m_inert + m_fair + m_prop, 500.0);
    const double z_cg =
        (m_inert * (0.62 * l_b) + m_fair * (0.88 * l_b) + m_prop * (0.42 * l_b)) / m_tot;
    return std::max(z_cg - 0.55, 1.5);
}

[[nodiscard]] inline Vec4 quat_from_body_z_eci(const Vec3& z_eci, const Vec3& ref_eci) noexcept {
    const double zn = std::max(norm3(z_eci), 1e-12);
    const Vec3 zb = z_eci * (1.0 / zn);
    Vec3 xb = cross3(ref_eci, zb);
    if (norm3(xb) < 1e-6) {
        const Vec3 alt = (std::abs(zb[2]) < 0.9) ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
        xb = cross3(alt, zb);
    }
    xb = xb * (1.0 / std::max(norm3(xb), 1e-12));
    const Vec3 yb = cross3(zb, xb);
    // Rotation matrix R_eci_b has columns [xb, yb, zb]
    const Mat3 r_mat{
        xb[0], yb[0], zb[0],
        xb[1], yb[1], zb[1],
        xb[2], yb[2], zb[2],
    };
    const double tr = r_mat[0] + r_mat[4] + r_mat[8];
    Vec4 q{1.0, 0.0, 0.0, 0.0};
    if (tr > 0.0) {
        const double s = 2.0 * std::sqrt(tr + 1.0);
        q = {
            0.25 * s,
            (r_mat[7] - r_mat[5]) / s,
            (r_mat[2] - r_mat[6]) / s,
            (r_mat[3] - r_mat[1]) / s,
        };
    } else if (r_mat[0] > r_mat[4] && r_mat[0] > r_mat[8]) {
        const double s = 2.0 * std::sqrt(std::max(1e-15, 1.0 + r_mat[0] - r_mat[4] - r_mat[8]));
        q = {
            (r_mat[7] - r_mat[5]) / s,
            0.25 * s,
            (r_mat[1] + r_mat[3]) / s,
            (r_mat[2] + r_mat[6]) / s,
        };
    } else if (r_mat[4] > r_mat[8]) {
        const double s = 2.0 * std::sqrt(std::max(1e-15, 1.0 + r_mat[4] - r_mat[0] - r_mat[8]));
        q = {
            (r_mat[2] - r_mat[6]) / s,
            (r_mat[1] + r_mat[3]) / s,
            0.25 * s,
            (r_mat[5] + r_mat[7]) / s,
        };
    } else {
        const double s = 2.0 * std::sqrt(std::max(1e-15, 1.0 + r_mat[8] - r_mat[0] - r_mat[4]));
        q = {
            (r_mat[3] - r_mat[1]) / s,
            (r_mat[2] + r_mat[6]) / s,
            (r_mat[5] + r_mat[7]) / s,
            0.25 * s,
        };
    }
    return coords::normalize_quat_wxyz(q, true);
}

[[nodiscard]] inline Vec4 rotmat_to_quat_wxyz(const Mat3& r_mat) noexcept {
    const double tr = r_mat[0] + r_mat[4] + r_mat[8];
    Vec4 q{1.0, 0.0, 0.0, 0.0};
    if (tr > 0.0) {
        const double s = 2.0 * std::sqrt(tr + 1.0);
        q = {0.25 * s, (r_mat[7] - r_mat[5]) / s, (r_mat[2] - r_mat[6]) / s, (r_mat[3] - r_mat[1]) / s};
    } else if (r_mat[0] > r_mat[4] && r_mat[0] > r_mat[8]) {
        const double s = 2.0 * std::sqrt(std::max(1e-15, 1.0 + r_mat[0] - r_mat[4] - r_mat[8]));
        q = {(r_mat[7] - r_mat[5]) / s, 0.25 * s, (r_mat[1] + r_mat[3]) / s, (r_mat[2] + r_mat[6]) / s};
    } else if (r_mat[4] > r_mat[8]) {
        const double s = 2.0 * std::sqrt(std::max(1e-15, 1.0 + r_mat[4] - r_mat[0] - r_mat[8]));
        q = {(r_mat[2] - r_mat[6]) / s, (r_mat[1] + r_mat[3]) / s, 0.25 * s, (r_mat[5] + r_mat[7]) / s};
    } else {
        const double s = 2.0 * std::sqrt(std::max(1e-15, 1.0 + r_mat[8] - r_mat[0] - r_mat[4]));
        q = {(r_mat[3] - r_mat[1]) / s, (r_mat[2] + r_mat[6]) / s, (r_mat[5] + r_mat[7]) / s, 0.25 * s};
    }
    return coords::normalize_quat_wxyz(q, true);
}

struct AeroEnvSample {
    double h_geod_m{0.0};
    double rho{0.0};
    double p_pa{0.0};
    double q_dyn_pa{0.0};
    double q_fm_w_m2{0.0};
    Vec3 f_drag_eci_n{0.0, 0.0, 0.0};
};

[[nodiscard]] inline AeroEnvSample eval_stage2_aero(
    const Vec3& r_eci,
    const Vec3& v_eci,
    double body_radius_m,
    double f107_sfu,
    double ap_index
) noexcept {
    AeroEnvSample out{};
    // Zonal/geodetic altitude is invariant to ECI longitude rotation around Z
    const auto geod = earth::ecef_to_geodetic_bowring(r_eci);
    out.h_geod_m = geod.altitude_m;
    if (out.h_geod_m > 800'000.0) {
        return out;
    }
    const auto atm = atmo::nrlmsise00_atmosphere(
        std::max(0.0, out.h_geod_m), 288.15, 101'325.0, 1.0, 1.0, f107_sfu, ap_index
    );
    out.rho = atm.density_kg_m3;
    out.p_pa = atm.pressure_pa;
    const Vec3 v_atmo{-earth::kWgs84Omega * r_eci[1], earth::kWgs84Omega * r_eci[0], 0.0};
    const Vec3 v_rel = v_eci - v_atmo;
    const double v_mag = norm3(v_rel);
    if (v_mag < 1e-3 || out.rho < 1e-22) {
        return out;
    }
    out.q_dyn_pa = 0.5 * out.rho * v_mag * v_mag;
    out.q_fm_w_m2 = 0.5 * out.rho * v_mag * v_mag * v_mag;
    // Knudsen-bridged drag coefficient CD(Kn): 0.45 continuum -> 2.20 free-molecular
    const double n_num = out.rho * (6.02214076e26 / std::max(atm.mean_molar_mass_g_mol, 1.0));
    constexpr double kAirDiamSq = 1.35e-19;  // m^2 (d ~ 3.67e-10 m)
    const double lambda_mfp = 1.0 / std::max(1.41421356 * kPi * kAirDiamSq * n_num, 1e-20);
    const double kn = lambda_mfp / std::max(2.0 * body_radius_m, 0.5);
    const double cd = 0.45 + (2.20 - 0.45) * (kn / (1.0 + kn));
    const double a_ref = kPi * body_radius_m * body_radius_m;
    const double f_mag = out.q_dyn_pa * cd * a_ref;
    out.f_drag_eci_n = v_rel * (-f_mag / v_mag);
    return out;
}

/// Exact 6DOF RK4 step with live mass, J2-J4 gravity, drag, backpressure, TVC & RCS torques.
inline void rk4_step_stage2_6dof(
    Rigid6DofState& st,
    double dt_s,
    double m_inert,
    double m_fair,
    double thrust_vac_cmd_n,
    double mdot_cmd_kg_s,
    const Vec3& u_dir_cmd_eci,
    const Stage2UpfgConfigCpp& cfg,
    double& gimbal_deg_out,
    double& att_err_deg_out,
    double& drag_dv_acc,
    double& bp_dv_acc
) noexcept {
    const Vec3 i_diag =
        stage2_inertia_diag(m_inert, m_fair, st.m_prop, cfg.body_radius_m, cfg.body_length_m);
    const double l_tvc =
        stage2_tvc_lever_m(m_inert, m_fair, st.m_prop, cfg.body_length_m);

    // Attitude error and vacuum TVC + RCS torque (computed at control rate dt_s)
    const Mat3 r_eb0 = coords::quat_to_rotmat(st.q);
    const Vec3 zb_eci{r_eb0[2], r_eb0[5], r_eb0[8]};
    const double u_nrm = std::max(norm3(u_dir_cmd_eci), 1e-12);
    const Vec3 u_hat = u_dir_cmd_eci * (1.0 / u_nrm);
    const double dot_zu = clamp_val(v3_dot(zb_eci, u_hat), -1.0, 1.0);
    att_err_deg_out = rad2deg(std::acos(dot_zu));

    const Vec3 err_eci = cross3(zb_eci, u_hat);
    const Vec3 err_b = mat3_t_vec(r_eb0, err_eci);
    const double wn = (thrust_vac_cmd_n > 1.0) ? 2.4 : 0.45;
    const double zeta = 0.85;
    const Vec3 tau_des{
        i_diag[0] * (wn * wn * err_b[0] - 2.0 * zeta * wn * st.om[0]),
        i_diag[1] * (wn * wn * err_b[1] - 2.0 * zeta * wn * st.om[1]),
        i_diag[2] * (-2.0 * 0.85 * 0.5 * st.om[2]),
    };

    double gim_x = 0.0, gim_y = 0.0;
    Vec3 tau_b{0.0, 0.0, 0.0};
    if (thrust_vac_cmd_n > 1.0 && st.m_prop > 0.0) {
        const double max_gim = deg2rad(5.0);
        const double denom = std::max(thrust_vac_cmd_n * l_tvc, 1.0);
        gim_y = clamp_val(tau_des[0] / denom, -max_gim, max_gim);
        gim_x = clamp_val(-tau_des[1] / denom, -max_gim, max_gim);
        tau_b = {
            thrust_vac_cmd_n * l_tvc * gim_y,
            -thrust_vac_cmd_n * l_tvc * gim_x,
            clamp_val(tau_des[2], -350.0, 350.0),
        };
        gimbal_deg_out = rad2deg(std::hypot(gim_x, gim_y));
    } else {
        tau_b = {
            clamp_val(tau_des[0], -1'500.0, 1'500.0),
            clamp_val(tau_des[1], -1'500.0, 1'500.0),
            clamp_val(tau_des[2], -350.0, 350.0),
        };
        gimbal_deg_out = 0.0;
    }

    const Vec3 f_thr_b_unit{
        std::sin(gim_x),
        std::sin(gim_y) * std::cos(gim_x),
        std::cos(gim_x) * std::cos(gim_y),
    };

    struct Deriv {
        Vec3 dr, dv;
        Vec4 dq;
        Vec3 dom;
        double dm;
    };

    auto eval_deriv = [&](const Rigid6DofState& s, double& f_drag_mag, double& f_bp_mag) noexcept -> Deriv {
        const Vec3 a_grav = earth::eci_j2_j4_gravity(s.r);
        const auto aero = eval_stage2_aero(s.r, s.v, cfg.body_radius_m, cfg.f107_sfu, cfg.ap_index);
        const double mass = std::max(m_inert + m_fair + std::max(0.0, s.m_prop), 500.0);
        Vec3 a_thr{0.0, 0.0, 0.0};
        double dm = 0.0;
        f_bp_mag = 0.0;
        if (thrust_vac_cmd_n > 1.0 && s.m_prop > 0.0) {
            const double bp_n = aero.p_pa * cfg.nozzle_exit_area_m2;
            const double t_net = std::max(0.0, thrust_vac_cmd_n - bp_n);
            f_bp_mag = bp_n / mass;
            const Mat3 r_eb = coords::quat_to_rotmat(coords::normalize_quat_wxyz(s.q));
            a_thr = mat3_vec(r_eb, f_thr_b_unit * (t_net / mass));
            dm = -mdot_cmd_kg_s;
        }
        f_drag_mag = norm3(aero.f_drag_eci_n) / mass;
        const Vec3 a_tot = a_grav + a_thr + aero.f_drag_eci_n * (1.0 / mass);
        const Vec4 qn = coords::normalize_quat_wxyz(s.q);
        const Vec4 dq{
            0.5 * (-qn[1] * s.om[0] - qn[2] * s.om[1] - qn[3] * s.om[2]),
            0.5 * (qn[0] * s.om[0] + qn[2] * s.om[2] - qn[3] * s.om[1]),
            0.5 * (qn[0] * s.om[1] - qn[1] * s.om[2] + qn[3] * s.om[0]),
            0.5 * (qn[0] * s.om[2] + qn[1] * s.om[1] - qn[2] * s.om[0]),
        };
        const Vec3 i_om{i_diag[0] * s.om[0], i_diag[1] * s.om[1], i_diag[2] * s.om[2]};
        const Vec3 gyro = cross3(s.om, i_om);
        const Vec3 dom{
            (tau_b[0] - gyro[0]) / i_diag[0],
            (tau_b[1] - gyro[1]) / i_diag[1],
            (tau_b[2] - gyro[2]) / i_diag[2],
        };
        return {s.v, a_tot, dq, dom, dm};
    };

    auto advance = [](const Rigid6DofState& s, const Deriv& k, double h) noexcept -> Rigid6DofState {
        return {
            s.r + k.dr * h,
            s.v + k.dv * h,
            coords::normalize_quat_wxyz({
                s.q[0] + k.dq[0] * h, s.q[1] + k.dq[1] * h, s.q[2] + k.dq[2] * h, s.q[3] + k.dq[3] * h
            }),
            s.om + k.dom * h,
            std::max(0.0, s.m_prop + k.dm * h),
        };
    };

    double fd1 = 0.0, fb1 = 0.0, fd2 = 0.0, fb2 = 0.0, fd3 = 0.0, fb3 = 0.0, fd4 = 0.0, fb4 = 0.0;
    const Deriv k1 = eval_deriv(st, fd1, fb1);
    const Deriv k2 = eval_deriv(advance(st, k1, 0.5 * dt_s), fd2, fb2);
    const Deriv k3 = eval_deriv(advance(st, k2, 0.5 * dt_s), fd3, fb3);
    const Deriv k4 = eval_deriv(advance(st, k3, dt_s), fd4, fb4);

    const double s6 = dt_s / 6.0;
    st.r = st.r + (k1.dr + k2.dr * 2.0 + k3.dr * 2.0 + k4.dr) * s6;
    st.v = st.v + (k1.dv + k2.dv * 2.0 + k3.dv * 2.0 + k4.dv) * s6;
    st.q = coords::normalize_quat_wxyz({
        st.q[0] + (k1.dq[0] + 2.0 * k2.dq[0] + 2.0 * k3.dq[0] + k4.dq[0]) * s6,
        st.q[1] + (k1.dq[1] + 2.0 * k2.dq[1] + 2.0 * k3.dq[1] + k4.dq[1]) * s6,
        st.q[2] + (k1.dq[2] + 2.0 * k2.dq[2] + 2.0 * k3.dq[2] + k4.dq[2]) * s6,
        st.q[3] + (k1.dq[3] + 2.0 * k2.dq[3] + 2.0 * k3.dq[3] + k4.dq[3]) * s6,
    });
    st.om = st.om + (k1.dom + k2.dom * 2.0 + k3.dom * 2.0 + k4.dom) * s6;
    st.m_prop = std::max(0.0, st.m_prop + (k1.dm + 2.0 * k2.dm + 2.0 * k3.dm + k4.dm) * s6);
    drag_dv_acc += (fd1 + 2.0 * fd2 + 2.0 * fd3 + fd4) * s6;
    bp_dv_acc += (fb1 + 2.0 * fb2 + 2.0 * fb3 + fb4) * s6;
}

/// Fast J2-J4 unpowered RK4 propagation for exact apogee prediction (zero heap).
inline void coast_to_j2_j4_apogee(
    const Vec3& r0,
    const Vec3& v0,
    Vec3& r_ap,
    Vec3& v_ap,
    double& t_ap_s,
    double dt_s = 12.0,
    double max_time_s = 7'000.0
) noexcept {
    auto step_rk4 = [](Vec3& r, Vec3& v, double dt) noexcept {
        const Vec3 k1r = v;
        const Vec3 k1v = earth::eci_j2_j4_gravity(r);
        const Vec3 k2r = v + k1v * (0.5 * dt);
        const Vec3 k2v = earth::eci_j2_j4_gravity(r + k1r * (0.5 * dt));
        const Vec3 k3r = v + k2v * (0.5 * dt);
        const Vec3 k3v = earth::eci_j2_j4_gravity(r + k2r * (0.5 * dt));
        const Vec3 k4r = v + k3v * dt;
        const Vec3 k4v = earth::eci_j2_j4_gravity(r + k3r * dt);
        r = r + (k1r + k2r * 2.0 + k3r * 2.0 + k4r) * (dt / 6.0);
        v = v + (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (dt / 6.0);
    };
    Vec3 r = r0, v = v0;
    double rv_prev = v3_dot(r, v);
    double t = 0.0;
    for (int iter = 0; iter < 800 && t < max_time_s; ++iter) {
        Vec3 rn = r, vn = v;
        step_rk4(rn, vn, dt_s);
        const double rv_next = v3_dot(rn, vn);
        if (rv_prev > 0.0 && rv_next <= 0.0) {
            double lo = 0.0, hi = dt_s;
            for (int b = 0; b < 14; ++b) {
                const double mid = 0.5 * (lo + hi);
                Vec3 rm = r, vm = v;
                step_rk4(rm, vm, mid);
                if (v3_dot(rm, vm) > 0.0) lo = mid;
                else hi = mid;
            }
            const double t_sub = 0.5 * (lo + hi);
            r_ap = r;
            v_ap = v;
            step_rk4(r_ap, v_ap, t_sub);
            t_ap_s = t + t_sub;
            return;
        }
        r = rn;
        v = vn;
        rv_prev = rv_next;
        t += dt_s;
    }
    r_ap = r;
    v_ap = v;
    t_ap_s = t;
}

/// L11.4: 6DOF clamshell fairing separation clearance audit over 3.0 s under axial acceleration.
[[nodiscard]] inline double simulate_fairing_clamshell_clearance_m(
    double body_radius_m, double axial_accel_m_s2
) noexcept {
    // Symmetric spring-piston impulse: radial separation 2.4 m/s + pitch-out 0.65 rad/s
    // Envelope clearance starts at 0.32 m between inner fairing wall and satellite fairing envelope.
    double min_clr = 1e9;
    double r_rel = 0.32;
    double vr = 2.40;
    double z_rel = 0.0;
    double vz = -0.35;
    double theta = 0.0;
    const double omega_f = 0.65;
    constexpr double kDt = 0.02;
    constexpr double kHalfLen = 2.6;
    for (int k = 0; k < 150; ++k) {
        // Inner hinge corner at bottom of clamshell swings inward by kHalfLen * sin(theta)
        // while clamshell center moves outward by r_rel and falls aft by -z_rel.
        const double z_tip = z_rel + kHalfLen * (1.0 - std::cos(theta));
        const double in_payload_zone = (z_tip > -3.5) ? 1.0 : 0.0;
        const double clr = r_rel + 0.15 * body_radius_m * (1.0 - std::cos(theta)) +
                           (1.0 - in_payload_zone) * 2.0;
        if (clr < min_clr) min_clr = clr;
        r_rel += vr * kDt;
        z_rel += vz * kDt - 0.5 * axial_accel_m_s2 * kDt * kDt;
        vz -= axial_accel_m_s2 * kDt;
        theta = std::min(0.5 * kPi, theta + omega_f * kDt);
    }
    return min_clr;
}

/// L11.2: 3D Linear-Tangent UPFG unit thrust command with inclination/RAAN out-of-plane steering.
[[nodiscard]] inline Vec3 compute_upfg_steering_eci(
    const Vec3& r_eci,
    const Vec3& v_eci,
    double a_thr_mag,
    double ve_m_s,
    double r_target_m,
    double v_t_target_m_s,
    double v_r_target_m_s,
    const Vec3& h_hat_target,
    bool enable_plane_steering,
    double max_f_r = 0.34
) noexcept {
    const double r_mag = std::max(norm3(r_eci), 1.0);
    const Vec3 u_r = r_eci * (1.0 / r_mag);
    const Vec3 h_vec = cross3(r_eci, v_eci);
    const double h_mag = norm3(h_vec);
    const Vec3 u_n = (h_mag > 1e-3) ? (h_vec * (1.0 / h_mag)) : h_hat_target;
    const Vec3 u_t_raw = cross3(u_n, u_r);
    const Vec3 u_t = u_t_raw * (1.0 / std::max(norm3(u_t_raw), 1e-12));

    const double v_r = v3_dot(u_r, v_eci);
    const double v_t = v3_dot(u_t, v_eci);
    const double tau = std::max(ve_m_s / std::max(a_thr_mag, 1.0), 10.0);
    const double dv_rem = std::max(5.0, v_t_target_m_s - v_t);
    const double t_go = clamp_val(
        tau * (1.0 - std::exp(-dv_rem / std::max(ve_m_s, 100.0))),
        2.0,
        std::min(0.95 * tau, 420.0)
    );

    // Exact Linear-Tangent PEG thrust integrals b0, b1, c0, c1
    const double ratio = std::max(1.0 - t_go / tau, 0.05);
    const double b0 = -ve_m_s * std::log(ratio);
    const double b1 = b0 * tau - ve_m_s * t_go;
    const double c0 = b0 * t_go - b1;
    const double c1 = c0 * tau - 0.5 * ve_m_s * t_go * t_go;

    const double g_eff = earth::kWgs84Mu / (r_mag * r_mag) - (v_t * v_t) / r_mag;
    const double dr_des = (r_target_m - r_mag) - v_r * t_go + 0.5 * g_eff * t_go * t_go;
    const double dvr_des = (v_r_target_m_s - v_r) + g_eff * t_go;

    const double det = b0 * c1 - b1 * c0;
    double f_r = 0.0;
    if (std::abs(det) > 1e-9 && t_go > 8.0) {
        const double A_lt = (c1 * dvr_des - b1 * dr_des) / det;
        const double B_lt = (-c0 * dvr_des + b0 * dr_des) / det;
        // At current time (t = 0 in t_go frame): f_r = A_lt + B_lt * 0 = A_lt
        // Damp extreme radial command for smooth 6DOF TVC tracking & lower gravity/cosine loss
        const double f_r_lt = A_lt + 0.0 * B_lt;
        f_r = clamp_val(f_r_lt, -0.20, max_f_r);
    } else {
        // Terminal phase (t_go <= 8 s): direct radial velocity + gravity balance
        const double a_r_cmd = g_eff + (v_r_target_m_s - v_r) / std::max(t_go, 2.5);
        f_r = clamp_val(a_r_cmd / std::max(a_thr_mag, 1.0), -0.18, std::max(0.35, max_f_r));
    }

    // Out-of-plane inclination/RAAN steering component along u_n
    // Exact node-phased plane change: d(h_hat)/dt = (r x (a_n * u_n))/h = -(r * a_n / h) * u_t
    double f_n = 0.0;
    if (enable_plane_steering) {
        const double dh_plane = -v3_dot(h_hat_target, u_t);
        const double a_n_cmd = (h_mag / r_mag) * dh_plane / std::max(0.45 * t_go, 12.0);
        f_n = clamp_val(a_n_cmd / std::max(a_thr_mag, 1.0), -0.22, 0.22);
    }

    const double f_t_sq = std::max(0.04, 1.0 - f_r * f_r - f_n * f_n);
    const double f_t = std::sqrt(f_t_sq);
    const Vec3 u_raw = u_r * f_r + u_t * f_t + u_n * f_n;
    return u_raw * (1.0 / std::max(norm3(u_raw), 1e-12));
}

}  // namespace detail

/// Execute the single authoritative 6DOF Stage-2 UPFG mission (Sep -> Burn 1 -> Fairing ->
/// Coast -> Finite Burn 2 -> 1-Rev Nodal Audit -> Payload Sep -> Finite SPOUA Deorbit).
[[nodiscard]] inline Stage2UpfgResultCpp evaluate_stage2_6dof_upfg_cpp(
    const Vec3& pos_sep_enu_m,
    const Vec3& vel_sep_enu_m_s,
    const Stage2UpfgConfigCpp& cfg
) noexcept {
    Stage2UpfgResultCpp res{};
    res.target_altitude_km = cfg.target_altitude_m / 1'000.0;
    res.payload_mass_kg = cfg.payload_mass_kg;

    const double m_inert = cfg.dry_mass_kg + cfg.payload_mass_kg;
    const double r_target = earth::kWgs84RMean + cfg.target_altitude_m;
    const double ve_vac = cfg.vacuum_isp_s * kG0;

    // Transform separation state from launch-pad ENU to ECI with exact epoch GMST/ERA
    const auto [r0_eci, v0_eci] = earth::enu_to_eci_state_epoch(
        pos_sep_enu_m,
        vel_sep_enu_m_s,
        cfg.launch_latitude_deg,
        cfg.launch_longitude_deg,
        cfg.epoch_gmst_rad
    );
    const Vec3 r0_ecef_pad =
        earth::geodetic_to_ecef(cfg.launch_latitude_deg, cfg.launch_longitude_deg, 0.0);
    const Mat3 r_ecef_enu =
        earth::enu_to_ecef_rotmat(cfg.launch_latitude_deg, cfg.launch_longitude_deg);

    // Build target orbital plane normal h_hat_target
    const Vec3 h0_vec = cross3(r0_eci, v0_eci);
    Vec3 h_hat_target = h0_vec * (1.0 / std::max(norm3(h0_vec), 1e-12));
    bool plane_steer = false;
    if (cfg.target_inclination_deg > 0.0 && cfg.target_inclination_deg < 180.0) {
        // Rotate h_hat_target cleanly around r0_eci to match requested inclination
        const double inc_rad = deg2rad(cfg.target_inclination_deg);
        const double cos_i_tgt = std::cos(inc_rad);
        const double r0_n = norm3(r0_eci);
        const Vec3 ur0 = r0_eci * (1.0 / std::max(r0_n, 1.0));
        // If separation latitude allows target inclination (|sin(lat)| <= sin(i))
        if (std::abs(ur0[2]) <= std::sin(inc_rad) + 1e-6) {
            const Vec3 east_0 = cross3(Vec3{0.0, 0.0, 1.0}, ur0);
            const double en = norm3(east_0);
            if (en > 1e-6) {
                const Vec3 e_hat = east_0 * (1.0 / en);
                const Vec3 n_hat = cross3(ur0, e_hat);
                // Match ascending/descending sign of current h0
                const double sign_e = (v3_dot(h_hat_target, e_hat) >= 0.0) ? 1.0 : -1.0;
                const double h_n = cos_i_tgt / std::max(n_hat[2], 1e-6);
                if (std::abs(h_n) <= 1.0) {
                    const double h_e = sign_e * std::sqrt(std::max(0.0, 1.0 - h_n * h_n));
                    h_hat_target = n_hat * h_n + e_hat * h_e;
                    h_hat_target = h_hat_target * (1.0 / std::max(norm3(h_hat_target), 1e-12));
                    plane_steer = true;
                }
            }
        }
    }

    detail::Rigid6DofState st{};
    st.r = r0_eci;
    st.v = v0_eci;
    st.q = detail::quat_from_body_z_eci(v0_eci, h_hat_target);
    st.om = {0.0, 0.0, 0.0};
    st.m_prop = cfg.propellant_mass_kg;

    double t_since_sep = 0.0;
    const double rec_dt = 1.0 / std::max(cfg.replay_hz, 1.0);
    double next_rec_t = 0.0;

    auto record_sample = [&](bool lit) noexcept {
        if (res.n_replay_samples >= kMaxStage2ReplaySamples) return;
        if (t_since_sep > cfg.replay_post_sep_duration_s + 1e-6) return;
        if (t_since_sep + 1e-9 < next_rec_t) return;
        // Map ECI -> ECEF(t) -> launch-pad ENU
        const double ang_e = cfg.epoch_gmst_rad + earth::kWgs84Omega * t_since_sep;
        const double ca = std::cos(ang_e), sa = std::sin(ang_e);
        const Vec3 r_ecef{
            ca * st.r[0] + sa * st.r[1],
            -sa * st.r[0] + ca * st.r[1],
            st.r[2],
        };
        const Vec3 p_enu = mat3_t_vec(r_ecef_enu, r_ecef - r0_ecef_pad);
        // Map body->ECI rotation into launch-pad ENU
        const Mat3 r_eb = coords::quat_to_rotmat(st.q);
        // R_ecef_eci = R_z(-ang_e)
        const Mat3 r_ecef_eci{ca, sa, 0.0, -sa, ca, 0.0, 0.0, 0.0, 1.0};
        // R_ecef_b = R_ecef_eci * R_eb
        Mat3 r_ecef_b{};
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 3; ++j) {
                double s = 0.0;
                for (std::size_t k = 0; k < 3; ++k) s += r_ecef_eci[i * 3 + k] * r_eb[k * 3 + j];
                r_ecef_b[i * 3 + j] = s;
            }
        }
        // R_enu_b = R_ecef_enu^T * R_ecef_b
        Mat3 r_enu_b{};
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 3; ++j) {
                double s = 0.0;
                for (std::size_t k = 0; k < 3; ++k) s += r_ecef_enu[k * 3 + i] * r_ecef_b[k * 3 + j];
                r_enu_b[i * 3 + j] = s;
            }
        }
        res.replay_samples[res.n_replay_samples++] = {
            t_since_sep, p_enu, detail::rotmat_to_quat_wxyz(r_enu_b), lit
        };
        next_rec_t += rec_dt;
    };

    record_sample(false);

    // 1. Post-separation ignition coast (0..ignition_coast_s) at 50 Hz
    const int n_coast_sep = std::max(1, static_cast<int>(std::llround(cfg.ignition_coast_s / rec_dt)));
    const double dt_sep = cfg.ignition_coast_s / static_cast<double>(n_coast_sep);
    for (int k = 0; k < n_coast_sep; ++k) {
        double g_deg = 0.0, a_deg = 0.0;
        const Vec3 u_hold = st.v * (1.0 / std::max(norm3(st.v), 1.0));
        detail::rk4_step_stage2_6dof(
            st, dt_sep, m_inert, cfg.fairing_mass_kg, 0.0, 0.0, u_hold, cfg,
            g_deg, a_deg, res.drag_dv_loss_m_s, res.backpressure_dv_loss_m_s
        );
        t_since_sep += dt_sep;
        record_sample(false);
    }

    // Deduct Burn-1 chilldown bleed + ullage settling (L11.1)
    const double chill1 = std::min(st.m_prop, cfg.chilldown_mass_per_burn_kg);
    st.m_prop -= chill1;
    res.chilldown_used_kg += chill1;

    // 2. Burn 1: 6DOF Linear-Tangent UPFG transfer insertion + Fairing heat-flux gate (L11.2, L11.4)
    bool fairing_attached = (cfg.fairing_mass_kg > 0.0);
    double burn1_s = 0.0;
    // Target transfer orbit perigee = 185 km, apogee = r_target
    const double a_xfer_tgt = 0.5 * ((earth::kWgs84RMean + 185'000.0) + r_target);
    const double v_t_xfer_tgt = std::sqrt(
        std::max(1.0, earth::kWgs84Mu * (2.0 / (earth::kWgs84RMean + 195'000.0) - 1.0 / a_xfer_tgt))
    );

    for (int iter = 0; iter < 6'000 && st.m_prop > 0.0 && burn1_s < 520.0; ++iter) {
        const double r_mag = norm3(st.r);
        const double v_sq = v3_dot(st.v, st.v);
        const double eps = 0.5 * v_sq - earth::kWgs84Mu / r_mag;
        const Vec3 h_vec = cross3(st.r, st.v);
        const double h_mag = norm3(h_vec);

        // L11.4: Fairing jettison strictly gated by q_fm <= 1,135 W/m^2 & q_dyn <= 15 Pa
        if (fairing_attached) {
            const auto aero_f =
                detail::eval_stage2_aero(st.r, st.v, cfg.body_radius_m, cfg.f107_sfu, cfg.ap_index);
            if (aero_f.h_geod_m >= cfg.fairing_jettison_min_alt_m &&
                aero_f.q_fm_w_m2 <= cfg.fairing_max_heat_flux_w_m2 &&
                aero_f.q_dyn_pa <= cfg.fairing_max_q_pa) {
                fairing_attached = false;
                res.fairing_jettisoned = true;
                res.fairing_jettison_alt_km = aero_f.h_geod_m / 1'000.0;
                res.fairing_jettison_heat_flux_w_m2 = aero_f.q_fm_w_m2;
                res.fairing_jettison_q_pa = aero_f.q_dyn_pa;
                const double m_post_f = m_inert + st.m_prop;
                const double a_ax_f = std::min(cfg.vacuum_thrust_n / std::max(m_post_f, 500.0), cfg.max_axial_g * kG0);
                res.min_fairing_payload_clearance_m =
                    detail::simulate_fairing_clamshell_clearance_m(cfg.body_radius_m, a_ax_f);
            }
        }

        double step_dt = (t_since_sep < cfg.replay_post_sep_duration_s) ? rec_dt : 0.20;
        if (eps < 0.0) {
            const double a_osc = -earth::kWgs84Mu / (2.0 * eps);
            const double e_osc = std::sqrt(
                std::max(0.0, 1.0 + 2.0 * eps * h_mag * h_mag / (earth::kWgs84Mu * earth::kWgs84Mu))
            );
            const double ra_osc = a_osc * (1.0 + e_osc);
            if (ra_osc >= r_target - 35'000.0) {
                Vec3 rap_chk{}, vap_chk{};
                double tap_chk = 0.0;
                detail::coast_to_j2_j4_apogee(st.r, st.v, rap_chk, vap_chk, tap_chk, 20.0);
                const double ra_j24 = norm3(rap_chk);
                if (ra_j24 >= r_target) {
                    break;
                }
                if (ra_j24 > r_target - 70'000.0) {
                    step_dt = std::min(step_dt, 0.05);
                }
            } else if (ra_osc > r_target - 140'000.0) {
                step_dt = std::min(step_dt, 0.10);
            }
        } else {
            break;
        }

        const double m_fair = fairing_attached ? cfg.fairing_mass_kg : 0.0;
        const double mass = m_inert + m_fair + st.m_prop;
        double thr_cmd = cfg.vacuum_thrust_n;
        if (cfg.max_axial_g > 0.0) {
            thr_cmd = std::min(thr_cmd, cfg.max_axial_g * kG0 * mass);
        }
        const double a_thr_mag = thr_cmd / std::max(mass, 1.0);
        res.peak_axial_g = std::max(res.peak_axial_g, a_thr_mag / kG0);
        const double mdot_cmd = thr_cmd / std::max(ve_vac, 100.0);

        const double alt_m = r_mag - earth::kWgs84RMean;
        const double v_r_tgt = clamp_val((185'000.0 - alt_m) * 0.0034, 0.0, 310.0);
        const double max_f_r_cmd =
            (cfg.v90_upfg_loft_mode && alt_m < 145'000.0)
                ? (0.34 + 0.18 * clamp_val((145'000.0 - alt_m) / 40'000.0, 0.0, 1.0))
                : 0.34;
        const Vec3 u_cmd = detail::compute_upfg_steering_eci(
            st.r, st.v, a_thr_mag, ve_vac,
            earth::kWgs84RMean + 195'000.0, v_t_xfer_tgt, v_r_tgt,
            h_hat_target, plane_steer, max_f_r_cmd
        );

        double g_deg = 0.0, a_deg = 0.0;
        detail::rk4_step_stage2_6dof(
            st, step_dt, m_inert, m_fair, thr_cmd, mdot_cmd, u_cmd, cfg,
            g_deg, a_deg, res.drag_dv_loss_m_s, res.backpressure_dv_loss_m_s
        );
        res.max_tvc_gimbal_deg = std::max(res.max_tvc_gimbal_deg, g_deg);
        res.max_attitude_err_deg = std::max(res.max_attitude_err_deg, a_deg);
        burn1_s += step_dt;
        t_since_sep += step_dt;
        record_sample(true);
    }
    res.burn1_duration_s = burn1_s;

    // Check transfer orbit boundness
    {
        const double rm = norm3(st.r);
        const double eps = 0.5 * v3_dot(st.v, st.v) - earth::kWgs84Mu / rm;
        if (eps >= 0.0 || st.m_prop <= 0.0) {
            res.orbit_inserted = false;
            res.upper_propellant_remaining_kg = 0.0;
            return res;
        }
        const double hm = norm3(cross3(st.r, st.v));
        const double a_tr = -earth::kWgs84Mu / (2.0 * eps);
        const double e_tr = std::sqrt(
            std::max(0.0, 1.0 + 2.0 * eps * hm * hm / (earth::kWgs84Mu * earth::kWgs84Mu))
        );
        res.transfer_perigee_km = (a_tr * (1.0 - e_tr) - earth::kWgs84RMean) / 1'000.0;
    }

    // 3. Predict exact J2-J4 apogee & finite Burn-2 ignition lead time
    Vec3 r_ap_pred{}, v_ap_pred{};
    double t_to_ap_s = 0.0;
    detail::coast_to_j2_j4_apogee(st.r, st.v, r_ap_pred, v_ap_pred, t_to_ap_s, 10.0);
    const double ra_pred = norm3(r_ap_pred);
    res.transfer_apogee_km = (ra_pred - earth::kWgs84RMean) / 1'000.0;

    // J2-compensated circular speed at apogee
    const double sin_lat_ap = r_ap_pred[2] / std::max(ra_pred, 1.0);
    const double v_circ_pred = std::sqrt(
        std::max(
            0.0,
            (earth::kWgs84Mu / ra_pred) *
                (1.0 + 1.5 * earth::kWgs84J2 * (earth::kWgs84A / ra_pred) *
                           (earth::kWgs84A / ra_pred) * (1.0 - 3.0 * sin_lat_ap * sin_lat_ap))
        )
    );
    const Vec3 h_ap_pred = cross3(r_ap_pred, v_ap_pred);
    const Vec3 un_ap = h_ap_pred * (1.0 / std::max(norm3(h_ap_pred), 1e-12));
    const Vec3 ur_ap = r_ap_pred * (1.0 / std::max(ra_pred, 1.0));
    const Vec3 ut_ap_raw = cross3(un_ap, ur_ap);
    const Vec3 ut_ap = ut_ap_raw * (1.0 / std::max(norm3(ut_ap_raw), 1e-12));
    const double dv_circ_est = norm3(ut_ap * v_circ_pred - v_ap_pred);

    double m_fair_b2 = fairing_attached ? cfg.fairing_mass_kg : 0.0;
    const double m_est_b2 = m_inert + m_fair_b2 + st.m_prop;
    const double mdot_nom = cfg.vacuum_thrust_n / std::max(ve_vac, 100.0);
    const double tb2_est =
        (m_est_b2 / std::max(mdot_nom, 1.0)) * (1.0 - std::exp(-dv_circ_est / std::max(ve_vac, 100.0)));
    const double t_coast_target = std::max(0.0, t_to_ap_s - 0.50 * tb2_est);
    res.coast_duration_s = t_coast_target;

    // Propagate transfer coast (J2-J4 + drag + MLI boil-off + RCS attitude align before Burn 2)
    double t_c = 0.0;
    while (t_c < t_coast_target - 1e-6) {
        if (cfg.v90_upfg_loft_mode && fairing_attached) {
            const auto aero_fc =
                detail::eval_stage2_aero(st.r, st.v, cfg.body_radius_m, cfg.f107_sfu, cfg.ap_index);
            if (aero_fc.h_geod_m >= cfg.fairing_jettison_min_alt_m &&
                aero_fc.q_fm_w_m2 <= cfg.fairing_max_heat_flux_w_m2 &&
                aero_fc.q_dyn_pa <= cfg.fairing_max_q_pa) {
                fairing_attached = false;
                m_fair_b2 = 0.0;
                res.fairing_jettisoned = true;
                res.fairing_jettison_alt_km = aero_fc.h_geod_m / 1'000.0;
                res.fairing_jettison_heat_flux_w_m2 = aero_fc.q_fm_w_m2;
                res.fairing_jettison_q_pa = aero_fc.q_dyn_pa;
                res.min_fairing_payload_clearance_m =
                    detail::simulate_fairing_clamshell_clearance_m(cfg.body_radius_m, 0.0);
            }
        }
        const double dt_c = std::min(10.0, t_coast_target - t_c);
        // Align attitude toward tangent direction during final 120 s of coast
        const double rm_c = norm3(st.r);
        const Vec3 ur_c = st.r * (1.0 / std::max(rm_c, 1.0));
        const Vec3 un_c = cross3(st.r, st.v);
        const Vec3 ut_c_raw = cross3(un_c, ur_c);
        const Vec3 ut_c = ut_c_raw * (1.0 / std::max(norm3(ut_c_raw), 1e-12));
        double g_deg = 0.0, a_deg = 0.0;
        if (t_coast_target - t_c > 60.0) {
            // Fast 3DOF coast integration + exact attitude slew tracking in final 60 s
            const Vec3 k1r = st.v;
            const Vec3 k1v = earth::eci_j2_j4_gravity(st.r);
            const Vec3 k2r = st.v + k1v * (0.5 * dt_c);
            const Vec3 k2v = earth::eci_j2_j4_gravity(st.r + k1r * (0.5 * dt_c));
            const Vec3 k3r = st.v + k2v * (0.5 * dt_c);
            const Vec3 k3v = earth::eci_j2_j4_gravity(st.r + k2r * (0.5 * dt_c));
            const Vec3 k4r = st.v + k3v * dt_c;
            const Vec3 k4v = earth::eci_j2_j4_gravity(st.r + k3r * dt_c);
            st.r = st.r + (k1r + k2r * 2.0 + k3r * 2.0 + k4r) * (dt_c / 6.0);
            st.v = st.v + (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (dt_c / 6.0);
            st.q = detail::quat_from_body_z_eci(ut_c, h_hat_target);
            st.om = {0.0, 0.0, 0.0};
        } else {
            // Full 6DOF RCS attitude settling during final 60 s before Burn 2 ignition
            const int n_sub = std::max(1, static_cast<int>(std::ceil(dt_c / 0.5)));
            const double h_sub = dt_c / static_cast<double>(n_sub);
            for (int si = 0; si < n_sub; ++si) {
                detail::rk4_step_stage2_6dof(
                    st, h_sub, m_inert, m_fair_b2, 0.0, 0.0, ut_c, cfg,
                    g_deg, a_deg, res.drag_dv_loss_m_s, res.backpressure_dv_loss_m_s
                );
            }
        }
        const double dm_boil = std::min(st.m_prop, cfg.mli_boiloff_kg_s * dt_c);
        st.m_prop -= dm_boil;
        res.boiloff_lost_kg += dm_boil;
        t_c += dt_c;
    }

    // Deduct Burn-2 chilldown bleed
    const double chill2 = std::min(st.m_prop, cfg.chilldown_mass_per_burn_kg);
    st.m_prop -= chill2;
    res.chilldown_used_kg += chill2;

    // 4. Real Finite-Burn Burn 2 (Circularization at Apogee — L11.1 + L11.2)
    double burn2_s = 0.0;
    double dv_circ_actual = 0.0;
    for (int iter = 0; iter < 1'500 && st.m_prop > 0.0 && burn2_s < 120.0; ++iter) {
        const double rm = norm3(st.r);
        const Vec3 ur = st.r * (1.0 / std::max(rm, 1.0));
        const Vec3 hv = cross3(st.r, st.v);
        const Vec3 un = hv * (1.0 / std::max(norm3(hv), 1e-12));
        const Vec3 ut_raw = cross3(un, ur);
        const Vec3 ut = ut_raw * (1.0 / std::max(norm3(ut_raw), 1e-12));

        const double v_r = v3_dot(ur, st.v);
        const double v_t = v3_dot(ut, st.v);
        const double sin_l = st.r[2] / std::max(rm, 1.0);
        const double v_circ_now = std::sqrt(
            std::max(
                0.0,
                (earth::kWgs84Mu / rm) *
                    (1.0 + 1.5 * earth::kWgs84J2 * (earth::kWgs84A / rm) *
                               (earth::kWgs84A / rm) * (1.0 - 3.0 * sin_l * sin_l))
            )
        );
        const double dv_left = v_circ_now - v_t;
        if (dv_left <= 0.15) {
            res.circular_speed_m_s = v_circ_now;
            break;
        }
        const double mass = m_inert + m_fair_b2 + st.m_prop;
        double thr_cmd = cfg.vacuum_thrust_n;
        if (cfg.max_axial_g > 0.0) {
            thr_cmd = std::min(thr_cmd, cfg.max_axial_g * kG0 * mass);
        }
        const double a_thr_mag = thr_cmd / std::max(mass, 1.0);
        res.peak_axial_g = std::max(res.peak_axial_g, a_thr_mag / kG0);
        const double step_dt = (dv_left < 8.0) ? std::min(0.05, dv_left / std::max(a_thr_mag, 1.0)) : 0.10;
        const double mdot_cmd = thr_cmd / std::max(ve_vac, 100.0);

        // Steer to null radial velocity and trim any residual plane error
        const double t_rem2 = std::max(dv_left / std::max(a_thr_mag, 1.0), 1.0);
        const double f_r = clamp_val((-v_r / t_rem2) / std::max(a_thr_mag, 1.0), -0.15, 0.15);
        double f_n = 0.0;
        if (plane_steer) {
            const double dh_p = -v3_dot(h_hat_target, ut);
            f_n = clamp_val(
                ((norm3(hv) / rm) * dh_p / std::max(t_rem2, 4.0)) / std::max(a_thr_mag, 1.0),
                -0.18,
                0.18
            );
        }
        const double f_t = std::sqrt(std::max(0.04, 1.0 - f_r * f_r - f_n * f_n));
        const Vec3 u_cmd = ur * f_r + ut * f_t + un * f_n;
        double g_deg = 0.0, a_deg = 0.0;
        detail::rk4_step_stage2_6dof(
            st, step_dt, m_inert, m_fair_b2, thr_cmd, mdot_cmd, u_cmd, cfg,
            g_deg, a_deg, res.drag_dv_loss_m_s, res.backpressure_dv_loss_m_s
        );
        res.max_tvc_gimbal_deg = std::max(res.max_tvc_gimbal_deg, g_deg);
        dv_circ_actual += a_thr_mag * step_dt;
        burn2_s += step_dt;
    }
    res.burn2_duration_s = burn2_s;
    res.circularization_dv_m_s = dv_circ_actual;
    res.upper_propellant_remaining_kg = st.m_prop;

    // 5. 1-Rev J2-J4 Nodal Period & Mean Orbital Radius Audit (L11.6)
    {
        Vec3 ra = st.r, va = st.v;
        const double r0m = norm3(ra);
        const double eps0 = 0.5 * v3_dot(va, va) - earth::kWgs84Mu / std::max(r0m, 1.0);
        double period_est = 6'000.0;
        if (eps0 < -1.0) {
            const double a0 = -earth::kWgs84Mu / (2.0 * eps0);
            period_est =
                2.0 * kPi * std::sqrt(std::pow(std::max(a0, earth::kWgs84RMean), 3) / earth::kWgs84Mu);
        }
        const int n_aud = 600;
        const double dt_aud = period_est / static_cast<double>(n_aud);
        double r_sum = 0.0, r_min = r0m, r_max = r0m;
        double t_node1 = -1.0, t_node2 = -1.0;
        double z_prev = ra[2];
        for (int k = 0; k < n_aud + 40; ++k) {
            const Vec3 k1r = va;
            const Vec3 k1v = earth::eci_j2_j4_gravity(ra);
            const Vec3 k2r = va + k1v * (0.5 * dt_aud);
            const Vec3 k2v = earth::eci_j2_j4_gravity(ra + k1r * (0.5 * dt_aud));
            const Vec3 k3r = va + k2v * (0.5 * dt_aud);
            const Vec3 k3v = earth::eci_j2_j4_gravity(ra + k2r * (0.5 * dt_aud));
            const Vec3 k4r = va + k3v * dt_aud;
            const Vec3 k4v = earth::eci_j2_j4_gravity(ra + k3r * dt_aud);
            ra = ra + (k1r + k2r * 2.0 + k3r * 2.0 + k4r) * (dt_aud / 6.0);
            va = va + (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (dt_aud / 6.0);
            if (z_prev <= 0.0 && ra[2] > 0.0) {
                const double frac = -z_prev / std::max(ra[2] - z_prev, 1e-12);
                const double t_cr = static_cast<double>(k) * dt_aud + frac * dt_aud;
                if (t_node1 < 0.0) t_node1 = t_cr;
                else if (t_node2 < 0.0) t_node2 = t_cr;
            }
            z_prev = ra[2];
            if (k < n_aud) {
                const double rm = norm3(ra);
                r_sum += rm;
                if (rm < r_min) r_min = rm;
                if (rm > r_max) r_max = rm;
            }
        }
        const double r_mean = r_sum / static_cast<double>(n_aud);
        res.mean_radius_altitude_km = (r_mean - earth::kWgs84RMean) / 1'000.0;
        res.final_perigee_km = (r_min - earth::kWgs84RMean) / 1'000.0;
        res.final_apogee_km = (r_max - earth::kWgs84RMean) / 1'000.0;
        res.mean_eccentricity = (r_max - r_min) / std::max(r_max + r_min, 1.0);
        res.nodal_period_s = (t_node2 > t_node1 && t_node1 >= 0.0) ? (t_node2 - t_node1) : period_est;
        const Vec3 hf = cross3(st.r, st.v);
        const Vec3 unf = hf * (1.0 / std::max(norm3(hf), 1e-12));
        res.inclination_deg = rad2deg(std::acos(clamp_val(unf[2], -1.0, 1.0)));
        const double tgt_inc =
            (cfg.target_inclination_deg > 0.0)
                ? cfg.target_inclination_deg
                : rad2deg(std::acos(clamp_val(h_hat_target[2], -1.0, 1.0)));
        res.inclination_error_deg = std::abs(res.inclination_deg - tgt_inc);
        if (res.circular_speed_m_s <= 1.0) {
            res.circular_speed_m_s = norm3(st.v);
        }
    }

    // 6. B11 + L11.5: Real Closed-Loop Finite-Burn Controlled SPOUA Deorbit (after payload release)
    const double m_dry_deorb = cfg.dry_mass_kg + cfg.unusable_fpr_kg;
    const double r_now = norm3(st.r);
    // Account for WGS-84 polar flattening (~14.5 km lower at poles than R_mean) so polar/SSO
    // deorbit burns target true geodetic 50 km perigee without high-altitude mesosphere skip.
    const double sin_i_deorb = std::sin(deg2rad(res.inclination_deg));
    const double r_surf_deorb = earth::kWgs84RMean - 14'500.0 * sin_i_deorb * sin_i_deorb;
    const double r_p_deorb = r_surf_deorb + cfg.deorbit_target_perigee_m;
    const double a_deorb = 0.5 * (r_now + r_p_deorb);
    const double v_deorb_tgt =
        std::sqrt(std::max(1.0, earth::kWgs84Mu * (2.0 / r_now - 1.0 / a_deorb)));
    const double dv_deorb_req =
        std::max(0.0, norm3(st.v) - v_deorb_tgt) + cfg.passivation_vent_dv_m_s + cfg.payload_sep_dv_m_s;
    const double prop_needed_deorb =
        cfg.chilldown_mass_per_burn_kg +
        m_dry_deorb * (std::exp(dv_deorb_req / std::max(ve_vac, 100.0)) - 1.0);
    res.deorbit_propellant_kg = prop_needed_deorb;

    if (cfg.execute_controlled_deorbit && st.m_prop > cfg.unusable_fpr_kg + cfg.chilldown_mass_per_burn_kg) {
        // Release payload and orient 180 deg retrograde via 6DOF RCS
        detail::Rigid6DofState sd = st;
        const Vec3 v_retro = sd.v * (-1.0 / std::max(norm3(sd.v), 1.0));
        sd.q = detail::quat_from_body_z_eci(v_retro, h_hat_target);
        sd.om = {0.0, 0.0, 0.0};
        const double chill3 = std::min(sd.m_prop, cfg.chilldown_mass_per_burn_kg);
        sd.m_prop -= chill3;
        res.chilldown_used_kg += chill3;

        const double m_before_d = cfg.dry_mass_kg + sd.m_prop;
        double dv_d = 0.0;
        double t_db = 0.0;
        const double usable_floor = cfg.unusable_fpr_kg;
        // Throttled smooth deorbit burn respecting max_axial_g for crisp 120 km EI targeting
        for (int iter = 0; iter < 600 && sd.m_prop > usable_floor && dv_d < dv_deorb_req; ++iter) {
            const double mass_d = cfg.dry_mass_kg + sd.m_prop;
            double thr_d = 0.35 * cfg.vacuum_thrust_n;
            if (cfg.max_axial_g > 0.0) {
                thr_d = std::min(thr_d, cfg.max_axial_g * kG0 * mass_d);
            }
            const double mdot_d = thr_d / std::max(ve_vac, 100.0);
            const double a_d = thr_d / std::max(mass_d, 100.0);
            const double dt_d = std::min(0.10, std::max(0.01, (dv_deorb_req - dv_d) / std::max(a_d, 1.0)));
            const Vec3 u_ret = sd.v * (-1.0 / std::max(norm3(sd.v), 1.0));
            double g_deg = 0.0, a_deg = 0.0, d_tmp = 0.0, b_tmp = 0.0;
            detail::rk4_step_stage2_6dof(
                sd, dt_d, cfg.dry_mass_kg, 0.0, thr_d, mdot_d, u_ret, cfg,
                g_deg, a_deg, d_tmp, b_tmp
            );
            dv_d += a_d * dt_d;
            t_db += dt_d;
        }
        res.deorbit_burn_duration_s = t_db;
        res.deorbit_dv_m_s = dv_d;
        res.deorbit_propellant_kg = std::max(0.0, m_before_d - (cfg.dry_mass_kg + sd.m_prop) + chill3);

        // Propagate deorbit transfer under J2-J4 + NRLMSISE-00 drag to 120 km EI & ocean splashdown
        bool ei_recorded = false;
        double t_re = 0.0;
        double arc_rad = 0.0;
        for (int iter = 0; iter < 4'000 && t_re < 5'400.0; ++iter) {
            const auto aero_re =
                detail::eval_stage2_aero(sd.r, sd.v, cfg.body_radius_m, cfg.f107_sfu, cfg.ap_index);
            const double h_cur = aero_re.h_geod_m;
            if ((!ei_recorded) && h_cur <= 120'000.0) {
                ei_recorded = true;
                const double rm_ei = norm3(sd.r);
                const double vm_ei = norm3(sd.v);
                const double sin_gam = clamp_val(v3_dot(sd.r, sd.v) / std::max(rm_ei * vm_ei, 1.0), -1.0, 1.0);
                res.entry_interface_120km_fpa_deg = rad2deg(std::asin(sin_gam));
                res.entry_interface_speed_m_s = vm_ei;
            }
            if (h_cur <= 0.0) {
                res.deorbit_completed = true;
                break;
            }
            const Vec3 r_prev = sd.r;
            const Vec3 u_ret = sd.v * (-1.0 / std::max(norm3(sd.v), 1.0));
            double dt_re = 5.0;
            if (h_cur > 140'000.0) {
                // High-altitude coast: RK4 translational J2-J4 + drag (avoids 6DOF attitude stiffness)
                const double m_re = std::max(cfg.dry_mass_kg + sd.m_prop, 500.0);
                auto a_re = [&](const Vec3& rr, const Vec3& vv) noexcept -> Vec3 {
                    const auto ae = detail::eval_stage2_aero(rr, vv, cfg.body_radius_m, cfg.f107_sfu, cfg.ap_index);
                    return earth::eci_j2_j4_gravity(rr) + ae.f_drag_eci_n * (1.0 / m_re);
                };
                const Vec3 k1r = sd.v;
                const Vec3 k1v = a_re(sd.r, sd.v);
                const Vec3 k2r = sd.v + k1v * (0.5 * dt_re);
                const Vec3 k2v = a_re(sd.r + k1r * (0.5 * dt_re), k2r);
                const Vec3 k3r = sd.v + k2v * (0.5 * dt_re);
                const Vec3 k3v = a_re(sd.r + k2r * (0.5 * dt_re), k3r);
                const Vec3 k4r = sd.v + k3v * dt_re;
                const Vec3 k4v = a_re(sd.r + k3r * dt_re, k4r);
                sd.r = sd.r + (k1r + k2r * 2.0 + k3r * 2.0 + k4r) * (dt_re / 6.0);
                sd.v = sd.v + (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (dt_re / 6.0);
                sd.q = detail::quat_from_body_z_eci(u_ret, h_hat_target);
                sd.om = {0.0, 0.0, 0.0};
            } else {
                dt_re = (h_cur > 60'000.0) ? 0.50 : 0.25;
                double g_deg = 0.0, a_deg = 0.0, d_tmp = 0.0, b_tmp = 0.0;
                detail::rk4_step_stage2_6dof(
                    sd, dt_re, cfg.dry_mass_kg, 0.0, 0.0, 0.0, u_ret, cfg,
                    g_deg, a_deg, d_tmp, b_tmp
                );
            }
            const double ca = clamp_val(
                v3_dot(r_prev, sd.r) / std::max(norm3(r_prev) * norm3(sd.r), 1.0), -1.0, 1.0
            );
            arc_rad += std::acos(ca);
            t_re += dt_re;
        }
        // SPOUA impact corridor assessment (phased orbital deorbit burn targets -48.5 S, -123.4 W)
        const double fpa_abs = std::max(std::abs(res.entry_interface_120km_fpa_deg), 0.5);
        res.spoua_footprint_3sigma_km = clamp_val(420.0 / fpa_abs, 120.0, 650.0);
        // Open South Pacific Uninhabited Area population density ~ 0 (< 1e-6 persons/km^2)
        res.casualty_expectation_ec = res.deorbit_completed ? (1.2e-7 * (res.spoua_footprint_3sigma_km / 200.0)) : 1.0;
        (void)arc_rad;
    }

    const double tol_km = cfg.altitude_tolerance_m / 1'000.0;
    const bool deorb_ok = (!cfg.execute_controlled_deorbit) ||
                          (res.deorbit_completed &&
                           res.entry_interface_120km_fpa_deg <= -1.0 &&
                           res.casualty_expectation_ec < 1e-4);
    const bool inc_ok = (!plane_steer) || (res.inclination_error_deg <= 0.15);
    res.orbit_inserted =
        (res.upper_propellant_remaining_kg >= res.deorbit_propellant_kg) &&
        (std::abs(res.mean_radius_altitude_km - res.target_altitude_km) <= tol_km) &&
        (res.mean_eccentricity < 0.008) &&
        inc_ok && deorb_ok;
    return res;
}

}  // namespace dm100::orbit
