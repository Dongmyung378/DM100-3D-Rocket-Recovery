#pragma once

/// Milestone v7.0 Batch 7.0-B: L13.2 6DOF Cummins Free-Floating ASDS Barge Hydrodynamics,
/// L13.3 4-Corner 300 kW Azimuth-Thruster Closed-Loop DP Controller with Passive Wave Filter,
/// and L13.4 Stribeck Wet-Deck Friction + Plume Drying Helper.
///
/// Strictly zero-heap ISO C++20 IEEE-754 float64. Models a Marmac-304 class 5,000-tonne
/// ocean landing barge (`90 m x 52 m`, `4.0 m` freeboard) with two-way coupling to rocket
/// landing-leg touchdown impact forces/moments and landing-burn exhaust plume impingement.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "dm100/asds_wave.hpp"
#include "dm100/coords.hpp"
#include "dm100/linalg.hpp"

namespace dm100::asds {

/// L13.4: Stribeck static-to-kinetic wet-deck friction law with hot-plume drying boost.
[[nodiscard]] inline double compute_stribeck_deck_friction(
    double slip_speed_m_s,
    double mu_static = 0.40,
    double mu_kinetic = 0.24,
    double v_stribeck_m_s = 0.18,
    double plume_dry_factor = 0.0
) noexcept {
    const double vs = std::max(std::abs(slip_speed_m_s), 0.0);
    const double v_ref = std::max(v_stribeck_m_s, 0.02);
    const double r = vs / v_ref;
    const double mu_wet = mu_kinetic + (mu_static - mu_kinetic) * std::exp(-(r * r));
    // Hot landing-burn exhaust flash-dries wet steel film slightly (+0.08 max)
    const double dry_boost = 0.08 * clamp_val(plume_dry_factor, 0.0, 1.0);
    return clamp_val(mu_wet + dry_boost, 0.18, 0.65);
}

struct BargeCumminsConfigCpp {
    bool enabled{false};
    double mass_kg{5'000'000.0};
    double length_m{90.0};
    double beam_m{52.0};
    double freeboard_z_m{4.0};
    double water_density_kg_m3{1'025.0};
    // L13.3 Environmental forcing & 4-corner 300 kW azimuth thruster DP
    Vec2 ocean_current_xy_m_s{0.45, -0.20};
    double thruster_max_n{48'000.0};        // 48 kN per 300 kW Schottel azimuth thruster
    int thruster_fault_index{-1};           // -1 = all 4 healthy; 0..3 = failed corner thruster
    bool dp_enabled{true};
};

struct BargeCumminsDiagCpp {
    double dp_drift_m{0.0};
    double dp_power_kw{0.0};
    bool dp_saturated{false};
    std::array<double, 4> thruster_force_n{0.0, 0.0, 0.0, 0.0};
    double peak_impact_heave_dip_m{0.0};
    double peak_impact_heel_deg{0.0};
    double newman_wave_drift_n{0.0};
};

/// 6DOF Free-Floating Marmac-304 Barge with State-Space Cummins Radiation Memory & 4-Thruster DP.
class BargeCummins6DofCpp {
public:
    BargeCumminsConfigCpp cfg{};
    // 6DOF state in barge-anchor local frame: q = [x, y, z, phi, theta, psi], dq = [vx, vy, vz, p, q, r]
    std::array<double, 6> q_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 6> v_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 6> a_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // 2-state passive Cummins radiation memory per DOF (12 scalar states, strictly zero heap)
    std::array<double, 6> rad_z1_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 6> rad_z2_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // L13.3 Passive Kalman wave-filter low-frequency estimates [x_lf, y_lf, psi_lf] & velocities
    Vec3 eta_lf_{0.0, 0.0, 0.0};
    Vec3 vel_lf_{0.0, 0.0, 0.0};
    Vec3 int_err_{0.0, 0.0, 0.0};

    // Cached hydrodynamic parameters (M + A_inf, C_hydro, radiation poles, viscous damping)
    std::array<double, 6> m_eff_{};
    std::array<double, 6> c_hyd_{};
    std::array<double, 6> b_lin_{};
    std::array<double, 6> b_quad_{};
    std::array<double, 6> rad_w_{};
    std::array<double, 6> rad_z_{};
    std::array<double, 6> rad_k_{};

    BargeCumminsDiagCpp diag{};
    double anchor_x_m_{315'000.0};
    double anchor_y_m_{-5'600.0};
    double deck_mean_z_m_{4.0};
    double base_heading_rad_{0.0};
    double wave_omega_peak_{0.785};
    bool initialized_{false};

    void init(const BargeCumminsConfigCpp& c, const AsdsWaveModelCpp& wave) noexcept {
        cfg = c;
        anchor_x_m_ = wave.cfg.anchor_xy_m[0];
        anchor_y_m_ = wave.cfg.anchor_xy_m[1];
        deck_mean_z_m_ = wave.cfg.deck_mean_z_m;
        base_heading_rad_ = deg2rad(wave.cfg.barge_heading_deg);
        wave_omega_peak_ = 2.0 * kPi / std::max(wave.cfg.tp_s, 3.0);

        const double m = std::max(cfg.mass_kg, 500'000.0);
        const double L = std::max(cfg.length_m, 20.0);
        const double B = std::max(cfg.beam_m, 15.0);
        const double rho_w = cfg.water_density_kg_m3;
        const double a_wp = L * B;

        // Hydrostatic restoring stiffnesses (waterplane area & 2nd moments)
        const double c_heave = rho_w * kG0 * a_wp;
        const double i_wp_t = L * B * B * B / 12.0;
        const double i_wp_l = B * L * L * L / 12.0;
        // Scale roll/pitch restoring for shallow-draft Marmac-304 barge metacentric heights
        const double c_roll = rho_w * kG0 * i_wp_t * 0.28;
        const double c_pitch = rho_w * kG0 * i_wp_l * 0.25;
        c_hyd_ = {0.0, 0.0, c_heave, c_roll, c_pitch, 0.0};

        // Effective mass + infinite-frequency added mass tuned to Marmac-304 natural periods
        // (T_heave ~ 7.5 s, T_roll ~ 9.5 s, T_pitch ~ 7.0 s)
        const double wn_h = (2.0 * kPi) / 7.5;
        const double wn_r = (2.0 * kPi) / 9.5;
        const double wn_p = (2.0 * kPi) / 7.0;
        m_eff_ = {
            m * 1.12,
            m * 1.48,
            c_heave / (wn_h * wn_h),
            c_roll / (wn_r * wn_r),
            c_pitch / (wn_p * wn_p),
            m * (L * L + B * B) / 12.0 * 1.38,
        };

        // Passive state-space Cummins radiation memory parameters (2nd-order Prony kernel)
        rad_w_ = {0.55, 0.65, wn_h * 0.92, wn_r * 0.90, wn_p * 0.92, 0.60};
        rad_z_ = {0.72, 0.72, 0.65, 0.60, 0.65, 0.75};
        // Radiation gain K_i yields physical hydrodynamic radiation damping ratio
        rad_k_ = {
            0.14 * m_eff_[0] * rad_w_[0] * rad_w_[0],
            0.18 * m_eff_[1] * rad_w_[1] * rad_w_[1],
            0.48 * m_eff_[2] * wn_h * wn_h,
            0.30 * m_eff_[3] * wn_r * wn_r,
            0.38 * m_eff_[4] * wn_p * wn_p,
            0.16 * m_eff_[5] * rad_w_[5] * rad_w_[5],
        };

        // Linear + quadratic viscous hull/bilge-keel damping
        b_lin_ = {
            0.08 * m_eff_[0],
            0.12 * m_eff_[1],
            0.22 * 2.0 * wn_h * m_eff_[2],
            0.14 * 2.0 * wn_r * m_eff_[3],
            0.18 * 2.0 * wn_p * m_eff_[4],
            0.10 * m_eff_[5],
        };
        b_quad_ = {
            0.5 * rho_w * 0.85 * (B * 2.0),
            0.5 * rho_w * 1.15 * (L * 2.0),
            0.5 * rho_w * 1.30 * a_wp,
            0.25 * rho_w * 0.45 * L * (B * B * B * B) / 64.0,
            0.25 * rho_w * 0.40 * B * (L * L * L * L) / 64.0,
            0.25 * rho_w * 0.60 * (L * L * L * L) * 0.05,
        };

        q_.fill(0.0);
        v_.fill(0.0);
        a_.fill(0.0);
        rad_z1_.fill(0.0);
        rad_z2_.fill(0.0);
        eta_lf_ = {0.0, 0.0, 0.0};
        vel_lf_ = {0.0, 0.0, 0.0};
        int_err_ = {0.0, 0.0, 0.0};
        diag = BargeCumminsDiagCpp{};
        initialized_ = true;

        // Warm-start state smoothly from wave evaluation at t = 0 so zero startup transient
        const DeckStateCpp d0 = wave.evaluate(0.0);
        q_[2] = d0.heave_m;
        q_[3] = d0.roll_rad;
        q_[4] = d0.pitch_rad;
        q_[5] = d0.yaw_rad;
        v_[2] = d0.vel_enu_m_s[2];
    }

    /// Step 6DOF Cummins barge dynamics + 4-corner DP + two-way external impact/plume loads.
    /// External force/torque are in ENU world frame applied at the barge center of flotation.
    [[nodiscard]] DeckStateCpp step(
        double t_s,
        double dt_s,
        const AsdsWaveModelCpp& wave,
        const Vec3& ext_force_world_n = {0.0, 0.0, 0.0},
        const Vec3& ext_torque_world_nm = {0.0, 0.0, 0.0},
        const Vec3& wind_enu_m_s = {0.0, 0.0, 0.0}
    ) noexcept {
        if (!initialized_) {
            init(cfg, wave);
        }
        const double dt = clamp_val(dt_s, 1e-4, 0.05);

        // 1. Evaluate reference linear wave response (with live horizontal drift phase coupling!)
        const DeckStateCpp w_ref = wave.evaluate_at_offset(t_s, q_[0], q_[1]);

        // Transform world-frame external forces (rocket touchdown + plume downforce) into barge frame
        const double yaw_tot = base_heading_rad_ + q_[5];
        const double cy = std::cos(yaw_tot);
        const double sy = std::sin(yaw_tot);
        const double f_ext_bx = cy * ext_force_world_n[0] + sy * ext_force_world_n[1];
        const double f_ext_by = -sy * ext_force_world_n[0] + cy * ext_force_world_n[1];
        const double f_ext_bz = ext_force_world_n[2];
        const double tau_ext_bx = cy * ext_torque_world_nm[0] + sy * ext_torque_world_nm[1];
        const double tau_ext_by = -sy * ext_torque_world_nm[0] + cy * ext_torque_world_nm[1];
        const double tau_ext_bz = ext_torque_world_nm[2];

        // 2. Wave excitation force consistent with Cummins radiation + hydrostatic stiffness
        //    F_wave_i = M_eff * a_ref + C_hyd * q_ref + (b_lin + b_rad_eq) * v_ref
        const double w_ex = w_ref.pos_enu_m[0] - anchor_x_m_;
        const double w_ey = w_ref.pos_enu_m[1] - anchor_y_m_;
        const double q_ref_b[6] = {
            cy * w_ex + sy * w_ey,
            -sy * w_ex + cy * w_ey,
            w_ref.heave_m,
            w_ref.roll_rad,
            w_ref.pitch_rad,
            w_ref.yaw_rad,
        };
        const double v_ref_b[6] = {
            cy * w_ref.vel_enu_m_s[0] + sy * w_ref.vel_enu_m_s[1],
            -sy * w_ref.vel_enu_m_s[0] + cy * w_ref.vel_enu_m_s[1],
            w_ref.vel_enu_m_s[2],
            cy * w_ref.omega_world_rad_s[0] + sy * w_ref.omega_world_rad_s[1],
            -sy * w_ref.omega_world_rad_s[0] + cy * w_ref.omega_world_rad_s[1],
            w_ref.omega_world_rad_s[2],
        };
        const double a_ref_b[6] = {
            cy * w_ref.accel_enu_m_s2[0] + sy * w_ref.accel_enu_m_s2[1],
            -sy * w_ref.accel_enu_m_s2[0] + cy * w_ref.accel_enu_m_s2[1],
            w_ref.accel_enu_m_s2[2],
            cy * w_ref.alpha_world_rad_s2[0] + sy * w_ref.alpha_world_rad_s2[1],
            -sy * w_ref.alpha_world_rad_s2[0] + cy * w_ref.alpha_world_rad_s2[1],
            w_ref.alpha_world_rad_s2[2],
        };

        std::array<double, 6> f_wave{};
        for (std::size_t i = 0; i < 6; ++i) {
            const double b_rad_eq = rad_k_[i] / (2.0 * rad_z_[i] * rad_w_[i]);
            f_wave[i] =
                m_eff_[i] * a_ref_b[i] + c_hyd_[i] * q_ref_b[i] + (b_lin_[i] + b_rad_eq) * v_ref_b[i];
        }

        // 3. L13.3 Environmental mean drift forces: Wind + Ocean Current + 2nd-Order Newman Wave Drift
        const double vx_w = cy * v_[0] - sy * v_[1];
        const double vy_w = sy * v_[0] + cy * v_[1];
        const double vrel_wind_x = wind_enu_m_s[0] - vx_w;
        const double vrel_wind_y = wind_enu_m_s[1] - vy_w;
        const double vwind_mag = std::hypot(vrel_wind_x, vrel_wind_y);
        // Deck + equipment projected wind drag area (~180 m^2, Cd = 1.05)
        const double f_wind_wx = 0.5 * 1.225 * 1.05 * 180.0 * vwind_mag * vrel_wind_x;
        const double f_wind_wy = 0.5 * 1.225 * 1.05 * 180.0 * vwind_mag * vrel_wind_y;

        const double vrel_cur_x = cfg.ocean_current_xy_m_s[0] - vx_w;
        const double vrel_cur_y = cfg.ocean_current_xy_m_s[1] - vy_w;
        const double vcur_mag = std::hypot(vrel_cur_x, vrel_cur_y);
        // Submerged hull current drag (~110 m^2 effective cross-section)
        const double f_cur_wx = 0.5 * cfg.water_density_kg_m3 * 0.70 * 110.0 * vcur_mag * vrel_cur_x;
        const double f_cur_wy = 0.5 * cfg.water_density_kg_m3 * 0.70 * 110.0 * vcur_mag * vrel_cur_y;

        // 2nd-order Newman mean wave-drift force along mean wave heading
        const double hs = std::max(0.0, wave.cfg.hs_m);
        const double f_newman_mag =
            0.065 * cfg.water_density_kg_m3 * kG0 * cfg.beam_m * (0.25 * hs * hs);
        const double f_new_wx = f_newman_mag * wave.cos_wave_;
        const double f_new_wy = f_newman_mag * wave.sin_wave_;
        diag.newman_wave_drift_n = f_newman_mag;

        const double f_env_wx = f_wind_wx + f_cur_wx + f_new_wx;
        const double f_env_wy = f_wind_wy + f_cur_wy + f_new_wy;
        const double f_env_bx = cy * f_env_wx + sy * f_env_wy;
        const double f_env_by = -sy * f_env_wx + cy * f_env_wy;
        // Quartering-sea yaw drift torque from Newman + wind asymmetry
        const double tau_env_bz = 0.08 * cfg.length_m * f_newman_mag *
                                  std::sin(2.0 * (deg2rad(wave.cfg.wave_heading_deg) - yaw_tot));

        // 4. L13.3 Passive Wave-Filter Kalman Observer + 4-Corner 300 kW Azimuth Thruster DP
        // Filter out wave-frequency oscillation (cutoff ~0.25 * omega_peak)
        const double k_obs_p = 0.22 * wave_omega_peak_;
        const double k_obs_v = 0.08 * wave_omega_peak_ * wave_omega_peak_;
        const Vec3 y_meas{q_[0], q_[1], q_[5]};
        for (std::size_t j = 0; j < 3; ++j) {
            const double innov = y_meas[j] - eta_lf_[j];
            eta_lf_[j] += (vel_lf_[j] + k_obs_p * innov) * dt;
            vel_lf_[j] += (k_obs_v * innov - 0.12 * vel_lf_[j]) * dt;
            int_err_[j] = clamp_val(int_err_[j] + eta_lf_[j] * dt, -60.0, 60.0);
        }

        double f_dp_bx = 0.0, f_dp_by = 0.0, tau_dp_bz = 0.0;
        diag.dp_saturated = false;
        diag.dp_power_kw = 0.0;
        diag.thruster_force_n = {0.0, 0.0, 0.0, 0.0};
        if (cfg.dp_enabled) {
            // World-frame PID command transformed to barge body frame
            const double fx_cmd_w = -42'000.0 * eta_lf_[0] - 125'000.0 * vel_lf_[0] - 3'800.0 * int_err_[0];
            const double fy_cmd_w = -42'000.0 * eta_lf_[1] - 125'000.0 * vel_lf_[1] - 3'800.0 * int_err_[1];
            const double fx_cmd_b = cy * fx_cmd_w + sy * fy_cmd_w;
            const double fy_cmd_b = -sy * fx_cmd_w + cy * fy_cmd_w;
            const double mz_cmd_b =
                -1.8e7 * eta_lf_[2] - 4.5e7 * vel_lf_[2] - 1.2e6 * int_err_[2];

            // 4-corner azimuth thruster allocation at (+/-42 m, +/-24 m)
            static constexpr double kRx[4] = {-42.0, -42.0, 42.0, 42.0};
            static constexpr double kRy[4] = {-24.0, 24.0, -24.0, 24.0};
            int n_healthy = 0;
            double sum_r2 = 0.0;
            for (int i = 0; i < 4; ++i) {
                if (i == cfg.thruster_fault_index) continue;
                ++n_healthy;
                sum_r2 += kRx[i] * kRx[i] + kRy[i] * kRy[i];
            }
            if (n_healthy > 0) {
                const double inv_n = 1.0 / static_cast<double>(n_healthy);
                const double inv_r2 = 1.0 / std::max(sum_r2, 1.0);
                for (int i = 0; i < 4; ++i) {
                    if (i == cfg.thruster_fault_index) continue;
                    // Equal translational split + exact moment-arm tangential torque split
                    double tx = fx_cmd_b * inv_n - mz_cmd_b * kRy[i] * inv_r2;
                    double ty = fy_cmd_b * inv_n + mz_cmd_b * kRx[i] * inv_r2;
                    const double t_mag = std::hypot(tx, ty);
                    if (t_mag > cfg.thruster_max_n && t_mag > 1e-6) {
                        const double sc = cfg.thruster_max_n / t_mag;
                        tx *= sc;
                        ty *= sc;
                        diag.dp_saturated = true;
                    }
                    const double t_act = std::hypot(tx, ty);
                    diag.thruster_force_n[static_cast<std::size_t>(i)] = t_act;
                    // Propeller power P ~ P_rated * (T / T_max)^1.5 (300 kW rated per thruster)
                    const double u_t = clamp_val(t_act / std::max(cfg.thruster_max_n, 1.0), 0.0, 1.0);
                    diag.dp_power_kw += 300.0 * u_t * std::sqrt(u_t);
                    f_dp_bx += tx;
                    f_dp_by += ty;
                    tau_dp_bz += kRx[i] * ty - kRy[i] * tx;
                }
            }
        }

        // 5. Integrate 6DOF Cummins EOM + 2-state passive radiation memory (semi-implicit symplectic)
        const double f_tot_b[6] = {
            f_wave[0] + f_env_bx + f_dp_bx + f_ext_bx,
            f_wave[1] + f_env_by + f_dp_by + f_ext_by,
            f_wave[2] + f_ext_bz,
            f_wave[3] + tau_ext_bx,
            f_wave[4] + tau_ext_by,
            f_wave[5] + tau_env_bz + tau_dp_bz + tau_ext_bz,
        };

        std::array<double, 6> a_b{};
        for (std::size_t i = 0; i < 6; ++i) {
            // Cummins memory kernel state-space update: z1'' + 2*z*w*z1' + w^2*z1 = v_i
            const double w_r = rad_w_[i];
            const double z_r = rad_z_[i];
            const double dz2 = v_[i] - 2.0 * z_r * w_r * rad_z2_[i] - (w_r * w_r) * rad_z1_[i];
            rad_z2_[i] += dz2 * dt;
            rad_z1_[i] += rad_z2_[i] * dt;
            const double f_rad = rad_k_[i] * rad_z2_[i];
            const double f_visc = b_lin_[i] * v_[i] + b_quad_[i] * std::abs(v_[i]) * v_[i];
            const double f_hyd = c_hyd_[i] * q_[i];
            a_b[i] = (f_tot_b[i] - f_rad - f_visc - f_hyd) / std::max(m_eff_[i], 1.0);
            v_[i] += a_b[i] * dt;
            if (i >= 2) {
                q_[i] += v_[i] * dt;
            }
        }
        // Horizontal surge/sway velocity integrates into world-frame (q_[0], q_[1]) anchor offset
        const double vx_new = cy * v_[0] - sy * v_[1];
        const double vy_new = sy * v_[0] + cy * v_[1];
        q_[0] += vx_new * dt;
        q_[1] += vy_new * dt;
        // Clamp extreme physical excursion bounds (never numerically blows up)
        q_[0] = clamp_val(q_[0], -200.0, 200.0);
        q_[1] = clamp_val(q_[1], -200.0, 200.0);
        q_[2] = clamp_val(q_[2], -12.0, 12.0);
        q_[3] = clamp_val(q_[3], -0.45, 0.45);
        q_[4] = clamp_val(q_[4], -0.45, 0.45);
        q_[5] = clamp_val(q_[5], -0.80, 0.80);

        a_ = a_b;
        diag.dp_drift_m = std::hypot(q_[0], q_[1]);
        if (std::abs(ext_force_world_n[2]) > 100.0 ||
            std::hypot(ext_torque_world_nm[0], ext_torque_world_nm[1]) > 1'000.0) {
            const double dip = std::max(0.0, w_ref.heave_m - q_[2]);
            if (dip > diag.peak_impact_heave_dip_m) diag.peak_impact_heave_dip_m = dip;
            const double heel_d =
                rad2deg(std::hypot(q_[3] - w_ref.roll_rad, q_[4] - w_ref.pitch_rad));
            if (heel_d > diag.peak_impact_heel_deg) diag.peak_impact_heel_deg = heel_d;
        }

        // 6. Assemble DeckStateCpp at deck top surface including exact 4.0 m freeboard lever arm
        DeckStateCpp out{};
        out.time_s = t_s;
        const double yaw_n = base_heading_rad_ + q_[5];
        const double cy_n = std::cos(yaw_n), sy_n = std::sin(yaw_n);
        const double cp_n = std::cos(q_[4]), sp_n = std::sin(q_[4]);
        const double cr_n = std::cos(q_[3]), sr_n = std::sin(q_[3]);

        out.rot_wb = {
            cy_n * cp_n, cy_n * sp_n * sr_n - sy_n * cr_n, cy_n * sp_n * cr_n + sy_n * sr_n,
            sy_n * cp_n, sy_n * sp_n * sr_n + cy_n * cr_n, sy_n * sp_n * cr_n - cy_n * sr_n,
            -sp_n,       cp_n * sr_n,                       cp_n * cr_n,
        };
        out.normal_enu = {out.rot_wb[2], out.rot_wb[5], out.rot_wb[8]};
        out.quat_wxyz = coords::rotmat_to_quat_wxyz(out.rot_wb);

        out.omega_world_rad_s = {
            cy_n * v_[3] - sy_n * v_[4],
            sy_n * v_[3] + cy_n * v_[4],
            v_[5],
        };
        out.alpha_world_rad_s2 = {
            cy_n * a_[3] - sy_n * a_[4],
            sy_n * a_[3] + cy_n * a_[4],
            a_[5],
        };

        const Vec3 p_wl{
            anchor_x_m_ + q_[0],
            anchor_y_m_ + q_[1],
            (deck_mean_z_m_ - cfg.freeboard_z_m) + q_[2],
        };
        const Vec3 v_wl{vx_new, vy_new, v_[2]};
        const Vec3 a_wl{
            cy_n * a_[0] - sy_n * a_[1],
            sy_n * a_[0] + cy_n * a_[1],
            a_[2],
        };
        const Vec3 r_fb = out.normal_enu * cfg.freeboard_z_m;
        const Vec3 om_x_r = cross3(out.omega_world_rad_s, r_fb);
        out.pos_enu_m = p_wl + r_fb;
        out.vel_enu_m_s = v_wl + om_x_r;
        out.accel_enu_m_s2 =
            a_wl + cross3(out.alpha_world_rad_s2, r_fb) + cross3(out.omega_world_rad_s, om_x_r);
        out.roll_rad = q_[3];
        out.pitch_rad = q_[4];
        out.yaw_rad = q_[5];
        out.heave_m = out.pos_enu_m[2] - deck_mean_z_m_;
        out.tilt_deg = rad2deg(std::acos(clamp_val(out.normal_enu[2], -1.0, 1.0)));
        return out;
    }
};

}  // namespace dm100::asds
