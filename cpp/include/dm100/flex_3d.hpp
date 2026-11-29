#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "dm100/linalg.hpp"

namespace dm100::flex {

inline constexpr std::array<double, 2> kBetaL = {4.730040744862704, 7.853204624095838};
inline constexpr std::array<double, 16> kGlU = {
    0.0052995325041750307, 0.0277124884633837,    0.067184398806084122, 0.1222977958224985,
    0.19106187779867811,   0.27099161117138632,   0.35919822461037054,  0.45249374508118129,
    0.54750625491881877,   0.64080177538962946,   0.72900838882861363,  0.80893812220132189,
    0.87770220417750155,   0.93281560119391593,   0.9722875115366163,   0.99470046749582497,
};
inline constexpr std::array<double, 16> kGlWu = {
    0.013576229705877088, 0.031126761969323728, 0.047579255841246303, 0.062314485627767036,
    0.074797994408288354, 0.084578259697501323, 0.09130170752246182,  0.09472530522753432,
    0.09472530522753432,  0.09130170752246182,  0.084578259697501323, 0.074797994408288354,
    0.062314485627767036, 0.047579255841246303, 0.031126761969323728, 0.013576229705877088,
};

[[nodiscard]] inline double alpha_k(int mode_idx) noexcept {
    const double bl = kBetaL[static_cast<std::size_t>(mode_idx)];
    return (std::cosh(bl) - std::cos(bl)) / (std::sinh(bl) - std::sin(bl));
}

[[nodiscard]] inline Vec3 free_free_mode_eval(double z_m, double length_m, int mode_idx) noexcept {
    const double bl = kBetaL[static_cast<std::size_t>(mode_idx)];
    const double ak = alpha_k(mode_idx);
    const double beta = bl / std::max(length_m, 1e-6);

    if (z_m < 0.0) {
        const double sig0 = -ak * beta;
        return {1.0 + z_m * sig0, sig0, 0.0};
    }
    if (z_m > length_m) {
        const double c_bl = std::cos(bl);
        const double ch_bl = std::cosh(bl);
        const double s_bl = std::sin(bl);
        const double sh_bl = std::sinh(bl);
        const double phi_l = 0.5 * (ch_bl + c_bl - ak * (sh_bl + s_bl));
        const double sig_l = 0.5 * beta * (sh_bl - s_bl - ak * (ch_bl + c_bl));
        return {phi_l + (z_m - length_m) * sig_l, sig_l, 0.0};
    }

    const double bu = bl * (z_m / length_m);
    const double ch = std::cosh(bu);
    const double sh = std::sinh(bu);
    const double c = std::cos(bu);
    const double s = std::sin(bu);
    const double phi = 0.5 * (ch + c - ak * (sh + s));
    const double sig = 0.5 * beta * (sh - s - ak * (ch + c));
    const double kap = 0.5 * (beta * beta) * (ch - c - ak * (sh - s));
    return {phi, sig, kap};
}

struct FlexModalPropsOut {
    double length_m;
    Vec2 freq_hz;
    Vec2 zeta;
    Vec2 gen_mass_kg;
    double ei_eff_nm2;
};

[[nodiscard]] inline FlexModalPropsOut compute_flex_modal_properties(
    double total_mass_kg,
    double main_propellant_kg,
    double rcs_propellant_kg,
    double gear_extension,
    bool upper_attached,
    // Geometry & vehicle
    double body_length_m,
    double upper_length_m,
    double engine_mass_kg,
    double engine_station_m,
    double airframe_mass_kg,
    double gear_mass_kg,
    double gear_retracted_station_m,
    double gear_deployed_station_m,
    double fin_mass_kg,
    double fin_station_m,
    double rcs_station_m,
    double upper_total_mass_kg,
    // Dual tank geom
    double tank_inner_radius_m,
    double lox_mass_fraction,
    double lox_density_kg_m3,
    double ch4_density_kg_m3,
    double lox_bottom_m,
    double ch4_bottom_m,
    // Flex settings
    double freq_mode1_scale,
    double freq_mode2_scale,
    double damping_scale,
    double ascent_f1_full_hz,
    double ascent_f1_meco_hz,
    double ascent_f2_full_hz,
    double ascent_f2_meco_hz,
    double ascent_zeta1,
    double ascent_zeta2,
    double booster_f1_sep_hz,
    double booster_f1_empty_hz,
    double booster_f2_sep_hz,
    double booster_f2_empty_hz,
    double booster_zeta1,
    double booster_zeta2
) noexcept {
    const double length_m = upper_attached ? (body_length_m + upper_length_m) : body_length_m;
    const double m_main = std::max(0.0, main_propellant_kg);
    const double m_rcs = std::max(0.0, rcs_propellant_kg);
    const double m_tot = std::max(total_mass_kg, 1.0);

    double f1 = 0.0, f2 = 0.0, z1 = 0.0, z2 = 0.0;
    if (upper_attached) {
        const double s_fill = clamp_val((m_main - 12'300.0) / (69'500.0 - 12'300.0), 0.0, 1.0);
        f1 = (ascent_f1_meco_hz + s_fill * (ascent_f1_full_hz - ascent_f1_meco_hz)) * freq_mode1_scale;
        f2 = (ascent_f2_meco_hz + s_fill * (ascent_f2_full_hz - ascent_f2_meco_hz)) * freq_mode2_scale;
        z1 = ascent_zeta1 * damping_scale;
        z2 = ascent_zeta2 * damping_scale;
    } else {
        const double s_fill = clamp_val(m_main / 12'300.0, 0.0, 1.0);
        f1 = (booster_f1_empty_hz + s_fill * (booster_f1_sep_hz - booster_f1_empty_hz)) *
             freq_mode1_scale;
        f2 = (booster_f2_empty_hz + s_fill * (booster_f2_sep_hz - booster_f2_empty_hz)) *
             freq_mode2_scale;
        z1 = booster_zeta1 * damping_scale;
        z2 = booster_zeta2 * damping_scale;
    }

    const double dep = clamp_val(gear_extension, 0.0, 1.0);
    const double gear_z =
        gear_retracted_station_m + dep * (gear_deployed_station_m - gear_retracted_station_m);

    const double area = kPi * tank_inner_radius_m * tank_inner_radius_m;
    const double m_lox = m_main * lox_mass_fraction;
    const double m_ch4 = m_main - m_lox;
    const double h_lox = m_lox / (lox_density_kg_m3 * area);
    const double h_ch4 = m_ch4 / (ch4_density_kg_m3 * area);
    const double m_up = upper_attached ? upper_total_mass_kg : 0.0;

    auto uniform_seg_mk = [&](double mass_seg, double z_lo, double z_hi, int k_idx) -> double {
        if (mass_seg <= 1e-6) return 0.0;
        if (std::abs(z_hi - z_lo) < 1e-4) {
            const double p = free_free_mode_eval(0.5 * (z_lo + z_hi), length_m, k_idx)[0];
            return mass_seg * p * p;
        }
        double acc = 0.0;
        const double span = z_hi - z_lo;
        for (std::size_t i = 0; i < 16; ++i) {
            const double z = z_lo + kGlU[i] * span;
            const double p = free_free_mode_eval(z, length_m, k_idx)[0];
            acc += kGlWu[i] * p * p;
        }
        return mass_seg * acc;
    };

    Vec2 gen_m{0.0, 0.0};
    for (int k = 0; k < 2; ++k) {
        double mk = 0.0;
        const double p_eng = free_free_mode_eval(engine_station_m, length_m, k)[0];
        const double p_gear = free_free_mode_eval(gear_z, length_m, k)[0];
        const double p_fin = free_free_mode_eval(fin_station_m, length_m, k)[0];
        const double p_rcs = free_free_mode_eval(rcs_station_m, length_m, k)[0];
        mk += engine_mass_kg * p_eng * p_eng + gear_mass_kg * p_gear * p_gear +
              fin_mass_kg * p_fin * p_fin + m_rcs * p_rcs * p_rcs;
        mk += uniform_seg_mk(airframe_mass_kg, 0.0, body_length_m, k);
        mk += uniform_seg_mk(m_ch4, ch4_bottom_m, ch4_bottom_m + h_ch4, k);
        mk += uniform_seg_mk(m_lox, lox_bottom_m, lox_bottom_m + h_lox, k);
        if (upper_attached) {
            mk += uniform_seg_mk(m_up, body_length_m, length_m, k);
        }
        gen_m[static_cast<std::size_t>(k)] = clamp_val(mk, 0.21 * m_tot, 0.35 * m_tot);
    }

    const double beta1 = kBetaL[0] / length_m;
    const double omega1 = 2.0 * kPi * std::max(f1, 0.5);
    const double rho_lin = m_tot / length_m;
    const double b4 = beta1 * beta1 * beta1 * beta1;
    const double ei_eff = (omega1 * omega1) * rho_lin / b4;

    return {
        length_m,
        {std::max(f1, 0.5), std::max(f2, 1.0)},
        {std::max(z1, 1e-4), std::max(z2, 1e-4)},
        gen_m,
        ei_eff,
    };
}

struct FlexSubSample {
    Vec2 eta_x;
    Vec2 etad_x;
    Vec2 eta_y;
    Vec2 etad_y;
    Vec3 rigid_torque_delta_body_nm;
    Vec3 rigid_force_delta_body_n;
    Vec3 imu_omega_delta_rad_s;
    Vec3 imu_accel_delta_m_s2;
    Vec2 tip_deflection_xy_m;
    double tip_deflection_norm_m;
    double max_bending_moment_nm;
};

[[nodiscard]] inline std::vector<FlexSubSample> step_flex_body_3d(
    const Vec2& eta_x0,
    const Vec2& etad_x0,
    const Vec2& eta_y0,
    const Vec2& etad_y0,
    double dt_s,
    double dt_flex_s,
    double imu_station_m,
    double length_m,
    const Vec2& freq_hz,
    const Vec2& zeta,
    const Vec2& gen_mass_kg,
    double ei_eff_nm2,
    double cg_station_m,
    double thrust_axial_n,
    const Vec2& tvc_lat_xy,
    const Vec2& fin_f_xy,
    const Vec2& aero_f_xy,
    const Vec2& rcs_tau_xy,
    double cp_station_m,
    double z_noz,
    double z_fin,
    double z_rcs,
    const Vec2& eo_tau_xy,
    const Vec2& buf_tau_xy
) {
    const int n_sub = std::max(1, static_cast<int>(std::llround(dt_s / std::max(dt_flex_s, 1e-4))));
    const double h = dt_s / static_cast<double>(n_sub);
    const double z_imu = std::min(imu_station_m, length_m);
    const double z_cp = clamp_val(cp_station_m, 0.0, length_m);

    const double rcs_arm = std::max(z_rcs - cg_station_m, 2.0);
    const double f_rcs_x = rcs_tau_xy[1] / rcs_arm;
    const double f_rcs_y = -rcs_tau_xy[0] / rcs_arm;

    Vec2 phi_noz{}, sig_noz{}, phi_imu{}, sig_imu{}, phi_tip{}, kap_mid{}, u_x{}, u_y{};
    for (int k = 0; k < 2; ++k) {
        const auto m_noz = free_free_mode_eval(z_noz, length_m, k);
        const auto m_fin = free_free_mode_eval(z_fin, length_m, k);
        const auto m_rcs = free_free_mode_eval(z_rcs, length_m, k);
        const auto m_cp = free_free_mode_eval(z_cp, length_m, k);
        const auto m_imu = free_free_mode_eval(z_imu, length_m, k);
        const auto m_tip = free_free_mode_eval(length_m, length_m, k);
        const double z_peak = (k == 0) ? (0.50 * length_m) : (0.31 * length_m);
        const auto m_mid = free_free_mode_eval(z_peak, length_m, k);

        const auto idx = static_cast<std::size_t>(k);
        phi_noz[idx] = m_noz[0];
        sig_noz[idx] = m_noz[1];
        phi_imu[idx] = m_imu[0];
        sig_imu[idx] = m_imu[1];
        phi_tip[idx] = m_tip[0];
        kap_mid[idx] = std::abs(m_mid[2]);

        const double mk = gen_mass_kg[idx];
        const double qx = m_noz[0] * tvc_lat_xy[0] + m_fin[0] * fin_f_xy[0] + m_rcs[0] * f_rcs_x +
                          m_cp[0] * aero_f_xy[0] + m_noz[1] * eo_tau_xy[1] +
                          m_cp[1] * buf_tau_xy[1];
        const double qy = m_noz[0] * tvc_lat_xy[1] + m_fin[0] * fin_f_xy[1] + m_rcs[0] * f_rcs_y +
                          m_cp[0] * aero_f_xy[1] - m_noz[1] * eo_tau_xy[0] -
                          m_cp[1] * buf_tau_xy[0];
        u_x[idx] = qx / mk;
        u_y[idx] = qy / mk;
    }

    // Precompute exact closed-form exponential oscillator step coefficients per mode
    Vec2 om{}, w2{}, wd{}, e_dec{}, c_wd{}, s_wd{};
    for (std::size_t k = 0; k < 2; ++k) {
        om[k] = 2.0 * kPi * freq_hz[k];
        w2[k] = om[k] * om[k];
        wd[k] = om[k] * std::sqrt(std::max(1.0 - zeta[k] * zeta[k], 1e-9));
        e_dec[k] = std::exp(-zeta[k] * om[k] * h);
        c_wd[k] = std::cos(wd[k] * h);
        s_wd[k] = std::sin(wd[k] * h);
    }

    const double lever_noz = cg_station_m - z_noz;
    const double t_ax = std::max(0.0, thrust_axial_n);

    Vec2 ex = eta_x0, edx = etad_x0, ey = eta_y0, edy = etad_y0;
    std::vector<FlexSubSample> out;
    out.reserve(static_cast<std::size_t>(n_sub));

    for (int sub = 0; sub < n_sub; ++sub) {
        Vec2 eddx{}, eddy{};
        for (std::size_t k = 0; k < 2; ++k) {
            const double w2_safe = std::max(w2[k], 1e-9);
            const double zo = zeta[k] * om[k];
            // X plane
            {
                const double eta_eq = u_x[k] / w2_safe;
                const double y0 = ex[k] - eta_eq;
                const double v0 = edx[k];
                const double y_new = e_dec[k] * (y0 * c_wd[k] + ((v0 + zo * y0) / wd[k]) * s_wd[k]);
                const double v_new =
                    e_dec[k] * (v0 * c_wd[k] - ((zo * v0 + w2[k] * y0) / wd[k]) * s_wd[k]);
                ex[k] = eta_eq + y_new;
                edx[k] = v_new;
                eddx[k] = u_x[k] - 2.0 * zo * v_new - w2[k] * ex[k];
            }
            // Y plane
            {
                const double eta_eq = u_y[k] / w2_safe;
                const double y0 = ey[k] - eta_eq;
                const double v0 = edy[k];
                const double y_new = e_dec[k] * (y0 * c_wd[k] + ((v0 + zo * y0) / wd[k]) * s_wd[k]);
                const double v_new =
                    e_dec[k] * (v0 * c_wd[k] - ((zo * v0 + w2[k] * y0) / wd[k]) * s_wd[k]);
                ey[k] = eta_eq + y_new;
                edy[k] = v_new;
                eddy[k] = u_y[k] - 2.0 * zo * v_new - w2[k] * ey[k];
            }
        }

        const double dx_noz = phi_noz[0] * ex[0] + phi_noz[1] * ex[1];
        const double dy_noz = phi_noz[0] * ey[0] + phi_noz[1] * ey[1];
        const double dgam_x = sig_noz[0] * ex[0] + sig_noz[1] * ex[1];
        const double dgam_y = sig_noz[0] * ey[0] + sig_noz[1] * ey[1];

        const double df_x = t_ax * dgam_x;
        const double df_y = t_ax * dgam_y;
        const double dtau_x = dy_noz * t_ax + lever_noz * df_y;
        const double dtau_y = -lever_noz * df_x - dx_noz * t_ax;

        const double d_om_x = -(sig_imu[0] * edy[0] + sig_imu[1] * edy[1]);
        const double d_om_y = +(sig_imu[0] * edx[0] + sig_imu[1] * edx[1]);
        const double d_acc_x = phi_imu[0] * eddx[0] + phi_imu[1] * eddx[1];
        const double d_acc_y = phi_imu[0] * eddy[0] + phi_imu[1] * eddy[1];

        const double tip_x = phi_tip[0] * ex[0] + phi_tip[1] * ex[1];
        const double tip_y = phi_tip[0] * ey[0] + phi_tip[1] * ey[1];
        const double tip_norm = std::hypot(tip_x, tip_y);

        const double curv_x = kap_mid[0] * std::abs(ex[0]) + kap_mid[1] * std::abs(ex[1]);
        const double curv_y = kap_mid[0] * std::abs(ey[0]) + kap_mid[1] * std::abs(ey[1]);
        const double m_bend_max = ei_eff_nm2 * std::hypot(curv_x, curv_y);

        out.push_back({
            ex,
            edx,
            ey,
            edy,
            {dtau_x, dtau_y, 0.0},
            {df_x, df_y, 0.0},
            {d_om_x, d_om_y, 0.0},
            {d_acc_x, d_acc_y, 0.0},
            {tip_x, tip_y},
            tip_norm,
            m_bend_max,
        });
    }
    return out;
}

}  // namespace dm100::flex
