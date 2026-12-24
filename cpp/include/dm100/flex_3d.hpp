#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "dm100/linalg.hpp"

namespace dm100::flex {

inline constexpr std::array<double, 2> kBetaL = {4.730040744862704, 7.853204624095838};
inline constexpr std::array<double, 2> kAlphaK = {0.982502214576238, 1.000777311907269};
inline constexpr std::array<double, 2> kPhiEnd = {1.0, -0.9999999999998863};
inline constexpr std::array<double, 2> kSigEndFactor = {0.9825022145762432, -1.0007773119071999};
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
    return kAlphaK[static_cast<std::size_t>(mode_idx)];
}

[[nodiscard]] inline Vec3 free_free_mode_eval(double z_m, double length_m, int mode_idx) noexcept {
    const auto idx = static_cast<std::size_t>(mode_idx);
    const double bl = kBetaL[idx];
    const double ak = kAlphaK[idx];
    const double beta = bl / std::max(length_m, 1e-6);

    if (z_m < 0.0) {
        const double sig0 = -ak * beta;
        return {1.0 + z_m * sig0, sig0, 0.0};
    }
    if (z_m > length_m) {
        const double phi_l = kPhiEnd[idx];
        const double sig_l = beta * kSigEndFactor[idx];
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

/// v8.2 T1.2: Per-episode zero-heap cache for fixed Euler-Bernoulli modal evaluations.
struct FlexStationCache {
    bool valid{false};
    double length_m{-1.0};
    double body_length_m{-1.0};
    double z_noz{-1e9};
    double z_fin{-1e9};
    double z_rcs{-1e9};
    double z_imu{-1e9};
    double z_eng{-1e9};

    std::array<Vec3, 2> m_noz{};
    std::array<Vec3, 2> m_fin{};
    std::array<Vec3, 2> m_rcs{};
    std::array<Vec3, 2> m_imu{};
    std::array<Vec3, 2> m_tip{};
    std::array<double, 2> kap_mid{};
    std::array<double, 2> p_eng_sq{};
    std::array<double, 2> p_fin_sq{};
    std::array<double, 2> p_rcs_sq{};
    std::array<double, 2> airframe_gl_acc{};
    std::array<double, 2> upper_gl_acc{};
    std::array<double, 16> sp8007_k0{};
    std::array<double, 16> sp8007_k1{};

    // Hot-keyed dynamic station cache (z_cp & z_cg hit 80-100% between flex & SP-8007)
    double last_z_cp{-1e9};
    std::array<Vec3, 2> m_cp{};
    double last_z_cg{-1e9};
    std::array<Vec3, 2> m_cg{};

    void invalidate() noexcept {
        valid = false;
        length_m = -1.0;
        last_z_cp = -1e9;
        last_z_cg = -1e9;
    }

    void ensure(
        double l_m,
        double l_body_m,
        double noz_m,
        double fin_m,
        double rcs_m,
        double imu_m,
        double eng_m
    ) noexcept {
        const double z_imu_c = std::min(imu_m, l_m);
        if (valid && length_m == l_m && body_length_m == l_body_m && z_noz == noz_m &&
            z_fin == fin_m && z_rcs == rcs_m && z_imu == z_imu_c && z_eng == eng_m) {
            return;
        }
        valid = true;
        length_m = l_m;
        body_length_m = l_body_m;
        z_noz = noz_m;
        z_fin = fin_m;
        z_rcs = rcs_m;
        z_imu = z_imu_c;
        z_eng = eng_m;
        last_z_cp = -1e9;
        last_z_cg = -1e9;

        const double l_beam = std::max(l_m, 1.0);
        const double l_b = clamp_val(l_body_m, 1.0, l_beam);
        for (int k = 0; k < 2; ++k) {
            const auto uk = static_cast<std::size_t>(k);
            m_noz[uk] = free_free_mode_eval(noz_m, l_m, k);
            m_fin[uk] = free_free_mode_eval(fin_m, l_m, k);
            m_rcs[uk] = free_free_mode_eval(rcs_m, l_m, k);
            m_imu[uk] = free_free_mode_eval(z_imu_c, l_m, k);
            m_tip[uk] = free_free_mode_eval(l_m, l_m, k);
            const double z_peak = (k == 0) ? (0.50 * l_m) : (0.31 * l_m);
            kap_mid[uk] = std::abs(free_free_mode_eval(z_peak, l_m, k)[2]);

            const double pe = free_free_mode_eval(eng_m, l_m, k)[0];
            p_eng_sq[uk] = pe * pe;
            p_fin_sq[uk] = m_fin[uk][0] * m_fin[uk][0];
            p_rcs_sq[uk] = m_rcs[uk][0] * m_rcs[uk][0];

            double acc_air = 0.0;
            for (std::size_t i = 0; i < 16; ++i) {
                const double p = free_free_mode_eval(kGlU[i] * l_body_m, l_m, k)[0];
                acc_air += kGlWu[i] * p * p;
            }
            airframe_gl_acc[uk] = acc_air;

            double acc_up = 0.0;
            const double up_span = l_m - l_body_m;
            if (up_span >= 1e-4) {
                for (std::size_t i = 0; i < 16; ++i) {
                    const double p = free_free_mode_eval(l_body_m + kGlU[i] * up_span, l_m, k)[0];
                    acc_up += kGlWu[i] * p * p;
                }
            }
            upper_gl_acc[uk] = acc_up;
        }
        for (int j = 0; j < 16; ++j) {
            const auto uj = static_cast<std::size_t>(j);
            const double z = l_b * (static_cast<double>(j) + 0.5) / 16.0;
            sp8007_k0[uj] = free_free_mode_eval(z, l_beam, 0)[2];
            sp8007_k1[uj] = free_free_mode_eval(z, l_beam, 1)[2];
        }
    }

    inline void eval_cp_cg(double z_cp_c, double z_cg_c) noexcept {
        if (last_z_cp != z_cp_c) {
            last_z_cp = z_cp_c;
            m_cp[0] = free_free_mode_eval(z_cp_c, length_m, 0);
            m_cp[1] = free_free_mode_eval(z_cp_c, length_m, 1);
        }
        if (last_z_cg != z_cg_c) {
            last_z_cg = z_cg_c;
            m_cg[0] = free_free_mode_eval(z_cg_c, length_m, 0);
            m_cg[1] = free_free_mode_eval(z_cg_c, length_m, 1);
        }
    }
};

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
    double booster_zeta2,
    double full_main_prop_kg = 69'500.0,
    double meco_main_prop_kg = 12'300.0,
    const FlexStationCache* cache = nullptr
) noexcept {
    const double length_m = upper_attached ? (body_length_m + upper_length_m) : body_length_m;
    const double m_main = std::max(0.0, main_propellant_kg);
    const double m_rcs = std::max(0.0, rcs_propellant_kg);
    const double m_tot = std::max(total_mass_kg, 1.0);
    const double m_full = std::max(full_main_prop_kg, 1'000.0);
    const double m_meco = clamp_val(meco_main_prop_kg, 500.0, m_full - 500.0);

    double f1 = 0.0, f2 = 0.0, z1 = 0.0, z2 = 0.0;
    if (upper_attached) {
        const double s_fill = clamp_val((m_main - m_meco) / std::max(m_full - m_meco, 1.0), 0.0, 1.0);
        f1 = (ascent_f1_meco_hz + s_fill * (ascent_f1_full_hz - ascent_f1_meco_hz)) * freq_mode1_scale;
        f2 = (ascent_f2_meco_hz + s_fill * (ascent_f2_full_hz - ascent_f2_meco_hz)) * freq_mode2_scale;
        z1 = ascent_zeta1 * damping_scale;
        z2 = ascent_zeta2 * damping_scale;
    } else {
        const double s_fill = clamp_val(m_main / std::max(m_meco, 1.0), 0.0, 1.0);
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
    const bool use_cache = (cache != nullptr && cache->valid && cache->length_m == length_m &&
                            cache->body_length_m == body_length_m &&
                            cache->z_eng == engine_station_m && cache->z_fin == fin_station_m &&
                            cache->z_rcs == rcs_station_m);
    for (int k = 0; k < 2; ++k) {
        const auto uk = static_cast<std::size_t>(k);
        double mk = 0.0;
        const double p_gear = free_free_mode_eval(gear_z, length_m, k)[0];
        if (use_cache) {
            mk += engine_mass_kg * cache->p_eng_sq[uk] + gear_mass_kg * p_gear * p_gear +
                  fin_mass_kg * cache->p_fin_sq[uk] + m_rcs * cache->p_rcs_sq[uk];
            if (airframe_mass_kg > 1e-6) {
                mk += airframe_mass_kg * cache->airframe_gl_acc[uk];
            }
        } else {
            const double p_eng = free_free_mode_eval(engine_station_m, length_m, k)[0];
            const double p_fin = free_free_mode_eval(fin_station_m, length_m, k)[0];
            const double p_rcs = free_free_mode_eval(rcs_station_m, length_m, k)[0];
            mk += engine_mass_kg * p_eng * p_eng + gear_mass_kg * p_gear * p_gear +
                  fin_mass_kg * p_fin * p_fin + m_rcs * p_rcs * p_rcs;
            mk += uniform_seg_mk(airframe_mass_kg, 0.0, body_length_m, k);
        }
        mk += uniform_seg_mk(m_ch4, ch4_bottom_m, ch4_bottom_m + h_ch4, k);
        mk += uniform_seg_mk(m_lox, lox_bottom_m, lox_bottom_m + h_lox, k);
        if (upper_attached) {
            if (use_cache && m_up > 1e-6 && (length_m - body_length_m) >= 1e-4) {
                mk += m_up * cache->upper_gl_acc[uk];
            } else {
                mk += uniform_seg_mk(m_up, body_length_m, length_m, k);
            }
        }
        gen_m[uk] = clamp_val(mk, 0.21 * m_tot, 0.35 * m_tot);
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

struct FlexSubBuffer {
    static constexpr std::size_t kMaxSub = 32;
    std::array<FlexSubSample, kMaxSub> data{};
    int count{0};

    [[nodiscard]] bool empty() const noexcept { return count <= 0; }
    [[nodiscard]] int size() const noexcept { return count; }
    [[nodiscard]] const FlexSubSample& operator[](int idx) const noexcept {
        return data[static_cast<std::size_t>(idx)];
    }
    [[nodiscard]] const FlexSubSample& back() const noexcept {
        return data[static_cast<std::size_t>(count - 1)];
    }
};

/// L15.4: Zero-heap stack-allocated flexible-body sub-stepper (exact mirror of `step_flex_body_3d`).
[[nodiscard]] inline FlexSubBuffer step_flex_body_3d_noheap(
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
    const Vec2& buf_tau_xy,
    const Vec2& slosh_f_xy = {0.0, 0.0},
    FlexStationCache* cache = nullptr,
    int n_sub_override = 0
) noexcept {
    const int n_sub_raw =
        (n_sub_override > 0)
            ? n_sub_override
            : std::max(1, static_cast<int>(std::llround(dt_s / std::max(dt_flex_s, 1e-4))));
    const int n_sub = std::min(n_sub_raw, static_cast<int>(FlexSubBuffer::kMaxSub));
    const double h = dt_s / static_cast<double>(n_sub);
    const double z_imu = std::min(imu_station_m, length_m);
    const double z_cp = clamp_val(cp_station_m, 0.0, length_m);
    const double z_cg_c = clamp_val(cg_station_m, 0.0, length_m);

    const double rcs_arm = std::max(z_rcs - cg_station_m, 2.0);
    const double f_rcs_x = rcs_tau_xy[1] / rcs_arm;
    const double f_rcs_y = -rcs_tau_xy[0] / rcs_arm;

    Vec2 phi_noz{}, sig_noz{}, phi_imu{}, sig_imu{}, phi_tip{}, kap_mid{}, u_x{}, u_y{};
    const bool use_cache = (cache != nullptr && cache->valid && cache->length_m == length_m &&
                            cache->z_noz == z_noz && cache->z_fin == z_fin &&
                            cache->z_rcs == z_rcs && cache->z_imu == z_imu);
    if (use_cache) {
        cache->eval_cp_cg(z_cp, z_cg_c);
    }
    for (int k = 0; k < 2; ++k) {
        const auto idx = static_cast<std::size_t>(k);
        Vec3 m_noz{}, m_fin{}, m_rcs{}, m_cp{}, m_cg{}, m_imu{}, m_tip{};
        double k_mid = 0.0;
        if (use_cache) {
            m_noz = cache->m_noz[idx];
            m_fin = cache->m_fin[idx];
            m_rcs = cache->m_rcs[idx];
            m_cp = cache->m_cp[idx];
            m_cg = cache->m_cg[idx];
            m_imu = cache->m_imu[idx];
            m_tip = cache->m_tip[idx];
            k_mid = cache->kap_mid[idx];
        } else {
            m_noz = free_free_mode_eval(z_noz, length_m, k);
            m_fin = free_free_mode_eval(z_fin, length_m, k);
            m_rcs = free_free_mode_eval(z_rcs, length_m, k);
            m_cp = free_free_mode_eval(z_cp, length_m, k);
            m_cg = free_free_mode_eval(z_cg_c, length_m, k);
            m_imu = free_free_mode_eval(z_imu, length_m, k);
            m_tip = free_free_mode_eval(length_m, length_m, k);
            const double z_peak = (k == 0) ? (0.50 * length_m) : (0.31 * length_m);
            k_mid = std::abs(free_free_mode_eval(z_peak, length_m, k)[2]);
        }

        phi_noz[idx] = m_noz[0];
        sig_noz[idx] = m_noz[1];
        phi_imu[idx] = m_imu[0];
        sig_imu[idx] = m_imu[1];
        phi_tip[idx] = m_tip[0];
        kap_mid[idx] = k_mid;

        const double mk = gen_mass_kg[idx];
        const double qx = m_noz[0] * tvc_lat_xy[0] + m_fin[0] * fin_f_xy[0] + m_rcs[0] * f_rcs_x +
                          m_cp[0] * aero_f_xy[0] + m_cg[0] * slosh_f_xy[0] +
                          m_noz[1] * eo_tau_xy[1] + m_cp[1] * buf_tau_xy[1];
        const double qy = m_noz[0] * tvc_lat_xy[1] + m_fin[0] * fin_f_xy[1] + m_rcs[0] * f_rcs_y +
                          m_cp[0] * aero_f_xy[1] + m_cg[0] * slosh_f_xy[1] -
                          m_noz[1] * eo_tau_xy[0] - m_cp[1] * buf_tau_xy[0];
        u_x[idx] = qx / mk;
        u_y[idx] = qy / mk;
    }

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
    FlexSubBuffer out{};
    out.count = n_sub;

    for (int sub = 0; sub < n_sub; ++sub) {
        Vec2 eddx{}, eddy{};
        for (std::size_t k = 0; k < 2; ++k) {
            const double w2_safe = std::max(w2[k], 1e-9);
            const double zo = zeta[k] * om[k];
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

        out.data[static_cast<std::size_t>(sub)] = {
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
        };
    }
    return out;
}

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
    const Vec2& buf_tau_xy,
    const Vec2& slosh_f_xy = {0.0, 0.0},
    int n_sub_override = 0
) {
    const FlexSubBuffer buf = step_flex_body_3d_noheap(
        eta_x0, etad_x0, eta_y0, etad_y0, dt_s, dt_flex_s, imu_station_m, length_m, freq_hz, zeta,
        gen_mass_kg, ei_eff_nm2, cg_station_m, thrust_axial_n, tvc_lat_xy, fin_f_xy, aero_f_xy,
        rcs_tau_xy, cp_station_m, z_noz, z_fin, z_rcs, eo_tau_xy, buf_tau_xy, slosh_f_xy,
        nullptr, n_sub_override
    );
    std::vector<FlexSubSample> out;
    out.reserve(static_cast<std::size_t>(buf.count));
    for (int i = 0; i < buf.count; ++i) {
        out.push_back(buf[i]);
    }
    return out;
}

/// L5.1: 16-station Craig-Bampton mode-acceleration (N(z), V(z), M(z)) & NASA SP-8007
/// pressurized Al-Li 2195 cylindrical shell buckling Margin of Safety envelope.
struct Sp8007BucklingOut {
    double max_axial_comp_n{0.0};
    double max_shear_n{0.0};
    double max_bending_nm{0.0};
    double worst_station_m{0.0};
    double max_utilization{0.0};
    double min_buckling_ms{10.0};
};

[[nodiscard]] inline Sp8007BucklingOut compute_sp8007_buckling_envelope(
    double length_m,
    double body_length_m,
    double body_radius_m,
    double ei_eff_nm2,
    const Vec2& freq_hz,
    const Vec2& gen_mass_kg,
    const Vec2& eta_x,
    const Vec2& eta_y,
    double cg_station_m,
    double thrust_axial_n,
    double aero_axial_comp_n,
    const Vec2& tvc_lat_xy,
    const Vec2& fin_f_xy,
    const Vec2& aero_f_xy,
    const Vec2& rcs_tau_xy,
    const Vec2& slosh_f_xy,
    const Vec2& eo_tau_xy,
    const Vec2& buf_tau_xy,
    double cp_station_m,
    double z_noz,
    double z_fin,
    double z_rcs,
    double tank_ullage_gauge_pa,
    double tank_wall_temp_k,
    double engine_mass_frac = 0.08,
    double skin_eq_thickness_m = 0.0052,
    FlexStationCache* cache = nullptr
) noexcept {
    const double l_beam = std::max(length_m, 1.0);
    const double l_b = clamp_val(body_length_m, 1.0, l_beam);
    const double r_sh = std::max(body_radius_m, 0.2);
    const double t_sh = std::max(skin_eq_thickness_m, 0.001);
    const double r_over_t = r_sh / t_sh;

    // Al-Li 2195-T8 temperature-derated stiffness & yield strength
    auto sstep = [](double x) noexcept {
        const double u = clamp_val(x, 0.0, 1.0);
        return u * u * (3.0 - 2.0 * u);
    };
    const double k_e = 1.0 - 0.30 * sstep((tank_wall_temp_k - 420.0) / 380.0);
    const double k_y = 1.0 - 0.45 * sstep((tank_wall_temp_k - 400.0) / 350.0);
    const double e_mod = 76.0e9 * k_e;
    const double sigma_y = 480.0e6 * k_y;
    constexpr double kNu = 0.33;

    // Exact NASA SP-8007 Eq. 12 & Eq. 20 knockdown factors + internal pressure stabilization
    const double exp_rt = std::exp(-(1.0 / 16.0) * std::sqrt(r_over_t));
    const double gamma_c = 1.0 - 0.901 * (1.0 - exp_rt);
    const double gamma_b = 1.0 - 0.731 * (1.0 - exp_rt);
    const double p_ull = std::max(0.0, tank_ullage_gauge_pa);
    const double p_bar = (p_ull / std::max(e_mod, 1e6)) * (r_over_t * r_over_t);
    const double d_gamma = std::min(0.28, 0.28 * (1.0 - std::exp(-2.5 * p_bar)));

    const double sigma_cl = (e_mod / r_over_t) / std::sqrt(3.0 * (1.0 - kNu * kNu));
    const double area_sh = 2.0 * kPi * r_sh * t_sh;
    const double z_sec = kPi * r_sh * r_sh * t_sh;
    const double n_cr = std::max(1.0, area_sh * (gamma_c + d_gamma) * sigma_cl);
    const double m_cr = std::max(1.0, z_sec * (gamma_b + d_gamma) * sigma_cl);
    const double p_tension_relief = kPi * r_sh * r_sh * p_ull;
    const double sigma_hoop = p_ull * r_over_t;

    // Quasi-static lateral forces & static modal equilibrium eta_stat = u / omega^2
    const double z_cp_c = clamp_val(cp_station_m, 0.0, l_beam);
    const double z_cg_c = clamp_val(cg_station_m, 0.0, l_beam);
    const double z_noz_c = clamp_val(z_noz, 0.0, l_beam);
    const double z_fin_c = clamp_val(z_fin, 0.0, l_beam);
    const double z_rcs_c = clamp_val(z_rcs, 0.0, l_beam);
    const double rcs_arm = std::max(z_rcs - cg_station_m, 2.0);
    const double f_rcs_x = rcs_tau_xy[1] / rcs_arm;
    const double f_rcs_y = -rcs_tau_xy[0] / rcs_arm;

    Vec2 d_eta_x{}, d_eta_y{};
    const bool use_cache = (cache != nullptr && cache->valid && cache->length_m == l_beam &&
                            cache->body_length_m == body_length_m && cache->z_noz == z_noz &&
                            cache->z_fin == z_fin && cache->z_rcs == z_rcs);
    if (use_cache) {
        cache->eval_cp_cg(z_cp_c, z_cg_c);
    }
    for (int k = 0; k < 2; ++k) {
        const auto idx = static_cast<std::size_t>(k);
        const Vec3 m_noz = use_cache ? cache->m_noz[idx] : free_free_mode_eval(z_noz, l_beam, k);
        const Vec3 m_fin = use_cache ? cache->m_fin[idx] : free_free_mode_eval(z_fin, l_beam, k);
        const Vec3 m_rcs = use_cache ? cache->m_rcs[idx] : free_free_mode_eval(z_rcs, l_beam, k);
        const Vec3 m_cp = use_cache ? cache->m_cp[idx] : free_free_mode_eval(z_cp_c, l_beam, k);
        const Vec3 m_cg = use_cache ? cache->m_cg[idx] : free_free_mode_eval(z_cg_c, l_beam, k);
        const double mk = std::max(gen_mass_kg[idx], 1.0);
        const double om_k = 2.0 * kPi * std::max(freq_hz[idx], 0.5);
        const double w2_k = om_k * om_k;
        const double qx = m_noz[0] * tvc_lat_xy[0] + m_fin[0] * fin_f_xy[0] + m_rcs[0] * f_rcs_x +
                          m_cp[0] * aero_f_xy[0] + m_cg[0] * slosh_f_xy[0] +
                          m_noz[1] * eo_tau_xy[1] + m_cp[1] * buf_tau_xy[1];
        const double qy = m_noz[0] * tvc_lat_xy[1] + m_fin[0] * fin_f_xy[1] + m_rcs[0] * f_rcs_y +
                          m_cp[0] * aero_f_xy[1] + m_cg[0] * slosh_f_xy[1] -
                          m_noz[1] * eo_tau_xy[0] - m_cp[1] * buf_tau_xy[0];
        d_eta_x[idx] = eta_x[idx] - (qx / mk) / w2_k;
        d_eta_y[idx] = eta_y[idx] - (qy / mk) / w2_k;
    }

    const std::array<double, 5> f_z = {z_noz_c, z_cg_c, z_cp_c, z_fin_c, z_rcs_c};
    const std::array<double, 5> f_x = {
        tvc_lat_xy[0], slosh_f_xy[0], aero_f_xy[0], fin_f_xy[0], f_rcs_x
    };
    const std::array<double, 5> f_y = {
        tvc_lat_xy[1], slosh_f_xy[1], aero_f_xy[1], fin_f_xy[1], f_rcs_y
    };
    const double z_mid = 0.5 * l_beam;
    double fx_tot = 0.0, fy_tot = 0.0;
    double tx_mid = eo_tau_xy[1] + buf_tau_xy[1];
    double ty_mid = -eo_tau_xy[0] - buf_tau_xy[0];
    for (std::size_t i = 0; i < 5; ++i) {
        fx_tot += f_x[i];
        fy_tot += f_y[i];
        tx_mid += f_x[i] * (f_z[i] - z_mid);
        ty_mid += f_y[i] * (f_z[i] - z_mid);
    }

    const double t_ax = std::max(0.0, thrust_axial_n);
    const double d_ax = std::max(0.0, aero_axial_comp_n);
    const double f_eng = clamp_val(engine_mass_frac, 0.02, 0.45);
    const double inv_l = 1.0 / l_beam;
    const double inv_l3 = inv_l * inv_l * inv_l;

    Sp8007BucklingOut out{};
    out.min_buckling_ms = 10.0;

    for (int j = 0; j < 16; ++j) {
        const double z = l_b * (static_cast<double>(j) + 0.5) / 16.0;
        const double f_below = clamp_val(f_eng + (1.0 - f_eng) * (z * inv_l), 0.0, 1.0);
        const double n_comp = std::max(0.0, t_ax * (1.0 - f_below) + d_ax * f_below);

        // Exact free-free static shear & bending diagram + dynamic modal curvature delta
        double vx = -fx_tot * (z * inv_l) - 6.0 * tx_mid * inv_l3 * z * (z - l_beam);
        double vy = -fy_tot * (z * inv_l) - 6.0 * ty_mid * inv_l3 * z * (z - l_beam);
        double mx = -fx_tot * (0.5 * z * z * inv_l) - tx_mid * inv_l3 * z * z * (2.0 * z - 3.0 * l_beam);
        double my = -fy_tot * (0.5 * z * z * inv_l) - ty_mid * inv_l3 * z * z * (2.0 * z - 3.0 * l_beam);
        for (std::size_t i = 0; i < 5; ++i) {
            if (f_z[i] <= z) {
                vx += f_x[i];
                vy += f_y[i];
                mx += f_x[i] * (z - f_z[i]);
                my += f_y[i] * (z - f_z[i]);
            }
        }
        if (z_noz_c <= z) {
            mx += eo_tau_xy[1];
            my -= eo_tau_xy[0];
        }
        if (z_cp_c <= z) {
            mx += buf_tau_xy[1];
            my -= buf_tau_xy[0];
        }
        const double k0 =
            use_cache ? cache->sp8007_k0[static_cast<std::size_t>(j)]
                      : free_free_mode_eval(z, l_beam, 0)[2];
        const double k1 =
            use_cache ? cache->sp8007_k1[static_cast<std::size_t>(j)]
                      : free_free_mode_eval(z, l_beam, 1)[2];
        mx += ei_eff_nm2 * (k0 * d_eta_x[0] + k1 * d_eta_x[1]);
        my += ei_eff_nm2 * (k0 * d_eta_y[0] + k1 * d_eta_y[1]);

        const double v_mag = std::hypot(vx, vy);
        const double m_mag = std::hypot(mx, my);
        // Tank zone [2.5 m, 0.88 * L_b] receives internal ullage pressure axial tension relief
        const bool in_tank = (z >= 2.5 && z <= 0.88 * l_b);
        const double n_eff = std::max(0.0, n_comp - (in_tank ? p_tension_relief : 0.0));
        const double u_buck = (n_eff / n_cr) + (m_mag / m_cr);
        const double sig_ax = (n_eff / area_sh) + (m_mag / z_sec);
        const double sig_h = in_tank ? sigma_hoop : 0.0;
        const double sig_vm =
            std::sqrt(std::max(0.0, sig_ax * sig_ax + sig_ax * sig_h + sig_h * sig_h));
        const double u_yield = sig_vm / std::max(sigma_y, 1e6);
        const double u_tot = std::max(u_buck, u_yield);

        if (n_comp > out.max_axial_comp_n) out.max_axial_comp_n = n_comp;
        if (v_mag > out.max_shear_n) out.max_shear_n = v_mag;
        if (m_mag > out.max_bending_nm) out.max_bending_nm = m_mag;
        if (u_tot > out.max_utilization) {
            out.max_utilization = u_tot;
            out.worst_station_m = z;
        }
    }
    out.min_buckling_ms = (1.0 / (1.25 * std::max(out.max_utilization, 1e-6))) - 1.0;
    return out;
}

// ---------------------------------------------------------------------------
// L5.3: A-Frame Inclined Landing Leg Radial Footpad Scrub & Strut Binding Audit
// ---------------------------------------------------------------------------
struct AFrameLegAuditOut {
    double max_radial_scrub_m{0.0};
    double max_strut_lateral_moment_nm{0.0};
    double max_binding_ratio{0.0};  // < 1.0 safe (no telescoping cylinder bind)
};

[[nodiscard]] inline AFrameLegAuditOut compute_aframe_leg_kinematics_and_binding(
    const Vec4& leg_stroke_m,
    double max_leg_force_n,
    double horiz_contact_speed_m_s,
    double deck_friction_mu = 0.35,
    double aframe_inclination_deg = 28.0,
    double leg_strut_length_m = 5.4
) noexcept {
    AFrameLegAuditOut out{};
    const double th = aframe_inclination_deg * kDegToRad;
    const double tan_th = std::tan(th);
    const double sin_th = std::sin(th);
    const double max_s = std::max({leg_stroke_m[0], leg_stroke_m[1], leg_stroke_m[2], leg_stroke_m[3], 0.0});
    // Inclined A-frame geometric footpad radial scrub displacement during vertical compression
    out.max_radial_scrub_m = max_s * tan_th;
    // Lateral friction shear at footpad + cross-speed shear induces telescoping strut bending
    const double f_leg_per = 0.35 * std::max(max_leg_force_n, 0.0);
    const double scrub_active = (max_s > 0.005 || std::abs(horiz_contact_speed_m_s) > 0.02) ? 1.0 : 0.0;
    const double f_lat_foot =
        scrub_active * f_leg_per * (clamp_val(deck_friction_mu, 0.15, 0.90) + 0.12 * std::min(std::abs(horiz_contact_speed_m_s), 2.5));
    const double f_perp_cyl = f_lat_foot * std::cos(th) + f_leg_per * sin_th * 0.18;
    const double lever = std::max(0.5, leg_strut_length_m - max_s);
    out.max_strut_lateral_moment_nm = f_perp_cyl * lever;
    // Telescoping carbon/Ti-6Al-4V strut allowable bending moment ~ 380 kN-m
    out.max_binding_ratio = out.max_strut_lateral_moment_nm / 380'000.0;
    return out;
}

// ---------------------------------------------------------------------------
// L5.4: Zero-Heap Online Half-Cycle Miner's Rule Fatigue Accumulator & 1st Torsional Mode
// ---------------------------------------------------------------------------
class MinerFatigueTrackerCpp {
public:
    // Al-Li 2195 S-N HCF tracking (rainflow-like half-cycle peak/valley detector)
    double prev_stress_mpa_{0.0};
    double last_extremum_mpa_{0.0};
    int prev_dir_{0};
    double hcf_damage_{0.0};
    double lcf_thermal_damage_{0.0};
    double peak_stress_mpa_{0.0};
    // 1st elastic torsional mode theta_z (14..22 Hz) driven by differential fin & RCS roll torque
    double theta_z_rad_{0.0};
    double theta_zd_rad_s_{0.0};
    double peak_torsion_deg_{0.0};

    void reset() noexcept {
        prev_stress_mpa_ = 0.0;
        last_extremum_mpa_ = 0.0;
        prev_dir_ = 0;
        hcf_damage_ = 0.0;
        lcf_thermal_damage_ = 0.0;
        peak_stress_mpa_ = 0.0;
        theta_z_rad_ = 0.0;
        theta_zd_rad_s_ = 0.0;
        peak_torsion_deg_ = 0.0;
    }

    /// Update online Al-Li HCF damage + 1st torsional elastic mode; returns IMU roll-rate delta [rad/s].
    [[nodiscard]] double step(
        double dt_s,
        double bending_moment_nm,
        double body_radius_m,
        double pogo_g,
        double roll_torque_nm,
        double roll_inertia_kg_m2,
        double nozzle_temp_k,
        double fin_temp_k,
        double shell_thickness_m = 0.0038
    ) noexcept {
        const double dt = clamp_val(dt_s, 1e-4, 0.05);
        // Al-Li 2195 section modulus Z = pi * R^2 * t_shell (v8.2: 3.8 mm, v9.0 mass-neutral: 3.42 mm)
        const double z_sec =
            kPi * body_radius_m * body_radius_m * std::max(shell_thickness_m, 0.001);
        const double sig_bend_mpa = (std::abs(bending_moment_nm) / std::max(z_sec, 1e-4)) * 1e-6;
        const double sig_pogo_mpa = 22.0 * std::abs(pogo_g);
        const double sig_tot = sig_bend_mpa + sig_pogo_mpa;
        if (sig_tot > peak_stress_mpa_) peak_stress_mpa_ = sig_tot;

        // Half-cycle extremum detection -> Basquin Al-Li 2195 S-N curve (S_end ~ 115 MPa @ 1e7 cycles)
        const double ds = sig_tot - prev_stress_mpa_;
        const int dir = (ds > 0.25) ? 1 : ((ds < -0.25) ? -1 : prev_dir_);
        if (prev_dir_ != 0 && dir != prev_dir_) {
            const double amp_mpa = 0.5 * std::abs(prev_stress_mpa_ - last_extremum_mpa_);
            last_extremum_mpa_ = prev_stress_mpa_;
            if (amp_mpa > 20.0) {
                // Basquin law: N_f = 1e7 * (115 / amp)^6.2
                const double n_f = 1e7 * std::pow(115.0 / std::min(amp_mpa, 480.0), 6.2);
                hcf_damage_ += 0.5 / std::max(n_f, 10.0);
            }
        }
        prev_dir_ = dir;
        prev_stress_mpa_ = sig_tot;

        // Thermal low-cycle fatigue accumulation rate for hot Inconel nozzle / Ti-6Al-4V grid fin
        if (nozzle_temp_k > 850.0) {
            const double ex_n = (nozzle_temp_k - 850.0) / 700.0;
            lcf_thermal_damage_ += 1.2e-5 * ex_n * ex_n * dt;
        }
        if (fin_temp_k > 800.0) {
            const double ex_f = (fin_temp_k - 800.0) / 650.0;
            lcf_thermal_damage_ += 1.0e-5 * ex_f * ex_f * dt;
        }

        // 1st torsional elastic mode (f_tors ~ 16..22 Hz, zeta = 0.015)
        const double izz = std::max(roll_inertia_kg_m2, 8'000.0);
        const double f_tors = clamp_val(22.0 - 6.0 * clamp_val((izz - 15'000.0) / 60'000.0, 0.0, 1.0), 14.0, 22.0);
        const double wn = 2.0 * kPi * f_tors;
        const double zeta = 0.018;
        const double u_t = roll_torque_nm / (0.35 * izz);
        const int n_sub = std::max(2, static_cast<int>(std::ceil(dt / 0.002)));
        const double h = dt / static_cast<double>(n_sub);
        for (int k = 0; k < n_sub; ++k) {
            const double th_dd = u_t - 2.0 * zeta * wn * theta_zd_rad_s_ - wn * wn * theta_z_rad_;
            theta_zd_rad_s_ = clamp_val(theta_zd_rad_s_ + th_dd * h, -1.5, 1.5);
            theta_z_rad_ = clamp_val(theta_z_rad_ + theta_zd_rad_s_ * h, -0.05, 0.05);
        }
        const double td = std::abs(theta_z_rad_) * kRadToDeg;
        if (td > peak_torsion_deg_) peak_torsion_deg_ = td;
        return theta_zd_rad_s_;
    }

    [[nodiscard]] double total_flight_damage_d() const noexcept {
        // Add baseline 1-flight pressurization/thermal cycle (D_cycle = 0.004 -> >= 250 cycle floor)
        return 0.004 + hcf_damage_ + lcf_thermal_damage_;
    }
};

}  // namespace dm100::flex
