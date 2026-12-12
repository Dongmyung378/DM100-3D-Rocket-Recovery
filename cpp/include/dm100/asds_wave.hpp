#pragma once

/// Pure C++20 JONSWAP Irregular Ocean Wave Spectrum & 6DOF ASDS Barge Hydrodynamics.
///
/// Strictly IEEE-754 float64, zero external dependencies, deterministic SplitMix64 phases.
/// Models a Marmac-304 class Autonomous Spaceport Drone Ship (90 m x 52 m, freeboard 4.0 m)
/// under Sea States 2-5 with linear 2nd-order hydrodynamic RAOs and spatial diffraction.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "dm100/coords.hpp"
#include "dm100/linalg.hpp"

namespace dm100::asds {

struct AsdsWaveConfigCpp {
    bool enabled{false};
    int sea_state{3};
    double hs_m{1.25};
    double tp_s{8.0};
    double gamma{3.3};
    double wave_heading_deg{35.0};
    double barge_heading_deg{0.0};
    Vec2 anchor_xy_m{358'000.0, -5'600.0};
    double deck_mean_z_m{4.0};
    double deck_half_x_m{45.0};
    double deck_half_y_m{26.0};
    double deck_half_thickness_m{1.75};
    std::uint64_t seed{23001};
    double rao_scale{1.0};
    // v3.1.0 opt-in realistic ocean & barge DP extensions (0.0 == bit-exact v2.3.0)
    double directional_spread_deg{0.0};
    double dp_drift_amp_m{0.0};
    double dp_drift_period_s{65.0};
    // v6.0.0 L13.2: 4.0 m freeboard lever-arm kinematics & dynamic yaw rotation
    double freeboard_z_m{0.0};
    bool use_dynamic_yaw{false};
    // v7.0.0 L13.1: 2D directional JONSWAP (64x16) + bimodal swell + finite-depth TMA + 2nd Stokes
    bool use_v70_ocean_v2{false};
    double swell_hs_m{0.0};
    double swell_tp_s{14.0};
    double swell_heading_deg{-55.0};
    double water_depth_m{250.0};
    bool use_stokes_2nd_order{false};
};

struct DeckStateCpp {
    double time_s{0.0};
    Vec3 pos_enu_m{0.0, 0.0, 4.0};
    Vec3 vel_enu_m_s{0.0, 0.0, 0.0};
    Vec3 accel_enu_m_s2{0.0, 0.0, 0.0};
    Vec4 quat_wxyz{1.0, 0.0, 0.0, 0.0};
    Vec3 omega_world_rad_s{0.0, 0.0, 0.0};
    Vec3 alpha_world_rad_s2{0.0, 0.0, 0.0};
    Vec3 normal_enu{0.0, 0.0, 1.0};
    Mat3 rot_wb{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    double roll_rad{0.0};
    double pitch_rad{0.0};
    double yaw_rad{0.0};
    double heave_m{0.0};
    double tilt_deg{0.0};
};

/// Deterministic SplitMix64 PRNG -> uniform double in [0, 1) (bit-exact in C++ and Python).
[[nodiscard]] inline double splitmix64_uniform01(std::uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

[[nodiscard]] inline double sinc_unnorm(double x) noexcept {
    if (std::abs(x) < 1e-8) return 1.0 - (x * x) / 6.0;
    return std::sin(x) / x;
}

/// Complex 2nd-order RAO transfer function: H(w) = 1 / ((1 - r^2) + j*(2*zeta*r)).
inline void eval_rao_2nd_order(
    double omega, double omega_n, double zeta, double& mag_out, double& phase_out
) noexcept {
    const double r = omega / std::max(omega_n, 1e-6);
    const double re = 1.0 - r * r;
    const double im = 2.0 * zeta * r;
    const double denom = re * re + im * im;
    mag_out = 1.0 / std::sqrt(std::max(denom, 1e-12));
    phase_out = -std::atan2(im, re);
}

/// Finite-depth TMA dispersion solver: omega^2 = g * k * tanh(k * depth).
[[nodiscard]] inline double solve_dispersion_k(double omega, double depth_m) noexcept {
    const double k_deep = (omega * omega) / kG0;
    if (depth_m <= 0.0 || k_deep * depth_m > 12.0) {
        return k_deep;
    }
    const double d = std::max(depth_m, 2.0);
    double k = std::max(k_deep, omega / std::sqrt(kG0 * d));
    for (int it = 0; it < 8; ++it) {
        const double kd = k * d;
        const double th = std::tanh(kd);
        const double sech = 1.0 / std::cosh(kd);
        const double f = kG0 * k * th - omega * omega;
        const double df = kG0 * (th + kd * sech * sech);
        k = std::max(1e-6, k - f / std::max(df, 1e-9));
    }
    return k;
}

/// Kitaigorodskii TMA finite-depth spectral attenuation factor Phi(omega_h).
[[nodiscard]] inline double tma_depth_factor(double omega, double depth_m) noexcept {
    if (depth_m <= 0.0) return 1.0;
    const double wh = omega * std::sqrt(std::max(depth_m, 2.0) / kG0);
    if (wh >= 2.0) return 1.0;
    if (wh <= 1.0) return 0.5 * wh * wh;
    const double t = 2.0 - wh;
    return 1.0 - 0.5 * t * t;
}

class AsdsWaveModelCpp {
public:
    static constexpr int kNumComp = 24;
    static constexpr int kMaxComp = 80;

    AsdsWaveConfigCpp cfg{};
    int n_comp_{kNumComp};
    std::array<double, kMaxComp> omega_{};
    std::array<double, kMaxComp> wavenumber_{};
    std::array<double, kMaxComp> amp_wave_{};
    std::array<double, kMaxComp> phase_wave_{};

    // Precomputed per-component 6DOF response amplitudes & phases (local barge frame)
    std::array<double, kMaxComp> a_surge_{}, ph_surge_{};
    std::array<double, kMaxComp> a_sway_{}, ph_sway_{};
    std::array<double, kMaxComp> a_heave_{}, ph_heave_{};
    std::array<double, kMaxComp> a_roll_{}, ph_roll_{};
    std::array<double, kMaxComp> a_pitch_{}, ph_pitch_{};
    std::array<double, kMaxComp> a_yaw_{}, ph_yaw_{};

    // v8.2 T1.1: Packed active-component SoA cos/sin phasor tables (1 sincos/comp vs 6)
    int n_active_comp_{0};
    std::array<double, kMaxComp> act_omega_{};
    std::array<double, kMaxComp> act_omega2_{};
    std::array<double, kMaxComp> act_neg_k_cos_{};
    std::array<double, kMaxComp> act_neg_k_sin_{};
    std::array<double, kMaxComp> act_amp_wave_{};
    std::array<double, kMaxComp> act_phase_wave_{};
    std::array<double, kMaxComp> ac_surge_{}, as_surge_{};
    std::array<double, kMaxComp> ac_sway_{}, as_sway_{};
    std::array<double, kMaxComp> ac_heave_{}, as_heave_{};
    std::array<double, kMaxComp> ac_roll_{}, as_roll_{};
    std::array<double, kMaxComp> ac_pitch_{}, as_pitch_{};
    std::array<double, kMaxComp> ac_yaw_{}, as_yaw_{};
    double act_m0_sum_{0.0};
    double k_p_stokes_{0.0};

    double cos_barge_{1.0};
    double sin_barge_{0.0};
    double cos_wave_{1.0};
    double sin_wave_{0.0};
    std::array<double, kMaxComp> cos_wave_i_{};
    std::array<double, kMaxComp> sin_wave_i_{};
    double dp_amp_x_{0.0};
    double dp_amp_y_{0.0};
    double dp_w_x_{0.0};
    double dp_w_y_{0.0};
    double dp_ph_x_{0.0};
    double dp_ph_y_{0.0};

    void init(const AsdsWaveConfigCpp& c) noexcept {
        cfg = c;
        const double b_rad = deg2rad(cfg.barge_heading_deg);
        const double w_rad = deg2rad(cfg.wave_heading_deg);
        cos_barge_ = std::cos(b_rad);
        sin_barge_ = std::sin(b_rad);
        cos_wave_ = std::cos(w_rad);
        sin_wave_ = std::sin(w_rad);

        const double rel_rad = w_rad - b_rad;
        const double cos_rel = std::cos(rel_rad);
        const double sin_rel = std::sin(rel_rad);

        if (cfg.dp_drift_amp_m > 0.0) {
            std::uint64_t dp_rng = cfg.seed ^ 0xA5D5202631000002ULL;
            dp_ph_x_ = 2.0 * kPi * splitmix64_uniform01(dp_rng);
            dp_ph_y_ = 2.0 * kPi * splitmix64_uniform01(dp_rng);
            const double t_dp = std::max(15.0, cfg.dp_drift_period_s);
            dp_w_x_ = (2.0 * kPi) / t_dp;
            dp_w_y_ = (2.0 * kPi) / (1.37 * t_dp);
            dp_amp_x_ = cfg.dp_drift_amp_m;
            dp_amp_y_ = 0.85 * cfg.dp_drift_amp_m;
        } else {
            dp_amp_x_ = 0.0;
            dp_amp_y_ = 0.0;
            dp_w_x_ = 0.0;
            dp_w_y_ = 0.0;
            dp_ph_x_ = 0.0;
            dp_ph_y_ = 0.0;
        }

        const double hs = std::max(0.0, cfg.hs_m);
        const double tp = std::max(2.0, cfg.tp_s);
        const double fp = 1.0 / tp;
        const double gamma = std::max(1.0, cfg.gamma);

        // Marmac 304 (90 m x 52 m, ~5,000 t) hydrodynamic RAO natural frequencies & damping
        const double wn_heave = (2.0 * kPi) / 7.5;
        const double wn_roll = (2.0 * kPi) / 9.5;
        const double wn_pitch = (2.0 * kPi) / 7.0;
        const double L = 2.0 * cfg.deck_half_x_m;
        const double B = 2.0 * cfg.deck_half_y_m;

        auto fill_rao = [&](std::size_t ui, double w, double k, double a, double ph,
                            double cos_wi, double sin_wi, double cos_rel_i, double sin_rel_i) noexcept {
            omega_[ui] = w;
            wavenumber_[ui] = k;
            amp_wave_[ui] = a;
            phase_wave_[ui] = ph;
            cos_wave_i_[ui] = cos_wi;
            sin_wave_i_[ui] = sin_wi;

            const double kx = k * cos_rel_i;
            const double ky = k * sin_rel_i;
            const double diff_x = sinc_unnorm(0.5 * kx * L);
            const double diff_y = sinc_unnorm(0.5 * ky * B);
            const double diff_heave = std::abs(diff_x * diff_y);

            double mag_h = 0.0, ph_h = 0.0;
            eval_rao_2nd_order(w, wn_heave, 0.42, mag_h, ph_h);
            a_heave_[ui] = cfg.rao_scale * a * std::min(1.05, mag_h * diff_heave);
            ph_heave_[ui] = ph + ph_h;

            const double ka = k * a;
            double mag_r = 0.0, ph_r = 0.0;
            eval_rao_2nd_order(w, wn_roll, 0.30, mag_r, ph_r);
            const double diff_roll = std::abs(diff_x) * std::abs(sinc_unnorm(0.35 * ky * B));
            a_roll_[ui] = cfg.rao_scale * 0.58 * ka * sin_rel_i * std::min(1.45, mag_r * diff_roll);
            ph_roll_[ui] = ph + ph_r + 0.5 * kPi;

            double mag_p = 0.0, ph_p = 0.0;
            eval_rao_2nd_order(w, wn_pitch, 0.35, mag_p, ph_p);
            const double diff_pitch = std::abs(diff_y) * std::abs(sinc_unnorm(0.35 * kx * L));
            a_pitch_[ui] = -cfg.rao_scale * 0.42 * ka * cos_rel_i * std::min(1.25, mag_p * diff_pitch);
            ph_pitch_[ui] = ph + ph_p + 0.5 * kPi;

            const double surge_att = 0.30 * diff_heave / (1.0 + 0.12 * w * w);
            a_surge_[ui] = cfg.rao_scale * a * cos_rel_i * surge_att;
            ph_surge_[ui] = ph - 0.5 * kPi;

            const double sway_att = 0.36 * diff_heave / (1.0 + 0.12 * w * w);
            a_sway_[ui] = cfg.rao_scale * a * sin_rel_i * sway_att;
            ph_sway_[ui] = ph - 0.5 * kPi;

            const double yaw_gain = 0.08 * ka * sin_rel_i * cos_rel_i * diff_heave;
            a_yaw_[ui] = cfg.rao_scale * yaw_gain;
            ph_yaw_[ui] = ph + 0.25 * kPi;
        };

        if (cfg.use_v70_ocean_v2) {
            // L13.1: 64 non-uniformly jittered wind-sea components across 16 directional bins
            //        + 16 narrow-band bimodal ocean swell components = 80 non-repeating waves!
            static constexpr int kNWind = 64;
            static constexpr int kNSwell = 16;
            n_comp_ = kNWind + kNSwell;
            std::uint64_t rng_state = cfg.seed ^ 0xA5D5202670130001ULL;

            const double f_min = 0.42 * fp;
            const double f_max = 3.10 * fp;
            const double df_w = (f_max - f_min) / static_cast<double>(kNWind);
            std::array<double, kNWind> f_w{};
            std::array<double, kNWind> e_w{};
            double sum_ew = 0.0;
            for (int i = 0; i < kNWind; ++i) {
                const auto ui = static_cast<std::size_t>(i);
                const double jit = (splitmix64_uniform01(rng_state) - 0.5) * 0.45 * df_w;
                const double f = f_min + (static_cast<double>(i) + 0.5) * df_w + jit;
                f_w[ui] = f;
                const double w = 2.0 * kPi * f;
                const double sigma = (f <= fp) ? 0.07 : 0.09;
                const double u = (f - fp) / (sigma * fp);
                const double pm = std::pow(f, -5.0) * std::exp(-1.25 * std::pow(fp / f, 4.0));
                const double s_f =
                    pm * std::pow(gamma, std::exp(-0.5 * u * u)) * tma_depth_factor(w, cfg.water_depth_m);
                e_w[ui] = s_f * df_w;
                sum_ew += e_w[ui];
            }
            const double m0_w = (hs / 4.0) * (hs / 4.0);
            const double sc_w = (sum_ew > 1e-30 && hs > 0.0) ? (m0_w / sum_ew) : 0.0;
            const double sp_rad =
                deg2rad((cfg.directional_spread_deg > 1.0) ? cfg.directional_spread_deg : 22.0);
            for (int i = 0; i < kNWind; ++i) {
                const auto ui = static_cast<std::size_t>(i);
                const double w = 2.0 * kPi * f_w[ui];
                const double k = solve_dispersion_k(w, cfg.water_depth_m);
                const double a = std::sqrt(2.0 * e_w[ui] * sc_w);
                const double ph = 2.0 * kPi * splitmix64_uniform01(rng_state);
                // 16 stratified cosine-squared directional bins with deterministic permutation
                const int bin = (i * 5 + 3) % 16;
                const double frac = (static_cast<double>(bin) + 0.5) / 16.0 - 0.5;
                const double d_th = clamp_val(2.2 * sp_rad * frac, -0.48 * kPi, 0.48 * kPi);
                const double w_rad_i = w_rad + d_th;
                const double rel_i = w_rad_i - b_rad;
                fill_rao(ui, w, k, a, ph, std::cos(w_rad_i), std::sin(w_rad_i),
                         std::cos(rel_i), std::sin(rel_i));
            }

            // Bimodal long-period ocean swell (16 narrow-band components, default 0 when swell_hs <= 0)
            const double hs_sw = std::max(0.0, cfg.swell_hs_m);
            const double tp_sw = std::max(6.0, cfg.swell_tp_s);
            const double fp_sw = 1.0 / tp_sw;
            const double sw_rad = deg2rad(cfg.swell_heading_deg);
            const double f_smin = 0.70 * fp_sw;
            const double f_smax = 1.45 * fp_sw;
            const double df_sw = (f_smax - f_smin) / static_cast<double>(kNSwell);
            std::array<double, kNSwell> f_sw{};
            std::array<double, kNSwell> e_sw{};
            double sum_esw = 0.0;
            for (int i = 0; i < kNSwell; ++i) {
                const auto ui = static_cast<std::size_t>(i);
                const double jit = (splitmix64_uniform01(rng_state) - 0.5) * 0.40 * df_sw;
                const double f = f_smin + (static_cast<double>(i) + 0.5) * df_sw + jit;
                f_sw[ui] = f;
                const double w = 2.0 * kPi * f;
                const double u = (f - fp_sw) / (0.06 * fp_sw);
                const double s_f =
                    std::exp(-0.5 * u * u) * tma_depth_factor(w, cfg.water_depth_m);
                e_sw[ui] = s_f * df_sw;
                sum_esw += e_sw[ui];
            }
            const double m0_sw = (hs_sw / 4.0) * (hs_sw / 4.0);
            const double sc_sw = (sum_esw > 1e-30 && hs_sw > 0.0) ? (m0_sw / sum_esw) : 0.0;
            for (int i = 0; i < kNSwell; ++i) {
                const auto ui = static_cast<std::size_t>(kNWind + i);
                const double w = 2.0 * kPi * f_sw[static_cast<std::size_t>(i)];
                const double k = solve_dispersion_k(w, cfg.water_depth_m);
                const double a = std::sqrt(2.0 * e_sw[static_cast<std::size_t>(i)] * sc_sw);
                const double ph = 2.0 * kPi * splitmix64_uniform01(rng_state);
                const double d_th = deg2rad(6.0) * ((static_cast<double>(i % 8) - 3.5) / 4.0);
                const double w_rad_i = sw_rad + d_th;
                const double rel_i = w_rad_i - b_rad;
                fill_rao(ui, w, k, a, ph, std::cos(w_rad_i), std::sin(w_rad_i),
                         std::cos(rel_i), std::sin(rel_i));
            }
            build_active_phasor_tables();
            return;
        }

        // Legacy 24-component deep-water JONSWAP (100% bit-identical to v2.3.0..v6.5.0)
        n_comp_ = kNumComp;
        std::uint64_t rng_state = cfg.seed ^ 0xA5D5202600000001ULL;
        const double f_min = 0.45 * fp;
        const double f_max = 2.80 * fp;
        const double df_nom = (f_max - f_min) / static_cast<double>(kNumComp);

        std::array<double, kNumComp> freqs{};
        std::array<double, kNumComp> raw_e{};
        double sum_e = 0.0;
        for (int i = 0; i < kNumComp; ++i) {
            const double jitter = (splitmix64_uniform01(rng_state) - 0.5) * 0.40 * df_nom;
            const double f = f_min + (static_cast<double>(i) + 0.5) * df_nom + jitter;
            freqs[static_cast<std::size_t>(i)] = f;
            const double sigma = (f <= fp) ? 0.07 : 0.09;
            const double u = (f - fp) / (sigma * fp);
            const double r_peak = std::exp(-0.5 * u * u);
            const double pm = std::pow(f, -5.0) * std::exp(-1.25 * std::pow(fp / f, 4.0));
            const double s_f = pm * std::pow(gamma, r_peak);
            const double e_i = s_f * df_nom;
            raw_e[static_cast<std::size_t>(i)] = e_i;
            sum_e += e_i;
        }

        const double target_m0 = (hs / 4.0) * (hs / 4.0);
        const double norm_scale = (sum_e > 1e-30 && hs > 0.0) ? (target_m0 / sum_e) : 0.0;

        std::uint64_t dir_rng = cfg.seed ^ 0xA5D5202631000001ULL;
        const double spread_rad = (cfg.directional_spread_deg > 0.0)
                                      ? deg2rad(cfg.directional_spread_deg)
                                      : 0.0;

        for (int i = 0; i < kNumComp; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            const double w = 2.0 * kPi * freqs[ui];
            const double k = (w * w) / kG0;
            const double a = std::sqrt(2.0 * raw_e[ui] * norm_scale);
            const double ph = 2.0 * kPi * splitmix64_uniform01(rng_state);

            double cos_wi = cos_wave_;
            double sin_wi = sin_wave_;
            double cos_rel_i = cos_rel;
            double sin_rel_i = sin_rel;
            if (spread_rad > 0.0) {
                const double u1 = splitmix64_uniform01(dir_rng);
                const double u2 = splitmix64_uniform01(dir_rng);
                const double u3 = splitmix64_uniform01(dir_rng);
                const double d_th = clamp_val(
                    spread_rad * (2.0 * (u1 + u2 + u3 - 1.5)), -0.5 * kPi, 0.5 * kPi
                );
                const double w_rad_i = w_rad + d_th;
                cos_wi = std::cos(w_rad_i);
                sin_wi = std::sin(w_rad_i);
                const double rel_i = w_rad_i - b_rad;
                cos_rel_i = std::cos(rel_i);
                sin_rel_i = std::sin(rel_i);
            }
            fill_rao(ui, w, k, a, ph, cos_wi, sin_wi, cos_rel_i, sin_rel_i);
        }
        build_active_phasor_tables();
    }

    void build_active_phasor_tables() noexcept {
        n_active_comp_ = 0;
        act_m0_sum_ = 0.0;
        const double w_p = (2.0 * kPi) / std::max(cfg.tp_s, 2.0);
        k_p_stokes_ = solve_dispersion_k(w_p, cfg.water_depth_m);
        for (int i = 0; i < n_comp_; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            const bool any_nonzero =
                (amp_wave_[ui] > 0.0) || (a_surge_[ui] != 0.0) || (a_sway_[ui] != 0.0) ||
                (a_heave_[ui] != 0.0) || (a_roll_[ui] != 0.0) || (a_pitch_[ui] != 0.0) ||
                (a_yaw_[ui] != 0.0);
            if (!any_nonzero) continue;
            const auto k = static_cast<std::size_t>(n_active_comp_++);
            const double w = omega_[ui];
            act_omega_[k] = w;
            act_omega2_[k] = w * w;
            act_neg_k_cos_[k] = -wavenumber_[ui] * cos_wave_i_[ui];
            act_neg_k_sin_[k] = -wavenumber_[ui] * sin_wave_i_[ui];
            act_amp_wave_[k] = amp_wave_[ui];
            act_phase_wave_[k] = phase_wave_[ui];
            if (amp_wave_[ui] > 0.0) {
                act_m0_sum_ += 0.5 * amp_wave_[ui] * amp_wave_[ui];
            }
            ac_surge_[k] = a_surge_[ui] * std::cos(ph_surge_[ui]);
            as_surge_[k] = a_surge_[ui] * std::sin(ph_surge_[ui]);
            ac_sway_[k] = a_sway_[ui] * std::cos(ph_sway_[ui]);
            as_sway_[k] = a_sway_[ui] * std::sin(ph_sway_[ui]);
            ac_heave_[k] = a_heave_[ui] * std::cos(ph_heave_[ui]);
            as_heave_[k] = a_heave_[ui] * std::sin(ph_heave_[ui]);
            ac_roll_[k] = a_roll_[ui] * std::cos(ph_roll_[ui]);
            as_roll_[k] = a_roll_[ui] * std::sin(ph_roll_[ui]);
            ac_pitch_[k] = a_pitch_[ui] * std::cos(ph_pitch_[ui]);
            as_pitch_[k] = a_pitch_[ui] * std::sin(ph_pitch_[ui]);
            ac_yaw_[k] = a_yaw_[ui] * std::cos(ph_yaw_[ui]);
            as_yaw_[k] = a_yaw_[ui] * std::sin(ph_yaw_[ui]);
        }
    }

    [[nodiscard]] double wave_elevation_at(double x_enu_m, double y_enu_m, double t_s) const noexcept {
        if (!cfg.enabled || (cfg.hs_m <= 0.0 && cfg.swell_hs_m <= 0.0)) return 0.0;
        const double dx = x_enu_m - cfg.anchor_xy_m[0];
        const double dy = y_enu_m - cfg.anchor_xy_m[1];
        double eta1 = 0.0;
        for (int i = 0; i < n_active_comp_; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            const double a = act_amp_wave_[ui];
            if (a <= 0.0) continue;
            const double theta =
                act_omega_[ui] * t_s + act_neg_k_cos_[ui] * dx + act_neg_k_sin_[ui] * dy +
                act_phase_wave_[ui];
            eta1 += a * std::cos(theta);
        }
        const bool stokes2 = cfg.use_stokes_2nd_order || cfg.use_v70_ocean_v2;
        if (stokes2 && act_m0_sum_ > 1e-12) {
            // L13.1: Tayfun 2nd-order nonlinear sea-surface elevation (exact sum/difference bound
            // waves -> sharper crests, flatter troughs, zero mean, skewness ~ 3 * k_p * sigma).
            return eta1 + 0.5 * k_p_stokes_ * (eta1 * eta1 - act_m0_sum_);
        }
        return eta1;
    }

    [[nodiscard]] DeckStateCpp evaluate(double t_s) const noexcept {
        return evaluate_at_offset(t_s, 0.0, 0.0);
    }

    [[nodiscard]] DeckStateCpp evaluate_at_offset(
        double t_s, double dx_barge_m, double dy_barge_m
    ) const noexcept {
        DeckStateCpp out{};
        out.time_s = t_s;
        if (!cfg.enabled) {
            out.pos_enu_m = {cfg.anchor_xy_m[0], cfg.anchor_xy_m[1], cfg.deck_mean_z_m};
            return out;
        }

        double sx = 0.0, sx_d = 0.0, sx_dd = 0.0;
        double sy = 0.0, sy_d = 0.0, sy_dd = 0.0;
        double sz = 0.0, sz_d = 0.0, sz_dd = 0.0;
        double phi = 0.0, phi_d = 0.0, phi_dd = 0.0;
        double th = 0.0, th_d = 0.0, th_dd = 0.0;
        double psi = 0.0, psi_d = 0.0, psi_dd = 0.0;

        const bool has_off = (dx_barge_m != 0.0) || (dy_barge_m != 0.0);
        for (int i = 0; i < n_active_comp_; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            const double w = act_omega_[ui];
            const double w2 = act_omega2_[ui];
            const double wt =
                has_off
                    ? (w * t_s + act_neg_k_cos_[ui] * dx_barge_m + act_neg_k_sin_[ui] * dy_barge_m)
                    : (w * t_s);
            const double c_wt = std::cos(wt);
            const double s_wt = std::sin(wt);

            const double vx_c = ac_surge_[ui] * c_wt - as_surge_[ui] * s_wt;
            const double vx_s = as_surge_[ui] * c_wt + ac_surge_[ui] * s_wt;
            sx += vx_c;
            sx_d -= w * vx_s;
            sx_dd -= w2 * vx_c;

            const double vy_c = ac_sway_[ui] * c_wt - as_sway_[ui] * s_wt;
            const double vy_s = as_sway_[ui] * c_wt + ac_sway_[ui] * s_wt;
            sy += vy_c;
            sy_d -= w * vy_s;
            sy_dd -= w2 * vy_c;

            const double vz_c = ac_heave_[ui] * c_wt - as_heave_[ui] * s_wt;
            const double vz_s = as_heave_[ui] * c_wt + ac_heave_[ui] * s_wt;
            sz += vz_c;
            sz_d -= w * vz_s;
            sz_dd -= w2 * vz_c;

            const double vr_c = ac_roll_[ui] * c_wt - as_roll_[ui] * s_wt;
            const double vr_s = as_roll_[ui] * c_wt + ac_roll_[ui] * s_wt;
            phi += vr_c;
            phi_d -= w * vr_s;
            phi_dd -= w2 * vr_c;

            const double vp_c = ac_pitch_[ui] * c_wt - as_pitch_[ui] * s_wt;
            const double vp_s = as_pitch_[ui] * c_wt + ac_pitch_[ui] * s_wt;
            th += vp_c;
            th_d -= w * vp_s;
            th_dd -= w2 * vp_c;

            const double vw_c = ac_yaw_[ui] * c_wt - as_yaw_[ui] * s_wt;
            const double vw_s = as_yaw_[ui] * c_wt + ac_yaw_[ui] * s_wt;
            psi += vw_c;
            psi_d -= w * vw_s;
            psi_dd -= w2 * vw_c;
        }

        // Exact ZYX Euler (yaw_tot = barge_heading + psi, pitch = th, roll = phi)
        const double yaw_tot = deg2rad(cfg.barge_heading_deg) + psi;
        const double cy = std::cos(yaw_tot), syaw = std::sin(yaw_tot);
        const double cp = std::cos(th), sp = std::sin(th);
        const double cr = std::cos(phi), sr = std::sin(phi);

        // Rotate surge/sway from barge-heading frame into ENU world frame
        double ex = 0.0, ey = 0.0, vx = 0.0, vy = 0.0, ax = 0.0, ay = 0.0;
        if (cfg.use_dynamic_yaw) {
            // L13.2: Exact dynamic yaw rotation R_z(heading + psi(t)) with 1st & 2nd derivatives
            const double cyaw_d = -syaw * psi_d;
            const double syaw_d = cy * psi_d;
            const double cyaw_dd = -cy * (psi_d * psi_d) - syaw * psi_dd;
            const double syaw_dd = -syaw * (psi_d * psi_d) + cy * psi_dd;
            ex = cfg.anchor_xy_m[0] + cy * sx - syaw * sy;
            ey = cfg.anchor_xy_m[1] + syaw * sx + cy * sy;
            vx = (cyaw_d * sx + cy * sx_d) - (syaw_d * sy + syaw * sy_d);
            vy = (syaw_d * sx + syaw * sx_d) + (cyaw_d * sy + cy * sy_d);
            ax = (cyaw_dd * sx + 2.0 * cyaw_d * sx_d + cy * sx_dd) -
                 (syaw_dd * sy + 2.0 * syaw_d * sy_d + syaw * sy_dd);
            ay = (syaw_dd * sx + 2.0 * syaw_d * sx_d + syaw * sx_dd) +
                 (cyaw_dd * sy + 2.0 * cyaw_d * sy_d + cy * sy_dd);
        } else {
            ex = cfg.anchor_xy_m[0] + cos_barge_ * sx - sin_barge_ * sy;
            ey = cfg.anchor_xy_m[1] + sin_barge_ * sx + cos_barge_ * sy;
            vx = cos_barge_ * sx_d - sin_barge_ * sy_d;
            vy = sin_barge_ * sx_d + cos_barge_ * sy_d;
            ax = cos_barge_ * sx_dd - sin_barge_ * sy_dd;
            ay = sin_barge_ * sx_dd + cos_barge_ * sy_dd;
        }
        double ez = (cfg.deck_mean_z_m - cfg.freeboard_z_m) + sz;
        double vz = sz_d;
        double az = sz_dd;

        // v3.1.0 low-frequency DP station-keeping drift (0.0 when disabled -> bit-exact v2.3.0)
        if (dp_amp_x_ > 0.0) {
            const double anx = dp_w_x_ * t_s + dp_ph_x_;
            const double any = dp_w_y_ * t_s + dp_ph_y_;
            const double cx = std::cos(anx), sx_dp = std::sin(anx);
            const double cy_dp = std::cos(any), sy_dp = std::sin(any);
            ex += dp_amp_x_ * cx;
            vx -= dp_amp_x_ * dp_w_x_ * sx_dp;
            ax -= dp_amp_x_ * dp_w_x_ * dp_w_x_ * cx;
            ey += dp_amp_y_ * cy_dp;
            vy -= dp_amp_y_ * dp_w_y_ * sy_dp;
            ay -= dp_amp_y_ * dp_w_y_ * dp_w_y_ * cy_dp;
        }

        // R_wb = Rz(yaw_tot) * Ry(th) * Rx(phi)
        const Mat3 r_wb{
            cy * cp, cy * sp * sr - syaw * cr, cy * sp * cr + syaw * sr,
            syaw * cp, syaw * sp * sr + cy * cr, syaw * sp * cr - cy * sr,
            -sp, cp * sr, cp * cr,
        };

        // Exact quaternion q_wxyz = qz(yaw_tot) * qy(th) * qx(phi)
        const double cy2 = std::cos(0.5 * yaw_tot), sy2 = std::sin(0.5 * yaw_tot);
        const double cp2 = std::cos(0.5 * th), sp2 = std::sin(0.5 * th);
        const double cr2 = std::cos(0.5 * phi), sr2 = std::sin(0.5 * phi);
        const Vec4 q = coords::normalize_quat_wxyz(
            {
                cr2 * cp2 * cy2 + sr2 * sp2 * sy2,
                sr2 * cp2 * cy2 - cr2 * sp2 * sy2,
                cr2 * sp2 * cy2 + sr2 * cp2 * sy2,
                cr2 * cp2 * sy2 - sr2 * sp2 * cy2,
            },
            true
        );

        // Exact world-frame angular velocity omega_w = [0,0,psi_d] + Rz*[0,th_d,0] + Rz*Ry*[phi_d,0,0]
        const Vec3 om_w{
            -syaw * th_d + (cy * cp) * phi_d,
            cy * th_d + (syaw * cp) * phi_d,
            psi_d - sp * phi_d,
        };

        // Exact time derivative alpha_w = d(omega_w)/dt
        const Vec3 al_w{
            -cy * psi_d * th_d - syaw * th_dd + (-syaw * psi_d * cp - cy * sp * th_d) * phi_d +
                (cy * cp) * phi_dd,
            -syaw * psi_d * th_d + cy * th_dd + (cy * psi_d * cp - syaw * sp * th_d) * phi_d +
                (syaw * cp) * phi_dd,
            psi_dd - cp * th_d * phi_d - sp * phi_dd,
        };

        // L13.2: Exact 4 m freeboard lever-arm kinematics from waterline CoG to top deck surface
        const Vec3 n_enu{r_wb[2], r_wb[5], r_wb[8]};
        if (cfg.freeboard_z_m != 0.0) {
            const Vec3 r_fb{
                cfg.freeboard_z_m * n_enu[0],
                cfg.freeboard_z_m * n_enu[1],
                cfg.freeboard_z_m * n_enu[2],
            };
            const Vec3 v_fb = cross3(om_w, r_fb);
            const Vec3 a_fb = cross3(al_w, r_fb) + cross3(om_w, v_fb);
            ex += r_fb[0];
            ey += r_fb[1];
            ez += r_fb[2];
            vx += v_fb[0];
            vy += v_fb[1];
            vz += v_fb[2];
            ax += a_fb[0];
            ay += a_fb[1];
            az += a_fb[2];
        }

        out.pos_enu_m = {ex, ey, ez};
        out.vel_enu_m_s = {vx, vy, vz};
        out.accel_enu_m_s2 = {ax, ay, az};
        out.quat_wxyz = q;
        out.omega_world_rad_s = om_w;
        out.alpha_world_rad_s2 = al_w;
        out.rot_wb = r_wb;
        out.normal_enu = n_enu;
        out.roll_rad = phi;
        out.pitch_rad = th;
        out.yaw_rad = psi;
        out.heave_m = sz;
        out.tilt_deg = rad2deg(std::acos(clamp_val(out.normal_enu[2], -1.0, 1.0)));
        return out;
    }
};

struct DeckDatalinkPacketCpp {
    bool valid{false};
    double time_s{0.0};
    Vec3 pos_enu_m{0.0, 0.0, 0.0};
    Vec3 vel_enu_m_s{0.0, 0.0, 0.0};
    Vec4 quat_wxyz{1.0, 0.0, 0.0, 0.0};
    Vec3 omega_world_rad_s{0.0, 0.0, 0.0};
};

class AsdsDatalinkCpp {
public:
    static constexpr std::size_t kMaxBuf = 16;

    int delay_steps{3};
    double pos_noise_m{0.02};
    double vel_noise_m_s{0.015};
    double att_noise_deg{0.05};
    double omega_noise_deg_s{0.05};
    double dropout_prob{0.02};

    std::uint64_t rng_state_{0};
    std::array<DeckDatalinkPacketCpp, kMaxBuf> buf_{};
    std::size_t head_{0};
    std::size_t count_{0};

    void init(
        std::uint64_t seed,
        int delay_steps_in = 3,
        double pos_noise_m_in = 0.02,
        double vel_noise_m_s_in = 0.015,
        double att_noise_deg_in = 0.05,
        double omega_noise_deg_s_in = 0.05,
        double dropout_prob_in = 0.02
    ) noexcept {
        delay_steps = std::max(0, std::min(delay_steps_in, static_cast<int>(kMaxBuf) - 1));
        pos_noise_m = std::max(0.0, pos_noise_m_in);
        vel_noise_m_s = std::max(0.0, vel_noise_m_s_in);
        att_noise_deg = std::max(0.0, att_noise_deg_in);
        omega_noise_deg_s = std::max(0.0, omega_noise_deg_s_in);
        dropout_prob = clamp_val(dropout_prob_in, 0.0, 1.0);
        rng_state_ = static_cast<std::uint64_t>(seed) ^ 0xA5D5'DA7A'117C'0001ULL;
        head_ = 0;
        count_ = 0;
    }

    [[nodiscard]] DeckDatalinkPacketCpp sample(const DeckStateCpp& deck) noexcept {
        auto next_pair = [&]() noexcept -> std::pair<double, double> {
            double u1 = splitmix64_uniform01(rng_state_);
            if (u1 < 1e-15) u1 = 1e-15;
            const double u2 = splitmix64_uniform01(rng_state_);
            const double r = std::sqrt(-2.0 * std::log(u1));
            const double th = 2.0 * kPi * u2;
            return {r * std::cos(th), r * std::sin(th)};
        };

        const auto [n0, n1] = next_pair();
        const auto [n2, n3] = next_pair();
        const auto [n4, n5] = next_pair();
        const auto [n6, n7] = next_pair();
        const auto [n8, n9] = next_pair();
        const auto [n10, n11] = next_pair();

        DeckDatalinkPacketCpp pkt{};
        pkt.valid = true;
        pkt.time_s = deck.time_s;
        pkt.pos_enu_m = {
            deck.pos_enu_m[0] + n0 * pos_noise_m,
            deck.pos_enu_m[1] + n1 * pos_noise_m,
            deck.pos_enu_m[2] + n2 * pos_noise_m,
        };
        pkt.vel_enu_m_s = {
            deck.vel_enu_m_s[0] + n3 * vel_noise_m_s,
            deck.vel_enu_m_s[1] + n4 * vel_noise_m_s,
            deck.vel_enu_m_s[2] + n5 * vel_noise_m_s,
        };
        const double sig_att = deg2rad(att_noise_deg);
        if (sig_att > 0.0) {
            const Vec3 dth{n6 * sig_att, n7 * sig_att, n8 * sig_att};
            pkt.quat_wxyz = coords::normalize_quat_wxyz(
                coords::quat_multiply_wxyz(
                    deck.quat_wxyz, coords::axis_angle_to_quat_wxyz(dth, norm3(dth))
                ),
                true
            );
        } else {
            pkt.quat_wxyz = deck.quat_wxyz;
        }
        const double sig_om = deg2rad(omega_noise_deg_s);
        pkt.omega_world_rad_s = {
            deck.omega_world_rad_s[0] + n9 * sig_om,
            deck.omega_world_rad_s[1] + n10 * sig_om,
            deck.omega_world_rad_s[2] + n11 * sig_om,
        };

        const std::size_t cap = static_cast<std::size_t>(delay_steps) + 1;
        if (count_ < cap) {
            buf_[(head_ + count_) % cap] = pkt;
            ++count_;
        } else {
            buf_[head_] = pkt;
            head_ = (head_ + 1) % cap;
        }
        const DeckDatalinkPacketCpp delayed = buf_[head_];

        const double u_drop = splitmix64_uniform01(rng_state_);
        if (dropout_prob > 0.0 && u_drop < dropout_prob) {
            DeckDatalinkPacketCpp dropped{};
            dropped.valid = false;
            return dropped;
        }
        return delayed;
    }
};

}  // namespace dm100::asds
