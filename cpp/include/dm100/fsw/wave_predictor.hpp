#pragma once

/// Pure C++20 Strictly Causal 3-Harmonic Ridge Wave Predictor (`CausalWavePredictor3DCpp`).
///
/// Strictly belongs to `dm100_fsw` — ZERO <mujoco/mujoco.h> or dm100/plant/* dependencies,
/// zero dynamic heap allocations, strict IEEE-754 float64.
/// Estimates future 6DOF ASDS deck state `(p_hat, v_hat, n_hat, omega_hat, sigma_heave)`
/// for horizon `tau in [0, 12 s]` strictly from delayed, noisy RF datalink history.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "dm100/coords.hpp"
#include "dm100/linalg.hpp"

namespace dm100::fsw {

struct DeckPredictionCpp {
    bool valid{false};
    double target_time_s{0.0};
    Vec3 pos_enu_m{0.0, 0.0, 4.0};
    Vec3 vel_enu_m_s{0.0, 0.0, 0.0};
    Vec3 normal_enu{0.0, 0.0, 1.0};
    Vec3 omega_world_rad_s{0.0, 0.0, 0.0};
    double sigma_heave_m{0.25};
    double sigma_vz_m_s{0.20};
    double deck_tilt_deg{0.0};
};

/// Scale-invariant partial-pivoting Gaussian elimination for small N x N linear systems.
template <std::size_t N>
[[nodiscard]] inline bool solve_small_linear(
    std::array<std::array<double, N>, N> A,
    std::array<double, N> b,
    std::array<double, N>& x_out
) noexcept {
    double max_norm = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            max_norm = std::max(max_norm, std::abs(A[i][j]));
        }
    }
    const double eps = 1e-14 * std::max(max_norm, 1.0);

    for (std::size_t col = 0; col < N; ++col) {
        std::size_t piv = col;
        double best = std::abs(A[col][col]);
        for (std::size_t r = col + 1; r < N; ++r) {
            const double v = std::abs(A[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best <= eps) return false;
        if (piv != col) {
            std::swap(A[col], A[piv]);
            std::swap(b[col], b[piv]);
        }
        const double inv_diag = 1.0 / A[col][col];
        for (std::size_t r = col + 1; r < N; ++r) {
            const double f = A[r][col] * inv_diag;
            if (f == 0.0) continue;
            A[r][col] = 0.0;
            for (std::size_t c = col + 1; c < N; ++c) {
                A[r][c] -= f * A[col][c];
            }
            b[r] -= f * b[col];
        }
    }

    for (std::size_t ii = N; ii > 0; --ii) {
        const std::size_t i = ii - 1;
        double s = b[i];
        for (std::size_t c = i + 1; c < N; ++c) {
            s -= A[i][c] * x_out[c];
        }
        x_out[i] = s / A[i][i];
    }
    return true;
}

class CausalWavePredictor3DCpp {
public:
    static constexpr std::size_t kBufCap = 72;  // 14.4 s at 5 Hz downsampled datalink
    static constexpr std::size_t kBasisDim = 7;  // [1, cos(w1 t), sin(w1 t), ..., sin(w3 t)]
    static constexpr std::size_t kBasisDimDp = 8;  // + linear drift basis `tau` for horizontal DP
    static constexpr double kSampleIntervalS = 0.20;
    static constexpr double kRefitPeriodS = 0.40;

    struct Sample {
        double t{0.0};
        Vec3 pos{0.0, 0.0, 4.0};
        Vec3 vel{0.0, 0.0, 0.0};
        Vec3 normal{0.0, 0.0, 1.0};
        Vec3 omega{0.0, 0.0, 0.0};
    };

    Vec2 anchor_xy_m{0.0, 0.0};
    double deck_mean_z_m{4.0};
    bool enable_dp_drift_basis{false};
    bool use_v82_kinematic_xy{false};
    std::array<Sample, kBufCap> buf_{};
    std::size_t buf_head_{0};
    std::size_t buf_count_{0};
    bool has_latest_{false};
    Sample latest_{};
    double last_buf_t_{-1e9};
    double last_fit_t_{-1e9};

    // Fitted 3-harmonic model around t_ref_
    bool fit_valid_{false};
    double t_ref_{0.0};
    std::array<double, 3> omegas_{0.62, 0.78, 0.97};
    // 5 scalar channels: dx, dy, dz, nx, ny
    std::array<std::array<double, kBasisDim>, 5> theta_{};
    // Optional 8-dim horizontal channels [dx, dy] with linear barge DP drift term
    std::array<std::array<double, kBasisDimDp>, 2> theta_xy_dp_{};
    // v8.2: Causal 6 s weighted quadratic (pos+vel) horizontal DP/surge model [dx, dy]
    std::array<std::array<double, 3>, 2> kin_xy_{};
    bool kin_xy_valid_{false};
    // v8.2: Causal 2.4 s weighted quadratic short-horizon deck angular-rate model [om_x, om_y]
    std::array<std::array<double, 3>, 2> kin_om_{};
    double t_ref_om_{0.0};
    double last_fit_om_t_{-1e9};
    bool kin_om_valid_{false};
    double fit_rms_z_{0.15};
    double fit_rms_vz_{0.15};

    void reset(
        const Vec2& anchor_xy = {0.0, 0.0},
        double mean_z = 4.0,
        bool dp_drift_basis = false,
        bool v82_kinematic_xy = false
    ) noexcept {
        *this = CausalWavePredictor3DCpp{};
        anchor_xy_m = anchor_xy;
        deck_mean_z_m = mean_z;
        enable_dp_drift_basis = dp_drift_basis;
        use_v82_kinematic_xy = v82_kinematic_xy;
    }

    void observe(
        double t_meas_s,
        const Vec3& pos_enu_m,
        const Vec3& vel_enu_m_s,
        const Vec4& quat_wxyz,
        const Vec3& omega_world_rad_s
    ) noexcept {
        const Mat3 r_wb = coords::quat_to_rotmat(coords::normalize_quat_wxyz(quat_wxyz, true));
        const Vec3 n_enu{r_wb[2], r_wb[5], r_wb[8]};
        Sample smp{t_meas_s, pos_enu_m, vel_enu_m_s, n_enu, omega_world_rad_s};
        latest_ = smp;
        has_latest_ = true;

        if (buf_count_ == 0 || t_meas_s >= last_buf_t_ + kSampleIntervalS - 1e-6) {
            if (buf_count_ < kBufCap) {
                buf_[(buf_head_ + buf_count_) % kBufCap] = smp;
                ++buf_count_;
            } else {
                buf_[buf_head_] = smp;
                buf_head_ = (buf_head_ + 1) % kBufCap;
            }
            last_buf_t_ = t_meas_s;
        }

        if (buf_count_ >= 20 && (t_meas_s >= last_fit_t_ + kRefitPeriodS - 1e-6 || !fit_valid_)) {
            refit_harmonics();
            last_fit_t_ = t_meas_s;
        }
        if (use_v82_kinematic_xy && buf_count_ >= 6 &&
            (t_meas_s >= last_fit_om_t_ + kSampleIntervalS - 1e-6 || !kin_om_valid_)) {
            refit_kin_om();
            last_fit_om_t_ = t_meas_s;
        }
    }

    [[nodiscard]] DeckPredictionCpp predict(double target_time_s) const noexcept {
        DeckPredictionCpp out{};
        out.target_time_s = target_time_s;
        if (!has_latest_) {
            out.valid = false;
            out.pos_enu_m = {anchor_xy_m[0], anchor_xy_m[1], deck_mean_z_m};
            return out;
        }

        out.valid = true;
        const double tau_latest = target_time_s - latest_.t;

        if (!fit_valid_) {
            // Cold-start damped velocity extrapolation
            const double decay = std::exp(-std::max(0.0, tau_latest) / 2.5);
            const double t_eff = clamp_val(tau_latest, -0.5, 4.0) * decay;
            out.pos_enu_m = latest_.pos + latest_.vel * t_eff;
            out.vel_enu_m_s = latest_.vel * decay;
            out.normal_enu = latest_.normal;
            out.omega_world_rad_s = latest_.omega * decay;
            out.sigma_heave_m = 0.25 + 0.12 * std::abs(tau_latest);
            out.sigma_vz_m_s = 0.20 + 0.08 * std::abs(tau_latest);
            out.deck_tilt_deg = rad2deg(std::acos(clamp_val(out.normal_enu[2], -1.0, 1.0)));
            return out;
        }

        const double tau = target_time_s - t_ref_;
        // Smooth uncertainty damping for far-horizon multi-component decorrelation
        const double env = (tau > 2.5) ? std::exp(-(tau - 2.5) / 8.5) : 1.0;

        std::array<double, kBasisDim> phi{};
        std::array<double, kBasisDim> dphi{};
        eval_basis(tau, phi, dphi);

        auto eval_ch = [&](std::size_t ch, double& val, double& dval) noexcept {
            const auto& th = theta_[ch];
            double osc = 0.0;
            double dosc = 0.0;
            for (std::size_t j = 1; j < kBasisDim; ++j) {
                osc += th[j] * phi[j];
                dosc += th[j] * dphi[j];
            }
            val = th[0] + env * osc;
            dval = env * dosc;
        };
        auto eval_xy_dp = [&](std::size_t ch, double& val, double& dval) noexcept {
            const auto& th = theta_xy_dp_[ch];
            double osc = 0.0;
            double dosc = 0.0;
            for (std::size_t j = 1; j < kBasisDim; ++j) {
                osc += th[j] * phi[j];
                dosc += th[j] * dphi[j];
            }
            const double env_dp = (tau > 0.0) ? std::exp(-tau / 16.0) : 1.0;
            val = th[0] + (tau * env_dp) * th[7] + env * osc;
            dval = env_dp * th[7] + env * dosc;
        };

        double dx = 0.0, vx = 0.0;
        double dy = 0.0, vy = 0.0;
        double dz = 0.0, vz = 0.0;
        double nx = 0.0, dnx = 0.0;
        double ny = 0.0, dny = 0.0;
        if (use_v82_kinematic_xy && kin_xy_valid_) {
            const double tau_p = std::max(0.0, tau);
            const double ev_k = std::exp(-tau_p / 18.0);
            const double ea_k = std::exp(-tau_p / 8.0);
            const double tv_k = tau * ev_k;
            const double ta_k = tau * ea_k;
            dx = kin_xy_[0][0] + kin_xy_[0][1] * tv_k + 0.5 * kin_xy_[0][2] * ta_k * ta_k;
            vx = kin_xy_[0][1] * ev_k + kin_xy_[0][2] * ta_k;
            dy = kin_xy_[1][0] + kin_xy_[1][1] * tv_k + 0.5 * kin_xy_[1][2] * ta_k * ta_k;
            vy = kin_xy_[1][1] * ev_k + kin_xy_[1][2] * ta_k;
        } else if (enable_dp_drift_basis) {
            eval_xy_dp(0, dx, vx);
            eval_xy_dp(1, dy, vy);
        } else {
            eval_ch(0, dx, vx);
            eval_ch(1, dy, vy);
        }
        eval_ch(2, dz, vz);
        eval_ch(3, nx, dnx);
        eval_ch(4, ny, dny);

        // Clamp horizontal normal components for physical validity (< 12 deg)
        const double nxy = std::hypot(nx, ny);
        constexpr double kMaxSinTilt = 0.20791169081775934;  // sin(12 deg)
        if (nxy > kMaxSinTilt && nxy > 1e-12) {
            const double sc = kMaxSinTilt / nxy;
            nx *= sc;
            ny *= sc;
        }
        const double nz = std::sqrt(std::max(1e-6, 1.0 - nx * nx - ny * ny));
        const Vec3 n_hat{nx, ny, nz};

        // Approximate deck world angular rate from dn/dt = omega x n (for small yaw rate)
        // omega_x ≈ -dny / nz, omega_y ≈ +dnx / nz
        Vec3 om_hat{-dny / nz, dnx / nz, latest_.omega[2] * env};
        if (use_v82_kinematic_xy && kin_om_valid_) {
            const double tau_om = target_time_s - t_ref_om_;
            if (tau_om >= -0.60 && tau_om <= 1.20) {
                const double om_k0 =
                    kin_om_[0][0] + kin_om_[0][1] * tau_om + 0.5 * kin_om_[0][2] * tau_om * tau_om;
                const double om_k1 =
                    kin_om_[1][0] + kin_om_[1][1] * tau_om + 0.5 * kin_om_[1][2] * tau_om * tau_om;
                const double u_ko = clamp_val((tau_om - 0.60) / 0.60, 0.0, 1.0);
                const double w_ko = 1.0 - u_ko * u_ko * (3.0 - 2.0 * u_ko);
                om_hat[0] = w_ko * om_k0 + (1.0 - w_ko) * om_hat[0];
                om_hat[1] = w_ko * om_k1 + (1.0 - w_ko) * om_hat[1];
            }
        }

        out.pos_enu_m = {anchor_xy_m[0] + dx, anchor_xy_m[1] + dy, deck_mean_z_m + dz};
        out.vel_enu_m_s = {vx, vy, vz};
        out.normal_enu = n_hat;
        out.omega_world_rad_s = om_hat;
        const double h_pos = std::max(0.0, tau_latest);
        out.sigma_heave_m =
            std::sqrt(fit_rms_z_ * fit_rms_z_ + (0.06 * fit_rms_vz_ * h_pos) * (0.06 * fit_rms_vz_ * h_pos));
        out.sigma_vz_m_s =
            std::sqrt(fit_rms_vz_ * fit_rms_vz_ + (0.04 * fit_rms_vz_ * h_pos) * (0.04 * fit_rms_vz_ * h_pos));
        out.deck_tilt_deg = rad2deg(std::acos(clamp_val(nz, -1.0, 1.0)));
        return out;
    }

private:
    void eval_basis(
        double tau, std::array<double, kBasisDim>& phi, std::array<double, kBasisDim>& dphi
    ) const noexcept {
        phi[0] = 1.0;
        dphi[0] = 0.0;
        for (std::size_t k = 0; k < 3; ++k) {
            const double w = omegas_[k];
            const double c = std::cos(w * tau);
            const double s = std::sin(w * tau);
            phi[1 + 2 * k] = c;
            phi[2 + 2 * k] = s;
            dphi[1 + 2 * k] = -w * s;
            dphi[2 + 2 * k] = w * c;
        }
    }

    void refit_harmonics() noexcept {
        const std::size_t n = buf_count_;
        if (n < 20) return;
        const auto& last_s = buf_[(buf_head_ + n - 1) % kBufCap];
        t_ref_ = last_s.t;

        // 1. Identify dominant wave angular frequency w_peak in [0.46, 1.45] rad/s (Tp in [4.3, 13.6] s)
        // via 18-bin periodogram of heave velocity + deck normal rate
        double mean_vz = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            mean_vz += buf_[(buf_head_ + i) % kBufCap].vel[2];
        }
        mean_vz /= static_cast<double>(n);

        double best_w = 0.7853981633974483;  // Tp = 8.0 s fallback
        double best_pow = -1.0;
        constexpr int kFreqBins = 18;
        for (int b = 0; b < kFreqBins; ++b) {
            const double w = 0.46 + (1.45 - 0.46) * (static_cast<double>(b) / (kFreqBins - 1));
            double re_z = 0.0, im_z = 0.0;
            double re_n = 0.0, im_n = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const auto& s = buf_[(buf_head_ + i) % kBufCap];
                const double tau = s.t - t_ref_;
                const double c = std::cos(w * tau);
                const double sn = std::sin(w * tau);
                const double vz = s.vel[2] - mean_vz;
                re_z += vz * c;
                im_z += vz * sn;
                const double n_sig = 8.0 * (s.normal[0] + s.normal[1]);
                re_n += n_sig * c;
                im_n += n_sig * sn;
            }
            const double pwr = (re_z * re_z + im_z * im_z) + 0.35 * (re_n * re_n + im_n * im_n);
            if (pwr > best_pow) {
                best_pow = pwr;
                best_w = w;
            }
        }
        omegas_ = {
            clamp_val(0.80 * best_w, 0.38, 1.35),
            clamp_val(best_w, 0.46, 1.45),
            clamp_val(1.24 * best_w, 0.56, 1.85),
        };

        // 2. Build ridge-regularized 7x7 normal equations (position + velocity-augmented for xyz)
        // Exponential forgetting favors recent 6-8 s while maintaining spectral resolution
        std::array<std::array<double, kBasisDim>, kBasisDim> ata_pos{};
        std::array<std::array<double, kBasisDim>, kBasisDim> ata_pv{};
        std::array<std::array<double, kBasisDim>, 5> atb{};

        constexpr double kVelWeight = 1.6;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& s = buf_[(buf_head_ + i) % kBufCap];
            const double tau = s.t - t_ref_;  // <= 0
            const double wt = std::exp(tau / 14.0);
            std::array<double, kBasisDim> phi{};
            std::array<double, kBasisDim> dphi{};
            eval_basis(tau, phi, dphi);

            const double y_dx = s.pos[0] - anchor_xy_m[0];
            const double y_dy = s.pos[1] - anchor_xy_m[1];
            const double y_dz = s.pos[2] - deck_mean_z_m;
            const double y_nx = s.normal[0];
            const double y_ny = s.normal[1];
            const double v_dx = s.vel[0];
            const double v_dy = s.vel[1];
            const double v_dz = s.vel[2];
            const double v_nx = s.omega[1] * s.normal[2];
            const double v_ny = -s.omega[0] * s.normal[2];

            for (std::size_t r = 0; r < kBasisDim; ++r) {
                const double wp = wt * phi[r];
                const double wv = wt * kVelWeight * dphi[r];
                atb[0][r] += wp * y_dx + wv * v_dx;
                atb[1][r] += wp * y_dy + wv * v_dy;
                atb[2][r] += wp * y_dz + wv * v_dz;
                atb[3][r] += wp * y_nx + 0.5 * wv * v_nx;
                atb[4][r] += wp * y_ny + 0.5 * wv * v_ny;
                for (std::size_t c = 0; c < kBasisDim; ++c) {
                    const double pp = wp * phi[c];
                    const double vv = wv * dphi[c];
                    ata_pv[r][c] += pp + vv;
                    ata_pos[r][c] += pp + 0.5 * vv;
                }
            }
        }

        // Ridge penalty prevents collinear harmonic blow-up
        constexpr double kRidgeDc = 1e-4;
        constexpr double kRidgeOsc = 2.5e-2;
        for (std::size_t d = 0; d < kBasisDim; ++d) {
            const double reg = (d == 0) ? kRidgeDc : kRidgeOsc;
            ata_pv[d][d] += reg;
            ata_pos[d][d] += reg;
        }

        bool ok = true;
        for (std::size_t ch = 0; ch < 3; ++ch) {
            ok = ok && solve_small_linear<kBasisDim>(ata_pv, atb[ch], theta_[ch]);
        }
        for (std::size_t ch = 3; ch < 5; ++ch) {
            ok = ok && solve_small_linear<kBasisDim>(ata_pos, atb[ch], theta_[ch]);
        }
        if (enable_dp_drift_basis) {
            std::array<std::array<double, kBasisDimDp>, kBasisDimDp> ata_dp{};
            std::array<std::array<double, kBasisDimDp>, 2> atb_dp{};
            for (std::size_t i = 0; i < n; ++i) {
                const auto& s = buf_[(buf_head_ + i) % kBufCap];
                const double tau = s.t - t_ref_;
                const double wt = std::exp(tau / 14.0);
                std::array<double, kBasisDim> phi7{};
                std::array<double, kBasisDim> dphi7{};
                eval_basis(tau, phi7, dphi7);
                std::array<double, kBasisDimDp> phi8{};
                std::array<double, kBasisDimDp> dphi8{};
                for (std::size_t j = 0; j < kBasisDim; ++j) {
                    phi8[j] = phi7[j];
                    dphi8[j] = dphi7[j];
                }
                phi8[7] = tau;
                dphi8[7] = 1.0;
                const double y_dx = s.pos[0] - anchor_xy_m[0];
                const double y_dy = s.pos[1] - anchor_xy_m[1];
                for (std::size_t r = 0; r < kBasisDimDp; ++r) {
                    const double wp = wt * phi8[r];
                    const double wv = wt * kVelWeight * dphi8[r];
                    atb_dp[0][r] += wp * y_dx + wv * s.vel[0];
                    atb_dp[1][r] += wp * y_dy + wv * s.vel[1];
                    for (std::size_t c = 0; c < kBasisDimDp; ++c) {
                        ata_dp[r][c] += wp * phi8[c] + wv * dphi8[c];
                    }
                }
            }
            for (std::size_t d = 0; d < kBasisDimDp; ++d) {
                const double reg = (d == 0) ? kRidgeDc : ((d == 7) ? 0.05 : kRidgeOsc);
                ata_dp[d][d] += reg;
            }
            bool ok_dp = true;
            for (std::size_t ch = 0; ch < 2; ++ch) {
                ok_dp = ok_dp && solve_small_linear<kBasisDimDp>(ata_dp, atb_dp[ch], theta_xy_dp_[ch]);
            }
            if (!ok_dp) {
                for (std::size_t ch = 0; ch < 2; ++ch) {
                    for (std::size_t j = 0; j < kBasisDim; ++j) theta_xy_dp_[ch][j] = theta_[ch][j];
                    theta_xy_dp_[ch][7] = 0.0;
                }
            }
        }
        if (use_v82_kinematic_xy) {
            std::array<std::array<double, 3>, 3> ata_k{};
            std::array<std::array<double, 3>, 2> atb_k{};
            int n_win_k = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const auto& s = buf_[(buf_head_ + i) % kBufCap];
                const double ts = s.t - t_ref_;
                if (ts < -6.05) continue;
                ++n_win_k;
                const double w = std::exp(ts / 3.5);
                const double wv = 2.0 * w;
                const std::array<double, 3> ap{1.0, ts, 0.5 * ts * ts};
                const std::array<double, 3> av{0.0, 1.0, ts};
                const double y_dx = s.pos[0] - anchor_xy_m[0];
                const double y_dy = s.pos[1] - anchor_xy_m[1];
                for (std::size_t r = 0; r < 3; ++r) {
                    const double wp = w * ap[r];
                    const double wvr = wv * av[r];
                    atb_k[0][r] += wp * y_dx + wvr * s.vel[0];
                    atb_k[1][r] += wp * y_dy + wvr * s.vel[1];
                    for (std::size_t c = 0; c < 3; ++c) {
                        ata_k[r][c] += wp * ap[c] + wvr * av[c];
                    }
                }
            }
            if (n_win_k >= 6) {
                ata_k[0][0] += 1e-6;
                ata_k[1][1] += 1e-4;
                ata_k[2][2] += 2e-2;
                bool ok_k = true;
                for (std::size_t ch = 0; ch < 2; ++ch) {
                    ok_k = ok_k && solve_small_linear<3>(ata_k, atb_k[ch], kin_xy_[ch]);
                    if (ok_k) {
                        kin_xy_[ch][2] = clamp_val(kin_xy_[ch][2], -0.15, 0.15);
                    }
                }
                kin_xy_valid_ = ok_k;
            } else {
                kin_xy_valid_ = false;
            }
        }
        fit_valid_ = ok;

        // 3. Compute causal in-sample fit residuals for uncertainty calibration
        if (ok) {
            double se_z = 0.0, se_vz = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const auto& s = buf_[(buf_head_ + i) % kBufCap];
                const double tau = s.t - t_ref_;
                std::array<double, kBasisDim> phi{};
                std::array<double, kBasisDim> dphi{};
                eval_basis(tau, phi, dphi);
                double zh = 0.0, vzh = 0.0;
                for (std::size_t j = 0; j < kBasisDim; ++j) {
                    zh += theta_[2][j] * phi[j];
                    vzh += theta_[2][j] * dphi[j];
                }
                const double ez = (s.pos[2] - deck_mean_z_m) - zh;
                const double evz = s.vel[2] - vzh;
                se_z += ez * ez;
                se_vz += evz * evz;
            }
            fit_rms_z_ = std::max(0.03, std::sqrt(se_z / static_cast<double>(n)));
            fit_rms_vz_ = std::max(0.03, std::sqrt(se_vz / static_cast<double>(n)));
        }
    }

    void refit_kin_om() noexcept {
        const std::size_t n = buf_count_;
        if (n < 6) {
            kin_om_valid_ = false;
            return;
        }
        t_ref_om_ = buf_[(buf_head_ + n - 1) % kBufCap].t;
        std::array<std::array<double, 3>, 3> ata_o{};
        std::array<std::array<double, 3>, 2> atb_o{};
        int n_win_o = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& s = buf_[(buf_head_ + i) % kBufCap];
            const double ts = s.t - t_ref_om_;
            if (ts < -2.45) continue;
            ++n_win_o;
            const double w = std::exp(ts / 1.2);
            const std::array<double, 3> ao{1.0, ts, 0.5 * ts * ts};
            for (std::size_t r = 0; r < 3; ++r) {
                const double wo = w * ao[r];
                atb_o[0][r] += wo * s.omega[0];
                atb_o[1][r] += wo * s.omega[1];
                for (std::size_t c = 0; c < 3; ++c) {
                    ata_o[r][c] += wo * ao[c];
                }
            }
        }
        if (n_win_o >= 6) {
            ata_o[0][0] += 1e-6;
            ata_o[1][1] += 1e-4;
            ata_o[2][2] += 1e-2;
            bool ok_o = true;
            for (std::size_t ch = 0; ch < 2; ++ch) {
                ok_o = ok_o && solve_small_linear<3>(ata_o, atb_o[ch], kin_om_[ch]);
                if (ok_o) {
                    kin_om_[ch][2] = clamp_val(kin_om_[ch][2], -0.12, 0.12);
                }
            }
            kin_om_valid_ = ok_o;
        } else {
            kin_om_valid_ = false;
        }
    }
};

}  // namespace dm100::fsw
