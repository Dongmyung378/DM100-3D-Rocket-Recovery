#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "dm100/coords.hpp"
#include "dm100/earth_wgs84.hpp"
#include "dm100/forces_3d.hpp"
#include "dm100/linalg.hpp"

namespace dm100::gnc {

using Mat15 = Mat<15, 15>;

[[nodiscard]] inline Mat3 skew3(const Vec3& v) noexcept {
    return {0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0};
}

/// Invert small M x M matrix (M <= 9) via scale-invariant Gauss-Jordan with partial pivoting.
[[nodiscard]] inline bool invert_small_mxm(const double* A, int m, double* inv_out) noexcept {
    double scale = 0.0;
    double aug[9][18]{};
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < m; ++c) {
            const double val = A[r * m + c];
            if (!std::isfinite(val)) return false;
            scale = std::max(scale, std::abs(val));
            aug[r][c] = val;
            aug[r][m + c] = (r == c) ? 1.0 : 0.0;
        }
    }
    if (scale == 0.0) return false;
    const double piv_tol = 1e-30 * scale;
    for (int col = 0; col < m; ++col) {
        int piv = col;
        double max_abs = std::abs(aug[col][col]);
        for (int r = col + 1; r < m; ++r) {
            if (double v = std::abs(aug[r][col]); v > max_abs) {
                max_abs = v;
                piv = r;
            }
        }
        if (max_abs <= piv_tol || !std::isfinite(max_abs)) {
            return false;
        }
        if (piv != col) {
            for (int c = 0; c < 2 * m; ++c) {
                std::swap(aug[col][c], aug[piv][c]);
            }
        }
        const double inv_d = 1.0 / aug[col][col];
        for (int c = 0; c < 2 * m; ++c) {
            aug[col][c] *= inv_d;
        }
        for (int r = 0; r < m; ++r) {
            if (r == col) continue;
            const double fac = aug[r][col];
            if (fac == 0.0) continue;
            for (int c = col; c < 2 * m; ++c) {
                aug[r][c] -= fac * aug[col][c];
            }
        }
    }
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < m; ++c) {
            inv_out[r * m + c] = aug[r][m + c];
        }
    }
    return true;
}

/// Compute P_out = 0.5 * (F * P * F^T + Q_diag + transpose) on stack.
inline void propagate_cov_15x15(
    const Mat15& F, const Mat15& P_in, const std::array<double, 15>& q_diag, Mat15& P_out
) noexcept {
    // FP = F * P_in
    Mat15 FP{};
    for (std::size_t i = 0; i < 15; ++i) {
        for (std::size_t k = 0; k < 15; ++k) {
            const double f_ik = F(i, k);
            if (f_ik == 0.0) continue;
            for (std::size_t j = 0; j < 15; ++j) {
                FP(i, j) += f_ik * P_in(k, j);
            }
        }
    }
    // P_tmp = FP * F^T + Q_diag
    Mat15 P_tmp{};
    for (std::size_t i = 0; i < 15; ++i) {
        for (std::size_t j = 0; j < 15; ++j) {
            double s = (i == j) ? q_diag[i] : 0.0;
            for (std::size_t k = 0; k < 15; ++k) {
                const double f_jk = F(j, k);
                if (f_jk != 0.0) {
                    s += FP(i, k) * f_jk;
                }
            }
            P_tmp(i, j) = s;
        }
    }
    for (std::size_t i = 0; i < 15; ++i) {
        for (std::size_t j = 0; j < 15; ++j) {
            P_out(i, j) = 0.5 * (P_tmp(i, j) + P_tmp(j, i));
        }
    }
}

struct MekfStrapdownPropOut {
    Vec3 p;
    Vec3 v;
    Vec4 q;
    Mat15 P;
};

[[nodiscard]] inline MekfStrapdownPropOut mekf_strapdown_propagate(
    const Vec3& p_in,
    const Vec3& v_in,
    const Vec4& q_in,
    const Vec3& b_a,
    const Vec3& b_g,
    const Mat15& P_in,
    const Vec3& om_meas,
    const Vec3& a_meas,
    double dt,
    double lat_deg,
    bool coriolis_enabled,
    bool planar_coriolis_only,
    bool use_wgs84,
    bool on_pad_upper,
    bool gps_valid,
    double gyro_noise_deg_s,
    bool decouple_roll_accel = false,
    bool use_v65_rk2 = false
) {
    const Vec3 om_corr = v3_sub(om_meas, b_g);
    const Mat3 r_wb = coords::quat_to_rotmat(q_in);
    const Vec3 a_b_corr = v3_sub(a_meas, b_a);

    auto eval_world_accel = [&](double z_eval, const Vec3& v_eval, const Mat3& r_eval) noexcept
        -> Vec3 {
        if (on_pad_upper) return {0.0, 0.0, 0.0};
        double g_loc = 0.0;
        Vec3 a_cor{};
        if (use_wgs84) {
            g_loc = earth::wgs84_normal_gravity(lat_deg, z_eval);
            a_cor = earth::wgs84_coriolis_and_transport_enu(
                z_eval, v_eval, lat_deg, coriolis_enabled, planar_coriolis_only
            );
        } else {
            g_loc = earth::fast_gravity(z_eval);
            a_cor = forces::compute_coriolis_and_centrifugal_3d(
                z_eval, v_eval, lat_deg, coriolis_enabled, planar_coriolis_only
            );
        }
        const Vec3 aw_spec = m3_mul_v3(r_eval, a_b_corr);
        return {aw_spec[0] + a_cor[0], aw_spec[1] + a_cor[1], aw_spec[2] + a_cor[2] - g_loc};
    };

    const Vec3 a_w = eval_world_accel(p_in[2], v_in, r_wb);
    Vec3 p_out{};
    Vec3 v_out{};
    Mat3 r_wb_jac = r_wb;
    if (use_v65_rk2 && (!on_pad_upper)) {
        // L8.3: RK2 midpoint coning/sculling strapdown propagation
        const double half = 0.5 * dt;
        const Vec4 dq_half = coords::axis_angle_to_quat_wxyz(om_corr, v3_norm(om_corr) * half);
        const Vec4 q_mid =
            coords::normalize_quat_wxyz(coords::quat_multiply_wxyz(q_in, dq_half), true);
        r_wb_jac = coords::quat_to_rotmat(q_mid);
        const Vec3 v_mid{
            v_in[0] + a_w[0] * half,
            v_in[1] + a_w[1] * half,
            v_in[2] + a_w[2] * half,
        };
        const double z_mid = p_in[2] + v_in[2] * half;
        const Vec3 a_w_mid = eval_world_accel(z_mid, v_mid, r_wb_jac);
        p_out = {
            p_in[0] + v_mid[0] * dt,
            p_in[1] + v_mid[1] * dt,
            p_in[2] + v_mid[2] * dt,
        };
        v_out = {
            v_in[0] + a_w_mid[0] * dt,
            v_in[1] + a_w_mid[1] * dt,
            v_in[2] + a_w_mid[2] * dt,
        };
    } else {
        p_out = {
            p_in[0] + v_in[0] * dt + 0.5 * a_w[0] * dt * dt,
            p_in[1] + v_in[1] * dt + 0.5 * a_w[1] * dt * dt,
            p_in[2] + v_in[2] * dt + 0.5 * a_w[2] * dt * dt,
        };
        v_out = {
            v_in[0] + a_w[0] * dt,
            v_in[1] + a_w[1] * dt,
            v_in[2] + a_w[2] * dt,
        };
    }
    const Vec4 dq = coords::axis_angle_to_quat_wxyz(om_corr, v3_norm(om_corr) * dt);
    const Vec4 q_out = coords::normalize_quat_wxyz(coords::quat_multiply_wxyz(q_in, dq), true);

    Mat15 F = Mat15::identity();
    F(0, 3) = dt;
    F(1, 4) = dt;
    F(2, 5) = dt;
    const double a_mag = v3_norm(a_b_corr);
    if (!on_pad_upper) {
        if (use_v65_rk2 && coriolis_enabled) {
            // Exact ENU Coriolis velocity Jacobian block d(-2 Omega x v)/dv
            const double lat_r = lat_deg * kDegToRad;
            const double om_y = kOmegaEarth * std::cos(lat_r);
            const double om_z = planar_coriolis_only ? 0.0 : (kOmegaEarth * std::sin(lat_r));
            F(3, 4) += 2.0 * om_z * dt;
            F(3, 5) -= 2.0 * om_y * dt;
            F(4, 3) -= 2.0 * om_z * dt;
            F(5, 3) += 2.0 * om_y * dt;
        }
        if (a_mag >= 1.5) {
            const Mat3 sk_a = skew3(a_b_corr);
            const Mat3 r_sk = m3_mul(r_wb_jac, sk_a);
            // Decouple body-Z roll (col 2) from lateral flex/slosh accel in axisymmetric launch
            // vehicles so GPS velocity noise never injects spurious roll drift via P[3:6, 8].
            const std::size_t n_att_cols = decouple_roll_accel ? 2 : 3;
            for (std::size_t r = 0; r < 3; ++r) {
                for (std::size_t c = 0; c < n_att_cols; ++c) {
                    F(3 + r, 6 + c) = -r_sk[r * 3 + c] * dt;
                }
            }
        }
        for (std::size_t r = 0; r < 3; ++r) {
            for (std::size_t c = 0; c < 3; ++c) {
                F(3 + r, 9 + c) = -r_wb_jac[r * 3 + c] * dt;
            }
        }
    }
    const Mat3 sk_om = skew3(om_corr);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            F(6 + r, 6 + c) = ((r == c) ? 1.0 : 0.0) - sk_om[r * 3 + c] * dt;
        }
    }
    F(6, 12) = -dt;
    F(7, 13) = -dt;
    F(8, 14) = -dt;

    const double q_v = gps_valid ? ((0.04 * 0.04 + (0.0005 * a_mag) * (0.0005 * a_mag)) * dt)
                                 : ((0.08 * 0.08 + (0.0012 * a_mag) * (0.0012 * a_mag)) * dt);
    const double gn = std::max(gyro_noise_deg_s * kDegToRad, 0.015 * kDegToRad);
    const double q_g = gn * gn * dt;
    const std::array<double, 15> q_diag = {
        1e-5 * dt, 1e-5 * dt, 1e-5 * dt,
        q_v,       q_v,       q_v,
        q_g,       q_g,       q_g,
        2e-5 * dt, 2e-5 * dt, 2e-5 * dt,
        2e-9 * dt, 2e-9 * dt, 2e-9 * dt,
    };

    Mat15 P_out{};
    propagate_cov_15x15(F, P_in, q_diag, P_out);
    return {p_out, v_out, q_out, P_out};
}

/// Legacy v1 MEKF covariance propagation F * P * F^T + Q (zero symmetrization matching v1).
[[nodiscard]] inline Mat15 mekf_v1_propagate_cov(
    const Mat15& P_in, const Vec3& om_corr, double dt
) noexcept {
    Mat15 F = Mat15::identity();
    F(0, 3) = dt;
    F(1, 4) = dt;
    F(2, 5) = dt;
    F(3, 9) = dt;
    F(4, 10) = dt;
    F(5, 11) = dt;
    const Mat3 sk_om = skew3(om_corr);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            F(6 + r, 6 + c) = ((r == c) ? 1.0 : 0.0) - sk_om[r * 3 + c] * dt;
        }
    }
    F(6, 12) = -dt;
    F(7, 13) = -dt;
    F(8, 14) = -dt;
    const std::array<double, 15> q_diag = {
        1e-4 * dt, 1e-4 * dt, 1e-4 * dt,
        0.25 * dt, 0.25 * dt, 0.25 * dt,
        2e-5 * dt, 2e-5 * dt, 2e-5 * dt,
        0.8 * dt,  0.8 * dt,  0.8 * dt,
        1e-6 * dt, 1e-6 * dt, 1e-6 * dt,
    };
    Mat15 P_out{};
    propagate_cov_15x15(F, P_in, q_diag, P_out);
    return P_out;
}

struct MekfJosephOut {
    Vec3 p;
    Vec3 v;
    Vec4 q;
    Vec3 b_a;
    Vec3 b_g;
    Mat15 P;
    double nis{0.0};
    bool rejected{false};
};

/// Exact Joseph-stabilized MEKF update for measurement dimension m in [1..9].
[[nodiscard]] inline MekfJosephOut mekf_joseph_update(
    const Vec3& p_in,
    const Vec3& v_in,
    const Vec4& q_in,
    const Vec3& b_a_in,
    const Vec3& b_g_in,
    const Mat15& P_in,
    const double* H,  // m x 15 row-major
    const double* R,  // m x m row-major
    const double* y,  // m
    int m,
    double gain_scale,
    double ba_clip,
    bool mask_roll_schmidt = false,
    double chi2_gate = 0.0
) {
    // PHt (15 x m) = P * H^T
    double PHt[15 * 9]{};
    for (int i = 0; i < 15; ++i) {
        for (int j = 0; j < m; ++j) {
            double s = 0.0;
            for (int k = 0; k < 15; ++k) {
                const double h_jk = H[j * 15 + k];
                if (h_jk != 0.0) {
                    s += P_in(static_cast<std::size_t>(i), static_cast<std::size_t>(k)) * h_jk;
                }
            }
            PHt[i * m + j] = s;
        }
    }

    // S (m x m) = H * PHt + R
    double S[9 * 9]{};
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            double s = R[i * m + j];
            for (int k = 0; k < 15; ++k) {
                const double h_ik = H[i * 15 + k];
                if (h_ik != 0.0) {
                    s += h_ik * PHt[k * m + j];
                }
            }
            S[i * m + j] = s;
        }
    }

    double S_inv[9 * 9]{};
    if (!invert_small_mxm(S, m, S_inv)) {
        return {p_in, v_in, q_in, b_a_in, b_g_in, P_in, 0.0, true};
    }

    // L8.3: Mahalanobis Normalized Innovation Squared (NIS = y^T S^-1 y) + chi^2 outlier gating
    double nis = 0.0;
    for (int i = 0; i < m; ++i) {
        double tmp = 0.0;
        for (int j = 0; j < m; ++j) {
            tmp += S_inv[i * m + j] * y[j];
        }
        nis += y[i] * tmp;
    }
    double eff_gain = gain_scale;
    if (chi2_gate > 0.0 && nis > chi2_gate) {
        if (nis > 4.0 * chi2_gate) {
            return {p_in, v_in, q_in, b_a_in, b_g_in, P_in, nis, true};
        }
        eff_gain *= std::sqrt(chi2_gate / std::max(nis, 1e-12));
    }

    // K (15 x m) = eff_gain * PHt * S_inv
    double K[15 * 9]{};
    for (int i = 0; i < 15; ++i) {
        // L8.3: Strictly PSD Schmidt-Kalman roll axis gain mask (zero rows 8 & 14 of K inside
        // Joseph form so P stays mathematically PSD without hard off-diagonal P zeroing!)
        if (mask_roll_schmidt && (i == 8 || i == 14)) {
            continue;
        }
        for (int j = 0; j < m; ++j) {
            double s = 0.0;
            for (int k = 0; k < m; ++k) {
                s += PHt[i * m + k] * S_inv[k * m + j];
            }
            K[i * m + j] = eff_gain * s;
        }
    }

    // dx (15) = K * y
    double dx[15]{};
    for (int i = 0; i < 15; ++i) {
        double s = 0.0;
        for (int j = 0; j < m; ++j) {
            s += K[i * m + j] * y[j];
        }
        dx[i] = s;
    }

    const Vec3 p_out{p_in[0] + dx[0], p_in[1] + dx[1], p_in[2] + dx[2]};
    const Vec3 v_out{v_in[0] + dx[3], v_in[1] + dx[4], v_in[2] + dx[5]};
    const Vec3 dth{dx[6], dx[7], dx[8]};
    const Vec4 dq = coords::axis_angle_to_quat_wxyz(dth, v3_norm(dth));
    const Vec4 q_out = coords::normalize_quat_wxyz(coords::quat_multiply_wxyz(q_in, dq), true);
    const double bg_lim = 0.5 * kDegToRad;
    const Vec3 b_a_out{
        clamp_val(b_a_in[0] + dx[9], -ba_clip, ba_clip),
        clamp_val(b_a_in[1] + dx[10], -ba_clip, ba_clip),
        clamp_val(b_a_in[2] + dx[11], -ba_clip, ba_clip),
    };
    const Vec3 b_g_out{
        clamp_val(b_g_in[0] + dx[12], -bg_lim, bg_lim),
        clamp_val(b_g_in[1] + dx[13], -bg_lim, bg_lim),
        clamp_val(b_g_in[2] + dx[14], -bg_lim, bg_lim),
    };

    // I_KH = I_15 - K * H
    Mat15 I_KH = Mat15::identity();
    for (int i = 0; i < 15; ++i) {
        for (int j = 0; j < 15; ++j) {
            double s = 0.0;
            for (int k = 0; k < m; ++k) {
                const double h_kj = H[k * 15 + j];
                if (h_kj != 0.0) {
                    s += K[i * m + k] * h_kj;
                }
            }
            I_KH(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) -= s;
        }
    }

    // KR (15 x m) = K * R
    double KR[15 * 9]{};
    for (int i = 0; i < 15; ++i) {
        for (int j = 0; j < m; ++j) {
            double s = 0.0;
            for (int k = 0; k < m; ++k) {
                const double r_kj = R[k * m + j];
                if (r_kj != 0.0) {
                    s += K[i * m + k] * r_kj;
                }
            }
            KR[i * m + j] = s;
        }
    }

    // A = I_KH * P_in
    Mat15 A{};
    for (std::size_t i = 0; i < 15; ++i) {
        for (std::size_t k = 0; k < 15; ++k) {
            const double ikh = I_KH(i, k);
            if (ikh == 0.0) continue;
            for (std::size_t j = 0; j < 15; ++j) {
                A(i, j) += ikh * P_in(k, j);
            }
        }
    }

    // P_tmp = A * I_KH^T + KR * K^T
    Mat15 P_tmp{};
    for (int i = 0; i < 15; ++i) {
        for (int j = 0; j < 15; ++j) {
            double s = 0.0;
            for (int k = 0; k < 15; ++k) {
                s += A(static_cast<std::size_t>(i), static_cast<std::size_t>(k)) *
                     I_KH(static_cast<std::size_t>(j), static_cast<std::size_t>(k));
            }
            for (int k = 0; k < m; ++k) {
                s += KR[i * m + k] * K[j * m + k];
            }
            P_tmp(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) = s;
        }
    }

    Mat15 P_out{};
    for (std::size_t i = 0; i < 15; ++i) {
        for (std::size_t j = 0; j < 15; ++j) {
            P_out(i, j) = 0.5 * (P_tmp(i, j) + P_tmp(j, i));
        }
    }
    return {p_out, v_out, q_out, b_a_out, b_g_out, P_out, nis, false};
}

}  // namespace dm100::gnc
