#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "dm100/linalg.hpp"

namespace dm100::gnc {

[[nodiscard]] inline bool solve_small_sys(const double* A, const double* b, int n, double* x) noexcept {
    if (n == 1) {
        if (A[0] == 0.0 || !std::isfinite(A[0])) return false;
        x[0] = b[0] / A[0];
        return std::isfinite(x[0]);
    }
    if (n == 2) {
        // Scale-invariant 2x2 partial-pivoting Gaussian elimination (matches LAPACK dgesv)
        double a00 = A[0], a01 = A[1], b0 = b[0];
        double a10 = A[2], a11 = A[3], b1 = b[1];
        const double scale = std::max({std::abs(a00), std::abs(a01), std::abs(a10), std::abs(a11)});
        if (scale == 0.0 || !std::isfinite(scale)) return false;
        if (std::abs(a10) > std::abs(a00)) {
            std::swap(a00, a10);
            std::swap(a01, a11);
            std::swap(b0, b1);
        }
        if (std::abs(a00) <= 1e-30 * scale) return false;
        const double fac = a10 / a00;
        const double u11 = a11 - fac * a01;
        if (std::abs(u11) <= 1e-30 * scale || !std::isfinite(u11)) return false;
        x[1] = (b1 - fac * b0) / u11;
        x[0] = (b0 - a01 * x[1]) / a00;
        return std::isfinite(x[0]) && std::isfinite(x[1]);
    }
    if (n == 3) {
        const Mat3 M{A[0], A[1], A[2], A[3], A[4], A[5], A[6], A[7], A[8]};
        const Vec3 rhs{b[0], b[1], b[2]};
        Vec3 sol{};
        if (!solve_3x3(M, rhs, sol)) return false;
        x[0] = sol[0];
        x[1] = sol[1];
        x[2] = sol[2];
        return true;
    }
    if (n == 4) {
        double M[4][5]{};
        double scale = 0.0;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                M[r][c] = A[r * 4 + c];
                const double av = std::abs(M[r][c]);
                if (av > scale) scale = av;
            }
            M[r][4] = b[r];
        }
        if (scale <= 0.0 || !std::isfinite(scale)) return false;
        for (int col = 0; col < 4; ++col) {
            int piv = col;
            double best = std::abs(M[col][col]);
            for (int r = col + 1; r < 4; ++r) {
                const double av = std::abs(M[r][col]);
                if (av > best) {
                    best = av;
                    piv = r;
                }
            }
            if (best <= 1e-24 * scale || !std::isfinite(best)) return false;
            if (piv != col) {
                for (int c = col; c < 5; ++c) std::swap(M[col][c], M[piv][c]);
            }
            const double inv_p = 1.0 / M[col][col];
            for (int r = col + 1; r < 4; ++r) {
                const double fac = M[r][col] * inv_p;
                for (int c = col + 1; c < 5; ++c) {
                    M[r][c] -= fac * M[col][c];
                }
            }
        }
        for (int r = 3; r >= 0; --r) {
            double s = M[r][4];
            for (int c = r + 1; c < 4; ++c) s -= M[r][c] * x[c];
            x[r] = s / M[r][r];
            if (!std::isfinite(x[r])) return false;
        }
        return true;
    }
    return false;
}

/// Exact global min of 0.5*u^T H u - g^T u s.t. lo <= u <= hi for m in {1, 2, 3, 4}.
[[nodiscard]] inline std::vector<double> solve_small_box_qp(
    const double* H, const double* g, const double* lo, const double* hi, int m
) {
    if (m <= 0 || m > 4) return {};
    auto eval_obj = [&](const double* u) noexcept -> double {
        double quad = 0.0;
        double lin = 0.0;
        for (int i = 0; i < m; ++i) {
            double hu = 0.0;
            for (int j = 0; j < m; ++j) hu += H[i * m + j] * u[j];
            quad += u[i] * hu;
            lin += g[i] * u[i];
        }
        return 0.5 * quad - lin;
    };

    double u_unc[4]{};
    if (solve_small_sys(H, g, m, u_unc)) {
        bool ok = true;
        for (int i = 0; i < m; ++i) {
            if (u_unc[i] < lo[i] - 1e-12 || u_unc[i] > hi[i] + 1e-12) {
                ok = false;
                break;
            }
        }
        if (ok) {
            std::vector<double> out(static_cast<std::size_t>(m));
            for (int i = 0; i < m; ++i) out[static_cast<std::size_t>(i)] = clamp_val(u_unc[i], lo[i], hi[i]);
            return out;
        }
    }

    double best_u[4]{};
    for (int i = 0; i < m; ++i) best_u[i] = clamp_val(0.0, lo[i], hi[i]);
    double best_obj = eval_obj(best_u);

    int n_states = 1;
    for (int k = 0; k < m; ++k) n_states *= 3;

    for (int code = 0; code < n_states; ++code) {
        int c = code;
        double u_cand[4]{};
        int free_i[4]{};
        int fixed_i[4]{};
        int nf = 0, nx = 0;
        for (int k = 0; k < m; ++k) {
            const int st = c % 3;
            c /= 3;
            if (st == 0) {
                free_i[nf++] = k;
            } else if (st == 1) {
                u_cand[k] = lo[k];
                fixed_i[nx++] = k;
            } else {
                u_cand[k] = hi[k];
                fixed_i[nx++] = k;
            }
        }
        if (nf > 0) {
            double h_ff[16]{};
            double rhs[4]{};
            for (int r = 0; r < nf; ++r) {
                const int ri = free_i[r];
                double val = g[ri];
                for (int j = 0; j < nx; ++j) {
                    const int fj = fixed_i[j];
                    val -= H[ri * m + fj] * u_cand[fj];
                }
                rhs[r] = val;
                for (int col = 0; col < nf; ++col) {
                    h_ff[r * nf + col] = H[ri * m + free_i[col]];
                }
            }
            double u_ff[4]{};
            if (!solve_small_sys(h_ff, rhs, nf, u_ff)) continue;
            bool feas = true;
            for (int r = 0; r < nf; ++r) {
                const int ri = free_i[r];
                if (u_ff[r] < lo[ri] - 1e-10 || u_ff[r] > hi[ri] + 1e-10) {
                    feas = false;
                    break;
                }
                u_cand[ri] = clamp_val(u_ff[r], lo[ri], hi[ri]);
            }
            if (!feas) continue;
        }
        const double obj = eval_obj(u_cand);
        if (obj < best_obj) {
            best_obj = obj;
            for (int i = 0; i < m; ++i) best_u[i] = u_cand[i];
        }
    }

    std::vector<double> out(static_cast<std::size_t>(m));
    for (int i = 0; i < m; ++i) out[static_cast<std::size_t>(i)] = best_u[i];
    return out;
}

}  // namespace dm100::gnc
