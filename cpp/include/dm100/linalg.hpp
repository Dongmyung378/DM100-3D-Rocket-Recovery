#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>

namespace dm100 {

inline constexpr double kPi = std::numbers::pi;
inline constexpr double kDegToRad = kPi / 180.0;
inline constexpr double kRadToDeg = 180.0 / kPi;
inline constexpr double kG0 = 9.80665;
inline constexpr double kRAir = 287.05287;
inline constexpr double kEarthRadiusM = 6'371'000.0;
inline constexpr double kOmegaEarth = 7.292115e-5;
inline constexpr double kSuttonGravesK = 1.7415e-4;

using Vec2 = std::array<double, 2>;
using Vec3 = std::array<double, 3>;
using Vec4 = std::array<double, 4>;
using Vec7 = std::array<double, 7>;
using Mat3 = std::array<double, 9>;  // Row-major 3x3

template <std::floating_point T>
[[nodiscard]] constexpr T clamp_val(T x, T lo, T hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

[[nodiscard]] constexpr double smoothstep(double u) noexcept {
    if (u <= 0.0) return 0.0;
    if (u >= 1.0) return 1.0;
    return u * u * (3.0 - 2.0 * u);
}

[[nodiscard]] constexpr Vec3 v3_add(const Vec3& a, const Vec3& b) noexcept {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

[[nodiscard]] constexpr Vec3 v3_sub(const Vec3& a, const Vec3& b) noexcept {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

[[nodiscard]] constexpr Vec3 v3_scale(const Vec3& a, double s) noexcept {
    return {a[0] * s, a[1] * s, a[2] * s};
}

[[nodiscard]] constexpr double v3_dot(const Vec3& a, const Vec3& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

[[nodiscard]] constexpr Vec3 v3_cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

[[nodiscard]] inline double v3_norm(const Vec3& a) noexcept {
    return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

[[nodiscard]] constexpr Vec3 m3_mul_v3(const Mat3& m, const Vec3& v) noexcept {
    return {
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    };
}

[[nodiscard]] constexpr Vec3 m3_tmul_v3(const Mat3& m, const Vec3& v) noexcept {
    return {
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    };
}

[[nodiscard]] constexpr Mat3 m3_mul(const Mat3& a, const Mat3& b) noexcept {
    Mat3 out{};
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            out[3 * i + j] =
                a[3 * i + 0] * b[0 + j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
        }
    }
    return out;
}

/// Exact 3x3 linear solve A*x = b via partial-pivoting Gaussian elimination (scale-invariant).
[[nodiscard]] inline bool solve_3x3(const Mat3& A_in, const Vec3& b_in, Vec3& x_out) noexcept {
    double scale = 0.0;
    for (double v : A_in) {
        if (!std::isfinite(v)) return false;
        scale = std::max(scale, std::abs(v));
    }
    if (scale == 0.0) return false;
    const double piv_tol = 1e-30 * scale;

    double a[3][4] = {
        {A_in[0], A_in[1], A_in[2], b_in[0]},
        {A_in[3], A_in[4], A_in[5], b_in[1]},
        {A_in[6], A_in[7], A_in[8], b_in[2]},
    };
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double max_abs = std::abs(a[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            if (double v = std::abs(a[r][col]); v > max_abs) {
                max_abs = v;
                piv = r;
            }
        }
        if (max_abs <= piv_tol || !std::isfinite(max_abs)) {
            return false;
        }
        if (piv != col) {
            for (int c = col; c < 4; ++c) {
                std::swap(a[col][c], a[piv][c]);
            }
        }
        const double inv_diag = 1.0 / a[col][col];
        for (int r = col + 1; r < 3; ++r) {
            const double fac = a[r][col] * inv_diag;
            for (int c = col + 1; c < 4; ++c) {
                a[r][c] -= fac * a[col][c];
            }
        }
    }
    for (int r = 2; r >= 0; --r) {
        double sum = a[r][3];
        for (int c = r + 1; c < 3; ++c) {
            sum -= a[r][c] * x_out[static_cast<std::size_t>(c)];
        }
        x_out[static_cast<std::size_t>(r)] = sum / a[r][r];
    }
    return std::isfinite(x_out[0]) && std::isfinite(x_out[1]) && std::isfinite(x_out[2]);
}

/// Exact 3x3 matrix inverse via adjugate/determinant (scale-invariant).
[[nodiscard]] inline bool invert_3x3(const Mat3& m, Mat3& inv_out) noexcept {
    double scale = 0.0;
    for (double v : m) {
        if (!std::isfinite(v)) return false;
        scale = std::max(scale, std::abs(v));
    }
    if (scale == 0.0) return false;
    const double c00 = m[4] * m[8] - m[5] * m[7];
    const double c01 = m[5] * m[6] - m[3] * m[8];
    const double c02 = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (std::abs(det) <= 1e-30 * scale * scale * scale || !std::isfinite(det)) {
        return false;
    }
    const double inv_d = 1.0 / det;
    inv_out[0] = c00 * inv_d;
    inv_out[1] = (m[2] * m[7] - m[1] * m[8]) * inv_d;
    inv_out[2] = (m[1] * m[5] - m[2] * m[4]) * inv_d;
    inv_out[3] = c01 * inv_d;
    inv_out[4] = (m[0] * m[8] - m[2] * m[6]) * inv_d;
    inv_out[5] = (m[2] * m[3] - m[0] * m[5]) * inv_d;
    inv_out[6] = c02 * inv_d;
    inv_out[7] = (m[1] * m[6] - m[0] * m[7]) * inv_d;
    inv_out[8] = (m[0] * m[4] - m[1] * m[3]) * inv_d;
    return true;
}

/// Fixed-size stack-allocated dense matrix for 15x15 MEKF covariance algebra (zero heap alloc).
template <std::size_t R, std::size_t C>
struct Mat {
    std::array<double, R * C> data{};

    [[nodiscard]] constexpr double& operator()(std::size_t r, std::size_t c) noexcept {
        return data[r * C + c];
    }
    [[nodiscard]] constexpr double operator()(std::size_t r, std::size_t c) const noexcept {
        return data[r * C + c];
    }
    static constexpr Mat<R, R> identity() noexcept
        requires(R == C)
    {
        Mat<R, R> m{};
        for (std::size_t i = 0; i < R; ++i) {
            m(i, i) = 1.0;
        }
        return m;
    }
};

// Convenience math operators & aliases shared across dm100::abi / dm100::fsw / dm100::plant
[[nodiscard]] constexpr double deg2rad(double deg) noexcept { return deg * kDegToRad; }
[[nodiscard]] constexpr double rad2deg(double rad) noexcept { return rad * kRadToDeg; }
[[nodiscard]] inline double norm3(const Vec3& v) noexcept { return v3_norm(v); }
[[nodiscard]] constexpr Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
    return v3_cross(a, b);
}
[[nodiscard]] constexpr Vec3 mat3_vec(const Mat3& m, const Vec3& v) noexcept {
    return m3_mul_v3(m, v);
}
[[nodiscard]] constexpr Vec3 mat3_t_vec(const Mat3& m, const Vec3& v) noexcept {
    return m3_tmul_v3(m, v);
}

[[nodiscard]] constexpr Vec3 operator+(const Vec3& a, const Vec3& b) noexcept {
    return v3_add(a, b);
}
[[nodiscard]] constexpr Vec3 operator-(const Vec3& a, const Vec3& b) noexcept {
    return v3_sub(a, b);
}
[[nodiscard]] constexpr Vec3 operator*(const Vec3& a, double s) noexcept { return v3_scale(a, s); }
[[nodiscard]] constexpr Vec3 operator*(double s, const Vec3& a) noexcept { return v3_scale(a, s); }
[[nodiscard]] constexpr Vec4 operator+(const Vec4& a, const Vec4& b) noexcept {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]};
}
[[nodiscard]] constexpr Vec4 operator-(const Vec4& a, const Vec4& b) noexcept {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]};
}

}  // namespace dm100
