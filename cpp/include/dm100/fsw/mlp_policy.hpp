#pragma once

/// Pure C++20 zero-dependency IEEE-754 float64 MLP policy inference for DM100 3D v3.0.0.
///
/// Architectural invariants:
///   - ZERO dependency on PyTorch, MuJoCo, or any dm100/plant/* header (SIL-isolated).
///   - ZERO heap allocations inside `forward()` (stack-allocated activation buffers).
///   - Exact IEEE-754 float64 parity (< 1e-13) with NumPy / PyTorch float64 reference.
///   - Strictly causal 24-dimensional terminal observation vector built solely from
///     `EstimatedState3DCpp`, `WavePredictor`, and `FdirStatus3DCpp`.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "dm100/linalg.hpp"

namespace dm100::fsw {

inline constexpr std::size_t kRlObsDim = 24;
inline constexpr std::size_t kRlActDim = 3;
inline constexpr std::size_t kRlMaxHidden = 128;

/// Causal terminal RL observation builder (bit-identical between C++20 FSW and Python RL env).
[[nodiscard]] inline std::array<double, kRlObsDim> build_terminal_rl_obs(
    const Vec2& p_rel_xy,
    double h_vref,
    const Vec2& v_rel_xy,
    double vz_rel,
    double tilt_x_rad,
    double tilt_y_rad,
    const Vec3& omega_body_rad_s,
    double main_propellant_kg,
    double twr_margin,
    const Vec3& a_dist_est_enu,
    const Vec3& deck_normal_enu,
    double deck_vz_m_s,
    const Vec3& deck_omega_world_rad_s,
    bool asds_mode_active,
    bool vertical_body,
    bool gps_blackout,
    bool fdir_fault_active
) noexcept {
    std::array<double, kRlObsDim> obs{};
    obs[0] = clamp_val(p_rel_xy[0] / 100.0, -10.0, 10.0);
    obs[1] = clamp_val(p_rel_xy[1] / 100.0, -10.0, 10.0);
    obs[2] = clamp_val(h_vref / 1'000.0, -0.5, 5.0);
    obs[3] = clamp_val(v_rel_xy[0] / 30.0, -10.0, 10.0);
    obs[4] = clamp_val(v_rel_xy[1] / 30.0, -10.0, 10.0);
    obs[5] = clamp_val(vz_rel / 150.0, -5.0, 2.0);
    obs[6] = clamp_val(tilt_x_rad / 0.30, -5.0, 5.0);
    obs[7] = clamp_val(tilt_y_rad / 0.30, -5.0, 5.0);
    obs[8] = clamp_val(omega_body_rad_s[0] / 0.30, -5.0, 5.0);
    obs[9] = clamp_val(omega_body_rad_s[1] / 0.30, -5.0, 5.0);
    obs[10] = clamp_val(omega_body_rad_s[2] / 0.30, -5.0, 5.0);
    obs[11] = clamp_val(main_propellant_kg / 8'000.0, 0.0, 4.0);
    obs[12] = clamp_val(twr_margin, -1.0, 5.0);
    obs[13] = clamp_val(a_dist_est_enu[0] / 3.0, -5.0, 5.0);
    obs[14] = clamp_val(a_dist_est_enu[1] / 3.0, -5.0, 5.0);
    obs[15] = clamp_val(a_dist_est_enu[2] / 3.0, -5.0, 5.0);
    obs[16] = asds_mode_active ? clamp_val(deck_normal_enu[0] / 0.10, -5.0, 5.0) : 0.0;
    obs[17] = asds_mode_active ? clamp_val(deck_normal_enu[1] / 0.10, -5.0, 5.0) : 0.0;
    obs[18] = asds_mode_active ? clamp_val(deck_vz_m_s / 1.5, -5.0, 5.0) : 0.0;
    obs[19] = asds_mode_active ? clamp_val(deck_omega_world_rad_s[0] / 0.08, -5.0, 5.0) : 0.0;
    obs[20] = asds_mode_active ? clamp_val(deck_omega_world_rad_s[1] / 0.08, -5.0, 5.0) : 0.0;
    obs[21] = asds_mode_active ? 1.0 : 0.0;
    obs[22] = vertical_body ? 1.0 : 0.0;
    obs[23] = (gps_blackout ? 0.5 : 0.0) + (fdir_fault_active ? 0.5 : 0.0);
    return obs;
}

/// Immutable float64 weight pack for a 2-hidden-layer tanh MLP (`obs -> h1 -> h2 -> act`).
struct MlpPolicyWeightsCpp {
    std::size_t obs_dim{kRlObsDim};
    std::size_t hidden1{64};
    std::size_t hidden2{64};
    std::size_t act_dim{kRlActDim};
    std::vector<double> obs_mean{};  // [obs_dim]
    std::vector<double> obs_std{};   // [obs_dim]
    std::vector<double> w1{};        // [hidden1 * obs_dim] row-major
    std::vector<double> b1{};        // [hidden1]
    std::vector<double> w2{};        // [hidden2 * hidden1] row-major
    std::vector<double> b2{};        // [hidden2]
    std::vector<double> w3{};        // [act_dim * hidden2] row-major
    std::vector<double> b3{};        // [act_dim]

    [[nodiscard]] bool is_valid() const noexcept {
        if (obs_dim == 0 || obs_dim > kRlObsDim) return false;
        if (act_dim == 0 || act_dim > kRlActDim) return false;
        if (hidden1 == 0 || hidden1 > kRlMaxHidden) return false;
        if (hidden2 == 0 || hidden2 > kRlMaxHidden) return false;
        if (obs_mean.size() != obs_dim || obs_std.size() != obs_dim) return false;
        if (w1.size() != hidden1 * obs_dim || b1.size() != hidden1) return false;
        if (w2.size() != hidden2 * hidden1 || b2.size() != hidden2) return false;
        if (w3.size() != act_dim * hidden2 || b3.size() != act_dim) return false;
        auto all_finite = [](const std::vector<double>& v) noexcept {
            for (double x : v) {
                if (!std::isfinite(x)) return false;
            }
            return true;
        };
        return all_finite(obs_mean) && all_finite(obs_std) && all_finite(w1) && all_finite(b1) &&
               all_finite(w2) && all_finite(b2) && all_finite(w3) && all_finite(b3);
    }
};

struct MlpForwardResultCpp {
    Vec3 action{0.0, 0.0, 0.0};
    bool valid{false};
};

/// Zero-allocation float64 MLP inference engine (`< 0.02 ms` WCET).
class MlpPolicyCpp {
public:
    MlpPolicyCpp() = default;

    explicit MlpPolicyCpp(MlpPolicyWeightsCpp weights) noexcept
        : weights_(std::move(weights)), loaded_(weights_.is_valid()) {}

    [[nodiscard]] bool loaded() const noexcept { return loaded_; }

    void reset() noexcept {
        weights_ = MlpPolicyWeightsCpp{};
        loaded_ = false;
    }

    void load(MlpPolicyWeightsCpp weights) noexcept {
        weights_ = std::move(weights);
        loaded_ = weights_.is_valid();
    }

    [[nodiscard]] MlpForwardResultCpp forward(
        const std::array<double, kRlObsDim>& raw_obs
    ) const noexcept {
        MlpForwardResultCpp res{};
        if (!loaded_) return res;

        const std::size_t d_in = weights_.obs_dim;
        const std::size_t h1 = weights_.hidden1;
        const std::size_t h2 = weights_.hidden2;
        const std::size_t d_out = weights_.act_dim;

        std::array<double, kRlObsDim> x{};
        for (std::size_t i = 0; i < d_in; ++i) {
            const double val = raw_obs[i];
            if (!std::isfinite(val)) return res;
            const double inv_s = 1.0 / std::max(weights_.obs_std[i], 1e-6);
            x[i] = clamp_val((val - weights_.obs_mean[i]) * inv_s, -10.0, 10.0);
        }

        std::array<double, kRlMaxHidden> z1{};
        for (std::size_t r = 0; r < h1; ++r) {
            double acc = weights_.b1[r];
            const double* row = weights_.w1.data() + r * d_in;
            for (std::size_t c = 0; c < d_in; ++c) {
                acc += row[c] * x[c];
            }
            z1[r] = std::tanh(acc);
        }

        std::array<double, kRlMaxHidden> z2{};
        for (std::size_t r = 0; r < h2; ++r) {
            double acc = weights_.b2[r];
            const double* row = weights_.w2.data() + r * h1;
            for (std::size_t c = 0; c < h1; ++c) {
                acc += row[c] * z1[c];
            }
            z2[r] = std::tanh(acc);
        }

        Vec3 out{0.0, 0.0, 0.0};
        for (std::size_t r = 0; r < d_out; ++r) {
            double acc = weights_.b3[r];
            const double* row = weights_.w3.data() + r * h2;
            for (std::size_t c = 0; c < h2; ++c) {
                acc += row[c] * z2[c];
            }
            const double y = std::tanh(acc);
            if (!std::isfinite(y)) return res;
            out[r] = y;
        }
        res.action = out;
        res.valid = true;
        return res;
    }

private:
    MlpPolicyWeightsCpp weights_{};
    bool loaded_{false};
};

}  // namespace dm100::fsw
