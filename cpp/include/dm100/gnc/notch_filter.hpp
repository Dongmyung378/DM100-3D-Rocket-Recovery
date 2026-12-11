#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "dm100/linalg.hpp"

namespace dm100::gnc {

struct SosSection {
    double b0, b1, b2, a1, a2;
};

[[nodiscard]] inline SosSection design_butter2_biquad(double fc_hz, double fs_hz = 50.0) noexcept {
    constexpr double kPiL = 3.14159265358979323846;
    const double fc_c = std::clamp(fc_hz, 0.1, 0.45 * fs_hz);
    const double k = std::tan(kPiL * fc_c / fs_hz);
    const double k2 = k * k;
    const double rt2 = 1.41421356237309504880;
    const double norm = 1.0 / (1.0 + rt2 * k + k2);
    const double b0 = k2 * norm;
    return {b0, 2.0 * b0, b0, 2.0 * (k2 - 1.0) * norm, (1.0 - rt2 * k + k2) * norm};
}

[[nodiscard]] inline SosSection design_notch_biquad(
    double fn_hz, double zeta_n, double zeta_d, double fs_hz = 50.0
) noexcept {
    constexpr double kPiL = 3.14159265358979323846;
    const double fn_c = std::clamp(fn_hz, 0.2, 0.46 * fs_hz);
    const double k = std::tan(kPiL * fn_c / fs_hz);
    const double k2 = k * k;
    const double a0 = 1.0 + 2.0 * zeta_d * k + k2;
    const double inv_a0 = 1.0 / a0;
    return {
        (1.0 + 2.0 * zeta_n * k + k2) * inv_a0,
        2.0 * (k2 - 1.0) * inv_a0,
        (1.0 - 2.0 * zeta_n * k + k2) * inv_a0,
        2.0 * (k2 - 1.0) * inv_a0,
        (1.0 - 2.0 * zeta_d * k + k2) * inv_a0,
    };
}

/// L9.4: Mass-scheduled staggered dual-notch + 2nd-order Butterworth CSI filter (4 biquads).
inline void build_mass_scheduled_csi_sos(
    bool upper_attached,
    double main_prop_kg,
    double full_prop_ref_kg,
    double fs_hz,
    std::vector<SosSection>& sos_out,
    std::vector<std::array<double, 2>>& zi_u_out
) noexcept {
    const double m_main = std::max(0.0, main_prop_kg);
    const double m_full = std::max(full_prop_ref_kg, 1000.0);
    const double m_meco = std::clamp(0.177 * m_full, 500.0, m_full - 500.0);
    double f1 = 4.2, f2 = 10.5, fc = 1.60;
    if (upper_attached) {
        const double s_fill = std::clamp((m_main - m_meco) / std::max(m_full - m_meco, 1.0), 0.0, 1.0);
        f1 = 4.2 + s_fill * (2.4 - 4.2);
        f2 = 10.5 + s_fill * (6.2 - 10.5);
        fc = 1.60;
    } else {
        const double s_fill = std::clamp(m_main / std::max(m_meco, 1.0), 0.0, 1.0);
        f1 = 6.8 + s_fill * (4.5 - 6.8);
        f2 = 12.5 + s_fill * (10.5 - 12.5);
        fc = 2.95;
    }
    sos_out.resize(4);
    sos_out[0] = design_butter2_biquad(fc, fs_hz);
    sos_out[1] = design_notch_biquad(f1 * 0.905, 0.015, 0.48, fs_hz);
    sos_out[2] = design_notch_biquad(f1 * 1.095, 0.015, 0.48, fs_hz);
    sos_out[3] = design_notch_biquad(f2, 0.020, 0.38, fs_hz);
    // Exact unit-step DC equilibrium for every unit-DC-gain DF-II Transposed biquad:
    // z0 = 1 - b0, z1 = b2 - a2
    zi_u_out.resize(4);
    for (std::size_t k = 0; k < 4; ++k) {
        zi_u_out[k] = {1.0 - sos_out[k].b0, sos_out[k].b2 - sos_out[k].a2};
    }
}

class StructuralFilter3DCpp {
public:
    StructuralFilter3DCpp(
        const std::vector<std::array<double, 6>>& sos_ascent,
        const std::vector<std::array<double, 6>>& sos_booster,
        const std::vector<std::array<double, 2>>& zi_unit_ascent,
        const std::vector<std::array<double, 2>>& zi_unit_booster,
        bool upper_attached
    )
        : upper_attached_(upper_attached), initialized_(false) {
        for (const auto& r : sos_ascent) {
            sos_asc_.push_back({r[0], r[1], r[2], r[4], r[5]});
        }
        for (const auto& r : sos_booster) {
            sos_bst_.push_back({r[0], r[1], r[2], r[4], r[5]});
        }
        zi_u_asc_ = zi_unit_ascent;
        zi_u_bst_ = zi_unit_booster;
        zi_x_.assign(zi_u_asc_.size(), {0.0, 0.0});
        zi_y_.assign(zi_u_asc_.size(), {0.0, 0.0});
    }

    void enable_mass_scheduled(double full_prop_ref_kg, double sample_rate_hz = 50.0) noexcept {
        mass_scheduled_ = true;
        full_prop_ref_kg_ = full_prop_ref_kg;
        sample_rate_hz_ = sample_rate_hz;
        last_sched_prop_kg_ = full_prop_ref_kg;
        build_mass_scheduled_csi_sos(
            upper_attached_, last_sched_prop_kg_, full_prop_ref_kg_, sample_rate_hz_, sos_sched_,
            zi_u_sched_
        );
        has_sched_sos_ = true;
        if (initialized_) {
            reset(last_out_x_, last_out_y_, -1);
        } else {
            zi_x_.assign(zi_u_sched_.size(), {0.0, 0.0});
            zi_y_.assign(zi_u_sched_.size(), {0.0, 0.0});
        }
    }

    [[nodiscard]] double last_out_x() const noexcept { return last_out_x_; }
    [[nodiscard]] double last_out_y() const noexcept { return last_out_y_; }

    void reset(double x0, double y0, int upper_opt) noexcept {
        if (upper_opt >= 0) {
            upper_attached_ = (upper_opt != 0);
        }
        if (mass_scheduled_) {
            build_mass_scheduled_csi_sos(
                upper_attached_, last_sched_prop_kg_, full_prop_ref_kg_, sample_rate_hz_,
                sos_sched_, zi_u_sched_
            );
            has_sched_sos_ = true;
        }
        const auto& zi_u =
            mass_scheduled_ ? zi_u_sched_ : (upper_attached_ ? zi_u_asc_ : zi_u_bst_);
        zi_x_.resize(zi_u.size());
        zi_y_.resize(zi_u.size());
        for (std::size_t k = 0; k < zi_u.size(); ++k) {
            zi_x_[k] = {zi_u[k][0] * x0, zi_u[k][1] * x0};
            zi_y_[k] = {zi_u[k][0] * y0, zi_u[k][1] * y0};
        }
        last_out_x_ = x0;
        last_out_y_ = y0;
        initialized_ = true;
    }

    void set_regime(bool upper_attached, double x0, double y0) noexcept {
        if (upper_attached != upper_attached_) {
            upper_attached_ = upper_attached;
            reset(x0, y0, -1);
        }
    }

    [[nodiscard]] Vec3 filter_sample(const Vec3& v, int upper_opt) noexcept {
        if (upper_opt >= 0 && (upper_opt != 0) != upper_attached_) {
            const double bx = (mass_scheduled_ && initialized_) ? last_out_x_ : v[0];
            const double by = (mass_scheduled_ && initialized_) ? last_out_y_ : v[1];
            set_regime(upper_opt != 0, bx, by);
        }
        if (!initialized_) {
            reset(v[0], v[1], -1);
        }
        const auto& sos =
            mass_scheduled_ ? sos_sched_ : (upper_attached_ ? sos_asc_ : sos_bst_);
        const double yx = step_sos(sos, v[0], zi_x_);
        const double yy = step_sos(sos, v[1], zi_y_);
        last_out_x_ = yx;
        last_out_y_ = yy;
        return {yx, yy, v[2]};
    }

    [[nodiscard]] Vec3 filter_sample_scheduled(
        const Vec3& v, int upper_opt, double main_prop_kg
    ) noexcept {
        if (mass_scheduled_) {
            const bool new_up = (upper_opt >= 0) ? (upper_opt != 0) : upper_attached_;
            if (new_up != upper_attached_) {
                last_sched_prop_kg_ = main_prop_kg;
                const double bx = initialized_ ? last_out_x_ : v[0];
                const double by = initialized_ ? last_out_y_ : v[1];
                set_regime(new_up, bx, by);
            } else if ((!has_sched_sos_) || std::abs(main_prop_kg - last_sched_prop_kg_) >= 500.0) {
                last_sched_prop_kg_ = main_prop_kg;
                build_mass_scheduled_csi_sos(
                    upper_attached_, main_prop_kg, full_prop_ref_kg_, sample_rate_hz_, sos_sched_,
                    zi_u_sched_
                );
                has_sched_sos_ = true;
            }
        }
        return filter_sample(v, upper_opt);
    }

private:
    static double step_sos(
        const std::vector<SosSection>& sos, double x, std::vector<std::array<double, 2>>& zi
    ) noexcept {
        double y = x;
        for (std::size_t k = 0; k < sos.size(); ++k) {
            const auto& s = sos[k];
            const double out = s.b0 * y + zi[k][0];
            zi[k][0] = s.b1 * y - s.a1 * out + zi[k][1];
            zi[k][1] = s.b2 * y - s.a2 * out;
            y = out;
        }
        return y;
    }

    std::vector<SosSection> sos_asc_, sos_bst_, sos_sched_;
    std::vector<std::array<double, 2>> zi_u_asc_, zi_u_bst_, zi_u_sched_;
    std::vector<std::array<double, 2>> zi_x_, zi_y_;
    bool upper_attached_;
    bool initialized_;
    bool mass_scheduled_{false};
    bool has_sched_sos_{false};
    double full_prop_ref_kg_{69'230.0};
    double sample_rate_hz_{50.0};
    double last_sched_prop_kg_{69'230.0};
    double last_out_x_{0.0};
    double last_out_y_{0.0};
};

}  // namespace dm100::gnc
