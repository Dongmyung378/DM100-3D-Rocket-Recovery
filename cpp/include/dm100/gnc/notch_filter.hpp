#pragma once

#include <array>
#include <vector>

#include "dm100/linalg.hpp"

namespace dm100::gnc {

struct SosSection {
    double b0, b1, b2, a1, a2;
};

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

    void reset(double x0, double y0, int upper_opt) noexcept {
        if (upper_opt >= 0) {
            upper_attached_ = (upper_opt != 0);
        }
        const auto& zi_u = upper_attached_ ? zi_u_asc_ : zi_u_bst_;
        zi_x_.resize(zi_u.size());
        zi_y_.resize(zi_u.size());
        for (std::size_t k = 0; k < zi_u.size(); ++k) {
            zi_x_[k] = {zi_u[k][0] * x0, zi_u[k][1] * x0};
            zi_y_[k] = {zi_u[k][0] * y0, zi_u[k][1] * y0};
        }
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
            set_regime(upper_opt != 0, v[0], v[1]);
        }
        if (!initialized_) {
            reset(v[0], v[1], -1);
        }
        const auto& sos = upper_attached_ ? sos_asc_ : sos_bst_;
        const double yx = step_sos(sos, v[0], zi_x_);
        const double yy = step_sos(sos, v[1], zi_y_);
        return {yx, yy, v[2]};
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

    std::vector<SosSection> sos_asc_, sos_bst_;
    std::vector<std::array<double, 2>> zi_u_asc_, zi_u_bst_;
    std::vector<std::array<double, 2>> zi_x_, zi_y_;
    bool upper_attached_;
    bool initialized_;
};

}  // namespace dm100::gnc
