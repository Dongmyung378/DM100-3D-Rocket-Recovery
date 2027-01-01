#pragma once

/// Pure C++20 Plant v2 Physics Subsystems for `dm100_plant`.
///
/// Strictly belongs to `dm100_plant` — NEVER included by `dm100_fsw`.
/// Exact IEEE-754 float64 mirror of:
///   - `turbulence_3d.py` (`DrydenTurbulence3D`)
///   - `srp_3d.py` (`SrpBuffetFilter`, `compute_srp_effects`)
///   - `faults_3d.py` (`EngineClusterFaultModel3D`)
///   - `sensors_v2.py` (`SensorSuiteV2`, `compute_base_slant_radar_range_m`)
///   - `feed_3d.py` (`separation_event_3d`, `ignition_ready`)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

#include "dm100/abi/wire_types.hpp"
#include "dm100/coords.hpp"
#include "dm100/deterministic_rng.hpp"
#include "dm100/earth_wgs84.hpp"
#include "dm100/forces_3d.hpp"
#include "dm100/linalg.hpp"
#include "dm100/srp_ge_feed.hpp"

namespace dm100::plant {

/// Abstract bit-exact RNG stream backed by chunked NumPy PCG64 or Philox4x64 draws.
class IRngStream {
public:
    virtual ~IRngStream() = default;
    [[nodiscard]] virtual double next_normal() = 0;
    [[nodiscard]] virtual double next_uniform() = 0;

    /// v8.2 T1.6: Non-virtual fast-path for Philox4x64-10 (0-ULP bit-exact).
    [[nodiscard]] inline double next_normal_fast() {
        return philox_ptr_ ? philox_ptr_->next_normal() : next_normal();
    }
    [[nodiscard]] inline double next_uniform_fast() {
        return philox_ptr_ ? philox_ptr_->next_uniform() : next_uniform();
    }

protected:
    dm100::rng::Philox4x64Rng* philox_ptr_{nullptr};
};

/// L15.5: Zero-heap cross-platform deterministic Philox4x64-10 IRngStream implementation.
class PhiloxRngStream final : public IRngStream {
public:
    explicit PhiloxRngStream(std::uint64_t seed = 0ULL, std::uint64_t stream_id = 0ULL) noexcept
        : rng_(seed, stream_id) {
        philox_ptr_ = &rng_;
    }

    PhiloxRngStream(const PhiloxRngStream&) = delete;
    PhiloxRngStream& operator=(const PhiloxRngStream&) = delete;
    PhiloxRngStream(PhiloxRngStream&&) = delete;
    PhiloxRngStream& operator=(PhiloxRngStream&&) = delete;

    void reset(std::uint64_t seed, std::uint64_t stream_id = 0ULL) noexcept {
        rng_.reset(seed, stream_id);
    }

    [[nodiscard]] double next_normal() noexcept override { return rng_.next_normal(); }
    [[nodiscard]] double next_uniform() noexcept override { return rng_.next_uniform(); }

private:
    dm100::rng::Philox4x64Rng rng_{};
};

// ---------------------------------------------------------------------------
// 1. MIL-F-8785C Clamped Dryden Turbulence + Bounded Jet Shear
// ---------------------------------------------------------------------------
struct DrydenSettingsCpp {
    double sigma_m_s{1.5};
    double min_altitude_m{15.0};
    double min_airspeed_m_s{5.0};
    double taper_start_alt_m{25'000.0};
    double taper_end_alt_m{42'000.0};
    double sigma_clip_mult{4.0};
    double jet_shear_peak_m_s{0.0};
    double jet_shear_azimuth_deg{0.0};
    double jet_shear_alt_m{10'500.0};
    double jet_shear_thickness_m{1'800.0};
    // L12.4: Wind-frame exact matrix-exponential MIL-HDBK-1797 Dryden + rotational gusts
    bool use_wind_frame_v70{false};
    double ref_span_m{3.8};
};

class DrydenTurbulence3DCpp {
public:
    DrydenSettingsCpp settings{};
    IRngStream* rng{nullptr};
    double u_{0.0};
    Vec2 v_{0.0, 0.0};
    Vec2 w_{0.0, 0.0};
    Vec3 last_gust_{0.0, 0.0, 0.0};
    // L12.4: Rotational gust states (p_g, q_g, r_g) [rad/s] in wind frame
    double pg_state_{0.0};
    double qg_state_{0.0};
    double rg_state_{0.0};
    double prev_vg_{0.0};
    double prev_wg_{0.0};
    Vec3 last_rot_gust_rad_s_{0.0, 0.0, 0.0};
    // v8.1: Parallel-transport orthonormal wind frame (zero branch-cut basis jumps)
    bool has_wind_frame_{false};
    Vec3 wf_eu_{0.0, 0.0, 1.0};
    Vec3 wf_ev_{0.0, 1.0, 0.0};

    void init(const DrydenSettingsCpp& s, IRngStream* r) noexcept {
        settings = s;
        rng = r;
        u_ = 0.0;
        v_ = {0.0, 0.0};
        w_ = {0.0, 0.0};
        last_gust_ = {0.0, 0.0, 0.0};
        pg_state_ = 0.0;
        qg_state_ = 0.0;
        rg_state_ = 0.0;
        prev_vg_ = 0.0;
        prev_wg_ = 0.0;
        last_rot_gust_rad_s_ = {0.0, 0.0, 0.0};
        has_wind_frame_ = false;
        wf_eu_ = {0.0, 0.0, 1.0};
        wf_ev_ = {0.0, 1.0, 0.0};
    }

    [[nodiscard]] Vec3 jet_shear_wind_enu(double altitude_m) const noexcept {
        const double peak = settings.jet_shear_peak_m_s;
        if (std::abs(peak) <= 1e-9) return {0.0, 0.0, 0.0};
        const double dh = altitude_m - settings.jet_shear_alt_m;
        const double sig_z = std::max(settings.jet_shear_thickness_m, 200.0);
        const double ratio = dh / sig_z;
        const double val = peak * std::exp(-0.5 * ratio * ratio);
        const double az = deg2rad(settings.jet_shear_azimuth_deg);
        return {val * std::cos(az), val * std::sin(az), 0.0};
    }

    /// L12.4: Exact normalized 2x2 Van Loan matrix-exponential MIL-HDBK-1797 Dryden update.
    /// Stationary variance is strictly sigma^2 invariant to dt for every dt > 0.
    static double step_exact_2nd_dryden(
        Vec2& st, double omega_dt, double sig, double n0, double n1
    ) noexcept {
        const double a = std::max(omega_dt, 1e-9);
        const double e = std::exp(-a);
        const double e2 = e * e;
        const double a2 = a * a;
        const double phi00 = e * (1.0 + a);
        const double phi01 = e * a;
        const double phi10 = -e * a;
        const double phi11 = e * (1.0 - a);

        const double q00 = std::max(1e-15, 1.0 - e2 * (1.0 + 2.0 * a + 2.0 * a2));
        const double q01 = 2.0 * a2 * e2;
        const double q11 = std::max(1e-15, 1.0 - e2 * (1.0 - 2.0 * a + 2.0 * a2));

        const double l00 = std::sqrt(q00);
        const double l10 = q01 / l00;
        const double l11 = std::sqrt(std::max(0.0, q11 - l10 * l10));

        const double x0 = st[0], x1 = st[1];
        st[0] = phi00 * x0 + phi01 * x1 + l00 * n0;
        st[1] = phi10 * x0 + phi11 * x1 + l10 * n0 + l11 * n1;
        constexpr double kHalfSqrt3 = 0.86602540378443864676;
        return sig * (0.5 * st[0] + kHalfSqrt3 * st[1]);
    }

    [[nodiscard]] Vec3 step(
        double altitude_m,
        double airspeed_m_s,
        double dt_s,
        const Vec3* vel_rel_enu_m_s = nullptr
    ) {
        const Vec3 jet = jet_shear_wind_enu(altitude_m);
        if (settings.sigma_m_s <= 1e-9 || altitude_m >= settings.taper_end_alt_m) {
            last_gust_ = jet;
            last_rot_gust_rad_s_ = {0.0, 0.0, 0.0};
            return last_gust_;
        }
        const double dt = std::max(dt_s, 1e-4);
        const double v_eff = std::max(airspeed_m_s, settings.min_airspeed_m_s);

        const double h_eff = std::max(altitude_m, settings.min_altitude_m);
        const double lw_lo = h_eff;
        const double lu_lo = h_eff / std::pow(0.177 + 0.00270 * h_eff, 1.2);
        const double blend = smoothstep((h_eff - 305.0) / 305.0);
        const double lu = std::max(lu_lo + blend * (533.4 - lu_lo), 10.0);
        const double lv = lu;
        const double lw = std::max(lw_lo + blend * (533.4 - lw_lo), 10.0);

        const double alt_env =
            1.0 - smoothstep((altitude_m - settings.taper_start_alt_m) /
                             std::max(settings.taper_end_alt_m - settings.taper_start_alt_m, 1.0));
        const double sig_h = settings.sigma_m_s * alt_env;
        const double sig_w = 0.7 * sig_h;

        if (settings.use_wind_frame_v70) {
            const double nu = rng->next_normal_fast();
            const double nv0 = rng->next_normal_fast();
            const double nv1 = rng->next_normal_fast();
            const double nw0 = rng->next_normal_fast();
            const double nw1 = rng->next_normal_fast();
            const double np0 = rng->next_normal_fast();

            // Exact 1st-order longitudinal Dryden (OU process)
            const double tau_u = std::max(lu / v_eff, 0.05);
            const double a_u = std::exp(-dt / tau_u);
            u_ = a_u * u_ + sig_h * std::sqrt(std::max(0.0, 1.0 - a_u * a_u)) * nu;

            // Exact dt-invariant 2nd-order MIL-HDBK-1797 Dryden with numerator zero
            const double vg_raw = step_exact_2nd_dryden(v_, (v_eff / lv) * dt, sig_h, nv0, nv1);
            const double wg_raw = step_exact_2nd_dryden(w_, (v_eff / lw) * dt, sig_w, nw0, nw1);

            const double cap_h = settings.sigma_clip_mult * std::max(sig_h, 1e-6);
            const double cap_w = settings.sigma_clip_mult * std::max(sig_w, 1e-6);
            const double ug = clamp_val(u_, -cap_h, cap_h);
            const double vg = clamp_val(vg_raw, -cap_h, cap_h);
            const double wg = clamp_val(wg_raw, -cap_w, cap_w);

            // Build continuous parallel-transport orthonormal wind frame (zero branch-cut jumps)
            Vec3 e_u = has_wind_frame_ ? wf_eu_ : Vec3{0.0, 0.0, 1.0};
            if (vel_rel_enu_m_s != nullptr) {
                const double vn = norm3(*vel_rel_enu_m_s);
                if (vn > 1.0) {
                    e_u = (*vel_rel_enu_m_s) * (1.0 / vn);
                }
            }
            Vec3 e_v{0.0, 1.0, 0.0};
            if (!has_wind_frame_) {
                const Vec3 ref_v = (std::abs(e_u[2]) < 0.90) ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
                const Vec3 v_tmp = cross3(ref_v, e_u);
                const double vt_n = std::max(norm3(v_tmp), 1e-12);
                e_v = v_tmp * (1.0 / vt_n);
                has_wind_frame_ = true;
            } else {
                // Minimal Rodrigues rotation transporting wf_ev_ from wf_eu_ to e_u
                const double c = clamp_val(v3_dot(wf_eu_, e_u), -1.0, 1.0);
                const Vec3 ax = cross3(wf_eu_, e_u);
                const double ax_n = norm3(ax);
                Vec3 ev_rot = wf_ev_;
                if (ax_n > 1e-12) {
                    const Vec3 k = ax * (1.0 / ax_n);
                    const double k_dot_v = v3_dot(k, wf_ev_);
                    const Vec3 k_x_v = cross3(k, wf_ev_);
                    ev_rot = wf_ev_ * c + k_x_v * ax_n + k * (k_dot_v * (1.0 - c));
                }
                const Vec3 ev_proj = ev_rot - e_u * v3_dot(ev_rot, e_u);
                const double ev_n = norm3(ev_proj);
                if (ev_n > 1e-9) {
                    e_v = ev_proj * (1.0 / ev_n);
                } else {
                    const Vec3 ref_v =
                        (std::abs(e_u[2]) < 0.90) ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
                    const Vec3 v_tmp = cross3(ref_v, e_u);
                    e_v = v_tmp * (1.0 / std::max(norm3(v_tmp), 1e-12));
                }
            }
            wf_eu_ = e_u;
            wf_ev_ = e_v;
            const Vec3 e_w = cross3(e_u, e_v);

            last_gust_ = {
                ug * e_u[0] + vg * e_v[0] + wg * e_w[0] + jet[0],
                ug * e_u[1] + vg * e_v[1] + wg * e_w[1] + jet[1],
                ug * e_u[2] + vg * e_v[2] + wg * e_w[2] + jet[2],
            };

            // MIL-HDBK-1797 rotational gusts (p_g, q_g, r_g) scaled by span b_ref
            const double b_ref = std::max(settings.ref_span_m, 0.5);
            const double tau_p = std::max(4.0 * b_ref / (kPi * v_eff), 0.02);
            const double ap = std::exp(-dt / tau_p);
            const double sig_p =
                sig_w * std::sqrt(0.8 / lw) * std::pow((kPi * lw) / (4.0 * b_ref), 1.0 / 6.0);
            pg_state_ = ap * pg_state_ + sig_p * std::sqrt(std::max(0.0, 1.0 - ap * ap)) * np0;
            const double dw_dt = (wg - prev_wg_) / dt;
            const double dv_dt = (vg - prev_vg_) / dt;
            const double aq = std::exp(-dt / std::max(tau_p, 0.04));
            qg_state_ = aq * qg_state_ + (1.0 - aq) * (-dw_dt / v_eff);
            rg_state_ = aq * rg_state_ + (1.0 - aq) * (dv_dt / v_eff);
            prev_vg_ = vg;
            prev_wg_ = wg;
            last_rot_gust_rad_s_ = {pg_state_, qg_state_, rg_state_};
            return last_gust_;
        }

        const double n0 = rng->next_normal();
        const double n1 = rng->next_normal();
        const double n2 = rng->next_normal();

        const double tau_u = std::max(lu / v_eff, 0.05);
        const double a_u = std::exp(-dt / tau_u);
        u_ = a_u * u_ + sig_h * std::sqrt(std::max(0.0, 1.0 - a_u * a_u)) * n0;

        auto step_2nd = [&](Vec2& st, double length, double sig, double noise) noexcept -> double {
            const double om = v_eff / std::max(length, 10.0);
            const double e = std::exp(-om * dt);
            const double q_std = sig * std::sqrt(std::max(0.0, 1.0 - e * e));
            const double x0 = st[0], x1 = st[1];
            st[0] = e * x0 + q_std * noise;
            st[1] = e * x1 + (1.0 - e) * st[0];
            return 0.75 * st[0] + 0.55 * st[1];
        };

        const double vy = step_2nd(v_, lv, sig_h, n1);
        const double vz = step_2nd(w_, lw, sig_w, n2);

        const double cap_h = settings.sigma_clip_mult * std::max(sig_h, 1e-6);
        const double cap_w = settings.sigma_clip_mult * std::max(sig_w, 1e-6);
        last_gust_ = {
            clamp_val(u_, -cap_h, cap_h) + jet[0],
            clamp_val(vy, -cap_h, cap_h) + jet[1],
            clamp_val(vz, -cap_w, cap_w) + jet[2],
        };
        return last_gust_;
    }
};

// ---------------------------------------------------------------------------
// 2. Supersonic Retropropulsion (SRP) Interference & 1-6 Hz Buffet Filter
// ---------------------------------------------------------------------------
struct SrpSettingsCpp {
    double mach_low{0.95};
    double mach_high{1.35};
    double retro_speed_low_m_s{30.0};
    double retro_speed_high_m_s{80.0};
    double eta_min{0.25};
    double eta_max{0.58};
    double ct_drag_knee{1.4};
    double ct_cp_knee{2.0};
    double max_cp_shift_m{-1.4};
    double shield_scale{1.0};
    bool buffet_enabled{true};
    double cm_rms_peak{0.0055};
    double buffet_f_low_hz{1.0};
    double buffet_f_high_hz{6.0};
    // L3.3: Asymmetric AoA / 3-vs-1 engine SRP trim moment & LPM/SPM bifurcation hysteresis
    bool use_v70_asym_srp{false};
};

struct SrpEffectCpp {
    double weight{0.0};
    double thrust_coeff_ct{0.0};
    double drag_multiplier{1.0};
    double delta_z_cp_m{0.0};
    double cm_rms{0.0};
    Vec3 buffet_torque_body_nm{0.0, 0.0, 0.0};
    // L3.3: LPM/SPM bifurcation mode (0 = LPM, 1 = SPM) & asymmetric AoA trim moment
    bool spm_mode{false};
};

class SrpBuffetFilterCpp {
public:
    IRngStream* rng{nullptr};
    double f_low_{1.0};
    double f_high_{6.0};
    Vec2 lp_{0.0, 0.0};
    Vec2 hp_prev_in_{0.0, 0.0};
    Vec2 hp_out_{0.0, 0.0};
    bool lpm_spm_state_{false};  // L3.3 hysteresis memory (false = LPM, true = SPM)

    void init(IRngStream* r, double f_low = 1.0, double f_high = 6.0) noexcept {
        rng = r;
        f_low_ = f_low;
        f_high_ = f_high;
        lp_ = {0.0, 0.0};
        hp_prev_in_ = {0.0, 0.0};
        hp_out_ = {0.0, 0.0};
        lpm_spm_state_ = false;
    }

    [[nodiscard]] Vec2 step(double dt_s) {
        const double dt = std::max(dt_s, 1e-4);
        const double w_hi = 2.0 * kPi * f_high_;
        const double w_lo = 2.0 * kPi * f_low_;
        const double a_lp = (w_hi * dt) / (1.0 + w_hi * dt);
        const double a_hp = 1.0 / (1.0 + w_lo * dt);
        const double bw_hz = std::max(f_high_ - f_low_, 0.5);
        const double gain_rms = std::sqrt((1.0 / (2.0 * dt)) / (0.5 * kPi * bw_hz));

        const double raw0 = rng->next_normal() * gain_rms;
        const double raw1 = rng->next_normal() * gain_rms;
        lp_[0] += a_lp * (raw0 - lp_[0]);
        lp_[1] += a_lp * (raw1 - lp_[1]);
        const double hp0 = a_hp * (hp_out_[0] + lp_[0] - hp_prev_in_[0]);
        const double hp1 = a_hp * (hp_out_[1] + lp_[1] - hp_prev_in_[1]);
        hp_prev_in_ = lp_;
        hp_out_ = {hp0, hp1};
        return {clamp_val(hp0, -3.5, 3.5), clamp_val(hp1, -3.5, 3.5)};
    }
};

[[nodiscard]] inline SrpEffectCpp compute_srp_effects_cpp(
    double mach,
    double v_air_zb_m_s,
    double thrust_n,
    double dynamic_pressure_pa,
    double body_radius_m,
    double dt_s,
    bool upper_attached,
    const SrpSettingsCpp& s,
    SrpBuffetFilterCpp* buffet,
    const Vec2& v_air_xy_b = {0.0, 0.0},
    int active_engines = 3
) {
    const double w = sys::srp_gating_weight(
        mach, v_air_zb_m_s, thrust_n, upper_attached,
        s.mach_low, s.mach_high, s.retro_speed_low_m_s, s.retro_speed_high_m_s
    );
    if (w <= 1e-9 || dynamic_pressure_pa <= 1.0) {
        return {};
    }
    const double s_ref = kPi * body_radius_m * body_radius_m;
    const double diam = 2.0 * body_radius_m;
    const double c_t = thrust_n / std::max(dynamic_pressure_pa * s_ref, 1.0);
    const double eta_base = s.eta_min + (s.eta_max - s.eta_min) * smoothstep((mach - 1.0) / 2.2);
    // L3.3: 3-engine outer ring shields wider base area than single center engine (~1.08x vs 0.88x)
    const double eng_aniso =
        s.use_v70_asym_srp ? ((active_engines >= 3) ? 1.08 : 0.88) : 1.0;
    const double eta_eff = clamp_val(eta_base * s.shield_scale * eng_aniso, 0.0, 0.85);
    double drag_mult = std::max(0.15, 1.0 - w * eta_eff * (c_t / (c_t + s.ct_drag_knee)));
    const double dz_cp = s.max_cp_shift_m * w * (c_t / (c_t + s.ct_cp_knee));

    bool spm = false;
    double lpm_buffet_mult = 1.0;
    if (s.use_v70_asym_srp && buffet != nullptr) {
        // L3.3: LPM <-> SPM hysteresis bifurcation (LPM->SPM at Ct > 2.8; SPM->LPM at Ct < 1.9)
        if (!buffet->lpm_spm_state_ && c_t > 2.8) {
            buffet->lpm_spm_state_ = true;
        } else if (buffet->lpm_spm_state_ && c_t < 1.9) {
            buffet->lpm_spm_state_ = false;
        }
        spm = buffet->lpm_spm_state_;
        // Long Penetration Mode exhibits higher unsteady plume oscillation than blunt SPM bow shock
        lpm_buffet_mult = spm ? 0.78 : 1.25;
        if (spm) {
            drag_mult = std::max(0.15, drag_mult * 0.96);
        }
    }
    const double ct_shape = (4.0 * c_t) / ((c_t + 2.0) * (c_t + 2.0));
    const double cm_rms = s.cm_rms_peak * ct_shape * lpm_buffet_mult;

    Vec3 buffet_tau{0.0, 0.0, 0.0};
    if (s.buffet_enabled && buffet != nullptr && cm_rms > 1e-9) {
        const Vec2 xi = buffet->step(dt_s);
        const double amp = w * (dynamic_pressure_pa * s_ref * diam) * cm_rms;
        buffet_tau = {amp * xi[0], amp * xi[1], 0.0};
    }
    if (s.use_v70_asym_srp) {
        // L3.3: Asymmetric AoA retro-plume bow-shock deflection trim moment
        const double v_perp = std::hypot(v_air_xy_b[0], v_air_xy_b[1]);
        const double v_tot = std::max(std::hypot(v_perp, v_air_zb_m_s), 1.0);
        const double sin_a = clamp_val(v_perp / v_tot, 0.0, 0.55);
        if (v_perp > 0.5) {
            const double cm_asym = 0.032 * sin_a * w * (c_t / (c_t + 1.5)) * (spm ? 1.15 : 0.85);
            const double tau_asym = (dynamic_pressure_pa * s_ref * diam) * cm_asym;
            const double ux = v_air_xy_b[0] / v_perp;
            const double uy = v_air_xy_b[1] / v_perp;
            // Pitch/yaw trim opposing/deflecting asymmetric plume wake
            buffet_tau[0] += -tau_asym * uy;
            buffet_tau[1] += tau_asym * ux;
        }
    }
    return {w, c_t, drag_mult, dz_cp, cm_rms, buffet_tau, spm};
}

// ---------------------------------------------------------------------------
// 3. 7-Engine Cluster Dynamics, Side-Loads & Engine-Out / Fin-Jam Faults
// ---------------------------------------------------------------------------
[[nodiscard]] inline std::array<bool, 7> default_engine_mask_for_count(
    int active_engines
) noexcept {
    if (active_engines >= 7) return {true, true, true, true, true, true, true};
    if (active_engines >= 3) return abi::kSymmetric3EngMasks[0];
    if (active_engines >= 1) return {true, false, false, false, false, false, false};
    return {false, false, false, false, false, false, false};
}

struct FaultSettingsCpp {
    std::array<double, 7> engine_thrust_bias_7{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    std::array<double, 7> engine_ign_delay_s_7{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double side_load_peak_n{2'000.0};
    double side_load_duration_s{0.15};

    int engine_out_index{-1};  // < 0 means None
    bool has_engine_out_time{false};
    double engine_out_time_s{0.0};
    bool has_engine_out_phase{false};
    abi::PhaseId engine_out_phase{abi::PhaseId::Ascent};
    double engine_out_phase_elapsed_s{0.0};
    double engine_out_spindown_tau_s{0.25};

    int fin_jam_index{-1};  // < 0 means None
    bool has_fin_jam_time{false};
    double fin_jam_time_s{0.0};
    bool has_fin_jam_phase{false};
    abi::PhaseId fin_jam_phase{abi::PhaseId::AeroGlide};
    double fin_jam_phase_elapsed_s{0.0};
    bool has_fin_jam_angle{false};
    double fin_jam_angle_deg{0.0};

    // Env v2.2 propulsion throttle-valve lag dispersion, sluggish valve onset & stuck throttle fault
    double throttle_valve_tau_scale{1.0};
    bool has_tv_fault_time{false};
    double tv_fault_time_s{0.0};
    bool has_tv_fault_phase{false};
    abi::PhaseId tv_fault_phase{abi::PhaseId::LandingBurn};
    double tv_fault_phase_elapsed_s{0.0};
    double tv_fault_tau_scale{1.0};

    int throttle_stuck_index{-1};  // < 0 means None
    bool has_ts_time{false};
    double ts_time_s{0.0};
    bool has_ts_phase{false};
    abi::PhaseId ts_phase{abi::PhaseId::LandingBurn};
    double ts_phase_elapsed_s{0.0};
    bool has_ts_value{false};
    double ts_value{0.0};
};

struct ClusterStepOutCpp {
    std::array<double, 7> engine_throttles_7{};
    double total_throttle_equiv{0.0};
    double total_thrust_n{0.0};
    double total_main_flow_kg_s{0.0};
    Vec3 asymmetric_torque_body_nm{0.0, 0.0, 0.0};
    Vec3 side_load_force_body_n{0.0, 0.0, 0.0};
    Vec3 side_load_torque_body_nm{0.0, 0.0, 0.0};
    std::array<double, 7> chamber_pressure_ratios_7{};
};

class EngineClusterFaultModel3DCpp {
public:
    abi::VehicleConfigCpp vehicle{};
    FaultSettingsCpp settings{};

    std::array<double, 7> engine_throttles{};
    std::array<bool, 7> engine_failed{};
    std::array<bool, 7> has_cmd_on_time_{};
    std::array<double, 7> eng_cmd_on_time_{};
    std::array<bool, 7> has_ign_pulse_start_{};
    std::array<double, 7> eng_ign_pulse_start_{};
    std::array<int, 7> eng_ign_batch_n_{1, 1, 1, 1, 1, 1, 1};
    std::array<double, 7> eng_pulse_az_{};
    std::array<bool, 7> prev_mask_{};

    std::array<bool, 4> fin_jammed{};
    std::array<bool, 4> has_fin_jam_target_{};
    Vec4 fin_jam_target_rad_{0.0, 0.0, 0.0, 0.0};
    std::array<bool, 4> fin_jam_locked_{};

    std::array<bool, 8> phase_seen_{};
    std::array<double, 8> phase_entry_time_{};
    std::array<double, 7> pump_spool_7_{};
    std::array<double, 7> manifold_tail_7_{};
    bool has_eo_triggered{false};
    double engine_out_triggered_time_s{0.0};
    bool has_fj_triggered{false};
    double fin_jam_triggered_time_s{0.0};
    bool has_tv_fault_triggered{false};
    double tv_fault_triggered_time_s{0.0};
    bool has_ts_triggered{false};
    double ts_triggered_time_s{0.0};
    std::array<bool, 7> throttle_stuck_{};
    std::array<double, 7> throttle_stuck_val_{};

    // v8.2 T1.6: Cached exp(-dt/tau) constants (0-ULP bit-exact)
    double cl_cached_dt_{-1.0};
    double cl_cached_tau_nom_{-1.0};
    double cl_cached_tau_fail_{-1.0};
    double cl_cached_tau_scale_{-1.0};
    double cl_alpha_nom_{0.0};
    double cl_alpha_fail_{0.0};
    double cl_alpha_up_{0.0};
    double cl_alpha_dn_{0.0};
    double cl_alpha_ch_{0.0};
    double cl_decay_tail_{1.0};
    double fj_cached_dt_{-1.0};
    double fj_cached_tau_{-1.0};
    double fj_alpha_nom_{0.0};

    void init(
        const abi::VehicleConfigCpp& v,
        const FaultSettingsCpp& s,
        const std::array<double, 7>& pulse_az_7
    ) noexcept {
        *this = EngineClusterFaultModel3DCpp{};
        vehicle = v;
        settings = s;
        eng_pulse_az_ = pulse_az_7;
    }

    [[nodiscard]] bool has_first_fault_time() const noexcept {
        return has_eo_triggered || has_fj_triggered;
    }

    [[nodiscard]] bool in_any_fault_window(double t_s, double window_s = 0.35) const noexcept {
        const bool in_eo = has_eo_triggered && t_s >= engine_out_triggered_time_s &&
                           t_s <= engine_out_triggered_time_s + window_s;
        const bool in_fj = has_fj_triggered && t_s >= fin_jam_triggered_time_s &&
                           t_s <= fin_jam_triggered_time_s + window_s;
        return in_eo || in_fj;
    }

    [[nodiscard]] double first_fault_time_s() const noexcept {
        if (has_eo_triggered && has_fj_triggered) {
            return std::min(engine_out_triggered_time_s, fin_jam_triggered_time_s);
        }
        return has_eo_triggered ? engine_out_triggered_time_s : fin_jam_triggered_time_s;
    }

    [[nodiscard]] bool any_engine_failed() const noexcept {
        for (bool b : engine_failed) {
            if (b) return true;
        }
        return false;
    }

    void record_phase(abi::PhaseId ph, double time_s) noexcept {
        const auto idx = static_cast<std::size_t>(ph);
        if (idx < 8 && !phase_seen_[idx]) {
            phase_seen_[idx] = true;
            phase_entry_time_[idx] = time_s;
        }
    }

    [[nodiscard]] bool should_trigger(
        double time_s,
        abi::PhaseId ph,
        bool has_trig_t,
        double trig_t,
        bool has_trig_ph,
        abi::PhaseId trig_ph,
        double trig_ph_el
    ) const noexcept {
        if (has_trig_t && time_s >= trig_t - 1e-9) return true;
        if (has_trig_ph && ph == trig_ph) {
            const auto idx = static_cast<std::size_t>(ph);
            if (idx < 8 && phase_seen_[idx] && (time_s - phase_entry_time_[idx]) >= trig_ph_el - 1e-9) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] ClusterStepOutCpp step_cluster(
        double time_s,
        double dt_s,
        abi::PhaseId phase,
        double req_total_throttle,
        int active_engines,
        bool has_engine_mask_7,
        const std::array<bool, 7>& engine_mask_7,
        bool has_engine_throttles_7,
        const std::array<double, 7>& engine_throttles_cmd_7,
        double engine_tau_s,
        double ambient_pressure_pa,
        double cg_station_m,
        const Vec2& gimbal_rad,
        double thrust_scale,
        double delivered_ratio,
        double main_prop_kg,
        bool touchdown_detected,
        const Vec3& body_offset_body_m,
        bool use_v65_thermo_prop = false
    ) noexcept {
        record_phase(phase, time_s);
        const auto& s = settings;

        if (s.engine_out_index >= 0 && s.engine_out_index < 7 &&
            !engine_failed[static_cast<std::size_t>(s.engine_out_index)] &&
            should_trigger(
                time_s,
                phase,
                s.has_engine_out_time,
                s.engine_out_time_s,
                s.has_engine_out_phase,
                s.engine_out_phase,
                s.engine_out_phase_elapsed_s
            )) {
            engine_failed[static_cast<std::size_t>(s.engine_out_index)] = true;
            has_eo_triggered = true;
            engine_out_triggered_time_s = time_s;
        }

        if (!has_tv_fault_triggered && s.tv_fault_tau_scale > 1.0 + 1e-9 &&
            should_trigger(
                time_s,
                phase,
                s.has_tv_fault_time,
                s.tv_fault_time_s,
                s.has_tv_fault_phase,
                s.tv_fault_phase,
                s.tv_fault_phase_elapsed_s
            )) {
            has_tv_fault_triggered = true;
            tv_fault_triggered_time_s = time_s;
        }

        std::array<bool, 7> mask{};
        std::array<double, 7> cmd_per{};
        if (touchdown_detected || main_prop_kg <= 0.0 || req_total_throttle <= 1e-6) {
            mask = {false, false, false, false, false, false, false};
        } else {
            mask = has_engine_mask_7 ? engine_mask_7 : default_engine_mask_for_count(active_engines);
            int n_on = 0;
            for (bool b : mask) {
                if (b) ++n_on;
            }
            if (has_engine_throttles_7) {
                for (std::size_t i = 0; i < 7; ++i) {
                    cmd_per[i] = mask[i] ? clamp_val(engine_throttles_cmd_7[i], 0.0, 1.0) : 0.0;
                }
            } else if (n_on > 0) {
                const double per_val =
                    clamp_val(req_total_throttle * (7.0 / static_cast<double>(n_on)), 0.0, 1.0);
                for (std::size_t i = 0; i < 7; ++i) {
                    cmd_per[i] = mask[i] ? per_val : 0.0;
                }
            }
        }

        if (s.throttle_stuck_index >= 0 && s.throttle_stuck_index < 7 &&
            !throttle_stuck_[static_cast<std::size_t>(s.throttle_stuck_index)] &&
            should_trigger(
                time_s,
                phase,
                s.has_ts_time,
                s.ts_time_s,
                s.has_ts_phase,
                s.ts_phase,
                s.ts_phase_elapsed_s
            )) {
            const auto ts_i = static_cast<std::size_t>(s.throttle_stuck_index);
            if (mask[ts_i] || s.has_ts_value) {
                throttle_stuck_[ts_i] = true;
                has_ts_triggered = true;
                ts_triggered_time_s = time_s;
                const double raw_latch = (engine_throttles[ts_i] > 0.20) ? engine_throttles[ts_i] : cmd_per[ts_i];
                throttle_stuck_val_[ts_i] = s.has_ts_value
                                                ? clamp_val(s.ts_value, 0.25, 1.0)
                                                : clamp_val(raw_latch, 0.35, 1.0);
            }
        }
        for (std::size_t i = 0; i < 7; ++i) {
            if (throttle_stuck_[i] && mask[i] && !engine_failed[i]) {
                cmd_per[i] = throttle_stuck_val_[i];
            }
        }

        const double tau_nom = std::max(engine_tau_s, 1e-3);
        const double tau_fail = std::max(s.engine_out_spindown_tau_s, 0.05);
        const double active_tau_scale = clamp_val(
            s.throttle_valve_tau_scale * (has_tv_fault_triggered ? std::max(1.0, s.tv_fault_tau_scale) : 1.0),
            0.5,
            10.0
        );
        if (dt_s != cl_cached_dt_ || tau_nom != cl_cached_tau_nom_ ||
            tau_fail != cl_cached_tau_fail_ || active_tau_scale != cl_cached_tau_scale_) {
            cl_cached_dt_ = dt_s;
            cl_cached_tau_nom_ = tau_nom;
            cl_cached_tau_fail_ = tau_fail;
            cl_cached_tau_scale_ = active_tau_scale;
            const double tau_nom_eff = (active_tau_scale == 1.0) ? tau_nom : std::max(tau_nom * active_tau_scale, 1e-3);
            const double tau_up_eff = (active_tau_scale == 1.0) ? std::max(tau_nom, 0.045) : (std::max(tau_nom, 0.045) * active_tau_scale);
            const double tau_dn_eff = (active_tau_scale == 1.0) ? std::max(tau_nom * 1.65, 0.075) : (std::max(tau_nom * 1.65, 0.075) * active_tau_scale);
            cl_alpha_nom_ = 1.0 - std::exp(-dt_s / tau_nom_eff);
            cl_alpha_fail_ = 1.0 - std::exp(-dt_s / tau_fail);
            cl_alpha_up_ = 1.0 - std::exp(-dt_s / tau_up_eff);
            cl_alpha_dn_ = 1.0 - std::exp(-dt_s / tau_dn_eff);
            cl_alpha_ch_ = 1.0 - std::exp(-dt_s / 0.025);
            cl_decay_tail_ = std::exp(-dt_s / 0.15);
        }
        const double alpha_nom = cl_alpha_nom_;
        const double alpha_fail = cl_alpha_fail_;
        // L1.3: 2-state asymmetric turbopump spool + 0.15 s manifold tailoff
        const double alpha_up = cl_alpha_up_;
        const double alpha_dn = cl_alpha_dn_;
        const double alpha_ch = cl_alpha_ch_;
        const double decay_tail = cl_decay_tail_;
        double min_ign = s.engine_ign_delay_s_7[0];
        for (std::size_t i = 1; i < 7; ++i) min_ign = std::min(min_ign, s.engine_ign_delay_s_7[i]);

        int n_new_ign = 0;
        for (std::size_t j = 0; j < 7; ++j) {
            if (mask[j] && !prev_mask_[j]) ++n_new_ign;
        }

        for (std::size_t i = 0; i < 7; ++i) {
            if (mask[i] && !prev_mask_[i]) {
                has_cmd_on_time_[i] = true;
                eng_cmd_on_time_[i] = time_s + std::max(0.0, s.engine_ign_delay_s_7[i] - min_ign);
                has_ign_pulse_start_[i] = false;
                eng_ign_batch_n_[i] = std::max(1, n_new_ign);
            } else if (!mask[i]) {
                if (use_v65_thermo_prop && prev_mask_[i] && (!engine_failed[i])) {
                    manifold_tail_7_[i] = std::max(manifold_tail_7_[i], 0.08 * engine_throttles[i]);
                }
                has_cmd_on_time_[i] = false;
                has_ign_pulse_start_[i] = false;
                eng_ign_batch_n_[i] = 1;
            }

            if (engine_failed[i]) {
                engine_throttles[i] += (0.0 - engine_throttles[i]) * alpha_fail;
                pump_spool_7_[i] = engine_throttles[i];
                manifold_tail_7_[i] = 0.0;
                if (engine_throttles[i] < 1e-5) engine_throttles[i] = 0.0;
            } else if (mask[i]) {
                if (!has_cmd_on_time_[i] || time_s >= eng_cmd_on_time_[i] - 1e-9) {
                    if (!has_ign_pulse_start_[i] && engine_throttles[i] < 0.05) {
                        has_ign_pulse_start_[i] = true;
                        eng_ign_pulse_start_[i] = time_s;
                    }
                    if (use_v65_thermo_prop) {
                        const double a_sp =
                            (cmd_per[i] >= pump_spool_7_[i]) ? alpha_up : alpha_dn;
                        pump_spool_7_[i] += (cmd_per[i] - pump_spool_7_[i]) * a_sp;
                        manifold_tail_7_[i] *= decay_tail;
                        engine_throttles[i] += (pump_spool_7_[i] - engine_throttles[i]) * alpha_ch;
                    } else {
                        engine_throttles[i] += (cmd_per[i] - engine_throttles[i]) * alpha_nom;
                    }
                }
            } else {
                if (use_v65_thermo_prop) {
                    pump_spool_7_[i] += (0.0 - pump_spool_7_[i]) * alpha_dn;
                    manifold_tail_7_[i] *= decay_tail;
                    const double target_i = std::max(pump_spool_7_[i], manifold_tail_7_[i]);
                    engine_throttles[i] += (target_i - engine_throttles[i]) * alpha_ch;
                    if (engine_throttles[i] < 1e-5 && pump_spool_7_[i] < 1e-5) {
                        engine_throttles[i] = 0.0;
                        pump_spool_7_[i] = 0.0;
                        manifold_tail_7_[i] = 0.0;
                    }
                } else {
                    engine_throttles[i] += (0.0 - engine_throttles[i]) * alpha_nom;
                    if (engine_throttles[i] < 1e-6) engine_throttles[i] = 0.0;
                }
            }
            prev_mask_[i] = mask[i];
        }

        if (main_prop_kg <= 0.0 || touchdown_detected) {
            engine_throttles = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            pump_spool_7_ = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            manifold_tail_7_ = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        }

        const double full_t_7 =
            (vehicle.sea_level_thrust_n + vehicle.nozzle_exit_area_m2 * (101'325.0 - ambient_pressure_pa)) *
            thrust_scale;
        const double full_flow_7 =
            vehicle.sea_level_thrust_n * thrust_scale / (vehicle.sea_level_isp_s * kG0);
        const double t_one_full = (full_t_7 / 7.0) * delivered_ratio;
        const double flow_one_full = (full_flow_7 / 7.0) * delivered_ratio;

        const double g_lim = deg2rad(vehicle.gimbal_limit_deg);
        double gy = gimbal_rad[0], gx = gimbal_rad[1];
        double g_mag = std::hypot(gy, gx);
        if (g_mag > g_lim && g_mag > 1e-12) {
            const double sc_g = g_lim / g_mag;
            gy *= sc_g;
            gx *= sc_g;
            g_mag = g_lim;
        }
        double ug0 = 0.0, ug1 = 0.0, ug2 = 1.0;
        if (g_mag > 1e-12) {
            const double s_g = std::sin(g_mag) / g_mag;
            ug0 = gy * s_g;
            ug1 = gx * s_g;
            ug2 = std::cos(g_mag);
        }

        double total_thrust = 0.0, total_flow = 0.0, eff_thr_sum = 0.0;
        const double ox = body_offset_body_m[0], oy = body_offset_body_m[1], oz = body_offset_body_m[2];
        const double z_noz_rel = vehicle.nozzle_station_m - cg_station_m + oz;
        double at0 = 0.0, at1 = 0.0, at2 = 0.0;
        double sf0 = 0.0, sf1 = 0.0;
        double st0 = 0.0, st1 = 0.0, st2 = 0.0;
        std::array<double, 7> ratios_7{};

        const double p_ratio_amb = clamp_val(ambient_pressure_pa / 101'325.0, 0.0, 1.2);
        const double dur_sl = std::max(s.side_load_duration_s, 0.02);

        for (std::size_t i = 0; i < 7; ++i) {
            const double eff_i = engine_throttles[i] * s.engine_thrust_bias_7[i];
            eff_thr_sum += eff_i;
            double t_i = 0.0;
            double fl_i = 0.0;
            if (vehicle.use_v60_core_physics) {
                const auto eng_o = forces::compute_single_engine_thrust_v60(
                    eff_i,
                    ambient_pressure_pa,
                    vehicle.sea_level_thrust_n,
                    vehicle.nozzle_exit_area_m2,
                    vehicle.sea_level_isp_s,
                    thrust_scale,
                    delivered_ratio
                );
                t_i = eng_o.thrust_n;
                fl_i = eng_o.flow_kg_s;
            } else {
                t_i = eff_i * t_one_full;
                fl_i = eff_i * flow_one_full;
            }
            total_thrust += t_i;
            total_flow += fl_i;
            ratios_7[i] = std::max(0.0, eff_i * delivered_ratio);

            const double nx_i = abi::kEngineNozzleXyM[i][0];
            const double ny_i = abi::kEngineNozzleXyM[i][1];
            if (t_i > 1e-3 && (nx_i != 0.0 || ny_i != 0.0)) {
                const double tv0 = t_i * ug0, tv1 = t_i * ug1, tv2 = t_i * ug2;
                at0 += ny_i * tv2;
                at1 += -nx_i * tv2;
                at2 += nx_i * tv1 - ny_i * tv0;
            }

            if (has_ign_pulse_start_[i] && s.side_load_peak_n > 0.0 && p_ratio_amb > 1e-4 &&
                !engine_failed[i]) {
                const double dt_ign = time_s - eng_ign_pulse_start_[i];
                if (dt_ign >= 0.0 && dt_ign <= dur_sl) {
                    const double f_sl =
                        (s.side_load_peak_n / static_cast<double>(std::max(1, eng_ign_batch_n_[i]))) *
                        p_ratio_amb * std::sin(kPi * dt_ign / dur_sl);
                    const double az = eng_pulse_az_[i];
                    const double fx_sl = f_sl * std::cos(az);
                    const double fy_sl = f_sl * std::sin(az);
                    sf0 += fx_sl;
                    sf1 += fy_sl;
                    const double rx_sl = nx_i + ox;
                    const double ry_sl = ny_i + oy;
                    st0 += -z_noz_rel * fy_sl;
                    st1 += z_noz_rel * fx_sl;
                    st2 += rx_sl * fy_sl - ry_sl * fx_sl;
                }
            }
        }

        return {
            engine_throttles,
            eff_thr_sum / 7.0,
            total_thrust,
            total_flow,
            {at0, at1, at2},
            {sf0, sf1, 0.0},
            {st0, st1, st2},
            ratios_7,
        };
    }

    void apply_fin_jam_dynamics(
        double time_s,
        double dt_s,
        abi::PhaseId phase,
        Vec4& fin_deflection,
        const Vec4& cmd_fin_deflection_rad,
        double fin_rate_rad_s,
        double fin_tau_s,
        double fin_limit_rad,
        double dynamic_pressure_pa
    ) noexcept {
        record_phase(phase, time_s);
        const auto& s = settings;
        if (s.fin_jam_index >= 0 && s.fin_jam_index < 4 &&
            !fin_jammed[static_cast<std::size_t>(s.fin_jam_index)] &&
            should_trigger(
                time_s,
                phase,
                s.has_fin_jam_time,
                s.fin_jam_time_s,
                s.has_fin_jam_phase,
                s.fin_jam_phase,
                s.fin_jam_phase_elapsed_s
            )) {
            const auto j = static_cast<std::size_t>(s.fin_jam_index);
            fin_jammed[j] = true;
            has_fj_triggered = true;
            fin_jam_triggered_time_s = time_s;
            has_fin_jam_target_[j] = true;
            if (!s.has_fin_jam_angle) {
                fin_jam_target_rad_[j] = fin_deflection[j];
                fin_jam_locked_[j] = true;
            } else {
                fin_jam_target_rad_[j] = clamp_val(deg2rad(s.fin_jam_angle_deg), -fin_limit_rad, fin_limit_rad);
                fin_jam_locked_[j] = false;
            }
        }

        if (dt_s != fj_cached_dt_ || fin_tau_s != fj_cached_tau_) {
            fj_cached_dt_ = dt_s;
            fj_cached_tau_ = fin_tau_s;
            fj_alpha_nom_ = 1.0 - std::exp(-dt_s / fin_tau_s);
        }
        const double alpha_nom = fj_alpha_nom_;
        double jam_rate_eff = 0.0;
        double alpha_jam = 0.0;
        bool jam_coeffs_ready = false;

        for (std::size_t i = 0; i < 4; ++i) {
            if (fin_jammed[i]) {
                if (!has_fin_jam_target_[i] || fin_jam_locked_[i]) continue;
                if (!jam_coeffs_ready) {
                    const double q_pos = std::max(0.0, dynamic_pressure_pa);
                    jam_rate_eff = fin_rate_rad_s / (1.0 + q_pos / 12'500.0);
                    const double tau_jam =
                        std::max(fin_tau_s * (0.25 + 1.75 * std::min(1.0, q_pos / 12'500.0)), 1e-3);
                    alpha_jam = 1.0 - std::exp(-dt_s / tau_jam);
                    jam_coeffs_ready = true;
                }
                const double diff = fin_jam_target_rad_[i] - fin_deflection[i];
                const double max_step = jam_rate_eff * dt_s;
                if (std::abs(diff) <= 1e-4) {
                    fin_deflection[i] = fin_jam_target_rad_[i];
                    fin_jam_locked_[i] = true;
                } else {
                    fin_deflection[i] += clamp_val(diff * alpha_jam, -max_step, max_step);
                }
            } else {
                const double df = cmd_fin_deflection_rad[i] - fin_deflection[i];
                const double step_f =
                    clamp_val(df * alpha_nom, -fin_rate_rad_s * dt_s, fin_rate_rad_s * dt_s);
                fin_deflection[i] = clamp_val(fin_deflection[i] + step_f, -fin_limit_rad, fin_limit_rad);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 4. Multi-Sensor v2 Suite (500 Hz AA IMU + GPS Blackout + Star Tracker + Radar)
// ---------------------------------------------------------------------------
struct SensorV2SettingsCpp {
    double imu_rate_hz{500.0};
    double aa_cutoff_hz{18.0};
    double gyro_arw_scale{1.0};
    double accel_vrw_scale{1.0};
    double thrust_vib_rms_m_s2{0.08};
    double gps_blackout_duration_s{0.0};
    double gps_blackout_heat_flux_w_m2{10'000.0};
    double gps_blackout_alt_min_m{35'000.0};
    double gps_blackout_alt_max_m{65'000.0};
    double star_tracker_noise_deg{0.02};
    double radar_max_alt_m{1'500.0};
    double radar_max_tilt_deg{35.0};
    double radar_sigma_m{0.10};
    double radar_alt_noise_scale{1.0};
    double chamber_p_tau_s{0.030};
    double chamber_p_noise_std{0.015};
    double fin_resolver_noise_deg{0.10};
    double prop_gauge_noise_kg{25.0};
    double pad_radius_m{15.0};
};

struct RadarHitCpp {
    bool valid{false};
    double true_range_m{0.0};
    double r_hit_xy_m{0.0};
};

[[nodiscard]] inline RadarHitCpp compute_base_slant_radar_range_m(
    const Vec3& p0,
    const Mat3& rot_wb,
    const Vec3& pad_normal_enu,
    double pad_radius_m,
    bool upper_attached,
    bool sloped_pad_enabled,
    bool asds_enabled = false,
    const Vec3& asds_pos_enu_m = {0.0, 0.0, 0.0},
    const Mat3* asds_rot_wb = nullptr,
    double asds_half_x_m = 45.0,
    double asds_half_y_m = 26.0
) noexcept {
    const Vec3 d{-rot_wb[2], -rot_wb[5], -rot_wb[8]};
    if (d[2] >= -0.25) return {false, 0.0, 0.0};
    if ((!upper_attached) && asds_enabled && asds_rot_wb != nullptr) {
        const Mat3& r_d = *asds_rot_wb;
        const Vec3 n_deck{r_d[2], r_d[5], r_d[8]};
        const double denom = v3_dot(n_deck, d);
        if (denom < -1e-6) {
            const Vec3 dp{
                asds_pos_enu_m[0] - p0[0], asds_pos_enu_m[1] - p0[1], asds_pos_enu_m[2] - p0[2]
            };
            const double t_deck = v3_dot(n_deck, dp) / denom;
            if (t_deck >= 0.0) {
                const Vec3 dh{
                    p0[0] + t_deck * d[0] - asds_pos_enu_m[0],
                    p0[1] + t_deck * d[1] - asds_pos_enu_m[1],
                    p0[2] + t_deck * d[2] - asds_pos_enu_m[2],
                };
                const double lx = r_d[0] * dh[0] + r_d[3] * dh[1] + r_d[6] * dh[2];
                const double ly = r_d[1] * dh[0] + r_d[4] * dh[1] + r_d[7] * dh[2];
                if (std::abs(lx) <= asds_half_x_m && std::abs(ly) <= asds_half_y_m) {
                    return {true, t_deck, std::hypot(lx, ly)};
                }
            }
        }
    }
    if ((!upper_attached) && sloped_pad_enabled) {
        const double denom = v3_dot(pad_normal_enu, d);
        if (denom < -1e-6) {
            const double t_pad = -v3_dot(pad_normal_enu, p0) / denom;
            if (t_pad >= 0.0) {
                const double hx = p0[0] + t_pad * d[0];
                const double hy = p0[1] + t_pad * d[1];
                const double r_hit = std::hypot(hx, hy);
                if (r_hit <= pad_radius_m) return {true, t_pad, r_hit};
            }
        }
    }
    const double t_flat = -p0[2] / d[2];
    if (t_flat < 0.0) return {false, 0.0, 0.0};
    const double r_hit_f = std::hypot(p0[0] + t_flat * d[0], p0[1] + t_flat * d[1]);
    return {true, t_flat, r_hit_f};
}

struct SensorV2Sample50HzCpp {
    Vec3 omega_body_rad_s{};
    Vec3 accel_body_m_s2{};
    bool gps_valid{true};
    bool has_gps_pos{false};
    Vec3 gps_pos_enu_m{};
    bool has_gps_vel{false};
    Vec3 gps_vel_enu_m_s{};
    bool attitude_valid{false};
    Vec4 quat_wxyz{1.0, 0.0, 0.0, 0.0};
    bool star_tracker_valid{false};
    bool has_star_tracker_quat{false};
    Vec4 star_tracker_quat_wxyz{1.0, 0.0, 0.0, 0.0};
    bool radar_alt_valid{false};
    double radar_range_m{0.0};
    double radar_range_rate_m_s{0.0};
    Vec4 fin_deflection_rad{};
    double main_propellant_kg{0.0};
    std::array<double, 7> chamber_pressure_ratio_7{};
};

class SensorSuiteV2Cpp {
public:
    SensorV2SettingsCpp settings{};
    IRngStream* rng{nullptr};
    double pos_noise_m_{0.0};
    double vel_noise_m_s_{0.0};
    double att_noise_deg_{0.0};
    double g_std_{0.0};
    double a_std_{0.0};
    sys::ImuFilter500HzCpp imu_filter_{
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
        {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0}
    };

    bool has_blackout_started_{false};
    double blackout_started_s_{0.0};
    bool gps_blackout_active{false};
    std::array<double, 7> chamber_p_filt_{};
    Vec4 prev_fin_deflection_{0.0, 0.0, 0.0, 0.0};
    double prop_gauge_filt_err_{0.0};

    void init(
        const SensorV2SettingsCpp& s,
        const abi::SensorConfig3DCpp& base_cfg,
        const sys::ImuFilter500HzCpp& initialized_imu,
        IRngStream* rng_ptr
    ) noexcept {
        settings = s;
        rng = rng_ptr;
        pos_noise_m_ = base_cfg.position_noise_m;
        vel_noise_m_s_ = base_cfg.velocity_noise_m_s;
        att_noise_deg_ = base_cfg.attitude_noise_deg;
        const double bw_scale =
            std::sqrt(s.imu_rate_hz / (2.0 * std::max(s.aa_cutoff_hz, 1.0)));
        g_std_ = deg2rad(base_cfg.gyro_noise_deg_s) * s.gyro_arw_scale * bw_scale;
        a_std_ = base_cfg.accel_noise_m_s2 * s.accel_vrw_scale * bw_scale;
        imu_filter_ = initialized_imu;
        has_blackout_started_ = false;
        blackout_started_s_ = 0.0;
        gps_blackout_active = false;
        chamber_p_filt_ = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        prev_fin_deflection_ = {0.0, 0.0, 0.0, 0.0};
        prop_gauge_filt_err_ = 0.0;
    }

    void step_imu_500hz_single(
        const Vec3& om_true,
        const Vec3& ac_true,
        const Vec3& flex_om,
        const Vec3& flex_ac,
        double thrust_ratio
    ) {
        Vec3 g_n{0.0, 0.0, 0.0};
        if (g_std_ > 0.0) {
            g_n = {
                rng->next_normal_fast() * g_std_,
                rng->next_normal_fast() * g_std_,
                rng->next_normal_fast() * g_std_,
            };
        }
        Vec3 a_n{0.0, 0.0, 0.0};
        if (a_std_ > 0.0) {
            a_n = {
                rng->next_normal_fast() * a_std_,
                rng->next_normal_fast() * a_std_,
                rng->next_normal_fast() * a_std_,
            };
        }
        if (thrust_ratio > 1e-3 && settings.thrust_vib_rms_m_s2 > 0.0) {
            const double vs = settings.thrust_vib_rms_m_s2 * std::min(1.0, thrust_ratio);
            a_n[0] += rng->next_normal_fast() * vs;
            a_n[1] += rng->next_normal_fast() * vs;
            a_n[2] += rng->next_normal_fast() * vs;
        }
        (void)imu_filter_.step(om_true, ac_true, flex_om, flex_ac, g_n, a_n);
    }

    [[nodiscard]] SensorV2Sample50HzCpp sample_50hz(
        double time_s,
        const Vec3& pos_com_enu_m,
        const Vec3& vel_com_enu_m_s,
        const Vec4& quat_wxyz,
        const Mat3& rot_wb,
        double cg_station_m,
        double dynamic_pressure_pa,
        double heat_flux_w_m2,
        double thrust_n,
        bool upper_attached,
        bool on_pad,
        const Vec3& pad_normal_enu,
        bool sloped_pad_enabled,
        const Vec4& true_fin_deflection_rad,
        double true_main_prop_kg,
        const std::array<double, 7>& true_chamber_ratios_7,
        double dt_ctrl_s,
        bool asds_enabled = false,
        const Vec3& asds_pos_enu_m = {0.0, 0.0, 0.0},
        const Vec3& asds_vel_enu_m_s = {0.0, 0.0, 0.0},
        const Mat3* asds_rot_wb = nullptr,
        double asds_half_x_m = 45.0,
        double asds_half_y_m = 26.0,
        bool saha_plasma_blackout = false
    ) {
        SensorV2Sample50HzCpp out{};
        const auto& s = settings;
        const double alt_m = pos_com_enu_m[2];
        const double vz_m_s = vel_com_enu_m_s[2];

        // 1. GPS Plasma / Reentry Blackout state machine (convective or Saha f_p >= 1.57542 GHz)
        const bool in_plasma =
            (!upper_attached) &&
            ((heat_flux_w_m2 >= s.gps_blackout_heat_flux_w_m2) || saha_plasma_blackout);
        const bool in_alt_window =
            (!upper_attached) && (vz_m_s < -50.0) &&
            (alt_m >= s.gps_blackout_alt_min_m && alt_m <= s.gps_blackout_alt_max_m);
        if (s.gps_blackout_duration_s > 0.0 && !has_blackout_started_ &&
            (in_plasma || in_alt_window)) {
            has_blackout_started_ = true;
            blackout_started_s_ = time_s;
        }
        const bool blackout_timer =
            has_blackout_started_ && s.gps_blackout_duration_s > 0.0 &&
            (time_s - blackout_started_s_) < s.gps_blackout_duration_s;
        gps_blackout_active = in_plasma || blackout_timer;
        out.gps_valid = !gps_blackout_active;

        if (out.gps_valid) {
            out.has_gps_pos = true;
            out.has_gps_vel = true;
            // Exact NumPy consumption: always draw 3 + 3 normals even if noise == 0.0
            out.gps_pos_enu_m = {
                pos_com_enu_m[0] + rng->next_normal() * pos_noise_m_,
                pos_com_enu_m[1] + rng->next_normal() * pos_noise_m_,
                pos_com_enu_m[2] + rng->next_normal() * pos_noise_m_,
            };
            out.gps_vel_enu_m_s = {
                vel_com_enu_m_s[0] + rng->next_normal() * vel_noise_m_s_,
                vel_com_enu_m_s[1] + rng->next_normal() * vel_noise_m_s_,
                vel_com_enu_m_s[2] + rng->next_normal() * vel_noise_m_s_,
            };
        }

        // 2. Causal attitude references (pad or vacuum star tracker ONLY)
        out.attitude_valid = on_pad;
        if (out.attitude_valid) {
            if (att_noise_deg_ > 0.0) {
                const double sig_a = deg2rad(att_noise_deg_);
                const Vec3 ang_n{
                    rng->next_normal() * sig_a, rng->next_normal() * sig_a, rng->next_normal() * sig_a
                };
                out.quat_wxyz = coords::normalize_quat_wxyz(
                    coords::quat_multiply_wxyz(
                        quat_wxyz, coords::axis_angle_to_quat_wxyz(ang_n, norm3(ang_n))
                    ),
                    true
                );
            } else {
                out.quat_wxyz = quat_wxyz;
            }
        } else {
            out.quat_wxyz = {1.0, 0.0, 0.0, 0.0};
        }

        out.star_tracker_valid = (!upper_attached) && (!on_pad) && dynamic_pressure_pa < 1.0 &&
                                 alt_m > 60'000.0 && thrust_n <= 1.0;
        if (out.star_tracker_valid) {
            const double sig_st = deg2rad(s.star_tracker_noise_deg);
            const Vec3 ang_st{
                rng->next_normal() * sig_st, rng->next_normal() * sig_st, rng->next_normal() * sig_st
            };
            out.has_star_tracker_quat = true;
            out.star_tracker_quat_wxyz = coords::normalize_quat_wxyz(
                coords::quat_multiply_wxyz(
                    quat_wxyz, coords::axis_angle_to_quat_wxyz(ang_st, norm3(ang_st))
                ),
                true
            );
        }

        // 3. Hull-base mounted slant radar altimeter
        const double cos_tilt = clamp_val(rot_wb[8], -1.0, 1.0);
        const double tilt_deg = rad2deg(std::acos(cos_tilt));
        if ((!upper_attached) && alt_m < s.radar_max_alt_m && tilt_deg <= s.radar_max_tilt_deg) {
            const Vec3 p_base{
                pos_com_enu_m[0] - rot_wb[2] * cg_station_m,
                pos_com_enu_m[1] - rot_wb[5] * cg_station_m,
                pos_com_enu_m[2] - rot_wb[8] * cg_station_m,
            };
            const auto hit = compute_base_slant_radar_range_m(
                p_base,
                rot_wb,
                pad_normal_enu,
                s.pad_radius_m,
                upper_attached,
                sloped_pad_enabled,
                asds_enabled,
                asds_pos_enu_m,
                asds_rot_wb,
                asds_half_x_m,
                asds_half_y_m
            );
            if (hit.valid && hit.true_range_m <= s.radar_max_alt_m * 1.3) {
                out.radar_alt_valid = true;
                const double sig_r = s.radar_sigma_m * s.radar_alt_noise_scale;
                out.radar_range_m = std::max(0.0, hit.true_range_m + rng->next_normal() * sig_r);
                if (asds_enabled && asds_rot_wb != nullptr) {
                    const Mat3& r_d = *asds_rot_wb;
                    const Vec3 d_ray{-rot_wb[2], -rot_wb[5], -rot_wb[8]};
                    const Vec3 n_deck{r_d[2], r_d[5], r_d[8]};
                    const double denom = v3_dot(n_deck, d_ray);
                    if (denom < -1e-6) {
                        const Vec3 dv{
                            vel_com_enu_m_s[0] - asds_vel_enu_m_s[0],
                            vel_com_enu_m_s[1] - asds_vel_enu_m_s[1],
                            vel_com_enu_m_s[2] - asds_vel_enu_m_s[2],
                        };
                        out.radar_range_rate_m_s = v3_dot(n_deck, dv) / (-denom);
                    }
                } else {
                    const Vec3 d_ray{-rot_wb[2], -rot_wb[5], -rot_wb[8]};
                    const bool hit_sloped = sloped_pad_enabled && (hit.r_hit_xy_m <= s.pad_radius_m);
                    const Vec3 n_surf = hit_sloped ? pad_normal_enu : Vec3{0.0, 0.0, 1.0};
                    const double denom = v3_dot(n_surf, d_ray);
                    if (denom < -1e-6) {
                        out.radar_range_rate_m_s = v3_dot(n_surf, vel_com_enu_m_s) / (-denom);
                    }
                }
            }
        }

        // 4. 1-step lagged fin resolver
        const double f_sig = deg2rad(s.fin_resolver_noise_deg);
        for (std::size_t i = 0; i < 4; ++i) {
            out.fin_deflection_rad[i] =
                prev_fin_deflection_[i] + (f_sig > 0.0 ? rng->next_normal() * f_sig : 0.0);
        }
        prev_fin_deflection_ = true_fin_deflection_rad;

        // 5. Propellant slosh-gauge noise
        if (s.prop_gauge_noise_kg > 0.0 && true_main_prop_kg > 0.0) {
            const double a_pg = std::exp(-dt_ctrl_s / 0.8);
            prop_gauge_filt_err_ =
                a_pg * prop_gauge_filt_err_ +
                s.prop_gauge_noise_kg * std::sqrt(std::max(0.0, 1.0 - a_pg * a_pg)) *
                    rng->next_normal();
            out.main_propellant_kg = std::max(
                0.0,
                true_main_prop_kg +
                    clamp_val(prop_gauge_filt_err_, -2.5 * s.prop_gauge_noise_kg, 2.5 * s.prop_gauge_noise_kg)
            );
        } else {
            out.main_propellant_kg = true_main_prop_kg;
        }

        // 6. Normalized 7-engine chamber pressure ratios (always draws 7 normals)
        const double alpha_cp =
            1.0 - std::exp(-std::max(dt_ctrl_s, 1e-4) / std::max(s.chamber_p_tau_s, 1e-3));
        for (std::size_t i = 0; i < 7; ++i) {
            chamber_p_filt_[i] += alpha_cp * (true_chamber_ratios_7[i] - chamber_p_filt_[i]);
        }
        for (std::size_t i = 0; i < 7; ++i) {
            const double n_i = rng->next_normal() * s.chamber_p_noise_std;
            out.chamber_pressure_ratio_7[i] =
                (chamber_p_filt_[i] > 1e-3) ? std::max(0.0, chamber_p_filt_[i] + n_i) : 0.0;
        }

        out.omega_body_rad_s = imu_filter_.last_gyro();
        out.accel_body_m_s2 = imu_filter_.last_accel();
        return out;
    }
};

// ---------------------------------------------------------------------------
// 5. 6DOF Momentum-Conserving Cold Stage Separation (feed_3d.py)
// ---------------------------------------------------------------------------
struct SeparationResultCpp {
    Vec3 booster_pos_enu_m{};
    Vec3 booster_vel_enu_m_s{};
    Vec3 booster_omega_body_rad_s{};
    Vec3 upper_pos_enu_m{};
    Vec3 upper_vel_enu_m_s{};
    double linear_momentum_residual_kg_m_s{0.0};
    // L11.6: Upper-stage post-separation angular rate & exact angular momentum audit
    Vec3 upper_omega_body_rad_s{};
    double angular_momentum_residual_nm_s{0.0};
};

[[nodiscard]] inline SeparationResultCpp separation_event_3d_cpp(
    const Vec3& p_stack,
    const Vec3& v_stack,
    const Vec4& quat_wxyz,
    const Vec3& om_b,
    double booster_mass_kg,
    double upper_mass_kg,
    double booster_cg_station_m,
    double upper_cg_station_m,
    const Vec3& booster_inertia_diag,
    double rel_axial_speed_m_s = 0.5,
    double application_station_m = 20.0,
    double lateral_offset_x_m = 0.002,
    double lateral_offset_y_m = 0.0,
    double impulse_misalignment_deg = 0.0,
    const Vec3& upper_inertia_diag = {120'000.0, 120'000.0, 28'000.0}
) noexcept {
    const Mat3 rot_wb = coords::quat_to_rotmat(quat_wxyz);
    const double m_tot = booster_mass_kg + upper_mass_kg;
    const double stack_cg =
        (booster_mass_kg * booster_cg_station_m + upper_mass_kg * upper_cg_station_m) / m_tot;
    const Vec3 r_b_rel{0.0, 0.0, booster_cg_station_m - stack_cg};
    const Vec3 r_u_rel{0.0, 0.0, upper_cg_station_m - stack_cg};

    const Vec3 p_b = p_stack + mat3_vec(rot_wb, r_b_rel);
    const Vec3 p_u = p_stack + mat3_vec(rot_wb, r_u_rel);
    const Vec3 v_b_rel_pre_b = cross3(om_b, r_b_rel);
    const Vec3 v_u_rel_pre_b = cross3(om_b, r_u_rel);
    const Vec3 v_b_pre = v_stack + mat3_vec(rot_wb, v_b_rel_pre_b);
    const Vec3 v_u_pre = v_stack + mat3_vec(rot_wb, v_u_rel_pre_b);

    const double m_red = (booster_mass_kg * upper_mass_kg) / m_tot;
    const double j_mag = m_red * rel_axial_speed_m_s;
    const double s_mis = std::sin(deg2rad(impulse_misalignment_deg));
    const Vec3 j_body_on_upper{
        j_mag * s_mis, 0.0, j_mag * std::sqrt(std::max(0.0, 1.0 - s_mis * s_mis))
    };
    const Vec3 j_world_on_upper = mat3_vec(rot_wb, j_body_on_upper);

    const Vec3 v_u_post = v_u_pre + j_world_on_upper * (1.0 / upper_mass_kg);
    const Vec3 v_b_post = v_b_pre - j_world_on_upper * (1.0 / booster_mass_kg);

    const Vec3 r_app_b{
        lateral_offset_x_m, lateral_offset_y_m, application_station_m - booster_cg_station_m
    };
    const Vec3 r_app_u{
        lateral_offset_x_m, lateral_offset_y_m, application_station_m - upper_cg_station_m
    };
    const Vec3 neg_j{-j_body_on_upper[0], -j_body_on_upper[1], -j_body_on_upper[2]};
    const Vec3 d_om_num = cross3(r_app_b, neg_j);
    const Vec3 d_om_u_num = cross3(r_app_u, j_body_on_upper);
    const Vec3 om_b_post{
        om_b[0] + d_om_num[0] / booster_inertia_diag[0],
        om_b[1] + d_om_num[1] / booster_inertia_diag[1],
        om_b[2] + d_om_num[2] / booster_inertia_diag[2],
    };
    const Vec3 om_u_post{
        om_b[0] + d_om_u_num[0] / upper_inertia_diag[0],
        om_b[1] + d_om_u_num[1] / upper_inertia_diag[1],
        om_b[2] + d_om_u_num[2] / upper_inertia_diag[2],
    };
    const Vec3 p_lin_pre = v_stack * m_tot;
    const Vec3 p_lin_post = v_b_post * booster_mass_kg + v_u_post * upper_mass_kg;
    const double lin_res = norm3(p_lin_post - p_lin_pre);

    // L11.6: Exact stack COM-frame angular momentum conservation audit
    const Vec3 v_b_rel_post_b = v_b_rel_pre_b - j_body_on_upper * (1.0 / booster_mass_kg);
    const Vec3 v_u_rel_post_b = v_u_rel_pre_b + j_body_on_upper * (1.0 / upper_mass_kg);
    const Vec3 l_pre{
        (booster_inertia_diag[0] + upper_inertia_diag[0]) * om_b[0],
        (booster_inertia_diag[1] + upper_inertia_diag[1]) * om_b[1],
        (booster_inertia_diag[2] + upper_inertia_diag[2]) * om_b[2],
    };
    const Vec3 l_pre_tot =
        l_pre + cross3(r_b_rel, v_b_rel_pre_b * booster_mass_kg) +
        cross3(r_u_rel, v_u_rel_pre_b * upper_mass_kg);
    const Vec3 l_spin_post{
        booster_inertia_diag[0] * om_b_post[0] + upper_inertia_diag[0] * om_u_post[0],
        booster_inertia_diag[1] * om_b_post[1] + upper_inertia_diag[1] * om_u_post[1],
        booster_inertia_diag[2] * om_b_post[2] + upper_inertia_diag[2] * om_u_post[2],
    };
    const Vec3 l_post_tot =
        l_spin_post + cross3(r_b_rel, v_b_rel_post_b * booster_mass_kg) +
        cross3(r_u_rel, v_u_rel_post_b * upper_mass_kg);
    const double ang_res = norm3(l_post_tot - l_pre_tot);
    return {p_b, v_b_post, om_b_post, p_u, v_u_post, lin_res, om_u_post, ang_res};
}

// ---------------------------------------------------------------------------
// 6. Stage-2 Vacuum Plume Impingement Impulse on Stage-1 Interstage (v4.3.0)
// ---------------------------------------------------------------------------
struct Stage2PlumeStateCpp {
    bool active{false};
    double elapsed_s{0.0};
    Vec3 pos_enu_m{0.0, 0.0, 0.0};
    Vec3 vel_enu_m_s{0.0, 0.0, 0.0};
    double prop_kg{0.0};
    double heading_rad{0.0};
    bool has_clearance_at_ign{false};
    double clearance_at_ignition_m{0.0};
    double peak_force_n{0.0};
    double last_heat_flux_w_m2{0.0};
    double peak_heat_flux_w_m2{0.0};
    double last_sidewall_heat_w_m2{0.0};
    double peak_sidewall_heat_w_m2{0.0};
};

struct Stage2PlumeOutCpp {
    Vec3 force_world_n{0.0, 0.0, 0.0};
    Vec3 torque_body_nm{0.0, 0.0, 0.0};
};

inline void init_stage2_plume_state_cpp(
    Stage2PlumeStateCpp& st, const Vec3& pos_enu_m, const Vec3& vel_enu_m_s, double prop_kg
) noexcept {
    st = Stage2PlumeStateCpp{};
    st.active = true;
    st.pos_enu_m = pos_enu_m;
    st.vel_enu_m_s = vel_enu_m_s;
    st.prop_kg = prop_kg;
    const double vh = std::hypot(vel_enu_m_s[0], vel_enu_m_s[1]);
    st.heading_rad = (vh > 1e-3) ? std::atan2(vel_enu_m_s[1], vel_enu_m_s[0]) : 0.0;
}

[[nodiscard]] inline Stage2PlumeOutCpp step_stage2_plume_impingement_3d_cpp(
    Stage2PlumeStateCpp& st,
    double dt_s,
    const Vec3& booster_pos_com_enu_m,
    const Mat3& booster_rot_wb,
    double booster_cg_station_m,
    double body_length_m,
    double body_radius_m,
    double ignition_coast_s,
    double vacuum_thrust_n,
    double vacuum_isp_s,
    double dry_mass_kg,
    double payload_mass_kg,
    double fairing_mass_kg,
    double fairing_jettison_alt_m,
    double latitude_deg,
    bool use_wgs84_j2,
    bool use_v50_peg = false,
    bool use_v70_sidewall = false
) noexcept {
    Stage2PlumeOutCpp out{};
    st.last_heat_flux_w_m2 = 0.0;
    st.last_sidewall_heat_w_m2 = 0.0;
    if ((!st.active) || st.elapsed_s > ignition_coast_s + 12.0) {
        st.active = false;
        return out;
    }

    const double t_rel = st.elapsed_s;
    const bool lit = (t_rel >= ignition_coast_s) && (st.prop_kg > 0.0);
    const double burn_t = std::max(0.0, t_rel - ignition_coast_s);
    const double hx = std::cos(st.heading_rad);
    const double hy = std::sin(st.heading_rad);
    const double px = st.pos_enu_m[0], py = st.pos_enu_m[1], pz = st.pos_enu_m[2];
    const double vx = st.vel_enu_m_s[0], vy = st.vel_enu_m_s[1], vz = st.vel_enu_m_s[2];

    double g_loc = 0.0;
    double a_cent = 0.0;
    if (use_wgs84_j2) {
        const double h_s2 = std::max(pz, 0.0);
        g_loc = earth::wgs84_normal_gravity(latitude_deg, h_s2);
        const auto [r_m, r_n] = earth::wgs84_radii_of_curvature(latitude_deg);
        a_cent = (vx * vx) / (r_n + h_s2) + (vy * vy) / (r_m + h_s2);
    } else {
        const double r_loc = kEarthRadiusM + std::max(pz, 0.0);
        g_loc = earth::kWgs84Mu / (r_loc * r_loc);
        a_cent = (vx * vx + vy * vy) / r_loc;
    }

    const double m_fair =
        (fairing_mass_kg > 0.0 && pz < fairing_jettison_alt_m) ? fairing_mass_kg : 0.0;
    const double m_s2 = dry_mass_kg + payload_mass_kg + m_fair + st.prop_kg;
    const double thrust_s2 =
        use_v50_peg ? std::min(vacuum_thrust_n, 4.5 * kG0 * m_s2) : vacuum_thrust_n;

    double ux = hx, uy = hy, uz = 0.0;
    if (!lit) {
        const double v_mag = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (v_mag > 1.0) {
            ux = vx / v_mag;
            uy = vy / v_mag;
            uz = vz / v_mag;
        }
    } else if (use_v50_peg) {
        const double v_t = std::hypot(vx, vy);
        const double alt_m = std::max(0.0, pz);
        const double a_thr_peg = thrust_s2 / std::max(m_s2, 1.0);
        const double v_r_tgt = clamp_val((185'000.0 - alt_m) * 0.0042, 0.0, 420.0);
        const double t_hor = clamp_val((7'850.0 - v_t) / std::max(a_thr_peg, 5.0), 12.0, 55.0);
        const double a_r_cmd = (g_loc - a_cent) + (v_r_tgt - vz) / t_hor;
        const double sin_p = clamp_val(a_r_cmd / std::max(a_thr_peg, 1.0), -0.08, 0.38);
        const double cos_p = std::sqrt(std::max(0.0, 1.0 - sin_p * sin_p));
        ux = cos_p * hx;
        uy = cos_p * hy;
        uz = sin_p;
    } else {
        const double pitch_rad = deg2rad(std::max(0.0, 14.0 - 0.06 * burn_t));
        const double cp = std::cos(pitch_rad);
        const double sp = std::sin(pitch_rad);
        ux = cp * hx;
        uy = cp * hy;
        uz = sp;
    }

    if (lit) {
        const double pnx = px - 4.0 * ux;
        const double pny = py - 4.0 * uy;
        const double pnz = pz - 4.0 * uz;
        const double z_top_rel = body_length_m - booster_cg_station_m;
        const double zbx = booster_rot_wb[2];
        const double zby = booster_rot_wb[5];
        const double zbz = booster_rot_wb[8];
        const double dx = booster_pos_com_enu_m[0] + z_top_rel * zbx - pnx;
        const double dy = booster_pos_com_enu_m[1] + z_top_rel * zby - pny;
        const double dz = booster_pos_com_enu_m[2] + z_top_rel * zbz - pnz;
        const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!st.has_clearance_at_ign) {
            st.has_clearance_at_ign = true;
            st.clearance_at_ignition_m = d;
        }
        const double d_safe = std::max(d, 0.5);
        const double udx = dx / d_safe;
        const double udy = dy / d_safe;
        const double udz = dz / d_safe;
        const double cos_phi = -(udx * ux + udy * uy + udz * uz);
        if (cos_phi > 0.15 && d < 120.0) {
            const double u_r = clamp_val(burn_t / 0.15, 0.0, 1.0);
            const double ramp = u_r * u_r * (3.0 - 2.0 * u_r);
            const double c2 = cos_phi * cos_phi;
            const double d_eff = std::max(d, 1.0);
            const double p_plume =
                (3.0 * thrust_s2 * ramp) / (kPi * d_eff * d_eff) * (c2 * c2);
            const double a_top = kPi * body_radius_m * body_radius_m;
            const double u_dot_zb = udx * zbx + udy * zby + udz * zbz;
            const double cos_inc = std::max(0.0, -u_dot_zb);
            if (cos_inc > 1e-6) {
                const double f_ax = p_plume * a_top * (cos_inc * cos_inc);
                const double f_sh = 0.25 * p_plume * a_top * cos_inc;
                const double tx = udx - u_dot_zb * zbx;
                const double ty = udy - u_dot_zb * zby;
                const double tz = udz - u_dot_zb * zbz;
                const double fw_x = -f_ax * zbx + f_sh * tx;
                const double fw_y = -f_ax * zby + f_sh * ty;
                const double fw_z = -f_ax * zbz + f_sh * tz;
                const double fb_x =
                    booster_rot_wb[0] * fw_x + booster_rot_wb[3] * fw_y + booster_rot_wb[6] * fw_z;
                const double fb_y =
                    booster_rot_wb[1] * fw_x + booster_rot_wb[4] * fw_y + booster_rot_wb[7] * fw_z;
                out.force_world_n = {fw_x, fw_y, fw_z};
                out.torque_body_nm = {-z_top_rel * fb_y, z_top_rel * fb_x, 0.0};
                const double f_mag = std::sqrt(fw_x * fw_x + fw_y * fw_y + fw_z * fw_z);
                if (f_mag > st.peak_force_n) {
                    st.peak_force_n = f_mag;
                }
                const double v_jet = vacuum_isp_s * kG0;
                const double q_conv_s2 = 0.085 * p_plume * v_jet * cos_inc;
                const double q_rad_s2 =
                    (0.06 * thrust_s2 * ramp * v_jet) / (4.0 * kPi * d_eff * d_eff) * cos_inc;
                const double q_s2 = q_conv_s2 + q_rad_s2;
                st.last_heat_flux_w_m2 = q_s2;
                if (q_s2 > st.peak_heat_flux_w_m2) {
                    st.peak_heat_flux_w_m2 = q_s2;
                }
            }
            if (use_v70_sidewall) {
                // L4.5: Cylindrical sidewall tank + stowed-fin projection (active at flip > 45..135 deg)
                // plus Knudsen-bridged CH(Kn) heat-transfer coefficient & 3-point rim off-center moment.
                const double sin_inc = std::sqrt(std::max(0.0, 1.0 - u_dot_zb * u_dot_zb));
                if (sin_inc > 0.15) {
                    const double v_jet = vacuum_isp_s * kG0;
                    const double rho_pl = p_plume / std::max(v_jet * v_jet, 1e4);
                    const double kn_pl = 1e-6 / std::max(rho_pl * (2.0 * body_radius_m), 1e-12);
                    const double ch_kn = 0.085 + (0.42 - 0.085) * (kn_pl / (1.0 + kn_pl));
                    const double q_side = ch_kn * p_plume * v_jet * sin_inc * 0.45;
                    st.last_sidewall_heat_w_m2 = q_side;
                    if (q_side > st.peak_sidewall_heat_w_m2) {
                        st.peak_sidewall_heat_w_m2 = q_side;
                    }
                    // Off-center lateral sidewall pressure moment on forward tank/stowed fins
                    const double a_side = 2.0 * body_radius_m * 6.0 * sin_inc;
                    const double f_side = 0.18 * p_plume * a_side;
                    const double tx = udx - u_dot_zb * zbx;
                    const double ty = udy - u_dot_zb * zby;
                    const double tz = udz - u_dot_zb * zbz;
                    const double t_n = std::max(std::sqrt(tx * tx + ty * ty + tz * tz), 1e-6);
                    const Vec3 fs_w{f_side * tx / t_n, f_side * ty / t_n, f_side * tz / t_n};
                    const Vec3 fs_b = mat3_t_vec(booster_rot_wb, fs_w);
                    const double z_side_arm = (body_length_m - 4.0) - booster_cg_station_m;
                    out.force_world_n = out.force_world_n + fs_w;
                    out.torque_body_nm[0] += -z_side_arm * fs_b[1];
                    out.torque_body_nm[1] += z_side_arm * fs_b[0];
                }
            }
        }
    }

    double ax = 0.0, ay = 0.0, az = -g_loc + a_cent;
    if (lit) {
        const double a_thr = thrust_s2 / std::max(m_s2, 1.0);
        ax += a_thr * ux;
        ay += a_thr * uy;
        az += a_thr * uz;
        const double mdot = thrust_s2 / (vacuum_isp_s * kG0);
        st.prop_kg = std::max(0.0, st.prop_kg - mdot * dt_s);
    }

    const double half_dt2 = 0.5 * dt_s * dt_s;
    st.pos_enu_m = {
        px + vx * dt_s + ax * half_dt2,
        py + vy * dt_s + ay * half_dt2,
        pz + vz * dt_s + az * half_dt2,
    };
    st.vel_enu_m_s = {vx + ax * dt_s, vy + ay * dt_s, vz + az * dt_s};
    st.elapsed_s += dt_s;
    if (st.elapsed_s > ignition_coast_s + 12.0) {
        st.active = false;
    }
    return out;
}

}  // namespace dm100::plant
