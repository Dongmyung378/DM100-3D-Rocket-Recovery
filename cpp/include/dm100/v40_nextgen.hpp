#pragma once
/// DM100 3D v4.0.0 Next-Gen Mission Physics & GNC Kernels (Header-Only Pure ISO C++20).
///
/// Strictly MuJoCo-free & Plant-free so `dm100_fsw` compiles with zero Plant dependencies
/// and matches `src/dm100_3d/physics/v40_nextgen.py` to IEEE-754 float64 precision.
///
/// Contains:
///   - Track A: Mechazilla Chopstick Tower Catch compliant twin-pin damper arms model
///   - Track B: Mars 0.38g CO2 atmosphere, dust-storm wind, SRP bow-shock aero &
///              complete 6DOF RK4 Mars Supersonic Retro-Propulsion (Mach 2.5 -> 0) engine

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "dm100/coords.hpp"
#include "dm100/linalg.hpp"

namespace dm100::v40 {

[[nodiscard]] constexpr double deg2rad(double d) noexcept { return d * kDegToRad; }
[[nodiscard]] constexpr double rad2deg(double r) noexcept { return r * kRadToDeg; }
[[nodiscard]] inline double norm3(const Vec3& v) noexcept { return v3_norm(v); }
[[nodiscard]] constexpr Vec3 cross3(const Vec3& a, const Vec3& b) noexcept { return v3_cross(a, b); }

// ============================================================================
// Track A: Mechazilla Chopstick Tower Catch (Compliant Visco-Elastic Arms)
// ============================================================================

struct ChopstickCatchConfigCpp {
    bool enabled = false;
    double rail_height_m = 32.0;          // Catch carriage elevation above pad
    double pin_station_m = 23.2;          // Catch-pin axial station from aft base
    double pin_half_span_m = 1.90;        // Twin catch pins at y_b = +/-1.90 m
    double capture_radius_m = 2.40;       // Horizontal capture box radius
    double rail_stiffness_n_m = 240'000.0;  // Overdamped vertical arm support
    double rail_damping_n_s_m = 110'000.0;  // Hydraulic shock-absorber damping
    double lateral_stiffness_n_m = 35'000.0;
    double lateral_damping_n_s_m = 55'000.0;
    double angular_damping_nm_s = 180'000.0;
    double max_arm_stroke_m = 1.20;
    double max_pin_load_n = 380'000.0;
    double cutoff_load_fraction = 0.35;   // MECO trigger once pins bear >=35% dry weight
    double settle_duration_s = 4.0;
};

struct ChopstickArmForceOutCpp {
    Vec3 force_world_n{0.0, 0.0, 0.0};
    Vec3 torque_body_nm{0.0, 0.0, 0.0};
    double arm_closure = 0.0;
    double pin_height_m = 0.0;
    double arm_stroke_m = 0.0;
    double total_vertical_load_n = 0.0;
    double max_single_pin_load_n = 0.0;
    bool engaged = false;
};

struct ChopstickCatchArmsCpp {
    ChopstickCatchConfigCpp cfg{};
    double arm_closure = 0.0;
    bool capture_armed = false;
    bool first_contact_recorded = false;
    double first_contact_time_s = -1.0;
    double contact_pos_err_m = 0.0;
    double contact_vz_m_s = 0.0;
    double contact_vh_m_s = 0.0;
    double contact_tilt_deg = 0.0;
    double contact_rate_deg_s = 0.0;
    double max_arm_stroke_m = 0.0;
    double max_pin_load_n = 0.0;
    double max_contact_load_g = 0.0;
    double engage_hold_s = 0.0;
    bool engine_cutoff_latched = false;
    bool caught_stable = false;

    void reset(const ChopstickCatchConfigCpp& c) noexcept {
        cfg = c;
        arm_closure = 0.0;
        capture_armed = false;
        first_contact_recorded = false;
        first_contact_time_s = -1.0;
        contact_pos_err_m = 0.0;
        contact_vz_m_s = 0.0;
        contact_vh_m_s = 0.0;
        contact_tilt_deg = 0.0;
        contact_rate_deg_s = 0.0;
        max_arm_stroke_m = 0.0;
        max_pin_load_n = 0.0;
        max_contact_load_g = 0.0;
        engage_hold_s = 0.0;
        engine_cutoff_latched = false;
        caught_stable = false;
    }

    [[nodiscard]] ChopstickArmForceOutCpp step(
        double dt,
        double time_s,
        const Vec3& pos_com_enu,
        const Vec3& vel_com_enu,
        const Mat3& r_wb,
        const Vec3& omega_body_rad_s,
        double cg_m,
        double mass_kg,
        bool descending_terminal
    ) noexcept {
        ChopstickArmForceOutCpp out{};
        if (!cfg.enabled) {
            return out;
        }
        const double dz_pin_b = cfg.pin_station_m - cg_m;
        const Vec3 p_pin_c = v3_add(pos_com_enu, m3_mul_v3(r_wb, {0.0, 0.0, dz_pin_b}));
        out.pin_height_m = p_pin_c[2];
        const double r_xy_pin = std::hypot(p_pin_c[0], p_pin_c[1]);

        // Arm the chopsticks only on terminal descent (never during ascent!)
        if (descending_terminal && p_pin_c[2] < cfg.rail_height_m + 45.0 && vel_com_enu[2] < 4.0) {
            capture_armed = true;
        }
        const double target_closure =
            (capture_armed && p_pin_c[2] < cfg.rail_height_m + 24.0 &&
             r_xy_pin < cfg.capture_radius_m + 3.0)
                ? smoothstep((cfg.rail_height_m + 20.0 - p_pin_c[2]) / 16.0)
                : 0.0;
        const double rate = 0.85;  // max closure speed (1/s)
        const double max_d = rate * dt;
        arm_closure = clamp_val(
            arm_closure + clamp_val(target_closure - arm_closure, -max_d, max_d), 0.0, 1.0
        );
        out.arm_closure = arm_closure;

        if (!capture_armed || arm_closure < 0.55 || r_xy_pin > cfg.capture_radius_m) {
            return out;
        }

        // Compute twin pin world positions & velocities (body +/-Y)
        const std::array<Vec3, 2> pin_offsets_b{{
            {0.0, cfg.pin_half_span_m, dz_pin_b},
            {0.0, -cfg.pin_half_span_m, dz_pin_b},
        }};

        Vec3 f_tot_w{0.0, 0.0, 0.0};
        Vec3 tau_tot_b{0.0, 0.0, 0.0};
        double max_stroke_step = 0.0;
        double max_pin_f_step = 0.0;
        double fz_sum = 0.0;
        bool any_contact = false;

        for (const auto& r_b : pin_offsets_b) {
            const Vec3 r_w = m3_mul_v3(r_wb, r_b);
            const Vec3 p_w = v3_add(pos_com_enu, r_w);
            const Vec3 v_b = cross3(omega_body_rad_s, r_b);
            const Vec3 v_w = v3_add(vel_com_enu, m3_mul_v3(r_wb, v_b));

            const double pen = cfg.rail_height_m - p_w[2];
            if (pen > 0.0) {
                any_contact = true;
                max_stroke_step = std::max(max_stroke_step, pen);
                // Per-pin half stiffness/damping
                const double kz = 0.5 * cfg.rail_stiffness_n_m;
                const double cz = 0.5 * cfg.rail_damping_n_s_m;
                const double fz = std::max(0.0, kz * pen - cz * v_w[2]);
                const double eng_w = smoothstep(pen / 0.04);
                const double kxy = 0.5 * cfg.lateral_stiffness_n_m * eng_w;
                const double cxy = 0.5 * cfg.lateral_damping_n_s_m * eng_w;
                const double fx = -kxy * clamp_val(p_w[0], -0.45, 0.45) - cxy * v_w[0];
                const double fy = -kxy * clamp_val(p_w[1], -0.45, 0.45) - cxy * v_w[1];
                const Vec3 f_pin_w{fx, fy, fz};
                const double pin_mag = norm3(f_pin_w);
                max_pin_f_step = std::max(max_pin_f_step, pin_mag);
                fz_sum += fz;

                f_tot_w = v3_add(f_tot_w, f_pin_w);
                const Vec3 f_pin_b = m3_tmul_v3(r_wb, f_pin_w);
                tau_tot_b = v3_add(tau_tot_b, cross3(r_b, f_pin_b));
            }
        }

        if (any_contact) {
            // Collar rotational damping when resting on rails
            const double load_frac = clamp_val(fz_sum / std::max(mass_kg * kG0, 1.0), 0.0, 1.2);
            const double c_rot = cfg.angular_damping_nm_s * smoothstep(load_frac / 0.25);
            tau_tot_b[0] -= c_rot * omega_body_rad_s[0];
            tau_tot_b[1] -= c_rot * omega_body_rad_s[1];
            tau_tot_b[2] -= 0.35 * c_rot * omega_body_rad_s[2];

            out.engaged = true;
            out.force_world_n = f_tot_w;
            out.torque_body_nm = tau_tot_b;
            out.arm_stroke_m = max_stroke_step;
            out.total_vertical_load_n = fz_sum;
            out.max_single_pin_load_n = max_pin_f_step;

            max_arm_stroke_m = std::max(max_arm_stroke_m, max_stroke_step);
            max_pin_load_n = std::max(max_pin_load_n, max_pin_f_step);
            const double load_g = norm3(f_tot_w) / std::max(mass_kg * kG0, 1.0);
            max_contact_load_g = std::max(max_contact_load_g, load_g);

            if (!first_contact_recorded) {
                first_contact_recorded = true;
                first_contact_time_s = time_s;
                contact_pos_err_m = r_xy_pin;
                contact_vz_m_s = std::max(0.0, -vel_com_enu[2]);
                contact_vh_m_s = std::hypot(vel_com_enu[0], vel_com_enu[1]);
                const double cos_t = clamp_val(r_wb[8], -1.0, 1.0);
                contact_tilt_deg = rad2deg(std::acos(cos_t));
                contact_rate_deg_s = rad2deg(norm3(omega_body_rad_s));
            }
            if (fz_sum >= cfg.cutoff_load_fraction * mass_kg * kG0) {
                engine_cutoff_latched = true;
            }
            if (engine_cutoff_latched) {
                engage_hold_s += dt;
                const double spd = norm3(vel_com_enu);
                const double om_deg = rad2deg(norm3(omega_body_rad_s));
                const double tilt_deg = rad2deg(std::acos(clamp_val(r_wb[8], -1.0, 1.0)));
                if (engage_hold_s >= cfg.settle_duration_s && spd <= 0.15 && om_deg <= 0.8 &&
                    tilt_deg <= 4.0) {
                    caught_stable = true;
                }
            }
        }
        return out;
    }
};

// ============================================================================
// Track B: Mars 0.38g CO2 Atmosphere, Dust Storm & Supersonic Retro-Propulsion
// ============================================================================

inline constexpr double kMarsG0 = 3.72076;
inline constexpr double kMarsRadiusM = 3'389'500.0;
inline constexpr double kMarsOmegaRadS = 7.088218e-5;
inline constexpr double kMarsGammaCo2 = 1.294;
inline constexpr double kMarsGasR = 188.92;
inline constexpr double kMarsSuttonGravesK = 1.898e-4;

struct MarsAtmoSampleCpp {
    double density_kg_m3 = 0.0;
    double pressure_pa = 0.0;
    double temperature_k = 215.0;
    double speed_of_sound_m_s = 229.0;
};

[[nodiscard]] inline MarsAtmoSampleCpp mars_atmosphere_at(
    double altitude_m, double density_scale = 1.0
) noexcept {
    const double h = std::max(0.0, altitude_m);
    const double temp_k = std::max(145.0, 215.0 - 0.0018 * h);
    const double rho = std::max(1e-12, density_scale * 0.0155 * std::exp(-h / 10'800.0));
    const double p_pa = rho * kMarsGasR * temp_k;
    const double a_ms = std::sqrt(kMarsGammaCo2 * kMarsGasR * temp_k);
    return {rho, p_pa, temp_k, a_ms};
}

[[nodiscard]] inline double mars_gravity_at(double altitude_m) noexcept {
    const double r_ratio = kMarsRadiusM / (kMarsRadiusM + std::max(0.0, altitude_m));
    return kMarsG0 * r_ratio * r_ratio;
}

[[nodiscard]] inline double mars_srp_drag_multiplier(double mach, double thrust_coeff) noexcept {
    // Bow-shock interference reduces axial aero drag up to 65% during supersonic retro-fire
    const double m_w = smoothstep((mach - 0.80) / 0.85);
    const double ct_w = clamp_val(thrust_coeff / 1.50, 0.0, 1.0);
    return 1.0 - 0.65 * m_w * ct_w;
}

struct MarsSrpScenarioCpp {
    std::uint64_t seed = 4001;
    // Initial EDL entry interface state (East-North-Up relative to target pad (0,0,0))
    Vec3 init_pos_enu_m{-12'500.0, 450.0, 15'500.0};
    Vec3 init_vel_enu_m_s{495.0, -22.0, -235.0};  // ~548 m/s (Mach ~2.55 in Mars CO2!)
    double init_propellant_kg = 14'000.0;
    double dry_mass_kg = 8'550.0;
    double density_scale = 1.0;
    double dust_opacity_tau = 0.8;    // [0.3..3.0] dust storm severity
    double wind_x_m_s = 12.0;         // High-altitude Martian jet wind X
    double wind_y_m_s = -8.0;         // Crosswind Y
    double gust_amp_m_s = 4.0;
    double regolith_slope_deg = 1.2;
    double latitude_deg = 18.4;       // Jezero Crater latitude
    double thrust_scale = 1.0;
    double sensor_noise_scale = 1.0;
};

struct MarsSrpResultCpp {
    bool passed = false;
    bool catastrophic = false;
    std::string outcome = "unknown";
    double flight_time_s = 0.0;
    double touchdown_pos_err_m = 0.0;
    double touchdown_vz_m_s = 0.0;
    double touchdown_vh_m_s = 0.0;
    double touchdown_tilt_deg = 0.0;
    double touchdown_rate_deg_s = 0.0;
    double propellant_remaining_kg = 0.0;
    double propellant_used_fraction = 0.0;
    double srp_ignition_mach = 0.0;
    double srp_ignition_alt_m = 0.0;
    double peak_mach = 0.0;
    double peak_dynamic_pressure_pa = 0.0;
    double peak_decel_g = 0.0;
    double peak_tps_temp_k = 215.0;
    double peak_heat_flux_w_m2 = 0.0;
    double min_srp_drag_mult = 1.0;
    Vec3 final_pos_enu_m{0.0, 0.0, 0.0};
};

// Deterministic SplitMix64 helper for Mars sensor noise / dust gusts (parity with Python)
struct SplitMix64Mars {
    std::uint64_t state = 0;
    explicit SplitMix64Mars(std::uint64_t s) noexcept : state(s) {}
    [[nodiscard]] std::uint64_t next_u64() noexcept {
        state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
    [[nodiscard]] double next_uniform() noexcept {
        return static_cast<double>(next_u64() >> 11U) * (1.0 / 9007199254740992.0);
    }
    [[nodiscard]] double next_normal() noexcept {
        const double u1 = std::max(1e-12, next_uniform());
        const double u2 = next_uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }
};

struct MarsState6Dof {
    Vec3 pos{0.0, 0.0, 0.0};
    Vec3 vel{0.0, 0.0, 0.0};
    Vec4 quat{1.0, 0.0, 0.0, 0.0};
    Vec3 omega{0.0, 0.0, 0.0};
    double prop_kg = 14'000.0;
};

[[nodiscard]] inline Vec3 mars_wind_at(
    double alt_m, double time_s, const MarsSrpScenarioCpp& sc
) noexcept {
    const double h_w = smoothstep(alt_m / 9'000.0);
    const double dust_f = 1.0 + 0.35 * clamp_val((sc.dust_opacity_tau - 0.5) / 2.5, 0.0, 1.0);
    const double gust =
        sc.gust_amp_m_s * dust_f * std::sin(0.28 * time_s + 0.0004 * alt_m) *
        (0.35 + 0.65 * std::exp(-alt_m / 4'500.0));
    const double wx = (0.35 + 0.65 * h_w) * sc.wind_x_m_s * dust_f + gust;
    const double wy = (0.35 + 0.65 * h_w) * sc.wind_y_m_s * dust_f + 0.6 * gust * std::cos(0.19 * time_s);
    return {wx, wy, 0.0};
}

[[nodiscard]] inline MarsSrpResultCpp run_mars_srp_episode_cpp(
    const MarsSrpScenarioCpp& sc,
    std::vector<std::array<double, 15>>* out_trace = nullptr
) {
    // Lander physical parameters (DM100-M Mars EDL variant: Methalox 3->1 center engine)
    constexpr double kIspMars = 352.0;          // Vacuum-like 610 Pa Martian ambient
    constexpr double kSingleMaxThrustN = 220'000.0;
    constexpr double kSingleMinThrustN = 20'000.0;
    constexpr double kRefAreaM2 = 7.55;         // 1.55 m radius cylinder
    constexpr double kBodyLenM = 24.0;
    constexpr double kBodyRadM = 1.55;
    constexpr double kFootOffsetM = 9.5;        // CoM height above deployed feet
    constexpr double kDt = 0.01;                // 100 Hz RK4
    constexpr double kMaxTimeS = 190.0;

    MarsState6Dof st{};
    st.pos = sc.init_pos_enu_m;
    st.vel = sc.init_vel_enu_m_s;
    st.prop_kg = sc.init_propellant_kg;

    // Align initial attitude retrograde to entry airspeed
    const Vec3 v0_air = v3_sub(st.vel, mars_wind_at(st.pos[2], 0.0, sc));
    const Vec3 retro0 = v3_scale(v0_air, -1.0 / std::max(norm3(v0_air), 1e-6));
    st.quat = coords::pointing_dir_to_quat_wxyz(retro0);
    st.omega = {0.0, 0.0, 0.0};

    SplitMix64Mars rng(sc.seed ^ 0x4D415253535250ULL);

    MarsSrpResultCpp res{};
    double tps_temp_k = 215.0;
    bool srp_ignited = false;
    bool terminal_single = false;
    double cmd_thrust_n = 0.0;
    Vec3 cmd_dir_w = retro0;
    int phase_id = 0;  // 0=SupersonicEntry, 1=SRP3Engine, 2=SubsonicTerminal1Engine

    // Hold 50 Hz GNC commands across two 100 Hz RK4 substeps
    const int max_steps = static_cast<int>(kMaxTimeS / kDt);
    const double lat_rad = deg2rad(sc.latitude_deg);
    const Vec3 omega_mars_enu{
        0.0, kMarsOmegaRadS * std::cos(lat_rad), kMarsOmegaRadS * std::sin(lat_rad)
    };

    for (int step = 0; step < max_steps; ++step) {
        const double t = step * kDt;
        const double h_foot = st.pos[2] - kFootOffsetM;
        const auto atmo = mars_atmosphere_at(std::max(0.0, h_foot), sc.density_scale);
        const Vec3 wind_w = mars_wind_at(std::max(0.0, h_foot), t, sc);
        const Vec3 v_air = v3_sub(st.vel, wind_w);
        const double v_air_mag = norm3(v_air);
        const double mach = v_air_mag / std::max(atmo.speed_of_sound_m_s, 1.0);
        const double q_pa = 0.5 * atmo.density_kg_m3 * v_air_mag * v_air_mag;
        const double mass = sc.dry_mass_kg + std::max(0.0, st.prop_kg);
        const double g_loc = mars_gravity_at(std::max(0.0, h_foot));

        res.peak_mach = std::max(res.peak_mach, mach);
        res.peak_dynamic_pressure_pa = std::max(res.peak_dynamic_pressure_pa, q_pa);

        // Mars CO2 Sutton-Graves entry heat flux & 1D TPS temperature
        const double q_dot_w_m2 =
            kMarsSuttonGravesK * std::sqrt(atmo.density_kg_m3 / 1.55) *
            (v_air_mag * v_air_mag * v_air_mag);
        res.peak_heat_flux_w_m2 = std::max(res.peak_heat_flux_w_m2, q_dot_w_m2);
        const double q_rad = 0.85 * 5.670374419e-8 *
                             (std::pow(tps_temp_k, 4.0) - std::pow(atmo.temperature_k, 4.0));
        tps_temp_k = clamp_val(
            tps_temp_k + kDt * (q_dot_w_m2 - q_rad) / (18.5 * 950.0), 140.0, 2600.0
        );
        res.peak_tps_temp_k = std::max(res.peak_tps_temp_k, tps_temp_k);

        // Check ground contact (Mars regolith touchdown)
        if (h_foot <= 0.0 && st.vel[2] < 0.0) {
            const Mat3 r_wb_td = coords::quat_to_rotmat(st.quat);
            const double cos_t = clamp_val(r_wb_td[8], -1.0, 1.0);
            res.flight_time_s = t;
            res.touchdown_pos_err_m = std::hypot(st.pos[0], st.pos[1]);
            res.touchdown_vz_m_s = std::max(0.0, -st.vel[2]);
            res.touchdown_vh_m_s = std::hypot(st.vel[0], st.vel[1]);
            res.touchdown_tilt_deg = rad2deg(std::acos(cos_t));
            res.touchdown_rate_deg_s = rad2deg(norm3(st.omega));
            res.propellant_remaining_kg = std::max(0.0, st.prop_kg);
            res.propellant_used_fraction =
                1.0 - res.propellant_remaining_kg / std::max(sc.init_propellant_kg, 1.0);
            res.final_pos_enu_m = st.pos;

            const bool soft_ok =
                res.touchdown_pos_err_m <= 2.0 && res.touchdown_vz_m_s <= 1.5 &&
                res.touchdown_vh_m_s <= 0.5 &&
                res.touchdown_tilt_deg <= 3.0 + sc.regolith_slope_deg &&
                res.touchdown_rate_deg_s <= 2.0 && res.peak_decel_g <= 5.5 &&
                res.peak_tps_temp_k <= 1'550.0 && res.srp_ignition_mach >= 1.5 &&
                res.propellant_remaining_kg >= 500.0;
            res.passed = soft_ok;
            res.catastrophic =
                (res.touchdown_vz_m_s > 6.0 || res.touchdown_tilt_deg > 18.0 ||
                 res.touchdown_pos_err_m > 100.0);
            res.outcome = res.catastrophic ? "mars_crash" : "mars_landed";
            break;
        }

        // 50 Hz Causal Mars EDL GNC update (every 2 steps)
        if ((step % 2) == 0) {
            // Causal Mars TRN + IMU noisy state observation (dust increases optical noise)
            const double dust_n =
                sc.sensor_noise_scale * (1.0 + 0.5 * clamp_val(sc.dust_opacity_tau - 0.5, 0.0, 2.5));
            const double pos_sig = (h_foot < 150.0) ? (0.015 * dust_n) : (0.12 * dust_n);
            const double vel_sig = (h_foot < 150.0) ? (0.010 * dust_n) : (0.05 * dust_n);
            const Vec3 p_est{
                st.pos[0] + pos_sig * rng.next_normal(),
                st.pos[1] + pos_sig * rng.next_normal(),
                std::max(0.0, h_foot + 0.015 * dust_n * rng.next_normal()),
            };
            const Vec3 v_est{
                st.vel[0] + vel_sig * rng.next_normal(),
                st.vel[1] + vel_sig * rng.next_normal(),
                st.vel[2] + vel_sig * rng.next_normal(),
            };

            const double spd_est = norm3(v_est);
            const double a_srp3_nom = 0.72 * (3.0 * kSingleMaxThrustN) / std::max(mass, 1.0);
            const double stop_dist = (spd_est * spd_est) / (2.0 * std::max(a_srp3_nom - g_loc, 4.0));
            const double range_to_pad = std::hypot(std::hypot(p_est[0], p_est[1]), p_est[2]);

            // Trigger Supersonic Retro-Propulsion ignition when stopping range meets pad range
            if (!srp_ignited && (range_to_pad <= 1.55 * stop_dist + 1'500.0 || p_est[2] <= 5'800.0)) {
                srp_ignited = true;
                phase_id = 1;
                res.srp_ignition_mach = mach;
                res.srp_ignition_alt_m = h_foot;
            }
            const double r_xy_est = std::hypot(p_est[0], p_est[1]);
            const double v_xy_est = std::hypot(v_est[0], v_est[1]);
            if (srp_ignited && !terminal_single &&
                (p_est[2] <= 280.0 && r_xy_est <= 18.0 && v_xy_est <= 3.5)) {
                terminal_single = true;
                phase_id = 2;
            }
            if (srp_ignited && !terminal_single && p_est[2] <= 45.0) {
                terminal_single = true;
                phase_id = 2;
            }

            if (!srp_ignited) {
                // Phase 1: Supersonic aerodynamic bank/retrograde hold
                cmd_thrust_n = 0.0;
                const Vec3 retro_e = v3_scale(v_est, -1.0 / std::max(spd_est, 1.0));
                cmd_dir_w = retro_e;
            } else if (!terminal_single) {
                // Phase 2: 3->1 Engine Supersonic Retro-Propulsion (ZEM/ZEV + altitude-hold divert)
                const int n_eng =
                    ((spd_est > 155.0 && v_est[2] < -35.0) || (p_est[2] < 520.0 && v_est[2] < -55.0))
                        ? 3
                        : 1;
                const bool hold_divert = (p_est[2] < 620.0 && (r_xy_est > 16.0 || v_xy_est > 3.2));
                Vec3 a_cmd{0.0, 0.0, g_loc};
                if (hold_divert) {
                    // Decoupled Mars altitude-hold PD + critically damped horizontal divert to (0,0)
                    const double z_hold = 240.0;
                    const double az_hold = clamp_val(
                        g_loc + 0.14 * (z_hold - p_est[2]) - 1.05 * v_est[2], 0.35 * g_loc, 16.0
                    );
                    Vec2 v_des{0.0, 0.0};
                    if (r_xy_est > 0.25) {
                        const double v_mag = std::min(32.0, std::sqrt(2.0 * 1.8 * r_xy_est));
                        v_des[0] = -v_mag * (p_est[0] / r_xy_est);
                        v_des[1] = -v_mag * (p_est[1] / r_xy_est);
                    }
                    double ax = 1.35 * (v_des[0] - v_est[0]);
                    double ay = 1.35 * (v_des[1] - v_est[1]);
                    const double a_xy_n = std::hypot(ax, ay);
                    const double a_xy_cap = std::min(9.5, az_hold * std::tan(deg2rad(42.0)));
                    if (a_xy_n > a_xy_cap && a_xy_n > 1e-9) {
                        ax *= a_xy_cap / a_xy_n;
                        ay *= a_xy_cap / a_xy_n;
                    }
                    a_cmd = {ax, ay, az_hold};
                } else {
                    const double z_gate = 120.0;
                    const double vz_gate = -12.0;
                    const Vec3 p_gate{0.0, 0.0, z_gate};
                    const Vec3 v_gate{0.0, 0.0, vz_gate};
                    const Vec3 dp = v3_sub(p_gate, p_est);
                    const Vec3 dv = v3_sub(v_gate, v_est);
                    const double t_go_z =
                        2.0 * std::max(0.0, p_est[2] - z_gate) /
                        std::max(-v_est[2] - vz_gate, 14.0);
                    const double t_go_xy = 2.0 * r_xy_est / std::max(v_xy_est + 6.0, 8.0);
                    const double t_go = clamp_val(std::max(t_go_z, t_go_xy), 4.5, 62.0);
                    // Exact minimum-effort ZEM/ZEV acceleration + Mars gravity compensation
                    a_cmd = {
                        6.0 * (dp[0] - v_est[0] * t_go) / (t_go * t_go) - 2.0 * dv[0] / t_go,
                        6.0 * (dp[1] - v_est[1] * t_go) / (t_go * t_go) - 2.0 * dv[1] / t_go,
                        std::max(
                            0.25 * g_loc,
                            6.0 * (dp[2] - v_est[2] * t_go) / (t_go * t_go) - 2.0 * dv[2] / t_go +
                                g_loc
                        ),
                    };
                }
                // Enforce structural axial decel ceiling <= 4.2 Earth-g
                const double a_mag = norm3(a_cmd);
                const double a_cap = std::min(4.2 * kG0, (n_eng * kSingleMaxThrustN) / mass);
                const double a_min = (n_eng * kSingleMinThrustN) / mass;
                const double a_clamped = clamp_val(a_mag, a_min, a_cap);
                cmd_thrust_n = (st.prop_kg > 1.0) ? (a_clamped * mass) : 0.0;
                if (a_mag > 1e-6) {
                    cmd_dir_w = v3_scale(a_cmd, 1.0 / a_mag);
                }
            } else {
                // Phase 3: 1-Engine Subsonic Pinpoint Terminal Guidance (0.38g Hoverslam)
                const double h_c = std::max(0.0, p_est[2]);
                const double v_td = 0.65;
                const double a_v_nom = 1.40;  // gentle vertical braking under 0.38g
                const double v_ref_down =
                    (h_c <= 14.0)
                        ? (v_td + (std::sqrt(v_td * v_td + 2.0 * a_v_nom * 14.0) - v_td) *
                                      (h_c / 14.0))
                        : std::sqrt(v_td * v_td + 2.0 * a_v_nom * h_c);
                const double vz_down = -v_est[2];
                const double az_net =
                    clamp_val(a_v_nom * smoothstep(h_c / 8.0) + 2.2 * (vz_down - v_ref_down),
                              -1.4, 14.0);
                const double az_cmd = std::max(0.50 * g_loc, az_net + g_loc);

                // Lateral pinpoint PD -> vertical-body align below 6 m
                const double t_rem = 2.0 * h_c / std::max(vz_down + v_td, 1.2);
                Vec2 a_xy{0.0, 0.0};
                if (h_c > 6.0) {
                    const double t_al = clamp_val(t_rem, 2.2, 22.0);
                    a_xy = {
                        -6.5 * p_est[0] / (t_al * t_al) - 5.4 * v_est[0] / t_al,
                        -6.5 * p_est[1] / (t_al * t_al) - 5.4 * v_est[1] / t_al,
                    };
                } else if (h_c > 2.2) {
                    const double fade = smoothstep((h_c - 2.2) / 3.8);
                    a_xy = {
                        fade * (-0.30 * p_est[0] - 2.0 * v_est[0]),
                        fade * (-0.30 * p_est[1] - 2.0 * v_est[1]),
                    };
                } else {
                    a_xy = {0.0, 0.0};
                }
                const double max_tilt_rad =
                    (h_c < 6.0) ? deg2rad(2.2) : deg2rad(24.0 * smoothstep((h_c - 5.0) / 18.0) + 2.2);
                const double max_a_xy = az_cmd * std::tan(max_tilt_rad);
                const double a_xy_n = std::hypot(a_xy[0], a_xy[1]);
                if (a_xy_n > max_a_xy && a_xy_n > 1e-9) {
                    a_xy[0] *= max_a_xy / a_xy_n;
                    a_xy[1] *= max_a_xy / a_xy_n;
                }
                const Vec3 a_tot{a_xy[0], a_xy[1], az_cmd};
                const double a_tot_n = norm3(a_tot);
                const double t_raw = a_tot_n * mass;
                cmd_thrust_n =
                    (st.prop_kg > 1.0)
                        ? clamp_val(t_raw, kSingleMinThrustN, kSingleMaxThrustN)
                        : 0.0;
                if (a_tot_n > 1e-6) {
                    cmd_dir_w = v3_scale(a_tot, 1.0 / a_tot_n);
                }
            }
        }

        // Record 10 Hz replay trace if requested
        if (out_trace != nullptr && (step % 10) == 0) {
            out_trace->push_back({
                t, st.pos[0], st.pos[1], st.pos[2],
                st.vel[0], st.vel[1], st.vel[2],
                st.quat[0], st.quat[1], st.quat[2], st.quat[3],
                cmd_thrust_n / (3.0 * kSingleMaxThrustN), mach, tps_temp_k,
                static_cast<double>(phase_id),
            });
        }

        // Compute 6DOF derivative function for RK4
        const double thr_act =
            (st.prop_kg > 0.0) ? (cmd_thrust_n * sc.thrust_scale) : 0.0;
        const Vec4 q_des = coords::pointing_dir_to_quat_wxyz(cmd_dir_w);

        auto deriv = [&](const MarsState6Dof& s_in, double t_in, double& out_g, double& out_srp_m) {
            MarsState6Dof ds{};
            const double h_in = std::max(0.0, s_in.pos[2] - kFootOffsetM);
            const auto a_in = mars_atmosphere_at(h_in, sc.density_scale);
            const Vec3 w_in = mars_wind_at(h_in, t_in, sc);
            const Vec3 va = v3_sub(s_in.vel, w_in);
            const double va_mag = norm3(va);
            const double m_in = va_mag / std::max(a_in.speed_of_sound_m_s, 1.0);
            const double q_in = 0.5 * a_in.density_kg_m3 * va_mag * va_mag;
            const double m_tot = sc.dry_mass_kg + std::max(0.0, s_in.prop_kg);
            const Mat3 r_wb = coords::quat_to_rotmat(s_in.quat);
            const Vec3 zb_w{r_wb[2], r_wb[5], r_wb[8]};

            // Thrust + Mars SRP bow-shock drag interaction
            const double t_now = (s_in.prop_kg > 0.0) ? thr_act : 0.0;
            const double c_t = (q_in > 1.0) ? (t_now / (q_in * kRefAreaM2)) : 0.0;
            const double srp_mult = mars_srp_drag_multiplier(m_in, c_t);
            out_srp_m = srp_mult;
            const double cd0 = 0.85 + 0.60 * std::exp(-((m_in - 1.15) * (m_in - 1.15)) / 0.12) +
                               0.30 * smoothstep((m_in - 1.2) / 0.8);
            const Vec3 f_drag =
                (va_mag > 1e-6)
                    ? v3_scale(va, -q_in * kRefAreaM2 * cd0 * srp_mult / va_mag)
                    : Vec3{0.0, 0.0, 0.0};
            const Vec3 f_thr = v3_scale(zb_w, t_now);
            const Vec3 f_non_g = v3_add(f_drag, f_thr);
            out_g = norm3(f_non_g) / std::max(m_tot * kG0, 1.0);

            const double g_in = mars_gravity_at(h_in);
            const Vec3 a_cor = v3_scale(cross3(omega_mars_enu, s_in.vel), -2.0);
            ds.pos = s_in.vel;
            ds.vel = {
                f_non_g[0] / m_tot + a_cor[0],
                f_non_g[1] / m_tot + a_cor[1],
                f_non_g[2] / m_tot - g_in + a_cor[2],
            };

            // Attitude TVC + RCS closed-loop torque + SRP bow-shock buffet disturbance
            const Vec4 q_err = coords::quat_multiply_wxyz(
                coords::quat_conjugate_wxyz(s_in.quat), q_des
            );
            const double sign_e = (q_err[0] >= 0.0) ? 1.0 : -1.0;
            const Vec3 e_vec{
                2.0 * sign_e * q_err[1], 2.0 * sign_e * q_err[2], 2.0 * sign_e * q_err[3]
            };
            const double i_lat = m_tot * (kBodyLenM * kBodyLenM / 12.0 + kBodyRadM * kBodyRadM / 4.0);
            const double i_roll = 0.5 * m_tot * kBodyRadM * kBodyRadM;
            const double wn = (t_now > 1'000.0) ? 2.6 : 1.5;
            const double zeta = 0.92;
            const double buf_scale =
                q_in * smoothstep((m_in - 0.9) / 0.6) * (t_now > 1'000.0 ? 0.35 : 0.08);
            const Vec3 tau_buf{
                buf_scale * std::sin(11.3 * t_in + 0.5),
                buf_scale * std::cos(9.7 * t_in + 1.1),
                0.0,
            };
            const Vec3 tau_ctrl{
                i_lat * (wn * wn * e_vec[0] - 2.0 * zeta * wn * s_in.omega[0]),
                i_lat * (wn * wn * e_vec[1] - 2.0 * zeta * wn * s_in.omega[1]),
                i_roll * (1.8 * 1.8 * e_vec[2] - 2.0 * 0.9 * 1.8 * s_in.omega[2]),
            };
            const double tau_cap = (t_now > 1'000.0) ? 900'000.0 : 120'000.0;
            ds.omega = {
                (clamp_val(tau_ctrl[0], -tau_cap, tau_cap) + tau_buf[0]) / i_lat,
                (clamp_val(tau_ctrl[1], -tau_cap, tau_cap) + tau_buf[1]) / i_lat,
                clamp_val(tau_ctrl[2], -50'000.0, 50'000.0) / i_roll,
            };
            const double ox = s_in.omega[0], oy = s_in.omega[1], oz = s_in.omega[2];
            const double qw = s_in.quat[0], qx = s_in.quat[1], qy = s_in.quat[2], qz = s_in.quat[3];
            ds.quat = {
                0.5 * (-qx * ox - qy * oy - qz * oz),
                0.5 * (qw * ox + qy * oz - qz * oy),
                0.5 * (qw * oy - qx * oz + qz * ox),
                0.5 * (qw * oz + qx * oy - qy * ox),
            };
            ds.prop_kg = (t_now > 0.0) ? (-t_now / (kIspMars * kG0)) : 0.0;
            return ds;
        };

        auto add_s = [](const MarsState6Dof& a, const MarsState6Dof& b, double sc_k) {
            MarsState6Dof out{};
            out.pos = v3_add(a.pos, v3_scale(b.pos, sc_k));
            out.vel = v3_add(a.vel, v3_scale(b.vel, sc_k));
            out.quat = {
                a.quat[0] + b.quat[0] * sc_k,
                a.quat[1] + b.quat[1] * sc_k,
                a.quat[2] + b.quat[2] * sc_k,
                a.quat[3] + b.quat[3] * sc_k,
            };
            out.quat = coords::normalize_quat_wxyz(out.quat, true);
            out.omega = v3_add(a.omega, v3_scale(b.omega, sc_k));
            out.prop_kg = std::max(0.0, a.prop_kg + b.prop_kg * sc_k);
            return out;
        };

        double g1 = 0.0, g2 = 0.0, g3 = 0.0, g4 = 0.0;
        double sm1 = 1.0, sm2 = 1.0, sm3 = 1.0, sm4 = 1.0;
        const auto k1 = deriv(st, t, g1, sm1);
        const auto k2 = deriv(add_s(st, k1, 0.5 * kDt), t + 0.5 * kDt, g2, sm2);
        const auto k3 = deriv(add_s(st, k2, 0.5 * kDt), t + 0.5 * kDt, g3, sm3);
        const auto k4 = deriv(add_s(st, k3, kDt), t + kDt, g4, sm4);

        res.peak_decel_g = std::max(res.peak_decel_g, g1);
        if (srp_ignited) {
            res.min_srp_drag_mult = std::min(res.min_srp_drag_mult, sm1);
        }

        for (std::size_t i = 0; i < 3; ++i) {
            st.pos[i] += (kDt / 6.0) * (k1.pos[i] + 2.0 * k2.pos[i] + 2.0 * k3.pos[i] + k4.pos[i]);
            st.vel[i] += (kDt / 6.0) * (k1.vel[i] + 2.0 * k2.vel[i] + 2.0 * k3.vel[i] + k4.vel[i]);
            st.omega[i] +=
                (kDt / 6.0) * (k1.omega[i] + 2.0 * k2.omega[i] + 2.0 * k3.omega[i] + k4.omega[i]);
        }
        for (std::size_t i = 0; i < 4; ++i) {
            st.quat[i] +=
                (kDt / 6.0) * (k1.quat[i] + 2.0 * k2.quat[i] + 2.0 * k3.quat[i] + k4.quat[i]);
        }
        st.quat = coords::normalize_quat_wxyz(st.quat, true);
        st.prop_kg = std::max(
            0.0,
            st.prop_kg +
                (kDt / 6.0) * (k1.prop_kg + 2.0 * k2.prop_kg + 2.0 * k3.prop_kg + k4.prop_kg)
        );
    }

    if (res.outcome == "unknown") {
        res.outcome = "mars_timeout";
        res.catastrophic = true;
        res.passed = false;
        res.final_pos_enu_m = st.pos;
        res.propellant_remaining_kg = std::max(0.0, st.prop_kg);
    }
    return res;
}

}  // namespace dm100::v40
