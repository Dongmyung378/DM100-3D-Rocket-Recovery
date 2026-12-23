#pragma once

/// Pure ISO C++20 Real-World Launch, Propulsion, Aero-Thermal & FTS Kernels (DM100 3D v3.2.0).
///
/// Exact IEEE-754 float64 mirror of `src/dm100_3d/physics/v32_realism.py`.
/// Zero dynamic heap allocations, zero MuJoCo dependency.
///
/// Subsystems:
///   1. Transonic Mach 0.85..1.25 CP nonlinear excursion + bounded transonic buffet moment.
///   2. 1-Mode longitudinal POGO propulsion-structure coupling ODE (14..22 Hz).
///   3. 1D radiation/convection-cooled TPS cumulative heat-load temperature + Ti grid-fin expansion.
///   4. Zero-g coast Ullage propellant settling state + vapor-ingestion thrust cavitation model.
///   5. Exact tilted hull-to-launch-tower 3D geometric clearance check (36 m steel tower).
///   6. Real-time powered-ascent ballistic IIP cross-track FTS safety corridor monitor.

#include <algorithm>
#include <cmath>

#include "dm100/linalg.hpp"

namespace dm100::v32 {

// ---------------------------------------------------------------------------
// 1. Transonic Mach 0.85..1.25 Nonlinear CP Shift & Buffet Moment
// ---------------------------------------------------------------------------
[[nodiscard]] inline double compute_transonic_cp_shift_m(
    double mach, double shift_amplitude_m, bool upper_attached
) noexcept {
    if (std::abs(shift_amplitude_m) <= 1e-12 || mach < 0.65 || mach > 1.65) {
        return 0.0;
    }
    const double dm = (mach - 1.02) / 0.14;
    const double env = std::exp(-(dm * dm));
    // During ascent (nose-first) shock travel shifts CP aft (-z_b); during tail-first descent
    // transonic base-wake shifts CP slightly forward (+z_b) with lower amplitude.
    const double sign = upper_attached ? -1.0 : 0.55;
    return sign * shift_amplitude_m * env;
}

[[nodiscard]] inline Vec3 compute_transonic_buffet_torque_nm(
    double mach,
    double q_pa,
    double body_radius_m,
    double body_length_m,
    double time_s,
    double shift_amplitude_m
) noexcept {
    if (std::abs(shift_amplitude_m) <= 1e-12 || q_pa < 500.0 || mach < 0.72 || mach > 1.45) {
        return {0.0, 0.0, 0.0};
    }
    const double dm = (mach - 0.98) / 0.13;
    const double env = std::exp(-(dm * dm));
    const double area = kPi * body_radius_m * body_radius_m;
    const double amp = 0.0022 * q_pa * area * body_length_m * env;
    // Deterministic multi-tone transonic buffet (5.2 / 7.9 Hz) — zero RNG consumption
    const double bx = amp * (0.62 * std::sin(2.0 * kPi * 5.2 * time_s + 0.4) +
                             0.38 * std::sin(2.0 * kPi * 7.9 * time_s + 1.9));
    const double by = amp * (0.58 * std::cos(2.0 * kPi * 5.7 * time_s + 1.1) +
                             0.42 * std::sin(2.0 * kPi * 8.3 * time_s + 2.7));
    return {bx, by, 0.0};
}

// ---------------------------------------------------------------------------
// 2. 1-Mode Longitudinal POGO Propulsion-Structure Coupling ODE (14..22 Hz)
// ---------------------------------------------------------------------------
struct PogoStepOut {
    double delta_thrust_n{0.0};
    double accel_axial_m_s2{0.0};
    double pogo_g{0.0};
};

class PogoOscillatorCpp {
public:
    double freq_hz{17.5};
    double damping_zeta{0.065};
    double coupling_gain{0.025};
    double q_m{0.0};
    double qdot_m_s{0.0};
    double prev_thrust_n{0.0};
    double peak_pogo_g{0.0};
    // L1.4: NASA SP-8055 2-DOF Rubin Coupled POGO (feedline hydraulic-acoustic mode + He suppressor)
    bool use_rubin_v70{false};
    bool accumulator_enabled{true};
    double p_feed_pa{0.0};
    double pdot_feed_pa_s{0.0};
    double last_struct_freq_hz{17.5};

    void reset(
        double f_hz = 17.5,
        double zeta = 0.065,
        double gain = 0.025,
        bool rubin_v70 = false,
        bool acc_enabled = true
    ) noexcept {
        freq_hz = clamp_val(f_hz, 8.0, 35.0);
        damping_zeta = clamp_val(zeta, 0.015, 0.30);
        coupling_gain = clamp_val(gain, 0.0, 0.15);
        use_rubin_v70 = rubin_v70;
        accumulator_enabled = acc_enabled;
        q_m = 0.0;
        qdot_m_s = 0.0;
        prev_thrust_n = 0.0;
        peak_pogo_g = 0.0;
        p_feed_pa = 0.0;
        pdot_feed_pa_s = 0.0;
        last_struct_freq_hz = freq_hz;
    }

    [[nodiscard]] PogoStepOut step(
        double dt_s, double thrust_n, double mass_kg, double throttle, double time_s
    ) noexcept {
        const double m = std::max(mass_kg, 5'000.0);
        if (use_rubin_v70) {
            // L1.4: Mass-coupled longitudinal structural mode sweeping 13.0 Hz (100 t) -> 28.0 Hz (20 t)
            const double fill_f = clamp_val((m - 20'000.0) / 80'000.0, 0.0, 1.0);
            const double f_str = 28.0 - 15.0 * fill_f;
            last_struct_freq_hz = f_str;
            const double wn_s = 2.0 * kPi * f_str;
            // LOX feedline hydraulic-acoustic mode (f_hyd ~ 19.5 Hz bare -> 11.2 Hz w/ He POGO suppressor)
            const double f_hyd = accumulator_enabled ? 11.2 : 19.5;
            const double wn_h = 2.0 * kPi * f_hyd;
            const double zeta_h = accumulator_enabled ? 0.24 : 0.055;
            const double zeta_s = std::max(0.022, damping_zeta);

            const double d_thr = (thrust_n - prev_thrust_n) / std::max(dt_s, 1e-4);
            prev_thrust_n = thrust_n;
            const double drive_s =
                (throttle > 0.02) ? (0.00010 * coupling_gain * d_thr / m) : 0.0;

            const int n_sub = std::max(2, static_cast<int>(std::ceil(dt_s / 0.0015)));
            const double h = dt_s / static_cast<double>(n_sub);
            double qddot = 0.0;
            const double pump_gain = (throttle > 0.02) ? (0.012 * coupling_gain * thrust_n) : 0.0;
            const double m_modal = 0.28 * m;
            for (int k = 0; k < n_sub; ++k) {
                // Coupled Rubin 2-DOF equations:
                // 1) Structure: q'' + 2*z_s*w_s*q' + w_s^2*q = drive_s + (A_p / m_modal) * p_feed
                // 2) Feedline:  p'' + 2*z_h*w_h*p' + w_h^2*p = rho_lox * L_line * w_h^2 * q''
                const double f_hyd_on_str = (pump_gain / m_modal) * (p_feed_pa * 1e-5);
                qddot = drive_s + f_hyd_on_str - 2.0 * zeta_s * wn_s * qdot_m_s - wn_s * wn_s * q_m;
                const double p_drive = (throttle > 0.02) ? (1'141.0 * 7.5 * wn_h * wn_h * qddot) : 0.0;
                const double pddot =
                    p_drive - 2.0 * zeta_h * wn_h * pdot_feed_pa_s - wn_h * wn_h * p_feed_pa;
                qdot_m_s = clamp_val(qdot_m_s + qddot * h, -1.5, 1.5);
                q_m = clamp_val(q_m + qdot_m_s * h, -0.015, 0.015);
                pdot_feed_pa_s = clamp_val(pdot_feed_pa_s + pddot * h, -8.0e6, 8.0e6);
                p_feed_pa = clamp_val(p_feed_pa + pdot_feed_pa_s * h, -1.5e5, 1.5e5);
            }
            const double a_ax = clamp_val(qddot, -10.0, 10.0);
            const double pogo_g = std::abs(a_ax) / kG0;
            if (pogo_g > peak_pogo_g) {
                peak_pogo_g = pogo_g;
            }
            const double max_dt = 0.04 * thrust_n;
            const double dt_pogo =
                (throttle > 0.02 && thrust_n > 1.0)
                    ? clamp_val(0.018 * thrust_n * (p_feed_pa / 100'000.0), -max_dt, max_dt)
                    : 0.0;
            return {dt_pogo, a_ax, pogo_g};
        }
        const double wn = 2.0 * kPi * freq_hz;
        // Effective accumulator damping slightly reduced during high-throttle flight
        const double zeta_eff = std::max(0.015, damping_zeta - 0.12 * coupling_gain * throttle);
        // Excitations: thrust transients (dT/dt) + combustion pressure acoustic micro-ripple
        const double d_thr = (thrust_n - prev_thrust_n) / std::max(dt_s, 1e-4);
        prev_thrust_n = thrust_n;
        const double a_drive =
            (throttle > 0.02)
                ? (coupling_gain *
                   (0.00018 * d_thr / m +
                    0.045 * (thrust_n / m) *
                        (0.65 * std::sin(wn * time_s + 0.3) +
                         0.35 * std::cos(1.13 * wn * time_s + 1.2))))
                : 0.0;

        // Exact semi-implicit substeps (dt <= 0.002 s => wn*dt <= 0.28 << 2.0 stable)
        const int n_sub = (dt_s > 0.0025) ? std::max(2, static_cast<int>(std::ceil(dt_s / 0.002))) : 1;
        const double h = dt_s / static_cast<double>(n_sub);
        double qddot = 0.0;
        for (int k = 0; k < n_sub; ++k) {
            qddot = a_drive - 2.0 * zeta_eff * wn * qdot_m_s - wn * wn * q_m;
            qdot_m_s += qddot * h;
            q_m += qdot_m_s * h;
            q_m = clamp_val(q_m, -0.02, 0.02);
            qdot_m_s = clamp_val(qdot_m_s, -2.5, 2.5);
        }

        const double a_ax = clamp_val(qddot, -12.0, 12.0);
        const double pogo_g = std::abs(a_ax) / kG0;
        if (pogo_g > peak_pogo_g) {
            peak_pogo_g = pogo_g;
        }
        const double max_dt = 0.05 * thrust_n;
        const double dt_pogo =
            (throttle > 0.02 && thrust_n > 1.0)
                ? clamp_val(coupling_gain * 4.5 * thrust_n * qdot_m_s, -max_dt, max_dt)
                : 0.0;
        return {dt_pogo, a_ax, pogo_g};
    }
};

// ---------------------------------------------------------------------------
// 3. 1D TPS Cumulative Heat-Load Temperature & Titanium Grid-Fin Thermal Scale
// ---------------------------------------------------------------------------
struct TpsStepOut {
    double temp_k{288.15};
    double total_heat_load_mj_m2{0.0};
    double fin_thermal_scale{1.0};
};

class TpsThermalModelCpp {
public:
    static constexpr double kStefanBoltzmann = 5.670374419e-8;
    double heat_capacity_j_m2_k{18'500.0};
    double emissivity{0.85};
    double temp_k{288.15};
    double peak_temp_k{288.15};
    double total_heat_load_j_m2{0.0};

    void reset(double t_init_k = 288.15) noexcept {
        temp_k = t_init_k;
        peak_temp_k = t_init_k;
        total_heat_load_j_m2 = 0.0;
    }

    [[nodiscard]] TpsStepOut step(
        double dt_s,
        double heat_flux_w_m2,
        double t_amb_k,
        double q_pa,
        double mach = 0.0,
        double throttle_total = 0.0,
        bool upper_attached = true
    ) noexcept {
        const auto sstep = [](double x) noexcept -> double {
            const double u = clamp_val(x, 0.0, 1.0);
            return u * u * (3.0 - 2.0 * u);
        };
        const double t_a = clamp_val(t_amb_k, 180.0, 330.0);
        const double m = std::max(0.0, mach);
        const double q_dyn = std::max(0.0, q_pa);
        const double thr = clamp_val(throttle_total, 0.0, 1.0);

        // 1. Local aft-skirt / nozzle-rim supersonic stagnation intensification (R_eff ~ 0.25 m)
        const double q_aero =
            std::max(0.0, heat_flux_w_m2) * (1.0 + 1.5 * sstep((m - 0.8) / 1.2));
        // 2. Methalox base plume radiation + SRP retro-plume recirculation (zero in vacuum)
        const double q_plume_rad = 42'000.0 * thr;
        double q_srp_recirc = 0.0;
        if ((!upper_attached) && thr > 0.01 && m > 0.8 && q_dyn > 1.0) {
            q_srp_recirc = 380'000.0 * std::min(1.0, thr / 0.42) * sstep((m - 0.8) / 1.5) *
                           sstep(q_dyn / 2'800.0);
        }
        const double q_in = q_aero + q_plume_rad + q_srp_recirc;
        total_heat_load_j_m2 += q_in * dt_s;

        // 3. Radiative cooling + turbulent convection toward adiabatic recovery wall temp T_aw
        const double t_aw = clamp_val(t_a * (1.0 + 0.178 * m * m), 180.0, 3'500.0);
        const double t4 = temp_k * temp_k * temp_k * temp_k;
        const double ta4 = t_a * t_a * t_a * t_a;
        const double q_rad = emissivity * kStefanBoltzmann * (t4 - ta4);
        const double h_conv = 0.11 * std::sqrt(q_dyn);
        const double q_conv = h_conv * (temp_k - t_aw);
        const double dtemp = ((q_in - q_rad - q_conv) / heat_capacity_j_m2_k) * dt_s;
        temp_k = clamp_val(temp_k + dtemp, 180.0, 3'500.0);
        if (temp_k > peak_temp_k) {
            peak_temp_k = temp_k;
        }
        // Forged titanium grid-fin thermal expansion / modulus softening above 600 K (<= 4%)
        const double hot_frac = clamp_val((temp_k - 600.0) / 900.0, 0.0, 1.0);
        const double fin_scale = 1.0 - 0.04 * hot_frac;
        return {temp_k, total_heat_load_j_m2 * 1e-6, fin_scale};
    }
};

// ---------------------------------------------------------------------------
// 4. Zero-g Coast Ullage Propellant Settling & Vapor Ingestion Model
// ---------------------------------------------------------------------------
struct UllageStepOut {
    double settled_fraction{1.0};
    double thrust_mult{1.0};
    int vapor_ingestion_events{0};
};

class UllageSettlingCpp {
public:
    double min_dv_m_s{0.12};
    double zero_g_coast_s{0.0};
    double settled_dv_m_s{1.0};
    double settled_fraction{1.0};
    double cavitation_timer_s{0.0};
    bool was_lit{false};
    int vapor_ingestion_events{0};
    int ullage_burns_completed{0};
    bool ullage_in_progress{false};

    void reset(double min_dv = 0.12) noexcept {
        min_dv_m_s = std::max(0.02, min_dv);
        zero_g_coast_s = 0.0;
        settled_dv_m_s = min_dv_m_s;
        settled_fraction = 1.0;
        cavitation_timer_s = 0.0;
        was_lit = false;
        vapor_ingestion_events = 0;
        ullage_burns_completed = 0;
        ullage_in_progress = false;
    }

    [[nodiscard]] UllageStepOut step(
        double dt_s,
        double axial_nongrav_accel_m_s2,
        double throttle_cmd,
        double q_pa,
        bool on_pad,
        double ullage_thrust_n
    ) noexcept {
        if (on_pad) {
            settled_dv_m_s = min_dv_m_s;
            settled_fraction = 1.0;
            zero_g_coast_s = 0.0;
            cavitation_timer_s = 0.0;
            was_lit = (throttle_cmd > 0.02);
            return {1.0, 1.0, vapor_ingestion_events};
        }

        const bool main_lit = (throttle_cmd > 0.02);
        const bool aero_settled = (q_pa >= 350.0);
        const double a_settle = std::max(0.0, axial_nongrav_accel_m_s2);

        // Detect main-engine restart with unsettled propellant BEFORE crediting main thrust settling
        if (main_lit && (!was_lit) && (!aero_settled) && settled_fraction < 0.85) {
            ++vapor_ingestion_events;
            cavitation_timer_s = 0.45;
        }
        was_lit = main_lit;

        if ((!main_lit) && (!aero_settled) && a_settle < 0.04) {
            // Free-fall zero-g coast: propellant floats away from tank sump over ~2 s
            zero_g_coast_s += dt_s;
            if (zero_g_coast_s > 1.5) {
                settled_dv_m_s = std::max(0.0, settled_dv_m_s - 0.10 * dt_s);
            }
            if (ullage_in_progress && settled_dv_m_s >= min_dv_m_s) {
                ullage_in_progress = false;
            }
        } else {
            if (ullage_thrust_n > 100.0 && (!main_lit)) {
                ullage_in_progress = true;
            }
            const double prev_dv = settled_dv_m_s;
            if (aero_settled) {
                settled_dv_m_s = std::min(min_dv_m_s, settled_dv_m_s + 0.60 * dt_s);
            } else if (a_settle >= 0.04) {
                settled_dv_m_s = std::min(min_dv_m_s, settled_dv_m_s + a_settle * dt_s);
            }
            if (ullage_in_progress && prev_dv < min_dv_m_s && settled_dv_m_s >= min_dv_m_s) {
                ++ullage_burns_completed;
                ullage_in_progress = false;
            }
            if (main_lit) {
                ullage_in_progress = false;
            }
            if (main_lit || aero_settled ||
                (ullage_thrust_n > 100.0 && settled_dv_m_s >= min_dv_m_s - 1e-12)) {
                zero_g_coast_s = 0.0;
            }
        }

        settled_fraction = clamp_val(settled_dv_m_s / min_dv_m_s, 0.0, 1.0);

        double thrust_mult = 1.0;
        if (cavitation_timer_s > 0.0) {
            cavitation_timer_s = std::max(0.0, cavitation_timer_s - dt_s);
            thrust_mult = 0.55 + 0.45 * (1.0 - cavitation_timer_s / 0.45);
        }
        return {settled_fraction, thrust_mult, vapor_ingestion_events};
    }
};

// ---------------------------------------------------------------------------
// 5. Launch Tower 3D Geometric Clearance Check (36 m Steel Tower)
// ---------------------------------------------------------------------------
[[nodiscard]] inline double compute_tower_clearance_m(
    const Vec3& pos_base_enu_m,
    const Mat3& rot_wb,
    double body_radius_m,
    double body_length_m,
    const Vec2& tower_xy_m,
    double tower_height_m,
    double tower_radius_m
) noexcept {
    if (pos_base_enu_m[2] > tower_height_m + 6.0) {
        return 1e6;
    }
    const Vec3 zb{rot_wb[2], rot_wb[5], rot_wb[8]};
    double min_clear = 1e6;
    // Sample 7 hull stations along [0, body_length_m]
    for (int k = 0; k <= 6; ++k) {
        const double s = (static_cast<double>(k) / 6.0) * body_length_m;
        const double px = pos_base_enu_m[0] + s * zb[0];
        const double py = pos_base_enu_m[1] + s * zb[1];
        const double pz = pos_base_enu_m[2] + s * zb[2];
        if (pz < -1.0 || pz > tower_height_m + 0.5) {
            continue;
        }
        const double dist_xy = std::hypot(px - tower_xy_m[0], py - tower_xy_m[1]);
        const double clear = dist_xy - (body_radius_m + tower_radius_m);
        if (clear < min_clear) {
            min_clear = clear;
        }
    }
    return min_clear;
}

// ---------------------------------------------------------------------------
// 6. Real-Time Ascent Ballistic IIP Cross-Track FTS Safety Corridor
// ---------------------------------------------------------------------------
[[nodiscard]] inline double compute_ascent_iip_cross_track_m(
    const Vec3& pos_enu_m, const Vec3& vel_enu_m_s, double launch_azimuth_deg
) noexcept {
    const double z = std::max(0.0, pos_enu_m[2]);
    const double vz = vel_enu_m_s[2];
    const double g = kG0;
    const double disc = std::max(0.0, vz * vz + 2.0 * g * z);
    const double t_imp = (vz + std::sqrt(disc)) / g;
    const double iip_x = pos_enu_m[0] + vel_enu_m_s[0] * t_imp;
    const double iip_y = pos_enu_m[1] + vel_enu_m_s[1] * t_imp;

    // Launch azimuth measured clockwise from North (+Y): 90 deg = East (+X), 180 deg = South (-Y)
    const double az = deg2rad(launch_azimuth_deg);
    const double ux = std::sin(az);
    const double uy = std::cos(az);
    // Cross-track perpendicular unit vector: (uy, -ux)
    return std::abs(iip_x * uy - iip_y * ux);
}

// ---------------------------------------------------------------------------
// 7. v5.0.0 Realistic 500 Hz PWM Solenoid RCS Actuator (25 ms lag + MIB)
// ---------------------------------------------------------------------------
class RcsPwmActuatorCpp {
public:
    double bank_max_xy_nm{55'000.0};
    double bank_max_z_nm{12'000.0};
    double xy_low_bank_nm{12'000.0};
    double roll_low_bank_nm{1'500.0};
    double deadband_xy_nm{280.0};
    double deadband_z_nm{80.0};
    double valve_tau_s{0.025};
    bool proportional_mode{false};
    Vec3 valve_nm{0.0, 0.0, 0.0};
    double peak_xy_nm{0.0};
    double peak_z_nm{0.0};
    double peak_landing_xy_nm{0.0};
    int pulse_count{0};

    void reset(
        double max_xy_nm = 55'000.0,
        double max_z_nm = 12'000.0,
        double roll_low_nm = 1'500.0,
        double xy_low_nm = 12'000.0,
        double v_tau_s = 0.025,
        bool prop_mode = false
    ) noexcept {
        bank_max_xy_nm = std::max(1'000.0, max_xy_nm);
        bank_max_z_nm = std::max(500.0, max_z_nm);
        roll_low_bank_nm = clamp_val(roll_low_nm, 500.0, bank_max_z_nm);
        xy_low_bank_nm = clamp_val(xy_low_nm, 1'000.0, bank_max_xy_nm);
        valve_tau_s = std::max(1e-3, v_tau_s);
        proportional_mode = prop_mode;
        valve_nm = {0.0, 0.0, 0.0};
        peak_xy_nm = 0.0;
        peak_z_nm = 0.0;
        peak_landing_xy_nm = 0.0;
        pulse_count = 0;
    }

    [[nodiscard]] Vec3 step(
        double dt_s,
        const Vec3& cmd_nm,
        int sub_i,
        int n_sub,
        double rcs_prop_kg,
        bool in_landing_burn = false
    ) noexcept {
        const double alpha_v = 1.0 - std::exp(-dt_s / std::max(valve_tau_s, 1e-4));
        for (std::size_t i = 0; i < 3; ++i) {
            const double b_max = (i < 2) ? bank_max_xy_nm : bank_max_z_nm;
            const double b_lo = (i < 2) ? xy_low_bank_nm : roll_low_bank_nm;
            const double db = proportional_mode ? ((i < 2) ? 15.0 : 5.0)
                                                : ((i < 2) ? deadband_xy_nm : deadband_z_nm);
            int k_on = 0;
            double v_cmd = 0.0;
            if (rcs_prop_kg > 0.0) {
                const double u = clamp_val(cmd_nm[i], -b_max, b_max);
                const double au = std::abs(u);
                if (au >= db) {
                    if (proportional_mode) {
                        v_cmd = u;
                        k_on = 1;
                    } else {
                        const double b_act = (au <= b_lo) ? b_lo : b_max;
                        const double duty = clamp_val(au / b_act, 0.0, 1.0);
                        k_on = static_cast<int>(std::floor(duty * 20.0 + 0.5));
                        const double sgn = (u >= 0.0) ? 1.0 : -1.0;
                        if (n_sub >= 4) {
                            const double slot_w = 20.0 / static_cast<double>(n_sub);
                            const double s0 = static_cast<double>(sub_i) * slot_w;
                            const double on_frac =
                                clamp_val((static_cast<double>(k_on) - s0) / slot_w, 0.0, 1.0);
                            v_cmd = sgn * b_act * on_frac;
                        } else {
                            v_cmd = sgn * b_act * (static_cast<double>(k_on) / 20.0);
                        }
                    }
                }
            }
            if (sub_i == 0 && k_on > 0) {
                ++pulse_count;
            }
            valve_nm[i] += (v_cmd - valve_nm[i]) * alpha_v;
        }
        const double xy_nrm = std::hypot(valve_nm[0], valve_nm[1]);
        if (xy_nrm > peak_xy_nm) {
            peak_xy_nm = xy_nrm;
        }
        if (in_landing_burn && xy_nrm > peak_landing_xy_nm) {
            peak_landing_xy_nm = xy_nrm;
        }
        const double az = std::abs(valve_nm[2]);
        if (az > peak_z_nm) {
            peak_z_nm = az;
        }
        return valve_nm;
    }
};

// ---------------------------------------------------------------------------
// 8. v5.0.0 Landing Leg Deployment Aerodynamic Drag & Pitch/Yaw Moment
// ---------------------------------------------------------------------------
struct LegAeroOut {
    Vec3 force_world_n{0.0, 0.0, 0.0};
    Vec3 torque_body_nm{0.0, 0.0, 0.0};
    double drag_mag_n{0.0};
};

[[nodiscard]] inline LegAeroOut compute_leg_deploy_aero_3d(
    const Vec3& vel_air_enu_m_s,
    const Mat3& rot_wb,
    double rho_kg_m3,
    double gear_extension,
    double cg_station_m,
    bool upper_attached,
    bool use_4leg_v70 = false,
    const Vec4& leg_deploy_scale_4 = {1.0, 1.0, 1.0, 1.0},
    double engine_throttle = 0.0
) noexcept {
    if (upper_attached || gear_extension <= 0.005 || rho_kg_m3 <= 1e-6) {
        return {};
    }
    const double g_ext = clamp_val(gear_extension, 0.0, 1.0);
    const double vx = vel_air_enu_m_s[0];
    const double vy = vel_air_enu_m_s[1];
    const double vz = vel_air_enu_m_s[2];
    const double vb_x = rot_wb[0] * vx + rot_wb[3] * vy + rot_wb[6] * vz;
    const double vb_y = rot_wb[1] * vx + rot_wb[4] * vy + rot_wb[7] * vz;
    const double vb_z = rot_wb[2] * vx + rot_wb[5] * vy + rot_wb[8] * vz;
    const double spd = std::sqrt(vb_x * vb_x + vb_y * vb_y + vb_z * vb_z);
    if (spd <= 0.05) {
        return {};
    }
    if (use_4leg_v70) {
        // L3.4: 4 individual landing-leg stations with deployment dispersion & center-engine
        // plume entrainment suction (captures asymmetric roll/pitch transients at 30..80 m AGL).
        static constexpr double kLegUx[4] = {0.7071067811865476, -0.7071067811865476,
                                             -0.7071067811865476, 0.7071067811865476};
        static constexpr double kLegUy[4] = {0.7071067811865476, 0.7071067811865476,
                                             -0.7071067811865476, -0.7071067811865476};
        const double ent_boost = 1.0 + 0.14 * clamp_val(engine_throttle / 0.20, 0.0, 1.0);
        const double q_half_cd = 0.5 * rho_kg_m3 * 1.15 * spd * ent_boost;
        Vec3 fb_tot{0.0, 0.0, 0.0};
        Vec3 tau_tot{0.0, 0.0, 0.0};
        for (std::size_t i = 0; i < 4; ++i) {
            const double gi = clamp_val(g_ext * leg_deploy_scale_4[i], 0.0, 1.0);
            const double s_i = std::sin(0.5 * kPi * gi);
            const double a_ax_i = 1.45 * (s_i * s_i);
            const double a_lat_i = 0.7975 * s_i;
            const double fxi = -q_half_cd * a_lat_i * vb_x;
            const double fyi = -q_half_cd * a_lat_i * vb_y;
            const double fzi = -q_half_cd * a_ax_i * vb_z;
            const double r_rad = 1.70 + 1.85 * s_i;
            const double rx = r_rad * kLegUx[i];
            const double ry = r_rad * kLegUy[i];
            const double rz = (1.4 - 1.1 * s_i) - cg_station_m;
            fb_tot[0] += fxi;
            fb_tot[1] += fyi;
            fb_tot[2] += fzi;
            tau_tot[0] += ry * fzi - rz * fyi;
            tau_tot[1] += rz * fxi - rx * fzi;
            tau_tot[2] += rx * fyi - ry * fxi;
        }
        const Vec3 fw{
            rot_wb[0] * fb_tot[0] + rot_wb[1] * fb_tot[1] + rot_wb[2] * fb_tot[2],
            rot_wb[3] * fb_tot[0] + rot_wb[4] * fb_tot[1] + rot_wb[5] * fb_tot[2],
            rot_wb[6] * fb_tot[0] + rot_wb[7] * fb_tot[1] + rot_wb[8] * fb_tot[2],
        };
        return {fw, tau_tot, norm3(fb_tot)};
    }
    const double s_th = std::sin(0.5 * kPi * g_ext);
    const double q_half_cd = 0.5 * rho_kg_m3 * 1.15 * spd;
    const double a_ax = 5.80 * (s_th * s_th);
    const double a_lat = 3.19 * s_th;
    const double fb_x = -q_half_cd * a_lat * vb_x;
    const double fb_y = -q_half_cd * a_lat * vb_y;
    const double fb_z = -q_half_cd * a_ax * vb_z;
    const double arm_z = (1.4 - 1.1 * s_th) - cg_station_m;
    const double tau_x = -arm_z * fb_y;
    const double tau_y = arm_z * fb_x;
    const double fw_x = rot_wb[0] * fb_x + rot_wb[1] * fb_y + rot_wb[2] * fb_z;
    const double fw_y = rot_wb[3] * fb_x + rot_wb[4] * fb_y + rot_wb[5] * fb_z;
    const double fw_z = rot_wb[6] * fb_x + rot_wb[7] * fb_y + rot_wb[8] * fb_z;
    const double drag_mag = std::sqrt(fb_x * fb_x + fb_y * fb_y + fb_z * fb_z);
    return {{fw_x, fw_y, fw_z}, {tau_x, tau_y, 0.0}, drag_mag};
}

// ---------------------------------------------------------------------------
// 9. v5.0.0 Full-Flight Thermodynamics & Real-World Physics Stack
// ---------------------------------------------------------------------------
inline constexpr double kGpsL1FreqHz = 1.57542e9;
inline constexpr double kBoltzmannK = 1.380649e-23;

struct RealGasStagOut {
    double gamma_eff{1.40};
    double t0_k{288.15};
    double p0_pa{101'325.0};
};

[[nodiscard]] inline RealGasStagOut compute_real_gas_stagnation(
    double mach, double t_amb_k, double p_amb_pa
) noexcept {
    const auto sstep = [](double x) noexcept -> double {
        const double u = clamp_val(x, 0.0, 1.0);
        return u * u * (3.0 - 2.0 * u);
    };
    const double m = std::max(0.0, mach);
    const double t_a = clamp_val(t_amb_k, 160.0, 350.0);
    const double p_a = std::max(0.0, p_amb_pa);
    double gamma = 1.40;
    double t0 = t_a;
    for (int it = 0; it < 2; ++it) {
        t0 = clamp_val(t_a * (1.0 + 0.5 * (gamma - 1.0) * m * m), 160.0, 6'000.0);
        gamma = 1.40 - 0.14 * sstep((t0 - 600.0) / 2'400.0);
    }
    t0 = clamp_val(t_a * (1.0 + 0.5 * (gamma - 1.0) * m * m), 160.0, 6'000.0);
    if (p_a <= 1e-9 || m <= 1e-6) {
        return {gamma, t0, p_a};
    }
    double p0 = p_a;
    if (m <= 1.0) {
        p0 = p_a * std::pow(1.0 + 0.5 * (gamma - 1.0) * m * m, gamma / (gamma - 1.0));
    } else {
        const double gp1 = gamma + 1.0;
        const double gm1 = gamma - 1.0;
        const double t1 = std::pow(0.5 * gp1 * m * m, gamma / gm1);
        const double t2 = std::pow(gp1 / (2.0 * gamma * m * m - gm1), 1.0 / gm1);
        p0 = p_a * t1 * t2;
    }
    return {gamma, t0, p0};
}

struct SahaPlasmaOut {
    double f_plasma_hz{0.0};
    double n_e_m3{0.0};
    double t0_k{288.15};
};

[[nodiscard]] inline SahaPlasmaOut compute_saha_plasma_freq_hz(
    double mach, double t_amb_k, double p_amb_pa
) noexcept {
    const auto st = compute_real_gas_stagnation(mach, t_amb_k, p_amb_pa);
    if (st.t0_k < 1'100.0 || st.p0_pa <= 1e-6) {
        return {0.0, 0.0, st.t0_k};
    }
    const double n_tot = st.p0_pa / (kBoltzmannK * st.t0_k);
    const double n_no = 0.025 * n_tot;
    const double expo = -107'460.0 / st.t0_k;
    if (expo < -300.0) {
        return {0.0, 0.0, st.t0_k};
    }
    const double k_saha = 2.4147e21 * (st.t0_k * std::sqrt(st.t0_k)) * std::exp(expo);
    const double n_e = std::min(n_no, std::sqrt(std::max(0.0, n_no * k_saha)));
    const double f_p = 8.97866 * std::sqrt(n_e);
    return {f_p, n_e, st.t0_k};
}

[[nodiscard]] inline double compute_ground_hotgas_density_ratio(
    double h_noz_m, double throttle, double t_amb_k, bool upper_attached
) noexcept {
    if (upper_attached || throttle <= 0.01 || h_noz_m >= 14.0) {
        return 1.0;
    }
    const double t_a = clamp_val(t_amb_k, 180.0, 350.0);
    const double dt_ge =
        220.0 * std::min(1.0, throttle / 0.14) * std::exp(-std::max(0.0, h_noz_m) / 3.8);
    return t_a / (t_a + dt_ge);
}

struct IopSideOut {
    Vec3 force_world_n{0.0, 0.0, 0.0};
    Vec3 torque_body_nm{0.0, 0.0, 0.0};
    double mag_n{0.0};
};

[[nodiscard]] inline IopSideOut compute_liftoff_iop_3d(
    double t_since_liftoff_s,
    double h_base_m,
    double throttle,
    double cg_station_m,
    double nozzle_station_m,
    const Mat3& rot_wb,
    bool upper_attached,
    bool hold_down_clamped
) noexcept {
    if ((!upper_attached) || hold_down_clamped || t_since_liftoff_s < 0.0 ||
        t_since_liftoff_s >= 1.4 || h_base_m >= 38.0 || throttle <= 0.2) {
        return {};
    }
    const double env = std::sin(kPi * std::min(1.0, t_since_liftoff_s / 0.15)) *
                       std::exp(-t_since_liftoff_s / 0.42) *
                       std::exp(-std::max(0.0, h_base_m) / 14.0);
    if (env <= 1e-6) {
        return {};
    }
    const double thr = clamp_val(throttle, 0.0, 1.0);
    const double fb_x = 4'800.0 * thr * env * std::sin(2.0 * kPi * 11.2 * t_since_liftoff_s + 0.4);
    const double fb_y = 4'200.0 * thr * env * std::cos(2.0 * kPi * 13.7 * t_since_liftoff_s + 1.1);
    const double fb_z = 22'000.0 * thr * env * std::sin(2.0 * kPi * 14.5 * t_since_liftoff_s);
    const double arm_z = nozzle_station_m - cg_station_m;
    const double tau_x = -arm_z * fb_y;
    const double tau_y = arm_z * fb_x;
    const double fw_x = rot_wb[0] * fb_x + rot_wb[1] * fb_y + rot_wb[2] * fb_z;
    const double fw_y = rot_wb[3] * fb_x + rot_wb[4] * fb_y + rot_wb[5] * fb_z;
    const double fw_z = rot_wb[6] * fb_x + rot_wb[7] * fb_y + rot_wb[8] * fb_z;
    const double mag = std::sqrt(fb_x * fb_x + fb_y * fb_y + fb_z * fb_z);
    return {{fw_x, fw_y, fw_z}, {tau_x, tau_y, 0.0}, mag};
}

[[nodiscard]] inline IopSideOut compute_summerfield_sideload_3d(
    double time_s,
    double p_amb_pa,
    double thrust_n,
    double throttle,
    int active_engines,
    double cg_station_m,
    double nozzle_station_m,
    const Mat3& rot_wb
) noexcept {
    if (throttle <= 0.02 || thrust_n <= 1.0 || active_engines <= 0 || p_amb_pa <= 15'000.0) {
        return {};
    }
    const auto sstep = [](double x) noexcept -> double {
        const double u = clamp_val(x, 0.0, 1.0);
        return u * u * (3.0 - 2.0 * u);
    };
    const double per_eng_thr =
        clamp_val(throttle * 7.0 / static_cast<double>(active_engines), 0.0, 1.0);
    const double sep_ratio = (72'000.0 * per_eng_thr) / std::max(p_amb_pa, 100.0);
    if (sep_ratio >= 0.38) {
        return {};
    }
    const double w_sep = sstep((0.38 - sep_ratio) / 0.22) * sstep(per_eng_thr / 0.12);
    const double f_mag = 0.0085 * thrust_n * w_sep;
    if (f_mag <= 1e-6) {
        return {};
    }
    const double fb_x = f_mag * std::sin(2.0 * kPi * 6.5 * time_s + 0.7);
    const double fb_y = f_mag * std::cos(2.0 * kPi * 9.3 * time_s + 1.4);
    const double arm_z = nozzle_station_m - cg_station_m;
    const double tau_x = -arm_z * fb_y;
    const double tau_y = arm_z * fb_x;
    const double fw_x = rot_wb[0] * fb_x + rot_wb[1] * fb_y;
    const double fw_y = rot_wb[3] * fb_x + rot_wb[4] * fb_y;
    const double fw_z = rot_wb[6] * fb_x + rot_wb[7] * fb_y;
    return {{fw_x, fw_y, fw_z}, {tau_x, tau_y, 0.0}, std::hypot(fb_x, fb_y)};
}

struct CryoStepOut {
    double ullage_temp_k{290.0};
    double dm_boil_kg{0.0};
};

class CryoTankThermoCpp {
public:
    double ullage_temp_k{290.0};
    double min_ullage_temp_k{290.0};
    double total_boiloff_kg{0.0};
    double peak_boiloff_rate_kg_s{0.0};

    void reset(double t_init_k = 290.0) noexcept {
        ullage_temp_k = clamp_val(t_init_k, 215.0, 340.0);
        min_ullage_temp_k = ullage_temp_k;
        total_boiloff_kg = 0.0;
        peak_boiloff_rate_kg_s = 0.0;
    }

    [[nodiscard]] CryoStepOut step(
        double dt_s,
        double main_prop_kg,
        double delivered_flow_kg_s,
        double reg_he_flow_kg_s,
        double tank_gas_kg,
        double tank_wall_temp_k,
        double main_tank_volume_m3,
        double liquid_density_kg_m3,
        bool on_pad
    ) noexcept {
        if (on_pad) {
            return {ullage_temp_k, 0.0};
        }
        const double v_ull = std::max(
            1.0, main_tank_volume_m3 - std::max(0.0, main_prop_kg) / std::max(liquid_density_kg_m3, 1.0)
        );
        const double dv_dt = std::max(0.0, delivered_flow_kg_s) / std::max(liquid_density_kg_m3, 1.0);
        const double t_g = ullage_temp_k;
        const double dt_exp = -((0.66 * t_g) / v_ull) * dv_dt;
        const double dt_reg =
            (std::max(0.0, reg_he_flow_kg_s) / std::max(tank_gas_kg, 0.5)) * (1.66 * 290.0 - t_g);
        const double t_eq = 0.35 * clamp_val(tank_wall_temp_k, 180.0, 900.0) + 0.65 * 102.0;
        const double dt_wall = (t_eq - t_g) / 45.0;
        const double dtemp = clamp_val(dt_exp + dt_reg + dt_wall, -35.0, 35.0);
        ullage_temp_k = clamp_val(t_g + dtemp * dt_s, 215.0, 340.0);
        if (ullage_temp_k < min_ullage_temp_k) {
            min_ullage_temp_k = ullage_temp_k;
        }
        double dm_boil = 0.0;
        if (main_prop_kg > 10.0) {
            const double f_fill = clamp_val(main_prop_kg / 69'500.0, 0.0, 1.0);
            const double a_wet = 191.8 * f_fill;
            const double q_leak_w = 1.65 * a_wet * std::max(0.0, tank_wall_temp_k - 102.0);
            const double boil_rate = q_leak_w / 285'000.0;
            if (boil_rate > peak_boiloff_rate_kg_s) {
                peak_boiloff_rate_kg_s = boil_rate;
            }
            dm_boil = std::min(main_prop_kg - 10.0, boil_rate * dt_s);
            total_boiloff_kg += dm_boil;
        }
        return {ullage_temp_k, dm_boil};
    }
};

class MultiZoneTpsModelCpp {
public:
    static constexpr double kStefanBoltzmann = 5.670374419e-8;
    double temp_base_k{288.15};
    double temp_nozzle_k{288.15};
    double temp_nozzle_center_k{288.15};
    double temp_nozzle_outer_k{288.15};
    double temp_chamber_center_k{288.15};
    double temp_chamber_outer_k{288.15};
    double temp_fin_le_k{288.15};
    double temp_interstage_k{288.15};
    double temp_tank_wall_k{288.15};
    double peak_base_k{288.15};
    double peak_nozzle_k{288.15};
    double peak_fin_le_k{288.15};
    double peak_interstage_k{288.15};
    double peak_tank_wall_k{288.15};
    // L4.3: 2-Node Al-Li 2195 Structural Back-Face Temperature Nodes (design limit <= 440 K)
    double temp_base_back_k{288.15};
    double temp_interstage_back_k{288.15};
    double temp_tank_inner_k{288.15};
    double peak_ali_inner_wall_k{288.15};
    double cork_pyrolysis_absorbed_mj_m2{0.0};
    double total_heat_load_j_m2{0.0};
    double last_regen_cool_w_m2{0.0};
    double meco_soak_timer_s{1e6};
    bool engine_was_hot{false};

    void reset(double t_init_k = 288.15) noexcept {
        temp_base_k = t_init_k;
        temp_nozzle_k = t_init_k;
        temp_nozzle_center_k = t_init_k;
        temp_nozzle_outer_k = t_init_k;
        temp_chamber_center_k = t_init_k;
        temp_chamber_outer_k = t_init_k;
        temp_fin_le_k = t_init_k;
        temp_interstage_k = t_init_k;
        temp_tank_wall_k = t_init_k;
        peak_base_k = t_init_k;
        peak_nozzle_k = t_init_k;
        peak_fin_le_k = t_init_k;
        peak_interstage_k = t_init_k;
        peak_tank_wall_k = t_init_k;
        temp_base_back_k = t_init_k;
        temp_interstage_back_k = t_init_k;
        temp_tank_inner_k = t_init_k;
        peak_ali_inner_wall_k = t_init_k;
        cork_pyrolysis_absorbed_mj_m2 = 0.0;
        total_heat_load_j_m2 = 0.0;
        last_regen_cool_w_m2 = 0.0;
        meco_soak_timer_s = 1e6;
        engine_was_hot = false;
    }

    [[nodiscard]] TpsStepOut step(
        double dt_s,
        double heat_flux_w_m2,
        double t_amb_k,
        double p_amb_pa,
        double q_pa,
        double mach,
        double throttle_total,
        bool upper_attached,
        double fin_extension,
        double h_noz_m,
        double s2_plume_heat_w_m2,
        double alpha_deg = 0.0,
        double fin_defl_max_rad = 0.0,
        int active_engines = 7,
        bool use_v70_2node = false,
        double crosswind_speed_m_s = 0.0,
        bool wet_asds_evap = false,
        double s2_sidewall_heat_w_m2 = 0.0,
        double ground_vortex_heat_w_m2 = 0.0
    ) noexcept {
        const auto sstep = [](double x) noexcept -> double {
            const double u = clamp_val(x, 0.0, 1.0);
            return u * u * (3.0 - 2.0 * u);
        };
        const double t_a = clamp_val(t_amb_k, 180.0, 330.0);
        const double m = std::max(0.0, mach);
        const double q_dyn = std::max(0.0, q_pa);
        const double thr = clamp_val(throttle_total, 0.0, 1.0);
        const double alpha_abs = clamp_val(std::abs(alpha_deg), 0.0, 45.0);
        const double fin_defl = clamp_val(std::abs(fin_defl_max_rad), 0.0, 0.60);
        const int n_act = (thr > 0.02) ? std::clamp(active_engines, 1, 7) : 0;

        const auto rg = compute_real_gas_stagnation(m, t_a, p_amb_pa);
        const double t_aw = clamp_val(t_a * (1.0 + 0.445 * (rg.gamma_eff - 1.0) * m * m), 180.0, 3'500.0);
        const double ta4 = t_a * t_a * t_a * t_a;
        const double h_turb = 0.11 * std::sqrt(q_dyn);

        // L4.1: Unified hot-wall Stanton/Eckert convective film coefficient (zero double-counting,
        // strict 2nd-law compliance: q_aero_i = h_eff_i * (t_aw - t_i) vanishes at t_i == t_aw).
        const double dt_aw_ref = std::max(t_aw - 288.15, 280.0);
        const double h_stag =
            (std::max(0.0, heat_flux_w_m2) / dt_aw_ref) * sstep((t_aw - t_a) / 120.0);

        double q_plume_rad = 42'000.0 * thr;
        if (use_v70_2node && upper_attached && thr > 0.05) {
            // L4.4: 15..45 km underexpanded 7-engine base plume impingement recirculation peak
            const double p_ratio = clamp_val(p_amb_pa / 101'325.0, 1e-4, 1.0);
            const double alt_bell = sstep((0.12 - p_ratio) / 0.11) * (1.0 - sstep((0.002 - p_ratio) / 0.0018));
            q_plume_rad *= (1.0 + 0.85 * alt_bell);
        }
        double q_srp_recirc = 0.0;
        if ((!upper_attached) && thr > 0.01 && m > 0.8 && q_dyn > 1.0) {
            q_srp_recirc = 380'000.0 * std::min(1.0, thr / 0.42) * sstep((m - 0.8) / 1.5) *
                           sstep(q_dyn / 2'800.0);
        }
        double q_ge_recirc = 0.0;
        if ((!upper_attached) && thr > 0.01 && h_noz_m < 16.0) {
            // L4.4: Crosswind plume drift attenuation + wet ASDS seawater evaporation cooling
            const double wind_atten =
                use_v70_2node ? (1.0 / (1.0 + 0.035 * std::max(0.0, crosswind_speed_m_s))) : 1.0;
            const double wet_cool = (use_v70_2node && wet_asds_evap) ? 0.82 : 1.0;
            q_ge_recirc =
                (165'000.0 * std::min(1.0, thr / 0.14) * std::exp(-std::max(0.0, h_noz_m) / 4.2) +
                 (use_v70_2node ? std::max(0.0, ground_vortex_heat_w_m2) : 0.0)) *
                wind_atten * wet_cool;
        }

        // Zone 1: Base Heat Shield / Aft Skirt (+ L4.3 cork pyrolysis, cp(T)/eps(T), 2-node back-face)
        const double phi_base = 1.0 + 1.5 * sstep((m - 0.8) / 1.2);
        const double t1 = temp_base_k;
        const double q_aero_1 = (h_turb + phi_base * h_stag) * (t_aw - t1);
        const double q_ext_1 =
            (q_plume_rad + q_srp_recirc + q_ge_recirc) * clamp_val((3'350.0 - t1) / 3'060.0, 0.0, 1.0);
        total_heat_load_j_m2 += (std::max(0.0, q_aero_1) + q_ext_1) * dt_s;
        const double eps1 = use_v70_2node
                                ? clamp_val(0.85 - 0.05 * sstep((t1 - 600.0) / 900.0), 0.78, 0.88)
                                : 0.85;
        const double cp1_sc = use_v70_2node
                                  ? (1.0 + 0.18 * sstep((t1 - 300.0) / 900.0))
                                  : 1.0;
        const double q_rad1 = eps1 * kStefanBoltzmann * (t1 * t1 * t1 * t1 - ta4);
        double q_pyro1 = 0.0;
        double q_back1 = 0.0;
        if (use_v70_2node) {
            if (t1 > 650.0) {
                q_pyro1 = 35'000.0 * sstep((t1 - 650.0) / 350.0);
                cork_pyrolysis_absorbed_mj_m2 += q_pyro1 * dt_s * 1e-6;
            }
            // Conductive link across 18 mm PICA/cork TPS insulation (k/L ~ 8.5 W/(m^2-K)) to Al-Li 2195
            q_back1 = 8.5 * (t1 - temp_base_back_k);
        }
        temp_base_k = clamp_val(
            t1 + ((q_aero_1 + q_ext_1 - q_rad1 - q_pyro1 - q_back1) / (18'500.0 * cp1_sc)) * dt_s,
            180.0,
            3'500.0
        );
        if (temp_base_k > peak_base_k) peak_base_k = temp_base_k;

        // Zone 2 (L4.2): Coupled Bartz inner chamber wall + active CH4 regen channel +
        // separate center vs outer-ring exterior nozzle nodes + energy-conserving soakback.
        if (n_act > 0) {
            engine_was_hot = true;
            meco_soak_timer_s = 0.0;
        } else if (engine_was_hot) {
            meco_soak_timer_s += dt_s;
        }
        const double per_eng_thr =
            (n_act > 0) ? clamp_val(thr * 7.0 / static_cast<double>(n_act), 0.0, 1.0) : 0.0;
        const bool center_lit = (n_act > 0) && (per_eng_thr > 0.02);
        const bool outer_lit = (n_act >= 2) && (per_eng_thr > 0.02);
        // v8.2 T3: Hoist pow() once for both center and outer nozzle pairs
        const double p_pow_80 = center_lit ? std::pow(per_eng_thr, 0.80) : 0.0;
        const double p_pow_60 = center_lit ? std::pow(per_eng_thr, 0.60) : 0.0;

        auto step_nozzle_pair = [&](double& t_ch, double& t_ext, bool eng_lit) noexcept -> double {
            double h_bartz = 0.0;
            double h_regen = 0.0;
            double q_ext_cool = 0.0;
            if (eng_lit) {
                h_bartz = (1'850'000.0 / 2'600.0) * p_pow_80;
                h_regen = 2'650.0 * p_pow_80;
                q_ext_cool = 45.0 * p_pow_60 * std::max(0.0, t_ext - 220.0);
            }
            constexpr double kCondCh = 90.0;
            const double a_ch = (h_bartz + h_regen + kCondCh) / 28'000.0;
            const double b_ch = (h_bartz * 3'350.0 + h_regen * 125.0 + kCondCh * t_ext) / 28'000.0;
            const double t_ch_next =
                clamp_val((t_ch + dt_s * b_ch) / (1.0 + dt_s * a_ch), 180.0, 3'500.0);
            const double q_regen_now = h_regen * std::max(0.0, t_ch_next - 125.0);
            const double q_cond_ext = kCondCh * (t_ch_next - t_ext);

            const double q_aero_n = (0.90 * h_turb + 1.18 * phi_base * h_stag) * (t_aw - t_ext);
            const double q_ext_n =
                (0.65 * q_srp_recirc + 1.10 * q_ge_recirc) *
                clamp_val((3'350.0 - t_ext) / 3'060.0, 0.0, 1.0);
            const double q_rad_n =
                0.82 * kStefanBoltzmann * (t_ext * t_ext * t_ext * t_ext - ta4);
            t_ch = t_ch_next;
            t_ext = clamp_val(
                t_ext + ((q_aero_n + q_ext_n + q_cond_ext - q_rad_n - q_ext_cool) / 21'000.0) * dt_s,
                180.0,
                3'500.0
            );
            return q_regen_now + q_ext_cool;
        };

        const double q_reg_c = step_nozzle_pair(temp_chamber_center_k, temp_nozzle_center_k, center_lit);
        const double q_reg_o = step_nozzle_pair(temp_chamber_outer_k, temp_nozzle_outer_k, outer_lit);
        last_regen_cool_w_m2 = std::max(q_reg_c, q_reg_o);
        temp_nozzle_k = std::max(temp_nozzle_center_k, temp_nozzle_outer_k);
        if (temp_nozzle_k > peak_nozzle_k) peak_nozzle_k = temp_nozzle_k;

        // Zone 3: Forged Ti-6Al-4V Grid-Fin Leading Edge (thin-LE intensification + AoA/deflection)
        const double f_dep = (!upper_attached) ? clamp_val(fin_extension, 0.0, 1.0) : 0.0;
        const double phi_fin =
            f_dep * (2.60 + 0.90 * sstep((m - 0.8) / 1.4)) *
            (1.0 + 0.012 * std::min(alpha_abs, 30.0) + 0.35 * std::min(fin_defl, 0.45));
        const double h_turb_fin = 0.14 * std::sqrt(q_dyn) * (0.25 + 0.75 * f_dep);
        const double t3 = temp_fin_le_k;
        const double q_aero_3 = (h_turb_fin + phi_fin * h_stag) * (t_aw - t3);
        const double q_rad3 = 0.78 * kStefanBoltzmann * (t3 * t3 * t3 * t3 - ta4);
        temp_fin_le_k = clamp_val(t3 + ((q_aero_3 - q_rad3) / 22'000.0) * dt_s, 180.0, 3'500.0);
        if (temp_fin_le_k > peak_fin_le_k) peak_fin_le_k = temp_fin_le_k;

        // Zone 4: Stage 1 Upper Interstage Rim + Stage 2 Plume Heating
        const double phi_is =
            ((!upper_attached) ? 0.32 : 0.25) * (1.0 + 0.010 * std::min(alpha_abs, 30.0));
        const double t4_n = temp_interstage_k;
        const double q_aero_4 = (0.65 * h_turb + phi_is * h_stag) * (t_aw - t4_n);
        const double q_s2_in =
            std::max(0.0, s2_plume_heat_w_m2) * clamp_val((3'350.0 - t4_n) / 3'060.0, 0.0, 1.0);
        const double q_rad4 = 0.85 * kStefanBoltzmann * (t4_n * t4_n * t4_n * t4_n - ta4);
        temp_interstage_k =
            clamp_val(t4_n + ((q_aero_4 + q_s2_in - q_rad4) / 14'000.0) * dt_s, 180.0, 3'500.0);
        if (temp_interstage_k > peak_interstage_k) peak_interstage_k = temp_interstage_k;

        // Zone 5: Forward Tank Wall / Ascent Fairing Skin (cryogenic internal sink + L4.5 S2 sidewall)
        const double phi_tw =
            (upper_attached ? 0.55 : 0.42) * (1.0 + 0.015 * std::min(alpha_abs, 30.0));
        const double t5 = temp_tank_wall_k;
        const double q_aero_5 = (0.80 * h_turb + phi_tw * h_stag) * (t_aw - t5);
        const double q_s2_side =
            use_v70_2node
                ? (std::max(0.0, s2_sidewall_heat_w_m2) * clamp_val((3'350.0 - t5) / 3'060.0, 0.0, 1.0))
                : 0.0;
        const double q_rad5 = 0.80 * kStefanBoltzmann * (t5 * t5 * t5 * t5 - ta4);
        const double q_cryo5 = 1.65 * std::max(0.0, t5 - 102.0);
        temp_tank_wall_k = clamp_val(
            t5 + ((q_aero_5 + q_s2_side - q_rad5 - q_cryo5) / 16'000.0) * dt_s, 180.0, 3'500.0
        );
        if (temp_tank_wall_k > peak_tank_wall_k) peak_tank_wall_k = temp_tank_wall_k;

        // L4.3: 2-Node Al-Li 2195 Structural Back-Face Temperatures & Inter-Zone Axial Conduction
        if (use_v70_2node) {
            // Al-Li 2195 structural skin thermal mass (~24,000 J/(m^2-K)) + internal air/cryo sink
            const double q_inter_15 = 1.2 * (temp_base_back_k - temp_tank_inner_k);
            const double q_inter_45 = 1.2 * (temp_interstage_back_k - temp_tank_inner_k);
            const double q_in_b1 = 8.5 * (temp_base_k - temp_base_back_k);
            const double q_in_b4 = 9.5 * (temp_interstage_k - temp_interstage_back_k);
            const double q_in_b5 = 12.0 * (temp_tank_wall_k - temp_tank_inner_k);
            const double q_sink_b1 = 3.2 * (temp_base_back_k - 288.15);
            const double q_sink_b4 = 3.0 * (temp_interstage_back_k - 288.15);
            const double q_sink_b5 = 8.0 * std::max(0.0, temp_tank_inner_k - 120.0);
            temp_base_back_k = clamp_val(
                temp_base_back_k + ((q_in_b1 - q_inter_15 - q_sink_b1) / 24'000.0) * dt_s,
                160.0,
                900.0
            );
            temp_interstage_back_k = clamp_val(
                temp_interstage_back_k + ((q_in_b4 - q_inter_45 - q_sink_b4) / 22'000.0) * dt_s,
                160.0,
                900.0
            );
            temp_tank_inner_k = clamp_val(
                temp_tank_inner_k +
                    ((q_in_b5 + q_inter_15 + q_inter_45 - q_sink_b5) / 26'000.0) * dt_s,
                120.0,
                900.0
            );
            const double max_inner =
                std::max({temp_base_back_k, temp_interstage_back_k, temp_tank_inner_k});
            if (max_inner > peak_ali_inner_wall_k) {
                peak_ali_inner_wall_k = max_inner;
            }
        }

        const double hot_frac_fin = clamp_val((temp_fin_le_k - 600.0) / 850.0, 0.0, 1.0);
        const double fin_scale = 1.0 - 0.045 * hot_frac_fin;
        return {temp_base_k, total_heat_load_j_m2 * 1e-6, fin_scale};
    }
};

// --- L2.1 + B19 + B20: 2-Tank LOX/CH4 Autogenous Pressurization, Boiloff Conservation,
//     Slosh Collapse, Relief Valve, Common-Bulkhead Conduction & Post-Landing Passivation ---
struct AutogenousPressOut {
    double p_lox_pa{380'000.0};
    double p_ch4_pa{375'000.0};
    double t_liq_lox_k{90.8};
    double t_liq_ch4_k{111.8};
    double dm_liq_lox_net_kg{0.0};  // positive => lost from liquid (boiloff - condensation)
    double dm_liq_ch4_net_kg{0.0};
    double vented_kg{0.0};
    bool passivation_active{false};
};

class AutogenousPressSystemCpp {
public:
    static constexpr double kRHe = 2'077.1;    // J/(kg*K)
    static constexpr double kRO2 = 259.84;     // J/(kg*K)
    static constexpr double kRCh4 = 518.28;    // J/(kg*K)
    static constexpr double kPTargetLoxPa = 380'000.0;
    static constexpr double kPTargetCh4Pa = 375'000.0;
    static constexpr double kPMinCoastPa = 345'000.0;
    static constexpr double kPReliefCrackPa = 415'000.0;
    static constexpr double kPPassivationTargetPa = 150'000.0;

    double p_lox_pa{380'000.0};
    double p_ch4_pa{375'000.0};
    double m_gox_kg{12.0};
    double m_he_lox_kg{2.0};
    double m_gch4_kg{6.0};
    double t_ull_lox_k{235.0};
    double t_ull_ch4_k{245.0};
    double t_liq_lox_k{90.8};
    double t_liq_ch4_k{111.8};
    double m_copv_he_kg{38.0};
    double total_vented_kg{0.0};
    double total_boiloff_conserved_kg{0.0};
    double peak_p_lox_bar{3.80};
    double min_p_lox_bar{3.80};
    double peak_p_ch4_bar{3.75};
    double min_p_ch4_bar{3.75};
    bool passivation_completed{false};

    void reset(
        double m_lox_init_kg,
        double m_ch4_init_kg,
        double v_lox_tank_m3,
        double v_ch4_tank_m3,
        double rho_lox = 1'141.0,
        double rho_ch4 = 422.0
    ) noexcept {
        t_ull_lox_k = 235.0;
        t_ull_ch4_k = 245.0;
        t_liq_lox_k = 90.8;
        t_liq_ch4_k = 111.8;
        p_lox_pa = kPTargetLoxPa;
        p_ch4_pa = kPTargetCh4Pa;
        const double v_ul = std::max(1.2, v_lox_tank_m3 - m_lox_init_kg / std::max(rho_lox, 100.0));
        const double v_uc = std::max(1.2, v_ch4_tank_m3 - m_ch4_init_kg / std::max(rho_ch4, 100.0));
        // Initial pad ullage: 80% GOX + 20% He pressure share in LOX, 100% GCH4 in CH4
        m_gox_kg = (0.80 * p_lox_pa * v_ul) / (kRO2 * t_ull_lox_k);
        m_he_lox_kg = (0.20 * p_lox_pa * v_ul) / (kRHe * t_ull_lox_k);
        m_gch4_kg = (p_ch4_pa * v_uc) / (kRCh4 * t_ull_ch4_k);
        m_copv_he_kg = 38.0;
        total_vented_kg = 0.0;
        total_boiloff_conserved_kg = 0.0;
        peak_p_lox_bar = p_lox_pa * 1e-5;
        min_p_lox_bar = p_lox_pa * 1e-5;
        peak_p_ch4_bar = p_ch4_pa * 1e-5;
        min_p_ch4_bar = p_ch4_pa * 1e-5;
        passivation_completed = false;
    }

    [[nodiscard]] AutogenousPressOut step(
        double dt_s,
        double m_lox_kg,
        double m_ch4_kg,
        double v_lox_tank_m3,
        double v_ch4_tank_m3,
        double rho_lox,
        double rho_ch4,
        double tank_radius_m,
        double delivered_flow_kg_s,
        double tank_wall_temp_k,
        double slosh_lox_amp_m,
        double slosh_ch4_amp_m,
        bool on_pad,
        bool touchdown_detected,
        double t_since_touchdown_s
    ) noexcept {
        if (on_pad) {
            return {p_lox_pa, p_ch4_pa, t_liq_lox_k, t_liq_ch4_k, 0.0, 0.0, 0.0, false};
        }
        const double r_l = std::max(100.0, rho_lox);
        const double r_c = std::max(100.0, rho_ch4);
        const double v_ul = std::max(1.2, v_lox_tank_m3 - std::max(0.0, m_lox_kg) / r_l);
        const double v_uc = std::max(1.2, v_ch4_tank_m3 - std::max(0.0, m_ch4_kg) / r_c);
        const double r_tk = std::max(0.5, tank_radius_m);

        // 1. Common-bulkhead conductive heat transfer (CH4 ~112 K -> LOX ~91 K)
        const double a_cb = kPi * r_tk * r_tk * 1.15;
        const double q_cb_w = 18.0 * a_cb * (t_liq_ch4_k - t_liq_lox_k);
        if (m_lox_kg > 20.0) {
            t_liq_lox_k = clamp_val(
                t_liq_lox_k + (q_cb_w * dt_s) / (std::max(m_lox_kg, 50.0) * 1'699.0), 86.0, 99.0
            );
        }
        if (m_ch4_kg > 10.0) {
            t_liq_ch4_k = clamp_val(
                t_liq_ch4_k - (q_cb_w * dt_s) / (std::max(m_ch4_kg, 30.0) * 3'480.0), 104.0, 120.0
            );
        }

        // 2. Exact boiloff mass conservation (wall heat leak -> vapor mass added to ullage!)
        const double f_l = clamp_val(m_lox_kg / 54'000.0, 0.0, 1.0);
        const double f_c = clamp_val(m_ch4_kg / 15'200.0, 0.0, 1.0);
        const double q_wl = 1.65 * (112.0 * f_l) * std::max(0.0, tank_wall_temp_k - t_liq_lox_k);
        const double q_wc = 1.65 * (79.8 * f_c) * std::max(0.0, tank_wall_temp_k - t_liq_ch4_k);
        const double dm_boil_l =
            (m_lox_kg > 12.0) ? std::min(m_lox_kg - 12.0, (q_wl / 213'000.0) * dt_s) : 0.0;
        const double dm_boil_c =
            (m_ch4_kg > 6.0) ? std::min(m_ch4_kg - 6.0, (q_wc / 510'000.0) * dt_s) : 0.0;
        total_boiloff_conserved_kg += dm_boil_l + dm_boil_c;

        // 3. Slosh interface condensation collapse (exact mass conservation back to liquid)
        const double sl_l_frac = clamp_val(slosh_lox_amp_m / r_tk, 0.0, 1.0);
        const double sl_c_frac = clamp_val(slosh_ch4_amp_m / r_tk, 0.0, 1.0);
        const double dm_cond_l =
            std::min(0.25 * m_gox_kg, 0.045 * sl_l_frac * m_gox_kg *
                                          clamp_val((t_ull_lox_k - t_liq_lox_k) / t_ull_lox_k, 0.0, 1.0) *
                                          dt_s);
        const double dm_cond_c =
            std::min(0.25 * m_gch4_kg, 0.035 * sl_c_frac * m_gch4_kg *
                                           clamp_val((t_ull_ch4_k - t_liq_ch4_k) / t_ull_ch4_k, 0.0, 1.0) *
                                           dt_s);

        m_gox_kg = std::max(0.05, m_gox_kg + dm_boil_l - dm_cond_l);
        m_gch4_kg = std::max(0.05, m_gch4_kg + dm_boil_c - dm_cond_c);

        // 4. Current tank pressures & ullage expansion/wall thermal relaxation
        const double dv_l = std::max(0.0, delivered_flow_kg_s * (3.6 / 4.6)) / r_l;
        const double dv_c = std::max(0.0, delivered_flow_kg_s * (1.0 / 4.6)) / r_c;
        const double t_eq_l = 0.30 * clamp_val(tank_wall_temp_k, 180.0, 700.0) + 0.70 * t_liq_lox_k;
        const double t_eq_c = 0.30 * clamp_val(tank_wall_temp_k, 180.0, 700.0) + 0.70 * t_liq_ch4_k;
        const double dt_ul = clamp_val(
            -((0.38 * t_ull_lox_k) / v_ul) * dv_l + (t_eq_l - t_ull_lox_k) / 40.0, -28.0, 28.0
        );
        const double dt_uc = clamp_val(
            -((0.30 * t_ull_ch4_k) / v_uc) * dv_c + (t_eq_c - t_ull_ch4_k) / 40.0, -28.0, 28.0
        );
        t_ull_lox_k = clamp_val(t_ull_lox_k + dt_ul * dt_s, 175.0, 345.0);
        t_ull_ch4_k = clamp_val(t_ull_ch4_k + dt_uc * dt_s, 185.0, 355.0);

        p_lox_pa = (m_gox_kg * kRO2 + m_he_lox_kg * kRHe) * t_ull_lox_k / v_ul;
        p_ch4_pa = (m_gch4_kg * kRCh4) * t_ull_ch4_k / v_uc;

        // 5. Active Autogenous Pressurization (B19: 3.2..4.2 bar) OR Post-Landing Passivation (B20)
        const bool passiv = touchdown_detected && (t_since_touchdown_s >= 1.0);
        double dm_vent = 0.0;
        if (passiv) {
            // B20: Smooth T+1..5 s autonomous tank vent & purge down to 1.50 bar
            const double ramp = clamp_val((t_since_touchdown_s - 1.0) / 0.5, 0.0, 1.0);
            if (p_lox_pa > kPPassivationTargetPa) {
                const double frac_v = clamp_val(
                    ramp * 0.65 * (p_lox_pa - kPPassivationTargetPa) / std::max(p_lox_pa, 50'000.0) *
                        dt_s * 1.4,
                    0.0,
                    0.25
                );
                const double dv_gox = m_gox_kg * frac_v;
                const double dv_he = m_he_lox_kg * frac_v;
                m_gox_kg = std::max(0.05, m_gox_kg - dv_gox);
                m_he_lox_kg = std::max(0.01, m_he_lox_kg - dv_he);
                dm_vent += dv_gox + dv_he;
            }
            if (p_ch4_pa > kPPassivationTargetPa) {
                const double frac_v = clamp_val(
                    ramp * 0.65 * (p_ch4_pa - kPPassivationTargetPa) / std::max(p_ch4_pa, 50'000.0) *
                        dt_s * 1.4,
                    0.0,
                    0.25
                );
                const double dv_gc = m_gch4_kg * frac_v;
                m_gch4_kg = std::max(0.05, m_gch4_kg - dv_gc);
                dm_vent += dv_gc;
            }
        } else if (!touchdown_detected) {
            const bool engines_lit = delivered_flow_kg_s > 5.0;
            if (engines_lit) {
                // Autogenous GOX (360 K) & GCH4 (380 K) heat-exchanger tap regulation -> 3.80/3.75 bar
                const double err_l = kPTargetLoxPa - p_lox_pa;
                const double dm_gox_ff = (kPTargetLoxPa * dv_l) / (kRO2 * 360.0);
                const double dm_gox_fb = (err_l > 0.0) ? ((err_l * v_ul) / (kRO2 * 360.0 * 0.45)) : 0.0;
                const double dm_gox_in = clamp_val(dm_gox_ff + dm_gox_fb, 0.0, 22.0) * dt_s;
                if (dm_gox_in > 0.0) {
                    const double m_tot_l = m_gox_kg + dm_gox_in;
                    t_ull_lox_k = clamp_val(
                        (m_gox_kg * t_ull_lox_k + dm_gox_in * 360.0) / m_tot_l, 175.0, 345.0
                    );
                    m_gox_kg = m_tot_l;
                }
                const double err_c = kPTargetCh4Pa - p_ch4_pa;
                const double dm_gc_ff = (kPTargetCh4Pa * dv_c) / (kRCh4 * 380.0);
                const double dm_gc_fb = (err_c > 0.0) ? ((err_c * v_uc) / (kRCh4 * 380.0 * 0.45)) : 0.0;
                const double dm_gc_in = clamp_val(dm_gc_ff + dm_gc_fb, 0.0, 14.0) * dt_s;
                if (dm_gc_in > 0.0) {
                    const double m_tot_c = m_gch4_kg + dm_gc_in;
                    t_ull_ch4_k = clamp_val(
                        (m_gch4_kg * t_ull_ch4_k + dm_gc_in * 380.0) / m_tot_c, 185.0, 355.0
                    );
                    m_gch4_kg = m_tot_c;
                }
            } else {
                // Coast/flip: adiabatic COPV He makeup keeps both tanks >= 3.45 bar against slosh collapse
                if (p_lox_pa < kPMinCoastPa && m_copv_he_kg > 0.2) {
                    const double dm_he = std::min(
                        m_copv_he_kg - 0.2,
                        clamp_val((kPMinCoastPa - p_lox_pa) * v_ul / (kRHe * 260.0 * 0.65), 0.0, 1.8) *
                            dt_s
                    );
                    m_he_lox_kg += dm_he;
                    m_copv_he_kg -= dm_he;
                }
                if (p_ch4_pa < (kPMinCoastPa - 5'000.0) && m_copv_he_kg > 0.2) {
                    const double dm_eq = std::min(
                        m_copv_he_kg - 0.2,
                        clamp_val(
                            ((kPMinCoastPa - 5'000.0) - p_ch4_pa) * v_uc / (kRCh4 * 260.0 * 0.65),
                            0.0,
                            1.5
                        ) * dt_s
                    );
                    m_gch4_kg += dm_eq;
                    m_copv_he_kg = std::max(0.2, m_copv_he_kg - 0.25 * dm_eq);
                }
            }
        }

        // Recompute pressures and apply proportional overpressure relief valve (> 4.15 bar)
        p_lox_pa = (m_gox_kg * kRO2 + m_he_lox_kg * kRHe) * t_ull_lox_k / v_ul;
        p_ch4_pa = (m_gch4_kg * kRCh4) * t_ull_ch4_k / v_uc;
        if (p_lox_pa > kPReliefCrackPa) {
            const double frac_r = clamp_val(
                2.8 * (p_lox_pa - kPReliefCrackPa) / p_lox_pa * dt_s, 0.0, 0.30
            );
            const double dv_l_g = m_gox_kg * frac_r;
            const double dv_l_h = m_he_lox_kg * frac_r;
            m_gox_kg = std::max(0.05, m_gox_kg - dv_l_g);
            m_he_lox_kg = std::max(0.01, m_he_lox_kg - dv_l_h);
            dm_vent += dv_l_g + dv_l_h;
            p_lox_pa = (m_gox_kg * kRO2 + m_he_lox_kg * kRHe) * t_ull_lox_k / v_ul;
        }
        if (p_ch4_pa > kPReliefCrackPa) {
            const double frac_r = clamp_val(
                2.8 * (p_ch4_pa - kPReliefCrackPa) / p_ch4_pa * dt_s, 0.0, 0.30
            );
            const double dv_c_g = m_gch4_kg * frac_r;
            m_gch4_kg = std::max(0.05, m_gch4_kg - dv_c_g);
            dm_vent += dv_c_g;
            p_ch4_pa = (m_gch4_kg * kRCh4) * t_ull_ch4_k / v_uc;
        }
        total_vented_kg += dm_vent;

        const double pl_bar = p_lox_pa * 1e-5;
        const double pc_bar = p_ch4_pa * 1e-5;
        if (!passiv) {
            if (pl_bar > peak_p_lox_bar) peak_p_lox_bar = pl_bar;
            if (pl_bar < min_p_lox_bar) min_p_lox_bar = pl_bar;
            if (pc_bar > peak_p_ch4_bar) peak_p_ch4_bar = pc_bar;
            if (pc_bar < min_p_ch4_bar) min_p_ch4_bar = pc_bar;
        }
        if (passiv && pl_bar <= 1.65 && pc_bar <= 1.65) {
            passivation_completed = true;
        }
        return {
            p_lox_pa,
            p_ch4_pa,
            t_liq_lox_k,
            t_liq_ch4_k,
            dm_boil_l - dm_cond_l,
            dm_boil_c - dm_cond_c,
            dm_vent,
            passiv,
        };
    }
};

}  // namespace dm100::v32
