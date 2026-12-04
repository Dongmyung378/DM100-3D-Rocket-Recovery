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

    void reset(double f_hz = 17.5, double zeta = 0.065, double gain = 0.025) noexcept {
        freq_hz = clamp_val(f_hz, 8.0, 35.0);
        damping_zeta = clamp_val(zeta, 0.015, 0.30);
        coupling_gain = clamp_val(gain, 0.0, 0.15);
        q_m = 0.0;
        qdot_m_s = 0.0;
        prev_thrust_n = 0.0;
        peak_pogo_g = 0.0;
    }

    [[nodiscard]] PogoStepOut step(
        double dt_s, double thrust_n, double mass_kg, double throttle, double time_s
    ) noexcept {
        const double m = std::max(mass_kg, 5'000.0);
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
    double bank_max_xy_nm{45'000.0};
    double bank_max_z_nm{12'000.0};
    double roll_low_bank_nm{1'500.0};
    double deadband_xy_nm{280.0};
    double deadband_z_nm{80.0};
    double valve_tau_s{0.025};
    Vec3 valve_nm{0.0, 0.0, 0.0};
    double peak_xy_nm{0.0};
    double peak_z_nm{0.0};
    double peak_landing_xy_nm{0.0};
    int pulse_count{0};

    void reset(double max_xy_nm = 45'000.0, double max_z_nm = 12'000.0) noexcept {
        bank_max_xy_nm = std::max(1'000.0, max_xy_nm);
        bank_max_z_nm = std::max(500.0, max_z_nm);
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
            const double db = (i < 2) ? deadband_xy_nm : deadband_z_nm;
            int k_on = 0;
            double v_cmd = 0.0;
            if (rcs_prop_kg > 0.0) {
                const double u = clamp_val(cmd_nm[i], -b_max, b_max);
                const double au = std::abs(u);
                if (au >= db) {
                    const double b_act =
                        (i < 2 || au > roll_low_bank_nm) ? b_max : roll_low_bank_nm;
                    const double duty = clamp_val(au / b_act, 0.0, 1.0);
                    k_on = static_cast<int>(std::floor(duty * 10.0 + 0.5));
                    const double sgn = (u >= 0.0) ? 1.0 : -1.0;
                    if (n_sub >= 4) {
                        const int slot = static_cast<int>(
                            std::floor((static_cast<double>(sub_i) * 10.0) /
                                       static_cast<double>(n_sub))
                        );
                        v_cmd = (slot < k_on) ? (sgn * b_act) : 0.0;
                    } else {
                        v_cmd = sgn * b_act * (static_cast<double>(k_on) / 10.0);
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
    bool upper_attached
) noexcept {
    if (upper_attached || gear_extension <= 0.005 || rho_kg_m3 <= 1e-6) {
        return {};
    }
    const double g_ext = clamp_val(gear_extension, 0.0, 1.0);
    const double s_th = std::sin(0.5 * kPi * g_ext);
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

}  // namespace dm100::v32
