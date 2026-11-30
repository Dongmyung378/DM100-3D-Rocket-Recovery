#pragma once

/// Exact C++20 mirror of `config.py:mass_properties_3d` and `dual_tank_propellant_levels`.
/// Strict IEEE-754 float64 parity (< 1e-15 relative difference vs Python Golden Reference).
/// Zero MuJoCo dependencies — shared cleanly by both `dm100_fsw` and `dm100_plant`.

#include <algorithm>
#include <array>
#include <cmath>

#include "dm100/abi/wire_types.hpp"
#include "dm100/linalg.hpp"

namespace dm100::abi {

struct DualTankLevelsCpp {
    double m_lox{0.0};
    double h_lox{0.0};
    double cg_lox{0.0};
    double m_ch4{0.0};
    double h_ch4{0.0};
    double cg_ch4{0.0};
};

struct MassProperties3DCpp {
    double total_mass_kg{0.0};
    double cg_station_m{0.0};
    Vec3 inertia_diag_kg_m2{0.0, 0.0, 0.0};
    double fuel_height_m{0.0};
};

[[nodiscard]] inline DualTankLevelsCpp dual_tank_propellant_levels(
    double main_propellant_kg, const DualTankGeomCpp& dtg
) noexcept {
    const double main_p = main_propellant_kg > 0.0 ? main_propellant_kg : 0.0;
    const double area = kPi * dtg.tank_inner_radius_m * dtg.tank_inner_radius_m;
    const double m_lox = main_p * dtg.lox_mass_fraction();
    const double m_ch4 = main_p - m_lox;
    const double h_lox = m_lox / (dtg.lox_density_kg_m3 * area);
    const double h_ch4 = m_ch4 / (dtg.ch4_density_kg_m3 * area);
    const double cg_lox = dtg.lox_bottom_m + 0.5 * h_lox;
    const double cg_ch4 = dtg.ch4_bottom_m + 0.5 * h_ch4;
    return {m_lox, h_lox, cg_lox, m_ch4, h_ch4, cg_ch4};
}

[[nodiscard]] inline MassProperties3DCpp mass_properties_3d(
    double total_mass_kg,
    double gear_extension,
    const VehicleConfigCpp& v,
    bool upper_attached = false,
    double airframe_mass_offset_kg = 0.0,
    double inertia_scale = 1.0,
    double inertia_roll_scale = -1.0,  // < 0 means use inertia_scale
    bool dual_tank = false,
    double rcs_propellant_kg = -1.0,  // < 0 means None (use default budget cap)
    const DualTankGeomCpp* dual_tank_geom_override = nullptr
) noexcept {
    const double upper_mass = v.upper_total_mass_kg;
    const double roll_sc = (inertia_roll_scale < 0.0) ? inertia_scale : inertia_roll_scale;

    const double airframe_mass = v.airframe_mass_kg + airframe_mass_offset_kg;
    const double fixed_dry = v.engine_mass_kg + airframe_mass + v.gear_mass_kg + v.fin_mass_kg +
                             (upper_attached ? upper_mass : 0.0);

    const double r = v.body_radius_m;
    const double r2 = r * r;
    const double dep = clamp_val(gear_extension, 0.0, 1.0);
    const double gear_st =
        (1.0 - dep) * v.gear_retracted_station_m + dep * v.gear_deployed_station_m;
    const double gear_r = (1.0 - dep) * r + dep * (0.5 * v.gear_half_span_m);

    const double m_eng = v.engine_mass_kg;
    const double s_eng = v.engine_station_m;
    const double noz_r2 = v.nozzle_radius_m * v.nozzle_radius_m;
    const double i_eng = m_eng * ((2.0 * s_eng) * (2.0 * s_eng) / 12.0 + noz_r2 / 4.0);
    const double izz_eng = 0.5 * m_eng * noz_r2;

    const double s_air = v.airframe_station_m;
    const double i_air = airframe_mass * (v.body_length_m * v.body_length_m / 12.0 + r2 / 4.0);
    const double izz_air = airframe_mass * r2;

    const double m_gear = v.gear_mass_kg;
    const double i_gear = m_gear * (gear_r * gear_r);
    const double izz_gear = m_gear * (gear_r * gear_r);

    const double m_fin = v.fin_mass_kg;
    const double i_fin = m_fin * (v.fin_mean_mass_radius_m * v.fin_mean_mass_radius_m);
    const double izz_fin = i_fin;

    if (dual_tank) {
        const DualTankGeomCpp& dtg =
            (dual_tank_geom_override != nullptr) ? *dual_tank_geom_override : v.dual_tank_geom;
        const double avail_prop = std::max(0.0, total_mass_kg - fixed_dry);
        const double rcs_mass =
            (rcs_propellant_kg < 0.0)
                ? std::min(v.rcs_propellant_kg, avail_prop)
                : std::max(0.0, std::min(rcs_propellant_kg, avail_prop));
        const double main_prop = std::max(0.0, avail_prop - rcs_mass);

        const double r_in = dtg.tank_inner_radius_m;
        const double r_in2 = r_in * r_in;
        const auto lv = dual_tank_propellant_levels(main_prop, dtg);

        const double i_lox = lv.m_lox * (lv.h_lox * lv.h_lox / 12.0 + r_in2 / 4.0);
        const double izz_lox = 0.5 * lv.m_lox * r_in2;
        const double i_ch4 = lv.m_ch4 * (lv.h_ch4 * lv.h_ch4 / 12.0 + r_in2 / 4.0);
        const double izz_ch4 = 0.5 * lv.m_ch4 * r_in2;

        const double s_rcs = v.rcs_station_m;
        const double i_rcs = rcs_mass * (0.5 * r2);
        const double izz_rcs = rcs_mass * r2;

        double tot = m_eng + airframe_mass + m_gear + lv.m_lox + lv.m_ch4 + rcs_mass + m_fin;
        double mom = m_eng * s_eng + airframe_mass * s_air + m_gear * gear_st +
                     lv.m_lox * lv.cg_lox + lv.m_ch4 * lv.cg_ch4 + rcs_mass * s_rcs +
                     m_fin * v.fin_station_m;
        if (upper_attached) {
            tot += upper_mass;
            mom += upper_mass * v.upper_station_m;
        }
        const double cg = mom / tot;

        auto sq = [](double x) noexcept { return x * x; };
        double i_lat = i_eng + m_eng * sq(s_eng - cg) + i_air + airframe_mass * sq(s_air - cg) +
                       i_gear + m_gear * sq(gear_st - cg) + i_lox + lv.m_lox * sq(lv.cg_lox - cg) +
                       i_ch4 + lv.m_ch4 * sq(lv.cg_ch4 - cg) + i_rcs + rcs_mass * sq(s_rcs - cg) +
                       i_fin + m_fin * sq(v.fin_station_m - cg);
        const double izz_booster =
            izz_eng + izz_air + izz_gear + izz_lox + izz_ch4 + izz_rcs + izz_fin;
        double i_roll = 0.0;

        if (upper_attached) {
            const double i_up =
                upper_mass * (v.upper_length_m * v.upper_length_m / 12.0 + r2 / 4.0);
            const double izz_up = 0.5 * upper_mass * r2;
            const double booster_tot = tot - upper_mass;
            const double booster_cg = (mom - upper_mass * v.upper_station_m) / booster_tot;
            const double booster_i =
                i_eng + m_eng * sq(s_eng - booster_cg) + i_air +
                airframe_mass * sq(s_air - booster_cg) + i_gear +
                m_gear * sq(gear_st - booster_cg) + i_lox +
                lv.m_lox * sq(lv.cg_lox - booster_cg) + i_ch4 +
                lv.m_ch4 * sq(lv.cg_ch4 - booster_cg) + i_rcs +
                rcs_mass * sq(s_rcs - booster_cg) + i_fin +
                m_fin * sq(v.fin_station_m - booster_cg);
            i_lat = i_lat + (inertia_scale - 1.0) * booster_i + i_up +
                    upper_mass * sq(v.upper_station_m - cg);
            i_roll = roll_sc * izz_booster + izz_up;
        } else {
            i_lat *= inertia_scale;
            i_roll = roll_sc * izz_booster;
        }
        return {tot, cg, {i_lat, i_lat, i_roll}, lv.h_lox + lv.h_ch4};
    }

    // Legacy v1 homogeneous-tank branch (bit-for-bit untouched)
    const double fuel = std::max(0.0, total_mass_kg - fixed_dry);
    const double fuel_h = fuel / (v.propellant_density_kg_m3 * kPi * r2);
    const double fuel_st = v.tank_bottom_m + 0.5 * fuel_h;
    const double i_fuel = fuel * (fuel_h * fuel_h / 12.0 + r2 / 4.0);
    const double izz_fuel = 0.5 * fuel * r2;

    double tot = m_eng + airframe_mass + m_gear + fuel + m_fin;
    double mom = m_eng * s_eng + airframe_mass * s_air + m_gear * gear_st + fuel * fuel_st +
                 m_fin * v.fin_station_m;
    if (upper_attached) {
        tot += upper_mass;
        mom += upper_mass * v.upper_station_m;
    }
    const double cg = mom / tot;

    auto sq = [](double x) noexcept { return x * x; };
    double i_lat = i_eng + m_eng * sq(s_eng - cg) + i_air + airframe_mass * sq(s_air - cg) +
                   i_gear + m_gear * sq(gear_st - cg) + i_fuel + fuel * sq(fuel_st - cg) + i_fin +
                   m_fin * sq(v.fin_station_m - cg);
    const double izz_booster = izz_eng + izz_air + izz_gear + izz_fuel + izz_fin;
    double i_roll = 0.0;

    if (upper_attached) {
        const double i_up = upper_mass * (v.upper_length_m * v.upper_length_m / 12.0 + r2 / 4.0);
        const double izz_up = 0.5 * upper_mass * r2;
        const double booster_tot = tot - upper_mass;
        const double booster_cg = (mom - upper_mass * v.upper_station_m) / booster_tot;
        const double booster_i =
            i_eng + m_eng * sq(s_eng - booster_cg) + i_air +
            airframe_mass * sq(s_air - booster_cg) + i_gear +
            m_gear * sq(gear_st - booster_cg) + i_fuel + fuel * sq(fuel_st - booster_cg) +
            i_fin + m_fin * sq(v.fin_station_m - booster_cg);
        i_lat = i_lat + (inertia_scale - 1.0) * booster_i + i_up +
                upper_mass * sq(v.upper_station_m - cg);
        i_roll = roll_sc * izz_booster + izz_up;
    } else {
        i_lat *= inertia_scale;
        i_roll = roll_sc * izz_booster;
    }
    return {tot, cg, {i_lat, i_lat, i_roll}, fuel_h};
}

}  // namespace dm100::abi
