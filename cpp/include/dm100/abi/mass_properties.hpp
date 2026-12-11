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

struct EllipticalTankLiquidPropsCpp {
    double height_m{0.0};
    double cg_station_m{0.0};
    double i_lat_cg{0.0};
    double i_zz_solid{0.0};
    double surf_radius_m{0.0};
};

/// Exact analytical oblate-spheroid (sqrt(2):1) lower dome + cylinder liquid fill, CG, and inertia.
/// When `use_dome == false` or `dome_depth_m <= 1e-9`, reproduces legacy flat-bottom cylinder bit-for-bit.
[[nodiscard]] inline EllipticalTankLiquidPropsCpp elliptical_tank_liquid_props(
    double liquid_mass_kg,
    double density_kg_m3,
    double radius_m,
    double bottom_m,
    double dome_depth_m,
    bool use_dome
) noexcept {
    const double m = std::max(0.0, liquid_mass_kg);
    const double rho = std::max(1.0, density_kg_m3);
    const double r = std::max(0.05, radius_m);
    const double r2 = r * r;
    const double area = kPi * r2;
    if (m <= 1e-12) {
        return {0.0, bottom_m, 0.0, 0.0, use_dome && dome_depth_m > 1e-9 ? r * std::sqrt(0.08) : r};
    }
    if (!use_dome || dome_depth_m <= 1e-9) {
        const double h = m / (rho * area);
        const double cg = bottom_m + 0.5 * h;
        const double i_lat = m * (h * h / 12.0 + r2 / 4.0);
        const double i_zz = 0.5 * m * r2;
        return {h, cg, i_lat, i_zz, r};
    }
    const double b = dome_depth_m;
    const double v_liq = m / rho;
    const double v_dome = (2.0 / 3.0) * area * b;
    if (v_liq <= v_dome) {
        const double w = clamp_val(v_liq / v_dome, 0.0, 1.0);
        // Exact closed-form root of eta^3 - 3*eta^2 + 2*w = 0 on eta in [0, 1]
        const double eta = clamp_val(
            1.0 + 2.0 * std::cos((2.0 * kPi - std::acos(clamp_val(1.0 - w, -1.0, 1.0))) / 3.0),
            0.0,
            1.0
        );
        const double h = eta * b;
        const double y_cg =
            (eta > 1e-12) ? (b * eta * (8.0 - 3.0 * eta) / (4.0 * (3.0 - eta))) : 0.0;
        const double e3 = eta * eta * eta;
        const double e4 = e3 * eta;
        const double e5 = e4 * eta;
        const double i_zz =
            0.5 * rho * kPi * (r2 * r2) * b * ((4.0 / 3.0) * e3 - e4 + 0.2 * e5);
        const double i_lat_apex =
            0.5 * i_zz + rho * area * (b * b * b) * (0.5 * e4 - 0.2 * e5);
        const double i_lat = std::max(0.0, i_lat_apex - m * y_cg * y_cg);
        const double surf_r = r * std::sqrt(std::max(0.08, 2.0 * eta - eta * eta));
        return {h, bottom_m + y_cg, i_lat, i_zz, surf_r};
    }
    const double h_cyl = (v_liq - v_dome) / area;
    const double h = b + h_cyl;
    const double m_dome = rho * v_dome;
    const double m_cyl = std::max(0.0, m - m_dome);
    const double y_dome = 0.625 * b;
    const double y_cyl = b + 0.5 * h_cyl;
    const double y_cg = (m_dome * y_dome + m_cyl * y_cyl) / m;
    const double i_zz = 0.4 * m_dome * r2 + 0.5 * m_cyl * r2;
    const double i_lat_dome_cg = m_dome * (0.2 * r2 + (19.0 / 320.0) * b * b);
    const double i_lat_cyl_cg = m_cyl * (h_cyl * h_cyl / 12.0 + 0.25 * r2);
    const double dy_d = y_dome - y_cg;
    const double dy_c = y_cyl - y_cg;
    const double i_lat =
        i_lat_dome_cg + m_dome * dy_d * dy_d + i_lat_cyl_cg + m_cyl * dy_c * dy_c;
    return {h, bottom_m + y_cg, i_lat, i_zz, r};
}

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
    double main_propellant_kg,
    const DualTankGeomCpp& dtg,
    bool use_dome = false,
    double m_lox_override_kg = -1.0,
    double m_ch4_override_kg = -1.0
) noexcept {
    const double main_p = main_propellant_kg > 0.0 ? main_propellant_kg : 0.0;
    const double m_lox =
        (m_lox_override_kg >= 0.0) ? std::max(0.0, m_lox_override_kg) : (main_p * dtg.lox_mass_fraction());
    const double m_ch4 =
        (m_ch4_override_kg >= 0.0) ? std::max(0.0, m_ch4_override_kg) : std::max(0.0, main_p - m_lox);
    const auto pl = elliptical_tank_liquid_props(
        m_lox, dtg.lox_density_kg_m3, dtg.tank_inner_radius_m, dtg.lox_bottom_m,
        dtg.common_bulkhead_dome_depth_m, use_dome
    );
    const auto pc = elliptical_tank_liquid_props(
        m_ch4, dtg.ch4_density_kg_m3, dtg.tank_inner_radius_m, dtg.ch4_bottom_m,
        dtg.common_bulkhead_dome_depth_m, use_dome
    );
    return {m_lox, pl.height_m, pl.cg_station_m, m_ch4, pc.height_m, pc.cg_station_m};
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
    const DualTankGeomCpp* dual_tank_geom_override = nullptr,
    double m_lox_override_kg = -1.0,
    double m_ch4_override_kg = -1.0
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
        const bool use_dome = v.use_v60_core_physics;
        const double m_lox =
            (m_lox_override_kg >= 0.0) ? std::max(0.0, m_lox_override_kg) : (main_prop * dtg.lox_mass_fraction());
        const double m_ch4 =
            (m_ch4_override_kg >= 0.0) ? std::max(0.0, m_ch4_override_kg) : std::max(0.0, main_prop - m_lox);
        const auto pl = elliptical_tank_liquid_props(
            m_lox, dtg.lox_density_kg_m3, r_in, dtg.lox_bottom_m,
            dtg.common_bulkhead_dome_depth_m, use_dome
        );
        const auto pc = elliptical_tank_liquid_props(
            m_ch4, dtg.ch4_density_kg_m3, r_in, dtg.ch4_bottom_m,
            dtg.common_bulkhead_dome_depth_m, use_dome
        );
        // L2.4: Baffled cryogenic liquid roll-inertia participation factor (~18% vs rigid solid)
        const double kappa_roll = v.use_v60_core_physics ? 0.18 : 1.0;

        const double i_lox = pl.i_lat_cg;
        const double izz_lox = kappa_roll * pl.i_zz_solid;
        const double i_ch4 = pc.i_lat_cg;
        const double izz_ch4 = kappa_roll * pc.i_zz_solid;

        const double s_rcs = v.rcs_station_m;
        const double i_rcs = rcs_mass * (0.5 * r2);
        const double izz_rcs = rcs_mass * r2;

        double tot = m_eng + airframe_mass + m_gear + m_lox + m_ch4 + rcs_mass + m_fin;
        double mom = m_eng * s_eng + airframe_mass * s_air + m_gear * gear_st +
                     m_lox * pl.cg_station_m + m_ch4 * pc.cg_station_m + rcs_mass * s_rcs +
                     m_fin * v.fin_station_m;
        if (upper_attached) {
            tot += upper_mass;
            mom += upper_mass * v.upper_station_m;
        }
        const double cg = mom / tot;

        auto sq = [](double x) noexcept { return x * x; };
        double i_lat = i_eng + m_eng * sq(s_eng - cg) + i_air + airframe_mass * sq(s_air - cg) +
                       i_gear + m_gear * sq(gear_st - cg) + i_lox + m_lox * sq(pl.cg_station_m - cg) +
                       i_ch4 + m_ch4 * sq(pc.cg_station_m - cg) + i_rcs + rcs_mass * sq(s_rcs - cg) +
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
                m_lox * sq(pl.cg_station_m - booster_cg) + i_ch4 +
                m_ch4 * sq(pc.cg_station_m - booster_cg) + i_rcs +
                rcs_mass * sq(s_rcs - booster_cg) + i_fin +
                m_fin * sq(v.fin_station_m - booster_cg);
            i_lat = i_lat + (inertia_scale - 1.0) * booster_i + i_up +
                    upper_mass * sq(v.upper_station_m - cg);
            i_roll = roll_sc * izz_booster + izz_up;
        } else {
            i_lat *= inertia_scale;
            i_roll = roll_sc * izz_booster;
        }
        return {tot, cg, {i_lat, i_lat, i_roll}, pl.height_m + pc.height_m};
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
