#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "dm100/atmosphere_wind.hpp"
#include "dm100/coords.hpp"
#include "dm100/deterministic_rng.hpp"
#include "dm100/earth_wgs84.hpp"
#include "dm100/flex_3d.hpp"
#include "dm100/forces_3d.hpp"
#include "dm100/gnc/allocation_3d.hpp"
#include "dm100/gnc/mekf.hpp"
#include "dm100/gnc/notch_filter.hpp"
#include "dm100/gnc/trajectory_pred.hpp"
#include "dm100/physics/stage2_6dof_upfg.hpp"
#include "dm100/slosh_3d.hpp"
#include "dm100/srp_ge_feed.hpp"

namespace nb = nanobind;
using namespace dm100;

namespace {

template <std::size_t N>
std::array<double, N> read_vec(nb::handle obj) {
    nb::ndarray<const double, nb::c_contig, nb::device::cpu> arr;
    if (nb::try_cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(obj, arr) &&
        arr.size() == N) {
        std::array<double, N> out{};
        const double* ptr = arr.data();
        for (std::size_t i = 0; i < N; ++i) out[i] = ptr[i];
        return out;
    }
    if (nb::isinstance<nb::tuple>(obj)) {
        nb::tuple t = nb::borrow<nb::tuple>(obj);
        if (t.size() == N) {
            std::array<double, N> out{};
            for (std::size_t i = 0; i < N; ++i) out[i] = nb::cast<double>(t[i]);
            return out;
        }
    }
    nb::object np = nb::module_::import_("numpy");
    nb::object flat = np.attr("ascontiguousarray")(obj, np.attr("float64")).attr("reshape")(N);
    auto a2 = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(flat);
    std::array<double, N> out{};
    const double* ptr = a2.data();
    for (std::size_t i = 0; i < N; ++i) out[i] = ptr[i];
    return out;
}

nb::ndarray<nb::numpy, double, nb::shape<3>> to_np3(const Vec3& v) {
    auto* data = new double[3]{v[0], v[1], v[2]};
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return nb::ndarray<nb::numpy, double, nb::shape<3>>(data, {3}, owner);
}

nb::ndarray<nb::numpy, double, nb::shape<4>> to_np4(const Vec4& v) {
    auto* data = new double[4]{v[0], v[1], v[2], v[3]};
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return nb::ndarray<nb::numpy, double, nb::shape<4>>(data, {4}, owner);
}

nb::ndarray<nb::numpy, double, nb::shape<3, 3>> to_np3x3(const Mat3& m) {
    auto* data = new double[9]{m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]};
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return nb::ndarray<nb::numpy, double, nb::shape<3, 3>>(data, {3, 3}, owner);
}

gnc::Mat15 read_mat15(nb::handle obj) {
    nb::ndarray<const double, nb::c_contig, nb::device::cpu> arr;
    gnc::Mat15 out{};
    if (nb::try_cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(obj, arr) &&
        arr.size() == 225) {
        const double* ptr = arr.data();
        for (std::size_t i = 0; i < 225; ++i) out.data[i] = ptr[i];
        return out;
    }
    nb::object np = nb::module_::import_("numpy");
    nb::object flat = np.attr("ascontiguousarray")(obj, np.attr("float64")).attr("reshape")(225);
    auto a2 = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(flat);
    const double* ptr = a2.data();
    for (std::size_t i = 0; i < 225; ++i) out.data[i] = ptr[i];
    return out;
}

nb::ndarray<nb::numpy, double, nb::shape<15, 15>> to_np15x15(const gnc::Mat15& m) {
    auto* data = new double[225];
    for (std::size_t i = 0; i < 225; ++i) data[i] = m.data[i];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return nb::ndarray<nb::numpy, double, nb::shape<15, 15>>(data, {15, 15}, owner);
}

}  // namespace

NB_MODULE(_dm100_cpp, m) {
    m.doc() = "DM100 3D v2.1 C++20 accelerated 6DOF physics & GNC core (nanobind)";
    m.attr("__cpp_standard__") = static_cast<long>(__cplusplus);

    // --- Coords ---
    m.def(
        "normalize_quat_wxyz",
        [](nb::handle q, bool canonical) {
            return to_np4(coords::normalize_quat_wxyz(read_vec<4>(q), canonical));
        },
        nb::arg("q"),
        nb::arg("canonical") = false
    );
    m.def("quat_conjugate_wxyz", [](nb::handle q) {
        return to_np4(coords::quat_conjugate_wxyz(read_vec<4>(q)));
    });
    m.def("quat_multiply_wxyz", [](nb::handle q1, nb::handle q2) {
        return to_np4(coords::quat_multiply_wxyz(read_vec<4>(q1), read_vec<4>(q2)));
    });
    m.def("axis_angle_to_quat_wxyz", [](nb::handle axis, double angle_rad) {
        return to_np4(coords::axis_angle_to_quat_wxyz(read_vec<3>(axis), angle_rad));
    });
    m.def("quat_to_rotmat", [](nb::handle q) {
        return to_np3x3(coords::quat_to_rotmat(read_vec<4>(q)));
    });
    m.def("rotmat_to_quat_wxyz", [](nb::handle r) {
        return to_np4(coords::rotmat_to_quat_wxyz(read_vec<9>(r)));
    });
    m.def("rotate_body_to_world", [](nb::handle q, nb::handle v) {
        return to_np3(coords::rotate_body_to_world(read_vec<4>(q), read_vec<3>(v)));
    });
    m.def("rotate_world_to_body", [](nb::handle q, nb::handle v) {
        return to_np3(coords::rotate_world_to_body(read_vec<4>(q), read_vec<3>(v)));
    });
    m.def("tilt_angle_rad", [](nb::handle q) { return coords::tilt_angle_rad(read_vec<4>(q)); });
    m.def("roll_angle_rad", [](nb::handle q) { return coords::roll_angle_rad(read_vec<4>(q)); });
    m.def("roll_angle_az_rad", [](nb::handle q, double az_deg) {
        return coords::roll_angle_az_rad(read_vec<4>(q), az_deg);
    });
    m.def("com_to_base_pos_enu", [](nb::handle pos, nb::handle q, double cg) {
        return to_np3(coords::com_to_base_pos_enu(read_vec<3>(pos), read_vec<4>(q), cg));
    });
    m.def("base_to_com_pos_enu", [](nb::handle pos, nb::handle q, double cg) {
        return to_np3(coords::base_to_com_pos_enu(read_vec<3>(pos), read_vec<4>(q), cg));
    });
    m.def(
        "com_state_from_base",
        [](nb::handle p_base, nb::handle q_raw, nb::handle v_base, nb::handle omega_b, double cg) {
            const auto out = coords::com_state_from_base(
                read_vec<3>(p_base), read_vec<4>(q_raw), read_vec<3>(v_base), read_vec<3>(omega_b), cg
            );
            return std::make_tuple(to_np3(out.p_com), to_np3(out.v_com), to_np4(out.q_canon));
        }
    );
    m.def("pointing_dir_to_quat_wxyz", [](nb::handle dir_enu) {
        return to_np4(coords::pointing_dir_to_quat_wxyz(read_vec<3>(dir_enu)));
    });
    m.def("pointing_dir_to_quat_az_wxyz", [](nb::handle dir_enu, double az_deg) {
        return to_np4(coords::pointing_dir_to_quat_az_wxyz(read_vec<3>(dir_enu), az_deg));
    });

    // --- Earth WGS84 & Gravity ---
    m.def("fast_gravity", &earth::fast_gravity);
    m.def("wgs84_radii_of_curvature", &earth::wgs84_radii_of_curvature);
    m.def("wgs84_normal_gravity", &earth::wgs84_normal_gravity);
    m.def(
        "wgs84_coriolis_and_transport_enu",
        [](double alt, nb::handle vel, double lat, bool cor, bool planar) {
            return to_np3(
                earth::wgs84_coriolis_and_transport_enu(alt, read_vec<3>(vel), lat, cor, planar)
            );
        }
    );
    m.def("eci_j2_gravity", [](nb::handle r) {
        return to_np3(earth::eci_j2_gravity(read_vec<3>(r)));
    });
    m.def("eci_j2_j4_gravity", [](nb::handle r) {
        return to_np3(earth::eci_j2_j4_gravity(read_vec<3>(r)));
    });
    m.def("ecef_to_geodetic_bowring", [](nb::handle r) {
        const auto g = earth::ecef_to_geodetic_bowring(read_vec<3>(r));
        return std::make_tuple(g.latitude_deg, g.longitude_deg, g.altitude_m);
    });
    m.def(
        "enu_to_eci_state_epoch",
        [](nb::handle p, nb::handle v, double lat, double lon, double gmst) {
            const auto [re, ve] =
                earth::enu_to_eci_state_epoch(read_vec<3>(p), read_vec<3>(v), lat, lon, gmst);
            return std::make_tuple(to_np3(re), to_np3(ve));
        },
        nb::arg("pos_enu_m"),
        nb::arg("vel_enu_m_s"),
        nb::arg("latitude_deg"),
        nb::arg("longitude_deg") = 0.0,
        nb::arg("gmst_rad") = 0.0
    );
    m.def(
        "wgs84_enu_dynamic_gravity_and_coriolis",
        [](nb::handle p, nb::handle v, double lat, double lon, bool cor) {
            const auto out = earth::wgs84_enu_dynamic_gravity_and_coriolis(
                read_vec<3>(p), read_vec<3>(v), lat, lon, cor
            );
            return std::make_tuple(
                to_np3(out.accel_enu_m_s2),
                std::make_tuple(
                    out.geodetic.latitude_deg, out.geodetic.longitude_deg, out.geodetic.altitude_m
                ),
                to_np3(out.r_ecef_m)
            );
        },
        nb::arg("pos_enu_m"),
        nb::arg("vel_enu_m_s"),
        nb::arg("launch_lat_deg"),
        nb::arg("launch_lon_deg") = 0.0,
        nb::arg("coriolis_enabled") = true
    );
    m.def(
        "wgs84_local_vertical_j2_j4_and_transport",
        [](nb::handle p, nb::handle v, double lat, double lon, bool cor, bool planar) {
            const auto out = earth::wgs84_local_vertical_j2_j4_and_transport(
                read_vec<3>(p), read_vec<3>(v), lat, lon, cor, planar
            );
            return std::make_tuple(
                out.gravity_down_m_s2,
                to_np3(out.transport_coriolis_enu_m_s2),
                std::make_tuple(
                    out.geodetic.latitude_deg, out.geodetic.longitude_deg, out.geodetic.altitude_m
                ),
                to_np3(out.r_ecef_m)
            );
        },
        nb::arg("pos_enu_m"),
        nb::arg("vel_enu_m_s"),
        nb::arg("launch_lat_deg"),
        nb::arg("launch_lon_deg") = 0.0,
        nb::arg("coriolis_enabled") = true,
        nb::arg("planar_coriolis_only") = false
    );

    // --- L12.3 / L12.5 Atmosphere & LCC kernels ---
    m.def("geometric_to_geopotential_m", &atmo::geometric_to_geopotential_m);
    m.def("sutherland_viscosity_pa_s", &atmo::sutherland_viscosity_pa_s);
    m.def("air_gamma_of_temperature", &atmo::air_gamma_of_temperature);
    m.def("monin_obukhov_log_wind_scale", &atmo::monin_obukhov_log_wind_scale,
          nb::arg("altitude_m"), nb::arg("z_ref_m") = 10.0, nb::arg("z0_m") = 0.03);
    m.def(
        "nrlmsise00_atmosphere",
        [](double h, double t0, double p0, double ds, double us, double f107, double ap) {
            const auto s = atmo::nrlmsise00_atmosphere(h, t0, p0, ds, us, f107, ap);
            return std::make_tuple(
                s.temperature_k,
                s.pressure_pa,
                s.density_kg_m3,
                s.mean_molar_mass_g_mol,
                s.viscosity_pa_s,
                s.gamma
            );
        },
        nb::arg("altitude_m"),
        nb::arg("sea_level_temperature_k") = 288.15,
        nb::arg("sea_level_pressure_pa") = 101325.0,
        nb::arg("density_scale") = 1.0,
        nb::arg("upper_air_density_scale") = 1.0,
        nb::arg("f107_sfu") = 150.0,
        nb::arg("ap_index") = 15.0
    );
    m.def(
        "evaluate_launch_commit_criteria",
        [](double gw, double us, double qa, double hs, bool asds) {
            const auto ev = atmo::evaluate_launch_commit_criteria(gw, us, qa, hs, asds);
            return std::make_tuple(
                ev.go_for_launch,
                ev.ground_wind_ok,
                ev.upper_shear_ok,
                ev.max_q_alpha_ok,
                ev.sea_state_ok,
                ev.min_margin
            );
        },
        nb::arg("ground_wind_m_s"),
        nb::arg("upper_wind_shear_m_s"),
        nb::arg("predicted_max_q_alpha_kpa_deg"),
        nb::arg("sea_state_hs_m") = 0.0,
        nb::arg("asds_recovery") = false
    );

    // --- L15.5 Deterministic Philox4x64-10 PRNG ---
    nb::class_<rng::Philox4x64Rng>(m, "Philox4x64RngCpp")
        .def(
            nb::init<std::uint64_t, std::uint64_t>(),
            nb::arg("seed") = 0ULL,
            nb::arg("stream_id") = 0ULL
        )
        .def("reset", &rng::Philox4x64Rng::reset, nb::arg("seed"), nb::arg("stream_id") = 0ULL)
        .def("next_u64", &rng::Philox4x64Rng::next_u64)
        .def("next_uniform", &rng::Philox4x64Rng::next_uniform)
        .def("next_normal", &rng::Philox4x64Rng::next_normal);

    // --- B11 / L11.1-L11.6 Authoritative C++20 6DOF Stage-2 UPFG + SPOUA Deorbit ---
    m.def(
        "evaluate_stage2_6dof_upfg",
        [](nb::handle pos_sep, nb::handle vel_sep, nb::dict cfg_dict) {
            orbit::Stage2UpfgConfigCpp cfg{};
            auto get_d = [&](const char* key, double& dst) {
                if (cfg_dict.contains(key)) dst = nb::cast<double>(cfg_dict[key]);
            };
            auto get_b = [&](const char* key, bool& dst) {
                if (cfg_dict.contains(key)) dst = nb::cast<bool>(cfg_dict[key]);
            };
            get_d("dry_mass_kg", cfg.dry_mass_kg);
            get_d("propellant_mass_kg", cfg.propellant_mass_kg);
            get_d("payload_mass_kg", cfg.payload_mass_kg);
            get_d("fairing_mass_kg", cfg.fairing_mass_kg);
            get_d("fairing_jettison_min_alt_m", cfg.fairing_jettison_min_alt_m);
            get_d("fairing_max_heat_flux_w_m2", cfg.fairing_max_heat_flux_w_m2);
            get_d("fairing_max_q_pa", cfg.fairing_max_q_pa);
            get_d("vacuum_thrust_n", cfg.vacuum_thrust_n);
            get_d("vacuum_isp_s", cfg.vacuum_isp_s);
            get_d("nozzle_exit_area_m2", cfg.nozzle_exit_area_m2);
            get_d("body_radius_m", cfg.body_radius_m);
            get_d("body_length_m", cfg.body_length_m);
            get_d("target_altitude_m", cfg.target_altitude_m);
            get_d("altitude_tolerance_m", cfg.altitude_tolerance_m);
            get_d("target_inclination_deg", cfg.target_inclination_deg);
            get_d("ignition_coast_s", cfg.ignition_coast_s);
            get_d("max_axial_g", cfg.max_axial_g);
            get_d("chilldown_mass_per_burn_kg", cfg.chilldown_mass_per_burn_kg);
            get_d("mli_boiloff_kg_s", cfg.mli_boiloff_kg_s);
            get_d("unusable_fpr_kg", cfg.unusable_fpr_kg);
            get_d("passivation_vent_dv_m_s", cfg.passivation_vent_dv_m_s);
            get_d("payload_sep_dv_m_s", cfg.payload_sep_dv_m_s);
            get_d("deorbit_target_perigee_m", cfg.deorbit_target_perigee_m);
            get_d("f107_sfu", cfg.f107_sfu);
            get_d("ap_index", cfg.ap_index);
            get_d("launch_latitude_deg", cfg.launch_latitude_deg);
            get_d("launch_longitude_deg", cfg.launch_longitude_deg);
            get_d("epoch_gmst_rad", cfg.epoch_gmst_rad);
            get_b("execute_controlled_deorbit", cfg.execute_controlled_deorbit);
            get_d("replay_post_sep_duration_s", cfg.replay_post_sep_duration_s);
            get_d("replay_hz", cfg.replay_hz);
            get_b("v90_upfg_loft_mode", cfg.v90_upfg_loft_mode);

            const auto r = orbit::evaluate_stage2_6dof_upfg_cpp(
                read_vec<3>(pos_sep), read_vec<3>(vel_sep), cfg
            );
            nb::dict out;
            out["orbit_inserted"] = r.orbit_inserted;
            out["target_altitude_km"] = r.target_altitude_km;
            out["payload_mass_kg"] = r.payload_mass_kg;
            out["burn1_duration_s"] = r.burn1_duration_s;
            out["burn2_duration_s"] = r.burn2_duration_s;
            out["coast_duration_s"] = r.coast_duration_s;
            out["transfer_perigee_km"] = r.transfer_perigee_km;
            out["transfer_apogee_km"] = r.transfer_apogee_km;
            out["final_perigee_km"] = r.final_perigee_km;
            out["final_apogee_km"] = r.final_apogee_km;
            out["mean_radius_altitude_km"] = r.mean_radius_altitude_km;
            out["mean_eccentricity"] = r.mean_eccentricity;
            out["inclination_deg"] = r.inclination_deg;
            out["inclination_error_deg"] = r.inclination_error_deg;
            out["nodal_period_s"] = r.nodal_period_s;
            out["circular_speed_m_s"] = r.circular_speed_m_s;
            out["circularization_dv_m_s"] = r.circularization_dv_m_s;
            out["upper_propellant_remaining_kg"] = r.upper_propellant_remaining_kg;
            out["peak_axial_g"] = r.peak_axial_g;
            out["max_tvc_gimbal_deg"] = r.max_tvc_gimbal_deg;
            out["max_attitude_err_deg"] = r.max_attitude_err_deg;
            out["boiloff_lost_kg"] = r.boiloff_lost_kg;
            out["chilldown_used_kg"] = r.chilldown_used_kg;
            out["drag_dv_loss_m_s"] = r.drag_dv_loss_m_s;
            out["backpressure_dv_loss_m_s"] = r.backpressure_dv_loss_m_s;
            out["fairing_jettisoned"] = r.fairing_jettisoned;
            out["fairing_jettison_alt_km"] = r.fairing_jettison_alt_km;
            out["fairing_jettison_heat_flux_w_m2"] = r.fairing_jettison_heat_flux_w_m2;
            out["fairing_jettison_q_pa"] = r.fairing_jettison_q_pa;
            out["min_fairing_payload_clearance_m"] = r.min_fairing_payload_clearance_m;
            out["deorbit_completed"] = r.deorbit_completed;
            out["deorbit_burn_duration_s"] = r.deorbit_burn_duration_s;
            out["deorbit_propellant_kg"] = r.deorbit_propellant_kg;
            out["deorbit_dv_m_s"] = r.deorbit_dv_m_s;
            out["entry_interface_120km_fpa_deg"] = r.entry_interface_120km_fpa_deg;
            out["entry_interface_speed_m_s"] = r.entry_interface_speed_m_s;
            out["spoua_splashdown_lat_deg"] = r.spoua_splashdown_lat_deg;
            out["spoua_splashdown_lon_deg"] = r.spoua_splashdown_lon_deg;
            out["spoua_footprint_3sigma_km"] = r.spoua_footprint_3sigma_km;
            out["casualty_expectation_ec"] = r.casualty_expectation_ec;
            nb::list samps;
            for (std::size_t i = 0; i < r.n_replay_samples; ++i) {
                const auto& sp = r.replay_samples[i];
                samps.append(std::make_tuple(
                    sp.time_since_sep_s,
                    std::make_tuple(sp.pos_enu_m[0], sp.pos_enu_m[1], sp.pos_enu_m[2]),
                    std::make_tuple(
                        sp.quat_wxyz[0], sp.quat_wxyz[1], sp.quat_wxyz[2], sp.quat_wxyz[3]
                    ),
                    sp.engine_lit
                ));
            }
            out["replay_samples"] = samps;
            return out;
        },
        nb::arg("pos_sep_enu_m"),
        nb::arg("vel_sep_enu_m_s"),
        nb::arg("config") = nb::dict()
    );

    // --- Atmosphere & Wind LUTs ---
    nb::class_<atmo::AtmosphereLUTCORE>(m, "AtmosphereLUTCORE")
        .def(
            nb::init<double, double, double, double, double, bool, double, double>(),
            nb::arg("sea_level_temperature_k") = 288.15,
            nb::arg("sea_level_pressure_pa") = 101325.0,
            nb::arg("density_scale") = 1.0,
            nb::arg("upper_air_density_scale") = 1.0,
            nb::arg("step_m") = 100.0,
            nb::arg("use_v70_nrlmsise00") = false,
            nb::arg("f107_sfu") = 150.0,
            nb::arg("ap_index") = 15.0
        )
        .def("at", [](const atmo::AtmosphereLUTCORE& self, double h) {
            const Vec3 v = self.at(h);
            return std::make_tuple(v[0], v[1], v[2]);
        });

    nb::class_<atmo::Wind3DLUTCORE>(m, "Wind3DLUTCORE")
        .def(nb::init<
             std::vector<double>,
             std::vector<double>,
             std::vector<double>,
             std::vector<double>,
             std::vector<double>,
             std::vector<double>,
             bool,
             double,
             double,
             double,
             double,
             double,
             double,
             double,
             double>())
        .def("at", [](const atmo::Wind3DLUTCORE& self, double h, double t) {
            const Vec3 v = self.at(h, t);
            return std::make_tuple(v[0], v[1], v[2]);
        })
        .def(
            "set_spatial_site2",
            &atmo::Wind3DLUTCORE::set_spatial_site2,
            nb::arg("enabled"),
            nb::arg("site2_x_m"),
            nb::arg("site2_y_m"),
            nb::arg("site2_surface_wx_m_s"),
            nb::arg("site2_surface_wy_m_s"),
            nb::arg("use_monin_obukhov_bl") = false,
            nb::arg("surface_roughness_z0_m") = 0.03
        )
        .def("at_spatial", [](const atmo::Wind3DLUTCORE& self, nb::handle p, double t) {
            const Vec3 v = self.at_spatial(read_vec<3>(p), t);
            return std::make_tuple(v[0], v[1], v[2]);
        });

    // --- Forces & Torques 3D ---
    nb::class_<forces::VehicleForceParams>(m, "VehicleForceParams")
        .def(nb::init<>())
        .def_rw("body_radius_m", &forces::VehicleForceParams::body_radius_m)
        .def_rw("body_length_m", &forces::VehicleForceParams::body_length_m)
        .def_rw("nozzle_station_m", &forces::VehicleForceParams::nozzle_station_m)
        .def_rw("rcs_arm_m", &forces::VehicleForceParams::rcs_arm_m)
        .def_rw("axial_cd_ascent", &forces::VehicleForceParams::axial_cd_ascent)
        .def_rw("axial_cd_descent", &forces::VehicleForceParams::axial_cd_descent)
        .def_rw("normal_cd", &forces::VehicleForceParams::normal_cd)
        .def_rw("transonic_drag_rise", &forces::VehicleForceParams::transonic_drag_rise)
        .def_rw("pressure_center_ascent_m", &forces::VehicleForceParams::pressure_center_ascent_m)
        .def_rw("pressure_center_descent_m", &forces::VehicleForceParams::pressure_center_descent_m)
        .def_rw("slender_lift_slope", &forces::VehicleForceParams::slender_lift_slope)
        .def_rw("ascent_slender_lift_slope", &forces::VehicleForceParams::ascent_slender_lift_slope)
        .def_rw("rotation_damping", &forces::VehicleForceParams::rotation_damping)
        .def_rw("roll_damping", &forces::VehicleForceParams::roll_damping)
        .def_rw("sea_level_thrust_n", &forces::VehicleForceParams::sea_level_thrust_n)
        .def_rw("nozzle_exit_area_m2", &forces::VehicleForceParams::nozzle_exit_area_m2)
        .def_rw("sea_level_isp_s", &forces::VehicleForceParams::sea_level_isp_s)
        .def_rw("rcs_isp_s", &forces::VehicleForceParams::rcs_isp_s)
        .def_rw("gimbal_limit_deg", &forces::VehicleForceParams::gimbal_limit_deg)
        .def_rw("fin_station_m", &forces::VehicleForceParams::fin_station_m)
        .def_rw("fin_radial_center_m", &forces::VehicleForceParams::fin_radial_center_m)
        .def_rw("fin_per_area_m2", &forces::VehicleForceParams::fin_per_area_m2)
        .def_rw("fin_control_max_alpha_deg", &forces::VehicleForceParams::fin_control_max_alpha_deg)
        .def_rw("fin_base_drag_coeff", &forces::VehicleForceParams::fin_base_drag_coeff)
        .def_rw("fin_lift_slope_rad_inv", &forces::VehicleForceParams::fin_lift_slope_rad_inv)
        .def_rw("fin_max_lift_coeff", &forces::VehicleForceParams::fin_max_lift_coeff)
        .def_rw("fin_induced_drag_factor", &forces::VehicleForceParams::fin_induced_drag_factor)
        .def_rw("fin_hinge_arm_m", &forces::VehicleForceParams::fin_hinge_arm_m)
        .def_rw("fin_hinge_limit_nm", &forces::VehicleForceParams::fin_hinge_limit_nm)
        .def_rw("use_v60_core_physics", &forces::VehicleForceParams::use_v60_core_physics);

    m.def(
        "compute_body_aero_3d",
        [](double alt,
           nb::handle vel,
           nb::handle rot_wb,
           nb::handle omega,
           double cg,
           const atmo::AtmosphereLUTCORE& atmo_lut,
           const atmo::Wind3DLUTCORE& wind_lut,
           double time_s,
           const forces::VehicleForceParams& p,
           double drag_scale,
           bool upper_attached,
           nb::handle body_off,
           double ax_mult,
           double cp_shift,
           nb::handle extra_w,
           double thr_base) {
            const auto out = forces::compute_body_aero_3d(
                alt,
                read_vec<3>(vel),
                read_vec<9>(rot_wb),
                read_vec<3>(omega),
                cg,
                atmo_lut,
                wind_lut,
                time_s,
                p,
                drag_scale,
                upper_attached,
                read_vec<3>(body_off),
                ax_mult,
                cp_shift,
                read_vec<3>(extra_w),
                thr_base
            );
            return std::make_tuple(
                to_np3(out.f_world_n),
                to_np3(out.tau_body_nm),
                out.q_pa,
                out.heat_flux_w_m2,
                out.mach,
                out.alpha_deg,
                out.aero_roll_deg
            );
        },
        nb::arg("alt"),
        nb::arg("vel"),
        nb::arg("rot_wb"),
        nb::arg("omega"),
        nb::arg("cg"),
        nb::arg("atmo_lut"),
        nb::arg("wind_lut"),
        nb::arg("time_s"),
        nb::arg("p"),
        nb::arg("drag_scale"),
        nb::arg("upper_attached"),
        nb::arg("body_off"),
        nb::arg("ax_mult"),
        nb::arg("cp_shift"),
        nb::arg("extra_w"),
        nb::arg("thr_base") = 0.0
    );

    m.def(
        "compute_fins_aero_3d",
        [](double alt,
           nb::handle vel,
           nb::handle rot_wb,
           nb::handle omega,
           double cg,
           nb::handle fin_def,
           double fin_ext,
           const atmo::AtmosphereLUTCORE& atmo_lut,
           const atmo::Wind3DLUTCORE& wind_lut,
           double time_s,
           const forces::VehicleForceParams& p,
           double drag_scale,
           bool upper_attached,
           nb::handle body_off,
           nb::handle extra_w) {
            const auto out = forces::compute_fins_aero_3d(
                alt,
                read_vec<3>(vel),
                read_vec<9>(rot_wb),
                read_vec<3>(omega),
                cg,
                read_vec<4>(fin_def),
                fin_ext,
                atmo_lut,
                wind_lut,
                time_s,
                p,
                drag_scale,
                upper_attached,
                read_vec<3>(body_off),
                read_vec<3>(extra_w)
            );
            return std::make_tuple(
                to_np3(out.f_world_n),
                to_np3(out.tau_body_nm),
                std::make_tuple(
                    out.hinges_nm[0], out.hinges_nm[1], out.hinges_nm[2], out.hinges_nm[3]
                )
            );
        }
    );

    m.def(
        "compute_coriolis_and_centrifugal_3d",
        [](double alt, nb::handle vel, double lat, bool cor, bool planar) {
            return to_np3(
                forces::compute_coriolis_and_centrifugal_3d(alt, read_vec<3>(vel), lat, cor, planar)
            );
        }
    );

    m.def(
        "compute_forces_and_torques_3d",
        [](double alt,
           nb::handle vel,
           nb::handle quat,
           nb::handle omega,
           double cg,
           double thr,
           nb::handle gim,
           nb::handle rcs,
           nb::handle fin_def,
           double fin_ext,
           const atmo::AtmosphereLUTCORE& atmo_lut,
           const atmo::Wind3DLUTCORE& wind_lut,
           double time_s,
           const forces::VehicleForceParams& p,
           bool upper_attached,
           double thrust_scale,
           double drag_scale,
           double deliv_ratio,
           nb::handle body_off,
           double ax_mult,
           double cp_shift,
           nb::handle extra_w,
           int active_engines) {
            const auto out = forces::compute_forces_and_torques_3d(
                alt,
                read_vec<3>(vel),
                read_vec<4>(quat),
                read_vec<3>(omega),
                cg,
                thr,
                read_vec<2>(gim),
                read_vec<3>(rcs),
                read_vec<4>(fin_def),
                fin_ext,
                atmo_lut,
                wind_lut,
                time_s,
                p,
                upper_attached,
                thrust_scale,
                drag_scale,
                deliv_ratio,
                read_vec<3>(body_off),
                ax_mult,
                cp_shift,
                read_vec<3>(extra_w),
                active_engines
            );
            return std::make_tuple(
                std::make_tuple(out.force_world_n[0], out.force_world_n[1], out.force_world_n[2]),
                std::make_tuple(out.torque_body_nm[0], out.torque_body_nm[1], out.torque_body_nm[2]),
                std::make_tuple(
                    out.aero_force_world_n[0], out.aero_force_world_n[1], out.aero_force_world_n[2]
                ),
                std::make_tuple(
                    out.aero_torque_body_nm[0],
                    out.aero_torque_body_nm[1],
                    out.aero_torque_body_nm[2]
                ),
                std::make_tuple(
                    out.fin_force_world_n[0], out.fin_force_world_n[1], out.fin_force_world_n[2]
                ),
                std::make_tuple(
                    out.fin_torque_body_nm[0], out.fin_torque_body_nm[1], out.fin_torque_body_nm[2]
                ),
                std::make_tuple(
                    out.fin_hinge_nm[0], out.fin_hinge_nm[1], out.fin_hinge_nm[2], out.fin_hinge_nm[3]
                ),
                out.thrust_n,
                out.main_flow_kg_s,
                out.rcs_flow_kg_s,
                out.dynamic_pressure_pa,
                out.heat_flux_w_m2,
                out.mach,
                out.total_alpha_deg,
                out.aero_roll_deg
            );
        },
        nb::arg("alt"),
        nb::arg("vel"),
        nb::arg("quat"),
        nb::arg("omega"),
        nb::arg("cg"),
        nb::arg("thr"),
        nb::arg("gim"),
        nb::arg("rcs"),
        nb::arg("fin_def"),
        nb::arg("fin_ext"),
        nb::arg("atmo_lut"),
        nb::arg("wind_lut"),
        nb::arg("time_s"),
        nb::arg("p"),
        nb::arg("upper_attached"),
        nb::arg("thrust_scale"),
        nb::arg("drag_scale"),
        nb::arg("deliv_ratio"),
        nb::arg("body_off"),
        nb::arg("ax_mult"),
        nb::arg("cp_shift"),
        nb::arg("extra_w"),
        nb::arg("active_engines") = 7
    );

    // --- Flex Body 3D (500 Hz NASA SP-8003) ---
    m.def("free_free_mode_eval", [](double z_m, double length_m, int mode_idx) {
        const Vec3 v = flex::free_free_mode_eval(z_m, length_m, mode_idx);
        return std::make_tuple(v[0], v[1], v[2]);
    });
    m.def(
        "compute_flex_modal_properties",
        [](double total_mass_kg,
           double main_propellant_kg,
           double rcs_propellant_kg,
           double gear_extension,
           bool upper_attached,
           double body_length_m,
           double upper_length_m,
           double engine_mass_kg,
           double engine_station_m,
           double airframe_mass_kg,
           double gear_mass_kg,
           double gear_retracted_station_m,
           double gear_deployed_station_m,
           double fin_mass_kg,
           double fin_station_m,
           double rcs_station_m,
           double upper_total_mass_kg,
           double tank_inner_radius_m,
           double lox_mass_fraction,
           double lox_density_kg_m3,
           double ch4_density_kg_m3,
           double lox_bottom_m,
           double ch4_bottom_m,
           double freq_mode1_scale,
           double freq_mode2_scale,
           double damping_scale,
           double ascent_f1_full_hz,
           double ascent_f1_meco_hz,
           double ascent_f2_full_hz,
           double ascent_f2_meco_hz,
           double ascent_zeta1,
           double ascent_zeta2,
           double booster_f1_sep_hz,
           double booster_f1_empty_hz,
           double booster_f2_sep_hz,
           double booster_f2_empty_hz,
           double booster_zeta1,
           double booster_zeta2,
           double full_main_prop_kg,
           double meco_main_prop_kg) {
            const auto out = flex::compute_flex_modal_properties(
                total_mass_kg,
                main_propellant_kg,
                rcs_propellant_kg,
                gear_extension,
                upper_attached,
                body_length_m,
                upper_length_m,
                engine_mass_kg,
                engine_station_m,
                airframe_mass_kg,
                gear_mass_kg,
                gear_retracted_station_m,
                gear_deployed_station_m,
                fin_mass_kg,
                fin_station_m,
                rcs_station_m,
                upper_total_mass_kg,
                tank_inner_radius_m,
                lox_mass_fraction,
                lox_density_kg_m3,
                ch4_density_kg_m3,
                lox_bottom_m,
                ch4_bottom_m,
                freq_mode1_scale,
                freq_mode2_scale,
                damping_scale,
                ascent_f1_full_hz,
                ascent_f1_meco_hz,
                ascent_f2_full_hz,
                ascent_f2_meco_hz,
                ascent_zeta1,
                ascent_zeta2,
                booster_f1_sep_hz,
                booster_f1_empty_hz,
                booster_f2_sep_hz,
                booster_f2_empty_hz,
                booster_zeta1,
                booster_zeta2,
                full_main_prop_kg,
                meco_main_prop_kg
            );
            return std::make_tuple(
                out.length_m,
                std::make_tuple(out.freq_hz[0], out.freq_hz[1]),
                std::make_tuple(out.zeta[0], out.zeta[1]),
                std::make_tuple(out.gen_mass_kg[0], out.gen_mass_kg[1]),
                out.ei_eff_nm2
            );
        },
        nb::arg("total_mass_kg"),
        nb::arg("main_propellant_kg"),
        nb::arg("rcs_propellant_kg"),
        nb::arg("gear_extension"),
        nb::arg("upper_attached"),
        nb::arg("body_length_m"),
        nb::arg("upper_length_m"),
        nb::arg("engine_mass_kg"),
        nb::arg("engine_station_m"),
        nb::arg("airframe_mass_kg"),
        nb::arg("gear_mass_kg"),
        nb::arg("gear_retracted_station_m"),
        nb::arg("gear_deployed_station_m"),
        nb::arg("fin_mass_kg"),
        nb::arg("fin_station_m"),
        nb::arg("rcs_station_m"),
        nb::arg("upper_total_mass_kg"),
        nb::arg("tank_inner_radius_m"),
        nb::arg("lox_mass_fraction"),
        nb::arg("lox_density_kg_m3"),
        nb::arg("ch4_density_kg_m3"),
        nb::arg("lox_bottom_m"),
        nb::arg("ch4_bottom_m"),
        nb::arg("freq_mode1_scale"),
        nb::arg("freq_mode2_scale"),
        nb::arg("damping_scale"),
        nb::arg("ascent_f1_full_hz"),
        nb::arg("ascent_f1_meco_hz"),
        nb::arg("ascent_f2_full_hz"),
        nb::arg("ascent_f2_meco_hz"),
        nb::arg("ascent_zeta1"),
        nb::arg("ascent_zeta2"),
        nb::arg("booster_f1_sep_hz"),
        nb::arg("booster_f1_empty_hz"),
        nb::arg("booster_f2_sep_hz"),
        nb::arg("booster_f2_empty_hz"),
        nb::arg("booster_zeta1"),
        nb::arg("booster_zeta2"),
        nb::arg("full_main_prop_kg") = 69'500.0,
        nb::arg("meco_main_prop_kg") = 12'300.0
    );
    m.def(
        "step_flex_body_3d",
        [](nb::handle eta_x0,
           nb::handle etad_x0,
           nb::handle eta_y0,
           nb::handle etad_y0,
           double dt_s,
           double dt_flex_s,
           double imu_station_m,
           double length_m,
           nb::handle freq_hz,
           nb::handle zeta,
           nb::handle gen_mass_kg,
           double ei_eff_nm2,
           double cg_station_m,
           double thrust_axial_n,
           nb::handle tvc_lat_xy,
           nb::handle fin_f_xy,
           nb::handle aero_f_xy,
           nb::handle rcs_tau_xy,
           double cp_station_m,
           double z_noz,
           double z_fin,
           double z_rcs,
           nb::handle eo_tau_xy,
           nb::handle buf_tau_xy,
           nb::handle slosh_f_xy,
           int n_sub_override) {
            const Vec2 sl_xy = slosh_f_xy.is_none() ? Vec2{0.0, 0.0} : read_vec<2>(slosh_f_xy);
            const auto vec = flex::step_flex_body_3d(
                read_vec<2>(eta_x0),
                read_vec<2>(etad_x0),
                read_vec<2>(eta_y0),
                read_vec<2>(etad_y0),
                dt_s,
                dt_flex_s,
                imu_station_m,
                length_m,
                read_vec<2>(freq_hz),
                read_vec<2>(zeta),
                read_vec<2>(gen_mass_kg),
                ei_eff_nm2,
                cg_station_m,
                thrust_axial_n,
                read_vec<2>(tvc_lat_xy),
                read_vec<2>(fin_f_xy),
                read_vec<2>(aero_f_xy),
                read_vec<2>(rcs_tau_xy),
                cp_station_m,
                z_noz,
                z_fin,
                z_rcs,
                read_vec<2>(eo_tau_xy),
                read_vec<2>(buf_tau_xy),
                sl_xy,
                n_sub_override
            );
            nb::list out;
            for (const auto& s : vec) {
                out.append(
                    std::make_tuple(
                        std::make_tuple(s.eta_x[0], s.eta_x[1]),
                        std::make_tuple(s.etad_x[0], s.etad_x[1]),
                        std::make_tuple(s.eta_y[0], s.eta_y[1]),
                        std::make_tuple(s.etad_y[0], s.etad_y[1]),
                        std::make_tuple(
                            s.rigid_torque_delta_body_nm[0],
                            s.rigid_torque_delta_body_nm[1],
                            s.rigid_torque_delta_body_nm[2]
                        ),
                        std::make_tuple(
                            s.rigid_force_delta_body_n[0],
                            s.rigid_force_delta_body_n[1],
                            s.rigid_force_delta_body_n[2]
                        ),
                        std::make_tuple(
                            s.imu_omega_delta_rad_s[0],
                            s.imu_omega_delta_rad_s[1],
                            s.imu_omega_delta_rad_s[2]
                        ),
                        std::make_tuple(
                            s.imu_accel_delta_m_s2[0],
                            s.imu_accel_delta_m_s2[1],
                            s.imu_accel_delta_m_s2[2]
                        ),
                        std::make_tuple(s.tip_deflection_xy_m[0], s.tip_deflection_xy_m[1]),
                        s.tip_deflection_norm_m,
                        s.max_bending_moment_nm
                    )
                );
            }
            return out;
        },
        nb::arg("eta_x0"),
        nb::arg("etad_x0"),
        nb::arg("eta_y0"),
        nb::arg("etad_y0"),
        nb::arg("dt_s"),
        nb::arg("dt_flex_s"),
        nb::arg("imu_station_m"),
        nb::arg("length_m"),
        nb::arg("freq_hz"),
        nb::arg("zeta"),
        nb::arg("gen_mass_kg"),
        nb::arg("ei_eff_nm2"),
        nb::arg("cg_station_m"),
        nb::arg("thrust_axial_n"),
        nb::arg("tvc_lat_xy"),
        nb::arg("fin_f_xy"),
        nb::arg("aero_f_xy"),
        nb::arg("rcs_tau_xy"),
        nb::arg("cp_station_m"),
        nb::arg("z_noz"),
        nb::arg("z_fin"),
        nb::arg("z_rcs"),
        nb::arg("eo_tau_xy"),
        nb::arg("buf_tau_xy"),
        nb::arg("slosh_f_xy") = nb::none(),
        nb::arg("n_sub_override") = 0
    );
    m.def(
        "compute_sp8007_buckling_envelope",
        [](double length_m,
           double body_length_m,
           double body_radius_m,
           double ei_eff_nm2,
           nb::handle freq_hz,
           nb::handle gen_mass_kg,
           nb::handle eta_x,
           nb::handle eta_y,
           double cg_station_m,
           double thrust_axial_n,
           double aero_axial_comp_n,
           nb::handle tvc_lat_xy,
           nb::handle fin_f_xy,
           nb::handle aero_f_xy,
           nb::handle rcs_tau_xy,
           nb::handle slosh_f_xy,
           nb::handle eo_tau_xy,
           nb::handle buf_tau_xy,
           double cp_station_m,
           double z_noz,
           double z_fin,
           double z_rcs,
           double tank_ullage_gauge_pa,
           double tank_wall_temp_k,
           double engine_mass_frac,
           double skin_eq_thickness_m) {
            const auto out = flex::compute_sp8007_buckling_envelope(
                length_m,
                body_length_m,
                body_radius_m,
                ei_eff_nm2,
                read_vec<2>(freq_hz),
                read_vec<2>(gen_mass_kg),
                read_vec<2>(eta_x),
                read_vec<2>(eta_y),
                cg_station_m,
                thrust_axial_n,
                aero_axial_comp_n,
                read_vec<2>(tvc_lat_xy),
                read_vec<2>(fin_f_xy),
                read_vec<2>(aero_f_xy),
                read_vec<2>(rcs_tau_xy),
                read_vec<2>(slosh_f_xy),
                read_vec<2>(eo_tau_xy),
                read_vec<2>(buf_tau_xy),
                cp_station_m,
                z_noz,
                z_fin,
                z_rcs,
                tank_ullage_gauge_pa,
                tank_wall_temp_k,
                engine_mass_frac,
                skin_eq_thickness_m
            );
            return std::make_tuple(
                out.max_axial_comp_n,
                out.max_shear_n,
                out.max_bending_nm,
                out.worst_station_m,
                out.max_utilization,
                out.min_buckling_ms
            );
        },
        nb::arg("length_m"),
        nb::arg("body_length_m"),
        nb::arg("body_radius_m"),
        nb::arg("ei_eff_nm2"),
        nb::arg("freq_hz"),
        nb::arg("gen_mass_kg"),
        nb::arg("eta_x"),
        nb::arg("eta_y"),
        nb::arg("cg_station_m"),
        nb::arg("thrust_axial_n"),
        nb::arg("aero_axial_comp_n"),
        nb::arg("tvc_lat_xy"),
        nb::arg("fin_f_xy"),
        nb::arg("aero_f_xy"),
        nb::arg("rcs_tau_xy"),
        nb::arg("slosh_f_xy"),
        nb::arg("eo_tau_xy"),
        nb::arg("buf_tau_xy"),
        nb::arg("cp_station_m"),
        nb::arg("z_noz"),
        nb::arg("z_fin"),
        nb::arg("z_rcs"),
        nb::arg("tank_ullage_gauge_pa"),
        nb::arg("tank_wall_temp_k"),
        nb::arg("engine_mass_frac") = 0.08,
        nb::arg("skin_eq_thickness_m") = 0.0052
    );

    // --- Slosh 3D (single & dual-tank 3x3 coupled) ---
    m.def("slosh_body_offset_3d", [](double m_tot, double m_prop, double qx, double qy, double frac, double lp) {
        const Vec3 v = slosh::slosh_body_offset_3d(m_tot, m_prop, qx, qy, frac, lp);
        return std::make_tuple(v[0], v[1], v[2]);
    });
    m.def(
        "slosh_3d_response",
        [](double m_tot,
           nb::handle inertia,
           double m_prop,
           double st_off,
           nb::handle a_b,
           nb::handle tau_ext,
           nb::handle om,
           double qx,
           double qy,
           double qxd,
           double qyd,
           double frac,
           double r_tank,
           double l_tank,
           double lp,
           double rho,
           double sigma,
           double damp,
           double visc,
           double max_f) {
            const auto out = slosh::slosh_3d_response(
                m_tot,
                read_vec<3>(inertia),
                m_prop,
                st_off,
                read_vec<3>(a_b),
                read_vec<3>(tau_ext),
                read_vec<3>(om),
                qx,
                qy,
                qxd,
                qyd,
                frac,
                r_tank,
                l_tank,
                lp,
                rho,
                sigma,
                damp,
                visc,
                max_f
            );
            return std::make_tuple(
                std::make_tuple(
                    out.slosh_torque_body_nm[0], out.slosh_torque_body_nm[1], out.slosh_torque_body_nm[2]
                ),
                std::make_tuple(out.qdd_m_s2[0], out.qdd_m_s2[1]),
                out.modal_mass_kg,
                out.constraint_force_n,
                out.valid
            );
        }
    );

    nb::class_<slosh::DualSloshParams>(m, "DualSloshParams")
        .def(nb::init<>())
        .def_rw("tank_inner_radius_m", &slosh::DualSloshParams::tank_inner_radius_m)
        .def_rw("lox_mass_fraction", &slosh::DualSloshParams::lox_mass_fraction)
        .def_rw("lox_density_kg_m3", &slosh::DualSloshParams::lox_density_kg_m3)
        .def_rw("ch4_density_kg_m3", &slosh::DualSloshParams::ch4_density_kg_m3)
        .def_rw("lox_bottom_m", &slosh::DualSloshParams::lox_bottom_m)
        .def_rw("ch4_bottom_m", &slosh::DualSloshParams::ch4_bottom_m)
        .def_rw("ring_baffle_zeta0", &slosh::DualSloshParams::ring_baffle_zeta0)
        .def_rw("ring_baffle_kb", &slosh::DualSloshParams::ring_baffle_kb)
        .def_rw("ring_baffle_eps_rad", &slosh::DualSloshParams::ring_baffle_eps_rad)
        .def_rw("damping_scale", &slosh::DualSloshParams::damping_scale)
        .def_rw("surface_tension_lox_n_m", &slosh::DualSloshParams::surface_tension_lox_n_m)
        .def_rw("surface_tension_ch4_n_m", &slosh::DualSloshParams::surface_tension_ch4_n_m)
        .def_rw("viscous_decay_rate_s_inv", &slosh::DualSloshParams::viscous_decay_rate_s_inv)
        .def_rw("zero_g_wall_drag_s_inv", &slosh::DualSloshParams::zero_g_wall_drag_s_inv)
        .def_rw("wall_confinement_angle_rad", &slosh::DualSloshParams::wall_confinement_angle_rad)
        .def_rw("wall_confinement_radius_frac", &slosh::DualSloshParams::wall_confinement_radius_frac)
        .def_rw("wall_stiffness_s_inv2", &slosh::DualSloshParams::wall_stiffness_s_inv2)
        .def_rw("wall_damping_s_inv", &slosh::DualSloshParams::wall_damping_s_inv)
        .def_rw("wall_ramp_width_m", &slosh::DualSloshParams::wall_ramp_width_m)
        .def_rw("maximum_mode_force_n", &slosh::DualSloshParams::maximum_mode_force_n)
        .def_rw("min_pendulum_length_m", &slosh::DualSloshParams::min_pendulum_length_m)
        .def_rw("max_pendulum_length_m", &slosh::DualSloshParams::max_pendulum_length_m)
        .def_rw("dome_depth_m", &slosh::DualSloshParams::dome_depth_m)
        .def_rw("use_v70_slosh_v2", &slosh::DualSloshParams::use_v70_slosh_v2);

    m.def(
        "dual_slosh_body_offset_3d",
        [](double m_tot,
           double m_prop,
           double lqx,
           double lqy,
           double cqx,
           double cqy,
           const slosh::DualSloshParams& p) {
            const Vec3 v = slosh::dual_slosh_body_offset_3d(m_tot, m_prop, lqx, lqy, cqx, cqy, p);
            return std::make_tuple(v[0], v[1], v[2]);
        }
    );
    m.def(
        "dual_slosh_3d_response",
        [](double m_tot,
           nb::handle inertia,
           double m_prop,
           double cg_m,
           nb::handle a_b,
           nb::handle tau_ext,
           nb::handle om,
           nb::handle lox_st,
           nb::handle ch4_st,
           const slosh::DualSloshParams& p) {
            const auto out = slosh::dual_slosh_3d_response(
                m_tot,
                read_vec<3>(inertia),
                m_prop,
                cg_m,
                read_vec<3>(a_b),
                read_vec<3>(tau_ext),
                read_vec<3>(om),
                read_vec<4>(lox_st),
                read_vec<4>(ch4_st),
                p
            );
            return std::make_tuple(
                std::make_tuple(
                    out.slosh_torque_body_nm[0], out.slosh_torque_body_nm[1], out.slosh_torque_body_nm[2]
                ),
                std::make_tuple(out.lox_qdd_m_s2[0], out.lox_qdd_m_s2[1]),
                std::make_tuple(out.ch4_qdd_m_s2[0], out.ch4_qdd_m_s2[1]),
                out.lox_modal_mass_kg,
                out.ch4_modal_mass_kg,
                out.lox_freq_hz,
                out.ch4_freq_hz,
                out.constraint_force_n,
                out.valid
            );
        }
    );

    // --- Feed, Ground Effect, SRP, and 500 Hz IMU Biquad Filter ---
    m.def(
        "feed_rates",
        [](double main_prop,
           double dem_flow,
           double ax_acc,
           double buf,
           double acq,
           double t_gas,
           double b_gas,
           double tank_vol,
           double rho,
           double buf_cap,
           double max_flow,
           double fill_t,
           double empty_t,
           double acq_t,
           double loss_t,
           double set_acc,
           double reg_p,
           double min_p,
           double bot_vol,
           double he_tot,
           double gas_t,
           double he_r,
           double reg_t,
           double reg_max,
           double reg_head) {
            const auto out = sys::feed_rates(
                main_prop,
                dem_flow,
                ax_acc,
                buf,
                acq,
                t_gas,
                b_gas,
                tank_vol,
                rho,
                buf_cap,
                max_flow,
                fill_t,
                empty_t,
                acq_t,
                loss_t,
                set_acc,
                reg_p,
                min_p,
                bot_vol,
                he_tot,
                gas_t,
                he_r,
                reg_t,
                reg_max,
                reg_head
            );
            return std::make_tuple(
                out.delivered_flow_kg_s,
                out.pickup_flow_kg_s,
                out.buffer_derivative_kg_s,
                out.acquisition_derivative_s_inv,
                out.tank_gas_derivative_kg_s,
                out.bottle_gas_derivative_kg_s,
                out.tank_pressure_pa,
                out.bottle_pressure_pa,
                out.demand_shortfall_kg_s,
                out.inventory_valid
            );
        }
    );
    m.def(
        "compute_ground_effect_3d",
        [](nb::handle p_com,
           nb::handle rot_wb,
           double cg_m,
           double noz_m,
           double thrust_n,
           bool upper_attached,
           nb::handle pad_n,
           nb::handle pad_o,
           double c_ge,
           double c_lat,
           double d_eff,
           double t_start,
           double t_end,
           double b_in,
           double b_out) {
            const auto out = sys::compute_ground_effect_3d(
                read_vec<3>(p_com),
                read_vec<9>(rot_wb),
                cg_m,
                noz_m,
                thrust_n,
                upper_attached,
                read_vec<3>(pad_n),
                read_vec<3>(pad_o),
                c_ge,
                c_lat,
                d_eff,
                t_start,
                t_end,
                b_in,
                b_out
            );
            return std::make_tuple(
                std::make_tuple(out.force_world_n[0], out.force_world_n[1], out.force_world_n[2]),
                std::make_tuple(out.torque_body_nm[0], out.torque_body_nm[1], out.torque_body_nm[2]),
                out.nozzle_height_m,
                out.cushion_force_n
            );
        }
    );
    m.def("srp_gating_weight", &sys::srp_gating_weight);
    m.def("srp_nominal_drag_multiplier", &sys::srp_nominal_drag_multiplier);
    m.def("srp_nominal_cp_shift_m", &sys::srp_nominal_cp_shift_m);

    nb::class_<sys::ImuFilter500HzCpp>(m, "ImuFilter500HzCpp")
        .def(
            "__init__",
            [](sys::ImuFilter500HzCpp* self,
               double b0,
               double b1,
               double b2,
               double a1,
               double a2,
               double zi0,
               double zi1,
               nb::handle m_gyro,
               nb::handle m_accel,
               nb::handle gyro_bias,
               nb::handle accel_bias) {
                new (self) sys::ImuFilter500HzCpp(
                    b0,
                    b1,
                    b2,
                    a1,
                    a2,
                    zi0,
                    zi1,
                    read_vec<9>(m_gyro),
                    read_vec<9>(m_accel),
                    read_vec<3>(gyro_bias),
                    read_vec<3>(accel_bias)
                );
            }
        )
        .def(
            "step",
            [](sys::ImuFilter500HzCpp& self,
               nb::handle om_t,
               nb::handle ac_t,
               nb::handle fl_om,
               nb::handle fl_ac,
               nb::handle g_n,
               nb::handle a_n) {
                const auto [g_aa, a_aa] = self.step(
                    read_vec<3>(om_t),
                    read_vec<3>(ac_t),
                    read_vec<3>(fl_om),
                    read_vec<3>(fl_ac),
                    read_vec<3>(g_n),
                    read_vec<3>(a_n)
                );
                return std::make_pair(to_np3(g_aa), to_np3(a_aa));
            }
        )
        .def("last_gyro_tuple", [](const sys::ImuFilter500HzCpp& self) {
            const auto& v = self.last_gyro();
            return std::make_tuple(v[0], v[1], v[2]);
        })
        .def("last_accel_tuple", [](const sys::ImuFilter500HzCpp& self) {
            const auto& v = self.last_accel();
            return std::make_tuple(v[0], v[1], v[2]);
        })
        .def(
            "step_batch",
            [](sys::ImuFilter500HzCpp& self,
               nb::handle om_t,
               nb::handle ac_t,
               nb::object fl_om_obj,
               nb::object fl_ac_obj,
               nb::object gn_obj,
               nb::object an_obj,
               int n_steps) {
                nb::ndarray<const double, nb::c_contig, nb::device::cpu> fl_om_a, fl_ac_a, gn_a, an_a;
                const double* p_fl_om = nullptr;
                const double* p_fl_ac = nullptr;
                const double* p_gn = nullptr;
                const double* p_an = nullptr;
                if (!fl_om_obj.is_none()) {
                    fl_om_a = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(fl_om_obj);
                    p_fl_om = fl_om_a.data();
                }
                if (!fl_ac_obj.is_none()) {
                    fl_ac_a = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(fl_ac_obj);
                    p_fl_ac = fl_ac_a.data();
                }
                if (!gn_obj.is_none()) {
                    gn_a = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(gn_obj);
                    p_gn = gn_a.data();
                }
                if (!an_obj.is_none()) {
                    an_a = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(an_obj);
                    p_an = an_a.data();
                }
                const auto [g_aa, a_aa] = self.step_batch(
                    read_vec<3>(om_t), read_vec<3>(ac_t), p_fl_om, p_fl_ac, p_gn, p_an, n_steps
                );
                return std::make_pair(to_np3(g_aa), to_np3(a_aa));
            },
            nb::arg("om_t"),
            nb::arg("ac_t"),
            nb::arg("fl_om").none(),
            nb::arg("fl_ac").none(),
            nb::arg("g_noise").none(),
            nb::arg("a_noise").none(),
            nb::arg("n_steps")
        );

    // --- GNC Phase 3: Structural Filter, 15x15 MEKF, Box-QP Allocator, Trajectory Pred ---
    nb::class_<gnc::StructuralFilter3DCpp>(m, "StructuralFilter3DCpp")
        .def(nb::init<
             const std::vector<std::array<double, 6>>&,
             const std::vector<std::array<double, 6>>&,
             const std::vector<std::array<double, 2>>&,
             const std::vector<std::array<double, 2>>&,
             bool>())
        .def("reset", &gnc::StructuralFilter3DCpp::reset)
        .def("set_regime", &gnc::StructuralFilter3DCpp::set_regime)
        .def("enable_mass_scheduled", &gnc::StructuralFilter3DCpp::enable_mass_scheduled)
        .def("last_out_x", &gnc::StructuralFilter3DCpp::last_out_x)
        .def("last_out_y", &gnc::StructuralFilter3DCpp::last_out_y)
        .def("filter_sample", [](gnc::StructuralFilter3DCpp& self, nb::handle v, int upper_opt) {
            return to_np3(self.filter_sample(read_vec<3>(v), upper_opt));
        })
        .def(
            "filter_sample_scheduled",
            [](gnc::StructuralFilter3DCpp& self, nb::handle v, int upper_opt, double main_prop_kg) {
                return to_np3(
                    self.filter_sample_scheduled(read_vec<3>(v), upper_opt, main_prop_kg)
                );
            }
        );

    m.def(
        "mekf_strapdown_propagate",
        [](nb::handle p,
           nb::handle v,
           nb::handle q,
           nb::handle b_a,
           nb::handle b_g,
           nb::handle P,
           nb::handle om_meas,
           nb::handle a_meas,
           double dt,
           double lat_deg,
           bool cor_en,
           bool planar_cor,
           bool use_wgs84,
           bool on_pad_upper,
           bool gps_valid,
           double gyro_noise_deg_s,
           bool decouple_roll_accel,
           bool use_v65_rk2) {
            const auto out = gnc::mekf_strapdown_propagate(
                read_vec<3>(p),
                read_vec<3>(v),
                read_vec<4>(q),
                read_vec<3>(b_a),
                read_vec<3>(b_g),
                read_mat15(P),
                read_vec<3>(om_meas),
                read_vec<3>(a_meas),
                dt,
                lat_deg,
                cor_en,
                planar_cor,
                use_wgs84,
                on_pad_upper,
                gps_valid,
                gyro_noise_deg_s,
                decouple_roll_accel,
                use_v65_rk2
            );
            return std::make_tuple(to_np3(out.p), to_np3(out.v), to_np4(out.q), to_np15x15(out.P));
        },
        nb::arg("p"),
        nb::arg("v"),
        nb::arg("q"),
        nb::arg("b_a"),
        nb::arg("b_g"),
        nb::arg("P"),
        nb::arg("om_meas"),
        nb::arg("a_meas"),
        nb::arg("dt"),
        nb::arg("lat_deg"),
        nb::arg("cor_en"),
        nb::arg("planar_cor"),
        nb::arg("use_wgs84"),
        nb::arg("on_pad_upper"),
        nb::arg("gps_valid"),
        nb::arg("gyro_noise_deg_s"),
        nb::arg("decouple_roll_accel") = false,
        nb::arg("use_v65_rk2") = false
    );

    m.def("mekf_v1_propagate_cov", [](nb::handle P, nb::handle om_corr, double dt) {
        return to_np15x15(gnc::mekf_v1_propagate_cov(read_mat15(P), read_vec<3>(om_corr), dt));
    });

    m.def(
        "mekf_joseph_update",
        [](nb::handle p,
           nb::handle v,
           nb::handle q,
           nb::handle b_a,
           nb::handle b_g,
           nb::handle P,
           nb::ndarray<const double, nb::c_contig, nb::device::cpu> H,
           nb::ndarray<const double, nb::c_contig, nb::device::cpu> R,
           nb::ndarray<const double, nb::c_contig, nb::device::cpu> y,
           double gain_scale,
           double ba_clip,
           bool mask_roll_schmidt,
           double chi2_gate) {
            const int m_dim = static_cast<int>(y.size());
            const auto out = gnc::mekf_joseph_update(
                read_vec<3>(p),
                read_vec<3>(v),
                read_vec<4>(q),
                read_vec<3>(b_a),
                read_vec<3>(b_g),
                read_mat15(P),
                H.data(),
                R.data(),
                y.data(),
                m_dim,
                gain_scale,
                ba_clip,
                mask_roll_schmidt,
                chi2_gate
            );
            return std::make_tuple(
                to_np3(out.p),
                to_np3(out.v),
                to_np4(out.q),
                to_np3(out.b_a),
                to_np3(out.b_g),
                to_np15x15(out.P)
            );
        },
        nb::arg("p"),
        nb::arg("v"),
        nb::arg("q"),
        nb::arg("b_a"),
        nb::arg("b_g"),
        nb::arg("P"),
        nb::arg("H"),
        nb::arg("R"),
        nb::arg("y"),
        nb::arg("gain_scale") = 1.0,
        nb::arg("ba_clip") = 0.45,
        nb::arg("mask_roll_schmidt") = false,
        nb::arg("chi2_gate") = 0.0
    );

    m.def(
        "solve_small_box_qp",
        [](nb::ndarray<const double, nb::c_contig, nb::device::cpu> H,
           nb::ndarray<const double, nb::c_contig, nb::device::cpu> g,
           nb::ndarray<const double, nb::c_contig, nb::device::cpu> lo,
           nb::ndarray<const double, nb::c_contig, nb::device::cpu> hi) {
            const int m_dim = static_cast<int>(g.size());
            const auto sol = gnc::solve_small_box_qp(H.data(), g.data(), lo.data(), hi.data(), m_dim);
            auto* data = new double[static_cast<std::size_t>(m_dim)];
            for (int i = 0; i < m_dim; ++i) data[i] = sol[static_cast<std::size_t>(i)];
            nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
            return nb::ndarray<nb::numpy, double, nb::ndim<1>>(
                data, {static_cast<std::size_t>(m_dim)}, owner
            );
        }
    );

    nb::class_<gnc::TrajectoryPredParams>(m, "TrajectoryPredParams")
        .def(nb::init<>())
        .def_rw("body_radius_m", &gnc::TrajectoryPredParams::body_radius_m)
        .def_rw("fin_installed_area_m2", &gnc::TrajectoryPredParams::fin_installed_area_m2)
        .def_rw("axial_cd_descent", &gnc::TrajectoryPredParams::axial_cd_descent)
        .def_rw("fin_base_drag_coeff", &gnc::TrajectoryPredParams::fin_base_drag_coeff)
        .def_rw("transonic_drag_rise", &gnc::TrajectoryPredParams::transonic_drag_rise)
        .def_rw("sea_level_thrust_n", &gnc::TrajectoryPredParams::sea_level_thrust_n)
        .def_rw("nozzle_exit_area_m2", &gnc::TrajectoryPredParams::nozzle_exit_area_m2)
        .def_rw("sea_level_isp_s", &gnc::TrajectoryPredParams::sea_level_isp_s)
        .def_rw("engine_count", &gnc::TrajectoryPredParams::engine_count)
        .def_rw("min_engine_throttle", &gnc::TrajectoryPredParams::min_engine_throttle)
        .def_rw("booster_dry_mass_kg", &gnc::TrajectoryPredParams::booster_dry_mass_kg)
        .def_rw("launch_mass_kg", &gnc::TrajectoryPredParams::launch_mass_kg)
        .def_rw("fin_deploy_altitude_m", &gnc::TrajectoryPredParams::fin_deploy_altitude_m)
        .def_rw("boostback_throttle_total", &gnc::TrajectoryPredParams::boostback_throttle_total)
        .def_rw("boostback_max_load_g", &gnc::TrajectoryPredParams::boostback_max_load_g)
        .def_rw("ignition_delay_budget_s", &gnc::TrajectoryPredParams::ignition_delay_budget_s)
        .def_rw("entry_min_ignite_q_pa", &gnc::TrajectoryPredParams::entry_min_ignite_q_pa)
        .def_rw("entry_min_ignite_heat_w_m2", &gnc::TrajectoryPredParams::entry_min_ignite_heat_w_m2)
        .def_rw("entry_q_trigger_pa", &gnc::TrajectoryPredParams::entry_q_trigger_pa)
        .def_rw("entry_heat_trigger_w_m2", &gnc::TrajectoryPredParams::entry_heat_trigger_w_m2)
        .def_rw("entry_q_cutoff_pa", &gnc::TrajectoryPredParams::entry_q_cutoff_pa)
        .def_rw("entry_heat_cutoff_w_m2", &gnc::TrajectoryPredParams::entry_heat_cutoff_w_m2)
        .def_rw("entry_max_load_g", &gnc::TrajectoryPredParams::entry_max_load_g)
        .def_rw("latitude_deg", &gnc::TrajectoryPredParams::latitude_deg)
        .def_rw("coriolis_enabled", &gnc::TrajectoryPredParams::coriolis_enabled)
        .def_rw("planar_coriolis_only", &gnc::TrajectoryPredParams::planar_coriolis_only)
        .def_rw("use_wgs84_gravity", &gnc::TrajectoryPredParams::use_wgs84_gravity)
        .def_rw("use_srp_iip_feedforward", &gnc::TrajectoryPredParams::use_srp_iip_feedforward)
        .def_rw("srp_nominal_eta", &gnc::TrajectoryPredParams::srp_nominal_eta)
        .def_rw("use_structural_filter", &gnc::TrajectoryPredParams::use_structural_filter)
        .def_rw("use_v60_core_physics", &gnc::TrajectoryPredParams::use_v60_core_physics)
        .def_rw("use_v65_rk2", &gnc::TrajectoryPredParams::use_v65_rk2)
        .def_rw("boostback_engines", &gnc::TrajectoryPredParams::boostback_engines);

    m.def(
        "predict_unpowered_peak_q_3d",
        [](double z0,
           double vx0,
           double vy0,
           double vz0,
           double mass0,
           double time0,
           double dt,
           const atmo::AtmosphereLUTCORE& atmo_lut,
           const atmo::Wind3DLUTCORE& wind_lut,
           const gnc::TrajectoryPredParams& p) {
            return gnc::predict_unpowered_peak_q_3d(
                z0, vx0, vy0, vz0, mass0, time0, dt, atmo_lut, wind_lut, p
            );
        }
    );

    m.def(
        "predict_rtls_iip_3d",
        [](nb::handle pos0,
           nb::handle vel0,
           double mass0,
           double time0,
           double thr0,
           double burn_dur,
           nb::handle boost_dir_xy,
           bool entry_done_init,
           bool include_entry,
           double handoff_z,
           double dt,
           double bx,
           double by,
           double drag_scale_est,
           const atmo::AtmosphereLUTCORE& atmo_lut,
           const atmo::Wind3DLUTCORE& wind_lut,
           const gnc::TrajectoryPredParams& p) {
            const Vec3 out = gnc::predict_rtls_iip_3d(
                read_vec<3>(pos0),
                read_vec<3>(vel0),
                mass0,
                time0,
                thr0,
                burn_dur,
                read_vec<2>(boost_dir_xy),
                entry_done_init,
                include_entry,
                handoff_z,
                dt,
                bx,
                by,
                drag_scale_est,
                atmo_lut,
                wind_lut,
                p
            );
            return std::make_tuple(out[0], out[1], out[2]);
        }
    );

    extern void register_v22_bindings(nb::module_& m);
    register_v22_bindings(m);
}
