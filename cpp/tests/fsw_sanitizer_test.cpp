/// DM100 3D v4.2.0 Flight-Qualifiable FSW Standalone Sanitizer & SIL Verification Driver.
///
/// Built in CI with:
///   - AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`)
///   - Strict warnings-as-errors (`-Wall -Wextra -Werror`)
///   - `clang-tidy` static analysis across ALL `cpp/include/dm100/*` headers
/// Links ONLY against `dm100_fsw` (ZERO MuJoCo, ZERO Python, ZERO Plant headers).

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>

#include "dm100/abi/mass_properties.hpp"
#include "dm100/abi/wire_types.hpp"
#include "dm100/atmosphere_wind.hpp"
#include "dm100/fsw/cbf_safety_filter.hpp"
#include "dm100/fsw/fsw_allocator.hpp"
#include "dm100/fsw/fsw_estimator.hpp"
#include "dm100/fsw/fsw_fdir.hpp"
#include "dm100/fsw/fsw_guidance.hpp"
#include "dm100/fsw/fsw_safety.hpp"
#include "dm100/fsw/mlp_policy.hpp"
#include "dm100/fsw/rt_platform.hpp"
#include "dm100/fsw/wave_predictor.hpp"
#include "dm100/gnc/gfold_mpc_admm.hpp"

namespace {
std::atomic<bool> g_track_heap{false};
std::atomic<std::size_t> g_heap_alloc_calls{0};
std::atomic<std::size_t> g_heap_alloc_bytes{0};
}  // namespace

void* operator new(std::size_t sz) {
    if (g_track_heap.load(std::memory_order_relaxed)) {
        g_heap_alloc_calls.fetch_add(1, std::memory_order_relaxed);
        g_heap_alloc_bytes.fetch_add(sz, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}

void operator delete[](void* p) noexcept {
    std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}

namespace dm100::fsw {
int fsw_abi_version() noexcept;
std::size_t fsw_controller_sizeof() noexcept;
}  // namespace dm100::fsw

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FSW SANITIZER FAIL] %s\n", msg);
        std::exit(1);
    }
}

void check_cmd_finite(const dm100::abi::ActuatorCommand3DCpp& cmd, const char* stage) {
    check(std::isfinite(cmd.throttle_cmd), stage);
    check(cmd.throttle_cmd >= 0.0 && cmd.throttle_cmd <= 1.0 + 1e-9, stage);
    check(std::isfinite(cmd.gimbal_rad[0]) && std::isfinite(cmd.gimbal_rad[1]), stage);
    for (int i = 0; i < 3; ++i) {
        check(std::isfinite(cmd.rcs_torque_nm[i]), stage);
    }
    for (int i = 0; i < 4; ++i) {
        check(std::isfinite(cmd.fin_deflection_rad[i]), stage);
    }
    check(std::isfinite(cmd.ullage_thrust_n), stage);
}

void fill_test_mlp_weights(dm100::fsw::MlpPolicyWeightsCpp& w) noexcept {
    w.obs_dim = dm100::fsw::kRlObsDim;
    w.hidden1 = 32;
    w.hidden2 = 32;
    w.act_dim = dm100::fsw::kRlActDim;
    w.obs_mean.fill(0.0);
    w.obs_std.fill(1.0);
    w.w1.fill(0.01);
    w.b1.fill(0.0);
    w.w2.fill(-0.005);
    w.b2.fill(0.0);
    w.w3.fill(0.02);
    w.b3.fill(0.0);
}

}  // namespace

int main() {
    try {
        using namespace dm100;

        // 1. ABI 420 & pure FSW compile-time SIL sanity
        check(fsw::fsw_abi_version() >= 420, "fsw_abi_version() must be >= 420");
        check(fsw::fsw_controller_sizeof() > 0, "fsw_controller_sizeof() > 0");

        // 2. Exercise 5-barrier Dykstra CBF-QP across 1,000 terminal states
        for (int i = 0; i < 1000; ++i) {
            fsw::CbfFilterInputCpp in{};
            in.p_rel_xy = {0.8 - 0.001 * i, -0.4 + 0.0005 * i};
            in.h_rel_m = 18.0 - 0.015 * i;
            in.v_rel_xy = {-0.6, 0.3};
            in.vz_rel_m_s = -4.5 + 0.003 * i;
            in.u_des_enu = {0.2, -0.1, 12.5};
            in.u_nominal_enu = {0.0, 0.0, 12.0};
            in.gravity_m_s2 = kG0;
            in.a_min_m_s2 = 8.0;
            in.a_max_m_s2 = 28.0;
            in.max_tilt_rad = 0.25;
            in.v_td_target_m_s = 0.65;
            in.pad_safe_radius_m = 6.0;
            in.dt_s = 0.02;
            const auto out = fsw::CbfSafetyFilter3DCpp::filter(in);
            check(std::isfinite(out.u_safe_enu[0]), "CBF u_safe_x finite");
            check(std::isfinite(out.u_safe_enu[1]), "CBF u_safe_y finite");
            check(std::isfinite(out.u_safe_enu[2]), "CBF u_safe_z finite");
        }

        // 3. Exercise 8-dim DP-aware ASDS wave predictor across 200 ticks
        fsw::CausalWavePredictor3DCpp wp{};
        wp.anchor_xy_m = {358'000.0, -5'600.0};
        wp.deck_mean_z_m = 4.0;
        wp.enable_dp_drift_basis = true;
        for (int i = 0; i < 200; ++i) {
            const double t = i * 0.02;
            const Vec3 p{
                358'000.0 + 0.8 * std::sin(0.1 * t),
                -5'600.0 + 0.3 * std::cos(0.08 * t),
                4.0 + 0.7 * std::sin(0.72 * t),
            };
            const Vec3 v{
                0.08 * std::cos(0.1 * t),
                -0.024 * std::sin(0.08 * t),
                0.7 * 0.72 * std::cos(0.72 * t),
            };
            wp.observe(t, p, v, {1.0, 0.0, 0.0, 0.0}, {0.01, -0.01, 0.0});
        }
        const auto pred = wp.predict(5.5);
        check(pred.valid && std::isfinite(pred.pos_enu_m[2]), "Wave predictor valid & finite");

        // 4. Exercise PriorityControlAllocator3DCpp (nominal 3x9 + Fin-Jam constrained 3x4 QP)
        abi::VehicleConfigCpp veh{};
        fsw::PriorityControlAllocator3DCpp alloc{};
        alloc.init(veh);
        {
            fsw::Allocation3DInputCpp inp{};
            inp.requested_torque_body_nm = {28'000.0, -19'000.0, 4'500.0};
            inp.background_torque_body_nm = {-3'500.0, 2'100.0, -400.0};
            inp.inertia_diag_kg_m2 = {4.2e5, 4.2e5, 1.8e4};
            inp.lever_arm_m = 10.5;
            inp.sizing_thrust_n =
                3.0 * (veh.sea_level_thrust_n / static_cast<double>(veh.total_engines));
            inp.fin_arm_z_m = 13.5;
            inp.dynamic_pressure_pa = 18'000.0;
            inp.fin_extension = 1.0;
            inp.rcs_available = true;
            inp.allow_fin_allocation = true;
            inp.current_thrust_n = inp.sizing_thrust_n;
            const auto nom = alloc.allocate(inp);
            check(std::isfinite(nom.gimbal_rad[0]) && std::isfinite(nom.fin_deflection_rad[0]),
                  "Allocator nominal finite");

            inp.has_fin_jammed_mask = true;
            inp.fin_jammed_mask = {true, false, false, false};
            inp.fin_jammed_angles_rad = {deg2rad(11.0), 0.0, 0.0, 0.0};
            inp.has_current_fin_deflection = true;
            inp.current_fin_deflection_rad = {deg2rad(11.0), 0.0, 0.0, 0.0};
            inp.has_fin_jam_elapsed = true;
            inp.fin_jam_elapsed_s = 0.6;
            const auto fj = alloc.allocate(inp);
            check(std::isfinite(fj.fin_deflection_rad[1]) && std::isfinite(fj.allocated_torque_body_nm[2]),
                  "Allocator fin-jam QP finite");
        }

        // 5. Exercise MlpPolicyCpp (build_terminal_rl_obs + forward) in static BSS (0 heap)
        static fsw::MlpPolicyWeightsCpp mlp_w{};
        static fsw::MlpPolicyCpp mlp{};
        fill_test_mlp_weights(mlp_w);
        g_heap_alloc_calls.store(0);
        g_heap_alloc_bytes.store(0);
        g_track_heap.store(true);
        mlp.load(mlp_w);
        check(mlp.loaded(), "MLP policy weights must load");
        const auto rl_obs = fsw::build_terminal_rl_obs(
            {3.5, -2.1},
            180.0,
            {-1.8, 0.9},
            -28.0,
            0.04,
            -0.03,
            {0.02, -0.01, 0.005},
            1'400.0,
            1.6,
            {0.2, -0.1, 0.05},
            {0.01, -0.02, 0.9997},
            -0.35,
            {0.01, 0.01, 0.0},
            true,
            true,
            false,
            false
        );
        const auto rl_act = mlp.forward(rl_obs);
        check(
            rl_act.valid && std::isfinite(rl_act.action[0]) && std::isfinite(rl_act.action[1]) &&
                std::isfinite(rl_act.action[2]),
            "MLP forward output finite"
        );

        // 6. Exercise CausalFdir3DCpp (Engine-Out & unpowered Fin-Jam + IMM)
        fsw::CausalFdir3DCpp fdir{};
        fdir.reset(veh, 0.02, 0, 0);
        for (int k = 0; k < 25; ++k) {
            const double t = 40.0 + k * 0.02;
            abi::ActuatorCommand3DCpp c{};
            c.throttle_cmd = 1.0;
            c.active_engines = 7;
            c.has_engine_mask_7 = true;
            c.engine_mask_7 = {true, true, true, true, true, true, true};
            fdir.record_command(c);

            abi::TelemetryPacket3DCpp pkt{};
            pkt.time_s = t;
            pkt.measurement_time_s = t;
            pkt.engine_throttle = 1.0;
            pkt.active_engines = 7;
            pkt.main_propellant_kg = 42'000.0;
            pkt.has_chamber_p_7 = true;
            // Engine #2 fails cleanly -> drops to 0 chamber pressure
            pkt.engine_chamber_pressure_ratio_7 = {1.0, 1.0, 0.02, 1.0, 1.0, 1.0, 1.0};
            const auto st = fdir.update(pkt, 12'000.0, {120.0, 0.0, 380.0}, {1'200.0, 0.0, 14'000.0},
                                        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 52'000.0);
            if (k == 24) {
                check(st.engine_failed_7[2], "CausalFdir3DCpp must detect engine #2 failure");
                check(!st.engine_failed_7[0], "CausalFdir3DCpp must not false-trip healthy engine #0");
            }
        }
        // Unpowered aero-glide fin jam check
        fdir.reset(veh, 0.02, 0, 0);
        for (int k = 0; k < 40; ++k) {
            const double t = 280.0 + k * 0.02;
            abi::ActuatorCommand3DCpp c{};
            c.throttle_cmd = 0.0;
            c.active_engines = 0;
            c.deploy_fins = true;
            c.fin_deflection_rad = {deg2rad(12.0), deg2rad(-4.0), deg2rad(3.0), deg2rad(-3.0)};
            fdir.record_command(c);

            abi::TelemetryPacket3DCpp pkt{};
            pkt.time_s = t;
            pkt.measurement_time_s = t;
            pkt.upper_attached = false;
            pkt.on_pad = false;
            pkt.engine_throttle = 0.0;
            pkt.active_engines = 0;
            pkt.fin_extension = 1.0;
            // Fin 0 jammed at -9 deg while commanded to +12 deg
            pkt.fin_deflection_rad = {deg2rad(-9.0), deg2rad(-4.0), deg2rad(3.0), deg2rad(-3.0)};
            pkt.main_propellant_kg = 5'500.0;
            const auto st = fdir.update(pkt, 9'500.0, {-20.0, 5.0, -180.0}, {400.0, -40.0, 6'500.0},
                                        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 15'500.0);
            if (k == 39) {
                check(st.fin_jammed_4[0], "CausalFdir3DCpp must detect unpowered fin #0 jam");
                check(!st.fin_jammed_4[1], "CausalFdir3DCpp must not false-trip healthy fin #1");
            }
        }
        // Powered landing-burn fin jam check (v4.2 Block 2)
        fdir.reset(veh, 0.02, 0, 0, 0.20, 0.030, 9000.0, true);
        for (int k = 0; k < 25; ++k) {
            const double t = 360.0 + k * 0.02;
            abi::ActuatorCommand3DCpp c{};
            c.throttle_cmd = 0.72;
            c.active_engines = 3;
            c.deploy_fins = true;
            c.fin_deflection_rad = {deg2rad(6.0), deg2rad(-2.0), deg2rad(2.0), deg2rad(-2.0)};
            fdir.record_command(c);

            abi::TelemetryPacket3DCpp pkt{};
            pkt.time_s = t;
            pkt.measurement_time_s = t;
            pkt.upper_attached = false;
            pkt.on_pad = false;
            pkt.engine_throttle = 0.72;
            pkt.active_engines = 3;
            pkt.fin_extension = 1.0;
            // Fin 2 jammed at -10 deg during powered landing burn while commanded to +2 deg
            pkt.fin_deflection_rad = {deg2rad(6.0), deg2rad(-2.0), deg2rad(-10.0), deg2rad(-2.0)};
            pkt.main_propellant_kg = 3'100.0;
            // Inject synthetic 3-engine ignition roll transient to ensure zero FP on healthy fins
            pkt.omega_body_rad_s = {0.0, 0.0, (k % 2 == 0) ? 0.05 : -0.05};
            const auto st = fdir.update(pkt, 4'500.0, {-8.0, 2.0, -90.0}, {40.0, -10.0, 950.0},
                                        {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 13'100.0);
            if (k == 24) {
                check(st.fin_jammed_4[2], "CausalFdir3DCpp must detect powered landing-burn fin #2 jam");
                check(!st.fin_jammed_4[0] && !st.fin_jammed_4[1] && !st.fin_jammed_4[3],
                      "Powered fin-jam FDIR must have 0 FP on healthy fins during roll transient");
            }
        }

        // 7. Exercise full RtlsController3DCpp + CausalEstimator3DCpp across all 8 phases (0 heap!)
        static atmo::AtmosphereLUTCORE atmo_lut{};
        atmo_lut.init();
        static atmo::Wind3DLUTCORE wind_lut{};
        const double z_knots[2] = {0.0, 20'000.0};
        const double w_knots[2] = {0.0, 0.0};
        wind_lut.init_from_spans(
            z_knots, w_knots, 2, z_knots, w_knots, 2, z_knots, w_knots, 2,
            true, 0.0, 0.0, 10.0, 0.0, 0.0, 1.0, 0.0, 1.0
        );
        abi::SensorConfig3DCpp sc{};
        abi::Guidance3DSettingsCpp gs{};
        abi::GncV2ConfigCpp gv2{};
        gv2.use_block2_margin_hardening = true;
        gv2.use_fdir_v2 = true;
        gv2.use_asds_landing = false;
        gv2.rl_mode = abi::RlModeId::HybridCbf;

        static fsw::RtlsController3DCpp ctrl{};
        ctrl.init_zero_heap(
            veh, &atmo_lut, &wind_lut, 37.0, true, false,
            sc, gs, gv2, nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0, nullptr
        );
        ctrl.load_rl_policy(mlp_w);

        struct PhaseProbe {
            const char* label;
            double t0;
            int ticks;
            Vec3 pos;
            Vec3 vel;
            Vec4 quat;
            double prop;
            bool upper;
            bool on_pad;
            bool td;
            double fin_ext;
            double gear_ext;
            int engines;
            double thr;
            bool gps_ok;
            bool drop_mid;
        };

        const PhaseProbe probes[] = {
            {"Ascent",          0.0,   15, {0.0, 0.0, 12.0},        {0.0, 0.0, 5.0},       {1.0, 0.0, 0.0, 0.0},   70'000.0, true,  false, false, 0.0, 0.0, 7, 1.0,  true,  false},
            {"Flip",            92.0,  15, {18'000.0, 200.0, 46'000.0}, {620.0, 5.0, 740.0}, {0.88, 0.0, 0.47, 0.0}, 16'000.0, false, false, false, 0.0, 0.0, 0, 0.0,  true,  false},
            {"Boostback",       108.0, 15, {24'000.0, 250.0, 56'000.0}, {420.0, 2.0, 560.0}, {0.42, 0.0, -0.907, 0.0}, 14'500.0, false, false, false, 0.0, 0.0, 3, 0.70, true,  true},
            {"Coast",           165.0, 15, {18'000.0, 150.0, 68'000.0}, {-220.0, -2.0, -80.0}, {0.98, 0.0, -0.19, 0.0}, 8'000.0, false, false, false, 0.0, 0.0, 0, 0.0,  false, false},
            {"EntryBurn",       255.0, 15, {6'500.0, 80.0, 34'000.0},  {-150.0, -2.0, -680.0}, {0.99, 0.0, -0.12, 0.0}, 7'400.0, false, false, false, 0.0, 0.0, 3, 0.75, false, false},
            {"AeroGlide",       315.0, 15, {1'200.0, -40.0, 9'500.0},  {-45.0, 3.0, -230.0}, {0.995, 0.01, -0.09, 0.0}, 4'800.0, false, false, false, 1.0, 0.0, 0, 0.0,  true,  true},
            {"LandingBurn",     355.0, 20, {18.0, -6.0, 620.0},        {-4.0, 1.5, -75.0},   {0.999, 0.02, -0.02, 0.0}, 3'100.0, false, false, false, 1.0, 0.5, 3, 0.65, true,  false},
            {"TouchdownSettle", 385.0, 10, {0.1, -0.1, 10.5},          {0.0, 0.0, -0.1},     {1.0, 0.0, 0.0, 0.0},   1'400.0, false, false, true,  1.0, 1.0, 0, 0.0,  true,  false},
        };

        int total_ctrl_ticks = 0;
        for (const auto& pr : probes) {
            for (int k = 0; k < pr.ticks; ++k) {
                const double t = pr.t0 + k * 0.02;
                abi::TelemetryPacket3DCpp pkt{};
                pkt.time_s = t;
                pkt.measurement_time_s = t;
                pkt.pos_enu_m = pr.pos;
                pkt.vel_enu_m_s = pr.vel;
                pkt.quat_wxyz = pr.quat;
                pkt.omega_body_rad_s = {0.01, -0.01, 0.005};
                pkt.accel_body_m_s2 = {0.0, 0.0, pr.thr > 0.0 ? 22.0 : 0.5};
                pkt.main_propellant_kg = pr.prop;
                pkt.rcs_propellant_kg = 120.0;
                pkt.upper_attached = pr.upper;
                pkt.on_pad = pr.on_pad;
                pkt.touchdown_detected = pr.td;
                pkt.fin_extension = pr.fin_ext;
                pkt.gear_extension = pr.gear_ext;
                pkt.active_engines = pr.engines;
                pkt.engine_throttle = pr.thr;
                pkt.gps_valid = pr.gps_ok;
                pkt.has_gps_pos = pr.gps_ok;
                pkt.gps_pos_enu_m = pr.pos;
                pkt.has_gps_vel = pr.gps_ok;
                pkt.gps_vel_enu_m_s = pr.vel;
                pkt.attitude_valid = true;
                pkt.radar_alt_valid = (pr.pos[2] < 2'000.0);
                pkt.radar_range_m = std::max(0.1, pr.pos[2] - 10.4);
                pkt.radar_range_rate_m_s = pr.vel[2];
                pkt.baro_alt_valid = (pr.pos[2] < 25'000.0);
                pkt.baro_alt_m = pr.pos[2];
                pkt.packet_dropped = (pr.drop_mid && k == 5);
                pkt.has_tmr_imu = true;
                pkt.gyro_ch2_body_rad_s = pkt.omega_body_rad_s;
                pkt.gyro_ch3_body_rad_s = pkt.omega_body_rad_s;

                const auto cmd = ctrl.step(pkt);
                check_cmd_finite(cmd, pr.label);
                ++total_ctrl_ticks;
            }
        }

        // 8. Exercise v6.0.0 DM100-R Pure-TVC, mass-scheduled CSI, Hopf flip & hoverslam (0 heap!)
        abi::VehicleConfigCpp veh_v60 = veh;
        veh_v60.use_v43_hoverslam_sep = true;
        veh_v60.use_v50_full_thermo_tvc = true;
        veh_v60.use_v60_core_physics = true;
        veh_v60.upper_ignition_coast_s = 4.8;
        veh_v60.upper_sep_rel_speed_m_s = 2.2;
        veh_v60.upper_plume_impingement_enabled = true;
        abi::GncV2ConfigCpp gv2_v60 = gv2;
        gv2_v60.use_structural_filter = true;
        const std::array<double, 6> dummy_sos[1] = {{1.0, 0.0, 0.0, 1.0, 0.0, 0.0}};
        const std::array<double, 2> dummy_zi[1] = {{0.0, 0.0}};
        static fsw::RtlsController3DCpp ctrl_v60{};
        ctrl_v60.init_zero_heap(
            veh_v60, &atmo_lut, &wind_lut, 37.0, true, false,
            sc, gs, gv2_v60, dummy_sos, 1, dummy_sos, 1, dummy_zi, 1, dummy_zi, 1, nullptr
        );
        for (const auto& pr : probes) {
            for (int k = 0; k < 5; ++k) {
                const double t = pr.t0 + k * 0.02;
                abi::TelemetryPacket3DCpp pkt{};
                pkt.time_s = t;
                pkt.measurement_time_s = t;
                pkt.pos_enu_m = pr.pos;
                pkt.vel_enu_m_s = pr.vel;
                pkt.quat_wxyz = pr.quat;
                pkt.omega_body_rad_s = {0.01, -0.01, 0.005};
                pkt.accel_body_m_s2 = {0.0, 0.0, pr.thr > 0.0 ? 22.0 : 0.5};
                pkt.main_propellant_kg = pr.prop;
                pkt.rcs_propellant_kg = 120.0;
                pkt.upper_attached = pr.upper;
                pkt.on_pad = pr.on_pad;
                pkt.touchdown_detected = pr.td;
                pkt.fin_extension = pr.fin_ext;
                pkt.gear_extension = pr.gear_ext;
                pkt.active_engines = pr.engines;
                pkt.engine_throttle = pr.thr;
                pkt.gps_valid = pr.gps_ok;
                pkt.has_gps_pos = pr.gps_ok;
                pkt.gps_pos_enu_m = pr.pos;
                pkt.has_gps_vel = pr.gps_ok;
                pkt.gps_vel_enu_m_s = pr.vel;
                pkt.attitude_valid = true;
                pkt.radar_alt_valid = (pr.pos[2] < 2'000.0);
                pkt.radar_range_m = std::max(0.1, pr.pos[2] - 10.4);
                pkt.radar_range_rate_m_s = pr.vel[2];
                pkt.baro_alt_valid = (pr.pos[2] < 25'000.0);
                pkt.baro_alt_m = pr.pos[2];
                pkt.has_tmr_imu = true;
                pkt.gyro_ch2_body_rad_s = pkt.omega_body_rad_s;
                pkt.gyro_ch3_body_rad_s = pkt.omega_body_rad_s;

                const auto cmd = ctrl_v60.step(pkt);
                check_cmd_finite(cmd, pr.label);
                ++total_ctrl_ticks;
            }
        }

        // 9. Exercise v6.5.0 Batch 6.5-A: Pure C++20 5 Hz FOH ADMM MPC, 3-Rate 200 Hz Inner Loop,
        //    L9.3 3x4 Fin Box QP / Outer Diff-Throttle / PWM Sigma-Delta RCS, & L14.5 WCET (0 heap!)
        static gnc::GfoldMpcAdmmCpp admm_mpc{};
        {
            gnc::GfoldAdmmConfigCpp mcfg{};
            mcfg.moving_deck_enabled = false;
            admm_mpc.reset(mcfg);
            abi::MpcRequestCpp req{};
            req.time_s = 355.0;
            req.pos0_enu_m = {18.0, -6.0, 420.0};
            req.vel0_enu_m_s = {-4.0, 1.5, -58.0};
            req.mass0_kg = 12'800.0;
            req.dry_mass_kg = 10'000.0;
            req.t_min_n = 75'000.0;
            req.t_max_n = 285'000.0;
            req.isp_eff_s = 310.0;
            req.gravity_m_s2 = kG0;
            req.v_touchdown_m_s = 0.65;
            req.a_aero_now_enu_m_s2 = {0.2, -0.1, 1.8};
            req.ground_effect_coeff = 0.04;
            req.z_target_m = 10.6;
            const auto sol_rtls = admm_mpc.solve_online_mpc(req);
            check(sol_rtls.feasible && sol_rtls.is_foh && sol_rtls.n_steps == 12,
                  "v6.5 ADMM GFOLD MPC RTLS must be feasible FOH N=12");
            check(std::isfinite(sol_rtls.pos_enu_m[12][2]) &&
                      std::isfinite(sol_rtls.accel_enu_m_s2[12][2]),
                  "v6.5 ADMM GFOLD MPC RTLS finite nodes");

            // Moving-deck 5-probe ASDS wave sync
            mcfg.moving_deck_enabled = true;
            admm_mpc.reset(mcfg);
            req.pos0_enu_m = {315'014.0, -8.0, 380.0};
            req.moving_deck = true;
            req.n_deck_probes = 5;
            for (int pi = 0; pi < 5; ++pi) {
                const auto upi = static_cast<std::size_t>(pi);
                req.probe_tfs_s[upi] = 9.0 + 1.0 * pi;
                req.probe_deck_pos_enu[upi] = {315'000.0, 0.0, 4.0 + 0.35 * std::sin(0.8 * pi)};
                req.probe_deck_vel_enu[upi] = {0.1, -0.05, 0.25 * std::cos(0.8 * pi)};
                req.probe_deck_normal_enu[upi] = {0.02, -0.015, 0.9996874};
            }
            const auto sol_asds = admm_mpc.solve_online_mpc(req);
            check(sol_asds.feasible && sol_asds.is_foh,
                  "v6.5 ADMM GFOLD MPC 5-probe ASDS must be feasible");
        }
        {
            // L9.3 Allocator: 3x4 Fin Box QP roll isolation + diff-throttle + PWM Sigma-Delta RCS
            fsw::Allocation3DInputCpp inp65{};
            inp65.use_v65_allocator = true;
            inp65.requested_torque_body_nm = {95'000.0, -48'000.0, 2'800.0};
            inp65.background_torque_body_nm = {-2'000.0, 1'500.0, -300.0};
            inp65.inertia_diag_kg_m2 = {4.2e5, 4.2e5, 1.8e4};
            inp65.lever_arm_m = 10.5;
            inp65.sizing_thrust_n = veh_v60.sea_level_thrust_n;
            inp65.current_thrust_n = veh_v60.sea_level_thrust_n;
            inp65.has_engine_mask_7 = true;
            inp65.engine_mask_7 = {true, true, true, true, true, true, true};
            inp65.base_throttle_total = 0.85;
            inp65.single_engine_full_thrust_n = veh_v60.sea_level_thrust_n / 7.0;
            inp65.fin_arm_z_m = 13.5;
            inp65.dynamic_pressure_pa = 18'000.0;
            inp65.fin_extension = 1.0;
            inp65.rcs_available = true;
            inp65.allow_fin_allocation = true;
            const auto out65 = alloc.allocate(inp65);
            check(out65.has_engine_throttles_7 && std::isfinite(out65.allocated_torque_body_nm[2]),
                  "v6.5 L9.3 allocator diff-throttle + 3x4 Fin QP finite");
            double sum_t7 = 0.0;
            for (int e = 0; e < 7; ++e) {
                sum_t7 += out65.engine_throttles_7[static_cast<std::size_t>(e)];
            }
            check(std::abs(sum_t7 - 7.0 * 0.85) < 1e-6,
                  "v6.5 L9.3 outer differential throttling must preserve net total thrust");
        }
        {
            // Full v6.5 RtlsController3DCpp (Batch 6.5-A + 6.5-B: ADMM MPC, 200 Hz inner loop,
            // L9.3 allocator, smooth ascent/boostback/entry/glide/landing, RK2 MEKF, chi2, DOB) 0-heap!
            abi::GncV2ConfigCpp gv2_v65 = gv2_v60;
            gv2_v65.use_native_cpp_mpc = true;
            gv2_v65.use_3rate_avionics = true;
            gv2_v65.use_v65_allocator = true;
            gv2_v65.use_v65_numerical_hardening = true;
            gv2_v65.use_v65_thermo_prop = true;
            gv2_v65.use_v65_smooth_gnc = true;
            gv2_v65.use_v65_autonomy_fdir = true;
            static fsw::RtlsController3DCpp ctrl_v65{};
            ctrl_v65.init_zero_heap(
                veh_v60, &atmo_lut, &wind_lut, 37.0, true, false,
                sc, gs, gv2_v65, dummy_sos, 1, dummy_sos, 1, dummy_zi, 1, dummy_zi, 1, nullptr
            );
            fsw::rt::WcetHistogramCpp wcet{};
            for (const auto& pr : probes) {
                for (int k = 0; k < 5; ++k) {
                    const double t = pr.t0 + k * 0.02;
                    abi::TelemetryPacket3DCpp pkt{};
                    pkt.time_s = t;
                    pkt.measurement_time_s = t;
                    pkt.pos_enu_m = pr.pos;
                    pkt.vel_enu_m_s = pr.vel;
                    pkt.quat_wxyz = pr.quat;
                    pkt.omega_body_rad_s = {0.015, -0.012, 0.004};
                    pkt.accel_body_m_s2 = {0.0, 0.0, pr.thr > 0.0 ? 22.0 : 0.5};
                    pkt.main_propellant_kg = pr.prop;
                    pkt.rcs_propellant_kg = 120.0;
                    pkt.upper_attached = pr.upper;
                    pkt.on_pad = pr.on_pad;
                    pkt.touchdown_detected = pr.td;
                    pkt.fin_extension = pr.fin_ext;
                    pkt.gear_extension = pr.gear_ext;
                    pkt.active_engines = pr.engines;
                    pkt.engine_throttle = pr.thr;
                    pkt.gps_valid = pr.gps_ok;
                    pkt.has_gps_pos = pr.gps_ok;
                    pkt.gps_pos_enu_m = pr.pos;
                    pkt.has_gps_vel = pr.gps_ok;
                    pkt.gps_vel_enu_m_s = pr.vel;
                    pkt.attitude_valid = true;
                    pkt.radar_alt_valid = (pr.pos[2] < 2'000.0);
                    pkt.radar_range_m = std::max(0.1, pr.pos[2] - 10.4);
                    pkt.radar_range_rate_m_s = pr.vel[2];
                    pkt.baro_alt_valid = (pr.pos[2] < 25'000.0);
                    pkt.baro_alt_m = pr.pos[2];
                    pkt.has_tmr_imu = true;
                    pkt.gyro_ch2_body_rad_s = pkt.omega_body_rad_s;
                    pkt.gyro_ch3_body_rad_s = pkt.omega_body_rad_s;

                    auto cmd = ctrl_v65.step(pkt);
                    check_cmd_finite(cmd, pr.label);
                    for (int sub = 0; sub < 3; ++sub) {
                        ctrl_v65.step_inner_attitude_200hz(
                            {0.016, -0.011, 0.004}, 0.005, cmd
                        );
                        check_cmd_finite(cmd, pr.label);
                    }
                    wcet.record_us(120.0 + static_cast<double>(k) * 5.0);
                    ++total_ctrl_ticks;
                }
            }
            check(ctrl_v65.last_diag.inner_loop_ticks > 0, "v6.5 B14 inner loop must tick");
            check(wcet.samples == 40 && wcet.p99_us() >= wcet.p50_us(),
                  "v6.5 L14.5 WCET histogram valid");

            // 9. Verify 0-ULP early-exit peak-q + 2-level entry-burn checkpoint rewind + v12 clean FSW & P3-2b FDIR (0 heap!)
            gnc::TrajectoryPredParams tp{};
            tp.body_radius_m = veh.body_radius_m;
            tp.fin_installed_area_m2 = veh.fin_installed_area_m2;
            tp.axial_cd_descent = veh.axial_cd_descent;
            tp.fin_base_drag_coeff = 0.95;
            tp.transonic_drag_rise = veh.transonic_drag_rise;
            tp.sea_level_thrust_n = veh.sea_level_thrust_n;
            tp.nozzle_exit_area_m2 = veh.nozzle_exit_area_m2;
            tp.sea_level_isp_s = veh.sea_level_isp_s;
            tp.engine_count = veh.total_engines;
            tp.min_engine_throttle = 0.38;
            tp.booster_dry_mass_kg = veh.booster_dry_mass_kg();
            tp.launch_mass_kg = veh.launch_mass_kg();
            tp.fin_deploy_altitude_m = 45'000.0;
            tp.boostback_throttle_total = 3.0 / 7.0;
            tp.boostback_max_load_g = 4.2;
            tp.ignition_delay_budget_s = 0.85;
            tp.entry_min_ignite_q_pa = 300.0;
            tp.entry_min_ignite_heat_w_m2 = 25'000.0;
            tp.entry_q_trigger_pa = 24'000.0;
            tp.entry_heat_trigger_w_m2 = 300'000.0;
            tp.entry_q_cutoff_pa = 16'500.0;
            tp.entry_heat_cutoff_w_m2 = 200'000.0;
            tp.entry_max_load_g = 4.5;
            tp.latitude_deg = 28.5;
            tp.coriolis_enabled = true;
            tp.use_wgs84_gravity = true;
            tp.use_v60_core_physics = true;
            tp.use_v65_rk2 = true;
            tp.boostback_engines = 3;

            for (double vz_t : {-650.0, -900.0, -1'050.0, -1'450.0}) {
                const auto [pq_full, pqd_full] = gnc::predict_unpowered_peak_q_3d(
                    52'000.0, -420.0, 20.0, vz_t, 14'500.0, 280.0, 0.45,
                    atmo_lut, wind_lut, tp
                );
                const auto [pq_fast, pqd_fast] = gnc::predict_unpowered_peak_q_3d(
                    52'000.0, -420.0, 20.0, vz_t, 14'500.0, 280.0, 0.45,
                    atmo_lut, wind_lut, tp, tp.entry_q_cutoff_pa, tp.entry_heat_cutoff_w_m2
                );
                check((pq_full > tp.entry_q_cutoff_pa || pqd_full > tp.entry_heat_cutoff_w_m2) ==
                          (pq_fast > tp.entry_q_cutoff_pa || pqd_fast > tp.entry_heat_cutoff_w_m2),
                      "0-ULP early-exit peak-q must match full integration boolean exactly");
            }
            const Vec3 iip_rk2 = gnc::predict_rtls_iip_3d(
                {42'000.0, 500.0, 68'000.0}, {1'250.0, 15.0, 420.0}, 20'500.0, 150.0, 0.0,
                32.0, {-1.0, 0.0}, false, true, 150.0, 0.40, 0.0, 0.0, 1.0, atmo_lut, wind_lut, tp
            );
            check(std::isfinite(iip_rk2[0]) && std::isfinite(iip_rk2[1]) && std::isfinite(iip_rk2[2]) &&
                      iip_rk2[2] > 5'000.0,
                  "2-level entry-burn checkpoint rewind IIP predictor must return finite re-entry IIP");

            // 10. Verify v12_clean full 8-phase controller + P3-2b packet_dropped & active_track FDIR (0 heap!)
            abi::GncV2ConfigCpp gv2_v12 = gv2_v65;
            gv2_v12.use_v70_ground_vortex_ff = true;
            gv2_v12.use_v82_zerohover_glide = true;
            gv2_v12.use_v100_sota_gnc = true;
            gv2_v12.use_v110_general_gnc = true;
            gv2_v12.use_v120_clean_gnc = true;
            static fsw::RtlsController3DCpp ctrl_v12{};
            ctrl_v12.init_zero_heap(
                veh_v60, &atmo_lut, &wind_lut, 28.5, true, false,
                sc, gs, gv2_v12, dummy_sos, 1, dummy_sos, 1, dummy_zi, 1, dummy_zi, 1, nullptr
            );
            for (const auto& pr : probes) {
                for (int k = 0; k < 16; ++k) {
                    const double t = pr.t0 + k * 0.02;
                    abi::TelemetryPacket3DCpp pkt{};
                    pkt.time_s = t; pkt.measurement_time_s = t;
                    pkt.pos_enu_m = pr.pos; pkt.vel_enu_m_s = pr.vel; pkt.quat_wxyz = pr.quat;
                    pkt.omega_body_rad_s = {0.012, -0.010, 0.002};
                    pkt.accel_body_m_s2 = {0.4, -0.3, pr.thr > 0.0 ? 24.0 : 0.8};
                    pkt.main_propellant_kg = pr.prop; pkt.rcs_propellant_kg = 110.0;
                    pkt.upper_attached = pr.upper; pkt.on_pad = pr.on_pad; pkt.touchdown_detected = pr.td;
                    pkt.fin_extension = pr.fin_ext; pkt.gear_extension = pr.gear_ext;
                    pkt.active_engines = pr.engines; pkt.engine_throttle = pr.thr;
                    pkt.gps_valid = pr.gps_ok; pkt.has_gps_pos = pr.gps_ok; pkt.gps_pos_enu_m = pr.pos;
                    pkt.has_gps_vel = pr.gps_ok; pkt.gps_vel_enu_m_s = pr.vel;
                    pkt.attitude_valid = true; pkt.packet_dropped = (pr.drop_mid && (k == 5 || k == 6));
                    pkt.radar_alt_valid = (pr.pos[2] < 2'000.0);
                    pkt.radar_range_m = std::max(0.1, pr.pos[2] - 10.4);
                    pkt.radar_range_rate_m_s = pr.vel[2];
                    pkt.baro_alt_valid = (pr.pos[2] < 25'000.0); pkt.baro_alt_m = pr.pos[2];
                    pkt.has_tmr_imu = true;
                    pkt.gyro_ch2_body_rad_s = pkt.omega_body_rad_s;
                    pkt.gyro_ch3_body_rad_s = pkt.omega_body_rad_s;
                    auto cmd = ctrl_v12.step(pkt);
                    check_cmd_finite(cmd, pr.label);
                    ctrl_v12.step_inner_attitude_200hz({0.012, -0.010, 0.002}, 0.005, cmd);
                    check_cmd_finite(cmd, pr.label);
                    ++total_ctrl_ticks;
                }
            }

            // 11. Unit test v12::update_fdir_50hz P4-1:
            //     (a) multi-tick dropout (K=1,2,3) during high-q AeroGlide 130 deg/s reversal + ch0 +50 deg/s TMR spike -> 0 FP
            //     (b) real stuck fin #2 -> fast detection with 0 FP on healthy fins
            //     (c) 1-engine low-throttle (0.05143) EO with packet_dropped=true + !burning eng_low_cnt reset
            {
                const forces::VehicleForceParams fp_v12{};
                gnc::TrajectoryPredParams tp_u{};
                static fsw::PriorityControlAllocator3DCpp alloc_u{}; alloc_u.init(veh_v60);
                static fsw::CausalEstimator3DCpp est_u{};
                static fsw::CausalWavePredictor3DCpp wp_u{};
                static gnc::GfoldMpcAdmmCpp mpc_u{};
                static gnc::StructuralFilter3DCpp csi_u{};
                abi::FswDiagnosticsCpp diag_u{};
                fsw::v12::V12State st_u{};
                abi::SensorConfig3DCpp sc_d1 = sc; sc_d1.observation_delay_steps = 1;
                abi::EstimatedState3DCpp e_u{};
                e_u.pos_enu_m = {0.0, 0.0, 3'000.0}; e_u.vel_enu_m_s = {0.0, 0.0, -140.0};
                e_u.omega_body_rad_s = {0.0, 0.0, deg2rad(3.0)};
                abi::VehicleConfigCpp veh_fj = veh_v60;
                veh_fj.fin_deflection_rate_deg_s = 130.0; veh_fj.fin_actuator_tau_s = 0.045;
                fsw::v12::V12Context ctx_fj{veh_fj, fp_v12, gv2_v12, gs, sc_d1, &atmo_lut, &wind_lut,
                                            28.5, true, false, tp_u, alloc_u, est_u, wp_u, mpc_u, csi_u, false, diag_u, st_u};
                const double a_f_act = 1.0 - std::exp(-0.02 / veh_fj.fin_actuator_tau_s);
                const double max_f_step = deg2rad(veh_fj.fin_deflection_rate_deg_s) * 0.02;
                const double fin_lim_t = deg2rad(veh_fj.fin_deflection_limit_deg);

                // (a) Multi-tick dropout K = 1, 2, 3 during high-q AeroGlide 130 deg/s reversal + ch0 +50 deg/s spike -> 0 FP!
                for (int k_drop = 1; k_drop <= 3; ++k_drop) {
                    fsw::v12::reset_v12_state(st_u, gv2_v12, sc_d1);
                    st_u.phase = abi::PhaseId::AeroGlide;
                    Vec4 f_act{deg2rad(-11.0), deg2rad(-12.0), deg2rad(12.5), deg2rad(10.0)};
                    Vec4 f_obs_q = f_act, f_last_good = f_act;
                    double om_z_true = 0.0;
                    for (int k = 0; k < 45; ++k) {
                        const double t = 300.0 + k * 0.02;
                        abi::ActuatorCommand3DCpp c{};
                        const bool rev = (k >= 25);
                        c.fin_deflection_rad = rev ? Vec4{deg2rad(-3.0), deg2rad(-2.0), deg2rad(-7.0), deg2rad(-2.0)}
                                                   : Vec4{deg2rad(-11.0), deg2rad(-12.0), deg2rad(12.5), deg2rad(10.0)};
                        abi::TelemetryPacket3DCpp p{};
                        p.time_s = t; p.measurement_time_s = t - 0.02;
                        p.upper_attached = false; p.fin_extension = 1.0; p.main_propellant_kg = 4'000.0;
                        p.packet_dropped = (k >= 28 && k < 28 + k_drop);
                        p.fin_deflection_rad = p.packet_dropped ? f_last_good : f_obs_q;
                        if (!p.packet_dropped) f_last_good = f_obs_q;
                        // Transient 1-tick hinge-load lag on fin #3 at k==26 (TMR spike test) & k==28+k_drop (recovery gate test)
                        if ((!p.packet_dropped) && k == 26) {
                            p.fin_deflection_rad[3] = clamp_val(p.fin_deflection_rad[3] + deg2rad(1.4), -fin_lim_t, fin_lim_t);
                        }
                        if ((!p.packet_dropped) && k == 28 + k_drop) {
                            p.fin_deflection_rad[3] = clamp_val(p.fin_deflection_rad[3] + deg2rad(2.3), -fin_lim_t, fin_lim_t);
                        }
                        if (k >= 28 && k <= 28 + k_drop) om_z_true += deg2rad(0.15);
                        const bool ch0_spike = (k == 26 || k == 28 + k_drop);
                        p.omega_body_rad_s = {0.0, 0.0, ch0_spike ? deg2rad(50.0) : om_z_true};
                        p.has_tmr_imu = true;
                        p.gyro_ch2_body_rad_s = {0.0, 0.0, om_z_true};
                        p.gyro_ch3_body_rad_s = {0.0, 0.0, om_z_true};
                        e_u.time_s = t;
                        fsw::v12::update_fdir_50hz(ctx_fj, p, e_u, 12'000.0);
                        fsw::v12::fdir_record_command(st_u.fdir, c);
                        f_obs_q = f_act;  // 1-tick observation delay matches sc_d1.observation_delay_steps == 1
                        for (std::size_t j = 0; j < 4; ++j) {
                            const double step = clamp_val((c.fin_deflection_rad[j] - f_act[j]) * a_f_act, -max_f_step, max_f_step);
                            f_act[j] += step;
                        }
                    }
                    check(!st_u.fdir.fin_jammed[0] && !st_u.fdir.fin_jammed[1] &&
                              !st_u.fdir.fin_jammed[2] && !st_u.fdir.fin_jammed[3],
                          "P4-1 FDIR must have 0 FP across K=1,2,3 dropouts + 130 deg/s reversal + ch0 +50 deg/s TMR spike");
                    check(st_u.fdir.dt_valid_s == 0.0, "P4-1 FDIR dt_valid_s must reset to 0 after valid recovery tick");
                }

                // (b) Real stuck fin #2 frozen at +8 deg while commanded to -10 deg -> fast detection with 0 FP on healthy fins!
                for (int k = 0; k < 8; ++k) {
                    const double t = 300.0 + (45 + k) * 0.02;
                    abi::ActuatorCommand3DCpp c{};
                    c.fin_deflection_rad = {deg2rad(-3.0), deg2rad(-2.0), deg2rad(-10.0), deg2rad(-2.0)};
                    abi::TelemetryPacket3DCpp p{};
                    p.time_s = t; p.measurement_time_s = t - 0.02;
                    p.upper_attached = false; p.fin_extension = 1.0; p.main_propellant_kg = 4'000.0;
                    p.fin_deflection_rad = {deg2rad(-3.0), deg2rad(-2.0), deg2rad(8.0), deg2rad(-2.0)};
                    p.has_tmr_imu = true;
                    p.omega_body_rad_s = p.gyro_ch2_body_rad_s = p.gyro_ch3_body_rad_s = {0.0, 0.0, 0.0};
                    e_u.time_s = t;
                    fsw::v12::update_fdir_50hz(ctx_fj, p, e_u, 12'000.0);
                    fsw::v12::fdir_record_command(st_u.fdir, c);
                }
                check(st_u.fdir.fin_jammed[2] && !st_u.fdir.fin_jammed[0] &&
                          !st_u.fdir.fin_jammed[1] && !st_u.fdir.fin_jammed[3],
                      "P4-1 FDIR must detect real stuck fin #2 cleanly with 0 FP on healthy fins");

                // (c) 1-engine low-throttle (lo1 = 0.36/7 = 0.05143) EO during packet_dropped=true + !burning eng_low_cnt reset
                fsw::v12::reset_v12_state(st_u, gv2_v12, sc_d1);
                st_u.phase = abi::PhaseId::LandingBurn;
                const double lo1 = veh_fj.single_engine_min_throttle / static_cast<double>(veh_fj.total_engines);
                e_u = abi::EstimatedState3DCpp{};
                e_u.pos_enu_m = {0.0, 0.0, 450.0}; e_u.vel_enu_m_s = {0.0, 0.0, -45.0};
                e_u.main_propellant_kg = 2'500.0; e_u.engine_throttle = lo1;
                auto run_eo_tick = [&](int tick_idx, double est_thr, double cmd_thr, int n_eng, double pc0, bool dropped) {
                    const double t = 350.0 + tick_idx * 0.02;
                    abi::ActuatorCommand3DCpp c{};
                    c.throttle_cmd = cmd_thr; c.active_engines = n_eng;
                    c.has_engine_mask_7 = true;
                    c.engine_mask_7 = {n_eng > 0, false, false, false, false, false, false};
                    abi::TelemetryPacket3DCpp p{};
                    p.time_s = t; p.measurement_time_s = t - 0.02;
                    p.upper_attached = false; p.on_pad = false; p.hold_down_clamped = false;
                    p.main_propellant_kg = 2'500.0; p.fin_extension = 1.0;
                    p.packet_dropped = dropped;
                    p.has_chamber_p_7 = true;
                    p.engine_chamber_pressure_ratio_7 = {pc0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    e_u.time_s = t; e_u.engine_throttle = est_thr;
                    fsw::v12::update_fdir_50hz(ctx_fj, p, e_u, 900.0);
                    fsw::v12::fdir_record_command(st_u.fdir, c);
                };
                // Warm up steady 1-engine burn at lo1 = 0.05143
                for (int k = 0; k < 50; ++k) run_eo_tick(k, lo1, lo1, 1, 0.36, false);
                check(st_u.fdir.eng_on_timer[0] >= 0.45 && st_u.fdir.eng_pc_hat[0] >= 0.28,
                      "P4-1 EO FDIR must keep burning=true at 1-engine min throttle 0.05143");
                // Inject 1 low-Pc tick during RF packet drop -> partial count = 1, not yet latched
                run_eo_tick(50, lo1, lo1, 1, 0.05, true);
                check(st_u.fdir.eng_low_cnt[0] == 1 && !st_u.fdir.engine_failed[0],
                      "P4-1 EO FDIR must run chamber-Pc check during packet_dropped=true");
                // Shutdown (!burning) must immediately clear partial eng_low_cnt
                run_eo_tick(51, 0.0, 0.0, 0, 0.05, false);
                check(st_u.fdir.eng_low_cnt[0] == 0 && !st_u.fdir.engine_failed[0],
                      "P4-1 EO FDIR !burning branch must clear stale partial eng_low_cnt");
                // Restart steady 1-engine burn at lo1 -> subsequent EO requires clean 2-tick confirmation even with packet_dropped=true
                for (int k = 52; k < 107; ++k) run_eo_tick(k, lo1, lo1, 1, 0.36, false);
                check(st_u.fdir.eng_on_timer[0] >= 0.45 && st_u.fdir.eng_pc_hat[0] >= 0.28 && st_u.fdir.eng_low_cnt[0] == 0,
                      "P4-1 EO FDIR restarted 1-engine burn must re-establish steady window with zero stale count");
                run_eo_tick(107, lo1, lo1, 1, 0.05, true);
                check(st_u.fdir.eng_low_cnt[0] == 1 && !st_u.fdir.engine_failed[0],
                      "P4-1 EO FDIR restarted burn must require clean 2-tick confirmation (tick 1)");
                run_eo_tick(108, lo1, lo1, 1, 0.05, true);
                check(st_u.fdir.engine_failed[0] && st_u.fdir.has_eo_time &&
                          fsw::v12::count_failed_engines(st_u.fdir) == 1,
                      "P4-1 EO FDIR must latch engine 0 at lo1=0.05143 with packet_dropped=true on tick 2");

                // (d) Live v2 fin+TMR bus during nav packet_dropped=true: immediate 1-tick Fin-Jam latch + live angle tracking!
                fsw::v12::reset_v12_state(st_u, gv2_v12, sc_d1);
                st_u.phase = abi::PhaseId::LandingBurn;
                st_u.lb_start_s = 550.0;
                e_u = abi::EstimatedState3DCpp{};
                e_u.pos_enu_m = {0.0, 0.0, 900.0}; e_u.vel_enu_m_s = {0.0, 0.0, -90.0};
                e_u.main_propellant_kg = 2'500.0; e_u.engine_throttle = 0.25;
                for (int k = 0; k < 25; ++k) {
                    const double t = 554.30 + k * 0.02;
                    abi::ActuatorCommand3DCpp c{};
                    c.fin_deflection_rad = {0.0, 0.0, 0.0, 0.0};
                    abi::TelemetryPacket3DCpp p{};
                    p.time_s = t; p.measurement_time_s = t - 0.02;
                    p.upper_attached = false; p.fin_extension = 1.0; p.main_propellant_kg = 2'500.0;
                    p.has_tmr_imu = true;
                    p.fin_deflection_rad = {0.0, 0.0, 0.0, 0.0};
                    p.omega_body_rad_s = p.gyro_ch2_body_rad_s = p.gyro_ch3_body_rad_s = {0.0, 0.0, 0.0};
                    e_u.time_s = t;
                    fsw::v12::update_fdir_50hz(ctx_fj, p, e_u, 7'400.0);
                    fsw::v12::fdir_record_command(st_u.fdir, c);
                }
                {
                    // Onset tick during nav packet_dropped=true with live fin #3 deflection (-3.8 deg) and live TMR roll accel (-14 deg/s^2)
                    const double t_on = 554.80;
                    abi::ActuatorCommand3DCpp c{};
                    c.fin_deflection_rad = {0.0, 0.0, 0.0, 0.0};
                    abi::TelemetryPacket3DCpp p{};
                    p.time_s = t_on; p.measurement_time_s = t_on - 0.04; p.packet_dropped = true;
                    p.upper_attached = false; p.fin_extension = 1.0; p.main_propellant_kg = 2'500.0;
                    p.has_tmr_imu = true;
                    p.fin_deflection_rad = {0.0, 0.0, 0.0, deg2rad(-3.8)};
                    p.omega_body_rad_s = p.gyro_ch2_body_rad_s = p.gyro_ch3_body_rad_s = {0.0, 0.0, deg2rad(-0.28)};
                    e_u.time_s = t_on;
                    fsw::v12::update_fdir_50hz(ctx_fj, p, e_u, 7'400.0);
                    fsw::v12::fdir_record_command(st_u.fdir, c);
                    check(st_u.fdir.fin_jammed[3] && !st_u.fdir.fin_jammed[0] &&
                              !st_u.fdir.fin_jammed[1] && !st_u.fdir.fin_jammed[2],
                          "P4.1 Fin-Jam FDIR must latch live v2 fin #3 hardover immediately during nav packet_dropped=true");
                    const double ang_on = st_u.fdir.fin_jam_angles_rad[3];
                    // Subsequent nav dropout tick: live hardover angle tracker must keep advancing!
                    p.time_s = t_on + 0.02; p.fin_deflection_rad[3] = deg2rad(-5.6);
                    p.omega_body_rad_s = p.gyro_ch2_body_rad_s = p.gyro_ch3_body_rad_s = {0.0, 0.0, deg2rad(-0.62)};
                    e_u.time_s = p.time_s;
                    fsw::v12::update_fdir_50hz(ctx_fj, p, e_u, 7'400.0);
                    check(st_u.fdir.fin_jam_angles_rad[3] < ang_on - deg2rad(0.5),
                          "P4.1 Fin-Jam FDIR must keep tracking live hardover fin angle during nav packet_dropped=true");
                }
            }
        }
        g_track_heap.store(false);
        const std::size_t heap_calls = g_heap_alloc_calls.load();
        const std::size_t heap_bytes = g_heap_alloc_bytes.load();
        check(heap_calls == 0 && heap_bytes == 0,
              "L14.2 JPL Rule 3 VIOLATION: dm100_fsw allocated heap memory during flight!");
        check(fsw::fsw_assert_violation_count() == 0,
              "L14.3 DM100_FSW_ASSERT violation count must be 0");

        std::printf(
            "[FSW SANITIZER PASS] ABI=%d | sizeof(ctrl)=%zu | HeapAllocs=%zu (%zu B) | "
            "FswAsserts=%zu | CBF=1000 | Wave=200 | Alloc=2 | MLP=OK | FDIR(EO+FJ)=OK | "
            "8-Phase Ctrl=%d ticks\n",
            fsw::fsw_abi_version(),
            fsw::fsw_controller_sizeof(),
            heap_calls,
            heap_bytes,
            fsw::fsw_assert_violation_count(),
            total_ctrl_ticks
        );
        return 0;
    } catch (...) {
        std::fprintf(stderr, "[FSW SANITIZER FAIL] uncaught exception\n");
        return 1;
    }
}
