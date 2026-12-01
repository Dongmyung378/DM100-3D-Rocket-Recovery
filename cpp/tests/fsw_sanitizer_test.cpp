/// DM100 3D v4.0.0 Flight-Qualifiable FSW Standalone Sanitizer & SIL Verification Driver.
///
/// Built in CI with:
///   - AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`)
///   - Strict warnings-as-errors (`-Wall -Wextra -Werror`)
///   - `clang-tidy` static analysis
/// Links ONLY against `dm100_fsw` (ZERO MuJoCo, ZERO Python, ZERO Plant headers).

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "dm100/abi/mass_properties.hpp"
#include "dm100/abi/wire_types.hpp"
#include "dm100/fsw/cbf_safety_filter.hpp"
#include "dm100/fsw/fsw_estimator.hpp"
#include "dm100/fsw/fsw_fdir.hpp"
#include "dm100/fsw/fsw_guidance.hpp"
#include "dm100/fsw/mlp_policy.hpp"
#include "dm100/fsw/wave_predictor.hpp"
#include "dm100/v40_nextgen.hpp"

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

}  // namespace

int main() {
    try {
    using namespace dm100;

    // 1. ABI 400 & compile-time SIL sanity
    check(fsw::fsw_abi_version() == 400, "fsw_abi_version() must be 400");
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
        const Vec3 p{358'000.0 + 0.8 * std::sin(0.1 * t), -5'600.0, 4.0 + 0.7 * std::sin(0.72 * t)};
        const Vec3 v{0.08 * std::cos(0.1 * t), 0.0, 0.7 * 0.72 * std::cos(0.72 * t)};
        wp.observe(t, p, v, {1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
    }
    const auto pred = wp.predict(5.5);
    check(pred.valid && std::isfinite(pred.pos_enu_m[2]), "Wave predictor valid & finite");

    // 4. Exercise Track A Mechazilla Chopstick Catch compliant twin-pin damper arms
    v40::ChopstickCatchArmsCpp arms{};
    v40::ChopstickCatchConfigCpp cc{};
    cc.enabled = true;
    arms.reset(cc);
    Vec3 p_com{0.12, -0.08, 19.6};
    Vec3 v_com{0.05, -0.04, -0.65};
    Vec3 om_b{0.002, -0.001, 0.0};
    const Mat3 r_id{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const double mass = 10'200.0;
    const double cg = 10.4;
    for (int k = 0; k < 2500; ++k) {
        const double dt = 0.002;
        const auto out = arms.step(dt, k * dt, p_com, v_com, r_id, om_b, cg, mass, true);
        const double thr = arms.engine_cutoff_latched ? 0.0 : (mass * kG0 * 0.92);
        const Vec3 acc{
            out.force_world_n[0] / mass,
            out.force_world_n[1] / mass,
            (out.force_world_n[2] + thr) / mass - kG0,
        };
        v_com = v3_add(v_com, v3_scale(acc, dt));
        p_com = v3_add(p_com, v3_scale(v_com, dt));
        om_b = v3_add(om_b, v3_scale(out.torque_body_nm, dt / 400'000.0));
    }
    check(arms.engine_cutoff_latched, "Chopstick arms latched MECO cutoff");
    check(arms.caught_stable, "Chopstick arms achieved stable mid-air capture");
    check(arms.max_arm_stroke_m <= cc.max_arm_stroke_m, "Chopstick arm stroke within limit");
    check(arms.max_pin_load_n <= cc.max_pin_load_n, "Chopstick pin load within limit");

    // 5. Exercise Track B Mars 0.38g Supersonic Retro-Propulsion full 6DOF flight
    v40::MarsSrpScenarioCpp msc{};
    const auto mres = v40::run_mars_srp_episode_cpp(msc, nullptr);
    check(mres.passed && !mres.catastrophic, "Mars 0.38g SRP nominal flight must PASS");
    check(mres.srp_ignition_mach >= 1.5, "Mars SRP ignition must be supersonic (>= Mach 1.5)");
    check(mres.touchdown_pos_err_m <= 2.0, "Mars SRP pinpoint touchdown error <= 2.0 m");

    std::printf(
        "[FSW SANITIZER PASS] ABI=%d | Catch stroke=%.3fm pin=%.1fkN | "
        "Mars SRP M_ign=%.2f pos=%.3fm vz=%.2fm/s\n",
        fsw::fsw_abi_version(),
        arms.max_arm_stroke_m,
        arms.max_pin_load_n / 1000.0,
        mres.srp_ignition_mach,
        mres.touchdown_pos_err_m,
        mres.touchdown_vz_m_s
    );
    return 0;
    } catch (...) {
        std::fprintf(stderr, "[FSW SANITIZER FAIL] uncaught exception\n");
        return 1;
    }
}
