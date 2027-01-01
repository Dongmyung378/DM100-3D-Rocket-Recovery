#pragma once

/// Direct C++20 runtime bridge to the already-loaded MuJoCo C shared library.
///
/// Strictly belongs to `dm100_plant` — NEVER included by `dm100_fsw`.
/// Resolves `mj_step`, `mj_forward`, `mj_setConst`, `mj_contactForce`, and `mj_version`
/// dynamically from the host process (`mujoco.dll` on Windows, `RTLD_DEFAULT` on Linux/macOS)
/// and verifies ABI version equality against `mjVERSION_HEADER` before touching any pointer.

#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "dm100/abi/mass_properties.hpp"
#include "dm100/abi/wire_types.hpp"
#include "dm100/atmosphere_wind.hpp"
#include "dm100/coords.hpp"
#include "dm100/earth_wgs84.hpp"
#include "dm100/forces_3d.hpp"
#include "dm100/linalg.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#ifdef __linux__
#include <link.h>
#endif
#endif

namespace dm100::plant {

/// Dynamically bound MuJoCo C API function table (zero link-time .lib/.so coupling).
struct MuJoCoApi {
    using FnStep = void (*)(const mjModel*, mjData*);
    using FnForward = void (*)(const mjModel*, mjData*);
    using FnSetConst = void (*)(mjModel*, mjData*);
    using FnContactForce = void (*)(const mjModel*, const mjData*, int, mjtNum*);
    using FnVersion = int (*)(void);

    FnStep mj_step{nullptr};
    FnForward mj_forward{nullptr};
    FnSetConst mj_setConst{nullptr};
    FnContactForce mj_contactForce{nullptr};
    FnVersion mj_version{nullptr};
    mjfGeneric* mjcb_passive_ptr{nullptr};

    [[nodiscard]] bool loaded() const noexcept {
        return mj_step && mj_forward && mj_setConst && mj_contactForce && mj_version;
    }

    static const MuJoCoApi& instance() {
        static MuJoCoApi api = load_once();
        return api;
    }

private:
    static void* resolve_symbol(const char* name) {
#ifdef _WIN32
        HMODULE mod = GetModuleHandleA("mujoco.dll");
        if (!mod) {
            throw std::runtime_error(
                "mujoco.dll is not loaded in process (import mujoco before calling C++ plant)"
            );
        }
        void* sym = reinterpret_cast<void*>(GetProcAddress(mod, name));
        if (!sym) {
            throw std::runtime_error(std::string("Missing MuJoCo symbol in mujoco.dll: ") + name);
        }
        return sym;
#else
        static void* mj_handle = nullptr;
        if (!mj_handle) {
            mj_handle = dlopen("libmujoco.so", RTLD_NOLOAD | RTLD_NOW);
#ifdef __linux__
            if (!mj_handle) {
                std::string found_path;
                dl_iterate_phdr(
                    [](struct dl_phdr_info* info, std::size_t, void* data) -> int {
                        if (info->dlpi_name && std::strstr(info->dlpi_name, "libmujoco") != nullptr) {
                            *static_cast<std::string*>(data) = info->dlpi_name;
                            return 1;
                        }
                        return 0;
                    },
                    &found_path
                );
                if (!found_path.empty()) {
                    mj_handle = dlopen(found_path.c_str(), RTLD_NOLOAD | RTLD_NOW);
                }
            }
#elif defined(__APPLE__)
            if (!mj_handle) {
                mj_handle = dlopen("libmujoco.dylib", RTLD_NOLOAD | RTLD_NOW);
            }
#endif
        }
        void* sym = dlsym(RTLD_DEFAULT, name);
        if (!sym && mj_handle) {
            sym = dlsym(mj_handle, name);
        }
        if (!sym) {
            throw std::runtime_error(
                std::string("Missing MuJoCo C symbol via dlsym: ") + name
            );
        }
        return sym;
#endif
    }

    static MuJoCoApi load_once() {
        MuJoCoApi a;
        a.mj_step = reinterpret_cast<FnStep>(resolve_symbol("mj_step"));
        a.mj_forward = reinterpret_cast<FnForward>(resolve_symbol("mj_forward"));
        a.mj_setConst = reinterpret_cast<FnSetConst>(resolve_symbol("mj_setConst"));
        a.mj_contactForce = reinterpret_cast<FnContactForce>(resolve_symbol("mj_contactForce"));
        a.mj_version = reinterpret_cast<FnVersion>(resolve_symbol("mj_version"));
        a.mjcb_passive_ptr = reinterpret_cast<mjfGeneric*>(resolve_symbol("mjcb_passive"));
        const int rt_ver = a.mj_version();
        // Verify runtime MuJoCo library matches compile-time headers (prevents struct offset drift)
        if (rt_ver != mjVERSION_HEADER) {
            throw std::runtime_error(
                "MuJoCo ABI mismatch: compiled against header " +
                std::to_string(mjVERSION_HEADER) + " but runtime reports " +
                std::to_string(rt_ver)
            );
        }
        return a;
    }
};

struct ContactSampleCpp {
    Vec3 force_world_n{0.0, 0.0, 0.0};
    Vec3 torque_body_nm{0.0, 0.0, 0.0};
    Vec4 leg_normal_n{0.0, 0.0, 0.0, 0.0};
    Vec4 leg_stroke_m{0.0, 0.0, 0.0, 0.0};
    std::array<bool, 4> leg_in_contact{false, false, false, false};
    bool any_contact{false};
    bool body_ground_collision{false};
    double contact_load_g{0.0};
    bool asds_deck_contact{false};
    bool ocean_ground_contact{false};
};

class MuJoCoBodyBridge;

/// v6.0.0 L15.2 / L15.3: Thread-local context for true RK4 sub-stage `mjcb_passive` wrench eval.
struct PassiveRk4EvalContextCpp {
    const MuJoCoBodyBridge* body{nullptr};
    const forces::VehicleForceParams* force_params{nullptr};
    const atmo::AtmosphereLUTCORE* atmo_lut{nullptr};
    const atmo::Wind3DLUTCORE* wind_lut{nullptr};
    double t0_s{0.0};
    double mj_time0_s{0.0};
    double throttle_actual{0.0};
    double delivered_ratio_eff{1.0};
    double thrust_scale{1.0};
    double drag_scale{1.0};
    double fin_extension{0.0};
    double srp_drag_mult{1.0};
    double cp_shift_total{0.0};
    int active_engines{7};
    bool upper_attached{true};
    bool earth_wgs84_j2{false};
    bool use_v70_global_env{false};
    bool coriolis_enabled{true};
    bool planar_coriolis_only{false};
    double latitude_deg{37.0};
    double launch_longitude_deg{0.0};
    double launch_r_m0{-1.0};
    double g_step_ref{9.80665};
    double total_mass_kg{0.0};
    double rho_ratio_ge{1.0};
    double jet_damp_coeff{0.0};
    Vec2 gimbal_rad{0.0, 0.0};
    Vec3 rcs_torque_body_nm{0.0, 0.0, 0.0};
    Vec4 fin_deflection_rad{0.0, 0.0, 0.0, 0.0};
    Vec3 b_off{0.0, 0.0, 0.0};
    Vec3 extra_wind{0.0, 0.0, 0.0};
    Vec3 fixed_force_world_n{0.0, 0.0, 0.0};
    Vec3 fixed_torque_body_nm{0.0, 0.0, 0.0};
    bool has_k1_cache{false};
    std::array<double, 6> k1_qfrc_passive{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int eval_count{0};
};

inline thread_local PassiveRk4EvalContextCpp* g_passive_rk4_ctx = nullptr;

inline void dm100_mjcb_passive_trampoline(const mjModel* m, mjData* d) noexcept;

/// Direct C++20 mirror of `MuJoCoRocketBody` operating on Python-owned `mjModel*`/`mjData*`.
/// Uses `booster_qpos_adr`/`booster_dof_adr` and supports v2.3.0 `<freejoint>` ASDS barge!
class MuJoCoBodyBridge {
public:
    static constexpr double kFootBodyMassKg = 50.0;
    static constexpr double kFootBodyInertiaKgM2 = 0.5;
    static constexpr double kFootRadiusM = 0.15;
    static constexpr double kFinBodyMassKg = 1e-3;
    static constexpr double kFinBodyInertiaKgM2 = 1e-3;
    static constexpr double kAsdsBargeMassKg = 1.0e8;
    static constexpr Vec3 kAsdsBargeInertiaDiag{5.0e10, 5.0e10, 1.0e11};

    mjModel* m{nullptr};
    mjData* d{nullptr};
    mjData* const_d{nullptr};
    // v8.2 T2.1A: Pure 6-DOF MuJoCo free-flight mjModel/mjData (`nq=7, nv=6, nefc=0, ngeom=0`)
    mjModel* full_m{nullptr};
    mjData* full_d{nullptr};
    mjData* full_const_d{nullptr};
    int full_booster_bid{1};
    int full_booster_qpos_adr{0};
    int full_booster_dof_adr{0};
    mjModel* ff_m{nullptr};
    mjData* ff_d{nullptr};
    mjData* ff_const_d{nullptr};
    int ff_booster_bid{1};
    bool using_ff{false};
    abi::VehicleConfigCpp vehicle{};

    int booster_bid{1};
    int booster_qpos_adr{0};
    int booster_dof_adr{0};
    int ground_gid{0};
    int sloped_pad_gid{-1};
    static constexpr int kMaxPadCollarGeoms = 24;
    std::array<int, kMaxPadCollarGeoms> sloped_pad_collar_gids{};
    int sloped_pad_collar_count{0};
    int asds_bid{-1};
    int asds_gid{-1};
    int asds_qpos_adr{-1};
    int asds_dof_adr{-1};
    int hull_gid_0{-1};
    int hull_gid_1{-1};
    int upper_vis_gid{-1};
    std::array<int, 4> leg_bids{};
    std::array<int, 4> leg_gids{};
    std::array<int, 4> leg_jids{};
    std::array<int, 4> leg_qpos_adrs{};
    std::array<int, 4> leg_dof_adrs{};
    std::array<int, 4> fin_bids{};
    std::array<int, 4> fin_qpos_adrs{};
    std::array<int, 4> fin_dof_adrs{};

    bool sloped_pad_enabled{false};
    double pad_radius_m{15.0};
    Vec3 pad_normal_enu{0.0, 0.0, 1.0};
    Vec4 leg_stiffness_scale_4{1.0, 1.0, 1.0, 1.0};

    // v3.1.0 Block 2 honeycomb crush-core & post-touchdown hydraulic collet lockout
    bool use_crush_core_gear{false};
    double gear_crush_yield_m{0.24};
    double gear_crush_max_plastic_m{0.25};
    bool use_hydraulic_lockout{false};
    bool use_v100_mr_gear{false};
    Vec4 mr_damp_mult_4{1.0, 1.0, 1.0, 1.0};
    double gear_lockout_delay_s{0.45};
    double gear_lockout_stiffness_mult{2.8};
    double gear_lockout_damping_mult{1.5};
    Vec4 leg_plastic_crush_m{0.0, 0.0, 0.0, 0.0};
    double lockout_blend{0.0};
    // v6.0.0 L5.2 / B22 per-leg bumpless collet latch state (zero 2.8x bounce kick)
    std::array<bool, 4> leg_collet_latched{false, false, false, false};
    Vec4 leg_latch_time_s{0.0, 0.0, 0.0, 0.0};
    Vec4 leg_latch_stroke_m{0.0, 0.0, 0.0, 0.0};
    Vec4 leg_latch_q0_m{0.0, 0.0, 0.0, 0.0};
    Vec4 leg_lockout_blend{0.0, 0.0, 0.0, 0.0};

    // v2.3.0 ASDS moving deck state
    bool asds_enabled{false};
    double asds_half_x_m{45.0};
    double asds_half_y_m{26.0};
    Vec3 asds_pos_enu{358'000.0, -5'600.0, 4.0};
    Vec3 asds_vel_enu{0.0, 0.0, 0.0};
    Vec3 asds_accel_enu{0.0, 0.0, 0.0};
    Vec4 asds_quat_wxyz{1.0, 0.0, 0.0, 0.0};
    Vec3 asds_omega_world{0.0, 0.0, 0.0};
    Vec3 asds_alpha_world{0.0, 0.0, 0.0};
    Vec3 asds_normal_enu{0.0, 0.0, 1.0};
    Mat3 asds_rot_wb{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

    double gear_extension{0.0};
    bool upper_attached{true};
    bool struts_active{false};
    abi::MassProperties3DCpp current_mp{};
    const MuJoCoApi* api_{nullptr};

    void bind(
        std::uintptr_t model_addr,
        std::uintptr_t data_addr,
        std::uintptr_t const_data_addr
    ) {
        api_ = &MuJoCoApi::instance();  // Force symbol load + version check once outside noexcept
        m = reinterpret_cast<mjModel*>(model_addr);
        d = reinterpret_cast<mjData*>(data_addr);
        const_d = reinterpret_cast<mjData*>(const_data_addr);
        if (!m || !d || !const_d) {
            throw std::invalid_argument("Null MuJoCo mjModel/mjData pointer address");
        }
        full_m = m;
        full_d = d;
        full_const_d = const_d;
        using_ff = false;
    }

    void bind_freeflight(
        std::uintptr_t ff_model_addr,
        std::uintptr_t ff_data_addr,
        std::uintptr_t ff_const_data_addr,
        int ff_bid
    ) {
        ff_m = reinterpret_cast<mjModel*>(ff_model_addr);
        ff_d = reinterpret_cast<mjData*>(ff_data_addr);
        ff_const_d = reinterpret_cast<mjData*>(ff_const_data_addr);
        ff_booster_bid = ff_bid;
        if (!ff_m || !ff_d || !ff_const_d) {
            throw std::invalid_argument("Null free-flight MuJoCo mjModel/mjData pointer address");
        }
    }

    inline void get_com_state(Vec3& p_com, Vec3& v_com, Vec4& q, Vec3& omega_b) const noexcept {
        const mjtNum* qp = d->qpos + booster_qpos_adr;
        const mjtNum* qv = d->qvel + booster_dof_adr;
        const Vec3 p_base{qp[0], qp[1], qp[2]};
        const Vec4 q_raw{qp[3], qp[4], qp[5], qp[6]};
        const Vec3 v_base{qv[0], qv[1], qv[2]};
        omega_b = {qv[3], qv[4], qv[5]};
        const auto cs = coords::com_state_from_base(
            p_base, q_raw, v_base, omega_b, current_mp.cg_station_m
        );
        p_com = cs.p_com;
        v_com = cs.v_com;
        q = cs.q_canon;
    }

    inline void sync_kinematic_fins(
        const Vec4& fin_deflection_rad, const Vec4& fin_rates_rad_s = {0.0, 0.0, 0.0, 0.0}
    ) noexcept {
        if (using_ff) return;
        for (int i = 0; i < 4; ++i) {
            d->qpos[fin_qpos_adrs[i]] = fin_deflection_rad[i];
            d->qvel[fin_dof_adrs[i]] = fin_rates_rad_s[i];
        }
    }

    inline void lock_stowed_legs() noexcept {
        if (using_ff) return;
        if (!struts_active) {
            for (int i = 0; i < 4; ++i) {
                d->qpos[leg_qpos_adrs[i]] = 0.0;
                d->qvel[leg_dof_adrs[i]] = 0.0;
            }
        }
    }

    [[nodiscard]] inline bool is_collar_gid(int gid) const noexcept {
        for (int i = 0; i < sloped_pad_collar_count; ++i) {
            if (sloped_pad_collar_gids[static_cast<std::size_t>(i)] == gid) return true;
        }
        return false;
    }

    inline void update_ground_surface(bool is_upper_attached, double px, double py) noexcept {
        if (!sloped_pad_enabled || sloped_pad_gid < 0) return;
        mjModel* fm = full_m ? full_m : m;
        if (!fm) return;
        if (is_upper_attached) {
            fm->geom_contype[ground_gid] = 1;
            fm->geom_conaffinity[ground_gid] = 7;
            fm->geom_contype[sloped_pad_gid] = 8;
            fm->geom_conaffinity[sloped_pad_gid] = 0;
            for (int i = 0; i < sloped_pad_collar_count; ++i) {
                const int cgid = sloped_pad_collar_gids[static_cast<std::size_t>(i)];
                fm->geom_contype[cgid] = 8;
                fm->geom_conaffinity[cgid] = 0;
            }
            return;
        }
        const double r_xy = std::hypot(px, py);
        // Strictly partitioned single-contact geometry (zero void, zero phantom floor, 1x stiffness):
        // - r_xy < pad_radius + 6 m (21 m): sloped_pad (r<=15) + 24-wedge collar (r in [15,35]) ON, plane OFF.
        // - r_xy >= pad_radius + 6 m (21 m): all 4 legs strictly in r > 15 m -> infinite z=0 plane ON, pad+collar OFF.
        if (r_xy < pad_radius_m + 6.0) {
            fm->geom_contype[sloped_pad_gid] = 1;
            fm->geom_conaffinity[sloped_pad_gid] = 7;
            for (int i = 0; i < sloped_pad_collar_count; ++i) {
                const int cgid = sloped_pad_collar_gids[static_cast<std::size_t>(i)];
                fm->geom_contype[cgid] = 1;
                fm->geom_conaffinity[cgid] = 7;
            }
            fm->geom_contype[ground_gid] = 8;
            fm->geom_conaffinity[ground_gid] = 0;
        } else {
            fm->geom_contype[sloped_pad_gid] = 8;
            fm->geom_conaffinity[sloped_pad_gid] = 0;
            for (int i = 0; i < sloped_pad_collar_count; ++i) {
                const int cgid = sloped_pad_collar_gids[static_cast<std::size_t>(i)];
                fm->geom_contype[cgid] = 8;
                fm->geom_conaffinity[cgid] = 0;
            }
            fm->geom_contype[ground_gid] = 1;
            fm->geom_conaffinity[ground_gid] = 7;
        }
    }

    inline void set_asds_state(
        const Vec3& pos_enu,
        const Vec3& vel_enu,
        const Vec3& accel_enu,
        const Vec4& quat_wxyz,
        const Vec3& omega_world,
        const Vec3& alpha_world,
        bool is_upper_attached,
        bool has_booster_xy = false,
        double bx = 0.0,
        double by = 0.0
    ) noexcept {
        if (!asds_enabled || asds_bid < 0) return;
        asds_pos_enu = pos_enu;
        asds_vel_enu = vel_enu;
        asds_accel_enu = accel_enu;
        asds_quat_wxyz = coords::normalize_quat_wxyz(quat_wxyz, true);
        asds_omega_world = omega_world;
        asds_alpha_world = alpha_world;
        asds_rot_wb = coords::quat_to_rotmat(asds_quat_wxyz);
        asds_normal_enu = {asds_rot_wb[2], asds_rot_wb[5], asds_rot_wb[8]};

        mjModel* fm = full_m ? full_m : m;
        if (!fm) return;
        if (is_upper_attached) {
            fm->geom_contype[ground_gid] = 1;
            fm->geom_conaffinity[ground_gid] = 6;
            fm->geom_contype[asds_gid] = 8;
            fm->geom_conaffinity[asds_gid] = 0;
        } else {
            fm->geom_contype[asds_gid] = 1;
            fm->geom_conaffinity[asds_gid] = 6;
            bool inside_deck = false;
            if (has_booster_xy) {
                const double dx = bx - asds_pos_enu[0];
                const double dy = by - asds_pos_enu[1];
                const double lx = asds_rot_wb[0] * dx + asds_rot_wb[3] * dy;
                const double ly = asds_rot_wb[1] * dx + asds_rot_wb[4] * dy;
                inside_deck =
                    (std::abs(lx) < asds_half_x_m - 0.5) && (std::abs(ly) < asds_half_y_m - 0.5);
            }
            if (inside_deck) {
                fm->geom_contype[ground_gid] = 8;
                fm->geom_conaffinity[ground_gid] = 0;
            } else {
                fm->geom_contype[ground_gid] = 1;
                fm->geom_conaffinity[ground_gid] = 6;
            }
        }
    }

    inline void surface_height_and_normal(
        double x_m, double y_m, bool is_upper_attached, double& z_out, Vec3& n_out
    ) const noexcept {
        if (is_upper_attached) {
            z_out = 0.0;
            n_out = {0.0, 0.0, 1.0};
            return;
        }
        if (asds_enabled) {
            const double dx = x_m - asds_pos_enu[0];
            const double dy = y_m - asds_pos_enu[1];
            const double lx = asds_rot_wb[0] * dx + asds_rot_wb[3] * dy;
            const double ly = asds_rot_wb[1] * dx + asds_rot_wb[4] * dy;
            if (std::abs(lx) <= asds_half_x_m && std::abs(ly) <= asds_half_y_m) {
                const double nz = std::max(asds_normal_enu[2], 1e-6);
                z_out = asds_pos_enu[2] - (asds_normal_enu[0] * dx + asds_normal_enu[1] * dy) / nz;
                n_out = asds_normal_enu;
                return;
            }
            z_out = 0.0;
            n_out = {0.0, 0.0, 1.0};
            return;
        }
        if (!sloped_pad_enabled || std::hypot(x_m, y_m) > pad_radius_m) {
            z_out = 0.0;
            n_out = {0.0, 0.0, 1.0};
            return;
        }
        const double nz = std::max(pad_normal_enu[2], 1e-6);
        z_out = -(pad_normal_enu[0] * x_m + pad_normal_enu[1] * y_m) / nz;
        n_out = pad_normal_enu;
    }

    abi::MassProperties3DCpp update_mass_properties(
        double total_mass_kg,
        double gear_ext,
        bool is_upper_attached,
        double airframe_mass_offset_kg,
        double inertia_scale,
        double inertia_roll_scale,
        bool dual_tank,
        double rcs_propellant_kg,
        int struts_active_override = -1,  // -1 = keep current, 0 = false, 1 = true
        double m_lox_override_kg = -1.0,
        double m_ch4_override_kg = -1.0
    ) {
        const double dep = clamp_val(gear_ext, 0.0, 1.0);
        gear_extension = dep;
        upper_attached = is_upper_attached;

        const auto mp = abi::mass_properties_3d(
            total_mass_kg,
            dep,
            vehicle,
            is_upper_attached,
            airframe_mass_offset_kg,
            inertia_scale,
            inertia_roll_scale,
            dual_tank,
            rcs_propellant_kg,
            nullptr,
            m_lox_override_kg,
            m_ch4_override_kg
        );

        bool active = (struts_active_override < 0) ? struts_active : (struts_active_override != 0);
        if (dep < 0.5) active = false;
        struts_active = active;

        if (using_ff) {
            ff_m->body_mass[ff_booster_bid] = mp.total_mass_kg;
            ff_m->body_ipos[3 * ff_booster_bid + 0] = 0.0;
            ff_m->body_ipos[3 * ff_booster_bid + 1] = 0.0;
            ff_m->body_ipos[3 * ff_booster_bid + 2] = mp.cg_station_m;
            ff_m->body_inertia[3 * ff_booster_bid + 0] = mp.inertia_diag_kg_m2[0];
            ff_m->body_inertia[3 * ff_booster_bid + 1] = mp.inertia_diag_kg_m2[1];
            ff_m->body_inertia[3 * ff_booster_bid + 2] = mp.inertia_diag_kg_m2[2];
            api_->mj_setConst(ff_m, ff_const_d);
            current_mp = mp;
            return mp;
        }

        apply_mass_props_to_full_model(mp, dep, is_upper_attached, active);
        current_mp = mp;
        return mp;
    }

    void apply_mass_props_to_full_model(
        const abi::MassProperties3DCpp& mp,
        double dep,
        bool is_upper_attached,
        bool active
    ) noexcept {
        mjModel* fm = full_m ? full_m : m;
        mjData* fcd = full_const_d ? full_const_d : const_d;
        const int fbid = full_m ? full_booster_bid : booster_bid;
        const double span =
            vehicle.body_radius_m + dep * (vehicle.gear_half_span_m - vehicle.body_radius_m);
        const double foot_z = (1.0 - dep) * vehicle.gear_retracted_station_m +
                              dep * (vehicle.gear_foot_station_m + kFootRadiusM);

        double child_mass = 0.0;
        double child_z_mom = 0.0;
        double child_ixx = 0.0;
        double child_iyy = 0.0;
        double child_izz = 0.0;
        const double cg_tot = mp.cg_station_m;

        const double k_mult = 1.0 + (gear_lockout_stiffness_mult - 1.0) * lockout_blend;
        const double c_mult = 1.0 + (gear_lockout_damping_mult - 1.0) * lockout_blend;

        for (int i = 0; i < 4; ++i) {
            const double lx = abi::kLegUnitDirs[i][0] * span;
            const double ly = abi::kLegUnitDirs[i][1] * span;
            const double lz = foot_z;
            const int bid = leg_bids[i];
            const int gid = leg_gids[i];
            const int jid = leg_jids[i];
            const int dof_adr = leg_dof_adrs[i];

            fm->body_pos[3 * bid + 0] = lx;
            fm->body_pos[3 * bid + 1] = ly;
            fm->body_pos[3 * bid + 2] = lz;
            fm->geom_contype[gid] = active ? 4 : 0;
            fm->geom_conaffinity[gid] = active ? 1 : 0;
            fm->jnt_range[2 * jid + 0] = 0.0;
            fm->jnt_range[2 * jid + 1] = active ? vehicle.gear_max_leg_stroke_m : 1e-6;
            const double k_m_i = (vehicle.use_v60_core_physics && leg_collet_latched[i])
                                     ? (1.0 + (gear_lockout_stiffness_mult - 1.0) * leg_lockout_blend[i])
                                     : k_mult;
            const double c_m_i = (vehicle.use_v60_core_physics && leg_collet_latched[i])
                                     ? (1.0 + (gear_lockout_damping_mult - 1.0) * leg_lockout_blend[i])
                                     : c_mult;
            fm->jnt_stiffness[jid] =
                active ? (vehicle.gear_per_leg_stiffness_n_m * leg_stiffness_scale_4[i] * k_m_i)
                       : 0.0;
            const double mr_m_i = use_v100_mr_gear ? mr_damp_mult_4[i] : 1.0;
            fm->dof_damping[dof_adr] =
                active ? (vehicle.gear_per_leg_damping_n_s_m * c_m_i * mr_m_i) : 0.0;
            if (active && vehicle.use_v60_core_physics && leg_collet_latched[i]) {
                fm->qpos_spring[leg_qpos_adrs[i]] =
                    leg_latch_stroke_m[i] -
                    (leg_latch_stroke_m[i] - leg_latch_q0_m[i]) / std::max(k_m_i, 1.0);
            } else if (active && use_crush_core_gear) {
                fm->qpos_spring[leg_qpos_adrs[i]] = leg_plastic_crush_m[i];
            }

            const double dz = lz - cg_tot;
            child_mass += kFootBodyMassKg;
            child_z_mom += kFootBodyMassKg * lz;
            child_ixx += kFootBodyInertiaKgM2 + kFootBodyMassKg * (ly * ly + dz * dz);
            child_iyy += kFootBodyInertiaKgM2 + kFootBodyMassKg * (lx * lx + dz * dz);
            child_izz += kFootBodyInertiaKgM2 + kFootBodyMassKg * (lx * lx + ly * ly);
        }

        for (int i = 0; i < 4; ++i) {
            const double fx = abi::kFinUnitDirs[i][0] * vehicle.body_radius_m;
            const double fy = abi::kFinUnitDirs[i][1] * vehicle.body_radius_m;
            const double fz = vehicle.fin_station_m;
            const double dz = fz - cg_tot;
            child_mass += kFinBodyMassKg;
            child_z_mom += kFinBodyMassKg * fz;
            child_ixx += kFinBodyInertiaKgM2 + kFinBodyMassKg * (fy * fy + dz * dz);
            child_iyy += kFinBodyInertiaKgM2 + kFinBodyMassKg * (fx * fx + dz * dz);
            child_izz += kFinBodyInertiaKgM2 + kFinBodyMassKg * (fx * fx + fy * fy);
        }

        const double m_booster = mp.total_mass_kg - child_mass;
        const double cg_booster = (mp.total_mass_kg * cg_tot - child_z_mom) / m_booster;
        const double dz_b = cg_booster - cg_tot;
        const double ixx_b = mp.inertia_diag_kg_m2[0] - child_ixx - m_booster * dz_b * dz_b;
        const double iyy_b = mp.inertia_diag_kg_m2[1] - child_iyy - m_booster * dz_b * dz_b;
        const double izz_b = mp.inertia_diag_kg_m2[2] - child_izz;

        fm->body_mass[fbid] = m_booster;
        fm->body_ipos[3 * fbid + 0] = 0.0;
        fm->body_ipos[3 * fbid + 1] = 0.0;
        fm->body_ipos[3 * fbid + 2] = cg_booster;
        fm->body_inertia[3 * fbid + 0] = ixx_b;
        fm->body_inertia[3 * fbid + 1] = iyy_b;
        fm->body_inertia[3 * fbid + 2] = izz_b;
        if (upper_vis_gid >= 0) {
            fm->geom_rgba[4 * upper_vis_gid + 3] = is_upper_attached ? 0.85f : 0.0f;
        }
        api_->mj_setConst(fm, fcd);
    }

    /// v8.2 T2.1A: Toggle between full contact mjModel and 6-DOF free-flight mjModel.
    inline void set_freeflight_mode(bool enable) noexcept {
        if (!ff_m || !ff_d || !ff_const_d || !full_m || !full_d || enable == using_ff) {
            return;
        }
        if (enable) {
            const mjtNum* src_qp = full_d->qpos + full_booster_qpos_adr;
            const mjtNum* src_qv = full_d->qvel + full_booster_dof_adr;
            for (int i = 0; i < 7; ++i) ff_d->qpos[i] = src_qp[i];
            for (int i = 0; i < 6; ++i) ff_d->qvel[i] = src_qv[i];
            ff_d->time = full_d->time;
            ff_m->body_mass[ff_booster_bid] = current_mp.total_mass_kg;
            ff_m->body_ipos[3 * ff_booster_bid + 0] = 0.0;
            ff_m->body_ipos[3 * ff_booster_bid + 1] = 0.0;
            ff_m->body_ipos[3 * ff_booster_bid + 2] = current_mp.cg_station_m;
            ff_m->body_inertia[3 * ff_booster_bid + 0] = current_mp.inertia_diag_kg_m2[0];
            ff_m->body_inertia[3 * ff_booster_bid + 1] = current_mp.inertia_diag_kg_m2[1];
            ff_m->body_inertia[3 * ff_booster_bid + 2] = current_mp.inertia_diag_kg_m2[2];
            api_->mj_setConst(ff_m, ff_const_d);
            api_->mj_forward(ff_m, ff_d);
            m = ff_m;
            d = ff_d;
            const_d = ff_const_d;
            booster_bid = ff_booster_bid;
            booster_qpos_adr = 0;
            booster_dof_adr = 0;
            using_ff = true;
        } else {
            mjtNum* dst_qp = full_d->qpos + full_booster_qpos_adr;
            mjtNum* dst_qv = full_d->qvel + full_booster_dof_adr;
            for (int i = 0; i < 7; ++i) dst_qp[i] = ff_d->qpos[i];
            for (int i = 0; i < 6; ++i) dst_qv[i] = ff_d->qvel[i];
            full_d->time = ff_d->time;
            for (int i = 0; i < 4; ++i) {
                full_d->qpos[leg_qpos_adrs[i]] = 0.0;
                full_d->qvel[leg_dof_adrs[i]] = 0.0;
            }
            m = full_m;
            d = full_d;
            const_d = full_const_d;
            booster_bid = full_booster_bid;
            booster_qpos_adr = full_booster_qpos_adr;
            booster_dof_adr = full_booster_dof_adr;
            using_ff = false;
            apply_mass_props_to_full_model(current_mp, gear_extension, upper_attached, struts_active);
            api_->mj_forward(full_m, full_d);
        }
    }

    void set_pose_from_com(
        const Vec3& p_com,
        const Vec3& v_com,
        const Vec4& quat_wxyz,
        const Vec3& omega_b,
        const Vec4& fin_deflections_rad = {0.0, 0.0, 0.0, 0.0}
    ) noexcept {
        const Vec4 q = coords::normalize_quat_wxyz(quat_wxyz, true);
        const Mat3 r_wb = coords::quat_to_rotmat(q);
        const double cg_m = current_mp.cg_station_m;
        const Vec3 p_base = coords::com_to_base_pos_enu(p_com, q, cg_m);
        const Vec3 om_x_cg = cross3(omega_b, Vec3{0.0, 0.0, cg_m});
        const Vec3 v_base = v_com - mat3_vec(r_wb, om_x_cg);

        mjtNum* qp = d->qpos + booster_qpos_adr;
        mjtNum* qv = d->qvel + booster_dof_adr;
        qp[0] = p_base[0];
        qp[1] = p_base[1];
        qp[2] = p_base[2];
        qp[3] = q[0];
        qp[4] = q[1];
        qp[5] = q[2];
        qp[6] = q[3];
        qv[0] = v_base[0];
        qv[1] = v_base[1];
        qv[2] = v_base[2];
        qv[3] = omega_b[0];
        qv[4] = omega_b[1];
        qv[5] = omega_b[2];

        if (!using_ff) {
            for (int i = 0; i < 4; ++i) {
                d->qpos[fin_qpos_adrs[i]] = fin_deflections_rad[i];
                d->qvel[fin_dof_adrs[i]] = 0.0;
                d->qpos[leg_qpos_adrs[i]] = 0.0;
                d->qvel[leg_dof_adrs[i]] = 0.0;
            }
        }
        api_->mj_forward(m, d);
    }

    [[nodiscard]] ContactSampleCpp sample_contact() const noexcept {
        ContactSampleCpp out{};
        if (using_ff) return out;
        const int ncon = d->ncon;
        if (ncon == 0) {
            for (int i = 0; i < 4; ++i) {
                const double s = d->qpos[leg_qpos_adrs[i]];
                out.leg_stroke_m[i] = s > 0.0 ? s : 0.0;
            }
            return out;
        }

        const auto& api = *api_;
        Vec3 p_com{}, v_com{}, om_b{};
        Vec4 q{};
        get_com_state(p_com, v_com, q, om_b);

        Vec3 net_f_w{0.0, 0.0, 0.0};
        Vec3 net_t_w{0.0, 0.0, 0.0};
        mjtNum wrench[6]{};

        for (int c_idx = 0; c_idx < ncon; ++c_idx) {
            const mjContact& con = d->contact[c_idx];
            const int g1 = con.geom1;
            const int g2 = con.geom2;
            const bool g1_ground = (g1 == ground_gid || (sloped_pad_gid >= 0 && g1 == sloped_pad_gid) ||
                                    is_collar_gid(g1) || (asds_gid >= 0 && g1 == asds_gid));
            const bool g2_ground = (g2 == ground_gid || (sloped_pad_gid >= 0 && g2 == sloped_pad_gid) ||
                                    is_collar_gid(g2) || (asds_gid >= 0 && g2 == asds_gid));
            int surf_gid = -1;
            int other = -1;
            double sign = 1.0;
            if (g1_ground) {
                surf_gid = g1;
                other = g2;
                sign = 1.0;
            } else if (g2_ground) {
                surf_gid = g2;
                other = g1;
                sign = -1.0;
            } else {
                continue;
            }

            if (other == hull_gid_0 || other == hull_gid_1) {
                out.body_ground_collision = true;
            }
            if (asds_gid >= 0 && surf_gid == asds_gid) {
                out.asds_deck_contact = true;
            } else if (asds_enabled && surf_gid == ground_gid) {
                out.ocean_ground_contact = true;
            }

            api.mj_contactForce(m, d, c_idx, wrench);
            // c_frame is row-major 3x3: f_world = sign * (c_frame^T * wrench[0:3])
            const mjtNum* cf = con.frame;
            const Vec3 f_w{
                sign * (cf[0] * wrench[0] + cf[3] * wrench[1] + cf[6] * wrench[2]),
                sign * (cf[1] * wrench[0] + cf[4] * wrench[1] + cf[7] * wrench[2]),
                sign * (cf[2] * wrench[0] + cf[5] * wrench[1] + cf[8] * wrench[2]),
            };
            net_f_w = net_f_w + f_w;
            const Vec3 arm{con.pos[0] - p_com[0], con.pos[1] - p_com[1], con.pos[2] - p_com[2]};
            net_t_w = net_t_w + cross3(arm, f_w);

            for (int li = 0; li < 4; ++li) {
                if (other == leg_gids[li]) {
                    const double fn = wrench[0] > 0.0 ? wrench[0] : 0.0;
                    out.leg_normal_n[li] += fn;
                    if (fn > 1.0 || con.dist <= 1e-4) {
                        out.leg_in_contact[li] = true;
                    }
                    break;
                }
            }
        }

        for (int i = 0; i < 4; ++i) {
            const double s = d->qpos[leg_qpos_adrs[i]];
            out.leg_stroke_m[i] = s > 0.0 ? s : 0.0;
        }
        out.any_contact = out.leg_in_contact[0] || out.leg_in_contact[1] ||
                          out.leg_in_contact[2] || out.leg_in_contact[3] ||
                          out.body_ground_collision;
        const Mat3 r_wb = coords::quat_to_rotmat(q);
        out.force_world_n = net_f_w;
        out.torque_body_nm = mat3_t_vec(r_wb, net_t_w);
        const double mass = std::max(current_mp.total_mass_kg, 1.0);
        out.contact_load_g = out.any_contact ? (norm3(net_f_w) / (mass * kG0)) : 0.0;
        return out;
    }

    inline void step_physics(
        double dt_s,
        const Vec3& force_world_n,
        const Vec3& torque_world_nm,
        bool has_explicit_gravity,
        double gravity_m_s2,
        const Vec3& p_com_enu_m
    ) noexcept {
        m->opt.timestep = dt_s;
        const double g_mag = has_explicit_gravity
                                 ? gravity_m_s2
                                 : earth::fast_gravity(p_com_enu_m[2]);
        m->opt.gravity[0] = 0.0;
        m->opt.gravity[1] = 0.0;
        m->opt.gravity[2] = -g_mag;

        std::memset(d->xfrc_applied, 0, static_cast<std::size_t>(m->nbody) * 6 * sizeof(mjtNum));
        const double fx = force_world_n[0];
        const double fy = force_world_n[1];
        const double fz = force_world_n[2];
        const double dx = p_com_enu_m[0] - d->xipos[3 * booster_bid + 0];
        const double dy = p_com_enu_m[1] - d->xipos[3 * booster_bid + 1];
        const double dz = p_com_enu_m[2] - d->xipos[3 * booster_bid + 2];
        mjtNum* xfrc = d->xfrc_applied + 6 * booster_bid;
        xfrc[0] = fx;
        xfrc[1] = fy;
        xfrc[2] = fz;
        xfrc[3] = torque_world_nm[0] + (dy * fz - dz * fy);
        xfrc[4] = torque_world_nm[1] + (dz * fx - dx * fz);
        xfrc[5] = torque_world_nm[2] + (dx * fy - dy * fx);

        if ((!using_ff) && asds_enabled && asds_bid >= 0 && asds_qpos_adr >= 0 && asds_dof_adr >= 0) {
            mjtNum* aqp = d->qpos + asds_qpos_adr;
            mjtNum* aqv = d->qvel + asds_dof_adr;
            aqp[0] = asds_pos_enu[0];
            aqp[1] = asds_pos_enu[1];
            aqp[2] = asds_pos_enu[2];
            aqp[3] = asds_quat_wxyz[0];
            aqp[4] = asds_quat_wxyz[1];
            aqp[5] = asds_quat_wxyz[2];
            aqp[6] = asds_quat_wxyz[3];
            const Vec3 om_b = mat3_t_vec(asds_rot_wb, asds_omega_world);
            const Vec3 al_b = mat3_t_vec(asds_rot_wb, asds_alpha_world);
            aqv[0] = asds_vel_enu[0];
            aqv[1] = asds_vel_enu[1];
            aqv[2] = asds_vel_enu[2];
            aqv[3] = om_b[0];
            aqv[4] = om_b[1];
            aqv[5] = om_b[2];
            mjtNum* axfrc = d->xfrc_applied + 6 * asds_bid;
            axfrc[0] = kAsdsBargeMassKg * asds_accel_enu[0];
            axfrc[1] = kAsdsBargeMassKg * asds_accel_enu[1];
            axfrc[2] = kAsdsBargeMassKg * (asds_accel_enu[2] + g_mag);
            const Vec3 i_om{
                kAsdsBargeInertiaDiag[0] * om_b[0],
                kAsdsBargeInertiaDiag[1] * om_b[1],
                kAsdsBargeInertiaDiag[2] * om_b[2],
            };
            const Vec3 tau_b_barge{
                kAsdsBargeInertiaDiag[0] * al_b[0] + (om_b[1] * i_om[2] - om_b[2] * i_om[1]),
                kAsdsBargeInertiaDiag[1] * al_b[1] + (om_b[2] * i_om[0] - om_b[0] * i_om[2]),
                kAsdsBargeInertiaDiag[2] * al_b[2] + (om_b[0] * i_om[1] - om_b[1] * i_om[0]),
            };
            const Vec3 tau_w_barge = mat3_vec(asds_rot_wb, tau_b_barge);
            axfrc[3] = tau_w_barge[0];
            axfrc[4] = tau_w_barge[1];
            axfrc[5] = tau_w_barge[2];
        }

        api_->mj_step(m, d);
        lock_stowed_legs();
    }

    /// v6.0.0 L15.2 / L15.3: Step MuJoCo RK4 with state-dependent wrenches evaluated at k1..k4.
    inline void step_physics_rk4_passive(
        double dt_s,
        PassiveRk4EvalContextCpp& ctx,
        bool has_explicit_gravity,
        double gravity_m_s2,
        const Vec3& p_com_enu_m
    ) noexcept {
        m->opt.timestep = dt_s;
        const double g_mag = has_explicit_gravity
                                 ? gravity_m_s2
                                 : earth::fast_gravity(p_com_enu_m[2]);
        m->opt.gravity[0] = 0.0;
        m->opt.gravity[1] = 0.0;
        m->opt.gravity[2] = -g_mag;

        std::memset(d->xfrc_applied, 0, static_cast<std::size_t>(m->nbody) * 6 * sizeof(mjtNum));
        if ((!using_ff) && asds_enabled && asds_bid >= 0 && asds_qpos_adr >= 0 && asds_dof_adr >= 0) {
            mjtNum* aqp = d->qpos + asds_qpos_adr;
            mjtNum* aqv = d->qvel + asds_dof_adr;
            aqp[0] = asds_pos_enu[0];
            aqp[1] = asds_pos_enu[1];
            aqp[2] = asds_pos_enu[2];
            aqp[3] = asds_quat_wxyz[0];
            aqp[4] = asds_quat_wxyz[1];
            aqp[5] = asds_quat_wxyz[2];
            aqp[6] = asds_quat_wxyz[3];
            const Vec3 om_b = mat3_t_vec(asds_rot_wb, asds_omega_world);
            const Vec3 al_b = mat3_t_vec(asds_rot_wb, asds_alpha_world);
            aqv[0] = asds_vel_enu[0];
            aqv[1] = asds_vel_enu[1];
            aqv[2] = asds_vel_enu[2];
            aqv[3] = om_b[0];
            aqv[4] = om_b[1];
            aqv[5] = om_b[2];
            mjtNum* axfrc = d->xfrc_applied + 6 * asds_bid;
            axfrc[0] = kAsdsBargeMassKg * asds_accel_enu[0];
            axfrc[1] = kAsdsBargeMassKg * asds_accel_enu[1];
            axfrc[2] = kAsdsBargeMassKg * (asds_accel_enu[2] + g_mag);
            const Vec3 i_om{
                kAsdsBargeInertiaDiag[0] * om_b[0],
                kAsdsBargeInertiaDiag[1] * om_b[1],
                kAsdsBargeInertiaDiag[2] * om_b[2],
            };
            const Vec3 tau_b_barge{
                kAsdsBargeInertiaDiag[0] * al_b[0] + (om_b[1] * i_om[2] - om_b[2] * i_om[1]),
                kAsdsBargeInertiaDiag[1] * al_b[1] + (om_b[2] * i_om[0] - om_b[0] * i_om[2]),
                kAsdsBargeInertiaDiag[2] * al_b[2] + (om_b[0] * i_om[1] - om_b[1] * i_om[0]),
            };
            const Vec3 tau_w_barge = mat3_vec(asds_rot_wb, tau_b_barge);
            axfrc[3] = tau_w_barge[0];
            axfrc[4] = tau_w_barge[1];
            axfrc[5] = tau_w_barge[2];
        }

        ctx.body = this;
        ctx.mj_time0_s = d->time;
        ctx.g_step_ref = g_mag;
        ctx.eval_count = 0;
        const mjfGeneric prev_cb = *(api_->mjcb_passive_ptr);
        PassiveRk4EvalContextCpp* prev_ctx = g_passive_rk4_ctx;
        g_passive_rk4_ctx = &ctx;
        *(api_->mjcb_passive_ptr) = &dm100_mjcb_passive_trampoline;
        api_->mj_step(m, d);
        *(api_->mjcb_passive_ptr) = prev_cb;
        g_passive_rk4_ctx = prev_ctx;
        lock_stowed_legs();
    }

    inline void step_block2_gear_mechanics(bool has_touchdown, double t_since_td_s) noexcept {
        if (!struts_active) {
            return;
        }
        if (vehicle.use_v60_core_physics) {
            // L5.2 / B22: Bilinear elastic-plastic honeycomb crush-core, 4x asymmetric
            // oleo-pneumatic rebound damper (implicitly integrated via dof_damping), and
            // per-leg bumpless collet latching (zero 2.8x upward force jump).
            const double y_m = gear_crush_yield_m;
            const double p_max = gear_crush_max_plastic_m;
            double max_blend = 0.0;
            for (int i = 0; i < 4; ++i) {
                const double s_i = d->qpos[leg_qpos_adrs[i]];
                const double sd_i = d->qvel[leg_dof_adrs[i]];
                if (use_crush_core_gear && (!leg_collet_latched[i])) {
                    if (sd_i > 0.0 && (s_i - leg_plastic_crush_m[i]) > y_m) {
                        const double new_p = std::min(s_i - y_m, p_max);
                        if (new_p > leg_plastic_crush_m[i]) {
                            leg_plastic_crush_m[i] = new_p;
                        }
                    }
                    m->qpos_spring[leg_qpos_adrs[i]] = leg_plastic_crush_m[i];
                }
                if (use_hydraulic_lockout && has_touchdown && t_since_td_s >= gear_lockout_delay_s) {
                    if ((!leg_collet_latched[i]) && s_i > 0.02 && sd_i <= 0.05) {
                        leg_collet_latched[i] = true;
                        leg_latch_time_s[i] = t_since_td_s;
                        leg_latch_stroke_m[i] = s_i;
                        leg_latch_q0_m[i] = use_crush_core_gear ? leg_plastic_crush_m[i] : 0.0;
                    }
                    if (leg_collet_latched[i]) {
                        const double u =
                            clamp_val((t_since_td_s - leg_latch_time_s[i]) / 0.40, 0.0, 1.0);
                        leg_lockout_blend[i] = u * u * (3.0 - 2.0 * u);
                    }
                } else if (!has_touchdown) {
                    leg_collet_latched[i] = false;
                    leg_lockout_blend[i] = 0.0;
                    mr_damp_mult_4[i] = 0.85;
                }
                const double b_i = leg_lockout_blend[i];
                if (b_i > max_blend) max_blend = b_i;
                const double k_mult_i = 1.0 + (gear_lockout_stiffness_mult - 1.0) * b_i;
                const double c_mult_i = 1.0 + (gear_lockout_damping_mult - 1.0) * b_i;
                m->jnt_stiffness[leg_jids[i]] =
                    vehicle.gear_per_leg_stiffness_n_m * leg_stiffness_scale_4[i] * k_mult_i;
                if (leg_collet_latched[i]) {
                    // Exact bumpless collet transfer: k_new*(s_latch - q_new) == k_old*(s_latch - q0)
                    m->qpos_spring[leg_qpos_adrs[i]] =
                        leg_latch_stroke_m[i] -
                        (leg_latch_stroke_m[i] - leg_latch_q0_m[i]) / std::max(k_mult_i, 1.0);
                }
                if (use_v100_mr_gear) {
                    // v10.0 SOTA Phase 5e (Loop 25): Parallel Mechanical Check-Valve + Pre-Latch
                    // Soft-Impact Skyhook MR Gear.
                    // 1) Mechanical rebound check-valve (sd_i < 0) acts instantaneously (4.0..6.0x)
                    //    with ZERO carryover into compression MR coil state (eliminates post-latch
                    //    15x leg-freeze standing_unstable on SS4 waves!).
                    // 2) 15 ms MR coil modulates ONLY compression (sd_i >= 0) in [0.85, 1.65]x:
                    //    - Primary impact (t < 0.15 s || sd_i > 0.30): plush 0.85..1.08x lowers G.
                    //    - Pre-latch rocking (b_i < 0.95): deck-relative Skyhook up to 1.65x.
                    //    - Post-latch (b_i -> 1.0): smoothly blends to exact 1.0x passive oleo.
                    const double oleo_comp_i = 1.0 + std::min(0.80, 0.35 * std::max(0.0, sd_i));
                    double c_tgt_i = oleo_comp_i;
                    if ((!has_touchdown) || s_i <= 0.005) {
                        mr_damp_mult_4[i] = 0.85;
                        c_tgt_i = 0.85;
                    } else if (t_since_td_s < 0.15 || sd_i > 0.30) {
                        c_tgt_i = clamp_val(0.85 + 0.18 * std::max(0.0, sd_i), 0.85, 1.08);
                    } else if (b_i < 0.95 && sd_i >= 0.005) {
                        Vec3 om_rel_b{
                            d->qvel[booster_dof_adr + 3],
                            d->qvel[booster_dof_adr + 4],
                            d->qvel[booster_dof_adr + 5],
                        };
                        if (asds_enabled) {
                            const Vec4 q_b_cur{
                                d->qpos[booster_qpos_adr + 3],
                                d->qpos[booster_qpos_adr + 4],
                                d->qpos[booster_qpos_adr + 5],
                                d->qpos[booster_qpos_adr + 6],
                            };
                            const Mat3 r_wb_cur = coords::quat_to_rotmat(q_b_cur);
                            const Vec3 om_dk_b = mat3_t_vec(r_wb_cur, asds_omega_world);
                            om_rel_b[0] -= om_dk_b[0];
                            om_rel_b[1] -= om_dk_b[1];
                        }
                        const double span_mr = vehicle.gear_half_span_m;
                        const double lx_i = abi::kLegUnitDirs[i][0] * span_mr;
                        const double ly_i = abi::kLegUnitDirs[i][1] * span_mr;
                        const double v_rock_comp = lx_i * om_rel_b[1] - ly_i * om_rel_b[0];
                        if (v_rock_comp > 0.020) {
                            c_tgt_i =
                                oleo_comp_i + (1.0 - b_i) * std::min(0.65, 1.8 * v_rock_comp);
                        }
                    } else if ((!asds_enabled) && b_i > 0.05 && sd_i >= 0.0) {
                        // v10.1: Stationary RTLS pad post-latch MR rocking damping (2.35x)
                        // suppresses wind-gust rocking without touching ASDS or touchdown G.
                        c_tgt_i = oleo_comp_i + 1.35 * b_i;
                    }
                    const double dt_mr = std::max(m->opt.timestep, 1e-4);
                    const double a_mr = 1.0 - std::exp(-dt_mr / 0.015);
                    const double mr_hi_i = ((!asds_enabled) && b_i > 0.05) ? 2.50 : 1.80;
                    mr_damp_mult_4[i] = clamp_val(
                        mr_damp_mult_4[i] + a_mr * (c_tgt_i - mr_damp_mult_4[i]), 0.85, mr_hi_i
                    );
                    const double eff_mr_fac =
                        (sd_i >= 0.0)
                            ? mr_damp_mult_4[i]
                            : (4.0 + std::min(2.00, 0.70 * (-sd_i)));
                    m->dof_damping[leg_dof_adrs[i]] =
                        vehicle.gear_per_leg_damping_n_s_m * c_mult_i * eff_mr_fac;
                } else {
                    // Asymmetric oleo-pneumatic damping: smooth quadratic compression + 4x rebound check-valve
                    const double oleo_fac =
                        (sd_i >= 0.0)
                            ? (1.0 + std::min(0.80, 0.35 * sd_i))
                            : (4.0 + std::min(2.00, 0.70 * (-sd_i)));
                    m->dof_damping[leg_dof_adrs[i]] =
                        vehicle.gear_per_leg_damping_n_s_m * c_mult_i * oleo_fac;
                }
            }
            lockout_blend = max_blend;
            return;
        }
        if (!use_crush_core_gear && !use_hydraulic_lockout) {
            return;
        }
        if (use_crush_core_gear) {
            const double y_m = gear_crush_yield_m;
            const double p_max = gear_crush_max_plastic_m;
            for (int i = 0; i < 4; ++i) {
                const double s_i = d->qpos[leg_qpos_adrs[i]];
                const double sd_i = d->qvel[leg_dof_adrs[i]];
                if (sd_i > 0.0 && (s_i - leg_plastic_crush_m[i]) > y_m) {
                    const double new_p = std::min(s_i - y_m, p_max);
                    if (new_p > leg_plastic_crush_m[i]) {
                        leg_plastic_crush_m[i] = new_p;
                    }
                }
                m->qpos_spring[leg_qpos_adrs[i]] = leg_plastic_crush_m[i];
            }
        }
        if (use_hydraulic_lockout) {
            if (has_touchdown && t_since_td_s >= gear_lockout_delay_s) {
                const double u = clamp_val((t_since_td_s - gear_lockout_delay_s) / 0.40, 0.0, 1.0);
                lockout_blend = u * u * (3.0 - 2.0 * u);
            } else {
                lockout_blend = 0.0;
            }
            const double k_mult = 1.0 + (gear_lockout_stiffness_mult - 1.0) * lockout_blend;
            const double c_mult = 1.0 + (gear_lockout_damping_mult - 1.0) * lockout_blend;
            for (int i = 0; i < 4; ++i) {
                m->jnt_stiffness[leg_jids[i]] =
                    vehicle.gear_per_leg_stiffness_n_m * leg_stiffness_scale_4[i] * k_mult;
                m->dof_damping[leg_dof_adrs[i]] = vehicle.gear_per_leg_damping_n_s_m * c_mult;
            }
        }
    }

    /// L13.4: Live Stribeck wet-deck sliding friction update on ASDS deck geom (zero-heap).
    inline void set_asds_friction_mu(double mu_slide) noexcept {
        mjModel* fm = full_m ? full_m : m;
        if (!fm || asds_gid < 0 || asds_gid >= fm->ngeom) return;
        fm->geom_friction[3 * asds_gid + 0] = clamp_val(mu_slide, 0.15, 0.95);
    }

    /// v8.2 T1.4: Toggle MuJoCo collision detection (0-ULP bit-exact when z > 100 m).
    inline void set_contact_enabled(bool enabled) noexcept {
        mjModel* fm = full_m ? full_m : m;
        if (!fm) return;
        if (enabled) {
            fm->opt.disableflags &= ~mjDSBL_CONTACT;
        } else {
            fm->opt.disableflags |= mjDSBL_CONTACT;
        }
    }

    /// L15.4: Contact-zone A-stability guard (`implicitfast` integrator + `solref[0] >= 2*dt`).
    inline void set_contact_solver_guard(bool enable_implicitfast, double dt_s) noexcept {
        mjModel* fm = full_m ? full_m : m;
        if (!fm) return;
        fm->opt.integrator = enable_implicitfast ? mjINT_IMPLICITFAST : mjINT_RK4;
        if (enable_implicitfast && dt_s > 0.0) {
            const double min_tc = 2.0 * dt_s;
            auto clamp_geom_sr = [&](int gid) noexcept {
                if (gid >= 0 && gid < fm->ngeom) {
                    if (fm->geom_solref[2 * gid] < min_tc) {
                        fm->geom_solref[2 * gid] = min_tc;
                    }
                }
            };
            clamp_geom_sr(ground_gid);
            clamp_geom_sr(sloped_pad_gid);
            for (int i = 0; i < sloped_pad_collar_count; ++i) {
                clamp_geom_sr(sloped_pad_collar_gids[static_cast<std::size_t>(i)]);
            }
            clamp_geom_sr(asds_gid);
            for (int i = 0; i < 4; ++i) clamp_geom_sr(leg_gids[static_cast<std::size_t>(i)]);
        }
    }
};

inline void dm100_mjcb_passive_trampoline(const mjModel* m, mjData* d) noexcept {
    PassiveRk4EvalContextCpp* ctx = g_passive_rk4_ctx;
    if (!ctx || !ctx->body || ctx->body->m != m || ctx->body->d != d) {
        return;
    }
    const MuJoCoBodyBridge& b = *ctx->body;
    const int da = b.booster_dof_adr;
    if (ctx->has_k1_cache && ctx->eval_count == 0 && d->time == ctx->mj_time0_s) {
        for (int i = 0; i < 6; ++i) {
            d->qfrc_passive[da + i] += ctx->k1_qfrc_passive[static_cast<std::size_t>(i)];
        }
        ++ctx->eval_count;
        return;
    }
    const int qa = b.booster_qpos_adr;
    const double cg_m = b.current_mp.cg_station_m;
    const double tot_m = (ctx->total_mass_kg > 0.0) ? ctx->total_mass_kg : b.current_mp.total_mass_kg;

    const mjtNum* qp = d->qpos + qa;
    const mjtNum* qv = d->qvel + da;
    const Vec3 p_base{qp[0], qp[1], qp[2]};
    const Vec4 q_raw{qp[3], qp[4], qp[5], qp[6]};
    const Vec3 v_base{qv[0], qv[1], qv[2]};
    const Vec3 om_b{qv[3], qv[4], qv[5]};
    const auto cs = coords::com_state_from_base(p_base, q_raw, v_base, om_b, cg_m);
    const Mat3 r_wb = coords::quat_to_rotmat(cs.q_canon);
    const double t_stage = ctx->t0_s + (d->time - ctx->mj_time0_s);

    const auto ft_s = forces::compute_forces_and_torques_3d_precomp(
        ctx->atmo_lut->at(cs.p_com[2]),
        ctx->wind_lut->at(cs.p_com[2], t_stage),
        r_wb,
        cs.v_com,
        om_b,
        cg_m,
        ctx->throttle_actual,
        ctx->gimbal_rad,
        ctx->rcs_torque_body_nm,
        ctx->fin_deflection_rad,
        ctx->fin_extension,
        *ctx->force_params,
        ctx->upper_attached,
        ctx->thrust_scale,
        ctx->drag_scale,
        ctx->delivered_ratio_eff,
        ctx->b_off,
        ctx->srp_drag_mult,
        ctx->cp_shift_total,
        ctx->extra_wind,
        ctx->active_engines
    );

    Vec3 f_w = ft_s.force_world_n + ctx->fixed_force_world_n;
    if (ctx->rho_ratio_ge < 1.0 - 1e-9) {
        f_w = f_w + ft_s.aero_force_world_n * (ctx->rho_ratio_ge - 1.0);
    }

    Vec3 a_cor_s{};
    double g_live = ctx->g_step_ref;
    if (ctx->use_v70_global_env) {
        const auto lv_s = earth::wgs84_local_vertical_j2_j4_and_transport(
            cs.p_com, cs.v_com, ctx->latitude_deg, ctx->launch_longitude_deg,
            ctx->coriolis_enabled, ctx->planar_coriolis_only, ctx->launch_r_m0
        );
        a_cor_s = lv_s.transport_coriolis_enu_m_s2;
        g_live = lv_s.gravity_down_m_s2;
    } else if (ctx->earth_wgs84_j2) {
        a_cor_s = earth::wgs84_coriolis_and_transport_enu(
            cs.p_com[2], cs.v_com, ctx->latitude_deg, ctx->coriolis_enabled,
            ctx->planar_coriolis_only
        );
        g_live = earth::wgs84_normal_gravity(ctx->latitude_deg, cs.p_com[2]);
    } else {
        a_cor_s = forces::compute_coriolis_and_centrifugal_3d(
            cs.p_com[2], cs.v_com, ctx->latitude_deg, ctx->coriolis_enabled,
            ctx->planar_coriolis_only
        );
        g_live = earth::fast_gravity(cs.p_com[2]);
    }
    f_w[0] += a_cor_s[0] * tot_m;
    f_w[1] += a_cor_s[1] * tot_m;
    f_w[2] += (a_cor_s[2] + (ctx->g_step_ref - g_live)) * tot_m;

    // L15.3: Reynolds-transport variable-mass rotational jet damping at live omega_b
    const Vec3 tau_jet_b{
        -ctx->jet_damp_coeff * om_b[0],
        -ctx->jet_damp_coeff * om_b[1],
        0.0,
    };
    const Vec3 tau_b = ft_s.torque_body_nm + ctx->fixed_torque_body_nm + tau_jet_b;

    // Exact virtual-work map of COM wrench (f_w, tau_b) to freejoint base DOFs qfrc_passive[da..da+5]
    const Vec3 f_b = mat3_t_vec(r_wb, f_w);
    d->qfrc_passive[da + 0] += f_w[0];
    d->qfrc_passive[da + 1] += f_w[1];
    d->qfrc_passive[da + 2] += f_w[2];
    d->qfrc_passive[da + 3] += tau_b[0] - cg_m * f_b[1];
    d->qfrc_passive[da + 4] += tau_b[1] + cg_m * f_b[0];
    d->qfrc_passive[da + 5] += tau_b[2];
    ++ctx->eval_count;
}

}  // namespace dm100::plant
