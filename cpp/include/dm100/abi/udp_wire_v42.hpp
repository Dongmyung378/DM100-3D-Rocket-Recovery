#pragma once

/// DM100 3D v4.2.0 Fixed-Size Little-Endian Binary UDP SIL Wire Protocol (`DM42`).
///
/// Architectural invariants:
///   - ZERO `pickle`, ZERO dynamic heap serialization, ZERO Python/MuJoCo dependencies.
///   - Explicit IEEE-754 little-endian fixed-layout binary framing with IEEE 802.3 CRC32.
///   - Exact byte-for-byte mirror of `src/dm100_3d/sil_bridge.py` struct codecs.

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dm100/abi/wire_types.hpp"

namespace dm100::abi {

inline constexpr std::array<char, 4> kUdpWireMagic{'D', 'M', '4', '2'};
inline constexpr std::array<char, 4> kUdpWireMagicV43{'D', 'M', '4', '3'};
inline constexpr std::size_t kUdpHeaderSize = 20;
inline constexpr std::size_t kUdpMaxWindKnots = 8;

enum class UdpMsgType : std::uint16_t {
    InitReq = 1,
    InitAck = 2,
    StepReq = 3,
    StepAck = 4,
    ShutdownReq = 5,
    ShutdownAck = 6,
    HeartbeatReq = 7,
    HeartbeatAck = 8,
    ErrAck = 99,
};

enum class UdpErrCode : std::uint32_t {
    Ok = 0,
    Truncated = 1,
    BadMagic = 2,
    BadLength = 3,
    BadCrc = 4,
    OutOfOrderSeq = 5,
    NotInitialized = 6,
    UnknownMsg = 7,
    NonFiniteFloat = 8,
    AbiMismatch = 9,
};

/// Standard IEEE 802.3 CRC32 (DM42 legacy, matches Python `zlib.crc32(data) & 0xFFFFFFFF`).
[[nodiscard]] inline std::uint32_t udp_crc32(const std::uint8_t* data, std::size_t len) noexcept {
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= static_cast<std::uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const std::uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

/// L14.4: Castagnoli CRC32C (0x82F63B78) over header bytes [0..15] + full payload (DM43).
[[nodiscard]] inline std::uint32_t udp_crc32c_update(
    std::uint32_t crc, const std::uint8_t* data, std::size_t len
) noexcept {
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= static_cast<std::uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const std::uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return crc;
}

[[nodiscard]] inline std::uint32_t udp_crc32c_frame_v43(
    const std::uint8_t* hdr16, const std::uint8_t* payload, std::size_t payload_len
) noexcept {
    std::uint32_t crc = 0xFFFFFFFFu;
    crc = udp_crc32c_update(crc, hdr16, 16);
    if (payload_len > 0 && payload != nullptr) {
        crc = udp_crc32c_update(crc, payload, payload_len);
    }
    return ~crc;
}

/// L14.4: Explicit endian-independent little-endian codecs (portable to big-endian LEON3/RAD750).
[[nodiscard]] inline std::uint16_t read_le_u16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8)
    );
}
[[nodiscard]] inline std::uint32_t read_le_u32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}
[[nodiscard]] inline std::int32_t read_le_i32(const std::uint8_t* p) noexcept {
    return std::bit_cast<std::int32_t>(read_le_u32(p));
}
[[nodiscard]] inline double read_le_f64(const std::uint8_t* p) noexcept {
    const std::uint64_t u =
        static_cast<std::uint64_t>(read_le_u32(p)) |
        (static_cast<std::uint64_t>(read_le_u32(p + 4)) << 32);
    return std::bit_cast<double>(u);
}
inline void write_le_u16(std::uint8_t* p, std::uint16_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
}
inline void write_le_u32(std::uint8_t* p, std::uint32_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
}
inline void write_le_i32(std::uint8_t* p, std::int32_t v) noexcept {
    write_le_u32(p, std::bit_cast<std::uint32_t>(v));
}
inline void write_le_f64(std::uint8_t* p, double v) noexcept {
    const std::uint64_t u = std::bit_cast<std::uint64_t>(v);
    write_le_u32(p, static_cast<std::uint32_t>(u & 0xFFFFFFFFu));
    write_le_u32(p + 4, static_cast<std::uint32_t>((u >> 32) & 0xFFFFFFFFu));
}

// All DM42 wire structs are naturally 8/4/2-byte aligned with ZERO internal padding
// (enforced by static_assert below), guaranteeing identical layout on x86_64 & ARM64
// without unaligned packed-member UB under UBSan or GCC forwarding-reference errors.

struct UdpFrameHeaderV42 {
    char magic[4];
    std::uint16_t msg_type;
    std::uint16_t flags;
    std::uint32_t seq;
    std::uint32_t payload_len;
    std::uint32_t crc32;
};

/// Fixed-size binary INIT payload configuring `RtlsController3DCpp` in a standalone daemon.
/// Python struct format: `<34d 48d 4i 4I` (exact 688 bytes).
struct UdpInitReqV42 {
    // Vehicle & mission overrides (34 doubles)
    double latitude_deg;
    double control_dt_s;
    double launch_azimuth_deg;
    double asds_anchor_x_m;
    double asds_anchor_y_m;
    double asds_deck_mean_z_m;
    double sea_level_temp_k;
    double sea_level_press_pa;
    double density_scale;
    double upper_air_density_scale;
    double body_length_m;
    double body_radius_m;
    double airframe_mass_kg;
    double gear_mass_kg;
    double main_propellant_kg;
    double rcs_propellant_kg;
    double sea_level_thrust_n;
    double sea_level_isp_s;
    double fin_installed_area_m2;
    double fin_per_area_m2;
    double fin_deflection_rate_deg_s;
    double fin_actuator_tau_s;
    double upper_dry_mass_kg;
    double upper_prop_mass_kg;
    double upper_payload_mass_kg;
    double sep_min_main_prop_kg;
    double sep_min_speed_m_s;
    double srp_nominal_eta;
    double hold_down_duration_s;
    double ullage_burn_duration_s;
    double asds_rtls_min_prop_kg;
    double engine_mass_kg;
    double upper_length_m;
    double upper_fairing_mass_kg;

    // Forecast wind knots (up to 8): zx[8], wx[8], zy[8], wy[8] + 2x2nd-order SOS ascent/booster (16 doubles)
    double wind_zx[kUdpMaxWindKnots];
    double wind_wx[kUdpMaxWindKnots];
    double wind_zy[kUdpMaxWindKnots];
    double wind_wy[kUdpMaxWindKnots];
    double sos_ascent[12];   // 2 biquads * 6 coeffs
    double sos_booster[12];  // 2 biquads * 6 coeffs
    double zi_ascent[4];     // 2 biquads * 2 states
    double zi_booster[4];    // 2 biquads * 2 states

    // Integers & bitflags
    std::int32_t obs_delay_steps;
    std::int32_t act_delay_steps;
    std::int32_t wind_n_knots;
    std::int32_t sos_n_sections;
    std::uint32_t bool_flags;   // bit0=coriolis, bit1=planar_coriolis, bit2=use_fdir_v2, ...
    std::uint32_t rl_mode;
    std::uint32_t abi_version;
    std::uint32_t reserved_u0;
};

/// Fixed-size binary INIT ACK (`<I I I I` = 16 bytes).
struct UdpInitAckV42 {
    std::uint32_t ok;
    std::uint32_t pid;
    std::uint32_t abi_version;
    std::uint32_t flags;  // bit0=native_cpp, bit1=mujoco_loaded
};

/// Fixed-size binary STEP REQ carrying full `TelemetryPacket3DCpp` (`<69d 2i 2I` = 568 bytes).
struct UdpTelemetryV42 {
    double time_s;
    double measurement_time_s;
    double pos_enu_m[3];
    double vel_enu_m_s[3];
    double quat_wxyz[4];
    double omega_body_rad_s[3];
    double accel_body_m_s2[3];
    double main_propellant_kg;
    double rcs_propellant_kg;
    double gear_extension;
    double fin_deflection_rad[4];
    double fin_extension;
    double gimbal_rad[2];
    double engine_throttle;
    double gps_pos_enu_m[3];
    double gps_vel_enu_m_s[3];
    double star_tracker_quat_wxyz[4];
    double radar_range_m;
    double radar_range_rate_m_s;
    double engine_chamber_pressure_ratio_7[7];
    double deck_datalink_time_s;
    double deck_pos_enu_m[3];
    double deck_vel_enu_m_s[3];
    double deck_quat_wxyz[4];
    double deck_omega_world_rad_s[3];
    double gyro_ch2_body_rad_s[3];
    double gyro_ch3_body_rad_s[3];
    double baro_alt_m;
    std::int32_t active_engines;
    std::int32_t restarts_used;
    std::uint32_t bool_flags;
    std::uint32_t reserved_u0;
};

/// Fixed-size binary STEP ACK carrying full `ActuatorCommand3DCpp` + diagnostics (`<25d 4i 4I` = 232 bytes).
struct UdpActuatorAckV42 {
    double throttle_cmd;
    double gimbal_rad[2];
    double rcs_torque_nm[3];
    double fin_deflection_rad[4];
    double engine_throttles_7[7];
    double ullage_thrust_n;
    double fsw_exec_ms;
    // Embedded diagnostics snapshot (zero extra round-trip!)
    double diag_roll_deg;
    double diag_aoa_deg;
    double diag_iip_x_m;
    double diag_iip_y_m;
    double diag_mpc_solve_ms;
    double diag_cbf_delta_norm_m_s2;
    std::int32_t active_engines;
    std::int32_t phase_id;
    std::int32_t mission_mode_id;
    std::int32_t fdir_state_id;
    std::uint32_t engine_mask_bits;
    std::uint32_t bool_flags;   // bit0=deploy_fins, bit1=deploy_gear, bit2=has_mask, bit3=has_thr7, ...
    std::uint32_t diag_flags;   // bit0=mpc_solved, bit1=cbf_active, bit2=rl_active, bit3=asds_active
    std::uint32_t reserved_u0;
};

/// Fixed-size binary SHUTDOWN ACK / ERR ACK (`<4I` = 16 bytes).
struct UdpStatusAckV42 {
    std::uint32_t ok;
    std::uint32_t err_code;
    std::uint32_t flags;  // bit0=native_cpp, bit1=mujoco_loaded
    std::uint32_t reserved;
};

static_assert(sizeof(UdpFrameHeaderV42) == kUdpHeaderSize, "UdpFrameHeaderV42 must be 20 bytes");
static_assert(sizeof(UdpInitReqV42) == 816, "UdpInitReqV42 must be 816 bytes");
static_assert(sizeof(UdpInitAckV42) == 16, "UdpInitAckV42 must be 16 bytes");
static_assert(sizeof(UdpTelemetryV42) == 568, "UdpTelemetryV42 must be 568 bytes");
static_assert(sizeof(UdpActuatorAckV42) == 232, "UdpActuatorAckV42 must be 232 bytes");
static_assert(sizeof(UdpStatusAckV42) == 16, "UdpStatusAckV42 must be 16 bytes");

// Telemetry bool_flags bit assignments
inline constexpr std::uint32_t kTelUpperAttached = 1u << 0;
inline constexpr std::uint32_t kTelOnPad = 1u << 1;
inline constexpr std::uint32_t kTelTouchdown = 1u << 2;
inline constexpr std::uint32_t kTelPacketDropped = 1u << 3;
inline constexpr std::uint32_t kTelGpsValid = 1u << 4;
inline constexpr std::uint32_t kTelHasGpsPos = 1u << 5;
inline constexpr std::uint32_t kTelHasGpsVel = 1u << 6;
inline constexpr std::uint32_t kTelAttitudeValid = 1u << 7;
inline constexpr std::uint32_t kTelStarTrackerValid = 1u << 8;
inline constexpr std::uint32_t kTelHasStarTrackerQuat = 1u << 9;
inline constexpr std::uint32_t kTelRadarAltValid = 1u << 10;
inline constexpr std::uint32_t kTelHasChamberP7 = 1u << 11;
inline constexpr std::uint32_t kTelDeckDatalinkValid = 1u << 12;
inline constexpr std::uint32_t kTelHoldDownClamped = 1u << 13;
inline constexpr std::uint32_t kTelHasTmrImu = 1u << 14;
inline constexpr std::uint32_t kTelBaroAltValid = 1u << 15;

// Init bool_flags bit assignments
inline constexpr std::uint32_t kInitCoriolis = 1u << 0;
inline constexpr std::uint32_t kInitPlanarCoriolis = 1u << 1;
inline constexpr std::uint32_t kInitUseFdirV2 = 1u << 2;
inline constexpr std::uint32_t kInitUseBlock2Hardening = 1u << 3;
inline constexpr std::uint32_t kInitUseAsdsLanding = 1u << 4;
inline constexpr std::uint32_t kInitAsdsAutoSelect = 1u << 5;
inline constexpr std::uint32_t kInitUseStructuralFilter = 1u << 6;
inline constexpr std::uint32_t kInitUseWgs84Gravity = 1u << 7;
inline constexpr std::uint32_t kInitUseSrpIipFf = 1u << 8;
inline constexpr std::uint32_t kInitUseHoldDownSeq = 1u << 9;
inline constexpr std::uint32_t kInitUseStrapdownMekf = 1u << 10;
inline constexpr std::uint32_t kInitUseGroundEffectFf = 1u << 11;
// Legacy aliases kept for source compatibility (L14.1 fixed naming mismatch)
inline constexpr std::uint32_t kInitUseTmrImu = kInitUseStrapdownMekf;
inline constexpr std::uint32_t kInitUseBaroAlt = kInitUseGroundEffectFf;
inline constexpr std::uint32_t kInitUseUllageSeq = 1u << 12;
inline constexpr std::uint32_t kInitUseSensorFdir = 1u << 13;
inline constexpr std::uint32_t kInitUseDualTank = 1u << 14;
inline constexpr std::uint32_t kInitUseOnlineMpc = 1u << 15;
inline constexpr std::uint32_t kInitUseCatchTower = 1u << 16;
inline constexpr std::uint32_t kInitUseV43HoverslamSep = 1u << 17;
inline constexpr std::uint32_t kInitUseV50FullThermoTvc = 1u << 18;
inline constexpr std::uint32_t kInitUseV60CorePhysics = 1u << 19;
inline constexpr std::uint32_t kInitUseNativeCppMpc = 1u << 20;
inline constexpr std::uint32_t kInitUse3RateAvionics = 1u << 21;
inline constexpr std::uint32_t kInitUseV65Allocator = 1u << 22;
inline constexpr std::uint32_t kInitUseV65NumHardening = 1u << 23;
inline constexpr std::uint32_t kInitUseV65ThermoProp = 1u << 24;
inline constexpr std::uint32_t kInitUseV65SmoothGnc = 1u << 25;
inline constexpr std::uint32_t kInitUseV65AutonomyFdir = 1u << 26;
inline constexpr std::uint32_t kInitUseV70GroundVortexFf = 1u << 27;
inline constexpr std::uint32_t kInitUseV82ZeroHoverGlide = 1u << 28;

// Actuator bool_flags bit assignments
inline constexpr std::uint32_t kActDeployFins = 1u << 0;
inline constexpr std::uint32_t kActDeployGear = 1u << 1;
inline constexpr std::uint32_t kActHasEngineMask = 1u << 2;
inline constexpr std::uint32_t kActHasEngineThrottles = 1u << 3;
inline constexpr std::uint32_t kActReleaseHoldDown = 1u << 4;
inline constexpr std::uint32_t kActPadAbort = 1u << 5;

inline TelemetryPacket3DCpp decode_telemetry_v42(const UdpTelemetryV42& w) noexcept {
    TelemetryPacket3DCpp p{};
    p.time_s = w.time_s;
    p.measurement_time_s = w.measurement_time_s;
    p.pos_enu_m = {w.pos_enu_m[0], w.pos_enu_m[1], w.pos_enu_m[2]};
    p.vel_enu_m_s = {w.vel_enu_m_s[0], w.vel_enu_m_s[1], w.vel_enu_m_s[2]};
    p.quat_wxyz = {w.quat_wxyz[0], w.quat_wxyz[1], w.quat_wxyz[2], w.quat_wxyz[3]};
    p.omega_body_rad_s = {w.omega_body_rad_s[0], w.omega_body_rad_s[1], w.omega_body_rad_s[2]};
    p.accel_body_m_s2 = {w.accel_body_m_s2[0], w.accel_body_m_s2[1], w.accel_body_m_s2[2]};
    p.main_propellant_kg = w.main_propellant_kg;
    p.rcs_propellant_kg = w.rcs_propellant_kg;
    p.gear_extension = w.gear_extension;
    p.fin_deflection_rad = {
        w.fin_deflection_rad[0],
        w.fin_deflection_rad[1],
        w.fin_deflection_rad[2],
        w.fin_deflection_rad[3],
    };
    p.fin_extension = w.fin_extension;
    p.gimbal_rad = {w.gimbal_rad[0], w.gimbal_rad[1]};
    p.engine_throttle = w.engine_throttle;
    p.gps_pos_enu_m = {w.gps_pos_enu_m[0], w.gps_pos_enu_m[1], w.gps_pos_enu_m[2]};
    p.gps_vel_enu_m_s = {w.gps_vel_enu_m_s[0], w.gps_vel_enu_m_s[1], w.gps_vel_enu_m_s[2]};
    p.star_tracker_quat_wxyz = {
        w.star_tracker_quat_wxyz[0],
        w.star_tracker_quat_wxyz[1],
        w.star_tracker_quat_wxyz[2],
        w.star_tracker_quat_wxyz[3],
    };
    p.radar_range_m = w.radar_range_m;
    p.radar_range_rate_m_s = w.radar_range_rate_m_s;
    for (int i = 0; i < 7; ++i) {
        p.engine_chamber_pressure_ratio_7[i] = w.engine_chamber_pressure_ratio_7[i];
    }
    p.deck_datalink_time_s = w.deck_datalink_time_s;
    p.deck_pos_enu_m = {w.deck_pos_enu_m[0], w.deck_pos_enu_m[1], w.deck_pos_enu_m[2]};
    p.deck_vel_enu_m_s = {w.deck_vel_enu_m_s[0], w.deck_vel_enu_m_s[1], w.deck_vel_enu_m_s[2]};
    p.deck_quat_wxyz = {
        w.deck_quat_wxyz[0], w.deck_quat_wxyz[1], w.deck_quat_wxyz[2], w.deck_quat_wxyz[3]
    };
    p.deck_omega_world_rad_s = {
        w.deck_omega_world_rad_s[0], w.deck_omega_world_rad_s[1], w.deck_omega_world_rad_s[2]
    };
    p.gyro_ch2_body_rad_s = {
        w.gyro_ch2_body_rad_s[0], w.gyro_ch2_body_rad_s[1], w.gyro_ch2_body_rad_s[2]
    };
    p.gyro_ch3_body_rad_s = {
        w.gyro_ch3_body_rad_s[0], w.gyro_ch3_body_rad_s[1], w.gyro_ch3_body_rad_s[2]
    };
    p.baro_alt_m = w.baro_alt_m;
    p.active_engines = w.active_engines;
    p.restarts_used = w.restarts_used;

    const std::uint32_t f = w.bool_flags;
    p.upper_attached = (f & kTelUpperAttached) != 0u;
    p.on_pad = (f & kTelOnPad) != 0u;
    p.touchdown_detected = (f & kTelTouchdown) != 0u;
    p.packet_dropped = (f & kTelPacketDropped) != 0u;
    p.gps_valid = (f & kTelGpsValid) != 0u;
    p.has_gps_pos = (f & kTelHasGpsPos) != 0u;
    p.has_gps_vel = (f & kTelHasGpsVel) != 0u;
    p.attitude_valid = (f & kTelAttitudeValid) != 0u;
    p.star_tracker_valid = (f & kTelStarTrackerValid) != 0u;
    p.has_star_tracker_quat = (f & kTelHasStarTrackerQuat) != 0u;
    p.radar_alt_valid = (f & kTelRadarAltValid) != 0u;
    p.has_chamber_p_7 = (f & kTelHasChamberP7) != 0u;
    p.deck_datalink_valid = (f & kTelDeckDatalinkValid) != 0u;
    p.hold_down_clamped = (f & kTelHoldDownClamped) != 0u;
    p.has_tmr_imu = (f & kTelHasTmrImu) != 0u;
    p.baro_alt_valid = (f & kTelBaroAltValid) != 0u;
    return p;
}

inline UdpActuatorAckV42 encode_actuator_v42(
    const ActuatorCommand3DCpp& cmd,
    const FswDiagnosticsCpp& diag,
    double fsw_exec_ms
) noexcept {
    UdpActuatorAckV42 out{};
    out.throttle_cmd = cmd.throttle_cmd;
    out.gimbal_rad[0] = cmd.gimbal_rad[0];
    out.gimbal_rad[1] = cmd.gimbal_rad[1];
    out.rcs_torque_nm[0] = cmd.rcs_torque_nm[0];
    out.rcs_torque_nm[1] = cmd.rcs_torque_nm[1];
    out.rcs_torque_nm[2] = cmd.rcs_torque_nm[2];
    for (int i = 0; i < 4; ++i) {
        out.fin_deflection_rad[i] = cmd.fin_deflection_rad[i];
    }
    for (int i = 0; i < 7; ++i) {
        out.engine_throttles_7[i] = cmd.engine_throttles_7[i];
    }
    out.ullage_thrust_n = cmd.ullage_thrust_n;
    out.fsw_exec_ms = fsw_exec_ms;
    out.diag_roll_deg = diag.roll_deg;
    out.diag_aoa_deg = 0.0;
    out.diag_iip_x_m = 0.0;
    out.diag_iip_y_m = 0.0;
    out.diag_mpc_solve_ms = diag.last_step_mpc_solve_ms;
    out.diag_cbf_delta_norm_m_s2 = diag.cbf_max_correction_m_s2;
    out.active_engines = cmd.active_engines;
    out.phase_id = static_cast<std::int32_t>(cmd.phase);
    out.mission_mode_id = static_cast<std::int32_t>(cmd.mission_mode);
    out.fdir_state_id = static_cast<std::int32_t>(cmd.fdir_state);

    std::uint32_t mask_bits = 0u;
    for (int i = 0; i < 7; ++i) {
        if (cmd.engine_mask_7[i]) {
            mask_bits |= (1u << i);
        }
    }
    out.engine_mask_bits = mask_bits;

    std::uint32_t bf = 0u;
    if (cmd.deploy_fins) bf |= kActDeployFins;
    if (cmd.deploy_gear) bf |= kActDeployGear;
    if (cmd.has_engine_mask_7) bf |= kActHasEngineMask;
    if (cmd.has_engine_throttles_7) bf |= kActHasEngineThrottles;
    if (cmd.release_hold_down) bf |= kActReleaseHoldDown;
    if (cmd.pad_abort_commanded) bf |= kActPadAbort;
    out.bool_flags = bf;

    std::uint32_t df = 0u;
    if (diag.last_step_mpc_solved) df |= (1u << 0);
    if (diag.cbf_active_steps > 0) df |= (1u << 1);
    if (diag.rl_inference_calls > 0) df |= (1u << 2);
    if (diag.vertical_body) df |= (1u << 3);
    if (diag.rtls_to_asds_divert) df |= (1u << 4);
    if (diag.wave_off_divert) df |= (1u << 5);
    df |= ((diag.sensor_health_mask & 0xFFFFu) << 16);
    out.diag_flags = df;
    return out;
}

/// L14.4: Endian-independent header decode/encode helpers.
[[nodiscard]] inline UdpFrameHeaderV42 decode_header_le(const std::uint8_t* buf) noexcept {
    UdpFrameHeaderV42 hdr{};
    for (int i = 0; i < 4; ++i) hdr.magic[i] = static_cast<char>(buf[i]);
    hdr.msg_type = read_le_u16(buf + 4);
    hdr.flags = read_le_u16(buf + 6);
    hdr.seq = read_le_u32(buf + 8);
    hdr.payload_len = read_le_u32(buf + 12);
    hdr.crc32 = read_le_u32(buf + 16);
    return hdr;
}

inline void encode_header_le(const UdpFrameHeaderV42& hdr, std::uint8_t* buf) noexcept {
    for (int i = 0; i < 4; ++i) buf[i] = static_cast<std::uint8_t>(hdr.magic[i]);
    write_le_u16(buf + 4, hdr.msg_type);
    write_le_u16(buf + 6, hdr.flags);
    write_le_u32(buf + 8, hdr.seq);
    write_le_u32(buf + 12, hdr.payload_len);
    write_le_u32(buf + 16, hdr.crc32);
}

/// L14.1: Endian-independent payload codecs & strict finite validation for InitReq/Telemetry.
inline void decode_double_block_le(const std::uint8_t* src, double* dst, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = read_le_f64(src + i * 8);
    }
}

[[nodiscard]] inline bool decode_and_validate_init_req_le(
    const std::uint8_t* buf, UdpInitReqV42& out
) noexcept {
    // UdpInitReqV42 layout: 98 doubles (784 B) + 4 int32 (16 B) + 4 uint32 (16 B) = 816 B
    double vals[98]{};
    decode_double_block_le(buf, vals, 98);
    for (double x : vals) {
        if (!std::isfinite(x)) return false;
    }
    std::memcpy(&out, vals, sizeof(vals));
    const std::uint8_t* p = buf + 98 * 8;
    out.obs_delay_steps = read_le_i32(p + 0);
    out.act_delay_steps = read_le_i32(p + 4);
    out.wind_n_knots = read_le_i32(p + 8);
    out.sos_n_sections = read_le_i32(p + 12);
    out.bool_flags = read_le_u32(p + 16);
    out.rl_mode = read_le_u32(p + 20);
    out.abi_version = read_le_u32(p + 24);
    out.reserved_u0 = read_le_u32(p + 28);
    return true;
}

[[nodiscard]] inline bool decode_and_validate_telemetry_le(
    const std::uint8_t* buf, UdpTelemetryV42& out
) noexcept {
    // UdpTelemetryV42 layout: 69 doubles (552 B) + 2 int32 (8 B) + 2 uint32 (8 B) = 568 B
    double vals[69]{};
    decode_double_block_le(buf, vals, 69);
    for (double x : vals) {
        if (!std::isfinite(x)) return false;
    }
    std::memcpy(&out, vals, sizeof(vals));
    const std::uint8_t* p = buf + 69 * 8;
    out.active_engines = read_le_i32(p + 0);
    out.restarts_used = read_le_i32(p + 4);
    out.bool_flags = read_le_u32(p + 8);
    out.reserved_u0 = read_le_u32(p + 12);
    return true;
}

inline void encode_actuator_ack_le(const UdpActuatorAckV42& in, std::uint8_t* buf) noexcept {
    double vals[25]{};
    std::memcpy(vals, &in, sizeof(vals));
    for (std::size_t i = 0; i < 25; ++i) {
        write_le_f64(buf + i * 8, vals[i]);
    }
    std::uint8_t* p = buf + 25 * 8;
    write_le_i32(p + 0, in.active_engines);
    write_le_i32(p + 4, in.phase_id);
    write_le_i32(p + 8, in.mission_mode_id);
    write_le_i32(p + 12, in.fdir_state_id);
    write_le_u32(p + 16, in.engine_mask_bits);
    write_le_u32(p + 20, in.bool_flags);
    write_le_u32(p + 24, in.diag_flags);
    write_le_u32(p + 28, in.reserved_u0);
}

inline void encode_u32x4_le(
    std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d, std::uint8_t* buf
) noexcept {
    write_le_u32(buf + 0, a);
    write_le_u32(buf + 4, b);
    write_le_u32(buf + 8, c);
    write_le_u32(buf + 12, d);
}

}  // namespace dm100::abi
