/// DM100 3D v4.2.0 Standalone Native C++20 Binary UDP SIL FSW Daemon (`dm100_fsw_daemon`).
///
/// Links ONLY against `dm100_fsw` (+ platform sockets) — ZERO Python, ZERO MuJoCo, ZERO Plant!
/// Speaks the fixed-size little-endian `DM42` binary UDP wire protocol with CRC32 validation.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <winsock2.h>
#include <ws2tcpip.h>
using SockType = SOCKET;
constexpr SockType kInvalidSock = INVALID_SOCKET;
static inline void close_sock(SockType s) { closesocket(s); }
static inline int get_pid_int() { return _getpid(); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SockType = int;
constexpr SockType kInvalidSock = -1;
static inline void close_sock(SockType s) { close(s); }
static inline int get_pid_int() { return static_cast<int>(getpid()); }
#endif

#include "dm100/abi/udp_wire_v42.hpp"
#include "dm100/atmosphere_wind.hpp"
#include "dm100/fsw/fsw_guidance.hpp"

namespace dm100::fsw {
int fsw_abi_version() noexcept;
}  // namespace dm100::fsw

namespace {

using namespace dm100;

template <typename PayloadT>
bool send_frame(
    SockType sock,
    const sockaddr_in& peer,
    abi::UdpMsgType msg_type,
    std::uint32_t seq,
    const PayloadT& payload
) noexcept {
    std::array<std::uint8_t, abi::kUdpHeaderSize + sizeof(PayloadT)> buf{};
    std::memcpy(buf.data() + abi::kUdpHeaderSize, &payload, sizeof(PayloadT));
    abi::UdpFrameHeaderV42 hdr{};
    std::memcpy(hdr.magic, abi::kUdpWireMagic.data(), 4);
    hdr.msg_type = static_cast<std::uint16_t>(msg_type);
    hdr.flags = 0u;
    hdr.seq = seq;
    hdr.payload_len = static_cast<std::uint32_t>(sizeof(PayloadT));
    hdr.crc32 = abi::udp_crc32(buf.data() + abi::kUdpHeaderSize, sizeof(PayloadT));
    std::memcpy(buf.data(), &hdr, abi::kUdpHeaderSize);
#if defined(_WIN32)
    const int sent = sendto(
        sock,
        reinterpret_cast<const char*>(buf.data()),
        static_cast<int>(buf.size()),
        0,
        reinterpret_cast<const sockaddr*>(&peer),
        static_cast<int>(sizeof(peer))
    );
    return sent == static_cast<int>(buf.size());
#else
    const ssize_t sent = sendto(
        sock,
        buf.data(),
        buf.size(),
        0,
        reinterpret_cast<const sockaddr*>(&peer),
        static_cast<socklen_t>(sizeof(peer))
    );
    return sent == static_cast<ssize_t>(buf.size());
#endif
}

void send_error(
    SockType sock, const sockaddr_in& peer, std::uint32_t seq, abi::UdpErrCode code
) noexcept {
    abi::UdpStatusAckV42 err{};
    err.ok = 0u;
    err.err_code = static_cast<std::uint32_t>(code);
    err.flags = 1u;  // bit0=native_cpp, bit1=0 (no mujoco)
    (void)send_frame(sock, peer, abi::UdpMsgType::ErrAck, seq, err);
}

}  // namespace

int main(int argc, char** argv) {
    std::string host = "127.0.0.1";
    int port = 0;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--host") == 0) {
            host = argv[i + 1];
            ++i;
        } else if (std::strcmp(argv[i], "--port") == 0) {
            port = std::atoi(argv[i + 1]);
            ++i;
        }
    }

#if defined(_WIN32)
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "dm100_fsw_daemon: WSAStartup failed\n");
        return 1;
    }
#endif

    SockType sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock == kInvalidSock) {
        std::fprintf(stderr, "dm100_fsw_daemon: socket() failed\n");
#if defined(_WIN32)
        WSACleanup();
#endif
        return 1;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "dm100_fsw_daemon: invalid host '%s'\n", host.c_str());
        close_sock(sock);
#if defined(_WIN32)
        WSACleanup();
#endif
        return 1;
    }

    if (bind(sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "dm100_fsw_daemon: bind() failed\n");
        close_sock(sock);
#if defined(_WIN32)
        WSACleanup();
#endif
        return 1;
    }

    sockaddr_in bound{};
#if defined(_WIN32)
    int bound_len = static_cast<int>(sizeof(bound));
#else
    socklen_t bound_len = static_cast<socklen_t>(sizeof(bound));
#endif
    (void)getsockname(sock, reinterpret_cast<sockaddr*>(&bound), &bound_len);
    const int actual_port = static_cast<int>(ntohs(bound.sin_port));

    // Ready handshake line for parent Plant process
    std::printf(
        "{\"ready\": true, \"host\": \"%s\", \"port\": %d, \"pid\": %d, "
        "\"native_cpp\": true, \"abi\": %d}\n",
        host.c_str(),
        actual_port,
        get_pid_int(),
        fsw::fsw_abi_version()
    );
    std::fflush(stdout);

    std::unique_ptr<atmo::AtmosphereLUTCORE> atmo_lut{};
    std::unique_ptr<atmo::Wind3DLUTCORE> wind_lut{};
    auto ctrl = std::make_unique<fsw::RtlsController3DCpp>();
    bool initialized = false;
    std::uint32_t expected_seq = 0u;
    std::array<std::uint8_t, 2048> rx{};

    while (true) {
        sockaddr_in peer{};
#if defined(_WIN32)
        int peer_len = static_cast<int>(sizeof(peer));
        const int n_bytes = recvfrom(
            sock,
            reinterpret_cast<char*>(rx.data()),
            static_cast<int>(rx.size()),
            0,
            reinterpret_cast<sockaddr*>(&peer),
            &peer_len
        );
#else
        socklen_t peer_len = static_cast<socklen_t>(sizeof(peer));
        const ssize_t n_bytes = recvfrom(
            sock,
            rx.data(),
            rx.size(),
            0,
            reinterpret_cast<sockaddr*>(&peer),
            &peer_len
        );
#endif
        if (n_bytes <= 0) {
            break;
        }
        const auto len = static_cast<std::size_t>(n_bytes);
        if (len < abi::kUdpHeaderSize) {
            send_error(sock, peer, 0u, abi::UdpErrCode::Truncated);
            continue;
        }
        abi::UdpFrameHeaderV42 hdr{};
        std::memcpy(&hdr, rx.data(), abi::kUdpHeaderSize);
        if (std::memcmp(hdr.magic, abi::kUdpWireMagic.data(), 4) != 0) {
            send_error(sock, peer, hdr.seq, abi::UdpErrCode::BadMagic);
            continue;
        }
        if (len - abi::kUdpHeaderSize != static_cast<std::size_t>(hdr.payload_len)) {
            send_error(sock, peer, hdr.seq, abi::UdpErrCode::BadLength);
            continue;
        }
        const std::uint32_t calc_crc =
            abi::udp_crc32(rx.data() + abi::kUdpHeaderSize, hdr.payload_len);
        if (calc_crc != hdr.crc32) {
            send_error(sock, peer, hdr.seq, abi::UdpErrCode::BadCrc);
            continue;
        }

        const auto msg_type = static_cast<abi::UdpMsgType>(hdr.msg_type);
        if (msg_type == abi::UdpMsgType::ShutdownReq) {
            abi::UdpStatusAckV42 ack{};
            ack.ok = 1u;
            ack.err_code = 0u;
            ack.flags = 1u;  // native_cpp=1, mujoco_loaded=0
            (void)send_frame(sock, peer, abi::UdpMsgType::ShutdownAck, hdr.seq, ack);
            break;
        }

        if (msg_type == abi::UdpMsgType::InitReq) {
            if (hdr.payload_len != sizeof(abi::UdpInitReqV42)) {
                send_error(sock, peer, hdr.seq, abi::UdpErrCode::BadLength);
                continue;
            }
            abi::UdpInitReqV42 req{};
            std::memcpy(&req, rx.data() + abi::kUdpHeaderSize, sizeof(req));

            abi::VehicleConfigCpp veh{};
            veh.body_length_m = req.body_length_m;
            veh.body_radius_m = req.body_radius_m;
            if (req.engine_mass_kg > 0.0) {
                veh.engine_mass_kg = req.engine_mass_kg;
            }
            veh.airframe_mass_kg = req.airframe_mass_kg;
            veh.gear_mass_kg = req.gear_mass_kg;
            if (req.upper_length_m > 0.0) {
                veh.upper_length_m = req.upper_length_m;
            }
            veh.main_propellant_kg = req.main_propellant_kg;
            veh.rcs_propellant_kg = req.rcs_propellant_kg;
            veh.sea_level_thrust_n = req.sea_level_thrust_n;
            veh.sea_level_isp_s = req.sea_level_isp_s;
            veh.fin_installed_area_m2 = req.fin_installed_area_m2;
            veh.fin_per_area_m2 = req.fin_per_area_m2;
            veh.fin_deflection_rate_deg_s = req.fin_deflection_rate_deg_s;
            veh.fin_actuator_tau_s = req.fin_actuator_tau_s;
            veh.upper_total_mass_kg = req.upper_dry_mass_kg + req.upper_fairing_mass_kg +
                                      req.upper_prop_mass_kg + req.upper_payload_mass_kg;
            veh.ascent_separation_min_main_propellant_kg = req.sep_min_main_prop_kg;
            veh.use_v43_hoverslam_sep = (req.bool_flags & abi::kInitUseV43HoverslamSep) != 0u;
            veh.use_v50_full_thermo_tvc = (req.bool_flags & abi::kInitUseV50FullThermoTvc) != 0u;
            veh.use_v60_core_physics = (req.bool_flags & abi::kInitUseV60CorePhysics) != 0u;

            atmo_lut = std::make_unique<atmo::AtmosphereLUTCORE>(
                req.sea_level_temp_k,
                req.sea_level_press_pa,
                req.density_scale,
                req.upper_air_density_scale
            );

            const std::size_t n_knots = static_cast<std::size_t>(
                std::clamp<int>(req.wind_n_knots, 0, static_cast<int>(abi::kUdpMaxWindKnots))
            );
            std::vector<double> zx(n_knots), wx(n_knots), zy(n_knots), wy(n_knots);
            for (std::size_t k = 0; k < n_knots; ++k) {
                zx[k] = req.wind_zx[k];
                wx[k] = req.wind_wx[k];
                zy[k] = req.wind_zy[k];
                wy[k] = req.wind_wy[k];
            }
            if (zx.empty()) {
                zx = {0.0, 20'000.0};
                wx = {0.0, 0.0};
                zy = {0.0, 20'000.0};
                wy = {0.0, 0.0};
            }
            wind_lut = std::make_unique<atmo::Wind3DLUTCORE>(
                std::move(zx),
                std::move(wx),
                std::move(zy),
                std::move(wy),
                std::vector<double>{0.0, 20'000.0},
                std::vector<double>{0.0, 0.0},
                true,
                0.0,
                0.0,
                10.0,
                0.0,
                0.0,
                1.0,
                0.0,
                1.0
            );

            abi::SensorConfig3DCpp sc{};
            sc.observation_delay_steps = req.obs_delay_steps;
            sc.action_delay_steps = req.act_delay_steps;

            abi::Guidance3DSettingsCpp gs{};
            gs.control_dt_s = req.control_dt_s;

            abi::GncV2ConfigCpp gv2{};
            const std::uint32_t bf = req.bool_flags;
            gv2.use_fdir_v2 = (bf & abi::kInitUseFdirV2) != 0u;
            gv2.use_block2_margin_hardening = (bf & abi::kInitUseBlock2Hardening) != 0u;
            gv2.use_asds_landing = (bf & abi::kInitUseAsdsLanding) != 0u;
            gv2.asds_auto_select = (bf & abi::kInitAsdsAutoSelect) != 0u;
            gv2.use_structural_filter = (bf & abi::kInitUseStructuralFilter) != 0u;
            gv2.use_wgs84_gravity = (bf & abi::kInitUseWgs84Gravity) != 0u;
            gv2.use_srp_iip_feedforward = (bf & abi::kInitUseSrpIipFf) != 0u;
            gv2.use_hold_down_sequencer = (bf & abi::kInitUseHoldDownSeq) != 0u;
            gv2.use_strapdown_mekf = (bf & abi::kInitUseTmrImu) != 0u;
            gv2.use_ground_effect_feedforward = (bf & abi::kInitUseBaroAlt) != 0u;
            gv2.use_ullage_sequencer = (bf & abi::kInitUseUllageSeq) != 0u;
            gv2.use_sensor_fdir = (bf & abi::kInitUseSensorFdir) != 0u;
            gv2.use_dual_tank_mass_props = (bf & abi::kInitUseDualTank) != 0u;
            gv2.use_chopstick_catch = (bf & abi::kInitUseCatchTower) != 0u;
            gv2.use_online_mpc = false;  // Standalone native daemon runs pure C++20 FSW
            gv2.asds_anchor_xy_m = {req.asds_anchor_x_m, req.asds_anchor_y_m};
            gv2.asds_deck_mean_z_m = req.asds_deck_mean_z_m;
            gv2.asds_rtls_min_prop_kg = req.asds_rtls_min_prop_kg;
            gv2.launch_azimuth_deg = req.launch_azimuth_deg;
            gv2.srp_nominal_eta = req.srp_nominal_eta;
            gv2.hold_down_duration_s = req.hold_down_duration_s;
            gv2.rl_mode = static_cast<abi::RlModeId>(req.rl_mode <= 2u ? req.rl_mode : 0u);

            const std::size_t n_sos = static_cast<std::size_t>(std::clamp<int>(req.sos_n_sections, 0, 2));
            std::vector<std::array<double, 6>> sos_a(n_sos), sos_b(n_sos);
            std::vector<std::array<double, 2>> zi_a(n_sos), zi_b(n_sos);
            for (std::size_t s_idx = 0; s_idx < n_sos; ++s_idx) {
                for (std::size_t c = 0; c < 6; ++c) {
                    sos_a[s_idx][c] = req.sos_ascent[s_idx * 6 + c];
                    sos_b[s_idx][c] = req.sos_booster[s_idx * 6 + c];
                }
                for (std::size_t z = 0; z < 2; ++z) {
                    zi_a[s_idx][z] = req.zi_ascent[s_idx * 2 + z];
                    zi_b[s_idx][z] = req.zi_booster[s_idx * 2 + z];
                }
            }

            ctrl->init(
                veh,
                atmo_lut.get(),
                wind_lut.get(),
                req.latitude_deg,
                (bf & abi::kInitCoriolis) != 0u,
                (bf & abi::kInitPlanarCoriolis) != 0u,
                sc,
                gs,
                gv2,
                sos_a,
                sos_b,
                zi_a,
                zi_b,
                nullptr
            );
            initialized = true;
            expected_seq = hdr.seq + 1u;

            abi::UdpInitAckV42 ack{};
            ack.ok = 1u;
            ack.pid = static_cast<std::uint32_t>(get_pid_int());
            ack.abi_version = static_cast<std::uint32_t>(fsw::fsw_abi_version());
            ack.flags = 1u;  // native_cpp=1, mujoco_loaded=0
            (void)send_frame(sock, peer, abi::UdpMsgType::InitAck, hdr.seq, ack);
            continue;
        }

        if (msg_type == abi::UdpMsgType::StepReq) {
            if (!initialized) {
                send_error(sock, peer, hdr.seq, abi::UdpErrCode::NotInitialized);
                continue;
            }
            if (hdr.seq != expected_seq) {
                send_error(sock, peer, hdr.seq, abi::UdpErrCode::OutOfOrderSeq);
                continue;
            }
            if (hdr.payload_len != sizeof(abi::UdpTelemetryV42)) {
                send_error(sock, peer, hdr.seq, abi::UdpErrCode::BadLength);
                continue;
            }
            abi::UdpTelemetryV42 wire_pkt{};
            std::memcpy(&wire_pkt, rx.data() + abi::kUdpHeaderSize, sizeof(wire_pkt));
            const abi::TelemetryPacket3DCpp pkt = abi::decode_telemetry_v42(wire_pkt);

            const auto t0 = std::chrono::steady_clock::now();
            const abi::ActuatorCommand3DCpp cmd = ctrl->step(pkt);
            const auto t1 = std::chrono::steady_clock::now();
            const double fsw_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();

            ++expected_seq;
            const abi::UdpActuatorAckV42 ack =
                abi::encode_actuator_v42(cmd, ctrl->last_diag, fsw_ms);
            (void)send_frame(sock, peer, abi::UdpMsgType::StepAck, hdr.seq, ack);
            continue;
        }

        send_error(sock, peer, hdr.seq, abi::UdpErrCode::UnknownMsg);
    }

    close_sock(sock);
#if defined(_WIN32)
    WSACleanup();
#endif
    return 0;
}
