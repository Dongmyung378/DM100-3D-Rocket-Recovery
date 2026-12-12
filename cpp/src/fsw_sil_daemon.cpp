/// DM100 3D v6.0.0 Standalone Native C++20 UDP SIL Flight Software Daemon (`dm100_fsw_daemon`).
///
/// Architectural invariants (L14.1, L14.2, L14.4):
///   - Links ONLY against `dm100_fsw` (ZERO Python, ZERO MuJoCo, ZERO `dm100/plant/*`).
///   - ZERO dynamic heap allocation (all FSW state in static BSS + stack arrays, JPL Rule 3).
///   - Speaks BOTH legacy `DM42` and hardened `DM43` (endian-independent explicit LE codecs,
///     full header [0..15] + payload Castagnoli CRC32C, strict NaN/Inf + ABI validation,
///     duplicate-ACK replay, bounded drop recovery, and HeartbeatReq/Ack).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <winsock2.h>
#include <ws2tcpip.h>
using SockType = SOCKET;
constexpr SockType kInvalidSock = INVALID_SOCKET;
inline void close_sock(SockType s) noexcept { closesocket(s); }
inline int get_pid_int() noexcept { return _getpid(); }
inline bool is_sock_timeout() noexcept { return WSAGetLastError() == WSAETIMEDOUT; }
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SockType = int;
constexpr SockType kInvalidSock = -1;
inline void close_sock(SockType s) noexcept { close(s); }
inline int get_pid_int() noexcept { return static_cast<int>(getpid()); }
inline bool is_sock_timeout() noexcept { return errno == EAGAIN || errno == EWOULDBLOCK; }
#endif

#include "dm100/abi/udp_wire_v42.hpp"
#include "dm100/atmosphere_wind.hpp"
#include "dm100/fsw/fsw_guidance.hpp"
#include "dm100/fsw/rt_host_os.hpp"
#include "dm100/fsw/rt_platform.hpp"

namespace dm100::fsw {
int fsw_abi_version() noexcept;
}  // namespace dm100::fsw

namespace {

using namespace dm100;

bool send_raw_frame(
    SockType sock,
    const sockaddr_in& peer,
    bool use_v43,
    abi::UdpMsgType msg_type,
    std::uint32_t seq,
    const std::uint8_t* payload,
    std::size_t payload_len
) noexcept {
    if (payload_len > 1024) return false;
    std::array<std::uint8_t, abi::kUdpHeaderSize + 1024> buf{};
    if (payload_len > 0 && payload != nullptr) {
        std::memcpy(buf.data() + abi::kUdpHeaderSize, payload, payload_len);
    }
    abi::UdpFrameHeaderV42 hdr{};
    const auto& magic = use_v43 ? abi::kUdpWireMagicV43 : abi::kUdpWireMagic;
    for (int i = 0; i < 4; ++i) hdr.magic[i] = magic[static_cast<std::size_t>(i)];
    hdr.msg_type = static_cast<std::uint16_t>(msg_type);
    hdr.flags = use_v43 ? 1u : 0u;
    hdr.seq = seq;
    hdr.payload_len = static_cast<std::uint32_t>(payload_len);
    hdr.crc32 = 0u;
    abi::encode_header_le(hdr, buf.data());
    hdr.crc32 = use_v43 ? abi::udp_crc32c_frame_v43(
                              buf.data(), buf.data() + abi::kUdpHeaderSize, payload_len
                          )
                        : abi::udp_crc32(buf.data() + abi::kUdpHeaderSize, payload_len);
    abi::write_le_u32(buf.data() + 16, hdr.crc32);
    const std::size_t total = abi::kUdpHeaderSize + payload_len;
#if defined(_WIN32)
    const int sent = sendto(
        sock,
        reinterpret_cast<const char*>(buf.data()),
        static_cast<int>(total),
        0,
        reinterpret_cast<const sockaddr*>(&peer),
        static_cast<int>(sizeof(peer))
    );
    return sent == static_cast<int>(total);
#else
    const ssize_t sent = sendto(
        sock,
        buf.data(),
        total,
        0,
        reinterpret_cast<const sockaddr*>(&peer),
        static_cast<socklen_t>(sizeof(peer))
    );
    return sent == static_cast<ssize_t>(total);
#endif
}

void send_status_u32x4(
    SockType sock,
    const sockaddr_in& peer,
    bool use_v43,
    abi::UdpMsgType msg_type,
    std::uint32_t seq,
    std::uint32_t a,
    std::uint32_t b,
    std::uint32_t c,
    std::uint32_t d
) noexcept {
    std::array<std::uint8_t, 16> pay{};
    abi::encode_u32x4_le(a, b, c, d, pay.data());
    (void)send_raw_frame(sock, peer, use_v43, msg_type, seq, pay.data(), pay.size());
}

void send_error(
    SockType sock, const sockaddr_in& peer, bool use_v43, std::uint32_t seq, abi::UdpErrCode code
) noexcept {
    send_status_u32x4(
        sock, peer, use_v43, abi::UdpMsgType::ErrAck, seq, 0u, static_cast<std::uint32_t>(code), 1u,
        0u
    );
}

// L14.5: Concrete UDP/IPv4 TransportInterface adapter with SO_RCVTIMEO watchdog
class UdpSocketTransport final : public fsw::rt::TransportInterface {
public:
    SockType sock{kInvalidSock};
    sockaddr_in peer{};

    [[nodiscard]] fsw::rt::TransportKind kind() const noexcept override {
        return fsw::rt::TransportKind::UdpIpv4;
    }

    [[nodiscard]] bool send_frame(const std::uint8_t* data, std::size_t len) noexcept override {
        if (sock == kInvalidSock || data == nullptr || len == 0) return false;
#if defined(_WIN32)
        const int sent = sendto(
            sock,
            reinterpret_cast<const char*>(data),
            static_cast<int>(len),
            0,
            reinterpret_cast<const sockaddr*>(&peer),
            static_cast<int>(sizeof(peer))
        );
        return sent == static_cast<int>(len);
#else
        const ssize_t sent = sendto(
            sock, data, len, 0, reinterpret_cast<const sockaddr*>(&peer),
            static_cast<socklen_t>(sizeof(peer))
        );
        return sent == static_cast<ssize_t>(len);
#endif
    }

    [[nodiscard]] fsw::rt::RecvStatus recv_frame_timeout(
        std::uint8_t* buf, std::size_t cap, int timeout_ms, std::size_t& out_len
    ) noexcept override {
        out_len = 0;
        if (sock == kInvalidSock || buf == nullptr || cap == 0) return fsw::rt::RecvStatus::Error;
        if (timeout_ms != last_timeout_ms_) {
            (void)fsw::rt_os::set_socket_recv_timeout_ms(sock, timeout_ms);
            last_timeout_ms_ = timeout_ms;
        }
#if defined(_WIN32)
        int peer_len = static_cast<int>(sizeof(peer));
        const int n_bytes = recvfrom(
            sock,
            reinterpret_cast<char*>(buf),
            static_cast<int>(cap),
            0,
            reinterpret_cast<sockaddr*>(&peer),
            &peer_len
        );
#else
        socklen_t peer_len = static_cast<socklen_t>(sizeof(peer));
        const ssize_t n_bytes = recvfrom(
            sock, buf, cap, 0, reinterpret_cast<sockaddr*>(&peer), &peer_len
        );
#endif
        if (n_bytes < 0) {
            return is_sock_timeout() ? fsw::rt::RecvStatus::Timeout : fsw::rt::RecvStatus::Error;
        }
        if (n_bytes == 0) return fsw::rt::RecvStatus::Error;
        out_len = static_cast<std::size_t>(n_bytes);
        return fsw::rt::RecvStatus::Ok;
    }

private:
    int last_timeout_ms_{-1};
};

// Static BSS flight-software allocation (ZERO heap, < 4 KB stack!)
atmo::AtmosphereLUTCORE g_atmo_lut{};
atmo::Wind3DLUTCORE g_wind_lut{};
fsw::RtlsController3DCpp g_ctrl{};
fsw::rt::WcetHistogramCpp g_wcet_hist{};

}  // namespace

int main(int argc, char** argv) {
    const char* host = "127.0.0.1";
    int port = 0;
    int watchdog_ms = 0;
    int cpu_core = -1;
    bool enable_rt = false;
    bool wcet_report = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--watchdog-ms") == 0 && i + 1 < argc) {
            watchdog_ms = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--cpu") == 0 && i + 1 < argc) {
            cpu_core = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--rt") == 0) {
            enable_rt = true;
        } else if (std::strcmp(argv[i], "--wcet-report") == 0) {
            wcet_report = true;
        }
    }

    fsw::rt_os::install_host_steady_clock();
    fsw::rt_os::RtConfigStatus rt_st{};
    if (enable_rt || cpu_core >= 0) {
        rt_st = fsw::rt_os::configure_realtime_process(enable_rt ? 80 : 0, cpu_core, enable_rt);
    }
    g_wcet_hist.reset(5'000.0);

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
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        std::fprintf(stderr, "dm100_fsw_daemon: invalid host '%s'\n", host);
        if (wcet_report && g_wcet_hist.samples > 0u) {
        std::fprintf(
            stderr,
            "{\"wcet_samples\": %llu, \"p50_us\": %.2f, \"p95_us\": %.2f, \"p99_us\": %.2f, "
            "\"max_us\": %.2f, \"deadline_misses\": %llu}\n",
            static_cast<unsigned long long>(g_wcet_hist.samples),
            g_wcet_hist.p50_us(),
            g_wcet_hist.p95_us(),
            g_wcet_hist.p99_us(),
            g_wcet_hist.max_us,
            static_cast<unsigned long long>(g_wcet_hist.deadline_misses)
        );
    }

    close_sock(sock);
#if defined(_WIN32)
        WSACleanup();
#endif
        return 1;
    }

    if (bind(sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "dm100_fsw_daemon: bind() failed\n");
        if (wcet_report && g_wcet_hist.samples > 0u) {
        std::fprintf(
            stderr,
            "{\"wcet_samples\": %llu, \"p50_us\": %.2f, \"p95_us\": %.2f, \"p99_us\": %.2f, "
            "\"max_us\": %.2f, \"deadline_misses\": %llu}\n",
            static_cast<unsigned long long>(g_wcet_hist.samples),
            g_wcet_hist.p50_us(),
            g_wcet_hist.p95_us(),
            g_wcet_hist.p99_us(),
            g_wcet_hist.max_us,
            static_cast<unsigned long long>(g_wcet_hist.deadline_misses)
        );
    }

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
        "\"native_cpp\": true, \"abi\": %d, \"protocols\": [\"DM42\", \"DM43\"], "
        "\"rt_sched\": %s, \"watchdog_ms\": %d, \"native_admm_mpc\": true}\n",
        host,
        actual_port,
        get_pid_int(),
        fsw::fsw_abi_version(),
        rt_st.scheduler_applied ? "true" : "false",
        watchdog_ms
    );
    std::fflush(stdout);

    UdpSocketTransport transport{};
    transport.sock = sock;

    bool initialized = false;
    bool has_last_step_ack = false;
    std::uint32_t expected_seq = 0u;
    std::uint32_t last_step_seq = 0u;
    std::uint32_t seq_gaps_recovered = 0u;
    std::uint32_t watchdog_timeouts = 0u;
    std::array<std::uint8_t, sizeof(abi::UdpActuatorAckV42)> last_step_ack_bytes{};
    std::array<std::uint8_t, 2048> rx{};

    while (true) {
        std::size_t len = 0;
        const auto rstat = transport.recv_frame_timeout(rx.data(), rx.size(), watchdog_ms, len);
        if (rstat == fsw::rt::RecvStatus::Timeout) {
            ++watchdog_timeouts;
            if (watchdog_ms > 0 && watchdog_timeouts >= 4u) {
                break;  // Watchdog trip: peer silent for 4x timeout -> clean exit
            }
            continue;
        }
        if (rstat != fsw::rt::RecvStatus::Ok) {
            break;
        }
        watchdog_timeouts = 0u;
        const sockaddr_in& peer = transport.peer;
        if (len < abi::kUdpHeaderSize) {
            send_error(sock, peer, false, 0u, abi::UdpErrCode::Truncated);
            continue;
        }
        const abi::UdpFrameHeaderV42 hdr = abi::decode_header_le(rx.data());
        const bool is_v42 = (std::memcmp(hdr.magic, abi::kUdpWireMagic.data(), 4) == 0);
        const bool is_v43 = (std::memcmp(hdr.magic, abi::kUdpWireMagicV43.data(), 4) == 0);
        if (!is_v42 && !is_v43) {
            send_error(sock, peer, false, hdr.seq, abi::UdpErrCode::BadMagic);
            continue;
        }
        if (len - abi::kUdpHeaderSize != static_cast<std::size_t>(hdr.payload_len)) {
            send_error(sock, peer, is_v43, hdr.seq, abi::UdpErrCode::BadLength);
            continue;
        }
        const std::uint32_t calc_crc =
            is_v43 ? abi::udp_crc32c_frame_v43(
                         rx.data(), rx.data() + abi::kUdpHeaderSize, hdr.payload_len
                     )
                   : abi::udp_crc32(rx.data() + abi::kUdpHeaderSize, hdr.payload_len);
        if (calc_crc != hdr.crc32) {
            send_error(sock, peer, is_v43, hdr.seq, abi::UdpErrCode::BadCrc);
            continue;
        }

        const auto msg_type = static_cast<abi::UdpMsgType>(hdr.msg_type);
        if (msg_type == abi::UdpMsgType::ShutdownReq) {
            send_status_u32x4(
                sock, peer, is_v43, abi::UdpMsgType::ShutdownAck, hdr.seq, 1u, 0u, 1u,
                seq_gaps_recovered
            );
            break;
        }

        if (msg_type == abi::UdpMsgType::HeartbeatReq) {
            send_status_u32x4(
                sock, peer, is_v43, abi::UdpMsgType::HeartbeatAck, hdr.seq,
                initialized ? 1u : 0u, static_cast<std::uint32_t>(get_pid_int()),
                static_cast<std::uint32_t>(fsw::fsw_abi_version()),
                1u | (is_v43 ? 4u : 0u)
            );
            continue;
        }

        if (msg_type == abi::UdpMsgType::InitReq) {
            if (hdr.payload_len != sizeof(abi::UdpInitReqV42)) {
                send_error(sock, peer, is_v43, hdr.seq, abi::UdpErrCode::BadLength);
                continue;
            }
            abi::UdpInitReqV42 req{};
            if (!abi::decode_and_validate_init_req_le(rx.data() + abi::kUdpHeaderSize, req)) {
                send_error(sock, peer, is_v43, hdr.seq, abi::UdpErrCode::NonFiniteFloat);
                continue;
            }
            if (req.abi_version != 0u &&
                static_cast<int>(req.abi_version) != fsw::fsw_abi_version()) {
                send_error(sock, peer, is_v43, hdr.seq, abi::UdpErrCode::AbiMismatch);
                continue;
            }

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
            if (req.sep_min_speed_m_s > 0.0) {
                veh.ascent_separation_min_speed_m_s = req.sep_min_speed_m_s;
            }
            veh.use_v43_hoverslam_sep = (req.bool_flags & abi::kInitUseV43HoverslamSep) != 0u;
            veh.use_v50_full_thermo_tvc = (req.bool_flags & abi::kInitUseV50FullThermoTvc) != 0u;
            veh.use_v60_core_physics = (req.bool_flags & abi::kInitUseV60CorePhysics) != 0u;

            g_atmo_lut.init(
                req.sea_level_temp_k,
                req.sea_level_press_pa,
                req.density_scale,
                req.upper_air_density_scale
            );

            std::size_t n_knots = static_cast<std::size_t>(
                std::clamp<int>(req.wind_n_knots, 0, static_cast<int>(abi::kUdpMaxWindKnots))
            );
            std::array<double, abi::kUdpMaxWindKnots> zx{}, wx{}, zy{}, wy{};
            for (std::size_t k = 0; k < n_knots; ++k) {
                zx[k] = req.wind_zx[k];
                wx[k] = req.wind_wx[k];
                zy[k] = req.wind_zy[k];
                wy[k] = req.wind_wy[k];
            }
            if (n_knots == 0) {
                n_knots = 2;
                zx[0] = 0.0;
                zx[1] = 20'000.0;
                zy[0] = 0.0;
                zy[1] = 20'000.0;
            }
            const double zz_def[2] = {0.0, 20'000.0};
            const double wz_def[2] = {0.0, 0.0};
            g_wind_lut.init_from_spans(
                zx.data(), wx.data(), n_knots,
                zy.data(), wy.data(), n_knots,
                zz_def, wz_def, 2,
                true, 0.0, 0.0, 10.0, 0.0, 0.0, 1.0, 0.0, 1.0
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
            gv2.use_strapdown_mekf = (bf & abi::kInitUseStrapdownMekf) != 0u;
            gv2.use_ground_effect_feedforward = (bf & abi::kInitUseGroundEffectFf) != 0u;
            gv2.use_ullage_sequencer = (bf & abi::kInitUseUllageSeq) != 0u;
            gv2.use_sensor_fdir = (bf & abi::kInitUseSensorFdir) != 0u;
            gv2.use_dual_tank_mass_props = (bf & abi::kInitUseDualTank) != 0u;
            gv2.use_chopstick_catch = (bf & abi::kInitUseCatchTower) != 0u;
            gv2.use_native_cpp_mpc = (bf & abi::kInitUseNativeCppMpc) != 0u;
            gv2.use_3rate_avionics = (bf & abi::kInitUse3RateAvionics) != 0u;
            gv2.use_v65_allocator = (bf & abi::kInitUseV65Allocator) != 0u;
            gv2.use_v65_numerical_hardening = (bf & abi::kInitUseV65NumHardening) != 0u;
            gv2.use_v65_thermo_prop = (bf & abi::kInitUseV65ThermoProp) != 0u;
            gv2.use_v65_smooth_gnc = (bf & abi::kInitUseV65SmoothGnc) != 0u;
            gv2.use_v65_autonomy_fdir = (bf & abi::kInitUseV65AutonomyFdir) != 0u;
            gv2.use_v70_ground_vortex_ff = (bf & abi::kInitUseV70GroundVortexFf) != 0u;
            gv2.use_v82_zerohover_glide = (bf & abi::kInitUseV82ZeroHoverGlide) != 0u;
            if (gv2.use_v82_zerohover_glide) {
                veh.fin_deflection_limit_deg = 30.0;
            }
            // Standalone native daemon enables pure C++20 5 Hz ADMM MPC when requested (0% Python!)
            gv2.use_online_mpc = gv2.use_native_cpp_mpc;
            gv2.asds_anchor_xy_m = {req.asds_anchor_x_m, req.asds_anchor_y_m};
            gv2.asds_deck_mean_z_m = req.asds_deck_mean_z_m;
            gv2.asds_rtls_min_prop_kg = req.asds_rtls_min_prop_kg;
            gv2.launch_azimuth_deg = req.launch_azimuth_deg;
            gv2.srp_nominal_eta = req.srp_nominal_eta;
            gv2.hold_down_duration_s = req.hold_down_duration_s;
            gv2.rl_mode = static_cast<abi::RlModeId>(req.rl_mode <= 2u ? req.rl_mode : 0u);

            const std::size_t n_sos = static_cast<std::size_t>(std::clamp<int>(req.sos_n_sections, 0, 2));
            std::array<std::array<double, 6>, 2> sos_a{}, sos_b{};
            std::array<std::array<double, 2>, 2> zi_a{}, zi_b{};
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

            g_ctrl.init_zero_heap(
                veh,
                &g_atmo_lut,
                &g_wind_lut,
                req.latitude_deg,
                (bf & abi::kInitCoriolis) != 0u,
                (bf & abi::kInitPlanarCoriolis) != 0u,
                sc,
                gs,
                gv2,
                sos_a.data(),
                n_sos,
                sos_b.data(),
                n_sos,
                zi_a.data(),
                n_sos,
                zi_b.data(),
                n_sos,
                nullptr
            );
            initialized = true;
            has_last_step_ack = false;
            seq_gaps_recovered = 0u;
            expected_seq = hdr.seq + 1u;

            send_status_u32x4(
                sock, peer, is_v43, abi::UdpMsgType::InitAck, hdr.seq, 1u,
                static_cast<std::uint32_t>(get_pid_int()),
                static_cast<std::uint32_t>(fsw::fsw_abi_version()), 1u | (is_v43 ? 4u : 0u)
            );
            continue;
        }

        if (msg_type == abi::UdpMsgType::StepReq) {
            if (!initialized) {
                send_error(sock, peer, is_v43, hdr.seq, abi::UdpErrCode::NotInitialized);
                continue;
            }
            if (hdr.payload_len != sizeof(abi::UdpTelemetryV42)) {
                send_error(sock, peer, is_v43, hdr.seq, abi::UdpErrCode::BadLength);
                continue;
            }
            // L14.4: Duplicate retransmit -> replay cached StepAck without double-stepping FSW
            if (is_v43 && has_last_step_ack && hdr.seq == last_step_seq) {
                (void)send_raw_frame(
                    sock, peer, is_v43, abi::UdpMsgType::StepAck, hdr.seq,
                    last_step_ack_bytes.data(), last_step_ack_bytes.size()
                );
                continue;
            }
            // L14.4: Bounded forward drop recovery on DM43 (gap 1..3 packets); strict on DM42
            if (hdr.seq != expected_seq) {
                if (is_v43 && hdr.seq > expected_seq && hdr.seq <= expected_seq + 3u) {
                    seq_gaps_recovered += (hdr.seq - expected_seq);
                    expected_seq = hdr.seq;
                } else {
                    send_error(sock, peer, is_v43, hdr.seq, abi::UdpErrCode::OutOfOrderSeq);
                    continue;
                }
            }
            abi::UdpTelemetryV42 wire_pkt{};
            if (!abi::decode_and_validate_telemetry_le(
                    rx.data() + abi::kUdpHeaderSize, wire_pkt
                )) {
                send_error(sock, peer, is_v43, hdr.seq, abi::UdpErrCode::NonFiniteFloat);
                continue;
            }
            const abi::TelemetryPacket3DCpp pkt = abi::decode_telemetry_v42(wire_pkt);

            const std::uint64_t t0_ns = fsw::rt::monotonic_ns();
            const abi::ActuatorCommand3DCpp cmd = g_ctrl.step(pkt);
            const std::uint64_t t1_ns = fsw::rt::monotonic_ns();
            const double fsw_us = fsw::rt::elapsed_us(t0_ns, t1_ns);
            const double fsw_ms = fsw_us * 1e-3;
            g_wcet_hist.record_us(fsw_us);

            last_step_seq = hdr.seq;
            expected_seq = hdr.seq + 1u;
            abi::UdpActuatorAckV42 ack =
                abi::encode_actuator_v42(cmd, g_ctrl.last_diag, fsw_ms);
            ack.reserved_u0 = seq_gaps_recovered;
            abi::encode_actuator_ack_le(ack, last_step_ack_bytes.data());
            has_last_step_ack = true;
            (void)send_raw_frame(
                sock, peer, is_v43, abi::UdpMsgType::StepAck, hdr.seq,
                last_step_ack_bytes.data(), last_step_ack_bytes.size()
            );
            continue;
        }

        send_error(sock, peer, is_v43, hdr.seq, abi::UdpErrCode::UnknownMsg);
    }

    if (wcet_report && g_wcet_hist.samples > 0u) {
        std::fprintf(
            stderr,
            "{\"wcet_samples\": %llu, \"p50_us\": %.2f, \"p95_us\": %.2f, \"p99_us\": %.2f, "
            "\"max_us\": %.2f, \"deadline_misses\": %llu}\n",
            static_cast<unsigned long long>(g_wcet_hist.samples),
            g_wcet_hist.p50_us(),
            g_wcet_hist.p95_us(),
            g_wcet_hist.p99_us(),
            g_wcet_hist.max_us,
            static_cast<unsigned long long>(g_wcet_hist.deadline_misses)
        );
    }

    close_sock(sock);
#if defined(_WIN32)
    WSACleanup();
#endif
    return 0;
}
