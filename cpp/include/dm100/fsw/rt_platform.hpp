#pragma once

/// DM100 3D v6.5.0 Bare-Metal Real-Time Platform Abstraction Layer (`L14.5`).
///
/// Strictly belongs to `dm100_fsw`:
///   - ZERO `#include <chrono>`, ZERO OS headers, ZERO dynamic heap allocation.
///   - Provides a deterministic monotonic-clock function-pointer hook (bare-metal / RTOS / SIL).
///   - Provides a zero-heap fixed-bucket WCET latency histogram (`p50`, `p95`, `p99`, `max`,
///     deadline miss counter) for real-time 50 Hz / 200 Hz FSW certification.
///   - Provides an abstract `TransportInterface` supporting UDP/IPv4, SpaceWire, and CAN-FD.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace dm100::fsw::rt {

/// Monotonic clock hook returning elapsed nanoseconds (nullptr => deterministic 0 in bare-metal).
using MonotonicNsFn = std::uint64_t (*)() noexcept;

namespace detail {
inline MonotonicNsFn g_monotonic_ns_fn = nullptr;
}  // namespace detail

/// Install a platform-specific monotonic nanosecond clock hook (called by SIL/RTOS host at boot).
inline void set_monotonic_clock(MonotonicNsFn fn) noexcept {
    detail::g_monotonic_ns_fn = fn;
}

/// Read current monotonic time in nanoseconds (0 when running in strictly deterministic bare-metal).
[[nodiscard]] inline std::uint64_t monotonic_ns() noexcept {
    const MonotonicNsFn fn = detail::g_monotonic_ns_fn;
    return (fn != nullptr) ? fn() : 0u;
}

/// Elapsed milliseconds between two monotonic timestamps (clamped >= 0).
[[nodiscard]] inline double elapsed_ms(std::uint64_t t0_ns, std::uint64_t t1_ns) noexcept {
    if (t1_ns <= t0_ns) return 0.0;
    return static_cast<double>(t1_ns - t0_ns) * 1e-6;
}

/// Elapsed microseconds between two monotonic timestamps (clamped >= 0).
[[nodiscard]] inline double elapsed_us(std::uint64_t t0_ns, std::uint64_t t1_ns) noexcept {
    if (t1_ns <= t0_ns) return 0.0;
    return static_cast<double>(t1_ns - t0_ns) * 1e-3;
}

/// Zero-heap fixed-bucket WCET latency histogram for hard real-time deadline auditing.
///
/// Covers 0..64,000 us across 64 piecewise-linear buckets:
///   - Buckets [0..31]:   0..320 us    (10 us resolution — captures typical 50/200 Hz FSW ticks)
///   - Buckets [32..47]:  320..1920 us (100 us resolution — captures ADMM MPC / CBF peaks)
///   - Buckets [48..62]:  1920..16920 us (1000 us resolution — captures OS preemption spikes)
///   - Bucket  [63]:      >= 16920 us  (overflow tail)
struct WcetHistogramCpp {
    static constexpr std::size_t kNumBuckets = 64;

    std::array<std::uint64_t, kNumBuckets> buckets{};
    std::uint64_t samples{0};
    std::uint64_t deadline_misses{0};
    double deadline_us{5'000.0};  // 5 ms hard real-time budget for 200 Hz inner loop
    double min_us{1e18};
    double max_us{0.0};
    double sum_us{0.0};

    void reset(double new_deadline_us = 5'000.0) noexcept {
        buckets.fill(0u);
        samples = 0u;
        deadline_misses = 0u;
        deadline_us = (new_deadline_us > 0.0) ? new_deadline_us : 5'000.0;
        min_us = 1e18;
        max_us = 0.0;
        sum_us = 0.0;
    }

    [[nodiscard]] static std::size_t bucket_index(double us) noexcept {
        if (us <= 0.0) return 0u;
        if (us < 320.0) {
            return static_cast<std::size_t>(us / 10.0);
        }
        if (us < 1'920.0) {
            return 32u + static_cast<std::size_t>((us - 320.0) / 100.0);
        }
        if (us < 16'920.0) {
            return 48u + static_cast<std::size_t>((us - 1'920.0) / 1'000.0);
        }
        return kNumBuckets - 1u;
    }

    [[nodiscard]] static double bucket_upper_us(std::size_t idx) noexcept {
        if (idx < 32u) return static_cast<double>(idx + 1u) * 10.0;
        if (idx < 48u) return 320.0 + static_cast<double>(idx - 31u) * 100.0;
        if (idx < 63u) return 1'920.0 + static_cast<double>(idx - 47u) * 1'000.0;
        return 20'000.0;
    }

    void record_us(double us) noexcept {
        const double v = (us > 0.0) ? us : 0.0;
        ++samples;
        if (v < min_us) min_us = v;
        if (v > max_us) max_us = v;
        sum_us += v;
        if (v > deadline_us) ++deadline_misses;
        ++buckets[bucket_index(v)];
    }

    [[nodiscard]] double mean_us() const noexcept {
        return (samples > 0u) ? (sum_us / static_cast<double>(samples)) : 0.0;
    }

    [[nodiscard]] double percentile_us(double p) const noexcept {
        if (samples == 0u) return 0.0;
        const double pc = std::clamp(p, 0.0, 1.0);
        const std::uint64_t target =
            std::max<std::uint64_t>(1u, static_cast<std::uint64_t>(pc * static_cast<double>(samples) + 0.999999));
        std::uint64_t acc = 0u;
        for (std::size_t i = 0; i < kNumBuckets; ++i) {
            acc += buckets[i];
            if (acc >= target) {
                return std::min(max_us, bucket_upper_us(i));
            }
        }
        return max_us;
    }

    [[nodiscard]] double p50_us() const noexcept { return percentile_us(0.50); }
    [[nodiscard]] double p95_us() const noexcept { return percentile_us(0.95); }
    [[nodiscard]] double p99_us() const noexcept { return percentile_us(0.99); }
};

/// Flight-bus / HIL transport classification (UDP/IPv4 SIL, SpaceWire ECSS-E-ST-50-12C, CAN-FD).
enum class TransportKind : std::uint8_t {
    UdpIpv4 = 0,
    SpaceWire = 1,
    CanFd = 2,
};

enum class RecvStatus : std::uint8_t {
    Ok = 0,
    Timeout = 1,
    Error = 2,
};

/// Abstract zero-heap frame transport interface separating FSW protocol from physical bus/socket.
class TransportInterface {
public:
    virtual ~TransportInterface() = default;
    [[nodiscard]] virtual TransportKind kind() const noexcept = 0;
    [[nodiscard]] virtual bool send_frame(
        const std::uint8_t* data, std::size_t len
    ) noexcept = 0;
    [[nodiscard]] virtual RecvStatus recv_frame_timeout(
        std::uint8_t* buf, std::size_t cap, int timeout_ms, std::size_t& out_len
    ) noexcept = 0;
};

}  // namespace dm100::fsw::rt
