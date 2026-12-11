#pragma once

/// DM100 3D v6.5.0 Host OS Real-Time Support Layer (`L14.5`).
///
/// Strictly OUTSIDE `dm100_fsw` core headers: included ONLY by hosted executables/bindings
/// (`fsw_sil_daemon.cpp`, `bindings_v22.cpp`, host tests). Never included by `fsw_guidance.hpp`.
/// Provides:
///   - `install_host_steady_clock()` connecting `std::chrono::steady_clock` to `rt_platform.hpp`
///   - `configure_realtime_process()` (Linux `SCHED_FIFO` + `mlockall` + CPU affinity; Windows
///     `HIGH_PRIORITY_CLASS` + thread affinity)
///   - `set_socket_recv_timeout_ms()` (`SO_RCVTIMEO` hardware-like watchdog for SIL/HIL daemon)

#include <chrono>
#include <cstdint>

#include "dm100/fsw/rt_platform.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#endif

namespace dm100::fsw::rt_os {

struct RtConfigStatus {
    bool scheduler_applied{false};
    bool memory_locked{false};
    bool cpu_pinned{false};
};

[[nodiscard]] inline std::uint64_t host_steady_clock_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()
    );
}

inline void install_host_steady_clock() noexcept {
    rt::set_monotonic_clock(&host_steady_clock_ns);
}

/// Apply best-effort real-time scheduler priority, memory locking, and CPU core pinning.
[[nodiscard]] inline RtConfigStatus configure_realtime_process(
    int rt_priority = 80, int cpu_core = -1, bool lock_memory = true
) noexcept {
    RtConfigStatus st{};
#if defined(_WIN32)
    (void)rt_priority;
    (void)lock_memory;
    if (SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) != 0) {
        st.scheduler_applied = true;
    }
    if (cpu_core >= 0 && cpu_core < 64) {
        const DWORD_PTR mask = static_cast<DWORD_PTR>(1ULL) << static_cast<unsigned>(cpu_core);
        if (SetThreadAffinityMask(GetCurrentThread(), mask) != 0) {
            st.cpu_pinned = true;
        }
    }
#elif defined(__linux__)
    if (rt_priority > 0) {
        sched_param sp{};
        sp.sched_priority = rt_priority;
        if (sched_setscheduler(0, SCHED_FIFO, &sp) == 0) {
            st.scheduler_applied = true;
        }
    }
    if (lock_memory) {
        if (mlockall(MCL_CURRENT | MCL_FUTURE) == 0) {
            st.memory_locked = true;
        }
    }
    if (cpu_core >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_core, &set);
        if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0) {
            st.cpu_pinned = true;
        }
    }
#else
    (void)rt_priority;
    (void)cpu_core;
    (void)lock_memory;
#endif
    return st;
}

/// Configure socket `SO_RCVTIMEO` watchdog timeout (0 disables timeout / blocks indefinitely).
#if defined(_WIN32)
inline bool set_socket_recv_timeout_ms(SOCKET sock, int timeout_ms) noexcept {
    const DWORD tv = (timeout_ms > 0) ? static_cast<DWORD>(timeout_ms) : 0u;
    return setsockopt(
               sock,
               SOL_SOCKET,
               SO_RCVTIMEO,
               reinterpret_cast<const char*>(&tv),
               static_cast<int>(sizeof(tv))
           ) == 0;
}
#else
inline bool set_socket_recv_timeout_ms(int sock, int timeout_ms) noexcept {
    timeval tv{};
    if (timeout_ms > 0) {
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
    }
    return setsockopt(
               sock,
               SOL_SOCKET,
               SO_RCVTIMEO,
               &tv,
               static_cast<socklen_t>(sizeof(tv))
           ) == 0;
}
#endif

}  // namespace dm100::fsw::rt_os
