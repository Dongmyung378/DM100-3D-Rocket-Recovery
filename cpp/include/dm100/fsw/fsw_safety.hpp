#pragma once

/// JPL Power-of-10 Flight Software Safety & Static Capacity Bounds (v6.0.0 L14.2 / L14.3).
///
/// Pure C++20 header with ZERO dynamic memory allocation, ZERO OS/Python/MuJoCo dependencies.

#include <atomic>
#include <cmath>
#include <cstddef>

namespace dm100::fsw {

// Fixed compile-time upper bounds (JPL Power-of-10 Rule 2 & Rule 3)
inline constexpr std::size_t kMaxSosSections = 16;
inline constexpr std::size_t kMaxAtmoLutEntries = 2048;
inline constexpr std::size_t kMaxWindKnots = 64;
inline constexpr int kMaxPeakQSteps = 700;
inline constexpr int kMaxIipPredSteps = 4096;
inline constexpr int kMaxHoverslamSteps = 512;

/// Thread-safe monotonic assertion violation counter for flight-safe non-aborting assertions.
inline std::atomic<std::size_t>& fsw_assert_violation_counter() noexcept {
    static std::atomic<std::size_t> counter{0};
    return counter;
}

[[nodiscard]] inline std::size_t fsw_assert_violation_count() noexcept {
    return fsw_assert_violation_counter().load(std::memory_order_relaxed);
}

inline void reset_fsw_assert_violation_count() noexcept {
    fsw_assert_violation_counter().store(0, std::memory_order_relaxed);
}

inline bool record_fsw_assert_check(bool cond) noexcept {
    if (!cond) {
        fsw_assert_violation_counter().fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

[[nodiscard]] inline bool all_finite_ptr(const double* ptr, std::size_t n) noexcept {
    if (n == 0) return true;
    if (ptr == nullptr) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ptr[i])) return false;
    }
    return true;
}

}  // namespace dm100::fsw

#define DM100_FSW_ASSERT(cond) (::dm100::fsw::record_fsw_assert_check(static_cast<bool>(cond)))
