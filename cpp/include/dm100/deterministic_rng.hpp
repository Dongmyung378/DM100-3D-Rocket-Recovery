#pragma once

/// L15.5 Cross-Platform Bit-Exact Deterministic Counter PRNG (Philox4x64-10).
///
/// Strictly IEEE-754 float64, zero dynamic memory allocation, zero OS libstdc++/MSVC
/// `std::normal_distribution` divergence. Produces identical 64-bit integer and double
/// sequences on Windows MSVC, Linux GCC/Clang, macOS Apple Silicon (ARM64), and x86_64.

#include <array>
#include <cmath>
#include <cstdint>
#include <utility>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace dm100::rng {

inline constexpr std::uint64_t kPhiloxM4x64_0 = 0xD2E7470EE14C6C93ULL;
inline constexpr std::uint64_t kPhiloxM4x64_1 = 0xCA5A826395121157ULL;
inline constexpr std::uint64_t kPhiloxW64_0 = 0x9E3779B97F4A7C15ULL;
inline constexpr std::uint64_t kPhiloxW64_1 = 0xBB67AE8584CAA73BULL;

/// Portable exact 64x64 -> 128-bit unsigned multiplication returning {lo, hi}.
[[nodiscard]] inline std::pair<std::uint64_t, std::uint64_t> mulhilo64(
    std::uint64_t a, std::uint64_t b
) noexcept {
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 p =
        static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    return {static_cast<std::uint64_t>(p), static_cast<std::uint64_t>(p >> 64)};
#elif defined(_MSC_VER) && defined(_M_X64)
    std::uint64_t hi = 0;
    const std::uint64_t lo = _umul128(a, b, &hi);
    return {lo, hi};
#else
    const std::uint64_t a0 = a & 0xFFFFFFFFULL;
    const std::uint64_t a1 = a >> 32;
    const std::uint64_t b0 = b & 0xFFFFFFFFULL;
    const std::uint64_t b1 = b >> 32;
    const std::uint64_t p00 = a0 * b0;
    const std::uint64_t p01 = a0 * b1;
    const std::uint64_t p10 = a1 * b0;
    const std::uint64_t p11 = a1 * b1;
    const std::uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    const std::uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    const std::uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return {lo, hi};
#endif
}

[[nodiscard]] inline std::array<std::uint64_t, 4> philox4x64_10_block(
    std::array<std::uint64_t, 4> ctr, std::array<std::uint64_t, 2> key
) noexcept {
    for (int r = 0; r < 10; ++r) {
        const auto [lo0, hi0] = mulhilo64(kPhiloxM4x64_0, ctr[0]);
        const auto [lo1, hi1] = mulhilo64(kPhiloxM4x64_1, ctr[2]);
        const std::array<std::uint64_t, 4> nxt{
            hi1 ^ ctr[1] ^ key[0],
            lo1,
            hi0 ^ ctr[3] ^ key[1],
            lo0,
        };
        ctr = nxt;
        key[0] += kPhiloxW64_0;
        key[1] += kPhiloxW64_1;
    }
    return ctr;
}

/// Deterministic counter-based Philox4x64-10 PRNG with exact Box-Muller normal draws.
class Philox4x64Rng {
public:
    explicit Philox4x64Rng(std::uint64_t seed = 0ULL, std::uint64_t stream_id = 0ULL) noexcept {
        reset(seed, stream_id);
    }

    void reset(std::uint64_t seed, std::uint64_t stream_id = 0ULL) noexcept {
        key_ = {seed, stream_id};
        ctr_ = {0ULL, 0ULL, 0ULL, 0ULL};
        buf_idx_ = 4;
        has_spare_normal_ = false;
        spare_normal_ = 0.0;
    }

    [[nodiscard]] std::uint64_t next_u64() noexcept {
        if (buf_idx_ >= 4) {
            buf_ = philox4x64_10_block(ctr_, key_);
            ++ctr_[0];
            if (ctr_[0] == 0ULL) {
                ++ctr_[1];
            }
            buf_idx_ = 0;
        }
        return buf_[buf_idx_++];
    }

    /// Exact 53-bit dyadic uniform double in `[0, 1)`.
    [[nodiscard]] double next_uniform() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    /// Deterministic standard normal `N(0, 1)` via polar-safe Box-Muller transform.
    [[nodiscard]] double next_normal() noexcept {
        if (has_spare_normal_) {
            has_spare_normal_ = false;
            return spare_normal_;
        }
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        // Map u1 strictly into (0, 1] so log(u1) is always finite without rejection-loop drift.
        const double u1 = (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        const double u2 = next_uniform();
        const double mag = std::sqrt(-2.0 * std::log(u1));
        const double ang = kTwoPi * u2;
        spare_normal_ = mag * std::sin(ang);
        has_spare_normal_ = true;
        return mag * std::cos(ang);
    }

private:
    std::array<std::uint64_t, 2> key_{0ULL, 0ULL};
    std::array<std::uint64_t, 4> ctr_{0ULL, 0ULL, 0ULL, 0ULL};
    std::array<std::uint64_t, 4> buf_{0ULL, 0ULL, 0ULL, 0ULL};
    std::size_t buf_idx_{4};
    bool has_spare_normal_{false};
    double spare_normal_{0.0};
};

}  // namespace dm100::rng
