/// Compile-time SIL isolation translation unit for pure C++20 `dm100_fsw` static library.
///
/// CMake builds `dm100_fsw` WITHOUT MuJoCo include directories or Plant headers:
/// any accidental `#include <mujoco/mujoco.h>` or `dm100/plant/*` inside FSW headers
/// will fail compilation immediately at CI build time.

#include "dm100/abi/mass_properties.hpp"
#include "dm100/abi/wire_types.hpp"
#include "dm100/fsw/cbf_safety_filter.hpp"
#include "dm100/fsw/fsw_allocator.hpp"
#include "dm100/fsw/fsw_estimator.hpp"
#include "dm100/fsw/fsw_fdir.hpp"
#include "dm100/fsw/fsw_guidance.hpp"
#include "dm100/fsw/mlp_policy.hpp"
#include "dm100/fsw/wave_predictor.hpp"
#include "dm100/v40_nextgen.hpp"

namespace dm100::fsw {

int fsw_abi_version() noexcept {
    return 400;
}

std::size_t fsw_controller_sizeof() noexcept {
    return sizeof(RtlsController3DCpp);
}

}  // namespace dm100::fsw
