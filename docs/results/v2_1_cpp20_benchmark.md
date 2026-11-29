# DM100 3D v2.1.0 — C++20 Core Port & Kaggle CPU Benchmark Report

## 1. Executive Summary

`v2.1.0` ports the hot 6DOF physics, dynamics, sensor-filtering, estimation, allocation, and trajectory-prediction kernels of DM100 3D into **zero-external-dependency ISO C++20** (`__cplusplus == 202002L`) compiled via `scikit-build-core` + `nanobind` (`STABLE_ABI`, `NB_STATIC`), while preserving the frozen Python `v2.0.0` implementation behind `DM100_BACKEND=auto|cpp|python` as an always-available Golden Reference oracle.

Across **198 full ~575 s closed-loop 6DOF flights** executed on **free Kaggle CPU (4 vCPU/kernel, 0 GPU quota)** under strict IEEE-754 `float64` semantics (`-O3 -fno-fast-math` on Linux GCC; `/O2 /fp:precise` on Windows MSVC):

| Benchmark Campaign | Scope & Seeds | Pass/Fail Parity | Median Landing Diff | Max Peak-Q Diff | Python Time | C++20 Time | Measured Speedup |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kaggle `mc-1000` (Shards 0–2/20)** | 150 full flights vs `v2.0.0` archive (exact seeds) | **`149/150 == 149/150`** (`0` mismatches) | **`8.07 × 10⁻¹⁰ m`** (0.81 nm) | **`5.82 × 10⁻¹¹ Pa`** | `459.23 s/flight` (`19.13 CPU-h`) | **`90.68 s/flight`** (`3.78 CPU-h`) | **`5.06×`** (`4.52×–6.21×` by shard) |
| **Kaggle `edge-v2` Same-Commit A/B** | 48 worst-corner & fault flights (`5b7b72c`, `--shards 1`) | **`45/48 == 45/48`** (`0` mismatches) | **`2.96 × 10⁻¹¹ m`** (29.6 pm) | **`4.37 × 10⁻¹¹ Pa`** | `80.22 min` wall (`395.34 s/flight`) | **`18.12 min`** wall (`90.11 s/flight`) | **`4.43×`** wall (`4.39×` CPU) |
| **Local RTLS IIP Rollout (`30×`)** | `predict_rtls_iip_3d` (up to 1,450 RK steps) | Exact | **`0.000e+00 m`** | — | — | — | **`46.9×`** |
| **Local 600-Tick Ascent Slice** | Full `physics_v2=full`, `gnc_v2=full` | Exact | **`4.76 × 10⁻¹⁶ m`** | — | — | — | **`2.49×`** |

- **Projected 1,000-flight `mc-1000` campaign cost**: drops from **`123.58 CPU-h`** (`v2.0.0` Python archive) to **`~25.2 CPU-h`** (**~98 CPU-hours saved** per campaign); a 20-shard parallel Kaggle run drops from **~95 min** to **~20 min**.
- **Zero C++20 build penalty on Kaggle**: compiling `_dm100_cpp` from source on Kaggle Linux GCC takes **~48–52 s** total (including dependency install), virtually identical to Python's `50.7 s` container setup.

---

## 2. C++20 Architecture & Ported Kernels

Total C++20 codebase: **12 header-only modules + 1 `nanobind` binding unit (`4,406` LOC)**, zero third-party C++ libraries (all small linear algebra is fixed-size stack-allocated `Vec2/3/4/7`, `Mat3`, `Mat<R,C>` with scale-invariant partial pivoting).

| Module | LOC | Ported Kernels | Python Integration |
| --- | ---: | --- | --- |
| `cpp/include/dm100/linalg.hpp` | 193 | Fixed-size `Vec`/`Mat`, exact WGS84/ISA constants (`kRAir=287.05287`, `kOmegaEarth=7.292115e-5`, `kG0=9.80665`), scale-invariant `solve_3x3` / `invert_3x3` | Shared across all C++20 headers |
| `cpp/include/dm100/coords.hpp` | 187 | Quaternion ops, rotation matrices, `tilt_angle_rad`, `roll_angle_rad`, `com_to_base_pos_enu`, `base_to_com_pos_enu`, fused `com_state_from_base`, `pointing_dir_to_quat_wxyz` | `coords.py`, `plant_mujoco.py`, `guidance_3d.py` |
| `cpp/include/dm100/earth_wgs84.hpp` | 96 | `fast_gravity`, `wgs84_radii_of_curvature`, `wgs84_normal_gravity`, `wgs84_coriolis_and_transport_enu`, `eci_j2_gravity` | `physics/earth_wgs84.py`, `plant_mujoco.py` |
| `cpp/include/dm100/atmosphere_wind.hpp` | 232 | `AtmosphereLUTCORE`, `Wind3DLUTCORE` (binary-search LUT interpolation) | `physics/atmosphere_3d.py` |
| `cpp/include/dm100/forces_3d.hpp` | 436 | `compute_body_aero_3d`, `compute_fins_aero_3d`, `compute_coriolis_and_centrifugal_3d`, fused `compute_forces_and_torques_3d` (O(1) `id(vehicle)` cache) | `physics/forces_3d.py` |
| `cpp/include/dm100/flex_3d.hpp` | 362 | `free_free_mode_eval`, 16-pt Gauss-Legendre `compute_flex_modal_properties`, 500 Hz exact exponential oscillator `step_flex_body_3d` | `physics/flex_3d.py` |
| `cpp/include/dm100/slosh_3d.hpp` | 453 | `slosh_body_offset_3d`, `slosh_3d_response`, `dual_slosh_body_offset_3d`, coupled 3×3 `dual_slosh_3d_response` (O(1) `id(settings)` cache) | `physics/slosh_3d.py` |
| `cpp/include/dm100/srp_ge_feed.hpp` | 338 | `feed_rates`, `compute_ground_effect_3d`, SRP interference kernels, `ImuFilter500HzCpp` (`step` + fused `step_batch` preserving PCG64 RNG stream) | `feed_3d.py`, `ground_effect_3d.py`, `srp_3d.py`, `sensors_v2.py` |
| `cpp/include/dm100/gnc/notch_filter.hpp` | 92 | `StructuralFilter3DCpp` (4th-order Elliptic P/Y + Roll bypass biquad cascade) | `gnc/notch_filter.py` |
| `cpp/include/dm100/gnc/mekf.hpp` | 416 | Stack 15×15 `mekf_strapdown_propagate`, `mekf_v1_propagate_cov`, scale-invariant Joseph-form `mekf_joseph_update` (`m=1,3,6,9`) | `gnc/mekf.py` |
| `cpp/include/dm100/gnc/allocation_3d.hpp` | 145 | Scale-invariant active-set `solve_small_box_qp` (`m ≤ 3`) with partial pivoting | `gnc/allocation_3d.py` |
| `cpp/include/dm100/gnc/trajectory_pred.hpp` | 295 | `predict_unpowered_peak_q_3d` (700 steps), `predict_rtls_iip_3d` (up to 1,450 steps) | `gnc/guidance_3d.py` |
| `cpp/src/bindings.cpp` | 1,161 | `nanobind` C++20 module `_dm100_cpp` (`__cpp_standard__ == 202002`) | `src/dm100_3d/_backend.py` |

### IEEE-754 Strictness & Numerical Hardening
- **No `-ffast-math`**: CMake enforces `-O3 -fno-fast-math` (GCC/Clang) and `/O2 /fp:precise` (MSVC) so floating-point contraction, NaN/Inf handling, and rounding match IEEE-754 `float64`.
- **Scale-Invariant Linear Solvers (`dc0dd51`)**: Early Kaggle verification caught a subtle scale-dependent singularity cutoff (`1e-18`) in the 2×2 QP linear solver during low-`q` Fin-Jam regimes (`H ~ 1e-10`, `det ~ 1e-20`). All 2×2 / 3×3 / `m×m` linear solvers across `linalg.hpp`, `allocation_3d.hpp`, and `mekf.hpp` were hardened to use partial pivoting with scale-relative thresholds (`1e-30 * scale`), backed by regression tests at scales `1.0`, `1e-10`, and `1e-14` in `tests/test_cpp20_equivalence.py`.
- **Amdahl Floor**: Remaining runtime (~18–22% of the Python baseline) is dominated by already-native **MuJoCo C `mj_step`** physics stepping, **Clarabel Rust** online 2 Hz SOCP/MPC solves, and outer Python mission-state orchestration.

---

## 3. Detailed Kaggle CPU Benchmark Results

### 3.1 `mc-1000` (Shards 0, 1, 2 of 20 — 150 Flights vs Frozen `v2.0.0` Python Archive)

Each shard runs 50 exact-seed 54-scalar LHS cases (`physics_v2=full`, `gnc_v2=full`, `workers=4`) on Kaggle CPU (`__cpp_standard__ = 202002`) and is compared case-by-case against `docs/results/validation_3d_m4_mc1000.json`:

| Shard | Cases | Pass Parity (`v2.0.0` vs `v2.1.0`) | Python Mean (`s`) | C++20 Mean (`s`) | Eval Wall (`min`) | Speedup |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| Shard `0 / 20` | 50 | `50/50 == 50/50` | `430.68` | `95.29` | `20.39` | `4.52×` |
| Shard `1 / 20` | 50 | `50/50 == 50/50` | `505.72` | `81.44` | `17.42` | **`6.21×`** |
| Shard `2 / 20` | 50 | `49/50 == 49/50` | `441.28` | `95.33` | `20.40` | `4.63×` |
| **Total (150 flights)** | **150** | **`149/150 == 149/150`** (`0` mismatches) | **`459.23`** (`19.13 CPU-h`) | **`90.68`** (`3.78 CPU-h`) | **`17.4–20.4` / shard** | **`5.06×`** |

**Full-Flight Numerical Parity (`|C++20 - Python v2.0.0|` across all 150 ~575 s flights)**:

| Metric | Median `|Δ|` | `p95 |Δ|` | Max `|Δ|` | Notes |
| --- | ---: | ---: | ---: | --- |
| `position_error_m` | `8.068e-10 m` | `1.981e-03 m` | `6.634e-02 m` | `137/150` cases `< 10⁻⁶ m`; worst case `0.232 → 0.165 m` (PASS, limit `2.0 m`) |
| `vertical_foot_speed_m_s` | `8.385e-10 m/s` | `2.163e-03 m/s` | `4.623e-02 m/s` | All passing cases identical pass/fail verdict |
| `horizontal_foot_speed_m_s` | `1.303e-09 m/s` | `1.124e-02 m/s` | `7.043e-02 m/s` | — |
| `tilt_deg` | `2.255e-09 deg` | `1.300e-02 deg` | `1.282e-01 deg` | — |
| `peak_dynamic_pressure_pa` | `1.091e-11 Pa` | `3.638e-11 Pa` | `5.821e-11 Pa` | Sub-nanopascal agreement on ~30 kPa peak-Q |
| `peak_heat_flux_w_m2` | `4.547e-11 W/m²` | `2.337e-09 W/m²` | `2.150e-08 W/m²` | ~13.9 kW/m² entry heat flux |
| `main_remaining_kg` | `3.522e-09 kg` | `8.777e-01 kg` | `4.409e+00 kg` | Driven by 1-tick burn-cutoff crossings on 7 cases |
| `touchdown_time_s` | `0.000e+00 s` | `3.150e-02 s` | `1.640e-01 s` | `0`-tick median difference over ~572 s flight |

The single failing case in shards 0–2 (`mc1000-r04-c042`) matched identically in both backends (`['engine_off_standing']`, `position_error_m = 0.0286 m`).

### 3.2 `edge-v2` Same-Commit A/B (48 Flights, Commit `5b7b72c`, `--shards 1`)

Both `DM100_BACKEND=python` and `DM100_BACKEND=cpp` ran the exact same 48-case `edge-v2` suite in single-shard mode (`workers=4`, identical `sensor_seed` indexing):

- **Wall-clock (4 workers)**: `4,813.1 s` (**`80.22 min`**) Python → `1,086.9 s` (**`18.12 min`**) C++20 (**`4.43×` faster**; total kernel including setup & C++20 build `81.20 min → 19.03 min`).
- **Per-flight CPU time**: mean `395.34 s` (`5.27 CPU-h`) Python → `90.11 s` (`1.20 CPU-h`) C++20 (**`4.39×` mean**, `4.44×` median, `3.19×–4.74×` range).
- **Parity**: **`45/48 == 45/48`** (`0` pass/fail mismatches; exact same 3 failures `edgev2-34`, `edgev2-39`, `edgev2-47` with identical criteria). **`46/48` cases** matched to `< 10⁻⁶ m`; median `|Δ position_error_m| = 2.962e-11 m`, `p95 = 1.277e-08 m`, max `|Δ peak_q| = 4.366e-11 Pa`, median & `p95` `|Δ touchdown_time_s| = 0.000 s`.

---

## 4. Usage & Verification Commands

```bash
# Default ('auto'): uses compiled C++20 _dm100_cpp extension, falls back to Python if absent
pytest -m "not slow"

# Explicit backend selection (e.g., Golden Reference A/B verification)
DM100_BACKEND=cpp    pytest -m "not slow"   # 86/86 passed (~14 s)
DM100_BACKEND=python pytest -m "not slow"   # 86/86 passed (~20 s)

# Kaggle CPU sharded benchmark with backend selector
python scripts/kaggle/push_kaggle_shards.py --suite mc-1000 --shards 20 --backend cpp
```

GitHub Actions CI (`.github/workflows/ci.yml`) compiles `_dm100_cpp` from source on Linux GCC across Python `3.12` & `3.13` and runs the full Tier-1 suite under **both** `DM100_BACKEND=cpp` and `DM100_BACKEND=python`.
