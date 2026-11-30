# DM100 3D v2.2.0 — Full C++20 50 Hz Simulation Engine & FSW/Plant SIL Isolation Report

## 1. Executive Summary

`v2.2.0` eliminates the Python outer 50 Hz simulation loop and enforces compile-time & runtime **Flight Software (FSW) / Plant SIL isolation**, porting the entire closed-loop 6DOF mission (~28,900 control ticks × 62,300+ RK4 MuJoCo steps) into **15,138 LOC of zero-external-dependency ISO C++20** (`__cplusplus == 202002L`) under strict IEEE-754 `float64` semantics (`-O3 -fno-fast-math` on Linux GCC; `/O2 /fp:precise` on Windows MSVC).

- **Architecture**:
  - **`dm100_fsw` (Static C++20 Library — `6,045` LOC)**: Pure FSW (`abi/*`, `fsw_fdir.hpp`, `fsw_allocator.hpp`, `fsw_estimator.hpp`, `fsw_guidance.hpp`, `fsw_lib.cpp`) compiled **without `<mujoco/mujoco.h>` or any `dm100/plant/*` header**, communicating strictly through POD wire packets (`TelemetryPacket3DCpp → ActuatorCommand3DCpp`).
  - **`dm100_plant` + Direct MuJoCo C-API Bridge (`3,353` LOC)**: Dynamic runtime symbol resolver (`mujoco.dll` / `dl_iterate_phdr` `libmujoco.so*` with `mjVERSION_HEADER == mj_version()` ABI guard), full 50 Hz episode runner (`episode_runner.hpp`), and chunked 4,096-double bit-exact NumPy PCG64 RNG streaming. Eliminates **~39.2 million Python calls per flight**, crossing Python only for 2 Hz Clarabel MPC (~38 calls), 1-shot Stage-2 orbit integration (1 call), and chunked RNG refills (~100 calls).
  - **Three-Tier Backend Selector**: `DM100_BACKEND=auto|cpp_full|cpp|cpp_kernels|python` preserves both `v2.1` hybrid kernels (`cpp_kernels`) and `v2.0` pure Python (`python`) as always-available Golden Reference oracles.
- **Measured Kaggle CPU Performance (`1,406` full closed-loop flights: `198` Phase A parity + `1,208` Phase B strict SIL V&V, 4 vCPU/kernel, `0` GPU quota)**:
  - **Mean full-flight time (`mc-1000`, `N = 1,000`)**: **`8.75 s/flight`** (`2.43 CPU-h` total for all 1,000 flights in a single ~10-minute 4-worker wave!) — **`11.5×` faster than `v2.1.1` C++ kernels** (`101.2 s/flight`) and **`50.9×` faster than `v2.0.0` Python** (`459.2 s/flight`, `123.58 CPU-h`).
  - **Phase A Golden Parity (`198 / 198` flights vs `v2.1.1`)**: **`100.00%` Pass/Fail & Outcome match**, median landing error diff **`3.10 × 10⁻¹¹ m` (31 pm)** on `edge-v2` and **`8.58 × 10⁻¹⁰ m` (0.86 nm)** on `mc-1000`.
  - **Phase B Strict SIL V&V (`strict_fsw_isolation=True`, default in `v2.2.0`, `1,208` flights)**: `mc-1000` **`997 / 1,000 (99.70%)`** (1-sided 95% CP LCB **`99.226%`**, `CEP50 = 0.0657 m`, `CEP95 = 0.1496 m`, `cat = 0`, `FP = 0`), `fault-mc-160` **`159 / 160 (99.38%)`** (S1–S3 `120/120`, S4 Fin-Jam `39/40 = 97.5%`, `cat = 0`), `edge-v2` **`47 / 48 (97.92%)`** (`cat = 0`).

---

## 2. Step-0 Profiling Data Gate & Amdahl Analysis (Kaggle CPU)

Before porting the outer loop, `scripts/profile_flight_3d.py` profiled full ~578 s `v2.1.1` (`DM100_BACKEND=cpp`) flights on Kaggle CPU (`edge3d-01-calm-nominal` and `edgev2-47-fin-jam-pos10-glide`) to measure exact component shares:

| Component (`edge3d-01-calm-nominal`, `577.9 s` flight) | Calls | Time (s) | Share (%) | Porting Action in `v2.2.0` |
| --- | ---: | ---: | ---: | --- |
| MuJoCo C API (`mj_step`, `mj_setConst`, `mj_contactForce`) | `88,197` | `5.39 s` | `5.49%` | Direct C-API bridge (`mujoco_c_bridge.hpp`), zero Python wrapper overhead |
| Clarabel Rust 2 Hz Online GFOLD MPC | `~38` | `0.067 s` | `0.07%` | Kept via `IMpcSolver` callback (0.07% share) |
| Existing `v2.1` `_dm100_cpp` C++20 Kernels | — | `0.410 s` | `0.42%` | Called directly in-process inside C++20 |
| **Python Outer Loop, Wrappers, GNC/FDIR/MEKF & NumPy** | **`~39.2M`** | **`92.26 s`** | **`94.02%`** | **Fully ported to `dm100_fsw` + `dm100_plant` (`episode_runner.hpp`)** |
| **Total (`v2.1.1` C++ Kernels)** | — | **`98.12 s`** | `100.0%` | **Amdahl Floor: `5.46 s` (`18.0×` theoretical ceiling)** |

**Result vs Prediction**: The Step-0 Data Gate predicted a realistic 4-worker shared-CPU target of `~7–12 s/flight` (`8×–14×` over `v2.1.1`). Actual `v2.2.0` production measurements across 1,406 flights achieved **`8.13–9.53 s/flight` (`10.6×–11.8×` over `v2.1.1`, `44×–52×` over `v2.0.0` Python)**.

---

## 3. Phase A Golden Reference Parity & Speedup Gate (`strict_fsw_isolation=False`)

All 198 Phase A flights executed on Kaggle CPU (`cpp_full`, commit `a4821ff`, `4 vCPU/kernel`) using exact global seeds matching the archived `v2.1.1` Golden Reference (`artifacts/kaggle_v211rel/`):

| Campaign | Cases | Pass/Fail Parity | Outcome Parity | Median `\|Δ pos_err\|` | Max `\|Δ peak_q\|` | `v2.1.1` Mean | **`v2.2.0` Mean** | Speedup vs `v2.1.1` | Speedup vs `v2.0.0` Py |
| --- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: |
| **`edge-v2`** | 48 | **`48/48 (100.0%)`** (`47/48`) | **`48/48`** | **`3.10 × 10⁻¹¹ m`** (31 pm) | `4.00 × 10⁻¹¹ Pa` | `105.61 s` | **`8.97 s`** | **`11.78×`** | **`44.1×`** |
| **`mc-1000` (Shards 1–3/20)** | 150 | **`150/150 (100.0%)`** (`148/150`) | **`150/150`** | **`8.58 × 10⁻¹⁰ m`** (0.86 nm) | `6.55 × 10⁻¹¹ Pa` | `101.16 s` | **`9.53 s`** | **`10.61×`** | **`48.2×`** |

- **Gate Verdict**: **PASS** on all criteria (100% Pass/Fail match, median `< 10⁻⁸ m`, mean `≤ 15 s/flight`).

---

## 4. Phase B Strict SIL Isolation & Full 1,208-Flight V&V (`strict_fsw_isolation=True`)

### 4.1 SIL Boundary Isolation Audit (6 Leaks Closed)
1. **Compile-time library separation**: CMake target `dm100_fsw` (`STATIC`) compiles `cpp/src/fsw_lib.cpp` with **zero MuJoCo include directories** and zero `dm100/plant/*` references, audited automatically in `tests/test_v22_full_engine.py`.
2. **Nominal FSW sensor specs**: Perturbed plant gyro/accel biases are stripped from `SensorConfig3D` passed into FSW (`gyro_bias_deg_s = (0, 0, 0)`, `accel_bias_m_s2 = (0, 0, 0)`).
3. **Chamber-pressure-derived throttle**: FSW `TelemetryPacket3D.engine_throttle` is derived strictly from noisy/delayed 7-engine chamber pressure sensors (`sum(p_c_i) / 7.0`), never truth `plant.engine_throttle`.
4. **Forecast-only environment**: FSW accesses only forecast atmosphere/wind LUTs (never perturbed plant atmosphere/wind or Dryden turbulence state).
5. **Typed wire & diagnostic channels**: Plant↔FSW exchange uses POD `TelemetryPacket3DCpp` / `ActuatorCommand3DCpp` and separate `FswDiagnosticsCpp` (zero private controller attribute peeking by Plant).
6. **Multi-body ready MuJoCo indexing**: `MuJoCoBodyBridge` uses `booster_qpos_adr` / `booster_dof_adr` instead of hardcoded `0:7` / `0:6` (prepared for `v2.3.0` `<freejoint>` ASDS barge).

### 4.2 Official 1,208-Flight Phase B V&V Results (Kaggle CPU, `cpp_full`, `strict_fsw_isolation=True`)

All 1,208 flights ran across our 4 fixed reusable Kaggle CPU workers (`dm100-3d-cpu-worker-0..3`) in **2.91 CPU-hours total** (~16 minutes wall-clock across all 3 suites):

| Campaign | Scope | `v2.1.1` Official | **`v2.2.0` Strict SIL** | Mean Time | Total CPU-h | Key Verified KPIs (`v2.2.0`) |
| --- | --- | :---: | :---: | ---: | ---: | --- |
| **Tier 1 CI Gates** | Bode CSI (9 regimes) + 3-backend tests | `91/91` (2 backends) | **`101/101` (3 backends)** | — | — | `cpp_full`, `cpp_kernels`, `python` all green; `dm100_fsw` SIL audit PASS |
| **Tier 2 `edge-v2`** | 48 worst-corner & fault cases | `47/48 (97.92%)` | **`47 / 48 (97.92%)`** | `9.22 s` | `0.12 h` | `10/10` EO & Fin-Jam PASS; `cat = 0`, `FP = 0` |
| **Tier 3A `mc-1000`** | `10×100` 54-scalar Replicated LHS | `997/1,000 (99.70%)` | **`997 / 1,000 (99.70%)`** | **`8.75 s`** | **`2.43 h`** | 1-sided 95% CP LCB = **`99.226%`**, `DEFF_bin = 0.780`, `DEFF_cont = 0.398`, **`CEP50 = 0.0657 m`**, **`CEP95 = 0.1496 m`**, **`CEP99 = 0.2121 m`**, `max_pass = 0.2759 m`, MPC WCET `17.37 ms`, `cat = 0`, `FP = 0` |
| **Tier 3B `fault-mc-160`** | `4×40` stratified FDIR faults | `159/160 (99.38%)` | **`159 / 160 (99.38%)`** | **`8.13 s`** | **`0.36 h`** | S1–S3 **`120/120 (100%)`**, S4 Fin-Jam **`39/40 (97.5%)`**, `cat = 0`, `FP = 0` |

Residual non-catastrophic `mc-1000` failures (`3/1,000`, `cat = 0`): `mc1000-r00-c020` (`angular_acceleration = 5.42°/s²`, `pos = 0.033 m`), `mc1000-r04-c042` (`engine_off_standing`, `2.39°` pad slope + aligned wind/Dryden corner), and `mc1000-r05-c016` (`touchdown` downrange `22.05 m`, upright & stable). Single residual `fault-mc-160` failure: `faultmc-s4-fin-jam-16` (`angular_acceleration`, `pos = 0.016 m`, `cat = 0`).

---

## 5. C++20 Codebase Inventory (`15,138` LOC Total)

| Layer | Modules | LOC | Role |
| --- | --- | ---: | --- |
| **ABI** | `abi/wire_types.hpp`, `abi/mass_properties.hpp` | `671` | POD telemetry/command wire types & dual-tank mass properties |
| **FSW (`dm100_fsw`)** | `fsw_fdir.hpp`, `fsw_allocator.hpp`, `fsw_estimator.hpp`, `fsw_guidance.hpp`, `fsw_lib.cpp` | `5,373` | Compile-time isolated FSW static library (zero MuJoCo headers) |
| **Physics & GNC Kernels** | `linalg`, `coords`, `earth_wgs84`, `atmosphere_wind`, `forces_3d`, `flex_3d`, `slosh_3d`, `srp_ge_feed`, `gnc/{allocation_3d,mekf,notch_filter,trajectory_pred}` | `3,273` | Strict IEEE-754 stack-allocated numerical kernels (`v2.1` + `v2.2`) |
| **Plant (`dm100_plant`)** | `mujoco_c_bridge.hpp`, `plant_physics_v2.hpp`, `episode_runner.hpp` | `3,353` | Direct MuJoCo C-API bridge, v2 physics/sensors/faults, 50 Hz episode runner |
| **`nanobind` Bindings** | `cpp/src/bindings.cpp`, `cpp/src/bindings_v22.cpp` | `2,467` | Python↔C++20 bindings (`STABLE_ABI`, `NB_STATIC`) |
| **Total** | **24 C++20 files** | **`15,138`** | Zero third-party C++ libraries |

---

## 6. Usage & Verification Commands

```bash
# Default ('auto'): runs full C++20 50 Hz engine with strict SIL isolation
pytest -m "not slow"

# Explicit 3-tier backend verification (Golden Reference A/B)
DM100_BACKEND=cpp_full    pytest -m "not slow"   # 101/101 passed
DM100_BACKEND=cpp_kernels pytest -m "not slow"   # 101/101 passed
DM100_BACKEND=python      pytest -m "not slow"   # 101/101 passed

# Sharded Kaggle CPU validation using the 4 fixed reusable worker slots
python scripts/kaggle/push_kaggle_shards.py --suite mc-1000 --shards 4 --worker-pool 4 --physics-v2-preset full --gnc-v2-preset full --backend cpp_full
```
