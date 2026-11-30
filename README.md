# DM100 3D v2.1.1 — C++20 Accelerated 6DOF Rocket Recovery, Hardened Causal FDIR, Online GFOLD MPC & UE 5.4 Cinematics

[![CI](https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery/actions/workflows/ci.yml/badge.svg)](https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery/actions/workflows/ci.yml)

High-fidelity 6DOF 3D orbital launch & RTLS booster recovery simulation (**ISO C++20 `nanobind` core — `4.4×–6.2×` faster full-flight CPU throughput, sub-nanometer IEEE-754 parity, 100% shard-invariant determinism**) and Unreal Engine 5.4 offline visualization suite. A 100 t Methalox two-stage launch vehicle injects a 1,800 kg payload into a **700 ± 15 km WGS84 $J_2$ circular orbit** while returning the 1st-stage booster under **flexible-body CSI bending**, **coupled dual-tank LOX/CH₄ slosh**, **supersonic retropropulsion (SRP) interference**, **30 s plasma GPS blackout**, **2.5° finite sloped landing pad**, **Engine-Out (`7→6` / `3→2`) & Huber-IRLS IMM Grid-Fin Jam causal FDIR**, and **2 Hz online Clarabel 3D log-mass GFOLD MPC**, rendered in **Unreal Engine 5.4 1080p 30 fps CFR** with a **SpaceX-style live telemetry HUD**.

| Stage 2 Vacuum Ignition & Exo-Atmospheric Flip (72.4 km) | Nightmare 2.5° Sloped Pad + 30 s GPS Blackout Landing |
| :---: | :---: |
| ![Stage 2 Separation & Flip](docs/media/v2_01_sep_stage2.jpg) | ![2.5 deg Sloped Pad Landing](docs/media/v2_02_nightmare_slope_pad.jpg) |
| **Ascent Engine-Out (`7→6`) Causal FDIR (66.4 km)** | **Grid-Fin Jam (`-8°`) + 2 Hz Online GFOLD MPC** |
| ![Engine-Out 7 to 6 FDIR](docs/media/v2_03_engine_out_6eng.jpg) | ![Fin Jam + GFOLD MPC](docs/media/v2_04_fin_jam_mpc_land.jpg) |

---

## Verified DM100 3D v2.1.1 Statistical V&V Campaign (1,208 Closed-Loop Kaggle CPU Flights)

All 1,208 `float64` RK4 closed-loop 6DOF flights (**1,000-case 54-scalar Replicated LHS `mc-1000`**, **160-case stratified `fault-mc-160`**, and **48-case `edge-v2`**) were executed on **free Kaggle CPU shards (4 vCPU/kernel, 0 GPU quota)** with **100% shard-invariant global sensor seeds**, strict plant/controller causality isolation (`TelemetryPacket3D → ActuatorCommand3D`), and **21 frozen aerospace safety criteria** (including structural tip deflection `≤ 0.18 m`, bending safety factor `≥ 1.25`, and full-flight roll `≤ 5.0°`).

| Campaign | Scope | `v2.0.0` | **`v2.1.1` Official** | Key Verified Metrics (`v2.1.1`) |
| --- | --- | :---: | :---: | --- |
| **Tier 1 CI Gates** | Bode CSI + dual-backend tests | 100% Green | **100% Green (`91/91`)** | All 9 flight regimes `GM ≥ 6 dB`, `PM ≥ 35°`, Flex `≤ -10 dB`; `cpp` & `python` dual CI; shard-invariant tests |
| **Tier 2 `edge-v2`** | 48 worst-corner & fault cases | `45/48` (`v2.1.0`) | **`47 / 48 (97.92%)`** | `10/10` EO & Fin-Jam PASS (`edgev2-39` & `edgev2-47` fixed); `cat = 0`, `FP = 0` |
| **Tier 3A `mc-1000`** | `10×100` 54-scalar Replicated LHS | `996 / 1,000` | **`997 / 1,000 (99.70%)`** | 1-sided 95% CP LCB = **`99.226%`**, `DEFF_cont = 0.980`, **`CEP50 = 0.065 m`**, **`CEP95 = 0.151 m`**, **`CEP99 = 0.202 m`** (`-14%`), `post_max_tilt ≥ 80%`: **`75 → 5 (-93%)`**, `cat = 0`, `FP = 0` |
| **Tier 3B `fault-mc-160`** | `4×40` stratified FDIR faults | `157 / 160` | **`159 / 160 (99.38%)`** | S1–S3 Engine-Out **`120/120 (100%)`**, S4 Fin-Jam **`39/40 (97.5%)`** (`+5.0%` via 2-Model Huber-IRLS IMM), `cat = 0`, `FP = 0` |
| **Tier 4 `envelope-boundary`** | `4×5×5` 2D destruction grids | `100 cases` | `100 cases` (`v2.0.0`) | `NOMINAL_PASS = 27`, `SURVIVED_OUT_OF_SPEC = 45`, `DESTROYED = 28` |
| **Legacy `v1.0.0` `full-3d`** | 32 `edge-3d` + 64 `holdout-3d` | `96 / 96` | **`96 / 96 (100.0%)`** | Bit-exact non-regression (`rtol=0, atol=0`), Median `0.0027 m`, Stage 2 Orbit `96/96` |

Full `v2.1.1` hardening & 20-metric margin audit: [docs/results/v2_1_1_hardening_report.md](docs/results/v2_1_1_hardening_report.md) · `v2.0.0` V&V & charts: [docs/results/v2_vv_report.md](docs/results/v2_vv_report.md) · [docs/results/v2_charts/](docs/results/v2_charts/)

---

## v2.1.0 C++20 Core Acceleration (`nanobind` + Zero-Dep Stack Linear Algebra)

All hot 6DOF physics & GNC loops (`coords`, `earth_wgs84`, `atmosphere_wind`, `forces_3d`, `flex_3d`, `slosh_3d`, `srp/ground_effect/feed/imu_500hz`, `notch_filter`, 15-state `mekf`, active-set `allocation_3d`, and `trajectory_pred` IIP rollouts — **4,406 LOC of ISO C++20**) run natively in `_dm100_cpp` under strict IEEE-754 `float64` flags (`-O3 -fno-fast-math` / `/O2 /fp:precise`), while preserving frozen Python `v2.0.0` behind `DM100_BACKEND=auto|cpp|python` as a Golden Reference oracle.

| Kaggle CPU Benchmark (4 vCPU) | Pass/Fail Parity | Median Landing Diff | Python Mean | C++20 Mean | Speedup |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`mc-1000` (150 flights, Shards 0–2/20)** | **`149/150 == 149/150`** (`0` diff) | **`8.07 × 10⁻¹⁰ m`** (0.81 nm) | `459.23 s/flight` | **`90.68 s/flight`** | **`5.06×`** (`6.21×` peak shard) |
| **`edge-v2` Same-Commit A/B (48 flights)** | **`45/48 == 45/48`** (`0` diff) | **`2.96 × 10⁻¹¹ m`** (29.6 pm) | `80.22 min` wall | **`18.12 min` wall** | **`4.43×` wall** (`4.39×` CPU) |
| **RTLS IIP Rollout (`predict_rtls_iip_3d`)** | Exact (`0.000e+00`) | **`0.000 m`** | — | — | **`46.9×`** |

Full C++20 architecture & Kaggle benchmark report: [docs/results/v2_1_cpp20_benchmark.md](docs/results/v2_1_cpp20_benchmark.md)

---

## Architecture Overview (v2.0.0 Milestones M1–M5)

- **M1 — High-Fidelity 3D Physics (`src/dm100_3d/physics/`)**:
  - **WGS84 + $J_2$ Orbital Mechanics** (`earth_wgs84.py`, `orbit_3d.py`): Somigliana normal gravity (`±89°` pole-verified) + 3D ECI $J_2$-compensated Stage 2 circularization.
  - **Coupled Dual-Tank LOX/CH₄ Slosh** (`slosh_3d.py`, `feed_3d.py`): Common-bulkhead `3×3` coupled spherical-pendulum dynamics, multi-ring baffles (`ζ₀ = 0.080`, `V = 91 m³`), synchronized with 50 Hz `mass_properties_3d()`.
  - **Supersonic Retropropulsion (SRP) & Terminal Ground Effect** (`srp_3d.py`, `ground_effect_3d.py`): $C^1$ smoothstep drag shielding (`25–58%`), CP shift, `1–6 Hz` buffeting, and pad-normal plume cushion lift.
- **M2 — Flexible-Body CSI, Strapdown MEKF v2 & Environment (`flex_3d.py`, `sensors_v2.py`, `mekf.py`, `notch_filter.py`)**:
  - **NASA SP-8003 2-Plane × 2-Mode Flexible Body** (`dt = 0.002 s`, exact $L^2$ projection at stage separation) + **4th-order Elliptic P/Y structural filter** (`1.20 / 2.25 Hz`, `Rs = 42 dB`, Roll bypass) certified across all 9 flight regimes (`stability_analysis.py`).
  - **Strapdown 15-State MEKF v2 + Multi-Sensor Suite**: 500 Hz `18 Hz` anti-aliased IMU, plasma-triggered **30 s GPS blackout**, Star Tracker, ray-plane Sloped-Pad Radar Altimeter, **Dryden continuous 3D turbulence**, and finite `r = 15.0 m` sloped landing pad (`0–2.5°`).
- **M3 — Online 2 Hz 3D GFOLD MPC & Causal FDIR (`mpc_gfold_3d.py`, `faults_3d.py`, `fdir_3d.py`, `allocation_3d.py`)**:
  - **Receding-Horizon 2 Hz `N = 12` Log-Mass GFOLD MPC** (cached Clarabel CSC sparsity, `solver.update()`, `< 5 ms` typical solve time, `k_vert` terminal verticalization, 1.5 s fallback chain).
  - **Causal FDIR & Control Reconfiguration**: Delayed chamber-pressure Engine-Out isolation (`7→6` TVC trim / Ocean Splashdown Abort / `3→2` & `3→1` symmetric reconfiguration) and `3×4` Jacobian + `3×3` QP Grid-Fin Jam AoA-corridor recovery.
- **M4 — Statistical V&V & Publication Charts (`scripts/evaluate_3d.py`, `scripts/generate_v2_report.py`, `scripts/kaggle/`)**:
  - Sharded, crash-safe JSONL Kaggle CPU execution (`mc-1000`, `fault-mc-160`, `envelope-boundary`) with cluster-adjusted `DEFF` and Clopper-Pearson confidence bounds.
- **M5 — Unreal Engine 5.4 VFX, Sloped Pad Geometry & SpaceX-Style Live HUD (`ue5/`, `scripts/compose_hud_video.py`)**:
  - **`dm100_replay_3d_v2`** (`replay.py`): backward-compatible v1/v2 schema with transparent `.json.gz`, 7-engine throttles, flex tip deflection, blackout/FDIR/MPC channels, and sparse 2 Hz MPC trajectories.
  - **8 Exact-Dimension Procedural GLB Assets** (`generate_rocket_glb.py`): booster hull, upper stage, grid fin, landing leg, finite `r = 15.0 m` landing pad with `-2.5 m` foundation skirt, horizontal `z = 0` surround with `r = 15.5 m` pit, `36 m` steel launch tower (`r = 17.5 m`), and retracting umbilical arm.
  - **UE 5.4 Procedural `MPC_DM100_VFX` & Hybrid Niagara Pipeline** (`import_dm100_replay.py`, `dm100_mrq_executor.py`, `render_mrq.py`): Mach-diamond/Fresnel additive plumes (`1.0× → 4.2×` altitude expansion), exact Y-inverted nozzle-pivot TVC gimbal, directional 4-pod RCS, `PoolSize = 1024` RTX 3060 6 GB VRAM budget, and `30/1` CFR H.264 output.
  - **SpaceX-Style Live Broadcast HUD** (`compose_hud_video.py`, `render_v2_showcase.py`): frame-exact 50 Hz interpolation, live 7-engine Octaweb cluster (`0..6`), 4 grid-fin bars, 4 landing-leg strokes, structural flex tip gauge, and `FDIR / GPS BLACKOUT / GFOLD MPC` status badges across **4 1080p 30 fps CFR showcase videos**:
    1. `dm100_v2_01_nominal_full.mp4` (`78.9 s`, `0.0034 m` landing)
    2. `dm100_v2_02_nightmare_blackout_slope.mp4` (`78.6 s`, Dryden + 30 s blackout + `2.5°` pad, `0.030 m` landing)
    3. `dm100_v2_03_engine_out_recovery.mp4` (`87.8 s`, T+92 s `7→6` Engine-Out FDIR + RTLS, `0.107 m` landing)
    4. `dm100_v2_04_fin_jam_mpc_recovery.mp4` (`88.7 s`, Fin #0 `-8°` jam + 2 Hz GFOLD MPC, `0.079 m` landing)

---

## Quick Start

```bash
# 1. Build C++20 extension & install in editable mode with dev & visualization dependencies
pip install -e ".[dev,viz]"

# 2. Run fast Tier-1 verification suite on BOTH C++20 and Python Golden Reference backends
DM100_BACKEND=cpp pytest -m "not slow"
DM100_BACKEND=python pytest -m "not slow"
ruff check src tests scripts ue5/scripts ue5/DM100Cinematics/Content/Python
ruff format --check src tests scripts ue5/scripts ue5/DM100Cinematics/Content/Python

# 3. Generate all 8 exact-dimension DM100 procedural GLB meshes for UE 5.4
python ue5/scripts/generate_rocket_glb.py --out ue5/assets/meshes

# 4. Offload v2 validation suites to free Kaggle CPU shards (4 vCPU/shard, 0 GPU quota)
python scripts/kaggle/push_kaggle_shards.py --suite edge-v2 --shards 4 --backend cpp --physics-v2-preset full --gnc-v2-preset full
python scripts/kaggle/push_kaggle_shards.py --suite mc-1000 --shards 20 --backend cpp --physics-v2-preset full --gnc-v2-preset full

# 5. Render 1080p 30 fps CFR UE 5.4 + SpaceX HUD showcase videos locally
python scripts/render_v2_showcase.py --replays-dir artifacts/replays_v2 --out-dir ue5/renders/v2_showcase
```

## Documentation & Benchmarks

- [v2.1.1 Baseline Hardening, Shard-Invariant Determinism & Margin Audit Report (docs/results/v2_1_1_hardening_report.md)](docs/results/v2_1_1_hardening_report.md)
- [v2.1.0 C++20 Core Port & Kaggle CPU Benchmark Report (docs/results/v2_1_cpp20_benchmark.md)](docs/results/v2_1_cpp20_benchmark.md)
- [v2.0.0 1,260건 대규모 V&V 리포트 (docs/results/v2_vv_report.md)](docs/results/v2_vv_report.md)
- [시스템 명세서 (docs/spec.ko.md)](docs/spec.ko.md)
- [v1.0.0 96건 6DOF 검증 리포트 (docs/validation.ko.md)](docs/validation.ko.md)
- [Unreal Engine 5.4 시네마틱 파이프라인 (docs/ue5_pipeline.ko.md)](docs/ue5_pipeline.ko.md)
