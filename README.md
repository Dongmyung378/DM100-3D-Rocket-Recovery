# DM100 3D v4.1.1 — Flight-Qualifiable C++20 FSW (ABI 400), Continuous Real-Rocket Grid-Fin Deployment, 23/23 Margin Gate, Mechazilla Catch, Mars 0.38g SRP & 100% Wet ASDS (`3,028 / 3,028` Modern Suites `100.00%`, `0` Catastrophic · `15,028` Total Certified)

[![CI](https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery/actions/workflows/ci.yml/badge.svg)](https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery/actions/workflows/ci.yml)
[![Live Web 3D Explorer](https://img.shields.io/badge/Web%203D%20Explorer-GitHub%20Pages-0284c7?logo=githubpages)](https://dongmyung378.github.io/DM100-3D-Rocket-Recovery/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)

Open-source (MIT), flight-qualifiable 6DOF launch, ascent, and multi-domain reusable booster recovery platform pairing a strict IEEE-754 `float64` MuJoCo plant with a compile-time isolated ISO C++20 flight software library (**`dm100_fsw`, `ABI 400`** — CI-verified under **AddressSanitizer + UndefinedBehaviorSanitizer + `-Wall -Wextra -Werror` + `clang-tidy --warnings-as-errors="*"`**, running in an **independent MuJoCo-free OS process over CRC32-framed `127.0.0.1` UDP** with **`90.1%` synthetic benchmark headroom** against the 50 Hz `20.0 ms` flight deadline). **`v4.1.1`** upgrades all modern Block 2 / v4 architectures with **continuous real-rocket grid-fin deployment** (`fin_extension = 1.00` uninterrupted from exo-atmospheric entry through aero glide, active 1-engine hoverslam aero trim, and touchdown settle) plus **landing-ignition roll-transient budgeting**, achieving a **perfect `23 / 23` Block 2 3-tier margin scorecard** (`3/3` propellants `≤ 94.8%`, `20/20` safety limits `≤ 86.3%`, `0` violations across `1,000` flights) and **`100.00%` (`2,928 / 2,928` Earth flights on Single-SHA `3aa60184`, plus `100 / 100` Mars SRP = `3,028 / 3,028`, `0` catastrophic, `0` FDIR FP)** across **Earth RTLS (`1,000/1,000` `full_v32` & `1,000/1,000` `block2`)**, **Wet 6DOF JONSWAP ASDS (`500/500`)**, **Track A: Legless Mechazilla Chopstick Tower Catch (`-830 kg` dry trade, `100/100`, `0.072 m` mean error)**, **Fault/Sensor FDIR (`160/160` + `120/120` + `48/48`)**, and **Track B: Mars 0.38g Mach-2.5 SRP (`100/100`, `< 1.8e-15 m` C++20↔Python parity)** — paired with a **`gymnasium` RL & CBF-QP safety API (`dm100_3d.gym_env`)**, a live **Three.js + Plotly Web 3D Explorer ([Launch Live Demo](https://dongmyung378.github.io/DM100-3D-Rocket-Recovery/) · `docs/web/`)** featuring hull-base-aligned geometry, pivoted titanium waffle grid fins, animated landing legs, 6DOF rolling ASDS barge, fixed Mars SRP telemetry/plumes, and free-flying Stage 2 departure, an **AIAA/IEEE two-column LaTeX Technical Whitepaper (`docs/paper/`)**, and an **Unreal Engine 5.4** 1080p 30 fps CFR visualization suite.

| UE 5.4 3-Way Split-Screen OOD Showcase (`Pure MPC` vs `Pure RL` vs `Hybrid RL+MPC+CBF`) |
| :---: |
| ![UE 5.4 3-Way Split-Screen OOD Showcase](docs/media/v31_01_3way_ood_split.jpg) |

| ASDS Sea State 3 Nominal Drone-Ship Landing (`0.018 m`) | ASDS Sea State 4 Rough Sea + 45 s GPS Blackout (`0.061 m`) |
| :---: | :---: |
| ![ASDS SS3 Nominal Landing](docs/media/v23_01_asds_ss3_landing.jpg) | ![ASDS SS4 Rough Blackout Landing](docs/media/v23_02_asds_ss4_rough_landing.jpg) |
| **Stage 2 Vacuum Ignition & Exo-Atmospheric Flip (72.4 km)** | **Nightmare 2.5° Sloped Pad + 30 s GPS Blackout Landing** |
| ![Stage 2 Separation & Flip](docs/media/v2_01_sep_stage2.jpg) | ![2.5 deg Sloped Pad Landing](docs/media/v2_02_nightmare_slope_pad.jpg) |
| **Ascent Engine-Out (`7→6`) Causal FDIR (66.4 km)** | **Grid-Fin Jam (`-8°`) + 2 Hz Online GFOLD MPC** |
| ![Engine-Out 7 to 6 FDIR](docs/media/v2_03_engine_out_6eng.jpg) | ![Fin Jam + GFOLD MPC](docs/media/v2_04_fin_jam_mpc_land.jpg) |

---

## Verified DM100 3D v4.1.1 — Continuous Real-Rocket Grid-Fin Deployment, 23/23 Margin Gate, Flight-Qualifiable FSW (ABI 400), Mechazilla Catch, Mars 0.38g SRP & 100% Wet ASDS (`3,028 / 3,028` 100.00%, `0` Catastrophic, `0` FDIR FP)

All **7 Earth Block 2 / v4 certification suites (`2,928 / 2,928` flights)** were freshly re-certified from a **single frozen commit (`3aa60184`)** on **4 reusable free Kaggle CPU workers (`dm100-3d-cpu-worker-0..3`, strict SIL `cpp_full`, `ABI 400`)** with grid fins remaining **100% unfolded (`fin_extension = 1.00`) continuously from entry burn through 1-engine hoverslam aero trim and touchdown settle** and **landing-ignition roll-transient budgeting** closing the final Block 2 margin outlier for a **perfect `23 / 23` 3-tier margin scorecard** (`n_over = 0`). Combined with **`mars-srp-100` (`100 / 100`, grid-finless, `be25efcd`)**, every modern certification campaign stands at **`100.00%`** with **`0` catastrophic failures**, **`0` FDIR false positives**, and verified C++20↔Python float64 parity (`4.34e-08 m` / `1.79e-11 deg/s²` on worst-case roll outlier):

| Campaign | Mission / Domain | Cases | Passed | Pass Rate | Catastrophic | Sensor FDIR FP | Key Certified Metrics (`v4.1.1`, Earth `SHA 3aa60184` + Mars `be25efcd`) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| **`mc-1000` (`full_v32`)** | **Full Real-World Launch & RTLS (POGO/TPS/Ullage/SSO)** | 1,000 | **1,000** | **`100.00%`** | **`0 / 1,000`** | **`0 / 1,000`** | `SHA 3aa60184` (`95% CI [99.62%, 100.00%]`): Pos med **`0.065 m`** (`max 0.397 m`), `0/1,000` cavitation, Tower min `12.72 m`, POGO max `0.0252 g`, TPS max `346.2 K` |
| **`mc-1000` (`block2`)** | **Block 2 54-Scalar LHS RTLS (`Δm = 0.0 kg`)** | 1,000 | **1,000** | **`100.00%`** | **`0 / 1,000`** | **`0 / 1,000`** | `SHA 3aa60184`: Pos med **`0.067 m`** (`max 0.827 m`); **`23/23` PERFECT GATE** — **3/3 propellants `≤ 94.8%`**, **20/20 safety limits `≤ 86.3%`** (`Peak Ang Accel 86.3%`, `P99 77.9%`; `Flex Tip 7.3%` vs `0.18 m`) |
| **`mc-asds-wet`** | **Wet 6DOF JONSWAP ASDS (`μ ∈ [0.25, 0.40]`, SS2–4)** | 500 | **500** | **`100.00%`** | **`0 / 500`** | **`0 / 500`** | `SHA 3aa60184` (`95% CI [99.24%, 100.00%]`): Pos med **`0.161 m`** (`max 1.831 m`), Vh max **`0.402 m/s`**, Contact rate max **`0.338°/s`**, Crush-core med **`5.7 cm`** (`max 18.0 cm`) |
| **`fault-mc-160`** | **Engine-Out (`7→6`, `3→2`) & Fin-Jam (`±10°`) FDIR** | 160 | **160** | **`100.00%`** | **`0 / 160`** | **`0 / 160`** | `SHA 3aa60184`: S1–S3 Engine-Out **`120/120`**, S4 Fin-Jam **`40/40`** (`pos med 0.053 m`, `max 0.160 m`) with 100% deployed fins through hoverslam & settle |
| **`fault-sensor-120`** | **6-Stratum Causal Sensor FDIR + Pad Abort + Polar SSO** | 120 | **120** | **`100.00%`** | **`0 / 120`** | **`0 / 120`** | `SHA 3aa60184`: S1 Stuck Radar `30/30`, S2 `χ²` RAIM `30/30`, S3 Gyro TMR `30/30`, S4a Pad Abort `10/10`, S4b Polar SSO `10/10`, S4c Zero-FP `10/10` (`pos max 0.614 m`) |
| **`catch-mc-100`** | **Track A: Legless Mechazilla Catch (`-830 kg`)** | 100 | **100** | **`100.00%`** | **`0 / 100`** | **`0 / 100`** | `SHA 3aa60184`: 32 m Catch err mean **`0.072 m`** (`p99 0.183 m`, max `0.203 m`); Arm stroke max **`0.444 m`** (`SF 2.70×` vs `1.20 m`); Pin peak **`61.3 kN`** (`SF 6.20×` vs `380 kN`); Prop mean **`4,271 kg`** |
| **`mars-srp-100`** | **Track B: Mars 0.38g SRP EDL (`M2.5 → 0`)** | 100 | **100** | **`100.00%`** | **`0 / 100`** | **`0 / 100`** | `SHA be25efcd`: Jezero Crater err mean **`0.045 m`** (`p99 0.097 m`, max `0.100 m`); SRP `M_ign 2.32–2.85`; Dust `τ = 0.3–3.0`; TPS max **`217.6 K`**; C++↔Py parity **`< 1.8e-15 m`** |
| **`edge-v2`** | **Deterministic 48-Corner Boundary Suite (`Block 2`)** | 48 | **48** | **`100.00%`** | **`0 / 48`** | **`0 / 48`** | `SHA 3aa60184`: Full 48/48 boundary sweep (47 landed `p99 0.144 m`, `max 0.169 m` + 1 intentional ocean abort) with `fin_extension = 1.00` through landing |
| **50 Hz WCET & UDP SIL** | **Standalone `dm100_fsw` + 2-Process Loopback** | 5,000+ | **PASS** | **`100.00%`** | — | — | C++20 CBF-QP **`p99 = 2.20 μs`**; 50 Hz FSW **`p99 = 0.662 ms`**; UDP SIL RTT **`p99 = 0.693 ms`** (`mujoco_loaded = False`); Synthetic peak FSW+MPC **`max = 1.97 ms`** (**`90.1%`** margin) |

| Track A: Mechazilla Chopstick Tower Catch Scorecard (`100/100`) | Track B: Mars 0.38g Supersonic Retro-Propulsion Scorecard (`100/100`) |
| :---: | :---: |
| ![v4.1.1 Track A Chopstick Catch Scorecard](docs/results/charts/v40_chopstick_catch_scorecard.png) | ![v4.1.1 Track B Mars 0.38g SRP Scorecard](docs/results/charts/v40_mars_srp_scorecard.png) |

| Flight-Qualifiable FSW (`ABI 400`) 50 Hz (`20 ms`) WCET Jitter & Independent-Process UDP SIL Audit |
| :---: |
| ![v4.1.1 FSW WCET & UDP SIL Audit](docs/results/charts/v40_fsw_wcet_jitter.png) |

- **Full `v4.1.1` Next-Gen & Platform Certification Report**: [docs/results/v4_0_platform_nextgen_report.md](docs/results/v4_0_platform_nextgen_report.md)
- **AIAA/IEEE Publication Whitepaper (LaTeX + BibTeX)**: [docs/paper/dm100_3d_technical_paper.tex](docs/paper/dm100_3d_technical_paper.tex) · [docs/paper/references.bib](docs/paper/references.bib)
- **Interactive Three.js + Plotly Web 3D Replay & 10,000-Flight MC Explorer**: [**Open Live on GitHub Pages**](https://dongmyung378.github.io/DM100-3D-Rocket-Recovery/) · [docs/web/index.html](docs/web/index.html) (or local `python -m http.server 8000 -d docs/web`)
- **Standard Gymnasium RL & Safety-Shield API**: [`dm100_3d.gym_env.DM100LandingEnv`](src/dm100_3d/gym_env.py) supporting `"rtls"`, `"asds"`, `"chopstick_catch"`, and `"mars_srp"` with pure C++20 5-barrier CBF-QP shielding.

---

## Verified DM100 3D v3.2.0 — Full Real-World Launch, Aero-Thermal & Causal Sensor FDIR Certification (`1,120 / 1,120` 100.00%, `0` Catastrophic, `0` FP)

All **1,120 `float64` RK4 closed-loop 6DOF Block 2 `full_v32` flights** were certified from a **single frozen commit (`680d80e0`)** on **4 reusable free Kaggle CPU workers (`dm100-3d-cpu-worker-0..3`, strict SIL `cpp_full`, `ABI 320`, `0` MuJoCo/Plant headers in `dm100_fsw`, `0` GCC `-Wall -Wextra` warnings)** with **100% opt-in non-regression** preserving bit-exact `v1–v3.1` baselines:

| Campaign | Preset | Cases | Passed | Pass Rate | 95% Wilson CI | Catastrophic | Sensor FDIR FP | Key Certified Metrics (`v3.2.0 full_v32`) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :--- |
| **`mc-1000` (Full Realism)** | `block2` + `full_v32` | 1,000 | **1,000** | **`100.00%`** | `[99.62%, 100.00%]` | **`0 / 1,000`** | **`0 / 1,000`** | **0/1,000 ullage cavitation**; Tower Min **`12.72 m`** (`≥ 0.5 m`); POGO Max **`0.0252 g`** (`≤ 0.50 g`); TPS Max **`346.2 K`** (`≤ 1,550 K`); FTS Max **`8.72 km`** (`≤ 25 km`); Max Pos Err **`0.397 m`** (`v4.1.1`) |
| **`fault-sensor-120` (6-Stratum FDIR + SSO)** | `block2` + `full_v32` | 120 | **120** | **`100.00%`** | `[96.90%, 100.00%]` | **`0 / 120`** | **`0 / 120`** | S1 Stuck Radar (`30/30`), S2 `χ²` RAIM Bias (`30/30`), S3 Gyro Ramp TMR+Pyro (`30/30`), S4a Pad Abort (`10/10`), S4b Polar `212–214° → 97.56°` SSO (`10/10`), S4c Zero-FP Heavy Wind (`10/10`); Max Pos Err **`0.614 m`** (`v4.1.1`) |

| Integrated Causal Sensor FDIR Scorecard (`120/120`, `FP = 0`) | Hold-Down Pad Abort, 36 m Tower Clearance, Ullage & Polar SSO |
| :---: | :---: |
| ![v3.2.0 Sensor FDIR Scorecard](docs/results/charts/v32_sensor_fdir_scorecard.png) | ![v3.2.0 Tower, Ullage & Polar SSO](docs/results/charts/v32_holddown_ullage_sso.png) |

| `mc-1000` Full Realism Aero-Thermal, 14–22 Hz POGO & Ascent FTS Corridor Audit (`1,000/1,000`) |
| :---: |
| ![v3.2.0 POGO, TPS & FTS Audit](docs/results/charts/v32_tps_pogo_transonic_audit.png) |

Full `v3.2.0` real-world launch, aero-thermal, Polar SSO & causal sensor FDIR certification report: [docs/results/v3_2_full_realism_report.md](docs/results/v3_2_full_realism_report.md)

---

## Verified DM100 3D v3.1.0 — Block 2 Mass-Neutral Hardware Trade, Wet ASDS & 3-Tier Margin Certification (`1,708` Flights, `0` Catastrophic)

All **1,708 `float64` RK4 closed-loop 6DOF Block 2 flights** were certified on **4 reusable free Kaggle CPU workers (`dm100-3d-cpu-worker-0..3`, strict SIL `cpp_full`, `ABI 310`)** under an exact mass-neutral trade (`Δm = 0.0 kg`, `100,000.0 kg` GLOW, `1,800.0 kg` LEO 700 km payload): `-150 kg` Stage 1 RCS → `+150 kg` honeycomb crush-core + hydraulic collet lockout legs, mass-neutral forged titanium lattice grid fins (`0.95 m²/fin`, `τ = 0.045 s`, `90°/s`, 9/9 Bode CSI `PM ≥ 42.6°`), High-Pc Methalox (`S1 Isp = 344 s`, `S2 Vac Isp = 395 s`), and `-480 kg` composite Stage 2 dry structure (`1,070 kg`) → `+480 kg` vacuum propellant (`21,130 kg`).

| Suite | Vehicle / Environment | Cases | Passed | Pass Rate | 95% Wilson CI | Catastrophic | Key Certified Margins (`v3.1.0 Block 2`) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| **`mc-1000` (RTLS)** | **Block 2 (`Δm = 0.0 kg`)** | 1,000 | **1,000** | **`100.00%`** | `[99.62%, 100.00%]` | **`0 / 1,000`** | **`23/23` PERFECT (`v4.1.1`)**: **3/3 propellants `≤ 94.8%`**, **20/20 safety limits `≤ 86.3%`** (`Peak Ang Accel P99 = 77.9%`, `Max = 86.3%`); `FDIR FP = 0` |
| **`fault-mc-160`** | **Block 2 (EO + Fin-Jam FDIR)** | 160 | **160** | **`100.00%`** | `[97.66%, 100.00%]` | **`0 / 160`** | S1–S3 Engine-Out **`120/120`**, S4 Fin-Jam **`40/40`**, `FDIR FP = 0` |
| **`edge-v2`** | **Block 2 (48 Boundary Corners)** | 48 | **48** | **`100.00%`** | `[92.59%, 100.00%]` | **`0 / 48`** | First-ever **48/48 (100%)** deterministic boundary sweep (`cat = 0`, `FP = 0`, landed `max 0.169 m`) |
| **`mc-asds-wet`** | **Block 2 Wet ASDS (`μ ∈ [0.25, 0.40]` + Spread + DP)** | 500 | **500** | **`100.00%`** | `[99.24%, 100.00%]` | **`0 / 500`** | Upgraded from `490/500 (98.00%)` in `v3.1.0` to **`500/500 (100.00%)`** in `v4.0.1–v4.1.1` (`SHA 3aa60184`): Pos med `0.161 m`, Vh max `0.402 m/s`, Contact rate max `0.338°/s`, Crush-core med `5.7 cm` (`max 18.0 cm`) |

| Full 23-Metric Margin Audit (`v3.1` Block 2 vs `v3.0` Legacy) | Mass-Margin-Payload Pareto & Exact `Δm = 0 kg` Trade |
| :---: | :---: |
| ![Block 2 23-Metric Margin Audit](docs/results/charts/v31_block2_margin_audit.png) | ![Block 2 Mass-Margin-Payload Pareto](docs/results/charts/v31_mass_payload_pareto.png) |

| Wet ASDS (`μ ∈ [0.25, 0.40]` + Cosine-2s Spread + DP Drift) vs `v3.0` Dry ASDS |
| :---: |
| ![Block 2 Wet ASDS Comparison](docs/results/charts/v31_wet_asds_comparison.png) |

Full `v3.1.0` Block 2 margin audit, Pareto trade & Wet ASDS report: [docs/results/v3_1_block2_report.md](docs/results/v3_1_block2_report.md) · **UE 5.4 3-Way Split-Screen OOD Showcase Video**: `artifacts/showcase_v31/dm100_v31_3way_ood_split.mp4` (`1920×1080`, `30/1` CFR H.264, live deck-relative telemetry + real-time C++20 CBF-QP safety barrier HUD).

---

## Verified DM100 3D v3.0.0 — 12,000-Flight Statistical Certification & 3-Way AI-Hybrid GNC Benchmark

All **12,240 `float64` RK4 closed-loop 6DOF flights** (**10,000-case `20×500` Replicated LHS RTLS `mc-10000`**, **2,000-case `20×100` Replicated LHS ASDS `mc-asds-2000`**, and **240-case 3-Way Fair GNC Benchmark**) were executed on **4 reusable free Kaggle CPU workers (`dm100-3d-cpu-worker-0..3`, strict SIL `cpp_full`)** with zero PyTorch runtime dependencies, paired with 1 reusable Kaggle GPU worker (`dm100-3d-gpu-rl-worker-0`) for PPO/DAgger policy training (`< 0.4 GPU-h` total).

### 1. 12,000-Flight Tail-Risk & EVT (GPD) Certification (`d516015`)

| Suite | Design | Cases | Passed | Pass Rate | 1-Sided 95% CP LCB | Hull Survival | FDIR FP | CEP50 / CEP99 | GPD `10⁻⁴` Return | Wall Time |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **`mc-10000` (RTLS)** | `20×500` 54-scalar LHS | 10,000 | **9,920** | **`99.200%`** | **`99.037%`** | **`99.97%`** (`3 cat`) | **`0 / 10,000`** | **`0.0646` / `0.2176 m`** | **`0.837 m`** (`< 2.0 m`) | `9.42 s` (`26.2 CPU-h`) |
| **`mc-asds-2000` (ASDS)** | `20×100` 22-scalar LHS | 2,000 | **1,890** | **`94.50%`** | **`93.59%`** | **`99.70%`** (`6 cat`) | **`0 / 2,000`** | **`0.0799` / `0.3062 m`** | **`1.882 m`** (`< 2.0 m`) | `9.19 s` (`5.1 CPU-h`) |

### 2. 3-Way Fair GNC Comparative Benchmark (Identical 6DOF Physics, Seeds & 24-Dim Causal Observations, `24107e0`)

| Benchmark (`N = 40` each) | Controller | Passed | Catastrophic | All-Case Med Err [m] | All-Case P95 Err [m] | Mean Policy+CBF Latency | CBF Interventions / Fallbacks |
| :--- | :--- | :---: | :---: | ---: | ---: | :---: | :---: |
| **In-Distribution** (`20 RTLS + 20 ASDS`) | **(A) Pure GFOLD MPC** | **39 / 40 (`97.5%`)** | **`0`** (`0.0%`) | `0.0541 m` | `0.1264 m` | MPC max `13.50 ms` | — |
| **In-Distribution** (`20 RTLS + 20 ASDS`) | **(B) Pure RL (PPO)** | `1 / 40 (2.5%)` | `15` (`37.5%`) | `1.9307 m` | `5.3986 m` | `0.0163 ms` (`16 μs`) | — |
| **In-Distribution** (`20 RTLS + 20 ASDS`) | **(C) Hybrid RL + MPC + CBF-QP** | **39 / 40 (`97.5%`)** | **`0`** (`0.0%`) | `0.0567 m` | `0.1667 m` | **`0.0173 ms` (`17 μs`)** | `32,044 (63.98%)` / `5` |
| **Out-of-Distribution** (`SS5/Dryden/Fault/Disp`) | **(A) Pure GFOLD MPC** | `16 / 40 (40.0%)` | `3` (`7.5%`) | `0.1628 m` | `11.3667 m` | MPC max `11.77 ms` | — |
| **Out-of-Distribution** (`SS5/Dryden/Fault/Disp`) | **(B) Pure RL (PPO)** | `0 / 40 (0.0%)` | `13` (`32.5%`) | `5.6068 m` | `42.1265 m` | `0.0163 ms` (`16 μs`) | — |
| **Out-of-Distribution** (`SS5/Dryden/Fault/Disp`) | **(C) Hybrid RL + MPC + CBF-QP** | **16 / 40 (`40.0%`)** | **`1` (`2.5%`, `-67%` vs MPC, `-92%` vs RL!)** | **`0.1443 m` (`-11.4%`)** | **`2.2520 m` (`-80.2%` vs MPC!)** | **`0.0180 ms` (`18 μs`)** | `40,383 (70.53%)` / `190` |

| 3-Way GNC Benchmark (In-Dist & OOD) | OOD Touchdown Safety Envelope (`Pos` vs `Vz`) |
| :---: | :---: |
| ![3-Way GNC Comparison](docs/results/charts/v30_3way_gnc_comparison.png) | ![OOD CBF Safety Envelope](docs/results/charts/v30_cbf_safety_envelope.png) |

Full `v3.0.0` 12,000-flight certification, EVT tail-risk & 3-way AI-Hybrid GNC report: [docs/results/v3_final_benchmark_report.md](docs/results/v3_final_benchmark_report.md)

---

## Verified DM100 3D v2.3.0 ASDS 6DOF Ocean Landing V&V Campaign (630 Single-SHA Kaggle CPU Flights)

All 630 `float64` RK4 closed-loop 6DOF flights (**500-case `10×50` Replicated LHS `mc-asds`**, **32-case `edge-asds`**, **50-case `asds-envelope`**, and **48-case `edge-v2` RTLS non-regression**) were executed from a single frozen commit (`9da505b`) on **4 reusable free Kaggle CPU workers (`dm100-3d-cpu-worker-0..3`, 0 GPU quota)** with `strict_fsw_isolation=True` and zero oracle leakage (`TelemetryPacket3D` deck telemetry only).

| Suite | Scope | Cases | Passed | Pass Rate | 1-Sided 95% CP LCB | Catastrophic | Key Verified Metrics (`v2.3.0`) |
| --- | --- | ---: | ---: | :---: | :---: | :---: | --- |
| **`mc-asds`** | `10×50` LHS (SS2–SS4, `Hs = 0.5–2.5 m`) | 500 | **492** | **`98.40%`** | **`97.13%`** | **`0 / 500`** | **`CEP50 = 0.0812 m`**, `CEP95 = 0.2073 m`, `Vz med = 0.789 m/s`, `Tilt med = 0.131°`, `FDIR FP = 0`, `8.71 s/flight`, **500/500 upright on deck** |
| — **SS2** | `Hs = 0.50–1.00 m` | 127 | **127** | **`100.00%`** | `97.67%` | `0` | `CEP50 = 0.0675 m`, `P95 = 0.1497 m` |
| — **SS3** | `Hs = 1.00–1.75 m` | 183 | **182** | **`99.45%`** | `97.43%` | `0` | `CEP50 = 0.0763 m`, `P95 = 0.1744 m` |
| — **SS4** | `Hs = 1.75–2.50 m` | 190 | **183** | **`96.32%`** | `93.19%` | `0` | `CEP50 = 0.1040 m`, `P95 = 0.2735 m` |
| **`edge-asds`** | 30 SS2–SS4 + 2 SS5 (`Hs = 3.75 m`) corners | 32 | **28** | `87.50%` (`93.33%` SS2–SS4) | — | **`0 / 32`** | `4/4` ASDS EO & Fin-Jam PASS, `2/2` Auto-Select (`ASDS`/`RTLS`) PASS, `45 s` blackout `0.040 m`, both SS5 storms upright (`0.028 m`, `0.249 m`) |
| **`asds-envelope`** | `10 Hs (0.5–4.0 m) × 5 Wind (0–18 m/s)` | 50 | **29** | `58.0%` | — | `20` | Crisp survival boundary through `Hs = 4.0 m` (`SS5+`) up to `9.0 m/s` surface crosswind (`v_a = 16.2 m/s`) |
| **`edge-v2`** | 48 worst-corner RTLS non-regression | 48 | **47** | **`97.92%`** | — | **`0 / 48`** | Exact zero-regression parity vs `v2.2.0` (`cat = 0`, `FP = 0`) |

Full `v2.3.0` ASDS 6DOF V&V report & publication charts: [docs/results/v2_3_asds_landing_report.md](docs/results/v2_3_asds_landing_report.md) · **UE 5.4 ASDS 1080p 30 fps CFR Showcase Videos**:
- `dm100_v23_01_asds_ss3_nominal.mp4` (`74.67 s`, SS3 nominal drone-ship landing, `0.018 m` deck-relative error)
- `dm100_v23_02_asds_ss4_rough_blackout.mp4` (`74.20 s`, SS4 rough sea + 45 s plasma blackout + dynamic barge HUD gauges, `0.061 m` error)

---

## Verified DM100 3D v2.2.0 RTLS Statistical V&V Campaign (1,208 Strict-SIL Kaggle CPU Flights in 2.91 CPU-h)

All 1,208 `float64` RK4 closed-loop 6DOF flights (**1,000-case 54-scalar Replicated LHS `mc-1000`**, **160-case stratified `fault-mc-160`**, and **48-case `edge-v2`**) were executed on **4 reusable free Kaggle CPU workers (`dm100-3d-cpu-worker-0..3`, 0 GPU quota)** in **2.91 CPU-hours total** (`mc-1000` completed in a single ~10-minute 4-worker wave!) with **compile-time & runtime `strict_fsw_isolation=True`**, **100% shard-invariant global sensor seeds**, and **21 frozen aerospace safety criteria**.

| Campaign | Scope | `v2.0.0` Py | `v2.1.1` C++ Kernels | **`v2.2.0` Full C++20 (Strict SIL)** | Key Verified Metrics (`v2.2.0`) |
| --- | --- | :---: | :---: | :---: | --- |
| **Tier 1 CI Gates** | Bode CSI + 3-backend tests | 100% Green | `91/91` (2 backends) | **100% Green (`101/101`, 3 backends)** | All 9 flight regimes `GM ≥ 6 dB`, `PM ≥ 35°`, Flex `≤ -10 dB`; `cpp_full` / `cpp_kernels` / `python` CI + `dm100_fsw` SIL audit |
| **Tier 2 `edge-v2`** | 48 worst-corner & fault cases | `45/48` (`v2.1.0`) | `47 / 48 (97.92%)` | **`47 / 48 (97.92%)`** (`9.22 s/flight`) | `10/10` EO & Fin-Jam PASS; Phase A `48/48` (`31 pm`) parity; `cat = 0`, `FP = 0` |
| **Tier 3A `mc-1000`** | `10×100` 54-scalar Replicated LHS | `996 / 1,000` (`123.6 h`) | `997 / 1,000` (`28.0 h`) | **`997 / 1,000 (99.70%)`** (**`2.43 CPU-h`**) | 1-sided 95% CP LCB = **`99.226%`**, `DEFF_cont = 0.398`, **`CEP50 = 0.066 m`**, **`CEP95 = 0.150 m`**, **`max_pass = 0.276 m`**, **`8.75 s/flight` (`50.9×` vs `v2.0`)**, `cat = 0`, `FP = 0` |
| **Tier 3B `fault-mc-160`** | `4×40` stratified FDIR faults | `157 / 160` | `159 / 160 (99.38%)` | **`159 / 160 (99.38%)`** (`8.13 s/flight`) | S1–S3 Engine-Out **`120/120 (100%)`**, S4 Fin-Jam **`39/40 (97.5%)`**, `cat = 0`, `FP = 0` |
| **Tier 4 `envelope-boundary`** | `4×5×5` 2D destruction grids | `100 cases` | `100 cases` (`v2.0.0`) | `100 cases` (`v2.0.0`) | `NOMINAL_PASS = 27`, `SURVIVED_OUT_OF_SPEC = 45`, `DESTROYED = 28` |
| **Legacy `v1.0.0` `full-3d`** | 32 `edge-3d` + 64 `holdout-3d` | `96 / 96` | `96 / 96` | **`96 / 96 (100.0%)`** | Bit-exact non-regression (`rtol=0, atol=0`), Median `0.0027 m`, Stage 2 Orbit `96/96` |

Full `v2.2.0` C++20 full-engine & SIL report: [docs/results/v2_2_cpp20_full_engine_report.md](docs/results/v2_2_cpp20_full_engine_report.md) · `v2.1.1` margin audit: [docs/results/v2_1_1_hardening_report.md](docs/results/v2_1_1_hardening_report.md) · `v2.0.0` V&V & charts: [docs/results/v2_vv_report.md](docs/results/v2_vv_report.md)

---

## v2.2.0 Full C++20 Simulation Engine & FSW/Plant SIL Separation (`15,138` LOC)

`v2.2.0` eliminates ~39.2M Python calls per flight by executing the entire 50 Hz closed-loop episode inside ISO C++20 (`episode_runner.hpp`) via a dynamic MuJoCo C-API bridge (`mujoco_c_bridge.hpp`), while enforcing compile-time SIL isolation through a standalone `dm100_fsw` static library with zero MuJoCo or Plant headers (`DM100_BACKEND=auto|cpp_full|cpp|cpp_kernels|python`).

| Kaggle CPU Benchmark (4 vCPU) | Phase A Parity vs `v2.1.1` | Median Landing Diff | `v2.0.0` Python | `v2.1.1` Kernels | **`v2.2.0` Full C++20** | Total Speedup |
| --- | :---: | :---: | ---: | ---: | ---: | :---: |
| **`mc-1000` (150 parity / 1,000 V&V)** | **`150/150 (100%)`** | **`8.58 × 10⁻¹⁰ m`** (0.86 nm) | `459.23 s/flight` | `101.16 s/flight` | **`8.75–9.53 s/flight`** | **`48×–52×`** (`10.6×–11.5×` vs `v2.1.1`) |
| **`edge-v2` (48 worst-corner & fault)** | **`48/48 (100%)`** | **`3.10 × 10⁻¹¹ m`** (31 pm) | `395.34 s/flight` | `105.61 s/flight` | **`8.97–9.22 s/flight`** | **`43×–44×`** (`11.5×–11.8×` vs `v2.1.1`) |
| **`fault-mc-160` (160 FDIR faults)** | **`159/160` Strict SIL** | — | — | `~95 s/flight` | **`8.13 s/flight`** | **`~11.7×`** vs `v2.1.1` |

Full `v2.2.0` architecture & Step-0 Amdahl profiling report: [docs/results/v2_2_cpp20_full_engine_report.md](docs/results/v2_2_cpp20_full_engine_report.md) · `v2.1.0` kernel benchmark: [docs/results/v2_1_cpp20_benchmark.md](docs/results/v2_1_cpp20_benchmark.md)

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
  - **10 Exact-Dimension Procedural GLB Assets** (`generate_rocket_glb.py`): booster hull, upper stage, grid fin, landing leg, finite `r = 15.0 m` landing pad with `-2.5 m` foundation skirt, horizontal `z = 0` surround with `r = 15.5 m` pit, `36 m` steel launch tower (`r = 17.5 m`), retracting umbilical arm, `90×52 m` ASDS ocean barge, and animated ocean surface.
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

# 3. Generate all 10 exact-dimension DM100 procedural GLB meshes for UE 5.4
python ue5/scripts/generate_rocket_glb.py --out ue5/assets/meshes

# 4. Offload v2 validation suites to free Kaggle CPU shards (4 vCPU/shard, 0 GPU quota)
python scripts/kaggle/push_kaggle_shards.py --suite edge-v2 --shards 4 --backend cpp --physics-v2-preset full --gnc-v2-preset full
python scripts/kaggle/push_kaggle_shards.py --suite mc-1000 --shards 20 --backend cpp --physics-v2-preset full --gnc-v2-preset full

# 5. Render 1080p 30 fps CFR UE 5.4 + SpaceX HUD showcase videos locally
python scripts/render_v2_showcase.py --replays-dir artifacts/replays_v2 --out-dir ue5/renders/v2_showcase
```

## Documentation & Benchmarks

- [Interactive Web 3D Explorer — Live GitHub Pages Demo](https://dongmyung378.github.io/DM100-3D-Rocket-Recovery/) (`docs/web/index.html`)
- [v4.1.1 Flight-Qualifiable FSW, Mechazilla Catch & Mars SRP Report (docs/results/v4_0_platform_nextgen_report.md)](docs/results/v4_0_platform_nextgen_report.md)
- [AIAA/IEEE Two-Column LaTeX Whitepaper (docs/paper/dm100_3d_technical_paper.tex)](docs/paper/dm100_3d_technical_paper.tex)
- [v4.1.1 Full Real-World Launch, Aero-Thermal & Causal Sensor FDIR Report (docs/results/v3_2_full_realism_report.md)](docs/results/v3_2_full_realism_report.md)
- [v4.1.1 Block 2 23/23 Margin Audit, Pareto Trade & Wet ASDS Report (docs/results/v3_1_block2_report.md)](docs/results/v3_1_block2_report.md)
- [v3.0.0 12,000-Flight MC Certification & 3-Way AI-Hybrid GNC Report (docs/results/v3_final_benchmark_report.md)](docs/results/v3_final_benchmark_report.md)
- [v2.3.0 ASDS 6DOF Ocean Landing V&V Report & Charts (docs/results/v2_3_asds_landing_report.md)](docs/results/v2_3_asds_landing_report.md)
- [v2.2.0 Full C++20 50 Hz Engine & FSW/Plant SIL Report (docs/results/v2_2_cpp20_full_engine_report.md)](docs/results/v2_2_cpp20_full_engine_report.md)
- [v2.1.1 Baseline Hardening, Shard-Invariant Determinism & Margin Audit Report (docs/results/v2_1_1_hardening_report.md)](docs/results/v2_1_1_hardening_report.md)
- [v2.1.0 C++20 Core Port & Kaggle CPU Benchmark Report (docs/results/v2_1_cpp20_benchmark.md)](docs/results/v2_1_cpp20_benchmark.md)
- [v2.0.0 1,260건 대규모 V&V 리포트 (docs/results/v2_vv_report.md)](docs/results/v2_vv_report.md)
- [시스템 명세서 (docs/spec.ko.md)](docs/spec.ko.md)
- [v1.0.0 96건 6DOF 검증 리포트 (docs/validation.ko.md)](docs/validation.ko.md)
- [Unreal Engine 5.4 시네마틱 파이프라인 (docs/ue5_pipeline.ko.md)](docs/ue5_pipeline.ko.md)
