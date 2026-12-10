# DM100-R (v5.2.0) — Sustained Lifting-Body Aero Glide, Crisp Falcon 9 Hoverslam, Cinematic 3D Web Explorer, C++20 FSW (ABI 420) & 12,360-Flight Single-SHA V&V (`100.00%` Pass | `100.00%` Hull Survival | `100.00%` Stage 2 Orbit)

[![CI](https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery/actions/workflows/ci.yml/badge.svg)](https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery/actions/workflows/ci.yml)
[![Live Web 3D Explorer](https://img.shields.io/badge/Web%203D%20Explorer-GitHub%20Pages-0284c7?logo=githubpages)](https://dongmyung378.github.io/DM100-3D-Rocket-Recovery/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)

Open-source (MIT), flight-qualifiable 6DOF **Earth orbital launch and reusable booster recovery platform** pairing a strict IEEE-754 `float64` MuJoCo plant with a compile-time isolated ISO C++20 flight software library (**`dm100_fsw`, `ABI 420`** — CI-verified under **AddressSanitizer + UndefinedBehaviorSanitizer + `-Wall -Wextra -Werror` + header-wide `clang-tidy` + Windows MSVC**, running as a **zero-pickle native C++20 daemon `dm100_fsw_daemon` over CRC32-framed binary `DM42` `127.0.0.1` UDP** with `mujoco_loaded = False` and **`38.1 μs` p99** native FSW execution).

**`DM100-R` (`v5.2.0`)** centers **100% on Earth orbital reusability & full-flight thermodynamic / Pure-TVC fidelity** inside a **pluggable recovery architecture** (`Stage 1 RTLS + Stage 1 Ballistic Wet 6DOF JONSWAP ASDS + Polar SSO`, extensible to novel recovery concepts). Release **`v5.2.0`** upgrades flight trajectory crispness, telemetry accuracy, and visual quality across five coordinated workstreams while strictly maintaining **Single-SHA `12,360 / 12,360 (100.00%)` PASS (`0` catastrophic, `0` FDIR FP)**: (1) **Crisp Falcon 9 Hoverslam (`5.04 s` RTLS / `8.98 s` Wet ASDS SS4 final 30 m, `0.0 s` hover)** cutting the slow terminal crawl in half (`18.76 s` total RTLS landing burn, `0.006 m` touchdown error, `9.37 m/s` minimum descent speed above 15 m) with exact high-wind RTLS (`> 6.2 m/s`) margin protection (`mc-10000` worst-case position error tightened over 2× from `1.906 m → 0.937 m`, `mc-asds-wet-2000` max tightened `1.730 m → 1.368 m`); (2) **Stronger Sustained Lifting-Body Aero Glide (`11.5°–15.9°` AoA)** (`12.96°` RTLS, `11.48°` ASDS, `15.93°` Polar SSO) harvesting aerodynamic lift and drag with generous hot-gas RCS margins (`85.9 / 59.1 / 37.0 kg` remaining); (3) **Physically Accurate Engine-Ignition & Aerothermal HUD Telemetry** adding live 7-engine bitmask (`e7`) + staggered `1→3→5→7` hold-down ignition synced to `T-0.0 s` clamp release plus permanent **Dynamic Pressure (`q`, kPa)** and **Skin / TPS Temperature (`°C (K)`)** readouts; (4) **Cinematic Three.js 3D Explorer & CAD Hardware Polish** featuring analytical ray-traced curved Earth & continuous Rayleigh atmosphere (`0 → 150 km`), transonic Mach 1.0 Prandtl-Glauert vapor cone, 3D low-altitude cumulus cloud fly-through, organic FBM coastal LC-01 pad + Strongback lattice tower + 4 hydraulic hold-down clamps, 2×2 carbon-weave `5.05 m` landing legs (`1.81 m` engine clearance), 5×4 cast-titanium waffle grid fins, 1:1 circular ASDS deck with SS4 hull wave spray & tracked Octagrabber, and high-contrast 4-side **`DM100`** livery; and (5) **Zero-Overlap Publication Charts & Unambiguous RTOS WCET** (`deadline_met = True` across all 5 subsystems `< 20.0 ms`, `all-tick max 13.24 ms`, `DM42 UDP RTT max 13.53 ms`, `2 Hz MPC max 7.07 ms`), concise 6-milestone Certification History, and legacy `v3.0` baseline / RL snippet removed from the web showcase. Built on **`v5.0.0–v5.1.0`**'s `288 km` natural ballistic ASDS barge (`+750 kg` S1 reserve, **`2,000 / 2,000` causal Octagrabber hold-down**), flush `0.0 mm`-jump Stage 2 separation, and full-flight physics stack (**Pure-TVC `55 kN-m` `1 kHz` PWM RCS**, **4-leg aero**, **5-zone structural TPS**, **cryo boil-off + `42.0 kg` chill-down bleed**, **launch IOP `≤ 16.78 kN`**, **Summerfield side-loads**, **Saha plasma blackout**, **Stage 2 plume heating**, **closed-loop ascent Max-Q `qα` load relief**, **`5 Hz` Clarabel GFOLD MPC**, and **`65 ms` causal transonic DOB**), the flagship **`100,000.0 kg` GLOW** vehicle delivers **`1,500.0 kg` to `700 km` circular orbit** (`S1 dry 6,650 kg`, `S1 Methalox 69,230 kg` @ `Isp_sl = 332 s`, `120 kg` hot-gas RCS, `S2 dry 1,450 kg`, `220 kg` fairing jettisoned @ `110 km`, `S2 prop 20,830 kg` @ `Isp_vac = 380 s`, PEG `≤ 4.50 g`, `180 m/s` / `71.8 kg` deorbit reserve) with a **12-regime CSI Bode gate (`12/12 PASS`, `GM ≥ 6.44 dB`, `PM ≥ 44.9°`, `Flex1 ≤ -13.01 dB`)** and **1:1 C++20↔Python float64 parity**. Across **`12,360` Single-SHA (`562c0b8`) certified Earth flights**, `DM100-R` achieves **`12,360 / 12,360 (100.00%)` PASS** (`95% Wilson CI [99.97%, 100.00%]`, 1-sided `95% CP LCB = 99.98%`), **`100.000%` hull survival (`0` catastrophic)**, **`0` FDIR false positives**, **`12,350 / 12,350 (100.00%)` Stage 2 700 km orbit & fairing jettison**, **`2,000 / 2,000 (100.00%)` Wet ASDS Octagrabber capture**, and **`100.00%` 5-zone TPS safety (`max 1,071.5 K < 1,550 K`)** — paired with a **`gymnasium` RL & CBF-QP safety API (`dm100_3d.gym_env`)**, a live **Three.js + Plotly Web 3D Explorer ([Launch Live Demo](https://dongmyung378.github.io/DM100-3D-Rocket-Recovery/) | `docs/web/`)**, an **AIAA/IEEE two-column LaTeX Technical Whitepaper (`docs/paper/`)**, and an **Unreal Engine 5.4** 1080p 30 fps CFR offline visualization pipeline. *(Earlier `v4.0` experimental modules remain strictly opt-in archived reference modules for non-regression.)*

### Flagship `DM100-R` (`v5.2.0`) Live Interactive 3D Mission Showcase ([Open Interactive Web Explorer](https://dongmyung378.github.io/DM100-3D-Rocket-Recovery/))

| LC-01 Coastal Launch Pad, Hydraulic Clamps & Strongback Tower | Transonic Max-Q (`Mach 1.0`, `31.9 kPa`) Vapor Cone & 3D Clouds |
| :---: | :---: |
| ![DM100-R v5.2.0 LC-01 Launch Complex](docs/media/v52_01_lc01_liftoff.jpg) | ![DM100-R v5.2.0 Transonic Vapor Cone](docs/media/v52_02_transonic_vapor_cone.jpg) |
| **Stage 1 / Stage 2 Separation (`62.9 km`) & Ray-Traced Earth Limb** | **288 km Wet ASDS (SS4) Landing, Carbon Legs & Octagrabber Lock** |
| ![DM100-R v5.2.0 Stage Separation & Earth Limb](docs/media/v52_03_stage_sep_earth_limb.jpg) | ![DM100-R v5.2.0 Wet ASDS SS4 & Octagrabber](docs/media/v52_04_asds_ss4_octagrabber.jpg) |

---

## Flagship `DM100-R` 100-Ton Vehicle & Propulsion Specification (`100,000.0 kg` Exact GLOW)

| Subsystem | Parameter | Certified `DM100-R` Value |
| :--- | :--- | :---: |
| **Stack Total** | Gross Liftoff Weight (GLOW) / Total Height | **`100,000.0 kg`** / **`33.2 m`** (`24.0 m` S1 + `9.2 m` S2) |
| **Stage 1 Structure** | Dry Mass (Airframe, 7 Engines, Legs, Titanium Grid Fins, TPS) | **`6,650.0 kg`** |
| **Stage 1 Propellant** | Main LOX/CH₄ + Hot-Gas GOX/GCH₄ RCS | **`69,230.0 kg`** + **`120.0 kg`** |
| **Stage 1 Propulsion** | 7× Methalox Cluster (`Isp_sl / Isp_vac`, MECO Recovery Gate) | **`332 s`** / **`362 s`**, `sep_min_prop = 15,000 kg` |
| **Stage 2 Structure** | Dry Mass + Payload Fairing (Jettison @ `110 km`) | **`1,450.0 kg`** + **`220.0 kg`** |
| **Stage 2 Propulsion** | Vacuum Methalox + Closed-Loop PEG + Structural Axial Cap | **`380 s`**, **`≤ 4.50 g`** |
| **Stage 2 Propellant** | Main Propellant (incl. `180 m/s` / `71.8 kg` Controlled Deorbit) | **`20,830.0 kg`** |
| **Orbital Payload** | Target `700 km` Circular LEO / Polar SSO | **`1,500.0 kg`** |
| **CSI Stability Gate** | 12-Regime Flexible-Body Bode Gate (`verify_dm100_r_csi_gate`) | **`12 / 12 PASS`** (`GM ≥ 6.44 dB`, `PM ≥ 44.9°`, `Flex1 ≤ -13.01 dB`, `Ms ≤ 2.00`) |

### Representative Certified Earth Mission Profiles (`DM100-R v5.2.0`, `SHA 562c0b8`)

| Mission Profile | Touchdown Error | Aero Glide / Crisp Hoverslam (`z_ign` / Dur. / Last 30 m / Hover) | Peak 5-Zone TPS (`≤ 1,550 K`) | Stage 1 Main Used (RCS Rem.) | Stage 2 Net Margin (Post-Deorbit) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Earth RTLS (`36.8°` LEO 700 km, LC-01)** | **`0.006 m`** | `12.96°` AoA / `652.7 m` / `18.76 s` (**`5.04 s`** last 30 m, `0.0 s` hover) | `842.0 K` (`54.3%`) | `94.25%` (`3,984 kg`, `85.9 kg` RCS) | `+574 kg` | **PASS** |
| **Ballistic Wet ASDS SS2 Calm (`288 km`)** | **`0.038 m`** | `27.9 s` zero-hover / Octagrabber `True` | `1,025.5 K` (`66.2%`) | `92.03%` (`5,520 kg` rem) | `+655 kg` | **PASS** |
| **Ballistic Wet ASDS SS4 Hero (`288 km`, `5.5 s` BB)** | **`0.116 m`** | `11.48°` AoA / `1,037 m` / `31.2 s` (**`8.98 s`** last 30 m, `0.0 s` hover) / Octagrabber `True` (`80.7 mm` crush) | `1,034.5 K` (`66.7%`) | `92.46%` (`5,222 kg`, `59.1 kg` RCS) | `+469 kg` | **PASS** |
| **Polar SSO RTLS (`212.4° → 97.03°` SSO 700 km)** | **`0.092 m`** | `15.93°` AoA / `753 m` / `32.5 s` (`0.0 s` hover, `0.00 m/s` redrop) | `791.6 K` (`51.1%`) | `95.21%` (`3,316 kg`, `37.0 kg` RCS) | `+141 kg` | **PASS** |

---

## Verified `DM100-R` (v5.2.0) — 12,360-Flight Single-SHA (`562c0b8`) Earth Reusability Certification (`100.00%` Pass | `100.000%` Hull Survival | `0` FDIR FP)

All **6 official `DM100-R` Earth certification suites (`12,360` closed-loop 6DOF flights)** were executed at a **single frozen commit (`562c0b8`, `FSW ABI 420`, strict SIL `cpp_full`)** 100% across **4 reusable Kaggle CPU workers (`dm100-3d-cpu-worker-0..3`)** with `11.5°–15.9°` sustained lifting-body Aero Glide, crisp Falcon 9 hoverslams (`5.04 s` RTLS / `8.98 s` Wet ASDS SS4 final 30 m, `0.0 s` hover), `288 km` natural ballistic ASDS stationing (`+750 kg` S1 reserve, `2,000/2,000` causal Octagrabber hold-down capture), flush `0.0 mm`-jump Stage 2 separation, full-flight 5-zone TPS, cryo boil-off + `42 kg` chill-down bleed, launch IOP (`≤ 16.78 kN`), Summerfield side-loads, Saha plasma blackout, Stage 2 plume heating, Pure-TVC `55 kN-m` `1 kHz` PWM RCS, 4-leg aero, 5 Hz Clarabel MPC, 65 ms causal RTLS transonic DOB, closed-loop ascent load relief, and complete Stage 2 700 km orbital closure (plus `48/48` legacy `Block 2` `edge-v2` non-regression, full C++20 `144/144` + ASDS C++↔Python parity + Python `9/9` `pytest` PASS, and `< 20.0 ms` all-tick real-time WCET):

| Campaign (`DM100-R`) | Earth Mission / Domain | Cases | Passed | Pass Rate (95% Wilson CI) | Hull Survival (Cat.) | FDIR FP | Key Certified Metrics (`SHA 562c0b8`) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| **`mc-10000` (`full_v32`)** | **Full Real-World Launch & RTLS (54-Scalar LHS)** | 10,000 | **10,000** | **`100.00%`** (`[99.96%, 100.00%]`) | **`100.00%`** (`0`) | **`0`** | CP95 LCB **`99.97%`**; Pos **`p50 0.0602 m` / `p99 0.1985 m` / `max 0.937 m`**; `LB p50 25.8 s`; `Vh max 0.359 m/s`; `angA max 4.936°/s²`; `S1 p50 3,767 kg` (`min 2,474 kg`); TPS max **`965.4 K`**; S2 Orbit & Fairing **`10,000/10,000 (100%)`** (`≤ 4.50 g`, min rem `283.1 kg`) |
| **`mc-asds-wet-2000`** | **288 km Ballistic Wet 6DOF JONSWAP ASDS + Octagrabber + TPS** | 2,000 | **2,000** | **`100.00%`** (`[99.81%, 100.00%]`) | **`100.00%`** (`0`) | **`0`** | CP95 LCB **`99.85%`**; Pos **`p50 0.1494 m` / `p99 0.9032 m` / `max 1.368 m`**; `LB p50 33.0 s`; `Vh max 0.458 m/s`; `angA max 4.993°/s²`; **`S1 p50 5,388 kg` (`min 2,292 kg`)**; **Octagrabber `2,000/2,000 (100%)`**; TPS max **`1,068.7 K`** (`68.9%` limit); S2 **`2,000/2,000 (100%)`** (`min rem 214.5 kg`) |
| **`fault-mc-160`** | **Engine-Out (`7→6`, `3→2`) & Fin-Jam (`±10°`) FDIR** | 160 | **160** | **`100.00%`** (`[97.66%, 100.00%]`) | **`100.00%`** (`0`) | **`0`** | S1–S3 Engine-Out **`120/120`**, S4 Fin-Jam **`40/40`**; Pos `p50 0.0541 m` / `p99 0.1529 m` / `max 0.185 m`; `angA max 4.853°/s²`; TPS max `1,071.5 K`; S2 **`160/160 (100%)`** |
| **`fault-sensor-120`** | **6-Stratum Causal Sensor FDIR + Pad Abort + Polar SSO** | 120 | **120** | **`100.00%`** (`[96.90%, 100.00%]`) | **`100.00%`** (`0`) | **`0`** | Polar SSO **`10/10`**, Pad Abort **`10/10`**, Zero-FP **`10/10`**; Pos `p50 0.0635 m` / `p99 0.1341 m` / `max 0.161 m`; `angA max 4.196°/s²`; S2 **`110/110 (100%)`** |
| **`edge-v2`** | **48-Corner RTLS Boundary Matrix (`full_v32`)** | 48 | **48** | **`100.00%`** (`[92.59%, 100.00%]`) | **`100.00%`** (`0`) | **`0`** | Full **48/48** boundary sweep (`47` landed `p50 0.0219 m / max 0.193 m` + `1` intentional ocean abort); `angA max 4.495°/s²`; S2 **`48/48 (100%)`** |
| **`edge-asds`** | **32-Corner Ballistic Wet ASDS SS2–5 Boundary + TPS** | 32 | **32** | **`100.00%`** (`[89.28%, 100.00%]`) | **`100.00%`** (`0`) | **`0`** | Both SS5 (`Hs = 3.75 m`) storms upright on deck; Pos **`p50 0.0871 m` / `p99 0.2909 m` / `max 0.325 m`**; **Octagrabber `30/30`** ASDS landings; TPS max `1,067.5 K`; S2 **`32/32 (100%)`** |
| **Grand Total (`DM100-R`)** | **All 6 Official Earth Reusability Suites** | **12,360** | **12,360** | **`100.00%`** (`[99.97%, 100.00%]`) | **`100.000%`** (`0`) | **`0`** | **1-Sided 95% CP LCB `99.98%`**, **Stage 2 700 km Orbit & Fairing `12,350/12,350 (100.00%)`**, **Wet ASDS Octagrabber `2,000/2,000 (100.00%)`**, **Late Legs `100%`**, **5-Zone TPS `≤ 1,071.5 K < 1,550 K` `100%`** |
| **Dual-Rate WCET & UDP SIL** | **Real-Flight `DM100-R` Wet ASDS (`27,831` Ticks, `0.020 m`)** | `27,831` | **PASS** | **`100.00%`** | — | — | **All 5 Subsystems `< 20.0 ms` (`deadline_met = True`)**: C++20 CBF-QP **`p99 = 2.89 μs`** (`max 19.61 μs`); Native C++20 `dm100_fsw_daemon` **`p99 = 38.1 μs`** (`DM42` UDP RTT `p99 = 0.201 ms`, `max = 13.53 ms`, `mujoco_loaded = False`); 50 Hz Ref FSW `p99 = 1.082 ms` / `max = 13.24 ms`; 2 Hz MPC Track **`max = 7.07 ms`**; **2 Hz Init Lock `max = 7.07 ms` (`98.6%` 500 ms margin, `< 20 ms`!)** |

| `DM100-R` 12,000-Flight Earth Certification Scorecard (`v5.2.0`) | `DM100-R` Turbulent/Plume TPS, Stage 2 Orbit+Deorbit & 12-Regime CSI Bode |
| :---: | :---: |
| ![DM100-R 12k Earth V&V Scorecard](docs/results/charts/dm100r_12k_earth_vv_scorecard.png) | ![DM100-R TPS, Stage 2 & CSI Envelope](docs/results/charts/dm100r_aerothermal_stage2_envelope.png) |

| `DM100-R` Dual-Rate (`50 Hz / 2 Hz`) Real-Flight Wet ASDS WCET & Native Binary `DM42` UDP SIL Audit (`ABI 420`) |
| :---: |
| ![DM100-R FSW WCET & UDP SIL Audit](docs/results/charts/v40_fsw_wcet_jitter.png) |

- **Full `DM100-R` (v5.2.0) 12,360-Flight Earth Certification Report**: [docs/results/dm100_r_certification_report.md](docs/results/dm100_r_certification_report.md)
- **AIAA/IEEE Publication Whitepaper (LaTeX + BibTeX)**: [docs/paper/dm100_3d_technical_paper.tex](docs/paper/dm100_3d_technical_paper.tex) | [docs/paper/references.bib](docs/paper/references.bib)
- **Interactive Three.js + Plotly Web 3D Replay & 12k Earth MC Explorer**: [**Open Live on GitHub Pages**](https://dongmyung378.github.io/DM100-3D-Rocket-Recovery/) | [docs/web/index.html](docs/web/index.html) (or local `python -m http.server 8000 -d docs/web`)
- **Standard Gymnasium RL & Pluggable Recovery Safety API**: [`dm100_3d.gym_env.DM100LandingEnv`](src/dm100_3d/gym_env.py) supporting Earth `"rtls"` and `"asds"` modes (plus archived `v4.0` opt-in reference modules) with pure C++20 5-barrier CBF-QP shielding.

---

<details>
<summary><strong>Historical Certification Campaigns &amp; Offline UE 5.4 Showcase Archive (v2.2 → v3.2.0)</strong></summary>

### Offline Unreal Engine 5.4 Showcase Gallery (`v2.3` / `v3.1`)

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

Full `v2.2.0` architecture & Step-0 Amdahl profiling report: [docs/results/v2_2_cpp20_full_engine_report.md](docs/results/v2_2_cpp20_full_engine_report.md) | `v2.1.0` kernel benchmark: [docs/results/v2_1_cpp20_benchmark.md](docs/results/v2_1_cpp20_benchmark.md)

</details>

---

## Architecture Overview (Physics, GNC, SIL & Offline UE 5.4 Pipeline)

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

# 4. Run DM100-R local validation or offload mass Monte Carlo shards to free Kaggle CPU (4 vCPU/shard)
python scripts/evaluate_3d.py --suite edge-v2 --vehicle-preset dm100_r --physics-v2-preset block2 --gnc-v2-preset block2 --backend cpp_full
python scripts/kaggle/push_kaggle_shards.py --suite mc-10000 --shards 12 --batch 0/3 --vehicle-preset dm100_r --physics-v2-preset full_v32 --gnc-v2-preset full_v32 --backend cpp_full

# 5. Render 1080p 30 fps CFR UE 5.4 + Live Telemetry HUD showcase videos locally
python scripts/render_v2_showcase.py --replays-dir artifacts/replays_v2 --out-dir ue5/renders/v2_showcase
```

## Documentation & Benchmarks

- [Interactive Web 3D Explorer — Live GitHub Pages Demo](https://dongmyung378.github.io/DM100-3D-Rocket-Recovery/) (`docs/web/index.html`)
- [**DM100-R (v5.2.0) 12,360-Flight Earth Orbital Reusability & FSW Certification Report** (docs/results/dm100_r_certification_report.md)](docs/results/dm100_r_certification_report.md)
- [AIAA/IEEE Two-Column LaTeX Whitepaper (docs/paper/dm100_3d_technical_paper.tex)](docs/paper/dm100_3d_technical_paper.tex)
- [v4.0–v4.1.1 Platform Archive & Opt-In Reference Modules Note (docs/results/v4_0_platform_nextgen_report.md)](docs/results/v4_0_platform_nextgen_report.md)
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
