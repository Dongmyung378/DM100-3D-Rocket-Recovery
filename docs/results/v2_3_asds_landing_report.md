# DM100 3D v2.3.0 — Autonomous Spaceport Drone Ship (ASDS) 6DOF Ocean Landing V&V Report

## 1. Executive Summary & Go/No-Go Release Gates

All full-flight simulations were executed on free Kaggle CPU workers (`dm100-3d-cpu-worker-0..3`, `enable_gpu=false`, ISO C++20 `cpp_full` engine with strict IEEE-754 float64).

| Suite | Cases | Passed | Pass Rate | 1-Sided 95% CP LCB | Catastrophic | Gate Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `mc-asds` (SS2-SS4, 10x50 LHS) | 500 | 492 | 98.40% | 97.13% | 0 | PASS |
| `edge-asds` (SS2-SS4 nominal/fault/auto) | 30 | 28 | 93.33% | — | 0 | CHECK |
| `edge-asds` (SS5 extreme stress) | 2 | 0 | 0.0% | — | 0 | Diagnostic |
| `asds-envelope` (10 Hs x 5 Wind) | 50 | 29 | 58.0% | — | 20 | Boundary Map |
| `edge-v2` (RTLS Non-Regression) | 48 | 47 | 97.92% | — | 0 | PASS |

### Key ASDS Touchdown Performance (`mc-asds` Passed Cases)

- **Deck-Relative CEP50**: `0.0812 m` (P95: `0.2073 m`, Max: `1.4136 m`, Spec <= `2.00 m`)
- **Deck-Relative Normal Speed Vz**: Median `0.789 m/s`, P95 `0.994 m/s` (Spec <= `1.50 m/s`)
- **Deck-Relative Touchdown Tilt**: Median `0.131 deg`, P95 `0.464 deg` (Spec <= `3.00 deg`)
- **Mean Simulation Wall Time (`cpp_full`)**: `8.71 s/flight`
- **Total `edge-asds` Catastrophic Count**: `0`

## 2. Sea State Breakdown (`mc-asds`, N=500)

| Sea State | Hs Range | Cases | Passed | Pass Rate | 95% CP LCB | CEP50 [m] | P95 Err [m] |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SS2 | 0.50-1.00 m | 127 | 127 | 100.00% | 97.67% | 0.0675 | 0.1497 |
| SS3 | 1.00-1.75 m | 183 | 182 | 99.45% | 97.43% | 0.0763 | 0.1744 |
| SS4 | 1.75-2.50 m | 190 | 183 | 96.32% | 93.19% | 0.1040 | 0.2735 |

## 3. Charts

![v23_asds_pass_by_ss.png](charts/v23_asds_pass_by_ss.png)

![v23_asds_envelope_heatmap.png](charts/v23_asds_envelope_heatmap.png)

![v23_asds_touchdown_scatter.png](charts/v23_asds_touchdown_scatter.png)

## 4. Residual Failure Forensics (`mc-asds`)

- `ascent_high_q_alpha`: 7
- `touchdown`: 2
- `angular_acceleration`: 1

## 5. `edge-asds` Case-by-Case Summary (32 Cases)

| Scenario | Mode | Outcome | Pass | Rel Err [m] | Rel Vz [m/s] | Rel Tilt [deg] | Deck Tilt [deg] |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| `asds-01-ss2-calm-nominal` | ASDS | `landed` | PASS | 0.032 | 0.845 | 0.10 | 0.00 |
| `asds-02-ss3-nominal-hero` | ASDS | `landed` | PASS | 0.018 | 0.684 | 0.09 | 0.09 |
| `asds-03-ss3-head-sea` | ASDS | `landed` | PASS | 0.043 | 0.845 | 0.16 | 0.22 |
| `asds-04-ss3-beam-sea` | ASDS | `landed` | PASS | 0.128 | 0.540 | 0.46 | 0.50 |
| `asds-05-ss3-quartering-135` | ASDS | `landed` | PASS | 0.044 | 0.808 | 0.31 | 0.33 |
| `asds-06-ss3-following-180` | ASDS | `landed` | PASS | 0.111 | 0.822 | 0.07 | 0.01 |
| `asds-07-ss3-phase-a` | ASDS | `landed` | PASS | 0.038 | 0.819 | 0.13 | 0.34 |
| `asds-08-ss3-phase-b` | ASDS | `landed` | PASS | 0.047 | 0.887 | 0.24 | 0.17 |
| `asds-09-ss3-phase-c` | ASDS | `landed` | PASS | 0.084 | 0.700 | 0.08 | 0.10 |
| `asds-10-ss3-phase-d` | ASDS | `landed` | PASS | 0.134 | 0.800 | 0.08 | 0.36 |
| `asds-11-ss4-moderate-head` | ASDS | `landed` | PASS | 0.078 | 0.481 | 0.27 | 0.11 |
| `asds-12-ss4-beam-roll` | ASDS | `landed` | PASS | 0.035 | 0.297 | 0.13 | 0.63 |
| `asds-13-ss4-quartering-rough-hero` | ASDS | `landed` | PASS | 0.061 | 0.837 | 0.06 | 0.07 |
| `asds-14-ss4-barge-yaw-60` | ASDS | `landed` | PASS | 0.033 | 0.970 | 0.03 | 0.16 |
| `asds-15-ss4-high-delay-dropout` | ASDS | `landed` | PASS | 0.247 | 0.647 | 0.16 | 0.64 |
| `asds-16-ss4-phase-a` | ASDS | `landed` | PASS | 0.163 | 0.626 | 0.34 | 1.22 |
| `asds-17-ss4-phase-b` | ASDS | `landed` | PASS | 0.176 | 0.852 | 0.16 | 1.09 |
| `asds-18-ss4-heavy-low-thrust` | ASDS | `landed` | FAIL | 0.082 | 0.719 | 0.34 | 1.29 |
| `asds-19-ss4-light-high-thrust` | ASDS | `landed` | PASS | 0.045 | 1.050 | 0.28 | 0.53 |
| `asds-20-ss4-gust-terminal-deck` | ASDS | `landed` | PASS | 0.065 | 0.573 | 0.09 | 0.10 |
| `asds-21-ss4-dryden-turbulence` | ASDS | `landed` | FAIL | 0.221 | 0.475 | 0.29 | 0.74 |
| `asds-22-ss4-gps-blackout-45s` | ASDS | `landed` | PASS | 0.040 | 0.505 | 0.17 | 0.48 |
| `asds-23-ss3-displaced-barge-short` | ASDS | `landed` | PASS | 0.133 | 0.708 | 0.14 | 0.60 |
| `asds-24-ss3-displaced-barge-cross` | ASDS | `landed` | PASS | 0.066 | 0.817 | 0.18 | 0.42 |
| `asds-25-ss3-eo-entry-burn` | ASDS | `landed` | PASS | 0.061 | 0.876 | 0.03 | 0.09 |
| `asds-26-ss3-eo-landing-burn` | ASDS | `landed` | PASS | 0.070 | 0.786 | 0.02 | 0.28 |
| `asds-27-ss3-fin-jam-pos8deg` | ASDS | `landed` | PASS | 0.084 | 0.789 | 0.07 | 0.22 |
| `asds-28-ss3-fin-jam-neg8deg` | ASDS | `landed` | PASS | 0.107 | 0.891 | 0.14 | 0.55 |
| `asds-29-ss3-auto-select-asds` | ASDS | `landed` | PASS | 0.122 | 0.695 | 0.26 | 0.50 |
| `asds-30-ss3-auto-select-rtls` | RTLS | `landed` | PASS | 0.057 | 0.684 | 0.40 | 0.00 |
| `asds-31-ss5-extreme-head` | ASDS | `landed` | FAIL | 0.028 | 0.973 | 0.60 | 0.15 |
| `asds-32-ss5-extreme-quartering` | ASDS | `landed` | FAIL | 0.249 | 0.352 | 0.24 | 1.37 |
