# DM100 3D v3.0.0 — 12,000-Flight Ultra-High-Reliability MC Certification & 3-Way AI-Hybrid GNC Benchmark

## 1. Executive Summary: 10,000 RTLS + 2,000 ASDS Statistical Certification

All 12,000 full-flight `float64` RK4 closed-loop 6DOF flights were executed on reusable free Kaggle CPU workers (`dm100-3d-cpu-worker-0..3`, `cpp_full` strict SIL, zero GPU quota).

| Suite | Design | Cases | Passed | Pass Rate | 1-Sided 95% CP LCB | DEFF_bin | Catastrophic | FDIR FP | CEP50 [m] | CEP99 [m] | Wall Time |
| :--- | :--- | ---: | ---: | :---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| **`mc-10000` (RTLS)** | `20×500` 54-scalar LHS | 10,000 | **9,920** | **99.200%** | **99.037%** | 0.531 | **3** | **0** | 0.0646 | 0.2176 | 9.42 s (26.2 CPU-h) |
| **`mc-asds-2000` (ASDS)** | `20×100` 22-scalar LHS | 2,000 | **1,890** | **94.50%** | **93.59%** | 0.719 | **6** | **0** | 0.0799 | 0.3062 | 9.19 s (5.1 CPU-h) |

### Extreme Value Theory (GPD Peaks-Over-Threshold at P95) Tail-Risk Analysis

| Suite | P95 Threshold `u` [m] | GPD Shape `ξ` | GPD Scale `σ` [m] | `10⁻⁴` Return Level [m] | `10⁻⁵` Return Level [m] | Spec Limit |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `mc-10000` (RTLS) | 0.1545 | +0.3256 | 0.0338 | 0.8366 | 1.7141 | `2.00 m` |
| `mc-asds-2000` (ASDS) | 0.2112 | +0.5112 | 0.0371 | 1.8819 | 5.7957 | `2.00 m` |

## 2. 3-Way Fair GNC Comparative Study (Identical Physics, Seeds & Causal Observations)

- **(A) Pure GFOLD MPC (`v2.3.0`)**: Certified 2 Hz Clarabel SOCP GFOLD MPC + VB.
- **(B) Pure RL (PPO)**: 24→64→64→3 float64 tanh MLP trained on Kaggle GPU (`dm100-3d-gpu-rl-worker-0`), directly commanding 3D terminal thrust vector without CBF.
- **(C) Hybrid RL Residual + GFOLD MPC + C++20 CBF-QP**: Bounded PPO residual added to GFOLD MPC & filtered via zero-alloc C++20 Dykstra CBF-QP (`delta_rl = 0` fallback).

### 2.1 In-Distribution Benchmark (`gnc-bench-indist`, 40 Held-Out RTLS + ASDS Cases)

| Controller | Passed | Pass Rate | Catastrophic | All-Case Med Err [m] | All-Case P95 [m] | Med Fuel Rem [kg] | Mean / Max Latency [ms] | CBF Interventions | CBF Fallbacks |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **(A) Pure GFOLD MPC** | 39/40 | **97.5%** | **0** | 0.0541 | 0.1264 | 3443.6 | MPC max `13.50` | — | — |
| **(B) Pure RL (PPO)** | 1/40 | **2.5%** | **15** | 1.9307 | 5.3986 | 2648.1 | `0.0163` / `3.087` | — | — |
| **(C) Hybrid RL+MPC+CBF** | 39/40 | **97.5%** | **0** | 0.0567 | 0.1667 | 3437.3 | `0.0173` / `3.039` | 32,044 (63.98%) | 5 |

### 2.2 Out-of-Distribution Benchmark (`gnc-bench-ood`, 40 Unseen Stress Cases)

| Controller | Passed | Pass Rate | Catastrophic | All-Case Med Err [m] | All-Case P95 [m] | Med Fuel Rem [kg] | Mean / Max Latency [ms] | CBF Interventions | CBF Fallbacks |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **(A) Pure GFOLD MPC** | 16/40 | **40.0%** | **3** | 0.1628 | 11.3667 | 4365.4 | MPC max `11.77` | — | — |
| **(B) Pure RL (PPO)** | 0/40 | **0.0%** | **13** | 5.6068 | 42.1265 | 4495.5 | `0.0163` / `3.143` | — | — |
| **(C) Hybrid RL+MPC+CBF** | 16/40 | **40.0%** | **1** | 0.1443 | 2.2520 | 4366.0 | `0.0180` / `0.598` | 40,383 (70.53%) | 190 |

## 3. Publication Charts

![v30_mc10000_tail_risk_gpd.png](charts/v30_mc10000_tail_risk_gpd.png)

![v30_rl_training_curves.png](charts/v30_rl_training_curves.png)

![v30_3way_gnc_comparison.png](charts/v30_3way_gnc_comparison.png)

![v30_cbf_safety_envelope.png](charts/v30_cbf_safety_envelope.png)

## 4. Residual Failure Pareto (`mc-10000` & `mc-asds-2000`)

### `mc-10000` (RTLS)
- `angular_acceleration`: 29
- `touchdown`: 27
- `engine_off_standing`: 26
- `ascent_high_q_alpha`: 7
- `leg_stroke`: 1
- `leg_force`: 1
- `contact_load_g`: 1

### `mc-asds-2000` (ASDS)
- `angular_acceleration`: 46
- `touchdown`: 42
- `ascent_high_q_alpha`: 30
- `engine_off_standing`: 7
- `upper_stage_orbit`: 1

