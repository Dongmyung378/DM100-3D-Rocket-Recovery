# DM100-R Milestone v8.1 Single-SHA Exit Certification Gate Report

- **Certified Single-SHA**: `c452dadfba03472d56717dd319e083046f1b54a3`
- **Branch**: `feat/v6.0-core-physics-fsw` (`main` untouched at `v5.3.0` `5b28dac`)
- **Execution**: 100% Kaggle 4-vCPU Linux GCC 13.3.0 (`-Werror -ffp-contract=off`)
- **Vehicle & Spec Lock**: `100,000.0 kg` GLOW (`1,700 kg RTLS / 2,100 kg ASDS`), `12,000 kg` RTLS separation gate, `2.0 m` RTLS / `2.5 m` ASDS touchdown spec
- **DO-178C RTM & Integrity**: `18/18 (100.0%)` verified, `CHECKSUMS.sha256` verified

## 1. Single-SHA Verification Matrix

| Suite / Gate | Cases | Outcome / Pass Rate | Key Measured v8.1 Telemetry |
| :--- | :---: | :---: | :--- |
| Linux GCC 13.3.0 `-Werror` Zero-Heap Sanitizer | 8-Phase + CBF + Alloc + FDIR | **PASS (`100%`)** | `ABI=420`, `HeapAllocs=0 (0 B)`, `FswAsserts=0` |
| Full `pytest` Regression Suite (`not slow`) | 213 | **`213 / 213 (100.00%)`** | Full C++20/Python parity + v7.0/v8.1 GNC + 24D/6DOF Safe-RL |
| `mc-v65-rtls` (v8.1 64D LHS Equatorial + Polar SSO) | 400 | **Landed `400/400 (100.00%)`**, Cat `0`, Spec `400/400 (100.00%)` | `CEP50=0.067 m`, `CEP95=0.175 m`, `max=1.331 m`, `S1 burned med=96.40%`, `Al-Li max=340.0 K`, `RCS min=48.2 kg` |
| `mc-v65-asds-wet` (v8.1 Cummins 6DOF + 4-DP + Tayfun + Stribeck) | 200 | **Landed `200/200 (100.00%)`**, Cat `0`, Spec `200/200 (100.00%)` | `CEP50=0.095 m`, `CEP95=0.361 m`, `max=1.484 m`, `S1 burned med=95.30%`, `Al-Li max=348.4 K`, `DP max=9.11 m`, `RCS min=43.6 kg` |
| `fault-compound-80` (v8.1 Compound Multi-Fault + Divert + Wave-Off) | 80 | **Non-WaveOff Safe `70/70`**, Spec `58/80 (72.50%)` | `Al-Li max=346.5 K`, `Orbit 80/80` |

## 2. Propellant Balance, Attribution and Tail-Risk Artifacts

- **Nominal Full-Spec & Hull Survival**: `600 / 600 (100.00%)` full DO-178C specification pass and `600 / 600 (100.00%)` upright Stage 1 landings (`400/400` RTLS with `0` Stage 1 failures and `200/200` Wet ASDS Cummins 6DOF + 4-DP barge landings).
- **SpaceX-Balanced Propellant Utilization**: RTLS Stage 1 burned median `96.40%` (`min=1314.5 kg`, `med=2418.3 kg` of `67,140 kg`, RCS `min=48.2 kg`); Wet ASDS Stage 1 burned median `95.30%` (`min=1230.0 kg`, `med=3139.4 kg` of `66,740 kg`, RCS `min=43.6 kg`).
- **Stage 2 Orbital Attribution**: Zero Stage 2 `upper_stage_orbit` failures across all `600` nominal flights (`400/400` RTLS and `200/200` ASDS).
- **Angular Acceleration Envelope**: RTLS `p95=4.52 deg/s^2`, `max=4.97 deg/s^2`; Wet ASDS `p95=4.18 deg/s^2`, `max=4.64 deg/s^2` (spec ceiling `5.00 deg/s^2`).
- **Sobol Sensitivity and EVT Tail-Risk Audits**: `sobol_evt_rtls.json` / `sobol_evt_rtls.png` and `sobol_evt_asds.json` / `sobol_evt_asds.png`.
- **Linux GCC 13.3.0 Sanitizer and Full Pytest Log**: `pytest_sanitizer_report.txt`.

## 3. Scorecard Figure

![DM100-R v8.1 Multiphysics Certification Scorecard](v70_multiphysics_cert_scorecard.png)
