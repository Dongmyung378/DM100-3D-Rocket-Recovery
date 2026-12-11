# DM100-R Milestone v7.0 Single-SHA Exit Certification Gate Report

- **Certified Single-SHA**: `2e8df2b04e4b16af8eb051d4cb62badfa27391e9`
- **Branch**: `feat/v6.0-core-physics-fsw` (`main` untouched at `v5.3.0` `5b28dac`)
- **Execution**: 100% Kaggle 4-vCPU Linux GCC 13.3.0 (`-Werror -ffp-contract=off`)
- **Scope**: 34 Milestone `v7.0` upgrades (`Batch 7.0-A/B/C`, 89/116 = 76.7%)
- **DO-178C RTM & Integrity**: `18/18 (100.0%)` verified, `CHECKSUMS.sha256` verified

## 1. Single-SHA Verification Matrix

| Suite / Gate | Cases | Outcome / Pass Rate | Key Measured v7.0 Telemetry |
| :--- | :---: | :---: | :--- |
| Linux GCC 13.3.0 `-Werror` Zero-Heap Sanitizer | 8-Phase + CBF + Alloc + FDIR | **PASS (`100%`)** | `ABI=420`, `HeapAllocs=0 (0 B)`, `FswAsserts=0` |
| Full `pytest` Regression Suite (`not slow`) | 210 | **`210 / 210 (100.00%)`** | Batch 7.0-A/B/C + full legacy parity + 24D/6DOF Safe-RL |
| `mc-v65-rtls` (v7.0 Wander-Azimuth + NRLMSISE + Rubin POGO + 2-Node TPS) | 400 | **Landed `399/400 (99.75%)`**, Cat `5`, Spec `376/400 (94.00%)` | `CEP50=0.067 m`, `CEP95=0.536 m`, `Al-Li max=340.3 K`, `POGO max=0.0012 g`, `Bind p99=0.172`, `RCS min=58.9 kg` |
| `mc-v65-asds-wet` (v7.0 Cummins 6DOF + 4-DP + Tayfun + Stribeck + Vortex) | 200 | **Landed `200/200 (100.00%)`**, Cat `0`, Spec `187/200 (93.50%)` | `CEP50=0.183 m`, `CEP95=1.306 m`, `Al-Li max=346.7 K`, `DP max=9.26 m`, `Bind max=0.155`, `RCS min=53.3 kg` |
| `fault-compound-80` (v7.0 Compound Multi-Fault + Divert + Wave-Off) | 80 | **Safe `68/80 (85.00%)`**, Spec `46/80 (57.50%)` | `Al-Li max=342.7 K`, `Cat=11` |

## 2. Failure Attribution & Tail-Risk Artifacts

- **Stage 1 Hull Survival (Nominal Suites)**: `600 / 600 (100.00%)` across `mc-v65-rtls` (`399` upright landings + `1` non-catastrophic `standing_unstable`, `0` Stage 1 collisions) and `mc-v65-asds-wet` (`200 / 200` upright Cummins 6DOF + 4-DP barge landings, `0` ocean contact).
- **RTLS `Cat=5` Clarification**: All `5` `catastrophic_failure` flags in `mc-v65-rtls` originated strictly from Stage 2 `upper_stage_orbit` shortfalls under extreme 64D Polar SSO dispersion; Stage 1 landed cleanly (`0.04` to `0.11 m`) on all 5 flights.
- **Sobol Sensitivity & EVT Tail-Risk Audits**: `sobol_evt_rtls.json` / `sobol_evt_rtls.png` and `sobol_evt_asds.json` / `sobol_evt_asds.png`.
- **Linux GCC 13.3.0 Sanitizer & Full Pytest Log**: `pytest_sanitizer_report.txt`.

## 3. Scorecard Figure

![DM100-R v7.0 Multiphysics Certification Scorecard](v70_multiphysics_cert_scorecard.png)
