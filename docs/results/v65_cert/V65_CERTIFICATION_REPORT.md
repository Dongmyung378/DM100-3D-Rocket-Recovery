# DM100-R Milestone v6.5 Exit Certification Gate Report

- **Certified Single-SHA**: `387e18eb15e122065d326b248a44c4978f128b94`
- **Branch**: `feat/v6.0-core-physics-fsw` (`main` untouched at certified `v5.3.0` baseline `5b28dac`)
- **Execution Environment**: 100% Kaggle 4-vCPU Linux GCC 13.3.0 workers (7 parallel runs across Wave 1 and Wave 2, 0 local simulations)
- **Scope**: All 29 Milestone `v6.5` upgrades (`Batch 6.5-A`, `Batch 6.5-B`, `Batch 6.5-C`)

## 1. Verification Matrix (Single-SHA `387e18e`)

| Suite / Gate | Cases / Evals | Pass Rate / Outcome | Key Measured Telemetry | Artifact |
| :--- | :---: | :---: | :--- | :--- |
| Linux GCC 13.3.0 `-Werror` Zero-Heap Sanitizer | 8-Phase + CBF + Alloc + FDIR | **PASS (`100%`)** | `ABI=420`, `sizeof(ctrl)=215712`, `HeapAllocs=0 (0 B)`, `FswAsserts=0` | [pytest_sanitizer_report.txt](pytest_sanitizer_report.txt) |
| Full `pytest` Regression Suite (`not slow`) | 187 | **`187 / 187 (100.00%)`** | C++20/Python parity `< 1e-6`, ADMM MPC `< 1e-9`, 5-Zone TPS, CUSUM FDIR, 50.9 m/s jetstream | [pytest_sanitizer_report.txt](pytest_sanitizer_report.txt) |
| `mc-v65-rtls` (64D Cholesky LHS, incl. 120 Polar SSO) | 400 | **`366 / 400 (91.50%)`** | Landed `398/400 (99.5%)`, `0` crashes, `0` roll fails, `0` TPS fails, `p50=0.070 m`, `p95=0.755 m`, `RCS min=75.4 kg`, `AscG max=3.85 g`, `TPS max=778.3 K` | [mc_v65_rtls_report.json](mc_v65_rtls_report.json) |
| `mc-v65-asds-wet` (38D Cholesky LHS, 315 km Wet ASDS) | 200 | **`194 / 200 (97.00%)`** | Landed **`200/200 (100.0%)`**, `0` crashes, `0` roll fails, `0` TPS fails, `0` orbit fails, `p50=0.171 m`, `p95=0.765 m`, `RCS min=56.5 kg`, `AscG max=3.83 g`, `TPS max=850.7 K` | [mc_v65_asds_wet_report.json](mc_v65_asds_wet_report.json) |
| `fault-compound-80` (Simultaneous Multi-Subsystem Faults) | 80 | **`55 / 80 (68.75%)` full pass** | **`69 / 80 (86.25%)` safe outcomes** (`49 landed`, `20 splashdown_abort`, `0 tip_over`, `0 standing_unstable`) | [fault_compound_80_report.json](fault_compound_80_report.json) |
| Adversarial Falsification RTLS (`12D` CMA-ES + SubsetSim) | 53 | **Completed** | Worst adversarial corner logged (`49.96 m/s` jet shear + `35.2 s` GPS blackout + `3.15 deg` slope) | [falsify_rtls_both.json](falsify_rtls_both.json) |
| Adversarial Falsification ASDS (`12D` CMA-ES + SubsetSim) | 63 | **Completed** | Worst CMA-ES (`6.93 m`) and SubsetSim (`0.071 m`) adversarial runs still landed safely on deck | [falsify_asds_both.json](falsify_asds_both.json) |
| Sobol GSA + GPD Extreme Value Theory (`10^-6`) | 600 | **Certified** | Oxford Navy `#002147` publication plots with zero overlap | [sobol_evt_rtls.png](sobol_evt_rtls.png), [sobol_evt_asds.png](sobol_evt_asds.png) |

## 2. Telemetry Envelope Verification (`v6.5` Targets)

- **3-Rate Avionics (`B14`) & Native C++20 FOH ADMM MPC (`B13`, `L9.1`)**: Pure C++20 zero-heap inner `200 Hz` loop + `50 Hz` GNC/MEKF/CBF + `5 Hz` FOH ADMM MPC; median solve time `0.826 ms` (RTLS) / `1.576 ms` (ASDS 5-probe wave-phase sync).
- **RCS Margin (`140 kg` tank)**: Minimum remaining RCS across all 600 flights is `75.4 kg` (`53.9%`) on RTLS and `56.5 kg` (`40.4%`) on Wet ASDS (target `> 50 kg`).
- **Thermal & Pressure Stability (`B16`, `B17`, `B19`, `B20`, `L2.1`, `L16.2`)**: Peak ascent axial load `<= 3.85 g` (staged `7 -> 5 -> 3 -> 0` soft MECO), 5-Zone TPS peak skin temperature `778.3 K` (RTLS) and `850.7 K` (ASDS) vs `1,550 K` limit (`600/600` pass), 2-tank autogenous pressurization (`3.2` to `4.2 bar`) and post-landing passivation `600/600` pass.
- **Roll & Structural Stability (`L9.3`, `L15.4`)**: `600 / 600 (100.0%)` pass on roll stability, angular rate, and structural integrity across RTLS and Wet ASDS.
