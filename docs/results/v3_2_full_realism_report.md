# DM100 3D `v4.1.1` — Full Real-World Launch, Aero-Thermal & Causal Sensor FDIR Report

> **FSW ABI**: `400` (`dm100_fsw` SIL: `0` MuJoCo/Plant headers, `0` GCC warnings)
> **Total Certified Kaggle CPU Flights**: **1,120 flights** (`Catastrophic = 0`, `Sensor FDIR FP = 0`)

## 1. Executive Certification Summary

| Campaign | Preset | Pass Rate | 95% Wilson CI | Catastrophic | FDIR FP | Archive |
|---|---|---:|---:|---:|---:|---|
| **`mc-1000` (Full Realism)** | `block2` + `full_v32` | **1000/1000 (100.00%)** | `[99.62%, 100.00%]` | **0** | **0** | `validation_3d_v32_mc1000.json.gz` |
| **`fault-sensor-120` (Sensor FDIR + SSO)** | `block2` + `full_v32` | **120/120 (100.00%)** | `[96.90%, 100.00%]` | **0** | **0** | `validation_3d_v32_fault_sensor_120.json` |

## 2. Integrated Causal Sensor FDIR Scorecard (`fault-sensor-120`)

| Stratum | Fault / Realism Scenario | Pass Rate | Catastrophic | FDIR FP | P95 Pos Err |
|---|---|---:|---:|---:|---:|
| `S1-RadarStuck` | Stuck Radar Altimeter -> Baro+GPS Fallback | **30/30 (100.0%)** | 0 | 0 | 0.175 m |
| `S2-RadarBiasRAIM` | Radar Step Bias (±4.5–10 m) + Plume -> chi^2 RAIM | **30/30 (100.0%)** | 0 | 0 | 0.106 m |
| `S3-GyroRampTMR` | Runaway Gyro Ch0 Ramp + Pyro Sep Shock -> TMR Voter | **30/30 (100.0%)** | 0 | 0 | 0.145 m |
| `S4a-PadAbort` | Pre-Liftoff Engine Fault -> Hold-Down Pad Abort | **10/10 (100.0%)** | 0 | 0 | N/A (Pad) |
| `S4b-PolarSSO` | Multi-Azimuth Launch (212–214 deg) -> ~97.8 deg SSO | **10/10 (100.0%)** | 0 | 0 | 0.121 m |
| `S4c-NominalZeroFP` | Heavy Wind + Pyro/Plume -> Sensor FDIR Zero-FP Audit | **10/10 (100.0%)** | 0 | 0 | 0.384 m |

![DM100 3D v4.1.1 Integrated Sensor FDIR Scorecard](charts/v32_sensor_fdir_scorecard.png)

## 3. Full Real-World Launch, Aero-Thermal & FTS Audit (`mc-1000`, `n = 1000`; Pad Abort & SSO from `fault-sensor-120`)

| Subsystem | Physical Model | Spec Limit | Certified Result |
|---|---|---:|---:|
| **Hold-Down Clamps & Pad Abort** | `T = 0..1.6 s` 7-engine Pc gate | Safe shutdown | **10/10 Pad Aborts safe**, 0 false aborts |
| **36 m Launch Tower Clearance** | 7-station hull + `+1.2°` pitch-away | `≥ 0.50 m` | Min **12.72 m** (Mean **12.82 m**) |
| **Zero-g Coast Ullage Settling** | `0.85 s / 3,600 N` axial RCS | `0` cavitation | **1000/1000** zero-cavitation (1000 burns) |
| **1-Mode Longitudinal POGO** | `14–22 Hz` ODE + 500 Hz IMU feed | `≤ 0.50 g` | Max **0.0252 g** (P99 **0.0249 g**) |
| **Transonic CP Shift & Buffet** | `Mach 0.85–1.25` CP + buffet | All criteria | 100% absorbed by CSI + DOB |
| **1D TPS Thermal & Ti Fin Scale** | Radiation/convection `T_tps(t)` | `≤ 1,550 K` | Max **346.2 K**, Max **1.47 MJ/m²** |
| **Ascent IIP FTS Corridor** | Real-time ballistic IIP cross-track | `≤ 25.0 km` | Max **8.72 km** (P99 **2.98 km**) |
| **Multi-Azimuth Polar SSO** | WGS84 $J_2$ (`212–214°` from `37° N`) | `~97.8°` SSO | Mean **97.56°** (`[96.63°, 98.51°]`) |

![DM100 3D v3.2.0 TPS, POGO & FTS Audit](charts/v32_tps_pogo_transonic_audit.png)

![DM100 3D v3.2.0 Tower, Ullage & Polar SSO](charts/v32_holddown_ullage_sso.png)
