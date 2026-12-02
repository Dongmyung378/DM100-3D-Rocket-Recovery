# DM100 3D v4.1.1 — Block 2 Hardware Trade, 23-Metric Margin & Wet ASDS Report

## 1. Executive Summary (3-Tier Go/No-Go Scorecard)

| Validation Suite | Vehicle / Config | Pass / N | Pass Rate | 95% Wilson CI | Catastrophic |
|---|---|---:|---:|---|---:|
| `mc-1000` (54-scalar LHS RTLS) | **Block 2 (`Δm = 0.0 kg`)** | **1000 / 1000** | **100.00%** | [99.62%, 100.00%] | 0 |
| `mc-asds-wet` (`μ ∈ [0.25, 0.40]` + Spread + DP) | **Block 2 Wet ASDS** | **500 / 500** | **100.00%** | [99.24%, 100.00%] | 0 |
| `fault-mc-160` (Engine-Out & Fin-Jam FDIR) | **Block 2** | **160 / 160** | **100.00%** | [97.66%, 100.00%] | 0 |
| `edge-v2` (Deterministic Boundary Suite) | **Block 2** | **48 / 48** | **100.00%** | [92.59%, 100.00%] | 0 |

- **3-Tier Margin Gate (`mc-1000`)**: Propellants `<= 95.0%` (**3/3**), Safety/Structural/Touchdown Limits `<= 90.0%` (**20/20**).
- **Block 2 Wet ASDS Crush-Core Engagement**: median plastic crush = `5.7 cm`, max = `18.0 cm` (of `25.0 cm` honeycomb allowance).

## 2. Full 23-Metric Resource & Safety Margin Audit (`mc-1000` Block 2 vs `mc-10000` v3.0 Legacy)

| Metric | Tier Cap | v3.0 Legacy Max | v4.1.1 Block 2 Median | v4.1.1 Block 2 P99 | v4.1.1 Block 2 Max | > Cap Count | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Stage 1 Main Prop Burned | <= 95% | 96.7% | 94.6% | 94.8% | **94.8%** | 0 | **PASS** |
| Stage 1 RCS Cold-Gas Burned | <= 95% | 31.4% | 44.3% | 56.6% | **60.6%** | 0 | **PASS** |
| Stage 2 Vac Prop Burned | <= 95% | 98.1% | 94.2% | 94.5% | **94.8%** | 0 | **PASS** |
| Dynamic Pressure (q) | <= 90% | 78.5% | 71.0% | 72.5% | **72.9%** | 0 | **PASS** |
| Entry Heat Flux | <= 90% | 27.2% | 16.5% | 18.4% | **19.1%** | 0 | **PASS** |
| Ascent Axial Load (g) | <= 90% | 77.5% | 75.1% | 76.6% | **77.4%** | 0 | **PASS** |
| Recovery Flight Load (g) | <= 90% | 83.8% | 69.8% | 71.5% | **72.2%** | 0 | **PASS** |
| Peak Angular Rate | <= 90% | 80.1% | 78.9% | 79.8% | **80.1%** | 0 | **PASS** |
| Peak Angular Accel | <= 90% | 189.0% | 66.5% | 77.9% | **86.3%** | 0 | **PASS** |
| Peak Roll Excursion | <= 90% | 66.5% | 22.4% | 47.9% | **65.9%** | 0 | **PASS** |
| Grid-Fin Hinge Moment | <= 90% | 13.2% | 2.7% | 3.5% | **3.8%** | 0 | **PASS** |
| Touchdown Pos Error | <= 90% | 2664.1% | 3.3% | 10.4% | **41.3%** | 0 | **PASS** |
| Touchdown Vert Speed | <= 90% | 82.5% | 54.4% | 66.6% | **68.8%** | 0 | **PASS** |
| Touchdown Horiz Speed | <= 90% | 302.9% | 11.2% | 44.1% | **57.4%** | 0 | **PASS** |
| Touchdown Contact Tilt | <= 90% | 76.7% | 5.4% | 25.1% | **39.8%** | 0 | **PASS** |
| Touchdown Contact Rate | <= 90% | 105.5% | 22.2% | 64.0% | **74.6%** | 0 | **PASS** |
| Landing Leg Stroke | <= 90% | 100.8% | 32.0% | 44.9% | **48.6%** | 0 | **PASS** |
| Landing Leg Force | <= 90% | 502.2% | 19.1% | 25.2% | **25.9%** | 0 | **PASS** |
| Touchdown Load (g) | <= 90% | 379.9% | 41.4% | 46.3% | **47.6%** | 0 | **PASS** |
| Final Standing Tilt | <= 90% | 135.8% | 18.7% | 34.5% | **53.8%** | 0 | **PASS** |
| Final Standing Speed | <= 90% | 2147.6% | 5.7% | 23.0% | **35.5%** | 0 | **PASS** |
| Final Standing Rate | <= 90% | 1969.3% | 6.1% | 22.3% | **29.2%** | 0 | **PASS** |
| Flex Tip Deflection | <= 90% | 7.8% | 4.0% | 6.7% | **7.3%** | 0 | **PASS** |

## 3. Mass-Neutral Block 2 Hardware Trade (`Δm = 0.0 kg`)

- **Launch Mass Conservation**: Exact `100,000.0 kg` (`76,000.0 kg` Stage 1 wet + `24,000.0 kg` Stage 2 + `1,800.0 kg` LEO 700 km payload).
- **Stage 1 RCS → Gear Trade**: `-150.0 kg` unused top cold-gas (`300 -> 150 kg`) reallocated to `+150.0 kg` honeycomb plastic crush-core + hydraulic collet lockout landing gear (`800 -> 950 kg`), lowering landed CG by `> 0.30 m`.
- **Forged Titanium Grid Fins (Mass-Neutral)**: Compact `0.95 m^2/fin` (`3.8 m^2` vs `6.0 m^2`) + electro-hydraulic servo (`tau=0.045 s`, `90 deg/s`), cutting high-q Dryden gust torque by `~36%` and raising CSI PM to `>= 42.6 deg`.
- **High-Pc Methalox & Composite Stage 2**: `S1 Isp = 344 s`, `S2 Vac Isp = 395 s`, `S2 Dry = 1,070 kg` (`4.82%` SMF) + `21,130 kg` vac prop.

## 4. Visual Artifacts

- `docs/results/charts/v31_block2_margin_audit.png`
- `docs/results/charts/v31_mass_payload_pareto.png`
- `docs/results/charts/v31_wet_asds_comparison.png`
- `docs/media/v31_01_3way_ood_split.jpg` (UE 5.4 1080p 30 fps CFR 3-Way Split-Screen OOD Showcase)
