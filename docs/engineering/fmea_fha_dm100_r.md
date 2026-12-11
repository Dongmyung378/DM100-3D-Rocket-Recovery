# DM100-R v7.0 Failure Modes, Effects Analysis (FMEA) and Functional Hazard Assessment (FHA)

- **Document ID**: `DM100-R-FMEA-7.0`
- **Scope**: Single and compound hardware, propulsion, sensor, aerodynamic, structural, and marine recovery faults across the 8-phase DM100-R mission.

## 1. Severity Classification (MIL-STD-882E / NPR 8715.3)

| Severity | Definition |
| :--- | :--- |
| **Catastrophic (CAT)** | Loss of launch vehicle or uncontrolled impact outside cleared range corridor / pad infrastructure |
| **Hazardous (HAZ)** | Loss of booster recovery with controlled offshore splashdown or safe pad abort |
| **Major (MAJ)** | Degraded landing margin requiring autonomous mode transition (RTLS -> ASDS divert, degraded DP, single-string IMU) |
| **Minor (MIN)** | Transient disturbance fully absorbed within nominal GNC/thermal/structural margins |

## 2. System FMEA & FHA Matrix

| ID | Subsystem | Failure Mode | Local Effect | Detection Mechanism | Autonomous FDIR Mitigation | Residual Risk |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **FM-01** | Propulsion (S1) | Single outer engine-out during ascent or boostback | Asymmetric thrust torque (`r = 0.92 m`) and `-14.3%` thrust drop | 7-channel chamber pressure ratio drop `< 0.55` for 3 ticks | Re-allocate thrust/TVC across remaining engines; evaluate propellant reserve -> RTLS or `DownrangeSplashdownAbort` (`FM-01`) | **HAZ** (Controlled) |
| **FM-02** | Aero Surfaces | Single grid fin jammed at nonzero angle (`up to 15 deg`) | Persistent roll/pitch aerodynamic moment during AeroGlide | Fin resolver tracking residual `> 3.5 deg` | Isolate jammed fin in L9.3 box-QP allocator; counter-deflect healthy 3 fins + N2 RCS roll trim | **MIN** |
| **FM-03** | Propulsion (S1) | Compound Engine-Out + Fin-Jam | Combined thrust asymmetry and aerodynamic roll bias | Simultaneous chamber-P + fin-resolver FDIR (`FdirStateId::MultiFault`) | Combined thrust/fin reallocation + CBF-QP lateral funnel enforcement | **MAJ** |
| **FM-04** | Navigation (IMU) | Single gyro channel ramp drift (`0.05-0.3 deg/s^2`) | Attitude bias accumulation if unfiltered | 3-channel TMR median voter + CUSUM sequential drift detector (`kShGyroCusumDrift`) | Isolate drifted channel; continue on 2 healthy channels | **MIN** |
| **FM-05** | Navigation (Radar) | Slant radar altimeter stuck/clamped or plume multipath | False altitude-to-go during LandingBurn hoverslam | Innovation Chi-squared gate + stuck variance clamp check (`kShRadarClampIso`, `kShPlumeMultipath`) | Reject corrupted radar update; rely on baro + MEKF strapdown + deck datalink | **MIN** |
| **FM-06** | Navigation (IMU) | Stage-separation pyro shock saturation spike | Transient high-g/rate impulse at `t_sep` | Separation window transient blanking (`kShPyroShockIso`) | Hold covariance & mask saturated IMU ticks for `120 ms` | **MIN** |
| **FM-07** | Landing Gear | Gear deployment failure (`gear_deploy_fail`) | Retracted legs at terminal landing (`h < 250 m`) | Discrete gear-extension feedback `< 0.50` below decision gate | Autonomous **Pad Wave-Off** (`B09`): divert lateral target away from LC-01 pad infrastructure for controlled offshore splashdown | **HAZ** (Pad Safe) |
| **FM-08** | Mission Energy | Headwind / under-performance causing MECO energy deficit | Insufficient booster propellant for RTLS boostback | Causal MECO propellant reserve vs `asds_rtls_min_prop_kg` check | Autonomous **RTLS-to-ASDS Divert** (`B08`): skip boostback and target downrange ASDS station | **MAJ** |
| **FM-09** | Propulsion (Feed) | Cryogenic LOX/CH4 ullage pressure drop or POGO resonance | Turbopump cavitation (`NPSHa < 0`) or axial oscillation | Two-tank autogenous press regulator + He POGO suppressor (`11.2 Hz` damped) | Prevented by design (`cavitation_events == 0`, `peak_pogo_g < 0.15 g`) | **MIN** |
| **FM-10** | Marine (ASDS) | Single azimuth thruster failure (`thruster_fault_index 0..3`) | Loss of 25% barge DP thrust authority under wind/current/Newman drift | Thruster health telemetry in barge DP allocator | Re-distribute surge/sway/yaw across 3 healthy `300 kW` thrusters (`dp_drift < 6 m`) | **MIN** |
| **FM-11** | Marine (ASDS) | Footpad overhang beyond `90 m x 52 m` deck | Footpad dips into live 2D TMA+Stokes wave surface | Per-footpad live `wave_elevation_at(p_f)` check (`L13.4`) | CBF-QP deck-footprint funnel + moving-deck wave-sync MPC prevent overhang; flagged `ocean_miss` if violated | **HAZ** |
| **FM-12** | Range Safety | Ascent trajectory excursion beyond FTS cross-track corridor | Public range safety violation | Ascent IIP cross-track error `> 25 km` (`fts_corridor_enabled`) | Autonomous Flight Termination System (FTS) cutoff | **CAT** (Prevented) |
