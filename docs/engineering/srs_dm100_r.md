# DM100-R v7.0 Flight Software Requirements Specification (SRS)

- **Document ID**: `DM100-R-SRS-7.0`
- **Standard Alignment**: DO-178C (DAL-B / DAL-A guidance) and NASA NPR 7150.2 Class B Flight Software
- **Target Library**: `dm100_fsw` (ISO C++20 static library, zero MuJoCo/Python dependency, zero runtime heap allocation)
- **Traceability Baseline**: [requirements_dm100_r.yaml](../../configs/requirements_dm100_r.yaml)

## 1. Scope and Architectural Partitioning

The DM100-R Flight Software (`dm100_fsw`) executes autonomous ascent, stage separation, flip, boostback, reentry, aerodynamic grid-fin glide, 3-to-1 hoverslam powered descent, and post-touchdown safing for a 100-tonne reusable two-stage methalox launch vehicle (`1.7 t` RTLS / `2.1 t` ASDS to `700 km` LEO/SSO).

### 1.1 Strict SIL/HIL Isolation Invariant
1. `dm100_fsw` shall have **zero** compile-time or link-time dependencies on `<mujoco/mujoco.h>`, `dm100/plant/*`, or Python headers.
2. All inputs to `RtlsController3DCpp` shall pass exclusively through the strictly causal POD wire structure `dm100::abi::TelemetryPacket3DCpp`.
3. All outputs from `RtlsController3DCpp` shall pass exclusively through `dm100::abi::ActuatorCommand3DCpp`.

### 1.2 Real-Time Resource and Determinism Invariants (`REQ-RTOS-001`)
1. Dynamic memory allocation (`malloc`, `calloc`, `realloc`, `free`, `operator new`) is strictly prohibited during flight execution (`HeapAllocs == 0`, `0 B` verified by sanitizer and link-time `nm` gate).
2. All floating-point operations shall comply with IEEE-754 `float64` semantics compiled with `-fno-fast-math -ffp-contract=off` (no cross-platform FMA contraction drift).
3. All pseudo-random draws in closed-loop verification shall support stateless counter-based `Philox4x64-10` streams for bit-exact repeatability across Linux GCC and Windows MSVC.

## 2. Multi-Rate Execution Schedule (`REQ-GNC-004`)

| Partition | Rate | Period | Max Budget (WCET) | Core Functions |
| :--- | :---: | :---: | :---: | :--- |
| Inner Attitude & TVC Loop | `200 Hz` | `5 ms` | `< 0.35 ms` | 6DOF quaternion rate tracking, TVC/Fin/RCS box-QP allocator (`L9.3`), structural CSI notch filter, PWM RCS deadband |
| Navigation & Outer Guidance | `50 Hz` | `20 ms` | `< 1.20 ms` | 15-state RK2 Strapdown MEKF with Schmidt roll masking, TMR/CUSUM/Radar/Pyro/Plume FDIR (`L10.3`), 8-phase FSM, causal ground-effect & ground-vortex (`B15`) feedforward, 5-barrier Dykstra CBF-QP |
| Online Convex Trajectory MPC | `5 Hz` | `200 ms` | `< 8.00 ms` | Pure C++20 zero-heap FOH ADMM GFOLD MPC (`B13`) with moving-deck wave synchronization |

## 3. Functional Software Requirements

### 3.1 Navigation and Estimation
- **SRS-NAV-01**: Propagate 15-state error-state MEKF (`p, v, theta, b_a, b_g`) using RK2 midpoint integration (`L8.1`) with WGS-84 gravity and live Coriolis.
- **SRS-NAV-02**: Apply Schmidt roll covariance masking during high-acceleration ascent and atmospheric reentry to prevent unobservable roll divergence from contaminating pitch/yaw axes.
- **SRS-NAV-03**: Fuse GPS (when not in Saha plasma blackout), star tracker (exoatmospheric), barometric altimeter, slant radar altimeter (below `1,500 m`), and delayed/noisy ASDS RF deck datalink via Chi-squared Mahalanobis gating.

### 3.2 Guidance, Control, and Safety Projection
- **SRS-GNC-01 (`REQ-GNC-001`)**: Achieve RTLS first-contact envelope (`r <= 4.0 m`, `vz <= 2.2 m/s`, `vh <= 0.8 m/s`, `tilt <= 5.0 deg`, `rate <= 2.5 deg/s`) and stable 5 s settling.
- **SRS-GNC-02 (`REQ-GNC-002`)**: Predict moving Marmac-304 ASDS deck heave/roll/pitch causally from delayed RF datalink and land with zero ocean overhang contact across Sea State 3 to 5.
- **SRS-GNC-03 (`REQ-GNC-005`)**: Apply strictly causal ground-vortex mean lateral and suckdown feedforward below `15 m` AGL using only forecast wind and estimated altitude.
- **SRS-GNC-04 (`REQ-RL-001`)**: Support optional 24D `float64` MLP Safe-RL residual acceleration wrapped by the 5-barrier Dykstra CBF-QP safety projection.

### 3.3 Fault Detection, Isolation, and Recovery (`REQ-FDIR-001`, `REQ-GNC-006`)
- **SRS-FDIR-01**: Detect single engine-out via 7-channel chamber-pressure telemetry and re-index thrust allocation or trigger downrange splashdown abort when propellant margin is insufficient.
- **SRS-FDIR-02**: Detect jammed grid fin via resolver tracking residual and re-allocate counter-torque across the remaining 3 healthy fins and cold-gas RCS.
- **SRS-FDIR-03**: Execute TMR median voting + CUSUM drift isolation across 3 gyro strings, radar clamp isolation, pyro shock transient blanking, and plume multipath gating (`sensor_health_mask`).
- **SRS-FDIR-04**: Trigger autonomous `RTLS -> ASDS` divert upon MECO energy deficit (`B08`) and autonomous pad wave-off upon landing-gear deployment failure (`B09`).

## 4. Verification Methods

All requirements are verified by automated test suites marked with `@pytest.mark.req("REQ-...")`, standalone ASan/UBSan + Zero-Heap Sanitizer (`cpp/tests/fsw_sanitizer_test.cpp`), link-time `nm` zero-`malloc` verification, `llvm-cov` structural coverage, and Kaggle CPU Monte Carlo campaigns.
