# DM100 3D v4.0–v4.2.1 Platform Archive Note (Superseded by DM100-R v4.3.0)

> **Superseded**: The flagship certification report is now [**DM100-R (v4.3.0) Earth Orbital Reusability & 12,360-Flight V&V Report**](dm100_r_certification_report.md) (`SHA c59934d`, `ABI 420`), which centers 100% on realistic 100-ton Earth orbital launch, high-throttle hoverslam RTLS, late leg deployment, 2.2 m/s / 4.8 s cold Stage 2 separation + vacuum plume impingement, Wet 6DOF JONSWAP ASDS, Polar SSO, turbulent/plume TPS, and Stage 2 PEG + fairing + controlled deorbit closure (`12,360/12,360 = 100.00%`, `100.000%` hull survival, `0` FDIR FP).

## Historical `v4.0–v4.1.1` Platform Milestones Preserved for Non-Regression
- **Standalone C++20 FSW Library (`dm100_fsw`)**: Compile-time SIL isolation (`-Wall -Wextra -Werror`, ASan/UBSan, header-wide `clang-tidy`, Windows MSVC CI), upgraded to `ABI 420` with zero-pickle native binary `DM42` UDP SIL daemon (`dm100_fsw_daemon`).
- **Continuous Real-Rocket Grid-Fin Deployment (`v4.1.1`)**: Uninterrupted `fin_extension = 1.00` from exo-atmospheric entry through powered landing burn and touchdown settle, retained in `DM100-R`.
- **Archived Opt-In Reference Modules**: `v4.0` experimental `chopstick_catch` (`catch-mc-100`, `100/100`) and `mars_srp` (`mars-srp-100`, `100/100`) remain in the codebase strictly as opt-in reference modules for backward compatibility; all active development focuses on **`DM100-R` Earth orbital reusability and pluggable recovery**.
