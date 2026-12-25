# DM100-3D-Rocket-Recovery Engineering & Verification Rules

All agents and sessions working in this repository MUST follow these 5 rules strictly:

1. **Raw-Data Exhaustive Verification (No Memory Claims or Lumped Counts)**
   - Before stating pass history, failure counts, or test coverage, run a script across all relevant result folders or full suite objects.
   - Always inspect cross-sections (for example `hardware fault & surface wind > 12 m/s`, per-axis `min/max/p95`, and individual scenario names plus specific fault types) rather than lumped boolean totals.

2. **Strict Separation of Verified Facts and Hypotheses**
   - Explicitly distinguish measured facts (verified directly from code, logs, or raw JSON) from unverified hypotheses (including expected effects of proposed edits). Never present a hypothesis as an established outcome.

3. **No Blind Patching Without Dense Telemetry**
   - Never tune thresholds or gains on Kaggle using only sparse altitude snapshots.
   - Before modifying guidance or control logic for a failing flight, capture dense landing-burn time-series telemetry (ADMM reference, commanded vs actual tilt and rates, aerodynamic/wind accelerations, throttle/TWR, and mode transitions) to prove the root cause first.

4. **Two-Strike Stop Rule (Zero Whack-a-Mole)**
   - If two consecutive edits targeting the same failure family do not converge or cause collisions with neighboring scenarios, stop parameter tuning immediately, diagnose the underlying architectural cause, report it honestly to the user, and pivot cleanly.

5. **100% Kaggle Compute Hygiene and Tiered Fast Verification**
   - All C++ compilation and 6-DOF/ODE simulations MUST run exclusively on Kaggle (`dongmyungpark/dm100-3d-cpu-worker-{0..3}`). Never run local C++ builds or 6-DOF simulations.
   - During development loops, validate on a fast targeted suite plus regression guard (for example `go-rtls-highwind` 32 + `go-rtls-nom` 100, ~3 min) before escalating to `full-diag` (520), blind Wave 1 (400), `v8.2` bit-identical zero-regression (345), and final fresh-seed blind sealing certification (10,120).
   - Every `v9.0` code change MUST remain strictly isolated from `v8.2` execution paths.
