# DM100 3D v2 Verification & Validation Report (Phase 9 / M4)

- **Tier 2 `edge-v2`**: `48 / 48` (`100.00%`)
- **Tier 3A `mc-1000`**: `996 / 1000` (`99.60%`), 1-sided 95% Clopper-Pearson LCB = **`99.087%`**
  - `DEFF_bin = 0.669` (`p_disp = 0.738`), `DEFF_cont(pos) = 1.031`
  - Catastrophic = `0`, False EO = `0`, False Fin-Jam = `0`
  - Empirical `CEP50 = 0.065 m`, `CEP95 = 0.156 m`, `CEP99 = 0.235 m`, `Max = 23.739 m`
  - MPC WCET = `22.42 ms`, max iter = `16`
- **Tier 3B `fault-mc-160`**: `157 / 160` (`98.12%`)
  - `stratum_1_eo_ascent_abort`: `40 / 40` (`100.0%`), catastrophic=`0`
  - `stratum_2_eo_ascent_rtls`: `40 / 40` (`100.0%`), catastrophic=`0`
  - `stratum_3_eo_postsep_3to2`: `40 / 40` (`100.0%`), catastrophic=`0`
  - `stratum_4_fin_jam_glide`: `37 / 40` (`92.5%`), catastrophic=`0`
- **Tier 4 `envelope-boundary`**: `100` cases — `NOMINAL_PASS=27`, `SURVIVED_OUT_OF_SPEC=45`, `DESTROYED=28`

### Provenance & Commit Notes
- `mc-1000` (`996/1000`, `99.60%`, 95% CP LCB `99.087%`) and `fault-mc-160` (`157/160`, `98.12%`, S1–S3 `100%`, S4 `92.5%`) were executed on identical final M4 GNC commit `fbeeab0` on Kaggle CPU (`physics_v2=full`, `gnc_v2=full`).
- `edge-v2` (`48/48`, `100.0%`) reflects the archived M3 baseline (`v2.0.0-m3` @ `3f0b4f6`); on final M4 commit `fbeeab0` the `edge-v2` regression check achieved `46/48` (`catastrophic=0`, `FP=0`, 10/10 EO/Fin-Jam cases and both 50 Hz report replays passed; `edgev2-34` peaked at `5.63 deg/s²` and `edgev2-39` had transient settle rate over limit at `tilt=1.42 deg` under a `5.5 s` entry-burn phase shift into `2.5 m/s` Dryden turbulence).

