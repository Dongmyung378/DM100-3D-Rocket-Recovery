"""Unit tests for DM100-R Env v2.1 builders, int32 seed safety, Spec v2.1 & MECO oracle."""

from __future__ import annotations

import math

from dm100_3d.spec_v21 import (
    clopper_pearson_lcb_95,
    evaluate_meco_reachability_oracle,
    evaluate_spec_v21_case,
)
from dm100_3d.validation_suites import (
    _safe_v21_int32_seed,
    build_go_cert_v21_asds_wet_4000_suite,
    build_go_cert_v21_fault_asds_750_suite,
    build_go_cert_v21_fault_rtls_750_suite,
    build_go_cert_v21_rtls_4000_suite,
    build_v120_ascent_eo_60_suite,
    build_v120_ood_blind_320_suite,
)

INT32_MAX = 2_147_483_647


def test_safe_int32_seed_bounds_and_disjointness() -> None:
    offsets = [0, 50_000, 100_000, 150_000, 175_000, 185_000, 195_000, 200_000, 300_000, 999_999]
    seen: set[int] = set()
    for suite_id in range(1, 7):
        for off in offsets:
            for idx in (0, 1, 50, 749, 3999):
                s = _safe_v21_int32_seed(suite_id, off, idx)
                assert 1 <= s <= INT32_MAX
                assert s not in seen, f"Collision at ({suite_id}, {off}, {idx}) -> {s}"
                seen.add(s)


def test_env_v21_suite_sizes_sites_and_wind_bounds() -> None:
    rtls = build_go_cert_v21_rtls_4000_suite(seed_offset=175_000)
    asds = build_go_cert_v21_asds_wet_4000_suite(seed_offset=175_000)
    frtls = build_go_cert_v21_fault_rtls_750_suite(seed_offset=175_000)
    fasds = build_go_cert_v21_fault_asds_750_suite(seed_offset=300_000)
    aeo = build_v120_ascent_eo_60_suite(seed_offset=175_000)
    ood = build_v120_ood_blind_320_suite(seed_offset=175_000)

    assert len(rtls) == 4000
    assert len(asds) == 4000
    assert len(frtls) == 750
    assert len(fasds) == 750
    assert len(aeo) == 60
    assert len(ood) == 320

    # Cape (28.5) & Vandenberg (34.7) only; RTLS wind <= 15.4 m/s and hits >14.0 m/s
    rtls_lats = {round(sc.atmosphere.latitude_deg, 2) for sc in rtls}
    assert rtls_lats == {28.5, 34.7}
    rtls_surf = [math.hypot(sc.wind.wind_x_profile[0][1], sc.wind.wind_y_profile[0][1]) for sc in rtls]
    assert max(rtls_surf) <= 15.4 + 1e-6
    assert max(rtls_surf) > 14.5

    # ASDS wind <= 14.0 m/s, Cape 28.5N, Hs <= 2.50 m, DP <= 2.5 m, int32 wave seeds
    assert {round(sc.atmosphere.latitude_deg, 2) for sc in asds} == {28.5}
    asds_surf = [math.hypot(sc.wind.wind_x_profile[0][1], sc.wind.wind_y_profile[0][1]) for sc in asds]
    assert max(asds_surf) <= 14.0 + 1e-6
    assert all(1 <= sc.physics_v2.asds_wave_seed <= INT32_MAX for sc in fasds)  # type: ignore[union-attr]

    # Ascent-EO 60 has 30 RTLS + 30 ASDS, all with ascent EO time in [45, 105] s & oracle tag
    assert sum(1 for sc in aeo if sc.expected_mission_mode == "RTLS") == 30
    assert sum(1 for sc in aeo if sc.expected_mission_mode == "ASDS") == 30
    for sc in aeo:
        assert sc.suite_metadata is not None and sc.suite_metadata.get("ascent_eo_oracle") is True
        assert sc.physics_v2 is not None and sc.physics_v2.engine_out_index is not None
        assert 45.0 <= float(sc.physics_v2.engine_out_time_s or 0.0) <= 105.0

    # OOD-v12-Blind exceeds 15.4 m/s RTLS LCC & includes SS5 Hs > 2.55 m
    ood_rtls_surf = [
        math.hypot(sc.wind.wind_x_profile[0][1], sc.wind.wind_y_profile[0][1])
        for sc in ood
        if sc.expected_mission_mode == "RTLS"
    ]
    assert max(ood_rtls_surf) > 16.5
    ood_hs = [float(sc.physics_v2.asds_hs_m) for sc in ood if sc.expected_mission_mode == "ASDS" and sc.physics_v2]
    assert max(ood_hs) > 2.8


def test_clopper_pearson_gate_thresholds_exact() -> None:
    # Gate 3A/3B: n=12,000, k=6 => LCB >= 99.90%, k=7 => LCB < 99.90%
    assert clopper_pearson_lcb_95(11_994, 12_000) >= 0.9990
    assert clopper_pearson_lcb_95(11_993, 12_000) < 0.9990
    # Gate 3C: n=24,000, k=6 => LCB >= 99.95%, k=7 => LCB < 99.95%
    assert clopper_pearson_lcb_95(23_994, 24_000) >= 0.9995
    assert clopper_pearson_lcb_95(23_993, 24_000) < 0.9995
    # Gate 4A/4B: n=2,250, k=5 => LCB >= 99.50%, k=6 => LCB < 99.50%
    assert clopper_pearson_lcb_95(2_245, 2_250) >= 0.9950
    assert clopper_pearson_lcb_95(2_244, 2_250) < 0.9950
    # Gate 4C: n=4,500, k=6 => LCB >= 99.73%, k=7 => LCB < 99.73%
    assert clopper_pearson_lcb_95(4_494, 4_500) >= 0.9973
    assert clopper_pearson_lcb_95(4_493, 4_500) < 0.9973
    # Gate 5 OOD: n=320, k=4 => LCB >= 97.00%, k=5 => LCB < 97.00%
    assert clopper_pearson_lcb_95(316, 320) >= 0.9700
    assert clopper_pearson_lcb_95(315, 320) < 0.9700


def test_spec_v21_fdir_fp_false_waveoff_and_meco_oracle() -> None:
    # 1. FinJamFP must fail Spec v2.1 even if base requirements_passed=True (catches s1-eo-025!)
    rec_fp = {
        "expected_mission_mode": "ASDS",
        "mission_mode": "ASDS",
        "outcome": "landed",
        "requirements_passed": True,
        "catastrophic_failure": False,
        "fdir_metrics": {"engine_out_detected_time_s": 427.68, "fin_jam_detected_time_s": 485.84},
        "fault_injection_truth": {"engine_out_injected": True, "fin_jam_injected": False},
        "sensor_fdir_metrics": {"false_positive": False},
    }
    ev_fp = evaluate_spec_v21_case(rec_fp)
    assert ev_fp["fin_jam_fp"] is True
    assert ev_fp["spec_v21_passed"] is False

    # 2. False WAVE_OFF on nominal RTLS must fail Spec v2.1
    rec_fwo = {
        "expected_mission_mode": "RTLS",
        "mission_mode": "DOWNRANGE_SPLASHDOWN_ABORT",
        "outcome": "splashdown_abort",
        "requirements_passed": False,
        "catastrophic_failure": False,
        "v65_autonomy_metrics": {"wave_off_divert": True},
        "fault_injection_truth": {"engine_out_injected": False, "fin_jam_injected": False},
    }
    ev_fwo = evaluate_spec_v21_case(rec_fwo)
    assert ev_fwo["false_wave_off"] is True
    assert ev_fwo["spec_v21_passed"] is False

    # 3. Independent MECO oracle: ample RTLS prop => MUST_LAND (WAVE_OFF fails!)
    sep_rich = {"main_propellant_kg": 10_600.0, "pos_enu_m": [45_000.0, 0.0, 60_000.0], "vel_enu_m_s": [1_300.0, 0.0, 900.0]}
    orc_rich = evaluate_meco_reachability_oracle(intended_mode="RTLS", sep_record=sep_rich)
    assert orc_rich.verdict == "MUST_LAND"
    rec_cheat_abort = {
        "expected_mission_mode": "RTLS",
        "mission_mode": "DOWNRANGE_SPLASHDOWN_ABORT",
        "outcome": "splashdown_abort",
        "requirements_passed": True,
        "catastrophic_failure": False,
        "pos_xy_m": [50_000.0, 0.0],
        "criteria": {"upper_stage_orbit": True},
        "upper_stage_orbit": {"deorbit_completed": True},
        "separation_record": sep_rich,
        "fault_injection_truth": {"engine_out_injected": True, "fin_jam_injected": False},
        "suite_metadata": {"ascent_eo_oracle": True, "intended_recovery_mode": "RTLS"},
    }
    assert evaluate_spec_v21_case(rec_cheat_abort)["ascent_eo_tier2_ok"] is False

    # 4. Physically energy-deficit early RTLS EO => ABORT_ALLOWED (safe splashdown passes!)
    sep_poor = {"main_propellant_kg": 6_200.0, "pos_enu_m": [65_000.0, 0.0, 58_000.0], "vel_enu_m_s": [1_550.0, 0.0, 780.0]}
    orc_poor = evaluate_meco_reachability_oracle(intended_mode="RTLS", sep_record=sep_poor)
    assert orc_poor.verdict == "ABORT_ALLOWED"
    rec_legit_abort = dict(rec_cheat_abort, separation_record=sep_poor)
    ev_legit = evaluate_spec_v21_case(rec_legit_abort)
    assert ev_legit["ascent_eo_tier1_ok"] is True
    assert ev_legit["ascent_eo_tier2_ok"] is True
    assert ev_legit["spec_v21_passed"] is True
