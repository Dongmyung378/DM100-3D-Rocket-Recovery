"""Unit tests for SpaceX-GO operational benchmark suites (`fast`, `full-diag`, `cert`)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

from dm100_3d.validation_suites import get_validation_suite

REPO_ROOT = Path(__file__).resolve().parent.parent


def _surf_wind(sc) -> float:
    wx, wy = sc.wind.wind_x_profile, sc.wind.wind_y_profile
    return math.hypot(wx[0][1], wy[0][1]) if (wx and wy) else 0.0


def _max_aloft(sc) -> float:
    return max(
        (math.hypot(x, y) for (_, x), (_, y) in zip(sc.wind.wind_x_profile, sc.wind.wind_y_profile)),
        default=0.0,
    )


def test_go_suite_counts_uniqueness_and_determinism() -> None:
    expected = {
        "go-rtls-highwind": 32,
        "go-asds-wet-fault": 48,
        "go-cert-rtls-4000": 4000,
        "go-cert-asds-wet-4000": 4000,
        "go-cert-fault-rtls-750": 750,
        "go-cert-fault-asds-750": 750,
        "go-cert-catch-500": 500,
    }
    for name, n_exp in expected.items():
        s1 = get_validation_suite(name)
        assert len(s1) == n_exp, f"{name}: expected {n_exp}, got {len(s1)}"
        names = [c.name for c in s1]
        assert len(set(names)) == n_exp, f"{name}: duplicate scenario names"

    # Determinism check on diagnostic suites
    for name in ("go-rtls-highwind", "go-asds-wet-fault"):
        a = get_validation_suite(name)
        b = get_validation_suite(name)
        assert [c.name for c in a] == [c.name for c in b]
        assert [_surf_wind(c) for c in a] == [_surf_wind(c) for c in b]


def _max_unforecast(sc) -> float:
    wx, wy = sc.wind.wind_x_profile, sc.wind.wind_y_profile
    fx, fy = sc.wind.forecast_wind_x_profile, sc.wind.forecast_wind_y_profile
    if not (wx and wy and fx and fy):
        return 0.0
    return max(
        (math.hypot(ax - bx, ay - by) for (_, ax), (_, ay), (_, bx), (_, by) in zip(wx, wy, fx, fy)),
        default=0.0,
    )


def test_go_suites_strictly_obey_spacex_go_weather_bounds() -> None:
    suite_names = (
        "go-rtls-nom",
        "go-asds-nom",
        "go-asds-edge",
        "go-asds-wet-2000",
        "go-fault-compound-80",
        "go-rtls-highwind",
        "go-asds-wet-fault",
        "go-cert-rtls-4000",
        "go-cert-asds-wet-4000",
        "go-cert-fault-rtls-750",
        "go-cert-fault-asds-750",
        "go-cert-catch-500",
    )
    for name in suite_names:
        cases = get_validation_suite(name)
        for sc in cases:
            sw = _surf_wind(sc)
            aw = _max_aloft(sc)
            unfc = _max_unforecast(sc)
            dry = float(sc.physics_v2.dryden_sigma_m_s or 0.0)
            shear = abs(float(sc.physics_v2.jet_shear_peak_m_s or 0.0))
            assert sw <= 14.05, f"{name}/{sc.name}: surface wind {sw:.2f} > 14.05 m/s"
            assert aw <= 50.05, f"{name}/{sc.name}: aloft wind {aw:.2f} > 50.05 m/s"
            assert unfc <= 3.55, f"{name}/{sc.name}: unforecast wind err {unfc:.2f} > 3.55 m/s"
            assert dry <= 3.05, f"{name}/{sc.name}: dryden {dry:.2f} > 3.05 m/s"
            assert shear <= 8.05, f"{name}/{sc.name}: jet shear {shear:.2f} > 8.05 m/s"
            if sc.expected_mission_mode == "ASDS":
                hs = float(sc.physics_v2.asds_hs_m or 0.0)
                ss = int(sc.physics_v2.asds_sea_state or 0)
                assert hs <= 2.55, f"{name}/{sc.name}: Hs {hs:.2f} > 2.55 m"
                assert ss <= 4, f"{name}/{sc.name}: sea state {ss} > 4"


def test_go_suites_cover_previously_missing_operational_gaps() -> None:
    rtls_hw = get_validation_suite("go-rtls-highwind")
    assert any(_surf_wind(sc) >= 10.5 for sc in rtls_hw)
    assert any(_max_aloft(sc) >= 42.0 for sc in rtls_hw)
    assert any(abs(sc.disturbances.thrust_scale - 1.0) >= 0.049 for sc in rtls_hw)

    asds_flt = get_validation_suite("go-asds-wet-fault")
    assert any(_surf_wind(sc) >= 10.5 for sc in asds_flt)
    assert any(_max_aloft(sc) >= 42.0 for sc in asds_flt)
    assert any(sc.physics_v2.engine_out_index is not None for sc in asds_flt)
    assert any(sc.physics_v2.fin_jam_index is not None for sc in asds_flt)
    assert any(sc.physics_v2.sensor_fault_radar_stuck_time_s is not None for sc in asds_flt)
    assert any(sc.physics_v2.sensor_fault_radar_bias_time_s is not None for sc in asds_flt)
    assert any(sc.physics_v2.sensor_fault_gyro_ramp_time_s is not None for sc in asds_flt)
    assert any(abs(sc.disturbances.thrust_scale - 1.0) >= 0.049 for sc in asds_flt)


def test_push_go_benchmark_cli_tiers_and_manifest() -> None:
    py = sys.executable
    script = str(REPO_ROOT / "scripts" / "kaggle" / "push_go_benchmark.py")

    r_fast = subprocess.run([py, script, "--tier", "fast", "--dry-run"], capture_output=True, text=True, check=True)
    assert "345 total flights" in r_fast.stdout

    r_full = subprocess.run([py, script, "--tier", "full-diag", "--dry-run"], capture_output=True, text=True, check=True)
    assert "565 total flights" in r_full.stdout

    r_cert = subprocess.run([py, script, "--tier", "cert", "--print-manifest"], capture_output=True, text=True, check=True)
    assert "Total=10620 flights" in r_cert.stdout

    # v9.0 RTLS+ASDS-only benchmark (Catch excluded, SpaceX-GO clean suites)
    r_fast_v90 = subprocess.run([py, script, "--tier", "fast", "--vehicle-gen", "v90", "--dry-run"], capture_output=True, text=True, check=True)
    assert "305 total flights" in r_fast_v90.stdout
    assert "catch" not in r_fast_v90.stdout.lower()

    r_full_v90 = subprocess.run([py, script, "--tier", "full-diag", "--vehicle-gen", "v90", "--dry-run"], capture_output=True, text=True, check=True)
    assert "520 total flights" in r_full_v90.stdout
    assert "catch" not in r_full_v90.stdout.lower()

    r_cert_v90 = subprocess.run([py, script, "--tier", "cert", "--vehicle-gen", "v90", "--print-manifest"], capture_output=True, text=True, check=True)
    assert "Total=10120 flights" in r_cert_v90.stdout
    assert "catch" not in r_cert_v90.stdout.lower()
