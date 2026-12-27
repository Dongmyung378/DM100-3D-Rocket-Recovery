"""Push DM100-3D SpaceX-GO Operational Benchmark tiers to Kaggle CPU workers.

Tiers:
  - fast      : 345 flights across 4 workers (~3-3.5 min wall time, rapid dev gate)
  - full-diag : 565 flights across 4 workers (~6.5 min wall time, full SpaceX-GO gate)
  - cert      : 10,620 flights 3-Sigma Precision Certification (manifest + wave launcher)

All weather envelopes obey SpaceX-GO Launch & Recovery Commit Criteria:
  SurfW <= 14.0 m/s, Aloft/Jetstream <= 50.0 m/s, Dryden sigma <= 3.0 m/s,
  ASDS Sea State 2-4 (Hs <= 2.50 m), wet deck mu in [0.25, 0.40], DP drift 0.8-2.2 m.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from push_kaggle_shards import _resolve_kaggle_cli, _resolve_username, make_worker_slug  # noqa: E402

TEMPLATE = HERE / "run_omni_diag_template.py"
ASDS_HARD40_FILE = HERE / "go_asds_hard40.txt"
ASDS_HARD100_FILE = HERE / "omni_diag_asds_n100.txt"


def _resolve_head_sha() -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _load_case_list(path: Path, expected_count: int) -> str:
    raw = path.read_text(encoding="utf-8")
    tokens = [tok.strip() for tok in raw.replace("\n", ",").split(",") if tok.strip()]
    if len(tokens) != expected_count:
        raise ValueError(f"Expected {expected_count} cases in {path}, got {len(tokens)}")
    if len(set(tokens)) != expected_count:
        raise ValueError(f"Duplicate cases detected in {path}")
    return ",".join(tokens)


def build_fast_matrix() -> dict[int, list[dict[str, object]]]:
    """Return balanced 4-worker, 345-flight SpaceX-GO fast diagnostic matrix."""
    hard40_csv = _load_case_list(ASDS_HARD40_FILE, 40)
    return {
        0: [
            {
                "job_id": "go_rtls_edge",
                "domain": "1_RTLS_Edge",
                "suite": "edge-v2",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 48,
            },
            {
                "job_id": "go_rtls_hw",
                "domain": "1_RTLS_HighWind_Disp",
                "suite": "go-rtls-highwind",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 32,
            },
        ],
        1: [
            {
                "job_id": "go_asds_hard40",
                "domain": "2_ASDS_Wet_Hard40",
                "suite": "mc-asds-wet-2000",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v82",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": hard40_csv,
                "expected_n": 40,
            },
            {
                "job_id": "go_asds_fault",
                "domain": "2_ASDS_Wet_Fault_HW",
                "suite": "go-asds-wet-fault",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v82",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": "",
                "expected_n": 48,
            },
        ],
        2: [
            {
                "job_id": "go_rtls_nom25",
                "domain": "1_RTLS_Nominal",
                "suite": "mc-v65-rtls",
                "shard": "0/16",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 25,
            },
            {
                "job_id": "go_fault_single",
                "domain": "3_Fault_Single",
                "suite": "fault-mc-160",
                "shard": "0/8",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 20,
            },
            {
                "job_id": "go_fault_sensor",
                "domain": "4_Fault_Sensor",
                "suite": "fault-sensor-120",
                "shard": "0/6",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 20,
            },
            {
                "job_id": "go_fault_cmp",
                "domain": "5_Fault_Compound",
                "suite": "fault-compound-80",
                "shard": "0/4",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 20,
            },
        ],
        3: [
            {
                "job_id": "go_asds_edge",
                "domain": "2_ASDS_Edge",
                "suite": "edge-asds",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v82",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": "",
                "expected_n": 32,
            },
            {
                "job_id": "go_asds_nom20",
                "domain": "2_ASDS_Wet_Nominal",
                "suite": "mc-v65-asds-wet",
                "shard": "0/10",
                "vehicle_preset": "dm100_r_asds_v82",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": "",
                "expected_n": 20,
            },
            {
                "job_id": "go_catch_nom",
                "domain": "6_Catch_Nominal",
                "suite": "catch-mc-100",
                "shard": "0/5",
                "vehicle_preset": "chopstick_block2",
                "physics_v2_preset": "chopstick_v40",
                "gnc_v2_preset": "chopstick_v40",
                "cases": "",
                "expected_n": 20,
            },
            {
                "job_id": "go_catch_fault",
                "domain": "6_Catch_Fault",
                "suite": "catch-fault-40",
                "shard": "0/2",
                "vehicle_preset": "chopstick_block2",
                "physics_v2_preset": "chopstick_v40",
                "gnc_v2_preset": "chopstick_v40",
                "cases": "",
                "expected_n": 20,
            },
        ],
    }


def build_full_diag_matrix() -> dict[int, list[dict[str, object]]]:
    """Return balanced 4-worker, 565-flight SpaceX-GO full operational diagnostic matrix."""
    hard100_csv = _load_case_list(ASDS_HARD100_FILE, 100)
    return {
        0: [
            {
                "job_id": "go_rtls_nom100",
                "domain": "1_RTLS_Nominal",
                "suite": "mc-v65-rtls",
                "shard": "0/4",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 100,
            },
            {
                "job_id": "go_rtls_edge",
                "domain": "1_RTLS_Edge",
                "suite": "edge-v2",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 48,
            },
        ],
        1: [
            {
                "job_id": "go_asds_hard100",
                "domain": "2_ASDS_Wet_Hard100",
                "suite": "mc-asds-wet-2000",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v82",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": hard100_csv,
                "expected_n": 100,
            },
            {
                "job_id": "go_asds_fault",
                "domain": "2_ASDS_Wet_Fault_HW",
                "suite": "go-asds-wet-fault",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v82",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": "",
                "expected_n": 48,
            },
        ],
        2: [
            {
                "job_id": "go_rtls_hw",
                "domain": "1_RTLS_HighWind_Disp",
                "suite": "go-rtls-highwind",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 32,
            },
            {
                "job_id": "go_fault_single",
                "domain": "3_Fault_Single",
                "suite": "fault-mc-160",
                "shard": "0/4",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 40,
            },
            {
                "job_id": "go_fault_sensor",
                "domain": "4_Fault_Sensor",
                "suite": "fault-sensor-120",
                "shard": "0/4",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 30,
            },
            {
                "job_id": "go_fault_cmp",
                "domain": "5_Fault_Compound",
                "suite": "fault-compound-80",
                "shard": "0/2",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 40,
            },
        ],
        3: [
            {
                "job_id": "go_asds_edge",
                "domain": "2_ASDS_Edge",
                "suite": "edge-asds",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v82",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": "",
                "expected_n": 32,
            },
            {
                "job_id": "go_asds_nom50",
                "domain": "2_ASDS_Wet_Nominal",
                "suite": "mc-v65-asds-wet",
                "shard": "0/4",
                "vehicle_preset": "dm100_r_asds_v82",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": "",
                "expected_n": 50,
            },
            {
                "job_id": "go_catch_nom",
                "domain": "6_Catch_Nominal",
                "suite": "catch-mc-100",
                "shard": "0/4",
                "vehicle_preset": "chopstick_block2",
                "physics_v2_preset": "chopstick_v40",
                "gnc_v2_preset": "chopstick_v40",
                "cases": "",
                "expected_n": 25,
            },
            {
                "job_id": "go_catch_fault",
                "domain": "6_Catch_Fault",
                "suite": "catch-fault-40",
                "shard": "0/2",
                "vehicle_preset": "chopstick_block2",
                "physics_v2_preset": "chopstick_v40",
                "gnc_v2_preset": "chopstick_v40",
                "cases": "",
                "expected_n": 20,
            },
        ],
    }


V90_SUITE_REMAP: dict[str, str] = {
    "mc-v65-rtls": "go-rtls-nom",
    "mc-v65-asds-wet": "go-asds-nom",
    "edge-asds": "go-asds-edge",
    "mc-asds-wet-2000": "go-asds-wet-2000",
    "fault-compound-80": "go-fault-compound-80",
}


def _is_catch_job(job: dict[str, object]) -> bool:
    dom = str(job.get("domain", ""))
    suite = str(job.get("suite", ""))
    return ("Catch" in dom) or ("catch" in suite)


def _cert_suite_specs(*, include_catch: bool = True, vehicle_gen: str = "v82") -> list[dict[str, object]]:
    """Return SpaceX-GO 3-Sigma certification manifest specs (10,620 v82 / 10,120 v90 no-catch)."""
    hard100_csv = _load_case_list(ASDS_HARD100_FILE, 100)
    specs: list[dict[str, object]] = [
        {
            "job_id": "cert_rtls_4000",
            "domain": "1_RTLS_Cert_4000",
            "suite": "go-cert-rtls-4000",
            "total_n": 4000,
            "num_shards": 40,
            "vehicle_preset": "dm100_r_v82",
            "physics_v2_preset": "dm100r_v82",
            "gnc_v2_preset": "dm100r_v82",
            "cases": "",
        },
        {
            "job_id": "cert_asds_4000",
            "domain": "2_ASDS_Wet_Cert_4000",
            "suite": "go-cert-asds-wet-4000",
            "total_n": 4000,
            "num_shards": 40,
            "vehicle_preset": "dm100_r_asds_v82",
            "physics_v2_preset": "dm100r_asds_wet_v82",
            "gnc_v2_preset": "dm100r_asds_wet_v82",
            "cases": "",
        },
        {
            "job_id": "cert_flt_rtls_750",
            "domain": "3_Fault_RTLS_Cert_750",
            "suite": "go-cert-fault-rtls-750",
            "total_n": 750,
            "num_shards": 10,
            "vehicle_preset": "dm100_r_v82",
            "physics_v2_preset": "dm100r_v82",
            "gnc_v2_preset": "dm100r_v82",
            "cases": "",
        },
        {
            "job_id": "cert_flt_asds_750",
            "domain": "4_Fault_ASDS_Cert_750",
            "suite": "go-cert-fault-asds-750",
            "total_n": 750,
            "num_shards": 10,
            "vehicle_preset": "dm100_r_asds_v82",
            "physics_v2_preset": "dm100r_asds_wet_v82",
            "gnc_v2_preset": "dm100r_asds_wet_v82",
            "cases": "",
        },
        {
            "job_id": "cert_catch_500",
            "domain": "5_Catch_Cert_500",
            "suite": "go-cert-catch-500",
            "total_n": 500,
            "num_shards": 4,
            "vehicle_preset": "chopstick_block2",
            "physics_v2_preset": "chopstick_v40",
            "gnc_v2_preset": "chopstick_v40",
            "cases": "",
        },
        {
            "job_id": "cert_edge_v2",
            "domain": "6_Corner_Edge_RTLS",
            "suite": "edge-v2",
            "total_n": 48,
            "num_shards": 1,
            "vehicle_preset": "dm100_r_v82",
            "physics_v2_preset": "dm100r_v82",
            "gnc_v2_preset": "dm100r_v82",
            "cases": "",
        },
        {
            "job_id": "cert_edge_asds",
            "domain": "6_Corner_Edge_ASDS",
            "suite": "edge-asds",
            "total_n": 32,
            "num_shards": 1,
            "vehicle_preset": "dm100_r_asds_v82",
            "physics_v2_preset": "dm100r_asds_wet_v82",
            "gnc_v2_preset": "dm100r_asds_wet_v82",
            "cases": "",
        },
        {
            "job_id": "cert_go_rtls_hw",
            "domain": "6_Corner_RTLS_HW_Disp",
            "suite": "go-rtls-highwind",
            "total_n": 32,
            "num_shards": 1,
            "vehicle_preset": "dm100_r_v82",
            "physics_v2_preset": "dm100r_v82",
            "gnc_v2_preset": "dm100r_v82",
            "cases": "",
        },
        {
            "job_id": "cert_go_asds_flt",
            "domain": "6_Corner_ASDS_Wet_Fault",
            "suite": "go-asds-wet-fault",
            "total_n": 48,
            "num_shards": 1,
            "vehicle_preset": "dm100_r_asds_v82",
            "physics_v2_preset": "dm100r_asds_wet_v82",
            "gnc_v2_preset": "dm100r_asds_wet_v82",
            "cases": "",
        },
        {
            "job_id": "cert_fault_mc_160",
            "domain": "6_Corner_Fault_Single",
            "suite": "fault-mc-160",
            "total_n": 160,
            "num_shards": 1,
            "vehicle_preset": "dm100_r_v82",
            "physics_v2_preset": "dm100r_v82",
            "gnc_v2_preset": "dm100r_v82",
            "cases": "",
        },
        {
            "job_id": "cert_fault_sensor_120",
            "domain": "6_Corner_Fault_Sensor",
            "suite": "fault-sensor-120",
            "total_n": 120,
            "num_shards": 1,
            "vehicle_preset": "dm100_r_v82",
            "physics_v2_preset": "dm100r_v82",
            "gnc_v2_preset": "dm100r_v82",
            "cases": "",
        },
        {
            "job_id": "cert_fault_compound_80",
            "domain": "6_Corner_Fault_Compound",
            "suite": "fault-compound-80",
            "total_n": 80,
            "num_shards": 1,
            "vehicle_preset": "dm100_r_v82",
            "physics_v2_preset": "dm100r_v82",
            "gnc_v2_preset": "dm100r_v82",
            "cases": "",
        },
        {
            "job_id": "cert_asds_hard100",
            "domain": "6_Corner_ASDS_Hard100",
            "suite": "mc-asds-wet-2000",
            "total_n": 100,
            "num_shards": 1,
            "vehicle_preset": "dm100_r_asds_v82",
            "physics_v2_preset": "dm100r_asds_wet_v82",
            "gnc_v2_preset": "dm100r_asds_wet_v82",
            "cases": hard100_csv,
        },
    ]
    if not include_catch:
        specs = [sp for sp in specs if not _is_catch_job(sp)]
    if vehicle_gen in ("v90", "v100", "v110", "v120"):
        is_v100 = vehicle_gen in ("v100", "v110", "v120")
        g_rtls = (
            "dm100r_v120"
            if vehicle_gen == "v120"
            else ("dm100r_v110" if vehicle_gen == "v110" else "dm100r_v100")
        )
        g_asds = (
            "dm100r_asds_wet_v120"
            if vehicle_gen == "v120"
            else ("dm100r_asds_wet_v110" if vehicle_gen == "v110" else "dm100r_asds_wet_v100")
        )
        v_remap = {
            "dm100_r_v82": "dm100_r_v100" if is_v100 else "dm100_r_v90",
            "dm100_r_asds_v82": "dm100_r_asds_v100" if is_v100 else "dm100_r_asds_v90",
        }
        p_remap = {
            "dm100r_v82": "dm100r_v100",
            "dm100r_asds_wet_v82": "dm100r_asds_wet_v100",
        } if is_v100 else {}
        g_remap = {
            "dm100r_v82": g_rtls,
            "dm100r_asds_wet_v82": g_asds,
        } if is_v100 else {}
        specs = [
            {
                **sp,
                "suite": V90_SUITE_REMAP.get(str(sp["suite"]), sp["suite"]),
                "vehicle_preset": v_remap.get(str(sp["vehicle_preset"]), sp["vehicle_preset"]),
                "physics_v2_preset": p_remap.get(str(sp["physics_v2_preset"]), sp["physics_v2_preset"]),
                "gnc_v2_preset": g_remap.get(str(sp["gnc_v2_preset"]), sp["gnc_v2_preset"]),
            }
            for sp in specs
        ]
    return specs


def _gnc_presets_for_gen(vehicle_gen: str) -> tuple[str, str]:
    if vehicle_gen == "v120":
        return "dm100r_v120", "dm100r_asds_wet_v120"
    if vehicle_gen == "v110":
        return "dm100r_v110", "dm100r_asds_wet_v110"
    return "dm100r_v100", "dm100r_asds_wet_v100"


def build_cert_v21_waves(
    num_workers: int = 4,
    *,
    vehicle_gen: str = "v120",
    include_fixed_corners: bool = False,
    max_per_worker: int = 115,
) -> list[dict[int, list[dict[str, object]]]]:
    """Build balanced Env v2.1 certification waves (9,560 pure random or 10,180 w/ 620 corners)."""
    g_rtls, g_asds = _gnc_presets_for_gen(vehicle_gen)
    specs: list[dict[str, object]] = [
        {
            "job_id": "certv21_rtls_4000",
            "domain": "1_RTLS_CertV21_4000",
            "suite": "go-cert-v21-rtls-4000",
            "total_n": 4000,
            "num_shards": 40,
            "vehicle_preset": "dm100_r_v100",
            "physics_v2_preset": "dm100r_v100",
            "gnc_v2_preset": g_rtls,
            "cases": "",
        },
        {
            "job_id": "certv21_asds_4000",
            "domain": "2_ASDS_CertV21_4000",
            "suite": "go-cert-v21-asds-wet-4000",
            "total_n": 4000,
            "num_shards": 40,
            "vehicle_preset": "dm100_r_asds_v100",
            "physics_v2_preset": "dm100r_asds_wet_v100",
            "gnc_v2_preset": g_asds,
            "cases": "",
        },
        {
            "job_id": "certv21_flt_rtls_750",
            "domain": "3_Fault_RTLS_V21_750",
            "suite": "go-cert-v21-fault-rtls-750",
            "total_n": 750,
            "num_shards": 10,
            "vehicle_preset": "dm100_r_v100",
            "physics_v2_preset": "dm100r_v100",
            "gnc_v2_preset": g_rtls,
            "cases": "",
        },
        {
            "job_id": "certv21_flt_asds_750",
            "domain": "4_Fault_ASDS_V21_750",
            "suite": "go-cert-v21-fault-asds-750",
            "total_n": 750,
            "num_shards": 10,
            "vehicle_preset": "dm100_r_asds_v100",
            "physics_v2_preset": "dm100r_asds_wet_v100",
            "gnc_v2_preset": g_asds,
            "cases": "",
        },
        {
            "job_id": "certv21_ascent_eo_rtls_30",
            "domain": "5_AscentEO_V21_60",
            "suite": "v120-ascent-eo-60",
            "total_n": 30,
            "num_shards": 1,
            "vehicle_preset": "dm100_r_v100",
            "physics_v2_preset": "dm100r_v100",
            "gnc_v2_preset": g_rtls,
            "cases": ",".join(f"v120aeo-rtls-{i:02d}" for i in range(1, 31)),
        },
        {
            "job_id": "certv21_ascent_eo_asds_30",
            "domain": "5_AscentEO_V21_60",
            "suite": "v120-ascent-eo-60",
            "total_n": 30,
            "num_shards": 1,
            "vehicle_preset": "dm100_r_asds_v100",
            "physics_v2_preset": "dm100r_asds_wet_v100",
            "gnc_v2_preset": g_asds,
            "cases": ",".join(f"v120aeo-asds-{i:02d}" for i in range(1, 31)),
        },
    ]
    if include_fixed_corners:
        legacy_specs = _cert_suite_specs(include_catch=False, vehicle_gen=vehicle_gen)
        for sp in legacy_specs:
            if str(sp["domain"]).startswith("6_Corner"):
                specs.append(sp)
    shards: list[dict[str, object]] = []
    for sp in specs:
        n_sh = int(sp["num_shards"])
        tot = int(sp["total_n"])
        for s_idx in range(n_sh):
            exp_n = (tot - s_idx + n_sh - 1) // n_sh
            jid = f"{sp['job_id']}_s{s_idx:02d}" if n_sh > 1 else str(sp["job_id"])
            shards.append(
                {
                    "job_id": jid,
                    "domain": str(sp["domain"]),
                    "suite": str(sp["suite"]),
                    "shard": f"{s_idx}/{n_sh}",
                    "vehicle_preset": str(sp["vehicle_preset"]),
                    "physics_v2_preset": str(sp["physics_v2_preset"]),
                    "gnc_v2_preset": str(sp["gnc_v2_preset"]),
                    "cases": str(sp["cases"]),
                    "expected_n": exp_n,
                }
            )
    shards.sort(key=lambda j: (-int(j["expected_n"]), str(j["job_id"])))
    max_per_worker = max(100, int(max_per_worker))
    waves: list[dict[int, list[dict[str, object]]]] = []
    for sh in shards:
        placed = False
        sh_n = int(sh["expected_n"])
        for w in waves:
            loads = [(sum(int(j["expected_n"]) for j in w[s]), s) for s in range(num_workers)]
            loads.sort()
            best_load, best_slot = loads[0]
            if best_load + sh_n <= max_per_worker:
                w[best_slot].append(sh)
                placed = True
                break
        if not placed:
            new_w: dict[int, list[dict[str, object]]] = {s: [] for s in range(num_workers)}
            new_w[0].append(sh)
            waves.append(new_w)
    return waves


def build_cert_waves(
    num_workers: int = 4,
    *,
    include_catch: bool = True,
    vehicle_gen: str = "v82",
) -> list[dict[int, list[dict[str, object]]]]:
    """Pack certification shards into balanced 4-worker Kaggle waves (~400-445 flights/wave)."""
    specs = _cert_suite_specs(include_catch=include_catch, vehicle_gen=vehicle_gen)
    # Expand specs into shard jobs
    shards: list[dict[str, object]] = []
    for sp in specs:
        ns = int(sp["num_shards"])
        tot = int(sp["total_n"])
        base = tot // ns
        rem = tot % ns
        for idx in range(ns):
            n_i = base + (1 if idx < rem else 0)
            shards.append(
                {
                    "job_id": f"{sp['job_id']}_s{idx:02d}" if ns > 1 else str(sp["job_id"]),
                    "domain": str(sp["domain"]),
                    "suite": str(sp["suite"]),
                    "shard": f"{idx}/{ns}",
                    "vehicle_preset": str(sp["vehicle_preset"]),
                    "physics_v2_preset": str(sp["physics_v2_preset"]),
                    "gnc_v2_preset": str(sp["gnc_v2_preset"]),
                    "cases": str(sp["cases"]),
                    "expected_n": n_i,
                }
            )
    # Greedy bin-pack shards into 4-worker waves targeting ~110 flights/slot (~440/wave)
    target_per_worker = 110
    waves: list[dict[int, list[dict[str, object]]]] = []
    slot_load: list[int] = []
    cur_wave: dict[int, list[dict[str, object]]] = {s: [] for s in range(num_workers)}
    slot_load = [0] * num_workers
    for job in shards:
        jn = int(job["expected_n"])
        best_s = min(range(num_workers), key=lambda s: slot_load[s])
        if cur_wave[best_s] and (slot_load[best_s] + jn > target_per_worker + 55):
            waves.append(cur_wave)
            cur_wave = {s: [] for s in range(num_workers)}
            slot_load = [0] * num_workers
            best_s = 0
        cur_wave[best_s].append(job)
        slot_load[best_s] += jn
    if any(cur_wave[s] for s in range(num_workers)):
        waves.append(cur_wave)
    return waves


def build_probe_matrix() -> dict[int, list[dict[str, object]]]:
    """Return fast 4-worker (~3 min) v9.0 dev+regression+fault-highwind probe matrix (168 flights)."""
    return {
        0: [
            {
                "job_id": "go_rtls_hw",
                "domain": "1_RTLS_HighWind_Disp",
                "suite": "go-rtls-highwind",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v90",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 32,
            },
        ],
        1: [
            {
                "job_id": "go_rtls_nom100",
                "domain": "1_RTLS_Nominal",
                "suite": "go-rtls-nom",
                "shard": "0/4",
                "vehicle_preset": "dm100_r_v90",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 100,
            },
        ],
        2: [
            {
                "job_id": "go_fhw_probe_rtls",
                "domain": "3_Probe_RTLS_Fault_HW",
                "suite": "go-fault-hw-probe-rtls",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v90",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 18,
            },
        ],
        3: [
            {
                "job_id": "go_fhw_probe_asds",
                "domain": "4_Probe_ASDS_Fault_HW",
                "suite": "go-fault-hw-probe-asds",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v90",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": "",
                "expected_n": 18,
            },
        ],
    }


def build_v110_ood_matrix(vehicle_gen: str = "v110") -> dict[int, list[dict[str, object]]]:
    """Return balanced 4-worker 320-flight True OOD Distribution-Shift Generalization matrix."""
    g_rtls, g_asds = _gnc_presets_for_gen(vehicle_gen)
    s1_cases = ",".join(f"v110ood-s1-az-{i:03d}" for i in range(1, 81))
    s2_r_cases = ",".join(f"v110ood-s2-shear-rtls-{i:03d}" for i in range(1, 41))
    s2_a_cases = ",".join(f"v110ood-s2-shear-asds-{i:03d}" for i in range(1, 41))
    s3_r_cases = ",".join(f"v110ood-s3-disp-rtls-{i:03d}" for i in range(1, 41))
    s3_a_cases = ",".join(f"v110ood-s3-disp-asds-{i:03d}" for i in range(1, 41))
    s4_sea_cases = ",".join(f"v110ood-s4-sea5-{i:03d}" for i in range(1, 41))
    s4_fr_cases = ",".join(f"v110ood-s4-flt-rtls-{i:03d}" for i in range(1, 41, 2))
    s4_fa_cases = ",".join(f"v110ood-s4-flt-asds-{i:03d}" for i in range(2, 41, 2))
    return {
        0: [
            {
                "job_id": "v110_ood_s1_az_80",
                "domain": "1_OOD_MultiAzimuth_RTLS_80",
                "suite": "v110-ood-320",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v100",
                "physics_v2_preset": "dm100r_v100",
                "gnc_v2_preset": g_rtls,
                "cases": s1_cases,
                "expected_n": 80,
            },
        ],
        1: [
            {
                "job_id": "v110_ood_s2_shear_rtls_40",
                "domain": "2_OOD_ShiftedShear_RTLS_40",
                "suite": "v110-ood-320",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v100",
                "physics_v2_preset": "dm100r_v100",
                "gnc_v2_preset": g_rtls,
                "cases": s2_r_cases,
                "expected_n": 40,
            },
            {
                "job_id": "v110_ood_s2_shear_asds_40",
                "domain": "2_OOD_ShiftedShear_ASDS_40",
                "suite": "v110-ood-320",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v100",
                "physics_v2_preset": "dm100r_asds_wet_v100",
                "gnc_v2_preset": g_asds,
                "cases": s2_a_cases,
                "expected_n": 40,
            },
        ],
        2: [
            {
                "job_id": "v110_ood_s3_disp_rtls_40",
                "domain": "3_OOD_PropAeroTurb_RTLS_40",
                "suite": "v110-ood-320",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v100",
                "physics_v2_preset": "dm100r_v100",
                "gnc_v2_preset": g_rtls,
                "cases": s3_r_cases,
                "expected_n": 40,
            },
            {
                "job_id": "v110_ood_s3_disp_asds_40",
                "domain": "3_OOD_PropAeroTurb_ASDS_40",
                "suite": "v110-ood-320",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v100",
                "physics_v2_preset": "dm100r_asds_wet_v100",
                "gnc_v2_preset": g_asds,
                "cases": s3_a_cases,
                "expected_n": 40,
            },
        ],
        3: [
            {
                "job_id": "v110_ood_s4_sea5_40",
                "domain": "4_OOD_RoughSea5_ASDS_40",
                "suite": "v110-ood-320",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v100",
                "physics_v2_preset": "dm100r_asds_wet_v100",
                "gnc_v2_preset": g_asds,
                "cases": s4_sea_cases,
                "expected_n": 40,
            },
            {
                "job_id": "v110_ood_s4_flt_rtls_20",
                "domain": "4_OOD_FaultDisp_RTLS_20",
                "suite": "v110-ood-320",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v100",
                "physics_v2_preset": "dm100r_v100",
                "gnc_v2_preset": g_rtls,
                "cases": s4_fr_cases,
                "expected_n": 20,
            },
            {
                "job_id": "v110_ood_s4_flt_asds_20",
                "domain": "4_OOD_FaultDisp_ASDS_20",
                "suite": "v110-ood-320",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v100",
                "physics_v2_preset": "dm100r_asds_wet_v100",
                "gnc_v2_preset": g_asds,
                "cases": s4_fa_cases,
                "expected_n": 20,
            },
        ],
    }


def build_v100_stress_matrix(vehicle_gen: str = "v100") -> dict[int, list[dict[str, object]]]:
    """Return balanced 4-worker S5-RTLS (150) + S5-ASDS (151) + fault-mc-160 (160) matrix (461 flights)."""
    g_rtls, g_asds = _gnc_presets_for_gen(vehicle_gen)
    s5_rtls_cases = ",".join(f"gocfrtls-s5-disp-{i:03d}" for i in range(1, 151))
    s5_asds_cases = ",".join(
        ["gocfasds-s4-jet-129"] + [f"gocfasds-s5-disp-{i:03d}" for i in range(1, 151)]
    )
    return {
        0: [
            {
                "job_id": "v100_s5_rtls_150",
                "domain": "1_S5_RTLS_150",
                "suite": "go-cert-fault-rtls-750",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v100",
                "physics_v2_preset": "dm100r_v100",
                "gnc_v2_preset": g_rtls,
                "cases": s5_rtls_cases,
                "expected_n": 150,
            },
        ],
        1: [
            {
                "job_id": "v100_s5_asds_151",
                "domain": "2_S5_ASDS_151",
                "suite": "go-cert-fault-asds-750",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v100",
                "physics_v2_preset": "dm100r_asds_wet_v100",
                "gnc_v2_preset": g_asds,
                "cases": s5_asds_cases,
                "expected_n": 151,
            },
        ],
        2: [
            {
                "job_id": "v100_fault_mc_s0",
                "domain": "3_Fault_MC_160",
                "suite": "fault-mc-160",
                "shard": "0/2",
                "vehicle_preset": "dm100_r_v100",
                "physics_v2_preset": "dm100r_v100",
                "gnc_v2_preset": g_rtls,
                "cases": "",
                "expected_n": 80,
            },
        ],
        3: [
            {
                "job_id": "v100_fault_mc_s1",
                "domain": "3_Fault_MC_160",
                "suite": "fault-mc-160",
                "shard": "1/2",
                "vehicle_preset": "dm100_r_v100",
                "physics_v2_preset": "dm100r_v100",
                "gnc_v2_preset": g_rtls,
                "cases": "",
                "expected_n": 80,
            },
        ],
    }


def build_v120_ascent_eo_matrix(vehicle_gen: str = "v120") -> dict[int, list[dict[str, object]]]:
    """Balanced 4-worker 60-flight S0-Ascent-EO matrix (30 RTLS + 30 ASDS)."""
    g_rtls, g_asds = _gnc_presets_for_gen(vehicle_gen)
    r_all = [f"v120aeo-rtls-{i:02d}" for i in range(1, 31)]
    a_all = [f"v120aeo-asds-{i:02d}" for i in range(1, 31)]
    return {
        0: [{"job_id": "v120_aeo_rtls_0", "domain": "1_AscentEO_RTLS_30", "suite": "v120-ascent-eo-60", "shard": "0/1", "vehicle_preset": "dm100_r_v100", "physics_v2_preset": "dm100r_v100", "gnc_v2_preset": g_rtls, "cases": ",".join(r_all[:15]), "expected_n": 15}],
        1: [{"job_id": "v120_aeo_rtls_1", "domain": "1_AscentEO_RTLS_30", "suite": "v120-ascent-eo-60", "shard": "0/1", "vehicle_preset": "dm100_r_v100", "physics_v2_preset": "dm100r_v100", "gnc_v2_preset": g_rtls, "cases": ",".join(r_all[15:]), "expected_n": 15}],
        2: [{"job_id": "v120_aeo_asds_0", "domain": "2_AscentEO_ASDS_30", "suite": "v120-ascent-eo-60", "shard": "0/1", "vehicle_preset": "dm100_r_asds_v100", "physics_v2_preset": "dm100r_asds_wet_v100", "gnc_v2_preset": g_asds, "cases": ",".join(a_all[:15]), "expected_n": 15}],
        3: [{"job_id": "v120_aeo_asds_1", "domain": "2_AscentEO_ASDS_30", "suite": "v120-ascent-eo-60", "shard": "0/1", "vehicle_preset": "dm100_r_asds_v100", "physics_v2_preset": "dm100r_asds_wet_v100", "gnc_v2_preset": g_asds, "cases": ",".join(a_all[15:]), "expected_n": 15}],
    }


def build_v120_ood_blind_matrix(vehicle_gen: str = "v120") -> dict[int, list[dict[str, object]]]:
    """Balanced 4-worker 320-flight Gate 5 Blind OOD matrix (`v120-ood-blind-320`)."""
    g_rtls, g_asds = _gnc_presets_for_gen(vehicle_gen)
    s1_cases = ",".join(f"v120ood-s1-az-{i:03d}" for i in range(1, 81))
    s2_r_cases = ",".join(f"v120ood-s2-shear-rtls-{i:03d}" for i in range(1, 41))
    s2_a_cases = ",".join(f"v120ood-s2-shear-asds-{i:03d}" for i in range(1, 41))
    s3_r_cases = ",".join(f"v120ood-s3-disp-rtls-{i:03d}" for i in range(1, 41))
    s3_a_cases = ",".join(f"v120ood-s3-disp-asds-{i:03d}" for i in range(1, 41))
    s4_sea_cases = ",".join(f"v120ood-s4-sea5-{i:03d}" for i in range(1, 41))
    s4_fr_cases = ",".join(f"v120ood-s4-flt-rtls-{i:03d}" for i in range(1, 41, 2))
    s4_fa_cases = ",".join(f"v120ood-s4-flt-asds-{i:03d}" for i in range(2, 41, 2))
    return {
        0: [{"job_id": "v120_ood_s1_az_80", "domain": "1_OODV12_MultiAz_RTLS_80", "suite": "v120-ood-blind-320", "shard": "0/1", "vehicle_preset": "dm100_r_v100", "physics_v2_preset": "dm100r_v100", "gnc_v2_preset": g_rtls, "cases": s1_cases, "expected_n": 80}],
        1: [
            {"job_id": "v120_ood_s2_r_40", "domain": "2_OODV12_Shear_RTLS_40", "suite": "v120-ood-blind-320", "shard": "0/1", "vehicle_preset": "dm100_r_v100", "physics_v2_preset": "dm100r_v100", "gnc_v2_preset": g_rtls, "cases": s2_r_cases, "expected_n": 40},
            {"job_id": "v120_ood_s2_a_40", "domain": "2_OODV12_Shear_ASDS_40", "suite": "v120-ood-blind-320", "shard": "0/1", "vehicle_preset": "dm100_r_asds_v100", "physics_v2_preset": "dm100r_asds_wet_v100", "gnc_v2_preset": g_asds, "cases": s2_a_cases, "expected_n": 40},
        ],
        2: [
            {"job_id": "v120_ood_s3_r_40", "domain": "3_OODV12_WindDisp_RTLS_40", "suite": "v120-ood-blind-320", "shard": "0/1", "vehicle_preset": "dm100_r_v100", "physics_v2_preset": "dm100r_v100", "gnc_v2_preset": g_rtls, "cases": s3_r_cases, "expected_n": 40},
            {"job_id": "v120_ood_s3_a_40", "domain": "3_OODV12_WindDisp_ASDS_40", "suite": "v120-ood-blind-320", "shard": "0/1", "vehicle_preset": "dm100_r_asds_v100", "physics_v2_preset": "dm100r_asds_wet_v100", "gnc_v2_preset": g_asds, "cases": s3_a_cases, "expected_n": 40},
        ],
        3: [
            {"job_id": "v120_ood_s4_sea5_40", "domain": "4_OODV12_Sea5_ASDS_40", "suite": "v120-ood-blind-320", "shard": "0/1", "vehicle_preset": "dm100_r_asds_v100", "physics_v2_preset": "dm100r_asds_wet_v100", "gnc_v2_preset": g_asds, "cases": s4_sea_cases, "expected_n": 40},
            {"job_id": "v120_ood_s4_fr_20", "domain": "4_OODV12_Fault_RTLS_20", "suite": "v120-ood-blind-320", "shard": "0/1", "vehicle_preset": "dm100_r_v100", "physics_v2_preset": "dm100r_v100", "gnc_v2_preset": g_rtls, "cases": s4_fr_cases, "expected_n": 20},
            {"job_id": "v120_ood_s4_fa_20", "domain": "4_OODV12_Fault_ASDS_20", "suite": "v120-ood-blind-320", "shard": "0/1", "vehicle_preset": "dm100_r_asds_v100", "physics_v2_preset": "dm100r_asds_wet_v100", "gnc_v2_preset": g_asds, "cases": s4_fa_cases, "expected_n": 20},
        ],
    }


def build_env_v21_dev_matrix(vehicle_gen: str = "v110") -> dict[int, list[dict[str, object]]]:
    """Balanced 4-worker 760-flight Env v2.1 dev/baseline matrix (use --cert-seed-offset 50000)."""
    g_rtls, g_asds = _gnc_presets_for_gen(vehicle_gen)
    r_aeo = ",".join(f"v120aeo-rtls-{i:02d}" for i in range(1, 31))
    a_aeo = ",".join(f"v120aeo-asds-{i:02d}" for i in range(1, 31))
    return {
        0: [
            {"job_id": "ev21_dev_rtls_200", "domain": "1_EnvV21_RTLS_200", "suite": "go-cert-v21-rtls-4000", "shard": "0/20", "vehicle_preset": "dm100_r_v100", "physics_v2_preset": "dm100r_v100", "gnc_v2_preset": g_rtls, "cases": "", "expected_n": 200},
        ],
        1: [
            {"job_id": "ev21_dev_asds_200", "domain": "2_EnvV21_ASDS_200", "suite": "go-cert-v21-asds-wet-4000", "shard": "0/20", "vehicle_preset": "dm100_r_asds_v100", "physics_v2_preset": "dm100r_asds_wet_v100", "gnc_v2_preset": g_asds, "cases": "", "expected_n": 200},
        ],
        2: [
            {"job_id": "ev21_dev_frtls_150", "domain": "3_EnvV21_FaultRTLS_150", "suite": "go-cert-v21-fault-rtls-750", "shard": "0/5", "vehicle_preset": "dm100_r_v100", "physics_v2_preset": "dm100r_v100", "gnc_v2_preset": g_rtls, "cases": "", "expected_n": 150},
            {"job_id": "ev21_dev_aeo_r30", "domain": "5_EnvV21_AscentEO_60", "suite": "v120-ascent-eo-60", "shard": "0/1", "vehicle_preset": "dm100_r_v100", "physics_v2_preset": "dm100r_v100", "gnc_v2_preset": g_rtls, "cases": r_aeo, "expected_n": 30},
        ],
        3: [
            {"job_id": "ev21_dev_fasds_150", "domain": "4_EnvV21_FaultASDS_150", "suite": "go-cert-v21-fault-asds-750", "shard": "0/5", "vehicle_preset": "dm100_r_asds_v100", "physics_v2_preset": "dm100r_asds_wet_v100", "gnc_v2_preset": g_asds, "cases": "", "expected_n": 150},
            {"job_id": "ev21_dev_aeo_a30", "domain": "5_EnvV21_AscentEO_60", "suite": "v120-ascent-eo-60", "shard": "0/1", "vehicle_preset": "dm100_r_asds_v100", "physics_v2_preset": "dm100r_asds_wet_v100", "gnc_v2_preset": g_asds, "cases": a_aeo, "expected_n": 30},
        ],
    }


def build_worker_script(
    *,
    slot: int,
    jobs: list[dict[str, object]],
    repo_url: str,
    repo_ref: str,
    backend: str = "cpp_full",
    strict_fsw_isolation: bool = True,
    cert_seed_offset: int = 0,
    lb_trace_enable: bool = False,
) -> str:
    src = TEMPLATE.read_text(encoding="utf-8")
    jobs_json = json.dumps(jobs, separators=(",", ":"))
    strict_flag = "1" if strict_fsw_isolation else "0"
    extra_env = ""
    if int(cert_seed_offset) != 0:
        extra_env += f"_dm100_os.environ['DM100_CERT_SEED_OFFSET'] = {str(int(cert_seed_offset))!r}\n"
    if lb_trace_enable:
        extra_env += "_dm100_os.environ['DM100_LB_TRACE_ENABLE'] = '1'\n"
    env_block = (
        "\nimport os as _dm100_os\n"
        f"_dm100_os.environ['DM100_REPO_URL'] = {repo_url!r}\n"
        f"_dm100_os.environ['DM100_REPO_REF'] = {repo_ref!r}\n"
        f"_dm100_os.environ['DM100_SLOT'] = {str(slot)!r}\n"
        "_dm100_os.environ['DM100_WORKERS'] = '4'\n"
        f"_dm100_os.environ['DM100_BACKEND'] = {backend!r}\n"
        f"_dm100_os.environ['DM100_STRICT_FSW_ISOLATION'] = {strict_flag!r}\n"
        f"_dm100_os.environ['DM100_OMNI_JOBS_JSON'] = {jobs_json!r}\n"
        f"{extra_env}"
    )
    future_line = "from __future__ import annotations\n"
    if future_line in src:
        return src.replace(future_line, future_line + env_block, 1)
    return env_block + "\n" + src


def _push_with_retry(kaggle_exe: str, sdir: Path, *, max_retries: int = 3) -> None:
    for attempt in range(1, max_retries + 1):
        res = subprocess.run(
            [kaggle_exe, "kernels", "push", "-p", str(sdir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.stdout:
            print(res.stdout, end="" if res.stdout.endswith("\n") else "\n", flush=True)
        if res.stderr:
            print(
                res.stderr,
                end="" if res.stderr.endswith("\n") else "\n",
                file=sys.stderr,
                flush=True,
            )
        combined = f"{res.stdout or ''}\n{res.stderr or ''}"
        push_failed = (
            res.returncode != 0
            or "Kernel push error:" in combined
            or ("error:" in combined.lower() and "successfully pushed" not in combined.lower())
        )
        if not push_failed:
            return
        if attempt < max_retries:
            wait_s = 10 * attempt
            print(
                f"  Push retry {attempt}/{max_retries} for {sdir.name} after {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to push Kaggle kernel after {max_retries} attempts: {sdir}")


def _print_cert_manifest(
    waves: list[dict[int, list[dict[str, object]]]],
    *,
    include_catch: bool = True,
    vehicle_gen: str = "v82",
) -> None:
    total_all = sum(
        int(j["expected_n"]) for w in waves for jobs in w.values() for j in jobs
    )
    print(f"[GO-CERT MANIFEST] Total={total_all} flights across {len(waves)} waves (4 workers/wave)")
    print("-" * 88)
    by_sd: dict[tuple[str, str], list[int]] = {}
    for w in waves:
        for jobs in w.values():
            for j in jobs:
                key = (str(j["suite"]), str(j["domain"]))
                by_sd.setdefault(key, []).append(int(j["expected_n"]))
    for (su, dom), counts in by_sd.items():
        print(f"  {su:28s} | N={sum(counts):5d} | shards={len(counts):2d} | {dom}")
    print("-" * 88)
    for wi, w in enumerate(waves, start=1):
        wn = sum(int(j["expected_n"]) for jobs in w.values() for j in jobs)
        per_s = [sum(int(j["expected_n"]) for j in w[s]) for s in sorted(w)]
        print(f"  Wave {wi:02d}/{len(waves):02d}: {wn:4d} flights (slots={per_s})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Push DM100-3D SpaceX-GO Operational Benchmark tiers to Kaggle."
    )
    parser.add_argument(
        "--tier",
        choices=("fast", "full-diag", "cert", "cert-v21", "probe", "v100-stress", "v110-ood", "v120-ascent-eo", "v120-ood-blind", "env-v21-dev"),
        default="fast",
        help="Benchmark tier: fast, full-diag, cert, cert-v21, probe, v100-stress, v110-ood, v120-ascent-eo, v120-ood-blind, env-v21-dev",
    )
    parser.add_argument(
        "--include-fixed-corners",
        action="store_true",
        help="For --tier cert-v21: include the 620 fixed deterministic corner cases once (seed 1 only)",
    )
    parser.add_argument(
        "--max-per-worker",
        type=int,
        default=115,
        help="For --tier cert-v21: max flights packed per Kaggle worker per wave (e.g., 1280 for 2 mega-waves)",
    )
    parser.add_argument(
        "--cert-seed-offset",
        type=int,
        default=0,
        help="Optional integer offset added to go-cert-* RNG seeds for fresh unseen blind sealing certification",
    )
    parser.add_argument(
        "--lb-trace",
        action="store_true",
        help="Enable dense opt-in C++ landing-burn time-series telemetry (DM100_LB_TRACE_ENABLE=1)",
    )
    parser.add_argument(
        "--wave",
        default=None,
        help="For --tier cert: wave selector '<k>/<M>' (1-based k)",
    )
    parser.add_argument("--print-manifest", action="store_true")
    parser.add_argument("--username", default=None)
    parser.add_argument(
        "--repo-url",
        default="https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery.git",
    )
    parser.add_argument("--repo-ref", default=None)
    parser.add_argument("--worker-prefix", default="dm100-3d-cpu-worker")
    parser.add_argument("--slots", default="0,1,2,3")
    parser.add_argument("--backend", default="cpp_full")
    parser.add_argument(
        "--vehicle-gen",
        choices=("v82", "v90", "v100", "v110", "v120"),
        default="v82",
        help="Vehicle generation preset remap: v82 (default), v90, v100, v110, or v120 (Clean-Sheet Modular GNC)",
    )
    parser.add_argument(
        "--strict-fsw-isolation",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    include_catch = args.vehicle_gen == "v82"

    if args.tier == "cert":
        waves = build_cert_waves(4, include_catch=include_catch, vehicle_gen=args.vehicle_gen)
        if args.print_manifest or args.wave is None:
            _print_cert_manifest(waves, include_catch=include_catch, vehicle_gen=args.vehicle_gen)
            if args.wave is None:
                return
        assert args.wave is not None
        parts = args.wave.strip().split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid --wave {args.wave!r}; expected '<k>/<M>'")
        k, m = int(parts[0]), int(parts[1])
        if m != len(waves) or not (1 <= k <= m):
            raise ValueError(f"Wave {k}/{m} out of range (expected M={len(waves)}, 1 <= k <= {len(waves)})")
        matrix = waves[k - 1]
        tier_label = f"GO-CERT wave {k}/{m}"
        if args.vehicle_gen in ("v90", "v100", "v110", "v120"):
            tier_label = f"{tier_label}-{args.vehicle_gen.upper()}"
        staging_dir = args.staging_dir or Path(f"artifacts/kaggle_go_cert_w{k:02d}_staging")
    elif args.tier == "cert-v21":
        waves = build_cert_v21_waves(
            4,
            vehicle_gen=args.vehicle_gen,
            include_fixed_corners=args.include_fixed_corners,
            max_per_worker=args.max_per_worker,
        )
        if args.print_manifest or args.wave is None:
            _print_cert_manifest(waves, include_catch=False, vehicle_gen=args.vehicle_gen)
            if args.wave is None:
                return
        assert args.wave is not None
        parts = args.wave.strip().split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid --wave {args.wave!r}; expected '<k>/<M>'")
        k, m = int(parts[0]), int(parts[1])
        if m != len(waves) or not (1 <= k <= m):
            raise ValueError(f"Wave {k}/{m} out of range (expected M={len(waves)}, 1 <= k <= {len(waves)})")
        matrix = waves[k - 1]
        tier_label = f"ENV-V21-CERT wave {k}/{m}-{args.vehicle_gen.upper()}"
        staging_dir = args.staging_dir or Path(f"artifacts/kaggle_env21_cert_w{k:02d}_staging")
    elif args.tier == "v120-ascent-eo":
        matrix = build_v120_ascent_eo_matrix(vehicle_gen=args.vehicle_gen)
        tier_label = f"V120-ASCENT-EO-{args.vehicle_gen.upper()}"
        staging_dir = args.staging_dir or Path("artifacts/kaggle_v120_aeo_staging")
    elif args.tier == "v120-ood-blind":
        matrix = build_v120_ood_blind_matrix(vehicle_gen=args.vehicle_gen)
        tier_label = f"V120-OOD-BLIND-{args.vehicle_gen.upper()}"
        staging_dir = args.staging_dir or Path("artifacts/kaggle_v120_ood_blind_staging")
    elif args.tier == "env-v21-dev":
        matrix = build_env_v21_dev_matrix(vehicle_gen=args.vehicle_gen)
        tier_label = f"ENV-V21-DEV-{args.vehicle_gen.upper()}"
        staging_dir = args.staging_dir or Path("artifacts/kaggle_env21_dev_staging")
    elif args.tier == "probe":
        matrix = build_probe_matrix()
        tier_label = "GO-PROBE-V90"
        staging_dir = args.staging_dir or Path("artifacts/kaggle_go_probe_staging")
    elif args.tier == "v100-stress":
        matrix = build_v100_stress_matrix(vehicle_gen=args.vehicle_gen)
        tier_label = f"GO-{args.vehicle_gen.upper()}-STRESS"
        staging_dir = args.staging_dir or Path("artifacts/kaggle_v100_stress_staging")
    elif args.tier == "v110-ood":
        matrix = build_v110_ood_matrix(vehicle_gen=args.vehicle_gen)
        tier_label = f"GO-V110-OOD-{args.vehicle_gen.upper()}"
        staging_dir = args.staging_dir or Path("artifacts/kaggle_v110_ood_staging")
    elif args.tier == "full-diag":
        matrix = build_full_diag_matrix()
        tier_label = "GO-FULL-DIAG"
        staging_dir = args.staging_dir or Path("artifacts/kaggle_go_full_staging")
    else:
        matrix = build_fast_matrix()
        tier_label = "GO-FAST"
        staging_dir = args.staging_dir or Path("artifacts/kaggle_go_fast_staging")

    if args.vehicle_gen in ("v90", "v100", "v110", "v120") and args.tier not in ("cert", "cert-v21", "probe", "v100-stress", "v110-ood", "v120-ascent-eo", "v120-ood-blind", "env-v21-dev"):
        is_v100 = args.vehicle_gen in ("v100", "v110", "v120")
        g_rtls, g_asds = _gnc_presets_for_gen(args.vehicle_gen)
        remap = {
            "dm100_r_v82": "dm100_r_v100" if is_v100 else "dm100_r_v90",
            "dm100_r_asds_v82": "dm100_r_asds_v100" if is_v100 else "dm100_r_asds_v90",
        }
        p_remap = {
            "dm100r_v82": "dm100r_v100",
            "dm100r_asds_wet_v82": "dm100r_asds_wet_v100",
        } if is_v100 else {}
        g_remap = {
            "dm100r_v82": g_rtls,
            "dm100r_asds_wet_v82": g_asds,
        } if is_v100 else {}
        matrix = {
            slot: [
                {
                    **j,
                    "suite": V90_SUITE_REMAP.get(str(j["suite"]), j["suite"]),
                    "vehicle_preset": remap.get(str(j["vehicle_preset"]), j["vehicle_preset"]),
                    "physics_v2_preset": p_remap.get(str(j["physics_v2_preset"]), j["physics_v2_preset"]),
                    "gnc_v2_preset": g_remap.get(str(j["gnc_v2_preset"]), j["gnc_v2_preset"]),
                }
                for j in jobs
                if not _is_catch_job(j)
            ]
            for slot, jobs in matrix.items()
        }
        tier_label = f"{tier_label}-{args.vehicle_gen.upper()}"

    repo_ref = args.repo_ref or _resolve_head_sha()
    username = _resolve_username(args.username) if not args.dry_run else (args.username or "dryrun")
    selected_slots = sorted({int(s.strip()) for s in args.slots.split(",") if s.strip()})
    for s in selected_slots:
        if s not in matrix:
            raise ValueError(f"Invalid slot {s}; expected subset of {sorted(matrix)}")

    total_flights = sum(
        int(job["expected_n"]) for s in selected_slots for job in matrix[s]
    )
    print(
        f"[{tier_label}] Preparing {len(selected_slots)} workers, {total_flights} total flights "
        f"for repo_ref={repo_ref} (backend={args.backend})",
        flush=True,
    )

    kaggle_exe = None if args.dry_run else _resolve_kaggle_cli()
    staging_dir.mkdir(parents=True, exist_ok=True)

    for slot in selected_slots:
        jobs = matrix[slot]
        if not jobs:
            continue
        slot_n = sum(int(j["expected_n"]) for j in jobs)
        slug = make_worker_slug(slot, prefix=args.worker_prefix)
        sdir = staging_dir / f"w{slot}"
        sdir.mkdir(parents=True, exist_ok=True)

        script_src = build_worker_script(
            slot=slot,
            jobs=jobs,
            repo_url=args.repo_url,
            repo_ref=repo_ref,
            backend=args.backend,
            strict_fsw_isolation=args.strict_fsw_isolation,
            cert_seed_offset=args.cert_seed_offset,
            lb_trace_enable=args.lb_trace,
        )
        (sdir / "run_omni_diag.py").write_text(script_src, encoding="utf-8")

        meta = {
            "id": f"{username}/{slug}",
            "title": slug,
            "code_file": "run_omni_diag.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "false",
            "enable_internet": "true",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (sdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        job_desc = ", ".join(f"{j['job_id']}({j['expected_n']})" for j in jobs)
        print(f"  Slot {slot} -> {username}/{slug} [{slot_n} flights]: {job_desc}", flush=True)

        if not args.dry_run:
            assert kaggle_exe is not None
            _push_with_retry(kaggle_exe, sdir)

    if args.dry_run:
        print(f"[{tier_label}] DRY-RUN complete. Staged under {staging_dir}", flush=True)
    else:
        print(f"[{tier_label}] All selected workers pushed successfully.", flush=True)


if __name__ == "__main__":
    main()
