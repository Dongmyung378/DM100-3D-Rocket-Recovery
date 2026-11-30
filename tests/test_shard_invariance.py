"""Unit tests verifying shard-invariant global sensor seeds & SSOT suite registration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from dm100_3d.validation_suites import (
    SUPPORTED_SUITES,
    get_validation_suite,
    select_shard,
    select_shard_indexed,
)

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_supported_suites_ssot_across_scripts() -> None:
    eval_mod = _load_mod("evaluate_3d", SCRIPTS_DIR / "evaluate_3d.py")
    push_mod = _load_mod("push_kaggle_shards", SCRIPTS_DIR / "kaggle" / "push_kaggle_shards.py")
    coll_mod = _load_mod(
        "collect_kaggle_results", SCRIPTS_DIR / "kaggle" / "collect_kaggle_results.py"
    )
    assert tuple(eval_mod.SUPPORTED_SUITES) == SUPPORTED_SUITES
    assert tuple(push_mod.SUPPORTED_SUITES) == SUPPORTED_SUITES
    assert tuple(coll_mod.SUPPORTED_SUITES) == SUPPORTED_SUITES


def test_sensor_seed_is_invariant_across_shard_counts() -> None:
    eval_mod = _load_mod("evaluate_3d", SCRIPTS_DIR / "evaluate_3d.py")
    for suite_name in ("edge-3d", "edge-v2", "fault-mc-160", "mc-1000"):
        all_cases = get_validation_suite(suite_name)
        baseline_map: dict[str, tuple[int, int]] = {}
        for g_idx, case in select_shard_indexed(all_cases, "0/1"):
            seed = eval_mod._derive_sensor_seed(case.seed, physics_preset="full", case_index=g_idx)
            baseline_map[case.name] = (g_idx, seed)

        # All sensor seeds must be unique even when Scenario3D.seed repeats (edge3d-01..26)
        assert len({s for _, s in baseline_map.values()}) == len(all_cases)

        for n_shards in (3, 4, 20):
            reconstructed: dict[str, tuple[int, int]] = {}
            for k in range(n_shards):
                shard_pairs = eval_mod.select_indexed_shard_cases(
                    all_cases, f"{k}/{n_shards}", legacy_shard_seed=False
                )
                # select_shard must preserve identical scenario ordering
                assert [c.name for _, c in shard_pairs] == [
                    c.name for c in select_shard(all_cases, f"{k}/{n_shards}")
                ]
                for g_idx, case in shard_pairs:
                    seed = eval_mod._derive_sensor_seed(
                        case.seed, physics_preset="full", case_index=g_idx
                    )
                    reconstructed[case.name] = (g_idx, seed)
            assert reconstructed == baseline_map


def test_cases_filter_preserves_global_sensor_seeds() -> None:
    eval_mod = _load_mod("evaluate_3d", SCRIPTS_DIR / "evaluate_3d.py")
    all_cases = get_validation_suite("edge-v2")
    targets = frozenset(
        {
            "edge3d-01-calm-nominal",
            "edgev2-39-severe-dryden-jet-shear",
            "edgev2-47-fin-jam-pos10-glide",
        }
    )
    filtered = eval_mod.select_indexed_shard_cases(
        all_cases, "0/1", cases_filter=targets, legacy_shard_seed=False
    )
    assert {c.name for _, c in filtered} == targets
    global_by_name = {c.name: pos for pos, c in enumerate(all_cases)}
    for g_idx, case in filtered:
        assert g_idx == global_by_name[case.name]


def test_legacy_shard_seed_reproduces_v200_local_indexing() -> None:
    eval_mod = _load_mod("evaluate_3d", SCRIPTS_DIR / "evaluate_3d.py")
    all_cases = get_validation_suite("edge-v2")
    legacy_s0 = eval_mod.select_indexed_shard_cases(all_cases, "0/4", legacy_shard_seed=True)
    assert [idx for idx, _ in legacy_s0] == list(range(len(legacy_s0)))


def test_reusable_worker_pool_slugs() -> None:
    push_mod = _load_mod("push_kaggle_shards", SCRIPTS_DIR / "kaggle" / "push_kaggle_shards.py")
    assert [push_mod.make_worker_slug(i) for i in range(4)] == [
        "dm100-3d-cpu-worker-0",
        "dm100-3d-cpu-worker-1",
        "dm100-3d-cpu-worker-2",
        "dm100-3d-cpu-worker-3",
    ]
    assert push_mod.make_worker_slug(0, prefix="dm100-3d-gpu-rl-worker") == (
        "dm100-3d-gpu-rl-worker-0"
    )
