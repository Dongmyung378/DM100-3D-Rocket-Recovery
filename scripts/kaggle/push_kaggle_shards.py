"""Push N parallel Kaggle CPU validation shards (4 vCPU each, 0 GPU quota).

Usage:
  python scripts/kaggle/push_kaggle_shards.py --suite edge-3d --shards 4 --physics-v2-preset m1
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dm100_3d.validation_suites import SUPPORTED_SUITES

TEMPLATE = Path(__file__).resolve().parent / "run_shard_template.py"


def sanitize_slug(raw: str) -> str:
    """Enforce Kaggle slug hygiene: lowercase ASCII alphanumerics + single hyphens, max 50 chars."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    if len(cleaned) > 50:
        cleaned = cleaned[:50].rstrip("-")
    if not cleaned:
        raise ValueError(f"Empty Kaggle slug after sanitization: {raw!r}")
    return cleaned


def make_shard_slug(*, suite: str, shard_idx: int, num_shards: int, tag: str | None = None) -> str:
    base = f"dm100-3d-{suite}-{tag}" if tag else f"dm100-3d-{suite}"
    return sanitize_slug(f"{base}-s{shard_idx}-{num_shards}")


def make_worker_slug(slot_idx: int, *, prefix: str = "dm100-3d-cpu-worker") -> str:
    """Fixed reusable Kaggle worker slug so runs bump versions instead of spawning new notebooks."""
    return sanitize_slug(f"{prefix}-{slot_idx}")


def _resolve_kaggle_cli() -> str:
    py_dir = Path(sys.executable).resolve().parent
    for name in ("kaggle.exe", "kaggle"):
        cand = py_dir / name
        if cand.exists():
            return str(cand)
    found = shutil.which("kaggle")
    if found:
        return found
    raise FileNotFoundError("Kaggle CLI executable not found in active Python environment or PATH.")


def _resolve_username(explicit: str | None) -> str:
    if explicit:
        return explicit
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        data = json.loads(kaggle_json.read_text(encoding="utf-8"))
        user = str(data.get("username", "")).strip()
        if user:
            return user
    raise SystemExit(
        "Kaggle username not provided and ~/.kaggle/kaggle.json not found. "
        "Download kaggle.json from Kaggle Settings -> API -> Create New Token."
    )


def build_shard_script(
    *,
    suite: str,
    shard_idx: int,
    num_shards: int,
    repo_url: str,
    repo_ref: str,
    physics_v2_preset: str = "legacy",
    gnc_v2_preset: str = "legacy",
    replay_cases: str = "",
    cases: str = "",
    legacy_shard_seed: bool = False,
    backend: str = "auto",
    strict_fsw_isolation: bool = True,
    rl_mode: str = "none",
    rl_weights: str = "",
    cbf_enabled: bool = False,
    vehicle_preset: str = "legacy",
    job_mode: str = "eval",
    falsify_mode: str = "rtls",
    falsify_method: str = "both",
    falsify_budget: int = 48,
    falsify_seed: int = 65001,
    pytest_args: str = "-q -m 'not slow'",
) -> str:
    src = TEMPLATE.read_text(encoding="utf-8")
    strict_flag = "1" if strict_fsw_isolation else "0"
    legacy_flag = "1" if legacy_shard_seed else "0"
    cbf_flag = "1" if cbf_enabled else "0"
    env_block = (
        "\nimport os as _dm100_os\n"
        f"_dm100_os.environ['DM100_JOB_MODE'] = {job_mode!r}\n"
        f"_dm100_os.environ['DM100_SUITE'] = {suite!r}\n"
        f"_dm100_os.environ['DM100_SHARD'] = '{shard_idx}/{num_shards}'\n"
        f"_dm100_os.environ['DM100_REPO_URL'] = {repo_url!r}\n"
        f"_dm100_os.environ['DM100_REPO_REF'] = {repo_ref!r}\n"
        f"_dm100_os.environ['DM100_VEHICLE_PRESET'] = {vehicle_preset!r}\n"
        f"_dm100_os.environ['DM100_PHYSICS_V2_PRESET'] = {physics_v2_preset!r}\n"
        f"_dm100_os.environ['DM100_GNC_V2_PRESET'] = {gnc_v2_preset!r}\n"
        f"_dm100_os.environ['DM100_REPLAY_CASES'] = {replay_cases!r}\n"
        f"_dm100_os.environ['DM100_CASES'] = {cases!r}\n"
        f"_dm100_os.environ['DM100_LEGACY_SHARD_SEED'] = {legacy_flag!r}\n"
        f"_dm100_os.environ['DM100_BACKEND'] = {backend!r}\n"
        f"_dm100_os.environ['DM100_STRICT_FSW_ISOLATION'] = {strict_flag!r}\n"
        f"_dm100_os.environ['DM100_RL_MODE'] = {rl_mode!r}\n"
        f"_dm100_os.environ['DM100_RL_WEIGHTS'] = {rl_weights!r}\n"
        f"_dm100_os.environ['DM100_CBF_ENABLED'] = {cbf_flag!r}\n"
        f"_dm100_os.environ['DM100_FALSIFY_MODE'] = {falsify_mode!r}\n"
        f"_dm100_os.environ['DM100_FALSIFY_METHOD'] = {falsify_method!r}\n"
        f"_dm100_os.environ['DM100_FALSIFY_BUDGET'] = '{int(falsify_budget)}'\n"
        f"_dm100_os.environ['DM100_FALSIFY_SEED'] = '{int(falsify_seed)}'\n"
        f"_dm100_os.environ['DM100_PYTEST_ARGS'] = {pytest_args!r}\n"
        "_dm100_os.environ['DM100_WORKERS'] = '4'\n"
    )
    future_line = "from __future__ import annotations\n"
    if future_line in src:
        return src.replace(future_line, future_line + env_block, 1)
    return env_block + "\n" + src


def select_shard_indices(
    num_shards: int,
    *,
    explicit_indices: str | None = None,
    batch: str | None = None,
) -> list[int]:
    if explicit_indices is not None:
        indices = sorted({int(tok.strip()) for tok in explicit_indices.split(",") if tok.strip()})
        for idx in indices:
            if not (0 <= idx < num_shards):
                raise ValueError(f"Shard index {idx} out of range [0, {num_shards})")
        return indices
    if batch is not None:
        parts = batch.strip().split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid --batch {batch!r}; expected '<batch_idx>/<num_batches>'")
        b_idx, b_tot = int(parts[0]), int(parts[1])
        if b_tot <= 0 or not (0 <= b_idx < b_tot):
            raise ValueError(f"Invalid batch range {b_idx}/{b_tot}")
        per_batch = (num_shards + b_tot - 1) // b_tot
        start = b_idx * per_batch
        end = min(num_shards, start + per_batch)
        return list(range(start, end))
    return list(range(num_shards))


def _push_with_retry(kaggle_exe: str, sdir: Path, *, max_retries: int = 3) -> None:
    for attempt in range(1, max_retries + 1):
        res = subprocess.run([kaggle_exe, "kernels", "push", "-p", str(sdir)], check=False)
        if res.returncode == 0:
            return
        if attempt < max_retries:
            wait_s = 5 * attempt
            print(
                f"  Push retry {attempt}/{max_retries} for {sdir.name} after {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to push Kaggle kernel after {max_retries} attempts: {sdir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Push sharded DM100 3D validation to Kaggle CPU.")
    parser.add_argument(
        "--username",
        default=None,
        help="Kaggle username (defaults to username in ~/.kaggle/kaggle.json)",
    )
    parser.add_argument("--suite", default="edge-3d", choices=list(SUPPORTED_SUITES))
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--tag", default=None, help="Optional run namespace tag (e.g., m1, m2)")
    parser.add_argument(
        "--shard-indices",
        default=None,
        help="Optional comma-separated shard indices to push (e.g. '0,1,2,3')",
    )
    parser.add_argument(
        "--batch",
        default=None,
        help="Optional batch slice '<batch_idx>/<num_batches>' for wave submission",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=4,
        help="Advisory concurrency guard warning when pushing more than N shards at once",
    )
    parser.add_argument(
        "--repo-url",
        default="https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery.git",
    )
    parser.add_argument("--repo-ref", default="main")
    parser.add_argument(
        "--vehicle-preset",
        default="legacy",
        choices=[
            "legacy",
            "block2",
            "chopstick_block2",
            "dm100_r",
            "dm100_r_asds",
            "dm100_r_v53",
            "dm100_r_v70",
            "dm100_r_asds_v70",
            "dm100_r_v82",
            "dm100_r_asds_v82",
        ],
    )
    parser.add_argument(
        "--physics-v2-preset",
        default="legacy",
        choices=[
            "legacy",
            "m1",
            "m2",
            "full",
            "asds",
            "block2",
            "asds_wet",
            "full_v32",
            "chopstick_v40",
            "dm100r_asds_wet_v60",
            "dm100r_v65",
            "dm100r_asds_wet_v65",
            "dm100r_v70",
            "dm100r_asds_wet_v70",
            "dm100r_v82",
            "dm100r_asds_wet_v82",
        ],
    )
    parser.add_argument(
        "--gnc-v2-preset",
        default="legacy",
        choices=[
            "legacy",
            "m1",
            "m2",
            "full",
            "asds",
            "block2",
            "asds_wet",
            "full_v32",
            "chopstick_v40",
            "dm100r_asds_wet_v60",
            "dm100r_v65",
            "dm100r_asds_wet_v65",
            "dm100r_v70",
            "dm100r_asds_wet_v70",
            "dm100r_v82",
            "dm100r_asds_wet_v82",
        ],
    )
    parser.add_argument(
        "--job-mode",
        default="eval",
        choices=["eval", "falsify", "pytest", "web_bundle"],
        help="Kaggle CPU job mode: eval, falsify, pytest (sanitizer+tests), or web_bundle",
    )
    parser.add_argument("--falsify-mode", default="rtls", choices=["rtls", "asds"])
    parser.add_argument("--falsify-method", default="both", choices=["cmaes", "subset", "both"])
    parser.add_argument("--falsify-budget", type=int, default=48)
    parser.add_argument("--falsify-seed", type=int, default=65001)
    parser.add_argument("--pytest-args", default="-q -m 'not slow'")
    parser.add_argument(
        "--replay-cases",
        default="",
        help="Optional comma-separated scenario allowlist for 50 Hz replay export",
    )
    parser.add_argument(
        "--cases",
        default="",
        help="Optional comma-separated scenario name filter (preserves global sensor seeds)",
    )
    parser.add_argument(
        "--legacy-shard-seed",
        action="store_true",
        help="Reproduce v2.0.0 shard-local sensor_seed indexing",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "cpp_full", "cpp", "cpp_kernels", "python"],
        help="Runtime compute backend for DM100 3D v2.2 (auto, cpp_full, cpp, cpp_kernels, python)",
    )
    parser.add_argument(
        "--strict-fsw-isolation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable v2.2 strict FSW/Plant SIL isolation (opt-out: --no-strict-fsw-isolation)",
    )
    parser.add_argument(
        "--worker-pool",
        type=int,
        default=4,
        help="Reuse N fixed Kaggle worker notebooks (version bumps; 0 = legacy per-shard slugs)",
    )
    parser.add_argument(
        "--worker-prefix",
        default="dm100-3d-cpu-worker",
        help="Slug prefix for reusable worker notebooks when --worker-pool > 0",
    )
    parser.add_argument(
        "--worker-slot",
        type=int,
        default=None,
        help="Optional worker slot offset (0..worker_pool-1) for parallel multi-suite waves",
    )
    parser.add_argument(
        "--rl-mode",
        default="none",
        choices=["none", "pure_rl", "hybrid_cbf"],
        help="v3.0.0 AI-Hybrid GNC mode",
    )
    parser.add_argument(
        "--rl-weights",
        default="",
        help="Repo-relative path to float64 MLP policy JSON/NPZ (e.g. models/v3_rl_pure_mlp.json)",
    )
    parser.add_argument("--cbf", action="store_true", help="Enable pure C++20 CBF-QP safety filter")
    parser.add_argument("--dataset-source", default=None, help="Optional private dataset slug")
    parser.add_argument("--stage-dir", type=Path, default=Path("artifacts/kaggle_stage"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    username = _resolve_username(args.username)
    kaggle_exe = None if args.dry_run else _resolve_kaggle_cli()
    indices = select_shard_indices(
        args.shards, explicit_indices=args.shard_indices, batch=args.batch
    )
    slot_offset = int(args.worker_slot) if args.worker_slot is not None else 0
    if args.worker_pool > 0:
        slots = [(idx + slot_offset) % args.worker_pool for idx in indices]
        if len(set(slots)) != len(slots) and not args.dry_run:
            raise SystemExit(
                f"Cannot push {len(indices)} shards ({indices}) onto "
                f"--worker-pool={args.worker_pool} in one wave (slot collision on {slots}); "
                f"use --shard-indices or --batch with <= {args.worker_pool} shards per wave."
            )
    elif len(indices) > args.max_concurrent and not args.dry_run:
        print(
            f"[WARN] Submitting {len(indices)} shards > --max-concurrent={args.max_concurrent}; "
            "consider using --batch or --shard-indices to respect Kaggle concurrency limits.",
            flush=True,
        )

    for idx in indices:
        if args.worker_pool > 0:
            slot = (idx + slot_offset) % args.worker_pool
            slug = make_worker_slug(slot, prefix=args.worker_prefix)
            title = f"DM100 3D CPU Worker {slot}"
        else:
            slug = make_shard_slug(
                suite=args.suite, shard_idx=idx, num_shards=args.shards, tag=args.tag
            )
            title_tag = f" {args.tag.upper()}" if args.tag else ""
            title = f"DM100 3D {args.suite}{title_tag} S{idx}-{args.shards}"
        sdir = args.stage_dir / slug
        sdir.mkdir(parents=True, exist_ok=True)
        script_path = sdir / "run_shard.py"
        script_path.write_text(
            build_shard_script(
                suite=args.suite,
                shard_idx=idx,
                num_shards=args.shards,
                repo_url=args.repo_url,
                repo_ref=args.repo_ref,
                physics_v2_preset=args.physics_v2_preset,
                gnc_v2_preset=args.gnc_v2_preset,
                replay_cases=args.replay_cases,
                cases=args.cases,
                legacy_shard_seed=args.legacy_shard_seed,
                backend=args.backend,
                strict_fsw_isolation=args.strict_fsw_isolation,
                rl_mode=args.rl_mode,
                rl_weights=args.rl_weights,
                cbf_enabled=args.cbf,
                vehicle_preset=args.vehicle_preset,
                job_mode=args.job_mode,
                falsify_mode=args.falsify_mode,
                falsify_method=args.falsify_method,
                falsify_budget=args.falsify_budget,
                falsify_seed=args.falsify_seed,
                pytest_args=args.pytest_args,
            ),
            encoding="utf-8",
        )
        meta = {
            "id": f"{username}/{slug}",
            "title": title,
            "code_file": "run_shard.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [args.dataset_source] if args.dataset_source else [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (sdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Prepared shard {idx}/{args.shards} ({slug}) -> {sdir}")
        if not args.dry_run:
            assert kaggle_exe is not None
            _push_with_retry(kaggle_exe, sdir)


if __name__ == "__main__":
    main()
