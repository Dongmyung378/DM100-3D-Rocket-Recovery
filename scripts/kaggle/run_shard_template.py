"""Kaggle CPU sharded runner script for DM100 3D headless validation suites.

Runs on free Kaggle CPU kernels (4 vCPU, 30 GB RAM, Internet ON, GPU OFF, 0 GPU quota).
Supports Public GitHub checkout (branch, tag, OR raw commit SHA) and pinned lockfile installs.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

JOB_MODE = os.environ.get("DM100_JOB_MODE", "eval")
REPO_URL = os.environ.get(
    "DM100_REPO_URL",
    "https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery.git",
)
REPO_REF = os.environ.get("DM100_REPO_REF", "main")
SUITE = os.environ.get("DM100_SUITE", "edge-3d")
SHARD = os.environ.get("DM100_SHARD", "0/4")
WORKERS = os.environ.get("DM100_WORKERS", "4")
VEHICLE_PRESET = os.environ.get("DM100_VEHICLE_PRESET", "legacy")
PHYSICS_V2_PRESET = os.environ.get("DM100_PHYSICS_V2_PRESET", "legacy")
GNC_V2_PRESET = os.environ.get("DM100_GNC_V2_PRESET", "legacy")
REPLAY_CASES = os.environ.get("DM100_REPLAY_CASES", "")
CASES_FILTER = os.environ.get("DM100_CASES", "")
LEGACY_SHARD_SEED = os.environ.get("DM100_LEGACY_SHARD_SEED", "0") == "1"
STRICT_FSW_ISOLATION = os.environ.get("DM100_STRICT_FSW_ISOLATION", "1") == "1"
RL_MODE = os.environ.get("DM100_RL_MODE", "none")
RL_WEIGHTS = os.environ.get("DM100_RL_WEIGHTS", "")
CBF_ENABLED = os.environ.get("DM100_CBF_ENABLED", "0") == "1"
FALSIFY_MODE = os.environ.get("DM100_FALSIFY_MODE", "rtls")
FALSIFY_METHOD = os.environ.get("DM100_FALSIFY_METHOD", "both")
FALSIFY_BUDGET = os.environ.get("DM100_FALSIFY_BUDGET", "48")
FALSIFY_SEED = os.environ.get("DM100_FALSIFY_SEED", "65001")
PYTEST_ARGS = os.environ.get("DM100_PYTEST_ARGS", "-q -m 'not slow'")
BACKEND = os.environ.get("DM100_BACKEND", "auto")
os.environ["DM100_BACKEND"] = BACKEND

WORK_DIR = Path("/kaggle/working")
DATASET_SRC = Path("/kaggle/input/dm100-3d-src")
REPO_DIR = Path("/tmp/DM100-3D-Rocket-Recovery")

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _checkout_repo(repo_url: str, repo_ref: str, dest: Path) -> None:
    """Checkout branch, tag, or raw commit SHA cleanly using git fetch + FETCH_HEAD."""
    if dest.exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    _run(["git", "init"], cwd=dest)
    _run(["git", "remote", "add", "origin", repo_url], cwd=dest)
    _run(["git", "fetch", "--depth", "1", "origin", repo_ref], cwd=dest)
    _run(["git", "checkout", "FETCH_HEAD"], cwd=dest)


def main() -> None:
    if DATASET_SRC.exists():
        src_root = DATASET_SRC
    else:
        _checkout_repo(REPO_URL, REPO_REF, REPO_DIR)
        src_root = REPO_DIR

    lockfile = src_root / "requirements-kaggle.lock"
    if lockfile.exists():
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-cache-dir",
                "-r",
                str(lockfile),
            ]
        )
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-v",
                "--no-cache-dir",
                "--no-build-isolation",
                "--no-deps",
                "-e",
                str(src_root),
            ]
        )
    else:
        _run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "-e", str(src_root)])

    _run(
        [
            sys.executable,
            "-c",
            "import mujoco, dm100_3d._backend as b; "
            "c = b.get_cpp_backend(); "
            "print('DM100 active backend:', b.active_backend_name(), "
            "'cpp_full:', b.use_cpp_full_engine(), "
            "'FSW ABI:', getattr(c, 'fsw_abi_version', lambda: None)(), "
            "'MuJoCo bridge:', getattr(c, 'mujoco_bridge_version', lambda: None)(), "
            "'C++ std:', getattr(c, '__cpp_standard__', None))",
        ]
    )

    out_dir = WORK_DIR / "dm100_3d_outputs"
    replays_dir = out_dir / "replays"
    out_dir.mkdir(parents=True, exist_ok=True)

    if JOB_MODE == "web_bundle":
        out_bundle = out_dir / "showcase_bundle.json"
        _run(
            [
                sys.executable,
                str(src_root / "scripts" / "build_web_dashboard_data.py"),
                "--v70",
                "--repo-ref",
                REPO_REF[:7],
                "--out",
                str(out_bundle),
            ],
            cwd=src_root,
        )
        return

    if JOB_MODE == "falsify":
        out_json = out_dir / f"falsify_{FALSIFY_MODE}_{FALSIFY_METHOD}.json"
        _run(
            [
                sys.executable,
                str(src_root / "scripts" / "falsify_worst_case.py"),
                "--mode",
                FALSIFY_MODE,
                "--method",
                FALSIFY_METHOD,
                "--budget",
                FALSIFY_BUDGET,
                "--seed",
                FALSIFY_SEED,
                "--out-json",
                str(out_json),
            ],
            cwd=src_root,
        )
        return

    if JOB_MODE == "pytest":
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-cache-dir",
                "pytest",
                "ruff",
                "trimesh",
                "fastapi",
            ]
        )
        # 1. Standalone C++20 FSW zero-heap sanitizer build & execution on Linux GCC (-Werror)
        san_build = Path("/tmp/build_standalone_fsw")
        _run(
            [
                "cmake",
                "-S",
                str(src_root),
                "-B",
                str(san_build),
                "-DDM100_BUILD_STANDALONE_FSW=ON",
                "-DBUILD_TESTING=ON",
            ],
            cwd=src_root,
        )
        _run(["cmake", "--build", str(san_build), "--parallel"], cwd=src_root)
        san_res = subprocess.run(
            [str(san_build / "fsw_sanitizer_test")],
            cwd=src_root,
            capture_output=True,
            text=True,
            check=True,
        )
        print(san_res.stdout, flush=True)
        # 2. Ruff lint check + pytest suite
        _run([sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"], cwd=src_root)
        pt_cmd = [sys.executable, "-m", "pytest", *shlex.split(PYTEST_ARGS)]
        print(f"+ {' '.join(pt_cmd)}", flush=True)
        pt_res = subprocess.run(
            pt_cmd,
            cwd=src_root,
            capture_output=True,
            text=True,
            check=False,
        )
        report_txt = (
            "=== FSW SANITIZER ===\n"
            + san_res.stdout
            + "\n=== PYTEST ===\n"
            + pt_res.stdout
            + "\n"
            + pt_res.stderr
        )
        (out_dir / "pytest_sanitizer_report.txt").write_text(report_txt, encoding="utf-8")
        print(pt_res.stdout, flush=True)
        if pt_res.stderr:
            print(pt_res.stderr, flush=True)
        if pt_res.returncode != 0:
            raise SystemExit(pt_res.returncode)
        return

    shard_tag = SHARD.replace("/", "_of_")
    eval_cmd = [
        sys.executable,
        str(src_root / "scripts" / "evaluate_3d.py"),
        "--suite",
        SUITE,
        "--shard",
        SHARD,
        "--workers",
        WORKERS,
        "--vehicle-preset",
        VEHICLE_PRESET,
        "--physics-v2-preset",
        PHYSICS_V2_PRESET,
        "--gnc-v2-preset",
        GNC_V2_PRESET,
        "--resume",
        str(out_dir / f"checkpoint_{SUITE}_{shard_tag}.jsonl"),
        "--out-json",
        str(out_dir / f"results_{SUITE}_{shard_tag}.json"),
        "--export-replays-dir",
        str(replays_dir),
    ]
    if REPLAY_CASES.strip():
        eval_cmd.extend(["--replay-cases", REPLAY_CASES.strip()])
    if CASES_FILTER.strip():
        eval_cmd.extend(["--cases", CASES_FILTER.strip()])
    if LEGACY_SHARD_SEED:
        eval_cmd.append("--legacy-shard-seed")
    if RL_MODE != "none":
        eval_cmd.extend(["--rl-mode", RL_MODE])
    if RL_WEIGHTS.strip():
        w_path = Path(RL_WEIGHTS.strip())
        if not w_path.is_absolute():
            w_path = src_root / w_path
        eval_cmd.extend(["--rl-weights", str(w_path)])
    if CBF_ENABLED:
        eval_cmd.append("--cbf")
    eval_cmd.append(
        "--strict-fsw-isolation" if STRICT_FSW_ISOLATION else "--no-strict-fsw-isolation"
    )
    _run(eval_cmd, cwd=src_root)


if __name__ == "__main__":
    main()
