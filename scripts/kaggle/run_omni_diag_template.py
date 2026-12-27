"""Kaggle CPU multi-suite all-domain diagnostic runner (`omni-diag`).

Builds the C++20 extension once per worker, then runs a balanced list of
domain-specific validation sub-suites on that worker, recording per-job
exit codes and writing `omni_worker_<slot>_summary.json`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = os.environ.get(
    "DM100_REPO_URL",
    "https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery.git",
)
REPO_REF = os.environ.get("DM100_REPO_REF", "main")
SLOT = int(os.environ.get("DM100_SLOT", "0"))
WORKERS = os.environ.get("DM100_WORKERS", "4")
BACKEND = os.environ.get("DM100_BACKEND", "cpp_full")
STRICT_FSW_ISOLATION = os.environ.get("DM100_STRICT_FSW_ISOLATION", "1") == "1"
OMNI_JOBS_JSON = os.environ.get("DM100_OMNI_JOBS_JSON", "[]")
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

_WARN_RE = re.compile(r"(?:^|\s)warning:\s", re.IGNORECASE)
_CPP_HINT_RE = re.compile(
    r"(?:cpp[/\\]|\.hpp\b|\.cpp\b|\.cc\b|\.cxx\b|-W[a-z0-9-]+)",
    re.IGNORECASE,
)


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


def _count_cpp_warnings(build_log: str) -> tuple[int, list[str]]:
    warns: list[str] = []
    for line in build_log.splitlines():
        if not _WARN_RE.search(line):
            continue
        low = line.lower()
        if "deprecationwarning" in low or "cmake deprecation" in low or "pip" in low:
            continue
        if _CPP_HINT_RE.search(line):
            warns.append(line.strip())
    return len(warns), warns[:20]


def main() -> None:
    t_total_0 = time.perf_counter()

    if DATASET_SRC.exists():
        src_root = DATASET_SRC
        git_head = REPO_REF
    else:
        _checkout_repo(REPO_URL, REPO_REF, REPO_DIR)
        src_root = REPO_DIR
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=src_root,
            capture_output=True,
            text=True,
            check=True,
        )
        git_head = rev.stdout.strip()

    print(f"[OMNI-DIAG] slot={SLOT} repo_ref={REPO_REF} git_head={git_head}", flush=True)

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
        build_cmd = [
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
    else:
        build_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-v",
            "--no-cache-dir",
            "-e",
            str(src_root),
        ]

    print(f"+ {' '.join(build_cmd)}", flush=True)
    build_proc = subprocess.run(
        build_cmd,
        capture_output=True,
        text=True,
        check=True,
    )
    build_log = (build_proc.stdout or "") + "\n" + (build_proc.stderr or "")
    cpp_warns, cpp_warn_samples = _count_cpp_warnings(build_log)
    print(f"CPP_BUILD_WARNINGS: {cpp_warns}", flush=True)
    for sample in cpp_warn_samples:
        print(f"  WARN: {sample}", flush=True)

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, dm100_3d._backend as b; "
            "c = b.get_cpp_backend(); "
            "info = {'backend': b.active_backend_name(), "
            "'cpp_full': bool(b.use_cpp_full_engine()), "
            "'fsw_abi': getattr(c, 'fsw_abi_version', lambda: None)(), "
            "'mujoco_bridge': getattr(c, 'mujoco_bridge_version', lambda: None)(), "
            "'cpp_std': getattr(c, '__cpp_standard__', None)}; "
            "print(json.dumps(info))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    backend_info = json.loads(probe.stdout.strip().splitlines()[-1])
    print(f"[OMNI-DIAG] backend_info={backend_info}", flush=True)

    out_dir = WORK_DIR / "dm100_3d_outputs"
    replays_dir = out_dir / "replays"
    out_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[dict[str, object]] = json.loads(OMNI_JOBS_JSON)
    job_summaries: list[dict[str, object]] = []
    n_errors = 0

    for idx, job in enumerate(jobs):
        job_id = str(job["job_id"])
        domain = str(job.get("domain", job_id))
        suite = str(job["suite"])
        shard = str(job.get("shard", "0/1"))
        vehicle_preset = str(job["vehicle_preset"])
        physics_v2_preset = str(job["physics_v2_preset"])
        gnc_v2_preset = str(job["gnc_v2_preset"])
        cases_str = str(job.get("cases", "")).strip()
        expected_n = int(job.get("expected_n", 0))

        out_json = out_dir / f"results_{job_id}.json"
        ckpt_jsonl = out_dir / f"checkpoint_{job_id}.jsonl"

        eval_cmd = [
            sys.executable,
            str(src_root / "scripts" / "evaluate_3d.py"),
            "--suite",
            suite,
            "--shard",
            shard,
            "--workers",
            WORKERS,
            "--vehicle-preset",
            vehicle_preset,
            "--physics-v2-preset",
            physics_v2_preset,
            "--gnc-v2-preset",
            gnc_v2_preset,
            "--resume",
            str(ckpt_jsonl),
            "--out-json",
            str(out_json),
            "--export-replays-dir",
            str(replays_dir),
            "--replay-cases",
            "__none__",
        ]
        if cases_str:
            n_cases = len([c for c in cases_str.split(",") if c.strip()])
            print(
                f"[OMNI-DIAG] ({idx + 1}/{len(jobs)}) {job_id}: "
                f"suite={suite} shard={shard} cases_filter_n={n_cases}",
                flush=True,
            )
            eval_cmd.extend(["--cases", cases_str])
        else:
            print(
                f"[OMNI-DIAG] ({idx + 1}/{len(jobs)}) {job_id}: "
                f"suite={suite} shard={shard} expected_n={expected_n}",
                flush=True,
            )
        if not STRICT_FSW_ISOLATION:
            eval_cmd.append("--no-strict-fsw-isolation")

        t0 = time.perf_counter()
        job_env = os.environ.copy()
        if "seed_offset" in job and job["seed_offset"] is not None:
            job_env["DM100_CERT_SEED_OFFSET"] = str(int(job["seed_offset"]))
        proc = subprocess.run(eval_cmd, cwd=src_root, env=job_env, check=False)
        elapsed_s = round(time.perf_counter() - t0, 2)

        actual_n = 0
        passed = 0
        catastrophic = 0
        error_msg = ""
        if out_json.exists():
            try:
                rep = json.loads(out_json.read_text(encoding="utf-8"))
                results = rep.get("results", [])
                actual_n = len(results)
                passed = sum(1 for r in results if r.get("requirements_passed", False))
                catastrophic = sum(1 for r in results if r.get("catastrophic_failure", False))
            except Exception as exc:
                error_msg = f"Failed to parse {out_json.name}: {exc!r}"
        else:
            error_msg = f"Missing output JSON: {out_json.name}"

        if proc.returncode != 0 or error_msg:
            n_errors += 1

        rec: dict[str, object] = {
            "job_id": job_id,
            "domain": domain,
            "suite": suite,
            "shard": shard,
            "vehicle_preset": vehicle_preset,
            "physics_v2_preset": physics_v2_preset,
            "gnc_v2_preset": gnc_v2_preset,
            "expected_n": expected_n,
            "actual_n": actual_n,
            "passed": passed,
            "catastrophic": catastrophic,
            "elapsed_s": elapsed_s,
            "returncode": int(proc.returncode),
            "results_file": out_json.name if out_json.exists() else "",
            "error": error_msg,
        }
        job_summaries.append(rec)
        print(
            f"[OMNI-DIAG] DONE {job_id}: {passed}/{actual_n} (expected {expected_n}), "
            f"cat={catastrophic}, rc={proc.returncode}, elapsed={elapsed_s}s",
            flush=True,
        )

    total_elapsed_s = round(time.perf_counter() - t_total_0, 2)
    summary = {
        "schema": "dm100_omni_diag_worker_v1",
        "slot": SLOT,
        "repo_ref": REPO_REF,
        "git_head": git_head,
        "backend": backend_info.get("backend"),
        "cpp_full": bool(backend_info.get("cpp_full")),
        "fsw_abi": backend_info.get("fsw_abi"),
        "cpp_std": backend_info.get("cpp_std"),
        "cpp_warns": cpp_warns,
        "cpp_warn_samples": cpp_warn_samples,
        "total_elapsed_s": total_elapsed_s,
        "n_errors": n_errors,
        "jobs": job_summaries,
    }
    summary_path = out_dir / f"omni_worker_{SLOT}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OMNI-DIAG] Wrote {summary_path} (total_elapsed_s={total_elapsed_s})", flush=True)
    if n_errors > 0:
        print(f"OMNI_DIAG_ERRORS: {n_errors}", flush=True)


if __name__ == "__main__":
    main()
