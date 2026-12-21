"""Push the balanced 4-worker, 575-flight All-Domain Diagnostic Suite (`omni-diag`).

Covers all 8 flight domains (13 sub-suites) in a single ~5-6 minute Kaggle CPU wave
using reusable worker slots `dm100-3d-cpu-worker-{0..3}`.

Usage:
  python scripts/kaggle/push_omni_diag.py --repo-ref <git-sha-or-branch>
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

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "run_omni_diag_template.py"
ASDS_HARD100_FILE = HERE / "omni_diag_asds_n100.txt"


def sanitize_slug(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    if len(cleaned) > 50:
        cleaned = cleaned[:50].rstrip("-")
    if not cleaned:
        raise ValueError(f"Empty Kaggle slug after sanitization: {raw!r}")
    return cleaned


def make_worker_slug(slot_idx: int, *, prefix: str = "dm100-3d-cpu-worker") -> str:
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
        "Kaggle username not provided and ~/.kaggle/kaggle.json not found."
    )


def _resolve_head_sha() -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _load_asds_hard100() -> str:
    raw = ASDS_HARD100_FILE.read_text(encoding="utf-8")
    tokens = [tok.strip() for tok in re.split(r"[\s,]+", raw) if tok.strip()]
    if len(tokens) != 100:
        raise ValueError(f"Expected 100 ASDS hard cases in {ASDS_HARD100_FILE}, got {len(tokens)}")
    if len(set(tokens)) != 100:
        raise ValueError(f"Duplicate ASDS hard cases detected in {ASDS_HARD100_FILE}")
    return ",".join(tokens)


def build_omni_diag_matrix(asds_hard100_csv: str) -> dict[int, list[dict[str, object]]]:
    """Return balanced 4-worker, 575-flight matrix spanning all 8 flight domains."""
    return {
        0: [
            {
                "job_id": "d1_mc_v65_rtls",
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
                "job_id": "d1_edge_v2",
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
                "job_id": "d2_asds_hard100",
                "domain": "2_ASDS_Wet_Hard100",
                "suite": "mc-asds-wet-2000",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v82",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": asds_hard100_csv,
                "expected_n": 100,
            },
            {
                "job_id": "d2_edge_asds",
                "domain": "2_ASDS_Edge",
                "suite": "edge-asds",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_asds_v82",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": "",
                "expected_n": 32,
            },
        ],
        2: [
            {
                "job_id": "d2_asds_env",
                "domain": "2_ASDS_Envelope",
                "suite": "asds-envelope",
                "shard": "0/2",
                "vehicle_preset": "dm100_r_asds_v82",
                "physics_v2_preset": "dm100r_asds_wet_v82",
                "gnc_v2_preset": "dm100r_asds_wet_v82",
                "cases": "",
                "expected_n": 25,
            },
            {
                "job_id": "d1_env_bound",
                "domain": "1_RTLS_Envelope",
                "suite": "envelope-boundary",
                "shard": "0/2",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 50,
            },
            {
                "job_id": "d3_fault_single",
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
                "job_id": "d4_fault_sensor",
                "domain": "4_Fault_Sensor",
                "suite": "fault-sensor-120",
                "shard": "0/4",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 30,
            },
        ],
        3: [
            {
                "job_id": "d5_fault_compound",
                "domain": "5_Fault_Compound",
                "suite": "fault-compound-80",
                "shard": "0/2",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 40,
            },
            {
                "job_id": "d6_gnc_ood",
                "domain": "6_GNC_OOD",
                "suite": "gnc-bench-ood",
                "shard": "0/1",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 40,
            },
            {
                "job_id": "d7_catch_mc",
                "domain": "7_Catch_Nominal",
                "suite": "catch-mc-100",
                "shard": "0/4",
                "vehicle_preset": "chopstick_block2",
                "physics_v2_preset": "chopstick_v40",
                "gnc_v2_preset": "chopstick_v40",
                "cases": "",
                "expected_n": 25,
            },
            {
                "job_id": "d7_catch_fault",
                "domain": "7_Catch_Fault",
                "suite": "catch-fault-40",
                "shard": "0/2",
                "vehicle_preset": "chopstick_block2",
                "physics_v2_preset": "chopstick_v40",
                "gnc_v2_preset": "chopstick_v40",
                "cases": "",
                "expected_n": 20,
            },
            {
                "job_id": "d8_mars_srp",
                "domain": "8_Mars_SRP",
                "suite": "mars-srp-100",
                "shard": "0/4",
                "vehicle_preset": "dm100_r_v82",
                "physics_v2_preset": "dm100r_v82",
                "gnc_v2_preset": "dm100r_v82",
                "cases": "",
                "expected_n": 25,
            },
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
) -> str:
    src = TEMPLATE.read_text(encoding="utf-8")
    jobs_json = json.dumps(jobs, separators=(",", ":"))
    strict_flag = "1" if strict_fsw_isolation else "0"
    env_block = (
        "\nimport os as _dm100_os\n"
        f"_dm100_os.environ['DM100_REPO_URL'] = {repo_url!r}\n"
        f"_dm100_os.environ['DM100_REPO_REF'] = {repo_ref!r}\n"
        f"_dm100_os.environ['DM100_SLOT'] = {str(slot)!r}\n"
        "_dm100_os.environ['DM100_WORKERS'] = '4'\n"
        f"_dm100_os.environ['DM100_BACKEND'] = {backend!r}\n"
        f"_dm100_os.environ['DM100_STRICT_FSW_ISOLATION'] = {strict_flag!r}\n"
        f"_dm100_os.environ['DM100_OMNI_JOBS_JSON'] = {jobs_json!r}\n"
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
            or "error:" in combined.lower()
            and "successfully pushed" not in combined.lower()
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Push 4-worker 575-flight All-Domain Diagnostic Suite (omni-diag) to Kaggle."
    )
    parser.add_argument("--username", default=None)
    parser.add_argument(
        "--repo-url",
        default="https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery.git",
    )
    parser.add_argument(
        "--repo-ref",
        default=None,
        help="Git SHA, branch, or tag to evaluate (defaults to local HEAD)",
    )
    parser.add_argument("--worker-prefix", default="dm100-3d-cpu-worker")
    parser.add_argument("--slots", default="0,1,2,3")
    parser.add_argument("--backend", default="cpp_full")
    parser.add_argument(
        "--strict-fsw-isolation",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path("artifacts/kaggle_omni_staging"),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_ref = args.repo_ref or _resolve_head_sha()
    username = _resolve_username(args.username) if not args.dry_run else (args.username or "dryrun")
    asds_hard100_csv = _load_asds_hard100()
    matrix = build_omni_diag_matrix(asds_hard100_csv)

    selected_slots = sorted({int(s.strip()) for s in args.slots.split(",") if s.strip()})
    for s in selected_slots:
        if s not in matrix:
            raise ValueError(f"Invalid slot {s}; expected subset of {sorted(matrix)}")

    total_flights = sum(
        int(job["expected_n"]) for s in selected_slots for job in matrix[s]
    )
    print(
        f"[OMNI-DIAG] Preparing {len(selected_slots)} workers, {total_flights} total flights "
        f"for repo_ref={repo_ref} (backend={args.backend})",
        flush=True,
    )

    kaggle_exe = None if args.dry_run else _resolve_kaggle_cli()
    args.staging_dir.mkdir(parents=True, exist_ok=True)

    for slot in selected_slots:
        jobs = matrix[slot]
        slot_n = sum(int(j["expected_n"]) for j in jobs)
        slug = make_worker_slug(slot, prefix=args.worker_prefix)
        sdir = args.staging_dir / f"w{slot}"
        sdir.mkdir(parents=True, exist_ok=True)

        script_src = build_worker_script(
            slot=slot,
            jobs=jobs,
            repo_url=args.repo_url,
            repo_ref=repo_ref,
            backend=args.backend,
            strict_fsw_isolation=args.strict_fsw_isolation,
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
        print(f"[OMNI-DIAG] DRY-RUN complete. Staged under {args.staging_dir}", flush=True)
    else:
        print("[OMNI-DIAG] All selected workers pushed successfully.", flush=True)


if __name__ == "__main__":
    main()
