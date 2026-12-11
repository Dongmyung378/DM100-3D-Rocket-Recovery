"""DM100-R v7.0 Requirements Traceability Matrix (RTM) & CI Regression Gate (L16.5).

Parses `configs/requirements_dm100_r.yaml` and scans `tests/` for `@pytest.mark.req("REQ-...")`
markers to produce:
  - `docs/engineering/rtm_dm100_r.md` (Markdown RTM table)
  - `docs/engineering/rtm_summary.json` (machine-readable coverage report)

Also supports `--check-regression <baseline.json> <candidate.json>` to enforce the L16.5 PR
regression gate (fails CI if key safety/thermal margin worsens > 5% or FSW WCET worsens > 15%).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REQ_YAML = REPO_ROOT / "configs" / "requirements_dm100_r.yaml"
DEFAULT_TESTS_DIR = REPO_ROOT / "tests"
DEFAULT_OUT_MD = REPO_ROOT / "docs" / "engineering" / "rtm_dm100_r.md"
DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "engineering" / "rtm_summary.json"

_REQ_ID_RE = re.compile(r"REQ-[A-Z]+-\d{3}")


def load_requirements(yaml_path: Path = DEFAULT_REQ_YAML) -> dict[str, Any]:
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "requirements" not in data:
        raise ValueError(f"Invalid requirements file: {yaml_path}")
    return data


def scan_pytest_req_markers(tests_dir: Path = DEFAULT_TESTS_DIR) -> dict[str, list[str]]:
    """Return mapping `req_id -> sorted list of test node ids`."""
    mapping: dict[str, set[str]] = {}
    for py_file in sorted(tests_dir.glob("test_*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.name.startswith("test_"):
                continue
            node_id = f"{rel}::{node.name}"
            for dec in node.decorator_list:
                seg = ast.get_source_segment(src, dec) or ""
                if "mark.req" not in seg:
                    continue
                for rid in _REQ_ID_RE.findall(seg):
                    mapping.setdefault(rid, set()).add(node_id)
    return {k: sorted(v) for k, v in sorted(mapping.items())}


def build_rtm(
    yaml_path: Path = DEFAULT_REQ_YAML,
    tests_dir: Path = DEFAULT_TESTS_DIR,
) -> tuple[dict[str, Any], str]:
    spec = load_requirements(yaml_path)
    reqs: list[dict[str, Any]] = list(spec["requirements"])
    markers = scan_pytest_req_markers(tests_dir)

    rows: list[dict[str, Any]] = []
    covered = 0
    for r in reqs:
        rid = str(r["id"])
        tests = markers.get(rid, [])
        if tests:
            covered += 1
        rows.append(
            {
                "id": rid,
                "category": str(r.get("category", "")),
                "title": str(r.get("title", "")),
                "milestone": str(r.get("milestone", "")),
                "tests": tests,
                "covered": bool(tests),
            }
        )

    total = len(rows)
    cov_pct = (100.0 * covered / total) if total else 100.0
    summary = {
        "schema_version": spec.get("schema_version", "dm100_r_req_v70"),
        "total_requirements": total,
        "covered_requirements": covered,
        "coverage_pct": round(cov_pct, 2),
        "uncovered_ids": [row["id"] for row in rows if not row["covered"]],
        "requirements": rows,
    }

    lines = [
        "# DM100-R v7.0 Requirements Traceability Matrix (RTM)",
        "",
        f"- Schema: `{summary['schema_version']}`",
        f"- Requirements Covered: **{covered} / {total} ({cov_pct:.1f}%)**",
        "",
        "| Requirement ID | Category | Milestone | Title | Verification Tests | Status |",
        "| :---: | :---: | :---: | :--- | :--- | :---: |",
    ]
    for row in rows:
        t_str = "<br>".join(f"`{t}`" for t in row["tests"]) if row["tests"] else "*UNCOVERED*"
        st = "VERIFIED" if row["covered"] else "OPEN"
        lines.append(
            f"| `{row['id']}` | {row['category']} | `{row['milestone']}` | "
            f"{row['title']} | {t_str} | **{st}** |"
        )
    lines.append("")
    return summary, "\n".join(lines)


def check_margin_wcet_regression(
    baseline: dict[str, float],
    candidate: dict[str, float],
    *,
    max_margin_degradation_pct: float = 5.0,
    max_wcet_degradation_pct: float = 15.0,
) -> list[str]:
    """Compare golden baseline metrics against candidate; return violation messages."""
    violations: list[str] = []
    # Metrics where higher is worse (error, temp, load, fatigue)
    higher_worse = (
        "pos_err_m",
        "vz_m_s",
        "peak_tps_temp_k",
        "peak_ali_inner_wall_k",
        "peak_pogo_g",
        "max_strut_binding_ratio",
        "flight_fatigue_damage_d",
    )
    # Metrics where lower is worse (safety factor, buckling MS, propellant margin)
    lower_worse = ("min_buckling_ms", "min_npsha_m", "main_remaining_kg")
    # Real-time WCET metrics (<= 15% allowed drift)
    wcet_keys = ("fsw_wcet_us", "mpc_max_solve_ms", "cbf_max_solve_ms")

    for k in higher_worse:
        if k in baseline and k in candidate and abs(baseline[k]) > 1e-9:
            pct = 100.0 * (candidate[k] - baseline[k]) / abs(baseline[k])
            if pct > max_margin_degradation_pct:
                violations.append(
                    f"Margin regression on {k}: {baseline[k]:.4g} -> {candidate[k]:.4g} "
                    f"(+{pct:.2f}% > {max_margin_degradation_pct:.1f}%)"
                )
    for k in lower_worse:
        if k in baseline and k in candidate and abs(baseline[k]) > 1e-9:
            pct = 100.0 * (baseline[k] - candidate[k]) / abs(baseline[k])
            if pct > max_margin_degradation_pct:
                violations.append(
                    f"Margin regression on {k}: {baseline[k]:.4g} -> {candidate[k]:.4g} "
                    f"(-{pct:.2f}% > {max_margin_degradation_pct:.1f}%)"
                )
    for k in wcet_keys:
        if k in baseline and k in candidate and abs(baseline[k]) > 1e-9:
            pct = 100.0 * (candidate[k] - baseline[k]) / abs(baseline[k])
            if pct > max_wcet_degradation_pct:
                violations.append(
                    f"WCET regression on {k}: {baseline[k]:.4g} -> {candidate[k]:.4g} "
                    f"(+{pct:.2f}% > {max_wcet_degradation_pct:.1f}%)"
                )
    return violations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate DM100-R RTM and check regression gates.")
    ap.add_argument("--req-yaml", type=Path, default=DEFAULT_REQ_YAML)
    ap.add_argument("--tests-dir", type=Path, default=DEFAULT_TESTS_DIR)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--require-full-coverage", action="store_true")
    ap.add_argument("--check-regression", nargs=2, metavar=("BASELINE_JSON", "CANDIDATE_JSON"))
    args = ap.parse_args(argv)

    if args.check_regression:
        base = json.loads(Path(args.check_regression[0]).read_text(encoding="utf-8"))
        cand = json.loads(Path(args.check_regression[1]).read_text(encoding="utf-8"))
        spec = load_requirements(args.req_yaml)
        gate = spec.get("regression_gate", {})
        viols = check_margin_wcet_regression(
            base,
            cand,
            max_margin_degradation_pct=float(gate.get("max_margin_degradation_pct", 5.0)),
            max_wcet_degradation_pct=float(gate.get("max_wcet_degradation_pct", 15.0)),
        )
        if viols:
            for v in viols:
                print(f"[REGRESSION FAIL] {v}", file=sys.stderr)
            return 1
        print("[REGRESSION PASS] All margins and WCET within L16.5 gate.")
        return 0

    summary, md = build_rtm(args.req_yaml, args.tests_dir)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8", newline="\n")
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[RTM] {summary['covered_requirements']}/{summary['total_requirements']} "
        f"({summary['coverage_pct']:.1f}%) -> {args.out_md}"
    )
    if args.require_full_coverage and summary["uncovered_ids"]:
        print(f"[RTM FAIL] Uncovered requirements: {summary['uncovered_ids']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
