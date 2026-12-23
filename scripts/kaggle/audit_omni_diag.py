"""Automated All-Domain Pareto Bottleneck Auditor for `omni-diag` runs.

Reads worker summaries and per-job `results_<job_id>.json` files from
`<dir>/w{0..3}`, verifies hygiene gates (SHA, C++ warnings, backend, counts),
prints an 8-domain / 13-suite health table, global Pareto failure and M90
rankings, per-domain worst-5 cases, and optional baseline deltas.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

EXPECTED_TOTAL_FLIGHTS = 575
EXPECTED_SLOTS = (0, 1, 2, 3)
CATASTROPHIC_OUTCOMES = frozenset(
    {
        "crash",
        "ocean_miss",
        "fts_terminated",
        "standing_unstable",
        "tipover",
        "tip_over",
        "body_ground_collision",
        "timeout",
        "catch_miss",
        "tower_collision",
        "worker_future_error",
    }
)
NON_M90_POS_DOMAINS = frozenset({"7_Catch_Nominal", "7_Catch_Fault", "8_Mars_SRP"})


def _find_file(slot_dir: Path, filename: str) -> Path | None:
    for cand in (slot_dir / "dm100_3d_outputs" / filename, slot_dir / filename):
        if cand.exists():
            return cand
    matches = list(slot_dir.rglob(filename))
    return matches[0] if matches else None


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and math.isfinite(float(val))


def _eval_case_metrics(rec: dict[str, Any], domain: str) -> dict[str, Any]:
    outcome = str(rec.get("outcome", "unknown"))
    expected_mode = str(rec.get("expected_mission_mode") or "")
    mission_mode = str(rec.get("mission_mode") or "")
    failed_criteria = [str(c) for c in (rec.get("failed_criteria") or [])]
    passed = bool(rec.get("requirements_passed", False))
    catastrophic = bool(rec.get("catastrophic_failure", False)) or (
        outcome in CATASTROPHIC_OUTCOMES
    )

    # Match dm100_3d.validation_suites.evaluate_causal_mode_oracle for intentional WAVE_OFF
    if expected_mode == "WAVE_OFF":
        auton = rec.get("v65_autonomy_metrics") or {}
        wave_off = bool(auton.get("wave_off_divert", False))
        pos_xy = rec.get("pos_xy_m") or rec.get("final_pos_xy_m")
        if (
            isinstance(pos_xy, (list, tuple))
            and len(pos_xy) == 2
            and _is_finite_num(pos_xy[0])
            and _is_finite_num(pos_xy[1])
        ):
            r_clear = math.hypot(float(pos_xy[0]), float(pos_xy[1]))
        else:
            r_clear = 0.0
        passed = wave_off and (mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT") and (r_clear >= 18.0)
        catastrophic = not passed
        if passed:
            failed_criteria = []

    margins_raw = rec.get("criteria_margins") or {}
    margins: dict[str, float] = {
        str(k): float(v) for k, v in margins_raw.items() if _is_finite_num(v)
    }

    pos_err = rec.get("position_error_m")
    skip_pos_m90 = (
        domain in NON_M90_POS_DOMAINS
        or expected_mode == "WAVE_OFF"
        or outcome == "splashdown_abort"
        or mission_mode == "DOWNRANGE_SPLASHDOWN_ABORT"
    )
    pos_ok_m90 = True
    if (not skip_pos_m90) and _is_finite_num(pos_err):
        if "position_error" in margins:
            pos_ok_m90 = margins["position_error"] >= 0.10
        else:
            pos_lim_m90 = 2.25 if (mission_mode == "ASDS" or expected_mode == "ASDS") else 1.80
            pos_ok_m90 = float(pos_err) <= pos_lim_m90

    m90_violations = [k for k, v in margins.items() if v < 0.10]
    if not pos_ok_m90 and "position_error" not in m90_violations:
        m90_violations.append("position_error")

    m90_pass = passed and (len(m90_violations) == 0)

    sensor_fdir = rec.get("sensor_fdir_metrics") or {}
    fdir_fp = bool(sensor_fdir.get("false_positive", False)) or (
        "fdir_false_positive" in failed_criteria
    )

    prop = rec.get("main_remaining_kg")
    if not _is_finite_num(prop):
        prop = rec.get("propellant_remaining_kg")
    prop_f = float(prop) if _is_finite_num(prop) else None

    if margins:
        worst_crit, worst_margin = min(margins.items(), key=lambda kv: kv[1])
    else:
        worst_crit, worst_margin = ("n/a", float("nan"))

    v82 = rec.get("v82_zerohover_glide_metrics") or {}
    crawl_s = v82.get("crawl_duration_s")
    crawl_f = float(crawl_s) if _is_finite_num(crawl_s) else 0.0

    return {
        "scenario": str(rec.get("scenario", "?")),
        "outcome": outcome,
        "passed": passed,
        "m90_pass": m90_pass,
        "catastrophic": catastrophic,
        "fdir_fp": fdir_fp,
        "prop": prop_f,
        "failed_criteria": failed_criteria,
        "m90_violations": m90_violations,
        "worst_crit": worst_crit,
        "worst_margin": worst_margin,
        "pos": float(pos_err) if _is_finite_num(pos_err) else None,
        "vh": float(rec["horizontal_foot_speed_m_s"])
        if _is_finite_num(rec.get("horizontal_foot_speed_m_s"))
        else None,
        "vz": float(rec["vertical_foot_speed_m_s"])
        if _is_finite_num(rec.get("vertical_foot_speed_m_s"))
        else None,
        "cr": float(rec["contact_rate_deg_s"])
        if _is_finite_num(rec.get("contact_rate_deg_s"))
        else None,
        "tl": float(rec["tilt_deg"]) if _is_finite_num(rec.get("tilt_deg")) else None,
        "aa": float(rec["peak_angular_acceleration_deg_s2"])
        if _is_finite_num(rec.get("peak_angular_acceleration_deg_s2"))
        else None,
        "gm": float(rec["peak_gimbal_deg"])
        if _is_finite_num(rec.get("peak_gimbal_deg"))
        else None,
        "g": float(rec["peak_recovery_g"])
        if _is_finite_num(rec.get("peak_recovery_g"))
        else None,
        "crawl": crawl_f,
    }


def _fmt_opt(val: float | None, fmt: str = ".2f") -> str:
    return format(val, fmt) if val is not None and math.isfinite(val) else "-"


def load_run(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    worker_summaries: list[dict[str, Any]] = []
    jobs_data: dict[str, dict[str, Any]] = {}
    issues: list[str] = []

    for slot in EXPECTED_SLOTS:
        slot_dir = run_dir / f"w{slot}"
        if not slot_dir.exists():
            issues.append(f"Missing worker directory: {slot_dir}")
            continue
        sum_path = _find_file(slot_dir, f"omni_worker_{slot}_summary.json")
        if sum_path is None:
            issues.append(f"Missing summary JSON for worker {slot}")
            continue
        wsum = json.loads(sum_path.read_text(encoding="utf-8"))
        worker_summaries.append(wsum)
        for job in wsum.get("jobs", []):
            job_id = str(job["job_id"])
            domain = str(job.get("domain", job_id))
            res_name = str(job.get("results_file") or f"results_{job_id}.json")
            res_path = _find_file(slot_dir, res_name)
            results: list[dict[str, Any]] = []
            if res_path is not None and res_path.exists():
                rep = json.loads(res_path.read_text(encoding="utf-8"))
                results = list(rep.get("results", []))
            else:
                issues.append(f"Missing results file {res_name} for job {job_id}")
            cases = [_eval_case_metrics(r, domain) for r in results]
            jobs_data[job_id] = {
                "job_id": job_id,
                "domain": domain,
                "suite": str(job.get("suite", "")),
                "shard": str(job.get("shard", "")),
                "slot": slot,
                "expected_n": int(job.get("expected_n", 0)),
                "actual_n": len(cases),
                "returncode": int(job.get("returncode", -1)),
                "elapsed_s": float(job.get("elapsed_s", 0.0)),
                "error": str(job.get("error", "")),
                "cases": cases,
            }
    return worker_summaries, jobs_data, issues


def _summarize_job(jdata: dict[str, Any]) -> dict[str, Any]:
    cases: list[dict[str, Any]] = jdata["cases"]
    n = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_m90 = sum(1 for c in cases if c["m90_pass"])
    n_cat = sum(1 for c in cases if c["catastrophic"])
    n_fp = sum(1 for c in cases if c["fdir_fp"])
    props = [c["prop"] for c in cases if c["prop"] is not None]
    prop_mean = sum(props) / len(props) if props else None
    prop_min = min(props) if props else None

    finite_worst = [c for c in cases if math.isfinite(c["worst_margin"])]
    if finite_worst:
        worst_case = min(finite_worst, key=lambda c: c["worst_margin"])
        worst_str = f"{worst_case['worst_crit']} ({worst_case['worst_margin']:+.3f})"
    else:
        worst_str = "n/a"

    fc_counts: Counter[str] = Counter()
    m90_counts: Counter[str] = Counter()
    for c in cases:
        for fc in c["failed_criteria"]:
            fc_counts[fc] += 1
        for mv in c["m90_violations"]:
            m90_counts[mv] += 1

    return {
        "n": n,
        "pass": n_pass,
        "pass_pct": (100.0 * n_pass / n) if n else 0.0,
        "m90": n_m90,
        "m90_pct": (100.0 * n_m90 / n) if n else 0.0,
        "cat": n_cat,
        "fp": n_fp,
        "prop_mean": prop_mean,
        "prop_min": prop_min,
        "worst_str": worst_str,
        "fc_counts": fc_counts,
        "m90_counts": m90_counts,
    }


def render_report(
    run_dir: Path,
    *,
    expected_sha: str | None = None,
    baseline_dir: Path | None = None,
) -> tuple[str, int]:
    wsums, jobs_data, issues = load_run(run_dir)
    lines: list[str] = []

    shas = sorted({str(w.get("git_head", "")) for w in wsums})
    cpp_warns_total = sum(int(w.get("cpp_warns", 0)) for w in wsums)
    all_cpp_full = all(bool(w.get("cpp_full", False)) for w in wsums) and len(wsums) == len(
        EXPECTED_SLOTS
    )
    max_wall_s = max((float(w.get("total_elapsed_s", 0.0)) for w in wsums), default=0.0)
    total_flights = sum(j["actual_n"] for j in jobs_data.values())
    total_expected = sum(j["expected_n"] for j in jobs_data.values())
    bad_rcs = [
        f"{jid}(rc={j['returncode']})" for jid, j in jobs_data.items() if j["returncode"] != 0
    ]

    hygiene_ok = True
    hygiene_notes: list[str] = []
    if issues:
        hygiene_ok = False
        hygiene_notes.extend(issues)
    if len(shas) != 1:
        hygiene_ok = False
        hygiene_notes.append(f"Mismatched git_head across workers: {shas}")
    elif (
        expected_sha
        and not shas[0].startswith(expected_sha)
        and not expected_sha.startswith(shas[0])
    ):
        hygiene_ok = False
        hygiene_notes.append(f"SHA mismatch: got {shas[0]}, expected {expected_sha}")
    if cpp_warns_total != 0:
        hygiene_ok = False
        hygiene_notes.append(f"cpp_warns={cpp_warns_total} (expected 0)")
    if not all_cpp_full:
        hygiene_ok = False
        hygiene_notes.append("Not all 4 workers ran with cpp_full=True")
    if bad_rcs:
        hygiene_ok = False
        hygiene_notes.append(f"Non-zero job returncodes: {', '.join(bad_rcs)}")
    if total_flights != total_expected or total_flights != EXPECTED_TOTAL_FLIGHTS:
        hygiene_notes.append(
            f"Flight count note: actual={total_flights}, job_expected={total_expected}, "
            f"suite_expected={EXPECTED_TOTAL_FLIGHTS}"
        )

    lines.append("=" * 108)
    lines.append("DM100-3D OMNI-DIAG ALL-DOMAIN DIAGNOSTIC REPORT")
    lines.append("=" * 108)
    lines.append(f"Run Dir      : {run_dir}")
    lines.append(f"Git SHA      : {', '.join(shas) if shas else 'MISSING'}")
    lines.append(
        f"Workers      : {len(wsums)}/{len(EXPECTED_SLOTS)} "
        f"| cpp_full={all_cpp_full} | cpp_warns={cpp_warns_total}"
    )
    lines.append(
        f"Flights      : {total_flights}/{total_expected} (target {EXPECTED_TOTAL_FLIGHTS})"
    )
    lines.append(f"Max Wall Time: {max_wall_s:.1f}s ({max_wall_s / 60.0:.2f} min)")
    lines.append(f"Hygiene Gate : {'PASS' if hygiene_ok else 'FAIL'}")
    for note in hygiene_notes:
        lines.append(f"  [!] {note}")
    lines.append("")

    ordered_ids = sorted(jobs_data.keys(), key=lambda k: (jobs_data[k]["domain"], k))
    hdr = (
        f"{'Domain':<20} {'Job':<18} {'N':>4} {'Spec Pass':>13} {'M90 Pass':>13} "
        f"{'Cat':>3} {'FP':>3} {'PropMean':>8} {'PropMin':>8} {'WorstCrit (minM)':<26} {'TopFail'}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))

    global_spec_fails: Counter[tuple[str, str]] = Counter()
    global_m90_viols: Counter[tuple[str, str]] = Counter()
    tot_n = 0
    tot_pass = 0
    tot_m90 = 0
    tot_cat = 0
    tot_fp = 0
    job_sums: dict[str, dict[str, Any]] = {}

    for jid in ordered_ids:
        jd = jobs_data[jid]
        sj = _summarize_job(jd)
        job_sums[jid] = sj
        tot_n += sj["n"]
        tot_pass += sj["pass"]
        tot_m90 += sj["m90"]
        tot_cat += sj["cat"]
        tot_fp += sj["fp"]

        for k, v in sj["fc_counts"].items():
            global_spec_fails[(jd["domain"], k)] += v
        for k, v in sj["m90_counts"].items():
            global_m90_viols[(jd["domain"], k)] += v

        top_fail = (
            ", ".join(f"{k}:{v}" for k, v in sj["fc_counts"].most_common(3))
            if sj["fc_counts"]
            else "-"
        )
        lines.append(
            f"{jd['domain']:<20} {jid:<18} {sj['n']:>4} "
            f"{sj['pass']:>4}/{sj['n']:<3}({sj['pass_pct']:4.1f}%) "
            f"{sj['m90']:>4}/{sj['n']:<3}({sj['m90_pct']:4.1f}%) "
            f"{sj['cat']:>3} {sj['fp']:>3} "
            f"{_fmt_opt(sj['prop_mean'], '.1f'):>8} {_fmt_opt(sj['prop_min'], '.1f'):>8} "
            f"{sj['worst_str']:<26} {top_fail}"
        )

    lines.append("-" * len(hdr))
    tot_p_pct = (100.0 * tot_pass / tot_n) if tot_n else 0.0
    tot_m_pct = (100.0 * tot_m90 / tot_n) if tot_n else 0.0
    lines.append(
        f"{'TOTAL':<20} {'13 suites':<18} {tot_n:>4} "
        f"{tot_pass:>4}/{tot_n:<3}({tot_p_pct:4.1f}%) "
        f"{tot_m90:>4}/{tot_n:<3}({tot_m_pct:4.1f}%) "
        f"{tot_cat:>3} {tot_fp:>3}"
    )
    lines.append("")

    # Global Pareto Bottleneck Ranking
    lines.append("=== GLOBAL PARETO BOTTLENECKS: SPEC FAILURES (Domain, Criterion) ===")
    if global_spec_fails:
        tot_sf = sum(global_spec_fails.values())
        cum = 0
        for (dom, crit), cnt in global_spec_fails.most_common(15):
            cum += cnt
            lines.append(
                f"  {cnt:>4} ({100.0 * cnt / tot_sf:5.1f}%, cum {100.0 * cum / tot_sf:5.1f}%)  "
                f"{dom:<20}  {crit}"
            )
    else:
        lines.append("  None (100% Spec Pass across all executed flights!)")
    lines.append("")

    lines.append("=== GLOBAL PARETO BOTTLENECKS: M90 MARGIN < 0.10 (Domain, Criterion) ===")
    if global_m90_viols:
        tot_mv = sum(global_m90_viols.values())
        cum = 0
        for (dom, crit), cnt in global_m90_viols.most_common(15):
            cum += cnt
            lines.append(
                f"  {cnt:>4} ({100.0 * cnt / tot_mv:5.1f}%, cum {100.0 * cum / tot_mv:5.1f}%)  "
                f"{dom:<20}  {crit}"
            )
    else:
        lines.append("  None (100% M90 Pass across all executed flights!)")
    lines.append("")

    # Per-domain Worst-5 Cases
    lines.append("=== PER-DOMAIN WORST-5 CASES (only suites with Spec < 100% or M90 < 100%) ===")
    any_imperfect = False
    for jid in ordered_ids:
        jd = jobs_data[jid]
        sj = job_sums[jid]
        if sj["n"] == 0 or (sj["pass"] == sj["n"] and sj["m90"] == sj["n"]):
            continue
        any_imperfect = True
        lines.append(
            f"\n[{jd['domain']} / {jid}] "
            f"Spec={sj['pass']}/{sj['n']} M90={sj['m90']}/{sj['n']} Cat={sj['cat']}"
        )
        ranked = sorted(
            jd["cases"],
            key=lambda c: (
                0 if not c["passed"] else (1 if not c["m90_pass"] else 2),
                c["worst_margin"] if math.isfinite(c["worst_margin"]) else 999.0,
            ),
        )
        for c in ranked[:5]:
            fc_s = ",".join(c["failed_criteria"]) if c["failed_criteria"] else "-"
            lines.append(
                f"  {c['scenario']:<26} out={c['outcome']:<12} "
                f"w={c['worst_crit']}:{c['worst_margin']:+.3f} "
                f"pos={_fmt_opt(c['pos'])} vh={_fmt_opt(c['vh'])} vz={_fmt_opt(c['vz'])} "
                f"cr={_fmt_opt(c['cr'])} tl={_fmt_opt(c['tl'])} aa={_fmt_opt(c['aa'])} "
                f"g={_fmt_opt(c['g'])} prop={_fmt_opt(c['prop'], '.1f')} crawl={c['crawl']:.2f} "
                f"fc=[{fc_s}]"
            )
    if not any_imperfect:
        lines.append("  None! All suites achieved 100% Spec and 100% M90.")

    # Optional Baseline Delta Table
    if baseline_dir is not None:
        lines.append("")
        lines.append("=" * 108)
        lines.append(f"DELTA VS BASELINE: {baseline_dir}")
        lines.append("=" * 108)
        _bw, bjobs, b_issues = load_run(baseline_dir)
        for bi in b_issues:
            lines.append(f"  [baseline note] {bi}")
        dhdr = (
            f"{'Domain':<20} {'Job':<18} {'dSpec':>10} {'dM90':>10} {'dCat':>6} {'dPropMean':>11}"
        )
        lines.append(dhdr)
        lines.append("-" * len(dhdr))
        for jid in ordered_ids:
            if jid not in bjobs:
                continue
            sj = job_sums[jid]
            bsj = _summarize_job(bjobs[jid])
            d_spec = sj["pass"] - bsj["pass"]
            d_m90 = sj["m90"] - bsj["m90"]
            d_cat = sj["cat"] - bsj["cat"]
            if sj["prop_mean"] is not None and bsj["prop_mean"] is not None:
                d_prop = f"{sj['prop_mean'] - bsj['prop_mean']:+.1f} kg"
            else:
                d_prop = "-"
            lines.append(
                f"{jobs_data[jid]['domain']:<20} {jid:<18} "
                f"{d_spec:>+10d} {d_m90:>+10d} {d_cat:>+6d} {d_prop:>11}"
            )

    return "\n".join(lines) + "\n", (0 if hygiene_ok else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit DM100-3D omni-diag Kaggle outputs.")
    parser.add_argument(
        "--dir", type=Path, required=True, help="Directory containing w0..w3 outputs"
    )
    parser.add_argument("--expected-sha", default=None, help="Expected git SHA prefix or full SHA")
    parser.add_argument(
        "--baseline", type=Path, default=None, help="Optional baseline omni-diag dir"
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save report text")
    args = parser.parse_args()

    report_txt, exit_code = render_report(
        args.dir,
        expected_sha=args.expected_sha,
        baseline_dir=args.baseline,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report_txt, encoding="utf-8")
    print(report_txt, end="", flush=True)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
