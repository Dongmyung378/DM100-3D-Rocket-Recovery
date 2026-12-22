"""Automated SpaceX-GO Operational Benchmark Auditor (`fast`, `full-diag`, `cert`).

Reads worker summaries and per-job `results_<job_id>.json` files from `<dir>/w*`
(or nested wave subdirectories `<dir>/wave_*/w*`), checks Hygiene Gates
(`git_head == expected_sha`, `cpp_full == True`, `cpp_warns == 0`, `n_errors == 0`),
prints a domain health table, global Pareto bottlenecks, worst-5 cases, and optional
baseline delta.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from audit_omni_diag import (  # noqa: E402
    CATASTROPHIC_OUTCOMES,
    _eval_case_metrics,
    _is_finite_num,
)

NON_M90_POS_PREFIXES = ("5_Catch", "6_Catch", "7_Catch", "8_Mars")


def _discover_worker_dirs(root: Path) -> list[Path]:
    summaries = sorted(root.rglob("omni_worker_*_summary.json"))
    return [p.parent for p in summaries]


def _load_run(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    worker_dirs = _discover_worker_dirs(root)
    summaries: list[dict[str, Any]] = []
    job_rows: list[dict[str, Any]] = []
    cases_by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for wd in worker_dirs:
        sfiles = sorted(wd.glob("omni_worker_*_summary.json"))
        if not sfiles:
            continue
        sm = json.loads(sfiles[0].read_text(encoding="utf-8"))
        summaries.append(sm)
        for j in sm.get("jobs") or []:
            jid = str(j["job_id"])
            domain = str(j.get("domain", jid))
            rpath = wd / f"results_{jid}.json"
            if not rpath.exists():
                continue
            data = json.loads(rpath.read_text(encoding="utf-8"))
            rows = data.get("results") or data.get("cases") or []
            parsed_rows: list[dict[str, Any]] = []
            for rec in rows:
                ev = _eval_case_metrics(rec, domain)
                # Normalize skip_pos_m90 for SpaceX-GO catch domains
                if domain.startswith(NON_M90_POS_PREFIXES):
                    margins_raw = rec.get("criteria_margins") or {}
                    margins = {
                        str(k): float(v) for k, v in margins_raw.items() if _is_finite_num(v)
                    }
                    ev["m90_violations"] = [k for k, v in margins.items() if v < 0.10]
                    ev["m90_pass"] = bool(ev["passed"]) and (len(ev["m90_violations"]) == 0)
                ev["job_id"] = jid
                ev["domain"] = domain
                parsed_rows.append(ev)
                cases_by_domain[domain].append(ev)
            job_rows.append(
                {
                    "job_id": jid,
                    "domain": domain,
                    "expected_n": int(j.get("expected_n", len(parsed_rows))),
                    "rows": parsed_rows,
                }
            )
    return summaries, job_rows, dict(cases_by_domain)


def _fmt_pct(num: int, den: int) -> str:
    return f"{(100.0 * num / den):5.1f}%" if den > 0 else "  n/a "


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    spec_ok = sum(1 for r in rows if r["passed"])
    m90_ok = sum(1 for r in rows if r["m90_pass"])
    cat = sum(1 for r in rows if r["catastrophic"])
    fp = sum(1 for r in rows if r["fdir_fp"])
    props = [
        float(r["prop"] if r.get("prop") is not None else r["prop_kg"])
        for r in rows
        if (r.get("prop") is not None or r.get("prop_kg") is not None)
    ]
    prop_mean = sum(props) / len(props) if props else float("nan")
    prop_min = min(props) if props else float("nan")
    worst_row = None
    for r in rows:
        wm = r.get("worst_margin")
        if _is_finite_num(wm):
            if worst_row is None or float(wm) < float(worst_row["worst_margin"]):
                worst_row = r
    fail_cnt: Counter[str] = Counter()
    for r in rows:
        for c in r.get("failed_criteria") or []:
            fail_cnt[str(c)] += 1
    top_fail = ", ".join(f"{k}:{v}" for k, v in fail_cnt.most_common(3)) if fail_cnt else "-"
    wc_str = (
        f"{worst_row['worst_crit']} ({float(worst_row['worst_margin']):+.3f})"
        if worst_row is not None
        else "n/a"
    )
    return {
        "n": n,
        "spec": spec_ok,
        "m90": m90_ok,
        "cat": cat,
        "fp": fp,
        "prop_mean": prop_mean,
        "prop_min": prop_min,
        "wc_str": wc_str,
        "top_fail": top_fail,
    }


def build_report(
    run_dir: Path,
    *,
    expected_sha: str | None = None,
    baseline_dir: Path | None = None,
) -> tuple[str, bool]:
    summaries, _job_rows, cases_by_domain = _load_run(run_dir)
    if not summaries:
        return f"ERROR: No omni_worker_*_summary.json found under {run_dir}", False

    shas = sorted({str(s.get("git_head", "")) for s in summaries})
    cpp_full_all = all(bool(s.get("cpp_full", False)) for s in summaries)
    cpp_warns = sum(int(s.get("cpp_warns", 0)) for s in summaries)
    n_errors = sum(int(s.get("n_errors", 0)) for s in summaries)
    max_wall = max(float(s.get("total_elapsed_s", 0.0)) for s in summaries)
    all_rows = [r for rs in cases_by_domain.values() for r in rs]
    total_n = len(all_rows)
    sha_ok = (len(shas) == 1) and (
        expected_sha is None or shas[0].startswith(expected_sha) or expected_sha.startswith(shas[0])
    )
    hygiene_ok = sha_ok and cpp_full_all and cpp_warns == 0 and n_errors == 0 and total_n > 0

    lines: list[str] = []
    lines.append("=" * 116)
    lines.append("DM100-3D SPACEX-GO OPERATIONAL BENCHMARK REPORT")
    lines.append("=" * 116)
    lines.append(f"Run Dir      : {run_dir}")
    lines.append(f"Git SHA      : {', '.join(shas)}")
    lines.append(f"Workers      : {len(summaries)} | cpp_full={cpp_full_all} | cpp_warns={cpp_warns} | n_errors={n_errors}")
    lines.append(f"Flights      : {total_n}")
    lines.append(f"Max Wall Time: {max_wall:.1f}s ({max_wall / 60.0:.2f} min)")
    lines.append(f"Hygiene Gate : {'PASS' if hygiene_ok else 'FAIL'}")
    lines.append("")
    lines.append(
        f"{'Domain':24s} {'N':>5s} {'Spec Pass':>15s} {'M90 Pass':>15s} {'Cat':>4s} {'FP':>3s} {'PropMean':>8s} {'PropMin':>8s} {'WorstCrit (minM)':28s} TopFail"
    )
    lines.append("-" * 140)

    for dom in sorted(cases_by_domain):
        st = _summarize_group(cases_by_domain[dom])
        pm = f"{st['prop_mean']:8.1f}" if math.isfinite(st["prop_mean"]) else "     n/a"
        pn = f"{st['prop_min']:8.1f}" if math.isfinite(st["prop_min"]) else "     n/a"
        lines.append(
            f"{dom:24s} {st['n']:5d} "
            f"{st['spec']:4d}/{st['n']:<4d}({_fmt_pct(st['spec'], st['n'])}) "
            f"{st['m90']:4d}/{st['n']:<4d}({_fmt_pct(st['m90'], st['n'])}) "
            f"{st['cat']:4d} {st['fp']:3d} {pm} {pn} {st['wc_str']:28s} {st['top_fail']}"
        )

    tot = _summarize_group(all_rows)
    lines.append("-" * 140)
    lines.append(
        f"{'TOTAL':24s} {tot['n']:5d} "
        f"{tot['spec']:4d}/{tot['n']:<4d}({_fmt_pct(tot['spec'], tot['n'])}) "
        f"{tot['m90']:4d}/{tot['n']:<4d}({_fmt_pct(tot['m90'], tot['n'])}) "
        f"{tot['cat']:4d} {tot['fp']:3d}"
    )

    # Pareto bottlenecks
    spec_cnt: Counter[tuple[str, str]] = Counter()
    m90_cnt: Counter[tuple[str, str]] = Counter()
    for r in all_rows:
        for c in r.get("failed_criteria") or []:
            spec_cnt[(r["domain"], str(c))] += 1
        for c in r.get("m90_violations") or []:
            m90_cnt[(r["domain"], str(c))] += 1

    lines.append("")
    lines.append("=== GLOBAL PARETO BOTTLENECKS: SPEC FAILURES (Domain, Criterion) ===")
    if spec_cnt:
        tot_sf = sum(spec_cnt.values())
        cum = 0
        for (dom, crit), cnt in spec_cnt.most_common(15):
            cum += cnt
            lines.append(f"  {cnt:4d} ({100.0 * cnt / tot_sf:5.1f}%, cum {100.0 * cum / tot_sf:5.1f}%)  {dom:24s} {crit}")
    else:
        lines.append("  None (100% Spec Pass!)")

    lines.append("")
    lines.append("=== GLOBAL PARETO BOTTLENECKS: M90 MARGIN < 0.10 (Domain, Criterion) ===")
    if m90_cnt:
        tot_m = sum(m90_cnt.values())
        cum = 0
        for (dom, crit), cnt in m90_cnt.most_common(15):
            cum += cnt
            lines.append(f"  {cnt:4d} ({100.0 * cnt / tot_m:5.1f}%, cum {100.0 * cum / tot_m:5.1f}%)  {dom:24s} {crit}")
    else:
        lines.append("  None (100% M90 Pass!)")

    # Worst-5 cases per non-perfect domain
    lines.append("")
    lines.append("=== WORST CASES PER DOMAIN (Spec fail or M90 < 0.10) ===")
    for dom in sorted(cases_by_domain):
        bad = [r for r in cases_by_domain[dom] if (not r["passed"]) or (not r["m90_pass"])]
        if not bad:
            continue
        bad.sort(key=lambda r: float(r["worst_margin"]) if _is_finite_num(r.get("worst_margin")) else -99.0)
        st = _summarize_group(cases_by_domain[dom])
        lines.append(f"\n[{dom}] Spec={st['spec']}/{st['n']} M90={st['m90']}/{st['n']} Cat={st['cat']}")
        for r in bad[:5]:
            fc = ",".join(r.get("failed_criteria") or []) or "-"
            wm = float(r["worst_margin"]) if _is_finite_num(r.get("worst_margin")) else float("nan")
            nm = r.get("scenario") or r.get("name") or r.get("scenario_id") or "?"
            lines.append(
                f"  {str(nm):28s} out={str(r.get('outcome', '?')):18s} "
                f"w={r.get('worst_crit', '?')}:{wm:+.3f} fc=[{fc}]"
            )

    if baseline_dir is not None:
        _, _, base_by_dom = _load_run(baseline_dir)
        lines.append("")
        lines.append("=" * 116)
        lines.append(f"DELTA VS BASELINE: {baseline_dir}")
        lines.append("=" * 116)
        lines.append(f"{'Domain':24s} {'dSpec':>8s} {'dM90':>8s} {'dCat':>6s} {'dPropMean':>11s}")
        lines.append("-" * 64)
        for dom in sorted(set(cases_by_domain) | set(base_by_dom)):
            if dom not in cases_by_domain or dom not in base_by_dom:
                continue
            sc = _summarize_group(cases_by_domain[dom])
            sb = _summarize_group(base_by_dom[dom])
            dp = (
                f"{(sc['prop_mean'] - sb['prop_mean']):+8.1f} kg"
                if (math.isfinite(sc["prop_mean"]) and math.isfinite(sb["prop_mean"]))
                else "       n/a"
            )
            lines.append(
                f"{dom:24s} {sc['spec'] - sb['spec']:+8d} {sc['m90'] - sb['m90']:+8d} {sc['cat'] - sb['cat']:+6d} {dp:>11s}"
            )

    return "\n".join(lines) + "\n", hygiene_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit DM100-3D SpaceX-GO benchmark outputs.")
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--expected-sha", default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report, ok = build_report(
        args.dir,
        expected_sha=args.expected_sha,
        baseline_dir=args.baseline,
    )
    print(report, end="")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
