"""DM100-R Spec v2.1 (Zero-Relaxation) Per-Stratum Clopper-Pearson & Gate 1-6 Auditor.

Reads one or more Kaggle worker output directories (e.g., 3 unseen blind seeds 175k/185k/195k +
OOD-v12-Blind-320) and evaluates every flight under `dm100_3d.spec_v21.evaluate_spec_v21_case`:
  - Zero relaxations on all 29 v11.0 criteria
  - N1 zero FDIR FP (sensor + fin_jam + engine_out)
  - N2 zero false_wave_off
  - N3 S0-Ascent-EO two-tier evaluation (Tier 1 orbit/safety + Tier 2 independent MECO oracle)
  - N4 Gate 6 real-time FSW timing (50 Hz step & 200 Hz inner loop mean/p99/max)
  - Exact per-stratum one-sided 95% Clopper-Pearson LCBs (no heterogeneous mixing errors)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dm100_3d.spec_v21 import clopper_pearson_lcb_95, evaluate_spec_v21_case  # noqa: E402


def _discover_worker_dirs(roots: list[Path]) -> list[Path]:
    out: list[Path] = []
    for root in roots:
        for sf in sorted(root.rglob("omni_worker_*_summary.json")):
            out.append(sf.parent)
    return out


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and math.isfinite(float(val))


def load_spec_v21_records(roots: list[Path]) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    summaries: list[dict[str, Any]] = []
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for wd in _discover_worker_dirs(roots):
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
            for rec in rows:
                ev = evaluate_spec_v21_case(rec)
                margins_raw = rec.get("criteria_margins") or {}
                margins = {str(k): float(v) for k, v in margins_raw.items() if _is_finite(v)}
                m90_viols = [k for k, v in margins.items() if v < 0.10]
                m90_ok = ev["spec_v21_passed"] and (len(m90_viols) == 0)
                by_domain[domain].append(
                    {
                        "scenario": str(rec.get("scenario", "?")),
                        "outcome": str(rec.get("outcome", "?")),
                        "passed": ev["spec_v21_passed"],
                        "base_passed": bool(rec.get("requirements_passed", False)),
                        "m90_pass": m90_ok,
                        "catastrophic": ev["catastrophic"],
                        "sensor_fp": ev["sensor_fp"],
                        "fin_jam_fp": ev["fin_jam_fp"],
                        "eo_fp": ev["eo_fp"],
                        "any_fp": ev["any_fdir_fp"],
                        "false_wave_off": ev["false_wave_off"],
                        "is_aeo": ev["is_ascent_eo_oracle"],
                        "aeo_t1": ev["ascent_eo_tier1_ok"],
                        "aeo_t2": ev["ascent_eo_tier2_ok"],
                        "oracle": ev["meco_oracle"],
                        "failed_criteria": list(rec.get("failed_criteria") or []) + ev["extra_failures"],
                        "step_mean_ms": ev["step_mean_ms"],
                        "step_p99_ms": ev["step_p99_ms"],
                        "inner_mean_ms": ev["inner_mean_ms"],
                        "inner_p99_ms": ev["inner_p99_ms"],
                    }
                )
    return summaries, dict(by_domain)


def format_report(roots: list[Path], expected_sha: str | None = None) -> tuple[str, bool]:
    summaries, by_domain = load_spec_v21_records(roots)
    if not summaries:
        return "ERROR: No worker summaries found.\n", False

    shas = sorted({str(s.get("git_head", "")) for s in summaries})
    cpp_full = all(bool(s.get("cpp_full", False)) for s in summaries)
    cpp_warns = sum(int(s.get("cpp_warns", 0)) for s in summaries)
    n_errors = sum(int(s.get("n_errors", 0)) for s in summaries)
    all_rows = [r for rs in by_domain.values() for r in rs]
    sha_ok = len(shas) == 1 and (
        expected_sha is None or shas[0].startswith(expected_sha) or expected_sha.startswith(shas[0])
    )
    hygiene = sha_ok and cpp_full and cpp_warns == 0 and n_errors == 0 and len(all_rows) > 0

    lines: list[str] = []
    lines.append("=" * 132)
    lines.append("DM100-R SPEC v2.1 (ZERO-RELAXATION) PER-STRATUM CLOPPER-PEARSON AUDIT")
    lines.append("=" * 132)
    lines.append(f"Git SHA      : {', '.join(shas)}")
    lines.append(f"Workers      : {len(summaries)} | cpp_full={cpp_full} | cpp_warns={cpp_warns} | n_errors={n_errors} | Hygiene={'PASS' if hygiene else 'FAIL'}")
    lines.append(f"Total Flights: {len(all_rows)}")
    lines.append("")
    lines.append(
        f"{'Stratum/Domain':28s} {'N':>6s} {'Spec v2.1':>17s} {'95% LCB':>9s} {'M90':>17s} {'Cat':>4s} {'FP(S/F/E)':>10s} {'FWO':>4s} {'Step(m/p99)':>13s} TopFail"
    )
    lines.append("-" * 132)

    for dom in sorted(by_domain):
        rs = by_domain[dom]
        n = len(rs)
        sp = sum(1 for r in rs if r["passed"])
        m90 = sum(1 for r in rs if r["m90_pass"])
        cat = sum(1 for r in rs if r["catastrophic"])
        sfp = sum(1 for r in rs if r["sensor_fp"])
        ffp = sum(1 for r in rs if r["fin_jam_fp"])
        efp = sum(1 for r in rs if r["eo_fp"])
        fwo = sum(1 for r in rs if r["false_wave_off"])
        lcb = clopper_pearson_lcb_95(sp, n) * 100.0
        st_m = [r["step_mean_ms"] for r in rs if r["step_mean_ms"] is not None]
        st_p = [r["step_p99_ms"] for r in rs if r["step_p99_ms"] is not None]
        t_str = f"{(sum(st_m)/len(st_m)):.2f}/{max(st_p):.2f}" if (st_m and st_p) else "n/a"
        fc: Counter[str] = Counter()
        for r in rs:
            if not r["passed"]:
                for c in r["failed_criteria"]:
                    fc[c] += 1
        top = ", ".join(f"{k}:{v}" for k, v in fc.most_common(3)) if fc else "-"
        lines.append(
            f"{dom:28s} {n:6d} {sp:5d}/{n:<5d}({100.0*sp/n:6.2f}%) {lcb:8.4f}% "
            f"{m90:5d}/{n:<5d}({100.0*m90/n:6.2f}%) {cat:4d} {sfp:2d}/{ffp:2d}/{efp:2d}   {fwo:4d} {t_str:>13s} {top}"
        )

    # Gate 6 Timing Summary
    step_means = [r["step_mean_ms"] for r in all_rows if r["step_mean_ms"] is not None]
    step_p99s = [r["step_p99_ms"] for r in all_rows if r["step_p99_ms"] is not None]
    in_means = [r["inner_mean_ms"] for r in all_rows if r["inner_mean_ms"] is not None]
    in_p99s = [r["inner_p99_ms"] for r in all_rows if r["inner_p99_ms"] is not None]
    if step_means:
        lines.append("")
        lines.append("=== GATE 6 REAL-TIME FSW TIMING ===")
        lines.append(
            f"  50 Hz step()  : mean={sum(step_means)/len(step_means):.4f} ms (<1.0), "
            f"max_flight_p99={max(step_p99s):.4f} ms (<2.0)"
        )
        if in_means:
            lines.append(
                f"  200 Hz inner(): mean={sum(in_means)/len(in_means):.4f} ms (<0.20), "
                f"max_flight_p99={max(in_p99s):.4f} ms (<0.50)"
            )

    # Ascent-EO Tier 1 / Tier 2 Oracle Breakdown
    aeo_rows = [r for r in all_rows if r["is_aeo"]]
    if aeo_rows:
        t1 = sum(1 for r in aeo_rows if r["aeo_t1"])
        t2 = sum(1 for r in aeo_rows if r["aeo_t2"])
        verdicts = Counter((r["oracle"] or {}).get("verdict", "?") for r in aeo_rows)
        lines.append("")
        lines.append("=== N3 S0-ASCENT-EO TWO-TIER ORACLE BREAKDOWN ===")
        lines.append(f"  N={len(aeo_rows)} | Tier 1 (Orbit+Safety)={t1}/{len(aeo_rows)} | Tier 2 (Oracle Landing/Abort)={t2}/{len(aeo_rows)} | Verdicts={dict(verdicts)}")

    # Worst failed cases list
    bad = [r for r in all_rows if not r["passed"]]
    lines.append("")
    lines.append(f"=== ALL SPEC v2.1 FAILURES ({len(bad)}) ===")
    for r in bad[:40]:
        lines.append(
            f"  {r['scenario']:30s} out={r['outcome']:18s} cat={int(r['catastrophic'])} "
            f"fp={int(r['any_fp'])} fwo={int(r['false_wave_off'])} fc={r['failed_criteria']}"
        )

    return "\n".join(lines) + "\n", hygiene


def main() -> None:
    ap = argparse.ArgumentParser(description="DM100-R Spec v2.1 per-stratum LCB auditor")
    ap.add_argument("dirs", nargs="+", type=Path, help="One or more worker output directories")
    ap.add_argument("--expected-sha", default=None)
    args = ap.parse_args()
    txt, ok = format_report(args.dirs, expected_sha=args.expected_sha)
    print(txt, end="")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
