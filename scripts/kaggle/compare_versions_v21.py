"""DM100-R Spec v2.1 Automated Falsification, Paired McNemar & Tail-Margin Auditor.

Prevents overclaiming and silent regressions by enforcing four automated checks before any
certification claim is written:
  1. Single-SHA & build-hygiene provenance check (fails loudly if SHAs are mixed or warns/errs > 0).
  2. Statistical significance test:
       - --mode paired      : Exact two-sided binomial McNemar test on 1-to-1 matched scenarios
                              (reports both_pass, both_fail, regressions, fixes, and lists every flip).
       - --mode independent : Two-proportion z-test (automatically flags p >= 0.05 as NOT_SIGNIFICANT).
  3. All-criteria continuous safety-margin tail regression detector (min, p0.1%, p1%, p5%, <0, <0.10).
     Automatically flags [TAIL-REGRESSION] even when binary pass counts look flat.
  4. Gate boundary sensitivity (+1 fail flip check & Poisson re-roll fail probability) + upstream
     phase-lag diagnostic (vb_handoff_tilt_deg >= 7 deg entry frequency vs conditional fail rate).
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


def _is_fin(val: Any) -> bool:
    return isinstance(val, (int, float)) and math.isfinite(float(val))


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - idx) + s[hi] * (idx - lo)


def _seed_bucket(wave: str, job_id: str) -> str:
    jl = job_id.lower()
    wl = wave.lower()
    if jl.startswith("ood") or wl.startswith("ood"):
        # Preserve seed-specific OOD bucket when multi-seed OOD is run (e.g. ood555_, ood565_)
        if jl.startswith("ood") and len(jl) > 6 and jl[3:6].isdigit() and jl[6] == "_":
            return f"OOD{jl[3:6]}"
        return "OOD"
    # Legacy 3-seed certification naming (keep --seed-filter Seed1/Seed2/Seed3 working on 405k-525k!)
    for prefix, label in (("s505_", "Seed1"), ("s405_", "Seed1"), ("s605_", "Seed1"), ("s1", "Seed1"),
                          ("s515_", "Seed2"), ("s415_", "Seed2"), ("s615_", "Seed2"), ("s2", "Seed2"),
                          ("s525_", "Seed3"), ("s425_", "Seed3"), ("s625_", "Seed3"), ("s3", "Seed3")):
        if jl.startswith(prefix) or wl.startswith(prefix):
            return label
    # General numeric seed prefix for new holdout pairs (e.g. s545_, s555_, s565_)
    if jl.startswith("s") and len(jl) > 4:
        rest = jl[1:]
        num = ""
        for ch in rest:
            if ch.isdigit():
                num += ch
            else:
                break
        if len(num) >= 3 and rest[len(num):len(num) + 1] == "_":
            return f"S{num}"
    return "All"


LANDING_CRITERIA: frozenset[str] = frozenset(
    {
        "touchdown",
        "engine_off_standing",
        "v82_landing_burn_time",
        "v82_zero_hover",
        "v82_zero_crawl",
        "v82_zero_climb",
        "v82_touchdown_vz",
        "contact_load_g",
        "leg_force",
        "leg_stroke",
        "structural_tip",
    }
)
NON_LANDING_CRITERIA: frozenset[str] = frozenset(
    {
        "fts_corridor",
        "ascent_high_q_alpha",
        "ascent_q_alpha",
        "ascent_axial_g",
        "roll_stability",
        "angular_acceleration",
        "angular_rate",
        "dynamic_pressure",
        "flight_load_g",
        "tower_clearance",
        "entry_heat_flux",
        "fin_hinge",
        "gimbal",
        "pogo_stability",
        "fault_transient_accel",
    }
)


def is_landing_any_fail(row: dict[str, Any]) -> bool:
    """Return True if any landing-phase criterion failed (including mixed ascent+landing)."""
    fcs = set(row.get("fc") or [])
    if not fcs:
        return row.get("outcome") != "landed"
    return bool(fcs & LANDING_CRITERIA)


def is_pure_landing_fail(row: dict[str, Any]) -> bool:
    """Return True strictly when landing criteria failed with ZERO ascent/transient failures."""
    fcs = set(row.get("fc") or [])
    if not fcs:
        return row.get("outcome") != "landed"
    return bool(fcs & LANDING_CRITERIA) and not bool(fcs & NON_LANDING_CRITERIA)


def exact_mcnemar_p(b_pass_c_fail: int, b_fail_c_pass: int) -> float:
    """Exact two-sided binomial McNemar p-value without external dependencies."""
    n = b_pass_c_fail + b_fail_c_pass
    if n == 0:
        return 1.0
    k = min(b_pass_c_fail, b_fail_c_pass)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def two_prop_z_p(fail1: int, n1: int, fail2: int, n2: int) -> tuple[float, float]:
    if n1 <= 0 or n2 <= 0:
        return 0.0, 1.0
    p_pool = (fail1 + fail2) / (n1 + n2)
    if p_pool <= 0.0 or p_pool >= 1.0:
        return 0.0, 1.0
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    z = ((fail1 / n1) - (fail2 / n2)) / se if se > 0.0 else 0.0
    pv = math.erfc(abs(z) / math.sqrt(2.0))
    return z, pv


def poisson_ge(k_min: int, lam: float) -> float:
    if lam <= 0.0:
        return 0.0 if k_min > 0 else 1.0
    le = sum(math.exp(-lam) * (lam ** k) / math.factorial(k) for k in range(0, k_min))
    return max(0.0, min(1.0, 1.0 - le))


def load_run(roots: list[Path], seed_filter: str = "ALL") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    shas: set[str] = set()
    cpp_full = True
    warns = 0
    errs = 0
    workers = 0
    rows: list[dict[str, Any]] = []
    sf_upper = seed_filter.upper()

    for root in roots:
        for sf in sorted(root.rglob("omni_worker_*_summary.json")):
            wd = sf.parent
            rel = wd.relative_to(root).parts
            wave = rel[0] if rel else wd.name
            sm = json.loads(sf.read_text(encoding="utf-8"))
            workers += 1
            sha = str(sm.get("git_head") or sm.get("repo_ref") or "UNKNOWN")
            shas.add(sha)
            cpp_full = cpp_full and bool(sm.get("cpp_full", False))
            warns += int(sm.get("cpp_warns", 0))
            errs += int(sm.get("n_errors", 0))

            for j in sm.get("jobs") or []:
                jid = str(j["job_id"])
                domain = str(j.get("domain", jid))
                sb = _seed_bucket(wave, jid)
                if sf_upper != "ALL" and sb.upper() != sf_upper:
                    continue
                rpath = wd / f"results_{jid}.json"
                if not rpath.exists():
                    continue
                data = json.loads(rpath.read_text(encoding="utf-8"))
                for rec in (data.get("results") or data.get("cases") or []):
                    ev = evaluate_spec_v21_case(rec)
                    m_raw = rec.get("criteria_margins") or {}
                    margins = {str(k): float(v) for k, v in m_raw.items() if _is_fin(v)}
                    m90 = ev["spec_v21_passed"] and all(v >= 0.10 for v in margins.values())
                    diag = rec.get("v90_flight_diag") or {}
                    vbt = diag.get("vb_handoff_tilt_deg")
                    tm = rec.get("fsw_timing_metrics") or {}
                    rows.append(
                        {
                            "seed": sb,
                            "domain": domain,
                            "job_id": jid,
                            "scenario": str(rec.get("scenario", "?")),
                            "outcome": str(rec.get("outcome", "?")),
                            "passed": bool(ev["spec_v21_passed"]),
                            "m90": bool(m90),
                            "cat": bool(ev["catastrophic"]),
                            "sensor_fp": bool(ev.get("sensor_fp", False)),
                            "fin_jam_fp": bool(ev.get("fin_jam_fp", False)),
                            "eo_fp": bool(ev.get("eo_fp", False)),
                            "any_fp": bool(ev["any_fdir_fp"]),
                            "fwo": bool(ev["false_wave_off"]),
                            "fc": list(rec.get("failed_criteria") or []) + list(ev["extra_failures"] or []),
                            "margins": margins,
                            "pos": rec.get("position_error_m"),
                            "tilt": rec.get("tilt_deg"),
                            "vh": rec.get("horizontal_foot_speed_m_s"),
                            "cr": rec.get("contact_rate_deg_s"),
                            "roll": rec.get("peak_roll_deg"),
                            "vbt": float(vbt) if _is_fin(vbt) else None,
                            "step_mean_ms": float(tm["step_mean_ms"]) if _is_fin(tm.get("step_mean_ms")) else None,
                            "step_p99_ms": float(tm["step_p99_ms"]) if _is_fin(tm.get("step_p99_ms")) else None,
                            "step_max_ms": float(tm["step_max_ms"]) if _is_fin(tm.get("step_max_ms")) else None,
                            "inner_mean_ms": float(tm["inner_mean_ms"]) if _is_fin(tm.get("inner_mean_ms")) else None,
                            "inner_p99_ms": float(tm["inner_p99_ms"]) if _is_fin(tm.get("inner_p99_ms")) else None,
                        }
                    )

    step_means = [r["step_mean_ms"] for r in rows if r["step_mean_ms"] is not None]
    step_p99s = [r["step_p99_ms"] for r in rows if r["step_p99_ms"] is not None]
    step_maxs = [r["step_max_ms"] for r in rows if r["step_max_ms"] is not None]
    step_gt10 = sum(1 for x in step_maxs if x > 10.0)
    step_gt50_cfs = sum(1 for x in step_maxs if x > 50.0)
    step_gt20_non_cfs = sum(1 for x in step_maxs if 20.0 < x <= 50.0)
    step_non_cfs_vals = [x for x in step_maxs if x <= 50.0]
    step_non_cfs_denom = len(step_non_cfs_vals)
    inner_means = [r["inner_mean_ms"] for r in rows if r["inner_mean_ms"] is not None]
    inner_p99s = [r["inner_p99_ms"] for r in rows if r["inner_p99_ms"] is not None]
    meta = {
        "workers": workers,
        "shas": sorted(shas),
        "single_sha": len(shas) == 1,
        "cpp_full": cpp_full,
        "cpp_warns": warns,
        "n_errors": errs,
        "n_flights": len(rows),
        "fp_s": sum(1 for r in rows if r["sensor_fp"]),
        "fp_f": sum(1 for r in rows if r["fin_jam_fp"]),
        "fp_e": sum(1 for r in rows if r["eo_fp"]),
        "fwo": sum(1 for r in rows if r["fwo"]),
        "cat": sum(1 for r in rows if r["cat"]),
        "non_landed": sum(1 for r in rows if r["outcome"] != "landed"),
        "cat_cases": [(r["domain"], r["scenario"], r["outcome"]) for r in rows if r["cat"]],
        "step_n": len(step_maxs),
        "step_mean_ms": (sum(step_means) / len(step_means)) if step_means else None,
        "step_max_p99_ms": max(step_p99s) if step_p99s else None,
        "step_p99_gt2": sum(1 for x in step_p99s if x > 2.0),
        "step_med_max_ms": _pct(step_maxs, 50.0) if step_maxs else None,
        "step_p95_max_ms": _pct(step_maxs, 95.0) if step_maxs else None,
        "step_p99_max_ms": _pct(step_maxs, 99.0) if step_maxs else None,
        "step_gt10": step_gt10,
        "step_gt20_non_cfs": step_gt20_non_cfs,
        "step_gt50_cfs": step_gt50_cfs,
        "step_non_cfs_denom": step_non_cfs_denom,
        "step_non_cfs_gt20_rate": (step_gt20_non_cfs / step_non_cfs_denom) if step_non_cfs_denom > 0 else 0.0,
        "step_non_cfs_worst_ms": max(step_non_cfs_vals) if step_non_cfs_vals else None,
        "step_worst_ms": max(step_maxs) if step_maxs else None,
        "inner_mean_ms": (sum(inner_means) / len(inner_means)) if inner_means else None,
        "inner_max_p99_ms": max(inner_p99s) if inner_p99s else None,
    }
    return meta, rows


def _fmt_case(r: dict[str, Any]) -> str:
    fv = lambda k: f"{float(r[k]):.2f}" if _is_fin(r.get(k)) else "n/a"
    return (
        f"out={r['outcome']} pos={fv('pos')} tl={fv('tilt')} vh={fv('vh')} "
        f"cr={fv('cr')} roll={fv('roll')} fc={r['fc']}"
    )


def build_report(
    base_name: str,
    base_meta: dict[str, Any],
    base_rows: list[dict[str, Any]],
    cand_name: str,
    cand_meta: dict[str, Any],
    cand_rows: list[dict[str, Any]],
    mode: str,
    max_flips: int = 25,
) -> str:
    lines: list[str] = []
    lines.append("=" * 124)
    lines.append(f"DM100-R SPEC v2.1 AUTOMATED FALSIFICATION AUDIT ({mode.upper()}): {base_name} vs {cand_name}")
    lines.append("=" * 124)

    # 1. Provenance, Hygiene, Timing & Workspace LOC
    for lbl, m in ((base_name, base_meta), (cand_name, cand_meta)):
        hyg = (
            m["single_sha"] and m["cpp_full"] and m["cpp_warns"] == 0 and m["n_errors"] == 0
            and m["n_flights"] > 0 and m["cat"] == 0 and m["fp_s"] == 0 and m["fp_f"] == 0 and m["fp_e"] == 0 and m["fwo"] == 0
        )
        t_str = ""
        if m.get("step_mean_ms") is not None:
            t_str = (
                f" | 50Hz={m['step_mean_ms']:.4f}ms(p99max={m['step_max_p99_ms']:.3f}ms,>2ms={m['step_p99_gt2']},worst={m['step_worst_ms']:.1f}ms)"
                f" 200Hz={m['inner_mean_ms']:.5f}ms(p99max={m['inner_max_p99_ms']:.4f}ms)"
            )
        lines.append(
            f"  [{lbl:12s}] N={m['n_flights']:6d} | workers={m['workers']:2d} | single_sha={m['single_sha']} "
            f"| shas={[s[:8] for s in m['shas']]} | warns={m['cpp_warns']} | errs={m['n_errors']} "
            f"| Cat={m['cat']} NonLand={m['non_landed']} FP={m['fp_s']}/{m['fp_f']}/{m['fp_e']} FWO={m['fwo']} | HYGIENE={'PASS' if hyg else 'FAIL'}{t_str}"
        )
        if m.get("step_med_max_ms") is not None:
            rtos_ok = (
                m["step_p99_gt2"] == 0
                and m["step_med_max_ms"] <= 8.0
                and m["step_p99_max_ms"] <= 18.0
                and m["step_non_cfs_gt20_rate"] <= 0.002
            )
            gt10_pct = 100.0 * m["step_gt10"] / max(m["step_n"], 1)
            nc_worst = f"{m['step_non_cfs_worst_ms']:.2f}ms" if m.get("step_non_cfs_worst_ms") is not None else "n/a"
            lines.append(
                f"    [50Hz-RTOS] med_max={m['step_med_max_ms']:.3f}ms(<=8.0) | p95_max={m['step_p95_max_ms']:.3f}ms "
                f"| p99_max={m['step_p99_max_ms']:.3f}ms(<=18.0) | >10ms={m['step_gt10']}({gt10_pct:.2f}%) "
                f"| non-CFS(20..50ms)={m['step_gt20_non_cfs']}/{m['step_non_cfs_denom']}(rate={m['step_non_cfs_gt20_rate']:.6f},<=0.002,max={nc_worst}) "
                f"| CFS(>50ms)={m['step_gt50_cfs']} | p99>2ms={m['step_p99_gt2']}(==0) | RTOS={'PASS' if rtos_ok else 'FAIL'}"
            )
        if not m["single_sha"]:
            lines.append(f"    [PROVENANCE-ALERT] Multiple SHAs detected in {lbl}: {m['shas']}")
        if m["cat"] > 0:
            lines.append(f"    [CATASTROPHIC-ALERT] {lbl} has Cat={m['cat']}: {m['cat_cases'][:15]}")

    v12_dir = REPO_ROOT / "cpp" / "include" / "dm100" / "fsw" / "v12_clean"
    if v12_dir.exists():
        hdrs = sorted(v12_dir.glob("*.hpp"))
        phys_list = [len(p.read_text(encoding="utf-8").splitlines()) for p in hdrs]
        nb_list = [sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()) for p in hdrs]
        code_list = [sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("//")) for p in hdrs]
        max_f = max(phys_list) if phys_list else 0
        lines.append(
            f"  [LOCAL WORKTREE LOC - NOT EVALUATED SHA] v12_clean ({len(hdrs)} headers): phys={sum(phys_list)} (max_file={max_f}) "
            f"| nonblank={sum(nb_list)} | code={sum(code_list)} | phys<=3000={'PASS' if sum(phys_list) <= 3000 else 'FAIL'} "
            f"| max_file<=680={'PASS' if max_f <= 680 else 'FAIL'}"
        )

    # Gate 1 Fixed Corners official spec_v21_metrics summary (when present in candidate)
    cor_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in cand_rows:
        if r["domain"].startswith("6_Corner"):
            cor_by_dom[r["domain"]].append(r)
    if cor_by_dom:
        tot_cn = sum(len(v) for v in cor_by_dom.values())
        tot_cp = sum(sum(1 for r in v if r["passed"]) for v in cor_by_dom.values())
        tot_cc = sum(sum(1 for r in v if r["cat"]) for v in cor_by_dom.values())
        lines.append(f"\n=== 0. GATE 1 FIXED CORNERS ({cand_name}, OFFICIAL spec_v21_metrics) ===")
        for dom in sorted(cor_by_dom):
            rs = cor_by_dom[dom]
            p_c = sum(1 for r in rs if r["passed"])
            c_c = sum(1 for r in rs if r["cat"])
            lines.append(f"  {dom:28s}: {p_c:3d}/{len(rs):3d} ({100.0*p_c/len(rs):6.2f}%) | Cat={c_c}")
        lines.append(f"  {'GATE_1_TOTAL':28s}: {tot_cp:3d}/{tot_cn:3d} ({100.0*tot_cp/tot_cn:6.2f}%) | Cat={tot_cc} -> {'PASS' if (tot_cp == tot_cn and tot_cc == 0) else 'FAIL'}")

    # 2. Stratum comparison
    b_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    c_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in base_rows:
        b_by_dom[r["domain"]].append(r)
    for r in cand_rows:
        c_by_dom[r["domain"]].append(r)
    shared_doms = sorted(set(b_by_dom) & set(c_by_dom))

    lines.append("")
    if mode == "paired":
        lines.append(f"=== 1. PAIRED EXACT McNEMAR COMPARISON ({len(shared_doms)} shared strata) ===")
        lines.append(
            f"{'Stratum':28s} {'N_pair':>7s} {'BaseFail':>8s} {'CandFail':>8s} {'Fixed':>6s} {'Regr':>6s} {'Net':>5s} {'McNemar_p':>10s} {'Verdict':>16s}"
        )
        lines.append("-" * 124)
        tot_n = tot_bf = tot_cf = tot_fix = tot_reg = 0
        all_regs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        all_fixes: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

        for dom in shared_doms:
            bm = {(r["seed"], r["scenario"]): r for r in b_by_dom[dom]}
            cm = {(r["seed"], r["scenario"]): r for r in c_by_dom[dom]}
            keys = sorted(set(bm) & set(cm))
            if not keys:
                continue
            bf = sum(1 for k in keys if not bm[k]["passed"])
            cf = sum(1 for k in keys if not cm[k]["passed"])
            fix = [k for k in keys if (not bm[k]["passed"]) and cm[k]["passed"]]
            reg = [k for k in keys if bm[k]["passed"] and (not cm[k]["passed"])]
            pv = exact_mcnemar_p(len(reg), len(fix))
            net = len(fix) - len(reg)
            verdict = (
                "SIG_IMPROVE" if (pv < 0.05 and net > 0)
                else ("SIG_REGRESS" if (pv < 0.05 and net < 0) else "NOT_SIGNIFICANT")
            )
            lines.append(
                f"{dom:28s} {len(keys):7d} {bf:8d} {cf:8d} {len(fix):6d} {len(reg):6d} {net:+5d} {pv:10.4f} {verdict:>16s}"
            )
            tot_n += len(keys); tot_bf += bf; tot_cf += cf; tot_fix += len(fix); tot_reg += len(reg)
            for k in reg:
                all_regs.append((dom, bm[k], cm[k]))
            for k in fix:
                all_fixes.append((dom, bm[k], cm[k]))

        tot_p = exact_mcnemar_p(tot_reg, tot_fix)
        tot_net = tot_fix - tot_reg
        tot_v = (
            "SIG_IMPROVE" if (tot_p < 0.05 and tot_net > 0)
            else ("SIG_REGRESS" if (tot_p < 0.05 and tot_net < 0) else "NOT_SIGNIFICANT")
        )
        lines.append("-" * 124)
        lines.append(
            f"{'PAIRED_TOTAL':28s} {tot_n:7d} {tot_bf:8d} {tot_cf:8d} {tot_fix:6d} {tot_reg:6d} {tot_net:+5d} {tot_p:10.4f} {tot_v:>16s}"
        )
        # In-Spec vs OOD and Pure-Landing vs Inclusive-Landing exact McNemar splits
        in_fix = sum(1 for d, _, _ in all_fixes if "ood" not in d.lower())
        in_reg = sum(1 for d, _, _ in all_regs if "ood" not in d.lower())
        in_n = sum(
            len(set((r["seed"], r["scenario"]) for r in b_by_dom[d]) & set((r["seed"], r["scenario"]) for r in c_by_dom[d]))
            for d in shared_doms if "ood" not in d.lower()
        )
        in_bf_c = in_cf_c = 0
        for d in shared_doms:
            if "ood" in d.lower():
                continue
            bm = {(r["seed"], r["scenario"]): r for r in b_by_dom[d]}
            cm = {(r["seed"], r["scenario"]): r for r in c_by_dom[d]}
            for k in set(bm) & set(cm):
                if not bm[k]["passed"]:
                    in_bf_c += 1
                if not cm[k]["passed"]:
                    in_cf_c += 1
        in_p = exact_mcnemar_p(in_reg, in_fix)
        in_net = in_fix - in_reg
        in_v = "SIG_IMPROVE" if (in_p < 0.05 and in_net > 0) else ("SIG_REGRESS" if (in_p < 0.05 and in_net < 0) else "NOT_SIGNIFICANT")
        lines.append(
            f"{'PAIRED_IN_SPEC':28s} {in_n:7d} {in_bf_c:8d} {in_cf_c:8d} {in_fix:6d} {in_reg:6d} {in_net:+5d} {in_p:10.4f} {in_v:>16s}"
        )
        pl_fix = sum(1 for _, br, _ in all_fixes if is_pure_landing_fail(br))
        pl_reg = sum(1 for _, _, cr in all_regs if is_pure_landing_fail(cr))
        pl_p = exact_mcnemar_p(pl_reg, pl_fix)
        pl_net = pl_fix - pl_reg
        pl_v = "SIG_IMPROVE" if (pl_p < 0.05 and pl_net > 0) else ("SIG_REGRESS" if (pl_p < 0.05 and pl_net < 0) else "NOT_SIGNIFICANT")
        lines.append(
            f"{'PAIRED_PURE_LANDING':28s} {tot_n:7d} {'-':>8s} {'-':>8s} {pl_fix:6d} {pl_reg:6d} {pl_net:+5d} {pl_p:10.4f} {pl_v:>16s}"
        )
        pli_fix = sum(1 for d, br, _ in all_fixes if ("ood" not in d.lower()) and is_pure_landing_fail(br))
        pli_reg = sum(1 for d, _, cr in all_regs if ("ood" not in d.lower()) and is_pure_landing_fail(cr))
        pli_p = exact_mcnemar_p(pli_reg, pli_fix)
        pli_net = pli_fix - pli_reg
        pli_v = "SIG_IMPROVE" if (pli_p < 0.05 and pli_net > 0) else ("SIG_REGRESS" if (pli_p < 0.05 and pli_net < 0) else "NOT_SIGNIFICANT")
        lines.append(
            f"{'PAIRED_INSPEC_PURE_LANDING':28s} {in_n:7d} {'-':>8s} {'-':>8s} {pli_fix:6d} {pli_reg:6d} {pli_net:+5d} {pli_p:10.4f} {pli_v:>16s}"
        )
        ld_fix = sum(1 for _, br, _ in all_fixes if is_landing_any_fail(br))
        ld_reg = sum(1 for _, _, cr in all_regs if is_landing_any_fail(cr))
        ld_p = exact_mcnemar_p(ld_reg, ld_fix)
        ld_net = ld_fix - ld_reg
        ld_v = "SIG_IMPROVE" if (ld_p < 0.05 and ld_net > 0) else ("SIG_REGRESS" if (ld_p < 0.05 and ld_net < 0) else "NOT_SIGNIFICANT")
        lines.append(
            f"{'PAIRED_LANDING_ANY':28s} {tot_n:7d} {'-':>8s} {'-':>8s} {ld_fix:6d} {ld_reg:6d} {ld_net:+5d} {ld_p:10.4f} {ld_v:>16s}"
        )

        lines.append(f"\n  Paired Regressions ({len(all_regs)} total, showing up to {max_flips}):")
        for dom, br, cr in all_regs[:max_flips]:
            lines.append(f"    [REGR] {dom:24s} {cr['scenario']:26s} | BASE: {_fmt_case(br)} || CAND: {_fmt_case(cr)}")
        lines.append(f"\n  Paired Fixes ({len(all_fixes)} total, showing up to {max_flips}):")
        for dom, br, cr in all_fixes[:max_flips]:
            lines.append(f"    [FIX ] {dom:24s} {cr['scenario']:26s} | BASE: {_fmt_case(br)} || CAND: {_fmt_case(cr)}")
    else:
        lines.append(f"=== 1. INDEPENDENT TWO-PROPORTION Z-TEST ({len(shared_doms)} shared strata) ===")
        lines.append(
            f"{'Stratum':28s} {'BaseFail/N':>14s} {'CandFail/N':>14s} {'Delta':>7s} {'z':>7s} {'p_2sided':>10s} {'Verdict':>16s}"
        )
        lines.append("-" * 124)
        for dom in shared_doms:
            bs, cs = b_by_dom[dom], c_by_dom[dom]
            bf = sum(1 for r in bs if not r["passed"])
            cf = sum(1 for r in cs if not r["passed"])
            z, pv = two_prop_z_p(bf, len(bs), cf, len(cs))
            verdict = "SIG_IMPROVE" if (pv < 0.05 and z > 0) else ("SIG_REGRESS" if (pv < 0.05 and z < 0) else "NOT_SIGNIFICANT")
            lines.append(
                f"{dom:28s} {bf:5d}/{len(bs):<8d} {cf:5d}/{len(cs):<8d} {bf-cf:+7d} {z:+7.2f} {pv:10.4f} {verdict:>16s}"
            )
        bf_all = sum(1 for r in base_rows if not r["passed"])
        cf_all = sum(1 for r in cand_rows if not r["passed"])
        z_all, p_all = two_prop_z_p(bf_all, len(base_rows), cf_all, len(cand_rows))
        v_all = "SIG_IMPROVE" if (p_all < 0.05 and z_all > 0) else ("SIG_REGRESS" if (p_all < 0.05 and z_all < 0) else "NOT_SIGNIFICANT")
        lines.append("-" * 124)
        lines.append(
            f"{'TOTAL_ALL':28s} {bf_all:5d}/{len(base_rows):<8d} {cf_all:5d}/{len(cand_rows):<8d} {bf_all-cf_all:+7d} {z_all:+7.2f} {p_all:10.4f} {v_all:>16s}"
        )

    # 3. All-criteria continuous safety-margin tail regression detector
    lines.append("\n=== 2. ALL-CRITERIA CONTINUOUS MARGIN TAIL REGRESSION AUDIT ===")
    b_crit: dict[str, list[float]] = defaultdict(list)
    c_crit: dict[str, list[float]] = defaultdict(list)
    b_paired_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    c_paired_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for dom in shared_doms:
        if mode == "paired":
            bm = {(r["seed"], r["scenario"]): r for r in b_by_dom[dom]}
            cm = {(r["seed"], r["scenario"]): r for r in c_by_dom[dom]}
            keys = sorted(set(bm) & set(cm))
            b_sub = [bm[k] for k in keys]
            c_sub = [cm[k] for k in keys]
        else:
            b_sub = b_by_dom[dom]
            c_sub = c_by_dom[dom]
        b_paired_dom[dom] = b_sub
        c_paired_dom[dom] = c_sub
        for r in b_sub:
            for k, v in r["margins"].items():
                b_crit[k].append(v)
        for r in c_sub:
            for k, v in r["margins"].items():
                c_crit[k].append(v)

    lines.append(
        f"{'Criterion':26s} {'Base(min/p0.1/p1/<0)':>28s} {'Cand(min/p0.1/p1/<0)':>28s} {'d_min':>8s} {'d_p0.1':>8s} {'d_<0':>6s} Flag"
    )
    lines.append("-" * 124)
    n_tail_alerts = 0
    for ck in sorted(set(b_crit) & set(c_crit)):
        bv, cv = b_crit[ck], c_crit[ck]
        b_min, c_min = min(bv), min(cv)
        b_p01, c_p01 = _pct(bv, 0.1), _pct(cv, 0.1)
        b_p1, c_p1 = _pct(bv, 1.0), _pct(cv, 1.0)
        b_neg = sum(1 for x in bv if x < 0.0)
        c_neg = sum(1 for x in cv if x < 0.0)
        d_min = c_min - b_min
        d_p01 = c_p01 - b_p01
        d_p1 = c_p1 - b_p1
        d_neg = c_neg - b_neg
        alert = (d_min < -0.05) or (d_p01 < -0.03) or (d_p1 < -0.02) or (d_neg >= 2)
        if alert:
            n_tail_alerts += 1
        flag = "[TAIL-REGRESSION]" if alert else ("improved" if (d_neg <= -2 or d_p01 > 0.03) else "ok")
        b_s = f"{b_min:6.3f}/{b_p01:6.3f}/{b_p1:6.3f}/{b_neg:3d}"
        c_s = f"{c_min:6.3f}/{c_p01:6.3f}/{c_p1:6.3f}/{c_neg:3d}"
        lines.append(f"{ck:26s} {b_s:>28s} {c_s:>28s} {d_min:+8.3f} {d_p01:+8.3f} {d_neg:+6d} {flag}")
    lines.append(f"  Total tail-regression alerts (all paired): {n_tail_alerts}")

    # Baseline-pass cohort safety-criterion check (zero new <0 violations on hard safety criteria)
    if mode == "paired":
        hard_safety = (
            "roll_stability", "fts_corridor", "contact_load_g", "leg_force",
            "leg_stroke", "structural_bending_sf", "structural_tip",
        )
        bp_n = 0
        bp_safety_viols: dict[str, int] = defaultdict(int)
        for dom in shared_doms:
            for br, cr in zip(b_paired_dom[dom], c_paired_dom[dom]):
                if br["passed"]:
                    bp_n += 1
                    for ck in hard_safety:
                        if ck in cr["margins"] and cr["margins"][ck] < 0.0:
                            bp_safety_viols[ck] += 1
        lines.append(
            f"  Baseline-pass hard-safety violations (N={bp_n}): {sum(bp_safety_viols.values())}"
            + (f" -> {dict(bp_safety_viols)}" if bp_safety_viols else " (NONE)")
        )

    # 4. Gate Boundary Sensitivity (+1 fail flip & Poisson re-roll fail risk)
    lines.append(f"\n=== 3. GATE BOUNDARY SENSITIVITY ({cand_name}) ===")
    gate_specs = [
        ("Gate 3A Normal RTLS", "1_RTLS_CertV21_4000", 0.9990),
        ("Gate 3B Normal ASDS", "2_ASDS_CertV21_4000", 0.9990),
        ("Gate 4A Fault RTLS", "3_Fault_RTLS_V21_750", 0.9950),
        ("Gate 4B Fault ASDS", "4_Fault_ASDS_V21_750", 0.9950),
        ("V22 Normal RTLS", "1_RTLS_CertV22_4000", 0.9950),
        ("V22 Normal ASDS", "2_ASDS_CertV22_4000", 0.9950),
        ("V22 Fault RTLS", "3_Fault_RTLS_V22_900", 0.9850),
        ("V22 Fault ASDS", "4_Fault_ASDS_V22_900", 0.9850),
        ("V22 VSFB ASDS", "7_VSFB_ASDS_Starlink_V22", 0.9900),
        ("V22 Corridor Ext", "8_Corridor_Ext_V22", 0.9850),
        ("V22 Cape Polar ASDS", "9_Cape_Polar_ASDS_V22", 0.9850),
    ]
    for gname, dom, req_lcb in gate_specs:
        rs = c_by_dom.get(dom, [])
        if not rs:
            continue
        n = len(rs)
        fails = sum(1 for r in rs if not r["passed"])
        cat = sum(1 for r in rs if r["cat"])
        lcb = clopper_pearson_lcb_95(n - fails, n)
        lcb_p1 = clopper_pearson_lcb_95(max(0, n - fails - 1), n)
        # Max fails allowed to stay >= req_lcb
        max_allow = -1
        for f_try in range(0, min(n, 200)):
            if clopper_pearson_lcb_95(n - f_try, n) >= req_lcb:
                max_allow = f_try
            else:
                break
        reroll_fail_p = poisson_ge(max_allow + 1, float(fails)) if max_allow >= 0 else 1.0
        status = "PASS" if (lcb >= req_lcb and cat == 0) else "FAIL"
        edge = " [RAZOR-EDGE: +1 fail flips to FAIL!]" if (status == "PASS" and lcb_p1 < req_lcb) else ""
        lines.append(
            f"  {gname:22s} (N={n:5d}): fails={fails:3d}/{max_allow} max_allow | Cat={cat} | "
            f"LCB={100*lcb:7.4f}% (req {100*req_lcb:.2f}%) | +1fail LCB={100*lcb_p1:7.4f}% | "
            f"P(reroll FAIL|obs)={100*reroll_fail_p:5.1f}% -> {status}{edge}"
        )

    # 4B. Explicit 3-tier Absolute LCB Disclosure (Option A / Option B / Auditor V22)
    v22_policy_rows = [
        ("Normal RTLS", "1_RTLS_CertV22_4000", 0.9990, 0.9975, 0.9950),
        ("Normal ASDS", "2_ASDS_CertV22_4000", 0.9990, 0.9975, 0.9950),
        ("Fault RTLS", "3_Fault_RTLS_V22_900", 0.9950, 0.9930, 0.9850),
        ("Fault ASDS", "4_Fault_ASDS_V22_900", 0.9950, 0.9930, 0.9850),
        ("Blind OOD", "6_OODV22_Blind_360", 0.9700, 0.9550, None),
    ]
    if any(c_by_dom.get(dom) for _, dom, _, _, _ in v22_policy_rows):
        lines.append(f"\n=== 3B. ABSOLUTE LCB POLICY CHECK ({cand_name}: Option A / Option B / V22) ===")
        for label, dom, opt_a, opt_b, v22_req in v22_policy_rows:
            rs = c_by_dom.get(dom, [])
            if not rs:
                continue
            n = len(rs)
            fails = sum(1 for r in rs if not r["passed"])
            cat = sum(1 for r in rs if r["cat"])
            lcb = clopper_pearson_lcb_95(n - fails, n)
            max_lcb = clopper_pearson_lcb_95(n, n)
            def _verdict(req: float | None) -> str:
                if req is None:
                    return "N/A"
                if max_lcb < req:
                    return f"UNDERPOWERED(<{100*req:.2f}%)"
                return "PASS" if (lcb >= req and cat == 0) else "FAIL"
            lines.append(
                f"  {label:14s} (N={n:5d}, fail={fails:3d}, LCB={100*lcb:7.4f}%): "
                f"OptA({100*opt_a:.2f}%)={_verdict(opt_a):22s} | "
                f"OptB({100*opt_b:.2f}%)={_verdict(opt_b):22s} | "
                f"V22({f'{100*v22_req:.2f}%' if v22_req else 'none'})={_verdict(v22_req)}"
            )

    # 5. Upstream Phase-Lag vs Downstream Recovery Diagnostic
    lines.append("\n=== 4. UPSTREAM PHASE-LAG (vb_handoff_tilt >= 7 deg) vs DOWNSTREAM RECOVERY ===")
    for dom in (
        "1_RTLS_CertV21_4000", "2_ASDS_CertV21_4000", "3_Fault_RTLS_V21_750", "4_Fault_ASDS_V21_750",
        "1_RTLS_CertV22_4000", "2_ASDS_CertV22_4000", "3_Fault_RTLS_V22_900", "4_Fault_ASDS_V22_900",
        "7_VSFB_ASDS_Starlink_V22", "8_Corridor_Ext_V22", "9_Cape_Polar_ASDS_V22", "6_OODV22_Blind_360",
    ):
        if dom not in shared_doms:
            continue
        parts = []
        for lbl, rows_d in ((base_name, b_paired_dom[dom]), (cand_name, c_paired_dom[dom])):
            vbts = [r["vbt"] for r in rows_d if r["vbt"] is not None]
            hi = [r for r in rows_d if r["vbt"] is not None and r["vbt"] >= 7.0]
            hi_f = sum(1 for r in hi if not r["passed"])
            rate = 100.0 * hi_f / len(hi) if hi else 0.0
            parts.append(
                f"{lbl}: vbt>=7={len(hi):3d} (fail {hi_f:2d} [{rate:4.1f}%]) "
                f"p99={_pct(vbts, 99):.2f} max={max(vbts) if vbts else 0:.2f}"
            )
        lines.append(f"  {dom:24s} | {'  ||  '.join(parts)}")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Automated Spec v2.1 falsification & paired comparison auditor")
    ap.add_argument("--base-name", required=True)
    ap.add_argument("--base-dir", nargs="+", required=True)
    ap.add_argument("--cand-name", required=True)
    ap.add_argument("--cand-dir", nargs="+", required=True)
    ap.add_argument("--mode", choices=["paired", "independent"], default="paired")
    ap.add_argument("--seed-filter", default="ALL", help="ALL, Seed1, Seed2, Seed3, or OOD")
    ap.add_argument("--max-flips", type=int, default=25)
    ap.add_argument("--out-txt", default="")
    args = ap.parse_args()

    b_meta, b_rows = load_run([Path(p) for p in args.base_dir], seed_filter=args.seed_filter)
    c_meta, c_rows = load_run([Path(p) for p in args.cand_dir], seed_filter=args.seed_filter)
    rep = build_report(
        args.base_name, b_meta, b_rows,
        args.cand_name, c_meta, c_rows,
        mode=args.mode, max_flips=args.max_flips,
    )
    print(rep)
    if args.out_txt:
        Path(args.out_txt).write_text(rep, encoding="utf-8")


if __name__ == "__main__":
    main()
