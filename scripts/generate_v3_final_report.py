"""Generate DM100 3D v3.0.0 Final Certification & 3-Way AI-Hybrid GNC Benchmark Report + Charts.

Ingests:
  1. `mc-10000` (10,000-case 20x500 Replicated LHS RTLS certification, `.json` or `.json.gz`)
  2. `mc-asds-2000` (2,000-case 20x100 Replicated LHS ASDS certification, `.json` or `.json.gz`)
  3. 3-Way Fair GNC Benchmark results (`In-Dist` 40 cases + `OOD` 40 cases) for:
       (A) Pure GFOLD MPC (v2.3.0)
       (B) Pure RL (PPO)
       (C) Hybrid RL Residual + GFOLD MPC + C++20 CBF-QP
  4. Kaggle GPU PPO training curves (`v3_rl_training_curves.json`)
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import genpareto


def _load_json(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def clopper_pearson_lcb(k: int, n: int, *, alpha: float = 0.05) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    return float(beta_dist.ppf(alpha, k, n - k + 1))


def _pct(vals: list[float], p: float) -> float:
    return float(np.percentile(vals, p)) if vals else float("nan")


def _compute_deff_binary(flags: list[bool], rep_ids: list[int]) -> float:
    by_rep: dict[int, list[float]] = defaultdict(list)
    for f, rid in zip(flags, rep_ids, strict=True):
        by_rep[rid].append(1.0 if f else 0.0)
    r = len(by_rep)
    n_tot = len(flags)
    if r < 2 or n_tot < 4:
        return 1.0
    p_hat = sum(1.0 for f in flags if f) / n_tot
    var_srs = p_hat * (1.0 - p_hat) / n_tot
    if var_srs <= 1e-12:
        return 1.0
    rep_means = [float(np.mean(v)) for v in by_rep.values()]
    var_rep = float(np.var(rep_means, ddof=1)) / r
    return float(max(0.0, var_rep / var_srs))


def fit_gpd_tail_risk(errors_m: list[float]) -> dict[str, float]:
    """Fit Generalized Pareto Distribution (Peaks-Over-Threshold at P95) for EVT tail-risk."""
    arr = np.asarray(errors_m, dtype=np.float64)
    if arr.size < 50:
        return {
            "threshold_p95_m": float("nan"),
            "shape_xi": float("nan"),
            "scale_sigma": float("nan"),
            "return_1e4_m": float("nan"),
            "return_1e5_m": float("nan"),
        }
    u = float(np.percentile(arr, 95.0))
    exc = arr[arr > u] - u
    if exc.size < 10:
        return {
            "threshold_p95_m": u,
            "shape_xi": 0.0,
            "scale_sigma": 0.0,
            "return_1e4_m": float(np.max(arr)),
            "return_1e5_m": float(np.max(arr)),
        }
    xi, _, sigma = genpareto.fit(exc, floc=0.0)
    p_u = exc.size / float(arr.size)

    def _ret_level(p_tail: float) -> float:
        m_ratio = p_u / max(p_tail, 1e-9)
        if abs(xi) < 1e-5:
            return u + sigma * float(np.log(max(m_ratio, 1.0)))
        return u + (sigma / xi) * (max(m_ratio, 1.0) ** xi - 1.0)

    return {
        "threshold_p95_m": u,
        "shape_xi": float(xi),
        "scale_sigma": float(sigma),
        "return_1e4_m": float(min(_ret_level(1e-4), 50.0)),
        "return_1e5_m": float(min(_ret_level(1e-5), 50.0)),
    }


def _summarize_suite(data: dict[str, Any]) -> dict[str, Any]:
    rows = list(data.get("results", []))
    n = len(rows)
    flags = [bool(r.get("requirements_passed")) for r in rows]
    k = sum(flags)
    cat = sum(1 for r in rows if bool(r.get("catastrophic_failure")))
    fp = sum(1 for r in rows if bool(r.get("fdir_false_positive")))
    rep_ids = [
        int((r.get("suite_metadata") or {}).get("replicate_id", i // max(1, n // 20)))
        for i, r in enumerate(rows)
    ]
    errs_pass = [
        float(r["position_error_m"])
        for r in rows
        if r.get("requirements_passed") and r.get("position_error_m") is not None
    ]
    errs_all = [float(r["position_error_m"]) for r in rows if r.get("position_error_m") is not None]
    vz_pass = [
        float(r["vertical_foot_speed_m_s"])
        for r in rows
        if r.get("requirements_passed") and r.get("vertical_foot_speed_m_s") is not None
    ]
    tilt_pass = [
        float(r["tilt_deg"])
        for r in rows
        if r.get("requirements_passed") and r.get("tilt_deg") is not None
    ]
    prop_pass = [
        float(r["main_remaining_kg"])
        for r in rows
        if r.get("requirements_passed") and r.get("main_remaining_kg") is not None
    ]
    wall = [float(r.get("wall_time_s") or 0.0) for r in rows]

    # AI / MPC WCET & CBF stats
    mpc_ms = [
        float((r.get("mpc_metrics") or {}).get("max_solve_ms", 0.0))
        for r in rows
        if r.get("mpc_metrics") is not None
    ]
    rl_ms = [
        float((r.get("v3_ai_gnc_metrics") or {}).get("rl_max_inference_ms", 0.0))
        for r in rows
        if r.get("v3_ai_gnc_metrics") is not None
        and int((r.get("v3_ai_gnc_metrics") or {}).get("rl_inference_calls", 0)) > 0
    ]
    cbf_ms = [
        float((r.get("v3_ai_gnc_metrics") or {}).get("cbf_max_solve_ms", 0.0))
        for r in rows
        if r.get("v3_ai_gnc_metrics") is not None
        and int((r.get("v3_ai_gnc_metrics") or {}).get("cbf_active_steps", 0)) > 0
    ]
    rl_mean_ms = [
        float((r.get("v3_ai_gnc_metrics") or {}).get("rl_total_inference_ms", 0.0))
        / max(int((r.get("v3_ai_gnc_metrics") or {}).get("rl_inference_calls", 1)), 1)
        for r in rows
        if r.get("v3_ai_gnc_metrics") is not None
        and int((r.get("v3_ai_gnc_metrics") or {}).get("rl_inference_calls", 0)) > 0
    ]
    cbf_mean_ms = [
        float((r.get("v3_ai_gnc_metrics") or {}).get("cbf_total_solve_ms", 0.0))
        / max(int((r.get("v3_ai_gnc_metrics") or {}).get("cbf_active_steps", 1)), 1)
        for r in rows
        if r.get("v3_ai_gnc_metrics") is not None
        and int((r.get("v3_ai_gnc_metrics") or {}).get("cbf_active_steps", 0)) > 0
    ]
    cbf_steps = sum(
        int((r.get("v3_ai_gnc_metrics") or {}).get("cbf_active_steps", 0)) for r in rows
    )
    cbf_interventions = sum(
        int((r.get("v3_ai_gnc_metrics") or {}).get("cbf_interventions", 0)) for r in rows
    )
    cbf_fallbacks = sum(
        int((r.get("v3_ai_gnc_metrics") or {}).get("cbf_fallbacks", 0)) for r in rows
    )

    fails: Counter[str] = Counter()
    for r in rows:
        if not r.get("requirements_passed"):
            for fc in r.get("failed_criteria") or [r.get("outcome", "unknown")]:
                fails[str(fc)] += 1

    return {
        "n": n,
        "passed": k,
        "pass_rate_pct": 100.0 * k / max(n, 1),
        "cp_lcb_95_pct": 100.0 * clopper_pearson_lcb(k, n),
        "deff_bin": _compute_deff_binary(flags, rep_ids),
        "catastrophic": cat,
        "fdir_fp": fp,
        "cep50_m": _pct(errs_pass, 50.0),
        "cep95_m": _pct(errs_pass, 95.0),
        "cep99_m": _pct(errs_pass, 99.0),
        "all_err_med_m": _pct(errs_all, 50.0),
        "all_err_p95_m": _pct(errs_all, 95.0),
        "max_pass_err_m": max(errs_pass) if errs_pass else float("nan"),
        "vz_med_m_s": _pct(vz_pass, 50.0),
        "tilt_med_deg": _pct(tilt_pass, 50.0),
        "prop_med_kg": _pct(prop_pass, 50.0),
        "prop_all_med_kg": _pct(
            [float(r["main_remaining_kg"]) for r in rows if r.get("main_remaining_kg") is not None],
            50.0,
        ),
        "wall_mean_s": float(np.mean(wall)) if wall else 0.0,
        "wall_total_h": float(np.sum(wall)) / 3600.0,
        "mpc_wcet_ms": max(mpc_ms) if mpc_ms else 0.0,
        "rl_wcet_ms": max(rl_ms) if rl_ms else 0.0,
        "cbf_wcet_ms": max(cbf_ms) if cbf_ms else 0.0,
        "rl_mean_ms": float(np.mean(rl_mean_ms)) if rl_mean_ms else 0.0,
        "cbf_mean_ms": float(np.mean(cbf_mean_ms)) if cbf_mean_ms else 0.0,
        "cbf_steps": cbf_steps,
        "cbf_interventions": cbf_interventions,
        "cbf_intervention_pct": 100.0 * cbf_interventions / max(cbf_steps, 1),
        "cbf_fallbacks": cbf_fallbacks,
        "gpd": fit_gpd_tail_risk(errs_pass),
        "errs_pass": errs_pass,
        "errs_all": errs_all,
        "fails": fails,
        "rows": rows,
        "rep_ids": rep_ids,
    }


def make_charts(
    *,
    mc10k: dict[str, Any],
    mcasds2k: dict[str, Any],
    bench_id: dict[str, dict[str, Any]],
    bench_ood: dict[str, dict[str, Any]],
    curves: dict[str, Any],
    charts_dir: Path,
) -> list[str]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []

    # Chart 1: 10k RTLS & 2k ASDS Tail-Risk CCDF + 20-Replicate Consistency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=160)
    for label, st, color in [
        (f"RTLS mc-10000 (N={mc10k['n']:,})", mc10k, "#1f77b4"),
        (f"ASDS mc-asds-2000 (N={mcasds2k['n']:,})", mcasds2k, "#ff7f0e"),
    ]:
        arr = np.sort(np.asarray(st["errs_pass"], dtype=np.float64))
        if arr.size > 0:
            ccdf = 1.0 - (np.arange(1, arr.size + 1) - 0.5) / arr.size
            ax1.semilogy(arr, ccdf, linewidth=1.8, color=color, label=label)
    ax1.axvline(2.0, color="#d62728", linestyle="--", linewidth=1.2, label="Spec Limit (2.0 m)")
    ax1.set_xlabel("Touchdown Position Error [m]")
    ax1.set_ylabel("Exceedance Probability P(Err > x)")
    ax1.set_title("Empirical CCDF Tail-Risk (12,000 Certified Flights)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8.5)

    # 20-Replicate pass rate plot
    for label, st, color, marker in [
        ("RTLS mc-10000 (20x500)", mc10k, "#1f77b4", "o"),
        ("ASDS mc-asds-2000 (20x100)", mcasds2k, "#ff7f0e", "s"),
    ]:
        by_r: dict[int, list[bool]] = defaultdict(list)
        for r, rid in zip(st["rows"], st["rep_ids"], strict=True):
            by_r[rid].append(bool(r.get("requirements_passed")))
        rids = sorted(by_r)
        rates = [100.0 * sum(by_r[k]) / max(len(by_r[k]), 1) for k in rids]
        ax2.plot(rids, rates, marker=marker, markersize=4.5, color=color, label=label)
    ax2.axhline(
        99.5, color="#2ca02c", linestyle="--", linewidth=1.1, label="RTLS 95% LCB Gate (99.5%)"
    )
    ax2.axhline(98.0, color="#d62728", linestyle=":", linewidth=1.1, label="ASDS Gate (98.0%)")
    ax2.set_xlabel("Independent LHS Replicate ID (0..19)")
    ax2.set_ylabel("Replicate Pass Rate [%]")
    ax2.set_ylim(84.0, 101.2)
    ax2.set_title("20-Replicate LHS Consistency Across Independent Seeds")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.0, loc="lower left")
    fig.tight_layout()
    c1 = "v30_mc10000_tail_risk_gpd.png"
    fig.savefig(charts_dir / c1)
    plt.close(fig)
    names.append(c1)

    # Chart 2: Kaggle GPU PPO Training Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
    for key, label, color in [
        ("pure_rl", "(B) Pure RL (PPO)", "#d62728"),
        ("hybrid_cbf", "(C) Hybrid RL Residual + CBF-QP", "#2ca02c"),
    ]:
        hist = (curves.get(key) or {}).get("history") or []
        if hist:
            steps_m = [h["steps"] / 1e6 for h in hist]
            ax1.plot(
                steps_m,
                [100.0 * h.get("det_pass_rate", h["pass_rate"]) for h in hist],
                color=color,
                lw=2.0,
                label=label,
            )
            ax2.plot(
                steps_m,
                [100.0 * h.get("det_crash_rate", h["crash_rate"]) for h in hist],
                color=color,
                lw=2.0,
                label=label,
            )
    ax1.set_xlabel("Training Environment Steps [Millions]")
    ax1.set_ylabel("Terminal Landing Pass Rate [%]")
    ax1.set_title("Kaggle GPU PPO Learning Curve (Pass Rate)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)
    ax2.set_xlabel("Training Environment Steps [Millions]")
    ax2.set_ylabel("Terminal Crash Rate [%]")
    ax2.set_title("Safety During Training (Crash Rate)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    c2 = "v30_rl_training_curves.png"
    fig.savefig(charts_dir / c2)
    plt.close(fig)
    names.append(c2)

    # Chart 3: 3-Way Fair GNC Comparison (In-Dist & OOD)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=160)
    controllers = ["pure_mpc", "pure_rl", "hybrid_cbf"]
    labels = ["(A) Pure GFOLD MPC", "(B) Pure RL (PPO)", "(C) Hybrid RL+MPC+CBF"]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    x = np.arange(2)
    width = 0.25
    for idx, (ck, cl, col) in enumerate(zip(controllers, labels, colors, strict=True)):
        vals = [bench_id[ck]["pass_rate_pct"], bench_ood[ck]["pass_rate_pct"]]
        bars = ax1.bar(x + (idx - 1) * width, vals, width=width, color=col, label=cl)
        for b, v in zip(bars, vals, strict=True):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.2,
                f"{v:.1f}%",
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        ["In-Distribution\n(40 RTLS+ASDS)", "Out-of-Distribution\n(40 SS5/Dryden/Faults)"]
    )
    ax1.set_ylim(0.0, 114.0)
    ax1.set_ylabel("Full-Flight 6DOF Pass Rate [%]")
    ax1.set_title("3-Way Fair GNC Benchmark: Pass Rate")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8.0, loc="upper right")

    for idx, (ck, cl, col) in enumerate(zip(controllers, labels, colors, strict=True)):
        cats = [
            100.0 * bench_id[ck]["catastrophic"] / max(bench_id[ck]["n"], 1),
            100.0 * bench_ood[ck]["catastrophic"] / max(bench_ood[ck]["n"], 1),
        ]
        bars = ax2.bar(x + (idx - 1) * width, cats, width=width, color=col, label=cl)
        for b, v in zip(bars, cats, strict=True):
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.8,
                f"{v:.1f}%",
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
    max_cat_pct = max(
        100.0 * d[ck]["catastrophic"] / max(d[ck]["n"], 1)
        for d in (bench_id, bench_ood)
        for ck in controllers
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(["In-Distribution\n(40 Cases)", "Out-of-Distribution\n(40 Cases)"])
    ax2.set_ylim(0.0, max(10.0, max_cat_pct * 1.25 + 4.0))
    ax2.set_ylabel("Catastrophic Failure Rate [%] (Lower = Safer)")
    ax2.set_title("3-Way Fair GNC Benchmark: Catastrophic Rate")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8.0)
    fig.tight_layout()
    c3 = "v30_3way_gnc_comparison.png"
    fig.savefig(charts_dir / c3)
    plt.close(fig)
    names.append(c3)

    # Chart 4: OOD Touchdown Safety Envelope Scatter (Pos Error vs Impact Vz)
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=160)
    for ck, cl, col, mk in [
        ("pure_mpc", "(A) Pure GFOLD MPC", "#1f77b4", "o"),
        ("pure_rl", "(B) Pure RL (PPO)", "#d62728", "x"),
        ("hybrid_cbf", "(C) Hybrid RL+MPC+CBF", "#2ca02c", "^"),
    ]:
        xs = []
        ys = []
        for r in bench_ood[ck]["rows"]:
            pe = r.get("position_error_m")
            vz = r.get("vertical_foot_speed_m_s")
            if pe is not None and vz is not None:
                xs.append(min(float(pe), 25.0))
                ys.append(min(float(vz), 12.0))
        ax.scatter(xs, ys, s=36, alpha=0.75, color=col, marker=mk, label=cl)
    ax.axvline(2.0, color="#555555", linestyle="--", lw=1.1, label="Position Spec (2.0 m)")
    ax.axhline(1.5, color="#888888", linestyle=":", lw=1.1, label="Vz Spec (1.5 m/s)")
    ax.set_xlabel("Touchdown Position Error [m] (capped at 25 m)")
    ax.set_ylabel("Vertical Foot Contact Speed [m/s] (capped at 12 m/s)")
    ax.set_title("OOD Stress Suite (N=40): Touchdown Safety Envelope Comparison")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    c4 = "v30_cbf_safety_envelope.png"
    fig.savefig(charts_dir / c4)
    plt.close(fig)
    names.append(c4)

    return names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate v3.0.0 final certification & 3-way GNC report."
    )
    parser.add_argument("--mc10000", type=Path, required=True)
    parser.add_argument("--mc-asds-2000", type=Path, required=True)
    parser.add_argument("--indist-mpc", type=Path, required=True)
    parser.add_argument("--indist-rl", type=Path, required=True)
    parser.add_argument("--indist-hybrid", type=Path, required=True)
    parser.add_argument("--ood-mpc", type=Path, required=True)
    parser.add_argument("--ood-rl", type=Path, required=True)
    parser.add_argument("--ood-hybrid", type=Path, required=True)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument(
        "--out-md", type=Path, default=Path("docs/results/v3_final_benchmark_report.md")
    )
    parser.add_argument("--charts-dir", type=Path, default=Path("docs/results/charts"))
    args = parser.parse_args()

    mc10k = _summarize_suite(_load_json(args.mc10000))
    mcasds2k = _summarize_suite(_load_json(args.mc_asds_2000))
    bench_id = {
        "pure_mpc": _summarize_suite(_load_json(args.indist_mpc)),
        "pure_rl": _summarize_suite(_load_json(args.indist_rl)),
        "hybrid_cbf": _summarize_suite(_load_json(args.indist_hybrid)),
    }
    bench_ood = {
        "pure_mpc": _summarize_suite(_load_json(args.ood_mpc)),
        "pure_rl": _summarize_suite(_load_json(args.ood_rl)),
        "hybrid_cbf": _summarize_suite(_load_json(args.ood_hybrid)),
    }
    curves = _load_json(args.curves)
    charts = make_charts(
        mc10k=mc10k,
        mcasds2k=mcasds2k,
        bench_id=bench_id,
        bench_ood=bench_ood,
        curves=curves,
        charts_dir=args.charts_dir,
    )

    def _mc_row(title: str, design: str, st: dict[str, Any], pct_fmt: str) -> str:
        return (
            f"| {title} | {design} | {st['n']:,} | **{st['passed']:,}** | "
            f"**{st['pass_rate_pct']:{pct_fmt}}%** | **{st['cp_lcb_95_pct']:{pct_fmt}}%** | "
            f"{st['deff_bin']:.3f} | **{st['catastrophic']}** | **{st['fdir_fp']}** | "
            f"{st['cep50_m']:.4f} | {st['cep99_m']:.4f} | "
            f"{st['wall_mean_s']:.2f} s ({st['wall_total_h']:.1f} CPU-h) |"
        )

    def _gpd_row(title: str, st: dict[str, Any]) -> str:
        g = st["gpd"]
        return (
            f"| {title} | {g['threshold_p95_m']:.4f} | {g['shape_xi']:+.4f} | "
            f"{g['scale_sigma']:.4f} | {g['return_1e4_m']:.4f} | "
            f"{g['return_1e5_m']:.4f} | `2.00 m` |"
        )

    bench_hdr = (
        "| Controller | Passed | Pass Rate | Catastrophic | All-Case Med Err [m] | "
        "All-Case P95 [m] | Med Fuel Rem [kg] | Mean / Max Latency [ms] | "
        "CBF Interventions | CBF Fallbacks |"
    )
    bench_sep = "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |"

    lines: list[str] = [
        "# DM100 3D v3.0.0 — 12,000-Flight Ultra-High-Reliability MC Certification "
        "& 3-Way AI-Hybrid GNC Benchmark",
        "",
        "## 1. Executive Summary: 10,000 RTLS + 2,000 ASDS Statistical Certification",
        "",
        "All 12,000 full-flight `float64` RK4 closed-loop 6DOF flights were executed on "
        "reusable free Kaggle CPU workers (`dm100-3d-cpu-worker-0..3`, `cpp_full` strict SIL, "
        "zero GPU quota).",
        "",
        "| Suite | Design | Cases | Passed | Pass Rate | 1-Sided 95% CP LCB | "
        "DEFF_bin | Catastrophic | FDIR FP | CEP50 [m] | CEP99 [m] | Wall Time |",
        "| :--- | :--- | ---: | ---: | :---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |",
        _mc_row("**`mc-10000` (RTLS)**", "`20×500` 54-scalar LHS", mc10k, ".3f"),
        _mc_row("**`mc-asds-2000` (ASDS)**", "`20×100` 22-scalar LHS", mcasds2k, ".2f"),
        "",
        "### Extreme Value Theory (GPD Peaks-Over-Threshold at P95) Tail-Risk Analysis",
        "",
        "| Suite | P95 Threshold `u` [m] | GPD Shape `ξ` | GPD Scale `σ` [m] | "
        "`10⁻⁴` Return Level [m] | `10⁻⁵` Return Level [m] | Spec Limit |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
        _gpd_row("`mc-10000` (RTLS)", mc10k),
        _gpd_row("`mc-asds-2000` (ASDS)", mcasds2k),
        "",
        "## 2. 3-Way Fair GNC Comparative Study (Identical Physics, Seeds & Causal Observations)",
        "",
        "- **(A) Pure GFOLD MPC (`v2.3.0`)**: Certified 2 Hz Clarabel SOCP GFOLD MPC + VB.",
        "- **(B) Pure RL (PPO)**: 24→64→64→3 float64 tanh MLP trained on Kaggle GPU "
        "(`dm100-3d-gpu-rl-worker-0`), directly commanding 3D terminal thrust vector without CBF.",
        "- **(C) Hybrid RL Residual + GFOLD MPC + C++20 CBF-QP**: Bounded PPO residual added to "
        "GFOLD MPC & filtered via zero-alloc C++20 Dykstra CBF-QP (`delta_rl = 0` fallback).",
        "",
        "### 2.1 In-Distribution Benchmark (`gnc-bench-indist`, 40 Held-Out RTLS + ASDS Cases)",
        "",
        bench_hdr,
        bench_sep,
    ]

    def _row(name: str, st: dict[str, Any], is_mpc_only: bool = False) -> str:
        if is_mpc_only:
            lat_str = f"MPC max `{st['mpc_wcet_ms']:.2f}`"
        else:
            mean_ms = st["rl_mean_ms"] + st["cbf_mean_ms"]
            max_ms = st["rl_wcet_ms"] + st["cbf_wcet_ms"]
            lat_str = f"`{mean_ms:.4f}` / `{max_ms:.3f}`"
        cbf_str = (
            "—"
            if st["cbf_steps"] == 0
            else f"{st['cbf_interventions']:,} ({st['cbf_intervention_pct']:.2f}%)"
        )
        fb_str = "—" if st["cbf_steps"] == 0 else str(st["cbf_fallbacks"])
        return (
            f"| {name} | {st['passed']}/{st['n']} | **{st['pass_rate_pct']:.1f}%** | "
            f"**{st['catastrophic']}** | {st['all_err_med_m']:.4f} | {st['all_err_p95_m']:.4f} | "
            f"{st['prop_all_med_kg']:.1f} | {lat_str} | {cbf_str} | {fb_str} |"
        )

    lines.append(_row("**(A) Pure GFOLD MPC**", bench_id["pure_mpc"], True))
    lines.append(_row("**(B) Pure RL (PPO)**", bench_id["pure_rl"], False))
    lines.append(_row("**(C) Hybrid RL+MPC+CBF**", bench_id["hybrid_cbf"], False))

    lines.extend(
        [
            "",
            "### 2.2 Out-of-Distribution Benchmark (`gnc-bench-ood`, 40 Unseen Stress Cases)",
            "",
            bench_hdr,
            bench_sep,
            _row("**(A) Pure GFOLD MPC**", bench_ood["pure_mpc"], True),
            _row("**(B) Pure RL (PPO)**", bench_ood["pure_rl"], False),
            _row("**(C) Hybrid RL+MPC+CBF**", bench_ood["hybrid_cbf"], False),
            "",
            "## 3. Publication Charts",
            "",
        ]
    )
    for cn in charts:
        lines.append(f"![{cn}](charts/{cn})")
        lines.append("")

    if mc10k["fails"]:
        lines.extend(
            [
                "## 4. Residual Failure Pareto (`mc-10000` & `mc-asds-2000`)",
                "",
                "### `mc-10000` (RTLS)",
            ]
        )
        for reason, cnt in mc10k["fails"].most_common():
            lines.append(f"- `{reason}`: {cnt}")
        lines.extend(["", "### `mc-asds-2000` (ASDS)"])
        for reason, cnt in mcasds2k["fails"].most_common():
            lines.append(f"- `{reason}`: {cnt}")
        lines.append("")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {args.out_md} and {len(charts)} charts -> {args.charts_dir}")


if __name__ == "__main__":
    main()
