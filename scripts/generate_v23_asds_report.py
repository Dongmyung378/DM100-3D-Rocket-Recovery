"""Generate DM100 3D v2.3.0 ASDS 6DOF Ocean Landing V&V Report + Publication Charts.

Ingests merged Kaggle CPU JSON outputs for:
  - `edge-asds` (32 cases)
  - `mc-asds` (500 cases, 10 x 50 Replicated LHS across SS2-SS4)
  - `asds-envelope` (50 cases, 10 Hs x 5 Crosswind destruction-boundary grid)
  - `edge-v2` (48 cases, RTLS zero-regression gate)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist


def clopper_pearson_lcb(k: int, n: int, *, alpha: float = 0.05) -> float:
    """Exact 1-sided Clopper-Pearson lower confidence bound at confidence (1 - alpha)."""
    if n <= 0 or k <= 0:
        return 0.0
    return float(beta_dist.ppf(alpha, k, n - k + 1))


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(vals: list[float], p: float) -> float:
    return float(np.percentile(vals, p)) if vals else float("nan")


def generate_charts(
    *,
    mc_results: list[dict[str, Any]],
    env_results: list[dict[str, Any]],
    charts_dir: Path,
) -> list[str]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Sea State Pass Rate & CEP50 bar chart
    bands = ["SS2", "SS3", "SS4"]
    band_pass: list[float] = []
    band_lcb: list[float] = []
    band_cep: list[float] = []
    band_n: list[int] = []
    for band in bands:
        rows = [
            r
            for r in mc_results
            if (r.get("suite_metadata") or {}).get("sea_state_band") == band
            or (
                r.get("asds_metrics") is not None
                and f"SS{r['asds_metrics'].get('sea_state')}" == band
            )
        ]
        n = len(rows)
        k = sum(1 for r in rows if r.get("requirements_passed"))
        band_n.append(n)
        band_pass.append(100.0 * k / n if n else 0.0)
        band_lcb.append(100.0 * clopper_pearson_lcb(k, n) if n else 0.0)
        errs = [
            float(r["position_error_m"])
            for r in rows
            if r.get("requirements_passed") and r.get("position_error_m") is not None
        ]
        band_cep.append(_percentile(errs, 50.0) if errs else 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    x = np.arange(len(bands))
    bars = ax1.bar(x - 0.16, band_pass, width=0.32, color="#1f77b4", label="Empirical Pass Rate")
    ax1.bar(x + 0.16, band_lcb, width=0.32, color="#2ca02c", alpha=0.85, label="1-sided 95% CP LCB")
    ax1.axhline(98.0, color="#d62728", linestyle="--", linewidth=1.2, label="v2.3 Gate (98.0%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(bands, band_n, strict=True)])
    ax1.set_ylim(85.0, 101.5)
    ax1.set_ylabel("Landing Success Rate [%]")
    ax1.set_title("mc-asds (N=500) Success Rate by Sea State")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.5)
    for b_rect, val in zip(bars, band_pass, strict=True):
        ax1.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            val + 0.35,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    bars2 = ax2.bar(x, band_cep, width=0.45, color="#ff7f0e")
    ax2.axhline(0.35, color="#d62728", linestyle="--", linewidth=1.2, label="CEP50 Gate (0.35 m)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bands)
    ax2.set_ylabel("Deck-Relative CEP50 [m]")
    ax2.set_title("Deck-Relative Touchdown Accuracy (CEP50)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5)
    for b_rect, val in zip(bars2, band_cep, strict=True):
        ax2.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            val + 0.008,
            f"{val:.3f} m",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    fig.tight_layout()
    p1 = charts_dir / "v23_asds_pass_by_ss.png"
    fig.savefig(p1)
    plt.close(fig)
    generated.append(p1.name)

    # 2. ASDS Destruction-Boundary Heatmap (10 Hs x 5 Crosswind)
    if env_results:
        hs_vals = sorted(
            {float((r.get("suite_metadata") or {}).get("y_val", 0.0)) for r in env_results}
        )
        vg_vals = sorted(
            {float((r.get("suite_metadata") or {}).get("x_val", 0.0)) for r in env_results}
        )
        grid = np.full((len(hs_vals), len(vg_vals)), np.nan, dtype=np.float64)
        labels: dict[tuple[int, int], str] = {}
        for r in env_results:
            md = r.get("suite_metadata") or {}
            ri, ci = int(md.get("row", 0)), int(md.get("col", 0))
            if 0 <= ri < grid.shape[0] and 0 <= ci < grid.shape[1]:
                if r.get("requirements_passed"):
                    grid[ri, ci] = 1.0
                    pe = r.get("position_error_m")
                    labels[(ri, ci)] = (
                        f"PASS\n{pe:.2f}m" if isinstance(pe, (int, float)) else "PASS"
                    )
                elif r.get("catastrophic_failure"):
                    grid[ri, ci] = 0.0
                    labels[(ri, ci)] = "DESTR"
                else:
                    grid[ri, ci] = 0.5
                    labels[(ri, ci)] = "OOS"

        fig, ax = plt.subplots(figsize=(8.6, 6.2), dpi=160)
        cmap = matplotlib.colors.ListedColormap(["#d62728", "#ffbf00", "#2ca02c"])
        ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(vg_vals)))
        ax.set_xticklabels([f"{v:.1f}" for v in vg_vals])
        ax.set_yticks(range(len(hs_vals)))
        ax.set_yticklabels([f"{h:.1f}" for h in hs_vals])
        ax.set_xlabel("Surface Crosswind [m/s] (v_a = 1.8 v_g)")
        ax.set_ylabel("Significant Wave Height Hs [m] (SS2 -> SS5+)")
        ax.set_title("DM100 3D v2.3 ASDS Survival Envelope (55 deg Beam-Quartering Sea)")
        for (ri, ci), txt in labels.items():
            ax.text(
                ci,
                ri,
                txt,
                ha="center",
                va="center",
                fontsize=7.5,
                color="black",
                fontweight="bold",
            )
        fig.tight_layout()
        p2 = charts_dir / "v23_asds_envelope_heatmap.png"
        fig.savefig(p2)
        plt.close(fig)
        generated.append(p2.name)

    # 3. Deck-Relative Touchdown Scatter (passed vs failed) vs Hs & deck tilt
    hs_p, err_p, tilt_p, vz_p = [], [], [], []
    hs_f, err_f = [], []
    for r in mc_results:
        am = r.get("asds_metrics") or {}
        hs_i = float(am.get("hs_m") or (r.get("suite_metadata") or {}).get("hs_m") or 0.0)
        pe = r.get("position_error_m")
        if r.get("requirements_passed") and pe is not None:
            hs_p.append(hs_i)
            err_p.append(float(pe))
            tilt_p.append(float(r.get("tilt_deg") or 0.0))
            vz_p.append(float(r.get("vertical_foot_speed_m_s") or 0.0))
        elif pe is not None:
            hs_f.append(hs_i)
            err_f.append(float(pe))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    ax1.scatter(hs_p, err_p, s=14, alpha=0.65, color="#1f77b4", label=f"PASS (n={len(hs_p)})")
    if hs_f:
        ax1.scatter(hs_f, err_f, s=36, marker="x", color="#d62728", label=f"FAIL (n={len(hs_f)})")
    ax1.axhline(2.0, color="#d62728", linestyle="--", linewidth=1.0, label="Spec Limit (2.0 m)")
    ax1.set_xlabel("Significant Wave Height Hs [m]")
    ax1.set_ylabel("Deck-Relative Position Error [m]")
    ax1.set_title("Touchdown Accuracy vs Wave Height (mc-asds)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.scatter(vz_p, tilt_p, s=14, alpha=0.65, color="#2ca02c")
    ax2.axvline(1.5, color="#d62728", linestyle="--", linewidth=1.0, label="Vz Limit (1.5 m/s)")
    ax2.axhline(
        3.0, color="#ff7f0e", linestyle="--", linewidth=1.0, label="Rel Tilt Limit (3.0 deg)"
    )
    ax2.set_xlabel("Deck-Relative Normal Foot Speed [m/s]")
    ax2.set_ylabel("Deck-Relative Touchdown Tilt [deg]")
    ax2.set_title("Touchdown Contact Envelope (Passed Cases)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    p3 = charts_dir / "v23_asds_touchdown_scatter.png"
    fig.savefig(p3)
    plt.close(fig)
    generated.append(p3.name)

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v2.3.0 ASDS V&V report & charts.")
    parser.add_argument("--edge-asds", type=Path, required=True)
    parser.add_argument("--mc-asds", type=Path, required=True)
    parser.add_argument("--asds-envelope", type=Path, required=True)
    parser.add_argument("--edge-v2", type=Path, required=True)
    parser.add_argument(
        "--out-md", type=Path, default=Path("docs/results/v2_3_asds_landing_report.md")
    )
    parser.add_argument("--charts-dir", type=Path, default=Path("docs/results/charts"))
    args = parser.parse_args()

    edge_asds = _load(args.edge_asds)
    mc_asds = _load(args.mc_asds)
    env_asds = _load(args.asds_envelope)
    edge_v2 = _load(args.edge_v2)

    mc_rows = mc_asds["results"]
    mc_n = len(mc_rows)
    mc_k = sum(1 for r in mc_rows if r.get("requirements_passed"))
    mc_lcb = 100.0 * clopper_pearson_lcb(mc_k, mc_n)
    mc_cat = sum(1 for r in mc_rows if r.get("catastrophic_failure"))
    mc_errs = [
        float(r["position_error_m"])
        for r in mc_rows
        if r.get("requirements_passed") and r.get("position_error_m") is not None
    ]
    mc_vz = [
        float(r["vertical_foot_speed_m_s"])
        for r in mc_rows
        if r.get("requirements_passed") and r.get("vertical_foot_speed_m_s") is not None
    ]
    mc_tilt = [
        float(r["tilt_deg"])
        for r in mc_rows
        if r.get("requirements_passed") and r.get("tilt_deg") is not None
    ]
    mc_wall = [float(r.get("wall_time_s") or 0.0) for r in mc_rows]

    ea_rows = edge_asds["results"]
    ea_ss24 = [r for r in ea_rows if (r.get("asds_metrics") or {}).get("sea_state", 3) <= 4]
    ea_ss24_pass = sum(1 for r in ea_ss24 if r.get("requirements_passed"))
    ea_ss5 = [r for r in ea_rows if (r.get("asds_metrics") or {}).get("sea_state", 3) >= 5]
    ea_ss5_pass = sum(1 for r in ea_ss5 if r.get("requirements_passed"))
    ea_cat = sum(1 for r in ea_rows if r.get("catastrophic_failure"))

    ev2_rows = edge_v2["results"]
    ev2_pass = sum(1 for r in ev2_rows if r.get("requirements_passed"))

    env_rows = env_asds["results"]
    env_pass = sum(1 for r in env_rows if r.get("requirements_passed"))

    charts = generate_charts(mc_results=mc_rows, env_results=env_rows, charts_dir=args.charts_dir)

    # Replicate breakdown
    rep_stats: dict[int, list[bool]] = defaultdict(list)
    ss_stats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fail_reasons: Counter[str] = Counter()
    for r in mc_rows:
        md = r.get("suite_metadata") or {}
        if "replicate_id" in md:
            rep_stats[int(md["replicate_id"])].append(bool(r.get("requirements_passed")))
        band = str(
            md.get("sea_state_band") or f"SS{(r.get('asds_metrics') or {}).get('sea_state', 3)}"
        )
        ss_stats[band].append(r)
        if not r.get("requirements_passed"):
            for fc in r.get("failed_criteria") or [r.get("outcome", "unknown")]:
                fail_reasons[str(fc)] += 1

    lines: list[str] = [
        "# DM100 3D v2.3.0 — Autonomous Spaceport Drone Ship (ASDS) 6DOF Ocean Landing V&V Report",
        "",
        "## 1. Executive Summary & Go/No-Go Release Gates",
        "",
        "All full-flight simulations were executed on free Kaggle CPU workers "
        "(`dm100-3d-cpu-worker-0..3`, `enable_gpu=false`, ISO C++20 `cpp_full` engine "
        "with strict IEEE-754 float64).",
        "",
        "| Suite | Cases | Passed | Pass Rate | 1-Sided 95% CP LCB | Catastrophic | Gate Status |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        f"| `mc-asds` (SS2-SS4, 10x50 LHS) | {mc_n} | {mc_k} | {100.0 * mc_k / mc_n:.2f}% | "
        f"{mc_lcb:.2f}% | {mc_cat} | "
        f"{'PASS' if (mc_k / mc_n >= 0.98 and mc_lcb >= 96.5 and mc_cat == 0) else 'CHECK'} |",
        f"| `edge-asds` (SS2-SS4 nominal/fault/auto) | {len(ea_ss24)} | {ea_ss24_pass} | "
        f"{100.0 * ea_ss24_pass / max(len(ea_ss24), 1):.2f}% | — | "
        f"{sum(1 for r in ea_ss24 if r.get('catastrophic_failure'))} | "
        f"{'PASS' if ea_ss24_pass / max(len(ea_ss24), 1) >= 0.95 else 'CHECK'} |",
        f"| `edge-asds` (SS5 extreme stress) | {len(ea_ss5)} | {ea_ss5_pass} | "
        f"{100.0 * ea_ss5_pass / max(len(ea_ss5), 1):.1f}% | — | "
        f"{sum(1 for r in ea_ss5 if r.get('catastrophic_failure'))} | Diagnostic |",
        f"| `asds-envelope` (10 Hs x 5 Wind) | {len(env_rows)} | {env_pass} | "
        f"{100.0 * env_pass / max(len(env_rows), 1):.1f}% | — | "
        f"{sum(1 for r in env_rows if r.get('catastrophic_failure'))} | Boundary Map |",
        f"| `edge-v2` (RTLS Non-Regression) | {len(ev2_rows)} | {ev2_pass} | "
        f"{100.0 * ev2_pass / max(len(ev2_rows), 1):.2f}% | — | "
        f"{sum(1 for r in ev2_rows if r.get('catastrophic_failure'))} | "
        f"{'PASS' if ev2_pass >= 47 else 'CHECK'} |",
        "",
        "### Key ASDS Touchdown Performance (`mc-asds` Passed Cases)",
        "",
        f"- **Deck-Relative CEP50**: `{_percentile(mc_errs, 50.0):.4f} m` "
        f"(P95: `{_percentile(mc_errs, 95.0):.4f} m`, "
        f"Max: `{max(mc_errs) if mc_errs else 0.0:.4f} m`, Spec <= `2.00 m`)",
        f"- **Deck-Relative Normal Speed Vz**: Median `{_percentile(mc_vz, 50.0):.3f} m/s`, "
        f"P95 `{_percentile(mc_vz, 95.0):.3f} m/s` (Spec <= `1.50 m/s`)",
        f"- **Deck-Relative Touchdown Tilt**: Median `{_percentile(mc_tilt, 50.0):.3f} deg`, "
        f"P95 `{_percentile(mc_tilt, 95.0):.3f} deg` (Spec <= `3.00 deg`)",
        f"- **Mean Simulation Wall Time (`cpp_full`)**: `{float(np.mean(mc_wall)):.2f} s/flight`",
        f"- **Total `edge-asds` Catastrophic Count**: `{ea_cat}`",
        "",
        "## 2. Sea State Breakdown (`mc-asds`, N=500)",
        "",
        "| Sea State | Hs Range | Cases | Passed | Pass Rate | "
        "95% CP LCB | CEP50 [m] | P95 Err [m] |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    ss_ranges = {"SS2": "0.50-1.00 m", "SS3": "1.00-1.75 m", "SS4": "1.75-2.50 m"}
    for band in ("SS2", "SS3", "SS4"):
        rows = ss_stats.get(band, [])
        n = len(rows)
        k = sum(1 for r in rows if r.get("requirements_passed"))
        errs = [
            float(r["position_error_m"])
            for r in rows
            if r.get("requirements_passed") and r.get("position_error_m") is not None
        ]
        lines.append(
            f"| {band} | {ss_ranges[band]} | {n} | {k} | {100.0 * k / max(n, 1):.2f}% | "
            f"{100.0 * clopper_pearson_lcb(k, n):.2f}% | {_percentile(errs, 50.0):.4f} | "
            f"{_percentile(errs, 95.0):.4f} |"
        )

    lines.extend(["", "## 3. Charts", ""])
    for cname in charts:
        lines.append(f"![{cname}](charts/{cname})")
        lines.append("")

    if fail_reasons:
        lines.extend(["## 4. Residual Failure Forensics (`mc-asds`)", ""])
        for reason, cnt in fail_reasons.most_common():
            lines.append(f"- `{reason}`: {cnt}")
        lines.append("")

    lines.extend(["## 5. `edge-asds` Case-by-Case Summary (32 Cases)", ""])
    lines.append(
        "| Scenario | Mode | Outcome | Pass | Rel Err [m] | "
        "Rel Vz [m/s] | Rel Tilt [deg] | Deck Tilt [deg] |"
    )
    lines.append("| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: |")
    for r in ea_rows:
        am = r.get("asds_metrics") or {}
        pe = r.get("position_error_m")
        vz = r.get("vertical_foot_speed_m_s")
        tl = r.get("tilt_deg")
        dt = am.get("touchdown_deck_tilt_deg")
        lines.append(
            f"| `{r['scenario']}` | {r.get('mission_mode', 'ASDS')} | `{r.get('outcome')}` | "
            f"{'PASS' if r.get('requirements_passed') else 'FAIL'} | "
            f"{f'{pe:.3f}' if isinstance(pe, (int, float)) else '—'} | "
            f"{f'{vz:.3f}' if isinstance(vz, (int, float)) else '—'} | "
            f"{f'{tl:.2f}' if isinstance(tl, (int, float)) else '—'} | "
            f"{f'{dt:.2f}' if isinstance(dt, (int, float)) else '—'} |"
        )

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {args.out_md} and {len(charts)} charts -> {args.charts_dir}")


if __name__ == "__main__":
    main()
