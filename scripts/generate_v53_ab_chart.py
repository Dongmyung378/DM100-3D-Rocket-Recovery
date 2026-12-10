"""Generate DM100-R v5.2.0 vs v5.3.0 Controlled A/B Engineering Trade Chart.

Follows the workspace Oxford Navy (#002147) project chart theme with zero middle dots
and non-overlapping exterior legends. Reads the frozen v5.2.0 12,360-flight baseline
summary and the certified v5.3.0 Single-SHA archives in `docs/results/`.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "docs" / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

# Exact Oxford Navy Blue palette matching Portfolio-Cloudflare project_chart_theme.py ("rocket")
PALETTE = {
    "primary": "#002147",
    "primary_dark": "#001630",
    "secondary": "#2D537B",
    "accent_green": "#1F5A3D",
    "accent_rust": "#9A3412",
    "canvas": "#F4F6F9",
    "surface": "#FFFFFF",
    "border": "#CDD8E4",
    "ink": "#002147",
    "muted": "#556473",
    "highlight_bg": "#E8EFF6",
    "banner_bg": "#002147",
    "banner_text": "#E9F1FA",
    "baseline_bar": "#94A7BC",
}

# Frozen v5.2.0 Single-SHA (562c0b8) 12,360-flight certified baseline medians/percentiles
V520_BASELINE: dict[str, dict[str, float]] = {
    "mc_10000": {
        "eb_p50": 34.72,
        "lb_p50": 25.78,
        "s1rem_p50": 3766.6,
        "tps_p50": 845.2,
        "tps_max": 965.4,
        "pos_p50": 0.0602,
        "pos_p99": 0.1985,
    },
    "mc_asds_wet_2000": {
        "eb_p50": 46.00,
        "lb_p50": 32.98,
        "s1rem_p50": 5387.7,
        "tps_p50": 1023.9,
        "tps_max": 1068.7,
        "pos_p50": 0.1494,
        "pos_p99": 0.9032,
    },
    "fault_mc_160": {
        "eb_p50": 34.80,
        "lb_p50": 31.68,
        "s1rem_p50": 3527.3,
        "tps_p50": 849.0,
        "tps_max": 884.7,
        "pos_p50": 0.0531,
        "pos_p99": 0.1539,
    },
    "fault_sensor_120": {
        "eb_p50": 34.92,
        "lb_p50": 26.76,
        "s1rem_p50": 3740.7,
        "tps_p50": 844.0,
        "tps_max": 930.0,
        "pos_p50": 0.0631,
        "pos_p99": 0.1343,
    },
    "edge_v2": {
        "eb_p50": 36.26,
        "lb_p50": 30.70,
        "s1rem_p50": 3634.5,
        "tps_p50": 851.1,
        "tps_max": 972.7,
        "pos_p50": 0.0219,
        "pos_p99": 0.1931,
    },
    "edge_asds": {
        "eb_p50": 45.80,
        "lb_p50": 32.62,
        "s1rem_p50": 5452.5,
        "tps_p50": 1030.7,
        "tps_max": 1067.5,
        "pos_p50": 0.0902,
        "pos_p99": 0.3249,
    },
}


def _phase_dur(rec: dict[str, Any], key: str) -> float | None:
    ph = (rec.get("phases") or {}).get(key)
    if ph is None:
        return None
    if isinstance(ph, dict):
        if "duration_s" in ph:
            return float(ph["duration_s"])
        return float(ph.get("end_s", 0.0)) - float(ph.get("start_s", 0.0))
    return float(ph)


def _extract_suite_metrics(path: Path) -> dict[str, float]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    res = data.get("results", [])
    n = len(res)
    passed = sum(1 for r in res if r.get("requirements_passed"))
    cat = sum(1 for r in res if r.get("catastrophic_failure"))
    landed = [
        r
        for r in res
        if r.get("requirements_passed")
        and r.get("position_error_m") is not None
        and str(r.get("outcome", "")) not in {"pad_abort", "splashdown_abort"}
    ]
    eb = [x for x in (_phase_dur(r, "entry_burn") for r in landed) if x is not None]
    lb = [x for x in (_phase_dur(r, "landing_burn") for r in landed) if x is not None]
    rem = [float(r["main_remaining_kg"]) for r in landed if r.get("main_remaining_kg") is not None]
    tps = [
        float((r.get("v32_realism_metrics") or {}).get("peak_tps_temp_k") or 0.0) for r in landed
    ]
    pos = [float(r["position_error_m"]) for r in landed]
    roll = [float(r.get("peak_roll_deg") or 0.0) for r in landed]
    return {
        "n": float(n),
        "passed": float(passed),
        "cat": float(cat),
        "eb_p50": float(np.median(eb)) if eb else 0.0,
        "lb_p50": float(np.median(lb)) if lb else 0.0,
        "s1rem_p50": float(np.median(rem)) if rem else 0.0,
        "tps_p50": float(np.median(tps)) if tps else 0.0,
        "tps_max": float(np.max(tps)) if tps else 0.0,
        "pos_p50": float(np.median(pos)) if pos else 0.0,
        "pos_p99": float(np.percentile(pos, 99)) if pos else 0.0,
        "roll_max": float(np.max(roll)) if roll else 0.0,
    }


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PALETTE["surface"])
    ax.grid(axis="y", color=PALETTE["border"], linestyle=":", linewidth=0.9, alpha=0.85)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PALETTE["border"])
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=PALETTE["muted"], labelsize=8.4)


def generate_ab_chart(sha_short: str = "a0705f4", out_path: Path | None = None) -> Path:
    if out_path is None:
        out_path = CHARTS_DIR / "dm100r_v53_ab_trade_analysis.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    suite_files = {
        "mc_10000": RESULTS_DIR / "validation_3d_dm100r_mc_10000.json.gz",
        "mc_asds_wet_2000": RESULTS_DIR / "validation_3d_dm100r_mc_asds_wet_2000.json.gz",
        "fault_mc_160": RESULTS_DIR / "validation_3d_dm100r_fault_mc_160.json.gz",
        "fault_sensor_120": RESULTS_DIR / "validation_3d_dm100r_fault_sensor_120.json.gz",
        "edge_v2": RESULTS_DIR / "validation_3d_dm100r_edge_v2.json.gz",
        "edge_asds": RESULTS_DIR / "validation_3d_dm100r_edge_asds.json.gz",
    }
    v53 = {k: _extract_suite_metrics(p) for k, p in suite_files.items()}
    tot_n = int(sum(m["n"] for m in v53.values()))
    tot_pass = int(sum(m["passed"] for m in v53.values()))
    tot_cat = int(sum(m["cat"] for m in v53.values()))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": PALETTE["border"],
            "axes.labelcolor": PALETTE["ink"],
            "text.color": PALETTE["ink"],
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.2), dpi=180)
    fig.patch.set_facecolor(PALETTE["canvas"])

    # High-contrast Oxford Navy top summary banner
    banner_ax = fig.add_axes([0.025, 0.915, 0.95, 0.068])
    banner_ax.set_facecolor(PALETTE["banner_bg"])
    banner_ax.set_xticks([])
    banner_ax.set_yticks([])
    for sp in banner_ax.spines.values():
        sp.set_visible(False)
    banner_ax.text(
        0.018,
        0.64,
        (
            "DM100-R v5.2.0 vs v5.3.0 Controlled A/B Trade Analysis "
            "(12,360-Flight Single-SHA Certification)"
        ),
        color=PALETTE["banner_text"],
        fontsize=12.6,
        fontweight="bold",
        va="center",
        ha="left",
    )
    rtls_saved = v53["mc_10000"]["s1rem_p50"] - V520_BASELINE["mc_10000"]["s1rem_p50"]
    rtls_tps_d = v53["mc_10000"]["tps_p50"] - V520_BASELINE["mc_10000"]["tps_p50"]
    asds_cep_d = (
        100.0
        * (v53["mc_asds_wet_2000"]["pos_p99"] - V520_BASELINE["mc_asds_wet_2000"]["pos_p99"])
        / V520_BASELINE["mc_asds_wet_2000"]["pos_p99"]
    )
    pass_pct = 100.0 * tot_pass / max(tot_n, 1)
    banner_ax.text(
        0.018,
        0.24,
        (
            f"Certified SHA {sha_short} | {tot_pass:,} / {tot_n:,} PASS ({pass_pct:.2f}%) | "
            f"{tot_cat} Catastrophic | RTLS S1 Prop {rtls_saved:+.0f} kg | "
            f"RTLS TPS {rtls_tps_d:+.1f} K | Wet ASDS CEP99 {asds_cep_d:+.1f}%"
        ),
        color="#C9DCEF",
        fontsize=9.2,
        va="center",
        ha="left",
    )

    suites_order = [
        ("mc_10000", "RTLS 10k\n(Full-Realism)"),
        ("fault_mc_160", "Fault MC 160\n(EO / Fin-Jam)"),
        ("fault_sensor_120", "Sensor + SSO\n(120 Flights)"),
        ("edge_v2", "RTLS Corners\n(48 Flights)"),
        ("mc_asds_wet_2000", "Wet ASDS 2k\n(288 km SS4)"),
    ]
    x = np.arange(len(suites_order))
    labels = [lbl for _, lbl in suites_order]
    w = 0.36

    # Panel A: Supersonic Entry Burn Duration (s)
    ax = axes[0, 0]
    _style_axis(ax)
    eb52 = [V520_BASELINE[k]["eb_p50"] for k, _ in suites_order]
    eb53 = [v53[k]["eb_p50"] for k, _ in suites_order]
    b1 = ax.bar(
        x - w / 2,
        eb52,
        w,
        label="v5.2.0 Baseline (Subsonic Entry Cutoff)",
        color=PALETTE["baseline_bar"],
        edgecolor=PALETTE["secondary"],
        linewidth=0.8,
    )
    b2 = ax.bar(
        x + w / 2,
        eb53,
        w,
        label="v5.3.0 Supersonic Entry Burn (Mach 1.5-1.9)",
        color=PALETTE["primary"],
        edgecolor=PALETTE["primary_dark"],
        linewidth=0.8,
    )
    for i, (y52, y53) in enumerate(zip(eb52, eb53, strict=True)):
        delta = y53 - y52
        ax.text(
            x[i] + w / 2,
            y53 + 0.65,
            f"{y53:.1f}s\n({delta:+.1f}s)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["primary"],
        )
        ax.text(
            x[i] - w / 2,
            y52 + 0.65,
            f"{y52:.1f}s",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=PALETTE["muted"],
        )
    ax.set_ylim(0, max(eb52) * 1.24)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0, fontweight="bold", color=PALETTE["ink"])
    ax.set_ylabel("Median Entry Burn Duration [s]", fontsize=9.0, fontweight="bold")
    ax.set_title(
        "A. Supersonic Entry Burn Cutoff Duration",
        fontsize=10.6,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=26,
    )
    ax.legend(
        handles=[b1, b2],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=7.8,
        frameon=False,
    )

    # Panel B: Stage 1 Methalox Reserve Saved (+kg) on RTLS/Fault/SSO Suites
    ax = axes[0, 1]
    _style_axis(ax)
    rtls_suites = suites_order[:4]
    xr = np.arange(len(rtls_suites))
    r_labels = [lbl for _, lbl in rtls_suites]
    rem52 = [V520_BASELINE[k]["s1rem_p50"] for k, _ in rtls_suites]
    rem53 = [v53[k]["s1rem_p50"] for k, _ in rtls_suites]
    b1 = ax.bar(
        xr - w / 2,
        rem52,
        w,
        label="v5.2.0 Median S1 Reserve",
        color=PALETTE["baseline_bar"],
        edgecolor=PALETTE["secondary"],
        linewidth=0.8,
    )
    b2 = ax.bar(
        xr + w / 2,
        rem53,
        w,
        label="v5.3.0 Median S1 Reserve",
        color=PALETTE["accent_green"],
        edgecolor="#133A27",
        linewidth=0.8,
    )
    for i, (y52, y53) in enumerate(zip(rem52, rem53, strict=True)):
        gain = y53 - y52
        ax.text(
            xr[i] + w / 2,
            y53 + 55.0,
            f"{y53:,.0f} kg\n({gain:+.0f} kg)",
            ha="center",
            va="bottom",
            fontsize=7.7,
            fontweight="bold",
            color=PALETTE["accent_green"],
        )
        ax.text(
            xr[i] - w / 2,
            y52 + 55.0,
            f"{y52:,.0f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=PALETTE["muted"],
        )
    ax.set_ylim(2800.0, max(rem53) * 1.18)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_labels, fontsize=8.1, fontweight="bold", color=PALETTE["ink"])
    ax.set_ylabel("Touchdown S1 Methalox Remaining [kg]", fontsize=9.0, fontweight="bold")
    ax.set_title(
        "B. Stage 1 Methalox Saved at Fixed 100t GLOW (1,500 kg @ 700 km)",
        fontsize=10.2,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=26,
    )
    ax.legend(
        handles=[b1, b2],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=7.8,
        frameon=False,
    )

    # Panel C: Peak Aft Base TPS Temperature (K) vs 1,550 K Thermal Limit
    ax = axes[1, 0]
    _style_axis(ax)
    tps52 = [V520_BASELINE[k]["tps_p50"] for k, _ in suites_order]
    tps53 = [v53[k]["tps_p50"] for k, _ in suites_order]
    b1 = ax.bar(
        x - w / 2,
        tps52,
        w,
        label="v5.2.0 Median Peak TPS",
        color=PALETTE["baseline_bar"],
        edgecolor=PALETTE["secondary"],
        linewidth=0.8,
    )
    b2 = ax.bar(
        x + w / 2,
        tps53,
        w,
        label="v5.3.0 Median Peak TPS",
        color=PALETTE["secondary"],
        edgecolor=PALETTE["primary"],
        linewidth=0.8,
    )
    lim_ln = ax.axhline(
        1550.0,
        color=PALETTE["accent_rust"],
        linestyle="--",
        linewidth=1.5,
        label="TPS Structural Limit (1,550 K)",
    )
    for i, (y52, y53) in enumerate(zip(tps52, tps53, strict=True)):
        dtps = y53 - y52
        ax.text(
            x[i] + w / 2,
            y53 + 18.0,
            f"{y53:.0f} K\n({dtps:+.1f} K)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=PALETTE["primary"],
        )
    ax.set_ylim(600.0, 1680.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0, fontweight="bold", color=PALETTE["ink"])
    ax.set_ylabel("Peak 5-Zone Aft Base TPS Temp [K]", fontsize=9.0, fontweight="bold")
    ax.set_title(
        "C. Aerothermal TPS Benefit from Shorter Retroplume Heating",
        fontsize=10.4,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=26,
    )
    ax.legend(
        handles=[b1, b2, lim_ln],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=7.4,
        frameon=False,
    )

    # Panel D: Terminal Precision (CEP99) across 12,000 Earth Flights vs 2.0 m Spec
    ax = axes[1, 1]
    _style_axis(ax)
    cep_keys = [
        ("mc_10000", "RTLS 10k\nCEP99"),
        ("fault_mc_160", "Fault 160\nCEP99"),
        ("fault_sensor_120", "Sensor+SSO\nCEP99"),
        ("mc_asds_wet_2000", "Wet ASDS 2k\nCEP99"),
    ]
    xc = np.arange(len(cep_keys))
    c_labels = [lbl for _, lbl in cep_keys]
    c52 = [V520_BASELINE[k]["pos_p99"] for k, _ in cep_keys]
    c53 = [v53[k]["pos_p99"] for k, _ in cep_keys]
    b1 = ax.bar(
        xc - w / 2,
        c52,
        w,
        label="v5.2.0 CEP99",
        color=PALETTE["baseline_bar"],
        edgecolor=PALETTE["secondary"],
        linewidth=0.8,
    )
    b2 = ax.bar(
        xc + w / 2,
        c53,
        w,
        label="v5.3.0 CEP99",
        color=PALETTE["primary"],
        edgecolor=PALETTE["primary_dark"],
        linewidth=0.8,
    )
    spec_ln = ax.axhline(
        2.0,
        color=PALETTE["accent_rust"],
        linestyle="--",
        linewidth=1.5,
        label="Touchdown Spec Limit (2.00 m)",
    )
    for i, (y52, y53) in enumerate(zip(c52, c53, strict=True)):
        ax.text(
            xc[i] - w / 2,
            y52 + 0.04,
            f"{y52:.2f}m",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=PALETTE["muted"],
        )
        ax.text(
            xc[i] + w / 2,
            y53 + 0.04,
            f"{y53:.2f}m",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE["primary"],
        )
    ax.set_ylim(0.0, 2.28)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=8.2, fontweight="bold", color=PALETTE["ink"])
    ax.set_ylabel("99th-Percentile Radial Touchdown Error [m]", fontsize=9.0, fontweight="bold")
    ax.set_title(
        "D. Certified Terminal Touchdown Precision (CEP99 vs 2.0 m Spec)",
        fontsize=10.3,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=26,
    )
    ax.legend(
        handles=[b1, b2, spec_ln],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=7.5,
        frameon=False,
    )

    fig.subplots_adjust(left=0.065, right=0.975, top=0.845, bottom=0.075, wspace=0.22, hspace=0.38)
    fig.savefig(out_path, dpi=180, facecolor=PALETTE["canvas"])
    plt.close(fig)
    print(f"[v5.3 A/B Chart] Saved {out_path}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DM100-R v5.2 vs v5.3 A/B trade chart.")
    parser.add_argument("--sha", default="a0705f4", help="Certified Single-SHA short hash.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output PNG path.")
    args = parser.parse_args()
    generate_ab_chart(sha_short=args.sha, out_path=args.out)


if __name__ == "__main__":
    main()
