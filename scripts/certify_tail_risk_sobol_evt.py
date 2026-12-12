"""B12 Sobol Global Sensitivity Analysis & GPD Extreme Value Theory Tail-Risk Certifier.

Provides:
  1. Saltelli / Jansen Sobol Global Sensitivity Analysis (`generate_saltelli_matrices`,
     `compute_sobol_jansen`) with 95% bootstrap confidence intervals for first-order `S_i`
     and total-order `S_Ti`.
  2. Observational LHS sensitivity screening (`estimate_sensitivity_from_mc_records`) directly
     from `evaluate_3d.py` Monte Carlo report JSONs (`suite_metadata["x_disp"]`).
  3. Peaks-Over-Threshold Generalized Pareto Distribution (GPD) Extreme Value Theory
     (`fit_gpd_evt_tail`) estimating `10^-4` / `10^-6` return levels, tail exceedance
     probability `P_f`, bootstrap upper confidence bounds, and exact Clopper-Pearson
     binomial upper bounds (`clopper_pearson_upper`).
  4. Publication-grade Oxford Navy (`#002147`) visual report generator (`plot_sobol_evt_report`)
     using `d:/Projects/Portfolio-Cloudflare/source/scripts/project_chart_theme.py`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta as beta_dist
from scipy.stats import genpareto, qmc, rankdata

OXFORD_NAVY_FALLBACK = {
    "primary": "#002147",
    "primary_dark": "#001630",
    "secondary": "#2D537B",
    "canvas": "#F4F6F9",
    "surface": "#FFFFFF",
    "border": "#CDD8E4",
    "ink": "#002147",
    "muted": "#556473",
    "highlight_bg": "#E8EFF6",
    "banner_bg": "#002147",
    "banner_text": "#E9F1FA",
    "series": ("#002147", "#2D537B", "#1F5A3D", "#9A3412"),
}


@dataclass
class SobolIndexRow:
    """First-order and total-order Sobol sensitivity estimate for one input parameter."""

    name: str
    s1: float
    s1_ci_lo: float
    s1_ci_hi: float
    st: float
    st_ci_lo: float
    st_ci_hi: float


@dataclass
class SobolResult:
    """Structured Sobol Global Sensitivity Analysis output."""

    n_base: int
    dim: int
    total_variance: float
    indices: list[SobolIndexRow]


@dataclass
class GpdEvtResult:
    """Peaks-Over-Threshold GPD Extreme Value Theory + Clopper-Pearson tail certification."""

    metric_name: str
    n_samples: int
    spec_limit: float
    lower_tail: bool
    threshold_u: float
    n_exceedances: int
    tail_fraction: float
    gpd_shape_xi: float
    gpd_scale_sigma: float
    empirical_failures: int
    empirical_fail_rate: float
    clopper_pearson_95_upper: float
    gpd_fail_prob: float
    gpd_fail_prob_95_upper: float
    return_level_1e4: float
    return_level_1e6: float
    return_level_1e6_95_bound: float
    finite_upper_endpoint: float | None


def generate_saltelli_matrices(
    n_base: int,
    dim: int,
    *,
    seed: int = 202665,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[NDArray[np.float64]]]:
    """Generate quasi-random Saltelli `(A, B, AB_list)` matrices on `[0, 1]^d`."""
    if n_base < 8 or dim < 1:
        raise ValueError("n_base must be >= 8 and dim >= 1")
    sampler = qmc.Sobol(d=2 * dim, scramble=True, seed=int(seed))
    # Draw next power of two >= n_base when possible to preserve Sobol balance, then slice.
    m_pow = int(np.ceil(np.log2(max(n_base, 2))))
    raw = sampler.random_base2(m=m_pow) if (1 << m_pow) == n_base else sampler.random(n=n_base)
    mat_a = np.clip(raw[:, :dim], 1e-9, 1.0 - 1e-9)
    mat_b = np.clip(raw[:, dim:], 1e-9, 1.0 - 1e-9)
    ab_list: list[NDArray[np.float64]] = []
    for j in range(dim):
        ab = mat_a.copy()
        ab[:, j] = mat_b[:, j]
        ab_list.append(ab)
    return mat_a, mat_b, ab_list


def _jansen_indices(
    ya: NDArray[np.float64],
    yb: NDArray[np.float64],
    yab_mat: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Jansen (1999) / Saltelli (2010) minimum-variance Sobol S1 and ST estimators."""
    y_all = np.concatenate([ya, yb])
    var_y = float(np.var(y_all, ddof=1))
    if var_y <= 1e-18:
        d = yab_mat.shape[0]
        return np.zeros(d, dtype=np.float64), np.zeros(d, dtype=np.float64), 0.0
    # First-order Jansen: S_i = 1 - mean((y_B - y_AB^i)^2) / (2 * Var(Y))
    diff_b = yb[None, :] - yab_mat
    s1 = 1.0 - np.mean(diff_b * diff_b, axis=1) / (2.0 * var_y)
    # Total-order Jansen: S_Ti = mean((y_A - y_AB^i)^2) / (2 * Var(Y))
    diff_a = ya[None, :] - yab_mat
    st = np.mean(diff_a * diff_a, axis=1) / (2.0 * var_y)
    return s1, st, var_y


def compute_sobol_jansen(
    y_a: NDArray[np.float64],
    y_b: NDArray[np.float64],
    y_ab_list: list[NDArray[np.float64]],
    names: list[str] | tuple[str, ...],
    *,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 202665,
) -> SobolResult:
    """Compute Jansen first-order `S_i` and total-order `S_Ti` with bootstrap CIs."""
    ya = np.asarray(y_a, dtype=np.float64).ravel()
    yb = np.asarray(y_b, dtype=np.float64).ravel()
    dim = len(y_ab_list)
    if len(names) != dim:
        raise ValueError(f"names length ({len(names)}) != len(y_ab_list) ({dim})")
    if ya.shape != yb.shape:
        raise ValueError("y_a and y_b must have identical length")
    n_base = ya.shape[0]
    yab_mat = np.vstack([np.asarray(arr, dtype=np.float64).ravel() for arr in y_ab_list])
    if yab_mat.shape != (dim, n_base):
        raise ValueError("Each y_ab array must match length of y_a")

    s1_pt, st_pt, var_y = _jansen_indices(ya, yb, yab_mat)

    rng = np.random.default_rng(int(seed))
    s1_boot = np.empty((n_boot, dim), dtype=np.float64)
    st_boot = np.empty((n_boot, dim), dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_base, size=n_base)
        sb1, sbt, _ = _jansen_indices(ya[idx], yb[idx], yab_mat[:, idx])
        s1_boot[b] = sb1
        st_boot[b] = sbt

    q_lo = 100.0 * (0.5 * alpha)
    q_hi = 100.0 * (1.0 - 0.5 * alpha)
    rows: list[SobolIndexRow] = []
    for j, nm in enumerate(names):
        rows.append(
            SobolIndexRow(
                name=str(nm),
                s1=float(s1_pt[j]),
                s1_ci_lo=float(np.percentile(s1_boot[:, j], q_lo)),
                s1_ci_hi=float(np.percentile(s1_boot[:, j], q_hi)),
                st=float(st_pt[j]),
                st_ci_lo=float(np.percentile(st_boot[:, j], q_lo)),
                st_ci_hi=float(np.percentile(st_boot[:, j], q_hi)),
            )
        )
    rows.sort(key=lambda r: r.st, reverse=True)
    return SobolResult(n_base=n_base, dim=dim, total_variance=var_y, indices=rows)


def estimate_sensitivity_from_mc_records(
    records: list[dict[str, Any]],
    *,
    metric_key: str = "min_safety_margin",
    n_bins: int = 8,
) -> list[dict[str, Any]]:
    """Observational Spearman + binned first-order Sobol screening from MC `x_disp` records."""
    valid_x: list[dict[str, float]] = []
    valid_y: list[float] = []
    for rec in records:
        md = rec.get("suite_metadata") or {}
        x_disp = md.get("x_disp")
        y_val = rec.get(metric_key)
        if isinstance(x_disp, dict) and y_val is not None and np.isfinite(float(y_val)):
            valid_x.append({str(k): float(v) for k, v in x_disp.items()})
            valid_y.append(float(y_val))
    if len(valid_y) < 12:
        return []

    y = np.asarray(valid_y, dtype=np.float64)
    y_var = float(np.var(y, ddof=1))
    y_rank = rankdata(y)
    y_rank_c = y_rank - np.mean(y_rank)
    y_rank_norm = float(np.linalg.norm(y_rank_c))

    names = sorted(valid_x[0].keys())
    out: list[dict[str, Any]] = []
    for nm in names:
        xv = np.array([row.get(nm, 0.0) for row in valid_x], dtype=np.float64)
        if float(np.std(xv)) <= 1e-12:
            continue
        xr = rankdata(xv)
        xr_c = xr - np.mean(xr)
        denom = float(np.linalg.norm(xr_c)) * y_rank_norm
        rho = float(np.dot(xr_c, y_rank_c) / denom) if denom > 1e-12 else 0.0

        # Binned E[Y | X_i] variance fraction (empirical first-order Sobol proxy)
        edges = np.quantile(xv, np.linspace(0.0, 1.0, n_bins + 1))
        edges = np.unique(edges)
        s1_bin = 0.0
        if len(edges) >= 3 and y_var > 1e-18:
            bin_ids = np.clip(np.digitize(xv, edges[1:-1], right=True), 0, len(edges) - 2)
            y_mean = float(np.mean(y))
            var_cond = 0.0
            for b in range(len(edges) - 1):
                mask = bin_ids == b
                cnt = int(np.sum(mask))
                if cnt > 0:
                    var_cond += (cnt / float(len(y))) * ((float(np.mean(y[mask])) - y_mean) ** 2)
            s1_bin = float(np.clip(var_cond / y_var, 0.0, 1.0))

        out.append(
            {
                "name": nm,
                "spearman_rho": rho,
                "r2_rank": rho * rho,
                "s1_binned_proxy": s1_bin,
                "n_samples": len(y),
            }
        )
    out.sort(key=lambda r: max(r["s1_binned_proxy"], r["r2_rank"]), reverse=True)
    return out


def clopper_pearson_upper(
    k_fail: int,
    n_total: int,
    *,
    confidence: float = 0.95,
) -> float:
    """Exact one-sided Clopper-Pearson binomial upper bound on failure probability."""
    if n_total <= 0:
        raise ValueError("n_total must be > 0")
    if k_fail < 0 or k_fail > n_total:
        raise ValueError("k_fail must be in [0, n_total]")
    if k_fail >= n_total:
        return 1.0
    return float(beta_dist.ppf(confidence, k_fail + 1, n_total - k_fail))


def _gpd_survival_at(
    excess: float,
    xi: float,
    sigma: float,
) -> float:
    if excess <= 0.0:
        return 1.0
    if sigma <= 1e-15:
        return 0.0
    if abs(xi) < 1e-7:
        return float(np.exp(-excess / sigma))
    arg = 1.0 + xi * excess / sigma
    if arg <= 0.0:
        return 0.0
    return float(arg ** (-1.0 / xi))


def _gpd_return_level(
    u: float,
    zeta_u: float,
    xi: float,
    sigma: float,
    p_exceed: float,
) -> float:
    if p_exceed >= zeta_u:
        return float(u)
    ratio = zeta_u / max(p_exceed, 1e-15)
    if abs(xi) < 1e-7:
        return float(u + sigma * np.log(ratio))
    return float(u + (sigma / xi) * (ratio**xi - 1.0))


def fit_gpd_evt_tail(
    samples: NDArray[np.float64] | list[float],
    spec_limit: float,
    *,
    metric_name: str = "metric",
    lower_tail: bool = False,
    u_quantile: float = 0.85,
    n_boot: int = 200,
    confidence: float = 0.95,
    seed: int = 202665,
) -> GpdEvtResult:
    """Fit Peaks-Over-Threshold GPD tail and compute `10^-4`/`10^-6` return levels & `P_f`."""
    raw = np.asarray(samples, dtype=np.float64).ravel()
    raw = raw[np.isfinite(raw)]
    n = int(raw.shape[0])
    if n < 25:
        raise ValueError(f"Need >= 25 finite samples for POT GPD tail fit, got {n}")

    # Reflect lower-tail problems (e.g. min_safety_margin < 0) into standard upper-tail exceedances.
    z = -raw if lower_tail else raw
    z_lim = -float(spec_limit) if lower_tail else float(spec_limit)

    u = float(np.quantile(z, u_quantile))
    excesses = z[z > u] - u
    if excesses.shape[0] < 10:
        # Relax threshold slightly when ties cluster at high quantile
        idx_u = max(0, n - max(15, int(0.15 * n)))
        u = float(np.sort(z)[idx_u])
        excesses = z[z > u] - u
    n_exc = int(excesses.shape[0])
    zeta_u = n_exc / float(n)

    if n_exc < 5 or float(np.max(excesses)) <= 1e-12:
        xi_hat = 0.0
        sigma_hat = max(float(np.mean(excesses)) if n_exc > 0 else 1e-6, 1e-9)
    else:
        xi_raw, _loc, sigma_raw = genpareto.fit(excesses, floc=0.0)
        # Mild physical guardrail on extreme heavy-tail shape instability in small samples
        xi_hat = float(np.clip(xi_raw, -0.45, 0.75))
        sigma_hat = max(float(sigma_raw), 1e-9)

    k_fail = int(np.sum(z > z_lim))
    emp_rate = k_fail / float(n)
    cp_upper = clopper_pearson_upper(k_fail, n, confidence=confidence)

    if z_lim <= u:
        pf_hat = emp_rate
    else:
        pf_hat = float(zeta_u * _gpd_survival_at(z_lim - u, xi_hat, sigma_hat))

    rl_1e4_z = _gpd_return_level(u, zeta_u, xi_hat, sigma_hat, 1e-4)
    rl_1e6_z = _gpd_return_level(u, zeta_u, xi_hat, sigma_hat, 1e-6)
    endpoint_z: float | None = float(u - sigma_hat / xi_hat) if xi_hat < -1e-6 else None

    rng = np.random.default_rng(int(seed))
    boot_pf = np.empty(n_boot, dtype=np.float64)
    boot_rl6 = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        zb = z[rng.integers(0, n, size=n)]
        ub = float(np.quantile(zb, u_quantile))
        exb = zb[zb > ub] - ub
        if exb.shape[0] < 6 or float(np.max(exb)) <= 1e-12:
            boot_pf[b] = float(np.mean(zb > z_lim))
            boot_rl6[b] = float(np.max(zb))
            continue
        try:
            xib, _, sigb = genpareto.fit(exb, floc=0.0)
            xib = float(np.clip(xib, -0.45, 0.75))
            sigb = max(float(sigb), 1e-9)
            zb_rate = exb.shape[0] / float(n)
            boot_pf[b] = (
                float(np.mean(zb > z_lim))
                if z_lim <= ub
                else float(zb_rate * _gpd_survival_at(z_lim - ub, xib, sigb))
            )
            boot_rl6[b] = _gpd_return_level(ub, zb_rate, xib, sigb, 1e-6)
        except Exception:
            boot_pf[b] = pf_hat
            boot_rl6[b] = rl_1e6_z

    pf_upper = float(np.quantile(boot_pf, confidence))
    rl6_bound_z = float(np.quantile(boot_rl6, confidence))

    sign = -1.0 if lower_tail else 1.0
    return GpdEvtResult(
        metric_name=metric_name,
        n_samples=n,
        spec_limit=float(spec_limit),
        lower_tail=lower_tail,
        threshold_u=float(sign * u),
        n_exceedances=n_exc,
        tail_fraction=float(zeta_u),
        gpd_shape_xi=xi_hat,
        gpd_scale_sigma=sigma_hat,
        empirical_failures=k_fail,
        empirical_fail_rate=emp_rate,
        clopper_pearson_95_upper=cp_upper,
        gpd_fail_prob=pf_hat,
        gpd_fail_prob_95_upper=max(pf_hat, pf_upper),
        return_level_1e4=float(sign * rl_1e4_z),
        return_level_1e6=float(sign * rl_1e6_z),
        return_level_1e6_95_bound=float(sign * rl6_bound_z),
        finite_upper_endpoint=(float(sign * endpoint_z) if endpoint_z is not None else None),
    )


def _apply_oxford_navy_theme() -> dict[str, Any]:
    """Load Oxford Navy `#002147` palette from portfolio theme helper (with safe fallback)."""
    theme_script = Path(r"d:\Projects\Portfolio-Cloudflare\source\scripts\project_chart_theme.py")
    if theme_script.exists():
        try:
            spec = importlib.util.spec_from_file_location("project_chart_theme", theme_script)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                pal = mod.EXISTING_THEMES["rocket"]
                mod.apply_matplotlib_theme(pal)
                return {
                    "primary": pal.primary,
                    "primary_dark": pal.primary_dark,
                    "secondary": pal.secondary,
                    "canvas": pal.canvas,
                    "surface": pal.surface,
                    "border": pal.border,
                    "ink": pal.ink,
                    "muted": pal.muted,
                    "highlight_bg": pal.highlight_bg,
                    "banner_bg": pal.banner_bg,
                    "banner_text": pal.banner_text,
                    "series": pal.series,
                }
        except Exception:
            pass
    import matplotlib as mpl
    from cycler import cycler

    pal = OXFORD_NAVY_FALLBACK
    mpl.rcParams.update(
        {
            "figure.facecolor": pal["canvas"],
            "axes.facecolor": pal["surface"],
            "axes.edgecolor": pal["border"],
            "axes.labelcolor": pal["ink"],
            "axes.titlecolor": pal["ink"],
            "axes.titleweight": "bold",
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": cycler(color=list(pal["series"])),
            "grid.color": pal["border"],
            "grid.alpha": 0.65,
            "xtick.color": pal["muted"],
            "ytick.color": pal["muted"],
        }
    )
    return pal


def plot_sobol_evt_report(
    evt_result: GpdEvtResult,
    samples: NDArray[np.float64] | list[float],
    *,
    sobol_result: SobolResult | None = None,
    mc_sensitivity: list[dict[str, Any]] | None = None,
    out_path: Path,
    title: str = "DM100-R v6.5 Sobol Global Sensitivity and GPD Tail Risk",
) -> Path:
    """Render Oxford Navy `#002147` publication figure with Sobol GSA and GPD EVT return levels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pal = _apply_oxford_navy_theme()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=160)
    fig.patch.set_facecolor(pal["canvas"])
    fig.suptitle(title, fontsize=13.5, fontweight="bold", color=pal["ink"], y=0.97)

    # Panel 1: Sobol S1/ST or Observational LHS Sensitivity Ranking
    if sobol_result is not None and sobol_result.indices:
        top = sobol_result.indices[:10][::-1]
        y_pos = np.arange(len(top))
        h = 0.36
        st_vals = [r.st for r in top]
        s1_vals = [r.s1 for r in top]
        st_err = [
            [max(0.0, r.st - r.st_ci_lo) for r in top],
            [max(0.0, r.st_ci_hi - r.st) for r in top],
        ]
        ax_l.barh(
            y_pos + h / 2,
            st_vals,
            height=h,
            xerr=st_err,
            color=pal["primary"],
            alpha=0.92,
            ecolor=pal["muted"],
            capsize=2.5,
            label="Total-Order Sobol S_Ti",
        )
        ax_l.barh(
            y_pos - h / 2,
            s1_vals,
            height=h,
            color=pal["secondary"],
            alpha=0.82,
            label="First-Order Sobol S_i",
        )
        ax_l.set_yticks(y_pos)
        ax_l.set_yticklabels([r.name for r in top], fontsize=8.5)
        ax_l.set_xlabel("Sobol Variance Index (95% Bootstrap CI)")
        ax_l.set_title("Global Sensitivity Ranking (Jansen Estimator)")
        ax_l.legend(
            loc="lower right",
            frameon=True,
            facecolor=pal["surface"],
            edgecolor=pal["border"],
        )
    elif mc_sensitivity:
        top_mc = mc_sensitivity[:10][::-1]
        y_pos = np.arange(len(top_mc))
        h = 0.36
        ax_l.barh(
            y_pos + h / 2,
            [float(r["s1_binned_proxy"]) for r in top_mc],
            height=h,
            color=pal["primary"],
            label="Binned Main Effect Proxy S_i",
        )
        ax_l.barh(
            y_pos - h / 2,
            [float(r["r2_rank"]) for r in top_mc],
            height=h,
            color=pal["secondary"],
            label="Rank R^2 (Spearman^2)",
        )
        ax_l.set_yticks(y_pos)
        ax_l.set_yticklabels([str(r["name"]) for r in top_mc], fontsize=8.5)
        ax_l.set_xlabel("Explained Variance Fraction")
        ax_l.set_title("Observational LHS Sensitivity Ranking")
        ax_l.legend(
            loc="lower right",
            frameon=True,
            facecolor=pal["surface"],
            edgecolor=pal["border"],
        )
    else:
        ax_l.text(
            0.5,
            0.5,
            "No Sobol or LHS sensitivity inputs provided",
            ha="center",
            va="center",
            color=pal["muted"],
        )
        ax_l.set_title("Sensitivity Panel")

    # Panel 2: POT GPD Tail Return-Level Extrapolation to 10^-6
    raw = np.asarray(samples, dtype=np.float64).ravel()
    raw = raw[np.isfinite(raw)]
    z = -raw if evt_result.lower_tail else raw
    u_z = -evt_result.threshold_u if evt_result.lower_tail else evt_result.threshold_u
    exc_sorted = np.sort(z[z > u_z])
    n_tot = len(z)
    n_exc = len(exc_sorted)
    sign = -1.0 if evt_result.lower_tail else 1.0

    if n_exc > 0:
        ranks = np.arange(n_exc, 0, -1, dtype=np.float64)
        p_emp = (ranks - 0.5) / float(n_tot)
        ax_r.scatter(
            1.0 / p_emp,
            sign * exc_sorted,
            s=18,
            color=pal["secondary"],
            alpha=0.80,
            zorder=4,
            label="Empirical Tail Exceedances",
        )

    p_grid = np.logspace(np.log10(max(evt_result.tail_fraction, 1e-2)), -6.0, 200)
    rl_grid = np.array(
        [
            sign
            * _gpd_return_level(
                u_z,
                max(evt_result.tail_fraction, 1e-4),
                evt_result.gpd_shape_xi,
                evt_result.gpd_scale_sigma,
                float(p_val),
            )
            for p_val in p_grid
        ],
        dtype=np.float64,
    )
    ax_r.plot(
        1.0 / p_grid,
        rl_grid,
        color=pal["primary"],
        linewidth=2.2,
        zorder=5,
        label="POT GPD Return Level Curve",
    )
    ax_r.axhline(
        evt_result.spec_limit,
        color=pal["series"][3],
        linestyle="--",
        linewidth=1.8,
        label=f"Spec Limit ({evt_result.spec_limit:.3g})",
    )
    ax_r.set_xscale("log")
    ax_r.set_xlabel("Return Period 1 / P_exceed (Flights)")
    ax_r.set_ylabel(evt_result.metric_name)
    ax_r.set_title("Extreme Value Theory GPD Tail Extrapolation (to 1e-6)")

    summary_txt = (
        f"N = {evt_result.n_samples} | GPD xi = {evt_result.gpd_shape_xi:+.3f}\n"
        f"P_f (GPD) = {evt_result.gpd_fail_prob:.2e} "
        f"(95% UCB {evt_result.gpd_fail_prob_95_upper:.2e})\n"
        f"Clopper-Pearson 95% UCB = {evt_result.clopper_pearson_95_upper:.2e}\n"
        f"RL(1e-6) = {evt_result.return_level_1e6:.3g}"
    )
    if not evt_result.lower_tail:
        box_x, box_y, box_va, box_ha = 0.03, 0.04, "bottom", "left"
    elif evt_result.gpd_shape_xi <= 0.1:
        # Concave/diagonal lower-tail decay leaves the upper-right quadrant completely clear.
        box_x, box_y, box_va, box_ha = 0.97, 0.96, "top", "right"
    else:
        # Steep far-right plunge leaves the middle-left quadrant completely clear.
        box_x, box_y, box_va, box_ha = 0.03, 0.46, "center", "left"
    ax_r.text(
        box_x,
        box_y,
        summary_txt,
        transform=ax_r.transAxes,
        va=box_va,
        ha=box_ha,
        fontsize=8.2,
        color=pal["ink"],
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": pal["highlight_bg"],
            "edgecolor": pal["border"],
            "alpha": 0.94,
        },
    )
    ax_r.legend(
        loc="upper left" if not evt_result.lower_tail else "lower left",
        frameon=True,
        facecolor=pal["surface"],
        edgecolor=pal["border"],
        fontsize=8.5,
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=pal["canvas"])
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="B12 Sobol GSA and GPD Extreme Value Theory Tail-Risk Certifier"
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        required=True,
        help="Path to evaluate_3d.py report JSON containing per-case results",
    )
    parser.add_argument("--metric", type=str, default="min_safety_margin")
    parser.add_argument("--spec-limit", type=float, default=0.0)
    parser.add_argument(
        "--lower-tail",
        action="store_true",
        help="Analyze lower tail X < spec_limit (default True when metric == min_safety_margin)",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-png", type=Path, default=None)
    parser.add_argument(
        "--title",
        type=str,
        default="DM100-R v7.0 Sobol Global Sensitivity and GPD Tail Risk",
    )
    args = parser.parse_args()

    payload = json.loads(args.report_json.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = list(payload.get("results") or [])
    vals = [
        float(r[args.metric])
        for r in records
        if r.get(args.metric) is not None and np.isfinite(float(r[args.metric]))
    ]
    lower_tail = bool(args.lower_tail or args.metric == "min_safety_margin")
    evt = fit_gpd_evt_tail(
        vals,
        args.spec_limit,
        metric_name=args.metric,
        lower_tail=lower_tail,
    )
    sens = estimate_sensitivity_from_mc_records(records, metric_key=args.metric)

    out_obj = {
        "source_report": str(args.report_json),
        "evt_tail": asdict(evt),
        "lhs_sensitivity_top15": sens[:15],
    }
    print(
        f"[EVT-GPD] metric={evt.metric_name} N={evt.n_samples} "
        f"P_f={evt.gpd_fail_prob:.3e} (95% UCB {evt.gpd_fail_prob_95_upper:.3e}) "
        f"CP95={evt.clopper_pearson_95_upper:.3e} RL(1e-6)={evt.return_level_1e6:.4g}"
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    if args.out_png is not None:
        plot_sobol_evt_report(
            evt, vals, mc_sensitivity=sens, out_path=args.out_png, title=args.title
        )
        print(f"Saved Sobol + EVT chart to {args.out_png}")


if __name__ == "__main__":
    main()
