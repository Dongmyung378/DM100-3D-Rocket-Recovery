"""L16.2 Adversarial Worst-Case Falsifier for DM100-R (CMA-ES & Subset Simulation).

Minimizes continuous normalized safety margin `min_safety_margin(u)` over high-leverage
dispersion spaces `u in [0, 1]^d` to hunt for rare failure modes and boundary counterexamples:
  1. `CmaEsFalsifier`: pure-NumPy Hansen (2016) `(mu/mu_w, lambda)` CMA-ES on `[0, 1]^d`.
  2. `SubsetSimulationFalsifier`: Au & Beck (2001) Subset Simulation with Modified
     Metropolis-Hastings MCMC in standard normal space, estimating rare-event failure
     probability `P(g(u) <= threshold)` while logging worst-case counterexamples.

CLI usage:
    python scripts/falsify_worst_case.py --mode rtls --method both --budget 60 --out-json out.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from math import cos, log, radians, sin, sqrt
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from dm100_3d.config import (
    DM100R_V60_ASDS_ANCHOR_XY_M,
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
)
from dm100_3d.gnc.mekf import SensorConfig3D
from dm100_3d.physics import Atmosphere3DSettings, Wind3DConfig
from dm100_3d.sim_3d import Disturbances3D, Scenario3D, SimConfig3D, run_flight_3d

ObjectiveFn = Callable[[NDArray[np.float64]], float | tuple[float, dict[str, Any]]]


@dataclass
class FalsificationEval:
    """Single evaluated point during adversarial falsification."""

    u: list[float]
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FalsificationResult:
    """Structured output of CMA-ES or Subset Simulation falsification."""

    method: str
    dim: int
    n_evals: int
    best_score: float
    best_u: list[float]
    best_metadata: dict[str, Any]
    counterexamples: list[FalsificationEval]
    history_min_score: list[float]
    failure_threshold: float = 0.0
    failure_prob_estimate: float | None = None
    level_thresholds: list[float] = field(default_factory=list)


def _eval_objective(
    objective: ObjectiveFn,
    u: NDArray[np.float64],
) -> tuple[float, dict[str, Any]]:
    res = objective(np.asarray(u, dtype=np.float64))
    if isinstance(res, tuple):
        return float(res[0]), dict(res[1])
    return float(res), {}


def _reflect_unit_box(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Smoothly reflect coordinates outside [0, 1] back into [0, 1]."""
    y = np.asarray(x, dtype=np.float64).copy()
    # Period-2 triangle wave reflection maps R -> [0, 1] continuously without boundary clumping.
    y = np.mod(y, 2.0)
    y = np.where(y > 1.0, 2.0 - y, y)
    return np.clip(y, 1e-9, 1.0 - 1e-9)


class CmaEsFalsifier:
    """Hansen (2016) `(mu/mu_w, lambda)` CMA-ES minimizer on `[0, 1]^d`."""

    def __init__(
        self,
        dim: int,
        *,
        sigma0: float = 0.28,
        popsize: int | None = None,
        seed: int = 202665,
        failure_threshold: float = 0.0,
    ) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = int(dim)
        self.sigma0 = float(sigma0)
        self.popsize = int(popsize) if popsize is not None else max(6, 4 + int(3.0 * log(dim + 1)))
        self.seed = int(seed)
        self.failure_threshold = float(failure_threshold)

    def run(
        self,
        objective: ObjectiveFn,
        *,
        max_evals: int = 80,
        x0: NDArray[np.float64] | None = None,
        early_stop_on_counterexample: bool = False,
    ) -> FalsificationResult:
        rng = np.random.default_rng(self.seed)
        n = self.dim
        lam = self.popsize
        mu = max(1, lam // 2)

        raw_w = np.array([log(mu + 0.5) - log(i + 1.0) for i in range(mu)], dtype=np.float64)
        weights = raw_w / np.sum(raw_w)
        mu_eff = float(1.0 / np.sum(weights * weights))

        c_c = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
        c_s = (mu_eff + 2.0) / (n + mu_eff + 5.0)
        c_1 = 2.0 / ((n + 1.3) ** 2 + mu_eff)
        c_mu = min(
            1.0 - c_1,
            2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) ** 2 + mu_eff),
        )
        d_s = 1.0 + 2.0 * max(0.0, sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + c_s
        chi_n = sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        mean = (
            np.clip(np.asarray(x0, dtype=np.float64), 1e-6, 1.0 - 1e-6)
            if x0 is not None
            else np.full(n, 0.5, dtype=np.float64)
        )
        sigma = self.sigma0
        p_c = np.zeros(n, dtype=np.float64)
        p_s = np.zeros(n, dtype=np.float64)
        cov = np.eye(n, dtype=np.float64)
        eig_b = np.eye(n, dtype=np.float64)
        eig_d = np.ones(n, dtype=np.float64)

        best_score = float("inf")
        best_u = mean.copy()
        best_meta: dict[str, Any] = {}
        counterexamples: list[FalsificationEval] = []
        history_min: list[float] = []
        n_evals = 0
        gen = 0

        while n_evals < max_evals:
            batch_n = min(lam, max_evals - n_evals)
            z_pop = rng.standard_normal((batch_n, n))
            y_pop = (z_pop * eig_d[None, :]) @ eig_b.T
            u_pop = np.empty((batch_n, n), dtype=np.float64)
            scores = np.empty(batch_n, dtype=np.float64)
            metas: list[dict[str, Any]] = []

            hit_ce = False
            for i in range(batch_n):
                u_cand = _reflect_unit_box(mean + sigma * y_pop[i])
                u_pop[i] = u_cand
                val, meta = _eval_objective(objective, u_cand)
                scores[i] = val
                metas.append(meta)
                n_evals += 1
                if val < best_score:
                    best_score = val
                    best_u = u_cand.copy()
                    best_meta = meta
                if val <= self.failure_threshold:
                    counterexamples.append(
                        FalsificationEval(u=u_cand.tolist(), score=val, metadata=meta)
                    )
                    hit_ce = True
                history_min.append(best_score)

            if early_stop_on_counterexample and hit_ce:
                break
            if batch_n < mu:
                break

            order = np.argsort(scores)
            sel_u = u_pop[order[:mu]]
            old_mean = mean.copy()
            mean = np.clip(weights @ sel_u, 1e-6, 1.0 - 1e-6)
            step = (mean - old_mean) / max(sigma, 1e-12)

            inv_sqrt_step = eig_b @ ((eig_b.T @ step) / np.maximum(eig_d, 1e-12))
            p_s = (1.0 - c_s) * p_s + sqrt(c_s * (2.0 - c_s) * mu_eff) * inv_sqrt_step
            gen += 1
            denom_ps = max(1e-12, sqrt(1.0 - (1.0 - c_s) ** (2 * gen)))
            ps_thresh = (1.4 + 2.0 / (n + 1.0)) * chi_n
            h_sig = 1.0 if (np.linalg.norm(p_s) / denom_ps) < ps_thresh else 0.0
            p_c = (1.0 - c_c) * p_c + h_sig * sqrt(c_c * (2.0 - c_c) * mu_eff) * step

            diff_sel = (sel_u - old_mean[None, :]) / max(sigma, 1e-12)
            rank_mu = (diff_sel.T * weights[None, :]) @ diff_sel
            rank_one = np.outer(p_c, p_c) + (1.0 - h_sig) * c_c * (2.0 - c_c) * cov
            cov = (1.0 - c_1 - c_mu) * cov + c_1 * rank_one + c_mu * rank_mu
            cov = 0.5 * (cov + cov.T)

            sigma *= float(np.exp((c_s / d_s) * (np.linalg.norm(p_s) / chi_n - 1.0)))
            sigma = float(np.clip(sigma, 1e-4, 0.65))

            eigvals, eigvecs = np.linalg.eigh(cov)
            eig_d = np.sqrt(np.maximum(eigvals, 1e-12))
            eig_b = eigvecs

        counterexamples.sort(key=lambda item: item.score)
        return FalsificationResult(
            method="cma_es",
            dim=self.dim,
            n_evals=n_evals,
            best_score=float(best_score),
            best_u=best_u.tolist(),
            best_metadata=best_meta,
            counterexamples=counterexamples,
            history_min_score=history_min,
            failure_threshold=self.failure_threshold,
            failure_prob_estimate=None,
            level_thresholds=[],
        )


class SubsetSimulationFalsifier:
    """Au & Beck (2001) Subset Simulation with Modified Metropolis-Hastings MCMC."""

    def __init__(
        self,
        dim: int,
        *,
        p0: float = 0.2,
        proposal_std: float = 0.8,
        seed: int = 202665,
        failure_threshold: float = 0.0,
    ) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        if not (0.05 <= p0 <= 0.5):
            raise ValueError("p0 must be in [0.05, 0.5]")
        self.dim = int(dim)
        self.p0 = float(p0)
        self.proposal_std = float(proposal_std)
        self.seed = int(seed)
        self.failure_threshold = float(failure_threshold)

    def run(
        self,
        objective: ObjectiveFn,
        *,
        samples_per_level: int = 40,
        max_levels: int = 5,
    ) -> FalsificationResult:
        rng = np.random.default_rng(self.seed)
        n = self.dim
        n_lvl = max(10, int(samples_per_level))
        n_seeds = max(2, int(round(self.p0 * n_lvl)))

        # Level 0: stratified Latin Hypercube in [0, 1]^d mapped to standard normal Z-space.
        u0 = np.empty((n_lvl, n), dtype=np.float64)
        for j in range(n):
            perm = rng.permutation(n_lvl)
            u0[:, j] = np.clip((perm + rng.random(n_lvl)) / n_lvl, 1e-6, 1.0 - 1e-6)
        z_cur = np.asarray(norm.ppf(u0), dtype=np.float64)

        scores = np.empty(n_lvl, dtype=np.float64)
        best_score = float("inf")
        best_u = np.full(n, 0.5, dtype=np.float64)
        best_meta: dict[str, Any] = {}
        counterexamples: list[FalsificationEval] = []
        history_min: list[float] = []
        n_evals = 0

        for i in range(n_lvl):
            val, meta = _eval_objective(objective, u0[i])
            scores[i] = val
            n_evals += 1
            if val < best_score:
                best_score = val
                best_u = u0[i].copy()
                best_meta = meta
            if val <= self.failure_threshold:
                counterexamples.append(
                    FalsificationEval(u=u0[i].tolist(), score=val, metadata=meta)
                )
            history_min.append(best_score)

        level_thresholds: list[float] = []
        p_prod = 1.0

        for _lvl in range(max_levels):
            order = np.argsort(scores)
            n_fail_lvl = int(np.sum(scores <= self.failure_threshold))
            if n_fail_lvl >= n_seeds:
                p_est = p_prod * (n_fail_lvl / float(n_lvl))
                level_thresholds.append(self.failure_threshold)
                counterexamples.sort(key=lambda item: item.score)
                return FalsificationResult(
                    method="subset_simulation",
                    dim=self.dim,
                    n_evals=n_evals,
                    best_score=float(best_score),
                    best_u=best_u.tolist(),
                    best_metadata=best_meta,
                    counterexamples=counterexamples,
                    history_min_score=history_min,
                    failure_threshold=self.failure_threshold,
                    failure_prob_estimate=float(p_est),
                    level_thresholds=level_thresholds,
                )

            b_k = float(scores[order[n_seeds - 1]])
            level_thresholds.append(b_k)
            p_prod *= n_seeds / float(n_lvl)

            seed_z = z_cur[order[:n_seeds]].copy()
            seed_scores = scores[order[:n_seeds]].copy()

            next_z = np.empty((n_lvl, n), dtype=np.float64)
            next_scores = np.empty(n_lvl, dtype=np.float64)
            next_z[:n_seeds] = seed_z
            next_scores[:n_seeds] = seed_scores

            # Modified Metropolis-Hastings component-wise chains starting from the n_seeds survivors
            cur_z = seed_z.copy()
            cur_s = seed_scores.copy()
            write_idx = n_seeds
            chain_ptr = 0
            while write_idx < n_lvl:
                c_idx = chain_ptr % n_seeds
                chain_ptr += 1
                z_state = cur_z[c_idx].copy()
                z_prop = z_state.copy()
                # Component-wise symmetric Gaussian proposal with standard normal target ratio
                prop_draw = z_state + rng.normal(0.0, self.proposal_std, size=n)
                log_alpha = -0.5 * (prop_draw * prop_draw - z_state * z_state)
                accept_comp = np.log(rng.random(n)) < np.minimum(0.0, log_alpha)
                z_prop[accept_comp] = prop_draw[accept_comp]

                u_prop = np.clip(norm.cdf(z_prop), 1e-6, 1.0 - 1e-6)
                val, meta = _eval_objective(objective, u_prop)
                n_evals += 1
                if val < best_score:
                    best_score = val
                    best_u = u_prop.copy()
                    best_meta = meta
                if val <= self.failure_threshold:
                    counterexamples.append(
                        FalsificationEval(u=u_prop.tolist(), score=val, metadata=meta)
                    )
                history_min.append(best_score)

                if val <= b_k:
                    cur_z[c_idx] = z_prop
                    cur_s[c_idx] = val
                next_z[write_idx] = cur_z[c_idx]
                next_scores[write_idx] = cur_s[c_idx]
                write_idx += 1

            z_cur = next_z
            scores = next_scores

        n_fail_final = int(np.sum(scores <= self.failure_threshold))
        p_est = p_prod * (n_fail_final / float(n_lvl))
        counterexamples.sort(key=lambda item: item.score)
        return FalsificationResult(
            method="subset_simulation",
            dim=self.dim,
            n_evals=n_evals,
            best_score=float(best_score),
            best_u=best_u.tolist(),
            best_metadata=best_meta,
            counterexamples=counterexamples,
            history_min_score=history_min,
            failure_threshold=self.failure_threshold,
            failure_prob_estimate=float(p_est),
            level_thresholds=level_thresholds,
        )


DM100R_RTLS_FALSIFY_BOUNDS: tuple[tuple[str, float, float], ...] = (
    ("wind_ground_m_s", -10.5, 10.5),
    ("wind_aloft_m_s", -26.0, 26.0),
    ("wind_ground_az_deg", 0.0, 360.0),
    ("wind_upper_az_deg", 0.0, 360.0),
    ("dryden_sigma_m_s", 0.6, 4.0),
    ("jet_shear_peak_m_s", 0.0, 50.0),
    ("jet_shear_az_deg", 0.0, 360.0),
    ("thrust_scale", 0.978, 1.022),
    ("drag_scale", 0.91, 1.09),
    ("pad_slope_deg", 0.0, 4.0),
    ("gps_blackout_s", 0.0, 50.0),
    ("gyro_bias_deg_s", -0.06, 0.06),
)

DM100R_ASDS_FALSIFY_BOUNDS: tuple[tuple[str, float, float], ...] = (
    ("wind_ground_m_s", -9.5, 9.5),
    ("wind_aloft_m_s", -22.0, 22.0),
    ("wind_ground_az_deg", 0.0, 360.0),
    ("wind_upper_az_deg", 0.0, 360.0),
    ("dryden_sigma_m_s", 0.8, 3.4),
    ("jet_shear_peak_m_s", 0.0, 40.0),
    ("jet_shear_az_deg", 0.0, 360.0),
    ("thrust_scale", 0.980, 1.020),
    ("drag_scale", 0.91, 1.09),
    ("asds_hs_m", 0.6, 2.9),
    ("asds_deck_friction_mu", 0.22, 0.40),
    ("gps_blackout_s", 0.0, 40.0),
)


def _wind_profile_pair(
    v_g: float, v_a: float
) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    actual = (
        (0.0, v_g),
        (500.0, v_g + 0.12 * (v_a - v_g)),
        (3_000.0, v_g + 0.50 * (v_a - v_g)),
        (10_000.0, v_a),
        (14_000.0, v_a),
        (30_000.0, 0.45 * v_a),
        (100_000.0, 0.0),
    )
    return actual, actual


def decode_unit_box(
    u: NDArray[np.float64],
    *,
    mode: str = "rtls",
) -> dict[str, float]:
    bounds = DM100R_ASDS_FALSIFY_BOUNDS if mode == "asds" else DM100R_RTLS_FALSIFY_BOUNDS
    u_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    if u_arr.shape != (len(bounds),):
        raise ValueError(f"Expected vector of length {len(bounds)}, got {u_arr.shape}")
    return {
        name: float(lo + (hi - lo) * u_arr[idx])
        for idx, (name, lo, hi) in enumerate(bounds)
    }


def build_dm100r_scenario_from_unit_box(
    u: NDArray[np.float64],
    *,
    mode: str = "rtls",
    seed: int = 65001,
    name: str = "falsify-candidate",
) -> tuple[Scenario3D, dict[str, float]]:
    """Map normalized `[0, 1]^12` point to a fully causal DM100-R v6.5 `Scenario3D`."""
    params = decode_unit_box(u, mode=mode)
    az_g = radians(params["wind_ground_az_deg"])
    az_u = radians(params["wind_upper_az_deg"])
    wg = params["wind_ground_m_s"]
    wa = params["wind_aloft_m_s"]
    wx_a, wx_f = _wind_profile_pair(wg * cos(az_g), wa * cos(az_u))
    wy_a, wy_f = _wind_profile_pair(wg * sin(az_g), wa * sin(az_u))

    if mode == "asds":
        hs_m = params["asds_hs_m"]
        ss_band = 2 if hs_m < 1.0 else (3 if hs_m < 1.75 else (4 if hs_m < 2.5 else 5))
        tp_s = float(np.clip(4.9 + 1.9 * hs_m, 4.8, 11.5))
        pv2 = replace(
            PhysicsV2Config.dm100r_asds_wet_v60(sea_state=ss_band),
            asds_hs_m=hs_m,
            asds_tp_s=tp_s,
            asds_deck_friction_mu=params["asds_deck_friction_mu"],
            asds_wave_seed=int(seed),
            asds_anchor_xy_m=DM100R_V60_ASDS_ANCHOR_XY_M,
            dryden_sigma_m_s=params["dryden_sigma_m_s"],
            jet_shear_peak_m_s=params["jet_shear_peak_m_s"],
            jet_shear_azimuth_deg=params["jet_shear_az_deg"],
            gps_blackout_duration_s=params["gps_blackout_s"],
        )
        gv2 = GncV2Config.dm100r_asds_wet_v65()
        expected_mode = "ASDS"
        gb = 0.02
    else:
        pv2 = replace(
            PhysicsV2Config.full_v32(),
            dryden_sigma_m_s=params["dryden_sigma_m_s"],
            jet_shear_peak_m_s=params["jet_shear_peak_m_s"],
            jet_shear_azimuth_deg=params["jet_shear_az_deg"],
            pad_slope_deg=params["pad_slope_deg"],
            gps_blackout_duration_s=params["gps_blackout_s"],
        )
        gv2 = GncV2Config.dm100r_v65()
        expected_mode = "RTLS"
        gb = params["gyro_bias_deg_s"]

    scen = Scenario3D(
        name=name,
        atmosphere=Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True),
        wind=Wind3DConfig(
            wind_x_profile=wx_a,
            wind_y_profile=wy_a,
            wind_z_profile=((0.0, 0.0), (100_000.0, 0.0)),
            forecast_wind_x_profile=wx_f,
            forecast_wind_y_profile=wy_f,
        ),
        disturbances=Disturbances3D(
            thrust_scale=params["thrust_scale"],
            drag_scale=params["drag_scale"],
        ),
        sensors=SensorConfig3D(
            position_noise_m=0.5,
            velocity_noise_m_s=0.15,
            attitude_noise_deg=0.05,
            gyro_noise_deg_s=0.05,
            accel_noise_m_s2=0.05,
            gyro_bias_deg_s=(gb, -gb, 0.5 * gb),
            dropout_rate=0.03,
            observation_delay_steps=1,
            action_delay_steps=0,
        ),
        seed=int(seed),
        physics_v2=pv2,
        gnc_v2=gv2,
        expected_mission_mode=expected_mode,
    )
    return scen, params


def evaluate_dm100r_margin(
    u: NDArray[np.float64],
    *,
    mode: str = "rtls",
    seed: int = 65001,
) -> tuple[float, dict[str, Any]]:
    """Run closed-loop DM100-R v6.5 flight and return `(min_safety_margin, summary_meta)`."""
    scen, params = build_dm100r_scenario_from_unit_box(u, mode=mode, seed=seed)
    veh = DM100VehicleConfig.dm100_r()
    summary, _ = run_flight_3d(
        scen,
        vehicle=veh,
        sim_config=SimConfig3D(
            record_replay=False,
            seed=int(seed),
            sensor_seed=int(seed) + 1_000,
            physics_v2=scen.physics_v2 or PhysicsV2Config.full_v32(),
            gnc_v2=scen.gnc_v2 or GncV2Config.dm100r_v65(),
            strict_fsw_isolation=True,
        ),
    )
    margins: dict[str, float] = dict(summary.get("criteria_margins") or {})
    worst_crit = min(margins, key=lambda k: margins[k]) if margins else "unknown"
    score = float(summary.get("min_safety_margin", -1.0))
    meta = {
        "outcome": summary.get("outcome"),
        "requirements_passed": bool(summary.get("requirements_passed", False)),
        "failed_criteria": list(summary.get("failed_criteria") or []),
        "worst_criterion": worst_crit,
        "min_safety_margin": score,
        "position_error_m": summary.get("position_error_m"),
        "tilt_deg": summary.get("tilt_deg"),
        "peak_dynamic_pressure_pa": summary.get("peak_dynamic_pressure_pa"),
        "params": params,
    }
    return score, meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DM100-R L16.2 Adversarial Worst-Case Falsifier (CMA-ES & Subset Simulation)"
    )
    parser.add_argument("--mode", choices=("rtls", "asds"), default="rtls")
    parser.add_argument("--method", choices=("cmaes", "subset", "both"), default="both")
    parser.add_argument("--budget", type=int, default=48, help="Max closed-loop evals per method")
    parser.add_argument("--seed", type=int, default=65001)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    dim = len(DM100R_ASDS_FALSIFY_BOUNDS if args.mode == "asds" else DM100R_RTLS_FALSIFY_BOUNDS)
    eval_counter = [0]

    def _obj(u: NDArray[np.float64]) -> tuple[float, dict[str, Any]]:
        eval_counter[0] += 1
        return evaluate_dm100r_margin(u, mode=args.mode, seed=args.seed + eval_counter[0])

    report: dict[str, Any] = {
        "mode": args.mode,
        "dim": dim,
        "budget": args.budget,
        "seed": args.seed,
        "runs": {},
    }
    if args.method in ("cmaes", "both"):
        cma = CmaEsFalsifier(dim, seed=args.seed)
        res = cma.run(_obj, max_evals=args.budget)
        report["runs"]["cma_es"] = asdict(res)
        print(
            f"[CMA-ES] evals={res.n_evals} best_margin={res.best_score:.4f} "
            f"counterexamples={len(res.counterexamples)} "
            f"worst_crit={res.best_metadata.get('worst_criterion')}"
        )
    if args.method in ("subset", "both"):
        per_lvl = max(10, args.budget // 3)
        sub = SubsetSimulationFalsifier(dim, seed=args.seed + 10_000)
        res = sub.run(_obj, samples_per_level=per_lvl, max_levels=3)
        report["runs"]["subset_simulation"] = asdict(res)
        print(
            f"[SubsetSim] evals={res.n_evals} best_margin={res.best_score:.4f} "
            f"p_fail_est={res.failure_prob_estimate} "
            f"counterexamples={len(res.counterexamples)}"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved falsification report to {args.out_json}")


if __name__ == "__main__":
    main()
