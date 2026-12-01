"""DM100 3D v3.0.0 unit tests: C++20 CBF-QP safety filter, float64 MLP policy & 10k MC suites."""

from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from dm100_3d._backend import get_cpp_backend
from dm100_3d.rl.cbf_safety_filter import CbfFilterInput, CbfSafetyFilter3D
from dm100_3d.rl.mlp_policy import (
    RL_ACT_DIM,
    RL_OBS_DIM,
    MlpPolicy3D,
    MlpPolicyWeights,
    build_terminal_rl_obs,
    load_mlp_weights,
    save_mlp_weights,
)
from dm100_3d.validation_suites import get_validation_suite


def _make_random_weights(seed: int = 3001, h1: int = 64, h2: int = 64) -> MlpPolicyWeights:
    rng = np.random.default_rng(seed)
    return MlpPolicyWeights(
        obs_mean=rng.normal(0.0, 0.2, size=RL_OBS_DIM).astype(np.float64),
        obs_std=rng.uniform(0.5, 2.0, size=RL_OBS_DIM).astype(np.float64),
        w1=(rng.normal(0.0, 0.25, size=(h1, RL_OBS_DIM))).astype(np.float64),
        b1=rng.normal(0.0, 0.05, size=h1).astype(np.float64),
        w2=(rng.normal(0.0, 0.25, size=(h2, h1))).astype(np.float64),
        b2=rng.normal(0.0, 0.05, size=h2).astype(np.float64),
        w3=(rng.normal(0.0, 0.20, size=(RL_ACT_DIM, h2))).astype(np.float64),
        b3=rng.normal(0.0, 0.02, size=RL_ACT_DIM).astype(np.float64),
        metadata={"tag": "unit_test_v30"},
    )


def test_fsw_abi_v300_and_sil_isolation() -> None:
    """v3.0.0 FSW headers must remain 100% free of MuJoCo or Plant includes."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "cpp/include/dm100/fsw/cbf_safety_filter.hpp",
        "cpp/include/dm100/fsw/mlp_policy.hpp",
    ):
        lines = (repo_root / rel).read_text(encoding="utf-8").splitlines()
        inc_lines = [ln for ln in lines if ln.lstrip().startswith("#include")]
        for inc in inc_lines:
            assert "mujoco" not in inc.lower(), f"SIL violation: {inc} in {rel}"
            assert "dm100/plant" not in inc, f"SIL violation: {inc} in {rel}"
            assert "torch" not in inc.lower(), f"Dependency violation: {inc} in {rel}"

    cpp = get_cpp_backend()
    if cpp is not None:
        assert cpp.fsw_abi_version() == 300


def test_mlp_policy_cpp_python_parity_and_wcet(tmp_path: Path) -> None:
    """C++20 MlpPolicyCpp matches NumPy float64 reference to < 1e-13 and runs in < 0.05 ms."""
    w = _make_random_weights(seed=3002)
    npz_path = save_mlp_weights(tmp_path / "policy.npz", w)
    json_path = save_mlp_weights(tmp_path / "policy.json", w)
    w_npz = load_mlp_weights(npz_path)
    w_json = load_mlp_weights(json_path)
    assert np.allclose(w_npz.w1, w.w1, rtol=0.0, atol=1e-15)
    assert np.allclose(w_json.w3, w.w3, rtol=0.0, atol=1e-14)

    py_pol = MlpPolicy3D(w)
    cpp = get_cpp_backend()
    cpp_pol = None
    if cpp is not None:
        cpp_pol = cpp.MlpPolicyCpp()
        cpp_pol.load_from_weights(w)
        assert cpp_pol.loaded()

    rng = np.random.default_rng(3003)
    obs_batch = rng.normal(0.0, 1.5, size=(200, RL_OBS_DIM)).astype(np.float64)
    max_diff = 0.0
    for row in obs_batch:
        py_act, py_ok = py_pol.forward(row)
        assert py_ok
        assert all(-1.0 <= a <= 1.0 for a in py_act)
        if cpp_pol is not None:
            cpp_act, cpp_ok = cpp_pol.forward_tuple(row.tolist())
            assert cpp_ok
            max_diff = max(max_diff, max(abs(py_act[k] - cpp_act[k]) for k in range(3)))

    # NaN input guard
    bad_obs = np.zeros(RL_OBS_DIM, dtype=np.float64)
    bad_obs[4] = float("nan")
    assert py_pol.forward(bad_obs)[1] is False
    if cpp_pol is not None:
        assert max_diff < 1e-13, f"C++20 vs Python MLP parity drifted: {max_diff:.3e}"
        assert cpp_pol.forward_tuple(bad_obs.tolist())[1] is False

        # WCET check over 2,000 calls (must be well below 0.05 ms/call)
        sample = obs_batch[0].tolist()
        t0 = perf_counter()
        for _ in range(2_000):
            cpp_pol.forward_tuple(sample)
        avg_ms = (perf_counter() - t0) * 1_000.0 / 2_000.0
        assert avg_ms < 0.05, f"C++20 MLP average inference too slow: {avg_ms:.4f} ms"


def test_cbf_safety_filter_barriers_fallback_and_parity() -> None:
    """Verify vertical/lateral/cone/rotational CBF barriers, NaN fallback & C++/Python parity."""
    cpp = get_cpp_backend()

    def _call_both(inp: CbfFilterInput) -> tuple[object, tuple | None]:
        py_out = CbfSafetyFilter3D.filter(inp)
        if cpp is None:
            return py_out, None
        cpp_out = cpp.cbf_filter_3d_cpp(
            inp.u_des_enu,
            inp.u_nominal_enu,
            inp.p_rel_xy,
            inp.h_rel_m,
            inp.v_rel_xy,
            inp.vz_rel_m_s,
            inp.a_aero_enu,
            inp.deck_normal_enu,
            inp.gravity_m_s2,
            inp.a_min_m_s2,
            inp.a_max_m_s2,
            inp.max_tilt_rad,
            inp.v_td_target_m_s,
            inp.pad_safe_radius_m,
            inp.dt_s,
            inp.asds_mode,
            inp.has_prev_u,
            inp.prev_u_enu,
            inp.prev_theta_dot_rad_s,
        )
        for k in range(3):
            assert abs(py_out.u_safe_enu[k] - cpp_out[0][k]) < 1e-10
        assert py_out.intervened == cpp_out[1]
        assert py_out.fallback_used == cpp_out[2]
        return py_out, cpp_out

    # 1. Safe nominal command -> zero intervention
    out_nom, _ = _call_both(
        CbfFilterInput(
            u_des_enu=(0.4, -0.3, 12.5),
            u_nominal_enu=(0.4, -0.3, 12.5),
            p_rel_xy=(0.5, -0.4),
            h_rel_m=60.0,
            v_rel_xy=(-0.2, 0.1),
            vz_rel_m_s=-8.0,
            a_aero_enu=(0.0, 0.0, 0.5),
        )
    )
    assert not out_nom.intervened
    assert not out_nom.fallback_used

    # 2. Vertical stopping-distance HOCBF rescues dangerous slam command
    out_vert, _ = _call_both(
        CbfFilterInput(
            u_des_enu=(0.0, 0.0, 6.0),
            u_nominal_enu=(0.0, 0.0, 19.0),
            p_rel_xy=(0.2, 0.1),
            h_rel_m=18.0,
            v_rel_xy=(0.0, 0.0),
            vz_rel_m_s=-20.0,
            a_aero_enu=(0.0, 0.0, 0.2),
            a_min_m_s2=5.0,
            a_max_m_s2=22.0,
            max_tilt_rad=math.radians(10.0),
        )
    )
    assert out_vert.intervened
    assert out_vert.vert_barrier_active
    assert out_vert.u_safe_enu[2] > 16.0

    # 3. Lateral funnel CBF pulls back outward departure near pad
    out_lat, _ = _call_both(
        CbfFilterInput(
            u_des_enu=(3.0, 0.0, 12.0),
            u_nominal_enu=(-2.0, 0.0, 12.0),
            p_rel_xy=(12.0, 0.0),
            h_rel_m=20.0,
            v_rel_xy=(4.0, 0.0),
            vz_rel_m_s=-6.0,
            a_aero_enu=(0.0, 0.0, 0.2),
            max_tilt_rad=math.radians(15.0),
        )
    )
    assert out_lat.intervened
    assert out_lat.lat_barrier_active
    assert out_lat.u_safe_enu[0] < 0.0

    # 4. Tilt cone barrier projects excessive 30 deg tilt back into 10 deg deck-normal cone
    th_lim = math.radians(10.0)
    out_cone, _ = _call_both(
        CbfFilterInput(
            u_des_enu=(8.0, 0.0, 12.0),
            u_nominal_enu=(1.0, 0.0, 12.0),
            p_rel_xy=(0.0, 0.0),
            h_rel_m=80.0,
            v_rel_xy=(0.0, 0.0),
            vz_rel_m_s=-10.0,
            a_aero_enu=(0.0, 0.0, 0.0),
            max_tilt_rad=th_lim,
        )
    )
    assert out_cone.intervened
    assert out_cone.cone_barrier_active
    assert math.hypot(out_cone.u_safe_enu[0], out_cone.u_safe_enu[1]) <= (
        out_cone.u_safe_enu[2] * math.tan(th_lim) + 1e-4
    )

    # 5. Rotational rate/accel CBF caps sudden step jump in lateral acceleration
    out_rot, _ = _call_both(
        CbfFilterInput(
            u_des_enu=(2.5, 0.0, 12.0),
            u_nominal_enu=(0.0, 0.0, 12.0),
            p_rel_xy=(0.0, 0.0),
            h_rel_m=50.0,
            v_rel_xy=(0.0, 0.0),
            vz_rel_m_s=-8.0,
            a_aero_enu=(0.0, 0.0, 0.0),
            has_prev_u=True,
            prev_u_enu=(0.0, 0.0, 12.0),
            prev_theta_dot_rad_s=(0.0, 0.0),
        )
    )
    assert out_rot.intervened
    assert out_rot.rot_barrier_active
    assert abs(out_rot.u_safe_enu[0]) < 0.1

    # 6. Adversarial NaN / Inf fallback -> exact certified nominal u_nominal (delta_rl = 0)
    out_nan, _ = _call_both(
        CbfFilterInput(
            u_des_enu=(float("nan"), float("inf"), 12.0),
            u_nominal_enu=(0.5, -0.2, 13.0),
            p_rel_xy=(0.0, 0.0),
            h_rel_m=40.0,
            v_rel_xy=(0.0, 0.0),
            vz_rel_m_s=-6.0,
            a_aero_enu=(0.0, 0.0, 0.0),
        )
    )
    assert out_nan.fallback_used
    assert out_nan.u_safe_enu == (0.5, -0.2, 13.0)

    # 7. C++20 WCET check (< 0.05 ms/call over 2,000 invocations)
    if cpp is not None:
        t0 = perf_counter()
        for _ in range(2_000):
            cpp.cbf_filter_3d_cpp(
                (3.0, -1.5, 9.0),
                (0.5, -0.2, 13.0),
                (10.0, -4.0),
                22.0,
                (3.0, -1.0),
                -14.0,
                (0.1, -0.1, 0.2),
                (0.02, -0.01, 0.99975),
                9.80665,
                5.0,
                22.0,
                math.radians(10.0),
                0.85,
                2.0,
                0.02,
                True,
                True,
                (0.4, -0.2, 12.8),
                (0.01, -0.01),
            )
        avg_ms = (perf_counter() - t0) * 1_000.0 / 2_000.0
        assert avg_ms < 0.05, f"C++20 CBF-QP average solve too slow: {avg_ms:.4f} ms"


def test_obs_builder_bounds_and_v30_mc_suites() -> None:
    """Verify causal 24-dim obs vector and v3.0 mc-10000 / mc-asds-2000 suite generation."""
    obs = build_terminal_rl_obs(
        p_rel_xy=(50.0, -25.0),
        h_vref=400.0,
        v_rel_xy=(-10.0, 5.0),
        vz_rel=-60.0,
        tilt_x_rad=0.1,
        tilt_y_rad=-0.05,
        omega_body_rad_s=(0.02, -0.01, 0.0),
        main_propellant_kg=4_500.0,
        twr_margin=0.8,
        a_dist_est_enu=(0.3, -0.2, 0.4),
        deck_normal_enu=(0.02, -0.01, 0.99975),
        deck_vz_m_s=0.3,
        deck_omega_world_rad_s=(0.01, -0.02, 0.0),
        asds_mode_active=True,
        vertical_body=False,
        gps_blackout=True,
        fdir_fault_active=False,
    )
    assert obs.shape == (RL_OBS_DIM,)
    assert np.all(np.isfinite(obs))
    assert obs[21] == 1.0
    assert obs[23] == pytest.approx(0.5)

    s10k = get_validation_suite("mc-10000")
    assert len(s10k) == 10_000
    assert s10k[0].name == "mc10k-r00-c000"
    assert s10k[-1].name == "mc10k-r19-c499"
    assert s10k[-1].suite_metadata is not None
    assert s10k[-1].suite_metadata["replicate_id"] == 19

    s2k = get_validation_suite("mc-asds-2000")
    assert len(s2k) == 2_000
    assert s2k[0].name == "mcasds2k-r00-001"
    assert s2k[-1].name == "mcasds2k-r19-100"
    assert s2k[-1].suite_metadata is not None
    assert s2k[-1].suite_metadata["replicate_id"] == 19
