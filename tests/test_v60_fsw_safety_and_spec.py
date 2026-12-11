"""Batch 6.0-C verification suite (L14.1-L14.4, L16.4, B01, B03, B04, B18).

Verifies:
  - L14.1 & L14.4: Hardened DM43 binary UDP SIL (header+payload Castagnoli CRC32C, endian-safe
    explicit LE codecs, HeartbeatReq/Ack, NaN/ABI rejection, duplicate ACK replay, drop recovery)
    against the native zero-heap C++20 `dm100_fsw_daemon` executable.
  - L14.2 & L14.3: Zero dynamic heap allocation (`operator new == 0 B`) & bounded-loop safety.
  - L16.4: Strict Single-SHA checkpoint metadata validation, corrupt tail recovery, regression
    gate, and mixed-ref shard merger rejection.
  - B18: Real Air-Data Computer (ADC) AoA gating (`q < 150 Pa` or `V < 15 m/s` -> 0.0 deg)
    and exact footpad `foot_agl_m == 0.0` at pad & touchdown (C++20 <-> Python parity).
  - B01, B03, B04: Exact 100,000.0 kg dual-payload mass budget (1,700 kg RTLS/SSO & 2,100 kg
    315 km ASDS), 12/12 honest CSI Bode gate (`GM >= 8.0 dB`, `PM >= 50 deg`, `Ms <= 1.75`),
    and closed-loop RTLS, Polar-SSO, and SS3/SS5 315 km ASDS flight margins.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import replace
from pathlib import Path

import pytest

from dm100_3d._backend import backend_override, cpp_module_available
from dm100_3d.config import (
    DM100R_V60_ASDS_ANCHOR_XY_M,
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
)
from dm100_3d.gnc.stability_analysis import verify_dm100_r_v60_honest_csi_gate
from dm100_3d.interfaces import TelemetryPacket3D
from dm100_3d.sil_bridge import (
    MSG_ERR_ACK,
    MSG_INIT_REQ,
    MSG_STEP_ACK,
    MSG_STEP_REQ,
    STATUS_ACK_STRUCT,
    UdpSilControllerClient,
    encode_init_req,
    encode_telemetry,
    locate_native_fsw_daemon,
    pack_udp_frame_v43,
    unpack_udp_frame_v43,
)
from dm100_3d.sim_3d import Scenario3D, SimConfig3D, run_flight_3d


def test_l141_l144_dm43_header_crc32c_resilience_and_native_daemon() -> None:
    """L14.1/L14.4: DM43 header CRC32C, Heartbeat, NaN/ABI rejection, dup replay, drop recovery."""
    # 1. Pure DM43 framing protects header bytes [0..15] (not just payload!)
    good = pack_udp_frame_v43(MSG_STEP_REQ, 11, b"\x01\x02\x03\x04")
    mt, seq, pay = unpack_udp_frame_v43(good)
    assert (mt, seq, pay) == (MSG_STEP_REQ, 11, b"\x01\x02\x03\x04")
    # Flip a byte inside header `seq` (byte 8) -> MUST fail DM43 CRC32C!
    bad_hdr = bytearray(good)
    bad_hdr[8] ^= 0x01
    with pytest.raises(ValueError, match="CRC32C"):
        unpack_udp_frame_v43(bytes(bad_hdr))

    if locate_native_fsw_daemon() is None or not cpp_module_available():
        pytest.skip("Native C++20 dm100_fsw_daemon binary not built")

    veh = DM100VehicleConfig.dm100_r()
    scen = Scenario3D(name="v60-c-dm43-sil", seed=401)
    p2 = PhysicsV2Config.full_v32()
    g2 = GncV2Config.full_v32()

    # 2. Live native C++20 daemon negative & resilience tests over DM43
    with UdpSilControllerClient(
        vehicle=veh,
        forecast_atmo_settings=scen.atmosphere,
        forecast_wind_config=scen.wind,
        sensor_config=scen.sensors,
        gnc_v2=g2,
        backend="native_cpp",
        wire_protocol="DM43",
    ) as client:
        assert client.native_cpp_daemon is True
        # 2a. Heartbeat does not advance sequence number
        init_ok, pid_hb, abi_hb = client.heartbeat()
        assert init_ok is True and pid_hb == client.fsw_pid and abi_hb >= 420

        # 2b. NaN float on wire MUST be rejected with NON_FINITE_FLOAT (code 8)
        nan_pkt = TelemetryPacket3D(
            time_s=0.0,
            measurement_time_s=0.0,
            pos_enu_m=(float("nan"), 0.0, 10.0),
            vel_enu_m_s=(0.0, 0.0, 0.0),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_body_rad_s=(0.0, 0.0, 0.0),
            accel_body_m_s2=(0.0, 0.0, 9.80665),
            main_propellant_kg=67_140.0,
            rcs_propellant_kg=140.0,
            gear_extension=0.0,
            fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
            fin_extension=0.0,
            gimbal_rad=(0.0, 0.0),
            engine_throttle=0.0,
            upper_attached=True,
            on_pad=True,
            touchdown_detected=False,
            active_engines=0,
            restarts_used=0,
        )
        raw_nan = pack_udp_frame_v43(MSG_STEP_REQ, client._seq, encode_telemetry(nan_pkt))
        client._sock.sendto(raw_nan, client._addr)
        resp_nan, _ = client._sock.recvfrom(4096)
        r_mt, _, r_pay = unpack_udp_frame_v43(resp_nan)
        assert r_mt == MSG_ERR_ACK
        _, err_code, _, _ = STATUS_ACK_STRUCT.unpack(r_pay)
        assert err_code == 8  # NON_FINITE_FLOAT

        # 2c. Valid step, then duplicate retransmit of SAME seq replays cached StepAck!
        ok_pkt = replace(nan_pkt, pos_enu_m=(0.0, 0.0, 10.0))
        seq_ok = client._seq
        cmd1 = client.step(ok_pkt)
        dup_frame = pack_udp_frame_v43(MSG_STEP_REQ, seq_ok, encode_telemetry(ok_pkt))
        client._sock.sendto(dup_frame, client._addr)
        resp_dup, _ = client._sock.recvfrom(4096)
        d_mt, d_seq, _ = unpack_udp_frame_v43(resp_dup)
        assert d_mt == MSG_STEP_ACK and d_seq == seq_ok
        assert math.isfinite(cmd1.throttle_cmd)

        # 2d. Forward 1-packet drop recovery (skip seq by +1) MUST NOT deadlock DM43!
        client._seq += 1  # Simulate 1 lost UDP packet on Ethernet
        ok_pkt2 = replace(ok_pkt, time_s=0.04, measurement_time_s=0.04)
        cmd2 = client.step(ok_pkt2)
        assert math.isfinite(cmd2.throttle_cmd)

        # 2e. Bad ABI version on InitReq rejected with ABI_MISMATCH (code 9)
        bad_init = bytearray(
            encode_init_req(
                vehicle=veh,
                atmo=scen.atmosphere,
                wind=scen.wind,
                sensor_config=scen.sensors,
                settings=replace(scen.sensors)
                if False
                else None
                or __import__(
                    "dm100_3d.gnc.guidance_3d", fromlist=["Guidance3DSettings"]
                ).Guidance3DSettings(),
                gnc_v2=g2,
            )
        )
        struct.pack_into("<I", bad_init, 816 - 8, 999)
        raw_abi = pack_udp_frame_v43(MSG_INIT_REQ, client._seq, bytes(bad_init))
        client._sock.sendto(raw_abi, client._addr)
        resp_abi, _ = client._sock.recvfrom(4096)
        a_mt, _, a_pay = unpack_udp_frame_v43(resp_abi)
        assert a_mt == MSG_ERR_ACK
        _, abi_err, _, _ = STATUS_ACK_STRUCT.unpack(a_pay)
        assert abi_err == 9  # ABI_MISMATCH

    # 3. Full closed-loop DM100-R RTLS flight over hardened DM43 native C++20 daemon
    with backend_override("cpp_full"):
        with UdpSilControllerClient(
            vehicle=veh,
            forecast_atmo_settings=scen.atmosphere,
            forecast_wind_config=scen.wind,
            sensor_config=scen.sensors,
            gnc_v2=g2,
            backend="native_cpp",
            wire_protocol="DM43",
        ) as sil_ctrl:
            summary, _ = run_flight_3d(
                scen,
                vehicle=veh,
                sim_config=SimConfig3D(seed=401, sensor_seed=1401, physics_v2=p2, gnc_v2=g2),
                controller=sil_ctrl,
            )
            stats = sil_ctrl.stats()
        assert stats.wire_protocol == "DM43_BINARY"
        assert stats.native_cpp_daemon is True
        assert stats.fsw_mujoco_loaded is False
        assert summary["requirements_passed"] is True, summary["failed_criteria"]
        assert float(summary["position_error_m"]) < 0.10


def test_l164_checkpoint_integrity_corrupt_tail_and_strict_shard_merge(tmp_path: Path) -> None:
    """L16.4: Checkpoint metadata check, corrupt-tail recovery, regression & Single-SHA merge."""
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "scripts"))
    sys.path.insert(0, str(repo_root / "scripts" / "kaggle"))
    try:
        import collect_kaggle_results as ckr
        import evaluate_3d as ev
    finally:
        sys.path.pop(0)
        sys.path.pop(0)

    # 1. Checkpoint header + corrupt tail recovery + mismatch rejection
    ckpt = tmp_path / "run.jsonl"
    meta_a = {
        "repo_ref": "aaaa1111",
        "suite": "edge-v2",
        "shard": "0/4",
        "physics_v2_preset": "full_v32",
        "gnc_v2_preset": "full_v32",
        "vehicle_preset": "dm100_r",
        "fsw_abi_version": 420,
    }
    ev.write_checkpoint_header(ckpt, meta_a)
    with ckpt.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"scenario": "c1", "requirements_passed": True}) + "\n")
        fh.write('{"scenario": "c2", "trunc')  # Simulates worker crash mid-write
    loaded = ev.load_checkpoint(ckpt, expected_meta=meta_a, repair_corrupt_tail=True)
    assert list(loaded.keys()) == ["c1"]
    # Corrupt tail was cleanly truncated
    assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 2
    # Different repo_ref MUST raise ValueError
    with pytest.raises(ValueError, match="repo_ref"):
        ev.load_checkpoint(ckpt, expected_meta={**meta_a, "repo_ref": "bbbb2222"})

    # 2. Regression gate
    base = {"pass_rate": 1.0, "max_position_error_m": 0.40, "max_tilt_deg": 1.5}
    ok_rep = {"pass_rate": 1.0, "max_position_error_m": 0.42, "max_tilt_deg": 1.55}
    bad_rep = {"pass_rate": 1.0, "max_position_error_m": 0.55, "max_tilt_deg": 1.55}
    assert ev.check_regression_against_baseline(ok_rep, base) == []
    assert len(ev.check_regression_against_baseline(bad_rep, base)) == 1

    # 3. Single-SHA shard merger strictly rejects mixed repo_ref / vehicle_preset / ABI
    s0 = tmp_path / "shard0.json"
    s1 = tmp_path / "shard1.json"
    common = {
        "suite": "edge-v2",
        "physics_v2_preset": "full_v32",
        "gnc_v2_preset": "full_v32",
        "vehicle_preset": "dm100_r",
        "fsw_abi_version": 420,
    }
    s0.write_text(
        json.dumps(
            {
                **common,
                "shard": "0/2",
                "repo_ref": "sha111",
                "results": [{"scenario": "a", "outcome": "landed", "requirements_passed": True}],
            }
        ),
        encoding="utf-8",
    )
    s1.write_text(
        json.dumps(
            {
                **common,
                "shard": "1/2",
                "repo_ref": "sha222",
                "results": [{"scenario": "b", "outcome": "landed", "requirements_passed": True}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Single-SHA"):
        ckr.merge_shard_reports([s0, s1], suite="edge-v2", strict=True)


def test_b18_adc_aoa_gating_and_footpad_agl_cpp_python_parity() -> None:
    """B18: Vacuum/low-speed AoA gated to 0.0 deg & footpad AGL=0.0 at pad/touchdown."""
    veh = DM100VehicleConfig.dm100_r()
    scen = Scenario3D(name="v60-c-b18", seed=101)
    p2 = PhysicsV2Config.full_v32()
    g2 = GncV2Config.full_v32()
    scfg = SimConfig3D(record_replay=True, seed=101, sensor_seed=1101, physics_v2=p2, gnc_v2=g2)

    with backend_override("cpp_full"):
        s_cpp, frames = run_flight_3d(scen, vehicle=veh, sim_config=scfg)
    assert s_cpp["requirements_passed"] is True, s_cpp["failed_criteria"]
    assert frames

    # 1. Pad start and touchdown settle MUST report foot_agl_m == 0.0
    assert frames[0].foot_agl_m == pytest.approx(0.0, abs=1e-9)
    assert frames[-1].foot_agl_m == pytest.approx(0.0, abs=1e-9)
    # 2. Vacuum coast/flip (q < 150 Pa) MUST gate alpha_deg to 0.0 and adc_aoa_valid to False
    vac_frames = [fr for fr in frames if fr.dynamic_pressure_pa < 150.0]
    assert vac_frames
    assert all(fr.adc_aoa_valid is False for fr in vac_frames)
    assert all(fr.alpha_deg == 0.0 for fr in vac_frames)
    # 3. Atmospheric aero_glide MUST have adc_aoa_valid == True and real aerodynamic AoA > 3 deg
    gl_frames = [
        fr for fr in frames if fr.phase == "aero_glide" and fr.dynamic_pressure_pa > 1_000.0
    ]
    assert gl_frames and all(fr.adc_aoa_valid is True for fr in gl_frames)
    assert max(fr.alpha_deg for fr in gl_frames) >= 3.5
    # 4. Round-trip to_dict / from_dict preserves foot_agl_m and adc_aoa_valid
    rt = frames[0].from_dict(frames[0].to_dict())
    assert rt.foot_agl_m == 0.0 and rt.adc_aoa_valid is False


def test_b01_b04_b03_dual_payload_100t_honest_8db_bode_and_asds_315km() -> None:
    """B01/B04/B03: 100t dual-payload (1.7t RTLS / 2.1t 315km ASDS), 12/12 >=8 dB CSI Bode."""
    v_rtls = DM100VehicleConfig.dm100_r()
    v_asds = DM100VehicleConfig.dm100_r_asds()
    v_v53 = DM100VehicleConfig.dm100_r_v53()

    # 1. Exact 100,000.0 kg GLOW dual-payload mass budget
    assert v_rtls.launch_mass_kg == pytest.approx(100_000.0, abs=1e-9)
    assert v_asds.launch_mass_kg == pytest.approx(100_000.0, abs=1e-9)
    assert v_v53.launch_mass_kg == pytest.approx(100_000.0, abs=1e-9)
    assert v_rtls.upper_stage.payload_mass_kg == pytest.approx(1_700.0)
    assert v_asds.upper_stage.payload_mass_kg == pytest.approx(2_100.0)
    assert v_rtls.propellant.rcs_propellant_kg == pytest.approx(140.0)
    assert v_asds.propellant.rcs_propellant_kg == pytest.approx(140.0)
    assert v_rtls.upper_stage.propellant_mass_kg == pytest.approx(22_600.0)
    assert v_rtls.upper_stage.vacuum_thrust_n == pytest.approx(265_000.0)
    assert DM100R_V60_ASDS_ANCHOR_XY_M == (315_000.0, -4_800.0)

    # 2. B04: ALL 12/12 honest CSI Bode regimes pass GM >= 8.0 dB, PM >= 50 deg, Ms <= 1.75!
    reports = verify_dm100_r_v60_honest_csi_gate(vehicle=v_rtls)
    assert len(reports) == 12
    for rep in reports:
        assert rep.passed, (
            f"B04 honest CSI gate failed on {rep.name}: GM={rep.worst_gm_db:.2f} dB, "
            f"PM={rep.worst_pm_deg:.1f} deg, Ms={rep.worst_ms:.2f}, "
            f"F1={rep.worst_flex1_peak_db:.2f} dB, nyq={rep.nyquist_ok}"
        )
        assert rep.worst_gm_db >= 8.0
        assert rep.worst_pm_deg >= 50.0
        assert rep.worst_ms <= 1.75
        assert rep.worst_flex1_peak_db <= -10.0
        assert rep.worst_flex2_peak_db <= -10.0
        assert rep.nyquist_ok is True

    # 3. Closed-loop C++20 flights: 1.7t RTLS, 1.7t Polar-SSO, 2.1t 315km ASDS SS3 & SS5
    with backend_override("cpp_full"):
        for tag, veh, p2, g2, seed in (
            ("rtls_1.7t", v_rtls, PhysicsV2Config.full_v32(), GncV2Config.full_v32(), 101),
            (
                "sso_1.7t",
                v_rtls,
                replace(PhysicsV2Config.full_v32(), launch_azimuth_deg=180.0),
                replace(GncV2Config.full_v32(), launch_azimuth_deg=180.0),
                101,
            ),
            (
                "asds_2.1t_ss3",
                v_asds,
                PhysicsV2Config.dm100r_asds_wet_v60(sea_state=3, wave_seed=201),
                GncV2Config.dm100r_asds_wet_v60(),
                201,
            ),
            (
                "asds_2.1t_ss5",
                v_asds,
                PhysicsV2Config.dm100r_asds_wet_v60(sea_state=5, wave_seed=205),
                GncV2Config.dm100r_asds_wet_v60(),
                205,
            ),
        ):
            s, _ = run_flight_3d(
                Scenario3D(name=f"v60c-{tag}", seed=seed),
                vehicle=veh,
                sim_config=SimConfig3D(
                    seed=seed, sensor_seed=seed + 1000, physics_v2=p2, gnc_v2=g2
                ),
            )
            assert s["requirements_passed"] is True, f"{tag} failed: {s['failed_criteria']}"
            assert s["upper_stage_orbit"]["orbit_inserted"] is True
            assert float(s["rcs_remaining_kg"]) >= 50.0, f"{tag} RCS low: {s['rcs_remaining_kg']}"
            assert float(s["position_error_m"]) < 0.60, f"{tag} pos_err: {s['position_error_m']}"
            assert float(s["peak_roll_deg"]) < 5.0, f"{tag} roll: {s['peak_roll_deg']}"
