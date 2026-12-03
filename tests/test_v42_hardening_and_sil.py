"""DM100 3D v4.2.0 FSW Hardening, Powered Fin-Jam FDIR, CSI Gate & Binary UDP SIL Tests."""

from __future__ import annotations

import socket
from math import radians
from pathlib import Path

import numpy as np
import pytest

from dm100_3d._backend import get_cpp_backend
from dm100_3d.config import DM100VehicleConfig, GncV2Config
from dm100_3d.gnc.fdir_3d import CausalFdir3D
from dm100_3d.gnc.guidance_3d import Guidance3DSettings, RtlsController3D
from dm100_3d.gnc.mekf import SensorConfig3D
from dm100_3d.gnc.stability_analysis import verify_block2_csi_gate
from dm100_3d.interfaces import ActuatorCommand3D, GuidanceDiagnostics3D, TelemetryPacket3D
from dm100_3d.physics import Atmosphere3DSettings, Wind3DConfig
from dm100_3d.sil_bridge import (
    MSG_ERR_ACK,
    MSG_STEP_REQ,
    STATUS_ACK_STRUCT,
    UdpSilControllerClient,
    encode_telemetry,
    locate_native_fsw_daemon,
    pack_udp_frame,
    unpack_udp_frame,
)


def test_v42_fsw_abi_and_zero_pickle_sil_isolation() -> None:
    """v4.2.0 enforces ABI >= 420, header-wide clang-tidy, zero pickle, and pure FSW isolation."""
    repo_root = Path(__file__).resolve().parents[1]

    # 1. Pure FSW files must NEVER include mujoco, dm100/plant, or v40_nextgen
    for rel in (
        "cpp/src/fsw_lib.cpp",
        "cpp/src/fsw_sil_daemon.cpp",
        "cpp/tests/fsw_sanitizer_test.cpp",
    ):
        text = (repo_root / rel).read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.lstrip().startswith("#include"):
                assert "mujoco" not in line.lower(), f"Forbidden include in {rel}: {line}"
                assert "dm100/plant" not in line, f"Forbidden plant include in {rel}: {line}"
                assert "v40_nextgen" not in line, (
                    f"Forbidden plant nextgen include in {rel}: {line}"
                )

    # 2. Zero pickle in sil_bridge.py
    sil_src = (repo_root / "src/dm100_3d/sil_bridge.py").read_text(encoding="utf-8")
    assert "import pickle" not in sil_src
    assert "pickle.loads" not in sil_src
    assert "pickle.dumps" not in sil_src

    # 3. Repository .clang-tidy covers all headers under cpp/include/dm100/
    ct_cfg = (repo_root / ".clang-tidy").read_text(encoding="utf-8")
    assert "HeaderFilterRegex" in ct_cfg
    assert "cpp/include/dm100/" in ct_cfg

    cpp = get_cpp_backend()
    if cpp is not None:
        assert cpp.fsw_abi_version() >= 420


def test_v42_powered_landing_burn_fin_jam_fdir_zero_fp() -> None:
    """Powered landing-burn Fin-Jam FDIR isolates jams with 0 FP under ignition roll kicks."""
    veh = DM100VehicleConfig.block2()
    fdir = CausalFdir3D(
        vehicle=veh,
        control_dt_s=0.02,
        observation_delay_steps=0,
        action_delay_steps=0,
        allow_powered_fin_jam_fdir=True,
    )

    # First: 20 ticks of healthy powered landing burn with strong 3-engine ignition roll transients
    for k in range(20):
        t = 350.0 + k * 0.02
        cmd = ActuatorCommand3D(
            throttle_cmd=0.72,
            active_engines=3,
            deploy_fins=True,
            fin_deflection_rad=(radians(4.0), radians(-2.0), radians(2.0), radians(-2.0)),
            phase="landing_burn",
        )
        fdir.record_command(cmd)
        pkt = TelemetryPacket3D(
            time_s=t,
            measurement_time_s=t,
            pos_enu_m=(50.0, -10.0, 1_100.0 - 1.8 * k),
            vel_enu_m_s=(-10.0, 2.0, -90.0),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_body_rad_s=(0.0, 0.0, 0.06 if (k % 2 == 0) else -0.06),
            accel_body_m_s2=(0.0, 0.0, 32.0),
            main_propellant_kg=3_400.0,
            rcs_propellant_kg=100.0,
            gear_extension=0.0,
            fin_deflection_rad=tuple(float(x) for x in fdir._fin_hat),
            fin_extension=1.0,
            gimbal_rad=(0.0, 0.0),
            engine_throttle=0.72,
            upper_attached=False,
            on_pad=False,
            touchdown_detected=False,
            active_engines=3,
            restarts_used=2,
        )
        st = fdir.update(
            pkt=pkt,
            q_pa=4_500.0,
            vel_enu_m_s=pkt.vel_enu_m_s,
            pos_enu_m=pkt.pos_enu_m,
            accel_dist_world_m_s2=(0.0, 0.0, 0.0),
            torque_bias_body_nm=(0.0, 0.0, 0.0),
            mass_kg=13_200.0,
        )
        assert not any(st.fin_jammed_4), f"False positive fin jam at tick {k}: {st.fin_jammed_4}"

    # Next: jam fin #2 at -11 deg during powered landing burn while commanded to +3 deg
    for k in range(15):
        t = 350.4 + k * 0.02
        cmd = ActuatorCommand3D(
            throttle_cmd=0.72,
            active_engines=3,
            deploy_fins=True,
            fin_deflection_rad=(radians(4.0), radians(-2.0), radians(3.0), radians(-2.0)),
            phase="landing_burn",
        )
        fdir.record_command(cmd)
        meas = [float(x) for x in fdir._fin_hat]
        meas[2] = radians(-11.0)
        pkt = TelemetryPacket3D(
            time_s=t,
            measurement_time_s=t,
            pos_enu_m=(45.0, -9.0, 1_050.0 - 1.8 * k),
            vel_enu_m_s=(-9.0, 2.0, -88.0),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            omega_body_rad_s=(0.0, 0.0, 0.05 if (k % 2 == 0) else -0.05),
            accel_body_m_s2=(0.0, 0.0, 32.0),
            main_propellant_kg=3_300.0,
            rcs_propellant_kg=100.0,
            gear_extension=0.0,
            fin_deflection_rad=(meas[0], meas[1], meas[2], meas[3]),
            fin_extension=1.0,
            gimbal_rad=(0.0, 0.0),
            engine_throttle=0.72,
            upper_attached=False,
            on_pad=False,
            touchdown_detected=False,
            active_engines=3,
            restarts_used=2,
        )
        st = fdir.update(
            pkt=pkt,
            q_pa=4_500.0,
            vel_enu_m_s=pkt.vel_enu_m_s,
            pos_enu_m=pkt.pos_enu_m,
            accel_dist_world_m_s2=(0.0, 0.0, 0.0),
            torque_bias_body_nm=(0.0, 0.0, 0.0),
            mass_kg=13_100.0,
        )

    assert st.fin_jammed_4 == (False, False, True, False)
    assert st.fin_jam_detected_time_s is not None
    assert (st.fin_jam_detected_time_s - 350.4) <= 0.12


def test_v42_block2_12regime_csi_bode_gate() -> None:
    """All 12 Block 2 CSI regimes (incl. M_alpha, M_q, and dual TVC+Fin) clear GM/PM/Flex gates."""
    reports = verify_block2_csi_gate()
    assert len(reports) == 12
    for rep in reports:
        assert rep.passed, (
            f"Block 2 CSI gate failed for {rep.name}: "
            f"GM={rep.worst_gm_db:.2f}dB, PM={rep.worst_pm_deg:.1f}deg, "
            f"F1={rep.worst_flex1_peak_db:.2f}dB, F2={rep.worst_flex2_peak_db:.2f}dB"
        )
        assert rep.worst_gm_db >= 6.0
        assert rep.worst_pm_deg >= 35.0
        assert rep.worst_flex1_peak_db <= -10.0
        assert rep.worst_flex2_peak_db <= -10.0


def test_v42_binary_dm42_frame_validation_and_negative_cases() -> None:
    """DM42 binary framing strictly rejects bad magic, truncated frames, and corrupted CRC32."""
    good = pack_udp_frame(MSG_STEP_REQ, 7, b"\x01\x02\x03\x04")
    mt, seq, payload = unpack_udp_frame(good)
    assert (mt, seq, payload) == (MSG_STEP_REQ, 7, b"\x01\x02\x03\x04")

    with pytest.raises(ValueError, match="Truncated"):
        unpack_udp_frame(good[:10])
    with pytest.raises(ValueError, match="magic"):
        unpack_udp_frame(b"XXXX" + good[4:])
    with pytest.raises(ValueError, match="length mismatch"):
        unpack_udp_frame(good[:-1])
    corrupted = bytearray(good)
    corrupted[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        unpack_udp_frame(bytes(corrupted))


@pytest.mark.parametrize(
    "backend",
    ["python_fsw", "native_cpp"],
)
def test_v42_udp_sil_binary_daemon_parity_and_diagnostics(backend: str) -> None:
    """Zero-pickle DM42 UDP SIL matches reference parity and exposes diagnostics()."""
    if backend == "native_cpp" and locate_native_fsw_daemon() is None:
        pytest.skip("Native C++20 dm100_fsw_daemon not built in this environment")

    veh = DM100VehicleConfig.block2()
    atmo = Atmosphere3DSettings(latitude_deg=37.0, coriolis_enabled=True)
    wind = Wind3DConfig()
    sens = SensorConfig3D()
    gv2_base = GncV2Config.full_v32()
    gv2 = GncV2Config(
        **{
            **{f: getattr(gv2_base, f) for f in gv2_base.__dataclass_fields__},
            "use_online_mpc": False,
        }
    )
    ref_ctrl = RtlsController3D(
        vehicle=veh,
        atmo_settings=atmo,
        wind_config=wind,
        sensor_config=sens,
        guidance_settings=Guidance3DSettings(),
        gnc_v2=gv2,
    )

    with UdpSilControllerClient(
        vehicle=veh,
        forecast_atmo_settings=atmo,
        forecast_wind_config=wind,
        sensor_config=sens,
        gnc_v2=gv2,
        backend=backend,
    ) as client:
        for i in range(30):
            t = i * 0.02
            pkt = TelemetryPacket3D(
                time_s=t,
                measurement_time_s=t,
                pos_enu_m=(0.0, 0.0, 18.0 + 0.2 * t * t),
                vel_enu_m_s=(0.0, 0.0, 0.4 * t),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                omega_body_rad_s=(0.0, 0.0, 0.0),
                accel_body_m_s2=(0.0, 0.0, 15.0),
                main_propellant_kg=max(60_000.0, 69_500.0 - 380.0 * t),
                rcs_propellant_kg=150.0,
                gear_extension=0.0,
                fin_deflection_rad=(0.0, 0.0, 0.0, 0.0),
                fin_extension=0.0,
                gimbal_rad=(0.0, 0.0),
                engine_throttle=1.0,
                upper_attached=True,
                on_pad=(t < 1.6),
                touchdown_detected=False,
                active_engines=7,
                restarts_used=0,
                hold_down_clamped=(t < 1.6),
                engine_chamber_pressure_ratio_7=(1.0,) * 7,
            )
            c_ref = ref_ctrl.step(pkt)
            c_sil = client.step(pkt)
            assert c_sil.throttle_cmd == pytest.approx(c_ref.throttle_cmd, abs=1e-10)
            assert np.allclose(c_sil.gimbal_rad, c_ref.gimbal_rad, atol=1e-9)
            assert c_sil.phase == c_ref.phase
            assert c_sil.release_hold_down == c_ref.release_hold_down

        # Negative test: send corrupted CRC frame directly to live daemon and verify ERR_ACK
        probe_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe_sock.settimeout(2.0)
        try:
            bad_frame = bytearray(pack_udp_frame(MSG_STEP_REQ, client._seq, encode_telemetry(pkt)))
            bad_frame[-1] ^= 0x55
            probe_sock.sendto(bytes(bad_frame), client._addr)
            raw_err, _ = probe_sock.recvfrom(1024)
            r_type, _, r_pay = unpack_udp_frame(raw_err)
            assert r_type == MSG_ERR_ACK
            ok, err_code, _, _ = STATUS_ACK_STRUCT.unpack(r_pay)
            assert ok == 0 and err_code == 4  # BAD_CRC32
        finally:
            probe_sock.close()

        diag = client.diagnostics()
        assert isinstance(diag, GuidanceDiagnostics3D)
        assert diag.phase == "ascent"
        st = client.stats()
        assert st.fsw_pid != st.plant_pid
        assert st.fsw_mujoco_loaded is False
        assert st.total_packets == 30
        assert st.wire_protocol == "DM42_BINARY"
        assert st.native_cpp_daemon is (backend == "native_cpp")
