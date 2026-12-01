"""DM100 3D v4.0.0 Independent-Process UDP SIL Bridge (`dm100_fsw_node` <-> `dm100_plant_node`).

Proves true physical process separation between Flight Software (FSW) and MuJoCo 6DOF Plant:
  - `dm100_fsw_node` runs in an isolated OS process that NEVER imports `mujoco` or `plant_mujoco`.
  - Fixed binary UDP wire protocol (`MAGIC = b"DM40"`, monotonic sequence ID, CRC32 checksum)
    serializes `TelemetryPacket3D` -> FSW -> `ActuatorCommand3D` over `127.0.0.1`.
"""

from __future__ import annotations

import argparse
import json
import pickle
import socket
import struct
import subprocess
import sys
import zlib
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from dm100_3d.config import DM100VehicleConfig, GncV2Config
from dm100_3d.gnc.guidance_3d import Guidance3DSettings, RtlsController3D
from dm100_3d.gnc.mekf import SensorConfig3D
from dm100_3d.interfaces import ActuatorCommand3D, TelemetryPacket3D
from dm100_3d.physics.atmosphere_3d import Atmosphere3DSettings, Wind3DConfig

WIRE_MAGIC = b"DM40"
HEADER_STRUCT = struct.Struct("!4sIII")  # magic(4), seq(4), payload_len(4), crc32(4)


def pack_udp_frame(seq: int, obj: Any) -> bytes:
    """Serialize a wire packet with magic header, sequence number, and CRC32."""
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return HEADER_STRUCT.pack(WIRE_MAGIC, int(seq), len(payload), crc) + payload


def unpack_udp_frame(raw: bytes) -> tuple[int, Any]:
    """Validate magic, length, and CRC32 before decoding a UDP wire frame."""
    if len(raw) < HEADER_STRUCT.size:
        raise ValueError(f"Truncated UDP frame ({len(raw)} bytes)")
    magic, seq, length, crc = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != WIRE_MAGIC:
        raise ValueError(f"Invalid UDP wire magic: {magic!r}")
    payload = raw[HEADER_STRUCT.size :]
    if len(payload) != length:
        raise ValueError(f"Length mismatch: expected {length}, got {len(payload)}")
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("CRC32 checksum mismatch on UDP SIL frame")
    return int(seq), pickle.loads(payload)


def _run_fsw_server(host: str, port: int) -> None:
    """Independent FSW process event loop (verifies zero MuJoCo imports)."""
    if "mujoco" in sys.modules:
        raise RuntimeError("SIL VIOLATION: mujoco imported inside independent dm100_fsw_node!")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    actual_port = sock.getsockname()[1]
    # Emit ready handshake on stdout so parent Plant process knows bound ephemeral port
    print(
        json.dumps({"ready": True, "host": host, "port": actual_port, "pid": os_getpid()}),
        flush=True,
    )

    controller: RtlsController3D | None = None
    expected_seq = 0
    while True:
        raw, addr = sock.recvfrom(65535)
        seq, msg = unpack_udp_frame(raw)
        kind = msg.get("kind")
        if kind == "shutdown":
            sock.sendto(
                pack_udp_frame(seq, {"ok": True, "mujoco_loaded": "mujoco" in sys.modules}), addr
            )
            break
        if kind == "init":
            controller = RtlsController3D(
                vehicle=msg["vehicle"],
                atmo_settings=msg["forecast_atmo_settings"],
                wind_config=msg["forecast_wind_config"],
                sensor_config=msg["sensor_config"],
                guidance_settings=msg.get("settings", Guidance3DSettings()),
                gnc_v2=msg.get("gnc_v2", GncV2Config()),
            )
            expected_seq = seq + 1
            sock.sendto(
                pack_udp_frame(
                    seq,
                    {
                        "ok": True,
                        "pid": os_getpid(),
                        "mujoco_loaded": "mujoco" in sys.modules,
                    },
                ),
                addr,
            )
        elif kind == "step":
            if controller is None:
                raise RuntimeError("Received 'step' before 'init'")
            if seq != expected_seq:
                raise RuntimeError(f"Out-of-order UDP seq: expected {expected_seq}, got {seq}")
            expected_seq += 1
            t0 = perf_counter()
            pkt: TelemetryPacket3D = msg["telemetry"]
            cmd: ActuatorCommand3D = controller.step(pkt)
            fsw_ms = (perf_counter() - t0) * 1000.0
            sock.sendto(pack_udp_frame(seq, {"cmd": cmd, "fsw_ms": fsw_ms}), addr)
        else:
            raise ValueError(f"Unknown UDP SIL command kind: {kind!r}")
    sock.close()


def os_getpid() -> int:
    import os

    return os.getpid()


@dataclass(slots=True)
class UdpSilStats:
    fsw_pid: int
    plant_pid: int
    fsw_mujoco_loaded: bool
    total_packets: int
    mean_rtt_ms: float
    p99_rtt_ms: float
    max_rtt_ms: float
    mean_fsw_ms: float
    max_fsw_ms: float


class UdpSilControllerClient:
    """Drop-in Plant-side proxy that talks to an independent `dm100_fsw_node` over UDP."""

    def __init__(
        self,
        *,
        vehicle: DM100VehicleConfig,
        forecast_atmo_settings: Atmosphere3DSettings,
        forecast_wind_config: Wind3DConfig,
        sensor_config: SensorConfig3D,
        settings: Guidance3DSettings | None = None,
        gnc_v2: GncV2Config | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "dm100_3d.sil_bridge", "--role", "fsw", "--port", "0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline().strip()
        if not ready_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"dm100_fsw_node failed to start: {err}")
        info = json.loads(ready_line)
        self._addr = (str(info["host"]), int(info["port"]))
        self.fsw_pid = int(info["pid"])
        self.fsw_mujoco_loaded = False

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(timeout_s)
        self._seq = 0
        self.rtt_ms_samples: list[float] = []
        self.fsw_ms_samples: list[float] = []

        resp = self._rpc(
            {
                "kind": "init",
                "vehicle": vehicle,
                "forecast_atmo_settings": forecast_atmo_settings,
                "forecast_wind_config": forecast_wind_config,
                "sensor_config": sensor_config,
                "settings": settings or Guidance3DSettings(),
                "gnc_v2": gnc_v2 or GncV2Config(),
            }
        )
        self.fsw_mujoco_loaded = bool(resp.get("mujoco_loaded", False))

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        seq = self._seq
        self._seq += 1
        self._sock.sendto(pack_udp_frame(seq, payload), self._addr)
        raw, _ = self._sock.recvfrom(65535)
        r_seq, resp = unpack_udp_frame(raw)
        if r_seq != seq:
            raise RuntimeError(f"Mismatched UDP reply seq: sent {seq}, got {r_seq}")
        return resp

    def step(self, telemetry: TelemetryPacket3D) -> ActuatorCommand3D:
        t0 = perf_counter()
        resp = self._rpc({"kind": "step", "telemetry": telemetry})
        rtt_ms = (perf_counter() - t0) * 1000.0
        self.rtt_ms_samples.append(rtt_ms)
        self.fsw_ms_samples.append(float(resp["fsw_ms"]))
        return resp["cmd"]

    def stats(self) -> UdpSilStats:
        import numpy as np

        rtts = np.asarray(self.rtt_ms_samples or [0.0], dtype=np.float64)
        fsws = np.asarray(self.fsw_ms_samples or [0.0], dtype=np.float64)
        return UdpSilStats(
            fsw_pid=self.fsw_pid,
            plant_pid=os_getpid(),
            fsw_mujoco_loaded=self.fsw_mujoco_loaded,
            total_packets=len(self.rtt_ms_samples),
            mean_rtt_ms=float(np.mean(rtts)),
            p99_rtt_ms=float(np.percentile(rtts, 99)),
            max_rtt_ms=float(np.max(rtts)),
            mean_fsw_ms=float(np.mean(fsws)),
            max_fsw_ms=float(np.max(fsws)),
        )

    def close(self) -> None:
        try:
            resp = self._rpc({"kind": "shutdown"})
            self.fsw_mujoco_loaded = bool(resp.get("mujoco_loaded", self.fsw_mujoco_loaded))
        except Exception:
            pass
        finally:
            self._sock.close()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def __enter__(self) -> UdpSilControllerClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="DM100 3D v4.0.0 UDP SIL FSW node")
    parser.add_argument("--role", choices=["fsw"], required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    if args.role == "fsw":
        _run_fsw_server(args.host, args.port)


if __name__ == "__main__":
    main()
