"""DM100 3D v4.2.0 Fixed-Size Binary UDP SIL Bridge (`dm100_fsw_daemon` <-> `dm100_plant_node`).

Proves true physical OS process separation between Flight Software (FSW) and MuJoCo 6DOF Plant:
  - ZERO `pickle` anywhere: fixed-size little-endian IEEE-754 binary framing (`MAGIC = b"DM42"`,
    20-byte header with `msg_type`, monotonic `seq`, `payload_len`, and IEEE 802.3 `crc32`),
    byte-identical to `cpp/include/dm100/abi/udp_wire_v42.hpp`.
  - Automatically launches the standalone native C++20 `dm100_fsw_daemon` executable (linked ONLY
    to `dm100_fsw` — zero Python, zero MuJoCo) when installed and `use_online_mpc` is False, or
    an isolated Python FSW process speaking the identical binary `DM42` wire protocol (asserting
    `"mujoco" not in sys.modules`).
  - Implements full `ControllerProtocol3D` (`step()` + `diagnostics()`), safe startup timeout,
    and guaranteed `try/finally` child cleanup.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from dm100_3d.config import (
    AscentGateConfig,
    DM100VehicleConfig,
    GncV2Config,
    GridFinConfig,
    PropellantBudget,
    PropulsionConfig,
    UpperStageConfig,
    VehicleGeometry,
)
from dm100_3d.gnc.guidance_3d import Guidance3DSettings, RtlsController3D
from dm100_3d.gnc.mekf import SensorConfig3D
from dm100_3d.gnc.notch_filter import StructuralFilterConfig, design_elliptic_lpf_sos
from dm100_3d.interfaces import (
    ActuatorCommand3D,
    GuidanceDiagnostics3D,
    TelemetryPacket3D,
)
from dm100_3d.physics.atmosphere_3d import Atmosphere3DSettings, Wind3DConfig

WIRE_MAGIC = b"DM42"
WIRE_MAGIC_V43 = b"DM43"
HEADER_STRUCT = struct.Struct("<4sHHIII")  # 20 bytes
HEADER_PREFIX_STRUCT = struct.Struct("<4sHHII")  # 16 bytes (covered by DM43 CRC32C)
INIT_REQ_STRUCT = struct.Struct("<34d32d12d12d4d4d4i4I")  # 816 bytes
INIT_ACK_STRUCT = struct.Struct("<4I")  # 16 bytes
TELEMETRY_STRUCT = struct.Struct("<69d2i2I")  # 568 bytes
ACTUATOR_ACK_STRUCT = struct.Struct("<25d4i4I")  # 232 bytes
STATUS_ACK_STRUCT = struct.Struct("<4I")  # 16 bytes

MSG_INIT_REQ = 1
MSG_INIT_ACK = 2
MSG_STEP_REQ = 3
MSG_STEP_ACK = 4
MSG_SHUTDOWN_REQ = 5
MSG_SHUTDOWN_ACK = 6
MSG_HEARTBEAT_REQ = 7
MSG_HEARTBEAT_ACK = 8
MSG_ERR_ACK = 99

ERR_NAMES: dict[int, str] = {
    0: "OK",
    1: "TRUNCATED",
    2: "BAD_MAGIC",
    3: "BAD_LENGTH",
    4: "BAD_CRC32",
    5: "OUT_OF_ORDER_SEQ",
    6: "NOT_INITIALIZED",
    7: "UNKNOWN_MSG",
    8: "NON_FINITE_FLOAT",
    9: "ABI_MISMATCH",
}

PHASE_NAMES: tuple[str, ...] = (
    "ascent",
    "flip",
    "boostback",
    "coast",
    "entry_burn",
    "aero_glide",
    "landing_burn",
    "touchdown_settle",
)
PHASE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(PHASE_NAMES)}

MISSION_MODE_NAMES: tuple[str, ...] = ("RTLS", "DOWNRANGE_SPLASHDOWN_ABORT", "ASDS")
MISSION_MODE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(MISSION_MODE_NAMES)}

FDIR_STATE_NAMES: tuple[str, ...] = (
    "NOMINAL",
    "ENGINE_OUT_RTLS",
    "ENGINE_OUT_ABORT",
    "FIN_JAM",
    "MULTI_FAULT",
)
FDIR_STATE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(FDIR_STATE_NAMES)}

RL_MODE_TO_ID: dict[str, int] = {"none": 0, "pure_rl": 1, "hybrid_cbf": 2}
ID_TO_RL_MODE: tuple[str, ...] = ("none", "pure_rl", "hybrid_cbf")

# Bitflag constants matching `cpp/include/dm100/abi/udp_wire_v42.hpp`
_TEL_UPPER_ATTACHED = 1 << 0
_TEL_ON_PAD = 1 << 1
_TEL_TOUCHDOWN = 1 << 2
_TEL_PACKET_DROPPED = 1 << 3
_TEL_GPS_VALID = 1 << 4
_TEL_HAS_GPS_POS = 1 << 5
_TEL_HAS_GPS_VEL = 1 << 6
_TEL_ATTITUDE_VALID = 1 << 7
_TEL_STAR_TRACKER_VALID = 1 << 8
_TEL_HAS_STAR_TRACKER_QUAT = 1 << 9
_TEL_RADAR_ALT_VALID = 1 << 10
_TEL_HAS_CHAMBER_P7 = 1 << 11
_TEL_DECK_DATALINK_VALID = 1 << 12
_TEL_HOLD_DOWN_CLAMPED = 1 << 13
_TEL_HAS_TMR_IMU = 1 << 14
_TEL_BARO_ALT_VALID = 1 << 15

_INIT_CORIOLIS = 1 << 0
_INIT_PLANAR_CORIOLIS = 1 << 1
_INIT_USE_FDIR_V2 = 1 << 2
_INIT_USE_BLOCK2_HARDENING = 1 << 3
_INIT_USE_ASDS_LANDING = 1 << 4
_INIT_ASDS_AUTO_SELECT = 1 << 5
_INIT_USE_STRUCTURAL_FILTER = 1 << 6
_INIT_USE_WGS84_GRAVITY = 1 << 7
_INIT_USE_SRP_IIP_FF = 1 << 8
_INIT_USE_HOLD_DOWN_SEQ = 1 << 9
_INIT_USE_STRAPDOWN_MEKF = 1 << 10
_INIT_USE_GE_FF = 1 << 11
_INIT_USE_ULLAGE_SEQ = 1 << 12
_INIT_USE_SENSOR_FDIR = 1 << 13
_INIT_USE_DUAL_TANK = 1 << 14
_INIT_USE_ONLINE_MPC = 1 << 15
_INIT_USE_CATCH_TOWER = 1 << 16
_INIT_USE_V43_HOVERSLAM_SEP = 1 << 17
_INIT_USE_V50_FULL_THERMO_TVC = 1 << 18
_INIT_USE_V60_CORE_PHYSICS = 1 << 19
_INIT_USE_NATIVE_CPP_MPC = 1 << 20
_INIT_USE_3RATE_AVIONICS = 1 << 21
_INIT_USE_V65_ALLOCATOR = 1 << 22
_INIT_USE_V65_NUM_HARDENING = 1 << 23
_INIT_USE_V65_THERMO_PROP = 1 << 24
_INIT_USE_V65_SMOOTH_GNC = 1 << 25
_INIT_USE_V65_AUTONOMY_FDIR = 1 << 26
_INIT_USE_V70_GROUND_VORTEX_FF = 1 << 27
_INIT_USE_V82_ZEROHOVER_GLIDE = 1 << 28

_ACT_DEPLOY_FINS = 1 << 0
_ACT_DEPLOY_GEAR = 1 << 1
_ACT_HAS_ENGINE_MASK = 1 << 2
_ACT_HAS_ENGINE_THROTTLES = 1 << 3
_ACT_RELEASE_HOLD_DOWN = 1 << 4
_ACT_PAD_ABORT = 1 << 5


def _build_crc32c_table() -> tuple[int, ...]:
    tbl = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c >> 1) ^ 0x82F63B78) if (c & 1) else (c >> 1)
        tbl.append(c & 0xFFFFFFFF)
    return tuple(tbl)


_CRC32C_TABLE: tuple[int, ...] = _build_crc32c_table()


def crc32c(data: bytes) -> int:
    """Castagnoli CRC32C (0x82F63B78), bit-identical to `dm100::abi::udp_crc32c_update`."""
    c = 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return (~c) & 0xFFFFFFFF


def pack_udp_frame(msg_type: int, seq: int, payload: bytes, flags: int = 0) -> bytes:
    """Wrap raw binary payload in a DM42 UDP frame with IEEE 802.3 CRC32."""
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return (
        HEADER_STRUCT.pack(WIRE_MAGIC, int(msg_type), int(flags), int(seq), len(payload), crc)
        + payload
    )


def pack_udp_frame_v43(msg_type: int, seq: int, payload: bytes, flags: int = 1) -> bytes:
    """Wrap payload in a hardened DM43 frame with Castagnoli CRC32C over header[0..15] + payload."""
    hdr16 = HEADER_PREFIX_STRUCT.pack(
        WIRE_MAGIC_V43, int(msg_type), int(flags), int(seq), len(payload)
    )
    crc = crc32c(hdr16 + payload)
    return hdr16 + struct.pack("<I", crc) + payload


def unpack_udp_frame(raw: bytes) -> tuple[int, int, bytes]:
    """Validate DM42 or DM43 header magic, payload length, and CRC32/CRC32C."""
    if len(raw) < HEADER_STRUCT.size:
        raise ValueError(f"Truncated DM42 UDP frame ({len(raw)} bytes)")
    magic, msg_type, _flags, seq, length, crc = HEADER_STRUCT.unpack_from(raw, 0)
    if magic not in (WIRE_MAGIC, WIRE_MAGIC_V43):
        raise ValueError(f"Invalid DM42 UDP wire magic: {magic!r}")
    payload = raw[HEADER_STRUCT.size :]
    if len(payload) != length:
        raise ValueError(f"DM42 length mismatch: expected {length}, got {len(payload)}")
    if magic == WIRE_MAGIC_V43:
        if crc32c(raw[:16] + payload) != crc:
            raise ValueError("DM43 CRC32C header+payload checksum mismatch on UDP SIL frame")
    elif (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("DM42 CRC32 checksum mismatch on UDP SIL frame")
    return int(msg_type), int(seq), payload


def unpack_udp_frame_v43(raw: bytes) -> tuple[int, int, bytes]:
    """Strictly validate a hardened DM43 frame (header+payload Castagnoli CRC32C)."""
    if len(raw) < HEADER_STRUCT.size or raw[:4] != WIRE_MAGIC_V43:
        raise ValueError(f"Invalid DM43 UDP wire magic: {raw[:4]!r}")
    return unpack_udp_frame(raw)


def encode_init_req(
    *,
    vehicle: DM100VehicleConfig,
    atmo: Atmosphere3DSettings,
    wind: Wind3DConfig,
    sensor_config: SensorConfig3D,
    settings: Guidance3DSettings,
    gnc_v2: GncV2Config,
) -> bytes:
    """Pack mission/vehicle/GNC init parameters into fixed 816-byte `UdpInitReqV42`."""
    # Extract up to 8 forecast wind knots (altitude, speed)
    wx_knots = list(wind.forecast_wind_x_profile)[:8]
    wy_knots = list(wind.forecast_wind_y_profile)[:8]
    n_knots = min(8, max(len(wx_knots), len(wy_knots)))
    zx = [0.0] * 8
    wx = [0.0] * 8
    zy = [0.0] * 8
    wy = [0.0] * 8
    for i in range(n_knots):
        if i < len(wx_knots):
            zx[i], wx[i] = float(wx_knots[i][0]), float(wx_knots[i][1])
        if i < len(wy_knots):
            zy[i], wy[i] = float(wy_knots[i][0]), float(wy_knots[i][1])

    # Precompute 4th-order Elliptic CSI SOS sections (2 biquads) matching C++20 FSW
    sos_a = [0.0] * 12
    sos_b = [0.0] * 12
    zi_a = [0.0] * 4
    zi_b = [0.0] * 4
    sos_n = 0
    if gnc_v2.use_structural_filter:
        from scipy.signal import sosfilt_zi

        fcfg = StructuralFilterConfig()
        s_a = design_elliptic_lpf_sos(
            fcfg.ascent_cutoff_hz,
            sample_rate_hz=fcfg.sample_rate_hz,
            order=fcfg.order,
            rp_db=fcfg.passband_ripple_db,
            rs_db=fcfg.stopband_atten_db,
        )
        s_b = design_elliptic_lpf_sos(
            fcfg.booster_cutoff_hz,
            sample_rate_hz=fcfg.sample_rate_hz,
            order=fcfg.order,
            rp_db=fcfg.passband_ripple_db,
            rs_db=fcfg.stopband_atten_db,
        )
        za = sosfilt_zi(s_a)
        zb = sosfilt_zi(s_b)
        sos_n = min(2, int(s_a.shape[0]))
        for s_idx in range(sos_n):
            for c in range(6):
                sos_a[s_idx * 6 + c] = float(s_a[s_idx, c])
                sos_b[s_idx * 6 + c] = float(s_b[s_idx, c])
            for z in range(2):
                zi_a[s_idx * 2 + z] = float(za[s_idx, z])
                zi_b[s_idx * 2 + z] = float(zb[s_idx, z])

    bf = 0
    if atmo.coriolis_enabled:
        bf |= _INIT_CORIOLIS
    if getattr(atmo, "planar_coriolis_only", False):
        bf |= _INIT_PLANAR_CORIOLIS
    if gnc_v2.use_fdir_v2:
        bf |= _INIT_USE_FDIR_V2
    if gnc_v2.use_block2_margin_hardening:
        bf |= _INIT_USE_BLOCK2_HARDENING
    if gnc_v2.use_asds_landing:
        bf |= _INIT_USE_ASDS_LANDING
    if gnc_v2.asds_auto_select:
        bf |= _INIT_ASDS_AUTO_SELECT
    if gnc_v2.use_structural_filter:
        bf |= _INIT_USE_STRUCTURAL_FILTER
    if gnc_v2.use_wgs84_gravity:
        bf |= _INIT_USE_WGS84_GRAVITY
    if gnc_v2.use_srp_iip_feedforward:
        bf |= _INIT_USE_SRP_IIP_FF
    if gnc_v2.use_hold_down_sequencer:
        bf |= _INIT_USE_HOLD_DOWN_SEQ
    if gnc_v2.use_strapdown_mekf:
        bf |= _INIT_USE_STRAPDOWN_MEKF
    if gnc_v2.use_ground_effect_feedforward:
        bf |= _INIT_USE_GE_FF
    if gnc_v2.use_ullage_sequencer:
        bf |= _INIT_USE_ULLAGE_SEQ
    if gnc_v2.use_sensor_fdir:
        bf |= _INIT_USE_SENSOR_FDIR
    if gnc_v2.use_dual_tank_mass_props:
        bf |= _INIT_USE_DUAL_TANK
    if gnc_v2.use_online_mpc:
        bf |= _INIT_USE_ONLINE_MPC
    if gnc_v2.use_chopstick_catch:
        bf |= _INIT_USE_CATCH_TOWER
    if vehicle.use_v43_hoverslam_sep:
        bf |= _INIT_USE_V43_HOVERSLAM_SEP
    if vehicle.use_v50_full_thermo_tvc:
        bf |= _INIT_USE_V50_FULL_THERMO_TVC
    if vehicle.use_v60_core_physics:
        bf |= _INIT_USE_V60_CORE_PHYSICS
    if gnc_v2.use_native_cpp_mpc:
        bf |= _INIT_USE_NATIVE_CPP_MPC
    if gnc_v2.use_3rate_avionics:
        bf |= _INIT_USE_3RATE_AVIONICS
    if gnc_v2.use_v65_allocator:
        bf |= _INIT_USE_V65_ALLOCATOR
    if gnc_v2.use_v65_numerical_hardening:
        bf |= _INIT_USE_V65_NUM_HARDENING
    if gnc_v2.use_v65_thermo_prop:
        bf |= _INIT_USE_V65_THERMO_PROP
    if gnc_v2.use_v65_smooth_gnc:
        bf |= _INIT_USE_V65_SMOOTH_GNC
    if gnc_v2.use_v65_autonomy_fdir:
        bf |= _INIT_USE_V65_AUTONOMY_FDIR
    if gnc_v2.use_v70_ground_vortex_ff:
        bf |= _INIT_USE_V70_GROUND_VORTEX_FF
    if gnc_v2.use_v82_zerohover_glide:
        bf |= _INIT_USE_V82_ZEROHOVER_GLIDE

    return INIT_REQ_STRUCT.pack(
        float(atmo.latitude_deg),
        float(settings.control_dt_s),
        float(gnc_v2.launch_azimuth_deg),
        float(gnc_v2.asds_anchor_xy_m[0]),
        float(gnc_v2.asds_anchor_xy_m[1]),
        float(gnc_v2.asds_deck_mean_z_m),
        float(atmo.sea_level_temperature_k),
        float(atmo.sea_level_pressure_pa),
        float(atmo.density_scale),
        float(atmo.upper_air_density_scale),
        float(vehicle.geometry.body_length_m),
        float(vehicle.geometry.body_radius_m),
        float(vehicle.geometry.airframe_mass_kg),
        float(vehicle.geometry.gear_mass_kg),
        float(vehicle.propellant.main_propellant_kg),
        float(vehicle.propellant.rcs_propellant_kg),
        float(vehicle.propulsion.sea_level_thrust_n),
        float(vehicle.propulsion.sea_level_isp_s),
        float(vehicle.fins.installed_area_m2),
        float(vehicle.fins.per_fin_area_m2),
        float(vehicle.fins.deflection_rate_deg_s),
        float(vehicle.fins.actuator_time_constant_s),
        float(vehicle.upper_stage.dry_mass_kg),
        float(vehicle.upper_stage.propellant_mass_kg),
        float(vehicle.upper_stage.payload_mass_kg),
        float(vehicle.ascent_gate.separation_min_main_propellant_kg),
        float(vehicle.ascent_gate.separation_min_speed_m_s),
        float(gnc_v2.srp_nominal_eta),
        float(gnc_v2.hold_down_duration_s),
        0.0,  # reserved ullage
        float(gnc_v2.asds_rtls_min_prop_kg),
        float(vehicle.geometry.engine_mass_kg),
        float(vehicle.geometry.upper_length_m),
        float(vehicle.upper_stage.fairing_mass_kg),
        *zx,
        *wx,
        *zy,
        *wy,
        *sos_a,
        *sos_b,
        *zi_a,
        *zi_b,
        int(sensor_config.observation_delay_steps),
        int(sensor_config.action_delay_steps),
        int(n_knots),
        int(sos_n),
        int(bf),
        int(RL_MODE_TO_ID.get(str(gnc_v2.rl_mode), 0)),
        420,
        0,
    )


def decode_init_req(
    payload: bytes,
) -> tuple[
    DM100VehicleConfig,
    Atmosphere3DSettings,
    Wind3DConfig,
    SensorConfig3D,
    Guidance3DSettings,
    GncV2Config,
]:
    """Decode fixed 816-byte `UdpInitReqV42` back into typed Python config dataclasses."""
    vals = INIT_REQ_STRUCT.unpack(payload)
    d = vals[:34]
    zx = vals[34:42]
    wx = vals[42:50]
    zy = vals[50:58]
    wy = vals[58:66]
    # ints start after 34 + 32 + 12 + 12 + 4 + 4 = 98 doubles
    obs_d, act_d, n_knots, _sos_n, bf, rl_id, _abi, _res = vals[98:]

    veh = DM100VehicleConfig(
        geometry=VehicleGeometry(
            body_length_m=float(d[10]),
            body_radius_m=float(d[11]),
            engine_mass_kg=float(d[31]) if float(d[31]) > 0.0 else 1_050.0,
            airframe_mass_kg=float(d[12]),
            gear_mass_kg=float(d[13]),
            upper_length_m=float(d[32]) if float(d[32]) > 0.0 else 9.0,
        ),
        propellant=PropellantBudget(
            main_propellant_kg=float(d[14]),
            rcs_propellant_kg=float(d[15]),
        ),
        propulsion=PropulsionConfig(
            sea_level_thrust_n=float(d[16]),
            sea_level_isp_s=float(d[17]),
        ),
        fins=GridFinConfig(
            installed_area_m2=float(d[18]),
            per_fin_area_m2=float(d[19]),
            deflection_rate_deg_s=float(d[20]),
            actuator_time_constant_s=float(d[21]),
        ),
        upper_stage=UpperStageConfig(
            dry_mass_kg=float(d[22]),
            propellant_mass_kg=float(d[23]),
            payload_mass_kg=float(d[24]),
            fairing_mass_kg=max(0.0, float(d[33])),
        ),
        ascent_gate=AscentGateConfig(
            separation_min_main_propellant_kg=float(d[25]),
            separation_min_speed_m_s=float(d[26]),
        ),
        use_v43_hoverslam_sep=bool(bf & _INIT_USE_V43_HOVERSLAM_SEP),
        use_v50_full_thermo_tvc=bool(bf & _INIT_USE_V50_FULL_THERMO_TVC),
        use_v60_core_physics=bool(bf & _INIT_USE_V60_CORE_PHYSICS),
    )
    atmo = Atmosphere3DSettings(
        latitude_deg=float(d[0]),
        coriolis_enabled=bool(bf & _INIT_CORIOLIS),
        sea_level_temperature_k=float(d[6]),
        sea_level_pressure_pa=float(d[7]),
        density_scale=float(d[8]),
        upper_air_density_scale=float(d[9]),
    )
    n_k = max(0, min(8, int(n_knots)))
    if n_k >= 2:
        wind = Wind3DConfig(
            forecast_wind_x_profile=tuple((float(zx[i]), float(wx[i])) for i in range(n_k)),
            forecast_wind_y_profile=tuple((float(zy[i]), float(wy[i])) for i in range(n_k)),
        )
    else:
        wind = Wind3DConfig()
    sc = SensorConfig3D(observation_delay_steps=int(obs_d), action_delay_steps=int(act_d))
    gs = Guidance3DSettings(control_dt_s=float(d[1]))
    gv2 = GncV2Config(
        use_wgs84_gravity=bool(bf & _INIT_USE_WGS84_GRAVITY),
        use_dual_tank_mass_props=bool(bf & _INIT_USE_DUAL_TANK),
        use_srp_iip_feedforward=bool(bf & _INIT_USE_SRP_IIP_FF),
        use_ground_effect_feedforward=bool(bf & _INIT_USE_GE_FF),
        use_structural_filter=bool(bf & _INIT_USE_STRUCTURAL_FILTER),
        use_strapdown_mekf=bool(bf & _INIT_USE_STRAPDOWN_MEKF),
        use_online_mpc=bool(bf & _INIT_USE_ONLINE_MPC),
        use_fdir_v2=bool(bf & _INIT_USE_FDIR_V2),
        srp_nominal_eta=float(d[27]),
        use_asds_landing=bool(bf & _INIT_USE_ASDS_LANDING),
        asds_auto_select=bool(bf & _INIT_ASDS_AUTO_SELECT),
        asds_anchor_xy_m=(float(d[3]), float(d[4])),
        asds_deck_mean_z_m=float(d[5]),
        asds_rtls_min_prop_kg=float(d[30]),
        rl_mode=ID_TO_RL_MODE[rl_id] if 0 <= rl_id < len(ID_TO_RL_MODE) else "none",
        use_block2_margin_hardening=bool(bf & _INIT_USE_BLOCK2_HARDENING),
        use_hold_down_sequencer=bool(bf & _INIT_USE_HOLD_DOWN_SEQ),
        hold_down_duration_s=float(d[28]),
        use_ullage_sequencer=bool(bf & _INIT_USE_ULLAGE_SEQ),
        use_sensor_fdir=bool(bf & _INIT_USE_SENSOR_FDIR),
        launch_azimuth_deg=float(d[2]),
        use_chopstick_catch=bool(bf & _INIT_USE_CATCH_TOWER),
        use_native_cpp_mpc=bool(bf & _INIT_USE_NATIVE_CPP_MPC),
        use_3rate_avionics=bool(bf & _INIT_USE_3RATE_AVIONICS),
        use_v65_allocator=bool(bf & _INIT_USE_V65_ALLOCATOR),
        use_v65_numerical_hardening=bool(bf & _INIT_USE_V65_NUM_HARDENING),
        use_v65_thermo_prop=bool(bf & _INIT_USE_V65_THERMO_PROP),
        use_v65_smooth_gnc=bool(bf & _INIT_USE_V65_SMOOTH_GNC),
        use_v65_autonomy_fdir=bool(bf & _INIT_USE_V65_AUTONOMY_FDIR),
    )
    return veh, atmo, wind, sc, gs, gv2


def encode_telemetry(pkt: TelemetryPacket3D) -> bytes:
    """Pack `TelemetryPacket3D` into fixed 568-byte `UdpTelemetryV42`."""
    gps_p = pkt.gps_pos_enu_m if pkt.gps_pos_enu_m is not None else (0.0, 0.0, 0.0)
    gps_v = pkt.gps_vel_enu_m_s if pkt.gps_vel_enu_m_s is not None else (0.0, 0.0, 0.0)
    st_q = (
        pkt.star_tracker_quat_wxyz
        if pkt.star_tracker_quat_wxyz is not None
        else (1.0, 0.0, 0.0, 0.0)
    )
    cp7 = (
        pkt.engine_chamber_pressure_ratio_7
        if pkt.engine_chamber_pressure_ratio_7 is not None
        else (0.0,) * 7
    )
    g2 = pkt.gyro_ch2_body_rad_s if pkt.gyro_ch2_body_rad_s is not None else (0.0, 0.0, 0.0)
    g3 = pkt.gyro_ch3_body_rad_s if pkt.gyro_ch3_body_rad_s is not None else (0.0, 0.0, 0.0)

    bf = 0
    if pkt.upper_attached:
        bf |= _TEL_UPPER_ATTACHED
    if pkt.on_pad:
        bf |= _TEL_ON_PAD
    if pkt.touchdown_detected:
        bf |= _TEL_TOUCHDOWN
    if pkt.packet_dropped:
        bf |= _TEL_PACKET_DROPPED
    if pkt.gps_valid:
        bf |= _TEL_GPS_VALID
    if pkt.gps_pos_enu_m is not None:
        bf |= _TEL_HAS_GPS_POS
    if pkt.gps_vel_enu_m_s is not None:
        bf |= _TEL_HAS_GPS_VEL
    if pkt.attitude_valid:
        bf |= _TEL_ATTITUDE_VALID
    if pkt.star_tracker_valid:
        bf |= _TEL_STAR_TRACKER_VALID
    if pkt.star_tracker_quat_wxyz is not None:
        bf |= _TEL_HAS_STAR_TRACKER_QUAT
    if pkt.radar_alt_valid:
        bf |= _TEL_RADAR_ALT_VALID
    if pkt.engine_chamber_pressure_ratio_7 is not None:
        bf |= _TEL_HAS_CHAMBER_P7
    if pkt.deck_datalink_valid:
        bf |= _TEL_DECK_DATALINK_VALID
    if pkt.hold_down_clamped:
        bf |= _TEL_HOLD_DOWN_CLAMPED
    if pkt.gyro_ch2_body_rad_s is not None and pkt.gyro_ch3_body_rad_s is not None:
        bf |= _TEL_HAS_TMR_IMU
    if pkt.baro_alt_valid:
        bf |= _TEL_BARO_ALT_VALID

    return TELEMETRY_STRUCT.pack(
        float(pkt.time_s),
        float(pkt.measurement_time_s),
        float(pkt.pos_enu_m[0]),
        float(pkt.pos_enu_m[1]),
        float(pkt.pos_enu_m[2]),
        float(pkt.vel_enu_m_s[0]),
        float(pkt.vel_enu_m_s[1]),
        float(pkt.vel_enu_m_s[2]),
        float(pkt.quat_wxyz[0]),
        float(pkt.quat_wxyz[1]),
        float(pkt.quat_wxyz[2]),
        float(pkt.quat_wxyz[3]),
        float(pkt.omega_body_rad_s[0]),
        float(pkt.omega_body_rad_s[1]),
        float(pkt.omega_body_rad_s[2]),
        float(pkt.accel_body_m_s2[0]),
        float(pkt.accel_body_m_s2[1]),
        float(pkt.accel_body_m_s2[2]),
        float(pkt.main_propellant_kg),
        float(pkt.rcs_propellant_kg),
        float(pkt.gear_extension),
        float(pkt.fin_deflection_rad[0]),
        float(pkt.fin_deflection_rad[1]),
        float(pkt.fin_deflection_rad[2]),
        float(pkt.fin_deflection_rad[3]),
        float(pkt.fin_extension),
        float(pkt.gimbal_rad[0]),
        float(pkt.gimbal_rad[1]),
        float(pkt.engine_throttle),
        float(gps_p[0]),
        float(gps_p[1]),
        float(gps_p[2]),
        float(gps_v[0]),
        float(gps_v[1]),
        float(gps_v[2]),
        float(st_q[0]),
        float(st_q[1]),
        float(st_q[2]),
        float(st_q[3]),
        float(pkt.radar_range_m),
        float(pkt.radar_range_rate_m_s),
        float(cp7[0]),
        float(cp7[1]),
        float(cp7[2]),
        float(cp7[3]),
        float(cp7[4]),
        float(cp7[5]),
        float(cp7[6]),
        float(pkt.deck_datalink_time_s),
        float(pkt.deck_pos_enu_m[0]),
        float(pkt.deck_pos_enu_m[1]),
        float(pkt.deck_pos_enu_m[2]),
        float(pkt.deck_vel_enu_m_s[0]),
        float(pkt.deck_vel_enu_m_s[1]),
        float(pkt.deck_vel_enu_m_s[2]),
        float(pkt.deck_quat_wxyz[0]),
        float(pkt.deck_quat_wxyz[1]),
        float(pkt.deck_quat_wxyz[2]),
        float(pkt.deck_quat_wxyz[3]),
        float(pkt.deck_omega_world_rad_s[0]),
        float(pkt.deck_omega_world_rad_s[1]),
        float(pkt.deck_omega_world_rad_s[2]),
        float(g2[0]),
        float(g2[1]),
        float(g2[2]),
        float(g3[0]),
        float(g3[1]),
        float(g3[2]),
        float(pkt.baro_alt_m),
        int(pkt.active_engines),
        int(pkt.restarts_used),
        int(bf),
        0,
    )


def decode_telemetry(payload: bytes) -> TelemetryPacket3D:
    """Decode fixed 568-byte `UdpTelemetryV42` into `TelemetryPacket3D`."""
    v = TELEMETRY_STRUCT.unpack(payload)
    active_engines, restarts_used, bf, _res = v[69], v[70], v[71], v[72]
    has_tmr = bool(bf & _TEL_HAS_TMR_IMU)
    return TelemetryPacket3D(
        time_s=v[0],
        measurement_time_s=v[1],
        pos_enu_m=(v[2], v[3], v[4]),
        vel_enu_m_s=(v[5], v[6], v[7]),
        quat_wxyz=(v[8], v[9], v[10], v[11]),
        omega_body_rad_s=(v[12], v[13], v[14]),
        accel_body_m_s2=(v[15], v[16], v[17]),
        main_propellant_kg=v[18],
        rcs_propellant_kg=v[19],
        gear_extension=v[20],
        fin_deflection_rad=(v[21], v[22], v[23], v[24]),
        fin_extension=v[25],
        gimbal_rad=(v[26], v[27]),
        engine_throttle=v[28],
        upper_attached=bool(bf & _TEL_UPPER_ATTACHED),
        on_pad=bool(bf & _TEL_ON_PAD),
        touchdown_detected=bool(bf & _TEL_TOUCHDOWN),
        active_engines=int(active_engines),
        restarts_used=int(restarts_used),
        packet_dropped=bool(bf & _TEL_PACKET_DROPPED),
        gps_valid=bool(bf & _TEL_GPS_VALID),
        gps_pos_enu_m=(v[29], v[30], v[31]) if (bf & _TEL_HAS_GPS_POS) else None,
        gps_vel_enu_m_s=(v[32], v[33], v[34]) if (bf & _TEL_HAS_GPS_VEL) else None,
        attitude_valid=bool(bf & _TEL_ATTITUDE_VALID),
        star_tracker_valid=bool(bf & _TEL_STAR_TRACKER_VALID),
        star_tracker_quat_wxyz=(
            (v[35], v[36], v[37], v[38]) if (bf & _TEL_HAS_STAR_TRACKER_QUAT) else None
        ),
        radar_alt_valid=bool(bf & _TEL_RADAR_ALT_VALID),
        radar_range_m=v[39],
        radar_range_rate_m_s=v[40],
        engine_chamber_pressure_ratio_7=(
            (v[41], v[42], v[43], v[44], v[45], v[46], v[47])
            if (bf & _TEL_HAS_CHAMBER_P7)
            else None
        ),
        deck_datalink_valid=bool(bf & _TEL_DECK_DATALINK_VALID),
        deck_datalink_time_s=v[48],
        deck_pos_enu_m=(v[49], v[50], v[51]),
        deck_vel_enu_m_s=(v[52], v[53], v[54]),
        deck_quat_wxyz=(v[55], v[56], v[57], v[58]),
        deck_omega_world_rad_s=(v[59], v[60], v[61]),
        hold_down_clamped=bool(bf & _TEL_HOLD_DOWN_CLAMPED),
        gyro_ch2_body_rad_s=(v[62], v[63], v[64]) if has_tmr else None,
        gyro_ch3_body_rad_s=(v[65], v[66], v[67]) if has_tmr else None,
        baro_alt_valid=bool(bf & _TEL_BARO_ALT_VALID),
        baro_alt_m=v[68],
    )


def encode_actuator_ack(
    cmd: ActuatorCommand3D, diag: GuidanceDiagnostics3D, fsw_exec_ms: float
) -> bytes:
    """Pack `ActuatorCommand3D` + diagnostics into fixed 232-byte `UdpActuatorAckV42`."""
    thr7 = cmd.engine_throttles_7 if cmd.engine_throttles_7 is not None else (0.0,) * 7
    mask_bits = 0
    if cmd.engine_mask_7 is not None:
        for i, m in enumerate(cmd.engine_mask_7):
            if m:
                mask_bits |= 1 << i
    bf = 0
    if cmd.deploy_fins:
        bf |= _ACT_DEPLOY_FINS
    if cmd.deploy_gear:
        bf |= _ACT_DEPLOY_GEAR
    if cmd.engine_mask_7 is not None:
        bf |= _ACT_HAS_ENGINE_MASK
    if cmd.engine_throttles_7 is not None:
        bf |= _ACT_HAS_ENGINE_THROTTLES
    if cmd.release_hold_down:
        bf |= _ACT_RELEASE_HOLD_DOWN
    if cmd.pad_abort_commanded:
        bf |= _ACT_PAD_ABORT

    iip = diag.predicted_iip_xy_m if diag.predicted_iip_xy_m is not None else (0.0, 0.0)
    extra = diag.extra or {}
    df = 0
    if bool(extra.get("last_step_mpc_solved", False)):
        df |= 1 << 0
    if int(extra.get("cbf_active_steps", 0)) > 0:
        df |= 1 << 1
    if int(extra.get("rl_inference_calls", 0)) > 0:
        df |= 1 << 2
    if bool(extra.get("vertical_body", False)):
        df |= 1 << 3
    if bool(extra.get("rtls_to_asds_divert", False)):
        df |= 1 << 4
    if bool(extra.get("wave_off_divert", False)):
        df |= 1 << 5
    df |= (int(extra.get("sensor_health_mask", 0)) & 0xFFFF) << 16

    return ACTUATOR_ACK_STRUCT.pack(
        float(cmd.throttle_cmd),
        float(cmd.gimbal_rad[0]),
        float(cmd.gimbal_rad[1]),
        float(cmd.rcs_torque_nm[0]),
        float(cmd.rcs_torque_nm[1]),
        float(cmd.rcs_torque_nm[2]),
        float(cmd.fin_deflection_rad[0]),
        float(cmd.fin_deflection_rad[1]),
        float(cmd.fin_deflection_rad[2]),
        float(cmd.fin_deflection_rad[3]),
        float(thr7[0]),
        float(thr7[1]),
        float(thr7[2]),
        float(thr7[3]),
        float(thr7[4]),
        float(thr7[5]),
        float(thr7[6]),
        float(cmd.ullage_thrust_n),
        float(fsw_exec_ms),
        float(diag.roll_deg),
        0.0,
        float(iip[0]),
        float(iip[1]),
        float(extra.get("last_step_mpc_solve_ms", diag.socp_solve_ms)),
        float(extra.get("cbf_max_correction_m_s2", 0.0)),
        int(cmd.active_engines),
        int(PHASE_TO_ID.get(cmd.phase, 0)),
        int(MISSION_MODE_TO_ID.get(cmd.mission_mode, 0)),
        int(FDIR_STATE_TO_ID.get(cmd.fdir_state, 0)),
        int(mask_bits),
        int(bf),
        int(df),
        0,
    )


def decode_actuator_ack(payload: bytes) -> tuple[ActuatorCommand3D, GuidanceDiagnostics3D, float]:
    """Decode fixed 232-byte `UdpActuatorAckV42` into `(cmd, diag, fsw_exec_ms)`."""
    v = ACTUATOR_ACK_STRUCT.unpack(payload)
    active_engines, phase_id, mm_id, fdir_id = v[25], v[26], v[27], v[28]
    mask_bits, bf, df, _res = v[29], v[30], v[31], v[32]

    phase = PHASE_NAMES[phase_id] if 0 <= phase_id < len(PHASE_NAMES) else "ascent"
    mm = MISSION_MODE_NAMES[mm_id] if 0 <= mm_id < len(MISSION_MODE_NAMES) else "RTLS"
    fdir = FDIR_STATE_NAMES[fdir_id] if 0 <= fdir_id < len(FDIR_STATE_NAMES) else "NOMINAL"
    mask7 = (
        tuple(bool(mask_bits & (1 << i)) for i in range(7)) if (bf & _ACT_HAS_ENGINE_MASK) else None
    )
    thr7 = (
        (v[10], v[11], v[12], v[13], v[14], v[15], v[16])
        if (bf & _ACT_HAS_ENGINE_THROTTLES)
        else None
    )

    cmd = ActuatorCommand3D(
        throttle_cmd=v[0],
        active_engines=int(active_engines),
        gimbal_rad=(v[1], v[2]),
        rcs_torque_nm=(v[3], v[4], v[5]),
        fin_deflection_rad=(v[6], v[7], v[8], v[9]),
        deploy_fins=bool(bf & _ACT_DEPLOY_FINS),
        deploy_gear=bool(bf & _ACT_DEPLOY_GEAR),
        phase=phase,
        engine_mask_7=mask7,  # type: ignore[arg-type]
        engine_throttles_7=thr7,  # type: ignore[arg-type]
        mission_mode=mm,
        fdir_state=fdir,
        release_hold_down=bool(bf & _ACT_RELEASE_HOLD_DOWN),
        pad_abort_commanded=bool(bf & _ACT_PAD_ABORT),
        ullage_thrust_n=v[17],
    )
    diag = GuidanceDiagnostics3D(
        phase=phase,
        roll_deg=v[19],
        predicted_iip_xy_m=(v[21], v[22]) if (v[21] != 0.0 or v[22] != 0.0) else None,
        socp_solve_ms=v[23],
        extra={
            "last_step_mpc_solved": bool(df & (1 << 0)),
            "last_step_mpc_solve_ms": float(v[23]),
            "cbf_active": bool(df & (1 << 1)),
            "rl_active": bool(df & (1 << 2)),
            "vertical_body": bool(df & (1 << 3)),
            "rtls_to_asds_divert": bool(df & (1 << 4)),
            "wave_off_divert": bool(df & (1 << 5)),
            "sensor_health_mask": (int(df) >> 16) & 0xFFFF,
            "cbf_max_correction_m_s2": float(v[24]),
        },
    )
    return cmd, diag, float(v[18])


def locate_native_fsw_daemon() -> Path | None:
    """Locate the standalone compiled C++20 `dm100_fsw_daemon` binary if built."""
    exe = "dm100_fsw_daemon.exe" if os.name == "nt" else "dm100_fsw_daemon"
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parents[1]
    candidates: list[Path] = [pkg_dir / exe]
    try:
        import dm100_3d._dm100_cpp as _cpp_mod

        cpp_file = getattr(_cpp_mod, "__file__", None)
        if cpp_file:
            candidates.append(Path(cpp_file).resolve().parent / exe)
    except Exception:
        pass
    candidates.extend(
        [
            repo_root / "build" / exe,
            repo_root / "build_standalone_fsw" / exe,
            repo_root / "build" / "Release" / exe,
        ]
    )
    build_dir = repo_root / "build"
    if build_dir.is_dir():
        candidates.extend(build_dir.glob(f"*/{exe}"))
    for path in candidates:
        if path.is_file():
            return path
    return None


def _run_fsw_server(host: str, port: int) -> None:
    """Isolated Python FSW process speaking the identical zero-pickle DM42 binary protocol."""
    if "mujoco" in sys.modules:
        raise RuntimeError("SIL VIOLATION: mujoco imported inside independent dm100_fsw_node!")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    actual_port = sock.getsockname()[1]
    print(
        json.dumps(
            {
                "ready": True,
                "host": host,
                "port": actual_port,
                "pid": os.getpid(),
                "native_cpp": False,
                "abi": 420,
            }
        ),
        flush=True,
    )

    controller: RtlsController3D | None = None
    expected_seq = 0
    last_step_seq = -1
    last_step_ack: bytes | None = None
    seq_gaps_recovered = 0
    while True:
        raw, addr = sock.recvfrom(4096)
        is_v43 = len(raw) >= 4 and raw[:4] == WIRE_MAGIC_V43
        pack_fn = pack_udp_frame_v43 if is_v43 else pack_udp_frame
        try:
            msg_type, seq, payload = unpack_udp_frame(raw)
        except ValueError as exc:
            err_code = 4 if "CRC32" in str(exc) else (2 if "magic" in str(exc) else 3)
            sock.sendto(pack_fn(MSG_ERR_ACK, 0, STATUS_ACK_STRUCT.pack(0, err_code, 0, 0)), addr)
            continue

        if msg_type == MSG_SHUTDOWN_REQ:
            mj_bit = 2 if ("mujoco" in sys.modules) else 0
            sock.sendto(
                pack_fn(
                    MSG_SHUTDOWN_ACK, seq, STATUS_ACK_STRUCT.pack(1, 0, mj_bit, seq_gaps_recovered)
                ),
                addr,
            )
            break

        if msg_type == MSG_HEARTBEAT_REQ:
            mj_bit = 2 if ("mujoco" in sys.modules) else 0
            sock.sendto(
                pack_fn(
                    MSG_HEARTBEAT_ACK,
                    seq,
                    INIT_ACK_STRUCT.pack(
                        1 if controller is not None else 0,
                        os.getpid(),
                        420,
                        mj_bit | (4 if is_v43 else 0),
                    ),
                ),
                addr,
            )
            continue

        if msg_type == MSG_INIT_REQ:
            if len(payload) != INIT_REQ_STRUCT.size:
                sock.sendto(pack_fn(MSG_ERR_ACK, seq, STATUS_ACK_STRUCT.pack(0, 3, 0, 0)), addr)
                continue
            raw_vals = INIT_REQ_STRUCT.unpack(payload)
            if not all(math.isfinite(float(x)) for x in raw_vals[:98]):
                sock.sendto(pack_fn(MSG_ERR_ACK, seq, STATUS_ACK_STRUCT.pack(0, 8, 0, 0)), addr)
                continue
            abi_in = int(raw_vals[104])
            if abi_in != 0 and abi_in != 420:
                sock.sendto(pack_fn(MSG_ERR_ACK, seq, STATUS_ACK_STRUCT.pack(0, 9, 0, 0)), addr)
                continue
            veh, atmo, wind, sc, gs, gv2 = decode_init_req(payload)
            controller = RtlsController3D(
                vehicle=veh,
                atmo_settings=atmo,
                wind_config=wind,
                sensor_config=sc,
                guidance_settings=gs,
                gnc_v2=gv2,
            )
            expected_seq = seq + 1
            last_step_seq = -1
            last_step_ack = None
            seq_gaps_recovered = 0
            mj_bit = 2 if ("mujoco" in sys.modules) else 0
            sock.sendto(
                pack_fn(
                    MSG_INIT_ACK,
                    seq,
                    INIT_ACK_STRUCT.pack(1, os.getpid(), 420, mj_bit | (4 if is_v43 else 0)),
                ),
                addr,
            )
        elif msg_type == MSG_STEP_REQ:
            if controller is None:
                sock.sendto(pack_fn(MSG_ERR_ACK, seq, STATUS_ACK_STRUCT.pack(0, 6, 0, 0)), addr)
                continue
            if len(payload) != TELEMETRY_STRUCT.size:
                sock.sendto(pack_fn(MSG_ERR_ACK, seq, STATUS_ACK_STRUCT.pack(0, 3, 0, 0)), addr)
                continue
            if is_v43 and last_step_ack is not None and seq == last_step_seq:
                sock.sendto(pack_fn(MSG_STEP_ACK, seq, last_step_ack), addr)
                continue
            if seq != expected_seq:
                if is_v43 and expected_seq < seq <= expected_seq + 3:
                    seq_gaps_recovered += seq - expected_seq
                    expected_seq = seq
                else:
                    sock.sendto(pack_fn(MSG_ERR_ACK, seq, STATUS_ACK_STRUCT.pack(0, 5, 0, 0)), addr)
                    continue
            t_vals = TELEMETRY_STRUCT.unpack(payload)
            if not all(math.isfinite(float(x)) for x in t_vals[:69]):
                sock.sendto(pack_fn(MSG_ERR_ACK, seq, STATUS_ACK_STRUCT.pack(0, 8, 0, 0)), addr)
                continue
            pkt = decode_telemetry(payload)
            t0 = perf_counter()
            cmd = controller.step(pkt)
            fsw_ms = (perf_counter() - t0) * 1000.0
            ack_bytes = encode_actuator_ack(cmd, controller.diagnostics(), fsw_ms)
            last_step_seq = seq
            last_step_ack = ack_bytes
            expected_seq = seq + 1
            sock.sendto(pack_fn(MSG_STEP_ACK, seq, ack_bytes), addr)
        else:
            sock.sendto(pack_fn(MSG_ERR_ACK, seq, STATUS_ACK_STRUCT.pack(0, 7, 0, 0)), addr)
    sock.close()


def _readline_with_timeout(stream: Any, timeout_s: float) -> str:
    """Read one stdout handshake line with a hard timeout so a hung daemon never blocks."""
    q: queue.Queue[str] = queue.Queue(maxsize=1)

    def _reader() -> None:
        try:
            q.put(stream.readline())
        except Exception:
            q.put("")

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    try:
        return q.get(timeout=timeout_s)
    except queue.Empty as exc:
        raise TimeoutError(
            f"FSW daemon startup handshake timed out after {timeout_s:.1f} s"
        ) from exc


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
    native_cpp_daemon: bool = False
    wire_protocol: str = "DM42_BINARY"


class UdpSilControllerClient:
    """Drop-in `ControllerProtocol3D` proxy talking over zero-pickle `DM42` binary UDP."""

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
        backend: str = "auto",  # "auto", "native_cpp", or "python_fsw"
        wire_protocol: str = "DM42",  # "DM42" (legacy) or "DM43" (header+payload CRC32C)
    ) -> None:
        self._use_v43 = wire_protocol.upper() == "DM43"
        self._wire_protocol_name = "DM43_BINARY" if self._use_v43 else "DM42_BINARY"
        g_set = settings or Guidance3DSettings()
        gv2 = gnc_v2 or GncV2Config()
        native_bin = locate_native_fsw_daemon()
        use_native = backend == "native_cpp" or (
            backend == "auto" and native_bin is not None and not gv2.use_online_mpc
        )
        if use_native:
            if native_bin is None:
                raise FileNotFoundError(
                    "Native C++20 dm100_fsw_daemon binary not found; build with CMake first."
                )
            cmd_argv = [str(native_bin), "--host", "127.0.0.1", "--port", "0"]
        else:
            cmd_argv = [sys.executable, "-m", "dm100_3d.sil_bridge", "--role", "fsw", "--port", "0"]

        self._proc = subprocess.Popen(
            cmd_argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(timeout_s)
        self._seq = 0
        self.rtt_ms_samples: list[float] = []
        self.fsw_ms_samples: list[float] = []
        self._last_diag = GuidanceDiagnostics3D()
        self.native_cpp_daemon = False
        self.fsw_mujoco_loaded = False

        try:
            assert self._proc.stdout is not None
            ready_line = _readline_with_timeout(self._proc.stdout, timeout_s=timeout_s).strip()
            if not ready_line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"FSW daemon failed to start ({cmd_argv[0]}): {err}")
            info = json.loads(ready_line)
            self._addr = (str(info["host"]), int(info["port"]))
            self.fsw_pid = int(info["pid"])
            self.native_cpp_daemon = bool(info.get("native_cpp", False))

            init_payload = encode_init_req(
                vehicle=vehicle,
                atmo=forecast_atmo_settings,
                wind=forecast_wind_config,
                sensor_config=sensor_config,
                settings=g_set,
                gnc_v2=gv2,
            )
            r_type, r_payload = self._rpc(MSG_INIT_REQ, init_payload)
            if r_type != MSG_INIT_ACK:
                raise RuntimeError(f"Unexpected INIT reply type: {r_type}")
            ok, pid_ack, _abi_ack, flags = INIT_ACK_STRUCT.unpack(r_payload)
            if ok != 1:
                raise RuntimeError("FSW daemon rejected INIT_REQ")
            self.fsw_pid = int(pid_ack)
            self.native_cpp_daemon = bool(flags & 1)
            self.fsw_mujoco_loaded = bool(flags & 2)
        except Exception:
            self.close()
            raise

    def _rpc(self, msg_type: int, payload: bytes) -> tuple[int, bytes]:
        seq = self._seq
        self._seq += 1
        frame = (
            pack_udp_frame_v43(msg_type, seq, payload)
            if self._use_v43
            else pack_udp_frame(msg_type, seq, payload)
        )
        self._sock.sendto(frame, self._addr)
        raw, _ = self._sock.recvfrom(4096)
        r_type, r_seq, r_payload = (
            unpack_udp_frame_v43(raw) if self._use_v43 else unpack_udp_frame(raw)
        )
        if r_type == MSG_ERR_ACK:
            _, code, _, _ = STATUS_ACK_STRUCT.unpack(r_payload)
            raise RuntimeError(
                f"FSW daemon returned error {ERR_NAMES.get(code, str(code))} (code={code})"
            )
        if r_seq != seq:
            raise RuntimeError(f"Mismatched UDP reply seq: sent {seq}, got {r_seq}")
        return r_type, r_payload

    def heartbeat(self) -> tuple[bool, int, int]:
        """Send a non-advancing DM43/DM42 heartbeat check returning `(initialized, pid, abi)`."""
        seq = self._seq
        frame = (
            pack_udp_frame_v43(MSG_HEARTBEAT_REQ, seq, b"")
            if self._use_v43
            else pack_udp_frame(MSG_HEARTBEAT_REQ, seq, b"")
        )
        self._sock.sendto(frame, self._addr)
        raw, _ = self._sock.recvfrom(4096)
        r_type, _r_seq, r_payload = (
            unpack_udp_frame_v43(raw) if self._use_v43 else unpack_udp_frame(raw)
        )
        if r_type != MSG_HEARTBEAT_ACK:
            raise RuntimeError(f"Unexpected HEARTBEAT reply type: {r_type}")
        ok, pid_ack, abi_ack, _flags = INIT_ACK_STRUCT.unpack(r_payload)
        return bool(ok), int(pid_ack), int(abi_ack)

    def step(self, telemetry: TelemetryPacket3D) -> ActuatorCommand3D:
        t0 = perf_counter()
        r_type, r_payload = self._rpc(MSG_STEP_REQ, encode_telemetry(telemetry))
        rtt_ms = (perf_counter() - t0) * 1000.0
        if r_type != MSG_STEP_ACK:
            raise RuntimeError(f"Unexpected STEP reply type: {r_type}")
        cmd, diag, fsw_ms = decode_actuator_ack(r_payload)
        self._last_diag = diag
        self.rtt_ms_samples.append(rtt_ms)
        self.fsw_ms_samples.append(fsw_ms)
        return cmd

    def diagnostics(self) -> GuidanceDiagnostics3D:
        return self._last_diag

    def stats(self) -> UdpSilStats:
        import numpy as np

        rtts = np.asarray(self.rtt_ms_samples or [0.0], dtype=np.float64)
        fsws = np.asarray(self.fsw_ms_samples or [0.0], dtype=np.float64)
        return UdpSilStats(
            fsw_pid=self.fsw_pid,
            plant_pid=os.getpid(),
            fsw_mujoco_loaded=self.fsw_mujoco_loaded,
            total_packets=len(self.rtt_ms_samples),
            mean_rtt_ms=float(np.mean(rtts)),
            p99_rtt_ms=float(np.percentile(rtts, 99)),
            max_rtt_ms=float(np.max(rtts)),
            mean_fsw_ms=float(np.mean(fsws)),
            max_fsw_ms=float(np.max(fsws)),
            native_cpp_daemon=self.native_cpp_daemon,
            wire_protocol=self._wire_protocol_name,
        )

    def close(self) -> None:
        try:
            if hasattr(self, "_addr"):
                r_type, r_payload = self._rpc(MSG_SHUTDOWN_REQ, b"")
                if r_type == MSG_SHUTDOWN_ACK and len(r_payload) == STATUS_ACK_STRUCT.size:
                    _, _, flags, _ = STATUS_ACK_STRUCT.unpack(r_payload)
                    self.fsw_mujoco_loaded = bool(flags & 2)
        except Exception:
            pass
        finally:
            with contextlib.suppress(Exception):
                self._sock.close()
            try:
                self._proc.wait(timeout=3.0)
            except Exception:
                with contextlib.suppress(Exception):
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)

    def __enter__(self) -> UdpSilControllerClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="DM100 3D v4.2.0 Binary DM42 UDP SIL FSW node")
    parser.add_argument("--role", choices=["fsw"], required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    if args.role == "fsw":
        _run_fsw_server(args.host, args.port)


if __name__ == "__main__":
    main()
