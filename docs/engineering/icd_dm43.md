# DM100-R v7.0 Interface Control Document (ICD: Wire Protocol `DM43`)

- **Document ID**: `DM100-R-ICD-DM43-7.0`
- **FSW ABI Version**: `420` (`dm100::fsw::fsw_abi_version()`)
- **Canonical Header**: [wire_types.hpp](../../cpp/include/dm100/abi/wire_types.hpp) and [fsw_sil_daemon.cpp](../../cpp/src/fsw_sil_daemon.cpp)

## 1. Purpose

This ICD defines the exact binary, memory-layout, coordinate-frame, and timing contract between the Plant / Vehicle Sensors (`dm100_plant`) and the isolated Flight Software (`dm100_fsw`), both in-process and over the UDP Hardware/Software-in-the-Loop (SIL/HIL) daemon link (`DM43` framing).

## 2. Coordinate Frames and Sign Conventions

| Frame | Origin | Axes | Notes |
| :--- | :--- | :--- | :--- |
| **ENU World** | LC-01 Launch Pad (`0, 0, 0`) | `+X` East, `+Y` North, `+Z` Up | Wander-Azimuth Local-Level WGS-84 sea level `z = 0` at both LC-01 and `315 km` ASDS |
| **Booster Body** | Booster structural aft skirt (`z_b = 0`) | `+Z_b` Nose up, `+X_b/+Y_b` right-handed lateral | Quaternion `q_wxyz` maps Body -> ENU (`v_enu = R_wb * v_body`) |
| **ASDS Deck** | Barge deck center (`4.0 m` freeboard) | `+X_d` Bow, `+Y_d` Port, `+Z_d` Deck Normal | `90 m x 52 m` Marmac-304 free-floating 6DOF Cummins hull |

## 3. Enumerations

- **`PhaseId` (`uint8_t`)**: `0=Ascent`, `1=Flip`, `2=Boostback`, `3=Coast`, `4=EntryBurn`, `5=AeroGlide`, `6=LandingBurn`, `7=TouchdownSettle`.
- **`MissionModeId` (`uint8_t`)**: `0=Rtls`, `1=DownrangeSplashdownAbort`, `2=Asds`.
- **`FdirStateId` (`uint8_t`)**: `0=Nominal`, `1=EngineOutRtls`, `2=EngineOutAbort`, `3=FinJam`, `4=MultiFault`.
- **`sensor_health_mask` (`uint32_t` bitmask)**:
  - `bit 0..2`: TMR Gyro Ch0 / Ch1 / Ch2 fault
  - `bit 3`: Gyro CUSUM slow ramp drift isolated
  - `bit 4`: 2-channel gyro loss (degraded single-string mode)
  - `bit 5`: Accelerometer anomaly
  - `bit 6`: Radar altimeter general fault
  - `bit 7`: Radar altimeter clamp/stuck isolated
  - `bit 8`: Separation pyro-shock IMU transient isolated
  - `bit 9`: Landing-burn plume multipath radar gated

## 4. Plant -> FSW Wire Structure (`TelemetryPacket3DCpp`)

All numeric payloads use little-endian IEEE-754 `float64` (`double`).

| Channel Group | Fields | Units | Rate | Causality Guarantee |
| :--- | :--- | :--- | :---: | :--- |
| Time | `time_s`, `measurement_time_s` | `s` | `50 Hz` | Delayed by `observation_delay_steps` |
| Strapdown IMU | `omega_body_rad_s`, `accel_body_m_s2`, `gyro_ch2/ch3` | `rad/s`, `m/s^2` | `500 Hz` AA -> `50 Hz` | 2nd-order Butterworth anti-aliased + flex + torsion + POGO + bias + ARW |
| GNSS | `gps_valid`, `gps_pos_enu_m`, `gps_vel_enu_m_s` | `m`, `m/s` | `10 Hz` | Blanked during Saha plasma blackout (`f_p >= 1.57542 GHz`) |
| Star Tracker | `star_tracker_valid`, `star_tracker_quat_wxyz` | unit quat | `5 Hz` | Exoatmospheric only (`q < 10 Pa`, low angular rate) |
| Radar & Baro | `radar_alt_valid`, `radar_range_m`, `radar_range_rate_m_s`, `baro_alt_m` | `m`, `m/s` | `50 Hz` | Slant beam footprint over pad/ASDS; plume multipath modeled |
| Propulsion & Actuators | `main_propellant_kg`, `rcs_propellant_kg`, `engine_chamber_pressure_ratio_7[7]`, `fin_deflection_rad[4]`, `gimbal_rad[2]`, `gear_extension` | `kg`, ratio, `rad` | `50 Hz` | Gauge noise & resolver noise applied |
| ASDS RF Datalink | `deck_datalink_valid`, `deck_datalink_time_s`, `deck_pos_enu_m`, `deck_vel_enu_m_s`, `deck_quat_wxyz`, `deck_omega_world_rad_s` | `s`, `m`, `m/s`, quat, `rad/s` | `50 Hz` | `60 ms` RF delay + Gaussian noise + packet dropouts |

## 5. FSW -> Plant Wire Structure (`ActuatorCommand3DCpp`)

| Field | Type | Range / Units | Description |
| :--- | :--- | :--- | :--- |
| `throttle_cmd` | `double` | `[0.0, 1.0]` | Total cluster normalized throttle |
| `active_engines` | `int32` | `{0, 1, 3, 7}` | Active engine count |
| `engine_mask_7` | `bool[7]` | `0/1` | Per-engine ignition mask (index 0 = center, 1..6 = outer hex ring) |
| `engine_throttles_7` | `double[7]` | `[0.0, 1.0]` | Individual engine throttle commands |
| `gimbal_rad` | `double[2]` | `[-6, +6] deg` | TVC pitch/yaw gimbal deflections |
| `rcs_torque_nm` | `double[3]` | `[-100k, +100k] N-m` | Cold-gas N2 pitch/yaw/roll torque command |
| `fin_deflection_rad` | `double[4]` | `[-20, +20] deg` | Titanium grid-fin commands |
| `deploy_fins`, `deploy_gear` | `bool` | `0/1` | Deployment discretes |
| `release_hold_down`, `pad_abort_commanded` | `bool` | `0/1` | Pad hold-down clamp release & pre-liftoff abort discrete |
| `ullage_thrust_n` | `double` | `[0, 5000] N` | Axial RCS propellant-settling thrust |

## 6. UDP SIL Packet Framing (`DM43`)

UDP frames sent between `fsw_sil_daemon` and external plant harnesses use a 16-byte header:
- Bytes `0..3`: Magic ASCII `"DM43"` (`0x44, 0x4D, 0x34, 0x33`)
- Bytes `4..5`: `uint16_t abi_version` (`420`)
- Bytes `6..7`: `uint16_t msg_type` (`1=Telemetry`, `2=ActuatorCmd`, `3=Reset`, `4=Ack`)
- Bytes `8..11`: `uint32_t seq_num` (monotonic packet counter)
- Bytes `12..15`: `uint32_t crc32_ieee` (CRC-32 over payload bytes)
- Bytes `16..N`: Packed little-endian payload.
