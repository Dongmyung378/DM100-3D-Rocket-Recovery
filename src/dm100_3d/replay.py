"""50 Hz dm100_replay_3d_v1 / v2 exporter, loader, validator, and COM->base resolver.

Preserves 100% compatibility with DM100 2D golden replays (`calm_replay_50hz.json`,
`example_weather_replay_50hz.json`) and v1 3D replays while adding `dm100_replay_3d_v2`
metadata/channels and transparent `.json.gz` compression for UE 5.4 VFX & live HUD rendering.
"""

from __future__ import annotations

import gzip
import json
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dm100_3d.config import DM100VehicleConfig, mass_properties_3d
from dm100_3d.coords import com_to_base_pos_enu
from dm100_3d.interfaces import ReplayFrame3D
from dm100_3d.physics.faults_3d import ENGINE_NOZZLE_XY_M, ENGINE_RING_RADIUS_M

REPLAY_SCHEMA_VERSION = "dm100_replay_3d_v1"
REPLAY_SCHEMA_VERSION_V2 = "dm100_replay_3d_v2"
SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {REPLAY_SCHEMA_VERSION, REPLAY_SCHEMA_VERSION_V2}
)
EXPECTED_COORDINATE_FRAME = "ENU_right_handed_SI"
_V2_METADATA_KEYS: frozenset[str] = frozenset(
    {"pad_quat_wxyz", "pad_normal_enu", "pad_slope_deg", "nozzle_layout_spec"}
)


def build_nozzle_layout_spec() -> list[dict[str, Any]]:
    """Return canonical 7-engine nozzle layout specification (0=center, 1..6=60 deg @ r=0.92 m)."""
    spec: list[dict[str, Any]] = []
    for idx, (xb, yb) in enumerate(ENGINE_NOZZLE_XY_M):
        spec.append(
            {
                "index": idx,
                "x_b_m": float(xb),
                "y_b_m": float(yb),
                "ring_radius_m": 0.0 if idx == 0 else float(ENGINE_RING_RADIUS_M),
                "azimuth_deg": 0.0 if idx == 0 else float(60.0 * (idx - 1)),
            }
        )
    return spec


def _detect_schema_version(frames: list[ReplayFrame3D], metadata: dict[str, Any] | None) -> str:
    if metadata and any(k in metadata for k in _V2_METADATA_KEYS):
        return REPLAY_SCHEMA_VERSION_V2
    if any(frame.has_v2_fields() for frame in frames):
        return REPLAY_SCHEMA_VERSION_V2
    return REPLAY_SCHEMA_VERSION


def export_replay_json(
    frames: list[ReplayFrame3D],
    output_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
    indent: int | None = None,
    schema_version: str | None = None,
) -> Path:
    """Write a self-describing dm100_replay_3d_v1/v2 JSON (or `.json.gz`) file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    version = schema_version or _detect_schema_version(frames, metadata)
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"Unsupported schema_version: {version!r}")
    payload: dict[str, Any] = {
        "schema_version": version,
        "coordinate_frame": EXPECTED_COORDINATE_FRAME,
        "units": {"length": "m", "angle": "rad", "quaternion_order": "wxyz"},
        "ue5_conversion_note": (
            "Map ENU (x, y, z) [m] -> UE5 (x*100, -y*100, z*100) [cm]; "
            "R_UE5 = S @ R_ENU @ S^-1 with S = diag(1, -1, 1); "
            "q_UE5_xyzw = (-qx, +qy, -qz, +qw)."
        ),
        "frame_count": len(frames),
        "metadata": metadata or {},
        "frames": [frame.to_dict() for frame in frames],
    }
    text = (
        json.dumps(payload, separators=(",", ":"))
        if indent is None
        else json.dumps(payload, indent=indent)
    )
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as fh:
            fh.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def load_replay_json(path: str | Path) -> tuple[dict[str, Any], list[ReplayFrame3D]]:
    """Load and validate a dm100_replay_3d_v1/v2 JSON or `.json.gz` replay file."""
    p = Path(path)
    if p.suffix.lower() == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
    else:
        raw = json.loads(p.read_text(encoding="utf-8"))
    validate_replay_payload(raw)
    frames = [ReplayFrame3D.from_dict(item) for item in raw["frames"]]
    meta = dict(raw.get("metadata", {}))
    meta["_schema_version"] = raw["schema_version"]
    meta["_coordinate_frame"] = raw["coordinate_frame"]
    return meta, frames


def validate_replay_payload(payload: dict[str, Any], *, quat_tol: float = 1e-4) -> None:
    """Validate schema headers, monotonic timestamps, unit quaternions, and v2 fields."""
    if not isinstance(payload, dict):
        raise ValueError("Replay payload must be a JSON object")
    if payload.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported schema_version: {payload.get('schema_version')!r} "
            f"(expected one of {sorted(SUPPORTED_SCHEMA_VERSIONS)!r})"
        )
    if payload.get("coordinate_frame") != EXPECTED_COORDINATE_FRAME:
        raise ValueError(f"Unsupported coordinate_frame: {payload.get('coordinate_frame')!r}")
    units = payload.get("units", {})
    if units.get("quaternion_order") != "wxyz":
        raise ValueError("Replay quaternion_order must be 'wxyz'")

    meta = payload.get("metadata", {})
    if isinstance(meta, dict):
        pad_q = meta.get("pad_quat_wxyz")
        if pad_q is not None:
            if not isinstance(pad_q, list) or len(pad_q) != 4:
                raise ValueError("metadata.pad_quat_wxyz must be a length-4 list")
            if not all(isfinite(float(v)) for v in pad_q):
                raise ValueError("metadata.pad_quat_wxyz contains non-finite value")
            pq_norm = float(np.linalg.norm(np.asarray(pad_q, dtype=np.float64)))
            if abs(pq_norm - 1.0) > quat_tol:
                raise ValueError(f"metadata.pad_quat_wxyz norm {pq_norm} deviates from 1.0")
        pad_n = meta.get("pad_normal_enu")
        if pad_n is not None:
            if not isinstance(pad_n, list) or len(pad_n) != 3:
                raise ValueError("metadata.pad_normal_enu must be a length-3 list")
            if not all(isfinite(float(v)) for v in pad_n):
                raise ValueError("metadata.pad_normal_enu contains non-finite value")
            pn_norm = float(np.linalg.norm(np.asarray(pad_n, dtype=np.float64)))
            if abs(pn_norm - 1.0) > quat_tol:
                raise ValueError(f"metadata.pad_normal_enu norm {pn_norm} deviates from 1.0")
        pad_s = meta.get("pad_slope_deg")
        if pad_s is not None and not isfinite(float(pad_s)):
            raise ValueError("metadata.pad_slope_deg must be finite")

    frames = payload.get("frames")
    if not isinstance(frames, list) or len(frames) == 0:
        raise ValueError("Replay must contain at least one frame")
    if payload.get("frame_count") != len(frames):
        raise ValueError(
            f"frame_count mismatch: header={payload.get('frame_count')} vs actual={len(frames)}"
        )

    prev_t = -float("inf")
    for idx, frame in enumerate(frames):
        t = float(frame["time_s"])
        if not isfinite(t) or t < prev_t - 1e-9:
            raise ValueError(f"Non-monotonic time_s at frame {idx}: {t} < {prev_t}")
        prev_t = t

        for key, expected_len in (
            ("pos_enu_m", 3),
            ("vel_enu_m_s", 3),
            ("omega_body_rad_s", 3),
            ("quat_wxyz", 4),
            ("gimbal_rad", 2),
            ("rcs_torque_nm", 3),
            ("fin_deflection_rad", 4),
            ("leg_stroke_m", 4),
        ):
            vec = frame.get(key)
            if not isinstance(vec, list) or len(vec) != expected_len:
                raise ValueError(f"Frame {idx} field {key!r} must have length {expected_len}")
            if not all(isfinite(float(v)) for v in vec):
                raise ValueError(f"Frame {idx} field {key!r} contains non-finite value")

        q_norm = float(np.linalg.norm(np.asarray(frame["quat_wxyz"], dtype=np.float64)))
        if abs(q_norm - 1.0) > quat_tol:
            raise ValueError(f"Frame {idx} quat_wxyz norm {q_norm} deviates from 1.0")

        up_q = frame.get("upper_quat_wxyz")
        if up_q is not None:
            uq_norm = float(np.linalg.norm(np.asarray(up_q, dtype=np.float64)))
            if abs(uq_norm - 1.0) > quat_tol:
                raise ValueError(f"Frame {idx} upper_quat_wxyz norm {uq_norm} deviates from 1.0")

        # Optional v2 per-frame field validation
        for opt_key, expected_len in (
            ("engine_throttles_7", 7),
            ("flex_tip_deflection_m", 2),
            ("leg_plastic_crush_m", 4),
        ):
            opt_vec = frame.get(opt_key)
            if opt_vec is not None:
                if not isinstance(opt_vec, list) or len(opt_vec) != expected_len:
                    raise ValueError(
                        f"Frame {idx} field {opt_key!r} must have length {expected_len}"
                    )
                if not all(isfinite(float(v)) for v in opt_vec):
                    raise ValueError(f"Frame {idx} field {opt_key!r} contains non-finite value")

        for scalar_key in ("mpc_solve_ms", "ground_effect_force_n", "tps_temp_k"):
            s_val = frame.get(scalar_key)
            if s_val is not None:
                fv = float(s_val)
                if not isfinite(fv) or fv < -1e-9:
                    raise ValueError(
                        f"Frame {idx} field {scalar_key!r} must be finite and >= 0 (got {fv})"
                    )

        for bool_key in ("gps_blackout", "octagrabber_engaged"):
            b_val = frame.get(bool_key)
            if b_val is not None and not isinstance(b_val, bool):
                raise ValueError(f"Frame {idx} field {bool_key!r} must be a bool")

        fdir_val = frame.get("fdir_state")
        if fdir_val is not None and not isinstance(fdir_val, str):
            raise ValueError(f"Frame {idx} field 'fdir_state' must be a string")

        traj_val = frame.get("mpc_predicted_traj_enu")
        if traj_val is not None:
            if not isinstance(traj_val, list) or len(traj_val) < 2:
                raise ValueError(
                    f"Frame {idx} field 'mpc_predicted_traj_enu' must be a list of >= 2 3D points"
                )
            for pt_i, pt in enumerate(traj_val):
                if (
                    not isinstance(pt, list)
                    or len(pt) != 3
                    or not all(isfinite(float(c)) for c in pt)
                ):
                    raise ValueError(
                        f"Frame {idx} mpc_predicted_traj_enu[{pt_i}] must be 3 finite numbers"
                    )


def resolve_frame_base_pos_enu(
    frame: ReplayFrame3D,
    *,
    vehicle: DM100VehicleConfig | None = None,
) -> NDArray[np.float64]:
    """Return geometric hull-base (station=0) ENU position [m] for UE 5.4 placement.

    Uses `frame.base_pos_enu_m` directly when recorded by MuJoCoPlant3D.
    For legacy 2D replays where `pos_enu_m` is instantaneous COM only, reconstructs
    `cg_station_m` from propellant, gear extension, and stage-attachment status.
    """
    if frame.base_pos_enu_m is not None:
        return np.asarray(frame.base_pos_enu_m, dtype=np.float64)
    if frame.cg_station_m is not None:
        cg = frame.cg_station_m
    else:
        cfg = vehicle or DM100VehicleConfig()
        tot_mass = (
            cfg.booster_dry_mass_kg
            + max(frame.main_propellant_kg, 0.0)
            + max(frame.rcs_propellant_kg, 0.0)
            + (cfg.upper_stage.total_mass_kg if frame.upper_attached else 0.0)
        )
        cg = mass_properties_3d(
            tot_mass,
            frame.gear_extension,
            vehicle=cfg,
            upper_attached=frame.upper_attached,
        ).cg_station_m
    return com_to_base_pos_enu(frame.pos_enu_m, frame.quat_wxyz, cg)
