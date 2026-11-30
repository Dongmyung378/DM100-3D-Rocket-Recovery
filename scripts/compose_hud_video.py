"""SpaceX-style live telemetry HUD compositor & 30 fps CFR ffmpeg encoder for DM100 3D v2.

Implements DM100 3D v2 CDR Rev 3.1 §5.3:
  - Parses exact UE 5.4 MRQ `{frame_number}` from PNG sequence -> `t_s = frame_num / fps`.
  - Linearly interpolates 50 Hz continuous telemetry channels from `dm100_replay_3d_v1/v2`
    (`.json` or `.json.gz`) at `t_s`.
  - Composites a crisp 1920x1080 SpaceX-style broadcast HUD with:
      * Top-left mission header + pad slope badge
      * Top-right live `FDIR`, `GPS BLACKOUT / MEKF`, and `GFOLD MPC` status badges
      * Bottom-left speed, altitude, Mach, dynamic pressure `q`, axial load, pad error, propellant
      * Bottom-center `T+MM:SS.S` mission clock, active phase badge, and 7-node mission timeline
      * Bottom-right 7-engine live Octaweb cluster (`0..6`), 4 grid-fin deflection bars,
        4 landing-leg stroke bars, and real-time structural flex tip deflection gauge
  - Pipes RGB24 frames directly into `ffmpeg` with `-fps_mode cfr -r {fps}` H.264 `yuv420p`.
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

_FRAME_NUM_RE = re.compile(r"(\d+)(?=\.[^.]+$)")

# Exact 7-engine Octaweb normalized offsets: 0=center, 1..6=60 deg*(i-1)
_OCTAWEB_UNIT_XY: tuple[tuple[float, float], ...] = tuple(
    [(0.0, 0.0)]
    + [(math.cos(math.radians(60.0 * k)), -math.sin(math.radians(60.0 * k))) for k in range(6)]
)

_TIMELINE_MILESTONES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("LIFTOFF", ("ascent",)),
    ("SEP / FLIP", ("flip",)),
    ("BOOSTBACK", ("boostback",)),
    ("COAST", ("coast",)),
    ("ENTRY", ("entry_burn",)),
    ("GLIDE", ("aero_glide",)),
    ("LANDING", ("landing_burn", "touchdown_settle")),
)

_PHASE_LABELS: dict[str, str] = {
    "ascent": "STAGE 1 ASCENT",
    "flip": "MECO / STAGE SEP & FLIP",
    "boostback": "BOOSTBACK BURN",
    "coast": "BALLISTIC COAST",
    "entry_burn": "ENTRY BURN",
    "aero_glide": "HYPERSONIC AERO GLIDE",
    "landing_burn": "HOVERSLAM LANDING BURN",
    "touchdown_settle": "TOUCHDOWN & SETTLE",
}


def load_replay_payload(path: str | Path) -> dict[str, Any]:
    """Load dm100_replay_3d_v1/v2 JSON or `.json.gz` file."""
    p = Path(path)
    if p.suffix.lower() == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(p.read_text(encoding="utf-8"))


def parse_frame_number(png_path: Path) -> int:
    """Extract trailing integer frame number from an MRQ PNG filename."""
    m = _FRAME_NUM_RE.search(png_path.name)
    if m is None:
        raise ValueError(f"Could not parse frame number from filename: {png_path.name}")
    return int(m.group(1))


def collect_sorted_pngs(frames_dir: Path) -> list[tuple[int, Path]]:
    """Collect and sort MRQ PNG files monotonically by `{frame_number}`."""
    items: list[tuple[int, Path]] = []
    for p in frames_dir.glob("*.png"):
        try:
            fnum = parse_frame_number(p)
        except ValueError:
            continue
        items.append((fnum, p))
    items.sort(key=lambda pair: (pair[0], pair[1].name))
    return items


def _lerp(a: float, b: float, u: float) -> float:
    return a + u * (b - a)


def _lerp_vec(va: list[float] | None, vb: list[float] | None, u: float) -> list[float] | None:
    if va is None or vb is None or len(va) != len(vb):
        return va if va is not None else vb
    return [_lerp(float(x), float(y), u) for x, y in zip(va, vb, strict=True)]


def interpolate_frame_at_time(
    frames: list[dict[str, Any]],
    times_s: list[float],
    t_s: float,
) -> dict[str, Any]:
    """Linearly interpolate 50 Hz continuous channels and hold discrete fields at `t_s`."""
    if not frames:
        raise ValueError("Replay contains zero frames")
    if t_s <= times_s[0]:
        return dict(frames[0])
    if t_s >= times_s[-1]:
        return dict(frames[-1])

    idx1 = bisect.bisect_right(times_s, t_s)
    idx1 = min(len(frames) - 1, max(1, idx1))
    idx0 = idx1 - 1
    t0, t1 = times_s[idx0], times_s[idx1]
    u = max(0.0, min(1.0, (t_s - t0) / max(t1 - t0, 1e-9)))
    f0 = frames[idx0]
    f1 = frames[idx1]

    out = dict(f0 if u < 0.5 else f1)
    out["time_s"] = float(t_s)

    for scalar_key in (
        "throttle",
        "fin_extension",
        "gear_extension",
        "dynamic_pressure_pa",
        "mach",
        "alpha_deg",
        "main_propellant_kg",
        "rcs_propellant_kg",
        "heat_flux_w_m2",
        "mpc_solve_ms",
        "ground_effect_force_n",
    ):
        v0 = f0.get(scalar_key)
        v1 = f1.get(scalar_key)
        if v0 is not None and v1 is not None:
            out[scalar_key] = _lerp(float(v0), float(v1), u)

    for vec_key in (
        "pos_enu_m",
        "vel_enu_m_s",
        "omega_body_rad_s",
        "gimbal_rad",
        "rcs_torque_nm",
        "fin_deflection_rad",
        "leg_stroke_m",
        "base_pos_enu_m",
        "engine_throttles_7",
        "flex_tip_deflection_m",
        "deck_pos_enu_m",
        "deck_vel_enu_m_s",
        "deck_omega_enu_rad_s",
    ):
        v0 = f0.get(vec_key)
        v1 = f1.get(vec_key)
        if v0 is not None or v1 is not None:
            out[vec_key] = _lerp_vec(v0, v1, u)

    dq0 = f0.get("deck_quat_wxyz")
    dq1 = f1.get("deck_quat_wxyz")
    if dq0 is not None and dq1 is not None and len(dq0) == 4 and len(dq1) == 4:
        dot_q = sum(float(a) * float(b) for a, b in zip(dq0, dq1, strict=True))
        sgn = -1.0 if dot_q < 0.0 else 1.0
        q_blend = [_lerp(float(a), sgn * float(b), u) for a, b in zip(dq0, dq1, strict=True)]
        q_nrm = math.sqrt(sum(c * c for c in q_blend))
        out["deck_quat_wxyz"] = [c / q_nrm for c in q_blend] if q_nrm > 1e-12 else list(dq0)

    # Estimate total kinematic acceleration magnitude [g] from finite difference of velocity
    dt_v = max(t1 - t0, 1e-3)
    vel0 = f0["vel_enu_m_s"]
    vel1 = f1["vel_enu_m_s"]
    ax = (float(vel1[0]) - float(vel0[0])) / dt_v
    ay = (float(vel1[1]) - float(vel0[1])) / dt_v
    az = (float(vel1[2]) - float(vel0[2])) / dt_v + 9.80665
    out["_load_g"] = math.sqrt(ax * ax + ay * ay + az * az) / 9.80665
    return out


class _FontPack:
    """Portable monospace + sans TTF loader with graceful fallback."""

    def __init__(self) -> None:
        mono_bold = self._find_font(
            (
                "C:/Windows/Fonts/consolab.ttf",
                "C:/Windows/Fonts/lucon.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            )
        )
        mono_reg = self._find_font(
            (
                "C:/Windows/Fonts/consola.ttf",
                "C:/Windows/Fonts/lucon.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            )
        )
        sans_bold = self._find_font(
            (
                "C:/Windows/Fonts/segoeuib.ttf",
                "C:/Windows/Fonts/arialbd.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            )
        )
        self.title = self._load(sans_bold or mono_bold, 22)
        self.subtitle = self._load(mono_reg, 14)
        self.clock = self._load(mono_bold, 34)
        self.big_num = self._load(mono_bold, 34)
        self.med_num = self._load(mono_bold, 20)
        self.label = self._load(sans_bold or mono_bold, 13)
        self.small = self._load(mono_reg, 13)
        self.micro = self._load(mono_bold, 11)

    @staticmethod
    def _find_font(candidates: tuple[str, ...]) -> str | None:
        for path_str in candidates:
            if Path(path_str).exists():
                return path_str
        return None

    @staticmethod
    def _load(path_str: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        if path_str is not None:
            try:
                return ImageFont.truetype(path_str, size=size)
            except OSError:
                pass
        return ImageFont.load_default()


def _format_met(time_s: float) -> str:
    t = max(0.0, float(time_s))
    mins = int(t // 60)
    secs = t - 60.0 * mins
    return f"T+ {mins:02d}:{secs:04.1f}"


def _phase_progress_index(phase: str) -> int:
    for idx, (_, ph_names) in enumerate(_TIMELINE_MILESTONES):
        if phase in ph_names:
            return idx
    return 0


def _infer_failed_engines(frame: dict[str, Any], metadata: dict[str, Any]) -> set[int]:
    """Identify failed engine index(es) after physical EO onset for visual red-X HUD highlight."""
    fdir_m = metadata.get("fdir_metrics") or {}
    pv2_m = metadata.get("physics_v2_metrics") or {}
    t_eo = fdir_m.get("engine_out_detected_time_s") or pv2_m.get("engine_out_triggered_time_s")
    if t_eo is None or float(frame["time_s"]) < float(t_eo) - 0.05:
        return set()
    failed_7 = fdir_m.get("engine_failed_7")
    if isinstance(failed_7, list) and len(failed_7) == 7:
        return {i for i, flag in enumerate(failed_7) if bool(flag)}
    return set()


def _infer_jammed_fins(frame: dict[str, Any], metadata: dict[str, Any]) -> set[int]:
    fdir_m = metadata.get("fdir_metrics") or {}
    pv2_m = metadata.get("physics_v2_metrics") or {}
    t_fj = fdir_m.get("fin_jam_detected_time_s") or pv2_m.get("fin_jam_triggered_time_s")
    if t_fj is None or float(frame["time_s"]) < float(t_fj) - 0.05:
        return set()
    jammed_4 = fdir_m.get("fin_jammed_4")
    if isinstance(jammed_4, list) and len(jammed_4) == 4:
        return {i for i, flag in enumerate(jammed_4) if bool(flag)}
    return set()


def render_hud_overlay(
    base_img: Image.Image,
    frame: dict[str, Any],
    *,
    metadata: dict[str, Any],
    mission_title: str = "DM100 3D v2.0",
    mission_subtitle: str = "6DOF ORBITAL RTLS TELEMETRY",
    fonts: _FontPack | None = None,
) -> Image.Image:
    """Composite broadcast-grade SpaceX-style telemetry HUD onto a 1920x1080 RGB frame."""
    fp = fonts or _FontPack()
    canvas = base_img.convert("RGBA") if base_img.mode != "RGBA" else base_img.copy()
    w, h = canvas.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Color palette (aerospace dark glass + SpaceX cyan/white telemetry)
    bg_glass = (9, 14, 24, 188)
    border_cyan = (96, 175, 245, 115)
    txt_white = (242, 246, 252, 255)
    txt_muted = (152, 168, 192, 235)
    accent_cyan = (56, 208, 255, 255)
    accent_green = (58, 224, 140, 255)
    accent_amber = (255, 186, 52, 255)
    accent_red = (255, 76, 86, 255)
    bar_track = (34, 46, 66, 210)

    t_s = float(frame["time_s"])
    phase = str(frame.get("phase", "ascent"))
    pos = frame["pos_enu_m"]
    vel = frame["vel_enu_m_s"]
    base_p = frame.get("base_pos_enu_m") or pos
    deck_p = frame.get("deck_pos_enu_m")
    deck_v = frame.get("deck_vel_enu_m_s")
    deck_q = frame.get("deck_quat_wxyz")
    is_asds_frame = deck_p is not None and len(deck_p) == 3
    asds_meta = metadata.get("asds_metrics") or {}
    deck_mean_z = float(asds_meta.get("deck_mean_z_m") or 4.0)
    if is_asds_frame and not bool(frame.get("upper_attached", True)):
        pad_dist_m = math.hypot(float(pos[0]) - float(deck_p[0]), float(pos[1]) - float(deck_p[1]))
        alt_m = (
            max(0.0, float(base_p[2]) - float(deck_p[2]))
            if pad_dist_m < 2_500.0
            else max(0.0, float(base_p[2]))
        )
    else:
        pad_dist_m = math.hypot(float(pos[0]), float(pos[1]))
        alt_m = max(0.0, float(base_p[2]))
    speed_m_s = math.sqrt(float(vel[0]) ** 2 + float(vel[1]) ** 2 + float(vel[2]) ** 2)
    speed_kmh = speed_m_s * 3.6
    vz_m_s = float(vel[2])
    deck_heave_m = (float(deck_p[2]) - deck_mean_z) if is_asds_frame else 0.0
    deck_vz_m_s = float(deck_v[2]) if (is_asds_frame and deck_v is not None) else 0.0
    deck_tilt_deg = 0.0
    if is_asds_frame and deck_q is not None and len(deck_q) == 4:
        qx, qy = float(deck_q[1]), float(deck_q[2])
        r22 = max(-1.0, min(1.0, 1.0 - 2.0 * (qx * qx + qy * qy)))
        deck_tilt_deg = math.degrees(math.acos(r22))
    rel_vz_m_s = vz_m_s - deck_vz_m_s
    q_kpa = float(frame.get("dynamic_pressure_pa", 0.0)) / 1_000.0
    mach = float(frame.get("mach", 0.0))
    load_g = float(frame.get("_load_g", 1.0))
    main_prop = max(0.0, float(frame.get("main_propellant_kg", 0.0)))
    rcs_prop = max(0.0, float(frame.get("rcs_propellant_kg", 0.0)))
    prop_frac = min(1.0, main_prop / 69_500.0)
    rcs_frac = min(1.0, rcs_prop / 300.0)
    pad_slope_deg = float(metadata.get("pad_slope_deg") or 0.0)
    gps_bo = bool(frame.get("gps_blackout", False))
    fdir_state = str(frame.get("fdir_state") or "NOMINAL")
    mpc_ms = float(frame.get("mpc_solve_ms") or 0.0)
    ge_kn = float(frame.get("ground_effect_force_n") or 0.0) / 1_000.0
    flex_xy = frame.get("flex_tip_deflection_m") or [0.0, 0.0]
    flex_mm = math.hypot(float(flex_xy[0]), float(flex_xy[1])) * 1_000.0

    # --- 1. TOP-LEFT MISSION HEADER ---
    hdr_x1 = 640
    d.rounded_rectangle(
        (26, 20, hdr_x1, 92), radius=10, fill=bg_glass, outline=border_cyan, width=1
    )
    d.rectangle((26, 30, 32, 82), fill=accent_cyan)
    d.text((44, 28), mission_title, font=fp.title, fill=txt_white)
    d.text((44, 58), mission_subtitle, font=fp.subtitle, fill=txt_muted)
    if is_asds_frame:
        ss_val = int(asds_meta.get("sea_state") or 3)
        hs_val = float(asds_meta.get("hs_m") or 1.25)
        d.rounded_rectangle(
            (hdr_x1 + 12, 20, hdr_x1 + 356, 92),
            radius=8,
            fill=(10, 36, 58, 224),
            outline=accent_cyan,
            width=2,
        )
        d.text(
            (hdr_x1 + 24, 28),
            f"ASDS BARGE  SS{ss_val} (Hs {hs_val:.2f} m)",
            font=fp.small,
            fill=accent_cyan,
        )
        d.text(
            (hdr_x1 + 24, 50),
            f"HEAVE {deck_heave_m:+5.2f} m   TILT {deck_tilt_deg:4.1f} deg",
            font=fp.small,
            fill=txt_white,
        )
        d.text(
            (hdr_x1 + 24, 70),
            f"DECK Vz {deck_vz_m_s:+5.2f} m/s   REL Vz {rel_vz_m_s:+6.1f} m/s",
            font=fp.micro,
            fill=accent_amber if abs(deck_vz_m_s) > 0.7 else txt_muted,
        )
    elif pad_slope_deg > 0.05:
        d.rounded_rectangle(
            (hdr_x1 + 12, 20, hdr_x1 + 166, 56),
            radius=8,
            fill=(74, 46, 14, 228),
            outline=accent_amber,
            width=2,
        )
        d.text(
            (hdr_x1 + 24, 31),
            f"PAD SLOPE {pad_slope_deg:.1f} deg",
            font=fp.small,
            fill=accent_amber,
        )

    # --- 2. TOP-RIGHT LIVE V2 GNC / FDIR / NAV / MPC BADGES ---
    bx = w - 26
    # Badge C: GFOLD MPC
    mpc_active = phase == "landing_burn" and mpc_ms > 1e-3
    mpc_col = accent_cyan if mpc_active else txt_muted
    mpc_bg = (12, 42, 64, 215) if mpc_active else bg_glass
    mpc_txt = f"GFOLD MPC  {mpc_ms:.1f} ms" if mpc_active else "GFOLD MPC  STANDBY"
    d.rounded_rectangle((bx - 210, 20, bx, 56), radius=8, fill=mpc_bg, outline=mpc_col, width=1)
    d.text((bx - 198, 31), mpc_txt, font=fp.small, fill=mpc_col)

    # Badge B: GPS / MEKF NAV
    bx_nav = bx - 222
    if gps_bo:
        nav_col = accent_red
        nav_bg = (96, 18, 24, 232)
        nav_txt = "GPS BLACKOUT | MEKF"
    else:
        nav_col = accent_green
        nav_bg = (14, 48, 36, 205)
        nav_txt = "GPS + MEKF   LOCK"
    d.rounded_rectangle(
        (bx_nav - 210, 20, bx_nav, 56),
        radius=8,
        fill=nav_bg,
        outline=nav_col,
        width=2 if gps_bo else 1,
    )
    d.text((bx_nav - 198, 31), nav_txt, font=fp.small, fill=nav_col)

    # Badge A: FDIR
    bx_fdir = bx_nav - 222
    fdir_alert = fdir_state != "NOMINAL"
    fdir_col = accent_amber if fdir_alert else accent_green
    fdir_bg = (78, 44, 12, 225) if fdir_alert else bg_glass
    fdir_short = fdir_state.replace("_", " ")[:22]
    d.rounded_rectangle(
        (bx_fdir - 235, 20, bx_fdir, 56),
        radius=8,
        fill=fdir_bg,
        outline=fdir_col,
        width=2 if fdir_alert else 1,
    )
    d.text((bx_fdir - 223, 31), f"FDIR: {fdir_short}", font=fp.small, fill=fdir_col)

    # --- 3. BOTTOM-LEFT FLIGHT TELEMETRY PANEL ---
    lp_x0, lp_y0, lp_x1, lp_y1 = 26, h - 268, 480, h - 24
    d.rounded_rectangle(
        (lp_x0, lp_y0, lp_x1, lp_y1), radius=12, fill=bg_glass, outline=border_cyan, width=1
    )
    # Speed & Altitude large readouts
    d.text((lp_x0 + 18, lp_y0 + 14), "SPEED", font=fp.label, fill=txt_muted)
    d.text((lp_x0 + 18, lp_y0 + 32), f"{speed_kmh:6.0f}", font=fp.big_num, fill=txt_white)
    d.text((lp_x0 + 146, lp_y0 + 48), "km/h", font=fp.small, fill=accent_cyan)
    d.text(
        (lp_x0 + 18, lp_y0 + 74),
        f"{speed_m_s:6.1f} m/s   M {mach:4.2f}",
        font=fp.small,
        fill=txt_muted,
    )

    alt_col_x = lp_x0 + 236
    d.line(
        (alt_col_x - 14, lp_y0 + 16, alt_col_x - 14, lp_y0 + 92), fill=(80, 110, 145, 110), width=1
    )
    d.text((alt_col_x, lp_y0 + 14), "ALTITUDE", font=fp.label, fill=txt_muted)
    if alt_m >= 1_000.0:
        d.text((alt_col_x, lp_y0 + 32), f"{alt_m / 1_000.0:6.2f}", font=fp.big_num, fill=txt_white)
        d.text((alt_col_x + 132, lp_y0 + 48), "km", font=fp.small, fill=accent_cyan)
    else:
        d.text((alt_col_x, lp_y0 + 32), f"{alt_m:6.1f}", font=fp.big_num, fill=txt_white)
        d.text((alt_col_x + 132, lp_y0 + 48), "m", font=fp.small, fill=accent_cyan)
    d.text((alt_col_x, lp_y0 + 74), f"Vz {vz_m_s:+6.1f} m/s", font=fp.small, fill=txt_muted)

    # Secondary row: Q, Load G, Pad Distance, Ground Effect
    d.line((lp_x0 + 16, lp_y0 + 104, lp_x1 - 16, lp_y0 + 104), fill=(80, 110, 145, 90), width=1)
    sec_metrics = [
        ("DYN PRESS", f"{q_kpa:4.1f} kPa", accent_amber if q_kpa > 24.0 else txt_white),
        ("LOAD", f"{load_g:4.2f} g", txt_white),
        (
            "DECK DIST" if is_asds_frame else "PAD DIST",
            f"{pad_dist_m:6.1f} m" if pad_dist_m < 1000.0 else f"{pad_dist_m / 1000.0:5.2f} km",
            accent_green if pad_dist_m <= 2.0 else txt_white,
        ),
    ]
    for idx_m, (m_lbl, m_val, m_col) in enumerate(sec_metrics):
        mx = lp_x0 + 18 + idx_m * 145
        d.text((mx, lp_y0 + 112), m_lbl, font=fp.micro, fill=txt_muted)
        d.text((mx, lp_y0 + 128), m_val, font=fp.med_num, fill=m_col)

    # Propellant bars (LOX/CH4 + Cold-Gas RCS)
    bar_x0, bar_x1 = lp_x0 + 106, lp_x1 - 76
    bar_w = bar_x1 - bar_x0
    d.text((lp_x0 + 18, lp_y0 + 166), "LOX/CH4", font=fp.small, fill=txt_muted)
    d.rounded_rectangle((bar_x0, lp_y0 + 168, bar_x1, lp_y0 + 181), radius=4, fill=bar_track)
    if prop_frac > 0.002:
        d.rounded_rectangle(
            (bar_x0, lp_y0 + 168, bar_x0 + max(4, int(bar_w * prop_frac)), lp_y0 + 181),
            radius=4,
            fill=accent_cyan,
        )
    d.text((bar_x1 + 8, lp_y0 + 166), f"{100.0 * prop_frac:4.1f}%", font=fp.small, fill=txt_white)

    d.text((lp_x0 + 18, lp_y0 + 194), "N2 RCS", font=fp.small, fill=txt_muted)
    d.rounded_rectangle((bar_x0, lp_y0 + 196, bar_x1, lp_y0 + 209), radius=4, fill=bar_track)
    if rcs_frac > 0.002:
        d.rounded_rectangle(
            (bar_x0, lp_y0 + 196, bar_x0 + max(4, int(bar_w * rcs_frac)), lp_y0 + 209),
            radius=4,
            fill=accent_green,
        )
    d.text((bar_x1 + 8, lp_y0 + 194), f"{100.0 * rcs_frac:4.1f}%", font=fp.small, fill=txt_white)

    if ge_kn > 0.2:
        d.text(
            (lp_x0 + 18, lp_y1 - 24),
            f"GROUND EFFECT CUSHION: +{ge_kn:.1f} kN",
            font=fp.micro,
            fill=accent_amber,
        )

    # --- 4. BOTTOM-CENTER MISSION CLOCK & TIMELINE ---
    mc_x0, mc_y0, mc_x1, mc_y1 = 502, h - 134, w - 502, h - 24
    d.rounded_rectangle(
        (mc_x0, mc_y0, mc_x1, mc_y1), radius=12, fill=bg_glass, outline=border_cyan, width=1
    )
    met_str = _format_met(t_s)
    phase_str = _PHASE_LABELS.get(phase, phase.upper())
    d.text((mc_x0 + 24, mc_y0 + 12), met_str, font=fp.clock, fill=txt_white)
    d.rounded_rectangle(
        (mc_x0 + 245, mc_y0 + 16, mc_x1 - 24, mc_y0 + 48),
        radius=6,
        fill=(18, 46, 74, 210),
        outline=accent_cyan,
        width=1,
    )
    d.text((mc_x0 + 260, mc_y0 + 24), phase_str, font=fp.small, fill=accent_cyan)

    # 7-milestone progress rail
    rail_x0, rail_x1, rail_y = mc_x0 + 42, mc_x1 - 42, mc_y0 + 74
    n_ms = len(_TIMELINE_MILESTONES)
    cur_idx = _phase_progress_index(phase)
    d.line((rail_x0, rail_y, rail_x1, rail_y), fill=(68, 86, 112, 190), width=3)
    prog_x = rail_x0 + int((rail_x1 - rail_x0) * (cur_idx / max(1, n_ms - 1)))
    d.line((rail_x0, rail_y, prog_x, rail_y), fill=accent_cyan, width=3)
    for i, (ms_lbl, _) in enumerate(_TIMELINE_MILESTONES):
        nx = rail_x0 + int((rail_x1 - rail_x0) * (i / max(1, n_ms - 1)))
        is_cur = i == cur_idx
        is_done = i < cur_idx
        r_dot = 7 if is_cur else 5
        dot_col = accent_cyan if is_cur else (accent_green if is_done else (85, 100, 125, 220))
        d.ellipse((nx - r_dot, rail_y - r_dot, nx + r_dot, rail_y + r_dot), fill=dot_col)
        lbl_col = txt_white if is_cur else txt_muted
        d.text((nx - 24, rail_y + 12), ms_lbl, font=fp.micro, fill=lbl_col)

    # --- 5. BOTTOM-RIGHT ACTUATORS, 7-ENGINE CLUSTER & STRUCTURAL FLEX PANEL ---
    rp_x0, rp_y0, rp_x1, rp_y1 = w - 480, h - 304, w - 26, h - 24
    d.rounded_rectangle(
        (rp_x0, rp_y0, rp_x1, rp_y1), radius=12, fill=bg_glass, outline=border_cyan, width=1
    )

    # 5A. Live 7-Engine Octaweb Cluster (0..6)
    d.text((rp_x0 + 18, rp_y0 + 12), "7-ENGINE CLUSTER", font=fp.label, fill=txt_muted)
    cx, cy = rp_x0 + 96, rp_y0 + 102
    ring_r = 48.0
    nozzle_r = 16
    thr_7 = frame.get("engine_throttles_7")
    if thr_7 is None or len(thr_7) != 7:
        # Synthesize fallback from v1 throttle/active_engines
        eng_n = int(frame.get("active_engines", 0))
        thr_tot = float(frame.get("throttle", 0.0))
        if eng_n >= 7:
            thr_7 = [thr_tot] * 7
        elif eng_n >= 3:
            pe = min(1.0, thr_tot * 7.0 / 3.0)
            thr_7 = [pe, pe, 0.0, 0.0, pe, 0.0, 0.0]
        elif eng_n >= 1:
            thr_7 = [min(1.0, thr_tot * 7.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            thr_7 = [0.0] * 7

    failed_engs = _infer_failed_engines(frame, metadata)
    active_cnt = sum(1 for v in thr_7 if float(v) > 0.02)
    d.text(
        (rp_x0 + 18, rp_y0 + 170),
        f"ACTIVE: {active_cnt}/7",
        font=fp.small,
        fill=accent_cyan if active_cnt > 0 else txt_muted,
    )
    d.text(
        (rp_x0 + 18, rp_y0 + 188),
        f"THR: {100.0 * float(frame.get('throttle', 0.0)):5.1f}%",
        font=fp.small,
        fill=txt_white,
    )

    # Outer skirt ring
    d.ellipse((cx - 72, cy - 72, cx + 72, cy + 72), outline=(92, 114, 148, 120), width=1)
    for idx_e, (ux, uy) in enumerate(_OCTAWEB_UNIT_XY):
        ex = cx + int(round(ring_r * ux))
        ey = cy + int(round(ring_r * uy))
        tv = max(0.0, min(1.0, float(thr_7[idx_e])))
        if idx_e in failed_engs:
            d.ellipse(
                (ex - nozzle_r, ey - nozzle_r, ex + nozzle_r, ey + nozzle_r),
                fill=(105, 18, 26, 235),
                outline=accent_red,
                width=2,
            )
            d.line((ex - 7, ey - 7, ex + 7, ey + 7), fill=accent_red, width=2)
            d.line((ex - 7, ey + 7, ex + 7, ey - 7), fill=accent_red, width=2)
        elif tv > 0.02:
            # Bright Methalox blue-white glow scaled by per-engine throttle
            r_in = max(5, int(nozzle_r * (0.45 + 0.55 * tv)))
            d.ellipse(
                (ex - nozzle_r, ey - nozzle_r, ex + nozzle_r, ey + nozzle_r),
                fill=(26, 118, 224, 195),
                outline=accent_cyan,
                width=2,
            )
            d.ellipse(
                (ex - r_in, ey - r_in, ex + r_in, ey + r_in),
                fill=(208, 240, 255, 255),
            )
            d.text((ex - 4, ey - 6), str(idx_e), font=fp.micro, fill=(10, 22, 38, 255))
        else:
            d.ellipse(
                (ex - nozzle_r, ey - nozzle_r, ex + nozzle_r, ey + nozzle_r),
                fill=(26, 34, 48, 210),
                outline=(80, 96, 120, 160),
                width=1,
            )
            d.text((ex - 4, ey - 6), str(idx_e), font=fp.micro, fill=txt_muted)

    # 5B. Right sub-column: 4 Grid Fins + 4 Landing Legs + Structural Flex Gauge
    rx = rp_x0 + 196
    d.line((rx - 14, rp_y0 + 14, rx - 14, rp_y1 - 14), fill=(80, 110, 145, 90), width=1)

    # 4 Grid-Fin Deflection Bars (-20..+20 deg)
    fin_defs = frame.get("fin_deflection_rad") or [0.0, 0.0, 0.0, 0.0]
    fin_ext = float(frame.get("fin_extension", 0.0))
    jammed_fins = _infer_jammed_fins(frame, metadata)
    d.text(
        (rx, rp_y0 + 12), f"GRID FINS ({int(round(100 * fin_ext))}%)", font=fp.label, fill=txt_muted
    )
    fb_x0, fb_x1 = rx + 30, rp_x1 - 56
    fb_mid = (fb_x0 + fb_x1) // 2
    fb_half = (fb_x1 - fb_x0) // 2
    for i_f in range(4):
        fy = rp_y0 + 34 + i_f * 20
        deg_f = math.degrees(float(fin_defs[i_f]))
        is_jam = i_f in jammed_fins
        f_col = accent_red if is_jam else accent_cyan
        d.text((rx, fy - 2), f"F{i_f}", font=fp.micro, fill=accent_red if is_jam else txt_muted)
        d.rounded_rectangle((fb_x0, fy, fb_x1, fy + 10), radius=3, fill=bar_track)
        d.line((fb_mid, fy - 1, fb_mid, fy + 11), fill=(150, 170, 195, 180), width=1)
        frac_f = max(-1.0, min(1.0, deg_f / 20.0))
        dx_f = int(round(frac_f * fb_half))
        if dx_f != 0:
            x_a, x_b = (fb_mid, fb_mid + dx_f) if dx_f > 0 else (fb_mid + dx_f, fb_mid)
            d.rounded_rectangle((x_a, fy, x_b, fy + 10), radius=2, fill=f_col)
        d.text(
            (fb_x1 + 6, fy - 2),
            f"{deg_f:+5.1f}",
            font=fp.micro,
            fill=accent_red if is_jam else txt_white,
        )

    # 4 Landing-Leg Stroke Bars (0..0.85 m)
    legs_y0 = rp_y0 + 122
    gear_ext = float(frame.get("gear_extension", 0.0))
    strokes = frame.get("leg_stroke_m") or [0.0, 0.0, 0.0, 0.0]
    d.text(
        (rx, legs_y0), f"LEGS ({int(round(100 * gear_ext))}%) STROKE", font=fp.label, fill=txt_muted
    )
    lb_x0, lb_x1 = rx + 30, rp_x1 - 56
    lb_w = lb_x1 - lb_x0
    for i_l in range(4):
        ly = legs_y0 + 20 + i_l * 16
        st_m = max(0.0, float(strokes[i_l]))
        st_frac = min(1.0, st_m / 0.85)
        l_col = accent_amber if st_frac > 0.75 else accent_green
        d.text((rx, ly - 2), f"L{i_l}", font=fp.micro, fill=txt_muted)
        d.rounded_rectangle((lb_x0, ly, lb_x1, ly + 8), radius=2, fill=bar_track)
        if st_frac > 0.005:
            d.rounded_rectangle(
                (lb_x0, ly, lb_x0 + max(3, int(lb_w * st_frac)), ly + 8), radius=2, fill=l_col
            )
        d.text((lb_x1 + 6, ly - 2), f"{st_m * 100.0:4.0f}cm", font=fp.micro, fill=txt_white)

    # Real-Time Structural Flex Tip Deflection Gauge (0..180 mm Criterion #20 limit)
    fl_y0 = rp_y0 + 212
    d.line((rp_x0 + 16, fl_y0 - 6, rp_x1 - 16, fl_y0 - 6), fill=(80, 110, 145, 90), width=1)
    flex_frac = min(1.0, flex_mm / 180.0)
    flex_col = accent_red if flex_mm > 140.0 else (accent_amber if flex_mm > 90.0 else accent_cyan)
    d.text((rp_x0 + 18, fl_y0 + 2), "STRUCTURAL FLEX TIP DEFLECTION", font=fp.label, fill=txt_muted)
    d.text((rp_x1 - 118, fl_y0), f"{flex_mm:5.1f} / 180 mm", font=fp.small, fill=flex_col)
    fx0, fx1 = rp_x0 + 18, rp_x1 - 18
    d.rounded_rectangle((fx0, fl_y0 + 24, fx1, fl_y0 + 38), radius=4, fill=bar_track)
    if flex_frac > 0.002:
        d.rounded_rectangle(
            (fx0, fl_y0 + 24, fx0 + max(4, int((fx1 - fx0) * flex_frac)), fl_y0 + 38),
            radius=4,
            fill=flex_col,
        )
    d.text(
        (rp_x0 + 18, fl_y0 + 42),
        f"dx={float(flex_xy[0]) * 1000.0:+5.1f} mm   dy={float(flex_xy[1]) * 1000.0:+5.1f} mm",
        font=fp.micro,
        fill=txt_muted,
    )

    out_rgba = Image.alpha_composite(canvas, overlay)
    return out_rgba.convert("RGB")


def build_ffmpeg_pipe_cmd(
    ffmpeg_exe: str,
    *,
    width: int,
    height: int,
    fps: int,
    output_mp4: Path,
    crf: int = 18,
) -> list[str]:
    """Build exact 30 fps CFR H.264 ffmpeg command consuming raw RGB24 frames via stdin."""
    return [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-fps_mode",
        "cfr",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]


def compose_hud_video(
    *,
    frames_dir: Path,
    replay_path: Path,
    output_mp4: Path,
    fps: int = 30,
    mission_title: str = "DM100 3D v2.0",
    mission_subtitle: str = "6DOF ORBITAL RTLS TELEMETRY",
    crf: int = 18,
) -> dict[str, Any]:
    """Composite SpaceX-style HUD over UE 5.4 MRQ PNGs and pipe RGB24 into 30 fps CFR MP4."""
    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise FileNotFoundError("ffmpeg not found on PATH.")
    png_items = collect_sorted_pngs(frames_dir)
    if not png_items:
        raise FileNotFoundError(f"No MRQ PNG frames found in {frames_dir}")

    payload = load_replay_payload(replay_path)
    frames: list[dict[str, Any]] = payload["frames"]
    metadata: dict[str, Any] = dict(payload.get("metadata") or {})
    times_s = [float(f["time_s"]) for f in frames]

    with Image.open(png_items[0][1]) as probe:
        width, height = probe.size

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_ffmpeg_pipe_cmd(
        ffmpeg_exe, width=width, height=height, fps=fps, output_mp4=output_mp4, crf=crf
    )
    fonts = _FontPack()

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for idx, (fnum, png_path) in enumerate(png_items):
            t_s = float(fnum) / float(fps)
            interp = interpolate_frame_at_time(frames, times_s, t_s)
            with Image.open(png_path) as im:
                rgb = im.convert("RGB")
                if rgb.size != (width, height):
                    rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
                composed = render_hud_overlay(
                    rgb,
                    interp,
                    metadata=metadata,
                    mission_title=mission_title,
                    mission_subtitle=mission_subtitle,
                    fonts=fonts,
                )
            proc.stdin.write(composed.tobytes())
            if (idx + 1) % 150 == 0 or (idx + 1) == len(png_items):
                print(
                    f"[HUD] Encoded {idx + 1}/{len(png_items)} frames -> {output_mp4.name}",
                    flush=True,
                )
    finally:
        proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with status {ret} for {output_mp4}")

    return {
        "output_mp4": str(output_mp4),
        "frame_count": len(png_items),
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": len(png_items) / float(fps),
        "bytes": output_mp4.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Composite SpaceX-style live telemetry HUD onto UE 5.4 MRQ PNGs -> 30 fps MP4"
    )
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output-mp4", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--title", default="DM100 3D v2.0")
    parser.add_argument("--subtitle", default="6DOF ORBITAL RTLS TELEMETRY")
    parser.add_argument("--crf", type=int, default=18)
    args = parser.parse_args()

    info = compose_hud_video(
        frames_dir=args.frames_dir,
        replay_path=args.replay,
        output_mp4=args.output_mp4,
        fps=args.fps,
        mission_title=args.title,
        mission_subtitle=args.subtitle,
        crf=args.crf,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
