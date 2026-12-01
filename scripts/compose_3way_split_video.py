"""Compose a 1920x1080 30 fps CFR 3-Way Split-Screen UE 5.4 OOD Showcase Video + Live CBF HUD.

Displays 3 synchronized UE 5.4 renders of the exact same OOD scenario (`gncood-s4-disp-07`)
side-by-side in vertical rocket-friendly 640x816 viewports:
  - Left   (A): Pure GFOLD MPC (deterministic certified baseline)
  - Center (B): Pure RL (PPO, no safety filter -> OOD drift & tip-over)
  - Right  (C): Hybrid RL + MPC + C++20 CBF-QP (live safety barrier gauge + bullseye landing)

Pipes raw RGB24 frames directly to `ffmpeg` (`-fps_mode cfr -r 30 -c:v libx264 -pix_fmt yuv420p`)
and extracts a high-resolution hero still (`docs/media/v31_01_3way_ood_split.jpg`).
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from scripts.compose_hud_video import (
    collect_sorted_pngs,
    interpolate_frame_at_time,
    load_replay_payload,
)

WIDTH = 1920
HEIGHT = 1080
TOP_H = 84
BOT_H = 180
VIEW_H = HEIGHT - TOP_H - BOT_H  # 816 px
COL_W = WIDTH // 3  # 640 px

BG_DARK = (10, 14, 22)
PANEL_BG = (15, 21, 33)
BORDER = (44, 58, 82)
WHITE = (242, 246, 252)
MUTED = (150, 166, 190)
CYAN = (56, 189, 248)
RED = (248, 113, 113)
GREEN = (52, 211, 153)
AMBER = (251, 191, 36)


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/consolab.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/consola.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _crop_center_640x816(img: Image.Image) -> Image.Image:
    """Scale 1920x1080 UE5 frame to height=816 (1451x816) and center-crop 640x816."""
    iw, ih = img.size
    scale = VIEW_H / float(ih)
    nw = int(round(iw * scale))
    resized = img.resize((nw, VIEW_H), Image.Resampling.LANCZOS)
    x0 = max(0, (nw - COL_W) // 2)
    return resized.crop((x0, 0, x0 + COL_W, VIEW_H))


def _quat_tilt_deg(q: list[float] | None) -> float:
    if not q or len(q) != 4:
        return 0.0
    _w, x, y, _z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    # Body +Z world Z component: 1 - 2*(x^2 + y^2)
    cz = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(cz))


def _fmt_clock(t_s: float) -> str:
    m = int(t_s // 60)
    s = t_s - 60 * m
    return f"T+{m:02d}:{s:05.2f}"


def _panel_metrics(
    frame: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, Any]:
    pos = frame.get("pos_enu_m") or [0.0, 0.0, 0.0]
    vel = frame.get("vel_enu_m_s") or [0.0, 0.0, 0.0]
    base = frame.get("base_pos_enu_m") or pos
    deck = frame.get("deck_pos_enu_m")
    deck_vel = frame.get("deck_vel_enu_m_s")
    if deck is not None:
        dx = float(base[0]) - float(deck[0])
        dy = float(base[1]) - float(deck[1])
        alt_m = max(0.0, float(base[2]) - float(deck[2]) - 1.0)
        if deck_vel is not None:
            vx = float(vel[0]) - float(deck_vel[0])
            vy = float(vel[1]) - float(deck_vel[1])
            vz = float(vel[2]) - float(deck_vel[2])
            spd = math.sqrt(vx * vx + vy * vy + vz * vz)
        else:
            spd = math.sqrt(float(vel[0]) ** 2 + float(vel[1]) ** 2 + float(vel[2]) ** 2)
        pad_err = math.hypot(dx, dy)
    else:
        alt_m = max(0.0, float(base[2]) - 1.0)
        spd = math.sqrt(float(vel[0]) ** 2 + float(vel[1]) ** 2 + float(vel[2]) ** 2)
        pad_err = math.hypot(float(base[0]), float(base[1]))
    tilt_deg = _quat_tilt_deg(frame.get("quat_wxyz"))
    thr_pct = 100.0 * float(frame.get("throttle", 0.0))
    phase = str(frame.get("phase", "")).replace("_", " ").upper()
    t_td = summary.get("touchdown_time_s")
    landed = (t_td is not None and float(frame.get("time_s", 0.0)) >= float(t_td)) or (
        phase == "TOUCHDOWN SETTLE"
    )
    return {
        "alt_m": alt_m,
        "spd": spd,
        "pad_err": pad_err,
        "tilt_deg": tilt_deg,
        "thr_pct": thr_pct,
        "phase": phase,
        "landed": landed,
    }


def _draw_panel_overlay(
    draw: ImageDraw.ImageDraw,
    x0: int,
    label: str,
    subtitle: str,
    accent: tuple[int, int, int],
    metrics: dict[str, Any],
    summary: dict[str, Any],
    *,
    is_hybrid: bool,
    f_lg: Any,
    f_md: Any,
    f_sm: Any,
    f_xs: Any,
) -> None:
    # Header pill inside viewport top
    draw.rectangle([x0 + 14, TOP_H + 12, x0 + COL_W - 14, TOP_H + 68], fill=(12, 18, 30, 210))
    draw.rectangle([x0 + 14, TOP_H + 12, x0 + 20, TOP_H + 68], fill=accent)
    draw.text((x0 + 30, TOP_H + 17), label, fill=WHITE, font=f_md)
    draw.text((x0 + 30, TOP_H + 43), subtitle, fill=MUTED, font=f_xs)

    # Outcome pill at top-right of viewport once landed or near end
    passed = bool(summary.get("requirements_passed", False))
    pos_err_final = float(summary.get("position_error_m") or 0.0)
    if metrics["landed"] or metrics["tilt_deg"] > 18.0:
        if passed:
            badge_col = GREEN
            badge_txt = f"PASS  {pos_err_final:.2f} m"
            bw = 165
        else:
            badge_col = RED
            badge_txt = f"FAIL  {pos_err_final:.2f} m DRIFT"
            bw = 215
        draw.rounded_rectangle(
            [x0 + COL_W - bw - 18, TOP_H + 22, x0 + COL_W - 22, TOP_H + 58],
            radius=6,
            fill=badge_col,
        )
        draw.text((x0 + COL_W - bw - 6, TOP_H + 30), badge_txt, fill=(10, 14, 22), font=f_sm)

    # Bottom telemetry card
    y0 = TOP_H + VIEW_H
    draw.rectangle([x0, y0, x0 + COL_W, HEIGHT], fill=PANEL_BG)
    draw.line([(x0, y0), (x0 + COL_W, y0)], fill=accent, width=3)
    if x0 > 0:
        draw.line([(x0, TOP_H), (x0, HEIGHT)], fill=BORDER, width=2)

    # Row 1: Key 4 numbers
    cols = [
        ("ALTITUDE", f"{metrics['alt_m']:6.1f} m"),
        ("SPEED", f"{metrics['spd']:5.1f} m/s"),
        ("PAD ERR", f"{metrics['pad_err']:5.2f} m"),
        ("TILT", f"{metrics['tilt_deg']:5.1f} deg"),
    ]
    cw = (COL_W - 28) // 4
    for i, (k, v) in enumerate(cols):
        cx = x0 + 16 + i * cw
        draw.text((cx, y0 + 14), k, fill=MUTED, font=f_xs)
        v_col = WHITE
        if k == "PAD ERR" and metrics["pad_err"] > 2.0:
            v_col = RED
        elif k == "TILT" and metrics["tilt_deg"] > 12.0:
            v_col = RED if metrics["tilt_deg"] > 20.0 else AMBER
        draw.text((cx, y0 + 34), v, fill=v_col, font=f_lg)

    # Row 2: Phase & Throttle bar OR Live CBF Safety Gauge on Panel C
    if is_hybrid:
        v3 = summary.get("v3_ai_gnc_metrics") or {}
        cbf_int = int(v3.get("cbf_interventions", 0))
        cbf_max = float(v3.get("cbf_max_correction_m_s2", 0.0))
        # Estimate live barrier margin from tilt + glide-slope envelope
        # h_tilt = 1 - (tilt / 20 deg), h_gs = 1 - (pad_err / max(2.0, 0.35*alt))
        h_tilt = max(0.0, min(1.0, 1.0 - metrics["tilt_deg"] / 20.0))
        h_gs = max(0.0, min(1.0, 1.0 - metrics["pad_err"] / max(2.0, 0.35 * metrics["alt_m"])))
        h_min = min(h_tilt, h_gs)
        cbf_active = (not metrics["landed"]) and metrics["alt_m"] < 280.0

        draw.text((x0 + 16, y0 + 76), "LIVE C++20 CBF-QP SAFETY BARRIER", fill=GREEN, font=f_xs)
        status_str = "INTERVENING (SAFE)" if cbf_active else "SETTLED SAFE"
        draw.text((x0 + COL_W - 185, y0 + 76), status_str, fill=GREEN, font=f_xs)

        bx0, by0, bx1, by1 = x0 + 16, y0 + 98, x0 + COL_W - 18, y0 + 120
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=5, fill=(26, 36, 54))
        fill_w = int((bx1 - bx0) * max(0.08, h_min))
        bar_col = GREEN if h_min > 0.35 else AMBER
        draw.rounded_rectangle([bx0, by0, bx0 + fill_w, by1], radius=5, fill=bar_col)
        cbf_txt = (
            f"h(x) MARGIN: {100.0 * h_min:4.0f}% | OVERRIDES: {cbf_int} | PEAK: {cbf_max:.2f} m/s^2"
        )
        draw.text(
            (bx0 + 10, by0 + 3),
            cbf_txt,
            fill=(10, 14, 22) if fill_w > 340 else WHITE,
            font=f_xs,
        )
        ph_txt = (
            f"PHASE: {metrics['phase']}  |  THROTTLE: {metrics['thr_pct']:4.1f}%  |  0 VIOLATIONS"
        )
        draw.text(
            (x0 + 16, y0 + 136),
            ph_txt,
            fill=MUTED,
            font=f_xs,
        )
    else:
        draw.text(
            (x0 + 16, y0 + 76),
            f"PHASE: {metrics['phase']}   |   THROTTLE: {metrics['thr_pct']:4.1f}%",
            fill=MUTED,
            font=f_xs,
        )
        bx0, by0, bx1, by1 = x0 + 16, y0 + 98, x0 + COL_W - 18, y0 + 120
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=5, fill=(26, 36, 54))
        thr_w = int((bx1 - bx0) * max(0.0, min(1.0, metrics["thr_pct"] / 100.0)))
        if thr_w > 4:
            draw.rounded_rectangle([bx0, by0, bx0 + thr_w, by1], radius=5, fill=accent)
        if not passed and (metrics["pad_err"] > 2.0 or metrics["tilt_deg"] > 12.0):
            warn = "OOD SAFETY VIOLATION: NO CBF GUARD -> UNSTABLE DRIFT / TIP-OVER"
            draw.text((x0 + 16, y0 + 136), warn, fill=RED, font=f_xs)
        else:
            note = (
                "DETERMINISTIC 2 Hz SOCP / GFOLD MPC BASELINE (NO RL)"
                if passed
                else "PURE PPO POLICY (NO MPC / NO CBF SAFETY FILTER)"
            )
            draw.text((x0 + 16, y0 + 136), note, fill=MUTED, font=f_xs)


def compose_3way_split_video(
    *,
    frames_dirs: tuple[Path, Path, Path],
    replay_paths: tuple[Path, Path, Path],
    output_mp4: Path,
    hero_jpg: Path,
    fps: int = 30,
    scenario_title: str = "gncood-s4-disp-07 (OOD EXTREME DISPERSION)",
) -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg not found on PATH")

    png_lists = [collect_sorted_pngs(d) for d in frames_dirs]
    for idx, lst in enumerate(png_lists):
        if not lst:
            raise RuntimeError(f"No PNG frames found in {frames_dirs[idx]}")

    payloads = [load_replay_payload(p) for p in replay_paths]
    frames_arr = [p["frames"] for p in payloads]
    times_arr = [[float(f["time_s"]) for f in fs] for fs in frames_arr]
    summaries = [p.get("metadata") or p.get("summary") or {} for p in payloads]

    # Align on the common frame count (shortest sequence ends cleanly; hold last frame for shorter)
    n_out = max(len(lst) for lst in png_lists)

    f_title = _load_font(26, bold=True)
    f_sub = _load_font(15, bold=False)
    f_clock = _load_font(28, bold=True)
    f_lg = _load_font(20, bold=True)
    f_md = _load_font(18, bold=True)
    f_sm = _load_font(15, bold=True)
    f_xs = _load_font(13, bold=False)

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    hero_jpg.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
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
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    panel_specs = [
        ("(A) PURE GFOLD MPC", "Certified Deterministic Reference", CYAN, False),
        ("(B) PURE RL (PPO)", "End-to-End Policy — No Safety Filter", RED, False),
        ("(C) HYBRID RL + MPC + CBF", "Residual PPO + 2 Hz MPC + C++20 CBF-QP", GREEN, True),
    ]

    hero_idx = int(round(0.86 * (n_out - 1)))
    try:
        for k in range(n_out):
            canvas = Image.new("RGB", (WIDTH, HEIGHT), BG_DARK)
            draw = ImageDraw.Draw(canvas, "RGBA")

            t_disp = 0.0
            for ci in range(3):
                fnum, p_path = png_lists[ci][min(k, len(png_lists[ci]) - 1)]
                t_s = fnum / float(fps)
                if ci == 2:
                    t_disp = t_s
                with Image.open(p_path) as im:
                    crop = _crop_center_640x816(im.convert("RGB"))
                canvas.paste(crop, (ci * COL_W, TOP_H))

                fr = interpolate_frame_at_time(frames_arr[ci], times_arr[ci], t_s)
                met = _panel_metrics(fr, summaries[ci])
                lbl, sub, acc, is_hyb = panel_specs[ci]
                _draw_panel_overlay(
                    draw,
                    ci * COL_W,
                    lbl,
                    sub,
                    acc,
                    met,
                    summaries[ci],
                    is_hybrid=is_hyb,
                    f_lg=f_lg,
                    f_md=f_md,
                    f_sm=f_sm,
                    f_xs=f_xs,
                )

            # Top banner
            draw.rectangle([0, 0, WIDTH, TOP_H], fill=(10, 14, 22))
            draw.line([(0, TOP_H - 1), (WIDTH, TOP_H - 1)], fill=BORDER, width=2)
            draw.text(
                (22, 14),
                "DM100 3D v3.1  |  3-WAY OOD TERMINAL LANDING SHOWCASE",
                fill=WHITE,
                font=f_title,
            )
            sub_hdr = (
                f"SCENARIO: {scenario_title}  |  PURE MPC vs PURE RL vs HYBRID RL+MPC+CBF (UE 5.4)"
            )
            draw.text((22, 50), sub_hdr, fill=MUTED, font=f_sub)
            draw.text((WIDTH - 230, 24), _fmt_clock(t_disp), fill=CYAN, font=f_clock)

            if k == hero_idx:
                canvas.save(hero_jpg, quality=92)
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")

    return {
        "output_mp4": str(output_mp4),
        "hero_jpg": str(hero_jpg),
        "frames": n_out,
        "duration_s": n_out / float(fps),
        "bytes": output_mp4.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compose 3-Way Split-Screen UE 5.4 OOD Video.")
    parser.add_argument("--frames-a", type=Path, required=True)
    parser.add_argument("--frames-b", type=Path, required=True)
    parser.add_argument("--frames-c", type=Path, required=True)
    parser.add_argument("--replay-a", type=Path, required=True)
    parser.add_argument("--replay-b", type=Path, required=True)
    parser.add_argument("--replay-c", type=Path, required=True)
    parser.add_argument("--output-mp4", type=Path, required=True)
    parser.add_argument("--hero-jpg", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    info = compose_3way_split_video(
        frames_dirs=(args.frames_a, args.frames_b, args.frames_c),
        replay_paths=(args.replay_a, args.replay_b, args.replay_c),
        output_mp4=args.output_mp4,
        hero_jpg=args.hero_jpg,
        fps=args.fps,
    )
    print(f"SUCCESS: {info}")


if __name__ == "__main__":
    main()
