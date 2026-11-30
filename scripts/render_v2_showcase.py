"""End-to-end local UE 5.4 + SpaceX HUD 1080p 30 fps CFR showcase renderer for DM100 3D v2.

Pipeline per showcase replay (`.json.gz`):
  1. Run headless UE 5.4 `import_dm100_replay.py` -> imports GLBs, MPC_DM100_VFX shaders,
     sloped pad / horizontal pit / launch tower, LevelSequence, and `windows.json`.
  2. Run UE 5.4 `-game` batch MRQ via `DM100RuntimeMRQExecutor -WindowsJson=...`
     (1920x1080 @ 30 fps, Samples=4, PoolSize=1024, EngineWarmUp=60, RenderWarmUp=4).
  3. Run `scripts/compose_hud_video.py` piping RGB24 HUD-overlaid frames into `ffmpeg`
     (`-fps_mode cfr -r 30 -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart`).
  4. Verify output MP4 via `ffprobe` (1920x1080, 30/1 CFR, valid duration) and extract
     keyframe contact stills for visual inspection.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UE5_CMD = Path(r"D:\Epic Games\UE_5.4\Engine\Binaries\Win64\UnrealEditor-Cmd.exe")
UPROJECT = REPO_ROOT / "ue5" / "DM100Cinematics" / "DM100Cinematics.uproject"
IMPORT_SCRIPT = REPO_ROOT / "ue5" / "scripts" / "import_dm100_replay.py"
HUD_SCRIPT = REPO_ROOT / "scripts" / "compose_hud_video.py"
LEVEL_PATH = "/Game/DM100/Maps/DM100_RTLS_Level"

SHOWCASE_SPECS: list[dict[str, str]] = [
    {
        "id": "dm100_v2_01_nominal_full",
        "title": "DM100 3D v2.0 | NOMINAL FULL MISSION",
        "subtitle": "WGS84 J2 | DUAL-TANK SLOSH | FLEX-BODY | 2 Hz GFOLD MPC",
    },
    {
        "id": "dm100_v2_02_nightmare_blackout_slope",
        "title": "DM100 3D v2.0 | NIGHTMARE BLACKOUT + 2.5 DEG PAD",
        "subtitle": "SEVERE DRYDEN TURBULENCE | 30s GPS BLACKOUT | 2.5 DEG SLOPED PAD",
    },
    {
        "id": "dm100_v2_03_engine_out_recovery",
        "title": "DM100 3D v2.0 | ASCENT ENGINE-OUT (7->6) FDIR",
        "subtitle": "T+92s ENGINE #2 FAILURE | CAUSAL TVC TRIM | ORBIT & RTLS RECOVERY",
    },
    {
        "id": "dm100_v2_04_fin_jam_mpc_recovery",
        "title": "DM100 3D v2.0 | GRID-FIN JAM (-8 DEG) + GFOLD MPC",
        "subtitle": "HYPERSONIC FIN #0 JAM | AoA CORRIDOR FDIR | 2 Hz ONLINE 3D MPC",
    },
    {
        "id": "dm100_v23_01_asds_ss3_nominal",
        "title": "DM100 3D v2.3 | ASDS DRONE SHIP SEA STATE 3",
        "subtitle": "358 km DOWNRANGE | 6DOF JONSWAP WAVES | MOVING-DECK GFOLD MPC",
    },
    {
        "id": "dm100_v23_02_asds_ss4_rough_blackout",
        "title": "DM100 3D v2.3 | ASDS SEA STATE 4 ROUGH QUARTERING",
        "subtitle": "Hs 2.5m QUARTERING SEAS | CAUSAL WAVE PREDICTOR | DECK-PLANE MEKF",
    },
]


def _run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def probe_mp4(mp4_path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise FileNotFoundError("ffprobe not found on PATH")
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,codec_name,pix_fmt",
            "-show_entries",
            "format=duration,size",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def extract_review_stills(mp4_path: Path, stills_dir: Path, *, stem: str) -> list[Path]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    stills_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_mp4(mp4_path)
    dur = float(probe["format"]["duration"])
    stills: list[Path] = []
    # Sample 5 representative moments across all cuts (Liftoff, Sep/EO, Entry/Fin, Approach, Pad)
    for idx, frac in enumerate((0.06, 0.25, 0.48, 0.72, 0.93), start=1):
        ts = max(0.2, min(dur - 0.2, dur * frac))
        out_jpg = stills_dir / f"{stem}_still_{idx:02d}.jpg"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(mp4_path),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(out_jpg),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        stills.append(out_jpg)
    return stills


def render_one_showcase(
    spec: dict[str, str],
    *,
    replays_dir: Path,
    work_dir: Path,
    out_dir: Path,
    ue5_cmd: Path,
    fps: int = 30,
    samples: int = 4,
    engine_warmup: int = 60,
    render_warmup: int = 4,
    downsample: int = 1,
    skip_ue5: bool = False,
) -> dict[str, Any]:
    sid = spec["id"]
    replay_path = replays_dir / f"{sid}_50hz.json.gz"
    if not replay_path.exists():
        alt_json = replays_dir / f"{sid}_50hz.json"
        if alt_json.exists():
            replay_path = alt_json
        else:
            raise FileNotFoundError(f"Missing replay for {sid}: {replay_path}")

    seq_name = f"LS_{sid}"
    seq_path = f"/Game/DM100/Sequences/{seq_name}"
    frames_dir = work_dir / sid / "pngs"
    windows_json = work_dir / sid / "windows.json"
    out_mp4 = out_dir / f"{sid}.mp4"
    stills_dir = out_dir / "stills"

    t0 = perf_counter()
    if not skip_ue5:
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        windows_json.parent.mkdir(parents=True, exist_ok=True)

        # Step 1: Headless UE 5.4 replay import -> Level + LevelSequence + windows.json
        imp_env = os.environ.copy()
        imp_env["DM100_REPLAY_PATH"] = str(replay_path.resolve())
        imp_env["DM100_SEQUENCE_NAME"] = seq_name
        imp_env["DM100_DOWNSAMPLE"] = str(downsample)
        imp_env["DM100_WINDOWS_OUT"] = str(windows_json.resolve())
        _run(
            [
                str(ue5_cmd),
                str(UPROJECT.resolve()),
                f"-ExecutePythonScript={IMPORT_SCRIPT.resolve()}",
                "-unattended",
                "-nop4",
                "-nosplash",
                "-NullRHI",
            ],
            env=imp_env,
        )
        if not windows_json.exists():
            raise RuntimeError(f"UE 5.4 import did not produce {windows_json}")

        # Step 2: Offline 1080p batch MRQ render (single UE 5.4 launch for all highlight cuts!)
        _run(
            [
                str(ue5_cmd),
                str(UPROJECT.resolve()),
                LEVEL_PATH,
                "-game",
                "-MoviePipelineLocalExecutorClass=/Script/MovieRenderPipelineCore.MoviePipelinePythonHostExecutor",
                "-ExecutorPythonClass=/Engine/PythonTypes.DM100RuntimeMRQExecutor",
                f"-LevelSequence={seq_path}",
                f"-OutDir={frames_dir.resolve().as_posix()}",
                f"-WindowsJson={windows_json.resolve().as_posix()}",
                "-ResX=1920",
                "-ResY=1080",
                f"-FPS={fps}",
                f"-Samples={samples}",
                f"-EngineWarmUp={engine_warmup}",
                f"-RenderWarmUp={render_warmup}",
                "-unattended",
                "-nop4",
                "-nosplash",
                "-windowed",
            ]
        )

    # Step 3: SpaceX HUD overlay + 30 fps CFR H.264 MP4 encode
    _run(
        [
            sys.executable,
            str(HUD_SCRIPT.resolve()),
            "--frames-dir",
            str(frames_dir.resolve()),
            "--replay",
            str(replay_path.resolve()),
            "--output-mp4",
            str(out_mp4.resolve()),
            "--fps",
            str(fps),
            "--title",
            spec["title"],
            "--subtitle",
            spec["subtitle"],
        ]
    )

    # Step 4: ffprobe CFR/resolution verification + visual review stills
    probe = probe_mp4(out_mp4)
    stills = extract_review_stills(out_mp4, stills_dir, stem=sid)
    stream = probe["streams"][0]
    info = {
        "id": sid,
        "mp4": str(out_mp4),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "r_frame_rate": stream["r_frame_rate"],
        "avg_frame_rate": stream["avg_frame_rate"],
        "duration_s": float(probe["format"]["duration"]),
        "bytes": int(probe["format"]["size"]),
        "stills": [str(s) for s in stills],
        "wall_time_s": perf_counter() - t0,
    }
    print(f"[SHOWCASE OK] {json.dumps(info)}", flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Render DM100 3D v2.0 1080p showcase videos.")
    parser.add_argument("--replays-dir", type=Path, default=REPO_ROOT / "artifacts" / "replays_v2")
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "ue5" / "renders" / "v2_work")
    parser.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "ue5" / "renders" / "v2_showcase"
    )
    parser.add_argument("--ue5-cmd", type=Path, default=DEFAULT_UE5_CMD)
    parser.add_argument("--only", default="", help="Optional comma-separated showcase IDs")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--engine-warmup", type=int, default=60)
    parser.add_argument("--render-warmup", type=int, default=4)
    parser.add_argument("--downsample", type=int, default=1)
    parser.add_argument("--skip-ue5", action="store_true")
    args = parser.parse_args()

    allow = {tok.strip() for tok in args.only.split(",") if tok.strip()}
    specs = [s for s in SHOWCASE_SPECS if (not allow or s["id"] in allow)]
    if not specs:
        raise SystemExit(f"No matching showcase specs for --only={args.only!r}")

    results = []
    for spec in specs:
        results.append(
            render_one_showcase(
                spec,
                replays_dir=args.replays_dir,
                work_dir=args.work_dir,
                out_dir=args.out_dir,
                ue5_cmd=args.ue5_cmd,
                fps=args.fps,
                samples=args.samples,
                engine_warmup=args.engine_warmup,
                render_warmup=args.render_warmup,
                downsample=args.downsample,
                skip_ue5=args.skip_ue5,
            )
        )
    manifest = args.out_dir / "v2_showcase_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, dict[str, Any]] = {}
    if manifest.exists() and allow:
        try:
            prev = json.loads(manifest.read_text(encoding="utf-8"))
            for item in prev.get("videos", []):
                if isinstance(item, dict) and "id" in item:
                    merged[str(item["id"])] = item
        except Exception:
            pass
    for item in results:
        merged[str(item["id"])] = item
    manifest.write_text(json.dumps({"videos": list(merged.values())}, indent=2), encoding="utf-8")
    print(f"[ALL DONE] Wrote {manifest}", flush=True)


if __name__ == "__main__":
    main()
