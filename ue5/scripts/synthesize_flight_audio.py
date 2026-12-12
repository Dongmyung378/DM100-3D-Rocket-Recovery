"""DM100-R v8.0 Physics-Driven Stereo Flight Audio Synthesizer (L19.4).

Synthesizes sample-accurate 48 kHz 16-bit stereo WAV soundtracks directly from a 50 Hz
`dm100_replay_3d` JSON / JSON.GZ trajectory for Unreal Engine 5.4 4K60 cinematic renders:
  - 7 / 3 / 1 Methalox engine cluster broadband rumble + sub-bass thrust roar (35–140 Hz)
    modulated by live throttle, active engine count, and ISA atmospheric density coupling
  - Supersonic Mach 1.0 triple-crack / N-wave sonic boom impulse during ascent & reentry
  - Dynamic pressure (q) aerodynamic wind rush & grid-fin buffet noise
  - Causal cold-gas / hot-gas RCS sharp nitrogen burst pulses in exo-atmospheric flip
  - Touchdown landing-leg crush-core impact thump + ASDS ocean surf bed

Zero external audio libraries required (pure NumPy + standard library `wave`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np


def _load_replay(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def _one_pole_lowpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    """Fast vectorized IIR low-pass filter using FFT domain multiplication."""
    n = x.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    h = 1.0 / np.sqrt(1.0 + (freqs / max(cutoff_hz, 1.0)) ** 4)
    return np.fft.irfft(np.fft.rfft(x) * h, n=n)


def synthesize_flight_wav(
    frames: list[dict[str, Any]],
    out_wav: Path,
    *,
    sample_rate: int = 48_000,
    start_s: float | None = None,
    end_s: float | None = None,
    asds_ocean: bool = False,
    seed: int = 80194,
) -> Path:
    """Render a stereo 16-bit PCM WAV synchronized to replay timestamps."""
    if not frames:
        raise ValueError("Replay frames cannot be empty")
    t_arr = np.asarray([float(f.get("time_s", f.get("t", 0.0))) for f in frames], dtype=np.float64)
    t0 = float(t_arr[0]) if start_s is None else float(start_s)
    t1 = float(t_arr[-1]) if end_s is None else float(end_s)
    dur_s = max(0.25, t1 - t0)
    n_samples = int(round(dur_s * sample_rate))
    t_sig = np.linspace(t0, t1, n_samples, endpoint=False, dtype=np.float64)

    thr_f = np.asarray(
        [float(f.get("throttle", f.get("thr", 0.0))) for f in frames], dtype=np.float64
    )
    eng_f = np.asarray(
        [float(f.get("active_engines", f.get("eng", 0.0))) for f in frames], dtype=np.float64
    )
    mach_f = np.asarray([float(f.get("mach", f.get("m", 0.0))) for f in frames], dtype=np.float64)
    q_f = np.asarray(
        [float(f.get("dynamic_pressure_pa", float(f.get("qd", 0.0)) * 1000.0)) for f in frames],
        dtype=np.float64,
    )
    alt_f = np.asarray(
        [
            float((f.get("base_pos_enu_m") or f.get("pos_enu_m") or f.get("p") or [0, 0, 0])[2])
            for f in frames
        ],
        dtype=np.float64,
    )
    phase_f = [str(f.get("phase", f.get("ph", ""))).lower() for f in frames]

    thr = np.interp(t_sig, t_arr, thr_f)
    eng = np.interp(t_sig, t_arr, eng_f)
    mach = np.interp(t_sig, t_arr, mach_f)
    q_pa = np.interp(t_sig, t_arr, q_f)
    alt_m = np.maximum(0.0, np.interp(t_sig, t_arr, alt_f))

    # Acoustic coupling falls off physically in thin upper atmosphere (still audible onboard)
    atmo_couple = 0.22 + 0.78 * np.exp(-alt_m / 18_000.0)

    rng = np.random.default_rng(int(seed))
    wn_l = rng.standard_normal(n_samples)
    wn_r = rng.standard_normal(n_samples)

    # 1. Methalox engine combustion roar (sub-bass 45-160 Hz + crackle 300-1800 Hz)
    sub_l = _one_pole_lowpass(wn_l, 150.0, sample_rate)
    sub_r = _one_pole_lowpass(wn_r, 150.0, sample_rate)
    mid_l = _one_pole_lowpass(wn_l, 1_400.0, sample_rate) - sub_l * 0.4
    mid_r = _one_pole_lowpass(wn_r, 1_400.0, sample_rate) - sub_r * 0.4
    eng_gain = np.clip(thr, 0.0, 1.0) * (0.45 + 0.55 * np.clip(eng / 7.0, 0.0, 1.0)) * atmo_couple
    # Nonlinear supersonic exhaust crackle harmonics at high throttle
    crackle = np.tanh(2.4 * mid_l) * (0.18 * eng_gain)
    left = (2.6 * sub_l + 0.55 * mid_l) * eng_gain + crackle
    right = (2.6 * sub_r + 0.55 * mid_r) * eng_gain - 0.85 * crackle

    # 2. Aerodynamic q wind rush & transonic buffet
    aero_gain = np.clip(q_pa / 32_000.0, 0.0, 1.0) * 0.45
    aero_l = _one_pole_lowpass(rng.standard_normal(n_samples), 900.0, sample_rate)
    aero_r = _one_pole_lowpass(rng.standard_normal(n_samples), 900.0, sample_rate)
    left += aero_l * aero_gain
    right += aero_r * aero_gain

    # 3. Supersonic Mach 1.0 crossing N-wave sonic boom impulse
    mach_cross = np.where((mach[:-1] - 1.0) * (mach[1:] - 1.0) <= 0.0)[0]
    last_boom = -10.0
    for idx in mach_cross:
        if t_sig[idx] - last_boom < 6.0 or alt_m[idx] > 42_000.0:
            continue
        last_boom = float(t_sig[idx])
        boom_len = min(int(0.28 * sample_rate), n_samples - idx)
        if boom_len > 16:
            tb = np.linspace(0.0, 0.28, boom_len, dtype=np.float64)
            n_wave = (1.0 - 2.0 * tb / 0.28) * np.exp(-tb / 0.11) * 0.52 * atmo_couple[idx]
            left[idx : idx + boom_len] += n_wave
            right[idx : idx + boom_len] += n_wave * 0.96

    # 4. Exo-atmospheric RCS nitrogen pulse hiss during flip phase
    flip_mask = np.zeros(n_samples, dtype=np.float64)
    for k, ph in enumerate(phase_f):
        if ph == "flip":
            t_k = t_arr[k]
            if t0 <= t_k <= t1:
                i0 = max(0, int((t_k - t0) * sample_rate))
                i1 = min(n_samples, i0 + int(0.06 * sample_rate))
                flip_mask[i0:i1] = 1.0
    if np.any(flip_mask > 0.0):
        pulse_env = (np.sin(2.0 * math.pi * 2.5 * t_sig) > 0.35).astype(np.float64) * flip_mask
        rcs_hiss = _one_pole_lowpass(rng.standard_normal(n_samples), 4_500.0, sample_rate) * 0.16
        left += rcs_hiss * pulse_env
        right += rcs_hiss * pulse_env * 0.85

    # 5. Touchdown crush-core structural thump
    td_idx = next((k for k, ph in enumerate(phase_f) if ph == "touchdown_settle"), None)
    if td_idx is not None:
        t_td = float(t_arr[td_idx])
        if t0 <= t_td <= t1:
            s0 = int((t_td - t0) * sample_rate)
            th_len = min(int(0.45 * sample_rate), n_samples - s0)
            if th_len > 16:
                tt = np.linspace(0.0, 0.45, th_len, dtype=np.float64)
                thump = np.sin(2.0 * math.pi * 52.0 * tt) * np.exp(-tt / 0.09) * 0.72
                left[s0 : s0 + th_len] += thump
                right[s0 : s0 + th_len] += thump

    # 6. Optional ASDS ocean surf bed below 200 m AGL
    if asds_ocean:
        sea_bed = _one_pole_lowpass(rng.standard_normal(n_samples), 420.0, sample_rate)
        sea_env = np.clip(1.0 - alt_m / 250.0, 0.0, 1.0) * (0.10 + 0.04 * np.sin(0.55 * t_sig))
        left += sea_bed * sea_env
        right += np.roll(sea_bed, 120) * sea_env

    # Soft broadcast limiter (zero hard digital clipping)
    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 1.0
    if peak > 1e-6:
        stereo = np.tanh(stereo / max(peak, 0.85) * 1.15) * 0.90
    pcm = np.clip(stereo * 32_767.0, -32_768.0, 32_767.0).astype("<i2")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out_wav


def mux_audio_with_video(video_mp4: Path, audio_wav: Path, out_mp4: Path) -> Path:
    """Mux synthesized stereo flight audio onto a rendered 4K60 MP4 via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_mp4),
        "-i",
        str(audio_wav),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    return out_mp4


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Synthesize physics-driven stereo flight audio (L19.4)."
    )
    ap.add_argument("--replay", type=Path, required=True, help="Replay JSON or JSON.GZ path")
    ap.add_argument(
        "--mission",
        type=str,
        default=None,
        help="Optional mission key when reading a multi-mission showcase_bundle.json",
    )
    ap.add_argument("--out-wav", type=Path, required=True)
    ap.add_argument("--start-s", type=float, default=None)
    ap.add_argument("--end-s", type=float, default=None)
    ap.add_argument("--asds", action="store_true")
    ap.add_argument("--mux-video", type=Path, default=None)
    ap.add_argument("--out-mp4", type=Path, default=None)
    args = ap.parse_args(argv)

    data = _load_replay(args.replay)
    if args.mission and isinstance(data.get("replays"), dict):
        frames = list((data["replays"].get(args.mission) or {}).get("frames") or [])
    else:
        frames = list(data.get("frames") or [])
    wav = synthesize_flight_wav(
        frames,
        args.out_wav,
        start_s=args.start_s,
        end_s=args.end_s,
        asds_ocean=args.asds,
    )
    print(f"[AUDIO] Wrote stereo 48 kHz WAV -> {wav}")
    if args.mux_video and args.out_mp4:
        mux_audio_with_video(args.mux_video, wav, args.out_mp4)
        print(f"[AUDIO] Muxed video+audio -> {args.out_mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
