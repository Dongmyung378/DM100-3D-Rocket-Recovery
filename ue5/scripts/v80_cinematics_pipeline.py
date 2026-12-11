"""DM100-R v8.0 Unreal Engine 5.4 Niagara VFX, PBR Ocean & 4K60 Camera Spec (L19.1–L19.3).

Defines:
  1. Five canonical Niagara system descriptors (`L19.1`):
     - `NS_DM100_Exhaust_Plume` (7x Methalox Mach diamonds + ISA altitude expansion)
     - `NS_DM100_RCS_ColdGas` (4x interstage directional nitrogen plumes)
     - `NS_DM100_Reentry_Plasma` (thermal nose/aft ionized glow + SRP bow shock)
     - `NS_DM100_Pad_Steam_Deluge` (LC-01 liftoff water-deluge steam & smoke)
     - `NS_DM100_Ocean_Spray` (Marmac-304 deck wash & Sea State wave spray)
  2. Multi-camera cinematic rig (`L19.2`) adding `Cam_ASDS_Deck` (barge deck upward landing
     cam) and `Cam_Onboard_Interstage` (Falcon 9 fin-down telemetry camera) plus Gerstner
     4K ocean shader parameters synced to v7.0 TMA+Swell (`hs_m`, `tp_s`).
  3. RTX 3060 6 GB VRAM-safe 4K60 Movie Render Queue profile (`L19.3`) using 2x2 high-res
     tiling (`overlap_ratio=0.10`, `r.Streaming.PoolSize=1536`) so 3840x2160@60fps renders
     cleanly without GPU OOM.

Works both offline (generating `ue5/assets/v80_cinematics_manifest.json`) and inside UE 5.4
Python (`UnrealEditor-Cmd.exe -ExecutePythonScript=ue5/scripts/v80_cinematics_pipeline.py`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NiagaraSystemSpec:
    asset_name: str
    content_path: str
    local_space: bool
    spawn_rate_max: float
    driver_mpc_param: str
    description: str


NIAGARA_V80_SPECS: tuple[NiagaraSystemSpec, ...] = (
    NiagaraSystemSpec(
        asset_name="NS_DM100_Exhaust_Plume",
        content_path="/Game/DM100/VFX/NS_DM100_Exhaust_Plume",
        local_space=True,
        spawn_rate_max=2_400.0,
        driver_mpc_param="PlumeExpansionRatio",
        description="7x Methalox Mach-diamond core + ISA pressure altitude vacuum bloom",
    ),
    NiagaraSystemSpec(
        asset_name="NS_DM100_RCS_ColdGas",
        content_path="/Game/DM100/VFX/NS_DM100_RCS_ColdGas",
        local_space=True,
        spawn_rate_max=600.0,
        driver_mpc_param="RcsPodIntensity",
        description="4x interstage causal nitrogen cold/hot-gas attitude puffs",
    ),
    NiagaraSystemSpec(
        asset_name="NS_DM100_Reentry_Plasma",
        content_path="/Game/DM100/VFX/NS_DM100_Reentry_Plasma",
        local_space=True,
        spawn_rate_max=1_200.0,
        driver_mpc_param="ReentryPlasmaHeat",
        description="Hypersonic aft plasma sheath + SRP detached bow shock embers",
    ),
    NiagaraSystemSpec(
        asset_name="NS_DM100_Pad_Steam_Deluge",
        content_path="/Game/DM100/VFX/NS_DM100_Pad_Steam_Deluge",
        local_space=False,
        spawn_rate_max=1_800.0,
        driver_mpc_param="GroundWashIntensity",
        description="LC-01 liftoff water-deluge steam trench and landing exhaust cloud",
    ),
    NiagaraSystemSpec(
        asset_name="NS_DM100_Ocean_Spray",
        content_path="/Game/DM100/VFX/NS_DM100_Ocean_Spray",
        local_space=False,
        spawn_rate_max=1_400.0,
        driver_mpc_param="OceanSprayIntensity",
        description="Marmac-304 wet-deck radial plume spray and Sea State 3-5 bow mist",
    ),
)

RTX3060_4K60_MRQ_PROFILE: dict[str, Any] = {
    "resolution": [3840, 2160],
    "fps": 60,
    "spatial_samples": 4,
    "temporal_samples": 1,
    "high_res_tile_count": 2,
    "high_res_overlap_ratio": 0.10,
    "engine_warmup_frames": 60,
    "render_warmup_frames": 4,
    "cvars": {
        "r.Streaming.PoolSize": 1536.0,
        "r.TranslucencyLightingVolumeDim": 32.0,
        "r.MotionBlurQuality": 0.0,
        "r.ToneMapper.Sharpen": 0.55,
        "r.Shadow.CSM.MaxCascades": 4.0,
        "r.SkyAtmosphere.FastSkyLUT": 1.0,
    },
}

CINEMATIC_CAMERAS_V80: dict[str, dict[str, Any]] = {
    "Cam_LC01_Tower": {
        "focal_length_mm": 35.0,
        "role": "Liftoff clamp release and umbilical swing-arm retraction",
    },
    "Cam_Onboard_Interstage": {
        "focal_length_mm": 18.0,
        "mount_local_cm": [285.0, 95.0, 2335.0],
        "look_local_cm": [35.0, 0.0, -1800.0],
        "role": "SpaceX-style grid-fin downward onboard cam across reentry and landing",
    },
    "Cam_ASDS_Deck": {
        "focal_length_mm": 24.0,
        "mount_barge_local_cm": [3200.0, -1650.0, 240.0],
        "role": "Marmac-304 corner deck camera looking up at Wet-ASDS hoverslam and Octagrabber",
    },
    "Cam_Chase_Belly": {
        "focal_length_mm": 50.0,
        "role": "Velocity-aligned tracking telephoto for Mach 1.5 entry burn and hoverslam",
    },
}


def build_v80_cinematics_manifest(
    *,
    hs_m: float = 2.5,
    tp_s: float = 10.0,
) -> dict[str, Any]:
    """Assemble full UE 5.4 v8.0 Niagara + Ocean + Camera + RTX 3060 4K60 render manifest."""
    return {
        "schema_version": "dm100_ue5_v80_cinematics",
        "ue_version": "5.4",
        "niagara_systems": [asdict(s) for s in NIAGARA_V80_SPECS],
        "ocean_gerstner_params": {
            "significant_wave_height_m": float(hs_m),
            "peak_period_s": float(tp_s),
            "choppiness": 0.68,
            "foam_threshold": 0.52,
            "pbr_roughness": 0.08,
        },
        "cameras": CINEMATIC_CAMERAS_V80,
        "rtx3060_4k60_mrq": RTX3060_4K60_MRQ_PROFILE,
    }


def write_manifest(out_path: Path) -> Path:
    data = build_v80_cinematics_manifest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out_path


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    out_path = write_manifest(repo_root / "ue5" / "assets" / "v80_cinematics_manifest.json")
    print(f"[UE5 v8.0] Wrote cinematics manifest -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
