"""Unreal Engine 5.4 Python Importer: 50 Hz `dm100_replay_3d_v1/v2` -> LWC Level & Level Sequence.

Supports both `.json` and transparent `.json.gz` replays (`dm100_replay_3d_v1` & `v2`).
Run headless via UnrealEditor-Cmd.exe:
  $env:DM100_REPLAY_PATH="artifacts/replays_v2/dm100_v2_01_nominal_full_50hz.json.gz"
  UnrealEditor-Cmd.exe ue5/DM100Cinematics/DM100Cinematics.uproject ^
      -ExecutePythonScript="ue5/scripts/import_dm100_replay.py" ^
      -unattended -nop4 -nosplash -NullRHI

DM100 3D v2 CDR Rev 3.1 §5.2 Features:
  1. 100% Python procedural `MPC_DM100_VFX` + `MovieSceneMaterialParameterCollectionTrack` +
     Mach-diamond / Fresnel / altitude-expansion (1.0x -> 4.2x) additive volumetric shaders.
  2. Hybrid Niagara pipeline: whenever `Content/DM100/VFX/NS_DM100_*.uasset` systems exist,
     attaches `MovieSceneNiagaraSystemTrack` strictly to the child `NiagaraComponent` possessable
     with cut-split `SpawnSection` clamped to `max(0.0, win["start_s"] - 2.5)`, `bLocalSpace`
     vehicle systems, and flat-launch vs sloped-pad ground systems.
  3. Physical-visual 1:1 sloped pad & surround geometry:
     - `DM100_Ground_Surround`: horizontal fixed `z=0.0 m` with `r=15.5 m, z=-2.5 m` central pit.
     - `DM100_LandingPad` (`movable=True`, `r=15.0 m`, `-2.5 m` skirt): stepped Sequencer rotation
       switching from flat `(0,0,0)` during ascent (`t < t_sep`) to `pad_quat_wxyz` (`t >= t_sep`).
     - `DM100_LaunchTower` at `r = 17.5 m >= 16.5 m` with retracting `DM100_UmbilicalArm`.
  4. 7 individual plumes (`compute_plume_scales_v2`) with exact local nozzle-pivot TVC gimbal
     (`compute_nozzle_gimbal_pose_ue5`), 4 directional RCS pods (`compute_rcs_pod_scales`),
     and `MovieSceneVisibilityTrack` hiding cold `DM100_Reentry_Glow`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

# Ensure sibling pure-Python math helper is importable inside UE 5.4 embedded Python
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from ue5_transform_math import (  # noqa: E402
    compute_altitude_plume_expansion,
    compute_highlight_windows,
    compute_nozzle_gimbal_pose_ue5,
    compute_plume_scales_v2,
    compute_rcs_pod_scales,
    enu_pos_to_ue5_cm,
    enu_quat_wxyz_to_ue5_xyzw,
    load_replay_dict,
    resolve_booster_base_pos_enu,
    ue5_quat_xyzw_to_rotator_deg,
    unwrap_euler_deg,
)

try:
    import unreal
except ImportError as exc:  # pragma: no cover - only executed inside UE 5.4 Python
    raise SystemExit(
        "This script must be executed inside Unreal Engine 5.4 Python "
        "(UnrealEditor-Cmd.exe -ExecutePythonScript=...)."
    ) from exc


LEVEL_PATH = "/Game/DM100/Maps/DM100_RTLS_Level"
MESH_DEST = "/Game/DM100/Meshes"
MAT_DEST = "/Game/DM100/Materials"
VFX_DEST = "/Game/DM100/VFX"
SEQ_DEST = "/Game/DM100/Sequences"

# 7 Methalox nozzle local XY positions in UE5 cm (matches generate_rocket_glb.py, r = 92 cm)
NOZZLE_POS_CM: list[tuple[float, float, float]] = [(0.0, 0.0, -25.0)] + [
    (
        92.0 * math.cos(math.radians(60.0 * k)),
        -92.0 * math.sin(math.radians(60.0 * k)),
        -25.0,
    )
    for k in range(6)
]

# 4 Grid-fin mounts at z = 22.4 m, r = 1.55 m (ENU +X, -X, +Y, -Y -> UE5 +X, -X, -Y, +Y)
FIN_MOUNTS_CM: list[tuple[tuple[float, float, float], float]] = [
    ((155.0, 0.0, 2240.0), 0.0),
    ((-155.0, 0.0, 2240.0), 180.0),
    ((0.0, -155.0, 2240.0), -90.0),
    ((0.0, 155.0, 2240.0), 90.0),
]

# 4 Landing-leg mounts at z = 1.2 m, r = 1.55 m (ENU +X, -X, +Y, -Y -> UE5 +X, -X, -Y, +Y)
LEG_MOUNTS_CM: list[tuple[tuple[float, float, float], float]] = [
    ((155.0, 0.0, 120.0), 0.0),
    ((-155.0, 0.0, 120.0), 180.0),
    ((0.0, -155.0, 120.0), -90.0),
    ((0.0, 155.0, 120.0), 90.0),
]

# Launch tower placed at r = 17.5 m >= 16.5 m outside finite r = 15.0 m pad & r = 15.5 m pit
LAUNCH_TOWER_LOC_CM: tuple[float, float, float] = (-1750.0, 0.0, 0.0)
UMBILICAL_REL_LOC_CM: tuple[float, float, float] = (180.0, 0.0, 2340.0)


def _log(msg: str) -> None:
    unreal.log(f"[DM100-UE5] {msg}")


def _import_glb_meshes(meshes_dir: Path, *, force_reimport: bool = False) -> dict[str, list[Any]]:
    """Import procedural GLB meshes into per-asset subfolders and return all StaticMesh parts."""
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    mesh_names = [
        "dm100_booster_hull",
        "dm100_upper_stage",
        "dm100_grid_fin",
        "dm100_landing_leg",
        "dm100_landing_pad",
        "dm100_ground_surround",
        "dm100_launch_tower",
        "dm100_umbilical_arm",
        "dm100_asds_barge",
        "dm100_ocean_surface",
    ]
    optional_meshes = {"dm100_asds_barge", "dm100_ocean_surface"}
    tasks = []
    for name in mesh_names:
        sub_dir = f"{MESH_DEST}/{name}"
        existing = (
            [
                p
                for p in unreal.EditorAssetLibrary.list_assets(sub_dir, recursive=True)
                if isinstance(unreal.EditorAssetLibrary.load_asset(p), unreal.StaticMesh)
            ]
            if unreal.EditorAssetLibrary.does_directory_exist(sub_dir)
            else []
        )
        if existing and not force_reimport:
            _log(f"Reusing {len(existing)} already-imported StaticMesh parts in {sub_dir}")
            continue
        src = meshes_dir / f"{name}.glb"
        if not src.exists():
            if name in optional_meshes:
                _log(f"Optional mesh {src} not found; skipping.")
                continue
            raise FileNotFoundError(
                f"Missing mesh {src}. Run `python ue5/scripts/generate_rocket_glb.py` first."
            )
        task = unreal.AssetImportTask()
        task.filename = str(src)
        task.destination_path = sub_dir
        task.destination_name = name
        task.replace_existing = True
        task.automated = True
        task.save = True
        tasks.append(task)

    if tasks:
        asset_tools.import_asset_tasks(tasks)

    loaded: dict[str, list[Any]] = {}
    for name in mesh_names:
        sub_dir = f"{MESH_DEST}/{name}"
        part_meshes: list[Any] = []
        for asset_path in sorted(unreal.EditorAssetLibrary.list_assets(sub_dir, recursive=True)):
            obj = unreal.EditorAssetLibrary.load_asset(asset_path)
            if isinstance(obj, unreal.StaticMesh):
                part_meshes.append(obj)
        if not part_meshes:
            _log(f"WARNING: No StaticMesh parts found under {sub_dir}; falling back to Cylinder")
            part_meshes = [
                unreal.EditorAssetLibrary.load_asset("/Engine/BasicShapes/Cylinder.Cylinder")
            ]
        loaded[name] = part_meshes
        _log(f"Loaded '{name}': {len(part_meshes)} StaticMesh parts from {sub_dir}")
    return loaded


def _get_or_create_vfx_mpc() -> Any | None:
    """Load or create 100% procedural `MPC_DM100_VFX` MaterialParameterCollection (CDR §5.2 #1)."""
    mpc_name = "MPC_DM100_VFX"
    full_path = f"{MAT_DEST}/{mpc_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(full_path):
        existing = unreal.EditorAssetLibrary.load_asset(full_path)
        if existing is not None:
            _log(f"Reusing existing MPC asset: {full_path}")
            return existing

    try:
        asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
        mpc = asset_tools.create_asset(
            mpc_name,
            MAT_DEST,
            unreal.MaterialParameterCollection,
            unreal.MaterialParameterCollectionFactoryNew(),
        )
        scalar_defs = (
            ("PlumeIntensity", 1.0),
            ("AltitudeExpansion", 1.0),
            ("ReentryHeatIntensity", 0.0),
            ("LaunchSteamIntensity", 0.0),
            ("GroundDustIntensity", 0.0),
        )
        params = []
        for pname, dval in scalar_defs:
            sp = unreal.CollectionScalarParameter()
            sp.set_editor_property("parameter_name", pname)
            sp.set_editor_property("default_value", float(dval))
            params.append(sp)
        mpc.set_editor_property("scalar_parameters", params)
        unreal.EditorAssetLibrary.save_asset(full_path)
        _log(f"Created procedural MPC asset: {full_path}")
        return mpc
    except Exception as exc:
        _log(f"WARNING: Could not create MPC_DM100_VFX ({exc}); falling back to static shaders")
        return None


def _create_volumetric_plume_material(
    mat_name: str,
    core_rgb: tuple[float, float, float],
    edge_rgb: tuple[float, float, float],
    *,
    mach_freq: float = 18.0,
    mpc_asset: Any | None = None,
    mpc_param_name: str | None = None,
) -> Any:
    """Load or create translucent additive Mach-diamond + Fresnel volumetric plume shader."""
    full_path = f"{MAT_DEST}/{mat_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(full_path):
        existing = unreal.EditorAssetLibrary.load_asset(full_path)
        if existing is not None:
            return existing

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    mat = asset_tools.create_asset(mat_name, MAT_DEST, unreal.Material, unreal.MaterialFactoryNew())
    mel = unreal.MaterialEditingLibrary

    with contextlib.suppress(Exception):
        mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_ADDITIVE)
        mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
        mat.set_editor_property("two_sided", True)

    # Fresnel edge-softened volumetric core: 1 - Fresnel -> hot white-blue core, soft cyan halo
    fresnel = mel.create_material_expression(mat, unreal.MaterialExpressionFresnel, -820, -180)
    with contextlib.suppress(Exception):
        fresnel.set_editor_property("exponent", 2.0)
        fresnel.set_editor_property("base_reflect_fraction", 0.04)
    one_minus = mel.create_material_expression(mat, unreal.MaterialExpressionOneMinus, -600, -180)
    mel.connect_material_expressions(fresnel, "", one_minus, "")

    # Lerp between outer halo color and hot Methalox core color
    c_edge = mel.create_material_expression(
        mat, unreal.MaterialExpressionConstant3Vector, -600, -40
    )
    c_edge.constant = unreal.LinearColor(edge_rgb[0], edge_rgb[1], edge_rgb[2], 1.0)
    c_core = mel.create_material_expression(
        mat, unreal.MaterialExpressionConstant3Vector, -600, 120
    )
    c_core.constant = unreal.LinearColor(core_rgb[0], core_rgb[1], core_rgb[2], 1.0)
    lerp = mel.create_material_expression(
        mat, unreal.MaterialExpressionLinearInterpolate, -380, -40
    )
    mel.connect_material_expressions(c_edge, "", lerp, "A")
    mel.connect_material_expressions(c_core, "", lerp, "B")
    mel.connect_material_expressions(one_minus, "", lerp, "Alpha")

    # Mach-diamond axial standing shockwave modulation via Sine(V * mach_freq)
    em_node: Any = lerp
    if mach_freq > 0.0:
        try:
            uv = mel.create_material_expression(
                mat, unreal.MaterialExpressionTextureCoordinate, -920, 280
            )
            mask_v = mel.create_material_expression(
                mat, unreal.MaterialExpressionComponentMask, -740, 280
            )
            mask_v.set_editor_property("r", False)
            mask_v.set_editor_property("g", True)
            mel.connect_material_expressions(uv, "", mask_v, "")

            c_freq = mel.create_material_expression(
                mat, unreal.MaterialExpressionConstant, -740, 400
            )
            c_freq.r = float(mach_freq)
            mul_uv = mel.create_material_expression(
                mat, unreal.MaterialExpressionMultiply, -560, 280
            )
            mel.connect_material_expressions(mask_v, "", mul_uv, "A")
            mel.connect_material_expressions(c_freq, "", mul_uv, "B")

            sine = mel.create_material_expression(mat, unreal.MaterialExpressionSine, -400, 280)
            mel.connect_material_expressions(mul_uv, "", sine, "")

            c_amp = mel.create_material_expression(
                mat, unreal.MaterialExpressionConstant, -400, 400
            )
            c_amp.r = 0.28
            mul_amp = mel.create_material_expression(
                mat, unreal.MaterialExpressionMultiply, -260, 280
            )
            mel.connect_material_expressions(sine, "", mul_amp, "A")
            mel.connect_material_expressions(c_amp, "", mul_amp, "B")

            c_bias = mel.create_material_expression(
                mat, unreal.MaterialExpressionConstant, -260, 400
            )
            c_bias.r = 0.85
            add_mach = mel.create_material_expression(mat, unreal.MaterialExpressionAdd, -140, 240)
            mel.connect_material_expressions(mul_amp, "", add_mach, "A")
            mel.connect_material_expressions(c_bias, "", add_mach, "B")

            mul_em = mel.create_material_expression(
                mat, unreal.MaterialExpressionMultiply, -180, -20
            )
            mel.connect_material_expressions(lerp, "", mul_em, "A")
            mel.connect_material_expressions(add_mach, "", mul_em, "B")
            em_node = mul_em
        except Exception as exc:
            _log(f"NOTE: Simplified plume shader for {mat_name} ({exc})")

    # Soft Fresnel core intensity multiplier
    mul_fres = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -60, -80)
    mel.connect_material_expressions(em_node, "", mul_fres, "A")
    mel.connect_material_expressions(one_minus, "", mul_fres, "B")
    final_em: Any = mul_fres

    # Optional MPC scalar modulation
    if mpc_asset is not None and mpc_param_name:
        try:
            cp = mel.create_material_expression(
                mat, unreal.MaterialExpressionCollectionParameter, -220, -260
            )
            cp.set_editor_property("collection", mpc_asset)
            cp.set_editor_property("parameter_name", mpc_param_name)
            mul_mpc = mel.create_material_expression(
                mat, unreal.MaterialExpressionMultiply, 40, -120
            )
            mel.connect_material_expressions(mul_fres, "", mul_mpc, "A")
            mel.connect_material_expressions(cp, "", mul_mpc, "B")
            final_em = mul_mpc
        except Exception as exc:
            _log(f"NOTE: Skipping MPC bind on {mat_name} ({exc})")

    mel.connect_material_property(final_em, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    mel.connect_material_property(one_minus, "", unreal.MaterialProperty.MP_OPACITY)
    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_asset(full_path)
    return mat


def _make_rotator(pitch: float, yaw: float, roll: float) -> Any:
    """Construct UE 5.4 Rotator with explicit kwargs (UE Python order is roll, pitch, yaw)."""
    return unreal.Rotator(roll=float(roll), pitch=float(pitch), yaw=float(yaw))


def _spawn_mesh_actor(
    actor_sub: Any,
    label: str,
    mesh: Any,
    loc_cm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    material: Any | None = None,
    movable: bool = True,
    cast_shadows: bool = True,
) -> Any:
    actor = actor_sub.spawn_actor_from_class(
        unreal.StaticMeshActor,
        unreal.Vector(*loc_cm),
        _make_rotator(rot_deg[0], rot_deg[1], rot_deg[2]),
    )
    actor.set_actor_label(label)
    smc = actor.static_mesh_component
    smc.set_mobility(
        unreal.ComponentMobility.MOVABLE if movable else unreal.ComponentMobility.STATIC
    )
    smc.set_static_mesh(mesh)
    if material is not None:
        smc.set_material(0, material)
    smc.set_cast_shadow(bool(cast_shadows))
    actor.set_actor_scale3d(unreal.Vector(*scale))
    return actor


def _get_transform_channels(section: Any) -> dict[str, Any]:
    """Return mapping of channel short-name -> MovieSceneScriptingDoubleChannel."""
    channels = section.get_all_channels()
    by_name: dict[str, Any] = {}
    ordered_names = [
        "Location.X",
        "Location.Y",
        "Location.Z",
        "Rotation.X",
        "Rotation.Y",
        "Rotation.Z",
        "Scale.X",
        "Scale.Y",
        "Scale.Z",
    ]
    for idx, ch in enumerate(channels):
        cname = str(ch.get_name())
        matched = False
        for key in ordered_names:
            if key in cname:
                by_name[key] = ch
                matched = True
                break
        if not matched and idx < len(ordered_names):
            by_name[ordered_names[idx]] = ch
    return by_name


def _spawn_assembly_actor(
    actor_sub: Any,
    label: str,
    part_meshes: list[Any],
    loc_cm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    movable: bool = True,
) -> Any:
    """Spawn a multi-part GLB assembly preserving every sub-part's PBR material and pivot."""
    root = _spawn_mesh_actor(
        actor_sub,
        label,
        part_meshes[0],
        loc_cm=loc_cm,
        rot_deg=rot_deg,
        movable=movable,
    )
    for idx, pm in enumerate(part_meshes[1:], start=1):
        child = _spawn_mesh_actor(
            actor_sub,
            f"{label}_part_{idx:02d}",
            pm,
            loc_cm=(0.0, 0.0, 0.0),
            rot_deg=(0.0, 0.0, 0.0),
            movable=movable,
        )
        child.attach_to_actor(
            root,
            "",
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            False,
        )
    return root


def _add_transform_section(
    seq: Any,
    actor: Any,
    end_frame: int,
    *,
    use_quat: bool = True,
    init_loc: tuple[float, float, float] | None = None,
    init_rot_pyr: tuple[float, float, float] | None = None,
    init_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[Any, dict[str, Any]]:
    binding = seq.add_possessable(actor)
    track = binding.add_track(unreal.MovieScene3DTransformTrack)
    section = track.add_section()
    section.set_range(0, end_frame)
    if use_quat and hasattr(section, "set_use_quaternion_interpolation"):
        section.set_use_quaternion_interpolation(True)
    elif use_quat and hasattr(section, "set_editor_property"):
        with contextlib.suppress(Exception):
            section.set_editor_property("use_quaternion_interpolation", True)
    channels = _get_transform_channels(section)

    if init_loc is None:
        rc = actor.root_component
        rel_l = rc.get_editor_property("relative_location")
        init_loc = (float(rel_l.x), float(rel_l.y), float(rel_l.z))
    if init_rot_pyr is None:
        rc = actor.root_component
        rel_r = rc.get_editor_property("relative_rotation")
        init_rot_pyr = (float(rel_r.pitch), float(rel_r.yaw), float(rel_r.roll))
    defaults = {
        "Location.X": init_loc[0],
        "Location.Y": init_loc[1],
        "Location.Z": init_loc[2],
        # Sequencer Rotation channels: X=Roll, Y=Pitch, Z=Yaw
        "Rotation.X": init_rot_pyr[2],
        "Rotation.Y": init_rot_pyr[0],
        "Rotation.Z": init_rot_pyr[1],
        "Scale.X": init_scale[0],
        "Scale.Y": init_scale[1],
        "Scale.Z": init_scale[2],
    }
    for key, val in defaults.items():
        if key in channels:
            channels[key].set_default(float(val))
    return binding, channels


def _key_vec3(
    channels: dict[str, Any],
    prefix: str,
    frame_num: Any,
    xyz: tuple[float, float, float],
    *,
    constant: bool = False,
) -> None:
    for axis, val in zip(("X", "Y", "Z"), xyz, strict=True):
        key = channels[f"{prefix}.{axis}"].add_key(frame_num, float(val))
        if constant and hasattr(key, "set_interpolation_mode"):
            with contextlib.suppress(Exception):
                key.set_interpolation_mode(unreal.RichCurveInterpMode.RCIM_CONSTANT)


def _bind_hybrid_niagara_actor(
    *,
    actor_sub: Any,
    seq: Any,
    asset_name: str,
    label: str,
    loc_cm: tuple[float, float, float],
    rot_pyr: tuple[float, float, float],
    parent_actor: Any | None,
    windows: list[dict[str, Any]],
    fps: int,
    end_frame: int,
) -> dict[str, Any] | None:
    """Spawn & wire a CDR §5.2 hybrid Niagara actor when `/Game/DM100/VFX/<asset_name>` exists.

    CRITICAL UE 5.4 C++ rule (`MovieSceneNiagaraSystemTrackTemplate.cpp:129`):
      - `MovieSceneNiagaraSystemTrack` MUST be added on the child `NiagaraComponent` possessable
        (`seq.add_possessable(actor.niagara_component)`), NEVER on the `NiagaraActor` itself!
      - Cut-split `SpawnSection` starts at `max(0.0, win["start_s"] - 2.5)` to avoid negative
        timestamps on `01_liftoff` while guaranteeing deterministic pre-roll.
    """
    asset_path = f"{VFX_DEST}/{asset_name}"
    if not unreal.EditorAssetLibrary.does_asset_exist(asset_path):
        return None
    ns_asset = unreal.EditorAssetLibrary.load_asset(asset_path)
    if ns_asset is None:
        return None

    try:
        n_actor = actor_sub.spawn_actor_from_class(
            unreal.NiagaraActor,
            unreal.Vector(*loc_cm),
            _make_rotator(rot_pyr[0], rot_pyr[1], rot_pyr[2]),
        )
        n_actor.set_actor_label(label)
        nc = n_actor.niagara_component
        nc.set_asset(ns_asset)
        nc.set_cast_shadow(False)
        if hasattr(nc, "set_max_sim_time"):
            nc.set_max_sim_time(0.0)
        if parent_actor is not None:
            n_actor.attach_to_actor(
                parent_actor,
                "",
                unreal.AttachmentRule.KEEP_RELATIVE,
                unreal.AttachmentRule.KEEP_RELATIVE,
                unreal.AttachmentRule.KEEP_RELATIVE,
                False,
            )

        # Transform track on NiagaraActor drives `Engine.Owner.Scale` inside Niagara graphs
        _, ch_xform = _add_transform_section(
            seq, n_actor, end_frame, use_quat=False, init_scale=(0.001, 0.001, 0.001)
        )

        # System activation track STRICTLY on child NiagaraComponent possessable
        b_nc = seq.add_possessable(nc)
        ns_track = b_nc.add_track(unreal.MovieSceneNiagaraSystemTrack)
        for win in windows:
            t_start = max(0.0, float(win["start_s"]) - 2.5)
            t_end = float(win["end_s"]) + 0.5
            sec = ns_track.add_section()
            sec.set_range(int(round(t_start * fps)), min(end_frame, int(round(t_end * fps))))
            with contextlib.suppress(Exception):
                sec.set_editor_property("age_update_mode", unreal.NiagaraAgeUpdateMode.DESIRED_AGE)
        _log(f"Bound hybrid Niagara system '{asset_name}' on child NiagaraComponent ({label})")
        return ch_xform
    except Exception as exc:
        _log(f"WARNING: Hybrid Niagara bind failed for {asset_name} ({exc}); using procedural mesh")
        return None


def _look_at_rotator_deg(
    cam_pos_cm: tuple[float, float, float],
    target_pos_cm: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Compute UE5 (Pitch, Yaw, Roll) degrees so +X camera forward looks at `target_pos_cm`."""
    dx = target_pos_cm[0] - cam_pos_cm[0]
    dy = target_pos_cm[1] - cam_pos_cm[1]
    dz = target_pos_cm[2] - cam_pos_cm[2]
    horiz = math.hypot(dx, dy)
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = math.degrees(math.atan2(dz, max(horiz, 1e-3)))
    return (pitch, yaw, 0.0)


def build_dm100_ue5_scene_and_sequence(
    replay_path: Path,
    meshes_dir: Path,
    *,
    sequence_name: str | None = None,
    downsample: int = 1,
    windows_out_path: Path | None = None,
) -> dict[str, Any]:
    """Import DM100 50 Hz 3D v1/v2 replay into UE 5.4 Level + LevelSequence."""
    _log(f"Loading 50 Hz 3D replay: {replay_path}")
    payload = load_replay_dict(replay_path)
    metadata: dict[str, Any] = dict(payload.get("metadata") or {})
    all_frames: list[dict[str, Any]] = payload["frames"]
    windows = compute_highlight_windows(all_frames, metadata=metadata)
    step_n = max(1, int(downsample))

    # Key full resolution inside every highlight window (+4.5 s pre-roll / +1.5 s tail)
    # and 1 Hz anchor frames outside windows -> 10x fewer Sequencer keys, 100x faster import!
    def _in_any_window(t_val: float) -> bool:
        return any(
            (float(w["start_s"]) - 4.5) <= t_val <= (float(w["end_s"]) + 1.5) for w in windows
        )

    frames: list[dict[str, Any]] = []
    for i_f, f_raw in enumerate(all_frames):
        t_val = float(f_raw["time_s"])
        if i_f == 0 or i_f == len(all_frames) - 1:
            frames.append(f_raw)
        elif _in_any_window(t_val):
            if i_f % step_n == 0:
                frames.append(f_raw)
        elif i_f % 50 == 0:
            frames.append(f_raw)

    fps = 50
    end_frame = int(round(float(frames[-1]["time_s"]) * fps)) + 10
    stem = replay_path.name
    for suf in (".json.gz", ".json"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
    seq_name = sequence_name or f"LS_{stem}"

    pad_slope_deg = float(metadata.get("pad_slope_deg") or 0.0)
    pad_quat_wxyz = metadata.get("pad_quat_wxyz") or [1.0, 0.0, 0.0, 0.0]
    pad_rot_pyr = ue5_quat_xyzw_to_rotator_deg(enu_quat_wxyz_to_ue5_xyzw(pad_quat_wxyz))
    _log(
        f"Replay '{replay_path.name}' (schema={payload.get('schema_version')}, "
        f"pad_slope={pad_slope_deg:.2f} deg): {len(all_frames)} raw frames, "
        f"keying {len(frames)} window-dense samples (0..{frames[-1]['time_s']:.2f} s, "
        f"{len(windows)} cuts)"
    )

    # 1. Create fresh LWC Level FIRST so zero loaded actors lock meshes/materials
    level_sub = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for old_actor in list(actor_sub.get_all_level_actors()):
        actor_sub.destroy_actor(old_actor)
    if unreal.EditorAssetLibrary.does_asset_exist(LEVEL_PATH):
        unreal.EditorAssetLibrary.delete_asset(LEVEL_PATH)
    level_sub.new_level(LEVEL_PATH)
    for old_actor in list(actor_sub.get_all_level_actors()):
        actor_sub.destroy_actor(old_actor)

    # 2. Import/load all 8 GLB meshes & 100% Python procedural MPC + volumetric VFX shaders
    force_reimp = os.environ.get("DM100_REIMPORT_MESHES", "0") == "1"
    meshes = _import_glb_meshes(meshes_dir, force_reimport=force_reimp)
    engine_cone = unreal.EditorAssetLibrary.load_asset("/Engine/BasicShapes/Cone.Cone")
    engine_sphere = unreal.EditorAssetLibrary.load_asset("/Engine/BasicShapes/Sphere.Sphere")
    engine_cyl = unreal.EditorAssetLibrary.load_asset("/Engine/BasicShapes/Cylinder.Cylinder")

    mpc_vfx = _get_or_create_vfx_mpc()
    mat_plume = _create_volumetric_plume_material(
        "M_DM100_Plume_Methalox_V2",
        core_rgb=(45.0, 58.0, 95.0),
        edge_rgb=(8.0, 22.0, 88.0),
        mach_freq=18.0,
        mpc_asset=mpc_vfx,
        mpc_param_name="PlumeIntensity",
    )
    mat_vac_plume = _create_volumetric_plume_material(
        "M_DM100_Plume_Vacuum_V2",
        core_rgb=(28.0, 38.0, 82.0),
        edge_rgb=(6.0, 14.0, 62.0),
        mach_freq=10.0,
    )
    mat_rcs = _create_volumetric_plume_material(
        "M_DM100_RCS_Puff_V2",
        core_rgb=(12.0, 15.0, 20.0),
        edge_rgb=(3.5, 5.0, 8.0),
        mach_freq=0.0,
    )
    mat_heat = _create_volumetric_plume_material(
        "M_DM100_Reentry_Glow_V2",
        core_rgb=(42.0, 14.0, 3.0),
        edge_rgb=(24.0, 4.5, 0.8),
        mach_freq=0.0,
        mpc_asset=mpc_vfx,
        mpc_param_name="ReentryHeatIntensity",
    )
    mat_steam = _create_volumetric_plume_material(
        "M_DM100_Launch_Steam_V2",
        core_rgb=(4.5, 4.8, 5.2),
        edge_rgb=(2.2, 2.5, 3.0),
        mach_freq=0.0,
        mpc_asset=mpc_vfx,
        mpc_param_name="LaunchSteamIntensity",
    )
    mat_dust = _create_volumetric_plume_material(
        "M_DM100_Pad_Dust_V2",
        core_rgb=(5.8, 4.2, 2.6),
        edge_rgb=(2.8, 2.0, 1.2),
        mach_freq=0.0,
        mpc_asset=mpc_vfx,
        mpc_param_name="GroundDustIntensity",
    )

    # Atmospheric & planetary lighting (sun over camera shoulder for bright sunlit fuselage)
    sun = actor_sub.spawn_actor_from_class(
        unreal.DirectionalLight, unreal.Vector(0.0, 0.0, 5000.0), _make_rotator(-32.0, -142.0, 0.0)
    )
    sun.set_actor_label("DM100_SunLight")
    sun_comp = sun.light_component
    sun_comp.set_intensity(6.5)
    if hasattr(sun_comp, "set_atmosphere_sun_light"):
        sun_comp.set_atmosphere_sun_light(True)

    sky_atmo = actor_sub.spawn_actor_from_class(
        unreal.SkyAtmosphere, unreal.Vector(0.0, 0.0, 0.0), _make_rotator(0.0, 0.0, 0.0)
    )
    sky_atmo.set_actor_label("DM100_SkyAtmosphere")

    sky_light = actor_sub.spawn_actor_from_class(
        unreal.SkyLight, unreal.Vector(0.0, 0.0, 3000.0), _make_rotator(0.0, 0.0, 0.0)
    )
    sky_light.set_actor_label("DM100_SkyLight")
    sky_light.light_component.set_editor_property("real_time_capture", True)
    sky_light.light_component.set_intensity(1.35)

    fog = actor_sub.spawn_actor_from_class(
        unreal.ExponentialHeightFog, unreal.Vector(0.0, 0.0, 0.0), _make_rotator(0.0, 0.0, 0.0)
    )
    fog.set_actor_label("DM100_HeightFog")
    fog.component.set_fog_density(0.0018)

    ppv = actor_sub.spawn_actor_from_class(
        unreal.PostProcessVolume, unreal.Vector(0.0, 0.0, 0.0), _make_rotator(0.0, 0.0, 0.0)
    )
    ppv.set_actor_label("DM100_PostProcess")
    ppv.set_editor_property("unbound", True)
    pps = ppv.get_editor_property("settings")
    pps.set_editor_property("override_auto_exposure_bias", True)
    pps.set_editor_property("auto_exposure_bias", -0.85)
    pps.set_editor_property("override_bloom_intensity", True)
    pps.set_editor_property("bloom_intensity", 0.75)
    ppv.set_editor_property("settings", pps)

    # CDR §5.2 #3: Horizontal fixed z=0 surround with central r=15.5 m, z=-2.5 m pit (NEVER tilted!)
    _spawn_assembly_actor(
        actor_sub,
        "DM100_Ground_Surround",
        meshes["dm100_ground_surround"],
        loc_cm=(0.0, 0.0, 0.0),
        movable=False,
    )
    # Movable finite r=15.0 m landing pad (flat during ascent, stepped to pad_quat_wxyz after sep)
    landing_pad = _spawn_assembly_actor(
        actor_sub,
        "DM100_LandingPad",
        meshes["dm100_landing_pad"],
        loc_cm=(0.0, 0.0, 0.0),
        movable=True,
    )
    # Launch tower outside r=15 m pad at r=17.5 m >= 16.5 m with retracting umbilical arm
    launch_tower = _spawn_assembly_actor(
        actor_sub,
        "DM100_LaunchTower",
        meshes["dm100_launch_tower"],
        loc_cm=LAUNCH_TOWER_LOC_CM,
        movable=False,
    )
    umbilical_arm = _spawn_assembly_actor(
        actor_sub,
        "DM100_UmbilicalArm",
        meshes["dm100_umbilical_arm"],
        loc_cm=UMBILICAL_REL_LOC_CM,
        rot_deg=(0.0, 0.0, 0.0),
        movable=True,
    )
    umbilical_arm.attach_to_actor(
        launch_tower,
        "",
        unreal.AttachmentRule.KEEP_RELATIVE,
        unreal.AttachmentRule.KEEP_RELATIVE,
        unreal.AttachmentRule.KEEP_RELATIVE,
        False,
    )

    # v2.3.0 ASDS ocean surface & 6DOF moving drone ship (when deck_pos_enu_m is present)
    first_deck_enu = next(
        (f["deck_pos_enu_m"] for f in all_frames if f.get("deck_pos_enu_m") is not None),
        None,
    )
    is_asds_replay = first_deck_enu is not None and bool(meshes.get("dm100_asds_barge"))
    asds_barge = None
    asds_anchor_cm = (0.0, 0.0, 0.0)
    if is_asds_replay:
        assert first_deck_enu is not None
        asds_anchor_cm = enu_pos_to_ue5_cm((first_deck_enu[0], first_deck_enu[1], 0.0))
        if meshes.get("dm100_ocean_surface"):
            _spawn_assembly_actor(
                actor_sub,
                "DM100_Ocean_Surface",
                meshes["dm100_ocean_surface"],
                loc_cm=asds_anchor_cm,
                movable=False,
            )
        asds_barge = _spawn_assembly_actor(
            actor_sub,
            "DM100_ASDS_Barge",
            meshes["dm100_asds_barge"],
            loc_cm=enu_pos_to_ue5_cm(first_deck_enu),
            movable=True,
        )

    # 3. Spawn DM100 1st-Stage Booster & articulated children
    booster = _spawn_assembly_actor(
        actor_sub,
        "DM100_Booster",
        meshes["dm100_booster_hull"],
        loc_cm=(0.0, 0.0, 20.0),
    )

    fin_actors = []
    for idx, (loc_cm, yaw_deg) in enumerate(FIN_MOUNTS_CM):
        fa = _spawn_assembly_actor(
            actor_sub,
            f"DM100_GridFin_{idx}",
            meshes["dm100_grid_fin"],
            loc_cm=loc_cm,
            rot_deg=(0.0, yaw_deg, 0.0),
        )
        fa.attach_to_actor(
            booster,
            "",
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            False,
        )
        fin_actors.append((fa, yaw_deg))

    leg_actors = []
    for idx, (loc_cm, yaw_deg) in enumerate(LEG_MOUNTS_CM):
        la = _spawn_assembly_actor(
            actor_sub,
            f"DM100_LandingLeg_{idx}",
            meshes["dm100_landing_leg"],
            loc_cm=loc_cm,
            rot_deg=(0.0, yaw_deg, 0.0),
        )
        la.attach_to_actor(
            booster,
            "",
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            False,
        )
        leg_actors.append((la, loc_cm, yaw_deg))

    # 7 individual Methalox exhaust plumes (additive volumetric shader, cast_shadows=False)
    plume_actors = []
    for idx, (nx, ny, nz) in enumerate(NOZZLE_POS_CM):
        pa = _spawn_mesh_actor(
            actor_sub,
            f"DM100_Plume_{idx}",
            engine_cone,
            loc_cm=(nx, ny, nz - 450.0),
            rot_deg=(180.0, 0.0, 0.0),
            scale=(0.001, 0.001, 0.001),
            material=mat_plume,
            cast_shadows=False,
        )
        pa.attach_to_actor(
            booster,
            "",
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            False,
        )
        plume_actors.append(pa)

    # 4 directional cold-gas RCS thruster puffs at z = 22.4 m
    rcs_actors = []
    for idx, az_deg in enumerate((45.0, 135.0, 225.0, 315.0)):
        az = math.radians(az_deg)
        ra = _spawn_mesh_actor(
            actor_sub,
            f"DM100_RCS_Puff_{idx}",
            engine_cone,
            loc_cm=(190.0 * math.cos(az), -190.0 * math.sin(az), 2240.0),
            rot_deg=(90.0, -az_deg, 0.0),
            scale=(0.001, 0.001, 0.001),
            material=mat_rcs,
            cast_shadows=False,
        )
        ra.attach_to_actor(
            booster,
            "",
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            False,
        )
        rcs_actors.append(ra)

    # Aft reentry thermal plasma glow (hidden via MovieSceneVisibilityTrack when cold!)
    heat_glow = _spawn_mesh_actor(
        actor_sub,
        "DM100_Reentry_Glow",
        engine_sphere,
        loc_cm=(0.0, 0.0, -35.0),
        scale=(0.001, 0.001, 0.001),
        material=mat_heat,
        cast_shadows=False,
    )
    heat_glow.attach_to_actor(
        booster,
        "",
        unreal.AttachmentRule.KEEP_RELATIVE,
        unreal.AttachmentRule.KEEP_RELATIVE,
        unreal.AttachmentRule.KEEP_RELATIVE,
        False,
    )

    # Procedural ground impingement rings: flat launch deluge steam & sloped-pad touchdown dust
    launch_steam_mesh = _spawn_mesh_actor(
        actor_sub,
        "DM100_LaunchSteam_Ring",
        engine_cyl,
        loc_cm=(0.0, 0.0, 65.0),
        rot_deg=(0.0, 0.0, 0.0),
        scale=(0.001, 0.001, 0.001),
        material=mat_steam,
        cast_shadows=False,
    )
    pad_dust_mesh = _spawn_mesh_actor(
        actor_sub,
        "DM100_PadDust_Ring",
        engine_cyl,
        loc_cm=(0.0, 0.0, 55.0),
        rot_deg=pad_rot_pyr,
        scale=(0.001, 0.001, 0.001),
        material=mat_dust,
        cast_shadows=False,
    )

    # Stage 2 Upper Stage + vacuum engine plume
    upper_stage = _spawn_assembly_actor(
        actor_sub,
        "DM100_UpperStage",
        meshes["dm100_upper_stage"],
        loc_cm=(0.0, 0.0, 2420.0),
    )
    upper_plume = _spawn_mesh_actor(
        actor_sub,
        "DM100_UpperStage_Plume",
        engine_cone,
        loc_cm=(0.0, 0.0, -480.0),
        rot_deg=(180.0, 0.0, 0.0),
        scale=(0.001, 0.001, 0.001),
        material=mat_vac_plume,
        cast_shadows=False,
    )
    upper_plume.attach_to_actor(
        upper_stage,
        "",
        unreal.AttachmentRule.KEEP_RELATIVE,
        unreal.AttachmentRule.KEEP_RELATIVE,
        unreal.AttachmentRule.KEEP_RELATIVE,
        False,
    )

    # 4. Spawn 4 CineCameras
    def _spawn_cine_cam(
        label: str,
        loc: tuple[float, float, float],
        rot_pyr: tuple[float, float, float],
        focal_mm: float,
    ) -> Any:
        cam = actor_sub.spawn_actor_from_class(
            unreal.CineCameraActor,
            unreal.Vector(*loc),
            _make_rotator(rot_pyr[0], rot_pyr[1], rot_pyr[2]),
        )
        cam.set_actor_label(label)
        cam.get_cine_camera_component().current_focal_length = float(focal_mm)
        cam.get_cine_camera_component().focus_settings.focus_method = (
            unreal.CameraFocusMethod.DISABLE
        )
        return cam

    cam_lp_pos = (6200.0, 7200.0, 950.0)
    if is_asds_replay:
        # Stabilized ocean-side hero camera framing the full 90x52m heaving barge + landing booster
        cam_hero_pos = (
            asds_anchor_cm[0] + 5200.0,
            asds_anchor_cm[1] + 4200.0,
            1350.0,
        )
        cam_hero_target0 = (asds_anchor_cm[0], asds_anchor_cm[1], 1100.0)
    else:
        cam_hero_pos = (4400.0, 3800.0, 1050.0)
        cam_hero_target0 = (0.0, 0.0, 1100.0)
    cam_launchpad = _spawn_cine_cam(
        "Cam_LaunchPad", cam_lp_pos, _look_at_rotator_deg(cam_lp_pos, (0.0, 0.0, 1200.0)), 22.0
    )
    cam_pad_hero = _spawn_cine_cam(
        "Cam_Pad_Hero", cam_hero_pos, _look_at_rotator_deg(cam_hero_pos, cam_hero_target0), 22.0
    )
    cam_chase = _spawn_cine_cam(
        "Cam_Chase_3D", (-5200.0, -4600.0, 2600.0), (-15.0, 40.0, 0.0), 24.0
    )
    cam_onboard = _spawn_cine_cam(
        "Cam_Onboard_Fin", (245.0, -245.0, 2380.0), (-75.0, 135.0, 0.0), 16.0
    )
    cam_onboard.attach_to_actor(
        booster,
        "",
        unreal.AttachmentRule.KEEP_RELATIVE,
        unreal.AttachmentRule.KEEP_RELATIVE,
        unreal.AttachmentRule.KEEP_RELATIVE,
        False,
    )

    level_sub.save_current_level()

    # 5. Create 50 fps Level Sequence & populate all animation tracks
    seq_asset_path = f"{SEQ_DEST}/{seq_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(seq_asset_path):
        unreal.EditorAssetLibrary.delete_asset(seq_asset_path)
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    seq = asset_tools.create_asset(
        seq_name, SEQ_DEST, unreal.LevelSequence, unreal.LevelSequenceFactoryNew()
    )
    seq.set_display_rate(unreal.FrameRate(fps, 1))
    seq.set_tick_resolution(unreal.FrameRate(5000, 1))
    seq.set_playback_start(0)
    seq.set_playback_end(end_frame)

    _, ch_booster = _add_transform_section(seq, booster, end_frame, use_quat=True)
    ch_barge = (
        _add_transform_section(seq, asds_barge, end_frame, use_quat=True)[1]
        if asds_barge is not None
        else None
    )
    _, ch_pad = _add_transform_section(
        seq, landing_pad, end_frame, use_quat=False, init_loc=(0.0, 0.0, 0.0)
    )
    _, ch_umbilical = _add_transform_section(
        seq, umbilical_arm, end_frame, use_quat=False, init_loc=UMBILICAL_REL_LOC_CM
    )
    _, ch_upper = _add_transform_section(seq, upper_stage, end_frame, use_quat=True)
    _, ch_upper_plume = _add_transform_section(seq, upper_plume, end_frame, use_quat=False)
    ch_fins = [
        _add_transform_section(seq, fa, end_frame, use_quat=False, init_loc=loc_cm)[1]
        for (fa, _), (loc_cm, _) in zip(fin_actors, FIN_MOUNTS_CM, strict=True)
    ]
    ch_legs = [
        _add_transform_section(seq, la, end_frame, use_quat=False, init_loc=loc_cm)[1]
        for la, loc_cm, _ in leg_actors
    ]
    ch_plumes = [
        _add_transform_section(
            seq,
            pa,
            end_frame,
            use_quat=False,
            init_loc=(nx, ny, nz - 450.0),
            init_rot_pyr=(180.0, 0.0, 0.0),
            init_scale=(0.001, 0.001, 0.001),
        )[1]
        for pa, (nx, ny, nz) in zip(plume_actors, NOZZLE_POS_CM, strict=True)
    ]
    ch_rcs = [
        _add_transform_section(
            seq,
            ra,
            end_frame,
            use_quat=False,
            init_scale=(0.001, 0.001, 0.001),
        )[1]
        for ra in rcs_actors
    ]
    b_heat, ch_heat = _add_transform_section(
        seq, heat_glow, end_frame, use_quat=False, init_scale=(0.001, 0.001, 0.001)
    )
    _, ch_steam = _add_transform_section(
        seq,
        launch_steam_mesh,
        end_frame,
        use_quat=False,
        init_loc=(0.0, 0.0, 65.0),
        init_scale=(0.001, 0.001, 0.001),
    )
    _, ch_dust = _add_transform_section(
        seq,
        pad_dust_mesh,
        end_frame,
        use_quat=False,
        init_loc=(0.0, 0.0, 55.0),
        init_rot_pyr=pad_rot_pyr,
        init_scale=(0.001, 0.001, 0.001),
    )

    # Visibility track for cold DM100_Reentry_Glow (CDR §5.2 #5)
    heat_vis_ch = None
    try:
        vis_track = b_heat.add_track(unreal.MovieSceneVisibilityTrack)
        vis_sec = vis_track.add_section()
        vis_sec.set_range(0, end_frame)
        vis_channels = vis_sec.get_all_channels()
        if vis_channels:
            heat_vis_ch = vis_channels[0]
            heat_vis_ch.set_default(False)
    except Exception as exc:
        _log(f"NOTE: MovieSceneVisibilityTrack skipped ({exc})")

    # Optional MovieSceneMaterialParameterCollectionTrack for MPC_DM100_VFX (CDR §5.2 #1)
    mpc_channels: dict[str, Any] = {}
    if mpc_vfx is not None:
        try:
            mpc_track = (
                seq.add_track(unreal.MovieSceneMaterialParameterCollectionTrack)
                if hasattr(seq, "add_track")
                else seq.add_master_track(unreal.MovieSceneMaterialParameterCollectionTrack)
            )
            mpc_track.set_editor_property("mpc", mpc_vfx)
            mpc_sec = mpc_track.add_section()
            mpc_sec.set_range(0, end_frame)
            for pname in (
                "PlumeIntensity",
                "AltitudeExpansion",
                "ReentryHeatIntensity",
                "LaunchSteamIntensity",
                "GroundDustIntensity",
            ):
                if hasattr(mpc_sec, "add_scalar_parameter_key"):
                    mpc_channels[pname] = mpc_sec
            _log("Bound MovieSceneMaterialParameterCollectionTrack -> MPC_DM100_VFX")
        except Exception as exc:
            _log(f"NOTE: MPC sequence track skipped ({exc})")

    # Optional Hybrid Niagara actors (CDR §5.2 #1, #2, #4 — auto-active when .uasset exists)
    ch_ns_plume = _bind_hybrid_niagara_actor(
        actor_sub=actor_sub,
        seq=seq,
        asset_name="NS_DM100_MethaloxPlume",
        label="DM100_NS_Plume",
        loc_cm=(0.0, 0.0, -25.0),
        rot_pyr=(0.0, 0.0, 0.0),
        parent_actor=booster,
        windows=windows,
        fps=fps,
        end_frame=end_frame,
    )
    ch_ns_rcs = _bind_hybrid_niagara_actor(
        actor_sub=actor_sub,
        seq=seq,
        asset_name="NS_DM100_RCSJet",
        label="DM100_NS_RCS",
        loc_cm=(0.0, 0.0, 2240.0),
        rot_pyr=(0.0, 0.0, 0.0),
        parent_actor=booster,
        windows=windows,
        fps=fps,
        end_frame=end_frame,
    )
    ch_ns_reentry = _bind_hybrid_niagara_actor(
        actor_sub=actor_sub,
        seq=seq,
        asset_name="NS_DM100_ReentryPlasma",
        label="DM100_NS_Reentry",
        loc_cm=(0.0, 0.0, -35.0),
        rot_pyr=(0.0, 0.0, 0.0),
        parent_actor=booster,
        windows=windows,
        fps=fps,
        end_frame=end_frame,
    )
    ch_ns_steam = _bind_hybrid_niagara_actor(
        actor_sub=actor_sub,
        seq=seq,
        asset_name="NS_DM100_LaunchSteam",
        label="DM100_NS_LaunchSteam",
        loc_cm=(0.0, 0.0, 5.0),
        rot_pyr=(0.0, 0.0, 0.0),  # Flat (0, 0, 1) launchpad normal
        parent_actor=None,
        windows=windows,
        fps=fps,
        end_frame=end_frame,
    )
    ch_ns_dust = _bind_hybrid_niagara_actor(
        actor_sub=actor_sub,
        seq=seq,
        asset_name="NS_DM100_PadDust",
        label="DM100_NS_PadDust",
        loc_cm=(0.0, 0.0, 5.0),
        rot_pyr=pad_rot_pyr,  # Aligned to sloped landing pad_normal_enu
        parent_actor=None,
        windows=windows,
        fps=fps,
        end_frame=end_frame,
    )

    b_lp, ch_cam_lp = _add_transform_section(
        seq, cam_launchpad, end_frame, use_quat=False, init_loc=cam_lp_pos
    )
    b_hero, ch_cam_hero = _add_transform_section(
        seq, cam_pad_hero, end_frame, use_quat=False, init_loc=cam_hero_pos
    )
    b_chase, ch_cam_chase = _add_transform_section(seq, cam_chase, end_frame, use_quat=False)
    b_onboard = seq.add_possessable(cam_onboard)

    cam_bindings = {
        "Cam_LaunchPad": b_lp,
        "Cam_Onboard_Fin": b_onboard,
        "Cam_Chase_3D": b_chase,
        "Cam_Pad_Hero": b_hero,
    }

    # Stepped Sequencer rotation for DM100_LandingPad: flat during ascent -> pad_quat after sep!
    t_sep_meta = metadata.get("separation_time_s")
    if t_sep_meta is None:
        for f_scan in all_frames:
            if not bool(f_scan.get("upper_attached", True)):
                t_sep_meta = float(f_scan["time_s"])
                break
    _key_vec3(ch_pad, "Rotation", unreal.FrameNumber(0), (0.0, 0.0, 0.0), constant=True)
    if t_sep_meta is not None and abs(pad_slope_deg) > 1e-4:
        f_sep_pad = unreal.FrameNumber(int(round(float(t_sep_meta) * fps)))
        _key_vec3(
            ch_pad,
            "Rotation",
            f_sep_pad,
            (pad_rot_pyr[2], pad_rot_pyr[0], pad_rot_pyr[1]),
            constant=True,
        )

    # Retracting umbilical arm at T+0.2..3.5 s (0 deg -> +118 deg folded cleanly behind tower)
    for t_arm, yaw_arm in ((0.0, 0.0), (0.2, 0.0), (3.5, 118.0)):
        _key_vec3(
            ch_umbilical,
            "Rotation",
            unreal.FrameNumber(int(round(t_arm * fps))),
            (0.0, 0.0, yaw_arm),
        )

    prev_b_rot: tuple[float, float, float] | None = None
    prev_dk_rot: tuple[float, float, float] | None = None
    prev_u_rot: tuple[float, float, float] | None = None
    prev_lp_rot: tuple[float, float, float] | None = None
    prev_hero_rot: tuple[float, float, float] | None = None
    prev_chase_rot: tuple[float, float, float] | None = None
    sep_time_s: float | None = None
    prev_heat_vis: bool | None = None

    # Sparse hold-dedup state for mostly-idle VFX/MPC channels (eliminates O(N^2) curve bloat)
    _dedup_vec: dict[str, tuple[int, tuple[float, float, float]]] = {}
    _dedup_mpc: dict[str, tuple[int, float]] = {}

    def _key_vec3_sparse(
        tag: str,
        channels: dict[str, Any],
        prefix: str,
        fidx: int,
        xyz: tuple[float, float, float],
        tol: float = 1e-3,
    ) -> None:
        prev = _dedup_vec.get(tag)
        if prev is not None:
            prev_f, prev_v = prev
            if (
                abs(xyz[0] - prev_v[0]) <= tol
                and abs(xyz[1] - prev_v[1]) <= tol
                and abs(xyz[2] - prev_v[2]) <= tol
            ):
                _dedup_vec[tag] = (fidx, prev_v)
                return
            if prev_f < fidx - 1:
                _key_vec3(channels, prefix, unreal.FrameNumber(prev_f), prev_v)
        _key_vec3(channels, prefix, unreal.FrameNumber(fidx), xyz)
        _dedup_vec[tag] = (fidx, xyz)

    def _key_mpc_sparse(pname: str, fidx: int, val: float, tol: float = 0.015) -> None:
        sec_m = mpc_channels.get(pname)
        if sec_m is None:
            return
        prev = _dedup_mpc.get(pname)
        if prev is not None:
            prev_f, prev_v = prev
            if abs(val - prev_v) <= tol:
                _dedup_mpc[pname] = (fidx, prev_v)
                return
            if prev_f < fidx - 1:
                with contextlib.suppress(Exception):
                    sec_m.add_scalar_parameter_key(pname, unreal.FrameNumber(prev_f), float(prev_v))
        with contextlib.suppress(Exception):
            sec_m.add_scalar_parameter_key(pname, unreal.FrameNumber(fidx), float(val))
        _dedup_mpc[pname] = (fidx, val)

    for i_key, f in enumerate(frames):
        t_s = float(f["time_s"])
        fidx = int(round(t_s * fps))
        fnum = unreal.FrameNumber(fidx)
        if i_key > 0 and i_key % 1000 == 0:
            _log(f"Keying progress: {i_key}/{len(frames)} frames (t={t_s:.1f} s)...")

        # Booster hull-base pose in UE5 LH cm
        base_enu = resolve_booster_base_pos_enu(f)
        alt_m = max(0.0, float(base_enu[2]))
        b_pos_cm = enu_pos_to_ue5_cm(base_enu)
        b_q_ue5 = enu_quat_wxyz_to_ue5_xyzw(f["quat_wxyz"])
        b_rot_raw = ue5_quat_xyzw_to_rotator_deg(b_q_ue5)  # (pitch, yaw, roll)
        b_rot = unwrap_euler_deg(prev_b_rot, b_rot_raw)
        prev_b_rot = b_rot
        _key_vec3(ch_booster, "Location", fnum, b_pos_cm)
        _key_vec3(ch_booster, "Rotation", fnum, (b_rot[2], b_rot[0], b_rot[1]))

        # v2.3.0 50 Hz 6DOF ASDS barge pose
        dk_pos_enu = f.get("deck_pos_enu_m")
        dk_q_wxyz = f.get("deck_quat_wxyz")
        if ch_barge is not None and dk_pos_enu is not None and dk_q_wxyz is not None:
            dk_pos_cm = enu_pos_to_ue5_cm(dk_pos_enu)
            dk_rot_raw = ue5_quat_xyzw_to_rotator_deg(enu_quat_wxyz_to_ue5_xyzw(dk_q_wxyz))
            dk_rot = unwrap_euler_deg(prev_dk_rot, dk_rot_raw)
            prev_dk_rot = dk_rot
            _key_vec3(ch_barge, "Location", fnum, dk_pos_cm)
            _key_vec3(ch_barge, "Rotation", fnum, (dk_rot[2], dk_rot[0], dk_rot[1]))

        # Stage 2: attached on ascent, 25 s post-sep departure, then parked in orbit
        upper_attached = bool(f.get("upper_attached", True))
        if not upper_attached and sep_time_s is None:
            sep_time_s = t_s
        q = f["quat_wxyz"]
        w_q, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        zb = (
            2.0 * (qx * qz + w_q * qy),
            2.0 * (qy * qz - w_q * qx),
            1.0 - 2.0 * (qx * qx + qy * qy),
        )
        up_pos_enu = f.get("upper_pos_enu_m")
        up_q_wxyz = f.get("upper_quat_wxyz")
        if upper_attached:
            nose_enu = (
                base_enu[0] + 24.0 * zb[0],
                base_enu[1] + 24.0 * zb[1],
                base_enu[2] + 24.0 * zb[2],
            )
            u_pos_cm = enu_pos_to_ue5_cm(nose_enu)
            u_rot = b_rot
            u_scale = (1.0, 1.0, 1.0)
            u_plume_s = (0.001, 0.001, 0.001)
        elif up_pos_enu is not None and up_q_wxyz is not None:
            u_pos_cm = enu_pos_to_ue5_cm(up_pos_enu)
            u_rot_raw = ue5_quat_xyzw_to_rotator_deg(enu_quat_wxyz_to_ue5_xyzw(up_q_wxyz))
            u_rot = unwrap_euler_deg(prev_u_rot, u_rot_raw)
            u_scale = (1.0, 1.0, 1.0)
            dt_sep = t_s - (sep_time_s or t_s)
            u_plume_s = (3.6, 3.6, 10.5) if dt_sep >= 4.0 else (0.001, 0.001, 0.001)
        else:
            # Stage 2 has departed into 700 km orbit -> park & shrink away from returning booster
            u_pos_cm = (0.0, 0.0, 70_000_000.0)
            u_rot = prev_u_rot or b_rot
            u_scale = (0.001, 0.001, 0.001)
            u_plume_s = (0.001, 0.001, 0.001)
        prev_u_rot = u_rot
        _key_vec3(ch_upper, "Location", fnum, u_pos_cm)
        _key_vec3(ch_upper, "Rotation", fnum, (u_rot[2], u_rot[0], u_rot[1]))
        _key_vec3_sparse("upper_s", ch_upper, "Scale", fidx, u_scale)
        _key_vec3_sparse("upper_plume_s", ch_upper_plume, "Scale", fidx, u_plume_s)

        # 4 Grid fins
        fin_ext = max(0.0, min(1.0, float(f.get("fin_extension", 0.0))))
        fold_pitch = 90.0 * (1.0 - fin_ext)
        fin_defs = f.get("fin_deflection_rad", [0.0, 0.0, 0.0, 0.0])
        for idx, ((_, yaw_deg), ch_f) in enumerate(zip(fin_actors, ch_fins, strict=True)):
            def_deg = math.degrees(float(fin_defs[idx]))
            _key_vec3_sparse(
                f"fin_r_{idx}", ch_f, "Rotation", fidx, (def_deg, fold_pitch, yaw_deg), tol=0.05
            )

        # 4 Landing legs
        gear_ext = max(0.0, min(1.0, float(f.get("gear_extension", 0.0))))
        leg_fold_pitch = 115.0 * (1.0 - gear_ext)
        leg_s = 0.001 if gear_ext < 0.01 else (0.35 + 0.65 * gear_ext)
        strokes = f.get("leg_stroke_m", [0.0, 0.0, 0.0, 0.0])
        for idx, ((_, loc_cm, yaw_deg), ch_l) in enumerate(zip(leg_actors, ch_legs, strict=True)):
            stroke_cm = float(strokes[idx]) * 100.0
            _key_vec3_sparse(
                f"leg_l_{idx}",
                ch_l,
                "Location",
                fidx,
                (loc_cm[0], loc_cm[1], loc_cm[2] + stroke_cm),
                tol=0.1,
            )
            _key_vec3_sparse(
                f"leg_r_{idx}", ch_l, "Rotation", fidx, (0.0, leg_fold_pitch, yaw_deg), tol=0.05
            )
            _key_vec3_sparse(f"leg_s_{idx}", ch_l, "Scale", fidx, (leg_s, leg_s, leg_s), tol=1e-3)

        # 7 individual Methalox plumes with altitude expansion (1.0x->4.2x) & nozzle-pivot gimbal
        thr_tot = float(f.get("throttle", 0.0))
        gimbal_rad = f.get("gimbal_rad", [0.0, 0.0])
        plume_scales = compute_plume_scales_v2(
            f.get("engine_throttles_7"),
            alt_m,
            fallback_throttle=thr_tot,
            fallback_active_engines=int(f.get("active_engines", 0)),
        )
        for p_idx, (noz_cm, ps, ch_p) in enumerate(
            zip(NOZZLE_POS_CM, plume_scales, ch_plumes, strict=True)
        ):
            sz_p = ps[2] * 7.2
            p_loc, p_rot = compute_nozzle_gimbal_pose_ue5(noz_cm, gimbal_rad, sz_p)
            _key_vec3_sparse(f"plume_l_{p_idx}", ch_p, "Location", fidx, p_loc, tol=0.5)
            _key_vec3_sparse(
                f"plume_r_{p_idx}", ch_p, "Rotation", fidx, (p_rot[2], p_rot[0], p_rot[1]), tol=0.05
            )
            _key_vec3_sparse(
                f"plume_s_{p_idx}",
                ch_p,
                "Scale",
                fidx,
                (ps[0] * 1.12, ps[1] * 1.12, sz_p),
                tol=0.01,
            )

        # 4 directional cold-gas RCS pods driven by [Tx, Ty, Tz]
        rcs_t = f.get("rcs_torque_nm", [0.0, 0.0, 0.0])
        rcs_pod_scales = compute_rcs_pod_scales(rcs_t)
        for r_idx, (rs_xyz, ch_r) in enumerate(zip(rcs_pod_scales, ch_rcs, strict=True)):
            _key_vec3_sparse(f"rcs_s_{r_idx}", ch_r, "Scale", fidx, rs_xyz, tol=0.01)

        # Reentry thermal glow with explicit MovieSceneVisibilityTrack hide when cold
        qdot = float(f.get("heat_flux_w_m2") or 0.0)
        heat_hot = qdot > 4_000.0
        heat_norm = min(1.0, max(0.0, (qdot - 4_000.0) / 16_000.0)) if heat_hot else 0.0
        heat_s = (0.8 + 3.0 * heat_norm) if heat_hot else 0.001
        _key_vec3_sparse(
            "heat_s", ch_heat, "Scale", fidx, (heat_s, heat_s, heat_s * 0.45), tol=0.01
        )
        if heat_vis_ch is not None and heat_hot != prev_heat_vis:
            heat_vis_ch.add_key(fnum, bool(heat_hot))
            prev_heat_vis = heat_hot

        # Ground impingement effects: flat launchpad steam vs sloped landing pad dust
        steam_int = (
            min(1.0, thr_tot * max(0.0, 1.0 - alt_m / 35.0))
            if (upper_attached and thr_tot > 0.05 and alt_m < 35.0)
            else 0.0
        )
        alt_dust_m = (
            max(0.0, float(base_enu[2]) - float(dk_pos_enu[2]))
            if (is_asds_replay and dk_pos_enu is not None)
            else alt_m
        )
        dust_int = (
            min(1.0, thr_tot * 3.5 * max(0.0, 1.0 - alt_dust_m / 24.0))
            if ((not upper_attached) and thr_tot > 0.02 and alt_dust_m < 24.0)
            else 0.0
        )
        if (
            is_asds_replay
            and dk_pos_enu is not None
            and prev_dk_rot is not None
            and dust_int > 0.01
        ):
            dk_dust_cm = enu_pos_to_ue5_cm(
                (float(dk_pos_enu[0]), float(dk_pos_enu[1]), float(dk_pos_enu[2]) + 0.55)
            )
            _key_vec3_sparse("dust_l", ch_dust, "Location", fidx, dk_dust_cm, tol=1.0)
            _key_vec3_sparse(
                "dust_r",
                ch_dust,
                "Rotation",
                fidx,
                (prev_dk_rot[2], prev_dk_rot[0], prev_dk_rot[1]),
                tol=0.1,
            )
        if steam_int > 0.01:
            sr = 6.0 + 18.0 * steam_int
            steam_xyz = (sr, sr, 0.5 + 1.8 * steam_int)
        else:
            steam_xyz = (0.001, 0.001, 0.001)
        _key_vec3_sparse("steam_s", ch_steam, "Scale", fidx, steam_xyz, tol=0.02)

        if dust_int > 0.01:
            dr = 5.0 + 14.0 * dust_int
            dust_xyz = (dr, dr, 0.4 + 1.4 * dust_int)
        else:
            dust_xyz = (0.001, 0.001, 0.001)
        _key_vec3_sparse("dust_s", ch_dust, "Scale", fidx, dust_xyz, tol=0.02)

        # Drive optional MPC_DM100_VFX channels (sparse deduplicated)
        if mpc_channels:
            alt_exp = compute_altitude_plume_expansion(alt_m)
            _key_mpc_sparse("PlumeIntensity", fidx, max(0.05, thr_tot))
            _key_mpc_sparse("AltitudeExpansion", fidx, alt_exp, tol=0.05)
            _key_mpc_sparse("ReentryHeatIntensity", fidx, heat_norm)
            _key_mpc_sparse("LaunchSteamIntensity", fidx, steam_int)
            _key_mpc_sparse("GroundDustIntensity", fidx, dust_int)

        # Drive optional Hybrid Niagara Engine.Owner.Scale channels when .uasset systems exist
        if ch_ns_plume is not None:
            ps_m = max(0.001, thr_tot * compute_altitude_plume_expansion(alt_m))
            _key_vec3_sparse(
                "ns_plume", ch_ns_plume, "Scale", fidx, (ps_m, ps_m, max(0.001, thr_tot))
            )
        if ch_ns_rcs is not None:
            rcs_m = math.sqrt(sum(float(v) * float(v) for v in rcs_t))
            rs_n = min(1.5, rcs_m / 25_000.0) if rcs_m > 150.0 else 0.001
            _key_vec3_sparse("ns_rcs", ch_ns_rcs, "Scale", fidx, (rs_n, rs_n, rs_n))
        if ch_ns_reentry is not None:
            hs_n = max(0.001, heat_norm)
            _key_vec3_sparse("ns_reentry", ch_ns_reentry, "Scale", fidx, (hs_n, hs_n, hs_n))
        if ch_ns_steam is not None:
            ss_n = max(0.001, steam_int)
            _key_vec3_sparse("ns_steam", ch_ns_steam, "Scale", fidx, (ss_n, ss_n, ss_n))
        if ch_ns_dust is not None:
            ds_n = max(0.001, dust_int)
            _key_vec3_sparse("ns_dust", ch_ns_dust, "Scale", fidx, (ds_n, ds_n, ds_n))

        # Smooth camera aim tracking on true booster geometric midpoint (tracks horizontal flip!)
        mid_enu = (
            base_enu[0] + 12.0 * zb[0],
            base_enu[1] + 12.0 * zb[1],
            base_enu[2] + 12.0 * zb[2],
        )
        target_cm = enu_pos_to_ue5_cm(mid_enu)

        lp_rot = unwrap_euler_deg(prev_lp_rot, _look_at_rotator_deg(cam_lp_pos, target_cm))
        prev_lp_rot = lp_rot
        _key_vec3(ch_cam_lp, "Rotation", fnum, (lp_rot[2], lp_rot[0], lp_rot[1]))

        hero_rot = unwrap_euler_deg(prev_hero_rot, _look_at_rotator_deg(cam_hero_pos, target_cm))
        prev_hero_rot = hero_rot
        _key_vec3(ch_cam_hero, "Rotation", fnum, (hero_rot[2], hero_rot[0], hero_rot[1]))

        chase_pos = (
            target_cm[0] - 4800.0,
            target_cm[1] - 4200.0,
            max(600.0, target_cm[2] + 900.0),
        )
        chase_rot = unwrap_euler_deg(prev_chase_rot, _look_at_rotator_deg(chase_pos, target_cm))
        prev_chase_rot = chase_rot
        _key_vec3(ch_cam_chase, "Location", fnum, chase_pos)
        _key_vec3(ch_cam_chase, "Rotation", fnum, (chase_rot[2], chase_rot[0], chase_rot[1]))

    # Multi-Camera Cut Track for mission highlights
    cam_cut_track = (
        seq.add_track(unreal.MovieSceneCameraCutTrack)
        if hasattr(seq, "add_track")
        else seq.add_master_track(unreal.MovieSceneCameraCutTrack)
    )
    for win in windows:
        sec = cam_cut_track.add_section()
        sec.set_range(int(round(win["start_s"] * fps)), int(round(win["end_s"] * fps)))
        cam_bind = cam_bindings.get(win["camera"])
        if cam_bind is not None:
            sec.set_camera_binding_id(seq.get_binding_id(cam_bind))

    unreal.EditorAssetLibrary.save_asset(seq_asset_path)
    level_sub.save_current_level()

    if windows_out_path is not None:
        windows_out_path.parent.mkdir(parents=True, exist_ok=True)
        windows_out_path.write_text(json.dumps(windows, indent=2), encoding="utf-8")

    manifest = {
        "level_path": LEVEL_PATH,
        "sequence_path": seq_asset_path,
        "replay_path": str(replay_path),
        "schema_version": payload.get("schema_version"),
        "pad_slope_deg": pad_slope_deg,
        "fps": fps,
        "frame_count": len(frames),
        "end_frame": end_frame,
        "highlight_windows": windows,
    }
    _log(f"SUCCESS: Built UE 5.4 Level + LevelSequence -> {seq_asset_path}")
    print("DM100_UE5_IMPORT_MANIFEST=" + json.dumps(manifest))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Import DM100 50 Hz 3D v1/v2 replay into UE 5.4")
    parser.add_argument(
        "--replay",
        type=Path,
        default=Path(os.environ["DM100_REPLAY_PATH"])
        if "DM100_REPLAY_PATH" in os.environ
        else None,
        help="Path to *_50hz.json[.gz] replay (or set DM100_REPLAY_PATH env var)",
    )
    parser.add_argument(
        "--meshes-dir",
        type=Path,
        default=_SCRIPT_DIR.parent / "assets" / "meshes",
        help="Directory containing generated dm100_*.glb meshes",
    )
    parser.add_argument(
        "--sequence-name",
        default=os.environ.get("DM100_SEQUENCE_NAME"),
        help="Output LevelSequence asset name",
    )
    parser.add_argument(
        "--downsample",
        type=int,
        default=int(os.environ.get("DM100_DOWNSAMPLE", "1")),
        help="Frame stride (1 = full 50 Hz)",
    )
    parser.add_argument(
        "--windows-out",
        type=Path,
        default=Path(os.environ["DM100_WINDOWS_OUT"])
        if "DM100_WINDOWS_OUT" in os.environ
        else None,
        help="Optional JSON path to write highlight windows for batch MRQ rendering",
    )
    args, _ = parser.parse_known_args()
    if args.replay is None:
        raise SystemExit("Pass --replay <path> or set DM100_REPLAY_PATH.")
    build_dm100_ue5_scene_and_sequence(
        args.replay.resolve(),
        args.meshes_dir.resolve(),
        sequence_name=args.sequence_name,
        downsample=args.downsample,
        windows_out_path=args.windows_out.resolve() if args.windows_out else None,
    )


if __name__ == "__main__":
    main()
