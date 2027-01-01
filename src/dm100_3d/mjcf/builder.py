"""Parametric MJCF generator for DM100 3D (1st-stage booster + 4 fins + 4 landing legs).

Design choices for exact 2D-to-3D equivalence and RK4 numerical stability:
  - `booster` root body frame sits at geometric hull base (`station = 0.0 m`) so
    shifting `body_ipos = [0, 0, cg_m]` as fuel burns never teleports visual/contact geoms.
  - Gravity is driven per-step via `model.opt.gravity[2] = -g(z)` (altitude-varying).
  - Each of the 4 telescoping landing-leg footpads carries `FOOT_BODY_MASS_KG = 50 kg`
    (total 200 kg out of 800 kg gear mass; at half_span=4.0 m this matches the exact
    deployed gear roll inertia `800 * 2.0^2 = 3,200 kg*m^2` while staying RK4-stable
    with `k = 80 kN/m`, `c = 22.5 kN*s/m` at `contact_dt <= 0.002 s`).
  - Dynamic mass/COM/inertia updates subtract exact child mass & parallel-axis inertia
    so the composite multibody system matches `mass_properties_3d()` to machine precision.
"""

from __future__ import annotations

from math import cos, pi, radians, sin
from xml.etree import ElementTree as ET

import mujoco

from dm100_3d.config import (
    LEG_UNIT_DIRS as LEG_UNIT_DIRS,
)
from dm100_3d.config import (
    DM100VehicleConfig,
    mass_properties_3d,
)


def compute_pad_orientation(
    slope_deg: float, azimuth_deg: float
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Return `(pad_normal_enu, pad_quat_wxyz)` tilted `slope_deg` toward `azimuth_deg`."""
    th = radians(float(slope_deg))
    if abs(th) <= 1e-12:
        return (0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0)
    az = radians(float(azimuth_deg))
    nx = sin(th) * cos(az)
    ny = sin(th) * sin(az)
    nz = cos(th)
    # Unit rotation axis from +Z to n_pad is (-sin(az), cos(az), 0)
    s_half = sin(0.5 * th)
    c_half = cos(0.5 * th)
    quat = (c_half, -sin(az) * s_half, cos(az) * s_half, 0.0)
    return (nx, ny, nz), quat


LEG_NAMES: tuple[str, str, str, str] = ("leg_px", "leg_mx", "leg_py", "leg_my")
FIN_NAMES: tuple[str, str, str, str] = ("fin_px", "fin_mx", "fin_py", "fin_my")
FIN_UNIT_DIRS: tuple[tuple[float, float], ...] = (
    (1.0, 0.0),
    (-1.0, 0.0),
    (0.0, 1.0),
    (0.0, -1.0),
)

FOOT_BODY_MASS_KG: float = 50.0
FOOT_BODY_INERTIA_KG_M2: float = 0.5
FOOT_RADIUS_M: float = 0.15
FIN_BODY_MASS_KG: float = 1e-3
FIN_BODY_INERTIA_KG_M2: float = 1e-3
ASDS_BARGE_MASS_KG: float = 1.0e8
ASDS_BARGE_INERTIA_DIAG: tuple[float, float, float] = (5.0e10, 5.0e10, 1.0e11)


def build_dm100_mjcf_xml(
    vehicle: DM100VehicleConfig | None = None,
    *,
    timestep_s: float = 0.01,
    gear_deployed: bool = False,
    upper_attached: bool = True,
    sloped_pad_enabled: bool = False,
    pad_slope_deg: float = 0.0,
    pad_slope_azimuth_deg: float = 0.0,
    pad_radius_m: float = 15.0,
    asds_enabled: bool = False,
    asds_anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0),
    asds_deck_mean_z_m: float = 4.0,
    asds_deck_half_x_m: float = 45.0,
    asds_deck_half_y_m: float = 26.0,
    asds_deck_half_thickness_m: float = 1.75,
    asds_deck_friction_mu: float | None = None,
) -> str:
    """Generate parametric float64 RK4 MJCF XML string for DM100 3D."""
    cfg = vehicle or DM100VehicleConfig()
    g = cfg.geometry
    gear = cfg.landing_gear
    fins = cfg.fins

    init_mass = cfg.launch_mass_kg if upper_attached else cfg.booster_wet_mass_kg
    dep = 1.0 if gear_deployed else 0.0
    mp = mass_properties_3d(init_mass, dep, vehicle=cfg, upper_attached=upper_attached)

    root = ET.Element("mujoco", model="dm100_3d")

    ET.SubElement(root, "compiler", angle="radian", coordinate="local", inertiafromgeom="false")
    ET.SubElement(
        root,
        "option",
        integrator="RK4",
        timestep=f"{timestep_s:.6f}",
        gravity="0 0 0",
        density="0",
        viscosity="0",
        solver="Newton",
        iterations="60",
        tolerance="1e-10",
    )
    ET.SubElement(root, "size", njmax="200", nconmax="64")

    # Visual assets for MuJoCo viewer clarity
    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="grid_tex",
        type="2d",
        builtin="checker",
        rgb1="0.18 0.22 0.28",
        rgb2="0.22 0.26 0.32",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "material",
        name="ground_mat",
        texture="grid_tex",
        texrepeat="40 40",
        reflectance="0.05",
    )
    ET.SubElement(asset, "material", name="pad_mat", rgba="0.12 0.20 0.35 1")
    ET.SubElement(asset, "material", name="hull_mat", rgba="0.92 0.94 0.96 1")
    ET.SubElement(asset, "material", name="dark_mat", rgba="0.12 0.14 0.18 1")
    ET.SubElement(asset, "material", name="fin_mat", rgba="0.30 0.34 0.40 1")
    ET.SubElement(asset, "material", name="leg_mat", rgba="0.18 0.20 0.24 1")

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="30 -40 80", dir="-0.3 0.4 -0.85", diffuse="0.9 0.9 0.95")

    # Ground plane (bit 0 = ground; conaffinity=6 avoids self-collision with ASDS freejoint deck)
    ground_conaffinity = "6" if asds_enabled else "7"
    ET.SubElement(
        world,
        "geom",
        name="ground_plane",
        type="plane",
        pos="0 0 0",
        size="500 500 0.1",
        material="ground_mat",
        contype="1",
        conaffinity=ground_conaffinity,
        friction=f"{gear.friction_coefficient:.4f} 0.005 0.0001",
        solref="0.006 1.0",
        solimp="0.95 0.99 0.001",
    )
    # Visual-only 10 m radius landing pad ring
    ET.SubElement(
        world,
        "geom",
        name="landing_pad_visual",
        type="cylinder",
        pos="0 0 -0.01",
        size=f"{gear.pad_radius_m:.3f} 0.01",
        material="pad_mat",
        contype="0",
        conaffinity="0",
    )
    if sloped_pad_enabled:
        # Finite 15 m sloped landing pad (inactive during ascent so t=0 pad is flat z=0)
        pad_n, pad_q = compute_pad_orientation(pad_slope_deg, pad_slope_azimuth_deg)
        half_thick = 1.0
        px = -half_thick * pad_n[0]
        py = -half_thick * pad_n[1]
        pz = -half_thick * pad_n[2]
        ET.SubElement(
            world,
            "geom",
            name="sloped_pad_geom",
            type="cylinder",
            pos=f"{px:.8f} {py:.8f} {pz:.8f}",
            quat=f"{pad_q[0]:.8f} {pad_q[1]:.8f} {pad_q[2]:.8f} {pad_q[3]:.8f}",
            size=f"{float(pad_radius_m):.4f} {half_thick:.4f}",
            material="pad_mat",
            contype="8",
            conaffinity="0",
            friction=f"{gear.friction_coefficient:.4f} 0.005 0.0001",
            solref="0.006 1.0",
            solimp="0.95 0.99 0.001",
        )
        # 24 non-overlapping convex wedges forming flat z=0 outer collar in r=[15, 35] m.
        # Inner chord midpoint sits at r = pad_radius_m (zero intrusion into r < 15 m,
        # zero overlap -> exact 1x contact stiffness, zero void, zero phantom floor).
        pad_r = float(pad_radius_m)
        n_seg = 24
        dth = 2.0 * pi / float(n_seg)
        r_in_v = pad_r / cos(0.5 * dth)
        r_out_v = pad_r + 20.0
        z_bot = -2.0
        for ci in range(n_seg):
            th0 = float(ci) * dth
            th1 = float(ci + 1) * dth
            x0i, y0i = r_in_v * cos(th0), r_in_v * sin(th0)
            x1i, y1i = r_in_v * cos(th1), r_in_v * sin(th1)
            x1o, y1o = r_out_v * cos(th1), r_out_v * sin(th1)
            x0o, y0o = r_out_v * cos(th0), r_out_v * sin(th0)
            verts = (
                f"{x0i:.6f} {y0i:.6f} 0.0 {x1i:.6f} {y1i:.6f} 0.0 "
                f"{x1o:.6f} {y1o:.6f} 0.0 {x0o:.6f} {y0o:.6f} 0.0 "
                f"{x0i:.6f} {y0i:.6f} {z_bot:.2f} {x1i:.6f} {y1i:.6f} {z_bot:.2f} "
                f"{x1o:.6f} {y1o:.6f} {z_bot:.2f} {x0o:.6f} {y0o:.6f} {z_bot:.2f}"
            )
            mname = f"sloped_pad_collar_mesh_{ci:02d}"
            ET.SubElement(asset, "mesh", name=mname, vertex=verts)
            ET.SubElement(
                world,
                "geom",
                name=f"sloped_pad_collar_{ci:02d}",
                type="mesh",
                mesh=mname,
                material="ground_mat",
                contype="8",
                conaffinity="0",
                friction=f"{gear.friction_coefficient:.4f} 0.005 0.0001",
                solref="0.006 1.0",
                solimp="0.95 0.99 0.001",
            )

    # Booster root body: origin at hull base (station = 0.0 m)
    init_base_z = -g.nozzle_station_m
    booster = ET.SubElement(world, "body", name="booster", pos=f"0 0 {init_base_z:.6f}")
    ET.SubElement(booster, "freejoint", name="booster_free")

    # Initial inertial placeholder (exact composite subtraction applied immediately after compile)
    ET.SubElement(
        booster,
        "inertial",
        pos=f"0 0 {mp.cg_station_m:.6f}",
        mass=f"{mp.total_mass_kg:.6f}",
        diaginertia=(
            f"{mp.inertia_diag_kg_m2[0]:.6f} "
            f"{mp.inertia_diag_kg_m2[1]:.6f} "
            f"{mp.inertia_diag_kg_m2[2]:.6f}"
        ),
    )

    # Booster hull and nozzle geoms (contype=2, conaffinity=1 -> collides with ground only)
    ET.SubElement(
        booster,
        "geom",
        name="booster_hull",
        type="cylinder",
        fromto=f"0 0 0 0 0 {g.body_length_m:.4f}",
        size=f"{g.body_radius_m:.4f}",
        material="hull_mat",
        contype="2",
        conaffinity="1",
        friction="0.6 0.005 0.0001",
        solref="0.01 1.0",
    )
    ET.SubElement(
        booster,
        "geom",
        name="booster_nozzle",
        type="cylinder",
        fromto=f"0 0 {g.nozzle_station_m:.4f} 0 0 0",
        size=f"{g.nozzle_radius_m:.4f}",
        material="dark_mat",
        contype="2",
        conaffinity="1",
        friction="0.6 0.005 0.0001",
        solref="0.01 1.0",
    )
    # Visual-only upper stage fairing (toggled via alpha in viewer when detached)
    ET.SubElement(
        booster,
        "geom",
        name="upper_stage_visual",
        type="cylinder",
        fromto=f"0 0 {g.body_length_m:.4f} 0 0 {g.body_length_m + g.upper_length_m:.4f}",
        size=f"{g.body_radius_m:.4f}",
        rgba="0.86 0.88 0.92 0.85" if upper_attached else "0.86 0.88 0.92 0.0",
        contype="0",
        conaffinity="0",
    )

    # 4 Independent hinged grid fins at z = 22.4 m (+X, -X, +Y, -Y)
    fin_lim_rad = radians(fins.deflection_limit_deg)
    for name, (ux, uy) in zip(FIN_NAMES, FIN_UNIT_DIRS, strict=True):
        root_x = ux * g.body_radius_m
        root_y = uy * g.body_radius_m
        fin_body = ET.SubElement(
            booster,
            "body",
            name=name,
            pos=f"{root_x:.4f} {root_y:.4f} {fins.station_m:.4f}",
        )
        ET.SubElement(
            fin_body,
            "inertial",
            pos="0 0 0",
            mass=f"{FIN_BODY_MASS_KG:.6f}",
            diaginertia=(
                f"{FIN_BODY_INERTIA_KG_M2:.6f} "
                f"{FIN_BODY_INERTIA_KG_M2:.6f} "
                f"{FIN_BODY_INERTIA_KG_M2:.6f}"
            ),
        )
        # Hinge rotates around the fin's radial mounting axis (ux, uy, 0)
        ET.SubElement(
            fin_body,
            "joint",
            name=f"{name}_hinge",
            type="hinge",
            axis=f"{ux:.4f} {uy:.4f} 0",
            limited="true",
            range=f"{-fin_lim_rad:.6f} {fin_lim_rad:.6f}",
            damping="0.0",
        )
        # Visual fin paddle (approx 1.2 m span x 1.25 m chord = 1.5 m^2)
        cx = ux * 0.60
        cy = uy * 0.60
        sx = 0.60 if abs(ux) > 0.5 else 0.05
        sy = 0.60 if abs(uy) > 0.5 else 0.05
        ET.SubElement(
            fin_body,
            "geom",
            name=f"{name}_geom",
            type="box",
            pos=f"{cx:.4f} {cy:.4f} 0",
            size=f"{sx:.4f} {sy:.4f} 0.625",
            material="fin_mat",
            contype="0",
            conaffinity="0",
        )

    # 4 Telescoping landing-leg struts (+X, -X, +Y, -Y)
    span = g.body_radius_m + dep * (gear.half_span_m - g.body_radius_m)
    foot_center_z = (1.0 - dep) * g.gear_retracted_station_m + dep * (
        gear.foot_station_m + FOOT_RADIUS_M
    )
    leg_contype = "4" if gear_deployed else "0"
    leg_conaffinity = "1" if gear_deployed else "0"
    k_leg = gear.per_leg_stiffness_n_m if gear_deployed else 0.0
    c_leg = gear.per_leg_damping_n_s_m if gear_deployed else 0.0

    for name, (ux, uy) in zip(LEG_NAMES, LEG_UNIT_DIRS, strict=True):
        leg_x = ux * span
        leg_y = uy * span
        leg_body = ET.SubElement(
            booster,
            "body",
            name=name,
            pos=f"{leg_x:.4f} {leg_y:.4f} {foot_center_z:.4f}",
        )
        ET.SubElement(
            leg_body,
            "inertial",
            pos="0 0 0",
            mass=f"{FOOT_BODY_MASS_KG:.6f}",
            diaginertia=(
                f"{FOOT_BODY_INERTIA_KG_M2:.6f} "
                f"{FOOT_BODY_INERTIA_KG_M2:.6f} "
                f"{FOOT_BODY_INERTIA_KG_M2:.6f}"
            ),
        )
        # Telescoping upward slide axis (+z_b): positive qpos == upward strut compression stroke
        ET.SubElement(
            leg_body,
            "joint",
            name=f"{name}_slide",
            type="slide",
            axis="0 0 1",
            limited="true",
            range=f"0.0 {gear.max_leg_stroke_m:.4f}",
            stiffness=f"{k_leg:.4f}",
            damping=f"{c_leg:.4f}",
            springref="0.0",
            solreflimit="0.006 1.0",
            solimplimit="0.95 0.99 0.001",
        )
        # Footpad contact sphere (bottom sits at foot_center_z - FOOT_RADIUS_M == foot_station_m)
        ET.SubElement(
            leg_body,
            "geom",
            name=f"{name}_foot",
            type="sphere",
            pos="0 0 0",
            size=f"{FOOT_RADIUS_M:.4f}",
            material="leg_mat",
            contype=leg_contype,
            conaffinity=leg_conaffinity,
            friction=f"{gear.friction_coefficient:.4f} 0.005 0.0001",
            solref="0.006 1.0",
            solimp="0.95 0.99 0.001",
        )
        # Visual strut shaft linking footpad toward booster anchor
        ET.SubElement(
            leg_body,
            "geom",
            name=f"{name}_strut_vis",
            type="capsule",
            fromto=f"0 0 0 {-ux * 1.2:.4f} {-uy * 1.2:.4f} 1.8",
            size="0.09",
            material="leg_mat",
            contype="0",
            conaffinity="0",
        )

    if asds_enabled:
        # High-inertia <freejoint> ASDS moving deck placed AFTER booster (zero booster qpos shift)
        # Origin sits at top-deck landing center; box geom extends downward [-2*half_thick, 0].
        ax, ay = float(asds_anchor_xy_m[0]), float(asds_anchor_xy_m[1])
        az = float(asds_deck_mean_z_m)
        hx = float(asds_deck_half_x_m)
        hy = float(asds_deck_half_y_m)
        hz = float(asds_deck_half_thickness_m)
        barge = ET.SubElement(world, "body", name="asds_deck", pos=f"{ax:.4f} {ay:.4f} {az:.4f}")
        ET.SubElement(barge, "freejoint", name="asds_free")
        ET.SubElement(
            barge,
            "inertial",
            pos="0 0 0",
            mass=f"{ASDS_BARGE_MASS_KG:.6e}",
            diaginertia=(
                f"{ASDS_BARGE_INERTIA_DIAG[0]:.6e} "
                f"{ASDS_BARGE_INERTIA_DIAG[1]:.6e} "
                f"{ASDS_BARGE_INERTIA_DIAG[2]:.6e}"
            ),
        )
        asds_contype = "8" if upper_attached else "1"
        asds_conaffinity = "0" if upper_attached else "6"
        deck_mu = (
            float(asds_deck_friction_mu)
            if asds_deck_friction_mu is not None
            else float(gear.friction_coefficient)
        )
        asds_geom_attrs: dict[str, str] = {
            "name": "asds_deck_geom",
            "type": "box",
            "pos": f"0 0 {-hz:.4f}",
            "size": f"{hx:.4f} {hy:.4f} {hz:.4f}",
            "material": "pad_mat",
            "contype": asds_contype,
            "conaffinity": asds_conaffinity,
            "friction": f"{deck_mu:.4f} 0.005 0.0001",
            "solref": "0.006 1.0",
            "solimp": "0.95 0.99 0.001",
        }
        if abs(deck_mu - float(gear.friction_coefficient)) > 1e-6:
            # Override MuJoCo default max(geom1, geom2) friction combiner so wet deck mu applies
            asds_geom_attrs["priority"] = "1"
        ET.SubElement(barge, "geom", **asds_geom_attrs)

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def compile_dm100_model(
    vehicle: DM100VehicleConfig | None = None,
    *,
    timestep_s: float = 0.01,
    gear_deployed: bool = False,
    upper_attached: bool = True,
    sloped_pad_enabled: bool = False,
    pad_slope_deg: float = 0.0,
    pad_slope_azimuth_deg: float = 0.0,
    pad_radius_m: float = 15.0,
    asds_enabled: bool = False,
    asds_anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0),
    asds_deck_mean_z_m: float = 4.0,
    asds_deck_half_x_m: float = 45.0,
    asds_deck_half_y_m: float = 26.0,
    asds_deck_half_thickness_m: float = 1.75,
    asds_deck_friction_mu: float | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build and compile the DM100 3D MuJoCo model and data pair."""
    xml = build_dm100_mjcf_xml(
        vehicle,
        timestep_s=timestep_s,
        gear_deployed=gear_deployed,
        upper_attached=upper_attached,
        sloped_pad_enabled=sloped_pad_enabled,
        pad_slope_deg=pad_slope_deg,
        pad_slope_azimuth_deg=pad_slope_azimuth_deg,
        pad_radius_m=pad_radius_m,
        asds_enabled=asds_enabled,
        asds_anchor_xy_m=asds_anchor_xy_m,
        asds_deck_mean_z_m=asds_deck_mean_z_m,
        asds_deck_half_x_m=asds_deck_half_x_m,
        asds_deck_half_y_m=asds_deck_half_y_m,
        asds_deck_half_thickness_m=asds_deck_half_thickness_m,
        asds_deck_friction_mu=asds_deck_friction_mu,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def build_dm100_freeflight_mjcf_xml(
    vehicle: DM100VehicleConfig | None = None,
    *,
    timestep_s: float = 0.01,
    upper_attached: bool = True,
) -> str:
    """v8.2 T2.1A: Pure 6-DOF MuJoCo free-flight MJCF (`nq=7, nv=6, nefc=0, ngeom=0`).

    Identical single composite rigid-body RK4 dynamics to the full model whenever
    the rocket is airborne above 100 m with landing gear stowed (`gear_extension == 0`).
    """
    cfg = vehicle or DM100VehicleConfig()
    g = cfg.geometry
    init_mass = cfg.launch_mass_kg if upper_attached else cfg.booster_wet_mass_kg
    mp = mass_properties_3d(init_mass, 0.0, vehicle=cfg, upper_attached=upper_attached)

    root = ET.Element("mujoco", model="dm100_3d_freeflight")
    ET.SubElement(root, "compiler", angle="radian", coordinate="local", inertiafromgeom="false")
    ET.SubElement(
        root,
        "option",
        integrator="RK4",
        timestep=f"{timestep_s:.6f}",
        gravity="0 0 0",
        density="0",
        viscosity="0",
        solver="Newton",
        iterations="60",
        tolerance="1e-10",
    )
    ET.SubElement(root, "size", njmax="16", nconmax="4")

    world = ET.SubElement(root, "worldbody")
    init_base_z = -g.nozzle_station_m
    booster = ET.SubElement(world, "body", name="booster", pos=f"0 0 {init_base_z:.6f}")
    ET.SubElement(booster, "freejoint", name="booster_free")
    ET.SubElement(
        booster,
        "inertial",
        pos=f"0 0 {mp.cg_station_m:.6f}",
        mass=f"{mp.total_mass_kg:.6f}",
        diaginertia=(
            f"{mp.inertia_diag_kg_m2[0]:.6f} "
            f"{mp.inertia_diag_kg_m2[1]:.6f} "
            f"{mp.inertia_diag_kg_m2[2]:.6f}"
        ),
    )
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def compile_dm100_freeflight_model(
    vehicle: DM100VehicleConfig | None = None,
    *,
    timestep_s: float = 0.01,
    upper_attached: bool = True,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build and compile the pure 6-DOF MuJoCo free-flight model and data pair."""
    xml = build_dm100_freeflight_mjcf_xml(
        vehicle,
        timestep_s=timestep_s,
        upper_attached=upper_attached,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data
