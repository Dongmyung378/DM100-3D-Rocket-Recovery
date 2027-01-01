"""MuJoCo 6DOF rocket body mechanics, dynamic inertia updates, and 4-leg contact dynamics.

Phase 1 core provides:
  - Exact composite mass/COM/3-axis inertia updates (`mj_setConst`) subtracting child
    leg/fin masses so composite rigid-body inertia matches `mass_properties_3d()` exactly.
  - Altitude-varying gravity via `model.opt.gravity[2] = -fast_gravity(z)`.
  - Smooth landing-leg deployment + telescoping strut spring-damper activation.
  - Exact 4-leg 3D contact force/stroke/hull-collision readout and 5 s upright standing check.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import degrees, hypot, isfinite
from typing import Any

import mujoco
import numpy as np
from numpy.typing import ArrayLike, NDArray

from dm100_3d._backend import get_cpp_backend
from dm100_3d.config import (
    EARTH_RADIUS_M,
    G0,
    DM100VehicleConfig,
    DualTankGeometry,
    MassProperties3D,
    mass_properties_3d,
)
from dm100_3d.coords import (
    base_to_com_pos_enu,
    com_to_base_pos_enu,
    normalize_quat_wxyz,
    quat_to_rotmat,
    tilt_angle_rad,
)
from dm100_3d.interfaces import ContactSample3D
from dm100_3d.mjcf.builder import (
    ASDS_BARGE_INERTIA_DIAG,
    ASDS_BARGE_MASS_KG,
    FIN_BODY_INERTIA_KG_M2,
    FIN_BODY_MASS_KG,
    FIN_NAMES,
    FIN_UNIT_DIRS,
    FOOT_BODY_INERTIA_KG_M2,
    FOOT_BODY_MASS_KG,
    FOOT_RADIUS_M,
    LEG_NAMES,
    LEG_UNIT_DIRS,
    compile_dm100_freeflight_model,
    compile_dm100_model,
    compute_pad_orientation,
)


def fast_gravity(altitude_m: float) -> float:
    """Spherical-Earth altitude-varying gravitational acceleration [m/s^2]."""
    cpp = get_cpp_backend()
    if cpp is not None:
        return float(cpp.fast_gravity(float(altitude_m)))
    h = altitude_m if altitude_m > 0.0 else 0.0
    ratio = EARTH_RADIUS_M / (EARTH_RADIUS_M + h)
    return G0 * ratio * ratio


@dataclass(frozen=True, slots=True)
class DropTestResult:
    """Summary of a 3D MuJoCo 4-leg touchdown and 5 s upright settling test."""

    outcome: str
    standing_stable: bool
    touchdown_time_s: float | None
    final_time_s: float
    max_leg_stroke_m: float
    max_leg_force_n: float
    max_contact_load_g: float
    max_tilt_deg: float
    final_tilt_deg: float
    final_speed_m_s: float
    final_rate_deg_s: float
    body_ground_collision: bool
    legs_in_contact_final: tuple[bool, bool, bool, bool]
    final_leg_strokes_m: tuple[float, float, float, float]


class MuJoCoRocketBody:
    """Low-level 6DOF MuJoCo vehicle wrapper managing dynamic inertia and 4-leg contact."""

    def __init__(
        self,
        vehicle: DM100VehicleConfig | None = None,
        *,
        timestep_s: float = 0.01,
        gear_deployed: bool = False,
        upper_attached: bool = True,
        sloped_pad_enabled: bool = False,
        pad_slope_deg: float = 0.0,
        pad_slope_azimuth_deg: float = 0.0,
        pad_radius_m: float = 15.0,
        leg_stiffness_scale_4: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        asds_enabled: bool = False,
        asds_anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0),
        asds_deck_mean_z_m: float = 4.0,
        asds_deck_half_x_m: float = 45.0,
        asds_deck_half_y_m: float = 26.0,
        asds_deck_half_thickness_m: float = 1.75,
        asds_deck_friction_mu: float | None = None,
        use_crush_core_gear: bool = False,
        gear_crush_yield_m: float = 0.24,
        gear_crush_max_plastic_m: float = 0.25,
        use_hydraulic_lockout: bool = False,
        gear_lockout_delay_s: float = 0.45,
        gear_lockout_stiffness_mult: float = 2.8,
        gear_lockout_damping_mult: float = 1.5,
    ) -> None:
        self.vehicle = vehicle or DM100VehicleConfig()
        self.sloped_pad_enabled = bool(sloped_pad_enabled)
        self.pad_slope_deg = float(pad_slope_deg) if self.sloped_pad_enabled else 0.0
        self.pad_slope_azimuth_deg = (
            float(pad_slope_azimuth_deg) if self.sloped_pad_enabled else 0.0
        )
        self.pad_radius_m = float(pad_radius_m)
        self.leg_stiffness_scale_4 = tuple(float(v) for v in leg_stiffness_scale_4)
        self.use_crush_core_gear = bool(use_crush_core_gear)
        self.gear_crush_yield_m = float(gear_crush_yield_m)
        self.gear_crush_max_plastic_m = float(gear_crush_max_plastic_m)
        self.use_hydraulic_lockout = bool(use_hydraulic_lockout)
        self.gear_lockout_delay_s = float(gear_lockout_delay_s)
        self.gear_lockout_stiffness_mult = float(gear_lockout_stiffness_mult)
        self.gear_lockout_damping_mult = float(gear_lockout_damping_mult)
        self.leg_plastic_crush_m: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.lockout_blend: float = 0.0
        # v6.0.0 L5.2 / B22 per-leg bumpless collet latch state (zero 2.8x bounce kick)
        self.leg_collet_latched: list[bool] = [False, False, False, False]
        self.leg_latch_time_s: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.leg_latch_stroke_m: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.leg_latch_q0_m: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.leg_lockout_blend: list[float] = [0.0, 0.0, 0.0, 0.0]
        pad_n, pad_q = compute_pad_orientation(self.pad_slope_deg, self.pad_slope_azimuth_deg)
        self.pad_normal_enu = np.asarray(pad_n, dtype=np.float64)
        self.pad_quat_wxyz = np.asarray(pad_q, dtype=np.float64)

        self.asds_enabled = bool(asds_enabled)
        self.asds_deck_friction_mu = (
            float(asds_deck_friction_mu)
            if asds_deck_friction_mu is not None
            else float(self.vehicle.landing_gear.friction_coefficient)
        )
        self.asds_half_x_m = float(asds_deck_half_x_m)
        self.asds_half_y_m = float(asds_deck_half_y_m)
        self.asds_pos_enu = np.array(
            [float(asds_anchor_xy_m[0]), float(asds_anchor_xy_m[1]), float(asds_deck_mean_z_m)],
            dtype=np.float64,
        )
        self.asds_vel_enu = np.zeros(3, dtype=np.float64)
        self.asds_accel_enu = np.zeros(3, dtype=np.float64)
        self.asds_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.asds_omega_world = np.zeros(3, dtype=np.float64)
        self.asds_alpha_world = np.zeros(3, dtype=np.float64)
        self.asds_normal_enu = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.asds_rot_wb = np.eye(3, dtype=np.float64)

        self.model, self.data = compile_dm100_model(
            self.vehicle,
            timestep_s=timestep_s,
            gear_deployed=gear_deployed,
            upper_attached=upper_attached,
            sloped_pad_enabled=self.sloped_pad_enabled,
            pad_slope_deg=self.pad_slope_deg,
            pad_slope_azimuth_deg=self.pad_slope_azimuth_deg,
            pad_radius_m=self.pad_radius_m,
            asds_enabled=self.asds_enabled,
            asds_anchor_xy_m=asds_anchor_xy_m,
            asds_deck_mean_z_m=asds_deck_mean_z_m,
            asds_deck_half_x_m=self.asds_half_x_m,
            asds_deck_half_y_m=self.asds_half_y_m,
            asds_deck_half_thickness_m=asds_deck_half_thickness_m,
            asds_deck_friction_mu=self.asds_deck_friction_mu,
        )

        # Resolve MuJoCo element IDs once
        self.booster_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "booster")
        booster_jid = int(self.model.body_jntadr[self.booster_bid])
        self.booster_qpos_adr = int(self.model.jnt_qposadr[booster_jid])
        self.booster_dof_adr = int(self.model.jnt_dofadr[booster_jid])
        self.ground_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground_plane")
        self.sloped_pad_gid = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "sloped_pad_geom")
            if self.sloped_pad_enabled
            else -1
        )
        collar_list: list[int] = []
        if self.sloped_pad_enabled:
            for ci in range(24):
                cgid = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_GEOM, f"sloped_pad_collar_{ci:02d}"
                )
                if cgid >= 0:
                    collar_list.append(int(cgid))
        self.sloped_pad_collar_gids: tuple[int, ...] = tuple(collar_list)
        self.asds_bid = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "asds_deck")
            if self.asds_enabled
            else -1
        )
        self.asds_gid = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "asds_deck_geom")
            if self.asds_enabled
            else -1
        )
        if self.asds_bid >= 0:
            asds_jid = int(self.model.body_jntadr[self.asds_bid])
            self.asds_qpos_adr = int(self.model.jnt_qposadr[asds_jid])
            self.asds_dof_adr = int(self.model.jnt_dofadr[asds_jid])
        else:
            self.asds_qpos_adr = -1
            self.asds_dof_adr = -1
        gids = {self.ground_gid}
        if self.sloped_pad_gid >= 0:
            gids.add(self.sloped_pad_gid)
        gids.update(self.sloped_pad_collar_gids)
        if self.asds_gid >= 0:
            gids.add(self.asds_gid)
        self.ground_gids: frozenset[int] = frozenset(gids)
        self.hull_gids = frozenset(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("booster_hull", "booster_nozzle")
        )
        self.upper_vis_gid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "upper_stage_visual"
        )

        self.leg_bids = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in LEG_NAMES
        )
        self.leg_gids = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_foot")
            for name in LEG_NAMES
        )
        self.leg_jids = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_slide")
            for name in LEG_NAMES
        )
        self.leg_qpos_adrs = tuple(int(self.model.jnt_qposadr[j]) for j in self.leg_jids)
        self.leg_dof_adrs = tuple(int(self.model.jnt_dofadr[j]) for j in self.leg_jids)

        self.fin_bids = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in FIN_NAMES
        )
        self.fin_jids = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_hinge")
            for name in FIN_NAMES
        )
        self.fin_qpos_adrs = tuple(int(self.model.jnt_qposadr[j]) for j in self.fin_jids)
        self.fin_dof_adrs = tuple(int(self.model.jnt_dofadr[j]) for j in self.fin_jids)

        self._leg_gid_to_idx = {gid: idx for idx, gid in enumerate(self.leg_gids)}
        self._wrench_buf = np.zeros(6, dtype=np.float64)
        # Dedicated scratch MjData for mj_setConst so live simulation state is never reset
        self._const_data = mujoco.MjData(self.model)

        # v8.2 T2.1A: Pure 6-DOF MuJoCo free-flight model/data (`nq=7, nv=6, nefc=0, ngeom=0`)
        self._full_model = self.model
        self._full_data = self.data
        self._full_const_data = self._const_data
        self._full_booster_bid = self.booster_bid
        self._full_booster_qpos_adr = self.booster_qpos_adr
        self._full_booster_dof_adr = self.booster_dof_adr
        self.ff_model, self.ff_data = compile_dm100_freeflight_model(
            self.vehicle,
            timestep_s=timestep_s,
            upper_attached=upper_attached,
        )
        self._ff_const_data = mujoco.MjData(self.ff_model)
        self.ff_booster_bid = mujoco.mj_name2id(self.ff_model, mujoco.mjtObj.mjOBJ_BODY, "booster")
        self._using_ff: bool = False

        self.gear_extension: float = 1.0 if gear_deployed else 0.0
        self.upper_attached: bool = upper_attached
        self.struts_active: bool = gear_deployed
        init_mass = (
            self.vehicle.launch_mass_kg if upper_attached else self.vehicle.booster_wet_mass_kg
        )
        self.current_mass_props: MassProperties3D = self.update_mass_properties(
            init_mass,
            self.gear_extension,
            upper_attached=upper_attached,
            struts_active=gear_deployed,
        )

    def update_mass_properties(
        self,
        total_mass_kg: float,
        gear_extension: float,
        *,
        upper_attached: bool = False,
        airframe_mass_offset_kg: float = 0.0,
        inertia_scale: float = 1.0,
        inertia_roll_scale: float | None = None,
        dual_tank: bool = False,
        rcs_propellant_kg: float | None = None,
        dual_tank_geom: DualTankGeometry | None = None,
        struts_active: bool | None = None,
        m_lox_override_kg: float | None = None,
        m_ch4_override_kg: float | None = None,
    ) -> MassProperties3D:
        """Update booster mass, COM, 3-axis inertia, and leg deployment via `mj_setConst`.

        Subtracts exact child leg & fin mass/moments/parallel-axis inertia so the
        composite MuJoCo multibody matches `mass_properties_3d()` to machine precision.
        """
        cfg = self.vehicle
        dep = max(0.0, min(1.0, float(gear_extension)))
        self.gear_extension = dep
        self.upper_attached = upper_attached

        mp = mass_properties_3d(
            total_mass_kg,
            dep,
            vehicle=cfg,
            upper_attached=upper_attached,
            airframe_mass_offset_kg=airframe_mass_offset_kg,
            inertia_scale=inertia_scale,
            inertia_roll_scale=inertia_roll_scale,
            dual_tank=dual_tank,
            rcs_propellant_kg=rcs_propellant_kg,
            dual_tank_geom=dual_tank_geom,
            m_lox_override_kg=m_lox_override_kg,
            m_ch4_override_kg=m_ch4_override_kg,
        )

        # Update leg mount positions and contact/spring activation
        active = self.struts_active if struts_active is None else bool(struts_active)
        if dep < 0.5:
            active = False
        self.struts_active = active

        if self._using_ff:
            self.ff_model.body_mass[self.ff_booster_bid] = mp.total_mass_kg
            self.ff_model.body_ipos[self.ff_booster_bid] = (0.0, 0.0, mp.cg_station_m)
            self.ff_model.body_inertia[self.ff_booster_bid] = (
                mp.inertia_diag_kg_m2[0],
                mp.inertia_diag_kg_m2[1],
                mp.inertia_diag_kg_m2[2],
            )
            mujoco.mj_setConst(self.ff_model, self._ff_const_data)
            self.current_mass_props = mp
            return mp

        self._apply_mass_props_to_full_model(mp, dep, upper_attached, active)
        self.current_mass_props = mp
        return mp

    def _apply_mass_props_to_full_model(
        self,
        mp: MassProperties3D,
        dep: float,
        upper_attached: bool,
        active: bool,
    ) -> None:
        cfg = self.vehicle
        g = cfg.geometry
        gear = cfg.landing_gear
        fins = cfg.fins
        fm = self._full_model
        span = g.body_radius_m + dep * (gear.half_span_m - g.body_radius_m)
        foot_z = (1.0 - dep) * g.gear_retracted_station_m + dep * (
            gear.foot_station_m + FOOT_RADIUS_M
        )

        child_mass = 0.0
        child_z_mom = 0.0
        child_ixx = 0.0
        child_iyy = 0.0
        child_izz = 0.0
        cg_tot = mp.cg_station_m

        k_mult = 1.0 + (self.gear_lockout_stiffness_mult - 1.0) * self.lockout_blend
        c_mult = 1.0 + (self.gear_lockout_damping_mult - 1.0) * self.lockout_blend

        for i, (bid, gid, jid, dof_adr) in enumerate(
            zip(self.leg_bids, self.leg_gids, self.leg_jids, self.leg_dof_adrs, strict=True)
        ):
            ux, uy = LEG_UNIT_DIRS[i]
            lx, ly, lz = ux * span, uy * span, foot_z
            fm.body_pos[bid] = (lx, ly, lz)
            fm.geom_contype[gid] = 4 if active else 0
            fm.geom_conaffinity[gid] = 1 if active else 0
            fm.jnt_range[jid] = (0.0, gear.max_leg_stroke_m if active else 1e-6)
            k_m_i = (
                1.0 + (self.gear_lockout_stiffness_mult - 1.0) * self.leg_lockout_blend[i]
                if (cfg.use_v60_core_physics and self.leg_collet_latched[i])
                else k_mult
            )
            c_m_i = (
                1.0 + (self.gear_lockout_damping_mult - 1.0) * self.leg_lockout_blend[i]
                if (cfg.use_v60_core_physics and self.leg_collet_latched[i])
                else c_mult
            )
            fm.jnt_stiffness[jid] = (
                gear.per_leg_stiffness_n_m * self.leg_stiffness_scale_4[i] * k_m_i
                if active
                else 0.0
            )
            fm.dof_damping[dof_adr] = gear.per_leg_damping_n_s_m * c_m_i if active else 0.0
            if active and cfg.use_v60_core_physics and self.leg_collet_latched[i]:
                fm.qpos_spring[self.leg_qpos_adrs[i]] = self.leg_latch_stroke_m[i] - (
                    self.leg_latch_stroke_m[i] - self.leg_latch_q0_m[i]
                ) / max(k_m_i, 1.0)
            elif active and self.use_crush_core_gear:
                fm.qpos_spring[self.leg_qpos_adrs[i]] = self.leg_plastic_crush_m[i]

            dz = lz - cg_tot
            child_mass += FOOT_BODY_MASS_KG
            child_z_mom += FOOT_BODY_MASS_KG * lz
            child_ixx += FOOT_BODY_INERTIA_KG_M2 + FOOT_BODY_MASS_KG * (ly * ly + dz * dz)
            child_iyy += FOOT_BODY_INERTIA_KG_M2 + FOOT_BODY_MASS_KG * (lx * lx + dz * dz)
            child_izz += FOOT_BODY_INERTIA_KG_M2 + FOOT_BODY_MASS_KG * (lx * lx + ly * ly)

        for i, _bid in enumerate(self.fin_bids):
            ux, uy = FIN_UNIT_DIRS[i]
            fx, fy, fz = ux * g.body_radius_m, uy * g.body_radius_m, fins.station_m
            dz = fz - cg_tot
            child_mass += FIN_BODY_MASS_KG
            child_z_mom += FIN_BODY_MASS_KG * fz
            child_ixx += FIN_BODY_INERTIA_KG_M2 + FIN_BODY_MASS_KG * (fy * fy + dz * dz)
            child_iyy += FIN_BODY_INERTIA_KG_M2 + FIN_BODY_MASS_KG * (fx * fx + dz * dz)
            child_izz += FIN_BODY_INERTIA_KG_M2 + FIN_BODY_MASS_KG * (fx * fx + fy * fy)

        m_booster = mp.total_mass_kg - child_mass
        if m_booster <= 1.0:
            raise ValueError(f"Invalid booster residual mass: {m_booster}")
        cg_booster = (mp.total_mass_kg * cg_tot - child_z_mom) / m_booster
        dz_b = cg_booster - cg_tot

        ixx_b = mp.inertia_diag_kg_m2[0] - child_ixx - m_booster * dz_b * dz_b
        iyy_b = mp.inertia_diag_kg_m2[1] - child_iyy - m_booster * dz_b * dz_b
        izz_b = mp.inertia_diag_kg_m2[2] - child_izz
        if min(ixx_b, iyy_b, izz_b) <= 1.0:
            raise ValueError(
                f"Non-positive booster residual inertia: ({ixx_b:.2f}, {iyy_b:.2f}, {izz_b:.2f})"
            )

        fbid = self._full_booster_bid
        fm.body_mass[fbid] = m_booster
        fm.body_ipos[fbid] = (0.0, 0.0, cg_booster)
        fm.body_inertia[fbid] = (ixx_b, iyy_b, izz_b)
        fm.geom_rgba[self.upper_vis_gid, 3] = 0.85 if upper_attached else 0.0

        mujoco.mj_setConst(fm, self._full_const_data)

    def set_freeflight_mode(self, enable: bool) -> None:
        """v8.2 T2.1A: Switch between full contact mjModel and 6-DOF free-flight mjModel."""
        want = bool(enable)
        if want == self._using_ff:
            return
        fqa = self._full_booster_qpos_adr
        fda = self._full_booster_dof_adr
        if want:
            self.ff_data.qpos[0:7] = self._full_data.qpos[fqa : fqa + 7]
            self.ff_data.qvel[0:6] = self._full_data.qvel[fda : fda + 6]
            self.ff_data.time = self._full_data.time
            mp = self.current_mass_props
            self.ff_model.body_mass[self.ff_booster_bid] = mp.total_mass_kg
            self.ff_model.body_ipos[self.ff_booster_bid] = (0.0, 0.0, mp.cg_station_m)
            self.ff_model.body_inertia[self.ff_booster_bid] = (
                mp.inertia_diag_kg_m2[0],
                mp.inertia_diag_kg_m2[1],
                mp.inertia_diag_kg_m2[2],
            )
            mujoco.mj_setConst(self.ff_model, self._ff_const_data)
            mujoco.mj_forward(self.ff_model, self.ff_data)
            self.model = self.ff_model
            self.data = self.ff_data
            self._const_data = self._ff_const_data
            self.booster_bid = self.ff_booster_bid
            self.booster_qpos_adr = 0
            self.booster_dof_adr = 0
            self._using_ff = True
        else:
            self._full_data.qpos[fqa : fqa + 7] = self.ff_data.qpos[0:7]
            self._full_data.qvel[fda : fda + 6] = self.ff_data.qvel[0:6]
            self._full_data.time = self.ff_data.time
            for qadr, dadr in zip(self.leg_qpos_adrs, self.leg_dof_adrs, strict=True):
                self._full_data.qpos[qadr] = 0.0
                self._full_data.qvel[dadr] = 0.0
            self.model = self._full_model
            self.data = self._full_data
            self._const_data = self._full_const_data
            self.booster_bid = self._full_booster_bid
            self.booster_qpos_adr = fqa
            self.booster_dof_adr = fda
            self._using_ff = False
            self._apply_mass_props_to_full_model(
                self.current_mass_props,
                self.gear_extension,
                self.upper_attached,
                self.struts_active,
            )
            mujoco.mj_forward(self._full_model, self._full_data)

    def set_pose_from_com(
        self,
        pos_com_enu_m: ArrayLike,
        vel_com_enu_m_s: ArrayLike,
        quat_wxyz: ArrayLike,
        omega_body_rad_s: ArrayLike,
        *,
        fin_deflections_rad: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ) -> None:
        """Initialize rigid-body state from composite COM position/velocity and attitude."""
        q = normalize_quat_wxyz(quat_wxyz, canonical=True)
        r_wb = quat_to_rotmat(q)
        omega_b = np.asarray(omega_body_rad_s, dtype=np.float64).reshape(3)
        v_com = np.asarray(vel_com_enu_m_s, dtype=np.float64).reshape(3)
        cg_m = self.current_mass_props.cg_station_m

        # Hull base (joint origin) position & velocity from rigid-body kinematics:
        #   p_base = p_com - R * [0, 0, cg]
        #   v_base = v_com - R * (omega_b x [0, 0, cg])
        p_base = com_to_base_pos_enu(pos_com_enu_m, q, cg_m)
        r_cg_b = np.array([0.0, 0.0, cg_m], dtype=np.float64)
        v_base = v_com - r_wb @ np.cross(omega_b, r_cg_b)

        qa = self.booster_qpos_adr
        da = self.booster_dof_adr
        self.data.qpos[qa : qa + 3] = p_base
        self.data.qpos[qa + 3 : qa + 7] = q
        self.data.qvel[da : da + 3] = v_base
        self.data.qvel[da + 3 : da + 6] = omega_b

        if not self._using_ff:
            for idx, (qadr, dadr) in enumerate(
                zip(self.fin_qpos_adrs, self.fin_dof_adrs, strict=True)
            ):
                self.data.qpos[qadr] = float(fin_deflections_rad[idx])
                self.data.qvel[dadr] = 0.0
            for qadr, dadr in zip(self.leg_qpos_adrs, self.leg_dof_adrs, strict=True):
                self.data.qpos[qadr] = 0.0
                self.data.qvel[dadr] = 0.0

        mujoco.mj_forward(self.model, self.data)

    def sync_kinematic_fins(
        self,
        fin_deflections_rad: tuple[float, float, float, float],
        fin_rates_rad_s: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ) -> None:
        """Set hinge positions/velocities of the 4 visual grid fins."""
        if self._using_ff:
            return
        for i, (qadr, dadr) in enumerate(zip(self.fin_qpos_adrs, self.fin_dof_adrs, strict=True)):
            self.data.qpos[qadr] = float(fin_deflections_rad[i])
            self.data.qvel[dadr] = float(fin_rates_rad_s[i])

    def lock_stowed_legs(self) -> None:
        """Hold stowed leg slide joints at zero when struts are inactive."""
        if self._using_ff:
            return
        if not self.struts_active:
            for qadr, dadr in zip(self.leg_qpos_adrs, self.leg_dof_adrs, strict=True):
                self.data.qpos[qadr] = 0.0
                self.data.qvel[dadr] = 0.0

    def get_base_pose(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return (base_pos_enu_m, quat_wxyz) of the booster geometric hull base."""
        qa = self.booster_qpos_adr
        return (
            np.array(self.data.qpos[qa : qa + 3], dtype=np.float64),
            normalize_quat_wxyz(self.data.qpos[qa + 3 : qa + 7], canonical=True),
        )

    def get_com_state(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return (pos_com_enu_m, vel_com_enu_m_s, quat_wxyz, omega_body_rad_s)."""
        cg_m = self.current_mass_props.cg_station_m
        qa = self.booster_qpos_adr
        da = self.booster_dof_adr
        cpp = get_cpp_backend()
        if cpp is not None:
            qpos = self.data.qpos
            qvel = self.data.qvel
            omega_b = np.array(qvel[da + 3 : da + 6], dtype=np.float64)
            p_com, v_com, q = cpp.com_state_from_base(
                qpos[qa : qa + 3], qpos[qa + 3 : qa + 7], qvel[da : da + 3], omega_b, float(cg_m)
            )
            return p_com, v_com, q, omega_b
        p_base, q = self.get_base_pose()
        v_base = np.array(self.data.qvel[da : da + 3], dtype=np.float64)
        omega_b = np.array(self.data.qvel[da + 3 : da + 6], dtype=np.float64)
        p_com = base_to_com_pos_enu(p_base, q, cg_m)
        r_wb = quat_to_rotmat(q)
        v_com = v_base + r_wb @ np.cross(omega_b, np.array([0.0, 0.0, cg_m], dtype=np.float64))
        return p_com, v_com, q, omega_b

    def measure_composite_mass_properties(
        self,
    ) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
        """Audit actual composite (total_mass, com_body_m, inertia_body_3x3) from MuJoCo model."""
        if self._using_ff:
            bid = self.ff_booster_bid
            return (
                float(self.ff_model.body_mass[bid]),
                np.array(self.ff_model.body_ipos[bid], dtype=np.float64),
                np.diag(self.ff_model.body_inertia[bid]),
            )
        body_ids = (self.booster_bid, *self.leg_bids, *self.fin_bids)
        total_mass = float(sum(self.model.body_mass[b] for b in body_ids))
        com_b = np.zeros(3, dtype=np.float64)
        for b in body_ids:
            m_b = float(self.model.body_mass[b])
            p_b = (
                np.array(self.model.body_ipos[b], dtype=np.float64)
                if b == self.booster_bid
                else np.array(self.model.body_pos[b] + self.model.body_ipos[b], dtype=np.float64)
            )
            com_b += m_b * p_b
        com_b /= total_mass

        inertia = np.zeros((3, 3), dtype=np.float64)
        for b in body_ids:
            m_b = float(self.model.body_mass[b])
            p_b = (
                np.array(self.model.body_ipos[b], dtype=np.float64)
                if b == self.booster_bid
                else np.array(self.model.body_pos[b] + self.model.body_ipos[b], dtype=np.float64)
            )
            r = p_b - com_b
            inertia += np.diag(self.model.body_inertia[b])
            inertia += m_b * (float(r @ r) * np.eye(3) - np.outer(r, r))
        return total_mass, com_b, inertia

    def sample_contact(self) -> ContactSample3D:
        """Read 4-leg ground normal forces, strut strokes, hull collisions, and contact load [g]."""
        if self._using_ff:
            return ContactSample3D()
        ncon = int(self.data.ncon)
        if ncon == 0:
            strokes = tuple(max(0.0, float(self.data.qpos[adr])) for adr in self.leg_qpos_adrs)
            return ContactSample3D(
                force_world_n=(0.0, 0.0, 0.0),
                torque_body_nm=(0.0, 0.0, 0.0),
                leg_normal_n=(0.0, 0.0, 0.0, 0.0),
                leg_stroke_m=(strokes[0], strokes[1], strokes[2], strokes[3]),
                leg_in_contact=(False, False, False, False),
                any_contact=False,
                body_ground_collision=False,
                contact_load_g=0.0,
            )
        leg_normals = [0.0, 0.0, 0.0, 0.0]
        leg_contact = [False, False, False, False]
        hull_collision = False
        asds_contact = False
        ocean_contact = False
        net_force_world = np.zeros(3, dtype=np.float64)
        net_torque_world = np.zeros(3, dtype=np.float64)
        p_com, _, q, _ = self.get_com_state()

        for c_idx in range(ncon):
            con = self.data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in self.ground_gids:
                surf_gid = g1
                other = g2
                sign = 1.0
            elif g2 in self.ground_gids:
                surf_gid = g2
                other = g1
                sign = -1.0
            else:
                continue

            if other in self.hull_gids:
                hull_collision = True
            if self.asds_gid >= 0 and surf_gid == self.asds_gid:
                asds_contact = True
            elif self.asds_enabled and surf_gid == self.ground_gid:
                ocean_contact = True

            mujoco.mj_contactForce(self.model, self.data, c_idx, self._wrench_buf)
            # Contact frame rows: [normal, tangent1, tangent2] pointing from geom1 -> geom2
            c_frame = con.frame.reshape(3, 3)
            f_world = sign * (c_frame.T @ self._wrench_buf[:3])
            net_force_world += f_world
            arm = np.asarray(con.pos, dtype=np.float64) - p_com
            net_torque_world += np.cross(arm, f_world)

            leg_idx = self._leg_gid_to_idx.get(other)
            if leg_idx is not None:
                fn = max(0.0, float(self._wrench_buf[0]))
                leg_normals[leg_idx] += fn
                if fn > 1.0 or float(con.dist) <= 1e-4:
                    leg_contact[leg_idx] = True

        strokes = tuple(max(0.0, float(self.data.qpos[adr])) for adr in self.leg_qpos_adrs)
        any_contact = any(leg_contact) or hull_collision
        r_wb = quat_to_rotmat(q)
        torque_body = r_wb.T @ net_torque_world

        # Measure net ground reaction load normalized by total booster weight [g]
        mass = max(self.current_mass_props.total_mass_kg, 1.0)
        load_g = float(np.linalg.norm(net_force_world)) / (mass * G0) if any_contact else 0.0

        return ContactSample3D(
            force_world_n=(
                float(net_force_world[0]),
                float(net_force_world[1]),
                float(net_force_world[2]),
            ),
            torque_body_nm=(float(torque_body[0]), float(torque_body[1]), float(torque_body[2])),
            leg_normal_n=(leg_normals[0], leg_normals[1], leg_normals[2], leg_normals[3]),
            leg_stroke_m=(strokes[0], strokes[1], strokes[2], strokes[3]),
            leg_in_contact=(leg_contact[0], leg_contact[1], leg_contact[2], leg_contact[3]),
            any_contact=any_contact,
            body_ground_collision=hull_collision,
            contact_load_g=load_g,
            asds_deck_contact=asds_contact,
            ocean_ground_contact=ocean_contact,
        )

    def update_ground_surface(self, *, upper_attached: bool, pos_xy_m: tuple[float, float]) -> None:
        """Activate finite 15 m sloped pad post-separation while keeping outer terrain at z = 0."""
        if not self.sloped_pad_enabled or self.sloped_pad_gid < 0:
            return
        fm = self._full_model
        if upper_attached:
            # Flat z=0 launchpad during ascent (prevents t=0 nozzle penetration);
            # bit 3 (8) keeps geom compiled as colliding while matching neither hull nor legs.
            fm.geom_contype[self.ground_gid] = 1
            fm.geom_conaffinity[self.ground_gid] = 7
            fm.geom_contype[self.sloped_pad_gid] = 8
            fm.geom_conaffinity[self.sloped_pad_gid] = 0
            for cgid in self.sloped_pad_collar_gids:
                fm.geom_contype[cgid] = 8
                fm.geom_conaffinity[cgid] = 0
            return
        r_xy = hypot(float(pos_xy_m[0]), float(pos_xy_m[1]))
        # Partitioned single-contact geometry (zero void, zero phantom floor, 1x stiffness):
        # - r_xy < pad_radius + 6 m (21 m): all 4 legs lie within r < 26.3 m (< 35 m collar),
        #   so sloped_pad (r<=15) + 24-wedge collar (r in [15,35]) are ON and ground_plane is OFF.
        # - r_xy >= pad_radius + 6 m (21 m): all 4 legs lie strictly outside r > 15 m,
        #   so infinite flat z=0 ground_plane is ON and sloped_pad + collar are OFF.
        if r_xy < self.pad_radius_m + 6.0:
            fm.geom_contype[self.sloped_pad_gid] = 1
            fm.geom_conaffinity[self.sloped_pad_gid] = 7
            for cgid in self.sloped_pad_collar_gids:
                fm.geom_contype[cgid] = 1
                fm.geom_conaffinity[cgid] = 7
            fm.geom_contype[self.ground_gid] = 8
            fm.geom_conaffinity[self.ground_gid] = 0
        else:
            fm.geom_contype[self.sloped_pad_gid] = 8
            fm.geom_conaffinity[self.sloped_pad_gid] = 0
            for cgid in self.sloped_pad_collar_gids:
                fm.geom_contype[cgid] = 8
                fm.geom_conaffinity[cgid] = 0
            fm.geom_contype[self.ground_gid] = 1
            fm.geom_conaffinity[self.ground_gid] = 7

    def set_asds_state(
        self,
        *,
        pos_enu_m: ArrayLike,
        vel_enu_m_s: ArrayLike,
        accel_enu_m_s2: ArrayLike,
        quat_wxyz: ArrayLike,
        omega_world_rad_s: ArrayLike,
        alpha_world_rad_s2: ArrayLike,
        upper_attached: bool,
        booster_xy_m: tuple[float, float] | None = None,
    ) -> None:
        """Update prescribed 6DOF ASDS barge state and toggle collision masks cleanly."""
        if not self.asds_enabled or self.asds_bid < 0:
            return
        self.asds_pos_enu = np.asarray(pos_enu_m, dtype=np.float64).reshape(3)
        self.asds_vel_enu = np.asarray(vel_enu_m_s, dtype=np.float64).reshape(3)
        self.asds_accel_enu = np.asarray(accel_enu_m_s2, dtype=np.float64).reshape(3)
        self.asds_quat_wxyz = normalize_quat_wxyz(quat_wxyz, canonical=True)
        self.asds_omega_world = np.asarray(omega_world_rad_s, dtype=np.float64).reshape(3)
        self.asds_alpha_world = np.asarray(alpha_world_rad_s2, dtype=np.float64).reshape(3)
        self.asds_rot_wb = quat_to_rotmat(self.asds_quat_wxyz)
        self.asds_normal_enu = np.array(
            [self.asds_rot_wb[0, 2], self.asds_rot_wb[1, 2], self.asds_rot_wb[2, 2]],
            dtype=np.float64,
        )

        fm = self._full_model
        if upper_attached:
            fm.geom_contype[self.ground_gid] = 1
            fm.geom_conaffinity[self.ground_gid] = 6
            fm.geom_contype[self.asds_gid] = 8
            fm.geom_conaffinity[self.asds_gid] = 0
        else:
            fm.geom_contype[self.asds_gid] = 1
            fm.geom_conaffinity[self.asds_gid] = 6
            inside_deck = False
            if booster_xy_m is not None:
                dx = float(booster_xy_m[0]) - float(self.asds_pos_enu[0])
                dy = float(booster_xy_m[1]) - float(self.asds_pos_enu[1])
                lx = self.asds_rot_wb[0, 0] * dx + self.asds_rot_wb[1, 0] * dy
                ly = self.asds_rot_wb[0, 1] * dx + self.asds_rot_wb[1, 1] * dy
                inside_deck = (
                    abs(lx) < self.asds_half_x_m - 0.5 and abs(ly) < self.asds_half_y_m - 0.5
                )
            if inside_deck:
                fm.geom_contype[self.ground_gid] = 8
                fm.geom_conaffinity[self.ground_gid] = 0
            else:
                fm.geom_contype[self.ground_gid] = 1
                fm.geom_conaffinity[self.ground_gid] = 6

    def surface_height_and_normal(
        self, x_m: float, y_m: float, *, upper_attached: bool
    ) -> tuple[float, NDArray[np.float64]]:
        """Return exact local ground/deck elevation `z_surf(x, y)` and unit normal in ENU."""
        if upper_attached:
            return 0.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if self.asds_enabled:
            dx = float(x_m) - float(self.asds_pos_enu[0])
            dy = float(y_m) - float(self.asds_pos_enu[1])
            lx = self.asds_rot_wb[0, 0] * dx + self.asds_rot_wb[1, 0] * dy
            ly = self.asds_rot_wb[0, 1] * dx + self.asds_rot_wb[1, 1] * dy
            if abs(lx) <= self.asds_half_x_m and abs(ly) <= self.asds_half_y_m:
                nx, ny, nz = (
                    float(self.asds_normal_enu[0]),
                    float(self.asds_normal_enu[1]),
                    float(self.asds_normal_enu[2]),
                )
                z_surf = float(self.asds_pos_enu[2]) - (nx * dx + ny * dy) / max(nz, 1e-6)
                return float(z_surf), self.asds_normal_enu.copy()
            return 0.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if (not self.sloped_pad_enabled) or hypot(float(x_m), float(y_m)) > self.pad_radius_m:
            return 0.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)
        nx, ny, nz = (
            float(self.pad_normal_enu[0]),
            float(self.pad_normal_enu[1]),
            float(self.pad_normal_enu[2]),
        )
        z_surf = -(nx * float(x_m) + ny * float(y_m)) / max(nz, 1e-6)
        return float(z_surf), self.pad_normal_enu.copy()

    def step_physics(
        self,
        *,
        dt_s: float,
        force_world_n: ArrayLike = (0.0, 0.0, 0.0),
        torque_world_nm: ArrayLike = (0.0, 0.0, 0.0),
        altitude_for_gravity_m: float | None = None,
        gravity_m_s2: float | None = None,
        p_com_enu_m: ArrayLike | None = None,
    ) -> None:
        """Advance MuJoCo RK4 physics by one step `dt_s` with world force/torque at COM."""
        self.model.opt.timestep = float(dt_s)
        if gravity_m_s2 is not None:
            g_mag = float(gravity_m_s2)
        else:
            z_grav = (
                float(self.data.xipos[self.booster_bid, 2])
                if altitude_for_gravity_m is None
                else float(altitude_for_gravity_m)
            )
            g_mag = fast_gravity(z_grav)
        self.model.opt.gravity[0] = 0.0
        self.model.opt.gravity[1] = 0.0
        self.model.opt.gravity[2] = -g_mag

        self.data.xfrc_applied[:] = 0.0
        fx, fy, fz = float(force_world_n[0]), float(force_world_n[1]), float(force_world_n[2])
        tx, ty, tz = float(torque_world_nm[0]), float(torque_world_nm[1]), float(torque_world_nm[2])
        # Shift wrench from composite COM to booster_bid COM (xipos) so pure COM forces
        # create zero parasitic torque from the small offset between booster_bid and composite COM
        p_com = self.get_com_state()[0] if p_com_enu_m is None else p_com_enu_m
        xipos = self.data.xipos[self.booster_bid]
        dx = float(p_com[0]) - float(xipos[0])
        dy = float(p_com[1]) - float(xipos[1])
        dz = float(p_com[2]) - float(xipos[2])
        xfrc = self.data.xfrc_applied[self.booster_bid]
        xfrc[0] = fx
        xfrc[1] = fy
        xfrc[2] = fz
        xfrc[3] = tx + (dy * fz - dz * fy)
        xfrc[4] = ty + (dz * fx - dx * fz)
        xfrc[5] = tz + (dx * fy - dy * fx)

        if (not self._using_ff) and self.asds_enabled and self.asds_bid >= 0:
            aqa = self.asds_qpos_adr
            ada = self.asds_dof_adr
            self.data.qpos[aqa : aqa + 3] = self.asds_pos_enu
            self.data.qpos[aqa + 3 : aqa + 7] = self.asds_quat_wxyz
            r_wb = self.asds_rot_wb
            om_b = r_wb.T @ self.asds_omega_world
            al_b = r_wb.T @ self.asds_alpha_world
            self.data.qvel[ada : ada + 3] = self.asds_vel_enu
            self.data.qvel[ada + 3 : ada + 6] = om_b
            axfrc = self.data.xfrc_applied[self.asds_bid]
            axfrc[0] = ASDS_BARGE_MASS_KG * self.asds_accel_enu[0]
            axfrc[1] = ASDS_BARGE_MASS_KG * self.asds_accel_enu[1]
            axfrc[2] = ASDS_BARGE_MASS_KG * (self.asds_accel_enu[2] + g_mag)
            i_diag = np.asarray(ASDS_BARGE_INERTIA_DIAG, dtype=np.float64)
            tau_b_barge = i_diag * al_b + np.cross(om_b, i_diag * om_b)
            tau_w_barge = r_wb @ tau_b_barge
            axfrc[3] = tau_w_barge[0]
            axfrc[4] = tau_w_barge[1]
            axfrc[5] = tau_w_barge[2]

        mujoco.mj_step(self.model, self.data)
        self.lock_stowed_legs()

    def step_physics_rk4_passive(
        self,
        *,
        dt_s: float,
        eval_com_wrench_fn: Any,
        altitude_for_gravity_m: float = 0.0,
        gravity_m_s2: float | None = None,
    ) -> int:
        """v6.0.0 L15.2: Step MuJoCo RK4 with state-dependent wrenches evaluated at k1..k4."""
        self.model.opt.timestep = float(dt_s)
        g_mag = (
            float(gravity_m_s2)
            if gravity_m_s2 is not None
            else fast_gravity(altitude_for_gravity_m)
        )
        self.model.opt.gravity[0] = 0.0
        self.model.opt.gravity[1] = 0.0
        self.model.opt.gravity[2] = -g_mag

        self.data.xfrc_applied[:] = 0.0
        if (not self._using_ff) and self.asds_enabled and self.asds_bid >= 0:
            aqa = self.asds_qpos_adr
            ada = self.asds_dof_adr
            self.data.qpos[aqa : aqa + 3] = self.asds_pos_enu
            self.data.qpos[aqa + 3 : aqa + 7] = self.asds_quat_wxyz
            r_wb = self.asds_rot_wb
            om_b = r_wb.T @ self.asds_omega_world
            al_b = r_wb.T @ self.asds_alpha_world
            self.data.qvel[ada : ada + 3] = self.asds_vel_enu
            self.data.qvel[ada + 3 : ada + 6] = om_b
            axfrc = self.data.xfrc_applied[self.asds_bid]
            axfrc[0] = ASDS_BARGE_MASS_KG * self.asds_accel_enu[0]
            axfrc[1] = ASDS_BARGE_MASS_KG * self.asds_accel_enu[1]
            axfrc[2] = ASDS_BARGE_MASS_KG * (self.asds_accel_enu[2] + g_mag)
            i_diag = np.asarray(ASDS_BARGE_INERTIA_DIAG, dtype=np.float64)
            tau_b_barge = i_diag * al_b + np.cross(om_b, i_diag * om_b)
            tau_w_barge = r_wb @ tau_b_barge
            axfrc[3] = tau_w_barge[0]
            axfrc[4] = tau_w_barge[1]
            axfrc[5] = tau_w_barge[2]

        qa = self.booster_qpos_adr
        da = self.booster_dof_adr
        cg_m = float(self.current_mass_props.cg_station_m)
        mj_time0 = float(self.data.time)
        eval_count = [0]
        target_model = self.model
        target_data = self.data

        def _passive_cb(m_cb: mujoco.MjModel, d_cb: mujoco.MjData) -> None:
            if m_cb is not target_model or d_cb is not target_data:
                return
            p_base = np.array(d_cb.qpos[qa : qa + 3], dtype=np.float64)
            q_canon = normalize_quat_wxyz(d_cb.qpos[qa + 3 : qa + 7], canonical=True)
            v_base = np.array(d_cb.qvel[da : da + 3], dtype=np.float64)
            om_b_s = np.array(d_cb.qvel[da + 3 : da + 6], dtype=np.float64)
            r_wb_s = quat_to_rotmat(q_canon)
            p_com_s = base_to_com_pos_enu(p_base, q_canon, cg_m)
            r_cg_b = np.array([0.0, 0.0, cg_m], dtype=np.float64)
            v_com_s = v_base + r_wb_s @ np.cross(om_b_s, r_cg_b)
            dt_stage = float(d_cb.time) - mj_time0
            f_w_s, tau_b_s = eval_com_wrench_fn(p_com_s, v_com_s, q_canon, om_b_s, dt_stage, g_mag)
            f_b_s = r_wb_s.T @ f_w_s
            d_cb.qfrc_passive[da + 0] += float(f_w_s[0])
            d_cb.qfrc_passive[da + 1] += float(f_w_s[1])
            d_cb.qfrc_passive[da + 2] += float(f_w_s[2])
            d_cb.qfrc_passive[da + 3] += float(tau_b_s[0]) - cg_m * float(f_b_s[1])
            d_cb.qfrc_passive[da + 4] += float(tau_b_s[1]) + cg_m * float(f_b_s[0])
            d_cb.qfrc_passive[da + 5] += float(tau_b_s[2])
            eval_count[0] += 1

        mujoco.set_mjcb_passive(_passive_cb)
        try:
            mujoco.mj_step(self.model, self.data)
        finally:
            mujoco.set_mjcb_passive(None)
        self.lock_stowed_legs()
        return eval_count[0]

    def step_block2_gear_mechanics(self, has_touchdown: bool, t_since_td_s: float) -> None:
        """Update honeycomb crush-core, 4x oleo rebound damping, and bumpless hydraulic lockout."""
        if not self.struts_active:
            return
        gear = self.vehicle.landing_gear
        if self.vehicle.use_v60_core_physics:
            y_m = self.gear_crush_yield_m
            p_max = self.gear_crush_max_plastic_m
            max_blend = 0.0
            for i in range(4):
                s_i = float(self.data.qpos[self.leg_qpos_adrs[i]])
                sd_i = float(self.data.qvel[self.leg_dof_adrs[i]])
                if self.use_crush_core_gear and (not self.leg_collet_latched[i]):
                    if sd_i > 0.0 and (s_i - self.leg_plastic_crush_m[i]) > y_m:
                        new_p = min(s_i - y_m, p_max)
                        if new_p > self.leg_plastic_crush_m[i]:
                            self.leg_plastic_crush_m[i] = new_p
                    self.model.qpos_spring[self.leg_qpos_adrs[i]] = self.leg_plastic_crush_m[i]
                if (
                    self.use_hydraulic_lockout
                    and has_touchdown
                    and t_since_td_s >= self.gear_lockout_delay_s
                ):
                    if (not self.leg_collet_latched[i]) and s_i > 0.02 and sd_i <= 0.05:
                        self.leg_collet_latched[i] = True
                        self.leg_latch_time_s[i] = t_since_td_s
                        self.leg_latch_stroke_m[i] = s_i
                        self.leg_latch_q0_m[i] = (
                            self.leg_plastic_crush_m[i] if self.use_crush_core_gear else 0.0
                        )
                    if self.leg_collet_latched[i]:
                        u = max(0.0, min(1.0, (t_since_td_s - self.leg_latch_time_s[i]) / 0.40))
                        self.leg_lockout_blend[i] = u * u * (3.0 - 2.0 * u)
                elif not has_touchdown:
                    self.leg_collet_latched[i] = False
                    self.leg_lockout_blend[i] = 0.0
                b_i = self.leg_lockout_blend[i]
                if b_i > max_blend:
                    max_blend = b_i
                k_mult_i = 1.0 + (self.gear_lockout_stiffness_mult - 1.0) * b_i
                c_mult_i = 1.0 + (self.gear_lockout_damping_mult - 1.0) * b_i
                self.model.jnt_stiffness[self.leg_jids[i]] = (
                    gear.per_leg_stiffness_n_m * self.leg_stiffness_scale_4[i] * k_mult_i
                )
                if self.leg_collet_latched[i]:
                    self.model.qpos_spring[self.leg_qpos_adrs[i]] = self.leg_latch_stroke_m[i] - (
                        self.leg_latch_stroke_m[i] - self.leg_latch_q0_m[i]
                    ) / max(k_mult_i, 1.0)
                oleo_fac = (
                    1.0 + min(0.80, 0.35 * sd_i) if sd_i >= 0.0 else 4.0 + min(2.00, 0.70 * (-sd_i))
                )
                self.model.dof_damping[self.leg_dof_adrs[i]] = (
                    gear.per_leg_damping_n_s_m * c_mult_i * oleo_fac
                )
            self.lockout_blend = max_blend
            return
        if not self.use_crush_core_gear and not self.use_hydraulic_lockout:
            return
        if self.use_crush_core_gear:
            y_m = self.gear_crush_yield_m
            p_max = self.gear_crush_max_plastic_m
            for i in range(4):
                s_i = float(self.data.qpos[self.leg_qpos_adrs[i]])
                sd_i = float(self.data.qvel[self.leg_dof_adrs[i]])
                if sd_i > 0.0 and (s_i - self.leg_plastic_crush_m[i]) > y_m:
                    new_p = min(s_i - y_m, p_max)
                    if new_p > self.leg_plastic_crush_m[i]:
                        self.leg_plastic_crush_m[i] = new_p
                self.model.qpos_spring[self.leg_qpos_adrs[i]] = self.leg_plastic_crush_m[i]

        if self.use_hydraulic_lockout:
            if has_touchdown and t_since_td_s >= self.gear_lockout_delay_s:
                u = max(0.0, min(1.0, (t_since_td_s - self.gear_lockout_delay_s) / 0.40))
                self.lockout_blend = u * u * (3.0 - 2.0 * u)
            else:
                self.lockout_blend = 0.0
            k_mult = 1.0 + (self.gear_lockout_stiffness_mult - 1.0) * self.lockout_blend
            c_mult = 1.0 + (self.gear_lockout_damping_mult - 1.0) * self.lockout_blend
            for i in range(4):
                self.model.jnt_stiffness[self.leg_jids[i]] = (
                    gear.per_leg_stiffness_n_m * self.leg_stiffness_scale_4[i] * k_mult
                )
                self.model.dof_damping[self.leg_dof_adrs[i]] = gear.per_leg_damping_n_s_m * c_mult

    def set_contact_enabled(self, enabled: bool) -> None:
        """v8.2 T1.4: Toggle MuJoCo collision detection on full contact model."""
        flag = int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        if enabled:
            self._full_model.opt.disableflags &= ~flag
        else:
            self._full_model.opt.disableflags |= flag

    def set_contact_solver_guard(self, enable_implicitfast: bool, dt_s: float) -> None:
        """L15.4: Contact-zone A-stability guard (`implicitfast` + `solref[0] >= 2*dt`)."""
        fm = self._full_model
        fm.opt.integrator = (
            int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
            if enable_implicitfast
            else int(mujoco.mjtIntegrator.mjINT_RK4)
        )
        if enable_implicitfast and dt_s > 0.0:
            min_tc = 2.0 * float(dt_s)
            gids = [
                self.ground_gid,
                self.sloped_pad_gid,
                *self.sloped_pad_collar_gids,
                self.asds_gid,
                *self.leg_gids,
            ]
            for gid in gids:
                if 0 <= gid < fm.ngeom and float(fm.geom_solref[gid, 0]) < min_tc:
                    fm.geom_solref[gid, 0] = min_tc


def run_4leg_drop_test(
    *,
    mass_kg: float = 8_800.0,
    initial_foot_clearance_m: float = 0.15,
    vel_enu_m_s: tuple[float, float, float] = (0.0, 0.0, -1.5),
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    omega_body_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0),
    contact_dt_s: float = 0.002,
    vehicle: DM100VehicleConfig | None = None,
    sloped_pad_enabled: bool = False,
    pad_slope_deg: float = 0.0,
    use_crush_core_gear: bool = False,
    use_hydraulic_lockout: bool = False,
) -> DropTestResult:
    """Run an engine-off 3D 4-leg touchdown and 5 s upright standing stability drop test."""
    cfg = vehicle or DM100VehicleConfig()
    gear = cfg.landing_gear
    body = MuJoCoRocketBody(
        cfg,
        timestep_s=contact_dt_s,
        gear_deployed=True,
        upper_attached=False,
        sloped_pad_enabled=sloped_pad_enabled,
        pad_slope_deg=pad_slope_deg,
        use_crush_core_gear=use_crush_core_gear,
        use_hydraulic_lockout=use_hydraulic_lockout,
    )
    if sloped_pad_enabled:
        body.update_ground_surface(upper_attached=False, pos_xy_m=(0.0, 0.0))
    mp = body.update_mass_properties(mass_kg, 1.0, upper_attached=False, struts_active=True)

    # Place lowest footpad bottom at `initial_foot_clearance_m` above z = 0
    q = normalize_quat_wxyz(quat_wxyz, canonical=True)
    r_wb = quat_to_rotmat(q)
    min_foot_z_rel = min(
        float(
            (r_wb @ np.array([ux * gear.half_span_m, uy * gear.half_span_m, gear.foot_station_m]))[
                2
            ]
        )
        for ux, uy in LEG_UNIT_DIRS
    )
    base_z = initial_foot_clearance_m - min_foot_z_rel
    p_com0 = base_to_com_pos_enu((0.0, 0.0, base_z), q, mp.cg_station_m)
    body.set_pose_from_com(p_com0, vel_enu_m_s, q, omega_body_rad_s)

    t = 0.0
    t_td: float | None = None
    max_stroke = 0.0
    max_leg_f = 0.0
    max_load_g = 0.0
    max_tilt = 0.0
    hull_hit = False
    last_contact = ContactSample3D()
    max_sim_s = gear.settle_duration_s + 5.0

    while t < max_sim_s:
        body.step_block2_gear_mechanics(t_td is not None, (t - t_td) if t_td is not None else 0.0)
        body.step_physics(dt_s=contact_dt_s)
        t += contact_dt_s
        cs = body.sample_contact()
        last_contact = cs
        _, v_com, q_now, om_now = body.get_com_state()
        if not np.all(np.isfinite(v_com)) or not isfinite(float(q_now[0])):
            return DropTestResult(
                outcome="numerical_divergence",
                standing_stable=False,
                touchdown_time_s=t_td,
                final_time_s=t,
                max_leg_stroke_m=max_stroke,
                max_leg_force_n=max_leg_f,
                max_contact_load_g=max_load_g,
                max_tilt_deg=max_tilt,
                final_tilt_deg=999.0,
                final_speed_m_s=999.0,
                final_rate_deg_s=999.0,
                body_ground_collision=True,
                legs_in_contact_final=cs.leg_in_contact,
                final_leg_strokes_m=cs.leg_stroke_m,
            )

        tilt_deg = degrees(tilt_angle_rad(q_now))
        max_tilt = max(max_tilt, tilt_deg)
        max_stroke = max(max_stroke, max(cs.leg_stroke_m))
        max_leg_f = max(max_leg_f, max(cs.leg_normal_n))
        max_load_g = max(max_load_g, cs.contact_load_g)
        if cs.body_ground_collision:
            hull_hit = True
        if t_td is None and cs.any_contact:
            t_td = t

        if hull_hit:
            return DropTestResult(
                outcome="body_ground_collision",
                standing_stable=False,
                touchdown_time_s=t_td,
                final_time_s=t,
                max_leg_stroke_m=max_stroke,
                max_leg_force_n=max_leg_f,
                max_contact_load_g=max_load_g,
                max_tilt_deg=max_tilt,
                final_tilt_deg=tilt_deg,
                final_speed_m_s=float(np.linalg.norm(v_com)),
                final_rate_deg_s=degrees(float(np.linalg.norm(om_now))),
                body_ground_collision=True,
                legs_in_contact_final=cs.leg_in_contact,
                final_leg_strokes_m=cs.leg_stroke_m,
            )
        if tilt_deg > 35.0:
            return DropTestResult(
                outcome="tip_over",
                standing_stable=False,
                touchdown_time_s=t_td,
                final_time_s=t,
                max_leg_stroke_m=max_stroke,
                max_leg_force_n=max_leg_f,
                max_contact_load_g=max_load_g,
                max_tilt_deg=max_tilt,
                final_tilt_deg=tilt_deg,
                final_speed_m_s=float(np.linalg.norm(v_com)),
                final_rate_deg_s=degrees(float(np.linalg.norm(om_now))),
                body_ground_collision=hull_hit,
                legs_in_contact_final=cs.leg_in_contact,
                final_leg_strokes_m=cs.leg_stroke_m,
            )
        if t_td is not None and (t - t_td) >= gear.settle_duration_s:
            final_spd = float(np.linalg.norm(v_com))
            final_rate = degrees(float(np.linalg.norm(om_now)))
            legs_down = sum(1 for c in cs.leg_in_contact if c)
            stable = (
                not hull_hit
                and max_stroke <= gear.max_leg_stroke_m
                and max_leg_f <= gear.max_leg_force_n
                and max_load_g <= gear.max_contact_load_g
                and tilt_deg <= gear.max_standing_tilt_deg
                and final_spd <= gear.max_standing_speed_m_s
                and final_rate <= gear.max_standing_rate_deg_s
                and legs_down == 4
            )
            return DropTestResult(
                outcome="landed" if stable else "standing_unstable",
                standing_stable=stable,
                touchdown_time_s=t_td,
                final_time_s=t,
                max_leg_stroke_m=max_stroke,
                max_leg_force_n=max_leg_f,
                max_contact_load_g=max_load_g,
                max_tilt_deg=max_tilt,
                final_tilt_deg=tilt_deg,
                final_speed_m_s=final_spd,
                final_rate_deg_s=final_rate,
                body_ground_collision=hull_hit,
                legs_in_contact_final=cs.leg_in_contact,
                final_leg_strokes_m=cs.leg_stroke_m,
            )

    _, v_com, q_now, om_now = body.get_com_state()
    return DropTestResult(
        outcome="no_touchdown_timeout",
        standing_stable=False,
        touchdown_time_s=t_td,
        final_time_s=t,
        max_leg_stroke_m=max_stroke,
        max_leg_force_n=max_leg_f,
        max_contact_load_g=max_load_g,
        max_tilt_deg=max_tilt,
        final_tilt_deg=degrees(tilt_angle_rad(q_now)),
        final_speed_m_s=hypot(float(v_com[0]), hypot(float(v_com[1]), float(v_com[2]))),
        final_rate_deg_s=degrees(float(np.linalg.norm(om_now))),
        body_ground_collision=hull_hit,
        legs_in_contact_final=last_contact.leg_in_contact,
        final_leg_strokes_m=last_contact.leg_stroke_m,
    )
