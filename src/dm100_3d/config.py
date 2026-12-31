"""DM100 3D vehicle specification, YAML configuration loader, and 3D mass-inertia properties.

All mass, geometry, propulsion, aerodynamic, grid-fin, upper-stage, and safety parameters
inherit directly from DM100 2D (`DM100-2D-Rocket-Recovery`) and extend cleanly to 6DOF
(including 3-axis inertia tensor diag(Ixx, Iyy, Izz) and 4 independent landing legs/fins).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import acos, cos, pi, sqrt
from pathlib import Path
from typing import Any

import yaml

G0 = 9.80665
R_AIR = 287.05287
EARTH_RADIUS_M = 6_371_000.0
EARTH_MU_M3_S2 = 3.986004418e14
OMEGA_EARTH = 7.292115e-5
EARTH_EQUATORIAL_SPEED_M_S = 465.101
SUTTON_GRAVES_EARTH_K = 1.7415e-4
LEG_UNIT_DIRS: tuple[tuple[float, float], ...] = (
    (1.0, 0.0),
    (-1.0, 0.0),
    (0.0, 1.0),
    (0.0, -1.0),
)
LEGACY_ASDS_ANCHOR_XY_M: tuple[float, float] = (358_000.0, -5_600.0)
DM100R_BALLISTIC_ASDS_ANCHOR_XY_M: tuple[float, float] = (288_000.0, -4_400.0)
DM100R_V60_ASDS_ANCHOR_XY_M: tuple[float, float] = (315_000.0, -4_800.0)


def remap_asds_anchor_for_dm100_r(anchor_xy_m: tuple[float, float]) -> tuple[float, float]:
    """Shift legacy 358 km ASDS barge station (preserving any offset) to DM100-R 288 km station."""
    dx = float(anchor_xy_m[0]) - LEGACY_ASDS_ANCHOR_XY_M[0]
    dy = float(anchor_xy_m[1]) - LEGACY_ASDS_ANCHOR_XY_M[1]
    return (
        DM100R_BALLISTIC_ASDS_ANCHOR_XY_M[0] + dx,
        DM100R_BALLISTIC_ASDS_ANCHOR_XY_M[1] + dy,
    )


@dataclass(frozen=True, slots=True)
class VehicleGeometry:
    body_length_m: float = 24.0
    body_radius_m: float = 1.55
    engine_mass_kg: float = 1_050.0
    engine_station_m: float = 0.8
    airframe_mass_kg: float = 3_750.0
    airframe_station_m: float = 11.5
    gear_mass_kg: float = 800.0
    gear_retracted_station_m: float = 2.0
    gear_deployed_station_m: float = 0.3
    tank_bottom_m: float = 3.0
    tank_length_m: float = 15.0
    propellant_density_kg_m3: float = 830.0
    nozzle_station_m: float = -0.2
    nozzle_radius_m: float = 0.78
    rcs_station_m: float = 22.4
    rcs_arm_m: float = 9.5
    upper_station_m: float = 28.0
    upper_length_m: float = 9.0
    skin_eq_thickness_m: float = 0.0052
    fatigue_shell_thickness_m: float = 0.0038


@dataclass(frozen=True, slots=True)
class PropellantBudget:
    main_propellant_kg: float = 69_500.0
    rcs_propellant_kg: float = 300.0


@dataclass(frozen=True, slots=True)
class PropulsionConfig:
    engine_count: int = 7
    sea_level_thrust_n: float = 1_550_000.0
    sea_level_isp_s: float = 325.0
    nozzle_exit_area_m2: float = 1.4113
    min_engine_throttle: float = 0.36
    max_restarts: int = 3
    gimbal_limit_deg: float = 6.0
    gimbal_rate_deg_s: float = 60.0
    gimbal_tau_s: float = 0.06
    nominal_engine_tau_s: float = 0.04
    rcs_isp_s: float = 260.0
    rcs_torque_limit_nm: float = 100_000.0
    rcs_roll_torque_limit_nm: float = 18_000.0
    rcs_xy_high_bank_nm: float = 0.0
    rcs_xy_low_bank_nm: float = 12_000.0
    rcs_roll_low_bank_nm: float = 0.0
    rcs_valve_tau_s: float = 0.025
    rcs_proportional_mode: bool = False

    def throttle_bounds(self, active_engines: int) -> tuple[float, float]:
        if active_engines <= 0:
            return (0.0, 0.0)
        frac = min(active_engines, self.engine_count) / self.engine_count
        return (self.min_engine_throttle * frac, frac)

    def quantize_throttle(self, requested_total: float, active_engines: int) -> float:
        if active_engines <= 0 or requested_total <= 1e-6:
            return 0.0
        low, high = self.throttle_bounds(active_engines)
        return max(low, min(high, requested_total))


@dataclass(frozen=True, slots=True)
class AeroConfig:
    axial_cd_ascent: float = 0.40
    axial_cd_descent: float = 1.65
    normal_cd: float = 0.80
    slender_lift_slope: float = 2.0
    ascent_slender_lift_slope: float = 0.0
    pressure_center_ascent_m: float = 11.5
    pressure_center_descent_m: float = 11.0
    rotation_damping: float = 0.30
    roll_damping: float = 0.08
    transonic_drag_rise: float = 0.20


@dataclass(frozen=True, slots=True)
class GridFinConfig:
    count: int = 4
    surface_mass_kg: float = 360.0
    actuator_mass_kg: float = 160.0
    deployment_mass_kg: float = 60.0
    electrical_mass_kg: float = 20.0
    station_m: float = 22.4
    mean_mass_radius_m: float = 1.55
    radial_center_m: float = 2.15
    installed_area_m2: float = 6.0
    per_fin_area_m2: float = 1.5
    lift_slope_rad_inv: float = 2.8
    max_lift_coefficient: float = 1.0
    base_drag_coefficient: float = 0.35
    induced_drag_factor: float = 0.50
    deflection_limit_deg: float = 20.0
    deflection_rate_deg_s: float = 60.0
    actuator_time_constant_s: float = 0.08
    deployment_time_s: float = 2.0
    retraction_time_s: float = 2.0
    control_min_q_pa: float = 80.0
    control_max_alpha_deg: float = 25.0
    model_max_mach: float = 8.0
    hinge_arm_m: float = 0.12
    per_fin_hinge_limit_nm: float = 7_500.0

    @property
    def mass_kg(self) -> float:
        return (
            self.surface_mass_kg
            + self.actuator_mass_kg
            + self.deployment_mass_kg
            + self.electrical_mass_kg
        )


@dataclass(frozen=True, slots=True)
class LandingGearConfig:
    """4-leg 3D telescoping landing gear matching 2D vertical stiffness (4*80 = 2*160 kN/m)."""

    leg_count: int = 4
    half_span_m: float = 4.0
    foot_station_m: float = -1.0
    anchor_station_m: float = 1.2
    deployment_time_s: float = 2.0
    pad_radius_m: float = 10.0
    per_leg_stiffness_n_m: float = 80_000.0
    per_leg_damping_n_s_m: float = 22_500.0
    friction_coefficient: float = 0.75
    friction_velocity_scale_m_s: float = 0.05
    max_leg_stroke_m: float = 0.90
    max_leg_force_n: float = 250_000.0
    max_contact_load_g: float = 4.0
    settle_duration_s: float = 5.0
    max_standing_tilt_deg: float = 5.0
    max_standing_speed_m_s: float = 0.08
    max_standing_rate_deg_s: float = 0.5


@dataclass(frozen=True, slots=True)
class UpperStageConfig:
    dry_mass_kg: float = 1_550.0
    propellant_mass_kg: float = 20_650.0
    payload_mass_kg: float = 1_800.0
    fairing_mass_kg: float = 0.0
    fairing_jettison_alt_m: float = 110_000.0
    vacuum_thrust_n: float = 240_000.0
    vacuum_isp_s: float = 380.0
    target_altitude_m: float = 700_000.0
    altitude_tolerance_m: float = 15_000.0
    ignition_coast_s: float = 4.0
    separation_rel_speed_m_s: float = 0.5
    stage2_plume_impingement_enabled: bool = False
    replay_post_sep_duration_s: float = 25.0
    use_peg_guidance: bool = False
    max_axial_g: float = 4.5
    deorbit_dv_m_s: float = 0.0
    # Milestone v7.0 Batch 7.0-A (B11, L11.1-L11.6) authoritative C++20 6DOF UPFG & SPOUA deorbit
    use_v70_6dof_upfg: bool = False
    target_inclination_deg: float = -1.0
    execute_controlled_deorbit: bool = True
    launch_longitude_deg: float = 0.0
    epoch_gmst_rad: float = 0.0
    v90_upfg_loft_mode: bool = False

    @property
    def total_mass_kg(self) -> float:
        return (
            self.dry_mass_kg + self.fairing_mass_kg + self.propellant_mass_kg + self.payload_mass_kg
        )


@dataclass(frozen=True, slots=True)
class FlightSafetyLimits:
    max_q_pa: float = 42_000.0
    max_heat_flux_w_m2: float = 80_000.0
    max_q_alpha_kpa_deg: float = 150.0
    max_high_q_alpha_deg: float = 5.0
    high_q_alpha_min_q_pa: float = 10_000.0
    max_angular_rate_deg_s: float = 15.0
    max_angular_acceleration_deg_s2: float = 5.0
    max_recovery_angular_acceleration_deg_s2: float | None = None
    max_ascent_axial_g: float = 4.5
    max_recovery_flight_g: float = 5.5
    max_position_error_m: float = 2.0
    max_horizontal_contact_speed_m_s: float = 0.5
    max_vertical_foot_speed_m_s: float = 1.5
    max_v82_touchdown_vz_m_s: float = 1.20
    max_contact_tilt_deg: float = 3.0
    max_contact_rate_deg_s: float = 0.5


@dataclass(frozen=True, slots=True)
class AscentGateConfig:
    separation_altitude_m: float = 60_000.0
    separation_tolerance_m: float = 16_000.0
    separation_min_main_propellant_kg: float = 12_300.0
    separation_min_speed_m_s: float = 1_600.0
    separation_max_q_pa: float = 3_000.0
    separation_max_rate_deg_s: float = 5.0
    separation_max_alpha_deg: float = 5.0


@dataclass(frozen=True, slots=True)
class DM100VehicleConfig:
    root_seed: int = 378
    vehicle_name: str = "DM100-3D"
    geometry: VehicleGeometry = field(default_factory=VehicleGeometry)
    propellant: PropellantBudget = field(default_factory=PropellantBudget)
    propulsion: PropulsionConfig = field(default_factory=PropulsionConfig)
    aerodynamics: AeroConfig = field(default_factory=AeroConfig)
    fins: GridFinConfig = field(default_factory=GridFinConfig)
    landing_gear: LandingGearConfig = field(default_factory=LandingGearConfig)
    upper_stage: UpperStageConfig = field(default_factory=UpperStageConfig)
    safety: FlightSafetyLimits = field(default_factory=FlightSafetyLimits)
    ascent_gate: AscentGateConfig = field(default_factory=AscentGateConfig)
    use_v43_hoverslam_sep: bool = False
    use_v50_full_thermo_tvc: bool = False
    use_v60_core_physics: bool = False

    @property
    def booster_dry_mass_kg(self) -> float:
        return (
            self.geometry.engine_mass_kg
            + self.geometry.airframe_mass_kg
            + self.geometry.gear_mass_kg
            + self.fins.mass_kg
        )

    @property
    def booster_wet_mass_kg(self) -> float:
        return (
            self.booster_dry_mass_kg
            + self.propellant.main_propellant_kg
            + self.propellant.rcs_propellant_kg
        )

    @property
    def launch_mass_kg(self) -> float:
        return self.booster_wet_mass_kg + self.upper_stage.total_mass_kg

    @classmethod
    def block2(cls) -> DM100VehicleConfig:
        """DM100-3D Block 2 vehicle spec (v3.1.0, exact Delta-m = 0.0 kg launch mass trade).

        Mass-neutral upgrades preserving exact 100,000.0 kg launch mass & 1,800.0 kg payload:
          - Stage 1 RCS -> Gear trade: -150 kg unused top RCS (300 -> 150 kg) reallocated to
            +150 kg titanium-carbon crush-core + hydraulic collet lockout landing legs
            (800 -> 950 kg; k = 80 -> 115 kN/m, c = 22.5 -> 26.0 kN*s/m).
          - Forged titanium lattice grid fins (mass-neutral): compact 0.95 m^2/fin (vs 1.50 m^2)
            with high-pressure electro-hydraulic servo (tau=0.045 s, rate=90 deg/s), slashing
            high-q Dryden gust weathercock torque and fin hinge loads by ~36%.
          - High-Pc Methalox engines: S1 sea-level Isp 325 -> 344 s, S2 vac Isp 380 -> 395 s.
          - Stage 2 carbon-composite cryo tank (4.82% SMF): dry mass 1,550 -> 1,070 kg (-480 kg)
            reallocated to +480 kg S2 vac propellant (20,650 -> 21,130 kg; S2 total = 24,000 kg).
          - Stage 1 RTLS recovery reserve staging: separation_min_main_propellant_kg = 15,000 kg.
        """
        return cls(
            vehicle_name="DM100-3D-Block2",
            geometry=VehicleGeometry(gear_mass_kg=950.0),
            propellant=PropellantBudget(main_propellant_kg=69_500.0, rcs_propellant_kg=150.0),
            propulsion=PropulsionConfig(sea_level_isp_s=344.0),
            fins=GridFinConfig(
                installed_area_m2=3.8,
                per_fin_area_m2=0.95,
                deflection_rate_deg_s=90.0,
                actuator_time_constant_s=0.045,
            ),
            landing_gear=LandingGearConfig(
                per_leg_stiffness_n_m=115_000.0,
                per_leg_damping_n_s_m=26_000.0,
            ),
            upper_stage=UpperStageConfig(
                dry_mass_kg=1_070.0,
                propellant_mass_kg=21_130.0,
                payload_mass_kg=1_800.0,
                vacuum_isp_s=395.0,
            ),
            ascent_gate=AscentGateConfig(
                separation_min_main_propellant_kg=15_000.0,
                separation_min_speed_m_s=1_450.0,
            ),
        )

    @classmethod
    def chopstick_block2(cls) -> DM100VehicleConfig:
        """DM100-3D v4.0.0 Mechazilla Chopstick Catch Block 2 variant (legless booster).

        Hardware mass trade vs Block 2:
          - Removes 950.0 kg landing gear (`gear_mass_kg = 0.0`)
          - Adds +120.0 kg reinforced titanium twin catch-pin load ring (`airframe = 3,870 kg`)
          - Net -830.0 kg Stage-1 booster dry mass savings (~+275 kg LEO payload equivalent)
        """
        base = cls.block2()
        return cls(
            vehicle_name="DM100-3D-Block2-Chopstick",
            geometry=VehicleGeometry(airframe_mass_kg=3_870.0, gear_mass_kg=0.0),
            propellant=base.propellant,
            propulsion=base.propulsion,
            fins=base.fins,
            landing_gear=base.landing_gear,
            upper_stage=base.upper_stage,
            ascent_gate=base.ascent_gate,
        )

    @classmethod
    def dm100_r_v53(cls) -> DM100VehicleConfig:
        """Archived DM100-R v5.3.0 baseline (`1,500 kg @ 700 km`) for controlled A/B comparison."""
        return cls(
            vehicle_name="DM100-R-v53",
            geometry=VehicleGeometry(
                engine_mass_kg=1_330.0,
                airframe_mass_kg=3_770.0,
                gear_mass_kg=950.0,
                upper_length_m=9.2,
            ),
            propellant=PropellantBudget(main_propellant_kg=69_230.0, rcs_propellant_kg=120.0),
            propulsion=PropulsionConfig(sea_level_isp_s=332.0),
            fins=GridFinConfig(
                installed_area_m2=3.8,
                per_fin_area_m2=0.95,
                deflection_rate_deg_s=90.0,
                actuator_time_constant_s=0.045,
            ),
            landing_gear=LandingGearConfig(
                per_leg_stiffness_n_m=115_000.0,
                per_leg_damping_n_s_m=26_000.0,
            ),
            upper_stage=UpperStageConfig(
                dry_mass_kg=1_450.0,
                fairing_mass_kg=220.0,
                fairing_jettison_alt_m=110_000.0,
                propellant_mass_kg=20_830.0,
                payload_mass_kg=1_500.0,
                vacuum_isp_s=380.0,
                ignition_coast_s=4.8,
                separation_rel_speed_m_s=2.2,
                stage2_plume_impingement_enabled=True,
                use_peg_guidance=True,
                max_axial_g=4.5,
                deorbit_dv_m_s=180.0,
            ),
            ascent_gate=AscentGateConfig(
                separation_min_main_propellant_kg=15_000.0,
                separation_min_speed_m_s=1_420.0,
            ),
            use_v43_hoverslam_sep=True,
            use_v50_full_thermo_tvc=True,
            use_v60_core_physics=False,
        )

    @classmethod
    def dm100_r(cls) -> DM100VehicleConfig:
        """DM100-R v6.0.0 100-Ton Reusable Methalox Vehicle (`1,700 kg @ 700 km` RTLS/Polar-SSO).

        Exact `100,000.0 kg` GLOW = `73,930 kg` Stage 1 + `26,070 kg` Stage 2 Stack (B01):
          - Stage 1 Dry `6,650 kg` (`IMF1 = 8.99%`): 7 x `190 kg` staged-combustion Methalox
            engines (`1,330 kg`), Al-Li 2195 tanks/airframe/TPS (`3,770 kg`), crush-core/lockout
            legs (`950 kg`), forged Ti grid fins (`600 kg`).
          - Stage 1 Propellants `67,280 kg`: `67,140 kg` LOX/LCH4 (SpaceX-class 95-96.7% burn)
            + `140 kg` Hot-gas GOX/GCH4 RCS (`Isp = 260 s`, worst-case reserve `>= 50 kg`).
          - Stage 2 Stack `26,070 kg` (`9.5 m`, total vehicle `33.5 m`):
              * Stage 2 Dry `1,550 kg` (+100 kg honest tank-growth structure), Fairing `220 kg`
              * Stage 2 Propellant `22,600 kg` (`265 kN`, `Isp_vac = 380 s`, `TWR2 = 1.04`,
                PEG steering, `<= 4.5 g` cap, `180 m/s` deorbit reserve)
              * Payload `1,700 kg` (`1.70%` reusable payload fraction to `700 km` circular orbit)
        """
        return cls(
            vehicle_name="DM100-R",
            geometry=VehicleGeometry(
                engine_mass_kg=1_330.0,
                airframe_mass_kg=3_770.0,
                gear_mass_kg=950.0,
                upper_length_m=9.5,
            ),
            propellant=PropellantBudget(main_propellant_kg=67_140.0, rcs_propellant_kg=140.0),
            propulsion=PropulsionConfig(sea_level_isp_s=332.0),
            fins=GridFinConfig(
                installed_area_m2=3.8,
                per_fin_area_m2=0.95,
                deflection_rate_deg_s=90.0,
                actuator_time_constant_s=0.045,
            ),
            landing_gear=LandingGearConfig(
                per_leg_stiffness_n_m=115_000.0,
                per_leg_damping_n_s_m=26_000.0,
            ),
            upper_stage=UpperStageConfig(
                dry_mass_kg=1_550.0,
                fairing_mass_kg=220.0,
                fairing_jettison_alt_m=110_000.0,
                propellant_mass_kg=22_600.0,
                payload_mass_kg=1_700.0,
                vacuum_thrust_n=265_000.0,
                vacuum_isp_s=380.0,
                ignition_coast_s=4.8,
                separation_rel_speed_m_s=2.2,
                stage2_plume_impingement_enabled=True,
                use_peg_guidance=True,
                max_axial_g=4.5,
                deorbit_dv_m_s=180.0,
            ),
            ascent_gate=AscentGateConfig(
                separation_min_main_propellant_kg=12_000.0,
                separation_min_speed_m_s=1_420.0,
            ),
            use_v43_hoverslam_sep=True,
            use_v50_full_thermo_tvc=True,
            use_v60_core_physics=True,
        )

    @classmethod
    def dm100_r_asds(cls) -> DM100VehicleConfig:
        """DM100-R v6.0.0 Ocean ASDS (`2,100 kg @ 700 km`, `315 km` downrange barge, `+23.5%`).

        Exact `100,000.0 kg` GLOW = `73,530 kg` Stage 1 (`66,740 kg` main + `140 kg` RCS)
        + `26,470 kg` Stage 2 Stack (`1,550 kg` dry + `220 kg` fairing + `22,600 kg` prop
        + `2,100 kg` payload), MECO at `11,000 kg` reserve.
        """
        base = cls.dm100_r()
        return replace(
            base,
            vehicle_name="DM100-R-ASDS",
            propellant=PropellantBudget(main_propellant_kg=66_740.0, rcs_propellant_kg=140.0),
            upper_stage=replace(base.upper_stage, payload_mass_kg=2_100.0),
            ascent_gate=AscentGateConfig(
                separation_min_main_propellant_kg=11_000.0,
                separation_min_speed_m_s=1_420.0,
            ),
        )

    @classmethod
    def dm100_r_v70(cls, **upper_overrides: object) -> DM100VehicleConfig:
        """DM100-R v7.0.0 RTLS with 6DOF Stage-2 UPFG, Fairing Heat-Flux Gate & SPOUA Deorbit."""
        base = cls.dm100_r()
        up_kw: dict[str, object] = {"use_v70_6dof_upfg": True}
        up_kw.update(upper_overrides)
        return replace(
            base,
            vehicle_name="DM100-R-v70",
            upper_stage=replace(base.upper_stage, **up_kw),  # type: ignore[arg-type]
        )

    @classmethod
    def dm100_r_asds_v70(cls, **upper_overrides: object) -> DM100VehicleConfig:
        """DM100-R v7.0.0 Ocean ASDS (`2,100 kg`) with 6DOF Stage-2 UPFG & SPOUA Deorbit."""
        base = cls.dm100_r_asds()
        up_kw: dict[str, object] = {"use_v70_6dof_upfg": True}
        up_kw.update(upper_overrides)
        return replace(
            base,
            vehicle_name="DM100-R-ASDS-v70",
            upper_stage=replace(base.upper_stage, **up_kw),  # type: ignore[arg-type]
        )

    @classmethod
    def dm100_r_v82(cls, **upper_overrides: object) -> DM100VehicleConfig:
        """DM100-R v8.2 RTLS (`1,700 kg`, exact `100,000 kg` GLOW) with Falcon 9-grade lifting fins.

        Mass-neutral upgrade over `dm100_r_v70`: forged titanium lattice fins enlarged from
        `0.95 -> 1.20 m^2/fin` (`3.80 -> 4.80 m^2` installed) with `30 deg` deflection range
        for sustained `12-15 deg` subsonic lifting-body glide while preserving `>= 3.5 deg` roll
        authority headroom.
        """
        base = cls.dm100_r_v70(**upper_overrides)
        return replace(
            base,
            vehicle_name="DM100-R-v82",
            fins=replace(
                base.fins,
                installed_area_m2=4.80,
                per_fin_area_m2=1.20,
                deflection_limit_deg=30.0,
            ),
        )

    @classmethod
    def dm100_r_asds_v82(cls, **upper_overrides: object) -> DM100VehicleConfig:
        """DM100-R v8.2 Ocean ASDS (`2,100 kg`, exact `100,000 kg` GLOW) with lifting grid fins."""
        base = cls.dm100_r_asds_v70(**upper_overrides)
        return replace(
            base,
            vehicle_name="DM100-R-ASDS-v82",
            fins=replace(
                base.fins,
                installed_area_m2=4.80,
                per_fin_area_m2=1.20,
                deflection_limit_deg=30.0,
            ),
        )

    @classmethod
    def dm100_r_v90(cls, **upper_overrides: object) -> DM100VehicleConfig:
        """DM100-R Block 5 / v9.1 RTLS (`1,700 kg @ 700 km`, exact `100,000.0 kg` GLOW).

        First-principles SpaceX Raptor 3 hardware redesign + 10-loop audited +300 kg Rev 2
        reinvestment (synchronized with `dm100r_v91_300kg_redesign_spec.md`):
          - Raptor 3 class propulsion: S1 `Isp_SL = 330.0 s / Isp_vac = 350.0 s`
            via exact `nozzle_exit_area_m2 = 0.9271 m^2` (`F_SL = 1,550 kN`, `F_vac = 1,644 kN`,
            `TWR_0 = 1.581`, `min_engine_throttle = 0.36`), S2 RVac `Isp_vac = 380.0 s` (`275 kN`).
          - Exact `100,000.0 kg` GLOW staging closure (`+300 kg` S1 dry from `-30 kg` RCS
            and `-270 kg` S1 main propellant):
              * Stage 1 Dry `6,950 kg` (`IMF1 = 9.48%`: Engine/TVC `1,400 kg` [+70],
                Airframe/RCS `3,850 kg` [+80], Gear `1,100 kg` [+150], Fins `600 kg`)
                + RCS `110 kg` + Main Prop `66,290 kg` (`73,350 kg`)
              * Stage 2 Dry `1,580 kg` + Fairing `220 kg` + Prop `23,150 kg` + Payload `1,700 kg` (`26,650 kg`)
              * MECO reserve `10,600 kg`, dual-tank inner radius `1.66 m`, mass-neutral wall thickness
                (`skin_eq = 4.68 mm`, `fatigue_shell = 3.42 mm` for `R = 1.70 m` cylinder + 3 domes).
          - Realistic ascent linear-lift aero (`ascent_slender_lift_slope = 2.0`, nose-fairing
            `pressure_center_ascent_m = 25.5 m` ahead of CG -> closed-loop ALR observable).
          - Fast FFSC engine valves (`0.025 s`), upgraded electric TVC (`12 deg`, `115 deg/s`,
            `0.022 s`, `nozzle_radius_m = 0.96 m` for opposing-12 deg nozzle clearance),
            fast grid fins (`1.14 m^2/fin`, `130 deg/s`, `0.025 s`), upgraded proportional
            hot-gas pitch/yaw RCS (`85 kN*m`, `0.012 s` valve, `12 kN*m` roll preserved),
            and wide high-damping RTLS gear (`half_span = 4.70 m`, `foot_station = -1.15 m`,
            `stroke = 0.90 m`, `145 kN/m`, `36 kN*s/m`, `19.3 deg` static tip-over).
          - SpaceX-aligned safety gates (v9.0/v9.1 only, v8.2 untouched): `high_q_alpha_min_q_pa = 20 kPa`,
            ascent `<= 5 deg/s^2` / recovery `<= 15 deg/s^2`, touchdown `vz <= 1.50 m/s`.
        """
        base = cls.dm100_r_v82(**upper_overrides)
        return replace(
            base,
            vehicle_name="DM100-R-v90",
            geometry=replace(
                base.geometry,
                body_radius_m=1.70,
                engine_mass_kg=1_400.0,
                airframe_mass_kg=3_850.0,
                gear_mass_kg=1_100.0,
                nozzle_radius_m=0.96,
                skin_eq_thickness_m=0.00468,
                fatigue_shell_thickness_m=0.00342,
            ),
            propellant=replace(
                base.propellant,
                main_propellant_kg=66_290.0,
                rcs_propellant_kg=110.0,
            ),
            aerodynamics=replace(
                base.aerodynamics,
                axial_cd_ascent=0.34,
                axial_cd_descent=1.42,
                normal_cd=0.45,
                slender_lift_slope=2.35,
                ascent_slender_lift_slope=2.0,
                pressure_center_ascent_m=25.5,
                pressure_center_descent_m=9.0,
            ),
            fins=replace(
                base.fins,
                installed_area_m2=4.56,
                per_fin_area_m2=1.14,
                mean_mass_radius_m=1.70,
                radial_center_m=2.26,
                deflection_rate_deg_s=130.0,
                actuator_time_constant_s=0.025,
            ),
            landing_gear=replace(
                base.landing_gear,
                half_span_m=4.70,
                foot_station_m=-1.15,
                max_leg_stroke_m=0.90,
                per_leg_stiffness_n_m=145_000.0,
                per_leg_damping_n_s_m=36_000.0,
            ),
            propulsion=replace(
                base.propulsion,
                sea_level_isp_s=330.0,
                nozzle_exit_area_m2=0.9271,
                nominal_engine_tau_s=0.025,
                gimbal_limit_deg=12.0,
                gimbal_rate_deg_s=115.0,
                gimbal_tau_s=0.022,
                rcs_torque_limit_nm=100_000.0,
                rcs_roll_torque_limit_nm=12_000.0,
                rcs_xy_high_bank_nm=85_000.0,
                rcs_xy_low_bank_nm=12_000.0,
                rcs_roll_low_bank_nm=2_400.0,
                rcs_valve_tau_s=0.012,
                rcs_proportional_mode=True,
            ),
            upper_stage=replace(
                base.upper_stage,
                dry_mass_kg=1_580.0,
                propellant_mass_kg=23_150.0,
                payload_mass_kg=1_700.0,
                vacuum_thrust_n=275_000.0,
                vacuum_isp_s=380.0,
                v90_upfg_loft_mode=True,
            ),
            ascent_gate=replace(
                base.ascent_gate,
                separation_min_main_propellant_kg=10_600.0,
                separation_min_speed_m_s=1_300.0,
            ),
            safety=replace(
                base.safety,
                high_q_alpha_min_q_pa=20_000.0,
                max_recovery_angular_acceleration_deg_s2=15.0,
                max_v82_touchdown_vz_m_s=1.50,
            ),
        )

    @classmethod
    def dm100_r_v100(cls, **upper_overrides: object) -> DM100VehicleConfig:
        """DM100-R v10.0 SOTA RTLS (exact `100,000.0 kg` GLOW, 30-Loop Rev 2 +30 kg HW).

        Inherits v9.1 Raptor 3 baseline with verified +30.0 kg S1 hardware reinvestment
        honestly deducted from S1 main propellant (zero magic dry-mass savings):
          - `+25.0 kg` Skyhook-Rotational Semi-Active MR landing gear valves/sensors
            (`gear_mass_kg: 1,100 -> 1,125 kg`)
          - `+5.0 kg` Dedicated 200 Hz fin-resolver & triple-redundant FOG-IMU bus
            (`airframe_mass_kg: 3,850 -> 3,855 kg`)
          - `S1_dry = 6,980.0 kg` (`IMF1 = 9.52%`) + `RCS 110.0 kg` + `S1_prop 66,260.0 kg`
            + `S2 26,650.0 kg` (`1,700 kg` payload @ 700 km) = **`100,000.0 kg` GLOW**.
        """
        base = cls.dm100_r_v90(**upper_overrides)
        return replace(
            base,
            vehicle_name="DM100-R-v100",
            geometry=replace(
                base.geometry,
                airframe_mass_kg=3_855.0,
                gear_mass_kg=1_125.0,
            ),
            propellant=replace(
                base.propellant,
                main_propellant_kg=66_260.0,
            ),
        )

    @classmethod
    def dm100_r_asds_v100(cls, **upper_overrides: object) -> DM100VehicleConfig:
        """DM100-R v10.0 SOTA Ocean ASDS (exact `100,000.0 kg` GLOW, 30-Loop Rev 2 +30 kg HW).

        - `S1_dry = 6,980.0 kg` (`IMF1 = 9.57%`) + `RCS 110.0 kg` + `S1_prop 65,860.0 kg`
          + `S2 27,050.0 kg` (`2,100 kg` payload @ 700 km) = **`100,000.0 kg` GLOW**.
        - ASDS MECO gate `8,500 kg` (preserves full landing-burn ignition altitude margin &
          100% S2 orbit/deorbit reserve >= 123 kg on S5-ASDS and >= 495 kg on Full-Diag).
        """
        base = cls.dm100_r_asds_v90(**upper_overrides)
        return replace(
            base,
            vehicle_name="DM100-R-ASDS-v100",
            geometry=replace(
                base.geometry,
                airframe_mass_kg=3_855.0,
                gear_mass_kg=1_125.0,
            ),
            propellant=replace(
                base.propellant,
                main_propellant_kg=65_860.0,
            ),
        )

    @classmethod
    def dm100_r_asds_v90(cls, **upper_overrides: object) -> DM100VehicleConfig:
        """DM100-R Block 5 / v9.1 Ocean ASDS (`2,100 kg @ 700 km` East, exact `100,000.0 kg` GLOW).

        First-principles SpaceX Raptor 3 hardware redesign + 10-loop audited +300 kg Rev 2
        reinvestment (synchronized with `dm100r_v91_300kg_redesign_spec.md`):
          - Stage 1 Dry `6,950 kg` (`IMF1 = 9.53%`: Engine/TVC `1,400 kg` [+70],
            Airframe/RCS `3,850 kg` [+80], Gear `1,100 kg` [+150], Fins `600 kg`)
            + RCS `110 kg` + Main Prop `65,890 kg` (`72,950 kg`)
          - Stage 2 Dry `1,580 kg` + Fairing `220 kg` + Prop `23,150 kg` + Payload `2,100 kg`
            (`27,050 kg`, `275 kN`, `Isp_vac = 380.0 s`)
          - MECO reserve `8,500 kg` (Loop 10 optimal for fixed `315 km` barge: `+66.7 kg` S2
            deorbit margin while keeping `>= 1,224 kg` S1 S5 landing reserve), dual-tank inner
            radius `1.66 m`, mass-neutral wall thickness (`skin_eq = 4.68 mm`, `fatigue_shell = 3.42 mm`)
          - High-damping SS4 ocean-deck oleo-pneumatic N2 struts (`half_span = 4.55 m`,
            `foot_station = -1.15 m`, `stroke = 0.90 m`, `135 kN/m`, `32 kN*s/m`, `zeta = 0.88-0.95`).
        """
        base = cls.dm100_r_asds_v82(**upper_overrides)
        return replace(
            base,
            vehicle_name="DM100-R-ASDS-v90",
            geometry=replace(
                base.geometry,
                body_radius_m=1.70,
                engine_mass_kg=1_400.0,
                airframe_mass_kg=3_850.0,
                gear_mass_kg=1_100.0,
                nozzle_radius_m=0.96,
                skin_eq_thickness_m=0.00468,
                fatigue_shell_thickness_m=0.00342,
            ),
            propellant=replace(
                base.propellant,
                main_propellant_kg=65_890.0,
                rcs_propellant_kg=110.0,
            ),
            aerodynamics=replace(
                base.aerodynamics,
                axial_cd_ascent=0.34,
                axial_cd_descent=1.42,
                normal_cd=0.45,
                slender_lift_slope=2.35,
                ascent_slender_lift_slope=2.0,
                pressure_center_ascent_m=25.5,
                pressure_center_descent_m=9.0,
            ),
            fins=replace(
                base.fins,
                installed_area_m2=4.56,
                per_fin_area_m2=1.14,
                mean_mass_radius_m=1.70,
                radial_center_m=2.26,
                deflection_rate_deg_s=130.0,
                actuator_time_constant_s=0.025,
            ),
            landing_gear=replace(
                base.landing_gear,
                half_span_m=4.55,
                foot_station_m=-1.15,
                max_leg_stroke_m=0.90,
                per_leg_stiffness_n_m=135_000.0,
                per_leg_damping_n_s_m=32_000.0,
            ),
            propulsion=replace(
                base.propulsion,
                sea_level_isp_s=330.0,
                nozzle_exit_area_m2=0.9271,
                nominal_engine_tau_s=0.025,
                gimbal_limit_deg=12.0,
                gimbal_rate_deg_s=115.0,
                gimbal_tau_s=0.022,
                rcs_torque_limit_nm=100_000.0,
                rcs_roll_torque_limit_nm=12_000.0,
                rcs_xy_high_bank_nm=85_000.0,
                rcs_xy_low_bank_nm=12_000.0,
                rcs_roll_low_bank_nm=2_400.0,
                rcs_valve_tau_s=0.012,
                rcs_proportional_mode=True,
            ),
            upper_stage=replace(
                base.upper_stage,
                dry_mass_kg=1_580.0,
                propellant_mass_kg=23_150.0,
                payload_mass_kg=2_100.0,
                vacuum_thrust_n=275_000.0,
                vacuum_isp_s=380.0,
                v90_upfg_loft_mode=True,
            ),
            ascent_gate=replace(
                base.ascent_gate,
                separation_min_main_propellant_kg=8_500.0,
                separation_min_speed_m_s=1_300.0,
            ),
            safety=replace(
                base.safety,
                high_q_alpha_min_q_pa=20_000.0,
                max_recovery_angular_acceleration_deg_s2=15.0,
                max_v82_touchdown_vz_m_s=1.50,
            ),
        )


@dataclass(frozen=True, slots=True)
class DualTankGeometry:
    """Common-bulkhead LOX (upper) + CH4 (lower) dual-tank specification (CDR Rev 3.1)."""

    tank_inner_radius_m: float = 1.50
    of_ratio: float = 3.6
    lox_density_kg_m3: float = 1_141.0
    ch4_density_kg_m3: float = 422.0
    ch4_bottom_m: float = 2.60
    lox_bottom_m: float = 9.20
    ch4_tank_volume_m3: float = 39.0
    lox_tank_volume_m3: float = 52.0
    common_bulkhead_dome_depth_m: float = 1.061
    ring_baffle_zeta0: float = 0.080
    ring_baffle_kb: float = 0.08
    ring_baffle_eps_rad: float = 1e-3

    @property
    def total_tank_volume_m3(self) -> float:
        return self.ch4_tank_volume_m3 + self.lox_tank_volume_m3

    @property
    def lox_mass_fraction(self) -> float:
        return self.of_ratio / (1.0 + self.of_ratio)

    @property
    def bulk_propellant_density_kg_m3(self) -> float:
        f_lox = self.lox_mass_fraction
        f_ch4 = 1.0 - f_lox
        return 1.0 / (f_lox / self.lox_density_kg_m3 + f_ch4 / self.ch4_density_kg_m3)

    @classmethod
    def dm100_r_v90(cls) -> DualTankGeometry:
        """v9.0 dual-tank geometry reconciled with `body_radius_m = 1.70 m` (`r_in = 1.66 m`)."""
        return cls(
            tank_inner_radius_m=1.66,
            ch4_bottom_m=2.60,
            lox_bottom_m=8.30,
            ch4_tank_volume_m3=39.0,
            lox_tank_volume_m3=52.0,
            common_bulkhead_dome_depth_m=1.174,
        )


@dataclass(frozen=True, slots=True)
class PhysicsV2Config:
    """Independent toggle flags for all DM100 3D v2 high-fidelity physics modules.

    All booleans default to `False` so legacy DM100 3D v1.0 behavior is reproduced bit-for-bit.
    """

    # M1 (Phase 7A)
    earth_wgs84_j2: bool = False
    dual_tank_slosh: bool = False
    srp_interference: bool = False
    ground_effect: bool = False

    # M2/M3 (Phase 7B+)
    flex_body: bool = False
    dryden_turbulence: bool = False
    sloped_pad: bool = False
    sensors_v2: bool = False
    faults_v2: bool = False

    # Dispersion / model parameters (neutral defaults)
    srp_shield_scale: float = 1.0
    srp_buffet_enabled: bool = True
    srp_cm_rms_peak: float = 0.0055
    ground_effect_coeff: float = 0.07
    ground_effect_lat_coeff: float = 0.25
    slosh_baffle_damping_scale: float = 1.0
    booster_dry_mass_scale: float = 1.0
    dual_tank_geometry: DualTankGeometry = field(default_factory=DualTankGeometry)

    # M2 flex-body, Dryden/jet turbulence, sloped pad, and sensor v2 parameters
    flex_freq_mode1_scale: float = 1.0
    flex_freq_mode2_scale: float = 1.0
    flex_damping_scale: float = 1.0
    dryden_sigma_m_s: float = 1.5
    jet_shear_peak_m_s: float = 0.0
    jet_shear_azimuth_deg: float = 0.0
    jet_shear_alt_m: float = 10_500.0
    jet_shear_thickness_m: float = 1_800.0
    pad_slope_deg: float = 0.0
    pad_slope_azimuth_deg: float = 0.0
    pad_radius_m: float = 15.0
    leg_stiffness_scale_4: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    gps_blackout_duration_s: float = 0.0
    gps_blackout_heat_flux_w_m2: float = 10_000.0
    gps_blackout_alt_min_m: float = 35_000.0
    gps_blackout_alt_max_m: float = 65_000.0
    gyro_arw_scale: float = 1.0
    accel_vrw_scale: float = 1.0
    gyro_scale_err_ppm: float = 0.0
    accel_scale_err_ppm: float = 0.0
    gyro_nonortho_deg: float = 0.0
    accel_nonortho_deg: float = 0.0
    radar_alt_noise_scale: float = 1.0
    fin_resolver_noise_deg: float = 0.10
    prop_gauge_noise_kg: float = 25.0
    # M3 7-engine cluster dispersions, nozzle side-loads, and injected EO / Fin-Jam faults
    engine_thrust_bias_7: tuple[float, float, float, float, float, float, float] = (
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
    )
    engine_ign_delay_s_7: tuple[float, float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    side_load_peak_n: float = 2_000.0
    engine_out_index: int | None = None
    engine_out_time_s: float | None = None
    engine_out_phase: str | None = None
    engine_out_phase_elapsed_s: float = 0.0
    engine_out_spindown_tau_s: float = 0.25
    fin_jam_index: int | None = None
    fin_jam_time_s: float | None = None
    fin_jam_phase: str | None = None
    fin_jam_phase_elapsed_s: float = 0.0
    fin_jam_angle_deg: float | None = None
    # Env v2.2 propulsion throttle-valve lag dispersion, sluggish valve onset & stuck throttle fault
    throttle_valve_tau_scale: float = 1.0
    throttle_valve_fault_time_s: float | None = None
    throttle_valve_fault_phase: str | None = None
    throttle_valve_fault_phase_elapsed_s: float = 0.0
    throttle_valve_fault_tau_scale: float = 1.0
    throttle_stuck_index: int | None = None
    throttle_stuck_time_s: float | None = None
    throttle_stuck_phase: str | None = None
    throttle_stuck_phase_elapsed_s: float = 0.0
    throttle_stuck_value: float | None = None
    # v2.3.0 Autonomous Spaceport Drone Ship (ASDS) 6DOF ocean wave landing
    asds_enabled: bool = False
    asds_sea_state: int = 3
    asds_hs_m: float = 1.25
    asds_tp_s: float = 8.0
    asds_gamma: float = 3.3
    asds_wave_heading_deg: float = 35.0
    asds_barge_heading_deg: float = 0.0
    asds_anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0)
    asds_deck_mean_z_m: float = 4.0
    asds_deck_half_x_m: float = 45.0
    asds_deck_half_y_m: float = 26.0
    asds_deck_half_thickness_m: float = 1.75
    asds_wave_seed: int = 23001
    asds_rao_scale: float = 1.0
    asds_datalink_delay_steps: int = 3
    asds_datalink_dropout_rate: float = 0.02
    asds_datalink_pos_noise_m: float = 0.02
    asds_datalink_vel_noise_m_s: float = 0.015
    asds_datalink_att_noise_deg: float = 0.05
    asds_datalink_omega_noise_deg_s: float = 0.05
    # v3.1.0 Block 2 landing gear (crush-core + hydraulic collet lockout) & Wet ASDS ocean realism
    use_crush_core_gear: bool = False
    gear_crush_yield_m: float = 0.24
    gear_crush_max_plastic_m: float = 0.25
    use_hydraulic_lockout: bool = False
    use_v100_mr_gear: bool = False
    gear_lockout_delay_s: float = 0.45
    gear_lockout_stiffness_mult: float = 2.8
    gear_lockout_damping_mult: float = 1.5
    asds_directional_spread_deg: float = 0.0
    asds_dp_drift_amp_m: float = 0.0
    asds_dp_drift_period_s: float = 65.0
    asds_deck_friction_mu: float = 0.75

    # v3.2.0 Full Real-World Launch, Propulsion, Aero-Thermal, Sensor Faults & FTS (opt-in)
    hold_down_enabled: bool = False
    hold_down_duration_s: float = 1.6
    tower_clearance_enabled: bool = False
    tower_pos_xy_m: tuple[float, float] = (-17.5, 0.0)
    tower_height_m: float = 36.0
    tower_radius_m: float = 3.0
    ullage_enabled: bool = False
    ullage_min_dv_m_s: float = 0.12
    pogo_enabled: bool = False
    pogo_freq_hz: float = 17.5
    pogo_damping_zeta: float = 0.065
    pogo_coupling_gain: float = 0.025
    transonic_cp_jump_enabled: bool = False
    transonic_cp_shift_m: float = 1.35
    tps_thermal_enabled: bool = False
    tps_max_temp_k: float = 1_550.0
    # v3.2.0 Sensor Fault Injection (causal plant-only; default disabled)
    sensor_fault_radar_stuck_time_s: float | None = None
    sensor_fault_radar_bias_m: float = 0.0
    sensor_fault_radar_bias_time_s: float | None = None
    sensor_fault_plume_multipath_enabled: bool = False
    sensor_fault_pyro_imu_sat_enabled: bool = False
    sensor_fault_gyro_ramp_time_s: float | None = None
    sensor_fault_gyro_ramp_axis: int = 0
    sensor_fault_gyro_ramp_deg_s2: float = 0.0
    # v3.2.0 Multi-Azimuth Launch (90.0 = East legacy; 190.0 = Polar SSO) & IIP FTS Corridor
    launch_azimuth_deg: float = 90.0
    fts_corridor_enabled: bool = False
    fts_corridor_half_width_m: float = 25_000.0
    # v4.0.0 Next-Gen Track A: Mechazilla Chopstick Tower Catch (opt-in)
    chopstick_catch_enabled: bool = False
    chopstick_rail_height_m: float = 32.0
    chopstick_pin_station_m: float = 23.2
    chopstick_capture_radius_m: float = 2.40
    # v6.5.0 Batch 6.5-C Hardware Gear Deployment Fault Injection (plant-only; B09 wave-off)
    gear_deploy_fail: bool = False
    # v7.0.0 Batch 7.0-A Global Geodesy, NRLMSISE-00, Wind-Frame Dryden, 24m Pusher & Philox RNG
    use_v70_global_env: bool = False
    launch_longitude_deg: float = 0.0
    epoch_gmst_rad: float = 0.0
    v90_upfg_loft_mode: bool = False
    f107_sfu: float = 150.0
    ap_index: float = 15.0
    use_philox_rng: bool = False
    # v7.0.0 Batch 7.0-B Ocean/Barge Cummins 6DOF + DP, Stribeck, B15 Ground Vortex,
    # L1.4 Rubin POGO, L2.3 Mode-2 Slosh, L3.3/L3.4 SRP/4-Leg Aero, L4.3-L4.5 TPS, L5.3/L5.4
    use_v70_ocean_physics: bool = False
    asds_swell_hs_m: float = 0.0
    asds_swell_tp_s: float = 14.0
    asds_swell_heading_deg: float = -55.0
    asds_water_depth_m: float = 250.0
    asds_use_stokes_2nd_order: bool = False
    asds_ocean_current_xy_m_s: tuple[float, float] = (0.45, -0.20)
    asds_dp_thruster_fault_index: int = -1
    pogo_accumulator_enabled: bool = True
    leg_deploy_scale_4: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)

    def any_enabled(self) -> bool:
        return any(
            (
                self.earth_wgs84_j2,
                self.dual_tank_slosh,
                self.srp_interference,
                self.ground_effect,
                self.flex_body,
                self.dryden_turbulence,
                self.sloped_pad,
                self.sensors_v2,
                self.faults_v2,
                self.asds_enabled,
                self.use_crush_core_gear,
                self.use_hydraulic_lockout,
                self.use_v100_mr_gear,
                self.hold_down_enabled,
                self.tower_clearance_enabled,
                self.ullage_enabled,
                self.pogo_enabled,
                self.transonic_cp_jump_enabled,
                self.tps_thermal_enabled,
                self.fts_corridor_enabled,
                self.chopstick_catch_enabled,
                self.use_v70_global_env,
                self.use_v70_ocean_physics,
            )
        )

    @classmethod
    def m1_preset(cls) -> PhysicsV2Config:
        """Enable all Phase 7A (M1) high-fidelity physics modules."""
        return cls(
            earth_wgs84_j2=True,
            dual_tank_slosh=True,
            srp_interference=True,
            ground_effect=True,
        )

    @classmethod
    def m2_preset(cls) -> PhysicsV2Config:
        """Enable Phase 7A+7B (M1+M2): flex, Dryden, finite sloped pad, and 500->50 Hz sensors."""
        return cls(
            earth_wgs84_j2=True,
            dual_tank_slosh=True,
            srp_interference=True,
            ground_effect=True,
            flex_body=True,
            dryden_turbulence=True,
            sloped_pad=True,
            sensors_v2=True,
        )

    @classmethod
    def full_v2(cls) -> PhysicsV2Config:
        """Enable the full DM100 3D v2 high-fidelity physics stack."""
        return cls(
            earth_wgs84_j2=True,
            dual_tank_slosh=True,
            srp_interference=True,
            ground_effect=True,
            flex_body=True,
            dryden_turbulence=True,
            sloped_pad=True,
            sensors_v2=True,
            faults_v2=True,
        )

    @classmethod
    def asds_v23(
        cls,
        *,
        sea_state: int = 3,
        hs_m: float | None = None,
        tp_s: float | None = None,
        wave_heading_deg: float = 35.0,
        barge_heading_deg: float = 0.0,
        anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0),
        wave_seed: int = 23001,
        **overrides: object,
    ) -> PhysicsV2Config:
        """Enable full v2 physics + v2.3.0 6DOF JONSWAP ASDS moving barge."""
        ss_map = {
            0: (0.0, 8.0),
            1: (0.10, 4.5),
            2: (0.50, 6.0),
            3: (1.25, 8.0),
            4: (2.50, 10.0),
            5: (3.75, 11.5),
        }
        hs_def, tp_def = ss_map.get(int(sea_state), (1.25, 8.0))
        return cls(
            earth_wgs84_j2=True,
            dual_tank_slosh=True,
            srp_interference=True,
            ground_effect=True,
            flex_body=True,
            dryden_turbulence=True,
            sloped_pad=False,
            sensors_v2=True,
            faults_v2=True,
            asds_enabled=True,
            asds_sea_state=int(sea_state),
            asds_hs_m=hs_def if hs_m is None else float(hs_m),
            asds_tp_s=tp_def if tp_s is None else float(tp_s),
            asds_wave_heading_deg=float(wave_heading_deg),
            asds_barge_heading_deg=float(barge_heading_deg),
            asds_anchor_xy_m=(float(anchor_xy_m[0]), float(anchor_xy_m[1])),
            asds_wave_seed=int(wave_seed),
            **overrides,  # type: ignore[arg-type]
        )

    @classmethod
    def block2_v31(cls, **overrides: object) -> PhysicsV2Config:
        """Full v2 physics + v3.1.0 Block 2 crush-core & hydraulic collet lockout landing gear."""
        return cls(
            earth_wgs84_j2=True,
            dual_tank_slosh=True,
            srp_interference=True,
            ground_effect=True,
            flex_body=True,
            dryden_turbulence=True,
            sloped_pad=True,
            sensors_v2=True,
            faults_v2=True,
            use_crush_core_gear=True,
            use_hydraulic_lockout=True,
            **overrides,  # type: ignore[arg-type]
        )

    @classmethod
    def asds_wet_v31(
        cls,
        *,
        sea_state: int = 3,
        hs_m: float | None = None,
        tp_s: float | None = None,
        wave_heading_deg: float = 35.0,
        barge_heading_deg: float = 0.0,
        anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0),
        wave_seed: int = 31001,
        deck_friction_mu: float = 0.32,
        directional_spread_deg: float = 28.0,
        dp_drift_amp_m: float = 1.5,
        **overrides: object,
    ) -> PhysicsV2Config:
        """v3.1.0 Wet ASDS deck (low mu) + directional wave spread + barge DP drift + Block 2."""
        base = cls.asds_v23(
            sea_state=sea_state,
            hs_m=hs_m,
            tp_s=tp_s,
            wave_heading_deg=wave_heading_deg,
            barge_heading_deg=barge_heading_deg,
            anchor_xy_m=anchor_xy_m,
            wave_seed=wave_seed,
            use_crush_core_gear=True,
            use_hydraulic_lockout=True,
            asds_deck_friction_mu=float(deck_friction_mu),
            asds_directional_spread_deg=float(directional_spread_deg),
            asds_dp_drift_amp_m=float(dp_drift_amp_m),
            **overrides,
        )
        return base

    @classmethod
    def dm100r_asds_wet_v51(
        cls,
        *,
        sea_state: int = 3,
        hs_m: float | None = None,
        tp_s: float | None = None,
        wave_heading_deg: float = 35.0,
        barge_heading_deg: float = 0.0,
        anchor_xy_m: tuple[float, float] = DM100R_BALLISTIC_ASDS_ANCHOR_XY_M,
        wave_seed: int = 31001,
        deck_friction_mu: float = 0.32,
        directional_spread_deg: float = 28.0,
        dp_drift_amp_m: float = 1.5,
        **overrides: object,
    ) -> PhysicsV2Config:
        """v5.1.0 DM100-R natural ballistic ASDS station (288 km) + 5-zone TPS + Wet Deck."""
        return cls.asds_wet_v31(
            sea_state=sea_state,
            hs_m=hs_m,
            tp_s=tp_s,
            wave_heading_deg=wave_heading_deg,
            barge_heading_deg=barge_heading_deg,
            anchor_xy_m=anchor_xy_m,
            wave_seed=wave_seed,
            deck_friction_mu=deck_friction_mu,
            directional_spread_deg=directional_spread_deg,
            dp_drift_amp_m=dp_drift_amp_m,
            tps_thermal_enabled=True,
            **overrides,
        )

    @classmethod
    def dm100r_asds_wet_v60(
        cls,
        *,
        sea_state: int = 3,
        hs_m: float | None = None,
        tp_s: float | None = None,
        wave_heading_deg: float = 35.0,
        barge_heading_deg: float = 0.0,
        anchor_xy_m: tuple[float, float] = DM100R_V60_ASDS_ANCHOR_XY_M,
        wave_seed: int = 31001,
        deck_friction_mu: float = 0.32,
        directional_spread_deg: float = 28.0,
        dp_drift_amp_m: float = 1.5,
        **overrides: object,
    ) -> PhysicsV2Config:
        """v6.0.0 DM100-R-ASDS 2.1t payload 315 km ballistic ASDS station + 5-zone TPS."""
        return cls.dm100r_asds_wet_v51(
            sea_state=sea_state,
            hs_m=hs_m,
            tp_s=tp_s,
            wave_heading_deg=wave_heading_deg,
            barge_heading_deg=barge_heading_deg,
            anchor_xy_m=anchor_xy_m,
            wave_seed=wave_seed,
            deck_friction_mu=deck_friction_mu,
            directional_spread_deg=directional_spread_deg,
            dp_drift_amp_m=dp_drift_amp_m,
            **overrides,
        )

    @classmethod
    def full_v32(cls, **overrides: object) -> PhysicsV2Config:
        """v3.2.0 Full Real-World Launch, Propulsion, Aero-Thermal & Sensor-FDIR stack."""
        return cls(
            earth_wgs84_j2=True,
            dual_tank_slosh=True,
            srp_interference=True,
            ground_effect=True,
            flex_body=True,
            dryden_turbulence=True,
            sloped_pad=True,
            sensors_v2=True,
            faults_v2=True,
            use_crush_core_gear=True,
            use_hydraulic_lockout=True,
            hold_down_enabled=True,
            tower_clearance_enabled=True,
            ullage_enabled=True,
            pogo_enabled=True,
            transonic_cp_jump_enabled=True,
            tps_thermal_enabled=True,
            sensor_fault_plume_multipath_enabled=True,
            sensor_fault_pyro_imu_sat_enabled=True,
            fts_corridor_enabled=True,
            **overrides,  # type: ignore[arg-type]
        )

    @classmethod
    def chopstick_v40(cls, **overrides: object) -> PhysicsV2Config:
        """v4.0.0 Full v3.2 Realism + Mechazilla Chopstick Tower Catch (legless)."""
        from dataclasses import replace as _dc_replace

        return _dc_replace(
            cls.full_v32(),
            use_crush_core_gear=False,
            use_hydraulic_lockout=False,
            chopstick_catch_enabled=True,
            **overrides,  # type: ignore[arg-type]
        )

    @classmethod
    def dm100r_v70(cls, **overrides: object) -> PhysicsV2Config:
        """v7.0.0 Full Physics: Global WGS-84 J2-J4, NRLMSISE-00, Dryden, Philox & Batch 7.0-B."""
        from dataclasses import replace as _dc_replace

        return _dc_replace(
            cls.full_v32(),
            use_v70_global_env=True,
            use_philox_rng=True,
            use_v70_ocean_physics=True,
            **overrides,  # type: ignore[arg-type]
        )

    @classmethod
    def dm100r_asds_wet_v70(
        cls,
        *,
        sea_state: int = 3,
        wave_seed: int = 31001,
        **overrides: object,
    ) -> PhysicsV2Config:
        """v7.0.0 Full Wet ASDS: Cummins 6DOF Barge + DP, 2D TMA+Swell, Stribeck & Batch 7.0-B."""
        from dataclasses import replace as _dc_replace

        return _dc_replace(
            cls.dm100r_asds_wet_v60(sea_state=sea_state, wave_seed=wave_seed),
            use_v70_global_env=True,
            use_philox_rng=True,
            use_v70_ocean_physics=True,
            asds_swell_hs_m=0.45,
            asds_use_stokes_2nd_order=True,
            **overrides,  # type: ignore[arg-type]
        )

    @classmethod
    def dm100r_v82(cls, **overrides: object) -> PhysicsV2Config:
        """v8.2 Full-Multiphysics RTLS stack (exact v7.0 full physics, zero feature loss)."""
        return cls.dm100r_v70(**overrides)

    @classmethod
    def dm100r_asds_wet_v82(
        cls,
        *,
        sea_state: int = 3,
        wave_seed: int = 31001,
        **overrides: object,
    ) -> PhysicsV2Config:
        """v8.2 Full-Multiphysics Wet ASDS stack (exact v7.0 full ocean/barge physics)."""
        return cls.dm100r_asds_wet_v70(sea_state=sea_state, wave_seed=wave_seed, **overrides)

    @classmethod
    def dm100r_v100(cls, **overrides: object) -> PhysicsV2Config:
        """v10.0 SOTA Full-Multiphysics RTLS stack (strictly isolated from v8.2/v9.1)."""
        params: dict[str, object] = {"use_v100_mr_gear": True}
        params.update(overrides)
        return cls.dm100r_v82(**params)

    @classmethod
    def dm100r_asds_wet_v100(
        cls,
        *,
        sea_state: int = 3,
        wave_seed: int = 31001,
        **overrides: object,
    ) -> PhysicsV2Config:
        """v10.0 SOTA Full-Multiphysics Wet ASDS stack (strictly isolated from v8.2/v9.1)."""
        params: dict[str, object] = {"use_v100_mr_gear": True}
        params.update(overrides)
        return cls.dm100r_asds_wet_v82(sea_state=sea_state, wave_seed=wave_seed, **params)


@dataclass(frozen=True, slots=True)
class GncV2Config:
    """Paired GNC v2 toggle flags (all `False` by default for bit-exact v1 legacy equivalence)."""

    # M1 causal physics alignment
    use_wgs84_gravity: bool = False
    use_dual_tank_mass_props: bool = False
    use_srp_iip_feedforward: bool = False
    use_ground_effect_feedforward: bool = False

    # M2/M3 GNC upgrades
    use_structural_filter: bool = False
    use_strapdown_mekf: bool = False
    use_online_mpc: bool = False
    use_fdir_v2: bool = False

    # Strictly causal nominal feedforward constants (never see hidden plant dispersions)
    srp_nominal_eta: float = 0.40
    ground_effect_nominal_coeff: float = 0.06
    dual_tank_geometry: DualTankGeometry = field(default_factory=DualTankGeometry)

    # v2.3.0 ASDS moving-deck landing & RTLS/ASDS auto-selection
    use_asds_landing: bool = False
    asds_auto_select: bool = False
    asds_anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0)
    asds_deck_mean_z_m: float = 4.0
    asds_rtls_min_prop_kg: float = 11_800.0
    asds_wave_sync_weight: float = 12.0

    # v3.0.0 AI-Hybrid GNC & C++20 CBF-QP safety filter (opt-in; default preserves v2.3.0 exactness)
    rl_mode: str = "none"  # "none" | "pure_rl" | "hybrid_cbf"
    rl_weights_path: str = ""
    cbf_enabled: bool = False
    rl_residual_xy_max_m_s2: float = 1.8
    rl_residual_z_max_m_s2: float = 1.2
    # v3.1.0 Block 2 high-margin GNC hardening (opt-in; default preserves v3.0.0 exactness)
    use_block2_margin_hardening: bool = False
    # v3.2.0 Hold-Down Sequencer, Ullage Settling, Integrated Sensor FDIR & Multi-Azimuth (opt-in)
    use_hold_down_sequencer: bool = False
    hold_down_duration_s: float = 1.6
    use_ullage_sequencer: bool = False
    use_sensor_fdir: bool = False
    launch_azimuth_deg: float = 90.0
    # v4.0.0 Next-Gen Track A: Mechazilla Chopstick Tower Catch (opt-in)
    use_chopstick_catch: bool = False
    chopstick_rail_height_m: float = 32.0
    chopstick_pin_station_m: float = 23.2
    # v6.5.0 Native C++20 5 Hz FOH ADMM MPC, 3-Rate Avionics, L9.3 Allocator & L15.4 Hardening
    use_native_cpp_mpc: bool = False
    use_3rate_avionics: bool = False
    use_v65_allocator: bool = False
    use_v65_numerical_hardening: bool = False
    # v6.5.0 Batch 6.5-B Propulsion/Pressurization (L1.3/L2.1/B19/B20) & Ultra-Smooth GNC/MEKF
    use_v65_thermo_prop: bool = False
    use_v65_smooth_gnc: bool = False
    # v6.5.0 Batch 6.5-C Autonomous Diverts (B08/B09) & Hardened Sensor FDIR (L10.3)
    use_v65_autonomy_fdir: bool = False
    # v7.0.0 Batch 7.0-B Strictly Causal Ground Vortex Feedforward (B15)
    use_v70_ground_vortex_ff: bool = False
    # v8.2.0 True Zero-Hover Monotonic Hoverslam, 3-Axis Schur ADMM & 12-15 deg Lifting Glide
    use_v82_zerohover_glide: bool = False
    # v10.0 SOTA opt-in stack (all False by default for 100% bit-identical v8.2/v9.0/v9.1 isolation)
    use_v100_sota_gnc: bool = False
    use_v100_mr_gear: bool = False
    use_v100_200hz_sprt_fdir: bool = False
    # v11.0 Generalization-First Closed-Loop GNC (False by default for 100% bit-identical v8.2 & v10.1)
    use_v110_general_gnc: bool = False
    # v12.0 Clean-Sheet Modular GNC (False by default for 100% bit-identical v8.2, v10.1 & v11.0)
    use_v120_clean_gnc: bool = False

    def any_enabled(self) -> bool:
        """Return True if any GNC v2 feature is enabled."""
        return any(
            (
                self.use_wgs84_gravity,
                self.use_dual_tank_mass_props,
                self.use_srp_iip_feedforward,
                self.use_ground_effect_feedforward,
                self.use_structural_filter,
                self.use_strapdown_mekf,
                self.use_online_mpc,
                self.use_fdir_v2,
                self.use_asds_landing,
                self.rl_mode != "none",
                self.cbf_enabled,
                self.use_block2_margin_hardening,
                self.use_hold_down_sequencer,
                self.use_ullage_sequencer,
                self.use_sensor_fdir,
                self.use_chopstick_catch,
                self.use_native_cpp_mpc,
                self.use_3rate_avionics,
                self.use_v65_allocator,
                self.use_v65_numerical_hardening,
                self.use_v65_thermo_prop,
                self.use_v65_smooth_gnc,
                self.use_v65_autonomy_fdir,
                self.use_v70_ground_vortex_ff,
                self.use_v82_zerohover_glide,
                self.use_v100_sota_gnc,
                self.use_v100_mr_gear,
                self.use_v100_200hz_sprt_fdir,
                self.use_v110_general_gnc,
                self.use_v120_clean_gnc,
            )
        )

    @classmethod
    def m1_preset(cls) -> GncV2Config:
        """Enable causal M1 physics models inside GNC/MEKF."""
        return cls(
            use_wgs84_gravity=True,
            use_dual_tank_mass_props=True,
            use_srp_iip_feedforward=True,
            use_ground_effect_feedforward=True,
        )

    @classmethod
    def m2_preset(cls) -> GncV2Config:
        """Enable causal M1+M2 GNC: Elliptic CSI filter, Matched DOB, and Strapdown MEKF v2."""
        return cls(
            use_wgs84_gravity=True,
            use_dual_tank_mass_props=True,
            use_srp_iip_feedforward=True,
            use_ground_effect_feedforward=True,
            use_structural_filter=True,
            use_strapdown_mekf=True,
        )

    @classmethod
    def full_v2(cls) -> GncV2Config:
        """Enable all DM100 3D v2 GNC upgrades."""
        return cls(
            use_wgs84_gravity=True,
            use_dual_tank_mass_props=True,
            use_srp_iip_feedforward=True,
            use_ground_effect_feedforward=True,
            use_structural_filter=True,
            use_strapdown_mekf=True,
            use_online_mpc=True,
            use_fdir_v2=True,
        )

    @classmethod
    def asds_v23(
        cls,
        *,
        anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0),
        auto_select: bool = False,
        deck_mean_z_m: float = 4.0,
        wave_sync_weight: float = 12.0,
    ) -> GncV2Config:
        """Enable full v2 GNC + v2.3.0 ASDS wave predictor & Moving-Deck GFOLD MPC."""
        return cls(
            use_wgs84_gravity=True,
            use_dual_tank_mass_props=True,
            use_srp_iip_feedforward=True,
            use_ground_effect_feedforward=True,
            use_structural_filter=True,
            use_strapdown_mekf=True,
            use_online_mpc=True,
            use_fdir_v2=True,
            use_asds_landing=True,
            asds_auto_select=bool(auto_select),
            asds_anchor_xy_m=(float(anchor_xy_m[0]), float(anchor_xy_m[1])),
            asds_deck_mean_z_m=float(deck_mean_z_m),
            asds_wave_sync_weight=float(wave_sync_weight),
        )

    @classmethod
    def block2_v31(cls) -> GncV2Config:
        """Full v2 GNC + v3.1.0 Block 2 high-margin hardening (<=90% safety margin target)."""
        return cls(
            use_wgs84_gravity=True,
            use_dual_tank_mass_props=True,
            use_srp_iip_feedforward=True,
            use_ground_effect_feedforward=True,
            use_structural_filter=True,
            use_strapdown_mekf=True,
            use_online_mpc=True,
            use_fdir_v2=True,
            use_block2_margin_hardening=True,
        )

    @classmethod
    def asds_wet_v31(
        cls,
        *,
        anchor_xy_m: tuple[float, float] = (358_000.0, -5_600.0),
        auto_select: bool = False,
        deck_mean_z_m: float = 4.0,
        wave_sync_weight: float = 12.0,
    ) -> GncV2Config:
        """ASDS v2.3 GNC + v3.1.0 Block 2 high-margin hardening for wet moving decks."""
        return cls(
            use_wgs84_gravity=True,
            use_dual_tank_mass_props=True,
            use_srp_iip_feedforward=True,
            use_ground_effect_feedforward=True,
            use_structural_filter=True,
            use_strapdown_mekf=True,
            use_online_mpc=True,
            use_fdir_v2=True,
            use_asds_landing=True,
            asds_auto_select=bool(auto_select),
            asds_anchor_xy_m=(float(anchor_xy_m[0]), float(anchor_xy_m[1])),
            asds_deck_mean_z_m=float(deck_mean_z_m),
            asds_wave_sync_weight=float(wave_sync_weight),
            use_block2_margin_hardening=True,
        )

    @classmethod
    def dm100r_asds_wet_v51(
        cls,
        *,
        anchor_xy_m: tuple[float, float] = DM100R_BALLISTIC_ASDS_ANCHOR_XY_M,
        auto_select: bool = False,
        deck_mean_z_m: float = 4.0,
        wave_sync_weight: float = 12.0,
    ) -> GncV2Config:
        """v5.1.0 DM100-R natural ballistic ASDS station (288 km) GNC preset."""
        return cls.asds_wet_v31(
            anchor_xy_m=anchor_xy_m,
            auto_select=auto_select,
            deck_mean_z_m=deck_mean_z_m,
            wave_sync_weight=wave_sync_weight,
        )

    @classmethod
    def dm100r_asds_wet_v60(
        cls,
        *,
        anchor_xy_m: tuple[float, float] = DM100R_V60_ASDS_ANCHOR_XY_M,
        auto_select: bool = False,
        deck_mean_z_m: float = 4.0,
        wave_sync_weight: float = 12.0,
    ) -> GncV2Config:
        """v6.0.0 DM100-R-ASDS 2.1t payload 315 km ballistic ASDS station GNC preset."""
        return cls.dm100r_asds_wet_v51(
            anchor_xy_m=anchor_xy_m,
            auto_select=auto_select,
            deck_mean_z_m=deck_mean_z_m,
            wave_sync_weight=wave_sync_weight,
        )

    @classmethod
    def full_v32(cls, **overrides: object) -> GncV2Config:
        """v3.2.0 Block 2 GNC + Hold-Down/Ullage Sequencers + Integrated Causal Sensor FDIR."""
        return cls(
            use_wgs84_gravity=True,
            use_dual_tank_mass_props=True,
            use_srp_iip_feedforward=True,
            use_ground_effect_feedforward=True,
            use_structural_filter=True,
            use_strapdown_mekf=True,
            use_online_mpc=True,
            use_fdir_v2=True,
            use_block2_margin_hardening=True,
            use_hold_down_sequencer=True,
            use_ullage_sequencer=True,
            use_sensor_fdir=True,
            **overrides,  # type: ignore[arg-type]
        )

    @classmethod
    def chopstick_v40(cls, **overrides: object) -> GncV2Config:
        """v4.0.0 Full v3.2 GNC + Mechazilla Chopstick Tower Catch terminal hover-capture."""
        return cls.full_v32(use_chopstick_catch=True, **overrides)

    @classmethod
    def dm100r_v65(cls, **overrides: object) -> GncV2Config:
        """v6.5.0 RTLS/Polar-SSO GNC: 5 Hz native C++20 FOH ADMM MPC + 3-rate avionics + L9.3."""
        params: dict[str, object] = {
            "use_native_cpp_mpc": True,
            "use_3rate_avionics": True,
            "use_v65_allocator": True,
            "use_v65_numerical_hardening": True,
            "use_v65_thermo_prop": True,
            "use_v65_smooth_gnc": True,
            "use_v65_autonomy_fdir": True,
        }
        params.update(overrides)
        return cls.full_v32(**params)  # type: ignore[arg-type]

    @classmethod
    def dm100r_asds_wet_v65(
        cls,
        *,
        anchor_xy_m: tuple[float, float] = DM100R_V60_ASDS_ANCHOR_XY_M,
        auto_select: bool = False,
        deck_mean_z_m: float = 4.0,
        wave_sync_weight: float = 12.0,
        **overrides: object,
    ) -> GncV2Config:
        """v6.5.0 DM100-R-ASDS 2.1t 315 km Wet-Deck GNC with 5 Hz native ADMM MPC & 3-rate."""
        params: dict[str, object] = {
            "use_wgs84_gravity": True,
            "use_dual_tank_mass_props": True,
            "use_srp_iip_feedforward": True,
            "use_ground_effect_feedforward": True,
            "use_structural_filter": True,
            "use_strapdown_mekf": True,
            "use_online_mpc": True,
            "use_fdir_v2": True,
            "use_asds_landing": True,
            "asds_auto_select": bool(auto_select),
            "asds_anchor_xy_m": (float(anchor_xy_m[0]), float(anchor_xy_m[1])),
            "asds_deck_mean_z_m": float(deck_mean_z_m),
            "asds_wave_sync_weight": float(wave_sync_weight),
            "use_block2_margin_hardening": True,
            "use_native_cpp_mpc": True,
            "use_3rate_avionics": True,
            "use_v65_allocator": True,
            "use_v65_numerical_hardening": True,
            "use_v65_thermo_prop": True,
            "use_v65_smooth_gnc": True,
            "use_v65_autonomy_fdir": True,
        }
        params.update(overrides)
        return cls(**params)  # type: ignore[arg-type]

    @classmethod
    def dm100r_v70(cls, **overrides: object) -> GncV2Config:
        """v7.0.0 RTLS/Polar-SSO GNC: v6.5 full stack + B15 causal ground-vortex feedforward."""
        params: dict[str, object] = {"use_v70_ground_vortex_ff": True}
        params.update(overrides)
        return cls.dm100r_v65(**params)

    @classmethod
    def dm100r_asds_wet_v70(
        cls,
        *,
        anchor_xy_m: tuple[float, float] = DM100R_V60_ASDS_ANCHOR_XY_M,
        auto_select: bool = False,
        deck_mean_z_m: float = 4.0,
        wave_sync_weight: float = 12.0,
        **overrides: object,
    ) -> GncV2Config:
        """v7.0.0 Wet-ASDS GNC: v6.5 full stack + B15 causal ground-vortex feedforward."""
        params: dict[str, object] = {"use_v70_ground_vortex_ff": True}
        params.update(overrides)
        return cls.dm100r_asds_wet_v65(
            anchor_xy_m=anchor_xy_m,
            auto_select=auto_select,
            deck_mean_z_m=deck_mean_z_m,
            wave_sync_weight=wave_sync_weight,
            **params,
        )

    @classmethod
    def dm100r_v82(cls, **overrides: object) -> GncV2Config:
        """v8.2 RTLS GNC: 3-axis Schur ADMM MPC, true zero-hover hoverslam & 12-15 deg glide."""
        params: dict[str, object] = {"use_v82_zerohover_glide": True}
        params.update(overrides)
        return cls.dm100r_v70(**params)

    @classmethod
    def dm100r_asds_wet_v82(
        cls,
        *,
        anchor_xy_m: tuple[float, float] = DM100R_V60_ASDS_ANCHOR_XY_M,
        auto_select: bool = False,
        deck_mean_z_m: float = 4.0,
        wave_sync_weight: float = 12.0,
        **overrides: object,
    ) -> GncV2Config:
        """v8.2 Wet-ASDS GNC: 3-axis Schur ADMM MPC, 9-probe wave sync & zero-hover hoverslam."""
        params: dict[str, object] = {"use_v82_zerohover_glide": True}
        params.update(overrides)
        return cls.dm100r_asds_wet_v70(
            anchor_xy_m=anchor_xy_m,
            auto_select=auto_select,
            deck_mean_z_m=deck_mean_z_m,
            wave_sync_weight=wave_sync_weight,
            **params,
        )

    @classmethod
    def dm100r_v100(cls, **overrides: object) -> GncV2Config:
        """v10.0 SOTA RTLS GNC (opt-in strictly isolated from v8.2 / v9.0 / v9.1)."""
        params: dict[str, object] = {
            "use_v100_sota_gnc": True,
            "use_v100_mr_gear": True,
            "use_v100_200hz_sprt_fdir": True,
            "cbf_enabled": True,
        }
        params.update(overrides)
        return cls.dm100r_v82(**params)

    @classmethod
    def dm100r_asds_wet_v100(
        cls,
        *,
        anchor_xy_m: tuple[float, float] = DM100R_V60_ASDS_ANCHOR_XY_M,
        auto_select: bool = False,
        deck_mean_z_m: float = 4.0,
        wave_sync_weight: float = 12.0,
        **overrides: object,
    ) -> GncV2Config:
        """v10.0 SOTA Wet-ASDS GNC (opt-in strictly isolated from v8.2 / v9.0 / v9.1)."""
        params: dict[str, object] = {
            "use_v100_sota_gnc": True,
            "use_v100_mr_gear": True,
            "use_v100_200hz_sprt_fdir": True,
            "cbf_enabled": True,
        }
        params.update(overrides)
        return cls.dm100r_asds_wet_v82(
            anchor_xy_m=anchor_xy_m,
            auto_select=auto_select,
            deck_mean_z_m=deck_mean_z_m,
            wave_sync_weight=wave_sync_weight,
            **params,
        )

    @classmethod
    def dm100r_v110(cls, **overrides: object) -> GncV2Config:
        """v11.0 Generalization-First Closed-Loop RTLS GNC (opt-in strictly isolated from v8.2 & v10.1)."""
        params: dict[str, object] = {
            "use_v110_general_gnc": True,
        }
        params.update(overrides)
        return cls.dm100r_v100(**params)

    @classmethod
    def dm100r_asds_wet_v110(
        cls,
        *,
        anchor_xy_m: tuple[float, float] = DM100R_V60_ASDS_ANCHOR_XY_M,
        auto_select: bool = False,
        deck_mean_z_m: float = 4.0,
        wave_sync_weight: float = 12.0,
        **overrides: object,
    ) -> GncV2Config:
        """v11.0 Generalization-First Closed-Loop Wet-ASDS GNC (opt-in strictly isolated from v8.2 & v10.1)."""
        params: dict[str, object] = {
            "use_v110_general_gnc": True,
        }
        params.update(overrides)
        return cls.dm100r_asds_wet_v100(
            anchor_xy_m=anchor_xy_m,
            auto_select=auto_select,
            deck_mean_z_m=deck_mean_z_m,
            wave_sync_weight=wave_sync_weight,
            **params,
        )

    @classmethod
    def dm100r_v120(cls, **overrides: object) -> GncV2Config:
        """v12.0 Clean-Sheet Modular RTLS GNC (opt-in strictly isolated from v8.2, v10.1 & v11.0)."""
        params: dict[str, object] = {
            "use_v120_clean_gnc": True,
        }
        params.update(overrides)
        return cls.dm100r_v110(**params)

    @classmethod
    def dm100r_asds_wet_v120(
        cls,
        *,
        anchor_xy_m: tuple[float, float] = DM100R_V60_ASDS_ANCHOR_XY_M,
        auto_select: bool = False,
        deck_mean_z_m: float = 4.0,
        wave_sync_weight: float = 12.0,
        **overrides: object,
    ) -> GncV2Config:
        """v12.0 Clean-Sheet Modular Wet-ASDS GNC (opt-in strictly isolated from v8.2, v10.1 & v11.0)."""
        params: dict[str, object] = {
            "use_v120_clean_gnc": True,
        }
        params.update(overrides)
        return cls.dm100r_asds_wet_v110(
            anchor_xy_m=anchor_xy_m,
            auto_select=auto_select,
            deck_mean_z_m=deck_mean_z_m,
            wave_sync_weight=wave_sync_weight,
            **params,
        )


@dataclass(frozen=True, slots=True)
class MassProperties3D:
    total_mass_kg: float
    cg_station_m: float
    inertia_diag_kg_m2: tuple[float, float, float]
    fuel_height_m: float


def elliptical_tank_liquid_props(
    liquid_mass_kg: float,
    density_kg_m3: float,
    radius_m: float,
    bottom_m: float,
    dome_depth_m: float,
    use_dome: bool,
) -> tuple[float, float, float, float, float]:
    """Return `(height_m, cg_station_m, i_lat_cg, i_zz_solid, surf_radius_m)`.

    Exact IEEE-754 float64 mirror of `dm100::abi::elliptical_tank_liquid_props`.
    """
    m = max(0.0, float(liquid_mass_kg))
    rho = max(1.0, float(density_kg_m3))
    r = max(0.05, float(radius_m))
    r2 = r * r
    area = pi * r2
    if m <= 1e-12:
        sr = r * sqrt(0.08) if (use_dome and dome_depth_m > 1e-9) else r
        return (0.0, float(bottom_m), 0.0, 0.0, sr)
    if (not use_dome) or dome_depth_m <= 1e-9:
        h = m / (rho * area)
        cg = float(bottom_m) + 0.5 * h
        i_lat = m * (h * h / 12.0 + r2 / 4.0)
        i_zz = 0.5 * m * r2
        return (h, cg, i_lat, i_zz, r)
    b = float(dome_depth_m)
    v_liq = m / rho
    v_dome = (2.0 / 3.0) * area * b
    if v_liq <= v_dome:
        w = max(0.0, min(1.0, v_liq / v_dome))
        ang = (2.0 * pi - acos(max(-1.0, min(1.0, 1.0 - w)))) / 3.0
        eta = max(0.0, min(1.0, 1.0 + 2.0 * cos(ang)))
        h = eta * b
        y_cg = (b * eta * (8.0 - 3.0 * eta) / (4.0 * (3.0 - eta))) if eta > 1e-12 else 0.0
        e3 = eta * eta * eta
        e4 = e3 * eta
        e5 = e4 * eta
        i_zz = 0.5 * rho * pi * (r2 * r2) * b * ((4.0 / 3.0) * e3 - e4 + 0.2 * e5)
        i_lat_apex = 0.5 * i_zz + rho * area * (b * b * b) * (0.5 * e4 - 0.2 * e5)
        i_lat = max(0.0, i_lat_apex - m * y_cg * y_cg)
        surf_r = r * sqrt(max(0.08, 2.0 * eta - eta * eta))
        return (h, float(bottom_m) + y_cg, i_lat, i_zz, surf_r)
    h_cyl = (v_liq - v_dome) / area
    h = b + h_cyl
    m_dome = rho * v_dome
    m_cyl = max(0.0, m - m_dome)
    y_dome = 0.625 * b
    y_cyl = b + 0.5 * h_cyl
    y_cg = (m_dome * y_dome + m_cyl * y_cyl) / m
    i_zz = 0.4 * m_dome * r2 + 0.5 * m_cyl * r2
    i_lat_dome_cg = m_dome * (0.2 * r2 + (19.0 / 320.0) * b * b)
    i_lat_cyl_cg = m_cyl * (h_cyl * h_cyl / 12.0 + 0.25 * r2)
    dy_d = y_dome - y_cg
    dy_c = y_cyl - y_cg
    i_lat = i_lat_dome_cg + m_dome * dy_d * dy_d + i_lat_cyl_cg + m_cyl * dy_c * dy_c
    return (h, float(bottom_m) + y_cg, i_lat, i_zz, r)


def dual_tank_propellant_levels(
    main_propellant_kg: float,
    geom: DualTankGeometry | None = None,
    *,
    use_dome: bool = False,
    m_lox_override_kg: float | None = None,
    m_ch4_override_kg: float | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Return `(m_lox, h_lox, cg_lox, m_ch4, h_ch4, cg_ch4)` for common-bulkhead LOX/CH4 tanks."""
    dtg = geom or DualTankGeometry()
    main = max(0.0, float(main_propellant_kg))
    m_lox = (
        max(0.0, float(m_lox_override_kg))
        if m_lox_override_kg is not None
        else (main * dtg.lox_mass_fraction)
    )
    m_ch4 = (
        max(0.0, float(m_ch4_override_kg))
        if m_ch4_override_kg is not None
        else max(0.0, main - m_lox)
    )
    h_lox, cg_lox, _, _, _ = elliptical_tank_liquid_props(
        m_lox,
        dtg.lox_density_kg_m3,
        dtg.tank_inner_radius_m,
        dtg.lox_bottom_m,
        dtg.common_bulkhead_dome_depth_m,
        use_dome,
    )
    h_ch4, cg_ch4, _, _, _ = elliptical_tank_liquid_props(
        m_ch4,
        dtg.ch4_density_kg_m3,
        dtg.tank_inner_radius_m,
        dtg.ch4_bottom_m,
        dtg.common_bulkhead_dome_depth_m,
        use_dome,
    )
    return (m_lox, h_lox, cg_lox, m_ch4, h_ch4, cg_ch4)


def mass_properties_3d(
    total_mass_kg: float,
    gear_extension: float,
    *,
    vehicle: DM100VehicleConfig | None = None,
    upper_attached: bool = False,
    airframe_mass_offset_kg: float = 0.0,
    inertia_scale: float = 1.0,
    inertia_roll_scale: float | None = None,
    dual_tank: bool = False,
    rcs_propellant_kg: float | None = None,
    dual_tank_geom: DualTankGeometry | None = None,
    m_lox_override_kg: float | None = None,
    m_ch4_override_kg: float | None = None,
) -> MassProperties3D:
    """Compute exact 3D mass, COM station, and diagonal inertia (Ixx, Iyy, Izz).

    When `dual_tank=False` (default), reproduces DM100 3D v1.0 (and DM100 2D in XZ) bit-for-bit.
    When `dual_tank=True`, separates upper LOX (`z=9.20 m`) and lower CH4 (`z=2.60 m`) tanks plus
    dedicated RCS propellant at `rcs_station_m=22.4 m`.
    """
    cfg = vehicle or DM100VehicleConfig()
    g = cfg.geometry
    gear = cfg.landing_gear
    fins = cfg.fins
    upper_mass = cfg.upper_stage.total_mass_kg
    roll_sc = inertia_scale if inertia_roll_scale is None else inertia_roll_scale

    airframe_mass = g.airframe_mass_kg + airframe_mass_offset_kg
    fixed_dry = (
        g.engine_mass_kg
        + airframe_mass
        + g.gear_mass_kg
        + fins.mass_kg
        + (upper_mass if upper_attached else 0.0)
    )

    if dual_tank:
        dtg = dual_tank_geom or DualTankGeometry()
        avail_prop = max(0.0, total_mass_kg - fixed_dry)
        if rcs_propellant_kg is None:
            rcs_mass = min(cfg.propellant.rcs_propellant_kg, avail_prop)
        else:
            rcs_mass = max(0.0, min(float(rcs_propellant_kg), avail_prop))
        main_prop = max(0.0, avail_prop - rcs_mass)

        r = g.body_radius_m
        r2 = r * r
        r_in = dtg.tank_inner_radius_m
        use_dome = cfg.use_v60_core_physics
        m_lox = (
            max(0.0, float(m_lox_override_kg))
            if m_lox_override_kg is not None
            else (main_prop * dtg.lox_mass_fraction)
        )
        m_ch4 = (
            max(0.0, float(m_ch4_override_kg))
            if m_ch4_override_kg is not None
            else max(0.0, main_prop - m_lox)
        )
        h_lox, st_lox, i_lox, izz_lox_solid, _ = elliptical_tank_liquid_props(
            m_lox,
            dtg.lox_density_kg_m3,
            r_in,
            dtg.lox_bottom_m,
            dtg.common_bulkhead_dome_depth_m,
            use_dome,
        )
        h_ch4, st_ch4, i_ch4, izz_ch4_solid, _ = elliptical_tank_liquid_props(
            m_ch4,
            dtg.ch4_density_kg_m3,
            r_in,
            dtg.ch4_bottom_m,
            dtg.common_bulkhead_dome_depth_m,
            use_dome,
        )
        # L2.4: Baffled cryogenic liquid roll-inertia participation factor (~18% vs rigid solid)
        kappa_roll = 0.18 if cfg.use_v60_core_physics else 1.0
        izz_lox = kappa_roll * izz_lox_solid
        izz_ch4 = kappa_roll * izz_ch4_solid

        dep = max(0.0, min(1.0, gear_extension))
        gear_st = (1.0 - dep) * g.gear_retracted_station_m + dep * g.gear_deployed_station_m
        gear_r = (1.0 - dep) * r + dep * (0.5 * gear.half_span_m)

        m_eng = g.engine_mass_kg
        s_eng = g.engine_station_m
        i_eng = m_eng * ((2.0 * s_eng) ** 2 / 12.0 + g.nozzle_radius_m**2 / 4.0)
        izz_eng = 0.5 * m_eng * (g.nozzle_radius_m**2)

        s_air = g.airframe_station_m
        i_air = airframe_mass * (g.body_length_m**2 / 12.0 + r2 / 4.0)
        izz_air = airframe_mass * r2

        m_gear = g.gear_mass_kg
        i_gear = m_gear * (gear_r**2)
        izz_gear = m_gear * (gear_r**2)

        s_rcs = g.rcs_station_m
        i_rcs = rcs_mass * (0.5 * r2)
        izz_rcs = rcs_mass * r2

        m_fin = fins.mass_kg
        i_fin = m_fin * (fins.mean_mass_radius_m**2)
        izz_fin = m_fin * (fins.mean_mass_radius_m**2)

        tot = m_eng + airframe_mass + m_gear + m_lox + m_ch4 + rcs_mass + m_fin
        mom = (
            m_eng * s_eng
            + airframe_mass * s_air
            + m_gear * gear_st
            + m_lox * st_lox
            + m_ch4 * st_ch4
            + rcs_mass * s_rcs
            + m_fin * fins.station_m
        )
        if upper_attached:
            tot += upper_mass
            mom += upper_mass * g.upper_station_m
        cg = mom / tot

        i_lat = (
            i_eng
            + m_eng * (s_eng - cg) ** 2
            + i_air
            + airframe_mass * (s_air - cg) ** 2
            + i_gear
            + m_gear * (gear_st - cg) ** 2
            + i_lox
            + m_lox * (st_lox - cg) ** 2
            + i_ch4
            + m_ch4 * (st_ch4 - cg) ** 2
            + i_rcs
            + rcs_mass * (s_rcs - cg) ** 2
            + i_fin
            + m_fin * (fins.station_m - cg) ** 2
        )
        izz_booster = izz_eng + izz_air + izz_gear + izz_lox + izz_ch4 + izz_rcs + izz_fin

        if upper_attached:
            i_up = upper_mass * (g.upper_length_m**2 / 12.0 + r2 / 4.0)
            izz_up = 0.5 * upper_mass * r2
            booster_tot = tot - upper_mass
            booster_cg = (mom - upper_mass * g.upper_station_m) / booster_tot
            booster_i = (
                i_eng
                + m_eng * (s_eng - booster_cg) ** 2
                + i_air
                + airframe_mass * (s_air - booster_cg) ** 2
                + i_gear
                + m_gear * (gear_st - booster_cg) ** 2
                + i_lox
                + m_lox * (st_lox - booster_cg) ** 2
                + i_ch4
                + m_ch4 * (st_ch4 - booster_cg) ** 2
                + i_rcs
                + rcs_mass * (s_rcs - booster_cg) ** 2
                + i_fin
                + m_fin * (fins.station_m - booster_cg) ** 2
            )
            i_lat = (
                i_lat
                + (inertia_scale - 1.0) * booster_i
                + i_up
                + upper_mass * (g.upper_station_m - cg) ** 2
            )
            i_roll = roll_sc * izz_booster + izz_up
        else:
            i_lat *= inertia_scale
            i_roll = roll_sc * izz_booster

        return MassProperties3D(
            total_mass_kg=float(tot),
            cg_station_m=float(cg),
            inertia_diag_kg_m2=(float(i_lat), float(i_lat), float(i_roll)),
            fuel_height_m=float(h_lox + h_ch4),
        )

    # Exact legacy v1 homogeneous-tank branch (bit-for-bit untouched)
    fuel = max(0.0, total_mass_kg - fixed_dry)

    r = g.body_radius_m
    r2 = r * r
    fuel_h = fuel / (g.propellant_density_kg_m3 * pi * r2)
    fuel_st = g.tank_bottom_m + 0.5 * fuel_h
    dep = max(0.0, min(1.0, gear_extension))
    gear_st = (1.0 - dep) * g.gear_retracted_station_m + dep * g.gear_deployed_station_m
    gear_r = (1.0 - dep) * r + dep * (0.5 * gear.half_span_m)

    m_eng = g.engine_mass_kg
    s_eng = g.engine_station_m
    i_eng = m_eng * ((2.0 * s_eng) ** 2 / 12.0 + g.nozzle_radius_m**2 / 4.0)
    izz_eng = 0.5 * m_eng * (g.nozzle_radius_m**2)

    s_air = g.airframe_station_m
    i_air = airframe_mass * (g.body_length_m**2 / 12.0 + r2 / 4.0)
    izz_air = airframe_mass * r2  # thin-walled cylindrical shell

    m_gear = g.gear_mass_kg
    i_gear = m_gear * (gear_r**2)
    izz_gear = m_gear * (gear_r**2)

    i_fuel = fuel * (fuel_h * fuel_h / 12.0 + r2 / 4.0)
    izz_fuel = 0.5 * fuel * r2  # solid propellant column

    m_fin = fins.mass_kg
    i_fin = m_fin * (fins.mean_mass_radius_m**2)
    izz_fin = m_fin * (fins.mean_mass_radius_m**2)

    tot = m_eng + airframe_mass + m_gear + fuel + m_fin
    mom = (
        m_eng * s_eng
        + airframe_mass * s_air
        + m_gear * gear_st
        + fuel * fuel_st
        + m_fin * fins.station_m
    )
    if upper_attached:
        tot += upper_mass
        mom += upper_mass * g.upper_station_m
    cg = mom / tot

    i_lat = (
        i_eng
        + m_eng * (s_eng - cg) ** 2
        + i_air
        + airframe_mass * (s_air - cg) ** 2
        + i_gear
        + m_gear * (gear_st - cg) ** 2
        + i_fuel
        + fuel * (fuel_st - cg) ** 2
        + i_fin
        + m_fin * (fins.station_m - cg) ** 2
    )
    izz_booster = izz_eng + izz_air + izz_gear + izz_fuel + izz_fin

    if upper_attached:
        i_up = upper_mass * (g.upper_length_m**2 / 12.0 + r2 / 4.0)
        izz_up = 0.5 * upper_mass * r2
        booster_tot = tot - upper_mass
        booster_cg = (mom - upper_mass * g.upper_station_m) / booster_tot
        booster_i = (
            i_eng
            + m_eng * (s_eng - booster_cg) ** 2
            + i_air
            + airframe_mass * (s_air - booster_cg) ** 2
            + i_gear
            + m_gear * (gear_st - booster_cg) ** 2
            + i_fuel
            + fuel * (fuel_st - booster_cg) ** 2
            + i_fin
            + m_fin * (fins.station_m - booster_cg) ** 2
        )
        i_lat = (
            i_lat
            + (inertia_scale - 1.0) * booster_i
            + i_up
            + upper_mass * (g.upper_station_m - cg) ** 2
        )
        i_roll = roll_sc * izz_booster + izz_up
    else:
        i_lat *= inertia_scale
        i_roll = roll_sc * izz_booster

    return MassProperties3D(
        total_mass_kg=float(tot),
        cg_station_m=float(cg),
        inertia_diag_kg_m2=(float(i_lat), float(i_lat), float(i_roll)),
        fuel_height_m=float(fuel_h),
    )


def load_vehicle_config(path: str | Path | None = None) -> DM100VehicleConfig:
    """Load DM100VehicleConfig from YAML (defaults to configs/vehicle_dm100.yaml)."""
    if path is None:
        return DM100VehicleConfig()
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("Vehicle config YAML must have schema_version: 1")
    return DM100VehicleConfig(
        root_seed=int(raw.get("root_seed", 378)),
        vehicle_name=str(raw.get("vehicle_name", "DM100-3D")),
        geometry=VehicleGeometry(**raw.get("geometry", {})),
        propellant=PropellantBudget(**raw.get("propellant", {})),
        propulsion=PropulsionConfig(**raw.get("propulsion", {})),
        aerodynamics=AeroConfig(**raw.get("aerodynamics", {})),
        fins=GridFinConfig(**raw.get("fins", {})),
        landing_gear=LandingGearConfig(**raw.get("landing_gear", {})),
        upper_stage=UpperStageConfig(**raw.get("upper_stage", {})),
        safety=FlightSafetyLimits(**raw.get("safety", {})),
        ascent_gate=AscentGateConfig(**raw.get("ascent_gate", {})),
    )
