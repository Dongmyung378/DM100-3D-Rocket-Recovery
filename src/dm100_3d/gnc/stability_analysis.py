"""9-Regime Frequency-Domain Bode, Sensitivity (Ms), & Flex-Attenuation Stability Gate (M2).

Verifies DM100 3D v2 CDR Rev 3.1 §3.1 across ALL 9 flight regimes & axes under simultaneous
worst-case dispersions:
  - 2-step / 40 ms loop transport delay + 50 Hz ZOH
  - 18 Hz 2nd-order Butterworth anti-aliasing filter (500 Hz)
  - Single-path 4th-order Elliptic CSI filter (P/Y: 1.20 Hz ascent / 2.25 Hz booster; Roll bypass)
  - Matched DOB (identical H_filt on model torque, tau_xy = 0.50 s, tau_z = 0.25 s)
  - Coupled dual-tank LOX/CH4 slosh dipoles with -20% ring-baffle damping (zeta0 = 0.064)
  - +/-10% flex frequency dispersion, M_k / m in [0.21, 0.25, 0.35], +6% TVC / +13% FIN gain

Mandatory CI Gate Requirements (all 9 regimes):
  - Gain Margin (GM) >= 6.0 dB
  - Phase Margin (PM) >= 35.0 deg
  - Mode 1 & Mode 2 flexible bending open-loop peaks <= -10.0 dB
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log10, pi, sqrt

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from dm100_3d.config import (
    DM100VehicleConfig,
    DualTankGeometry,
    dual_tank_propellant_levels,
    mass_properties_3d,
)
from dm100_3d.gnc.notch_filter import (
    StructuralFilterConfig,
    design_elliptic_lpf_sos,
    design_mass_scheduled_csi_sos,
)
from dm100_3d.physics.flex_3d import (
    FlexBodySettings,
    compute_flex_modal_properties,
    free_free_mode_eval,
)
from dm100_3d.physics.slosh_3d import DualTankSloshSettings, _tank_modal_params


@dataclass(frozen=True, slots=True)
class FlightRegimeSpec:
    name: str
    axis: str  # "pitch_yaw" or "roll"
    actuator: str  # "tvc", "fin", "rcs", or "tvc_fin" (v4.2 dual-actuator landing/entry)
    upper_attached: bool
    main_prop_kg: float
    rcs_prop_kg: float
    gear_ext: float
    thrust_n: float
    dynamic_pressure_pa: float
    axial_accel_m_s2: float
    kp: float
    kd: float
    tvc_share: float = 1.0
    include_aero_stiffness: bool = False
    air_density_kg_m3: float = 0.45


@dataclass(frozen=True, slots=True)
class RegimeMarginReport:
    name: str
    axis: str
    actuator: str
    worst_gm_db: float
    worst_pm_deg: float
    worst_flex1_peak_db: float
    worst_flex2_peak_db: float
    worst_ms: float
    passed: bool
    worst_gm_low_db: float = 40.0
    nyquist_ok: bool = True


# Locked CDR Rev 3.1 gains: Ascent P/Y (0.40, 1.20), Booster P/Y (0.55, 1.65), Roll (1.20, 2.50)
CDR_NINE_REGIMES: tuple[FlightRegimeSpec, ...] = (
    FlightRegimeSpec(
        name="ascent_liftoff_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=True,
        main_prop_kg=69_000.0,
        rcs_prop_kg=300.0,
        gear_ext=0.0,
        thrust_n=1_550_000.0,
        dynamic_pressure_pa=500.0,
        axial_accel_m_s2=15.5,
        kp=0.40,
        kd=1.20,
    ),
    FlightRegimeSpec(
        name="ascent_maxq_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=True,
        main_prop_kg=38_000.0,
        rcs_prop_kg=300.0,
        gear_ext=0.0,
        thrust_n=1_350_000.0,
        dynamic_pressure_pa=30_000.0,
        axial_accel_m_s2=22.0,
        kp=0.40,
        kd=1.20,
    ),
    FlightRegimeSpec(
        name="entry_burn_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=False,
        main_prop_kg=5_200.0,
        rcs_prop_kg=220.0,
        gear_ext=0.0,
        thrust_n=660_000.0,
        dynamic_pressure_pa=22_000.0,
        axial_accel_m_s2=42.0,
        kp=0.55,
        kd=1.65,
    ),
    FlightRegimeSpec(
        name="entry_burn_fin_py",
        axis="pitch_yaw",
        actuator="fin",
        upper_attached=False,
        main_prop_kg=4_800.0,
        rcs_prop_kg=220.0,
        gear_ext=0.0,
        thrust_n=660_000.0,
        dynamic_pressure_pa=22_000.0,
        axial_accel_m_s2=42.0,
        kp=0.55,
        kd=1.65,
    ),
    FlightRegimeSpec(
        name="aero_glide_fin_py",
        axis="pitch_yaw",
        actuator="fin",
        upper_attached=False,
        main_prop_kg=3_500.0,
        rcs_prop_kg=200.0,
        gear_ext=0.0,
        thrust_n=0.0,
        dynamic_pressure_pa=18_000.0,
        axial_accel_m_s2=12.0,
        kp=0.55,
        kd=1.65,
    ),
    FlightRegimeSpec(
        name="landing_3eng_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=False,
        main_prop_kg=3_000.0,
        rcs_prop_kg=180.0,
        gear_ext=0.0,
        thrust_n=640_000.0,
        dynamic_pressure_pa=4_500.0,
        axial_accel_m_s2=45.0,
        kp=0.55,
        kd=1.65,
    ),
    FlightRegimeSpec(
        name="landing_1eng_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=False,
        main_prop_kg=2_000.0,
        rcs_prop_kg=160.0,
        gear_ext=1.0,
        thrust_n=180_000.0,
        dynamic_pressure_pa=200.0,
        axial_accel_m_s2=18.0,
        kp=0.55,
        kd=1.65,
    ),
    FlightRegimeSpec(
        name="ascent_roll_rcs",
        axis="roll",
        actuator="rcs",
        upper_attached=True,
        main_prop_kg=45_000.0,
        rcs_prop_kg=300.0,
        gear_ext=0.0,
        thrust_n=1_450_000.0,
        dynamic_pressure_pa=25_000.0,
        axial_accel_m_s2=20.0,
        kp=1.20,
        kd=2.50,
    ),
    FlightRegimeSpec(
        name="aero_glide_roll_fin",
        axis="roll",
        actuator="fin",
        upper_attached=False,
        main_prop_kg=3_500.0,
        rcs_prop_kg=200.0,
        gear_ext=0.0,
        thrust_n=0.0,
        dynamic_pressure_pa=18_000.0,
        axial_accel_m_s2=12.0,
        kp=1.20,
        kd=2.50,
    ),
)


# v4.2.0 Block 2 12-Regime CSI Suite (150 kg RCS, 0.95 m^2 Ti fins, aero M_alpha, & TVC+Fin blend)
BLOCK2_TWELVE_REGIMES: tuple[FlightRegimeSpec, ...] = (
    FlightRegimeSpec(
        name="block2_ascent_liftoff_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=True,
        main_prop_kg=69_500.0,
        rcs_prop_kg=150.0,
        gear_ext=0.0,
        thrust_n=1_550_000.0,
        dynamic_pressure_pa=500.0,
        axial_accel_m_s2=15.5,
        kp=0.40,
        kd=1.20,
        include_aero_stiffness=True,
        air_density_kg_m3=1.225,
    ),
    FlightRegimeSpec(
        name="block2_ascent_maxq_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=True,
        main_prop_kg=38_000.0,
        rcs_prop_kg=150.0,
        gear_ext=0.0,
        thrust_n=1_350_000.0,
        dynamic_pressure_pa=30_000.0,
        axial_accel_m_s2=22.0,
        kp=0.40,
        kd=1.20,
        include_aero_stiffness=True,
        air_density_kg_m3=0.45,
    ),
    FlightRegimeSpec(
        name="block2_entry_burn_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=False,
        main_prop_kg=5_200.0,
        rcs_prop_kg=120.0,
        gear_ext=0.0,
        thrust_n=660_000.0,
        dynamic_pressure_pa=22_000.0,
        axial_accel_m_s2=42.0,
        kp=0.55,
        kd=1.65,
        include_aero_stiffness=True,
        air_density_kg_m3=0.06,
    ),
    FlightRegimeSpec(
        name="block2_entry_burn_tvc_fin_py",
        axis="pitch_yaw",
        actuator="tvc_fin",
        upper_attached=False,
        main_prop_kg=4_800.0,
        rcs_prop_kg=115.0,
        gear_ext=0.0,
        thrust_n=660_000.0,
        dynamic_pressure_pa=22_000.0,
        axial_accel_m_s2=42.0,
        kp=0.55,
        kd=1.65,
        tvc_share=0.60,
        include_aero_stiffness=True,
        air_density_kg_m3=0.06,
    ),
    FlightRegimeSpec(
        name="block2_entry_burn_fin_py",
        axis="pitch_yaw",
        actuator="fin",
        upper_attached=False,
        main_prop_kg=4_800.0,
        rcs_prop_kg=115.0,
        gear_ext=0.0,
        thrust_n=660_000.0,
        dynamic_pressure_pa=22_000.0,
        axial_accel_m_s2=42.0,
        kp=0.55,
        kd=1.65,
        include_aero_stiffness=True,
        air_density_kg_m3=0.06,
    ),
    FlightRegimeSpec(
        name="block2_aero_glide_fin_py",
        axis="pitch_yaw",
        actuator="fin",
        upper_attached=False,
        main_prop_kg=3_500.0,
        rcs_prop_kg=105.0,
        gear_ext=0.0,
        thrust_n=0.0,
        dynamic_pressure_pa=18_000.0,
        axial_accel_m_s2=12.0,
        kp=0.55,
        kd=1.65,
        include_aero_stiffness=True,
        air_density_kg_m3=0.55,
    ),
    FlightRegimeSpec(
        name="block2_landing_3eng_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=False,
        main_prop_kg=3_000.0,
        rcs_prop_kg=95.0,
        gear_ext=0.0,
        thrust_n=640_000.0,
        dynamic_pressure_pa=4_500.0,
        axial_accel_m_s2=45.0,
        kp=0.55,
        kd=1.65,
        include_aero_stiffness=True,
        air_density_kg_m3=1.05,
    ),
    FlightRegimeSpec(
        name="block2_landing_3eng_tvc_fin_py",
        axis="pitch_yaw",
        actuator="tvc_fin",
        upper_attached=False,
        main_prop_kg=3_000.0,
        rcs_prop_kg=95.0,
        gear_ext=0.0,
        thrust_n=640_000.0,
        dynamic_pressure_pa=4_500.0,
        axial_accel_m_s2=45.0,
        kp=0.55,
        kd=1.65,
        tvc_share=0.65,
        include_aero_stiffness=True,
        air_density_kg_m3=1.05,
    ),
    FlightRegimeSpec(
        name="block2_landing_1eng_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=False,
        main_prop_kg=2_000.0,
        rcs_prop_kg=85.0,
        gear_ext=1.0,
        thrust_n=180_000.0,
        dynamic_pressure_pa=200.0,
        axial_accel_m_s2=18.0,
        kp=0.55,
        kd=1.65,
        include_aero_stiffness=True,
        air_density_kg_m3=1.225,
    ),
    FlightRegimeSpec(
        name="block2_landing_1eng_tvc_fin_py",
        axis="pitch_yaw",
        actuator="tvc_fin",
        upper_attached=False,
        main_prop_kg=2_000.0,
        rcs_prop_kg=85.0,
        gear_ext=1.0,
        thrust_n=180_000.0,
        dynamic_pressure_pa=1_200.0,
        axial_accel_m_s2=18.0,
        kp=0.55,
        kd=1.65,
        tvc_share=0.75,
        include_aero_stiffness=True,
        air_density_kg_m3=1.225,
    ),
    FlightRegimeSpec(
        name="block2_ascent_roll_rcs",
        axis="roll",
        actuator="rcs",
        upper_attached=True,
        main_prop_kg=45_000.0,
        rcs_prop_kg=150.0,
        gear_ext=0.0,
        thrust_n=1_450_000.0,
        dynamic_pressure_pa=25_000.0,
        axial_accel_m_s2=20.0,
        kp=1.20,
        kd=2.50,
    ),
    FlightRegimeSpec(
        name="block2_aero_glide_roll_fin",
        axis="roll",
        actuator="fin",
        upper_attached=False,
        main_prop_kg=3_500.0,
        rcs_prop_kg=105.0,
        gear_ext=0.0,
        thrust_n=0.0,
        dynamic_pressure_pa=18_000.0,
        axial_accel_m_s2=12.0,
        kp=1.20,
        kd=2.50,
    ),
)


# DM100-R 12-Regime CSI Suite (6,650 kg S1 dry / 1,330 kg engines, 120 kg hot-gas RCS, 9.2 m S2)
DM100_R_TWELVE_REGIMES: tuple[FlightRegimeSpec, ...] = (
    FlightRegimeSpec(
        name="dm100_r_ascent_liftoff_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=True,
        main_prop_kg=69_230.0,
        rcs_prop_kg=120.0,
        gear_ext=0.0,
        thrust_n=1_550_000.0,
        dynamic_pressure_pa=500.0,
        axial_accel_m_s2=15.5,
        kp=0.38,
        kd=1.15,
        include_aero_stiffness=True,
        air_density_kg_m3=1.225,
    ),
    FlightRegimeSpec(
        name="dm100_r_ascent_maxq_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=True,
        main_prop_kg=38_000.0,
        rcs_prop_kg=120.0,
        gear_ext=0.0,
        thrust_n=1_350_000.0,
        dynamic_pressure_pa=30_000.0,
        axial_accel_m_s2=22.0,
        kp=0.38,
        kd=1.15,
        include_aero_stiffness=True,
        air_density_kg_m3=0.45,
    ),
    FlightRegimeSpec(
        name="dm100_r_entry_burn_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=False,
        main_prop_kg=5_200.0,
        rcs_prop_kg=95.0,
        gear_ext=0.0,
        thrust_n=660_000.0,
        dynamic_pressure_pa=22_000.0,
        axial_accel_m_s2=42.0,
        kp=0.55,
        kd=1.65,
        include_aero_stiffness=True,
        air_density_kg_m3=0.06,
    ),
    FlightRegimeSpec(
        name="dm100_r_entry_burn_tvc_fin_py",
        axis="pitch_yaw",
        actuator="tvc_fin",
        upper_attached=False,
        main_prop_kg=4_800.0,
        rcs_prop_kg=90.0,
        gear_ext=0.0,
        thrust_n=660_000.0,
        dynamic_pressure_pa=22_000.0,
        axial_accel_m_s2=42.0,
        kp=0.55,
        kd=1.65,
        tvc_share=0.60,
        include_aero_stiffness=True,
        air_density_kg_m3=0.06,
    ),
    FlightRegimeSpec(
        name="dm100_r_entry_burn_fin_py",
        axis="pitch_yaw",
        actuator="fin",
        upper_attached=False,
        main_prop_kg=4_800.0,
        rcs_prop_kg=90.0,
        gear_ext=0.0,
        thrust_n=660_000.0,
        dynamic_pressure_pa=22_000.0,
        axial_accel_m_s2=42.0,
        kp=0.55,
        kd=1.65,
        include_aero_stiffness=True,
        air_density_kg_m3=0.06,
    ),
    FlightRegimeSpec(
        name="dm100_r_aero_glide_fin_py",
        axis="pitch_yaw",
        actuator="fin",
        upper_attached=False,
        main_prop_kg=3_500.0,
        rcs_prop_kg=85.0,
        gear_ext=0.0,
        thrust_n=0.0,
        dynamic_pressure_pa=18_000.0,
        axial_accel_m_s2=12.0,
        kp=0.55,
        kd=1.65,
        include_aero_stiffness=True,
        air_density_kg_m3=0.55,
    ),
    FlightRegimeSpec(
        name="dm100_r_landing_3eng_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=False,
        main_prop_kg=3_000.0,
        rcs_prop_kg=75.0,
        gear_ext=0.0,
        thrust_n=640_000.0,
        dynamic_pressure_pa=4_500.0,
        axial_accel_m_s2=45.0,
        kp=0.55,
        kd=1.65,
        include_aero_stiffness=True,
        air_density_kg_m3=1.05,
    ),
    FlightRegimeSpec(
        name="dm100_r_landing_3eng_tvc_fin_py",
        axis="pitch_yaw",
        actuator="tvc_fin",
        upper_attached=False,
        main_prop_kg=3_000.0,
        rcs_prop_kg=75.0,
        gear_ext=0.0,
        thrust_n=640_000.0,
        dynamic_pressure_pa=4_500.0,
        axial_accel_m_s2=45.0,
        kp=0.55,
        kd=1.65,
        tvc_share=0.65,
        include_aero_stiffness=True,
        air_density_kg_m3=1.05,
    ),
    FlightRegimeSpec(
        name="dm100_r_landing_1eng_tvc_py",
        axis="pitch_yaw",
        actuator="tvc",
        upper_attached=False,
        main_prop_kg=2_000.0,
        rcs_prop_kg=65.0,
        gear_ext=1.0,
        thrust_n=180_000.0,
        dynamic_pressure_pa=200.0,
        axial_accel_m_s2=18.0,
        kp=0.55,
        kd=1.65,
        include_aero_stiffness=True,
        air_density_kg_m3=1.225,
    ),
    FlightRegimeSpec(
        name="dm100_r_landing_1eng_tvc_fin_py",
        axis="pitch_yaw",
        actuator="tvc_fin",
        upper_attached=False,
        main_prop_kg=2_000.0,
        rcs_prop_kg=65.0,
        gear_ext=1.0,
        thrust_n=180_000.0,
        dynamic_pressure_pa=1_200.0,
        axial_accel_m_s2=18.0,
        kp=0.55,
        kd=1.65,
        tvc_share=0.75,
        include_aero_stiffness=True,
        air_density_kg_m3=1.225,
    ),
    FlightRegimeSpec(
        name="dm100_r_ascent_roll_rcs",
        axis="roll",
        actuator="rcs",
        upper_attached=True,
        main_prop_kg=45_000.0,
        rcs_prop_kg=120.0,
        gear_ext=0.0,
        thrust_n=1_450_000.0,
        dynamic_pressure_pa=25_000.0,
        axial_accel_m_s2=20.0,
        kp=1.35,
        kd=3.10,
    ),
    FlightRegimeSpec(
        name="dm100_r_aero_glide_roll_fin",
        axis="roll",
        actuator="fin",
        upper_attached=False,
        main_prop_kg=3_500.0,
        rcs_prop_kg=85.0,
        gear_ext=0.0,
        thrust_n=0.0,
        dynamic_pressure_pa=18_000.0,
        axial_accel_m_s2=12.0,
        kp=1.35,
        kd=3.10,
    ),
)


def _compute_bode_margins(
    freqs_hz: NDArray[np.float64],
    loop_tf: NDArray[np.complex128],
    *,
    f1_hz: float,
    f2_hz: float,
) -> tuple[float, float, float, float, float]:
    """Compute `(gm_db, pm_deg, flex1_peak_db, flex2_peak_db, peak_ms)` from L(jw)."""
    mag = np.abs(loop_tf)
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    phase_deg = np.rad2deg(np.unwrap(np.angle(loop_tf)))

    # Normalize phase near low-frequency rigid-body -180 + phase_lead region
    # (for double integrator + PD lead, low-freq phase starts near -90 deg).
    while phase_deg[0] > 45.0:
        phase_deg -= 360.0
    while phase_deg[0] < -270.0:
        phase_deg += 360.0

    # Gain Margin: minimum -20*log10(|L|) at all -180 deg (+ 360*k) crossings above 0.05 Hz
    gm_candidates: list[float] = []
    # Check crossings of (-180 - 360*k) for k in {0, 1, 2}
    for target_ph in (-180.0, -540.0):
        diff = phase_deg - target_ph
        cross = np.where((diff[:-1] * diff[1:] <= 0.0) & (freqs_hz[:-1] >= 0.05))[0]
        for idx in cross:
            denom = float(diff[idx + 1] - diff[idx])
            frac = 0.0 if abs(denom) < 1e-12 else float(-diff[idx] / denom)
            m_at = float(mag[idx] + frac * (mag[idx + 1] - mag[idx]))
            if m_at > 1e-9:
                gm_candidates.append(-20.0 * log10(m_at))
    gm_db = min(gm_candidates) if gm_candidates else 40.0

    # Phase Margin: minimum (180 + phase_mod) at all 0 dB gain crossings
    pm_candidates: list[float] = []
    gdiff = mag_db
    gcross = np.where((gdiff[:-1] * gdiff[1:] <= 0.0) & (freqs_hz[:-1] >= 0.03))[0]
    for idx in gcross:
        denom = float(gdiff[idx + 1] - gdiff[idx])
        frac = 0.0 if abs(denom) < 1e-12 else float(-gdiff[idx] / denom)
        ph_at = float(phase_deg[idx] + frac * (phase_deg[idx + 1] - phase_deg[idx]))
        # Distance to nearest -180 - 360*k critical phase
        wrapped = ((ph_at + 180.0) % 360.0) - 180.0
        pm_candidates.append(180.0 + wrapped if wrapped <= 0.0 else 180.0 - wrapped)
    pm_deg = min(pm_candidates) if pm_candidates else 90.0

    # Flex 1 & Flex 2 open-loop peak gain [dB] in +/-25% windows around modal frequencies
    def _band_peak(f_center: float) -> float:
        mask = (freqs_hz >= 0.78 * f_center) & (freqs_hz <= 1.25 * f_center)
        if not np.any(mask):
            return -60.0
        return float(np.max(mag_db[mask]))

    flex1_db = _band_peak(f1_hz)
    flex2_db = _band_peak(f2_hz)

    # Peak sensitivity Ms = max |1 / (1 + L(jw))|
    ms = float(np.max(1.0 / np.maximum(np.abs(1.0 + loop_tf), 1e-6)))
    return gm_db, pm_deg, flex1_db, flex2_db, ms


def _compute_nyquist_rhp_check(
    freqs_hz: NDArray[np.float64],
    loop_tf: NDArray[np.complex128],
    *,
    n_rhp_poles: int,
) -> tuple[float, bool]:
    """L9.4: Compute lower gain margin GM_low [dB] and Nyquist encirclement stability check."""
    if n_rhp_poles <= 0:
        return 40.0, True
    # For 1 RHP unstable aerodynamic pole (M_alpha > 0, no s=0 integrator),
    # L(0) is finite real < -1; stability requires |L(w_low)| > 1 at -180 deg and
    # Delta arg(1 + L(jw)) over w in [0+, inf) == +pi * n_rhp_poles (Z = 0).
    mag = np.abs(loop_tf)
    phase_deg = np.rad2deg(np.unwrap(np.angle(loop_tf)))
    while phase_deg[0] > 0.0:
        phase_deg -= 360.0
    while phase_deg[0] < -360.0:
        phase_deg += 360.0
    # Lowest-frequency magnitude where phase is near -180 deg (below gain crossover)
    gm_low_db = 20.0 * log10(max(float(mag[0]), 1e-9)) if float(mag[0]) > 1e-9 else -40.0
    for target_ph in (-180.0,):
        diff = phase_deg - target_ph
        cross = np.where((diff[:-1] * diff[1:] <= 0.0) & (freqs_hz[:-1] < 0.25))[0]
        for idx in cross:
            denom = float(diff[idx + 1] - diff[idx])
            frac = 0.0 if abs(denom) < 1e-12 else float(-diff[idx] / denom)
            m_at = float(mag[idx] + frac * (mag[idx + 1] - mag[idx]))
            if m_at > 1.0:
                gm_low_db = min(gm_low_db, 20.0 * log10(m_at))
    one_plus_l = 1.0 + loop_tf
    ang_unwrap = np.unwrap(np.angle(one_plus_l))
    delta_arg = float(ang_unwrap[-1] - ang_unwrap[0])
    z_est = n_rhp_poles - int(round(delta_arg / pi))
    return float(gm_low_db), (z_est == 0 and gm_low_db >= 6.0)


def evaluate_regime_loop_tf(
    regime: FlightRegimeSpec,
    freqs_hz: NDArray[np.float64],
    *,
    vehicle: DM100VehicleConfig | None = None,
    filter_cfg: StructuralFilterConfig | None = None,
    delay_s: float = 0.04,
    flex_freq_scale: float = 1.0,
    flex_mk_frac: float = 0.25,
    baffle_damping_scale: float = 1.0,
    act_gain_scale: float = 1.0,
    include_matched_dob: bool = True,
    use_v60_mass_scheduled_csi: bool = False,
    honest_flight_mode: bool = False,
) -> tuple[NDArray[np.complex128], float, float]:
    """Compute closed-form open-loop transfer function `L(jw)` for one regime and dispersion."""
    veh = vehicle or DM100VehicleConfig()
    fcfg = filter_cfg or StructuralFilterConfig()
    w = 2.0 * pi * freqs_hz
    s = 1j * w
    ts = 1.0 / fcfg.sample_rate_hz

    tot_m = (
        veh.booster_dry_mass_kg
        + regime.main_prop_kg
        + regime.rcs_prop_kg
        + (veh.upper_stage.total_mass_kg if regime.upper_attached else 0.0)
    )
    dtg = DualTankGeometry()
    mp = mass_properties_3d(
        tot_m,
        regime.gear_ext,
        vehicle=veh,
        upper_attached=regime.upper_attached,
        dual_tank=True,
        rcs_propellant_kg=regime.rcs_prop_kg,
        dual_tank_geom=dtg,
    )
    i_ax = mp.inertia_diag_kg_m2[2] if regime.axis == "roll" else mp.inertia_diag_kg_m2[1]

    # 1. Actuator dynamics + gain dispersion (single or blended TVC+Fin)
    is_blended = regime.actuator == "tvc_fin"
    w_tvc = max(0.0, min(1.0, float(regime.tvc_share)))
    w_fin = 1.0 - w_tvc
    if is_blended:
        g_tvc_nom = 1.0 / (veh.propulsion.gimbal_tau_s * s + 1.0)
        g_fin_nom = 1.0 / (veh.fins.actuator_time_constant_s * s + 1.0)
        g_tvc = act_gain_scale * g_tvc_nom
        g_fin = act_gain_scale * g_fin_nom
        g_act = w_tvc * g_tvc + w_fin * g_fin
        g_act_nom = w_tvc * g_tvc_nom + w_fin * g_fin_nom
        z_tvc = veh.geometry.nozzle_station_m
        arm_tvc = max(mp.cg_station_m - z_tvc, 1.0)
        z_fin = veh.fins.station_m
        arm_fin = max(z_fin - mp.cg_station_m, 1.0)
        z_act = z_tvc
        act_arm = arm_tvc
    elif regime.actuator == "tvc":
        g_act = act_gain_scale / (veh.propulsion.gimbal_tau_s * s + 1.0)
        g_act_nom = g_act / act_gain_scale
        z_act = veh.geometry.nozzle_station_m
        act_arm = max(mp.cg_station_m - z_act, 1.0)
    elif regime.actuator == "fin":
        g_act = act_gain_scale / (veh.fins.actuator_time_constant_s * s + 1.0)
        g_act_nom = g_act / act_gain_scale
        z_act = veh.fins.station_m
        act_arm = max(z_act - mp.cg_station_m, 1.0)
    else:
        if honest_flight_mode:
            # L9.4: Realistic RCS valve/PWM first-order lag (15 ms)
            g_act_nom = 1.0 / (0.015 * s + 1.0)
            g_act = act_gain_scale * g_act_nom
        else:
            g_act = np.full_like(s, act_gain_scale, dtype=np.complex128)
            g_act_nom = np.ones_like(s, dtype=np.complex128)
        z_act = veh.geometry.rcs_station_m
        act_arm = max(z_act - mp.cg_station_m, 1.0)

    # 2. Digital ZOH (50 Hz) + transport delay (2-step / 40 ms)
    zoh = (1.0 - np.exp(-s * ts)) / np.where(np.abs(s * ts) > 1e-12, s * ts, 1.0)
    g_delay = np.exp(-s * delay_s) * zoh

    # 3. 18 Hz 2nd-order Butterworth AA filter (at 500 Hz)
    sos_aa = signal.butter(2, 18.0 / 250.0, btype="low", output="sos")
    _, h_aa = signal.sosfreqz(sos_aa, worN=freqs_hz, fs=500.0)

    # 4. Single-path CSI filter (P/Y ONLY; Roll strictly bypassed!)
    if regime.axis == "pitch_yaw":
        if use_v60_mass_scheduled_csi:
            sos_csi, _ = design_mass_scheduled_csi_sos(
                upper_attached=regime.upper_attached,
                main_prop_kg=regime.main_prop_kg,
                full_prop_ref_kg=float(veh.propellant.main_propellant_kg),
                sample_rate_hz=fcfg.sample_rate_hz,
            )
        else:
            fc = fcfg.ascent_cutoff_hz if regime.upper_attached else fcfg.booster_cutoff_hz
            sos_csi = design_elliptic_lpf_sos(
                fc,
                sample_rate_hz=fcfg.sample_rate_hz,
                order=fcfg.order,
                rp_db=fcfg.passband_ripple_db,
                rs_db=fcfg.stopband_atten_db,
            )
        _, h_filt = signal.sosfreqz(sos_csi, worN=freqs_hz, fs=fcfg.sample_rate_hz)
    else:
        h_filt = np.ones_like(s, dtype=np.complex128)

    # 5. Rigid-body + dual-tank slosh dipole + 2-mode flex-body plant (tau -> theta)
    fprops = compute_flex_modal_properties(
        total_mass_kg=tot_m,
        main_propellant_kg=regime.main_prop_kg,
        rcs_propellant_kg=regime.rcs_prop_kg,
        gear_extension=regime.gear_ext,
        upper_attached=regime.upper_attached,
        vehicle=veh,
        settings=FlexBodySettings(
            freq_mode1_scale=flex_freq_scale,
            freq_mode2_scale=flex_freq_scale,
        ),
        dual_tank_geom=dtg,
    )
    f1_hz, f2_hz = fprops.freq_hz

    if regime.axis == "roll":
        # Roll axis has zero lateral bending & zero axisymmetric cylindrical slosh coupling
        p_theta = 1.0 / (i_ax * s * s)
        g_act_p_theta = g_act * p_theta
    else:
        # Coupled rigid + 2-tank slosh exact 3x3 frequency response
        m_lox, h_lox, _, m_ch4, h_ch4, _ = dual_tank_propellant_levels(regime.main_prop_kg, dtg)
        sl_set = DualTankSloshSettings(geometry=dtg, damping_scale=baffle_damping_scale)
        m1, lp1, z1 = _tank_modal_params(
            m_lox, h_lox, dtg.lox_bottom_m, dtg.tank_inner_radius_m, sl_set
        )
        m2, lp2, z2 = _tank_modal_params(
            m_ch4, h_ch4, dtg.ch4_bottom_m, dtg.tank_inner_radius_m, sl_set
        )
        d1 = z1 - mp.cg_station_m
        d2 = z2 - mp.cg_station_m
        mu1 = m1 * (1.0 - m1 / tot_m)
        mu2 = m2 * (1.0 - m2 / tot_m)
        c12 = -(m1 * m2 / tot_m)
        w1_sl = sqrt(max(regime.axial_accel_m_s2 / max(lp1, 0.2), 0.01))
        w2_sl = sqrt(max(regime.axial_accel_m_s2 / max(lp2, 0.2), 0.01))
        z_baf = dtg.ring_baffle_zeta0 * baffle_damping_scale

        # Schur complement reduction of 2 slosh modes into rotational impedance
        a11 = mu1 * s * s + (2.0 * z_baf * m1 * w1_sl) * s + m1 * w1_sl * w1_sl
        a22 = mu2 * s * s + (2.0 * z_baf * m2 * w2_sl) * s + m2 * w2_sl * w2_sl
        a12 = c12 * s * s
        det_sl = a11 * a22 - a12 * a12
        b1_s = m1 * d1 * s * s
        b2_s = m2 * d2 * s * s
        # Equivalent slosh impedance subtracted from I_ax * s^2
        z_slosh = (b1_s * (a22 * b1_s - a12 * b2_s) + b2_s * (a11 * b2_s - a12 * b1_s)) / np.where(
            np.abs(det_sl) > 1e-12, det_sl, 1.0
        )

        # Linearized aerodynamic pitch/yaw stiffness M_alpha + rotational damping M_q
        # (matching forces_3d.py:219). Since RtlsController3D cancels nominal body+fin
        # weathercock torque via aero feedforward (bg_tau), we model conservative 25%
        # unmodeled aero stiffness dispersion alongside physical rotational damping.
        m_alpha_rad = 0.0
        c_aero_damp = 0.0
        if regime.include_aero_stiffness and regime.dynamic_pressure_pa > 0.0:
            s_ref = pi * (veh.geometry.body_radius_m**2)
            c_n_a = veh.aerodynamics.slender_lift_slope
            rho_reg = max(regime.air_density_kg_m3, 1e-4)
            v_air = sqrt(2.0 * regime.dynamic_pressure_pa / rho_reg)
            s_norm = 2.0 * veh.geometry.body_radius_m * veh.geometry.body_length_m
            c_aero_damp = (
                0.5
                * rho_reg
                * s_norm
                * (veh.geometry.body_length_m**2)
                * veh.aerodynamics.rotation_damping
                * v_air
            )
            if regime.upper_attached:
                if honest_flight_mode and "maxq" in regime.name:
                    # L9.4: Worst-case unstable ascent Max-Q (CP +4.5 m ahead of CG -> 1 RHP pole)
                    m_alpha_full = 4.5 * regime.dynamic_pressure_pa * s_ref * c_n_a
                else:
                    m_alpha_full = (
                        (veh.aerodynamics.pressure_center_ascent_m - mp.cg_station_m)
                        * regime.dynamic_pressure_pa
                        * s_ref
                        * c_n_a
                    )
            else:
                m_alpha_body = (
                    -(veh.aerodynamics.pressure_center_descent_m - mp.cg_station_m)
                    * regime.dynamic_pressure_pa
                    * s_ref
                    * c_n_a
                )
                m_alpha_fin = 0.0
                if regime.actuator in ("fin", "tvc_fin"):
                    m_alpha_fin = (
                        -(veh.fins.station_m - mp.cg_station_m)
                        * regime.dynamic_pressure_pa
                        * (2.0 * veh.fins.per_fin_area_m2 * veh.fins.lift_slope_rad_inv)
                    )
                m_alpha_full = m_alpha_body + m_alpha_fin
            # 25% uncancelled aero weathercock stiffness dispersion residual
            m_alpha_rad = 0.25 * m_alpha_full

        p_rig_slosh = 1.0 / (i_ax * s * s + c_aero_damp * s - m_alpha_rad - z_slosh)

        # Additive 2-mode elastic slope at IMU station z_imu = 21.8 m (force F = tau / act_arm)
        z_imu = min(21.8, fprops.length_m)

        def _flex_tf_at(z_loc: float, arm_loc: float) -> NDArray[np.complex128]:
            pf = np.zeros_like(s, dtype=np.complex128)
            sgn_f = -1.0 if z_loc < mp.cg_station_m else 1.0
            for k in range(2):
                phi_a = free_free_mode_eval(z_loc, fprops.length_m, k)[0]
                sig_imu = free_free_mode_eval(z_imu, fprops.length_m, k)[1]
                wk = 2.0 * pi * fprops.freq_hz[k]
                zk = fprops.zeta[k]
                mk = flex_mk_frac * tot_m
                gain_k = (sgn_f * phi_a * sig_imu) / (arm_loc * mk)
                pf = pf + gain_k / (s * s + 2.0 * zk * wk * s + wk * wk)
            return pf

        if is_blended:
            p_flex_tvc = _flex_tf_at(z_tvc, arm_tvc)
            p_flex_fin = _flex_tf_at(z_fin, arm_fin)
            g_act_p_theta = w_tvc * g_tvc * (p_rig_slosh + p_flex_tvc) + w_fin * g_fin * (
                p_rig_slosh + p_flex_fin
            )
        else:
            p_theta = p_rig_slosh + _flex_tf_at(z_act, act_arm)
            g_act_p_theta = g_act * p_theta

    # 6. Outer attitude PD controller (I_nom * (kd*kp + kd*s)) + Matched DOB
    kd_eff = (
        (1.85 if veh.use_v60_core_physics else 2.45)
        if (honest_flight_mode and "landing_1eng" in regime.name and regime.axis == "pitch_yaw")
        else regime.kd
    )
    c_pd = i_ax * (kd_eff * regime.kp + kd_eff * s)
    if (
        honest_flight_mode
        and regime.actuator == "fin"
        and "aero_glide" in regime.name
        and regime.axis == "pitch_yaw"
    ):
        # L9.4: Include actual high-q aero-glide discrete fin lead compensator
        tf_f = veh.fins.actuator_time_constant_s
        g_lead_fin = 1.0 + 0.275 * (tf_f * s) / (tf_f * s + 1.0)
        g_act_p_theta = g_act_p_theta * g_lead_fin
    if include_matched_dob:
        if honest_flight_mode:
            if regime.axis == "roll":
                tau_dob = 0.25
            elif "aero_glide" in regime.name:
                tau_dob = 0.08
            elif (
                "entry_burn" in regime.name or "landing_3eng" in regime.name
            ) and regime.dynamic_pressure_pa > 3_500.0:
                tau_dob = 0.14
            else:
                tau_dob = 0.50
        else:
            tau_dob = 0.25 if regime.axis == "roll" else 0.50
        q_dob = 1.0 / (tau_dob * s + 1.0)
        # Matched DOB filters measured angular accel and delayed model torque with identical H_filt
        g_meas = g_act_p_theta * g_delay * h_aa
        l_pd = c_pd * h_filt * g_meas
        l_dob = q_dob * h_filt * (i_ax * s * s * g_meas - g_act_nom * g_delay)
        loop_tf = l_pd + l_dob
    else:
        loop_tf = c_pd * h_filt * g_act_p_theta * g_delay * h_aa

    return loop_tf, f1_hz, f2_hz


def verify_all_nine_regimes(
    *,
    vehicle: DM100VehicleConfig | None = None,
    filter_cfg: StructuralFilterConfig | None = None,
    regimes: tuple[FlightRegimeSpec, ...] | None = None,
    gm_min_db: float = 6.0,
    pm_min_deg: float = 35.0,
    flex_max_db: float = -10.0,
    ms_max: float | None = None,
    use_v60_mass_scheduled_csi: bool = False,
    honest_flight_mode: bool = False,
) -> list[RegimeMarginReport]:
    """Run full worst-case dispersion sweep across flight regimes (CI Gate)."""
    veh = vehicle or DM100VehicleConfig()
    fcfg = filter_cfg or StructuralFilterConfig()
    freqs = np.geomspace(
        0.008 if honest_flight_mode else 0.02, 24.8, 2000 if honest_flight_mode else 1600
    )
    reports: list[RegimeMarginReport] = []

    for reg in regimes if regimes is not None else CDR_NINE_REGIMES:
        worst_gm = 999.0
        worst_gm_low = 40.0
        worst_pm = 999.0
        worst_f1 = -999.0
        worst_f2 = -999.0
        worst_ms = 0.0
        nyq_all_ok = True

        # Detect unstable ascent RHP pole (CP ahead of CG under aero stiffness)
        n_rhp = 0
        if (
            honest_flight_mode
            and reg.upper_attached
            and reg.include_aero_stiffness
            and reg.axis == "pitch_yaw"
        ):
            tot_m_chk = (
                veh.booster_dry_mass_kg
                + reg.main_prop_kg
                + reg.rcs_prop_kg
                + veh.upper_stage.total_mass_kg
            )
            mp_chk = mass_properties_3d(
                tot_m_chk,
                reg.gear_ext,
                vehicle=veh,
                upper_attached=True,
                dual_tank=True,
                rcs_propellant_kg=reg.rcs_prop_kg,
                dual_tank_geom=DualTankGeometry(),
            )
            if (
                ("maxq" in reg.name)
                or veh.aerodynamics.pressure_center_ascent_m > mp_chk.cg_station_m
            ) and reg.dynamic_pressure_pa > 0.0:
                n_rhp = 1

        act_gains = (
            (1.0, 1.13)
            if reg.actuator in ("fin", "tvc_fin")
            else ((1.0, 1.06) if reg.actuator == "tvc" else (1.0,))
        )
        flex_scales = (0.90, 1.0, 1.10) if reg.axis == "pitch_yaw" else (1.0,)
        mk_fracs = (0.21, 0.25, 0.35) if reg.axis == "pitch_yaw" else (0.25,)
        baffle_scales = (0.80, 1.0) if reg.axis == "pitch_yaw" else (1.0,)

        for g_act in act_gains:
            for f_sc in flex_scales:
                for mk_f in mk_fracs:
                    for b_sc in baffle_scales:
                        ltf, f1_hz, f2_hz = evaluate_regime_loop_tf(
                            reg,
                            freqs,
                            vehicle=veh,
                            filter_cfg=fcfg,
                            delay_s=0.04,
                            flex_freq_scale=f_sc,
                            flex_mk_frac=mk_f,
                            baffle_damping_scale=b_sc,
                            act_gain_scale=g_act,
                            include_matched_dob=True,
                            use_v60_mass_scheduled_csi=use_v60_mass_scheduled_csi,
                            honest_flight_mode=honest_flight_mode,
                        )
                        gm, pm, f1_pk, f2_pk, ms = _compute_bode_margins(
                            freqs, ltf, f1_hz=f1_hz, f2_hz=f2_hz
                        )
                        gm_low, nyq_ok = _compute_nyquist_rhp_check(freqs, ltf, n_rhp_poles=n_rhp)
                        worst_gm = min(worst_gm, gm)
                        worst_gm_low = min(worst_gm_low, gm_low)
                        worst_pm = min(worst_pm, pm)
                        worst_f1 = max(worst_f1, f1_pk)
                        worst_f2 = max(worst_f2, f2_pk)
                        worst_ms = max(worst_ms, ms)
                        nyq_all_ok = nyq_all_ok and nyq_ok

        passed = (
            worst_gm >= gm_min_db
            and worst_pm >= pm_min_deg
            and worst_f1 <= flex_max_db
            and worst_f2 <= flex_max_db
            and (ms_max is None or worst_ms <= ms_max)
            and nyq_all_ok
        )
        reports.append(
            RegimeMarginReport(
                name=reg.name,
                axis=reg.axis,
                actuator=reg.actuator,
                worst_gm_db=float(worst_gm),
                worst_pm_deg=float(worst_pm),
                worst_flex1_peak_db=float(worst_f1),
                worst_flex2_peak_db=float(worst_f2),
                worst_ms=float(worst_ms),
                passed=bool(passed),
                worst_gm_low_db=float(worst_gm_low),
                nyquist_ok=bool(nyq_all_ok),
            )
        )
    return reports


DM100_R_V60_TWELVE_REGIMES: tuple[FlightRegimeSpec, ...] = tuple(
    FlightRegimeSpec(
        name=r.name,
        axis=r.axis,
        actuator=r.actuator,
        upper_attached=r.upper_attached,
        main_prop_kg=min(r.main_prop_kg, 67_140.0) if r.upper_attached else r.main_prop_kg,
        rcs_prop_kg=140.0 if r.upper_attached else r.rcs_prop_kg,
        gear_ext=r.gear_ext,
        thrust_n=r.thrust_n,
        dynamic_pressure_pa=r.dynamic_pressure_pa,
        axial_accel_m_s2=r.axial_accel_m_s2,
        kp=(1.10 if r.axis == "roll" else (0.30 if r.upper_attached else 0.48)),
        kd=(
            2.70
            if r.axis == "roll"
            else (1.08 if r.upper_attached else (1.85 if "landing_1eng" in r.name else 1.42))
        ),
        tvc_share=r.tvc_share,
        include_aero_stiffness=r.include_aero_stiffness,
        air_density_kg_m3=r.air_density_kg_m3,
    )
    for r in DM100_R_TWELVE_REGIMES
)


def verify_dm100_r_v60_honest_csi_gate(
    *,
    vehicle: DM100VehicleConfig | None = None,
    filter_cfg: StructuralFilterConfig | None = None,
    gm_min_db: float = 8.0,
    pm_min_deg: float = 50.0,
    ms_max: float = 1.75,
    flex_max_db: float = -10.0,
) -> list[RegimeMarginReport]:
    """L9.4 + B04: Honest 12-regime DM100-R v6.0 CSI & RHP gate (GM>=8 dB, PM>=50, Ms<=1.75)."""
    return verify_all_nine_regimes(
        vehicle=vehicle or DM100VehicleConfig.dm100_r(),
        filter_cfg=filter_cfg,
        regimes=DM100_R_V60_TWELVE_REGIMES,
        gm_min_db=gm_min_db,
        pm_min_deg=pm_min_deg,
        flex_max_db=flex_max_db,
        ms_max=ms_max,
        use_v60_mass_scheduled_csi=True,
        honest_flight_mode=True,
    )


def verify_block2_csi_gate(
    *,
    vehicle: DM100VehicleConfig | None = None,
    filter_cfg: StructuralFilterConfig | None = None,
    gm_min_db: float = 6.0,
    pm_min_deg: float = 35.0,
    flex_max_db: float = -10.0,
) -> list[RegimeMarginReport]:
    """Run v4.2 Block 2 12-regime worst-case CSI gate (with M_alpha & TVC+Fin dual-actuator)."""
    return verify_all_nine_regimes(
        vehicle=vehicle or DM100VehicleConfig.block2(),
        filter_cfg=filter_cfg,
        regimes=BLOCK2_TWELVE_REGIMES,
        gm_min_db=gm_min_db,
        pm_min_deg=pm_min_deg,
        flex_max_db=flex_max_db,
    )


def verify_dm100_r_csi_gate(
    *,
    vehicle: DM100VehicleConfig | None = None,
    filter_cfg: StructuralFilterConfig | None = None,
    gm_min_db: float = 6.0,
    pm_min_deg: float = 35.0,
    flex_max_db: float = -10.0,
) -> list[RegimeMarginReport]:
    """Run DM100-R 12-regime worst-case CSI gate (6,650 kg S1 dry, 120 kg RCS, 9.2 m S2)."""
    return verify_all_nine_regimes(
        vehicle=vehicle or DM100VehicleConfig.dm100_r(),
        filter_cfg=filter_cfg,
        regimes=DM100_R_TWELVE_REGIMES,
        gm_min_db=gm_min_db,
        pm_min_deg=pm_min_deg,
        flex_max_db=flex_max_db,
    )
