"""Single-path 4th-order Elliptic (Cauer) CSI structural filter & Matched DOB clone (M2).

Implements DM100 3D v2 CDR Rev 3.1 §3.1:
  - Pitch / Yaw ONLY 4th-order Elliptic LPF (Rp = 0.5 dB, Rs = 42.0 dB):
      * Ascent stack (33 m): fc = 1.20 Hz
      * Booster alone (24 m): fc = 2.25 Hz
    Designed via pre-warped bilinear transform (`scipy.signal.ellip(..., output='sos')`) at 50 Hz.
  - Roll axis (body Z) strictly BYPASSED (0 flex coupling -> maximizes roll phase margin).
  - Bumpless steady-state initialization (`sosfilt_zi`) across stage separation.
  - Identical SOS filter instance (`create_matched_dob_filter`) applied to model torque inside
    the torque-bias observer (Matched DOB) to preserve exact rigid-body self-cancellation.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, sqrt, tan

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal

from dm100_3d._backend import _CPP_MOD, get_cpp_backend


@dataclass(frozen=True, slots=True)
class StructuralFilterConfig:
    """Locked CDR Rev 3.1 single-path CSI structural filter specification."""

    sample_rate_hz: float = 50.0
    order: int = 4
    passband_ripple_db: float = 0.5
    stopband_atten_db: float = 42.0
    ascent_cutoff_hz: float = 1.20
    booster_cutoff_hz: float = 2.25


def design_butter2_biquad(fc_hz: float, fs_hz: float = 50.0) -> list[float]:
    """Closed-form bilinear 2nd-order Butterworth LPF biquad (exact C++ mirror)."""
    fc_c = max(0.1, min(0.45 * fs_hz, float(fc_hz)))
    k = tan(pi * fc_c / fs_hz)
    k2 = k * k
    rt2 = sqrt(2.0)
    norm = 1.0 / (1.0 + rt2 * k + k2)
    b0 = k2 * norm
    return [b0, 2.0 * b0, b0, 1.0, 2.0 * (k2 - 1.0) * norm, (1.0 - rt2 * k + k2) * norm]


def design_notch_biquad(
    fn_hz: float, zeta_n: float, zeta_d: float, fs_hz: float = 50.0
) -> list[float]:
    """Closed-form bilinear 2nd-order structural notch biquad (exact C++ mirror)."""
    fn_c = max(0.2, min(0.46 * fs_hz, float(fn_hz)))
    k = tan(pi * fn_c / fs_hz)
    k2 = k * k
    inv_a0 = 1.0 / (1.0 + 2.0 * zeta_d * k + k2)
    return [
        (1.0 + 2.0 * zeta_n * k + k2) * inv_a0,
        2.0 * (k2 - 1.0) * inv_a0,
        (1.0 - 2.0 * zeta_n * k + k2) * inv_a0,
        1.0,
        2.0 * (k2 - 1.0) * inv_a0,
        (1.0 - 2.0 * zeta_d * k + k2) * inv_a0,
    ]


def design_mass_scheduled_csi_sos(
    *,
    upper_attached: bool,
    main_prop_kg: float,
    full_prop_ref_kg: float = 69_230.0,
    sample_rate_hz: float = 50.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """L9.4: Mass-scheduled staggered dual-notch + 2nd-order Butterworth CSI SOS & unit zi."""
    m_main = max(0.0, float(main_prop_kg))
    m_full = max(float(full_prop_ref_kg), 1_000.0)
    m_meco = max(500.0, min(m_full - 500.0, 0.177 * m_full))
    if upper_attached:
        s_fill = max(0.0, min(1.0, (m_main - m_meco) / max(m_full - m_meco, 1.0)))
        f1 = 4.2 + s_fill * (2.4 - 4.2)
        f2 = 10.5 + s_fill * (6.2 - 10.5)
        fc = 1.60
    else:
        s_fill = max(0.0, min(1.0, m_main / max(m_meco, 1.0)))
        f1 = 6.8 + s_fill * (4.5 - 6.8)
        f2 = 12.5 + s_fill * (10.5 - 12.5)
        fc = 2.95
    sos = np.asarray(
        [
            design_butter2_biquad(fc, sample_rate_hz),
            design_notch_biquad(f1 * 0.905, 0.015, 0.48, sample_rate_hz),
            design_notch_biquad(f1 * 1.095, 0.015, 0.48, sample_rate_hz),
            design_notch_biquad(f2, 0.020, 0.38, sample_rate_hz),
        ],
        dtype=np.float64,
    )
    zi_u = np.asarray([[1.0 - float(r[0]), float(r[2] - r[5])] for r in sos], dtype=np.float64)
    return sos, zi_u


def design_elliptic_lpf_sos(
    cutoff_hz: float,
    *,
    sample_rate_hz: float = 50.0,
    order: int = 4,
    rp_db: float = 0.5,
    rs_db: float = 42.0,
) -> NDArray[np.float64]:
    """Design digital 4th-order Elliptic LPF in SOS form (0 dB passband ceiling, CDR Rev 3.1)."""
    wn = float(cutoff_hz) / (0.5 * float(sample_rate_hz))
    if not (0.0 < wn < 1.0):
        raise ValueError(f"Normalized cutoff {wn:.4f} out of (0, 1) for fc={cutoff_hz} Hz")
    return np.asarray(
        signal.ellip(order, rp_db, rs_db, wn, btype="low", analog=False, output="sos"),
        dtype=np.float64,
    )


def _sos_step_scalar(sos: NDArray[np.float64], x: float, zi: NDArray[np.float64]) -> float:
    """Fast scalar Direct-Form II Transposed SOS step (identical to scipy.signal.sosfilt)."""
    y = float(x)
    for k in range(sos.shape[0]):
        b0, b1, b2, _, a1, a2 = (
            float(sos[k, 0]),
            float(sos[k, 1]),
            float(sos[k, 2]),
            float(sos[k, 3]),
            float(sos[k, 4]),
            float(sos[k, 5]),
        )
        z0 = float(zi[k, 0])
        z1 = float(zi[k, 1])
        out = b0 * y + z0
        zi[k, 0] = b1 * y - a1 * out + z1
        zi[k, 1] = b2 * y - a2 * out
        y = out
    return y


class StructuralFilter3D:
    """Single-path Pitch/Yaw 4th-order Elliptic LPF with Roll bypass & bumpless regime switch."""

    def __init__(
        self,
        config: StructuralFilterConfig = StructuralFilterConfig(),
        *,
        upper_attached: bool = True,
    ) -> None:
        self.config = config
        self.sos_ascent = design_elliptic_lpf_sos(
            config.ascent_cutoff_hz,
            sample_rate_hz=config.sample_rate_hz,
            order=config.order,
            rp_db=config.passband_ripple_db,
            rs_db=config.stopband_atten_db,
        )
        self.sos_booster = design_elliptic_lpf_sos(
            config.booster_cutoff_hz,
            sample_rate_hz=config.sample_rate_hz,
            order=config.order,
            rp_db=config.passband_ripple_db,
            rs_db=config.stopband_atten_db,
        )
        self._zi_unit_ascent = np.asarray(signal.sosfilt_zi(self.sos_ascent), dtype=np.float64)
        self._zi_unit_booster = np.asarray(signal.sosfilt_zi(self.sos_booster), dtype=np.float64)
        self._upper_attached = bool(upper_attached)
        self._initialized = False
        self._mass_scheduled = False
        self._has_sched_sos = False
        self._full_prop_ref_kg = 69_230.0
        self._last_sched_prop_kg = 69_230.0
        self._last_out_x = 0.0
        self._last_out_y = 0.0
        self._sos_sched = self.sos_ascent.copy()
        self._zi_unit_sched = self._zi_unit_ascent.copy()
        self._zi_x = np.zeros_like(self._zi_unit_ascent)
        self._zi_y = np.zeros_like(self._zi_unit_ascent)
        self._cpp_filt = (
            _CPP_MOD.StructuralFilter3DCpp(
                [tuple(float(x) for x in row) for row in self.sos_ascent],
                [tuple(float(x) for x in row) for row in self.sos_booster],
                [tuple(float(x) for x in row) for row in self._zi_unit_ascent],
                [tuple(float(x) for x in row) for row in self._zi_unit_booster],
                self._upper_attached,
            )
            if _CPP_MOD is not None
            else None
        )

    def enable_mass_scheduled(
        self, full_prop_ref_kg: float, sample_rate_hz: float = 50.0
    ) -> None:
        """Enable L9.4 mass-scheduled staggered dual-notch + 2nd-order Butterworth CSI mode."""
        self._mass_scheduled = True
        self._full_prop_ref_kg = float(full_prop_ref_kg)
        self._last_sched_prop_kg = float(full_prop_ref_kg)
        self._sos_sched, self._zi_unit_sched = design_mass_scheduled_csi_sos(
            upper_attached=self._upper_attached,
            main_prop_kg=self._last_sched_prop_kg,
            full_prop_ref_kg=self._full_prop_ref_kg,
            sample_rate_hz=float(sample_rate_hz),
        )
        self._has_sched_sos = True
        if self._initialized:
            self.reset((self._last_out_x, self._last_out_y))
        else:
            self._zi_x = np.zeros_like(self._zi_unit_sched)
            self._zi_y = np.zeros_like(self._zi_unit_sched)
        if self._cpp_filt is not None:
            self._cpp_filt.enable_mass_scheduled(float(full_prop_ref_kg), float(sample_rate_hz))

    @property
    def last_output_xy(self) -> tuple[float, float]:
        if get_cpp_backend() is not None and self._cpp_filt is not None:
            return (float(self._cpp_filt.last_out_x()), float(self._cpp_filt.last_out_y()))
        return (self._last_out_x, self._last_out_y)

    @property
    def active_sos(self) -> NDArray[np.float64]:
        if self._mass_scheduled:
            return self._sos_sched
        return self.sos_ascent if self._upper_attached else self.sos_booster

    @property
    def active_cutoff_hz(self) -> float:
        return (
            self.config.ascent_cutoff_hz if self._upper_attached else self.config.booster_cutoff_hz
        )

    def clone(self) -> StructuralFilter3D:
        """Return a fresh independent copy with identical SOS coefficients (for Matched DOB)."""
        c = StructuralFilter3D(self.config, upper_attached=self._upper_attached)
        if self._mass_scheduled:
            c.enable_mass_scheduled(self._full_prop_ref_kg, self.config.sample_rate_hz)
        return c

    def reset(
        self,
        initial_xy: tuple[float, float] = (0.0, 0.0),
        *,
        upper_attached: bool | None = None,
    ) -> None:
        """Reset filter memory to exact DC equilibrium at `initial_xy`."""
        if upper_attached is not None:
            self._upper_attached = bool(upper_attached)
        if self._mass_scheduled:
            self._sos_sched, self._zi_unit_sched = design_mass_scheduled_csi_sos(
                upper_attached=self._upper_attached,
                main_prop_kg=self._last_sched_prop_kg,
                full_prop_ref_kg=self._full_prop_ref_kg,
                sample_rate_hz=self.config.sample_rate_hz,
            )
            self._has_sched_sos = True
            zi_u = self._zi_unit_sched
        else:
            zi_u = self._zi_unit_ascent if self._upper_attached else self._zi_unit_booster
        self._zi_x = zi_u * float(initial_xy[0])
        self._zi_y = zi_u * float(initial_xy[1])
        self._last_out_x = float(initial_xy[0])
        self._last_out_y = float(initial_xy[1])
        self._initialized = True
        if self._cpp_filt is not None:
            self._cpp_filt.reset(
                float(initial_xy[0]),
                float(initial_xy[1]),
                -1 if upper_attached is None else (1 if upper_attached else 0),
            )

    def set_regime(
        self, *, upper_attached: bool, bumpless_xy: tuple[float, float] = (0.0, 0.0)
    ) -> None:
        """Switch between ascent and booster with bumpless DC continuity."""
        new_flag = bool(upper_attached)
        if new_flag != self._upper_attached:
            self._upper_attached = new_flag
            if self._mass_scheduled:
                self._sos_sched, self._zi_unit_sched = design_mass_scheduled_csi_sos(
                    upper_attached=self._upper_attached,
                    main_prop_kg=self._last_sched_prop_kg,
                    full_prop_ref_kg=self._full_prop_ref_kg,
                    sample_rate_hz=self.config.sample_rate_hz,
                )
                self._has_sched_sos = True
                zi_u = self._zi_unit_sched
            else:
                zi_u = self._zi_unit_ascent if self._upper_attached else self._zi_unit_booster
            self._zi_x = zi_u * float(bumpless_xy[0])
            self._zi_y = zi_u * float(bumpless_xy[1])
            self._last_out_x = float(bumpless_xy[0])
            self._last_out_y = float(bumpless_xy[1])
            self._initialized = True
            if self._cpp_filt is not None:
                self._cpp_filt.set_regime(new_flag, float(bumpless_xy[0]), float(bumpless_xy[1]))

    def filter_sample(
        self,
        vec3: ArrayLike,
        *,
        upper_attached: bool | None = None,
        main_prop_kg: float | None = None,
    ) -> NDArray[np.float64]:
        """Filter 3-vector `(x, y, z)`: apply CSI filter to `(x, y)` and bypass `z` (Roll)."""
        if get_cpp_backend() is not None and self._cpp_filt is not None:
            if upper_attached is not None:
                self._upper_attached = bool(upper_attached)
            self._initialized = True
            if self._mass_scheduled and main_prop_kg is not None:
                return self._cpp_filt.filter_sample_scheduled(
                    vec3,
                    -1 if upper_attached is None else (1 if upper_attached else 0),
                    float(main_prop_kg),
                )
            return self._cpp_filt.filter_sample(
                vec3,
                -1 if upper_attached is None else (1 if upper_attached else 0),
            )
        v = np.asarray(vec3, dtype=np.float64).reshape(3)
        if self._mass_scheduled and main_prop_kg is not None:
            new_up = self._upper_attached if upper_attached is None else bool(upper_attached)
            if new_up != self._upper_attached:
                self._last_sched_prop_kg = float(main_prop_kg)
                bx = self._last_out_x if self._initialized else float(v[0])
                by = self._last_out_y if self._initialized else float(v[1])
                self.set_regime(upper_attached=new_up, bumpless_xy=(bx, by))
            elif (not self._has_sched_sos) or abs(
                float(main_prop_kg) - self._last_sched_prop_kg
            ) >= 500.0:
                self._last_sched_prop_kg = float(main_prop_kg)
                self._sos_sched, self._zi_unit_sched = design_mass_scheduled_csi_sos(
                    upper_attached=self._upper_attached,
                    main_prop_kg=float(main_prop_kg),
                    full_prop_ref_kg=self._full_prop_ref_kg,
                    sample_rate_hz=self.config.sample_rate_hz,
                )
                self._has_sched_sos = True
        elif upper_attached is not None and bool(upper_attached) != self._upper_attached:
            bx = self._last_out_x if (self._mass_scheduled and self._initialized) else float(v[0])
            by = self._last_out_y if (self._mass_scheduled and self._initialized) else float(v[1])
            self.set_regime(upper_attached=bool(upper_attached), bumpless_xy=(bx, by))
        if not self._initialized:
            self.reset((float(v[0]), float(v[1])))

        sos = self.active_sos
        yx = _sos_step_scalar(sos, float(v[0]), self._zi_x)
        yy = _sos_step_scalar(sos, float(v[1]), self._zi_y)
        self._last_out_x = yx
        self._last_out_y = yy
        return np.array([yx, yy, float(v[2])], dtype=np.float64)
