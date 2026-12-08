"""Could anyone ever detect this? A feasibility report for a rotor design.

``estimate_rotor_metrics`` gives raw numbers (an SNR per root-second, a
five-sigma time in seconds). This module turns them into an answer: how long
detection would take in human terms, how that compares with the age of the
universe, how quiet a detector would have to be, how far real instruments are
from that, and whether the design is physically plausible in the first place.

Everything here is a closed-form consequence of the core model, so it is
deterministic and cheap enough to run on every CLI call.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from .core import (
    DEFAULT_MAX_STRESS_RATIO,
    RotorDesign,
    RotorMetrics,
    estimate_rotor_metrics,
    get_material,
    gravitomagnetic_field,
)

SECONDS_PER_YEAR = 365.25 * 86_400.0
# Planck 2018: 13.787 +/- 0.020 Gyr.
AGE_OF_UNIVERSE_S = 13.787e9 * SECONDS_PER_YEAR

DEFAULT_HORIZONS: Tuple[Tuple[str, float], ...] = (
    ("1 hour", 3_600.0),
    ("1 day", 86_400.0),
    ("1 year", SECONDS_PER_YEAR),
)

# Below this fraction of the lumped estimate, the ring geometry gets a warning.
_GEOMETRY_WARNING_FACTOR = 0.25


@dataclass(frozen=True)
class ReferenceDetector:
    """A real instrument class, for scale. Noise figures are approximate best-band values."""

    name: str
    asd_m_s2: float
    note: str
    short_name: str = ""

    @property
    def label(self) -> str:
        """Short name for chart labels."""

        return self.short_name or self.name


REFERENCE_DETECTORS: Tuple[ReferenceDetector, ...] = (
    ReferenceDetector(
        "Low-noise MEMS accelerometer",
        2.5e-4,
        "about 25 micro-g/sqrt(Hz); good industrial chip sensors",
        "MEMS chip",
    ),
    ReferenceDetector(
        "Atom-interferometer gravimeter",
        4e-8,
        "about 4 microGal/sqrt(Hz); best ground-based quantum gravimeters",
        "atom gravimeter",
    ),
    ReferenceDetector(
        "GOCE gradiometer accelerometer",
        2e-12,
        "ESA gravity mission (2009-2013), in its 5-100 mHz band",
        "GOCE",
    ),
    ReferenceDetector(
        "LISA Pathfinder test mass",
        1.74e-15,
        "free-fall residual above 2 mHz (Armano et al., PRL 120, 061101, 2018)",
        "LISA Pathfinder",
    ),
)


@dataclass(frozen=True)
class DetectorOutlook:
    """How long a reference instrument would need to reach the target significance."""

    name: str
    asd_m_s2: float
    seconds_to_target: Optional[float]
    note: str
    short_name: str = ""

    @property
    def duration(self) -> str:
        return format_duration(self.seconds_to_target)


@dataclass(frozen=True)
class FeasibilityReport:
    """Everything needed to judge whether a rotor design could ever be detected."""

    design: RotorDesign
    metrics: RotorMetrics
    target_sigma: float
    seconds_to_target: Optional[float]
    universe_ages: Optional[float]
    hoop_stress_fraction: float
    max_stress_ratio: float
    safe_limit_rpm: float
    safe_limit_snr_per_second: float
    safe_limit_seconds: Optional[float]
    array_geometry_factor: float
    horizons: Tuple[Tuple[str, float], ...]
    required_noise_floor: Mapping[str, float]
    detector_outlook: Tuple[DetectorOutlook, ...]
    warnings: Tuple[str, ...]
    verdict: str

    @property
    def duration(self) -> str:
        """Human-readable time to the target significance."""

        return format_duration(self.seconds_to_target)

    def as_dict(self) -> dict:
        return {
            "design": asdict(self.design),
            "target_sigma": self.target_sigma,
            "seconds_to_target": self.seconds_to_target,
            "duration": self.duration,
            "universe_ages": self.universe_ages,
            "stress_ratio": self.metrics.stress_ratio,
            "hoop_stress_fraction": self.hoop_stress_fraction,
            "safety_label": self.metrics.safety_label,
            "max_stress_ratio": self.max_stress_ratio,
            "safe_limit_rpm": self.safe_limit_rpm,
            "safe_limit_snr_per_second": self.safe_limit_snr_per_second,
            "safe_limit_seconds": self.safe_limit_seconds,
            "array_geometry_factor": self.array_geometry_factor,
            "required_noise_floor_m_s2": dict(self.required_noise_floor),
            "detector_outlook": [
                {
                    "name": outlook.name,
                    "asd_m_s2": outlook.asd_m_s2,
                    "seconds_to_target": outlook.seconds_to_target,
                    "duration": outlook.duration,
                    "note": outlook.note,
                }
                for outlook in self.detector_outlook
            ],
            "warnings": list(self.warnings),
            "verdict": self.verdict,
        }


def format_duration(seconds: Optional[float]) -> str:
    """Render a duration in the largest sensible unit, e.g. ``"52.5 billion years"``."""

    if seconds is None:
        return "never"
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("seconds must be finite and non-negative")
    if seconds < 120:
        return _with_unit(seconds, "s", "s")
    if seconds < 2 * 3_600:
        return _with_unit(seconds / 60, "minute", "minutes")
    if seconds < 2 * 86_400:
        return _with_unit(seconds / 3_600, "hour", "hours")
    if seconds < SECONDS_PER_YEAR:
        return _with_unit(seconds / 86_400, "day", "days")

    # Round to the displayed precision first so 999.7 years reads "1 thousand years".
    years = float(f"{seconds / SECONDS_PER_YEAR:.3g}")
    if years < 1e3:
        return _with_unit(years, "year", "years")
    for scale, word in ((1e6, "thousand"), (1e9, "million"), (1e12, "billion")):
        if years < scale:
            return f"{years / (scale / 1e3):.3g} {word} years"
    return f"{years:.3g} years"


def array_field_at_detector(design: RotorDesign) -> np.ndarray:
    """Superpose every rotor's gravitomagnetic dipole field at the detector.

    Geometry: ``rotor_count`` rotors sit evenly on a ring of radius
    ``array_radius_m`` in the z = 0 plane, all spinning about +z; the detector
    sits on the ring's axis at height ``detector_distance_m``. Returns the
    field vector in s^-1. By symmetry only the z component survives.
    """

    metrics = estimate_rotor_metrics(design)
    angles = 2 * np.pi * np.arange(design.rotor_count) / design.rotor_count
    positions = design.array_radius_m * np.column_stack(
        [np.cos(angles), np.sin(angles), np.zeros_like(angles)]
    )
    detector = np.array([0.0, 0.0, design.detector_distance_m])
    spin = np.array([0.0, 0.0, metrics.single_rotor_angular_momentum])
    return gravitomagnetic_field(detector - positions, spin).sum(axis=0)


def array_geometry_factor(design: RotorDesign) -> float:
    """Ratio of the ring-superposed field (z component) to the lumped estimate.

    The metrics use the lumped estimate ``G J_total / (c^2 d^3)``, as if every
    rotor sat at the detector distance with no angular dependence. The real
    dipole sum is ``(3 cos^2 theta - 1) (d / r)^3`` times that, where
    ``r = sqrt(array_radius^2 + d^2)`` and ``cos theta = d / r``: 2 for a
    co-located array, zero when the ring radius is ``sqrt(2) * d`` (the magic
    angle), and negative (field reversed) beyond it.
    """

    lumped = estimate_rotor_metrics(design).field_at_detector_s_inv
    return float(array_field_at_detector(design)[2] / lumped)


def design_warnings(
    design: RotorDesign, metrics: Optional[RotorMetrics] = None
) -> Tuple[str, ...]:
    """Physical-plausibility problems the toy model would otherwise hide."""

    metrics = metrics or estimate_rotor_metrics(design)
    material = get_material(design.material_name)
    warnings = []

    ratio = metrics.stress_ratio
    if ratio >= 1.0:
        warnings.append(
            f"rotors spin at {ratio:.2f}x their burst speed (hoop stress "
            f"{ratio**2:.0%} of tensile strength): they would burst"
        )
    elif metrics.safety_label == "UNSAFE":
        warnings.append(
            f"rotors run at {ratio:.0%} of their burst speed, inside the UNSAFE margin"
        )

    if design.rotor_count >= 2:
        spacing = 2 * design.array_radius_m * math.sin(math.pi / design.rotor_count)
        if spacing < 2 * design.radius_m:
            needed = design.radius_m / math.sin(math.pi / design.rotor_count)
            warnings.append(
                f"{design.rotor_count} rotors of radius {design.radius_m:.3g} m overlap on a "
                f"{design.array_radius_m:.3g} m ring (needs an array radius of at least "
                f"{needed:.1f} m)"
            )

    thickness = design.mass_kg / (material.density_kg_m3 * math.pi * design.radius_m**2)
    if thickness > 2 * design.radius_m:
        warnings.append(
            f"implied disk thickness {thickness:.3g} m exceeds its {2 * design.radius_m:.3g} m "
            f"diameter: {design.mass_kg:.4g} kg of {material.name} is not a disk of radius "
            f"{design.radius_m:.3g} m"
        )

    factor = array_geometry_factor(design)
    if abs(factor) < _GEOMETRY_WARNING_FACTOR:
        warnings.append(
            f"the lumped field estimate ignores the ring: superposing the rotors' dipole "
            f"fields gives only {abs(factor):.1%} of it at the detector (the on-axis field "
            f"vanishes when the array radius is sqrt(2) x the detector distance)"
        )
    return tuple(warnings)


def assess_feasibility(
    design: RotorDesign = RotorDesign(),
    target_sigma: float = 5.0,
    max_stress_ratio: float = DEFAULT_MAX_STRESS_RATIO,
    horizons: Sequence[Tuple[str, float]] = DEFAULT_HORIZONS,
    detectors: Sequence[ReferenceDetector] = REFERENCE_DETECTORS,
) -> FeasibilityReport:
    """Judge whether ``design`` could be detected, and what it would take."""

    if not math.isfinite(target_sigma) or target_sigma <= 0:
        raise ValueError("target_sigma must be a finite positive value")
    if not math.isfinite(max_stress_ratio) or max_stress_ratio <= 0:
        raise ValueError("max_stress_ratio must be finite and positive")
    for label, seconds in horizons:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"horizon {label!r} must be a finite positive duration")

    metrics = estimate_rotor_metrics(design)
    peak = metrics.acceleration_peak_m_s2
    seconds = _seconds_to(target_sigma, metrics.snr_per_second)
    universe_ages = None if seconds is None else seconds / AGE_OF_UNIVERSE_S

    # Stress depends only on tip speed, and SNR is linear in rpm, so the
    # highest safe SNR at this geometry is a rescaling of the current one.
    rescale = max_stress_ratio / metrics.stress_ratio
    safe_snr = metrics.snr_per_second * rescale

    required = {label: peak * math.sqrt(span) / target_sigma for label, span in horizons}
    outlook = tuple(
        DetectorOutlook(
            name=detector.name,
            asd_m_s2=detector.asd_m_s2,
            seconds_to_target=_seconds_to(target_sigma, peak / detector.asd_m_s2),
            note=detector.note,
            short_name=detector.label,
        )
        for detector in detectors
    )
    warnings = design_warnings(design, metrics)

    return FeasibilityReport(
        design=design,
        metrics=metrics,
        target_sigma=float(target_sigma),
        seconds_to_target=seconds,
        universe_ages=universe_ages,
        hoop_stress_fraction=metrics.stress_ratio**2,
        max_stress_ratio=float(max_stress_ratio),
        safe_limit_rpm=design.rpm * rescale,
        safe_limit_snr_per_second=safe_snr,
        safe_limit_seconds=_seconds_to(target_sigma, safe_snr),
        array_geometry_factor=array_geometry_factor(design),
        horizons=tuple((str(label), float(span)) for label, span in horizons),
        required_noise_floor=required,
        detector_outlook=outlook,
        warnings=warnings,
        verdict=_verdict(metrics, target_sigma, seconds, universe_ages),
    )


def _seconds_to(target_sigma: float, snr_per_root_second: float) -> Optional[float]:
    if not math.isfinite(snr_per_root_second) or snr_per_root_second <= 0:
        return None
    return (target_sigma / snr_per_root_second) ** 2


def _verdict(
    metrics: RotorMetrics,
    target_sigma: float,
    seconds: Optional[float],
    universe_ages: Optional[float],
) -> str:
    sigma = f"{target_sigma:g}-sigma"
    if seconds is None or universe_ages is None:
        label, detail = "undetectable", f"the signal is zero, so {sigma} is never reached"
    elif universe_ages > 1:
        label = "undetectable"
        detail = (
            f"{sigma} needs {format_duration(seconds)} "
            f"({universe_ages:.3g}x the age of the universe)"
        )
    elif seconds > 100 * SECONDS_PER_YEAR:
        label, detail = "impractical", f"{sigma} needs {format_duration(seconds)}"
    else:
        label, detail = "detectable", f"{sigma} in {format_duration(seconds)}"

    if metrics.stress_ratio >= 1.0:
        return (
            f"Would burst: the rotors spin at {metrics.stress_ratio:.2f}x their burst "
            f"speed. Even if they held, the signal would be {label}: {detail}."
        )
    detection = f"{label.capitalize()}: {detail}."
    if metrics.safety_label == "UNSAFE":
        return f"Unsafe margin ({metrics.stress_ratio:.0%} of burst speed). {detection}"
    return detection


def _with_unit(value: float, singular: str, plural: str) -> str:
    text = f"{value:.3g}"
    return f"{text} {singular if text == '1' else plural}"
