"""Public package surface for hello_os."""

__version__ = "0.3.0"

from .core import (
    BOLTZMANN_CONSTANT,
    DEFAULT_MAX_STRESS_RATIO,
    GRAVITATIONAL_CONSTANT,
    LIGHT_SPEED,
    MATERIALS,
    Material,
    OptimizationResult,
    RotorDesign,
    RotorMetrics,
    SignalTrace,
    angular_velocity_from_rpm,
    available_materials,
    classify_safety,
    detector_noise,
    estimate_integration_seconds,
    estimate_rotor_metrics,
    get_material,
    gravitomagnetic_field,
    optimize_rotor,
    quantum_noise,
    safe_tip_speed,
    simulate_trace,
    uniform_sample_rate,
)
from .detection import DetectionResult, matched_filter
from .feasibility import (
    AGE_OF_UNIVERSE_S,
    REFERENCE_DETECTORS,
    SECONDS_PER_YEAR,
    DetectorOutlook,
    FeasibilityReport,
    ReferenceDetector,
    array_field_at_detector,
    array_geometry_factor,
    assess_feasibility,
    design_warnings,
    format_duration,
)
from .sweep import (
    SWEEPABLE_PARAMETERS,
    SensitivityResult,
    SweepResult,
    sensitivity_report,
    sweep_rotor,
)

# Renderers are exported lazily (PEP 562) so importing hello_os stays
# lightweight and the SVG/HTML builders only load when actually used.
_LAZY_EXPORTS = {
    "render_explorer_html": "explorer",
    "render_feasibility_svg": "visualization",
    "render_sweep_svg": "visualization",
    "render_trace_svg": "visualization",
    "save_svg": "visualization",
}
__all__ = [
    "AGE_OF_UNIVERSE_S",
    "BOLTZMANN_CONSTANT",
    "DEFAULT_MAX_STRESS_RATIO",
    "DetectionResult",
    "DetectorOutlook",
    "FeasibilityReport",
    "GRAVITATIONAL_CONSTANT",
    "LIGHT_SPEED",
    "MATERIALS",
    "Material",
    "OptimizationResult",
    "REFERENCE_DETECTORS",
    "ReferenceDetector",
    "RotorDesign",
    "RotorMetrics",
    "SECONDS_PER_YEAR",
    "SWEEPABLE_PARAMETERS",
    "SensitivityResult",
    "SignalTrace",
    "SweepResult",
    "angular_velocity_from_rpm",
    "array_field_at_detector",
    "array_geometry_factor",
    "assess_feasibility",
    "available_materials",
    "classify_safety",
    "design_warnings",
    "detector_noise",
    "estimate_integration_seconds",
    "estimate_rotor_metrics",
    "format_duration",
    "get_material",
    "gravitomagnetic_field",
    "matched_filter",
    "optimize_rotor",
    "quantum_noise",
    "render_explorer_html",
    "render_feasibility_svg",
    "render_sweep_svg",
    "render_trace_svg",
    "safe_tip_speed",
    "save_svg",
    "sensitivity_report",
    "simulate_trace",
    "sweep_rotor",
    "uniform_sample_rate",
]


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        from importlib import import_module

        return getattr(import_module(f".{module_name}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
