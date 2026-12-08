"""Command-line interface for the supported hello_os core package.

Output is plain ASCII in every mode so it survives legacy (cp1252) consoles
and redirection to files.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

from .core import (
    DEFAULT_MAX_STRESS_RATIO,
    MATERIALS,
    RotorDesign,
    estimate_rotor_metrics,
    optimize_rotor,
    safe_tip_speed,
    simulate_trace,
)
from .detection import matched_filter
from .feasibility import (
    AGE_OF_UNIVERSE_S,
    REFERENCE_DETECTORS,
    FeasibilityReport,
    assess_feasibility,
    design_warnings,
    format_duration,
)
from .sweep import SWEEPABLE_PARAMETERS, sensitivity_report, sweep_rotor


class _CliError(Exception):
    """A user-facing error: printed without a traceback, exit status 2."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hello-os",
        description=(
            "Explore hello_os rotor-array metrics, synthetic detector traces, and "
            "whether frame dragging from the array could ever be detected."
        ),
    )
    modes = parser.add_argument_group("modes (pick at most one; default explores one design)")
    exclusive = modes.add_mutually_exclusive_group()
    exclusive.add_argument("--list-materials", action="store_true", help="show supported materials")
    exclusive.add_argument(
        "--feasibility",
        action="store_true",
        help="judge whether the design could ever be detected, and what it would take",
    )
    exclusive.add_argument("--optimize", action="store_true", help="find the highest-SNR safe design")
    exclusive.add_argument(
        "--sweep",
        choices=SWEEPABLE_PARAMETERS,
        help="sweep one design parameter across a range",
    )
    exclusive.add_argument(
        "--sensitivity",
        action="store_true",
        help="report how strongly each parameter drives SNR and stress",
    )
    exclusive.add_argument(
        "--explorer",
        metavar="PATH",
        help="write an interactive HTML explorer that starts from this design",
    )

    design = parser.add_argument_group("design")
    design.add_argument("--mass", type=float, default=250.0, help="rotor mass in kg")
    design.add_argument("--radius", type=float, default=0.7, help="rotor radius in meters")
    design.add_argument("--rpm", type=float, default=28000.0, help="rotor speed")
    design.add_argument("--shape-factor", type=float, default=0.5, help="moment of inertia factor")
    design.add_argument("--rotors", type=int, default=16, help="number of rotors")
    design.add_argument("--array-radius", type=float, default=2.5, help="array radius in meters")
    design.add_argument("--distance", type=float, default=1.3, help="detector distance in meters")
    design.add_argument("--test-velocity", type=float, default=1.0, help="test velocity in m/s")
    design.add_argument(
        "--noise-floor",
        type=float,
        default=1e-12,
        help="detector noise floor in m/s^2/sqrt(Hz)",
    )
    design.add_argument("--material", default="Carbon Composite", help="material name")

    analysis = parser.add_argument_group("analysis")
    analysis.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    analysis.add_argument("--target-sigma", type=float, default=5.0, help="detection threshold")
    analysis.add_argument(
        "--max-stress",
        type=float,
        default=DEFAULT_MAX_STRESS_RATIO,
        help="stress-ratio cap for optimization and safe limits",
    )
    analysis.add_argument("--duration", type=float, default=20.0, help="trace duration in seconds")
    analysis.add_argument("--samples", type=int, default=1000, help="trace sample count")
    analysis.add_argument("--seed", type=int, default=42, help="random seed for synthetic trace")
    analysis.add_argument(
        "--optimizer-method",
        choices=("exact", "grid"),
        default="exact",
        help="closed-form optimum (default) or the original grid search",
    )
    analysis.add_argument("--optimizer-samples", type=int, default=7, help="grid samples per dimension")
    analysis.add_argument(
        "--fit-on-ring",
        action="store_true",
        help="when optimizing, require rotors to fit on the array ring without overlap",
    )
    analysis.add_argument("--sweep-start", type=float, help="first swept value")
    analysis.add_argument("--sweep-stop", type=float, help="last swept value")
    analysis.add_argument("--sweep-points", type=int, default=15, help="number of sweep points")
    analysis.add_argument(
        "--svg",
        metavar="PATH",
        help="write a dependency-free SVG chart (sweep, feasibility, or trace)",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return _run(parser, args)
    except (_CliError, ValueError, RuntimeError) as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return 2


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if args.list_materials:
        return _list_materials(args)

    design = RotorDesign(
        mass_kg=args.mass,
        radius_m=args.radius,
        rpm=args.rpm,
        shape_factor=args.shape_factor,
        rotor_count=args.rotors,
        array_radius_m=args.array_radius,
        detector_distance_m=args.distance,
        test_velocity_m_s=args.test_velocity,
        material_name=args.material,
        noise_floor_m_s2=args.noise_floor,
    )

    if args.explorer:
        from .explorer import render_explorer_html

        Path(args.explorer).write_text(render_explorer_html(design), encoding="utf-8")
        print(f"wrote interactive explorer to {args.explorer}")
        return 0
    if args.optimize:
        return _optimize(args, design)
    if args.feasibility:
        return _feasibility(args, design)
    if args.sweep:
        if args.sweep_start is None or args.sweep_stop is None:
            parser.error("--sweep requires --sweep-start and --sweep-stop")
        return _sweep(args, design)
    if args.sensitivity:
        return _sensitivity(args, design)
    return _explore(args, design)


# --- modes -------------------------------------------------------------------


def _list_materials(args: argparse.Namespace) -> int:
    rows = [
        {
            "name": material.name,
            "density_kg_m3": material.density_kg_m3,
            "tensile_strength_pa": material.tensile_strength_pa,
            "safe_tip_speed_m_s": safe_tip_speed(material),
        }
        for material in MATERIALS.values()
    ]
    if args.json:
        _print_json(rows)
        return 0
    print(f"{'material':<18} {'density':>12} {'tensile':>10} {'safe tip speed':>16}")
    for row in rows:
        print(
            f"{row['name']:<18} {row['density_kg_m3']:>7.0f} kg/m3 "
            f"{row['tensile_strength_pa'] / 1e6:>6.0f} MPa "
            f"{row['safe_tip_speed_m_s']:>10.0f} m/s"
        )
    print("\nOnly the safe tip speed, sqrt(3 * tensile / density), limits the signal.")
    return 0


def _optimize(args: argparse.Namespace, design: RotorDesign) -> int:
    result = optimize_rotor(
        material_name=args.material,
        max_stress_ratio=args.max_stress,
        samples=args.optimizer_samples,
        method=args.optimizer_method,
        base_design=design,
        fit_on_ring=args.fit_on_ring,
    )
    report = assess_feasibility(
        result.design, target_sigma=args.target_sigma, max_stress_ratio=args.max_stress
    )
    payload = result.as_dict()
    payload.update(verdict=report.verdict, duration=report.duration, warnings=list(report.warnings))
    if args.json:
        _print_json(payload)
        return 0

    print(f"hello_os optimized rotor design ({result.method}, {result.candidates_evaluated} candidates)")
    print(_render_mapping(asdict(result.design)))
    print("\nDerived metrics")
    print(_render_mapping(result.metrics.as_dict()))
    _print_verdict(report)
    return 0


def _feasibility(args: argparse.Namespace, design: RotorDesign) -> int:
    report = assess_feasibility(
        design, target_sigma=args.target_sigma, max_stress_ratio=args.max_stress
    )
    best = _best_safe_design(args, design)
    if args.svg:
        from .visualization import render_feasibility_svg, save_svg

        comparisons = []
        if best is not None:
            label = f"best safe design ({best['design']['rotor_count']} rotors)"
            comparisons.append((label, best["acceleration_peak_m_s2"]))
        save_svg(render_feasibility_svg(report, comparisons=comparisons), args.svg)

    payload = report.as_dict()
    payload["best_safe_design"] = best
    if args.svg:
        payload["svg_path"] = args.svg
    if args.json:
        _print_json(payload)
        return 0

    sigma = f"{report.target_sigma:g}-sigma"
    metrics = report.metrics
    print("hello_os feasibility report")
    print(f"  {_describe(design)}")

    print("\nVerdict")
    print(_wrap(report.verdict))

    print("\nSafety")
    print(
        f"  stress ratio (speed / burst speed): {metrics.stress_ratio:.3g} [{metrics.safety_label}]"
        f" -> hoop stress {report.hoop_stress_fraction:.0%} of tensile strength"
    )
    print(
        f"  safe ceiling (stress {report.max_stress_ratio:g}): {report.safe_limit_rpm:.0f} rpm"
        f" -> {sigma} in {format_duration(report.safe_limit_seconds)}"
    )

    print("\nDetection")
    print(f"  SNR per root-second: {metrics.snr_per_second:.3g}")
    print(f"  time to {sigma}: {_duration_with_universe(report.seconds_to_target)}")
    print(
        f"  ring geometry factor: {report.array_geometry_factor:.3g}"
        " (superposed dipole field / lumped estimate)"
    )

    print(f"\nNoise floor needed for {sigma} (current: {design.noise_floor_m_s2:.3g} m/s^2/rtHz)")
    for label, asd in report.required_noise_floor.items():
        orders = math.log10(design.noise_floor_m_s2 / asd)
        direction = "quieter" if orders >= 0 else "noisier"
        print(
            f"  within {label + ':':<8} {asd:.3g} m/s^2/rtHz"
            f"  ({abs(orders):.1f} orders of magnitude {direction})"
        )

    print("\nReal instruments (approximate best-band noise in m/s^2/rtHz, for scale)")
    width = max(len(o.name) for o in report.detector_outlook)
    for outlook in report.detector_outlook:
        print(f"  {outlook.name:<{width}}  {outlook.asd_m_s2:.2e} -> {outlook.duration}")

    print(f"\nBest safe design in the optimizer's search space ({design.material_name})")
    if best is None:
        print("  none: no design satisfies the stress cap")
    else:
        d = best["design"]
        print(
            f"  {d['rotor_count']} x {d['mass_kg']:g} kg rotors, r = {d['radius_m']:g} m, "
            f"{d['rpm']:.0f} rpm -> {sigma} in {best['duration']}"
        )
        quietest = best["quietest_detector"]
        if quietest is not None:
            print(
                f"  ... measured with {quietest['name']} noise ({quietest['asd_m_s2']:.2e}):"
                f" {sigma} in {quietest['duration']}"
            )
        for warning in best["warnings"]:
            if warning not in report.warnings:
                print(_wrap(f"! {warning}", indent=4))

    if report.warnings:
        print("\nWarnings")
        for warning in report.warnings:
            print(_wrap(f"- {warning}"))
    if args.svg:
        print(f"\nwrote feasibility chart to {args.svg}")
    return 0


def _sweep(args: argparse.Namespace, design: RotorDesign) -> int:
    values = np.linspace(args.sweep_start, args.sweep_stop, args.sweep_points)
    result = sweep_rotor(args.sweep, values, design=design)
    best = result.best_safe_index(max_stress_ratio=args.max_stress)
    if args.svg:
        _write_svg(args.svg, sweep=result)

    payload = result.as_dict()
    payload["best_safe_index"] = best
    payload["best_safe_design"] = asdict(result.designs[best]) if best is not None else None
    if args.json:
        _print_json(payload)
        return 0

    print(f"hello_os parameter sweep: {args.sweep}")
    for index in range(len(result.values)):
        print(
            f"  {_format(float(result.values[index]))}: "
            f"snr={_format(float(result.snr_per_second[index]))} "
            f"stress={_format(float(result.stress_ratio[index]))} "
            f"safety={result.safety_labels[index]}"
        )
    if best is None:
        print("no swept design satisfied the stress constraint")
    else:
        print(
            f"best safe candidate: {args.sweep}="
            f"{_format(float(result.values[best]))} "
            f"snr={_format(float(result.snr_per_second[best]))} "
            f"({args.target_sigma:g}-sigma in "
            f"{format_duration(_seconds_to(args.target_sigma, result.snr_per_second[best]))})"
        )
    if args.svg:
        print(f"wrote sweep chart to {args.svg}")
    return 0


def _sensitivity(args: argparse.Namespace, design: RotorDesign) -> int:
    report = sensitivity_report(design)
    if args.json:
        _print_json(report.as_dict())
        return 0
    print("hello_os sensitivity report (log-log elasticities)")
    for parameter in report.snr_elasticity:
        print(
            f"  {parameter}: snr={_format(report.snr_elasticity[parameter])} "
            f"stress={_format(report.stress_elasticity[parameter])}"
        )
    return 0


def _explore(args: argparse.Namespace, design: RotorDesign) -> int:
    metrics = estimate_rotor_metrics(design)
    trace = simulate_trace(design, duration_s=args.duration, samples=args.samples, rng=args.seed)
    detection = matched_filter(trace)
    report = assess_feasibility(
        design, target_sigma=args.target_sigma, max_stress_ratio=args.max_stress
    )
    if args.svg:
        _write_svg(args.svg, trace=trace)

    payload = {
        "design": asdict(design),
        "metrics": metrics.as_dict(),
        "trace": {
            "duration_s": float(trace.time_s[-1] - trace.time_s[0]),
            "samples": int(len(trace.time_s)),
            "sample_rate_hz": trace.sample_rate_hz,
            "signal_peak_m_s2": float(abs(trace.signal_m_s2).max()),
            "trace_std_m_s2": float(trace.trace_m_s2.std()),
        },
        "detection": detection.as_dict(),
        "verdict": report.verdict,
        "duration": report.duration,
        "warnings": list(report.warnings),
    }
    if args.svg:
        payload["svg_path"] = args.svg

    if args.json:
        _print_json(payload)
        return 0

    print("hello_os rotor explorer")
    print(_render_mapping(payload["design"]))
    print("\nDerived metrics")
    print(_render_mapping(payload["metrics"]))
    print("\nSynthetic trace")
    print(_render_mapping(payload["trace"]))
    print("\nMatched filter (recovering the injected signal from this trace)")
    print(
        f"  recovered amplitude: {detection.amplitude_scale:.3g} +/- "
        f"{detection.amplitude_scale_sigma:.3g} x injected"
    )
    print(f"  significance: {detection.snr:.3g} sigma (expected {detection.expected_snr:.3g})")
    print(
        f"  {args.target_sigma:g}-sigma with this modulation: "
        f"{format_duration(detection.seconds_to(args.target_sigma))}"
    )
    _print_verdict(report)
    if args.svg:
        print(f"\nwrote trace chart to {args.svg}")
    return 0


# --- helpers -----------------------------------------------------------------


def _best_safe_design(args: argparse.Namespace, design: RotorDesign) -> Optional[dict]:
    try:
        result = optimize_rotor(
            material_name=design.material_name,
            max_stress_ratio=args.max_stress,
            base_design=design,
        )
    except RuntimeError:
        return None
    seconds = _seconds_to(args.target_sigma, result.metrics.snr_per_second)
    quietest = min(REFERENCE_DETECTORS, key=lambda detector: detector.asd_m_s2, default=None)
    quietest_payload = None
    if quietest is not None:
        quiet_seconds = _seconds_to(
            args.target_sigma, result.metrics.acceleration_peak_m_s2 / quietest.asd_m_s2
        )
        quietest_payload = {
            "name": quietest.name,
            "asd_m_s2": quietest.asd_m_s2,
            "seconds_to_target": quiet_seconds,
            "duration": format_duration(quiet_seconds),
        }
    return {
        "design": asdict(result.design),
        "snr_per_second": result.metrics.snr_per_second,
        "acceleration_peak_m_s2": result.metrics.acceleration_peak_m_s2,
        "seconds_to_target": seconds,
        "duration": format_duration(seconds),
        "quietest_detector": quietest_payload,
        "warnings": list(design_warnings(result.design, result.metrics)),
    }


def _print_verdict(report: FeasibilityReport) -> None:
    print("\nVerdict")
    print(_wrap(report.verdict))
    for warning in report.warnings:
        print(_wrap(f"! {warning}"))


def _describe(design: RotorDesign) -> str:
    return (
        f"{design.rotor_count} x {design.mass_kg:g} kg {design.material_name} rotors, "
        f"r = {design.radius_m:g} m, {design.rpm:g} rpm, detector at {design.detector_distance_m:g} m"
    )


def _duration_with_universe(seconds: Optional[float]) -> str:
    text = format_duration(seconds)
    if seconds is not None and seconds > AGE_OF_UNIVERSE_S:
        text += f" ({seconds / AGE_OF_UNIVERSE_S:.3g}x the age of the universe)"
    return text


def _seconds_to(target_sigma: float, snr_per_root_second: float) -> Optional[float]:
    if not math.isfinite(snr_per_root_second) or snr_per_root_second <= 0:
        return None
    return float((target_sigma / snr_per_root_second) ** 2)


def _wrap(text: str, indent: int = 2, width: int = 88) -> str:
    words = text.split()
    lines: List[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}" if current else word
        if len(candidate) + indent > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    pad = " " * indent
    hang = " " * (indent + 2) if text[:2] in ("- ", "! ") else pad
    return "\n".join((pad if i == 0 else hang) + line for i, line in enumerate(lines))


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _write_svg(path: str, trace=None, sweep=None) -> None:
    from .visualization import render_sweep_svg, render_trace_svg, save_svg

    svg = render_sweep_svg(sweep) if sweep is not None else render_trace_svg(trace)
    save_svg(svg, path)


def _render_mapping(values: dict) -> str:
    lines = []
    for key, value in values.items():
        if isinstance(value, dict):
            lines.append(f"  {key}:")
            lines.extend(
                f"    {inner_key}: {_format(inner_value, inner_key)}"
                for inner_key, inner_value in value.items()
            )
        else:
            lines.append(f"  {key}: {_format(value, key)}")
    return "\n".join(lines)


def _format(value: object, key: str = "") -> str:
    if value is None:
        return "not reachable at current SNR"
    if isinstance(value, float):
        text = f"{value:.6g}"
        if key.endswith("_seconds") and math.isfinite(value) and value >= 0:
            text += f" ({format_duration(value)})"
        return text
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
