"""Tests for the feasibility analysis: could this rotor array ever be detected?"""

import math

import numpy as np
import pytest

from hello_os import (
    AGE_OF_UNIVERSE_S,
    DEFAULT_MAX_STRESS_RATIO,
    GRAVITATIONAL_CONSTANT,
    LIGHT_SPEED,
    REFERENCE_DETECTORS,
    SECONDS_PER_YEAR,
    RotorDesign,
    angular_velocity_from_rpm,
    array_field_at_detector,
    array_geometry_factor,
    assess_feasibility,
    design_warnings,
    estimate_rotor_metrics,
    format_duration,
    gravitomagnetic_field,
)


# --- human-readable durations ---------------------------------------------


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (0.25, "0.25 s"),
        (45.0, "45 s"),
        (600.0, "10 minutes"),
        (3 * 3600.0, "3 hours"),
        (5 * 86400.0, "5 days"),
        (3 * SECONDS_PER_YEAR, "3 years"),
        (2.5e4 * SECONDS_PER_YEAR, "25 thousand years"),
        (7.3e7 * SECONDS_PER_YEAR, "73 million years"),
        (52.5e9 * SECONDS_PER_YEAR, "52.5 billion years"),
        (4e15 * SECONDS_PER_YEAR, "4e+15 years"),
        (None, "never"),
    ],
)
def test_format_duration(seconds, expected):
    assert format_duration(seconds) == expected


# --- ring geometry -------------------------------------------------------


def _ring_closed_form(design):
    r = math.hypot(design.array_radius_m, design.detector_distance_m)
    cos_theta = design.detector_distance_m / r
    return (3 * cos_theta**2 - 1) * (design.detector_distance_m / r) ** 3


def test_array_field_matches_brute_force_dipole_superposition():
    design = RotorDesign(rotor_count=7, array_radius_m=1.1, detector_distance_m=0.9)
    metrics = estimate_rotor_metrics(design)
    detector = np.array([0.0, 0.0, design.detector_distance_m])
    total = np.zeros(3)
    for k in range(design.rotor_count):
        angle = 2 * math.pi * k / design.rotor_count
        position = design.array_radius_m * np.array([math.cos(angle), math.sin(angle), 0.0])
        total += gravitomagnetic_field(
            detector - position, [0.0, 0.0, metrics.single_rotor_angular_momentum]
        )

    assert np.allclose(
        array_field_at_detector(design), total, rtol=1e-9, atol=1e-12 * np.linalg.norm(total)
    )


@pytest.mark.parametrize("array_radius", [0.3, 1.0, 2.5, 6.0])
def test_geometry_factor_matches_closed_form(array_radius):
    design = RotorDesign(array_radius_m=array_radius)

    assert array_geometry_factor(design) == pytest.approx(_ring_closed_form(design), rel=1e-9)


def test_geometry_factor_vanishes_at_the_magic_angle():
    # On-axis dipole field 3cos^2(theta) - 1 is zero at theta = 54.74 deg,
    # i.e. when the ring radius is sqrt(2) times the detector height.
    design = RotorDesign(array_radius_m=math.sqrt(2) * 1.3, detector_distance_m=1.3)

    assert array_geometry_factor(design) == pytest.approx(0.0, abs=1e-12)


def test_geometry_factor_tends_to_on_axis_dipole_limit():
    # Co-located on the axis, the dipole field is 2GJ/(c^2 d^3): twice the lumped estimate.
    assert array_geometry_factor(RotorDesign(array_radius_m=1e-6)) == pytest.approx(2.0, rel=1e-6)


def test_default_ring_is_much_weaker_than_lumped_estimate():
    factor = array_geometry_factor(RotorDesign())

    assert factor < 0  # past the magic angle the net field flips sign
    assert abs(factor) == pytest.approx(0.0355, abs=0.001)


# --- plausibility warnings -----------------------------------------------


def test_default_design_warns_that_it_would_burst():
    warnings = design_warnings(RotorDesign())

    assert any("burst" in w for w in warnings)


def test_overlapping_rotors_are_flagged_with_required_ring_radius():
    warnings = design_warnings(RotorDesign(rotor_count=64, radius_m=1.6, rpm=5000))

    overlap = [w for w in warnings if "overlap" in w]
    assert overlap
    assert f"{1.6 / math.sin(math.pi / 64):.1f}" in overlap[0]


def test_impossibly_thick_disk_is_flagged():
    # 1500 kg of carbon composite in a 0.2 m radius disk is ~7.5 m thick.
    warnings = design_warnings(RotorDesign(mass_kg=1500, radius_m=0.2, rpm=10000))

    assert any("thickness" in w for w in warnings)


def test_reasonable_design_has_no_warnings():
    design = RotorDesign(
        mass_kg=40.0,
        radius_m=0.25,
        rpm=30000.0,
        rotor_count=8,
        array_radius_m=1.0,
        detector_distance_m=1.3,
    )

    assert estimate_rotor_metrics(design).safety_label == "GOOD"
    assert design_warnings(design) == ()


# --- the feasibility report ----------------------------------------------


def test_default_design_is_undetectable_within_the_age_of_the_universe():
    report = assess_feasibility(RotorDesign())

    assert report.seconds_to_target == pytest.approx(
        estimate_rotor_metrics(RotorDesign()).five_sigma_seconds
    )
    assert report.universe_ages == pytest.approx(report.seconds_to_target / AGE_OF_UNIVERSE_S)
    assert report.universe_ages > 3
    assert "age of the universe" in report.verdict
    assert "burst" in report.verdict


def test_hoop_stress_fraction_is_square_of_speed_ratio():
    report = assess_feasibility(RotorDesign(rpm=20000))

    assert report.hoop_stress_fraction == pytest.approx(report.metrics.stress_ratio**2)


def test_safe_limit_sets_rpm_exactly_at_the_stress_cap():
    report = assess_feasibility(RotorDesign())
    limited = estimate_rotor_metrics(RotorDesign(rpm=report.safe_limit_rpm))

    assert limited.stress_ratio == pytest.approx(DEFAULT_MAX_STRESS_RATIO)
    assert report.safe_limit_snr_per_second == pytest.approx(limited.snr_per_second)
    # The default design is over the limit, so the safe ceiling is lower.
    assert report.safe_limit_snr_per_second < report.metrics.snr_per_second


def test_required_noise_floor_hits_target_exactly():
    design = RotorDesign()
    report = assess_feasibility(design, target_sigma=5.0)
    peak = report.metrics.acceleration_peak_m_s2

    for horizon, asd in report.required_noise_floor.items():
        seconds = dict(report.horizons)[horizon]
        assert (peak / asd) * math.sqrt(seconds) == pytest.approx(5.0)


def test_detector_outlook_scales_with_asd_squared():
    report = assess_feasibility(RotorDesign())
    by_name = {o.name: o for o in report.detector_outlook}

    assert len(by_name) == len(REFERENCE_DETECTORS)
    for detector in REFERENCE_DETECTORS:
        outlook = by_name[detector.name]
        expected = (5.0 * detector.asd_m_s2 / report.metrics.acceleration_peak_m_s2) ** 2
        assert outlook.seconds_to_target == pytest.approx(expected)


def test_report_serializes_to_plain_json_types():
    import json

    payload = assess_feasibility(RotorDesign()).as_dict()
    text = json.dumps(payload)

    assert "verdict" in payload
    assert json.loads(text)["target_sigma"] == 5.0


def test_detectable_design_gets_a_positive_verdict():
    design = RotorDesign(rpm=12000, noise_floor_m_s2=1e-20)
    report = assess_feasibility(design)

    assert report.seconds_to_target < 3600
    assert "Detectable" in report.verdict


def test_field_formula_is_the_documented_lumped_estimate():
    design = RotorDesign()
    metrics = estimate_rotor_metrics(design)
    omega = angular_velocity_from_rpm(design.rpm)
    j_total = design.rotor_count * design.shape_factor * design.mass_kg * design.radius_m**2 * omega

    assert metrics.field_at_detector_s_inv == pytest.approx(
        GRAVITATIONAL_CONSTANT * j_total / (LIGHT_SPEED**2 * design.detector_distance_m**3)
    )
