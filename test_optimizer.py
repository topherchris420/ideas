"""Tests for the exact (closed-form) rotor optimizer and its grid cross-check."""

import math

import numpy as np
import pytest

from hello_os import (
    DEFAULT_MAX_STRESS_RATIO,
    MATERIALS,
    RotorDesign,
    design_warnings,
    estimate_rotor_metrics,
    get_material,
    optimize_rotor,
)


@pytest.mark.parametrize("material", list(MATERIALS))
@pytest.mark.parametrize("samples", [3, 5])
def test_exact_optimum_is_never_beaten_by_the_grid(material, samples):
    exact = optimize_rotor(material_name=material)
    grid = optimize_rotor(material_name=material, method="grid", samples=samples)

    assert exact.metrics.snr_per_second >= grid.metrics.snr_per_second * (1 - 1e-12)
    assert exact.metrics.stress_ratio <= DEFAULT_MAX_STRESS_RATIO


def test_exact_optimum_matches_closed_form_on_default_bounds():
    result = optimize_rotor(material_name="Silicon Nitride")
    material = get_material("Silicon Nitride")
    safe_tip = math.sqrt(3 * material.tensile_strength_pa / material.density_kg_m3)

    design = result.design
    assert (design.mass_kg, design.radius_m, design.shape_factor, design.rotor_count) == (
        1500.0,
        1.6,
        0.65,
        64,
    )
    # Stress depends only on tip speed, so the optimum rides the stress cap.
    assert result.metrics.stress_ratio == pytest.approx(DEFAULT_MAX_STRESS_RATIO, rel=1e-9)
    assert result.metrics.tip_speed_m_s == pytest.approx(
        DEFAULT_MAX_STRESS_RATIO * safe_tip, rel=1e-9
    )
    assert result.method == "exact"


def test_exact_optimum_beats_dense_random_search():
    bounds = dict(
        mass_range_kg=(100.0, 200.0),
        radius_range_m=(0.3, 1.0),
        rpm_range=(8000.0, 60000.0),
        shape_factor_range=(0.4, 0.6),
        rotor_count_range=(1, 4),
    )
    exact = optimize_rotor(material_name="Ti-6Al-4V", **bounds)

    rng = np.random.default_rng(0)
    best = 0.0
    for _ in range(4000):
        design = RotorDesign(
            mass_kg=rng.uniform(*bounds["mass_range_kg"]),
            radius_m=rng.uniform(*bounds["radius_range_m"]),
            rpm=rng.uniform(*bounds["rpm_range"]),
            shape_factor=rng.uniform(*bounds["shape_factor_range"]),
            rotor_count=int(rng.integers(1, 5)),
            material_name="Ti-6Al-4V",
        )
        metrics = estimate_rotor_metrics(design)
        if metrics.stress_ratio <= DEFAULT_MAX_STRESS_RATIO:
            best = max(best, metrics.snr_per_second)

    assert best > 0
    assert exact.metrics.snr_per_second >= best


def test_exact_optimizer_respects_a_binding_rpm_cap():
    result = optimize_rotor(
        material_name="Silicon Nitride",
        rpm_range=(1000.0, 5000.0),
        radius_range_m=(0.3, 0.5),
    )

    assert result.design.rpm == pytest.approx(5000.0)
    assert result.design.radius_m == pytest.approx(0.5)
    assert result.metrics.stress_ratio < DEFAULT_MAX_STRESS_RATIO


def test_exact_optimizer_shrinks_radius_when_min_rpm_would_overstress():
    # At 40k rpm minimum, only rotors up to V / omega_min in radius are safe.
    result = optimize_rotor(material_name="Carbon Composite", rpm_range=(40000.0, 60000.0))
    material = get_material("Carbon Composite")
    safe_tip = math.sqrt(3 * material.tensile_strength_pa / material.density_kg_m3)
    omega_min = 40000.0 * 2 * math.pi / 60

    assert result.design.rpm == pytest.approx(40000.0)
    assert result.design.radius_m == pytest.approx(
        DEFAULT_MAX_STRESS_RATIO * safe_tip / omega_min, rel=1e-9
    )


def test_exact_optimizer_raises_when_nothing_is_safe():
    with pytest.raises(RuntimeError, match="stress constraint"):
        optimize_rotor(
            material_name="Beryllium",
            rpm_range=(59000.0, 60000.0),
            radius_range_m=(1.5, 1.6),
        )


def test_fit_on_ring_yields_a_design_without_overlap():
    base = RotorDesign(array_radius_m=2.5)
    unconstrained = optimize_rotor(base_design=base)
    fitted = optimize_rotor(base_design=base, fit_on_ring=True)

    assert any("overlap" in w for w in design_warnings(unconstrained.design))
    assert not any("overlap" in w for w in design_warnings(fitted.design))
    assert fitted.metrics.snr_per_second < unconstrained.metrics.snr_per_second
    assert fitted.metrics.stress_ratio <= DEFAULT_MAX_STRESS_RATIO


def test_fit_on_ring_exact_beats_fit_on_ring_grid():
    base = RotorDesign(array_radius_m=4.0)
    exact = optimize_rotor(base_design=base, fit_on_ring=True)
    grid = optimize_rotor(base_design=base, fit_on_ring=True, method="grid", samples=5)

    assert exact.metrics.snr_per_second >= grid.metrics.snr_per_second * (1 - 1e-12)


def test_base_design_carries_non_optimized_fields():
    base = RotorDesign(detector_distance_m=0.8, noise_floor_m_s2=1e-15, array_radius_m=9.0)
    result = optimize_rotor(base_design=base)

    assert result.design.detector_distance_m == 0.8
    assert result.design.noise_floor_m_s2 == 1e-15
    assert result.design.array_radius_m == 9.0


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="method"):
        optimize_rotor(method="annealing")
