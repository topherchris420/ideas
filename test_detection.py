"""Tests for calibrated detector noise and matched-filter signal recovery.

These tests close the loop between the two halves of the model: the analytic
SNR formula in ``estimate_rotor_metrics`` and the synthetic detector trace.
If the simulated noise and the recovery filter are right, the significance
measured on simulated data must agree with the significance the formula
predicts.
"""

import numpy as np
import pytest

from hello_os import (
    RotorDesign,
    detector_noise,
    matched_filter,
    simulate_trace,
)


def test_detector_noise_per_sample_sigma_matches_asd():
    time = np.linspace(0.0, 100.0, 20_001)  # fs = 200 Hz
    noise = detector_noise(time, asd_m_s2=1e-12, rng=0)

    assert noise.std() == pytest.approx(1e-12 * np.sqrt(200.0 / 2), rel=0.02)


def test_detector_noise_spectrum_is_flat_at_requested_asd():
    fs = 100.0
    time = np.arange(2**16) / fs
    noise = detector_noise(time, asd_m_s2=2e-12, rng=1)

    segments = noise.reshape(64, -1)
    power = np.abs(np.fft.rfft(segments, axis=1)) ** 2
    one_sided_psd = 2 * power / (fs * segments.shape[1])
    band = one_sided_psd[:, 1:-1]

    assert np.sqrt(band.mean()) == pytest.approx(2e-12, rel=0.03)
    # Flat: the low and high halves of the band carry the same power.
    half = band.shape[1] // 2
    assert band[:, :half].mean() == pytest.approx(band[:, half:].mean(), rel=0.05)


def test_detector_noise_is_reproducible_and_zero_safe():
    time = np.linspace(0.0, 1.0, 64)

    assert np.array_equal(detector_noise(time, 1e-12, rng=5), detector_noise(time, 1e-12, rng=5))
    assert np.array_equal(detector_noise(time, 0.0, rng=5), np.zeros(64))


def test_detector_noise_rejects_non_uniform_sampling():
    with pytest.raises(ValueError, match="uniformly"):
        detector_noise(np.array([0.0, 0.1, 0.3, 0.4]), 1e-12)


def test_simulated_trace_noise_matches_design_noise_floor():
    design = RotorDesign(noise_floor_m_s2=3e-12)
    trace = simulate_trace(design, duration_s=20.0, samples=4001, rng=0)  # fs = 200 Hz

    assert trace.design == design
    assert trace.noise_m_s2.std() == pytest.approx(3e-12 * np.sqrt(100.0), rel=0.05)


def test_simulate_trace_rejects_aliased_sampling():
    with pytest.raises(ValueError, match="Nyquist"):
        simulate_trace(duration_s=1.0, samples=4)


def test_matched_filter_expected_snr_matches_analytic_formula():
    # The default drive is AM-modulated (sin * cos), which spends half its power
    # in each sideband, so the optimal SNR is snr_per_second * sqrt(T / 2).
    trace = simulate_trace(duration_s=20.0, samples=2000, rng=0)
    result = matched_filter(trace)

    assert result.expected_snr == pytest.approx(
        trace.metrics.snr_per_second * np.sqrt(20.0 / 2), rel=0.01
    )
    assert result.integration_s == pytest.approx(20.0)


def test_matched_filter_monte_carlo_agrees_with_prediction():
    # Pick a noise floor that puts the expected significance near 8 sigma so
    # recovery is visible, then check the estimator's statistics over many
    # independent noise realizations.
    design = RotorDesign(noise_floor_m_s2=1.5e-21)
    results = [
        matched_filter(simulate_trace(design, duration_s=20.0, samples=1000, rng=seed))
        for seed in range(400)
    ]
    scales = np.array([r.amplitude_scale for r in results])
    significance = np.array([r.snr for r in results])
    expected = results[0].expected_snr

    assert 7.0 < expected < 9.0
    # Unbiased amplitude estimate (4-sigma band on the sample mean).
    assert abs(scales.mean() - 1.0) < 4 * (1 / expected) / np.sqrt(len(scales))
    # Estimator scatter matches the predicted 1/SNR.
    assert scales.std(ddof=1) == pytest.approx(1 / expected, rel=0.1)
    # Measured significance tracks the prediction.
    assert significance.mean() == pytest.approx(expected, abs=0.3)
    # The reported per-trace uncertainty is honest too.
    assert np.mean([r.amplitude_scale_sigma for r in results]) == pytest.approx(
        1 / expected, rel=0.05
    )


def test_matched_filter_time_to_five_sigma_is_consistent_with_metrics():
    trace = simulate_trace(duration_s=20.0, samples=2000, rng=0)
    result = matched_filter(trace)

    # AM drive needs twice the coherent-sinusoid integration time.
    assert result.seconds_to(5.0) == pytest.approx(
        2 * trace.metrics.five_sigma_seconds, rel=0.02
    )


def test_matched_filter_on_default_design_finds_nothing():
    result = matched_filter(simulate_trace(rng=0))

    assert result.expected_snr < 1e-6
    assert abs(result.snr) < 5.0


def test_matched_filter_rejects_empty_template():
    trace = simulate_trace(duration_s=1.0, samples=64, rng=0)

    with pytest.raises(ValueError, match="template"):
        matched_filter(trace, template=np.zeros(64))
