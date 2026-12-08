"""Matched-filter recovery of the frame-dragging signal from a detector trace.

The explainer's detector scene says the signal is "recovered from noise".
This module makes that literal: it fits the known modulation template to a
trace by least squares, reports the recovered amplitude with its uncertainty,
and compares the measured significance with the significance the noise floor
predicts. Monte-Carlo tests use it to prove that the simulation and the
analytic SNR formula agree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .core import ArrayLike, SignalTrace, uniform_sample_rate


@dataclass(frozen=True)
class DetectionResult:
    """Outcome of fitting a known signal template to a detector trace.

    ``amplitude_scale`` is the fitted multiple of the template (1.0 means the
    injected signal was recovered exactly). ``snr`` is the measured
    significance ``amplitude_scale / amplitude_scale_sigma``; ``expected_snr``
    is what an ideal matched filter should average given the noise floor.
    """

    amplitude_scale: float
    amplitude_scale_sigma: float
    amplitude_m_s2: float
    amplitude_sigma_m_s2: float
    snr: float
    expected_snr: float
    integration_s: float
    noise_sigma_per_sample_m_s2: float
    noise_source: str

    def seconds_to(self, target_sigma: float = 5.0) -> Optional[float]:
        """Integration time for the expected significance to reach ``target_sigma``.

        Matched-filter SNR grows as ``sqrt(T)`` in white noise, so the answer
        scales as ``T * (target / expected) ** 2``. Returns ``None`` when the
        expected SNR is zero.
        """

        if not math.isfinite(target_sigma) or target_sigma <= 0:
            raise ValueError("target_sigma must be a finite positive value")
        if self.expected_snr <= 0:
            return None
        return self.integration_s * (target_sigma / self.expected_snr) ** 2

    def as_dict(self) -> dict:
        return {
            "amplitude_scale": self.amplitude_scale,
            "amplitude_scale_sigma": self.amplitude_scale_sigma,
            "amplitude_m_s2": self.amplitude_m_s2,
            "amplitude_sigma_m_s2": self.amplitude_sigma_m_s2,
            "snr": self.snr,
            "expected_snr": self.expected_snr,
            "integration_s": self.integration_s,
            "noise_sigma_per_sample_m_s2": self.noise_sigma_per_sample_m_s2,
            "noise_source": self.noise_source,
            "five_sigma_seconds": self.seconds_to(5.0),
        }


def matched_filter(
    trace: SignalTrace,
    template: Optional[ArrayLike] = None,
    noise_asd_m_s2: Optional[float] = None,
) -> DetectionResult:
    """Recover the signal amplitude in ``trace`` with a least-squares matched filter.

    ``template`` defaults to the trace's own noiseless signal, which is what an
    experiment that controls the modulation knows in advance. The expected SNR
    uses ``noise_asd_m_s2`` if given, else the noise floor of the design that
    produced the trace, else the noise measured from the fit residuals.
    """

    if not isinstance(trace, SignalTrace):
        raise TypeError("trace must be a hello_os SignalTrace")
    data = np.asarray(trace.trace_m_s2, dtype=float)
    shape = np.asarray(trace.signal_m_s2 if template is None else template, dtype=float)
    if shape.shape != data.shape:
        raise ValueError("template must have the same shape as the trace")
    if not np.all(np.isfinite(shape)):
        raise ValueError("template must contain only finite values")

    power = float(np.dot(shape, shape))
    if power == 0.0:
        raise ValueError("template has no power to match against")
    n = len(data)
    if n < 3:
        raise ValueError("trace needs at least three samples")

    scale = float(np.dot(data, shape) / power)
    residual = data - scale * shape
    measured_sigma = float(np.sqrt(np.dot(residual, residual) / (n - 1)))
    template_norm = math.sqrt(power)
    scale_sigma = measured_sigma / template_norm

    sample_rate = uniform_sample_rate(trace.time_s)
    asd = noise_asd_m_s2
    source = "argument"
    if asd is None and trace.design is not None:
        asd = trace.design.noise_floor_m_s2
        source = "design"
    if asd is None:
        known_sigma = measured_sigma
        source = "measured"
    else:
        if not math.isfinite(asd) or asd <= 0:
            raise ValueError("noise_asd_m_s2 must be a finite positive value")
        known_sigma = asd * math.sqrt(sample_rate / 2)

    peak = float(np.max(np.abs(shape)))
    return DetectionResult(
        amplitude_scale=scale,
        amplitude_scale_sigma=scale_sigma,
        amplitude_m_s2=scale * peak,
        amplitude_sigma_m_s2=scale_sigma * peak,
        snr=scale / scale_sigma if scale_sigma > 0 else math.inf,
        expected_snr=template_norm / known_sigma if known_sigma > 0 else math.inf,
        integration_s=float(trace.time_s[-1] - trace.time_s[0]),
        noise_sigma_per_sample_m_s2=measured_sigma,
        noise_source=source,
    )
