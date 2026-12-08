"""Dependency-free SVG charts for hello_os traces, sweeps, and feasibility.

The renderers emit standalone SVG documents using only the standard library
and NumPy, so they run anywhere the package imports -- including CI -- and the
output drops straight into notebooks, dashboards, and READMEs. Charts share a
small stylesheet with light and dark variants (``prefers-color-scheme``),
round-number ticks, and native ``<title>`` tooltips on data marks.
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from .core import SignalTrace
from .feasibility import AGE_OF_UNIVERSE_S, SECONDS_PER_YEAR, FeasibilityReport, format_duration
from .sweep import SweepResult

_FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

_STYLE = f"""
  .bg {{ fill: #ffffff; }}
  text {{ font-family: {_FONT}; fill: #191919; }}
  .title {{ font-size: 16px; font-weight: 600; }}
  .subtitle, .tick, .axis-title, .legend, .note, .landmark {{ fill: #666666; }}
  .subtitle {{ font-size: 12px; }}
  .tick {{ font-size: 11px; font-variant-numeric: tabular-nums; }}
  .axis-title {{ font-size: 12px; }}
  .legend, .landmark {{ font-size: 11px; }}
  .note {{ font-size: 11px; font-style: italic; }}
  .label {{ font-size: 12px; font-weight: 600; }}
  .grid {{ stroke: #e7e7e7; stroke-width: 1; fill: none; }}
  .axis {{ stroke: #c2c2c2; stroke-width: 1; fill: none; }}
  .rule {{ stroke: #9c9c9c; stroke-width: 1; fill: none; }}
  .emph {{ stroke: #666666; stroke-width: 1.5; fill: none; }}
  .wash {{ fill: #191919; fill-opacity: 0.05; }}
  .s1 {{ stroke: #257de0; }} .f1 {{ fill: #257de0; }}
  .s2 {{ stroke: #f47230; }} .f2 {{ fill: #f47230; }}
  .muted {{ stroke: #b8b8b8; }}
  .good {{ fill: #0aac23; }} .caution {{ fill: #fbb315; }} .unsafe {{ fill: #dc3c3d; }}
  .line {{ fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }}
  .thin {{ fill: none; stroke-width: 1; stroke-linejoin: round; }}
  .ring {{ stroke: #ffffff; stroke-width: 2; }}
  .hollow {{ fill: #ffffff; stroke-width: 2; }}
  @media (prefers-color-scheme: dark) {{
    .bg {{ fill: #191919; }}
    text {{ fill: #efefef; }}
    .subtitle, .tick, .axis-title, .legend, .note, .landmark {{ fill: #9c9c9c; }}
    .grid {{ stroke: #303030; }}
    .axis {{ stroke: #474747; }}
    .rule {{ stroke: #5c5c5c; }}
    .emph {{ stroke: #9c9c9c; }}
    .wash {{ fill: #efefef; fill-opacity: 0.06; }}
    .s1 {{ stroke: #338ced; }} .f1 {{ fill: #338ced; }}
    .s2 {{ stroke: #e76624; }} .f2 {{ fill: #e76624; }}
    .muted {{ stroke: #5a5a5a; }}
    .ring {{ stroke: #191919; }}
    .hollow {{ fill: #191919; }}
  }}
"""

_SAFETY_CLASS = {"GOOD": "good", "CAUTION": "caution", "UNSAFE": "unsafe"}
_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def render_trace_svg(
    trace: SignalTrace,
    width: int = 880,
    height: int = 340,
    title: str = "hello_os synthetic detector trace",
    signal_gain: float = 1.0,
) -> str:
    """Render a signal trace as a standalone SVG string.

    At realistic noise floors the frame-dragging signal is many orders of
    magnitude below the noise and plots as a flat line; the chart says so in a
    note. ``signal_gain`` magnifies the signal for display, and the legend
    reports the factor so the picture never misstates the physics.
    """

    if not isinstance(trace, SignalTrace):
        raise TypeError("trace must be a hello_os SignalTrace")
    if not math.isfinite(signal_gain) or signal_gain <= 0:
        raise ValueError("signal_gain must be a finite positive value")

    shown_signal = trace.signal_m_s2 * signal_gain
    exponent = _engineering_exponent(np.concatenate([trace.trace_m_s2, shown_signal]))
    scale = 10.0**exponent
    unit = f"m/s²" if exponent == 0 else f"10{str(exponent).translate(_SUPERSCRIPT)} m/s²"

    frame = _PlotFrame(
        width,
        height,
        _LinearScale(*_padded_domain(trace.time_s), nice=False),
        _LinearScale(*_padded_domain(np.concatenate([trace.trace_m_s2, shown_signal]) / scale)),
    )
    body = frame.axes(title=title, x_label="time (s)", y_label=f"acceleration ({unit})")
    body.append(frame.polyline(trace.time_s, trace.trace_m_s2 / scale, "thin muted"))
    body.append(frame.polyline(trace.time_s, shown_signal / scale, "line s1"))
    signal_label = "signal" if signal_gain == 1 else f"signal x {signal_gain:.3g} (magnified)"
    body.append(frame.legend([(signal_label, "s1"), ("signal + noise", "muted")]))

    noise_std = float(np.std(trace.trace_m_s2))
    peak = float(np.max(np.abs(shown_signal)))
    if noise_std > 0 and peak < 0.01 * noise_std:
        ratio = noise_std / peak if peak > 0 else math.inf
        body.append(
            frame.note(
                f"The signal is {_ratio_text(ratio)} below the noise: it is the flat line at zero."
            )
        )
    return frame.document(body, description=title)


def render_sweep_svg(
    sweep: SweepResult,
    width: int = 880,
    height: int = 340,
    title: str = "",
) -> str:
    """Render a parameter sweep as a standalone SVG string.

    Markers are filled by safety rating (GOOD / CAUTION / UNSAFE, labeled in
    the legend), so unsafe regions of the sweep are visible at a glance.
    """

    if not isinstance(sweep, SweepResult):
        raise TypeError("sweep must be a hello_os SweepResult")
    exponent = _engineering_exponent(sweep.snr_per_second)
    scale = 10.0**exponent
    suffix = "" if exponent == 0 else f" (x10{str(exponent).translate(_SUPERSCRIPT)})"

    frame = _PlotFrame(
        width,
        height,
        _LinearScale(*_padded_domain(sweep.values), nice=False),
        _LinearScale(*_padded_domain(sweep.snr_per_second / scale)),
    )
    body = frame.axes(
        title=title or f"hello_os sweep: {sweep.parameter}",
        x_label=sweep.parameter,
        y_label=f"SNR per root-second{suffix}",
    )
    body.append(frame.polyline(sweep.values, sweep.snr_per_second / scale, "line s1"))
    for value, snr, label in zip(sweep.values, sweep.snr_per_second, sweep.safety_labels):
        body.append(
            frame.marker(
                value,
                snr / scale,
                _SAFETY_CLASS.get(label, "f1"),
                tooltip=f"{sweep.parameter} = {value:.4g}: SNR {snr:.3g}/rt(s), {label}",
            )
        )
    body.append(
        frame.legend(
            [("GOOD", "good"), ("CAUTION", "caution"), ("UNSAFE", "unsafe")], swatch="dot"
        )
    )
    return frame.document(body, description=title or f"Sweep of {sweep.parameter}")


def render_feasibility_svg(
    report: FeasibilityReport,
    comparisons: Sequence[Tuple[str, float]] = (),
    width: int = 880,
    height: int = 500,
    title: str = "How long until a 5-sigma detection?",
) -> str:
    """Chart time-to-detection against detector noise floor, on log-log axes.

    Each rotor array is a straight line (time scales as noise floor squared).
    Vertical rules mark real instruments' best-band noise, horizontal rules
    mark time landmarks up to the age of the universe, and the shaded band is
    "longer than the universe has existed". ``comparisons`` adds more arrays
    as ``(label, acceleration_peak_m_s2)`` pairs, e.g. the optimizer's best
    safe design.
    """

    if not isinstance(report, FeasibilityReport):
        raise TypeError("report must be a hello_os FeasibilityReport")
    sigma = report.target_sigma
    design_peak = report.metrics.acceleration_peak_m_s2
    lines = [("this design", design_peak, "s1")]
    for index, (label, peak) in enumerate(comparisons):
        if not math.isfinite(peak) or peak <= 0:
            raise ValueError("comparison acceleration peaks must be finite and positive")
        lines.append((str(label), float(peak), "s2" if index == 0 else "muted"))

    def seconds_at(asd: float, peak: float) -> float:
        return (sigma * asd / peak) ** 2

    detector_asds = [d.asd_m_s2 for d in report.detector_outlook]
    year_asd = design_peak * math.sqrt(SECONDS_PER_YEAR) / sigma
    x_values = detector_asds + [report.design.noise_floor_m_s2, year_asd]
    x_low = 10.0 ** math.floor(math.log10(min(x_values)) - 1)
    x_high = 10.0 ** math.ceil(math.log10(max(x_values)) + 0.3)
    times = [seconds_at(x, peak) for x in (x_low, x_high) for _, peak, _ in lines]
    y_low = 10.0 ** math.floor(math.log10(min(times + [1.0])))
    y_high = 10.0 ** math.ceil(math.log10(max(times + [AGE_OF_UNIVERSE_S * 100])))

    frame = _PlotFrame(
        width,
        height,
        _LogScale(x_low, x_high),
        _LogScale(y_low, y_high),
        margins=(128.0, 28.0, 104.0, 56.0),
    )
    body = [frame.background()]
    body.append(frame.text(frame.plot_left, 26, title, "title", anchor="start"))
    body.append(
        frame.text(
            frame.plot_left,
            44,
            "Each line is a rotor array; time to detect grows with the noise floor squared. "
            "Dots: real instruments' best-band noise.",
            "subtitle",
            anchor="start",
        )
    )

    # Region longer than the age of the universe.
    age_y = frame.y(AGE_OF_UNIVERSE_S)
    body.append(
        f'<rect class="wash" x="{frame.plot_left:.2f}" y="{frame.plot_top:.2f}" '
        f'width="{frame.plot_width:.2f}" height="{max(age_y - frame.plot_top, 0):.2f}"/>'
    )
    body.append(
        frame.text(
            frame.plot_left + 8,
            frame.plot_top + 16,
            "longer than the universe has existed",
            "note",
            anchor="start",
        )
    )

    # Vertical decade gridlines on x.
    for tick in frame.x_scale.ticks():
        px = frame.x(tick)
        body.append(_line(px, frame.plot_top, px, frame.plot_bottom, "grid"))
        body.append(
            frame.text(px, frame.plot_bottom + 18, _power_of_ten(tick), "tick", anchor="middle")
        )

    # Horizontal time landmarks on y.
    last_label_y = math.inf
    for seconds, label in _time_landmarks():
        if not y_low <= seconds <= y_high:
            continue
        py = frame.y(seconds)
        is_age = seconds == AGE_OF_UNIVERSE_S
        body.append(_line(frame.plot_left, py, frame.plot_right, py, "emph" if is_age else "grid"))
        if last_label_y - py >= 13 or is_age:
            body.append(frame.text(frame.plot_left - 8, py + 4, label, "tick", anchor="end"))
            last_label_y = py

    body.append(
        f'<rect class="axis" x="{frame.plot_left:.2f}" y="{frame.plot_top:.2f}" '
        f'width="{frame.plot_width:.2f}" height="{frame.plot_height:.2f}"/>'
    )

    # Reference instruments: a rule and a name above the plot.
    for outlook in report.detector_outlook:
        px = frame.x(outlook.asd_m_s2)
        body.append(_line(px, frame.plot_top, px, frame.plot_bottom, "rule"))
        body.append(
            frame.text(px, frame.plot_top - 8, outlook.short_name or outlook.name, "landmark", anchor="middle")
        )

    # Array lines.
    for label, peak, css in lines:
        xs = np.array([x_low, x_high])
        ys = np.array([seconds_at(x, peak) for x in xs])
        body.append(frame.polyline(xs, ys, f"line {css}"))

    # Instrument crossings for each array (tooltips carry the numbers).
    for label, peak, css in lines:
        fill = css.replace("s", "f") if css in ("s1", "s2") else "f1"
        for outlook in report.detector_outlook:
            seconds = seconds_at(outlook.asd_m_s2, peak)
            body.append(
                frame.marker(
                    outlook.asd_m_s2,
                    seconds,
                    fill,
                    tooltip=f"{label} with {outlook.name}: {format_duration(seconds)}",
                )
            )

    def line_y(px: float, peak: float) -> float:
        """Pixel y of an array line at pixel x (straight in log-log space)."""

        fraction = (px - frame.plot_left) / frame.plot_width
        asd = 10.0 ** (math.log10(x_low) + fraction * (math.log10(x_high) - math.log10(x_low)))
        return frame.y(seconds_at(asd, peak))

    # Where this design would need to be for 5-sigma within a year. Lines rise
    # to the right, so a label above a line is constrained at its right end.
    yx, yy = frame.x(year_asd), frame.y(SECONDS_PER_YEAR)
    body.append(
        f'<circle class="hollow s1" cx="{yx:.2f}" cy="{yy:.2f}" r="5">'
        f"<title>{sigma:g}-sigma within a year needs {year_asd:.2g} m/s^2/rtHz</title></circle>"
    )
    year_text = f"{sigma:g}σ in a year needs {_scientific(year_asd)}"
    text_left = max(frame.plot_left + 10, yx - _text_width(year_text) / 2)
    text_right = min(text_left + _text_width(year_text), frame.plot_right)
    baseline = min(line_y(text_right, design_peak), yy) - 10
    if yy - baseline > 24:
        # Leader straight up from the marker: above a rising line is always clear.
        body.append(_line(yx, yy - 7, yx, baseline + 5, "rule"))
    body.append(frame.text(text_left, baseline, year_text, "label", anchor="start"))

    # The design as specified.
    dx = frame.x(report.design.noise_floor_m_s2)
    dy = frame.y(report.seconds_to_target) if report.seconds_to_target else None
    if dy is not None and frame.plot_top <= dy <= frame.plot_bottom:
        body.append(
            f'<circle class="f1 ring" cx="{dx:.2f}" cy="{dy:.2f}" r="6">'
            f"<title>this design: {format_duration(report.seconds_to_target)}</title></circle>"
        )
        body.append(
            frame.text(
                dx - 12,
                dy - 10,
                f"this design: {format_duration(report.seconds_to_target)}",
                "label",
                anchor="end",
            )
        )

    # Direct labels under the right end of comparison lines (orange needs a
    # label beside it: it sits below 3:1 contrast on the light surface). Under
    # a rising line the binding point is the label's left end.
    for label, peak, css in lines[1:]:
        right = frame.plot_right - 8
        left = right - _text_width(label)
        baseline = min(line_y(left, peak) + 18, frame.plot_bottom - 8)
        body.append(frame.text(right, baseline, label, "label", anchor="end"))

    body.append(frame.legend([(label, css) for label, _, css in lines], y=66))
    body.append(
        frame.text(
            (frame.plot_left + frame.plot_right) / 2,
            frame.plot_bottom + 36,
            "detector noise floor (m/s²/√Hz)  ← quieter",
            "axis-title",
            anchor="middle",
        )
    )
    return frame.document(body, description=report.verdict)


def save_svg(svg: str, path: Union[str, Path]) -> Path:
    """Write an SVG string to disk and return the resolved path."""

    if not isinstance(svg, str) or not svg.lstrip().startswith("<svg"):
        raise ValueError("svg must be a rendered SVG string")
    target = Path(path)
    target.write_text(svg, encoding="utf-8")
    return target


# --- scales and frame --------------------------------------------------------


class _LinearScale:
    def __init__(self, low: float, high: float, nice: bool = True, target_ticks: int = 5) -> None:
        self.step = _nice_step(high - low, target_ticks)
        if nice:
            low = math.floor(low / self.step + 1e-9) * self.step
            high = math.ceil(high / self.step - 1e-9) * self.step
        self.low, self.high = low, high

    def fraction(self, value: float) -> float:
        return (value - self.low) / (self.high - self.low)

    def ticks(self) -> List[float]:
        start = math.ceil(self.low / self.step - 1e-9) * self.step
        count = int(math.floor((self.high - start) / self.step + 1e-9)) + 1
        return [_clean(start + i * self.step) for i in range(count)]

    def label(self, value: float) -> str:
        return f"{value:,.10g}" if abs(value) < 1e4 else f"{value:,.0f}"


class _LogScale:
    def __init__(self, low: float, high: float) -> None:
        if low <= 0 or high <= low:
            raise ValueError("log scale needs 0 < low < high")
        self.low, self.high = low, high
        self._log_low, self._log_high = math.log10(low), math.log10(high)

    def fraction(self, value: float) -> float:
        return (math.log10(value) - self._log_low) / (self._log_high - self._log_low)

    def ticks(self) -> List[float]:
        first = math.ceil(self._log_low - 1e-9)
        last = math.floor(self._log_high + 1e-9)
        span = last - first
        stride = 1 if span <= 8 else 2 if span <= 16 else 3
        return [10.0**e for e in range(first, last + 1) if (e - first) % stride == 0]

    def label(self, value: float) -> str:
        return _power_of_ten(value)


class _PlotFrame:
    """Maps data coordinates onto an SVG pixel frame and emits primitives."""

    def __init__(
        self,
        width: int,
        height: int,
        x_scale: Union[_LinearScale, _LogScale],
        y_scale: Union[_LinearScale, _LogScale],
        margins: Tuple[float, float, float, float] = (78.0, 24.0, 52.0, 52.0),
    ) -> None:
        if width < 240 or height < 160:
            raise ValueError("width must be >= 240 and height >= 160")
        left, right, top, bottom = margins
        self.width = float(width)
        self.height = float(height)
        self.x_scale = x_scale
        self.y_scale = y_scale
        self.plot_left = left
        self.plot_right = self.width - right
        self.plot_top = top
        self.plot_bottom = self.height - bottom
        self.plot_width = self.plot_right - self.plot_left
        self.plot_height = self.plot_bottom - self.plot_top

    def x(self, value: float) -> float:
        return self.plot_left + self.x_scale.fraction(value) * self.plot_width

    def y(self, value: float) -> float:
        return self.plot_bottom - self.y_scale.fraction(value) * self.plot_height

    def background(self) -> str:
        return f'<rect class="bg" x="0" y="0" width="{self.width:g}" height="{self.height:g}"/>'

    def text(self, x: float, y: float, content: str, css: str, anchor: str = "start") -> str:
        return (
            f'<text class="{css}" x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}">'
            f"{escape(content)}</text>"
        )

    def axes(self, title: str, x_label: str, y_label: str) -> List[str]:
        parts = [
            self.background(),
            self.text(self.width / 2, 26, title, "title", anchor="middle"),
        ]
        for tick in self.x_scale.ticks():
            px = self.x(tick)
            parts.append(_line(px, self.plot_top, px, self.plot_bottom, "grid"))
            parts.append(
                self.text(px, self.plot_bottom + 18, self.x_scale.label(tick), "tick", anchor="middle")
            )
        for tick in self.y_scale.ticks():
            py = self.y(tick)
            parts.append(_line(self.plot_left, py, self.plot_right, py, "grid"))
            parts.append(
                self.text(self.plot_left - 8, py + 4, self.y_scale.label(tick), "tick", anchor="end")
            )
        parts.append(
            f'<rect class="axis" x="{self.plot_left:g}" y="{self.plot_top:g}" '
            f'width="{self.plot_width:g}" height="{self.plot_height:g}"/>'
        )
        parts.append(
            self.text(
                (self.plot_left + self.plot_right) / 2, self.height - 12, x_label, "axis-title", "middle"
            )
        )
        mid = (self.plot_top + self.plot_bottom) / 2
        parts.append(
            f'<text class="axis-title" x="18" y="{mid:g}" text-anchor="middle" '
            f'transform="rotate(-90 18 {mid:g})">{escape(y_label)}</text>'
        )
        return parts

    def polyline(self, xs: np.ndarray, ys: np.ndarray, css: str) -> str:
        points = " ".join(
            f"{self.x(float(px)):.2f},{self.y(float(py)):.2f}" for px, py in zip(xs, ys)
        )
        return f'<polyline class="{css}" points="{points}"/>'

    def marker(self, x_value: float, y_value: float, css: str, tooltip: str = "") -> str:
        title = f"<title>{escape(tooltip)}</title>" if tooltip else ""
        return (
            f'<circle class="{css} ring" cx="{self.x(float(x_value)):.2f}" '
            f'cy="{self.y(float(y_value)):.2f}" r="4.5">{title}</circle>'
        )

    def legend(
        self,
        entries: Sequence[Tuple[str, str]],
        y: Optional[float] = None,
        swatch: str = "line",
    ) -> str:
        """A single row of keyed labels; keys are short lines or squares (never circles)."""

        parts = []
        cursor = self.plot_left
        baseline = self.plot_top - 12 if y is None else y
        for label, css in entries:
            if swatch == "line":
                parts.append(_line(cursor, baseline - 4, cursor + 18, baseline - 4, f"line {css}"))
                offset = 24
            else:
                parts.append(
                    f'<rect class="{css}" x="{cursor:.2f}" y="{baseline - 9:.2f}" '
                    f'width="10" height="10" rx="2"/>'
                )
                offset = 15
            parts.append(self.text(cursor + offset, baseline, label, "legend"))
            cursor += offset + 7.0 * len(label) + 18
        return "".join(parts)

    def note(self, content: str) -> str:
        return self.text(self.plot_right - 8, self.plot_bottom - 10, content, "note", anchor="end")

    def document(self, body: Sequence[str], description: str = "") -> str:
        content = "\n  ".join(body)
        desc = f"<desc>{escape(description)}</desc>\n  " if description else ""
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width:g}" '
            f'height="{self.height:g}" viewBox="0 0 {self.width:g} {self.height:g}" '
            f'role="img">\n  {desc}<style>{_STYLE}</style>\n  {content}\n</svg>\n'
        )


# --- helpers ----------------------------------------------------------------


def _time_landmarks() -> List[Tuple[float, str]]:
    landmarks = [
        (1.0, "1 second"),
        (3_600.0, "1 hour"),
        (SECONDS_PER_YEAR, "1 year"),
        (1e3 * SECONDS_PER_YEAR, "1,000 years"),
        (1e6 * SECONDS_PER_YEAR, "1 million years"),
        (AGE_OF_UNIVERSE_S, "age of the universe"),
    ]
    for exponent in range(15, 61, 5):
        landmarks.append(
            (10.0**exponent * SECONDS_PER_YEAR, f"10{str(exponent).translate(_SUPERSCRIPT)} years")
        )
    landmarks.insert(0, (1e-3, "1 millisecond"))
    return landmarks


def _text_width(text: str, size: float = 12.0) -> float:
    """Rough rendered width of a semibold label, for collision-free placement."""

    return 0.58 * size * len(text)


def _line(x1: float, y1: float, x2: float, y2: float, css: str) -> str:
    return f'<line class="{css}" x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}"/>'


def _power_of_ten(value: float) -> str:
    exponent = int(round(math.log10(value)))
    return f"10{str(exponent).translate(_SUPERSCRIPT)}"


def _scientific(value: float) -> str:
    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = value / 10.0**exponent
    return f"{mantissa:.2g}×10{str(exponent).translate(_SUPERSCRIPT)}"


def _ratio_text(ratio: float) -> str:
    if not math.isfinite(ratio):
        return "infinitely far"
    exponent = int(math.floor(math.log10(ratio)))
    return f"about 10{str(exponent).translate(_SUPERSCRIPT)} times"


def _engineering_exponent(values: np.ndarray) -> int:
    """Power of ten (a multiple of 3) that brings the data's magnitude near 1-1000."""

    peak = float(np.max(np.abs(values))) if np.size(values) else 0.0
    if peak == 0 or not math.isfinite(peak) or 1e-2 <= peak < 1e4:
        return 0
    return int(math.floor(math.log10(peak) / 3) * 3)


def _nice_step(span: float, target_ticks: int) -> float:
    if span <= 0 or not math.isfinite(span):
        return 1.0
    raw = span / max(target_ticks - 1, 1)
    magnitude = 10.0 ** math.floor(math.log10(raw))
    for multiple in (1.0, 2.0, 2.5, 5.0, 10.0):
        if multiple * magnitude >= raw * (1 - 1e-9):
            return multiple * magnitude
    return 10.0 * magnitude


def _clean(value: float) -> float:
    """Strip floating-point fuzz from tick values (0.30000000000000004 -> 0.3)."""

    return 0.0 if abs(value) < 1e-12 else float(f"{value:.12g}")


def _padded_domain(values: np.ndarray) -> Tuple[float, float]:
    """Return a (low, high) domain, padded so flat data still has extent."""

    arr = np.asarray(values, dtype=float)
    low = float(arr.min())
    high = float(arr.max())
    if low == high:
        pad = max(abs(low), 1.0) * 0.5
        return low - pad, high + pad
    return low, high
