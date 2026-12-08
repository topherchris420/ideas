"""Tests for the interactive explorer page and its JavaScript model port.

The explorer carries a JavaScript copy of the model. These tests run that copy
under Node.js and require it to agree with the Python implementation, number
for number and string for string, so the page can never drift from the
package. They skip cleanly where Node.js is not installed.
"""

import json
import shutil
import subprocess
from dataclasses import asdict

import numpy as np
import pytest

from hello_os import (
    MATERIALS,
    RotorDesign,
    array_geometry_factor,
    assess_feasibility,
    estimate_rotor_metrics,
    format_duration,
    optimize_rotor,
    render_explorer_html,
)
from hello_os.cli import main
from hello_os.explorer import model_javascript

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def _run_js(body: str):
    source = model_javascript() + "\n" + body
    completed = subprocess.run(
        [NODE, "-"], input=source, capture_output=True, text=True, check=True, timeout=60
    )
    return json.loads(completed.stdout)


def _random_designs(count: int, seed: int):
    rng = np.random.default_rng(seed)
    names = list(MATERIALS)
    return [
        RotorDesign(
            mass_kg=float(10 ** rng.uniform(0, 3.3)),
            radius_m=float(rng.uniform(0.05, 2.0)),
            rpm=float(rng.uniform(500, 80000)),
            shape_factor=float(rng.uniform(0.3, 1.0)),
            rotor_count=int(rng.integers(1, 129)),
            array_radius_m=float(rng.uniform(0.1, 40.0)),
            detector_distance_m=float(rng.uniform(0.2, 10.0)),
            test_velocity_m_s=float(rng.uniform(0.1, 10.0)),
            noise_floor_m_s2=float(10 ** rng.uniform(-21, -3)),
            material_name=names[int(rng.integers(len(names)))],
        )
        for _ in range(count)
    ]


# --- page structure ----------------------------------------------------------


def test_page_is_self_contained_html():
    html = render_explorer_html()

    assert html.startswith("<!DOCTYPE html>")
    assert "<title>Rotor detectability explorer</title>" in html
    assert 'name="claude:search"' in html
    assert "<script src=" not in html
    assert "/*__" not in html  # every placeholder was filled


def test_page_starts_from_the_requested_design():
    html = render_explorer_html(RotorDesign(rpm=12345.0, material_name="Beryllium"))

    assert '"rpm": 12345.0' in html
    assert '"material_name": "Beryllium"' in html


def test_page_rejects_non_designs():
    with pytest.raises(TypeError):
        render_explorer_html({"rpm": 1})


def test_cli_writes_explorer(tmp_path, capsys):
    target = tmp_path / "explorer.html"
    assert main(["--explorer", str(target), "--rpm", "15000"]) == 0

    assert "wrote" in capsys.readouterr().out
    html = target.read_text(encoding="utf-8")
    assert '"rpm": 15000.0' in html


# --- JavaScript / Python parity ---------------------------------------------


@needs_node
def test_js_number_formatting_matches_python():
    values = [0.0, 1.0, 0.7, 0.25, 999.7, 1677.0, 0.000123, 1.2e-7, 52.5, 4e15, -3.25, 12345.678]
    precisions = [2, 3, 4, 6]
    js = _run_js(
        f"const vs = {json.dumps(values)}, ps = {json.dumps(precisions)};"
        "console.log(JSON.stringify(vs.map(v => ps.map(p => HELLO.gN(v, p)))));"
    )

    assert js == [[format(v, f".{p}g") for p in precisions] for v in values]


@needs_node
def test_js_durations_match_python():
    seconds = [float(s) for s in np.logspace(-3, 40, 431)] + [119.99, 7199.0, 172799.0, 31557599.0]
    js = _run_js(
        f"console.log(JSON.stringify({json.dumps(seconds)}.map(HELLO.formatDuration)));"
    )

    assert js == [format_duration(s) for s in seconds]


@needs_node
def test_js_metrics_feasibility_and_warnings_match_python():
    designs = _random_designs(300, seed=11)
    js = _run_js(
        f"const ds = {json.dumps([asdict(d) for d in designs])};"
        "console.log(JSON.stringify(ds.map(d => HELLO.feasibility(d))));"
    )

    for design, out in zip(designs, js):
        metrics = estimate_rotor_metrics(design)
        report = assess_feasibility(design)
        m = out["metrics"]
        assert m["stress"] == pytest.approx(metrics.stress_ratio, rel=1e-12)
        assert m["snr"] == pytest.approx(metrics.snr_per_second, rel=1e-12)
        assert m["peak"] == pytest.approx(metrics.acceleration_peak_m_s2, rel=1e-12)
        assert m["tip"] == pytest.approx(metrics.tip_speed_m_s, rel=1e-12)
        assert m["label"] == metrics.safety_label
        assert out["seconds"] == pytest.approx(report.seconds_to_target, rel=1e-12)
        assert out["safeRpm"] == pytest.approx(report.safe_limit_rpm, rel=1e-12)
        assert out["geometry"] == pytest.approx(array_geometry_factor(design), rel=1e-9, abs=1e-15)
        for label, asd in report.required_noise_floor.items():
            assert out["required"][label] == pytest.approx(asd, rel=1e-12)
        for js_outlook, py_outlook in zip(out["outlook"], report.detector_outlook):
            assert js_outlook["seconds"] == pytest.approx(py_outlook.seconds_to_target, rel=1e-12)
        assert out["warnings"] == list(report.warnings)
        assert out["verdict"] == report.verdict


@needs_node
@pytest.mark.parametrize("fit_on_ring", [False, True])
def test_js_optimizer_matches_python(fit_on_ring):
    cases = [(name, radius) for name in MATERIALS for radius in (0.8, 2.5, 9.0, 40.0)]
    bases = [asdict(RotorDesign(array_radius_m=radius)) for _, radius in cases]
    js = _run_js(
        f"const cases = {json.dumps(cases)}, bases = {json.dumps(bases)};"
        f"console.log(JSON.stringify(cases.map((c, i) => HELLO.optimize(c[0], 0.82, bases[i], {json.dumps(fit_on_ring)}))));"
    )

    for (name, radius), out in zip(cases, js):
        try:
            expected = optimize_rotor(
                material_name=name,
                base_design=RotorDesign(array_radius_m=radius),
                fit_on_ring=fit_on_ring,
            ).design
        except RuntimeError:
            assert out is None
            continue
        assert out["rotor_count"] == expected.rotor_count
        for field in ("mass_kg", "radius_m", "rpm", "shape_factor", "array_radius_m"):
            assert out[field] == pytest.approx(getattr(expected, field), rel=1e-9)


# --- the page actually runs in a browser ---------------------------------------


def _playwright_available() -> bool:
    if NODE is None:
        return False
    probe = subprocess.run([NODE, "-e", "require('playwright')"], capture_output=True)
    return probe.returncode == 0


@pytest.mark.skipif(not _playwright_available(), reason="Node.js Playwright is not installed")
def test_page_renders_and_reacts_without_script_errors(tmp_path):
    page_path = tmp_path / "explorer.html"
    page_path.write_text(render_explorer_html(), encoding="utf-8")
    script = f"""
const {{ chromium }} = require('playwright');
(async () => {{
  const browser = await chromium.launch();
  const out = {{}};
  for (const width of [1280, 390]) {{
    const page = await browser.newPage({{ viewport: {{ width, height: 900 }} }});
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    page.on('console', m => {{ if (m.type() === 'error' && !/fonts/.test(m.text())) errors.push(m.text()); }});
    await page.goto('file://{page_path.as_posix()}');
    const before = await page.textContent('#hero');
    await page.click('[data-preset=lab]');
    const after = await page.textContent('#hero');
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    const circles = await page.$$eval('#chart circle', els => els.length);
    out[width] = {{ errors, before, after, overflow, circles }};
    await page.close();
  }}
  await browser.close();
  console.log(JSON.stringify(out));
}})();
"""
    completed = subprocess.run(
        [NODE, "-"], input=script, capture_output=True, text=True, check=True, timeout=120
    )
    results = json.loads(completed.stdout)

    for width, result in results.items():
        assert result["errors"] == [], width
        assert result["before"] == "52.5 billion years"
        assert result["after"] != result["before"]
        assert result["overflow"] <= 0, f"horizontal overflow at {width}px"
        assert result["circles"] > 10  # starfield and instrument crossings drew
