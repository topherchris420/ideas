"""Tests for the hello_os command-line interface."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hello_os import MATERIALS
from hello_os.cli import main


def _json(capsys, argv):
    exit_code = main(argv)
    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    return json.loads(captured.out)


def test_default_json_includes_verdict_warnings_and_detection(capsys):
    payload = _json(capsys, ["--json", "--samples", "200", "--duration", "4"])

    assert "Would burst" in payload["verdict"]
    assert payload["duration"] == "52.5 billion years"
    assert any("burst" in w for w in payload["warnings"])
    assert payload["detection"]["noise_source"] == "design"
    assert payload["detection"]["expected_snr"] < 1e-6


def test_default_text_output_humanizes_durations(capsys):
    assert main(["--samples", "200", "--duration", "4"]) == 0
    out = capsys.readouterr().out

    assert "52.5 billion years" in out
    assert "Verdict" in out
    assert "Matched filter" in out


def test_feasibility_text_report(capsys):
    assert main(["--feasibility"]) == 0
    out = capsys.readouterr().out

    for heading in ("Verdict", "Safety", "Noise floor needed", "Real instruments", "Best safe design"):
        assert heading in out
    assert "LISA Pathfinder" in out
    assert "age of the universe" in out


def test_feasibility_json_report(capsys):
    payload = _json(capsys, ["--feasibility", "--json", "--target-sigma", "3"])

    assert payload["target_sigma"] == 3.0
    assert set(payload["required_noise_floor_m_s2"]) == {"1 hour", "1 day", "1 year"}
    assert payload["best_safe_design"]["design"]["rotor_count"] == 64
    assert payload["best_safe_design"]["duration"].endswith("years")


def test_noise_floor_flag_reaches_the_design(capsys):
    payload = _json(capsys, ["--feasibility", "--json", "--rpm", "12000", "--noise-floor", "1e-20"])

    assert payload["design"]["noise_floor_m_s2"] == 1e-20
    assert payload["verdict"].startswith("Detectable")


def test_optimize_uses_design_flags_and_exact_method(capsys):
    payload = _json(capsys, ["--optimize", "--json", "--distance", "0.8"])

    assert payload["method"] == "exact"
    assert payload["design"]["detector_distance_m"] == 0.8
    assert "verdict" in payload and "warnings" in payload


def test_optimize_grid_method_and_ring_fit(capsys):
    grid = _json(capsys, ["--optimize", "--json", "--optimizer-method", "grid", "--optimizer-samples", "3"])
    fitted = _json(capsys, ["--optimize", "--json", "--fit-on-ring"])

    assert grid["method"] == "grid"
    assert grid["candidates_evaluated"] > 1
    assert not any("overlap" in w for w in fitted["warnings"])


def test_list_materials_json_includes_safe_tip_speed(capsys):
    payload = _json(capsys, ["--list-materials", "--json"])

    assert [m["name"] for m in payload] == list(MATERIALS)
    assert all(m["safe_tip_speed_m_s"] > 0 for m in payload)


def test_list_materials_text_is_a_table(capsys):
    assert main(["--list-materials"]) == 0
    out = capsys.readouterr().out

    assert "safe tip speed" in out
    assert "Silicon Nitride" in out


def test_invalid_value_exits_cleanly_without_traceback(capsys):
    assert main(["--rpm", "-5"]) == 2
    err = capsys.readouterr().err

    assert "rpm must be" in err
    assert "Traceback" not in err


def test_infeasible_optimization_exits_cleanly(capsys):
    assert main(["--optimize", "--material", "Beryllium", "--max-stress", "0.0001"]) == 2
    assert "stress constraint" in capsys.readouterr().err


def test_modes_are_mutually_exclusive():
    with pytest.raises(SystemExit) as excinfo:
        main(["--optimize", "--sensitivity"])
    assert excinfo.value.code == 2


def test_output_is_ascii_for_legacy_consoles():
    # Windows consoles redirected to files often use cp1252, which cannot
    # encode Greek letters; keep every CLI mode's output plain ASCII.
    for argv in (["--feasibility"], ["--optimize"], ["--samples", "100", "--duration", "2"]):
        completed = subprocess.run(
            [sys.executable, "-m", "hello_os", *argv],
            capture_output=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
            env={**os.environ, "PYTHONIOENCODING": "ascii"},
        )
        completed.stdout.decode("ascii")
