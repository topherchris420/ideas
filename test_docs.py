"""The committed files in docs/ must match what the package generates today."""

from pathlib import Path

from hello_os import render_explorer_html
from hello_os.cli import main

DOCS = Path(__file__).resolve().parent / "docs"
REGENERATE = (
    "regenerate with: python -m hello_os --feasibility --svg docs/feasibility.svg"
    " && python -m hello_os --explorer docs/explorer.html"
)


def test_committed_explorer_matches_package():
    committed = (DOCS / "explorer.html").read_text(encoding="utf-8")
    assert committed == render_explorer_html(), "docs/explorer.html is stale; " + REGENERATE


def test_committed_feasibility_chart_matches_package(tmp_path, capsys):
    fresh = tmp_path / "feasibility.svg"
    assert main(["--feasibility", "--svg", str(fresh)]) == 0
    capsys.readouterr()
    committed = (DOCS / "feasibility.svg").read_text(encoding="utf-8")
    assert committed == fresh.read_text(encoding="utf-8"), "docs/feasibility.svg is stale; " + REGENERATE


def test_readme_headline_numbers_match_the_model():
    from hello_os import RotorDesign, assess_feasibility, format_duration

    readme = (DOCS.parent / "README.md").read_text(encoding="utf-8")
    report = assess_feasibility(RotorDesign())
    assert format_duration(report.seconds_to_target) in readme
    assert f"{report.universe_ages:.3g}" in readme
