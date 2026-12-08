# Development Backlog

The first professionalization pass created the supported `hello_os` package,
CLI, tests, and project metadata. Future work should continue in small,
test-backed increments.

## Completed

- `hello_os.visualization` ships dependency-free SVG renderers for traces,
  sweeps and feasibility, exported lazily from the package root.
- `hello_os.sweep` adds deterministic parameter sweeps (`sweep_rotor`) and
  local log-log sensitivity analysis (`sensitivity_report`), wired into the
  CLI via `--sweep`, `--sensitivity`, and `--svg`.
- 0.3.0, "could anyone ever detect this?":
  - Calibrated detector noise: `noise_floor_m_s2` is treated as an amplitude
    spectral density (`detector_noise`), with a Nyquist check in
    `simulate_trace`.
  - `hello_os.detection.matched_filter` recovers the signal amplitude from a
    trace. Monte Carlo tests check it against `snr_per_second`.
  - `hello_os.feasibility` gives a verdict, the time to N sigma, the noise
    floor each time horizon would need, reference instruments, ring geometry,
    and plausibility warnings (`assess_feasibility`).
  - `optimize_rotor` defaults to an exact closed-form optimum. The grid search
    remains available as a cross-check, and `fit_on_ring` adds a packing
    constraint.
  - `hello_os.explorer` renders a self-contained interactive HTML page whose
    JavaScript model is parity-tested against Python. `docs/` holds generated
    copies, and `test_docs.py` fails when they are stale.
  - CI runs the suite on Python 3.9, 3.11 and 3.13.

## High-Value Follow-Ups

1. Replace the lumped field estimate with the superposed ring field
   (`array_field_at_detector`) as the primary signal model. This needs a
   decision on detector placement, because the default geometry sits past the
   magic angle and reverses the field's sign.

2. Model the Newtonian gravity of the rotors and the detector's
   vibration coupling. For the default array, the static pull is about 10¹²
   times the frame-dragging signal, so imbalance and vibration requirements are
   the real feasibility limit.

3. Add coloured (1/f) noise to `detector_noise` with a corner frequency, and
   let the matched filter whiten it.

4. Let the optimizer cap rotor thickness (mass ≤ 2πρR³) when `fit_on_ring` is
   set, so that "buildable" designs do not come out as drums taller than they
   are wide.

5. Build a notebook that consumes the package API instead of embedding large
   blocks of standalone code.

6. Review the legacy archive section by section and promote only benign,
   reproducible experiments into maintained modules.

## Guardrails

- Do not import or execute the legacy archive as part of package startup.
- Do not add dependencies unless a supported module genuinely needs them.
- Every promoted experiment needs tests that import the real package surface.
- Keep the explorer's JavaScript model in step with Python. The parity tests
  in `test_explorer.py` are the contract.
