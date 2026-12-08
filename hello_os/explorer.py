"""A self-contained interactive explorer page for the hello_os model.

``render_explorer_html()`` returns one HTML document with no external
dependencies (fonts fall back to the system sans offline). Drag the controls
and the time-to-detection readout, stress meter, warnings, instrument table,
and log-log feasibility chart all update live.

The page carries a JavaScript port of the model. To keep the two in lockstep,
every constant is injected from Python, and ``test_explorer.py`` runs the port
under Node.js and checks it against the Python implementation number for
number and string for string.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import asdict
from typing import Optional

from .core import (
    DEFAULT_MAX_STRESS_RATIO,
    GRAVITATIONAL_CONSTANT,
    LIGHT_SPEED,
    MATERIALS,
    RotorDesign,
    optimize_rotor,
)
from .feasibility import (
    _GEOMETRY_WARNING_FACTOR,
    AGE_OF_UNIVERSE_S,
    DEFAULT_HORIZONS,
    REFERENCE_DETECTORS,
    SECONDS_PER_YEAR,
)

# Default optimizer search space, read from optimize_rotor's own signature.
_OPTIMIZER_BOUNDS = {
    name: list(inspect.signature(optimize_rotor).parameters[name].default)
    for name in (
        "mass_range_kg",
        "radius_range_m",
        "rpm_range",
        "shape_factor_range",
        "rotor_count_range",
    )
}

_MODEL_JS = r"""
const HELLO = (function (C) {
  "use strict";

  // Python-compatible fixed-point: like toFixed, but exact ties round half
  // to even (Python formats 52.5 as "52", toFixed as "53"). A tie at d
  // decimals is exactly representable only when 5^d divides 2 * x * 10^d.
  function fixedEven(x, d) {
    const y = x * 10 ** d;
    if (Math.abs(y % 1) === 0.5 && (2 * Math.abs(y)) % 5 ** d === 0) {
      const n = Math.floor(Math.abs(y));
      const r = n % 2 === 0 ? n : n + 1;
      return (x < 0 ? "-" : "") + (r / 10 ** d).toFixed(d);
    }
    return x.toFixed(d);
  }

  // Python-compatible "{x:.Ng}" formatting.
  function gN(x, p) {
    if (!isFinite(x)) return String(x);
    if (x === 0) return "0";
    const parts = x.toExponential(p - 1).split("e");
    const e = parseInt(parts[1], 10);
    if (e >= -4 && e < p) {
      let s = fixedEven(x, Math.max(p - 1 - e, 0));
      if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
      return s;
    }
    let m = parts[0];
    if (m.indexOf(".") >= 0) m = m.replace(/0+$/, "").replace(/\.$/, "");
    return m + "e" + (e < 0 ? "-" : "+") + String(Math.abs(e)).padStart(2, "0");
  }
  const pct = (x, d) => fixedEven(x * 100, d) + "%";

  function material(name) {
    const m = C.materials[name];
    if (!m) throw new Error("unknown material " + name);
    return m;
  }
  function safeTip(name) {
    const m = material(name);
    return Math.sqrt(3 * m.tensile / m.density);
  }
  function classify(s) {
    return s < 0.6 ? "GOOD" : s < 0.85 ? "CAUTION" : "UNSAFE";
  }

  function metrics(d) {
    const m = material(d.material_name);
    const omega = d.rpm * 2 * Math.PI / 60;
    const inertia = d.shape_factor * d.mass_kg * d.radius_m ** 2;
    const single = inertia * omega;
    const total = single * d.rotor_count;
    const omegaMax = Math.sqrt(m.tensile / (m.density * d.radius_m ** 2 / 3));
    const stress = omega / omegaMax;
    const field = C.G * total / (C.c ** 2 * d.detector_distance_m ** 3);
    const peak = 4 * d.test_velocity_m_s * field;
    return {
      omega: omega, tip: omega * d.radius_m, single: single, total: total,
      omegaMax: omegaMax, stress: stress, label: classify(stress),
      field: field, peak: peak, snr: peak / d.noise_floor_m_s2,
    };
  }

  function secondsTo(sigma, snr) {
    return isFinite(snr) && snr > 0 ? (sigma / snr) ** 2 : null;
  }

  function withUnit(v, one, many) {
    const t = gN(v, 3);
    return t + " " + (t === "1" ? one : many);
  }
  function formatDuration(s) {
    if (s === null || s === undefined) return "never";
    if (s < 120) return withUnit(s, "s", "s");
    if (s < 7200) return withUnit(s / 60, "minute", "minutes");
    if (s < 172800) return withUnit(s / 3600, "hour", "hours");
    if (s < C.year) return withUnit(s / 86400, "day", "days");
    const years = Number(gN(s / C.year, 3));
    if (years < 1e3) return withUnit(years, "year", "years");
    const scales = [[1e6, "thousand"], [1e9, "million"], [1e12, "billion"]];
    for (const [scale, word] of scales) {
      if (years < scale) return gN(years / (scale / 1e3), 3) + " " + word + " years";
    }
    return gN(years, 3) + " years";
  }

  // Ring of dipoles seen from the detector on the ring's axis, relative to
  // the lumped estimate: (3 cos^2 theta - 1) (d / r)^3.
  function geometryFactor(d) {
    const r = Math.hypot(d.array_radius_m, d.detector_distance_m);
    const cos = d.detector_distance_m / r;
    return (3 * cos * cos - 1) * (d.detector_distance_m / r) ** 3;
  }

  function warnings(d, m) {
    const out = [];
    const mat = material(d.material_name);
    if (m.stress >= 1) {
      out.push("rotors spin at " + fixedEven(m.stress, 2) + "x their burst speed (hoop stress " +
        pct(m.stress ** 2, 0) + " of tensile strength): they would burst");
    } else if (m.label === "UNSAFE") {
      out.push("rotors run at " + pct(m.stress, 0) + " of their burst speed, inside the UNSAFE margin");
    }
    if (d.rotor_count >= 2) {
      const spacing = 2 * d.array_radius_m * Math.sin(Math.PI / d.rotor_count);
      if (spacing < 2 * d.radius_m) {
        const needed = d.radius_m / Math.sin(Math.PI / d.rotor_count);
        out.push(d.rotor_count + " rotors of radius " + gN(d.radius_m, 3) + " m overlap on a " +
          gN(d.array_radius_m, 3) + " m ring (needs an array radius of at least " +
          fixedEven(needed, 1) + " m)");
      }
    }
    const thickness = d.mass_kg / (mat.density * Math.PI * d.radius_m ** 2);
    if (thickness > 2 * d.radius_m) {
      out.push("implied disk thickness " + gN(thickness, 3) + " m exceeds its " +
        gN(2 * d.radius_m, 3) + " m diameter: " + gN(d.mass_kg, 4) + " kg of " +
        d.material_name + " is not a disk of radius " + gN(d.radius_m, 3) + " m");
    }
    const factor = geometryFactor(d);
    if (Math.abs(factor) < C.geometryWarning) {
      out.push("the lumped field estimate ignores the ring: superposing the rotors' dipole " +
        "fields gives only " + pct(Math.abs(factor), 1) + " of it at the detector (the on-axis " +
        "field vanishes when the array radius is sqrt(2) x the detector distance)");
    }
    return out;
  }

  function verdict(m, sigma, seconds, ages) {
    const sig = gN(sigma, 6) + "-sigma";
    let label, detail;
    if (seconds === null || ages === null) {
      label = "undetectable"; detail = "the signal is zero, so " + sig + " is never reached";
    } else if (ages > 1) {
      label = "undetectable";
      detail = sig + " needs " + formatDuration(seconds) + " (" + gN(ages, 3) + "x the age of the universe)";
    } else if (seconds > 100 * C.year) {
      label = "impractical"; detail = sig + " needs " + formatDuration(seconds);
    } else {
      label = "detectable"; detail = sig + " in " + formatDuration(seconds);
    }
    if (m.stress >= 1) {
      return "Would burst: the rotors spin at " + fixedEven(m.stress, 2) + "x their burst speed. " +
        "Even if they held, the signal would be " + label + ": " + detail + ".";
    }
    const detection = label.charAt(0).toUpperCase() + label.slice(1) + ": " + detail + ".";
    if (m.label === "UNSAFE") return "Unsafe margin (" + pct(m.stress, 0) + " of burst speed). " + detection;
    return detection;
  }

  function feasibility(d, sigma, maxStress) {
    sigma = sigma || 5;
    maxStress = maxStress || C.maxStress;
    const m = metrics(d);
    const seconds = secondsTo(sigma, m.snr);
    const ages = seconds === null ? null : seconds / C.ageOfUniverse;
    const rescale = maxStress / m.stress;
    const required = {};
    for (const [label, span] of C.horizons) required[label] = m.peak * Math.sqrt(span) / sigma;
    return {
      metrics: m, seconds: seconds, ages: ages, hoop: m.stress ** 2,
      safeRpm: d.rpm * rescale, safeSnr: m.snr * rescale,
      safeSeconds: secondsTo(sigma, m.snr * rescale),
      geometry: geometryFactor(d), required: required,
      outlook: C.detectors.map((det) => ({
        name: det.name, short: det.short, asd: det.asd, note: det.note,
        seconds: secondsTo(sigma, m.peak / det.asd),
      })),
      warnings: warnings(d, m),
      verdict: verdict(m, sigma, seconds, ages),
    };
  }

  // Closed-form optimum, mirroring optimize_rotor(method="exact").
  function optimize(materialName, maxStress, base, fitOnRing, bounds) {
    bounds = bounds || C.bounds;
    const tipCap = maxStress * safeTip(materialName) * (1 - 1e-12);
    const rLow = bounds.radius_range_m[0], rHigh = bounds.radius_range_m[1];
    const wLow = bounds.rpm_range[0] * 2 * Math.PI / 60;
    const wHigh = bounds.rpm_range[1] * 2 * Math.PI / 60;
    const nLow = Math.max(Math.ceil(bounds.rotor_count_range[0]), 1);
    const nHigh = Math.floor(bounds.rotor_count_range[1]);
    const mass = bounds.mass_range_kg[1];
    const shape = Math.min(bounds.shape_factor_range[1], 1);
    let best = null;
    for (let n = nLow; n <= nHigh; n++) {
      let radius = Math.min(rHigh, tipCap / wLow);
      if (fitOnRing && n >= 2) radius = Math.min(radius, base.array_radius_m * Math.sin(Math.PI / n));
      if (radius < rLow) continue;
      const omega = Math.min(wHigh, tipCap / radius);
      const score = n * radius ** 2 * omega;
      if (best === null || score > best.score) {
        best = { score: score, mass_kg: mass, radius_m: radius, rpm: omega * 60 / (2 * Math.PI),
          shape_factor: shape, rotor_count: n };
      }
    }
    if (best === null) return null;
    return Object.assign({}, base, {
      mass_kg: best.mass_kg, radius_m: best.radius_m, rpm: best.rpm,
      shape_factor: best.shape_factor, rotor_count: best.rotor_count, material_name: materialName,
    });
  }

  return { C: C, gN: gN, fixedEven: fixedEven, safeTip: safeTip, metrics: metrics, secondsTo: secondsTo,
    formatDuration: formatDuration, geometryFactor: geometryFactor, warnings: warnings,
    feasibility: feasibility, optimize: optimize };
})(/*__CONSTANTS__*/);
"""

_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rotor detectability explorer</title>
<meta name="claude:search" content="An interactive explorer for a spinning-rotor frame-dragging model. Drag sliders for rotor mass, radius, speed, count, array geometry and detector noise, and watch the time to a five-sigma detection, a burst-speed meter, plausibility warnings and a log-log chart update live. Dark indigo instrument panel with a starfield marking times longer than the age of the universe; a detectability calculator.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap">
<style>
/* VOICE work: an instrument for one physics question, calm and exact
   IDEA a lab instrument readout under a night sky; the age of the universe is the ceiling
   PICTURE log-log ladder of time-to-detect against detector noise; times past the universe's age sit in a starfield
   COLOUR Nocturne tokens from the hello_os explainer: night, panel, indigo, pale ink; green/amber/red only for rotor safety
   TYPE Inter 400/600/700, tabular figures in tables and readouts
   LAYOUT laptop: readout column beside the chart, controls band below; phone: title, pinned result, chart, readout, controls */
:root{color-scheme:dark;--bg:#161826;--panel:#232532;--panel2:#2b2e3f;--indigo:#262a60;--glow:#353b80;--ink:#e9e9ed;--mute:#9397ab;--mute2:#b2b6ca;--line:#3f424d;--line2:#595d6c;--good:#5fd08a;--caution:#e6b53c;--unsafe:#e5595b;--best:#9aa2ff}
:root[data-theme=light],:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html,body{margin:0;background:var(--bg);color:var(--ink)}
body{font:16px/1.55 Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;overflow-x:clip}
.band{padding:clamp(20px,3.2vw,44px) max(4vw,16px)}
.wrap{max-width:1240px;margin:0 auto}
header.band{padding-bottom:8px}
h1{font-size:clamp(30px,4vw,44px);line-height:1.06;letter-spacing:-.02em;font-weight:700;margin:0 0 8px;text-wrap:balance}
.lede{margin:0;color:var(--mute2);max-width:68ch}
h2{font-size:20px;line-height:1.2;margin:0 0 12px;font-weight:600;letter-spacing:-.01em}
.stage{display:grid;grid-template-columns:minmax(0,37fr) minmax(0,63fr);gap:20px;align-items:stretch}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:22px}
.kick{color:var(--mute2);font-size:15px;margin:0}
.hero{font-size:clamp(40px,5vw,62px);line-height:1.02;font-weight:700;letter-spacing:-.025em;margin:6px 0 4px;text-wrap:balance}
.ages{color:var(--mute2);font-size:17px;margin:0 0 14px}
.verdict{font-size:15px;color:var(--ink);margin:0 0 18px;padding:12px 14px;border-radius:10px;background:var(--panel2)}
.meter{margin:0 0 18px}
.mrow{display:flex;justify-content:space-between;gap:12px;font-size:14px;color:var(--mute2);margin-bottom:8px}
.status{display:inline-flex;align-items:center;gap:6px;color:var(--ink);font-weight:600;white-space:nowrap}
.status svg{width:16px;height:16px}
.track{position:relative;height:12px;border-radius:6px;background:var(--panel2);overflow:hidden}
.fill{height:100%;border-radius:6px;transition:width .2s ease-out}
.mark{position:absolute;top:0;bottom:0;width:2px;background:var(--bg)}
.scale{position:relative;height:18px;font-size:13px;color:var(--mute)}
.scale span{position:absolute;transform:translateX(-50%);white-space:nowrap}
.figs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px 18px;margin:0}
.figs div{border-top:1px solid var(--line);padding-top:8px}
.figs dt{font-size:13px;color:var(--mute)}
.figs dd{margin:2px 0 0;font-size:17px;font-weight:600;font-variant-numeric:tabular-nums}
.figs small{display:block;font-size:13px;font-weight:400;color:var(--mute2)}
.chart{display:flex;flex-direction:column;padding:16px 16px 10px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;color:var(--mute2);margin:0 0 6px}
.key{display:inline-block;width:20px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.fig{position:relative;flex:1;min-height:400px}
.fig>svg{position:absolute;inset:0;width:100%;height:100%}
svg text{font-family:Inter,system-ui,sans-serif;paint-order:stroke;stroke:var(--panel);stroke-width:4px;stroke-linejoin:round}
.controls{margin-top:20px}
.presets{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 18px}
button{font:inherit;font-size:15px;color:var(--ink);background:var(--panel2);border:1px solid var(--line2);border-radius:10px;min-height:44px;padding:8px 14px;cursor:pointer}
button:hover{background:var(--glow)}
button:active{transform:translateY(1px)}
button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--best);outline-offset:2px}
.sliders{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px 26px}
.ctl label{display:flex;justify-content:space-between;gap:10px;font-size:14px;color:var(--mute2)}
.ctl output{color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap}
input[type=range]{width:100%;height:44px;margin:0;background:transparent;-webkit-appearance:none;appearance:none;cursor:pointer}
input[type=range]::-webkit-slider-runnable-track{height:6px;border-radius:3px;background:var(--line)}
input[type=range]::-moz-range-track{height:6px;border-radius:3px;background:var(--line)}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:22px;height:22px;margin-top:-8px;border-radius:50%;background:var(--ink);border:4px solid var(--indigo)}
input[type=range]::-moz-range-thumb{width:14px;height:14px;border-radius:50%;background:var(--ink);border:4px solid var(--indigo)}
select{font:inherit;font-size:16px;width:100%;min-height:44px;margin-top:4px;color:var(--ink);background:var(--panel2);border:1px solid var(--line2);border-radius:10px;padding:8px 10px}
.lower{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);gap:20px;margin-top:20px}
ul.warn{list-style:none;margin:0;padding:0;display:grid;gap:10px}
ul.warn li{display:grid;grid-template-columns:18px minmax(0,1fr);gap:10px;font-size:15px}
ul.warn svg{width:18px;height:18px;margin-top:3px}
.empty{color:var(--mute2);font-size:15px;margin:0}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:15px}
th{font-weight:500;color:var(--mute);text-align:left;font-size:13px;padding:6px 8px;border-bottom:1px solid var(--line)}
td{padding:9px 8px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
td.n,th.n{text-align:right;white-space:nowrap}
td small{display:block;color:var(--mute);font-size:13px}
.side{display:flex;flex-direction:column;gap:20px}
.cli{margin-top:auto;display:grid;gap:10px;justify-items:start}
.cli h2{margin:0}
code{display:block;font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:var(--mute2);background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:12px 14px;overflow-wrap:anywhere}
.notes{margin-top:20px;color:var(--mute);font-size:14px}
.notes p{margin:0 0 6px;max-width:100ch}
.pin{display:none}
@media (max-width:900px){.stage{grid-template-columns:minmax(0,1fr)}.chart{order:-1}.lower{grid-template-columns:minmax(0,1fr)}.pin{display:flex;position:sticky;top:0;z-index:5;justify-content:space-between;gap:12px;align-items:center;padding:10px max(4vw,16px);background:color-mix(in srgb,var(--bg) 92%,transparent);border-bottom:1px solid var(--line);font-size:15px;font-weight:600;backdrop-filter:blur(6px)}}
@media (max-width:600px){.fig{min-height:340px}table{font-size:13px}th,td{padding:6px 4px}}
@media (prefers-reduced-motion:reduce){.fill{transition:none}}
</style>
</head>
<body>
<div class="pin" aria-hidden="true"><span id="pinTime"></span><span id="pinStatus" class="status"></span></div>
<header class="band"><div class="wrap">
  <h1>Could anyone detect this rotor array?</h1>
  <p class="lede">Spinning mass drags spacetime around with it. This explorer runs the hello_os model: set the rotors and the detector, and see how long a five-sigma detection of that frame dragging would take.</p>
</div></header>
<main class="band" style="padding-top:16px"><div class="wrap">
  <section class="stage">
    <div class="panel" aria-live="polite">
      <p class="kick">Time to a <span id="sigmaWord">5</span>-sigma detection</p>
      <div class="hero" id="hero"></div>
      <p class="ages" id="ages"></p>
      <p class="verdict" id="verdict"></p>
      <div class="meter">
        <div class="mrow"><span>Rotor speed, as a share of burst speed</span><span class="status" id="status"></span></div>
        <div class="track"><div class="fill" id="fill"></div><i class="mark" style="left:40%"></i><i class="mark" style="left:56.67%"></i><i class="mark" style="left:66.67%"></i></div>
        <div class="scale"><span style="left:40%">60%</span><span style="left:56.67%">85%</span><span style="left:66.67%">burst</span><span style="left:96%">150%</span></div>
      </div>
      <dl class="figs">
        <div><dt>SNR per root-second</dt><dd id="fSnr"></dd></div>
        <div><dt>Tip speed</dt><dd id="fTip"></dd></div>
        <div><dt>Noise needed for 5-sigma in a year</dt><dd id="fYear"></dd></div>
        <div><dt>Ring geometry</dt><dd id="fRing"></dd></div>
      </dl>
    </div>
    <figure class="panel chart" style="margin:0">
      <figcaption class="legend"><span><i class="key" style="background:var(--ink)"></i>this design</span><span><i class="key" style="background:var(--best)"></i><span id="bestKey">best safe design</span></span></figcaption>
      <div class="fig"><svg id="chart" role="img" aria-label="Time to a five-sigma detection against detector noise floor, log-log"></svg></div>
    </figure>
  </section>

  <section class="controls panel">
    <div class="presets" id="presets">
      <button type="button" data-preset="default">Package default</button>
      <button type="button" data-preset="safe">Spin to the safe limit</button>
      <button type="button" data-preset="best">Best safe design</button>
      <button type="button" data-preset="fit">Best that fits the ring</button>
      <button type="button" data-preset="lab">Lab-sized rig</button>
    </div>
    <div class="sliders" id="sliders"></div>
  </section>

  <section class="lower">
    <div class="panel side"><h2>Is the design physically plausible?</h2><ul class="warn" id="warnings"></ul>
      <div class="cli"><h2>Reproduce it in Python</h2><code id="cmd"></code><button type="button" id="copy">Copy command</button></div>
    </div>
    <div class="panel"><h2>Real instruments, for scale</h2>
      <div class="scroll"><table><thead><tr><th>Instrument</th><th class="n">Noise, m/s&sup2;/&radic;Hz</th><th class="n">This design</th><th class="n" id="bestHead">Best safe design</th></tr></thead><tbody id="instruments"></tbody></table></div>
    </div>
  </section>

  <section class="notes">
    <p>Model: lumped field G&middot;J/(c&sup2;d&sup3;) from all rotors at the detector distance; hoop stress &rho;&omega;&sup2;R&sup2;/3, so burst depends on tip speed alone; white detector noise; signal from a 1 m/s test-mass velocity unless changed. Instrument noise figures are approximate best-band values, quoted for scale. The lab-sized rig preset is an example, not a built device.</p>
    <p id="ver"></p>
  </section>
</div></main>
<script>
/*__MODEL__*/
</script>
<script>
{
  const H = HELLO, C = H.C;
  const INITIAL = /*__DESIGN__*/;
  const KEY = "hello_os.explorer.v1";
  const SUP = {"-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹"};
  const sup = (n) => String(n).split("").map((ch) => SUP[ch] || ch).join("");
  const sci = (x) => { if (!(x > 0)) return "0"; const e = Math.floor(Math.log10(x)); const m = x / 10 ** e; return (m.toFixed(1) === "1.0" ? "" : m.toFixed(1) + "×") + "10" + sup(e); };
  // Display only: "3.28e+27 years" -> "3.28×10²⁷ years". The model text itself stays identical to Python.
  const pe = (t) => String(t).replace(/(\d(?:\.\d+)?)e([+-])(\d+)/g, (_, m, sg, e) => (m === "1" ? "" : m + "×") + "10" + sup((sg === "-" ? "-" : "") + Number(e)));
  const dur = (s) => pe(H.formatDuration(s));
  const esc = (s) => String(s).replace(/[&<>"']/g, (ch) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[ch]));
  const $ = (id) => document.getElementById(id);
  const ICON = {
    GOOD: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7" fill="var(--good)"/><path d="M4.5 8.2l2.3 2.3 4.7-4.9" stroke="#161826" stroke-width="1.8" fill="none" stroke-linecap="round"/></svg>',
    CAUTION: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.5l7 12.5H1z" fill="var(--caution)"/><path d="M8 6v4" stroke="#161826" stroke-width="1.8" stroke-linecap="round"/><circle cx="8" cy="12" r="1" fill="#161826"/></svg>',
    UNSAFE: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5 1h6l4 4v6l-4 4H5l-4-4V5z" fill="var(--unsafe)"/><path d="M5.6 5.6l4.8 4.8M10.4 5.6l-4.8 4.8" stroke="#161826" stroke-width="1.8" stroke-linecap="round"/></svg>',
  };
  const COLOR = {GOOD: "var(--good)", CAUTION: "var(--caution)", UNSAFE: "var(--unsafe)"};
  const CONTROLS = [
    {key: "rpm", label: "Rotor speed", unit: "rpm", min: 500, max: 80000, step: 100, fmt: (v) => Math.round(v).toLocaleString() + " rpm"},
    {key: "radius_m", label: "Rotor radius", min: 0.05, max: 2, step: 0.01, fmt: (v) => H.gN(v, 3) + " m"},
    {key: "mass_kg", label: "Mass per rotor", min: 1, max: 2000, step: 1, fmt: (v) => H.gN(v, 4) + " kg"},
    {key: "rotor_count", label: "Rotors", min: 1, max: 128, step: 1, fmt: (v) => String(v)},
    {key: "shape_factor", label: "Inertia factor (0.5 = solid disk)", min: 0.3, max: 1, step: 0.01, fmt: (v) => v.toFixed(2)},
    {key: "array_radius_m", label: "Ring radius", min: 0.1, max: 40, step: 0.1, fmt: (v) => H.gN(v, 3) + " m"},
    {key: "detector_distance_m", label: "Detector height above ring", min: 0.2, max: 10, step: 0.05, fmt: (v) => H.gN(v, 3) + " m"},
    {key: "noise_floor_m_s2", label: "Detector noise floor", min: -21, max: -3, step: 0.1, log: true, fmt: (v) => sci(v) + " m/s²/√Hz"},
    {key: "test_velocity_m_s", label: "Test-mass velocity", min: 0.1, max: 10, step: 0.1, fmt: (v) => H.gN(v, 3) + " m/s"},
  ];

  let state = Object.assign({}, INITIAL);
  try { const saved = JSON.parse(localStorage.getItem(KEY) || "null"); if (saved && C.materials[saved.material_name]) state = Object.assign(state, saved); } catch (e) { /* storage may be unavailable */ }

  $("sliders").innerHTML = '<div class="ctl"><label for="c-material_name">Rotor material</label><select id="c-material_name">' +
    Object.keys(C.materials).map((name) => '<option value="' + esc(name) + '">' + esc(name) + "</option>").join("") + "</select></div>" +
    CONTROLS.map((c) => '<div class="ctl"><label for="c-' + c.key + '"><span>' + esc(c.label) + '</span><output id="o-' + c.key + '"></output></label><input type="range" id="c-' + c.key + '" min="' + c.min + '" max="' + c.max + '" step="' + c.step + '"></div>').join("");

  function syncInputs() {
    $("c-material_name").value = state.material_name;
    for (const c of CONTROLS) {
      const v = state[c.key];
      $("c-" + c.key).value = c.log ? Math.log10(v) : v;
      $("o-" + c.key).textContent = c.fmt(v);
    }
  }

  $("c-material_name").addEventListener("change", (ev) => { state.material_name = ev.target.value; update(); });
  for (const c of CONTROLS) {
    $("c-" + c.key).addEventListener("input", (ev) => {
      let v = Number(ev.target.value);
      if (c.log) v = Number((10 ** v).toPrecision(3));
      if (c.key === "rotor_count") v = Math.round(v);
      state[c.key] = v;
      update();
    });
  }

  $("presets").addEventListener("click", (ev) => {
    const b = ev.target.closest("button"); if (!b) return;
    const p = b.dataset.preset;
    if (p === "default") state = Object.assign({}, C.defaultDesign);
    if (p === "safe") state.rpm = H.feasibility(state).safeRpm;
    if (p === "best" || p === "fit") {
      const d = H.optimize(state.material_name, C.maxStress, state, p === "fit");
      if (d) state = d;
    }
    if (p === "lab") state = Object.assign({}, C.defaultDesign, {mass_kg: 40, radius_m: 0.25, rpm: 30000, rotor_count: 8, array_radius_m: 1.0});
    update();
  });

  $("copy").addEventListener("click", () => {
    const text = $("cmd").textContent;
    const done = (msg) => { $("copy").textContent = msg; setTimeout(() => { $("copy").textContent = "Copy command"; }, 1600); };
    try { navigator.clipboard.writeText(text).then(() => done("Copied"), () => done("Select and copy")); } catch (e) { done("Select and copy"); }
  });

  function command(d) {
    const g = (x) => H.gN(x, 6);
    return 'python -m hello_os --feasibility --material "' + d.material_name + '" --mass ' + g(d.mass_kg) +
      " --radius " + g(d.radius_m) + " --rpm " + g(d.rpm) + " --shape-factor " + g(d.shape_factor) +
      " --rotors " + d.rotor_count + " --array-radius " + g(d.array_radius_m) + " --distance " + g(d.detector_distance_m) +
      " --test-velocity " + g(d.test_velocity_m_s) + " --noise-floor " + g(d.noise_floor_m_s2);
  }

  let view = null;
  function update() {
    const f = H.feasibility(state);
    const best = H.optimize(state.material_name, C.maxStress, state, false);
    const bestF = best ? H.feasibility(best) : null;
    const m = f.metrics;
    view = {f: f, best: best, bestF: bestF};
    syncInputs();
    $("hero").textContent = dur(f.seconds);
    $("ages").textContent = f.ages === null ? "The signal is zero." : f.ages >= 1 ? H.gN(f.ages, 3) + "× the age of the universe" : f.ages >= 1e-6 ? H.gN(f.ages * 100, 2) + "% of the age of the universe" : "well within a lifetime of the universe";
    $("verdict").textContent = pe(f.verdict);
    const statusHtml = ICON[m.label] + esc(Math.round(m.stress * 100) + "% · " + m.label);
    $("status").innerHTML = statusHtml;
    $("fill").style.width = Math.min(m.stress / 1.5, 1) * 100 + "%";
    $("fill").style.background = COLOR[m.label];
    $("fSnr").textContent = sci(m.snr);
    $("fTip").innerHTML = esc(Math.round(m.tip).toLocaleString() + " m/s") + "<small>burst at " + esc(Math.round(H.safeTip(state.material_name)).toLocaleString()) + " m/s</small>";
    $("fYear").innerHTML = esc(sci(f.required["1 year"])) + "<small>now " + esc(sci(state.noise_floor_m_s2)) + " m/s²/√Hz</small>";
    $("fRing").innerHTML = esc(H.gN(Math.abs(f.geometry) * 100, 3) + "% of lumped") + "<small>" + (f.geometry < 0 ? "field reversed past the magic angle" : "field along the spin axis") + "</small>";
    $("pinTime").textContent = dur(f.seconds);
    $("pinStatus").innerHTML = statusHtml;
    $("warnings").innerHTML = f.warnings.length ? f.warnings.map((w) => "<li>" + ICON[/burst|UNSAFE/.test(w) ? "UNSAFE" : "CAUTION"] + "<span>" + esc(pe(w.charAt(0).toUpperCase() + w.slice(1))) + ".</span></li>").join("") : '<li>' + ICON.GOOD + '<span>No plausibility problems: the rotors hold, fit on the ring, and the ring geometry keeps most of the field.</span></li>';
    const bestLabel = best ? "best safe design (" + best.rotor_count + " rotors)" : "no safe design in bounds";
    $("bestKey").textContent = bestLabel;
    $("bestHead").textContent = best ? "Best safe design" : "No safe design";
    $("instruments").innerHTML = f.outlook.map((o, i) => "<tr><td>" + esc(o.name) + "<small>" + esc(o.note) + "</small></td><td class=\"n\">" + esc(sci(o.asd)) + "</td><td class=\"n\">" + esc(dur(o.seconds)) + "</td><td class=\"n\">" + esc(bestF ? dur(bestF.outlook[i].seconds) : "—") + "</td></tr>").join("");
    $("cmd").textContent = command(state);
    try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { /* ignore */ }
    draw();
  }

  const svg = $("chart");
  const LANDMARKS = [[1e-3, "1 ms", "1 ms"], [1, "1 second", "1 s"], [3600, "1 hour", "1 hr"], [C.year, "1 year", "1 yr"], [1e3 * C.year, "1,000 years", "1 kyr"], [1e6 * C.year, "1 million years", "1 Myr"], [C.ageOfUniverse, "age of the universe", "universe"]];
  for (let e = 15; e <= 40; e += 5) LANDMARKS.push([10 ** e * C.year, "10" + sup(e) + " years", "10" + sup(e) + " yr"]);
  const X0 = -21, X1 = -2, Y0 = -3, Y1 = 42;

  function draw() {
    if (!view) return;
    const W = svg.clientWidth, Hh = svg.clientHeight;
    if (!W || !Hh) return;
    const narrow = W < 520;
    const L = narrow ? 68 : 142, R = 12, T = 30, B = 42;
    const pw = W - L - R, ph = Hh - T - B;
    const x = (v) => L + (Math.log10(v) - X0) / (X1 - X0) * pw;
    const y = (s) => T + ph - (Math.log10(s) - Y0) / (Y1 - Y0) * ph;
    const parts = [];
    const ageY = y(C.ageOfUniverse);
    parts.push('<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1b1e48"/><stop offset="1" stop-color="var(--glow)"/></linearGradient><clipPath id="plot"><rect x="' + L + '" y="' + T + '" width="' + pw + '" height="' + ph + '"/></clipPath></defs>');
    parts.push('<rect x="' + L + '" y="' + T + '" width="' + pw + '" height="' + Math.max(ageY - T, 0) + '" fill="url(#sky)"/>');
    let seed = 7;
    const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
    const stars = Math.round(pw * Math.max(ageY - T, 0) / 900);
    for (let i = 0; i < stars; i++) {
      parts.push('<circle cx="' + (L + rnd() * pw).toFixed(1) + '" cy="' + (T + rnd() * (ageY - T)).toFixed(1) + '" r="' + (0.5 + rnd() * 1.1).toFixed(2) + '" fill="#e9e9ed" opacity="' + (0.25 + rnd() * 0.6).toFixed(2) + '"/>');
    }
    parts.push('<text x="' + (L + 10) + '" y="' + (T + 20) + '" fill="var(--mute2)" font-size="13">' + (narrow ? "longer than the universe" : "longer than the universe has existed") + "</text>");
    let lastY = Infinity;
    for (const [s, long, short] of LANDMARKS) {
      if (Math.log10(s) < Y0 || Math.log10(s) > Y1) continue;
      const py = y(s), isAge = s === C.ageOfUniverse;
      parts.push('<line x1="' + L + '" x2="' + (L + pw) + '" y1="' + py + '" y2="' + py + '" stroke="' + (isAge ? "var(--mute2)" : "var(--line)") + '" stroke-width="' + (isAge ? 1.5 : 1) + '"/>');
      if (lastY - py >= 15 || isAge) { parts.push('<text x="' + (L - 8) + '" y="' + (py + 4) + '" text-anchor="end" fill="var(--mute2)" font-size="13">' + (narrow ? short : long) + "</text>"); lastY = py; }
    }
    const stride = narrow ? 6 : 3;
    for (let e = X0; e <= X1; e++) {
      if ((e - X0) % stride) continue;
      const px = x(10 ** e);
      parts.push('<line x1="' + px + '" x2="' + px + '" y1="' + T + '" y2="' + (T + ph) + '" stroke="var(--line)" stroke-opacity=".6"/>');
      parts.push('<text x="' + px + '" y="' + (T + ph + 18) + '" text-anchor="middle" fill="var(--mute)" font-size="13">10' + sup(e) + "</text>");
    }
    parts.push('<text x="' + (L + pw / 2) + '" y="' + (Hh - 6) + '" text-anchor="middle" fill="var(--mute2)" font-size="13">' + (narrow ? "noise floor, m/s²/√Hz" : "detector noise floor, m/s²/√Hz (quieter to the left)") + "</text>");
    view.f.outlook.forEach((o, i) => {
      const px = x(o.asd);
      parts.push('<line x1="' + px + '" x2="' + px + '" y1="' + T + '" y2="' + (T + ph) + '" stroke="var(--line2)"/>');
      const label = narrow ? o.short.split(" ")[0] : o.short;
      parts.push('<text x="' + px + '" y="' + (narrow && i % 2 ? T - 4 : T - 16 + (narrow ? 0 : 8)) + '" text-anchor="middle" fill="var(--mute2)" font-size="13">' + esc(label) + "</text>");
    });
    const sigma = 5;
    const lineFor = (peak, color, width) => {
      const t0 = (sigma * 10 ** X0 / peak) ** 2, t1 = (sigma * 10 ** X1 / peak) ** 2;
      return '<line clip-path="url(#plot)" x1="' + x(10 ** X0) + '" y1="' + y(t0) + '" x2="' + x(10 ** X1) + '" y2="' + y(t1) + '" stroke="' + color + '" stroke-width="' + width + '" stroke-linecap="round"/>';
    };
    const clampY = (v) => Math.min(Math.max(v, T), T + ph);
    if (view.bestF) parts.push(lineFor(view.bestF.metrics.peak, "var(--best)", 2));
    parts.push(lineFor(view.f.metrics.peak, "var(--ink)", 2.5));
    view.f.outlook.forEach((o) => {
      if (o.seconds === null) return;
      parts.push('<circle cx="' + x(o.asd) + '" cy="' + clampY(y(o.seconds)) + '" r="4.5" fill="var(--ink)" stroke="var(--panel)" stroke-width="2"><title>' + esc(o.name + ": " + dur(o.seconds)) + "</title></circle>");
    });
    if (view.f.seconds !== null) {
      const yr = view.f.required["1 year"];
      if (Math.log10(yr) > X0) parts.push('<circle cx="' + x(yr) + '" cy="' + y(C.year) + '" r="5" fill="var(--panel)" stroke="var(--ink)" stroke-width="2"><title>5-sigma within a year needs ' + esc(sci(yr)) + " m/s²/√Hz</title></circle>");
      const dx = Math.min(Math.max(x(state.noise_floor_m_s2), L), L + pw), dy = clampY(y(view.f.seconds));
      parts.push('<circle cx="' + dx + '" cy="' + dy + '" r="7" fill="var(--ink)" stroke="var(--panel)" stroke-width="3"/>');
      // Label up and to the left of the dot (above a rising line is clear);
      // clamp inside the plot and lift it clear of the dot when clamped.
      const label = (narrow ? "" : "this design: ") + dur(view.f.seconds);
      const w = label.length * 7.6;
      let lx = dx - 14, ly = Math.max(dy - 12, T + 34);
      if (lx - w < L + 6) { lx = Math.min(L + 6 + w, L + pw - 6); ly = Math.max(dy - 22, T + 34); }
      parts.push('<text x="' + lx + '" y="' + ly + '" text-anchor="end" fill="var(--ink)" font-size="14" font-weight="600">' + esc(label) + "</text>");
    }
    parts.push('<rect x="' + L + '" y="' + T + '" width="' + pw + '" height="' + ph + '" fill="none" stroke="var(--line2)"/>');
    svg.innerHTML = parts.join("");
  }

  const chartObserver = new ResizeObserver(draw);
  chartObserver.observe(svg);
  $("ver").textContent = "Generated by hello_os " + C.version + ". The same numbers come from: python -m hello_os --feasibility";
  update();
}
</script>
</body>
</html>
"""


def _constants() -> dict:
    from . import __version__

    return {
        "G": GRAVITATIONAL_CONSTANT,
        "c": LIGHT_SPEED,
        "maxStress": DEFAULT_MAX_STRESS_RATIO,
        "ageOfUniverse": AGE_OF_UNIVERSE_S,
        "year": SECONDS_PER_YEAR,
        "geometryWarning": _GEOMETRY_WARNING_FACTOR,
        "horizons": [[label, seconds] for label, seconds in DEFAULT_HORIZONS],
        "materials": {
            name: {"density": m.density_kg_m3, "tensile": m.tensile_strength_pa}
            for name, m in MATERIALS.items()
        },
        "detectors": [
            {"name": d.name, "short": d.label, "asd": d.asd_m_s2, "note": d.note}
            for d in REFERENCE_DETECTORS
        ],
        "bounds": _OPTIMIZER_BOUNDS,
        "defaultDesign": asdict(RotorDesign()),
        "version": __version__,
    }


def _json_for_script(value: object) -> str:
    """JSON that is safe to embed inside a <script> element."""

    return json.dumps(value).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def model_javascript() -> str:
    """The page's JavaScript port of the model, with constants injected.

    Evaluating it defines a global ``HELLO`` object; the parity tests run it
    under Node.js.
    """

    return _MODEL_JS.replace("/*__CONSTANTS__*/", _json_for_script(_constants()))


def render_explorer_html(design: Optional[RotorDesign] = None) -> str:
    """Return the interactive explorer as one self-contained HTML document.

    ``design`` sets the starting configuration (the package default if
    omitted). A viewer's last configuration is remembered in their browser.
    """

    start = design if design is not None else RotorDesign()
    if not isinstance(start, RotorDesign):
        raise TypeError("design must be a hello_os RotorDesign")
    return _PAGE.replace("/*__MODEL__*/", model_javascript()).replace(
        "/*__DESIGN__*/", _json_for_script(asdict(start))
    )
