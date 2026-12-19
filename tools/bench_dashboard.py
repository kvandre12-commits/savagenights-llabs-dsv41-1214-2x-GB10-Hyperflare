#!/usr/bin/env python3
"""Interactive Web Benchmark Comparison Dashboard for DeepSeek-V4.1-Flash-1214 (sparkrun / llama-benchy).

Reads sparkrun / llama-benchy JSON result files and generates a self-contained, 100%-offline
interactive HTML dashboard (or serves it live over HTTP) with:
  - Focus Mode (default): Focused / currently-running recipe is brightly highlighted in the foreground;
    unfocused / inactive recipes are darkened and pushed to the background for instant visual comparison.
  - Interactive SVG Line & Bar Charts:
      1. Aggregate Decode Throughput vs Concurrency (Line + Area)
      2. Per-Request Decode Speed vs Concurrency (Grouped Bars)
      3. Cold Prefill Throughput vs Prompt Size (Line)
      4. Peak Throughput & Latency Delta Comparison (Horizontal Bars)
  - Click any recipe pill or table row to switch focus, or toggle "Compare All" mode.

Usage:
  # Generate a standalone HTML dashboard from one or more JSON files:
  python3 tools/bench_dashboard.py \
    --run "TensorFold 3bpw + 4-bit DSpark=tensorfold-3bpw-dspark4.json" \
    --run "Hyperflare 2.92bpw (default)=flare-2.9bpw-default.json" \
    --active "Hyperflare 2.92bpw (default)" \
    --out dashboard.html

  # Or serve live on port 8890 (auto-discovers ~/benchmarks/*.json):
  python3 tools/bench_dashboard.py --dir ~/benchmarks --serve --port 8890
"""
from __future__ import annotations

import argparse
import glob
import http.server
import json
import os
import pathlib
import socketserver
import urllib.request
from typing import Any


PALETTE = [
    "#10b981",  # emerald
    "#38bdf8",  # sky
    "#f59e0b",  # amber
    "#a78bfa",  # violet
    "#fb7185",  # rose
    "#2dd4bf",  # teal
]


def _extract_mean(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, dict):
        if "mean" in val and val["mean"] is not None:
            return float(val["mean"])
        if "median" in val and val["median"] is not None:
            return float(val["median"])
    return None


def _extract_std(val: Any) -> float:
    if isinstance(val, dict) and val.get("std") is not None:
        return float(val["std"])
    return 0.0


def load_sparkrun_json(path: str, label: str | None = None, color: str | None = None) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)

    # Support either consolidated.json (top-level "benchmarks") or result.yaml-derived json wrapper
    data = raw.get("json", raw) if isinstance(raw, dict) else {}
    rows_raw = data.get("benchmarks", [])

    points = []
    for row in rows_raw:
        if row.get("is_context_prefill_phase"):
            continue
        pp = _extract_mean(row.get("pp_throughput"))
        tg = _extract_mean(row.get("tg_throughput"))
        tg_req = _extract_mean(row.get("tg_req_throughput")) or tg
        peak = _extract_mean(row.get("peak_throughput")) or tg
        ttft = _extract_mean(row.get("ttft"))
        if ttft is None and pp and pp > 0 and row.get("prompt_size"):
            ttft = (float(row["prompt_size"]) / pp) * 1000.0
        points.append(
            {
                "concurrency": int(row.get("concurrency", 1)),
                "context_size": int(row.get("context_size", 0)),
                "prompt_size": int(row.get("prompt_size", 0)),
                "response_size": int(row.get("response_size", 0)),
                "pp_tps": round(pp, 2) if pp is not None else 0.0,
                "pp_std": round(_extract_std(row.get("pp_throughput")), 2),
                "tg_tps": round(tg, 2) if tg is not None else 0.0,
                "tg_std": round(_extract_std(row.get("tg_throughput")), 2),
                "tg_req_tps": round(tg_req, 2) if tg_req is not None else 0.0,
                "peak_tps": round(peak, 2) if peak is not None else 0.0,
                "ttft_ms": round(ttft, 1) if ttft is not None else 0.0,
            }
        )

    stem = pathlib.Path(path).stem
    return {
        "id": stem,
        "name": label or stem,
        "source_file": os.path.basename(path),
        "model": data.get("model", "DeepSeek-V4.1-Flash-1214"),
        "max_concurrency": data.get("max_concurrency", max((p["concurrency"] for p in points), default=1)),
        "color": color or PALETTE[0],
        "points": points,
    }


def detect_live_backend(port: int = 8889, state_dir: str | None = None) -> str | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1.5) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None

    # 1. Prefer explicit active-profile marker written by start.sh (distinguishes 3bpw vs 2.92bpw cores)
    candidates = []
    if state_dir:
        candidates.append(os.path.join(state_dir, "active-profile"))
    repo_state = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "state-tf", "active-profile")
    candidates.append(repo_state)
    for marker in candidates:
        if os.path.isfile(marker):
            try:
                val = open(marker, "r", encoding="utf-8").read().strip()
                if val:
                    return val
            except OSError:
                pass

    # 2. Fall back to inspecting running flare rank 0 command line
    pid_file = os.path.join(state_dir or os.path.dirname(repo_state), "flare-rank0.pid")
    if os.path.isfile(pid_file):
        try:
            pid = open(pid_file, "r", encoding="utf-8").read().strip()
            cmdline = open(f"/proc/{pid}/cmdline", "rb").read().decode("utf-8", errors="ignore").lower()
            if "dsv41-1214-flare-src" in cmdline or "3bpw" in cmdline:
                return "savagenights-3bpw-flare"
            if "2.9bpw" in cmdline or "aliasocracy" in cmdline:
                return "flare-2.9bpw"
        except OSError:
            pass

    # 3. Fallback to /v1/models owned_by field
    owners = [m.get("owned_by", "").lower() for m in obj.get("data", [])]
    if any("tensorfold" in o for o in owners):
        return "tensorfold"
    return "flare"


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SAVAGENIGHTS LLABS — Sparkrun Benchmark Comparison</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #121722;
    --panel-2: #171d2b;
    --border: #252e42;
    --text: #e6edf7;
    --muted: #8b99b2;
    --dim-line: #334057;
    --accent: #10b981;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    padding: 20px 28px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    background: linear-gradient(180deg, #101520 0%, var(--bg) 100%);
  }
  .brand h1 {
    margin: 0;
    font-size: 1.25rem;
    letter-spacing: 0.02em;
    font-weight: 700;
  }
  .brand p {
    margin: 3px 0 0;
    font-size: 0.85rem;
    color: var(--muted);
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  .toggle-btn {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 7px 13px;
    border-radius: 8px;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .toggle-btn.active {
    border-color: var(--accent);
    background: rgba(16, 185, 129, 0.14);
    color: #a7f3d0;
  }
  select.filter-select {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 7px 11px;
    border-radius: 8px;
    font-size: 0.82rem;
    font-weight: 600;
  }
  main {
    max-width: 1440px;
    margin: 0 auto;
    padding: 20px 28px 40px;
  }
  .recipe-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 20px;
  }
  .recipe-pill {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 9px 14px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--muted);
    cursor: pointer;
    font-size: 0.86rem;
    font-weight: 600;
    transition: all 0.18s ease;
    opacity: 0.55;
  }
  .recipe-pill:hover { opacity: 0.9; border-color: #3f4f70; }
  .recipe-pill.focused {
    opacity: 1;
    color: var(--text);
    background: var(--panel-2);
    box-shadow: 0 0 0 1px var(--pill-color), 0 4px 20px rgba(0, 0, 0, 0.45);
    border-color: var(--pill-color);
  }
  .swatch {
    width: 11px;
    height: 11px;
    border-radius: 50%;
    background: var(--pill-color);
    box-shadow: 0 0 8px var(--pill-color);
  }
  .recipe-pill:not(.focused) .swatch {
    box-shadow: none;
    filter: saturate(0.25) brightness(0.75);
  }
  .live-badge {
    font-size: 0.68rem;
    letter-spacing: 0.06em;
    padding: 2px 6px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.18);
    color: #34d399;
    border: 1px solid rgba(52, 211, 153, 0.4);
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }
  .kpi-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 15px 17px;
  }
  .kpi-label {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    margin-top: 5px;
    letter-spacing: -0.02em;
  }
  .kpi-sub {
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 4px;
  }
  .delta-pos { color: #34d399; font-weight: 600; }
  .delta-neg { color: #fb7185; font-weight: 600; }
  .chart-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px;
    margin-bottom: 22px;
  }
  @media (max-width: 980px) {
    .chart-grid { grid-template-columns: 1fr; }
  }
  .chart-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px 12px;
  }
  .chart-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 10px;
  }
  .chart-head h2 {
    margin: 0;
    font-size: 0.96rem;
    font-weight: 650;
  }
  .chart-head span {
    font-size: 0.76rem;
    color: var(--muted);
  }
  svg.chart-svg {
    width: 100%;
    height: auto;
    display: block;
    overflow: visible;
  }
  .table-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    overflow-x: auto;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
  }
  th, td {
    padding: 9px 12px;
    text-align: right;
    border-bottom: 1px solid #1d2536;
  }
  th:first-child, td:first-child { text-align: left; }
  th {
    color: var(--muted);
    font-weight: 600;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  tr.data-row {
    cursor: pointer;
    transition: background 0.14s ease, opacity 0.14s ease;
  }
  tr.data-row.dimmed { opacity: 0.36; }
  tr.data-row.dimmed:hover { opacity: 0.78; background: rgba(255,255,255,0.03); }
  tr.data-row.focused {
    background: rgba(16, 185, 129, 0.08);
    font-weight: 600;
  }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: #0d121c;
    border: 1px solid #3a4a69;
    color: var(--text);
    padding: 8px 11px;
    border-radius: 8px;
    font-size: 0.78rem;
    box-shadow: 0 8px 26px rgba(0,0,0,0.6);
    opacity: 0;
    transition: opacity 0.1s ease;
    z-index: 99;
    white-space: nowrap;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>SAVAGENIGHTS LLABS · 2× DGX Spark GB10 Benchmark Studio</h1>
    <p>Click any recipe below to spotlight it — unfocused / inactive builds dim into the background for instant visual comparison.</p>
  </div>
  <div class="controls">
    <label style="font-size:0.8rem;color:var(--muted);">Prompt Size:</label>
    <select id="ppSelect" class="filter-select"></select>
    <button id="focusModeBtn" class="toggle-btn active">Focus Mode (Dim Unfocused)</button>
  </div>
</header>

<main>
  <div id="recipeBar" class="recipe-bar"></div>
  <div id="kpiGrid" class="kpi-grid"></div>

  <div class="chart-grid">
    <div class="chart-card">
      <div class="chart-head">
        <h2>Aggregate Decode Throughput vs Concurrency</h2>
        <span>tok/s (higher is better)</span>
      </div>
      <div id="chartAggDecode"></div>
    </div>

    <div class="chart-card">
      <div class="chart-head">
        <h2>Per-Request Decode Speed vs Concurrency</h2>
        <span>tok/s per stream (higher is better)</span>
      </div>
      <div id="chartReqDecode"></div>
    </div>

    <div class="chart-card">
      <div class="chart-head">
        <h2>Cold Prefill Throughput vs Prompt Length (C1)</h2>
        <span>tok/s (higher is better)</span>
      </div>
      <div id="chartPrefill"></div>
    </div>

    <div class="chart-card">
      <div class="chart-head">
        <h2>Peak Aggregate Decode Comparison</h2>
        <span>best observed tok/s per build</span>
      </div>
      <div id="chartPeakBars"></div>
    </div>
  </div>

  <div class="table-card">
    <div class="chart-head">
      <h2>Detailed Sparkrun Measurements</h2>
      <span>Click any row to spotlight that build</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Build / Recipe</th>
          <th>Concurrency</th>
          <th>Prompt (tok)</th>
          <th>Gen (tok)</th>
          <th>Prefill (tok/s)</th>
          <th>Agg Decode (tok/s)</th>
          <th>Per-Req Decode (tok/s)</th>
          <th>Peak (tok/s)</th>
        </tr>
      </thead>
      <tbody id="tableBody"></tbody>
    </table>
  </div>
</main>

<div id="tooltip" class="tooltip"></div>

<script>
const DATA = __BENCH_DATA_JSON__;

let focusedId = DATA.active_id || (DATA.runs[0] && DATA.runs[0].id) || null;
let focusMode = true;
let selectedPP = null;

const allPPs = [...new Set(DATA.runs.flatMap(r => r.points.map(p => p.prompt_size)))].sort((a,b) => a - b);
selectedPP = allPPs.includes(2048) ? 2048 : (allPPs[0] || 2048);

const ppSelect = document.getElementById("ppSelect");
allPPs.forEach(pp => {
  const opt = document.createElement("option");
  opt.value = pp;
  opt.textContent = `${pp} tok`;
  if (pp === selectedPP) opt.selected = true;
  ppSelect.appendChild(opt);
});
ppSelect.addEventListener("change", () => {
  selectedPP = Number(ppSelect.value);
  renderAll();
});

const focusBtn = document.getElementById("focusModeBtn");
focusBtn.addEventListener("click", () => {
  focusMode = !focusMode;
  focusBtn.classList.toggle("active", focusMode);
  focusBtn.textContent = focusMode ? "Focus Mode (Dim Unfocused)" : "Compare All (Full Brightness)";
  renderAll();
});

const tooltip = document.getElementById("tooltip");
function showTip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.style.left = (evt.clientX + 14) + "px";
  tooltip.style.top = (evt.clientY - 12) + "px";
  tooltip.style.opacity = "1";
}
function hideTip() { tooltip.style.opacity = "0"; }

function isHighlighted(run) {
  return !focusMode || run.id === focusedId;
}

function orderedRuns() {
  // Draw unfocused runs first (background), focused run last (foreground on top)
  return [...DATA.runs].sort((a, b) => (a.id === focusedId ? 1 : b.id === focusedId ? -1 : 0));
}

function renderRecipeBar() {
  const bar = document.getElementById("recipeBar");
  bar.innerHTML = "";
  DATA.runs.forEach(run => {
    const btn = document.createElement("button");
    btn.className = "recipe-pill" + (run.id === focusedId ? " focused" : "");
    btn.style.setProperty("--pill-color", run.color);
    const liveHtml = run.id === DATA.live_id ? `<span class="live-badge">● LIVE</span>` : "";
    btn.innerHTML = `<span class="swatch"></span><span>${run.name}</span>${liveHtml}`;
    btn.onclick = () => { focusedId = run.id; renderAll(); };
    bar.appendChild(btn);
  });
}

function renderKPIs() {
  const grid = document.getElementById("kpiGrid");
  const cur = DATA.runs.find(r => r.id === focusedId) || DATA.runs[0];
  if (!cur) return;
  const others = DATA.runs.filter(r => r.id !== cur.id);

  const c1 = cur.points.find(p => p.concurrency === 1 && p.prompt_size === selectedPP) || cur.points.find(p => p.concurrency === 1);
  const maxAgg = Math.max(...cur.points.map(p => p.tg_tps), 0);
  const maxC = cur.points.reduce((best, p) => p.tg_tps >= (best?.tg_tps || 0) ? p : best, null);
  const maxPP = Math.max(...cur.points.filter(p => p.concurrency === 1).map(p => p.pp_tps), 0);

  function deltaStr(val, otherVals) {
    if (!otherVals.length || !val) return "Single build loaded";
    const ref = Math.max(...otherVals);
    if (!ref) return "";
    const pct = ((val - ref) / ref) * 100;
    const cls = pct >= 0 ? "delta-pos" : "delta-neg";
    const sign = pct >= 0 ? "+" : "";
    return `<span class="${cls}">${sign}${pct.toFixed(1)}%</span> vs best other (${ref.toFixed(1)})`;
  }

  const otherC1 = others.map(r => (r.points.find(p => p.concurrency === 1 && p.prompt_size === selectedPP) || r.points.find(p => p.concurrency === 1))?.tg_tps || 0).filter(Boolean);
  const otherMaxAgg = others.map(r => Math.max(...r.points.map(p => p.tg_tps), 0)).filter(Boolean);
  const otherMaxPP = others.map(r => Math.max(...r.points.filter(p => p.concurrency === 1).map(p => p.pp_tps), 0)).filter(Boolean);

  grid.innerHTML = `
    <div class="kpi-card" style="border-top: 3px solid ${cur.color}">
      <div class="kpi-label">Focused Recipe</div>
      <div class="kpi-value" style="font-size:1.15rem;color:${cur.color}">${cur.name}</div>
      <div class="kpi-sub">${cur.id === DATA.live_id ? "● Currently serving on :8889" : "Inactive / historical run"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">C1 Single-Stream Decode (pp=${selectedPP})</div>
      <div class="kpi-value">${c1 ? c1.tg_tps.toFixed(2) : "—"} <span style="font-size:0.9rem;color:var(--muted)">tok/s</span></div>
      <div class="kpi-sub">${deltaStr(c1 ? c1.tg_tps : 0, otherC1)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Peak Aggregate Decode</div>
      <div class="kpi-value">${maxAgg.toFixed(2)} <span style="font-size:0.9rem;color:var(--muted)">tok/s</span></div>
      <div class="kpi-sub">${maxC ? `at C${maxC.concurrency} · ` : ""}${deltaStr(maxAgg, otherMaxAgg)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Peak Cold Prefill (C1)</div>
      <div class="kpi-value">${maxPP.toFixed(0)} <span style="font-size:0.9rem;color:var(--muted)">tok/s</span></div>
      <div class="kpi-sub">${deltaStr(maxPP, otherMaxPP)}</div>
    </div>
  `;
}

function renderLineChart(containerId, xValues, xLabelFn, getValFn, unit) {
  const el = document.getElementById(containerId);
  const W = 560, H = 260, pad = { t: 18, r: 24, b: 38, l: 56 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;

  let maxY = 1;
  DATA.runs.forEach(r => xValues.forEach(x => {
    const v = getValFn(r, x);
    if (v != null && v > maxY) maxY = v;
  }));
  maxY = maxY * 1.15;

  const xPos = (idx) => pad.l + (xValues.length <= 1 ? plotW / 2 : (idx / (xValues.length - 1)) * plotW);
  const yPos = (v) => pad.t + plotH - (v / maxY) * plotH;

  let svg = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">`;
  // Gridlines
  for (let i = 0; i <= 4; i++) {
    const val = (maxY / 4) * i;
    const y = yPos(val);
    svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#1f283a" stroke-width="1" />`;
    svg += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" fill="#7d8ba3" font-size="11">${val >= 1000 ? (val/1000).toFixed(1)+'k' : Math.round(val)}</text>`;
  }
  xValues.forEach((x, idx) => {
    const cx = xPos(idx);
    svg += `<text x="${cx}" y="${H - 12}" text-anchor="middle" fill="#9fb0cc" font-size="11">${xLabelFn(x)}</text>`;
  });

  // Series (unfocused darkened in background, focused glowing in foreground)
  orderedRuns().forEach(run => {
    const hi = isHighlighted(run);
    const stroke = hi ? run.color : "#475569";
    const opacity = hi ? 1.0 : 0.24;
    const sw = hi ? 3.2 : 1.8;

    const coords = [];
    xValues.forEach((x, idx) => {
      const v = getValFn(run, x);
      if (v != null && v > 0) coords.push({ x: xPos(idx), y: yPos(v), val: v, rawX: x });
    });
    if (!coords.length) return;

    if (hi && coords.length > 1) {
      const areaD = `M ${coords[0].x} ${pad.t + plotH} ` + coords.map(c => `L ${c.x} ${c.y}`).join(" ") + ` L ${coords[coords.length-1].x} ${pad.t + plotH} Z`;
      svg += `<path d="${areaD}" fill="${run.color}" opacity="0.11" />`;
    }
    if (coords.length > 1) {
      const d = coords.map((c, i) => `${i === 0 ? "M" : "L"} ${c.x} ${c.y}`).join(" ");
      svg += `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${sw}" opacity="${opacity}" stroke-linejoin="round" stroke-linecap="round" />`;
    }
    coords.forEach(c => {
      const tip = `<b>${run.name}</b><br/>${xLabelFn(c.rawX)}: <b>${c.val.toFixed(1)} ${unit}</b>`;
      svg += `<circle cx="${c.x}" cy="${c.y}" r="${hi ? 5 : 3.5}" fill="${stroke}" opacity="${opacity}" stroke="#0b0e14" stroke-width="1.5"
        style="cursor:pointer"
        onmouseenter='showTip(event, ${JSON.stringify(tip)})' onmouseleave="hideTip()"
        onclick='focusedId=${JSON.stringify(run.id)};renderAll()' />`;
      if (hi) {
        svg += `<text x="${c.x}" y="${c.y - 9}" text-anchor="middle" fill="${run.color}" font-size="11" font-weight="700">${c.val >= 1000 ? (c.val/1000).toFixed(1)+'k' : c.val.toFixed(1)}</text>`;
      }
    });
  });

  svg += `</svg>`;
  el.innerHTML = svg;
}

function renderGroupedBarChart(containerId, xValues, xLabelFn, getValFn, unit) {
  const el = document.getElementById(containerId);
  const W = 560, H = 260, pad = { t: 18, r: 20, b: 38, l: 56 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;

  let maxY = 1;
  DATA.runs.forEach(r => xValues.forEach(x => {
    const v = getValFn(r, x);
    if (v != null && v > maxY) maxY = v;
  }));
  maxY = maxY * 1.18;

  const groupW = plotW / Math.max(xValues.length, 1);
  const nRuns = Math.max(DATA.runs.length, 1);
  const barW = Math.min(34, (groupW * 0.72) / nRuns);
  const yPos = (v) => pad.t + plotH - (v / maxY) * plotH;

  let svg = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">`;
  for (let i = 0; i <= 4; i++) {
    const val = (maxY / 4) * i;
    const y = yPos(val);
    svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#1f283a" stroke-width="1" />`;
    svg += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" fill="#7d8ba3" font-size="11">${Math.round(val)}</text>`;
  }

  xValues.forEach((x, gi) => {
    const gx = pad.l + gi * groupW + groupW / 2;
    svg += `<text x="${gx}" y="${H - 12}" text-anchor="middle" fill="#9fb0cc" font-size="11">${xLabelFn(x)}</text>`;
    const totalW = nRuns * barW + (nRuns - 1) * 4;
    const startX = gx - totalW / 2;

    DATA.runs.forEach((run, ri) => {
      const v = getValFn(run, x);
      if (!v) return;
      const hi = isHighlighted(run);
      const fill = hi ? run.color : "#3b475e";
      const opacity = hi ? 0.95 : 0.25;
      const bx = startX + ri * (barW + 4);
      const by = yPos(v);
      const bh = pad.t + plotH - by;
      const tip = `<b>${run.name}</b><br/>${xLabelFn(x)}: <b>${v.toFixed(1)} ${unit}</b>`;
      svg += `<rect x="${bx}" y="${by}" width="${barW}" height="${bh}" rx="4" fill="${fill}" opacity="${opacity}"
        style="cursor:pointer"
        onmouseenter='showTip(event, ${JSON.stringify(tip)})' onmouseleave="hideTip()"
        onclick='focusedId=${JSON.stringify(run.id)};renderAll()' />`;
      if (hi) {
        svg += `<text x="${bx + barW / 2}" y="${by - 6}" text-anchor="middle" fill="${run.color}" font-size="10.5" font-weight="700">${v.toFixed(1)}</text>`;
      }
    });
  });

  svg += `</svg>`;
  el.innerHTML = svg;
}

function renderPeakHorizontalBars() {
  const el = document.getElementById("chartPeakBars");
  const W = 560, rowH = 54, pad = { t: 10, r: 86, b: 14, l: 215 };
  const H = Math.max(150, pad.t + pad.b + DATA.runs.length * rowH);
  const plotW = W - pad.l - pad.r;
  const maxVal = Math.max(...DATA.runs.map(r => Math.max(...r.points.map(p => p.tg_tps), 0)), 1) * 1.12;

  let svg = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">`;
  DATA.runs.forEach((run, i) => {
    const val = Math.max(...run.points.map(p => p.tg_tps), 0);
    const bestP = run.points.reduce((b, p) => p.tg_tps >= (b?.tg_tps || 0) ? p : b, null);
    const hi = isHighlighted(run);
    const fill = hi ? run.color : "#3b475e";
    const opacity = hi ? 0.95 : 0.26;
    const y = pad.t + i * rowH + 8;
    const bw = (val / maxVal) * plotW;

    svg += `<text x="${pad.l - 10}" y="${y + 18}" text-anchor="end" fill="${hi ? '#e6edf7' : '#66758f'}" font-size="11" font-weight="${hi ? '700' : '500'}">${run.name.slice(0, 34)}</text>`;
    svg += `<rect x="${pad.l}" y="${y}" width="${plotW}" height="28" rx="6" fill="#171f2e" />`;
    svg += `<rect x="${pad.l}" y="${y}" width="${bw}" height="28" rx="6" fill="${fill}" opacity="${opacity}" style="cursor:pointer" onclick='focusedId=${JSON.stringify(run.id)};renderAll()' />`;
    svg += `<text x="${pad.l + bw + 8}" y="${y + 18}" fill="${hi ? run.color : '#66758f'}" font-size="12" font-weight="700">${val.toFixed(1)} tok/s${bestP ? ` (C${bestP.concurrency})` : ""}</text>`;
  });
  svg += `</svg>`;
  el.innerHTML = svg;
}

function renderTable() {
  const tbody = document.getElementById("tableBody");
  tbody.innerHTML = "";
  DATA.runs.forEach(run => {
    const hi = isHighlighted(run);
    run.points.forEach(p => {
      const tr = document.createElement("tr");
      tr.className = "data-row " + (run.id === focusedId ? "focused" : (hi ? "" : "dimmed"));
      tr.onclick = () => { focusedId = run.id; renderAll(); };
      tr.innerHTML = `
        <td><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${run.color};margin-right:8px;"></span>${run.name}</td>
        <td>C${p.concurrency}</td>
        <td>${p.prompt_size}</td>
        <td>${p.response_size}</td>
        <td>${p.pp_tps.toFixed(1)}</td>
        <td><b>${p.tg_tps.toFixed(2)}</b></td>
        <td>${p.tg_req_tps.toFixed(2)}</td>
        <td>${p.peak_tps.toFixed(2)}</td>
      `;
      tbody.appendChild(tr);
    });
  });
}

function renderAll() {
  renderRecipeBar();
  renderKPIs();
  const concurrencies = [...new Set(DATA.runs.flatMap(r => r.points.filter(p => p.prompt_size === selectedPP).map(p => p.concurrency)))].sort((a,b) => a - b);
  renderLineChart(
    "chartAggDecode",
    concurrencies,
    c => `C${c}`,
    (r, c) => r.points.find(p => p.concurrency === c && p.prompt_size === selectedPP)?.tg_tps ?? null,
    "tok/s"
  );
  renderGroupedBarChart(
    "chartReqDecode",
    concurrencies,
    c => `C${c}`,
    (r, c) => r.points.find(p => p.concurrency === c && p.prompt_size === selectedPP)?.tg_req_tps ?? null,
    "tok/s/req"
  );
  renderLineChart(
    "chartPrefill",
    allPPs,
    pp => `${pp} tok`,
    (r, pp) => r.points.find(p => p.concurrency === 1 && p.prompt_size === pp)?.pp_tps ?? null,
    "tok/s"
  );
  renderPeakHorizontalBars();
  renderTable();
}

renderAll();
</script>
</body>
</html>
"""


def build_html(runs: list[dict], active_name: str | None = None, live_hint: str | None = None) -> str:
    live_id = None
    active_id = None
    for i, r in enumerate(runs):
        r["color"] = PALETTE[i % len(PALETTE)]
        if active_name and (r["name"] == active_name or r["id"] == active_name):
            active_id = r["id"]
    if live_hint:
        hint_l = live_hint.lower()
        # 1. Exact ID or name match first
        for r in runs:
            if r["id"].lower() == hint_l or r["name"].lower() == hint_l:
                live_id = r["id"]
                break
        # 2. Substring match on ID/name
        if not live_id:
            for r in runs:
                if hint_l in (r["id"] + " " + r["name"]).lower():
                    live_id = r["id"]
                    break
    if not active_id:
        active_id = live_id or (runs[0]["id"] if runs else None)
    payload = {"runs": runs, "active_id": active_id, "live_id": live_id}
    return HTML_TEMPLATE.replace("__BENCH_DATA_JSON__", json.dumps(payload, indent=2))


def collect_runs(run_specs: list[str], directory: str | None) -> list[dict]:
    runs = []
    for spec in run_specs:
        if "=" in spec:
            label, path = spec.split("=", 1)
        else:
            label, path = None, spec
        if os.path.isfile(path):
            runs.append(load_sparkrun_json(path, label=label))
    if directory and os.path.isdir(directory):
        for p in sorted(glob.glob(os.path.join(directory, "*.json"))):
            if any(r["source_file"] == os.path.basename(p) for r in runs):
                continue
            runs.append(load_sparkrun_json(p))
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive Web Benchmark Comparison Dashboard for sparkrun results")
    ap.add_argument("--run", action="append", default=[], help="Add a benchmark JSON as 'Label=path.json' or 'path.json'")
    ap.add_argument("--dir", default="", help="Directory of sparkrun JSON files to auto-load")
    ap.add_argument("--active", default="", help="Name or ID of the initially focused recipe")
    ap.add_argument("--live-port", type=int, default=8889, help="API port to probe for live backend badge")
    ap.add_argument("--state-dir", default="", help="Optional state directory containing active-profile & flare-rank0.pid")
    ap.add_argument("--out", default="", help="Write standalone HTML file to this path")
    ap.add_argument("--serve", action="store_true", help="Serve dashboard live over HTTP")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8890)
    args = ap.parse_args()

    if args.serve:
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                runs = collect_runs(args.run, args.dir or None)
                live = detect_live_backend(args.live_port, args.state_dir or None)
                html = build_html(runs, active_name=args.active or None, live_hint=live).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)

            def log_message(self, fmt: str, *a: Any) -> None:
                pass

        socketserver.TCPServer.allow_reuse_address = True
        with socketserver.TCPServer((args.host, args.port), Handler) as httpd:
            print(f"[dashboard] Serving live benchmark studio on http://{args.host}:{args.port}/")
            httpd.serve_forever()
    else:
        runs = collect_runs(args.run, args.dir or None)
        live = detect_live_backend(args.live_port, args.state_dir or None)
        html = build_html(runs, active_name=args.active or None, live_hint=live)
        out = args.out or "benchmark-dashboard.html"
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(html)
        print(f"[dashboard] Wrote {out} ({len(runs)} recipe(s))")


if __name__ == "__main__":
    main()
