/**
 * EvKAN-Attn Interactive Workbench Application Controller (Vanilla ES Module).
 */

import { parseFormula } from "./parser.js";
import { renderParetoChart, renderSplineChart } from "./charts.js";

const EXAMPLES_BY_TASK = {
  matbench_steels: [
    "Fe0.70Cr0.12Ni0.10Co0.05Mo0.02C0.01",
    "Fe0.80Cr0.14Ni0.04Mo0.01Si0.01",
    "Al0.0291Si0.0801Ti0.0193V0.0038Cr0.0113Mn0.0004Fe0.6516Co0.092Ni0.0984Mo0.0141",
  ],
  matbench_expt_gap: [
    "CuInSe2",
    "Cu2ZnSnS4",
    "BaSnO3",
    "Sb4MoN4",
    "SiO2",
  ],
};

const TIER_LABELS = {
  low: "LOW RISK",
  moderate: "MOD RISK",
  high: "HIGH RISK",
  unknown: "UNKNOWN",
};

const state = {
  apiOnline: false,
  task: "matbench_steels",
  steelMode: "maximize",
  weights: { hhi_reserve: 0.4, scarcity: 0.3, toxicity: 0.3 },
  elementsDb: null,
  paretoSteels: null,
  paretoGap: null,
  splinesSteels: null,
  splinesGap: null,
  sortField: "rank",
  sortAsc: true,
  selectedFormulaKey: null,
  selectedCandidate: null,
  activePrediction: null,
  parsedCurrent: null,
};

const el = (id) => document.getElementById(id);

function getNormalizedWeights() {
  const sum = state.weights.hhi_reserve + state.weights.scarcity + state.weights.toxicity;
  if (sum <= 0) {
    return { hhi_reserve: 0.4, scarcity: 0.3, toxicity: 0.3 };
  }
  return {
    hhi_reserve: state.weights.hhi_reserve / sum,
    scarcity: state.weights.scarcity / sum,
    toxicity: state.weights.toxicity / sum,
  };
}

/**
 * Compute S(x) = sum_i f_i * S(e_i) matching src/design/sustainability.py cleanly.
 */
function scoreCompositionLocal(pairs) {
  const dbEls = state.elementsDb?.elements || {};
  const wIn = state.weights;
  let total = 0;
  const missingAll = new Set();
  const elements = [];

  for (const [sym, frac] of pairs) {
    const info = dbEls[sym];
    if (!info) {
      missingAll.add("unknown_element");
      elements.push({
        symbol: sym,
        fraction: frac,
        element_score: 0,
        supply_risk_tier: "unknown",
        toxicity_flag: "unknown",
        missing_fields: ["hhi_reserve", "scarcity", "toxicity"],
      });
      continue;
    }

    const comps = {
      hhi_reserve: info.supply_risk_norm,
      scarcity: info.scarcity_norm,
      toxicity: info.toxicity_norm,
    };
    let wSum = 0;
    let weighted = 0;
    const missingFields = [];

    for (const [k, v] of Object.entries(comps)) {
      const wk = Math.max(0, Number(wIn[k] ?? 0));
      if (v === null || v === undefined) {
        missingFields.push(k);
        continue;
      }
      weighted += wk * Number(v);
      wSum += wk;
    }

    const eScore = wSum > 0 ? weighted / wSum : 0;
    total += frac * eScore;
    missingFields.forEach((m) => missingAll.add(m));

    elements.push({
      symbol: sym,
      fraction: frac,
      element_score: Number(eScore.toFixed(6)),
      supply_risk_tier: info.supply_risk_tier || "unknown",
      toxicity_flag: info.toxicity_flag || "unknown",
      missing_fields: missingFields,
    });
  }

  return {
    sustainability_score: total,
    missing_fields_present: Array.from(missingAll).sort(),
    elements,
  };
}

function getAllPrecomputedForTask(task) {
  if (task === "matbench_steels" && state.paretoSteels) {
    const maxList = state.paretoSteels.modes?.maximize?.candidates || state.paretoSteels.candidates || [];
    const tgtList = state.paretoSteels.modes?.target?.candidates || [];
    return [...maxList, ...tgtList];
  }
  if (task === "matbench_expt_gap" && state.paretoGap) {
    return state.paretoGap.candidates || [];
  }
  return [];
}

function findPrecomputedCandidate(parsed, task) {
  const pool = getAllPrecomputedForTask(task);
  if (!parsed || pool.length === 0) return null;
  const targetDict = Object.fromEntries(parsed.pairs);

  for (const cand of pool) {
    const cPairs = (cand.elements || []).map((e) => [e.symbol, Number(e.fraction)]);
    const allSyms = new Set([...Object.keys(targetDict), ...cPairs.map(([s]) => s)]);
    let l1 = 0;
    const cDict = Object.fromEntries(cPairs);
    for (const s of allSyms) {
      l1 += Math.abs((targetDict[s] || 0) - (cDict[s] || 0));
    }
    if (0.5 * l1 < 1e-3) {
      return cand;
    }
  }
  return null;
}

function renderElementTags(elements) {
  const grid = el("element-tags-grid");
  grid.innerHTML = "";
  for (const item of elements) {
    const tier = item.supply_risk_tier || "unknown";
    const card = document.createElement("div");
    card.className = `elem-tag tier-${tier}`;

    const top = document.createElement("div");
    top.className = "elem-tag-top";
    top.innerHTML = `<span>${item.symbol} (${(item.fraction * 100).toFixed(2)}%)</span><span class="elem-tier-label">${TIER_LABELS[tier] || "UNKNOWN"}</span>`;

    const bot = document.createElement("div");
    bot.className = "tiny-text";
    const toxTxt = `Toxicity: ${item.toxicity_flag}`;
    const missTxt = item.missing_fields?.length ? ` · Missing: ${item.missing_fields.join(",")}` : "";
    bot.textContent = `${toxTxt} · S=${Number(item.element_score).toFixed(2)}${missTxt}`;

    card.append(top, bot);
    grid.appendChild(card);
  }
}

function renderDashboard(resultObj, isPrecomputedOffline = false) {
  const loadEl = el("results-loading");
  const emptyEl = el("results-empty");
  const errEl = el("results-error");
  const contentEl = el("results-content");

  loadEl.classList.add("hidden");
  emptyEl.classList.add("hidden");
  errEl.classList.add("hidden");

  if (!resultObj) {
    contentEl.classList.add("hidden");
    emptyEl.classList.remove("hidden");
    el("result-provenance-badges").innerHTML = "";
    return;
  }

  contentEl.classList.remove("hidden");
  const isSteel = resultObj.task === "matbench_steels";
  const units = isSteel ? "MPa" : "eV";

  // Badges
  const badgeRow = el("result-provenance-badges");
  badgeRow.innerHTML = "";
  const addChip = (text) => {
    const span = document.createElement("span");
    span.className = "chip";
    span.textContent = text;
    badgeRow.appendChild(span);
  };
  addChip(isPrecomputedOffline ? "Offline Precomputed Cache" : "Live EvKAN-Attn API");
  if (resultObj.in_training_data !== undefined) {
    addChip(resultObj.in_training_data ? "Matches Training Set" : "Novel Composition");
  }
  if (!isSteel && resultObj.charge_neutral !== undefined && resultObj.charge_neutral !== null) {
    addChip(resultObj.charge_neutral ? "SMACT Charge Neutral" : "Non-Neutral Oxidation Check");
  }

  // KPI cards
  const hasPred = resultObj.y_pred !== null && resultObj.y_pred !== undefined;
  el("kpi-prop-label").textContent = isSteel ? "Predicted Yield Strength" : "Predicted Solar Band Gap";
  el("kpi-prop-value").textContent = hasPred ? `${Number(resultObj.y_pred).toFixed(isSteel ? 1 : 3)} ${units}` : "Unavailable (Offline)";
  el("kpi-prop-meta").textContent = hasPred
    ? `Normalized: ${resultObj.normalized_formula || resultObj.formula}`
    : "Start the FastAPI backend to evaluate arbitrary unknown formulas.";

  el("kpi-sust-value").textContent = Number(resultObj.sustainability_score).toFixed(4);
  const wNorm = getNormalizedWeights();
  el("kpi-sust-meta").textContent = `Weights HHI ${(wNorm.hhi_reserve * 100).toFixed(0)}% / Scarcity ${(wNorm.scarcity * 100).toFixed(0)}% / Tox ${(wNorm.toxicity * 100).toFixed(0)}%`;

  // Two separate uncertainty gauges
  const ale = Number(resultObj.aleatoric_std ?? 0);
  const epi = Number(resultObj.epistemic_std ?? 0);
  const meterCap = isSteel ? 300.0 : 1.5;

  el("ale-value").textContent = hasPred ? `${ale.toFixed(isSteel ? 1 : 3)} ${units}` : "Unavailable";
  el("epi-value").textContent = hasPred ? `${epi.toFixed(isSteel ? 1 : 3)} ${units}` : "Unavailable";

  const alePct = hasPred ? Math.min(100, Math.round((ale / meterCap) * 100)) : 0;
  const epiPct = hasPred ? Math.min(100, Math.round((epi / meterCap) * 100)) : 0;

  el("ale-meter-fill").style.width = `${alePct}%`;
  el("ale-meter-track").setAttribute("aria-valuenow", String(alePct));

  el("epi-meter-fill").style.width = `${epiPct}%`;
  el("epi-meter-track").setAttribute("aria-valuenow", String(epiPct));

  renderElementTags(resultObj.elements || []);
}

function showDashboardError(message) {
  el("results-loading").classList.add("hidden");
  el("results-empty").classList.add("hidden");
  el("results-content").classList.add("hidden");
  const errEl = el("results-error");
  errEl.textContent = message;
  errEl.classList.remove("hidden");
}

function syncComposerValidation() {
  const raw = el("formula-input").value;
  const msgEl = el("composer-validation");
  const fracEl = el("composer-fractions-text");
  try {
    const parsed = parseFormula(raw);
    state.parsedCurrent = parsed;
    msgEl.className = "validation-msg is-ok";
    msgEl.textContent = `Valid formula (${parsed.elements.length} element${parsed.elements.length > 1 ? "s" : ""}).`;
    fracEl.textContent = parsed.pairs
      .map(([sym, fr]) => `${sym}: ${(fr * 100).toFixed(2)}%`)
      .join(" | ");
    return parsed;
  } catch (err) {
    state.parsedCurrent = null;
    msgEl.className = "validation-msg is-error";
    msgEl.textContent = err.message;
    fracEl.textContent = "—";
    return null;
  }
}

async function evaluateCurrentFormula() {
  const parsed = syncComposerValidation();
  if (!parsed) {
    showDashboardError("Fix the formula syntax error in the Formula Composer before evaluating.");
    return;
  }

  const rawFormula = el("formula-input").value.trim();

  if (!state.apiOnline) {
    const cached = findPrecomputedCandidate(parsed, state.task);
    const localSust = scoreCompositionLocal(parsed.pairs);
    if (cached) {
      const merged = {
        ...cached,
        y_pred: cached.predicted_value,
        normalized_formula: cached.normalized_formula || parsed.normalizedFormula,
        sustainability_score: localSust.sustainability_score,
        elements: localSust.elements,
      };
      state.activePrediction = merged;
      renderDashboard(merged, true);
    } else {
      state.activePrediction = {
        task: state.task,
        formula: rawFormula,
        normalized_formula: parsed.normalizedFormula,
        y_pred: null,
        aleatoric_std: null,
        epistemic_std: null,
        sustainability_score: localSust.sustainability_score,
        elements: localSust.elements,
      };
      renderDashboard(state.activePrediction, true);
      el("results-error").textContent =
        `API unreachable (Offline Mode active). Formula "${rawFormula}" is not in the precomputed Pareto cache; showing exact parsed stoichiometry and live sustainability breakdown without a fabricated prediction.`;
      el("results-error").classList.remove("hidden");
    }
    return;
  }

  el("results-error").classList.add("hidden");
  el("results-content").classList.add("hidden");
  el("results-empty").classList.add("hidden");
  el("results-loading").classList.remove("hidden");

  try {
    const resp = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        formula: rawFormula,
        task: state.task,
        weights: getNormalizedWeights(),
      }),
    });
    const payload = await resp.json();
    if (!resp.ok) {
      throw new Error(payload.detail || `Server error (${resp.status})`);
    }
    state.activePrediction = payload;
    renderDashboard(payload, false);
  } catch (err) {
    // Graceful switch to offline evaluation if backend dropped
    state.apiOnline = false;
    updateApiBanner();
    evaluateCurrentFormula();
  }
}

function getRescoredParetoCandidates() {
  const isSteel = state.task === "matbench_steels";
  let rawList = [];
  if (isSteel && state.paretoSteels) {
    rawList = state.paretoSteels.modes?.[state.steelMode]?.candidates || state.paretoSteels.candidates || [];
  } else if (!isSteel && state.paretoGap) {
    rawList = state.paretoGap.candidates || [];
  }

  return rawList.map((cand) => {
    const pairs = (cand.elements || []).map((e) => [e.symbol, Number(e.fraction)]);
    const rescored = state.elementsDb ? scoreCompositionLocal(pairs) : null;
    return {
      ...cand,
      sustainability_score: rescored ? Number(rescored.sustainability_score.toFixed(5)) : cand.sustainability_score,
      elements: rescored ? rescored.elements : cand.elements,
    };
  });
}

function getFilteredAndSortedCandidates() {
  const all = getRescoredParetoCandidates();
  if (all.length === 0) return [];

  // Update epistemic filter slider ceiling
  const maxEpiInPool = Math.max(...all.map((c) => c.epistemic_std), 1e-6);
  const sliderPct = Number(el("filter-max-epi").value);
  const maxEpiThresh = (sliderPct / 100) * maxEpiInPool * 1.01;
  el("filter-max-epi-out").value = sliderPct >= 100
    ? "All"
    : `<= ${maxEpiThresh.toFixed(state.task === "matbench_steels" ? 0 : 2)}`;

  const query = el("filter-search").value.trim().toLowerCase();
  const hideHighRisk = el("filter-no-high-risk").checked;
  const novelOnly = el("filter-novel-only").checked;

  const filtered = all.filter((c) => {
    if (query) {
      const hay = `${c.formula} ${c.reduced_formula || ""} ${(c.elements || []).map((e) => e.symbol).join(" ")}`.toLowerCase();
      if (!hay.includes(query)) return false;
    }
    if (sliderPct < 100 && c.epistemic_std > maxEpiThresh) return false;
    if (hideHighRisk) {
      const hasHigh = (c.elements || []).some(
        (e) => e.supply_risk_tier === "high" || e.toxicity_flag === "high",
      );
      if (hasHigh) return false;
    }
    if (novelOnly && c.in_training_data) return false;
    return true;
  });

  const field = state.sortField;
  const dir = state.sortAsc ? 1 : -1;
  filtered.sort((a, b) => {
    const va = a[field];
    const vb = b[field];
    if (typeof va === "string") return va.localeCompare(vb) * dir;
    return ((Number(va) || 0) - (Number(vb) || 0)) * dir;
  });
  return filtered;
}

function selectParetoCandidate(cand) {
  state.selectedFormulaKey = cand.formula;
  state.selectedCandidate = cand;
  el("formula-input").value = cand.formula || cand.normalized_formula;
  syncComposerValidation();

  if (state.apiOnline) {
    evaluateCurrentFormula();
  } else {
    const localSust = state.parsedCurrent ? scoreCompositionLocal(state.parsedCurrent.pairs) : null;
    const obj = {
      ...cand,
      y_pred: cand.predicted_value,
      sustainability_score: localSust ? localSust.sustainability_score : cand.sustainability_score,
      elements: localSust ? localSust.elements : cand.elements,
    };
    state.activePrediction = obj;
    renderDashboard(obj, true);
  }
  renderParetoExplorer();
}

function renderParetoExplorer() {
  const isSteel = state.task === "matbench_steels";
  el("steel-mode-wrap").classList.toggle("hidden", !isSteel);
  el("th-pred-label").textContent = isSteel ? "Yield Strength (MPa)" : "Band Gap (eV)";

  const candidates = getFilteredAndSortedCandidates();
  renderParetoChart(el("pareto-canvas"), candidates, {
    task: state.task,
    steelMode: state.steelMode,
    selectedFormulaKey: state.selectedFormulaKey,
    tooltipEl: el("pareto-tooltip"),
    onSelect: selectParetoCandidate,
  });

  const emptyEl = el("pareto-empty");
  const tableWrap = el("pareto-table-wrap");
  const tbody = el("pareto-tbody");
  tbody.innerHTML = "";

  if (candidates.length === 0) {
    emptyEl.classList.remove("hidden");
    tableWrap.classList.add("hidden");
    return;
  }
  emptyEl.classList.add("hidden");
  tableWrap.classList.remove("hidden");

  for (const c of candidates) {
    const tr = document.createElement("tr");
    tr.tabIndex = 0;
    if (c.formula === state.selectedFormulaKey) {
      tr.classList.add("is-selected");
    }
    const predTxt = isSteel ? `${c.predicted_value.toFixed(1)}` : `${c.predicted_value.toFixed(3)}`;
    const errTxt = isSteel && state.steelMode === "maximize" ? "—" : `${c.target_error.toFixed(isSteel ? 1 : 4)}`;
    const epiTxt = `${c.epistemic_std.toFixed(isSteel ? 1 : 3)}`;
    const provTxt = c.in_training_data ? "In training" : "Novel (unvalidated)";

    tr.innerHTML =
      `<td class="mono">${c.rank}</td>` +
      `<td class="mono">${c.formula}</td>` +
      `<td class="mono">${predTxt}</td>` +
      `<td class="mono">${errTxt}</td>` +
      `<td class="mono">${epiTxt}</td>` +
      `<td class="mono">${c.sustainability_score.toFixed(4)}</td>` +
      `<td>${provTxt}</td>`;

    tr.addEventListener("click", () => selectParetoCandidate(c));
    tr.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        selectParetoCandidate(c);
      }
    });
    tbody.appendChild(tr);
  }
}

function renderSplineExplorer() {
  const data = state.task === "matbench_steels" ? state.splinesSteels : state.splinesGap;
  el("splines-task-chip").textContent = state.task;
  if (!data) {
    el("splines-caveat").textContent = "Spline curve data not loaded.";
    return;
  }
  el("splines-caveat").textContent = data.caveat;

  const modFilter = el("spline-module-filter").value;
  const curves = (data.curves || []).filter(
    (c) => modFilter === "all" || c.module === modFilter,
  );

  const selectEl = el("spline-curve-select");
  const prevId = selectEl.value;
  selectEl.innerHTML = "";
  for (const c of curves) {
    const opt = document.createElement("option");
    opt.value = c.id;
    opt.textContent = `${c.id} (${c.out_label}, L1=${c.l1_importance.toFixed(3)})`;
    selectEl.appendChild(opt);
  }
  const activeCurve = curves.find((c) => c.id === prevId) || curves[0] || null;
  if (activeCurve) {
    selectEl.value = activeCurve.id;
  }

  renderSplineChart(el("spline-canvas"), activeCurve, el("spline-tooltip"));

  const dl = el("spline-meta-dl");
  dl.innerHTML = "";
  if (activeCurve) {
    const rows = [
      ["Edge ID", activeCurve.id],
      ["Module", activeCurve.module],
      ["Layer", String(activeCurve.layer_idx)],
      ["Output Target", activeCurve.out_label],
      ["L1 Importance", activeCurve.l1_importance.toFixed(4)],
      ["Min / Max ϕ(x)", `${Math.min(...activeCurve.y).toFixed(3)} / ${Math.max(...activeCurve.y).toFixed(3)}`],
    ];
    for (const [k, v] of rows) {
      dl.innerHTML += `<dt>${k}</dt><dd class="mono">${v}</dd>`;
    }
  }

  const listEl = el("spline-edge-list");
  listEl.innerHTML = "";
  for (const c of curves.slice(0, 12)) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.role = "option";
    btn.className = `edge-item${activeCurve && c.id === activeCurve.id ? " is-active" : ""}`;
    btn.innerHTML = `<span class="mono">${c.id}</span><span>${c.l1_importance.toFixed(3)}</span>`;
    btn.addEventListener("click", () => {
      selectEl.value = c.id;
      renderSplineExplorer();
    });
    listEl.appendChild(btn);
  }
}

function updateExamples() {
  const wrap = el("example-chips");
  wrap.innerHTML = "";
  for (const f of EXAMPLES_BY_TASK[state.task] || []) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn mono";
    btn.textContent = f.length > 26 ? `${f.slice(0, 24)}…` : f;
    btn.title = f;
    btn.addEventListener("click", () => {
      el("formula-input").value = f;
      evaluateCurrentFormula();
    });
    wrap.appendChild(btn);
  }
}

function updateApiBanner() {
  const pill = el("api-status-pill");
  const text = el("api-status-text");
  const banner = el("offline-banner");
  if (state.apiOnline) {
    pill.className = "status-pill status-online";
    text.textContent = "API Online (Live Inference)";
    banner.classList.add("hidden");
  } else {
    pill.className = "status-pill status-offline";
    text.textContent = "Offline Mode (Precomputed)";
    banner.classList.remove("hidden");
  }
}

async function checkApiHealth() {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 1600);
  try {
    const resp = await fetch("/health", { signal: ctrl.signal });
    clearTimeout(timer);
    if (resp.ok) {
      const info = await resp.json();
      state.apiOnline = info.status === "ok";
    } else {
      state.apiOnline = false;
    }
  } catch {
    clearTimeout(timer);
    state.apiOnline = false;
  }
  updateApiBanner();
}

function syncWeightsUI() {
  const h = Number(el("w-hhi").value);
  const s = Number(el("w-scarcity").value);
  const t = Number(el("w-toxicity").value);
  const sum = h + s + t;
  state.weights = { hhi_reserve: h, scarcity: s, toxicity: t };

  const pct = (v) => (sum > 0 ? `${Math.round((v / sum) * 100)}%` : "0%");
  el("w-hhi-out").value = pct(h);
  el("w-scarcity-out").value = pct(s);
  el("w-toxicity-out").value = pct(t);

  // Re-score active prediction sustainably live if present
  if (state.activePrediction && state.parsedCurrent && state.elementsDb) {
    const rescored = scoreCompositionLocal(state.parsedCurrent.pairs);
    state.activePrediction.sustainability_score = rescored.sustainability_score;
    state.activePrediction.elements = rescored.elements;
    renderDashboard(state.activePrediction, !state.apiOnline);
  }
  renderParetoExplorer();
}

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("evkan_theme", theme);
  const btn = el("theme-toggle-btn");
  btn.textContent = theme === "dark" ? "Light Theme" : "Dark Theme";
  btn.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
  renderParetoExplorer();
  renderSplineExplorer();
}

function switchTab(tabName) {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    const active = panel.id === `panel-${tabName}`;
    panel.classList.toggle("hidden", !active);
    panel.classList.toggle("is-active", active);
  });
  if (tabName === "splines") {
    renderSplineExplorer();
  } else if (tabName === "workbench") {
    renderParetoExplorer();
  }
}

async function loadStaticJson(path) {
  const resp = await fetch(path);
  if (!resp.ok) throw new Error(`Failed to load ${path}`);
  return resp.json();
}

function bindEvents() {
  // Navigation tabs (with WAI-ARIA Left/Right arrow keyboard navigation)
  const tabs = Array.from(document.querySelectorAll(".nav-tab"));
  tabs.forEach((btn, idx) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    btn.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
        ev.preventDefault();
        const nextIdx = (idx + (ev.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
        tabs[nextIdx].focus();
        switchTab(tabs[nextIdx].dataset.tab);
      }
    });
  });

  // Theme toggle
  el("theme-toggle-btn").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    setTheme(cur === "dark" ? "light" : "dark");
  });

  // Retry API health
  el("retry-api-btn").addEventListener("click", async () => {
    await checkApiHealth();
    if (state.apiOnline) evaluateCurrentFormula();
  });

  // Task selector
  document.querySelectorAll('input[name="task-selector"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      state.task = radio.value;
      el("composer-task-chip").textContent =
        state.task === "matbench_steels" ? "Steels Surrogate" : "Solar Gap Surrogate";
      el("formula-input").value = EXAMPLES_BY_TASK[state.task][0];
      state.selectedFormulaKey = null;
      updateExamples();
      renderParetoExplorer();
      renderSplineExplorer();
      evaluateCurrentFormula();
    });
  });

  // Composer live validation & submit
  el("formula-input").addEventListener("input", syncComposerValidation);
  el("composer-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    evaluateCurrentFormula();
  });

  // Sustainability sliders
  ["w-hhi", "w-scarcity", "w-toxicity"].forEach((id) => {
    el(id).addEventListener("input", syncWeightsUI);
  });
  el("reset-weights-btn").addEventListener("click", () => {
    el("w-hhi").value = "40";
    el("w-scarcity").value = "30";
    el("w-toxicity").value = "30";
    syncWeightsUI();
  });

  // Pareto controls & sorting
  el("steel-mode-select").addEventListener("change", (ev) => {
    state.steelMode = ev.target.value;
    state.selectedFormulaKey = null;
    renderParetoExplorer();
  });
  ["filter-search", "filter-max-epi", "filter-no-high-risk", "filter-novel-only"].forEach((id) => {
    el(id).addEventListener("input", renderParetoExplorer);
    el(id).addEventListener("change", renderParetoExplorer);
  });
  document.querySelectorAll(".sort-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const f = btn.dataset.sort;
      if (state.sortField === f) {
        state.sortAsc = !state.sortAsc;
      } else {
        state.sortField = f;
        state.sortAsc = f !== "predicted_value";
      }
      document.querySelectorAll(".sort-btn").forEach((b) => {
        b.setAttribute(
          "aria-sort",
          b === btn ? (state.sortAsc ? "ascending" : "descending") : "none",
        );
      });
      renderParetoExplorer();
    });
  });

  // Splines viewer controls
  el("spline-module-filter").addEventListener("change", renderSplineExplorer);
  el("spline-curve-select").addEventListener("change", renderSplineExplorer);

  // Responsive canvas redraw on resize
  window.addEventListener("resize", () => {
    renderParetoExplorer();
    renderSplineExplorer();
  });
}

async function init() {
  const savedTheme = localStorage.getItem("evkan_theme") || "light";
  document.documentElement.setAttribute("data-theme", savedTheme);
  el("theme-toggle-btn").textContent = savedTheme === "dark" ? "Light Theme" : "Dark Theme";
  el("theme-toggle-btn").setAttribute("aria-pressed", savedTheme === "dark" ? "true" : "false");

  bindEvents();
  updateExamples();
  syncComposerValidation();

  try {
    const [els, pSteels, pGap, sSteels, sGap] = await Promise.all([
      loadStaticJson("./data/elements.json"),
      loadStaticJson("./data/pareto_steels.json"),
      loadStaticJson("./data/pareto_gap.json"),
      loadStaticJson("./data/splines_steels.json"),
      loadStaticJson("./data/splines_gap.json"),
    ]);
    state.elementsDb = els;
    state.paretoSteels = pSteels;
    state.paretoGap = pGap;
    state.splinesSteels = sSteels;
    state.splinesGap = sGap;
  } catch (err) {
    showDashboardError(
      "Could not load ./data JSON files. Launch with FastAPI (uvicorn src.api.app:app) or an HTTP server rather than file://.",
    );
  }

  await checkApiHealth();
  renderParetoExplorer();
  renderSplineExplorer();
  await evaluateCurrentFormula();
}

init();
