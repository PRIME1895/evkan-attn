/**
 * Pure Canvas 2D charting utilities (zero external chart dependencies).
 * Provides HiDPI rendering, interactive hit-testing, and dark/light theme support.
 */

function readThemeColors(canvas) {
  const styles = getComputedStyle(document.documentElement);
  return {
    bg: styles.getPropertyValue("--surface").trim() || "#ffffff",
    surfaceAlt: styles.getPropertyValue("--surface-alt").trim() || "#eef2f7",
    text: styles.getPropertyValue("--text").trim() || "#0f172a",
    muted: styles.getPropertyValue("--text-muted").trim() || "#475569",
    border: styles.getPropertyValue("--border").trim() || "#cbd5e1",
    accent: styles.getPropertyValue("--accent").trim() || "#1d4ed8",
    epi: styles.getPropertyValue("--epi-color").trim() || "#7c3aed",
  };
}

function prepareCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(300, Math.round(rect.width || canvas.parentElement?.clientWidth || 680));
  const cssH = Math.max(260, Math.round(rect.height || 360));
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width: cssW, height: cssH };
}

function lerpColorStops(t) {
  // Perceptually ordered 3-stop palette: navy (#1e3a8a) -> teal (#0891b2) -> amber (#f59e0b)
  const clamped = Math.max(0, Math.min(1, t));
  let c0, c1, u;
  if (clamped < 0.5) {
    c0 = [30, 58, 138];
    c1 = [8, 145, 178];
    u = clamped * 2;
  } else {
    c0 = [8, 145, 178];
    c1 = [245, 158, 11];
    u = (clamped - 0.5) * 2;
  }
  const r = Math.round(c0[0] + (c1[0] - c0[0]) * u);
  const g = Math.round(c0[1] + (c1[1] - c0[1]) * u);
  const b = Math.round(c0[2] + (c1[2] - c0[2]) * u);
  return `rgb(${r}, ${g}, ${b})`;
}

/**
 * Interactive Pareto scatter renderer supporting hover + click selection.
 */
export function renderParetoChart(canvas, candidates, options) {
  const {
    task,
    steelMode = "maximize",
    selectedFormulaKey = null,
    tooltipEl = null,
    onSelect = null,
  } = options;

  const colors = readThemeColors(canvas);
  const { ctx, width, height } = prepareCanvas(canvas);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, width, height);

  if (!candidates || candidates.length === 0) {
    ctx.fillStyle = colors.muted;
    ctx.font = "600 14px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("No candidates match active filters.", width / 2, height / 2);
    canvas._paretoHits = [];
    return;
  }

  const useTargetErr = !(task === "matbench_steels" && steelMode === "maximize");
  const yField = useTargetErr ? "target_error" : "predicted_value";
  const yLabel =
    task === "matbench_steels"
      ? steelMode === "maximize"
        ? "Predicted Yield Strength (MPa)"
        : "|Predicted - 2000 MPa| (MPa)"
      : "|Predicted Gap - 1.34 eV| (eV)";
  const unitStr = task === "matbench_steels" ? "MPa" : "eV";

  const pad = { left: 66, right: 86, top: 24, bottom: 52 };
  const plotW = Math.max(80, width - pad.left - pad.right);
  const plotH = Math.max(80, height - pad.top - pad.bottom);

  const xs = candidates.map((c) => c.sustainability_score);
  const ys = candidates.map((c) => c[yField]);
  const epis = candidates.map((c) => c.epistemic_std);

  let xMin = Math.min(...xs);
  let xMax = Math.max(...xs);
  let yMin = Math.min(...ys);
  let yMax = Math.max(...ys);
  const epiMin = Math.min(...epis);
  const epiMax = Math.max(...epis);

  const xSpan = Math.max(1e-4, xMax - xMin);
  const ySpan = Math.max(1e-4, yMax - yMin);
  xMin -= xSpan * 0.08;
  xMax += xSpan * 0.08;
  yMin = Math.max(useTargetErr ? 0 : -Infinity, yMin - ySpan * 0.08);
  yMax += ySpan * 0.08;

  const mapX = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
  const mapY = (y) => pad.top + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

  // Grid & axes
  ctx.strokeStyle = colors.border;
  ctx.lineWidth = 1;
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillStyle = colors.muted;

  const nTicks = 5;
  for (let i = 0; i <= nTicks; i += 1) {
    const frac = i / nTicks;
    const gx = pad.left + frac * plotW;
    const gy = pad.top + plotH - frac * plotH;

    ctx.beginPath();
    ctx.moveTo(gx, pad.top);
    ctx.lineTo(gx, pad.top + plotH);
    ctx.strokeStyle = colors.border;
    ctx.globalAlpha = 0.4;
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(pad.left, gy);
    ctx.lineTo(pad.left + plotW, gy);
    ctx.stroke();
    ctx.globalAlpha = 1;

    const xv = xMin + frac * (xMax - xMin);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(xv.toFixed(3), gx, pad.top + plotH + 6);

    const yv = yMin + frac * (yMax - yMin);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(yv >= 100 ? yv.toFixed(0) : yv.toFixed(2), pad.left - 8, gy);
  }

  // Border frame
  ctx.strokeStyle = colors.border;
  ctx.lineWidth = 1.25;
  ctx.strokeRect(pad.left, pad.top, plotW, plotH);

  // Axis labels
  ctx.fillStyle = colors.text;
  ctx.font = "600 12px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("Weighted Sustainability Score S(x) (lower is better)", pad.left + plotW / 2, height - 6);

  ctx.save();
  ctx.translate(15, pad.top + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();

  // Points & hit targets
  const hits = [];
  for (const cand of candidates) {
    const px = mapX(cand.sustainability_score);
    const py = mapY(cand[yField]);
    const tEpi = epiMax > epiMin ? (cand.epistemic_std - epiMin) / (epiMax - epiMin) : 0.5;
    const isSelected = selectedFormulaKey && cand.formula === selectedFormulaKey;

    if (isSelected) {
      ctx.beginPath();
      ctx.arc(px, py, 10, 0, Math.PI * 2);
      ctx.strokeStyle = colors.accent;
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(px, py, isSelected ? 6.5 : 5.5, 0, Math.PI * 2);
    ctx.fillStyle = lerpColorStops(tEpi);
    ctx.fill();
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = colors.text;
    ctx.stroke();

    hits.push({ px, py, cand });
  }
  canvas._paretoHits = hits;

  // Colorbar on right margin
  const barX = pad.left + plotW + 16;
  const barW = 14;
  const barH = plotH;
  for (let row = 0; row < barH; row += 1) {
    const t = 1 - row / Math.max(1, barH - 1);
    ctx.fillStyle = lerpColorStops(t);
    ctx.fillRect(barX, pad.top + row, barW, 2);
  }
  ctx.strokeStyle = colors.border;
  ctx.strokeRect(barX, pad.top, barW, barH);

  ctx.fillStyle = colors.muted;
  ctx.font = "10.5px ui-monospace, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(epiMax >= 10 ? epiMax.toFixed(1) : epiMax.toFixed(2), barX + barW + 5, pad.top);
  ctx.textBaseline = "bottom";
  ctx.fillText(epiMin >= 10 ? epiMin.toFixed(1) : epiMin.toFixed(2), barX + barW + 5, pad.top + barH);

  ctx.save();
  ctx.translate(barX + barW + 42, pad.top + barH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillStyle = colors.text;
  ctx.font = "600 11px system-ui, sans-serif";
  ctx.fillText(`Epistemic σ (${unitStr})`, 0, 0);
  ctx.restore();

  // Attach interactive pointer handlers once
  if (!canvas._paretoBound) {
    canvas._paretoBound = true;

    const findNearest = (clientX, clientY) => {
      const rect = canvas.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      let best = null;
      let bestD2 = 16 * 16;
      for (const h of canvas._paretoHits || []) {
        const dx = h.px - x;
        const dy = h.py - y;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
          bestD2 = d2;
          best = h;
        }
      }
      return best;
    };

    canvas.addEventListener("pointermove", (ev) => {
      const hit = findNearest(ev.clientX, ev.clientY);
      const tt = canvas._tooltipEl;
      if (!tt) return;
      if (!hit) {
        tt.classList.add("hidden");
        return;
      }
      const c = hit.cand;
      const u = canvas._unitStr || "";
      tt.innerHTML =
        `<strong>${c.formula}</strong><br>` +
        `Pred: ${c.predicted_value.toFixed(3)} ${u}<br>` +
        `&sigma;<sub>epi</sub>: ${c.epistemic_std.toFixed(3)} ${u}<br>` +
        `S(x): ${c.sustainability_score.toFixed(4)}`;
      tt.style.left = `${Math.min(hit.px + 12, canvas.clientWidth - 220)}px`;
      tt.style.top = `${Math.max(8, hit.py - 18)}px`;
      tt.classList.remove("hidden");
    });

    canvas.addEventListener("pointerleave", () => {
      canvas._tooltipEl?.classList.add("hidden");
    });

    canvas.addEventListener("click", (ev) => {
      const hit = findNearest(ev.clientX, ev.clientY);
      if (hit && canvas._onSelect) {
        canvas._onSelect(hit.cand);
      }
    });
  }
  canvas._tooltipEl = tooltipEl;
  canvas._unitStr = unitStr;
  canvas._onSelect = onSelect;
}

/**
 * Interactive 1D B-Spline activation curve renderer with hover crosshair.
 */
export function renderSplineChart(canvas, curve, tooltipEl) {
  const colors = readThemeColors(canvas);
  const { ctx, width, height } = prepareCanvas(canvas);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, width, height);

  if (!curve || !curve.x || curve.x.length === 0) {
    ctx.fillStyle = colors.muted;
    ctx.font = "600 14px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Select a learned B-spline edge to view curve.", width / 2, height / 2);
    return;
  }

  const xs = curve.x;
  const ys = curve.y;
  const pad = { left: 62, right: 24, top: 24, bottom: 48 };
  const plotW = Math.max(80, width - pad.left - pad.right);
  const plotH = Math.max(80, height - pad.top - pad.bottom);

  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  let yMin = Math.min(...ys);
  let yMax = Math.max(...ys);
  const ySpan = Math.max(1e-3, yMax - yMin);
  yMin -= ySpan * 0.12;
  yMax += ySpan * 0.12;

  const mapX = (x) => pad.left + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * plotW;
  const mapY = (y) => pad.top + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

  // Grid lines
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillStyle = colors.muted;
  for (let i = 0; i <= 4; i += 1) {
    const f = i / 4;
    const gx = pad.left + f * plotW;
    const gy = pad.top + plotH - f * plotH;
    ctx.beginPath();
    ctx.moveTo(gx, pad.top);
    ctx.lineTo(gx, pad.top + plotH);
    ctx.strokeStyle = colors.border;
    ctx.globalAlpha = 0.35;
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(pad.left, gy);
    ctx.lineTo(pad.left + plotW, gy);
    ctx.stroke();
    ctx.globalAlpha = 1;

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText((xMin + f * (xMax - xMin)).toFixed(2), gx, pad.top + plotH + 6);

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText((yMin + f * (yMax - yMin)).toFixed(3), pad.left - 8, gy);
  }

  // Zero reference lines
  if (yMin < 0 && yMax > 0) {
    const y0 = mapY(0);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = colors.muted;
    ctx.beginPath();
    ctx.moveTo(pad.left, y0);
    ctx.lineTo(pad.left + plotW, y0);
    ctx.stroke();
    ctx.restore();
  }
  if (xMin < 0 && xMax > 0) {
    const x0 = mapX(0);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = colors.muted;
    ctx.beginPath();
    ctx.moveTo(x0, pad.top);
    ctx.lineTo(x0, pad.top + plotH);
    ctx.stroke();
    ctx.restore();
  }

  ctx.strokeStyle = colors.border;
  ctx.lineWidth = 1.25;
  ctx.strokeRect(pad.left, pad.top, plotW, plotH);

  // Spline curve stroke
  ctx.beginPath();
  xs.forEach((x, idx) => {
    const px = mapX(x);
    const py = mapY(ys[idx]);
    if (idx === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = colors.accent;
  ctx.lineWidth = 2.6;
  ctx.stroke();

  // Labels
  ctx.fillStyle = colors.text;
  ctx.font = "600 12px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(`Input Activation x (in_${curve.in_idx})`, pad.left + plotW / 2, height - 6);

  ctx.save();
  ctx.translate(14, pad.top + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText(`Edge Response ϕ(x) -> ${curve.out_label}`, 0, 0);
  ctx.restore();

  canvas._splineCtxData = { xs, ys, pad, plotW, plotH, xMin, xMax, mapX, mapY, tooltipEl };
  if (!canvas._splineBound) {
    canvas._splineBound = true;
    canvas.addEventListener("pointermove", (ev) => {
      const st = canvas._splineCtxData;
      if (!st || !st.tooltipEl) return;
      const rect = canvas.getBoundingClientRect();
      const xPix = ev.clientX - rect.left;
      const yPix = ev.clientY - rect.top;
      if (
        xPix < st.pad.left || xPix > st.pad.left + st.plotW ||
        yPix < st.pad.top || yPix > st.pad.top + st.plotH
      ) {
        st.tooltipEl.classList.add("hidden");
        return;
      }
      const xVal = st.xMin + ((xPix - st.pad.left) / st.plotW) * (st.xMax - st.xMin);
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < st.xs.length; i += 1) {
        const d = Math.abs(st.xs[i] - xVal);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      const tt = st.tooltipEl;
      tt.innerHTML = `x = ${st.xs[bestIdx].toFixed(3)}<br>&phi;(x) = ${st.ys[bestIdx].toFixed(4)}`;
      tt.style.left = `${Math.min(xPix + 12, canvas.clientWidth - 130)}px`;
      tt.style.top = `${Math.max(8, yPix - 24)}px`;
      tt.classList.remove("hidden");
    });

    canvas.addEventListener("pointerleave", () => {
      canvas._splineCtxData?.tooltipEl?.classList.add("hidden");
    });
  }
}
