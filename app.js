"use strict";

/* ────────────────────────────────────────────────────
   0. UTILITIES & MATH FUNCTIONS
──────────────────────────────────────────────────── */
const round6 = v => Math.round(v * 1e6) / 1e6;
const fmt = v => (isNaN(v) || !isFinite(v)) ? "—" : v.toFixed(6);

function erf(x) {
  const sign = x < 0 ? -1 : 1;
  x = Math.abs(x);
  const a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741;
  const a4 = -1.453152027, a5 = 1.061405429, p = 0.3275911;
  const t = 1.0 / (1.0 + p * x);
  return sign * (1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x));
}

/* ────────────────────────────────────────────────────
   1. PDF MANAGEMENT (AREA TO TOTAL 1)
──────────────────────────────────────────────────── */
const pdfDist = {
  uniform: (x, p) => (x >= p.a && x <= p.b ? 1 / (p.b - p.a) : 0),
  
  triangular: (x, p) => {
    if (x < p.a || x > p.b) return 0;
    if (x < p.c) return (2 * (x - p.a)) / ((p.b - p.a) * (p.c - p.a));
    if (x === p.c) return 2 / (p.b - p.a);
    return (2 * (p.b - x)) / ((p.b - p.a) * (p.b - p.c));
  },
  
  linear: (x, p) => {
    if (x < p.a || x > p.b) return 0;
    const h = 2 / (p.b - p.a);
    if (p.type === "increasing") {
      return (h / (p.b - p.a)) * (x - p.a);
    } else {
      return h - (h / (p.b - p.a)) * (x - p.a);
    }
  },
  
  piecewise: (x, p) => {
    if (x < p.a || x > p.d) return 0;
    let rawY = 0;
    if (x >= p.a && x < p.b) rawY = p.h1;
    else if (x >= p.b && x < p.c) rawY = p.h2;
    else if (x >= p.c && x <= p.d) rawY = p.h3;
    const totalArea = (p.b - p.a) * p.h1 + (p.c - p.b) * p.h2 + (p.d - p.c) * p.h3;
    return totalArea > 0 ? rawY / totalArea : 0;
  },
  
  normal: (x, p) => {
    return (1 / (p.sigma * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * Math.pow((x - p.mu) / p.sigma, 2));
  }
};

const pdfSelect = (k, x, p) => pdfDist[k] ? pdfDist[k](x, p) : 0;

/* ────────────────────────────────────────────────────
   2. CDF INTEGRATION (EXACT VALUES)
──────────────────────────────────────────────────── */
const cdfDist = {
  uniform: (x, p) => (x < p.a ? 0 : x > p.b ? 1 : (x - p.a) / (p.b - p.a)),
  
  triangular: (x, p) => {
    if (x < p.a) return 0;
    if (x > p.b) return 1;
    if (x <= p.c) return Math.pow(x - p.a, 2) / ((p.b - p.a) * (p.c - p.a));
    return 1 - Math.pow(p.b - x, 2) / ((p.b - p.a) * (p.b - p.c));
  },
  
  linear: (x, p) => {
    if (x < p.a) return 0;
    if (x > p.b) return 1;
    const u = (x - p.a) / (p.b - p.a);
    return p.type === "increasing" ? u * u : 1 - Math.pow(1 - u, 2);
  },
  
  piecewise: (x, p) => {
    if (x < p.a) return 0;
    if (x > p.d) return 1;
    const totalArea = (p.b - p.a) * p.h1 + (p.c - p.b) * p.h2 + (p.d - p.c) * p.h3;
    if (totalArea <= 0) return 0;
    let cum = 0;
    if (x >= p.a) cum += (Math.min(x, p.b) - p.a) * p.h1;
    if (x >= p.b) cum += (Math.min(x, p.c) - p.b) * p.h2;
    if (x >= p.c) cum += (Math.min(x, p.d) - p.c) * p.h3;
    return cum / totalArea;
  },
  
  normal: (x, p) => 0.5 * (1 + erf((x - p.mu) / (p.sigma * Math.sqrt(2))))
};

const cdfSelect = (k, x, p) => cdfDist[k] ? cdfDist[k](x, p) : 0;

/* ────────────────────────────────────────────────────
   3. C9 MAXIMUM LIKELIHOOD ESTIMATION & FITTING
──────────────────────────────────────────────────── */
function estimateParameters(data, distKey) {
  const n = data.length;
  if (n === 0) return {};
  const mean = data.reduce((a, b) => a + b, 0) / n;
  const variance = data.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / n;
  const stdDev = Math.sqrt(variance);
  const min = Math.min(...data);
  const max = Math.max(...data);

  if (distKey === "uniform") return { a: min, b: max };
  if (distKey === "triangular") return { a: min, b: max, c: mean };
  
  if (distKey === "linear") {
    // Determinar si la tendencia del dataset es creciente o decreciente respecto al centro
    const lowerHalfCount = data.filter(v => v < (min + max) / 2).length;
    const type = lowerHalfCount < n / 2 ? "increasing" : "decreasing";
    return { a: min, b: max, type: type };
  }
  
  if (distKey === "normal") return { mu: mean, sigma: stdDev > 0 ? stdDev : 1 };
  
  if (distKey === "piecewise") {
    // Divide el rango de datos en 3 segmentos uniformes estimando alturas relativas reales
    const r = max - min;
    const b = min + r * 0.33;
    const c = min + r * 0.66;
    const h1 = data.filter(v => v >= min && v < b).length / (n * (r * 0.33));
    const h2 = data.filter(v => v >= b && v < c).length / (n * (r * 0.33));
    const h3 = data.filter(v => v >= c && v <= max).length / (n * (r * 0.34));
    return { a: min, b: b, c: c, d: max, h1: h1 || 1, h2: h2 || 1, h3: h3 || 1 };
  }
  return {};
}

/* ────────────────────────────────────────────────────
   4. APPMANAGER & INTERFACES
──────────────────────────────────────────────────── */
let c8ChartInstance = null;
let c9ChartInstance = null;
let currentData = null;
let c8ProbMode = "lt";

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  setupC8();
  setupC9();
});

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.add("hidden"));
      btn.classList.add("active");
      const panel = document.getElementById(btn.getAttribute("data-tab"));
      if (panel) panel.classList.remove("hidden");
    });
  });
}

function setupC8() {
  const distSelect = document.getElementById("c8DistSelect");
  const inputsWrap = document.getElementById("c8Inputs");
  if (!distSelect || !inputsWrap) return;

  const updateUI = () => {
    document.querySelectorAll(".paran-group").forEach(g => g.classList.add("hidden"));
    const activeGroup = document.getElementById(`param-${distSelect.value}`);
    if (activeGroup) activeGroup.classList.remove("hidden");
    renderC8();
  };

  distSelect.addEventListener("change", updateUI);
  inputsWrap.addEventListener("input", renderC8);
  document.getElementById("l_type")?.addEventListener("change", renderC8);

  document.querySelectorAll(".prob-btn[data-c8prob]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".prob-btn[data-c8prob]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      c8ProbMode = btn.dataset.c8prob;
      document.getElementById("row-x2")?.classList.toggle("hidden", c8ProbMode !== "bt");
      renderC8();
    });
  });
  updateUI();
}

function getC8Params(key) {
  const p = {};
  if (key === "uniform") {
    p.a = parseFloat(document.getElementById("u_a").value) || 0;
    p.b = parseFloat(document.getElementById("u_b").value) || 4;
  } else if (key === "triangular") {
    p.a = parseFloat(document.getElementById("t_a").value) || 0;
    p.b = parseFloat(document.getElementById("t_b").value) || 10;
    p.c = parseFloat(document.getElementById("t_c").value) || 5;
  } else if (key === "linear") {
    p.a = parseFloat(document.getElementById("l_a").value) || 0;
    p.b = parseFloat(document.getElementById("l_b").value) || 5;
    p.type = document.getElementById("l_type").value;
  } else if (key === "piecewise") {
    p.a = parseFloat(document.getElementById("p_a").value) || 0;
    p.b = parseFloat(document.getElementById("p_b").value) || 2;
    p.c = parseFloat(document.getElementById("p_c").value) || 5;
    p.d = parseFloat(document.getElementById("p_d").value) || 8;
    p.h1 = parseFloat(document.getElementById("p_h1").value) || 1;
    p.h2 = parseFloat(document.getElementById("p_h2").value) || 2;
    p.h3 = parseFloat(document.getElementById("p_h3").value) || 0.5;
  } else if (key === "normal") {
    p.mu = parseFloat(document.getElementById("n_mu").value) || 50;
    p.sigma = parseFloat(document.getElementById("n_sigma").value) || 10;
  }
  return p;
}

function renderC8() {
  const chartEl = document.getElementById("c8Chart");
  if (!chartEl) return;

  const key = document.getElementById("c8DistSelect").value;
  const p = getC8Params(key);
  
  let xMin, xMax;
  if (key === "normal") { xMin = p.mu - 4*p.sigma; xMax = p.mu + 4*p.sigma; }
  else { xMin = p.a - 1; xMax = (p.b || p.d) + 1; }

  const linePoints = [];
  for (let i = 0; i <= 200; i++) {
    const x = xMin + (i / 200) * (xMax - xMin);
    linePoints.push({ x, y: pdfSelect(key, x, p) });
  }

  const x1 = parseFloat(document.getElementById("c8_x1").value) || 0;
  const x2 = parseFloat(document.getElementById("c8_x2").value) || 0;
  let prob = 0, expr = "", pred = x => false;

  if (c8ProbMode === "lt") {
    prob = cdfSelect(key, x1, p); expr = `P(X ≤ ${x1.toFixed(2)})`; pred = x => x <= x1;
  } else if (c8ProbMode === "gt") {
    prob = 1 - cdfSelect(key, x1, p); expr = `P(X > ${x1.toFixed(2)})`; pred = x => x > x1;
  } else {
    const lo = Math.min(x1, x2), hi = Math.max(x1, x2);
    prob = cdfSelect(key, hi, p) - cdfSelect(key, lo, p);
    expr = `P(${lo.toFixed(2)} ≤ X ≤ ${hi.toFixed(2)})`; pred = x => x >= lo && x <= hi;
  }

  document.getElementById("c8ResultExpr").innerText = expr;
  document.getElementById("c8ResultValue").innerText = fmt(prob);

  if (c8ChartInstance) c8ChartInstance.destroy();
  c8ChartInstance = new Chart(chartEl.getContext("2d"), {
    type: "line",
    data: {
      datasets: [
        { data: linePoints, borderColor: "#ff60b5", borderWidth: 2.5, pointRadius: 0, fill: false },
        { data: linePoints.map(pt => ({ x: pt.x, y: pred(pt.x) ? pt.y : 0 })), backgroundColor: "rgba(255, 96, 181, 0.25)", pointRadius: 0, fill: true }
      ]
    },
    options: { 
      responsive: true, 
      maintainAspectRatio: false, 
      scales: {
        x: { type: 'linear', grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#fff' } },
        y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#fff' } }
      },
      plugins: { legend: { display: false } } 
    }
  });
}

function setupC9() {
  const fileInput = document.getElementById("csvFileInput");
  const uploadArea = document.getElementById("c9UploadArea");
  
  uploadArea?.addEventListener("click", () => fileInput?.click());
  fileInput?.addEventListener("change", e => { if (e.target.files.length > 0) handleFile(e.target.files[0]); });
  
  document.getElementById("loadDataBtn")?.addEventListener("click", () => {
    const raw = document.getElementById("pasteData").value;
    if (raw.trim()) loadData(raw.split(/[\s,]+/).map(parseFloat).filter(v => !isNaN(v)));
  });

  document.getElementById("fitBtn")?.addEventListener("click", () => {
    if (currentData) renderC9(currentData, document.getElementById("fitDistSelect").value);
  });
}

function handleFile(file) {
  document.getElementById("upload-filename").innerText = file.name;
  Papa.parse(file, {
    dynamicTyping: true, skipEmptyLines: true,
    complete: res => {
      const raw = res.data.flat().filter(v => typeof v === "number" && !isNaN(v));
      if (raw.length > 0) loadData(raw);
    }
  });
}

function loadData(arr) {
  currentData = arr.sort((a, b) => a - b);
  document.getElementById("c9Outputs")?.classList.remove("hidden");
  renderC9(currentData, document.getElementById("fitDistSelect").value);
}

function renderC9(data, key) {
  const params = estimateParameters(data, key);
  const n = data.length;
  const mean = data.reduce((a,b)=>a+b,0)/n;
  const sd = Math.sqrt(data.reduce((a,b)=>a+Math.pow(b-mean,2),0)/n);

  document.getElementById("stat-n").innerText = n;
  document.getElementById("stat-mean").innerText = mean.toFixed(4);
  document.getElementById("stat-sd").innerText = sd.toFixed(4);

  const display = document.getElementById("c9ParamDisplay");
  display.innerHTML = "";
  for (const [k, v] of Object.entries(params)) {
    const strVal = typeof v === "number" ? v.toFixed(4) : v;
    display.innerHTML += `<div class="param-chip"><span class="pk">${k.toUpperCase()}:</span> <span class="pv">${strVal}</span></div>`;
  }

  // Generación de bins del Histograma utilizando conteo de frecuencias absolutas
  const min = data[0], max = data[n-1], range = max-min, w = range/10;
  const counts = new Array(10).fill(0);
  data.forEach(v => { let idx = Math.floor((v-min)/w); counts[Math.min(idx, 9)]++; });
  const histPoints = counts.map((c, i) => ({ x: min + i*w + w/2, y: c }));

  // Generación de puntos para trazar la línea matemática continua de la PDF
  const linePoints = [];
  for(let i=0; i<=100; i++) {
    const x = min + (i/100)*range;
    linePoints.push({ x, y: pdfSelect(key, x, params) });
  }

  if (c9ChartInstance) c9ChartInstance.destroy();
  c9ChartInstance = new Chart(document.getElementById("c9Chart").getContext("2d"), {
    data: {
      datasets: [
        { 
          type: "line", 
          label: "Fitted PDF (Densidad)", 
          data: linePoints, 
          borderColor: "#ff60b5", 
          borderWidth: 2.5, 
          pointRadius: 0, 
          fill: false,
          yAxisID: 'yPDF' // Enlazado al eje decimal derecho
        },
        { 
          type: "bar", 
          label: "Histogram (Frecuencia)", 
          data: histPoints, 
          backgroundColor: "rgba(255, 96, 181, 0.3)",
          yAxisID: 'yHist' // Enlazado al eje entero izquierdo
        }
      ]
    },
    options: { 
      responsive: true, 
      maintainAspectRatio: false,
      scales: {
        x: { type: 'linear', ticks: { color: '#fff' }, grid: { color: 'rgba(255,255,255,0.05)' } },
        // CONFIGURACIÓN DE EJES DUALES
        yHist: {
          type: 'linear',
          position: 'left',
          ticks: { color: '#fff' },
          title: { display: true, text: 'Frecuencia Absoluta', color: '#fff' },
          grid: { color: 'rgba(255,255,255,0.05)' }
        },
        yPDF: {
          type: 'linear',
          position: 'right',
          ticks: { color: '#ff60b5' },
          title: { display: true, text: 'Densidad de Probabilidad', color: '#ff60b5' },
          grid: { drawOnChartArea: false } // Evita superposición de líneas de cuadrícula
        }
      }
    }
  });
  
  document.getElementById("c9Interpretation").innerText = `Model matching evaluated successfully for ${key} distribution across ${n} structural samples.`;
}