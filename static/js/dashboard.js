// =====================================================================
// FraudLens Dashboard — wires the UI to the Flask APIs from Steps 10-11
// =====================================================================

const API_BASE = "/api";

// ---------------- Utility ----------------
async function apiGet(path) {
  const res = await fetch(API_BASE + path);
  if (!res.ok) throw new Error(`GET ${path} failed: ${res.status}`);
  return res.json();
}

async function apiPostJSON(path, body) {
  const res = await fetch(API_BASE + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `POST ${path} failed`);
  return data;
}

function fmtPct(x) { return (x * 100).toFixed(2) + "%"; }
function fmtNum(x) { return Number(x).toLocaleString(); }

// ---------------- Sidebar nav (simple scroll-to-section) ----------------
document.querySelectorAll(".nav-link").forEach(link => {
  link.addEventListener("click", () => {
    document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
    link.classList.add("active");
    const view = link.dataset.view;
    const map = {
      overview: null,
      predict: "predictPanel",
      batch: "batchPanel",
      history: "historyPanel",
    };
    const targetId = map[view];
    if (targetId) document.getElementById(targetId).scrollIntoView({ behavior: "smooth", block: "start" });
    else window.scrollTo({ top: 0, behavior: "smooth" });
  });
});

// ---------------- Health / model status ----------------
async function loadSystemStatus() {
  try {
    const health = await apiGet("/health");
    const statusText = document.getElementById("statusText");
    if (health.status === "healthy") {
      statusText.textContent = "Model online · " + health.timestamp;
    } else {
      statusText.textContent = "Model degraded";
    }

    const modelStatus = await apiGet("/model-status");
    document.getElementById("modelChip").textContent =
      `model: ${modelStatus.deployed_model} · promoted ${modelStatus.promoted_at}`;
  } catch (e) {
    document.getElementById("statusText").textContent = "Backend unreachable";
  }
}

// ---------------- KPI cards ----------------
async function loadSummary() {
  try {
    const s = await apiGet("/analytics/summary");
    document.getElementById("kpiTotal").textContent = fmtNum(s.total_single_predictions);
    document.getElementById("kpiFraud").textContent = fmtNum(s.total_fraud_detected_single);
    document.getElementById("kpiFraudRate").textContent = `${fmtPct(s.fraud_rate_single)} of scored transactions`;
    document.getElementById("kpiAvgProb").textContent = fmtPct(s.average_fraud_probability);
    document.getElementById("kpiFiles").textContent = fmtNum(s.total_files_processed);
    document.getElementById("kpiBatchFraud").textContent =
      `${fmtNum(s.total_batch_fraud_detected)} fraud in ${fmtNum(s.total_batch_transactions)} batch rows`;
  } catch (e) { console.error(e); }
}

// ---------------- Charts ----------------
let trendChartInstance, riskChartInstance, featuresChartInstance, gaugeChartInstance;

const chartTextColor = "#7C8896";
const chartGridColor = "#232C38";

async function loadTrendChart() {
  const { trend } = await apiGet("/analytics/trend?days=14");
  const labels = trend.map(d => d.date.slice(5));
  const totals = trend.map(d => d.total_transactions);
  const frauds = trend.map(d => d.fraud_count);

  const ctx = document.getElementById("trendChart");
  if (trendChartInstance) trendChartInstance.destroy();
  trendChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "Total Scored", data: totals, backgroundColor: "#2DD4BF33", borderColor: "#2DD4BF", borderWidth: 1.5, borderRadius: 4 },
        { label: "Fraud Detected", data: frauds, backgroundColor: "#EF444455", borderColor: "#EF4444", borderWidth: 1.5, borderRadius: 4 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: chartTextColor, font: { family: "Inter", size: 11 } } } },
      scales: {
        x: { ticks: { color: chartTextColor, font: { family: "JetBrains Mono", size: 10 } }, grid: { color: chartGridColor } },
        y: { ticks: { color: chartTextColor, font: { family: "JetBrains Mono", size: 10 } }, grid: { color: chartGridColor } },
      },
    },
  });
}

async function loadRiskChart() {
  const dist = await apiGet("/analytics/risk-distribution");
  const labels = Object.keys(dist);
  const values = Object.values(dist);
  const colorMap = { Low: "#2DD4BF", Medium: "#F5A623", High: "#EF4444" };

  const ctx = document.getElementById("riskChart");
  if (riskChartInstance) riskChartInstance.destroy();
  riskChartInstance = new Chart(ctx, {
    type: "doughnut",
    data: { labels, datasets: [{ data: values, backgroundColor: labels.map(l => colorMap[l] || "#4C5865"), borderWidth: 0 }] },
    options: {
      responsive: true, maintainAspectRatio: false, cutout: "68%",
      plugins: { legend: { position: "bottom", labels: { color: chartTextColor, font: { family: "Inter", size: 11 } } } },
    },
  });
}

async function loadFeaturesChart() {
  const { top_features } = await apiGet("/analytics/top-features?limit=8");
  const labels = top_features.map(f => f.feature);
  const values = top_features.map(f => f.count);

  const ctx = document.getElementById("featuresChart");
  if (featuresChartInstance) featuresChartInstance.destroy();
  featuresChartInstance = new Chart(ctx, {
    type: "bar",
    data: { labels, datasets: [{ data: values, backgroundColor: "#F5A62388", borderColor: "#F5A623", borderWidth: 1.5, borderRadius: 4 }] },
    options: {
      indexAxis: "y", responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: chartTextColor, font: { family: "JetBrains Mono", size: 10 } }, grid: { color: chartGridColor } },
        y: { ticks: { color: chartTextColor, font: { family: "JetBrains Mono", size: 11 } }, grid: { display: false } },
      },
    },
  });
}

// ---------------- Gauge (signature element) ----------------
function drawGauge(probability) {
  const ctx = document.getElementById("gaugeChart");
  if (gaugeChartInstance) gaugeChartInstance.destroy();

  const pct = Math.round(probability * 100);
  const color = probability < 0.3 ? "#2DD4BF" : probability < 0.7 ? "#F5A623" : "#EF4444";

  gaugeChartInstance = new Chart(ctx, {
    type: "doughnut",
    data: {
      datasets: [{
        data: [pct, 100 - pct],
        backgroundColor: [color, "#1E2731"],
        borderWidth: 0,
      }],
    },
    options: {
      rotation: -90, circumference: 180, cutout: "78%",
      responsive: false,
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
    },
  });

  document.getElementById("gaugeValue").textContent = fmtPct(probability);
  document.getElementById("gaugeValue").style.color = color;

  const tagEl = document.getElementById("gaugeTag");
  if (probability < 0.3) { tagEl.textContent = "LOW RISK"; tagEl.className = "gauge-tag tag-low"; }
  else if (probability < 0.7) { tagEl.textContent = "MEDIUM RISK"; tagEl.className = "gauge-tag tag-medium"; }
  else { tagEl.textContent = "HIGH RISK"; tagEl.className = "gauge-tag tag-high"; }
}

function renderExplanation(explanation) {
  const box = document.getElementById("explanationBox");
  if (!explanation || !explanation.top_contributing_features) {
    box.innerHTML = `<div class="empty-state">No explanation available</div>`;
    return;
  }

  const maxAbs = Math.max(...explanation.top_contributing_features.map(f => Math.abs(f.shap_value)), 0.001);

  box.innerHTML = explanation.top_contributing_features.map(f => {
    const widthPct = Math.min(100, (Math.abs(f.shap_value) / maxAbs) * 100);
    const cls = f.shap_value > 0 ? "increase" : "decrease";
    return `
      <div class="feature-bar-row">
        <div class="feature-name">${f.feature}</div>
        <div class="feature-track"><div class="feature-fill ${cls}" style="width:${widthPct}%"></div></div>
        <div class="feature-val">${f.shap_value > 0 ? "+" : ""}${f.shap_value}</div>
      </div>`;
  }).join("");
}

// ---------------- Single prediction form ----------------
const V_FIELD_COUNT = 28;
const SAMPLE_FRAUD_CASE = {
  Time: 406, Amount: 0.0, V1: -2.3122, V2: 1.9519, V3: -1.6098, V4: 3.9979, V5: -0.5222,
  V6: -1.4265, V7: -2.5373, V8: 1.3916, V9: -2.7700, V10: -2.7722, V11: 3.2020, V12: -2.8999,
  V13: -0.5952, V14: -4.2892, V15: 0.3897, V16: -1.1408, V17: -2.8300, V18: -0.0168, V19: 0.4169,
  V20: 0.1269, V21: 0.5172, V22: -0.0350, V23: -0.4652, V24: 0.3202, V25: 0.0445, V26: 0.1778,
  V27: 0.2611, V28: -0.1433,
};

function buildVFields() {
  const row = document.getElementById("vFieldsRow");
  let html = "";
  for (let i = 1; i <= V_FIELD_COUNT; i++) {
    html += `
      <div class="col-3">
        <label class="form-label">V${i}</label>
        <input type="number" step="any" class="form-control form-control-sm" name="V${i}" value="0.0" required>
      </div>`;
  }
  row.innerHTML = html;
}

function fillSample() {
  const form = document.getElementById("predictForm");
  Object.entries(SAMPLE_FRAUD_CASE).forEach(([key, val]) => {
    const el = form.elements[key];
    if (el) el.value = val;
  });
}

async function handlePredictSubmit(e) {
  e.preventDefault();
  const form = e.target;
  const btn = document.getElementById("predictBtn");
  btn.disabled = true;
  btn.textContent = "Scoring…";

  const payload = {};
  Array.from(form.elements).forEach(el => {
    if (el.name) payload[el.name] = parseFloat(el.value);
  });

  try {
    const result = await apiPostJSON("/predict", payload);
    drawGauge(result.fraud_probability);
    renderExplanation(result.explanation);
    loadSummary();
    loadHistory();
    loadRiskChart();
  } catch (err) {
    alert("Prediction failed: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Score Transaction";
  }
}

// ---------------- Batch upload ----------------
function renderBatchResult(data) {
  const { summary, preview } = data;
  const container = document.getElementById("batchResult");

  const riskEntries = Object.entries(summary.risk_breakdown || {})
    .map(([level, count]) => `<span class="risk-pill ${level}">${level}: ${count}</span>`)
    .join(" ");

  let rows = preview.slice(0, 15).map(r => `
    <tr>
      <td>${r.Amount}</td>
      <td>${(r.fraud_probability * 100).toFixed(2)}%</td>
      <td>${r.fraud_prediction === 1 ? "FRAUD" : "legit"}</td>
      <td><span class="risk-pill ${r.risk_level}">${r.risk_level}</span></td>
    </tr>`).join("");

  container.innerHTML = `
    <div class="kpi-row" style="grid-template-columns: repeat(3, 1fr); margin-bottom:16px;">
      <div class="kpi-card"><div class="kpi-label">Total Transactions</div><div class="kpi-value">${fmtNum(summary.total_transactions)}</div></div>
      <div class="kpi-card accent-danger"><div class="kpi-label">Fraud Detected</div><div class="kpi-value">${fmtNum(summary.fraud_detected)}</div></div>
      <div class="kpi-card accent-warn"><div class="kpi-label">Fraud Rate</div><div class="kpi-value">${fmtPct(summary.fraud_rate)}</div></div>
    </div>
    <div style="margin-bottom:14px;">${riskEntries}</div>
    <div style="overflow-x:auto;">
      <table class="data-table">
        <thead><tr><th>Amount</th><th>Fraud Probability</th><th>Prediction</th><th>Risk</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <div class="hint" style="margin-top:8px; color:var(--text-dim); font-size:12px;">Showing first 15 of ${summary.total_transactions} rows</div>
  `;
}

async function handleFileUpload(file) {
  const container = document.getElementById("batchResult");
  container.innerHTML = `<div class="empty-state">Uploading and scoring ${file.name}…</div>`;

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(API_BASE + "/predict-batch", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Upload failed");
    renderBatchResult(data);
    loadSummary();
  } catch (err) {
    container.innerHTML = `<div class="empty-state">Upload failed: ${err.message}</div>`;
  }
}

function setupDropzone() {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) handleFileUpload(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach(evt =>
    dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.add("dragover"); })
  );
  ["dragleave", "drop"].forEach(evt =>
    dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.remove("dragover"); })
  );
  dropzone.addEventListener("drop", e => {
    if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
  });
}

// ---------------- History table ----------------
async function loadHistory() {
  try {
    const { history } = await apiGet("/history?limit=25");
    const tbody = document.getElementById("historyTableBody");

    if (!history.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-state">No predictions logged yet</td></tr>`;
      return;
    }

    tbody.innerHTML = history.map(r => `
      <tr>
        <td>${r.timestamp}</td>
        <td>${r.transaction_amount !== null ? r.transaction_amount.toFixed(2) : "—"}</td>
        <td>${(r.fraud_probability * 100).toFixed(2)}%</td>
        <td>${r.fraud_prediction === 1 ? "FRAUD" : "legit"}</td>
        <td><span class="risk-pill ${r.risk_level}">${r.risk_level}</span></td>
        <td>${r.top_feature || "—"}</td>
      </tr>`).join("");
  } catch (e) { console.error(e); }
}

// ---------------- Init ----------------
document.addEventListener("DOMContentLoaded", () => {
  buildVFields();
  document.getElementById("fillSampleBtn").addEventListener("click", fillSample);
  document.getElementById("predictForm").addEventListener("submit", handlePredictSubmit);
  setupDropzone();

  loadSystemStatus();
  loadSummary();
  loadTrendChart();
  loadRiskChart();
  loadFeaturesChart();
  loadHistory();

  // Empty gauge state on load
  drawGauge(0);
  document.getElementById("gaugeTag").textContent = "AWAITING INPUT";
  document.getElementById("gaugeTag").className = "gauge-tag tag-low";

  setInterval(loadSystemStatus, 30000); // refresh status every 30s
});