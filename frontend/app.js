/**
 * Hinglish NLP Toolkit Frontend Interactive Logic
 */

const PRESETS = [
  "yaar ye movie sooooo awesome thi must watch for everyone 🔥",
  "mera order abhi tak nahi aaya delivery late ho gayi rider phone nahi utha raha",
  "paise kat gaye lekin order confirm nhi hua please refund karo immediately",
  "chutiya service hai bilkul b.s.d.k fraud company mera paisa khaa gaye"
];

let lastBatchResults = [];

// Tab switching logic
function switchTab(tabName) {
  document.querySelectorAll(".tab-content").forEach(el => el.classList.add("hidden"));
  document.querySelectorAll(".tab-btn").forEach(el => {
    el.classList.remove("active");
    el.classList.add("text-slate-400");
  });

  const activeContent = document.getElementById(`tab-${tabName}`);
  const activeBtn = document.getElementById(`tab-btn-${tabName}`);

  if (activeContent) activeContent.classList.remove("hidden");
  if (activeBtn) {
    activeBtn.classList.add("active");
    activeBtn.classList.remove("text-slate-400");
  }

  if (tabName === "benchmark") {
    loadBenchmarks();
  }
}

// Preset loader
function loadPreset(index) {
  const input = document.getElementById("inputText");
  if (PRESETS[index]) {
    input.value = PRESETS[index];
    updateCharCount();
    runAnalysis();
  }
}

function clearText() {
  const input = document.getElementById("inputText");
  input.value = "";
  updateCharCount();
  document.getElementById("resultsContainer").classList.add("hidden");
}

function updateCharCount() {
  const val = document.getElementById("inputText").value;
  document.getElementById("charCount").innerHTML = `<i class="fa-regular fa-file-lines mr-1"></i>${val.length} characters`;
}

document.getElementById("inputText").addEventListener("input", updateCharCount);

// Run single analysis
async function runAnalysis() {
  const text = document.getElementById("inputText").value.trim();
  if (!text) return;

  const btn = document.getElementById("analyzeBtn");
  btn.disabled = true;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i><span>Analyzing...</span>`;

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });

    if (!res.ok) throw new Error("API analysis failed");
    const data = await res.json();
    renderAnalysisResults(data);
  } catch (err) {
    console.error("Analysis Error:", err);
    alert("Analysis failed. Please ensure the backend server is running.");
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="fa-solid fa-sparkles"></i><span>Analyze Text</span>`;
  }
}

// Render analysis results to DOM
function renderAnalysisResults(data) {
  document.getElementById("resultsContainer").classList.remove("hidden");

  // Latency
  document.getElementById("latencyBadge").classList.remove("hidden");
  document.getElementById("latencyVal").innerText = data.latency_ms;

  // 1. Sentiment Card
  const sLabel = data.sentiment.label;
  const sScore = data.sentiment.score;
  const sEl = document.getElementById("sentimentLabel");
  const sIcon = document.getElementById("sentimentIcon");
  sEl.innerText = sLabel;
  document.getElementById("sentimentScore").innerText = `Score: ${sScore > 0 ? "+" : ""}${sScore.toFixed(2)}`;

  if (sLabel === "Positive") {
    sEl.className = "text-lg font-bold text-emerald-400";
    sIcon.innerText = "😍";
  } else if (sLabel === "Negative") {
    sEl.className = "text-lg font-bold text-rose-400";
    sIcon.innerText = "😡";
  } else {
    sEl.className = "text-lg font-bold text-slate-300";
    sIcon.innerText = "😐";
  }

  // 2. Toxicity Card
  const tox = data.toxicity;
  const toxEl = document.getElementById("toxicityLabel");
  const toxIconWrapper = document.getElementById("toxicityIconWrapper");
  const toxScore = document.getElementById("toxicityScore");

  if (tox.is_toxic) {
    toxEl.innerText = tox.category.toUpperCase();
    toxEl.className = "text-lg font-bold text-rose-400";
    toxScore.innerText = `Severity: ${(tox.toxicity_score * 100).toFixed(0)}%`;
    toxIconWrapper.className = "w-12 h-12 rounded-xl flex items-center justify-center text-xl bg-rose-500/10 text-rose-400 border border-rose-500/20";
  } else {
    toxEl.innerText = "CLEAN";
    toxEl.className = "text-lg font-bold text-emerald-400";
    toxScore.innerText = "Score: 0.00";
    toxIconWrapper.className = "w-12 h-12 rounded-xl flex items-center justify-center text-xl bg-emerald-500/10 text-emerald-400 border border-emerald-500/20";
  }

  // 3. Intent Card
  document.getElementById("intentLabel").innerText = data.intent.top_intent.replace("_", " ");
  document.getElementById("intentConfidence").innerText = `Conf: ${(data.intent.confidence * 100).toFixed(0)}%`;

  // 4. Code-Mix Ratio
  const pcts = data.language_identification.percentages;
  document.getElementById("codeMixRatio").innerText = `${pcts.HI}% Hi / ${pcts.EN}% En`;
  document.getElementById("mixClassification").innerText = data.language_identification.classification.replace(/_/g, " ");

  // 5. Word-Level Language Tag Chips
  const wordTagsBox = document.getElementById("wordTagsBox");
  wordTagsBox.innerHTML = "";
  data.language_identification.tokens.forEach(tok => {
    const chip = document.createElement("span");
    chip.className = `lang-chip lang-chip-${tok.tag}`;
    chip.innerHTML = `
      <span>${escapeHtml(tok.token)}</span>
      <span class="tag-badge tag-badge-${tok.tag}">${tok.tag}</span>
    `;
    wordTagsBox.appendChild(chip);
  });

  // 6. Explainability Heatmap
  const heatmapBox = document.getElementById("explainabilityHeatmap");
  heatmapBox.innerHTML = "";
  data.sentiment.token_attributions.forEach(item => {
    const span = document.createElement("span");
    span.className = `attrib-token ${item.intensity}`;
    span.innerHTML = `
      ${escapeHtml(item.token)}
      <span class="tooltip">${item.attribution > 0 ? "+" : ""}${item.attribution} (${item.role})</span>
    `;
    heatmapBox.appendChild(span);
  });
  document.getElementById("explainSummaryText").innerText = data.sentiment.explanation_summary;

  // 7. Normalization, Transliteration, English Translation
  document.getElementById("normalizedOutput").innerText = data.normalized_text;
  document.getElementById("normChangesCount").innerText = `${data.normalization_details.transformations_count} edit(s)`;
  document.getElementById("transliteratedOutput").innerText = data.transliteration.transliterated_text;
  document.getElementById("englishTranslationOutput").innerText = data.english_translation;
}

// Batch Mode: CSV Upload
async function handleCsvUpload(event) {
  const file = event.target.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/upload_csv", {
      method: "POST",
      body: formData
    });
    if (!res.ok) throw new Error("CSV Upload Failed");
    const data = await res.json();
    renderBatchResults(data);
  } catch (err) {
    alert("Error uploading CSV: " + err.message);
  }
}

// Load Sample CSV preset
async function loadSampleCsv(event) {
  if (event) event.stopPropagation();
  const sampleTexts = [
    "yaar ye phone sooo badhiya hai camera ekdum top notch",
    "mera order abhi tak delivery nahi hua 4 din ho gaye",
    "paise kat gaye par ticket book nahi hui refund kab aayega",
    "chutiya service hai call center wale phone cut kar dete hai",
    "kya iska color blue me available hai please bataye",
    "worst experience ever package damaged mila andar se",
    "bhai shandar delivery subah order kiya shaam ko mil gaya",
    "b.s.d.k chor company paise wapas do"
  ];

  try {
    const res = await fetch("/api/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texts: sampleTexts })
    });
    const data = await res.json();
    renderBatchResults(data);
  } catch (err) {
    console.error(err);
  }
}

function renderBatchResults(data) {
  document.getElementById("batchDashboard").classList.remove("hidden");
  lastBatchResults = data.items;

  const summary = data.summary;
  document.getElementById("batchTotalCount").innerText = summary.total_records;
  document.getElementById("batchToxicityPct").innerText = `${summary.toxic_percentage}%`;
  document.getElementById("batchHindiRatio").innerText = `${summary.language_mix.hindi_pct}%`;
  document.getElementById("batchEnglishRatio").innerText = `${summary.language_mix.english_pct}%`;

  const tbody = document.getElementById("batchTableBody");
  tbody.innerHTML = "";

  data.items.forEach((item, idx) => {
    const tr = document.createElement("tr");
    tr.className = "hover:bg-slate-900/80 transition";
    tr.innerHTML = `
      <td class="p-3 text-slate-500 font-mono">${idx + 1}</td>
      <td class="p-3 font-medium text-slate-200 max-w-xs truncate">${escapeHtml(item.text)}</td>
      <td class="p-3"><span class="px-2 py-0.5 rounded text-xs font-semibold ${item.sentiment === 'Positive' ? 'bg-emerald-500/10 text-emerald-400' : item.sentiment === 'Negative' ? 'bg-rose-500/10 text-rose-400' : 'bg-slate-800 text-slate-300'}">${item.sentiment}</span></td>
      <td class="p-3"><span class="px-2 py-0.5 rounded text-xs font-semibold ${item.is_toxic ? 'bg-rose-500/20 text-rose-300 border border-rose-500/30' : 'bg-emerald-500/10 text-emerald-400'}">${item.is_toxic ? 'TOXIC' : 'CLEAN'}</span></td>
      <td class="p-3 font-mono text-indigo-300">${item.intent}</td>
      <td class="p-3 text-slate-300 max-w-xs truncate">${escapeHtml(item.english_translation)}</td>
    `;
    tbody.appendChild(tr);
  });
}

function downloadEnrichedCsv() {
  if (!lastBatchResults || !lastBatchResults.length) return;

  const headers = ["text", "normalized", "sentiment", "sentiment_score", "is_toxic", "toxicity_score", "intent", "english_translation"];
  const csvRows = [headers.join(",")];

  lastBatchResults.forEach(row => {
    const values = headers.map(h => `"${String(row[h] || '').replace(/"/g, '""')}"`);
    csvRows.push(values.join(","));
  });

  const blob = new Blob([csvRows.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "hinglish_analyzed_results.csv";
  a.click();
}

// Robustness Simulation
async function runRobustnessSimulation() {
  const text = document.getElementById("robustnessInput").value.trim();
  if (!text) return;

  try {
    const res = await fetch("/api/robustness", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    const data = await res.json();
    renderRobustnessTable(data.perturbation_curve);
  } catch (err) {
    console.error(err);
  }
}

function renderRobustnessTable(curve) {
  const tbody = document.getElementById("robustnessTableBody");
  tbody.innerHTML = "";

  curve.forEach(row => {
    const tr = document.createElement("tr");
    const delta = (row.toolkit_robust_score - row.baseline_accuracy_score).toFixed(2);
    tr.innerHTML = `
      <td class="p-3 font-mono text-rose-400 font-bold">${row.noise_percentage}</td>
      <td class="p-3 font-mono text-slate-200">${escapeHtml(row.noisy_text)}</td>
      <td class="p-3 font-mono text-slate-400">${(row.baseline_accuracy_score * 100).toFixed(0)}%</td>
      <td class="p-3 font-mono text-emerald-400 font-semibold">${(row.toolkit_robust_score * 100).toFixed(0)}%</td>
      <td class="p-3 font-mono text-indigo-400 font-bold">+${(delta * 100).toFixed(0)}% gain</td>
    `;
    tbody.appendChild(tr);
  });
}

// Load Benchmark comparisons
async function loadBenchmarks() {
  try {
    const res = await fetch("/api/benchmark");
    const data = await res.json();
    const tbody = document.getElementById("benchmarkTableBody");
    tbody.innerHTML = "";

    data.models.forEach(m => {
      const isOur = m.model.includes("HinglishNLP Toolkit");
      const tr = document.createElement("tr");
      tr.className = isOur ? "bg-indigo-950/40 border-l-2 border-indigo-500 font-semibold" : "hover:bg-slate-900/60";
      tr.innerHTML = `
        <td class="p-3.5 text-slate-200 ${isOur ? 'text-indigo-300' : ''}">${m.model}</td>
        <td class="p-3.5 font-mono text-slate-300">${m.sentiment_f1.toFixed(3)}</td>
        <td class="p-3.5 font-mono text-slate-300">${m.toxicity_f1.toFixed(3)}</td>
        <td class="p-3.5 font-mono text-slate-300">${m.language_id_acc.toFixed(3)}</td>
        <td class="p-3.5 font-mono ${m.latency_cpu_ms < 10 ? 'text-emerald-400 font-bold' : 'text-slate-400'}">${m.latency_cpu_ms} ms</td>
        <td class="p-3.5 font-mono text-slate-400">${m.model_size_mb} MB</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error(err);
  }
}

function copyToClipboard(elementId) {
  const text = document.getElementById(elementId).innerText;
  navigator.clipboard.writeText(text).then(() => {
    alert("Copied to clipboard!");
  });
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

// Initial load
window.addEventListener("DOMContentLoaded", () => {
  loadPreset(0);
});
