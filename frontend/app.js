// Tone Steering Service — Control Panel JavaScript

const state = {
  vectors: [],
  presets: [],
  lastComparison: null,
};

// DOM helpers
const $ = (id) => document.getElementById(id);

async function apiFetch(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `Request failed (${resp.status})`);
  }
  return data;
}

// ---------------------------------------------------------------------------
// Tab Navigation
// ---------------------------------------------------------------------------
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// ---------------------------------------------------------------------------
// Health & Model Status
// ---------------------------------------------------------------------------
async function refreshStatus() {
  try {
    const health = await apiFetch("/health");
    $("backendStatus").textContent = "Backend: Connected";
    $("backendStatus").className = "badge badge-ok";

    if (health.model_loaded) {
      $("modelStatus").textContent = `Model: ${health.model_name} (${health.device})`;
      $("modelStatus").className = "badge badge-ok";
    } else {
      $("modelStatus").textContent = `Model: Not Loaded (${health.model_name})`;
      $("modelStatus").className = "badge badge-warn";
    }
  } catch (err) {
    $("backendStatus").textContent = "Backend: Disconnected";
    $("backendStatus").className = "badge badge-warn";
  }
}

$("loadModelBtn").addEventListener("click", async () => {
  $("loadModelBtn").disabled = true;
  $("loadModelBtn").textContent = "Loading...";
  try {
    await apiFetch("/api/model/load", { method: "POST" });
    await refreshStatus();
  } catch (err) {
    alert(`Model load failed: ${err.message}`);
  } finally {
    $("loadModelBtn").disabled = false;
    $("loadModelBtn").textContent = "Load Model";
  }
});

// ---------------------------------------------------------------------------
// Strength Slider & Preset Selection
// ---------------------------------------------------------------------------
$("strengthSlider").addEventListener("input", (e) => {
  $("strengthValue").textContent = e.target.value;
});

$("presetSelect").addEventListener("change", (e) => {
  const id = Number(e.target.value);
  const preset = state.presets.find((p) => p.id === id);
  if (!preset) return;
  $("toneSelect").value = preset.target_tone;
  if (preset.vector_id) $("vectorSelect").value = preset.vector_id;
  $("layerInput").value = preset.layer_idx;
  $("strengthSlider").value = preset.strength;
  $("strengthValue").textContent = preset.strength;
  $("maxTokensInput").value = preset.max_new_tokens;
});

// ---------------------------------------------------------------------------
// Generation (Standard + SSE Streaming)
// ---------------------------------------------------------------------------
$("clearBtn").addEventListener("click", () => {
  $("promptInput").value = "";
  $("normalOutput").textContent = "Normal output will appear here...";
  $("steeredOutput").textContent = "Steered output will appear here...";
  $("normalMeta").textContent = "Idle";
  $("steeredMeta").textContent = "Idle";
  $("quickEvalBox").classList.add("hidden");
  $("evaluateCurrentBtn").disabled = true;
  state.lastComparison = null;
});

$("generateBtn").addEventListener("click", async () => {
  const prompt = $("promptInput").value.trim();
  if (!prompt) {
    alert("Please enter a prompt first.");
    return;
  }

  const payload = {
    prompt,
    tone: $("toneSelect").value,
    vector_id: $("vectorSelect").value || null,
    strength: Number($("strengthSlider").value),
    layer_idx: Number($("layerInput").value),
    max_new_tokens: Number($("maxTokensInput").value),
    steering_enabled: $("steeringEnabled").checked,
    compare_normal: $("compareNormal").checked,
  };

  $("generateBtn").disabled = true;
  $("evaluateCurrentBtn").disabled = true;
  $("quickEvalBox").classList.add("hidden");
  $("generationNotice").textContent = "Generating... (first run may download/load the model)";
  $("normalOutput").textContent = payload.compare_normal ? "" : "(Comparison disabled)";
  $("steeredOutput").textContent =
    payload.steering_enabled && payload.vector_id ? "" : "(No steering vector selected)";

  try {
    if ($("streamToggle").checked) {
      await runStreamingGeneration(payload);
    } else {
      const res = await apiFetch("/api/generate", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      $("normalOutput").textContent = res.normal_output || "(Not requested)";
      $("steeredOutput").textContent = res.steered_output || "(Not applied)";
      $("normalMeta").textContent = res.normal_latency_ms ? `${res.normal_latency_ms} ms` : "Skipped";
      $("steeredMeta").textContent = res.steered_latency_ms ? `${res.steered_latency_ms} ms` : "Skipped";
      state.lastComparison = {
        prompt,
        target_tone: payload.tone,
        normal_output: res.normal_output || "",
        steered_output: res.steered_output || "",
        vector_id: payload.vector_id || "",
        layer_idx: payload.layer_idx,
        strength: payload.strength,
      };
    }

    if (
      state.lastComparison &&
      state.lastComparison.normal_output &&
      state.lastComparison.steered_output
    ) {
      $("evaluateCurrentBtn").disabled = false;
    }
    $("generationNotice").textContent = "Generation complete.";
    await refreshStatus();
    await loadHistory();
  } catch (err) {
    $("generationNotice").textContent = `Error: ${err.message}`;
  } finally {
    $("generateBtn").disabled = false;
  }
});

async function runStreamingGeneration(payload) {
  const resp = await fetch("/api/generate/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok || !resp.body) {
    throw new Error(`Streaming failed (${resp.status})`);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let normalText = "";
  let steeredText = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";

    for (const frame of frames) {
      const lines = frame.split("\n");
      let eventType = "message";
      let dataStr = "";
      for (const line of lines) {
        if (line.startsWith("event:")) eventType = line.slice(6).trim();
        if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (!dataStr) continue;
      const data = JSON.parse(dataStr);

      if (eventType === "phase_start") {
        if (data.mode === "normal") $("normalMeta").textContent = "Streaming...";
        if (data.mode === "steered") $("steeredMeta").textContent = `Streaming (L${data.layer_idx})...`;
      } else if (eventType === "token") {
        if (data.mode === "normal") {
          normalText += data.token;
          $("normalOutput").textContent = normalText;
        } else if (data.mode === "steered") {
          steeredText += data.token;
          $("steeredOutput").textContent = steeredText;
        }
      } else if (eventType === "phase_end") {
        if (data.mode === "normal") $("normalMeta").textContent = `${data.latency_ms} ms`;
        if (data.mode === "steered") $("steeredMeta").textContent = `${data.latency_ms} ms`;
      } else if (eventType === "error") {
        throw new Error(data.detail || "Stream error");
      } else if (eventType === "done") {
        state.lastComparison = {
          prompt: payload.prompt,
          target_tone: payload.tone,
          normal_output: data.normal_output || "",
          steered_output: data.steered_output || "",
          vector_id: payload.vector_id || "",
          layer_idx: payload.layer_idx,
          strength: payload.strength,
        };
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Evaluate Current Outputs
// ---------------------------------------------------------------------------
$("evaluateCurrentBtn").addEventListener("click", async () => {
  if (!state.lastComparison) return;
  try {
    const res = await apiFetch("/api/evaluate", {
      method: "POST",
      body: JSON.stringify({ ...state.lastComparison, save: true }),
    });
    const ev = res.evaluation;
    $("evalNormalScore").textContent = ev.normal_score;
    $("evalSteeredScore").textContent = ev.steered_score;
    $("evalDelta").textContent = `${ev.score_delta >= 0 ? "+" : ""}${ev.score_delta}`;
    $("evalLimitations").textContent = ev.limitations;
    $("quickEvalBox").classList.remove("hidden");
    await loadEvaluations();
  } catch (err) {
    alert(`Evaluation failed: ${err.message}`);
  }
});

// ---------------------------------------------------------------------------
// Vectors
// ---------------------------------------------------------------------------
async function loadVectors() {
  const data = await apiFetch("/api/steering/vectors");
  state.vectors = data.vectors || [];

  const optionsHtml = state.vectors
    .map(
      (v) =>
        `<option value="${v.vector_id}">${v.name} (${v.target_tone} vs ${v.contrast_tone}, L${v.layer_idx})</option>`
    )
    .join("");

  $("vectorSelect").innerHTML = `<option value="">-- None (Unsteered only) --</option>${optionsHtml}`;
  $("presetVectorId").innerHTML = `<option value="">-- Select Vector --</option>${optionsHtml}`;

  $("vectorsList").innerHTML =
    state.vectors.length === 0
      ? `<p class="muted-note">No steering vectors built yet.</p>`
      : state.vectors
          .map(
            (v) => `
          <div class="list-item">
            <div>
              <strong>${v.name}</strong><br />
              <span class="muted-note">${v.target_tone} vs ${v.contrast_tone} | Layer ${v.layer_idx} | Norm: ${v.norm}</span><br />
              <span class="muted-note">ID: <code>${v.vector_id}</code></span>
            </div>
            <button class="btn btn-danger btn-sm" onclick="deleteVectorById('${v.vector_id}')">Delete</button>
          </div>`
          )
          .join("");
}

window.deleteVectorById = async (vectorId) => {
  if (!confirm(`Delete vector ${vectorId}?`)) return;
  await apiFetch(`/api/steering/vectors/${vectorId}`, { method: "DELETE" });
  await loadVectors();
};

$("refreshVectorsBtn").addEventListener("click", loadVectors);

$("buildVectorBtn").addEventListener("click", async () => {
  const targetExamples = $("vecTargetExamples").value.split("\n").map((s) => s.trim()).filter(Boolean);
  const contrastExamples = $("vecContrastExamples").value.split("\n").map((s) => s.trim()).filter(Boolean);
  const name = $("vecName").value.trim() || `${$("vecTargetTone").value} vs ${$("vecContrastTone").value}`;

  $("buildVectorBtn").disabled = true;
  $("vectorBuildNotice").textContent = "Extracting activations and building vector...";
  try {
    const res = await apiFetch("/api/steering/build", {
      method: "POST",
      body: JSON.stringify({
        name,
        target_tone: $("vecTargetTone").value.trim(),
        contrast_tone: $("vecContrastTone").value.trim(),
        target_examples: targetExamples,
        contrast_examples: contrastExamples,
        layer_idx: Number($("vecLayer").value),
        normalize: $("vecNormalize").checked,
      }),
    });
    $("vectorBuildNotice").textContent = `Built vector: ${res.vector.vector_id}`;
    await loadVectors();
    await refreshStatus();
  } catch (err) {
    $("vectorBuildNotice").textContent = `Error: ${err.message}`;
  } finally {
    $("buildVectorBtn").disabled = false;
  }
});

// ---------------------------------------------------------------------------
// Layer Sweep
// ---------------------------------------------------------------------------
$("runSweepBtn").addEventListener("click", async () => {
  const layers = $("sweepLayers")
    .value.split(",")
    .map((s) => Number(s.trim()))
    .filter((n) => !Number.isNaN(n));
  const targetExamples = $("sweepTargetExamples").value.split("\n").map((s) => s.trim()).filter(Boolean);
  const contrastExamples = $("sweepContrastExamples").value.split("\n").map((s) => s.trim()).filter(Boolean);

  $("runSweepBtn").disabled = true;
  $("sweepNotice").textContent = "Running layer sweep across selected layers...";
  try {
    const res = await apiFetch("/api/steering/layer-sweep", {
      method: "POST",
      body: JSON.stringify({
        prompt: $("sweepPrompt").value.trim(),
        target_tone: $("sweepTargetTone").value.trim(),
        contrast_tone: $("sweepContrastTone").value.trim(),
        target_examples: targetExamples,
        contrast_examples: contrastExamples,
        layers,
        strength: Number($("sweepStrength").value),
        max_new_tokens: 64,
        normalize: true,
      }),
    });

    $("sweepBaselineOutput").textContent = res.normal_output;
    $("sweepBaselineScore").textContent = res.normal_score;
    $("sweepRecommendedNote").textContent = res.recommended_note;

    $("sweepTableBody").innerHTML = res.results
      .map(
        (r) => `
      <tr>
        <td><strong>${r.layer_idx}</strong></td>
        <td>${r.vector_norm}</td>
        <td>${r.normal_score}</td>
        <td>${r.steered_score}</td>
        <td>${r.score_delta >= 0 ? "+" : ""}${r.score_delta}</td>
        <td>${r.latency_ms}</td>
        <td>${r.steered_output}</td>
        <td><button class="btn btn-primary btn-sm" onclick="useLayerFromSweep(${r.layer_idx})">Use Layer</button></td>
      </tr>`
      )
      .join("");

    $("sweepResultsContainer").classList.remove("hidden");
    $("sweepNotice").textContent = "Layer sweep complete.";
  } catch (err) {
    $("sweepNotice").textContent = `Error: ${err.message}`;
  } finally {
    $("runSweepBtn").disabled = false;
  }
});

window.useLayerFromSweep = (layerIdx) => {
  $("layerInput").value = layerIdx;
  $("vecLayer").value = layerIdx;
  $("presetLayer").value = layerIdx;
  alert(`Selected Layer ${layerIdx} in steering controls.`);
};

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------
async function loadPresets() {
  const data = await apiFetch("/api/presets");
  state.presets = data.presets || [];

  $("presetSelect").innerHTML =
    `<option value="">-- Custom Settings --</option>` +
    state.presets.map((p) => `<option value="${p.id}">${p.name} (${p.target_tone})</option>`).join("");

  $("presetsList").innerHTML =
    state.presets.length === 0
      ? `<p class="muted-note">No presets saved yet.</p>`
      : state.presets
          .map(
            (p) => `
          <div class="list-item">
            <div>
              <strong>${p.name}</strong>
              <span class="badge ${p.measured ? "badge-ok" : "badge-neutral"}">${p.measured ? "Measured" : "Unmeasured"}</span>
              <br />
              <span class="muted-note">${p.description || "No description"}</span><br />
              <span class="muted-note">Tone: ${p.target_tone} | Layer ${p.layer_idx} | Strength ${p.strength}</span>
            </div>
            <div class="btn-row">
              <button class="btn btn-secondary btn-sm" onclick="editPreset(${p.id})">Edit</button>
              <button class="btn btn-danger btn-sm" onclick="deletePreset(${p.id})">Delete</button>
            </div>
          </div>`
          )
          .join("");
}

window.editPreset = (id) => {
  const p = state.presets.find((item) => item.id === id);
  if (!p) return;
  $("editingPresetId").value = p.id;
  $("presetFormTitle").textContent = `Edit Preset: ${p.name}`;
  $("presetName").value = p.name;
  $("presetDesc").value = p.description || "";
  $("presetTone").value = p.target_tone;
  $("presetContrast").value = p.contrast_tone || "";
  $("presetVectorId").value = p.vector_id || "";
  $("presetLayer").value = p.layer_idx;
  $("presetStrength").value = p.strength;
  $("cancelPresetEditBtn").classList.remove("hidden");
};

$("cancelPresetEditBtn").addEventListener("click", () => {
  $("editingPresetId").value = "";
  $("presetFormTitle").textContent = "Create Tone Preset";
  $("cancelPresetEditBtn").classList.add("hidden");
});

window.deletePreset = async (id) => {
  if (!confirm("Delete this preset?")) return;
  await apiFetch(`/api/presets/${id}`, { method: "DELETE" });
  await loadPresets();
};

$("savePresetBtn").addEventListener("click", async () => {
  const editingId = $("editingPresetId").value;
  const payload = {
    name: $("presetName").value.trim(),
    description: $("presetDesc").value.trim(),
    target_tone: $("presetTone").value.trim(),
    contrast_tone: $("presetContrast").value.trim(),
    vector_id: $("presetVectorId").value,
    layer_idx: Number($("presetLayer").value),
    strength: Number($("presetStrength").value),
  };

  if (!payload.name || !payload.target_tone) {
    alert("Preset name and target tone are required.");
    return;
  }

  try {
    if (editingId) {
      await apiFetch(`/api/presets/${editingId}`, {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      $("presetNotice").textContent = "Preset updated.";
    } else {
      await apiFetch("/api/presets", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      $("presetNotice").textContent = "Preset created.";
    }
    $("editingPresetId").value = "";
    $("presetFormTitle").textContent = "Create Tone Preset";
    $("cancelPresetEditBtn").classList.add("hidden");
    await loadPresets();
  } catch (err) {
    $("presetNotice").textContent = `Error: ${err.message}`;
  }
});

$("refreshPresetsBtn").addEventListener("click", loadPresets);

// ---------------------------------------------------------------------------
// Evaluation & History Tables
// ---------------------------------------------------------------------------
async function loadEvaluations() {
  const data = await apiFetch("/api/evaluate/results");
  const rows = data.results || [];
  $("evalTableBody").innerHTML =
    rows.length === 0
      ? `<tr><td colspan="7" class="muted-note">No evaluations recorded yet.</td></tr>`
      : rows
          .map(
            (r) => `
          <tr>
            <td>${new Date(r.created_at).toLocaleString()}</td>
            <td>${r.target_tone}</td>
            <td>L${r.layer_idx ?? "-"} / ${r.strength}</td>
            <td>${r.normal_score}</td>
            <td>${r.steered_score}</td>
            <td>${r.score_delta >= 0 ? "+" : ""}${r.score_delta}</td>
            <td>${r.prompt}</td>
          </tr>`
          )
          .join("");
}

async function loadHistory() {
  const data = await apiFetch("/api/history");
  const rows = data.history || [];
  $("historyTableBody").innerHTML =
    rows.length === 0
      ? `<tr><td colspan="5" class="muted-note">No generation history yet.</td></tr>`
      : rows
          .map(
            (h) => `
          <tr>
            <td>${new Date(h.created_at).toLocaleString()}</td>
            <td>${h.prompt}</td>
            <td>${h.tone || "-"} / L${h.layer_idx ?? "-"} / ${h.strength}</td>
            <td>${h.normal_output || "-"}</td>
            <td>${h.steered_output || "-"}</td>
          </tr>`
          )
          .join("");
}

$("refreshEvalBtn").addEventListener("click", loadEvaluations);
$("refreshHistoryBtn").addEventListener("click", loadHistory);
$("clearHistoryBtn").addEventListener("click", async () => {
  if (!confirm("Clear all generation history?")) return;
  await apiFetch("/api/history", { method: "DELETE" });
  await loadHistory();
});

// Initial load
(async function init() {
  await refreshStatus();
  await Promise.all([loadVectors(), loadPresets(), loadEvaluations(), loadHistory()]);
})();
