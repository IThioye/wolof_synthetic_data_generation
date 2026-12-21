const BATCH_SIZE = 20;

const state = {
  records: [],
  currentCorrection: 0,
  correctionQueue: [],
  batchStartedAt: Date.now(),
};

const byId = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function setPhase(number) {
  [1, 2, 3].forEach((value) => {
    byId(`phase-${value}`).classList.toggle("hidden", value !== number);
    byId(`step-marker-${value}`).classList.toggle("active", value === number);
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function updateProgress(progress) {
  const saved = Number(progress.campaign_saved ?? progress.saved ?? 0);
  const total = Number(progress.total ?? 0);
  byId("saved-count").textContent = saved;
  byId("remaining-count").textContent = Math.max(total - saved, 0);
  byId("total-count").textContent = `${total} cached suggestions`;
  byId("progress-bar").style.width = `${total ? (100 * saved) / total : 0}%`;
  byId("memory-forms").textContent = progress.memory_surface_forms ?? 0;
  byId("memory-count").textContent = progress.memory_confirmations ?? 0;
}

function initializeRecord(record) {
  record.status = "keep";
  record.selected = new Map();
  record.replacement_units.forEach((unit) => {
    if (unit.auto_selected) {
      record.selected.set(unit.unit_index, {
        correction: unit.memory_default,
        completed: true,
        confirmation_source: "memory_confirmed",
      });
    }
  });
  record.finalSentence = record.auto_sentence;
}

function statusOptions(selected) {
  const values = [
    ["keep", "Keep as gold"],
    ["discard_false_positive", "False positive"],
    ["discard_uninteresting", "Uninteresting"],
    ["skip_uncertain", "Uncertain"],
  ];
  return values.map(([value, label]) => `<option value="${value}" ${selected === value ? "selected" : ""}>${label}</option>`).join("");
}

function renderSentenceList() {
  const container = byId("sentence-list");
  container.innerHTML = state.records.map((record, recordIndex) => {
    const tokens = record.replacement_units.map((unit) => {
      const selected = record.selected.has(unit.unit_index);
      const classes = ["token-button"];
      if (selected) classes.push("selected");
      if (unit.memory_default) classes.push("memory");
      if (unit.changed_from_input) classes.push("oolel-change");
      if (unit.model_disagreement) classes.push("model-disagreement");
      if (!unit.oolel_text) classes.push("deleted-unit");
      const display = unit.oolel_text || `[deleted: ${unit.source_text}]`;
      const title = unit.memory_default
        ? `Aligned input: ${unit.source_text || "none"}. Earlier correction: ${unit.memory_default}`
        : `Aligned input used for candidates: ${unit.source_text || "none (Oolel insertion)"}`;
      const altTitle = unit.mono_text ? ` · MoNoise: ${unit.mono_text}` : "";
      return `<button type="button" class="${classes.join(" ")}" data-record="${recordIndex}" data-unit="${unit.unit_index}" title="${escapeHtml(title + altTitle)}">${escapeHtml(display)}</button>`;
    }).join("");
    const memoryNote = record.memory_applied_count
      ? `<p class="memory-hint">${record.memory_applied_count} earlier correction(s) preselected for confirmation.</p>`
      : "";
    return `<article class="sentence-card">
      <div class="card-head">
        <span class="sentence-number">Sentence ${recordIndex + 1} · source ${record.source_index}</span>
        <select class="status-select" data-record="${recordIndex}" aria-label="Annotation status">${statusOptions(record.status)}</select>
      </div>
      <p class="source-line"><b>Input:</b> ${escapeHtml(record.comment)}</p>
      ${record.mono_sentence ? `<p class="source-line"><b>MoNoise:</b> ${escapeHtml(record.mono_sentence)}</p><small>F5 draft below. Underlined words have a different aligned MoNoise proposal. Select any word to edit; check spacing in the final sentence.</small>` : ""}
      <div class="token-line" aria-label="Oolel replacement units">${tokens || "<em>No Oolel token</em>"}</div>
      ${memoryNote}
    </article>`;
  }).join("");

  container.querySelectorAll(".token-button").forEach((button) => {
    button.addEventListener("click", () => {
      const record = state.records[Number(button.dataset.record)];
      const unitIndex = Number(button.dataset.unit);
      if (record.selected.has(unitIndex)) {
        record.selected.delete(unitIndex);
      } else {
        record.selected.set(unitIndex, {
          correction: "",
          completed: false,
          confirmation_source: "manual",
        });
      }
      renderSentenceList();
      updateSelectionSummary();
    });
  });
  container.querySelectorAll(".status-select").forEach((select) => {
    select.addEventListener("change", () => {
      state.records[Number(select.dataset.record)].status = select.value;
      updateSelectionSummary();
    });
  });
  updateSelectionSummary();
}

function updateSelectionSummary() {
  const kept = state.records.filter((record) => record.status === "keep");
  const selected = kept.reduce((sum, record) => sum + record.selected.size, 0);
  byId("selection-summary").textContent = `${kept.length} kept sentence(s) · ${selected} selected Oolel replacement(s)`;
}

function buildCorrectionQueue() {
  state.correctionQueue = [];
  state.records.forEach((record, recordIndex) => {
    if (record.status !== "keep") return;
    [...record.selected.keys()].sort((a, b) => a - b).forEach((unitIndex) => {
      state.correctionQueue.push({ recordIndex, unitIndex });
    });
  });
}

function activeCorrection() {
  const pointer = state.correctionQueue[state.currentCorrection];
  if (!pointer) return null;
  const record = state.records[pointer.recordIndex];
  const unit = record.replacement_units[pointer.unitIndex];
  return { pointer, record, unit, selection: record.selected.get(pointer.unitIndex) };
}

function candidateTitle(unit, suggestion) {
  const detail = unit.candidate_details?.[suggestion];
  if (!detail) return "";
  return [detail.pos, detail.definition, detail.score !== undefined ? `distance: ${detail.score}` : ""].filter(Boolean).join(" · ");
}

function renderCorrection() {
  const active = activeCorrection();
  if (!active) {
    renderFinalReview();
    setPhase(3);
    return;
  }
  const { record, unit, selection } = active;
  byId("correction-counter").textContent = `${state.currentCorrection + 1} / ${state.correctionQueue.length}`;
  byId("correction-input-context").textContent = record.input_sentence;
  byId("correction-oolel-context").textContent = record.auto_sentence;
  byId("mono-context-block").classList.toggle("hidden", !record.mono_sentence);
  byId("correction-mono-context").textContent = record.mono_sentence || "";
  byId("observed-token").textContent = unit.oolel_text || `(Oolel deleted “${unit.source_text}”)`;
  byId("correction-value").value = selection.correction;
  byId("correction-message").textContent = "";
  byId("previous-correction").disabled = state.currentCorrection === 0;
  byId("next-correction").innerHTML = state.currentCorrection + 1 === state.correctionQueue.length
    ? "Review complete sentences <span>→</span>"
    : "Confirm &amp; next <span>→</span>";

  byId("oolel-alignment-panel").innerHTML = unit.source_text
    ? `<b>Aligned input used to retrieve candidates:</b> ${escapeHtml(unit.source_text)}${unit.source_count > 1 ? " <small>(multi-token input span)</small>" : ""}`
    : `<b>Aligned input:</b> none — this is an Oolel insertion, so only manual/delete review is reliable`;

  const memoryPanel = byId("memory-panel");
  if (unit.memory_options.length) {
    memoryPanel.classList.remove("hidden");
    memoryPanel.innerHTML = `<b>Earlier decisions for input “${escapeHtml(unit.source_text)}”:</b> ${unit.memory_options.map((option) => `${escapeHtml(option.correction)} (${option.count}/${unit.memory_options.reduce((sum, row) => sum + row.count, 0)})`).join(", ")}`;
  } else {
    memoryPanel.classList.add("hidden");
    memoryPanel.innerHTML = "";
  }

  byId("candidate-list").innerHTML = unit.suggestions.map((suggestion) => {
    const activeClass = suggestion === selection.correction ? " active" : "";
    const oolelClass = suggestion === unit.oolel_text ? " oolel-candidate" : "";
    const inputClass = suggestion === unit.source_text && suggestion !== unit.oolel_text ? " input-candidate" : "";
    const sources = [oolelClass && (record.mono_sentence ? "F5" : "Oolel"), suggestion === unit.source_text && "input",
      suggestion === unit.mono_text && "MoNoise"].filter(Boolean);
    const suffix = sources.length ? ` <small>${sources.join(" / ")}</small>` : "";
    return `<button type="button" class="candidate${activeClass}${oolelClass}${inputClass}" data-value="${escapeHtml(suggestion)}" title="${escapeHtml(candidateTitle(unit, suggestion))}">${escapeHtml(suggestion)}${suffix}</button>`;
  }).join("");
  byId("candidate-list").querySelectorAll(".candidate").forEach((button) => {
    button.addEventListener("click", () => {
      byId("correction-value").value = button.dataset.value;
      selection.correction = button.dataset.value;
      selection.starting_candidate = button.dataset.value;
      selection.completed = true;
      if (unit.memory_options.some((option) => option.correction === button.dataset.value)) {
        selection.confirmation_source = "memory_confirmed";
      } else if (unit.oolel_text === button.dataset.value) {
        selection.confirmation_source = "kept_oolel";
      } else if (unit.source_text === button.dataset.value) {
        selection.confirmation_source = "restored_input";
      } else if (unit.mono_text === button.dataset.value) {
        selection.confirmation_source = "monoise_candidate";
      } else {
        selection.confirmation_source = "lookup_candidate";
      }
      renderCorrection();
    });
  });
  byId("correction-value").focus();
}

function commitCorrection({ allowEmpty = false } = {}) {
  const active = activeCorrection();
  if (!active) return true;
  const value = byId("correction-value").value.trim();
  if (!value && !allowEmpty) {
    byId("correction-message").textContent = "Choose or type a correction. Use ‘Delete this token’ for deletion.";
    return false;
  }
  active.selection.correction = value;
  active.selection.completed = true;
  if (!["lookup_candidate", "kept_oolel", "restored_input", "memory_confirmed","monoise_candidate"].includes(active.selection.confirmation_source)) {
    active.selection.confirmation_source = value ? "manual" : "deletion";
  }
  return true;
}

function reconstructSentence(record) {
  const replacements = new Map();
  record.selected.forEach((selection, unitIndex) => replacements.set(unitIndex, selection.correction));
  return record.replacement_units
    .map((unit) => replacements.has(unit.unit_index) ? replacements.get(unit.unit_index) : unit.oolel_text)
    .filter((text) => String(text).trim())
    .join(" ")
    .replace(/\s+/g, " ")
    .trim();
}

function renderFinalReview() {
  const container = byId("final-review-list");
  container.innerHTML = state.records.map((record, index) => {
    if (record.status !== "keep") {
      return `<article class="final-card"><h3>Sentence ${index + 1}</h3><p class="final-source">${escapeHtml(record.comment)}</p><p class="discard-summary">Not retained: ${escapeHtml(record.status.replaceAll("_", " "))}</p></article>`;
    }
    const draft = record.selected.size ? reconstructSentence(record) : record.auto_sentence;
    if (draft !== record.lastDraft) record.finalSentence = draft;
    record.lastDraft = draft;
    return `<article class="final-card">
      <h3>Sentence ${index + 1} · final human reference</h3>
      <p class="final-source">Original: ${escapeHtml(record.comment)}<br>Oolel: ${escapeHtml(record.auto_sentence)}${record.mono_sentence ? `<br>MoNoise: ${escapeHtml(record.mono_sentence)}` : ""}</p>
      <textarea data-record="${index}" spellcheck="false">${escapeHtml(record.finalSentence)}</textarea>
    </article>`;
  }).join("");
  container.querySelectorAll("textarea").forEach((textarea) => {
    textarea.addEventListener("input", () => {
      state.records[Number(textarea.dataset.record)].finalSentence = textarea.value;
    });
  });
}

async function loadBatch(after = -1) {
  byId("loading").classList.remove("hidden");
  byId("empty-state").classList.add("hidden");
  [1, 2, 3].forEach((number) => byId(`phase-${number}`).classList.add("hidden"));
  const response = await fetch(
    `/api/batch?after=${encodeURIComponent(after)}&size=${BATCH_SIZE}`,
  );
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Unable to load the batch");
  updateProgress(payload.progress);
  state.records = payload.records;
  state.records.forEach(initializeRecord);
  state.batchStartedAt = Date.now();
  byId("loading").classList.add("hidden");
  if (!state.records.length) {
    byId("empty-state").classList.remove("hidden");
    return;
  }
  renderSentenceList();
  setPhase(1);
}

async function saveBatch() {
  const invalid = state.records.find((record) => record.status === "keep" && !record.finalSentence.trim());
  if (invalid) {
    byId("save-message").textContent = "Every kept sentence requires a final reviewed text.";
    return;
  }
  const elapsed = Math.max(Date.now() - state.batchStartedAt, 0);
  const perRowElapsed = Math.round(elapsed / Math.max(state.records.length, 1));
  const items = state.records.map((record) => ({
    position: record.position,
    source_index: record.source_index,
    status: record.status,
    manual_sentence: record.status === "keep" ? record.finalSentence.trim() : "",
    elapsed_ms: perRowElapsed,
    corrections: [...record.selected.entries()].map(([unitIndex, selection]) => ({
      unit_index: unitIndex,
      observed_oolel: record.replacement_units[unitIndex].oolel_text,
      source_text: record.replacement_units[unitIndex].source_text,
      correction: selection.correction,
      confirmation_source: selection.confirmation_source,
      starting_candidate: selection.starting_candidate ?? null,
    })),
  }));
  const button = byId("save-batch");
  button.disabled = true;
  byId("save-message").textContent = "Saving…";
  try {
    const response = await fetch("/api/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Unable to save the batch");
    updateProgress(payload.progress);
    const lastPosition = state.records[state.records.length - 1].position;
    await loadBatch(lastPosition);
  } catch (error) {
    byId("save-message").textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

byId("review-corrections").addEventListener("click", () => {
  buildCorrectionQueue();
  state.currentCorrection = 0;
  if (!state.correctionQueue.length) {
    renderFinalReview();
    setPhase(3);
  } else {
    renderCorrection();
    setPhase(2);
  }
});
byId("back-to-selection").addEventListener("click", () => {
  renderSentenceList();
  setPhase(1);
});
byId("previous-correction").addEventListener("click", () => {
  commitCorrection();
  state.currentCorrection = Math.max(0, state.currentCorrection - 1);
  renderCorrection();
});
byId("next-correction").addEventListener("click", () => {
  if (!commitCorrection()) return;
  if (state.currentCorrection + 1 < state.correctionQueue.length) {
    state.currentCorrection += 1;
    renderCorrection();
  } else {
    renderFinalReview();
    setPhase(3);
  }
});
byId("correction-value").addEventListener("input", () => {
  const active = activeCorrection();
  if (active) {
    active.selection.correction = byId("correction-value").value.trim();
    active.selection.completed = Boolean(active.selection.correction);
    active.selection.confirmation_source = "manual";
  }
});
byId("correction-value").addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    byId("next-correction").click();
  }
});
byId("delete-token").addEventListener("click", () => {
  byId("correction-value").value = "";
  const active = activeCorrection();
  active.selection.correction = "";
  active.selection.completed = true;
  active.selection.confirmation_source = "deletion";
  if (state.currentCorrection + 1 < state.correctionQueue.length) {
    state.currentCorrection += 1;
    renderCorrection();
  } else {
    renderFinalReview();
    setPhase(3);
  }
});
byId("back-to-corrections").addEventListener("click", () => {
  if (state.correctionQueue.length) {
    state.currentCorrection = state.correctionQueue.length - 1;
    renderCorrection();
    setPhase(2);
  } else {
    renderSentenceList();
    setPhase(1);
  }
});
byId("save-batch").addEventListener("click", saveBatch);

loadBatch().catch((error) => {
  byId("loading").textContent = error.message;
});
