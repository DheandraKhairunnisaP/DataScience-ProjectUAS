let schemas = {};
let activeDatasetId = 1;

const statusDot = document.getElementById("statusDot");
const apiStatus = document.getElementById("apiStatus");
const serverErrorBanner = document.getElementById("serverErrorBanner");
const serverErrorDetail = document.getElementById("serverErrorDetail");
const retryInitBtn = document.getElementById("retryInitBtn");

const toggleFarm = document.getElementById("toggleFarm");
const toggleSensor = document.getElementById("toggleSensor");
const coreFields = document.getElementById("coreFields");
const detailFields = document.getElementById("detailFields");
const detailLabel = document.getElementById("detailLabel");
const presetButtons = document.getElementById("presetButtons");
const liveInteraction = document.getElementById("liveInteraction");
const formValidationError = document.getElementById("formValidationError");
const predictForm = document.getElementById("predictForm");
const predictBtn = document.getElementById("predictBtn");

const telemetryState = document.getElementById("telemetryState");
const yieldOutput = document.getElementById("yieldOutput");
const deltaBox = document.getElementById("deltaBox");
const deltaValue = document.getElementById("deltaValue");
const metaModel = document.getElementById("metaModel");
const metaMetrics = document.getElementById("metaMetrics");
const metaBaseline = document.getElementById("metaBaseline");
const metaLatency = document.getElementById("metaLatency");
const advisoryText = document.getElementById("advisoryText");

const batchForm = document.getElementById("batchForm");
const csvFileInput = document.getElementById("csvFileInput");
const fileLabel = document.getElementById("fileLabel");
const fileMeta = document.getElementById("fileMeta");
const batchSubmitBtn = document.getElementById("batchSubmitBtn");
const batchStatus = document.getElementById("batchStatus");
const evalTableBody = document.getElementById("evalTableBody");

async function initApp() {
  serverErrorBanner.classList.add("hidden");
  statusDot.className = "status-dot";
  apiStatus.textContent = "MENGHUBUNGKAN...";

  try {
    const [schemaRes, evalRes] = await Promise.all([
      fetch("/api/schemas"),
      fetch("/api/evaluation"),
    ]);

    if (!schemaRes.ok) {
      throw new Error(`HTTP ${schemaRes.status} dari /api/schemas.`);
    }

    schemas = await schemaRes.json();
    statusDot.className = "status-dot ready";
    apiStatus.textContent = "3 MODEL SIAP";

    syncRouteFromToggles(false);

    if (evalRes.ok) {
      const evalData = await evalRes.json();
      renderEvaluationTable(evalData);
    }
  } catch (err) {
    statusDot.className = "status-dot error";
    apiStatus.textContent = "OFFLINE";
    serverErrorBanner.classList.remove("hidden");
    serverErrorDetail.textContent = `${err.message} Jalankan uvicorn backend.main:app terlebih dahulu.`;
    telemetryState.textContent = "OFFLINE";
  }
}

function setupTabs() {
  const buttons = document.querySelectorAll(".mode-tab");
  const panels = document.querySelectorAll(".tab-panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      panels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });
}

function resolveRouteId() {
  if (toggleSensor.checked) return 3;
  if (toggleFarm.checked) return 2;
  return 1;
}

function syncToggleStyles() {
  toggleFarm.closest(".toggle-box").classList.toggle("checked", toggleFarm.checked);
  toggleSensor.closest(".toggle-box").classList.toggle("checked", toggleSensor.checked);
}

function readCurrentUniversalValues() {
  const prevDs = schemas[String(activeDatasetId)];
  if (!prevDs) return {};
  const rainEl = document.getElementById(`field_${prevDs.rain_col}`);
  const tempEl = document.getElementById(`field_${prevDs.temp_col}`);
  const cropEl = document.getElementById(`field_${prevDs.crop_col}`);
  return {
    rain: rainEl ? parseFloat(rainEl.value) : null,
    temp: tempEl ? parseFloat(tempEl.value) : null,
    crop: cropEl ? cropEl.value : null,
  };
}

function syncRouteFromToggles(carryValues = true) {
  const carried = carryValues ? readCurrentUniversalValues() : {};
  activeDatasetId = resolveRouteId();
  syncToggleStyles();

  const ds = schemas[String(activeDatasetId)];
  if (!ds) return;

  const detailTitles = {
    1: "KONTEKS MAKRO (NEGARA & PESTISIDA)",
    2: "DETAIL MANAJEMEN LAHAN",
    3: "DETAIL SENSOR TANAH & DOSIS",
  };
  detailLabel.textContent = detailTitles[activeDatasetId];
  metaModel.textContent = `${ds.model_name} (${ds.code})`;
  metaMetrics.textContent = `R² ${ds.test_r2.toFixed(4)} / RMSE ${ds.test_rmse.toFixed(2)}`;
  formValidationError.classList.add("hidden");

  renderPresets(ds);
  renderFields(ds);
  applyPreset("normal", false);

  if (carryValues) {
    applyCarriedValues(ds, carried);
  }

  updateInteractionPreview();
  runSinglePrediction();
}

function applyCarriedValues(ds, carried) {
  const rainField = ds.fields.find((f) => f.name === ds.rain_col);
  const tempField = ds.fields.find((f) => f.name === ds.temp_col);
  const cropField = ds.fields.find((f) => f.name === ds.crop_col);

  if (rainField && carried.rain !== null && !Number.isNaN(carried.rain)) {
    const rainEl = document.getElementById(`field_${ds.rain_col}`);
    if (rainEl) {
      rainEl.value = Math.min(rainField.max, Math.max(rainField.min, carried.rain));
    }
  }

  if (tempField && carried.temp !== null && !Number.isNaN(carried.temp)) {
    const tempEl = document.getElementById(`field_${ds.temp_col}`);
    if (tempEl) {
      tempEl.value = Math.min(tempField.max, Math.max(tempField.min, carried.temp));
    }
  }

  if (cropField && carried.crop) {
    const cropEl = document.getElementById(`field_${ds.crop_col}`);
    const lowerPrev = carried.crop.toLowerCase();
    const matched = (cropField.options || []).find((opt) => {
      const lowerOpt = opt.toLowerCase();
      return lowerOpt === lowerPrev || lowerOpt.includes(lowerPrev) || lowerPrev.includes(lowerOpt);
    });
    if (cropEl && matched) {
      cropEl.value = matched;
    }
  }
}

toggleFarm.addEventListener("change", () => {
  if (toggleFarm.checked && toggleSensor.checked) {
    toggleSensor.checked = false;
  }
  syncRouteFromToggles(true);
});

toggleSensor.addEventListener("change", () => {
  if (toggleSensor.checked && toggleFarm.checked) {
    toggleFarm.checked = false;
  }
  syncRouteFromToggles(true);
});

function renderPresets(ds) {
  presetButtons.innerHTML = "";
  Object.entries(ds.presets).forEach(([key, preset]) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `preset-btn ${key === "drought" || key === "heatwave" ? "anomaly" : ""}`;
    btn.textContent = preset.label;
    btn.addEventListener("click", () => applyPreset(key, true));
    presetButtons.appendChild(btn);
  });
}

function buildFieldElement(field) {
  const wrapper = document.createElement("div");
  wrapper.className = "field-item";

  const label = document.createElement("label");
  label.setAttribute("for", `field_${field.name}`);
  const labelText = document.createElement("span");
  labelText.textContent = field.label;
  label.appendChild(labelText);

  if (field.type === "number") {
    const rangeSpan = document.createElement("span");
    rangeSpan.className = "field-range";
    rangeSpan.textContent = `${field.min}..${field.max}`;
    label.appendChild(rangeSpan);
  }
  wrapper.appendChild(label);

  if (field.type === "select") {
    const select = document.createElement("select");
    select.id = `field_${field.name}`;
    select.name = field.name;
    (field.options || []).forEach((opt) => {
      const option = document.createElement("option");
      option.value = opt;
      option.textContent = opt;
      select.appendChild(option);
    });
    wrapper.appendChild(select);
  } else if (field.type === "boolean") {
    const select = document.createElement("select");
    select.id = `field_${field.name}`;
    select.name = field.name;
    select.innerHTML = '<option value="true">Ya</option><option value="false">Tidak</option>';
    wrapper.appendChild(select);
  } else {
    const input = document.createElement("input");
    input.type = "number";
    input.id = `field_${field.name}`;
    input.name = field.name;
    input.min = field.min;
    input.max = field.max;
    input.step = field.step;
    input.required = true;
    input.addEventListener("input", () => {
      validateField(input, field);
      updateInteractionPreview();
    });
    wrapper.appendChild(input);
  }

  return wrapper;
}

function renderFields(ds) {
  coreFields.innerHTML = "";
  detailFields.innerHTML = "";
  ds.fields.forEach((field) => {
    const el = buildFieldElement(field);
    if (field.group === "core") {
      coreFields.appendChild(el);
    } else {
      detailFields.appendChild(el);
    }
  });
}

function validateField(inputEl, field) {
  const val = parseFloat(inputEl.value);
  const invalid = Number.isNaN(val) || val < field.min || val > field.max;
  inputEl.classList.toggle("invalid", invalid);
  return !invalid;
}

function validateAllFields() {
  const ds = schemas[String(activeDatasetId)];
  const invalidNames = [];
  ds.fields.forEach((field) => {
    if (field.type !== "number") return;
    const el = document.getElementById(`field_${field.name}`);
    if (el && !validateField(el, field)) {
      invalidNames.push(`${field.label} (${field.min}–${field.max})`);
    }
  });

  if (invalidNames.length > 0) {
    formValidationError.textContent = `Di luar rentang: ${invalidNames.join(", ")}.`;
    formValidationError.classList.remove("hidden");
    return false;
  }

  formValidationError.classList.add("hidden");
  return true;
}

function applyPreset(presetKey, triggerPredict = true) {
  const ds = schemas[String(activeDatasetId)];
  const preset = ds.presets[presetKey];
  if (!preset) return;

  ds.fields.forEach((field) => {
    const el = document.getElementById(`field_${field.name}`);
    if (!el) return;
    const val = preset.values[field.name];
    if (field.type === "boolean") {
      el.value = val ? "true" : "false";
    } else if (val !== undefined) {
      el.value = val;
      el.classList.remove("invalid");
    }
  });

  formValidationError.classList.add("hidden");
  updateInteractionPreview();
  if (triggerPredict) {
    runSinglePrediction();
  }
}

function collectFeatures() {
  const ds = schemas[String(activeDatasetId)];
  const features = {};
  ds.fields.forEach((field) => {
    const el = document.getElementById(`field_${field.name}`);
    if (!el) return;
    if (field.type === "number") {
      features[field.name] = parseFloat(el.value);
    } else if (field.type === "boolean") {
      features[field.name] = el.value === "true";
    } else {
      features[field.name] = el.value;
    }
  });
  return features;
}

function updateInteractionPreview() {
  const ds = schemas[String(activeDatasetId)];
  if (!ds) return;
  const rainEl = document.getElementById(`field_${ds.rain_col}`);
  const tempEl = document.getElementById(`field_${ds.temp_col}`);
  const rain = parseFloat(rainEl ? rainEl.value : 0) || 0;
  const temp = parseFloat(tempEl ? tempEl.value : 0) || 0;
  liveInteraction.textContent = (rain * temp).toLocaleString("id-ID", {
    maximumFractionDigits: 2,
  });
}

async function runSinglePrediction() {
  if (!validateAllFields()) return;

  predictBtn.disabled = true;
  predictBtn.textContent = "MENGHITUNG...";
  telemetryState.textContent = "PROSES";

  try {
    const features = collectFeatures();
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset: activeDatasetId,
        features,
      }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Inferensi gagal.");
    }

    telemetryState.textContent = "SELESAI";
    yieldOutput.textContent = data.predicted_yield_tons_per_ha.toFixed(4);
    metaModel.textContent = `${data.model_name} (${data.route_title})`;
    metaMetrics.textContent = `R² ${data.test_r2.toFixed(4)} / RMSE ${data.test_rmse.toFixed(2)}`;
    metaBaseline.textContent = `${data.baseline_yield_tons_per_ha.toFixed(4)} tons/ha`;
    metaLatency.textContent = `${data.inference_ms.toFixed(2)} ms`;

    const delta = data.delta_pct;
    const sign = delta > 0 ? "+" : "";
    deltaValue.textContent = `${sign}${delta.toFixed(2)}%`;

    deltaBox.classList.remove("negative", "warning");
    if (delta <= -10) {
      deltaBox.classList.add("negative");
      advisoryText.textContent = `Risiko tinggi: hasil turun ${Math.abs(delta).toFixed(1)}% dari kondisi normal.`;
    } else if (delta < -2) {
      deltaBox.classList.add("warning");
      advisoryText.textContent = `Anomali moderat: hasil terkoreksi ${Math.abs(delta).toFixed(1)}% dari normal.`;
    } else {
      advisoryText.textContent = `Stabil: produktivitas ${sign}${delta.toFixed(1)}% terhadap skenario normal.`;
    }
  } catch (err) {
    telemetryState.textContent = "GALAT";
    advisoryText.textContent = err.message;
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Prediksi Hasil Panen";
  }
}

predictForm.addEventListener("submit", (e) => {
  e.preventDefault();
  runSinglePrediction();
});

retryInitBtn.addEventListener("click", initApp);

csvFileInput.addEventListener("change", () => {
  const file = csvFileInput.files[0];
  if (file) {
    fileLabel.textContent = file.name;
    fileMeta.textContent = `${(file.size / 1024).toFixed(1)} KB • Skema akan dideteksi otomatis`;
    batchSubmitBtn.disabled = false;
  } else {
    fileLabel.textContent = "Klik untuk memilih berkas CSV";
    fileMeta.textContent = "Belum ada berkas dipilih.";
    batchSubmitBtn.disabled = true;
  }
});

batchForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = csvFileInput.files[0];
  if (!file) return;

  batchSubmitBtn.disabled = true;
  batchSubmitBtn.textContent = "MENDETEKSI & MEMPROSES...";
  batchStatus.classList.remove("hidden", "error");
  batchStatus.textContent = "Mendeteksi kolom CSV dan menjalankan model terbaik...";

  try {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch("/api/predict-batch", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errData = await response.json();
      throw new Error(errData.detail || "Gagal memproses CSV.");
    }

    const detectedDs = response.headers.get("X-Detected-Dataset") || "auto";
    const detectedModel = response.headers.get("X-Detected-Model") || "Model Terpilih";
    const detectedRoute = response.headers.get("X-Detected-Route") || "";

    const blob = await response.blob();
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `predictions_dataset_${detectedDs}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.URL.revokeObjectURL(url);

    batchStatus.textContent = `Selesai — terdeteksi sebagai ${detectedRoute} (${detectedModel}). Berkas hasil diunduh.`;
  } catch (err) {
    batchStatus.classList.add("error");
    batchStatus.textContent = err.message;
  } finally {
    batchSubmitBtn.disabled = false;
    batchSubmitBtn.textContent = "Proses & Unduh Hasil";
  }
});

function renderEvaluationTable(evalData) {
  const winners = new Map(
    (evalData.best_models || []).map((w) => [w.Dataset, w.Best_Model])
  );

  const rows = evalData.all_models || [];
  if (rows.length === 0) {
    evalTableBody.innerHTML = '<tr><td colspan="9" class="empty-cell">Data evaluasi tidak ditemukan.</td></tr>';
    return;
  }

  evalTableBody.innerHTML = "";
  rows.forEach((row) => {
    const isWinner = winners.get(row.Dataset) === row.Model_Family;
    const tr = document.createElement("tr");
    if (isWinner) tr.classList.add("winner-row");
    tr.innerHTML = `
      <td>${row.Dataset}</td>
      <td>${row.Model_Family}</td>
      <td class="num-col">${Number(row.Test_Samples).toLocaleString("id-ID")}</td>
      <td class="num-col">${Number(row.Val_RMSE).toFixed(4)}</td>
      <td class="num-col">${Number(row.Test_RMSE).toFixed(4)}</td>
      <td class="num-col">${Number(row.Test_MAE).toFixed(4)}</td>
      <td class="num-col">${Number(row.Test_R2).toFixed(4)}</td>
      <td class="num-col">${Number(row.Inference_ms_per_1k).toFixed(3)}</td>
      <td>${isWinner ? '<span class="winner-stamp">Terpilih</span>' : "-"}</td>
    `;
    evalTableBody.appendChild(tr);
  });
}

const TOUR_STORAGE_KEY = "agroclimate_tour_seen_v1";

function startGuidedTour() {
  if (!window.driver || !window.driver.js || !window.driver.js.driver) return;

  const singleTabBtn = document.querySelector('.mode-tab[data-tab="singleTab"]');
  if (singleTabBtn && !singleTabBtn.classList.contains("active")) {
    singleTabBtn.click();
  }

  const createDriver = window.driver.js.driver;
  const tour = createDriver({
    showProgress: true,
    animate: false,
    allowClose: true,
    popoverClass: "agro-driver-popover",
    nextBtnText: "Lanjut",
    prevBtnText: "Kembali",
    doneBtnText: "Selesai",
    progressText: "{{current}} / {{total}}",
    onDestroyed: () => {
      try {
        localStorage.setItem(TOUR_STORAGE_KEY, "1");
      } catch (e) {}
    },
    steps: [
      {
        element: "#coreFields",
        popover: {
          title: "1. Input Cuaca & Komoditas",
          description: "Isi komoditas utama, curah hujan, dan suhu lingkungan sebagai parameter dasar prediksi.",
          side: "bottom",
          align: "start",
        },
      },
      {
        element: "#presetButtons",
        popover: {
          title: "2. Simulasi Anomali Iklim",
          description: "Uji sensitivitas hasil panen secara instan dengan preset Normal, Kekeringan, atau Suhu Ekstrem.",
          side: "bottom",
          align: "end",
        },
      },
      {
        element: "#toggleStrip",
        popover: {
          title: "3. Routing Model Otomatis",
          description: "Centang data tambahan bila tersedia. Sistem otomatis mengalihkan input ke XGBoost (Makro) atau Tuned Ridge (Lahan/Sensor).",
          side: "top",
          align: "start",
        },
      },
      {
        element: "#submitBar",
        popover: {
          title: "4. Fitur Interaksi & Inferensi",
          description: "Nilai Rainfall × Temperature dihitung otomatis sebelum dijalankan ke pipeline model terpilih.",
          side: "top",
          align: "start",
        },
      },
      {
        element: "#telemetryPanel",
        popover: {
          title: "5. Estimasi & Status Kerentanan",
          description: "Menampilkan prediksi dalam ton/ha, persentase deviasi terhadap cuaca normal, serta model pemenang yang aktif.",
          side: "left",
          align: "start",
        },
      },
      {
        element: "#modeStrip",
        popover: {
          title: "6. Batch CSV & Benchmark 9 Model",
          description: "Beralih ke tab 02 untuk unggah CSV (deteksi kolom otomatis) atau tab 03 untuk melihat tabel evaluasi Bab 7.",
          side: "bottom",
          align: "start",
        },
      },
    ],
  });

  tour.drive();
}

const startTourBtn = document.getElementById("startTourBtn");
if (startTourBtn) {
  startTourBtn.addEventListener("click", startGuidedTour);
}

setupTabs();
initApp().then(() => {
  try {
    if (!localStorage.getItem(TOUR_STORAGE_KEY)) {
      startGuidedTour();
    }
  } catch (e) {}
});
