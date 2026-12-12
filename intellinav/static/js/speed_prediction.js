/**
 * IntelliNav AI - AI-Based Speed Prediction UI (Phase 4)
 */

(function () {
  "use strict";

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showAlert(kind, title, message) {
    const el = document.getElementById("speedActionAlert");
    if (!el) return;
    el.innerHTML = `
      <div class="alert alert-${escapeHtml(kind)} alert-dismissible fade show small mb-0" role="alert">
        <strong>${escapeHtml(title)}:</strong> ${escapeHtml(message)}
        <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
      </div>
    `;
  }

  function renderTripsTable(trips, savedMeta) {
    const tbody = document.getElementById("tripSplitTableBody");
    if (!tbody) return;

    const trainable = (trips || []).filter((t) => t.has_reference_speed);
    if (trainable.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="5" class="text-center text-muted small py-3">
            No configured trips with Reference Speed found. Go to the
            <a href="/dataset">Dataset page</a> and configure at least 2 separate trips.
          </td>
        </tr>
      `;
      return;
    }

    const savedTrain = new Set(savedMeta?.train_trip_keys || []);
    const savedTest = new Set(savedMeta?.test_trip_keys || []);

    tbody.innerHTML = trainable
      .map((trip, idx) => {
        // Default assignment if no model trained yet: last trip -> Test, earlier trips -> Train
        let role = "exclude";
        if (savedTrain.size > 0 || savedTest.size > 0) {
          if (savedTrain.has(trip.trip_key)) role = "train";
          else if (savedTest.has(trip.trip_key)) role = "test";
        } else if (trainable.length >= 2) {
          role = idx === trainable.length - 1 ? "test" : "train";
        }

        const safeId = `tripRole_${idx}`;
        return `
          <tr>
            <td class="small fw-semibold">${escapeHtml(trip.trip_id)}</td>
            <td class="small text-muted">${escapeHtml(trip.filename)}</td>
            <td class="small">${escapeHtml(trip.row_count ?? "-")} rows</td>
            <td class="small">${escapeHtml(trip.duration_seconds ?? "-")} s</td>
            <td class="text-end">
              <div class="btn-group btn-group-sm" role="group" aria-label="Trip split role">
                <input type="radio" class="btn-check trip-role-radio" name="${safeId}" id="${safeId}_train"
                       value="train" data-trip-key="${escapeHtml(trip.trip_key)}" ${role === "train" ? "checked" : ""}>
                <label class="btn btn-outline-primary" for="${safeId}_train">Train</label>

                <input type="radio" class="btn-check trip-role-radio" name="${safeId}" id="${safeId}_test"
                       value="test" data-trip-key="${escapeHtml(trip.trip_key)}" ${role === "test" ? "checked" : ""}>
                <label class="btn btn-outline-success" for="${safeId}_test">Test</label>

                <input type="radio" class="btn-check trip-role-radio" name="${safeId}" id="${safeId}_excl"
                       value="exclude" data-trip-key="${escapeHtml(trip.trip_key)}" ${role === "exclude" ? "checked" : ""}>
                <label class="btn btn-outline-secondary" for="${safeId}_excl">Skip</label>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  function renderModelOptions(supportedModels, savedMeta) {
    const select = document.getElementById("speedModelTypeSelect");
    if (!select || !supportedModels) return;
    const selected = savedMeta?.model_type || "random_forest";
    select.innerHTML = Object.entries(supportedModels)
      .map(
        ([key, label]) =>
          `<option value="${escapeHtml(key)}" ${key === selected ? "selected" : ""}>${escapeHtml(label)}</option>`
      )
      .join("");
  }

  function renderEvaluation(statusData) {
    const workspace = document.getElementById("speedResultsWorkspace");
    const predictBtn = document.getElementById("predictActiveTripBtn");
    if (predictBtn) {
      predictBtn.disabled = !(statusData.model_ready && statusData.active_imu_ready);
    }

    if (!statusData.model_ready || !statusData.model_meta) {
      if (workspace) workspace.classList.add("d-none");
      return;
    }

    if (workspace) workspace.classList.remove("d-none");
    const meta = statusData.model_meta;
    const tm = meta.test_metrics || {};

    document.getElementById("speedKpiRmse").textContent = `${tm.rmse_ms} m/s`;
    document.getElementById("speedKpiRmseSub").textContent = `${tm.rmse_kmh} km/h (Baseline: ${tm.baseline_mean_rmse_ms} m/s)`;
    document.getElementById("speedKpiMae").textContent = `${tm.mae_ms} m/s`;
    document.getElementById("speedKpiR2").textContent = `${tm.r2_score}`;
    document.getElementById("speedKpiFeatures").textContent = `${meta.feature_count} IMU-only`;

    const summaryEl = document.getElementById("speedModelSummaryBox");
    if (summaryEl) {
      const topFeatHtml = (meta.top_features || [])
        .map(
          (f) =>
            `<span class="badge text-bg-light border text-dark me-1 mb-1">${escapeHtml(f.feature)}: ${escapeHtml(f.importance)}</span>`
        )
        .join("");

      summaryEl.innerHTML = `
        <div class="row g-3 small">
          <div class="col-md-6">
            <div><strong>Saved Joblib Artifact:</strong> <code>models/${escapeHtml(meta.model_file)}</code></div>
            <div><strong>Model:</strong> ${escapeHtml(meta.model_label)} (window: ${escapeHtml(meta.window_sec)} s)</div>
            <div><strong>Speed spread:</strong> ${escapeHtml(meta.speed_uncertainty_method || "not available")} (uncalibrated)</div>
            <div><strong>Training Trips (${escapeHtml(meta.train_samples)} samples):</strong> <code>${escapeHtml((meta.train_trips || []).join(", "))}</code></div>
            <div><strong>Held-Out Test Trips (${escapeHtml(meta.test_samples)} samples):</strong> <code>${escapeHtml((meta.test_trips || []).join(", "))}</code></div>
          </div>
          <div class="col-md-6">
            <div class="fw-semibold mb-1">Top IMU Feature Importances</div>
            <div>${topFeatHtml || '<span class="text-muted">Linear baseline model (coefficients standardized).</span>'}</div>
          </div>
        </div>
      `;
    }

    if (statusData.test_series && typeof Plotly !== "undefined") {
      const s = statusData.test_series;
      Plotly.react(
        "speedTestChart",
        [
          {
            x: s.sample_idx,
            y: s.ref_speed_ms,
            name: "Reference Speed (Ground Truth, m/s)",
            type: "scatter",
            mode: "lines",
            line: { color: "#0f172a", width: 2 },
          },
          {
            x: s.sample_idx,
            y: s.pred_speed_ms,
            name: "ML Predicted Speed (IMU-only, m/s)",
            type: "scatter",
            mode: "lines",
            line: { color: "#0284c7", width: 2 },
          },
        ],
        {
          margin: { t: 20, r: 16, b: 42, l: 55 },
          xaxis: { title: "Held-Out Test Sample Index" },
          yaxis: { title: "Speed (m/s)" },
          legend: { orientation: "h", y: -0.22 },
          hovermode: "x unified",
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "#f8fafc",
        },
        { responsive: true, displaylogo: false }
      );
    }

    renderActivePrediction(statusData.active_prediction_meta, statusData.active_prediction_series);
  }

  function renderActivePrediction(meta, series) {
    const box = document.getElementById("activePredictionCard");
    if (!box) return;
    if (!meta || !series) {
      box.classList.add("d-none");
      return;
    }

    box.classList.remove("d-none");
    const infoEl = document.getElementById("activePredictionMetaText");
    if (infoEl) {
      const splitBadge = meta.trained_on_this_trip
        ? '<span class="badge text-bg-warning ms-1">Note: Trip was in Training Split</span>'
        : '<span class="badge text-bg-success ms-1">Unseen Trip</span>';
      const evalText = meta.evaluation_vs_reference
        ? ` &bull; Measured RMSE vs Reference: <strong>${escapeHtml(meta.evaluation_vs_reference.rmse_ms)} m/s</strong>`
        : "";
      const spreadText = Number.isFinite(Number(meta.mean_pred_speed_std_ms))
        ? ` &bull; Mean model spread: <strong>${escapeHtml(meta.mean_pred_speed_std_ms)} m/s</strong> (uncalibrated)`
        : "";
      infoEl.innerHTML = `
        Active Trip: <strong>${escapeHtml(meta.source_filename)}</strong> (${escapeHtml(meta.sample_count)} samples)${splitBadge}
        &bull; Mean Predicted Speed: <strong>${escapeHtml(meta.mean_pred_speed_ms)} m/s</strong>${evalText}${spreadText}
      `;
    }

    if (typeof Plotly !== "undefined") {
      const traces = [
        {
          x: series.t_sec,
          y: series.pred_speed_ms,
          name: "ML Predicted Speed (IMU-only, m/s)",
          type: "scatter",
          mode: "lines",
          line: { color: "#16a34a", width: 2 },
        },
      ];
      if (series.ref_speed_ms) {
        traces.unshift({
          x: series.t_sec,
          y: series.ref_speed_ms,
          name: "Reference Speed (Ground Truth, m/s)",
          type: "scatter",
          mode: "lines",
          line: { color: "#0f172a", width: 1.8, dash: "dot" },
        });
      }
      Plotly.react(
        "activePredictionChart",
        traces,
        {
          margin: { t: 20, r: 16, b: 42, l: 55 },
          xaxis: { title: "Elapsed Time (s)" },
          yaxis: { title: "Speed (m/s)" },
          legend: { orientation: "h", y: -0.22 },
          hovermode: "x unified",
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "#f8fafc",
        },
        { responsive: true, displaylogo: false }
      );
    }
  }

  async function loadStatus() {
    try {
      const resp = await fetch("/api/speed/status", { cache: "no-store" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.message || "Failed to load speed prediction status.");

      renderModelOptions(data.supported_models, data.model_meta);
      renderTripsTable(data.available_trips, data.model_meta);
      renderEvaluation(data);
    } catch (err) {
      showAlert("danger", "Load Error", err.message);
    }
  }

  function initControls() {
    const trainForm = document.getElementById("speedTrainForm");
    if (trainForm) {
      trainForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        const trainTrips = [];
        const testTrips = [];
        document.querySelectorAll(".trip-role-radio:checked").forEach((radio) => {
          if (radio.value === "train") trainTrips.push(radio.dataset.tripKey);
          else if (radio.value === "test") testTrips.push(radio.dataset.tripKey);
        });

        const btn = document.getElementById("trainSpeedModelBtn");
        if (btn) btn.disabled = true;
        showAlert("info", "Training", "Preprocessing trips and training Scikit-learn model (IMU-only features)...");

        try {
          const resp = await fetch("/api/speed/train", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              train_trips: trainTrips,
              test_trips: testTrips,
              model_type: document.getElementById("speedModelTypeSelect")?.value || "random_forest",
              window_sec: Number(document.getElementById("speedWindowSecInput")?.value || 2.0),
              preprocess_options: {
                yaw_alignment_mode:
                  document.getElementById("speedYawAlignmentModeSelect")?.value || "manual",
                compass_calibration_duration_sec: Number(
                  document.getElementById("speedCompassWindowInput")?.value || 10
                ),
              },
            }),
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.message || "Training failed.");

          renderEvaluation(data);
          showAlert(
            "success",
            "Model Trained & Saved",
            `Held-out test RMSE: ${data.model_meta.test_metrics.rmse_ms} m/s (${data.model_meta.test_metrics.rmse_kmh} km/h).`
          );
        } catch (err) {
          showAlert("danger", "Training Error", err.message);
        } finally {
          if (btn) btn.disabled = false;
        }
      });
    }

    const predictBtn = document.getElementById("predictActiveTripBtn");
    if (predictBtn) {
      predictBtn.addEventListener("click", async () => {
        predictBtn.disabled = true;
        showAlert("info", "Predicting", "Running IMU-only speed inference on active preprocessed trip...");
        try {
          const resp = await fetch("/api/speed/predict", { method: "POST" });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.message || "Prediction failed.");

          renderEvaluation(data);
          showAlert("success", "Inference Complete", "Predicted speed saved for Dead Reckoning (Phase 5).");
        } catch (err) {
          showAlert("danger", "Prediction Error", err.message);
        } finally {
          predictBtn.disabled = false;
        }
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initControls();
    if (document.body.dataset.datasetActive === "true") loadStatus();
  });
})();
