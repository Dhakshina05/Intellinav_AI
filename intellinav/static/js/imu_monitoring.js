/**
 * IntelliNav AI - IMU Sensor Monitoring & Preprocessing UI (Phase 3)
 * Uses Plotly.js to plot real raw vs. denoised & orientation-aligned IMU streams.
 */

(function () {
  "use strict";

  let lastSeries = null;

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showAlert(kind, title, message) {
    const box = document.getElementById("imuActionAlert");
    if (!box) return;
    box.innerHTML = `
      <div class="alert alert-${escapeHtml(kind)} alert-dismissible fade show small mb-0" role="alert">
        <strong>${escapeHtml(title)}:</strong> ${escapeHtml(message)}
        <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
      </div>
    `;
  }

  function renderActiveDatasetBanner(active) {
    const el = document.getElementById("imuActiveDatasetBanner");
    if (!el) return;
    if (!active) {
      el.innerHTML = `
        <div class="alert alert-warning small mb-0 d-flex justify-content-between align-items-center flex-wrap gap-2">
          <div>
            <strong>No Active Dataset:</strong> Upload or activate a dataset in Phase 2 before running IMU preprocessing.
          </div>
          <a href="/dataset" class="btn btn-sm btn-warning">Go to Dataset Page</a>
        </div>
      `;
      return;
    }
    el.innerHTML = `
      <div class="small text-muted">
        Active Source: <strong class="text-dark">${escapeHtml(active.filename)}</strong>
        (<span class="badge text-bg-light border text-dark">${escapeHtml(active.source)}</span>) &bull;
        Rows: <strong>${escapeHtml(active.row_count)}</strong> &bull;
        Est. Rate: <strong>${escapeHtml(active.timing?.estimated_hz ?? "N/A")} Hz</strong>
      </div>
    `;
  }

  function renderDiagnostics(meta) {
    const panel = document.getElementById("imuResultsWorkspace");
    if (panel) panel.classList.remove("d-none");

    const kpiRate = document.getElementById("imuKpiRate");
    const kpiAccNoise = document.getElementById("imuKpiAccNoise");
    const kpiZupt = document.getElementById("imuKpiZupt");
    const kpiTilt = document.getElementById("imuKpiTilt");

    if (kpiRate) {
      kpiRate.textContent = `${meta.sampling_rate_hz} Hz`;
    }
    if (kpiAccNoise) {
      kpiAccNoise.textContent = `${meta.noise_diagnostics.acc_vibration_noise_rms} m/s²`;
    }
    if (kpiZupt) {
      kpiZupt.textContent = `${meta.noise_diagnostics.stationary_ratio_pct}% (${meta.noise_diagnostics.stationary_samples})`;
    }
    if (kpiTilt) {
      kpiTilt.textContent = `${meta.orientation_alignment.detected_tilt_deg}°`;
    }

    const detailsEl = document.getElementById("imuDiagnosticsDetails");
    if (detailsEl) {
      const accFilt = meta.filter_options.acc_filter || {};
      const bias = meta.noise_diagnostics.gyro_bias_rad_s || [0, 0, 0];
      const grav = meta.orientation_alignment.mean_gravity_phone || [0, 0, 0];
      const yawCalibration = meta.orientation_alignment.yaw_calibration || {};

      detailsEl.innerHTML = `
        <div class="row g-3 small">
          <div class="col-md-6">
            <div class="fw-semibold mb-1">Noise &amp; Vibration Analysis</div>
            <ul class="mb-0 ps-3">
              <li>Applied Filter: <code>${escapeHtml(accFilt.applied_method || meta.filter_options.method)}</code>
                ${accFilt.effective_cutoff_hz ? `(cutoff: <strong>${escapeHtml(accFilt.effective_cutoff_hz)} Hz</strong>, Nyquist: ${escapeHtml(accFilt.nyquist_hz)} Hz)` : ""}
              </li>
              <li>Gyroscope Noise RMS Removed: <strong>${escapeHtml(meta.noise_diagnostics.gyro_noise_rms)} rad/s</strong></li>
              <li>High-Frequency Vibration Spikes (&gt;3&sigma;): <strong>${escapeHtml(meta.noise_diagnostics.vibration_spike_count)}</strong></li>
              <li>Estimated Gyro Zero-Rate Bias: <code>[${bias.map((v) => escapeHtml(v)).join(", ")}]</code> rad/s</li>
            </ul>
          </div>
          <div class="col-md-6">
            <div class="fw-semibold mb-1">Orientation &amp; Frame Alignment</div>
            <ul class="mb-0 ps-3">
              <li>Gravity Estimation Mode: <code>${escapeHtml(meta.orientation_alignment.gravity_mode)}</code></li>
              <li>Mean Phone Gravity Vector: <code>[${grav.map((v) => escapeHtml(v)).join(", ")}]</code> m/s&sup2;</li>
              <li>Orientation Alignment Applied: <strong>${meta.orientation_alignment.enabled ? "Yes (Leveled +Z Up)" : "Disabled"}</strong></li>
              <li>Yaw Alignment: <strong>${escapeHtml(meta.orientation_alignment.yaw_alignment_mode || "manual")}</strong>
                (<strong>${escapeHtml(meta.orientation_alignment.yaw_offset_deg)}&deg;</strong>)</li>
              ${yawCalibration.calibrated
                ? `<li>Compass Calibration: <strong>${escapeHtml(yawCalibration.sample_count)} moving samples</strong>,
                    concentration ${escapeHtml(yawCalibration.circular_concentration)}</li>`
                : ""}
            </ul>
          </div>
        </div>
      `;
    }
  }

  function renderCharts(series) {
    lastSeries = series;
    if (!series || typeof Plotly === "undefined") return;

    const chartNote = document.getElementById("imuChartDownsampleNote");
    if (chartNote) {
      chartNote.textContent =
        series.downsample_step > 1
          ? `Displaying ${series.plotted_points} of ${series.total_points} samples (1:${series.downsample_step} stride for chart responsiveness).`
          : `Displaying all ${series.total_points} samples.`;
    }

    const accAxis = document.getElementById("accAxisSelect")?.value || "x";
    const gyroAxis = document.getElementById("gyroAxisSelect")?.value || "z";

    plotSensorComparison(
      "accComparisonChart",
      series.t_sec,
      series.acc_raw,
      series.acc_aligned,
      accAxis,
      "Acceleration (m/s²)",
      "Raw Phone Accel",
      "Denoised & Aligned Linear Accel"
    );

    plotSensorComparison(
      "gyroComparisonChart",
      series.t_sec,
      series.gyro_raw,
      series.gyro_aligned,
      gyroAxis,
      "Angular Rate (rad/s)",
      "Raw Phone Gyro",
      "Unbiased & Aligned Gyro"
    );
  }

  function plotSensorComparison(divId, t, rawObj, alignedObj, axisMode, yTitle, rawLabel, alignedLabel) {
    const container = document.getElementById(divId);
    if (!container) return;

    const axes = axisMode === "all" ? ["x", "y", "z"] : [axisMode];
    const paletteRaw = { x: "#94a3b8", y: "#cbd5e1", z: "#64748b" };
    const paletteAligned = { x: "#0284c7", y: "#16a34a", z: "#dc2626" };

    const traces = [];
    axes.forEach((ax) => {
      traces.push({
        x: t,
        y: rawObj[ax],
        name: `${rawLabel} (${ax.toUpperCase()})`,
        type: "scatter",
        mode: "lines",
        line: { color: paletteRaw[ax], width: 1.2, dash: "dot" },
        opacity: 0.75,
      });
      traces.push({
        x: t,
        y: alignedObj[ax],
        name: `${alignedLabel} (${ax.toUpperCase()})`,
        type: "scatter",
        mode: "lines",
        line: { color: paletteAligned[ax], width: 2 },
      });
    });

    const layout = {
      margin: { t: 20, r: 16, b: 42, l: 55 },
      xaxis: { title: "Elapsed Time (s)" },
      yaxis: { title: yTitle },
      legend: { orientation: "h", y: -0.22 },
      hovermode: "x unified",
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#f8fafc",
    };

    Plotly.react(container, traces, layout, { responsive: true, displaylogo: false });
  }

  async function loadInitialStatus() {
    try {
      const resp = await fetch("/api/imu/status", { cache: "no-store" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.message || "Failed to load IMU status.");

      renderActiveDatasetBanner(data.active_dataset);
      if (data.ready && data.meta && data.series) {
        renderDiagnostics(data.meta);
        renderCharts(data.series);
      }
    } catch (err) {
      showAlert("danger", "Load Error", err.message);
    }
  }

  function initControls() {
    const form = document.getElementById("imuPreprocessForm");
    if (form) {
      form.addEventListener("submit", async (event) => {
        event.preventDefault();
        const runBtn = document.getElementById("runImuPreprocessBtn");
        if (runBtn) runBtn.disabled = true;
        showAlert("info", "Processing", "Running IMU denoising and orientation alignment...");

        const payload = {
          filter_method: document.getElementById("filterMethodSelect")?.value || "butterworth",
          cutoff_hz: Number(document.getElementById("cutoffHzInput")?.value || 2.0),
          filter_order: Number(document.getElementById("filterOrderInput")?.value || 4),
          window_size: Number(document.getElementById("windowSizeInput")?.value || 7),
          align_orientation: Boolean(document.getElementById("alignOrientationCheck")?.checked),
          gravity_source: document.getElementById("gravitySourceSelect")?.value || "auto",
          yaw_offset_deg: Number(document.getElementById("yawOffsetInput")?.value || 0),
          yaw_alignment_mode: document.getElementById("yawAlignmentModeSelect")?.value || "manual",
          compass_calibration_duration_sec: Number(
            document.getElementById("compassCalibrationDurationInput")?.value || 10
          ),
          remove_gyro_bias: Boolean(document.getElementById("removeGyroBiasCheck")?.checked),
        };

        try {
          const resp = await fetch("/api/imu/preprocess", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.message || "Preprocessing failed.");

          renderDiagnostics(data.meta);
          renderCharts(data.series);
          showAlert(
            "success",
            "Completed",
            `Preprocessed ${data.meta.row_count} IMU samples (${data.meta.sampling_rate_hz} Hz) cleanly.`
          );
        } catch (err) {
          showAlert("danger", "Preprocessing Error", err.message);
        } finally {
          if (runBtn) runBtn.disabled = false;
        }
      });
    }

    document.getElementById("accAxisSelect")?.addEventListener("change", () => {
      if (lastSeries) renderCharts(lastSeries);
    });
    document.getElementById("gyroAxisSelect")?.addEventListener("change", () => {
      if (lastSeries) renderCharts(lastSeries);
    });

    const yawModeSelect = document.getElementById("yawAlignmentModeSelect");
    const yawOffsetInput = document.getElementById("yawOffsetInput");
    const calibrationWindowInput = document.getElementById("compassCalibrationDurationInput");
    const updateYawControls = () => {
      const compassMode = yawModeSelect?.value === "compass_to_drive";
      if (yawOffsetInput) yawOffsetInput.disabled = Boolean(compassMode);
      if (calibrationWindowInput) calibrationWindowInput.disabled = !compassMode;
    };
    yawModeSelect?.addEventListener("change", updateYawControls);
    updateYawControls();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initControls();
    if (document.body.dataset.datasetActive === "true") loadInitialStatus();
  });
})();
