/**
 * IntelliNav AI - Inertial Dead Reckoning UI (Phase 5)
 */

(function () {
  "use strict";

  let currentBounds = null;

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showAlert(kind, title, message) {
    const box = document.getElementById("drActionAlert");
    if (!box) return;
    box.innerHTML = `
      <div class="alert alert-${escapeHtml(kind)} alert-dismissible fade show small mb-0" role="alert">
        <strong>${escapeHtml(title)}:</strong> ${escapeHtml(message)}
        <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
      </div>
    `;
  }

  function renderPrereqBanner(data) {
    const el = document.getElementById("drPrereqBanner");
    if (!el) return;

    const imuBadge = data.imu_ready
      ? '<span class="badge text-bg-success">Phase 3 IMU Preprocessed</span>'
      : '<span class="badge text-bg-warning">Phase 3 IMU Pending</span>';
    const spdBadge = data.speed_ready
      ? '<span class="badge text-bg-success">Phase 4 ML Speed Ready</span>'
      : '<span class="badge text-bg-warning">Phase 4 Speed Pending</span>';

    const boundsText = data.trip_bounds
      ? ` &bull; Trip Time Bounds: <strong>${escapeHtml(data.trip_bounds.t_min)} s</strong> to <strong>${escapeHtml(data.trip_bounds.t_max)} s</strong> (${escapeHtml(data.trip_bounds.duration)} s)`
      : "";

    el.innerHTML = `
      <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 small">
        <div>${imuBadge} ${spdBadge} <span class="text-muted">${boundsText}</span></div>
        <div class="d-flex gap-2">
          <a href="/imu-monitoring" class="btn btn-sm btn-outline-secondary">IMU Monitor</a>
          <a href="/speed-prediction" class="btn btn-sm btn-outline-secondary">AI Speed</a>
        </div>
      </div>
    `;

    currentBounds = data.trip_bounds || null;
    const startInput = document.getElementById("drOutageStartInput");
    const endInput = document.getElementById("drOutageEndInput");
    if (data.trip_bounds && startInput && endInput) {
      startInput.min = data.trip_bounds.t_min;
      startInput.max = data.trip_bounds.t_max;
      endInput.min = data.trip_bounds.t_min;
      endInput.max = data.trip_bounds.t_max;
      if (!data.ready) {
        const dur = data.trip_bounds.duration;
        startInput.value = (data.trip_bounds.t_min + 0.25 * dur).toFixed(1);
        endInput.value = (data.trip_bounds.t_min + 0.75 * dur).toFixed(1);
      }
    }

    if (data.trip_bounds && data.trip_bounds.timestamps_valid === false) {
      showAlert(
        "warning",
        "Timestamp Normalization Required",
        "Preprocessed IMU timestamps are negative or non-monotonic. Re-run Phase 3 IMU Preprocessing and Phase 4 Predict Active Trip."
      );
    }

    const runBtn = document.getElementById("runDeadReckoningBtn");
    if (runBtn) {
      const boundsOk = !data.trip_bounds || data.trip_bounds.timestamps_valid !== false;
      runBtn.disabled = !(data.imu_ready && data.speed_ready && boundsOk);
    }
  }

  function renderResults(data) {
    const workspace = document.getElementById("drResultsWorkspace");
    if (!data.ready || !data.meta || !data.series) {
      if (workspace) workspace.classList.add("d-none");
      return;
    }

    if (workspace) workspace.classList.remove("d-none");
    const meta = data.meta;
    const s = data.series;

    document.getElementById("drOutageStartInput").value = meta.outage_start_sec;
    document.getElementById("drOutageEndInput").value = meta.outage_end_sec;

    document.getElementById("drKpiOutageDur").textContent = `${meta.outage_duration_sec} s`;
    document.getElementById("drKpiDistance").textContent = `${meta.dr_outage_distance_m} m`;

    const om = meta.outage_metrics;
    if (om) {
      document.getElementById("drKpiRmse").textContent = `${om.outage_ate_rmse_m} m`;
      document.getElementById("drKpiEndErr").textContent = `${om.outage_end_error_m} m`;
      document.getElementById("drKpiEndErrSub").textContent =
        om.drift_pct_of_distance !== null
          ? `${om.drift_pct_of_distance}% of ${om.ref_outage_distance_m} m traveled`
          : `Max outage drift: ${om.outage_max_error_m} m`;
    } else {
      document.getElementById("drKpiRmse").textContent = "No GNSS Ref";
      document.getElementById("drKpiEndErr").textContent = "Relative Only";
      document.getElementById("drKpiEndErrSub").textContent = "Reference lat/lon not mapped";
    }

    const summaryEl = document.getElementById("drSummaryText");
    if (summaryEl) {
      summaryEl.innerHTML = `
        Outage Window: <strong>${escapeHtml(meta.outage_start_sec)} s &ndash; ${escapeHtml(meta.outage_end_sec)} s</strong>
        (${escapeHtml(meta.outage_samples)} samples) &bull;
        Initial Heading: <strong>${escapeHtml(meta.initial_heading_deg_nav)}&deg;</strong>
        (<code>${escapeHtml(meta.heading_source)}</code>) &bull;
        Gyro Yaw Sign: <code>${escapeHtml(meta.gyro_yaw_sign)}</code> &bull;
        ZUPT Clamping: <strong>${meta.apply_zupt ? "Enabled" : "Disabled"}</strong>
      `;
    }

    if (typeof Plotly === "undefined") return;

    // 1. 2D East-North Trajectory Plot
    const trajTraces = [];
    if (s.ref_east_m && s.ref_north_m) {
      trajTraces.push({
        x: s.ref_east_m,
        y: s.ref_north_m,
        name: "Reference GNSS Trajectory (Ground Truth)",
        type: "scatter",
        mode: "lines",
        line: { color: "#0f172a", width: 2.2 },
      });
    }

    // Highlight outage segment separately from pre/post
    const outE = [];
    const outN = [];
    for (let i = 0; i < s.t_sec.length; i++) {
      if (s.gnss_available[i] === 0) {
        outE.push(s.dr_east_m[i]);
        outN.push(s.dr_north_m[i]);
      } else {
        outE.push(null);
        outN.push(null);
      }
    }

    trajTraces.push({
      x: s.dr_east_m,
      y: s.dr_north_m,
      name: "Dead Reckoning Trajectory (Full)",
      type: "scatter",
      mode: "lines",
      line: { color: "#0284c7", width: 2, dash: "dot" },
    });
    trajTraces.push({
      x: outE,
      y: outN,
      name: "INS Outage Segment (GNSS-Denied)",
      type: "scatter",
      mode: "lines",
      line: { color: "#dc2626", width: 3 },
      connectgaps: false,
    });

    Plotly.react(
      "drTrajectoryChart",
      trajTraces,
      {
        margin: { t: 20, r: 16, b: 48, l: 55 },
        xaxis: { title: "East (m)" },
        yaxis: { title: "North (m)", scaleanchor: "x", scaleratio: 1 },
        legend: { orientation: "h", y: -0.24 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "#f8fafc",
      },
      { responsive: true, displaylogo: false }
    );

    // 2. Position Error vs. Time Plot
    const errDiv = document.getElementById("drErrorChart");
    if (errDiv) {
      if (s.pos_error_m) {
        Plotly.react(
          errDiv,
          [
            {
              x: s.t_sec,
              y: s.pos_error_m,
              name: "Horizontal Drift Error (m)",
              type: "scatter",
              mode: "lines",
              line: { color: "#dc2626", width: 2 },
            },
          ],
          {
            margin: { t: 20, r: 16, b: 48, l: 55 },
            xaxis: { title: "Elapsed Time (s)" },
            yaxis: { title: "Position Error (m)" },
            shapes: [
              {
                type: "rect",
                xref: "x",
                yref: "paper",
                x0: meta.outage_start_sec,
                x1: meta.outage_end_sec,
                y0: 0,
                y1: 1,
                fillcolor: "rgba(220, 38, 38, 0.10)",
                line: { width: 0 },
              },
            ],
            paper_bgcolor: "rgba(0,0,0,0)",
            plot_bgcolor: "#f8fafc",
          },
          { responsive: true, displaylogo: false }
        );
      } else {
        errDiv.innerHTML =
          '<div class="placeholder-stage h-100 d-flex align-items-center justify-content-center small">Reference GNSS coordinates not present in dataset; error plot unavailable.</div>';
      }
    }
  }

  async function loadStatus() {
    try {
      const resp = await fetch("/api/dead-reckoning/status", { cache: "no-store" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.message || "Failed to load dead reckoning status.");

      renderPrereqBanner(data);
      renderResults(data);
    } catch (err) {
      showAlert("danger", "Load Error", err.message);
    }
  }

  function initControls() {
    const form = document.getElementById("deadReckoningForm");
    if (!form) return;

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const outageStart = Number(document.getElementById("drOutageStartInput")?.value);
      const outageEnd = Number(document.getElementById("drOutageEndInput")?.value);

      if (!Number.isFinite(outageStart) || !Number.isFinite(outageEnd)) {
        showAlert("warning", "Invalid Outage Interval", "Outage start and end times must be valid numbers in seconds.");
        return;
      }
      if (outageStart >= outageEnd) {
        showAlert("warning", "Invalid Outage Interval", "Outage Start (s) must be strictly less than Outage End (s).");
        return;
      }
      if (currentBounds && (outageStart < currentBounds.t_min || outageEnd > currentBounds.t_max)) {
        showAlert(
          "warning",
          "Outage Out of Bounds",
          `Outage window [${outageStart}, ${outageEnd}] s must lie within trip bounds [${currentBounds.t_min}, ${currentBounds.t_max}] s.`
        );
        return;
      }

      const btn = document.getElementById("runDeadReckoningBtn");
      if (btn) btn.disabled = true;
      showAlert("info", "Propagating", "Running inertial dead reckoning across outage window...");

      const manualHeading = document.getElementById("drInitialHeadingInput")?.value;
      const payload = {
        outage_start_sec: outageStart,
        outage_end_sec: outageEnd,
        gyro_yaw_sign: Number(document.getElementById("drGyroSignSelect")?.value || 1),
        apply_zupt: Boolean(document.getElementById("drZuptCheck")?.checked),
      };
      if (manualHeading !== undefined && String(manualHeading).trim() !== "") {
        payload.initial_heading_deg = Number(manualHeading);
      }

      try {
        const resp = await fetch("/api/dead-reckoning/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.message || "Dead reckoning failed.");

        renderPrereqBanner(data);
        renderResults(data);
        showAlert(
          "success",
          "Dead Reckoning Complete",
          `Propagated ${data.meta.outage_duration_sec} s outage (${data.meta.dr_outage_distance_m} m traveled).`
        );
      } catch (err) {
        showAlert("danger", "Dead Reckoning Error", err.message);
      } finally {
        if (btn) btn.disabled = false;
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initControls();
    if (document.body.dataset.datasetActive === "true") loadStatus();
  });
})();
