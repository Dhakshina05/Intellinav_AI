/**
 * IntelliNav AI - GNSS & INS Extended Kalman Filter Fusion UI (Phase 6)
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
    const box = document.getElementById("fusionActionAlert");
    if (!box) return;
    box.innerHTML = `
      <div class="alert alert-${escapeHtml(kind)} alert-dismissible fade show small mb-0" role="alert">
        <strong>${escapeHtml(title)}:</strong> ${escapeHtml(message)}
        <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
      </div>
    `;
  }

  function renderPrereqs(data) {
    const el = document.getElementById("fusionPrereqBanner");
    if (!el) return;

    const drBadge = data.dr_ready
      ? '<span class="badge text-bg-success">Phase 5 Dead Reckoning Ready</span>'
      : '<span class="badge text-bg-warning">Phase 5 Dead Reckoning Pending</span>';
    const gnssBadge = data.has_gnss_coordinates
      ? '<span class="badge text-bg-info">GNSS Coordinates Available</span>'
      : '<span class="badge text-bg-secondary">No GNSS Coordinates</span>';

    el.innerHTML = `
      <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 small">
        <div>${drBadge} ${gnssBadge}</div>
        <a href="/dead-reckoning" class="btn btn-sm btn-outline-secondary">Configure Outage in Dead Reckoning</a>
      </div>
    `;

    const runBtn = document.getElementById("runFusionBtn");
    if (runBtn) {
      runBtn.disabled = !(data.dr_ready && data.has_gnss_coordinates);
    }
  }

  function formatMetric(val, unit = "m") {
    return val !== null && val !== undefined ? `${val} ${unit}` : "N/A";
  }

  function renderResults(data) {
    const workspace = document.getElementById("fusionResultsWorkspace");
    if (!data.ready || !data.meta || !data.series) {
      if (workspace) workspace.classList.add("d-none");
      return;
    }

    if (workspace) workspace.classList.remove("d-none");
    const m = data.meta.metrics || {};
    const p = data.meta.parameters || {};

    if (p.gnss_noise_std_m !== undefined) document.getElementById("ekfGnssStdInput").value = p.gnss_noise_std_m;
    if (p.speed_noise_std_ms !== undefined) document.getElementById("ekfSpeedStdInput").value = p.speed_noise_std_ms;
    if (p.gyro_noise_std_rad_s !== undefined) document.getElementById("ekfGyroStdInput").value = p.gyro_noise_std_rad_s;
    if (p.process_pos_noise_m !== undefined) document.getElementById("ekfProcPosInput").value = p.process_pos_noise_m;
    if (p.gyro_bias_rw_std !== undefined) document.getElementById("ekfBiasRwInput").value = p.gyro_bias_rw_std;

    document.getElementById("ekfKpiFullRmse").textContent = formatMetric(m.full_trip?.ekf?.rmse_m);
    document.getElementById("ekfKpiFullSub").textContent =
      `Pure DR Full RMSE: ${formatMetric(m.full_trip?.dead_reckoning?.rmse_m)}`;

    document.getElementById("ekfKpiRecoveryRmse").textContent = formatMetric(m.post_recovery?.ekf?.rmse_m);
    document.getElementById("ekfKpiRecoverySub").textContent =
      `Pure DR Post-Outage RMSE: ${formatMetric(m.post_recovery?.dead_reckoning?.rmse_m)}`;

    document.getElementById("ekfKpiPeakStd").textContent = `${data.meta.peak_uncertainty_std_m} m`;
    document.getElementById("ekfKpiFinalStd").textContent =
      `Post-recovery 1σ: ${data.meta.recovery_final_uncertainty_std_m} m`;

    document.getElementById("ekfKpiBias").textContent = `${data.meta.final_estimated_gyro_bias_rad_s} rad/s`;

    const summaryEl = document.getElementById("fusionSegmentSummary");
    if (summaryEl) {
      const uncertaintyText = p.ai_speed_uncertainty_used
        ? `AI speed ensemble dispersion is included in measurement variance (${escapeHtml(p.speed_uncertainty_method)}).`
        : "No model dispersion found; fixed speed measurement noise is used.";
      const vibrationText = p.shock_event_rejection_enabled
        ? `${escapeHtml(p.shock_event_speed_updates_rejected)} shock-like samples rejected from the ML speed update.`
        : "Shock-event rejection unavailable; run current IMU preprocessing.";
      const motionModel = data.meta.motion_model || {};
      summaryEl.innerHTML = `
        Outage Window: <strong>${escapeHtml(data.meta.outage_start_sec)} s &ndash; ${escapeHtml(data.meta.outage_end_sec)} s</strong>
        &bull; Samples: <strong>${escapeHtml(data.meta.sample_count)}</strong>
        &bull; GNSS updates skipped in simulated outage.
        <br>${escapeHtml(uncertaintyText)}
        <br>${vibrationText}
        <br>Non-holonomic vehicle assumption: <strong>lateral velocity = ${escapeHtml(motionModel.nonholonomic_lateral_velocity_m_s ?? "N/A")} m/s</strong>
        (${escapeHtml(motionModel.constraint_method || "not reported")}; not an independent sensor update).
      `;
    }

    const tbody = document.getElementById("fusionMetricsTableBody");
    if (tbody) {
      const segments = [
        { key: "full_trip", label: "Full Trip" },
        { key: "outage_window", label: "Outage Window (GNSS-Denied)" },
        { key: "post_recovery", label: "Post-Recovery (GNSS Restored)" },
      ];
      tbody.innerHTML = segments
        .map(({ key, label }) => {
          const ekf = m[key]?.ekf || {};
          const dr = m[key]?.dead_reckoning || {};
          return `
            <tr>
              <td class="fw-semibold">${escapeHtml(label)}</td>
              <td class="text-success fw-semibold">${escapeHtml(formatMetric(ekf.rmse_m))}</td>
              <td>${escapeHtml(formatMetric(dr.rmse_m))}</td>
              <td>${escapeHtml(formatMetric(ekf.mae_m))}</td>
              <td>${escapeHtml(formatMetric(dr.mae_m))}</td>
              <td>${escapeHtml(formatMetric(ekf.max_m))}</td>
              <td>${escapeHtml(formatMetric(dr.max_m))}</td>
            </tr>
          `;
        })
        .join("");
    }

    const s = data.series;
    if (typeof Plotly === "undefined") return;

    // 1. 2D Trajectory Comparison: Reference GNSS vs Pure DR vs EKF Fused
    Plotly.react(
      "fusionTrajectoryChart",
      [
        {
          x: s.ref_east_m,
          y: s.ref_north_m,
          name: "GNSS Reference (Truth)",
          type: "scatter",
          mode: "lines",
          line: { color: "#0f172a", width: 2.2 },
          connectgaps: false,
        },
        {
          x: s.dr_east_m,
          y: s.dr_north_m,
          name: "Pure Dead Reckoning (No Recovery)",
          type: "scatter",
          mode: "lines",
          line: { color: "#dc2626", width: 1.8, dash: "dot" },
        },
        {
          x: s.ekf_east_m,
          y: s.ekf_north_m,
          name: "EKF Fused (INS + GNSS Recovery)",
          type: "scatter",
          mode: "lines",
          line: { color: "#16a34a", width: 2.5 },
        },
      ],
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

    // 2. Position Error & EKF 1-sigma Uncertainty vs. Time
    Plotly.react(
      "fusionErrorChart",
      [
        {
          x: s.t_sec,
          y: s.dr_error_m,
          name: "Pure DR Error (m)",
          type: "scatter",
          mode: "lines",
          line: { color: "#dc2626", width: 1.8, dash: "dot" },
          connectgaps: false,
        },
        {
          x: s.t_sec,
          y: s.ekf_error_m,
          name: "EKF Fused Error (m)",
          type: "scatter",
          mode: "lines",
          line: { color: "#16a34a", width: 2.3 },
          connectgaps: false,
        },
        {
          x: s.t_sec,
          y: s.ekf_pos_std_m,
          name: "EKF 1σ Uncertainty (m)",
          type: "scatter",
          mode: "lines",
          line: { color: "#0284c7", width: 1.5 },
        },
      ],
      {
        margin: { t: 20, r: 16, b: 48, l: 55 },
        xaxis: { title: "Elapsed Time (s)" },
        yaxis: { title: "Meters (m)" },
        legend: { orientation: "h", y: -0.24 },
        hovermode: "x unified",
        shapes: [
          {
            type: "rect",
            xref: "x",
            yref: "paper",
            x0: data.meta.outage_start_sec,
            x1: data.meta.outage_end_sec,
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
  }

  async function loadStatus() {
    try {
      const resp = await fetch("/api/fusion/status", { cache: "no-store" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.message || "Failed to load EKF status.");

      renderPrereqs(data);
      renderResults(data);
    } catch (err) {
      showAlert("danger", "Load Error", err.message);
    }
  }

  function initControls() {
    const form = document.getElementById("ekfFusionForm");
    if (!form) return;

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const btn = document.getElementById("runFusionBtn");
      if (btn) btn.disabled = true;
      showAlert("info", "Running EKF", "Fusing IMU, ML speed, and GNSS fixes across pre-outage, outage, and recovery...");

      const payload = {
        gnss_noise_std_m: Number(document.getElementById("ekfGnssStdInput")?.value),
        speed_noise_std_ms: Number(document.getElementById("ekfSpeedStdInput")?.value),
        gyro_noise_std_rad_s: Number(document.getElementById("ekfGyroStdInput")?.value),
        process_pos_noise_m: Number(document.getElementById("ekfProcPosInput")?.value),
        gyro_bias_rw_std: Number(document.getElementById("ekfBiasRwInput")?.value),
      };

      try {
        const resp = await fetch("/api/fusion/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.message || "EKF fusion failed.");

        renderPrereqs(data);
        renderResults(data);
        showAlert("success", "EKF Fusion Complete", "GNSS/INS fusion and recovery metrics updated.");
      } catch (err) {
        showAlert("danger", "EKF Error", err.message);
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
