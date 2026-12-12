/**
 * IntelliNav AI - Ground-Truth Performance Analysis & Benchmarking UI (Phase 8)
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
    const box = document.getElementById("perfActionAlert");
    if (!box) return;
    box.innerHTML = `
      <div class="alert alert-${escapeHtml(kind)} alert-dismissible fade show small mb-0" role="alert">
        <strong>${escapeHtml(title)}:</strong> ${escapeHtml(message)}
        <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
      </div>
    `;
  }

  function fmt(val, unit = "m") {
    return val !== null && val !== undefined ? `${val} ${unit}` : "N/A";
  }

  function setExportButtonsEnabled(enabled) {
    ["exportJsonBtn", "exportCsvBtn"].forEach((id) => {
      const btn = document.getElementById(id);
      if (!btn) return;
      if (enabled) {
        btn.classList.remove("disabled");
        btn.removeAttribute("aria-disabled");
      } else {
        btn.classList.add("disabled");
        btn.setAttribute("aria-disabled", "true");
      }
    });
  }

  function renderPrereqs(data) {
    const el = document.getElementById("perfPrereqBanner");
    if (!el) return;
    const st = data.stages || {};

    const badge = (ok, label) =>
      `<span class="badge ${ok ? "text-bg-success" : "text-bg-secondary"}">${escapeHtml(label)}</span>`;

    el.innerHTML = `
      <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 small">
        <div class="d-flex flex-wrap gap-1">
          ${badge(st.imu_ready, "P3 IMU")}
          ${badge(st.speed_model_ready, "P4 ML Speed")}
          ${badge(st.dr_ready, "P5 Dead Reckoning")}
          ${badge(st.ekf_ready, "P6 EKF Fusion")}
          ${badge(st.mm_ready, "P7 Map Matching")}
          ${badge(st.has_gnss_coordinates, "GNSS Ground Truth")}
        </div>
        <a href="/dashboard" class="btn btn-sm btn-outline-secondary">Dashboard</a>
      </div>
    `;

    const runBtn = document.getElementById("runPerfBtn");
    if (runBtn) runBtn.disabled = !data.can_evaluate;

    const sweepCheck = document.getElementById("perfSweepCheck");
    if (sweepCheck && !st.dr_ready) {
      sweepCheck.checked = false;
    }
    setExportButtonsEnabled(Boolean(data.ready));
  }

  function renderReport(data) {
    const workspace = document.getElementById("perfResultsWorkspace");
    const r = data.report;
    if (!data.ready || !r) {
      if (workspace) workspace.classList.add("d-none");
      return;
    }

    if (workspace) workspace.classList.remove("d-none");
    setExportButtonsEnabled(true);

    // Transparency banner
    const tBanner = document.getElementById("perfTransparencyBanner");
    if (tBanner) {
      const sm = r.speed_model;
      const splitInfo = sm
        ? `Held-out Speed Test Trip(s): <code>${escapeHtml((sm.test_trips || []).join(", "))}</code> (trained on <code>${escapeHtml((sm.train_trips || []).join(", "))}</code>).`
        : "No Phase 4 ML speed model trained yet.";
      const ow = r.outage_window;
      const outageInfo = ow
        ? `Simulated GNSS Outage Window: <strong>${escapeHtml(ow.outage_start_sec)} s &ndash; ${escapeHtml(ow.outage_end_sec)} s</strong>.`
        : "No Phase 5 outage simulation run yet.";
      tBanner.innerHTML = `
        <i class="bi bi-shield-check text-primary me-1"></i>
        <strong>Scientific Audit:</strong> ${splitInfo} ${outageInfo}
        Evaluated UTC: <code>${escapeHtml(r.evaluated_at_utc)}</code>.
      `;
    }

    // 4 KPI Tiles
    const sm = r.speed_model;
    if (sm && sm.test_metrics) {
      document.getElementById("perfKpiSpeedRmse").textContent = `${sm.test_metrics.rmse_ms} m/s`;
      document.getElementById("perfKpiSpeedSub").textContent =
        `${sm.test_metrics.rmse_kmh} km/h • R²=${sm.test_metrics.r2_score} (${sm.model_type})`;
    } else {
      document.getElementById("perfKpiSpeedRmse").textContent = "N/A";
      document.getElementById("perfKpiSpeedSub").textContent = "Train Phase 4 model";
    }

    const segs = r.trajectory_segments || {};
    const imp = r.improvements || {};

    const drOut = segs.outage_window?.dead_reckoning;
    document.getElementById("perfKpiDrOutRmse").textContent = fmt(drOut?.rmse_m);
    document.getElementById("perfKpiDrOutSub").textContent =
      drOut?.end_error_m !== null && drOut?.end_error_m !== undefined
        ? `End-of-outage drift: ${drOut.end_error_m} m`
        : "Run Phase 5 with GNSS coordinates";

    const ekfFull = segs.full_trip?.ekf;
    document.getElementById("perfKpiEkfFullRmse").textContent = fmt(ekfFull?.rmse_m);
    document.getElementById("perfKpiEkfSub").textContent =
      imp.ekf_vs_dr_full_rmse_reduction_pct !== null && imp.ekf_vs_dr_full_rmse_reduction_pct !== undefined
        ? `${imp.ekf_vs_dr_full_rmse_reduction_pct}% lower than Pure DR`
        : "Run Phase 6 EKF Fusion";

    const mmFull = segs.full_trip?.map_matched;
    document.getElementById("perfKpiMmFullRmse").textContent = fmt(mmFull?.rmse_m);
    document.getElementById("perfKpiMmSub").textContent = r.map_matching_summary
      ? `Snap rate: ${r.map_matching_summary.snap_rate_pct}% (${r.map_matching_summary.osm_way_count} OSM roads)`
      : "Run Phase 7 OSM Map Matching";

    // Segment Table
    const tbody = document.getElementById("perfSegmentTableBody");
    if (tbody) {
      const segOrder = [
        { key: "pre_outage", label: "Pre-Outage (GNSS On)" },
        { key: "outage_window", label: "Outage Window (GNSS-Denied)" },
        { key: "post_recovery", label: "Post-Recovery (GNSS Restored)" },
        { key: "full_trip", label: "Full Trip" },
      ];
      const methodOrder = [
        { key: "dead_reckoning", label: "Pure Dead Reckoning" },
        { key: "ekf", label: "EKF Fused (GNSS + INS)" },
        { key: "map_matched", label: "OSM Map-Matched" },
      ];
      const rows = [];
      segOrder.forEach(({ key, label }) => {
        const seg = segs[key];
        if (!seg) return;
        methodOrder.forEach(({ key: mKey, label: mLabel }) => {
          const st = seg[mKey];
          if (!st) return;
          rows.push(`
            <tr>
              <td class="fw-semibold">${escapeHtml(label)}</td>
              <td>${escapeHtml(mLabel)}</td>
              <td>${escapeHtml(st.sample_count)}</td>
              <td class="fw-semibold">${escapeHtml(fmt(st.rmse_m))}</td>
              <td>${escapeHtml(fmt(st.mae_m))}</td>
              <td>${escapeHtml(fmt(st.p95_m))}</td>
              <td>${escapeHtml(fmt(st.max_m))}</td>
              <td>${escapeHtml(fmt(st.end_error_m))}</td>
            </tr>
          `);
        });
      });
      tbody.innerHTML = rows.length
        ? rows.join("")
        : '<tr><td colspan="8" class="text-muted text-center">No GNSS-referenced trajectory error data available.</td></tr>';
    }

    if (typeof Plotly !== "undefined") {
      renderCharts(r, segs);
    }
    renderSweep(r.outage_sweep);
  }

  function renderCharts(r, segs) {
    // 1. Segment RMSE Bar Chart
    const segKeys = ["pre_outage", "outage_window", "post_recovery", "full_trip"];
    const segLabels = ["Pre-Outage", "Outage Window", "Post-Recovery", "Full Trip"];
    const barTraces = [];
    const barSpecs = [
      { key: "dead_reckoning", name: "Pure DR", color: "#dc2626" },
      { key: "ekf", name: "EKF Fused", color: "#0284c7" },
      { key: "map_matched", name: "Map-Matched", color: "#16a34a" },
    ];
    barSpecs.forEach(({ key, name, color }) => {
      const yVals = segKeys.map((sk) => segs[sk]?.[key]?.rmse_m ?? null);
      if (yVals.some((v) => v !== null)) {
        barTraces.push({
          x: segLabels,
          y: yVals,
          name,
          type: "bar",
          marker: { color },
        });
      }
    });

    const barEl = document.getElementById("perfSegmentBarChart");
    if (barEl) {
      if (barTraces.length) {
        Plotly.react(
          barEl,
          barTraces,
          {
            barmode: "group",
            margin: { t: 20, r: 16, b: 48, l: 55 },
            yaxis: { title: "Horizontal RMSE (m)" },
            legend: { orientation: "h", y: -0.22 },
            paper_bgcolor: "rgba(0,0,0,0)",
            plot_bgcolor: "#f8fafc",
          },
          { responsive: true, displaylogo: false }
        );
      } else {
        barEl.innerHTML = '<div class="placeholder-stage h-100 d-flex align-items-center justify-content-center small">No trajectory RMSE data available.</div>';
      }
    }

    // 2. Error vs. Time Plot
    const errEl = document.getElementById("perfErrorTimeChart");
    const s = r.series;
    if (errEl) {
      if (s && s.t_sec) {
        const lineTraces = [
          {
            x: s.t_sec,
            y: s.dr_error_m,
            name: "Pure DR Error (m)",
            type: "scatter",
            mode: "lines",
            line: { color: "#dc2626", width: 1.8, dash: "dot" },
          },
        ];
        if (s.ekf_error_m) {
          lineTraces.push({
            x: s.t_sec,
            y: s.ekf_error_m,
            name: "EKF Fused Error (m)",
            type: "scatter",
            mode: "lines",
            line: { color: "#0284c7", width: 2.2 },
          });
        }
        if (s.mm_error_m) {
          lineTraces.push({
            x: s.t_sec,
            y: s.mm_error_m,
            name: "Map-Matched Error (m)",
            type: "scatter",
            mode: "lines",
            line: { color: "#16a34a", width: 2.4 },
          });
        }
        const shapes = r.outage_window
          ? [
              {
                type: "rect",
                xref: "x",
                yref: "paper",
                x0: r.outage_window.outage_start_sec,
                x1: r.outage_window.outage_end_sec,
                y0: 0,
                y1: 1,
                fillcolor: "rgba(220, 38, 38, 0.10)",
                line: { width: 0 },
              },
            ]
          : [];

        Plotly.react(
          errEl,
          lineTraces,
          {
            margin: { t: 20, r: 16, b: 48, l: 55 },
            xaxis: { title: "Elapsed Time (s)" },
            yaxis: { title: "Horizontal Error (m)" },
            legend: { orientation: "h", y: -0.22 },
            hovermode: "x unified",
            shapes,
            paper_bgcolor: "rgba(0,0,0,0)",
            plot_bgcolor: "#f8fafc",
          },
          { responsive: true, displaylogo: false }
        );
      } else {
        errEl.innerHTML = '<div class="placeholder-stage h-100 d-flex align-items-center justify-content-center small">No GNSS-referenced error time series available.</div>';
      }
    }
  }

  function renderSweep(sweep) {
    const sec = document.getElementById("perfSweepSection");
    if (!sec) return;
    if (!Array.isArray(sweep) || sweep.length === 0) {
      sec.classList.add("d-none");
      return;
    }
    sec.classList.remove("d-none");

    const tbody = document.getElementById("perfSweepTableBody");
    if (tbody) {
      tbody.innerHTML = sweep
        .map((row) => {
          if (row.status !== "measured") {
            return `
              <tr class="text-muted">
                <td>${escapeHtml(row.duration_sec)} s</td>
                <td colspan="4" class="small">Skipped: ${escapeHtml(row.reason || "Insufficient trip length")}</td>
              </tr>
            `;
          }
          return `
            <tr>
              <td class="fw-semibold">${escapeHtml(row.duration_sec)} s</td>
              <td>${escapeHtml(fmt(row.dr_outage_rmse_m))}</td>
              <td>${escapeHtml(fmt(row.dr_outage_end_error_m))}</td>
              <td>${escapeHtml(fmt(row.ekf_outage_rmse_m))}</td>
              <td class="text-success fw-semibold">${escapeHtml(fmt(row.ekf_post_recovery_rmse_m))}</td>
            </tr>
          `;
        })
        .join("");
    }

    const measured = sweep.filter((row) => row.status === "measured");
    const chartEl = document.getElementById("perfSweepChart");
    if (chartEl && typeof Plotly !== "undefined") {
      if (measured.length) {
        const xDur = measured.map((r) => `${r.duration_sec}s`);
        Plotly.react(
          chartEl,
          [
            {
              x: xDur,
              y: measured.map((r) => r.dr_outage_rmse_m),
              name: "DR Outage RMSE",
              type: "scatter",
              mode: "lines+markers",
              line: { color: "#dc2626", width: 2 },
            },
            {
              x: xDur,
              y: measured.map((r) => r.dr_outage_end_error_m),
              name: "DR End-of-Outage Drift",
              type: "scatter",
              mode: "lines+markers",
              line: { color: "#f59e0b", width: 2, dash: "dot" },
            },
            {
              x: xDur,
              y: measured.map((r) => r.ekf_post_recovery_rmse_m),
              name: "EKF Post-Recovery RMSE",
              type: "scatter",
              mode: "lines+markers",
              line: { color: "#16a34a", width: 2.2 },
            },
          ],
          {
            margin: { t: 20, r: 16, b: 48, l: 55 },
            xaxis: { title: "Simulated Outage Duration" },
            yaxis: { title: "Error (m)" },
            legend: { orientation: "h", y: -0.25 },
            paper_bgcolor: "rgba(0,0,0,0)",
            plot_bgcolor: "#f8fafc",
          },
          { responsive: true, displaylogo: false }
        );
      } else {
        chartEl.innerHTML = '<div class="placeholder-stage h-100 d-flex align-items-center justify-content-center small">All requested outage durations exceeded active trip length.</div>';
      }
    }
  }

  async function loadStatus() {
    try {
      const resp = await fetch("/api/performance/status", { cache: "no-store" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.message || "Failed to load performance status.");

      renderPrereqs(data);
      renderReport(data);
    } catch (err) {
      showAlert("danger", "Load Error", err.message);
    }
  }

  function initControls() {
    const form = document.getElementById("perfEvaluateForm");
    if (!form) return;

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const btn = document.getElementById("runPerfBtn");
      if (btn) btn.disabled = true;
      showAlert("info", "Benchmarking", "Computing ground-truth performance report...");

      const rawDurs = (document.getElementById("perfDurationsInput")?.value || "")
        .split(",")
        .map((s) => s.trim())
        .filter((s) => s.length > 0)
        .map((s) => Number(s));

      const payload = {
        run_outage_sweep: Boolean(document.getElementById("perfSweepCheck")?.checked),
        durations_sec: rawDurs.length > 0 ? rawDurs : [10, 20, 30, 60],
      };

      try {
        const resp = await fetch("/api/performance/evaluate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.message || "Evaluation failed.");

        renderPrereqs(data);
        renderReport(data);
        showAlert("success", "Benchmark Complete", "Ground-truth performance report generated and saved.");
      } catch (err) {
        showAlert("danger", "Evaluation Error", err.message);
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
