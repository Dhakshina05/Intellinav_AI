/**
 * IntelliNav AI - OpenStreetMap Map Matching & Leaflet UI (Phase 7)
 */

(function () {
  "use strict";

  let leafletMap = null;
  const layerGroups = {
    osm: null,
    ref: null,
    dr: null,
    src: null,
    mm: null,
    markers: null,
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showAlert(kind, title, message) {
    const box = document.getElementById("mmActionAlert");
    if (!box) return;
    box.innerHTML = `
      <div class="alert alert-${escapeHtml(kind)} alert-dismissible fade show small mb-0" role="alert">
        <strong>${escapeHtml(title)}:</strong> ${escapeHtml(message)}
        <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
      </div>
    `;
  }

  function formatMetric(val, unit = "m") {
    return val !== null && val !== undefined ? `${val} ${unit}` : "N/A";
  }

  function renderPrereqs(data) {
    const el = document.getElementById("mmPrereqBanner");
    if (!el) return;

    const drBadge = data.dr_ready
      ? '<span class="badge text-bg-success">Phase 5 DR Ready</span>'
      : '<span class="badge text-bg-warning">Phase 5 DR Pending</span>';
    const ekfBadge = data.ekf_ready
      ? '<span class="badge text-bg-success">Phase 6 EKF Ready</span>'
      : '<span class="badge text-bg-secondary">Phase 6 EKF Optional</span>';
    const gnssBadge = data.has_gnss_coordinates
      ? '<span class="badge text-bg-info">GNSS Coordinates Available</span>'
      : '<span class="badge text-bg-secondary">No GNSS Coordinates</span>';
    const cacheBadge = data.osm_cached
      ? '<span class="badge text-bg-light border text-dark">OSM Cache Present</span>'
      : "";

    el.innerHTML = `
      <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 small">
        <div class="d-flex flex-wrap gap-1">${drBadge} ${ekfBadge} ${gnssBadge} ${cacheBadge}</div>
        <div class="d-flex gap-2">
          <a href="/dead-reckoning" class="btn btn-sm btn-outline-secondary">Dead Reckoning</a>
          <a href="/sensor-fusion" class="btn btn-sm btn-outline-secondary">Sensor Fusion</a>
        </div>
      </div>
    `;

    const srcSelect = document.getElementById("mmSourceSelect");
    if (srcSelect && !data.ready) {
      srcSelect.value = data.ekf_ready ? "ekf" : "dead_reckoning";
    }

    const runBtn = document.getElementById("runMapMatchingBtn");
    if (runBtn) {
      runBtn.disabled = !(data.dr_ready && data.has_gnss_coordinates);
    }
  }

  function toLatLngPairs(lats, lons) {
    const pts = [];
    for (let i = 0; i < lats.length; i++) {
      if (lats[i] !== null && lons[i] !== null && Number.isFinite(lats[i]) && Number.isFinite(lons[i])) {
        pts.push([lats[i], lons[i]]);
      }
    }
    return pts;
  }

  function ensureLeafletMap() {
    if (typeof L === "undefined") return null;
    const container = document.getElementById("osmMapContainer");
    if (!container) return null;

    if (!leafletMap) {
      leafletMap = L.map(container, { preferCanvas: true }).setView([52.4, -1.5], 15);
      L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: "&copy; OpenStreetMap contributors",
      }).addTo(leafletMap);

      Object.keys(layerGroups).forEach((key) => {
        layerGroups[key] = L.layerGroup().addTo(leafletMap);
      });
    }
    return leafletMap;
  }

  function syncLayerVisibility() {
    if (!leafletMap) return;
    document.querySelectorAll(".mm-layer-toggle").forEach((checkbox) => {
      const key = checkbox.getAttribute("data-layer");
      const grp = layerGroups[key];
      if (!grp) return;
      if (checkbox.checked) {
        if (!leafletMap.hasLayer(grp)) grp.addTo(leafletMap);
      } else if (leafletMap.hasLayer(grp)) {
        leafletMap.removeLayer(grp);
      }
    });
  }

  function renderMap(data) {
    const map = ensureLeafletMap();
    if (!map) return;

    Object.values(layerGroups).forEach((grp) => grp && grp.clearLayers());

    const s = data.series;
    const meta = data.meta;
    const boundsPoints = [];

    // 1. OSM Drivable Ways
    (data.osm_ways || []).forEach((way) => {
      if (!Array.isArray(way.coords) || way.coords.length < 2) return;
      const poly = L.polyline(way.coords, {
        color: "#94a3b8",
        weight: 2,
        opacity: 0.55,
      });
      poly.bindPopup(
        `<strong>${escapeHtml(way.name || "Unnamed Road")}</strong><br>Highway: <code>${escapeHtml(way.highway || "road")}</code>`
      );
      poly.addTo(layerGroups.osm);
    });

    // 2. Reference GNSS Ground Truth
    const refPts = toLatLngPairs(s.ref_lat || [], s.ref_lon || []);
    if (refPts.length >= 2) {
      L.polyline(refPts, { color: "#0f172a", weight: 3, opacity: 0.85 })
        .bindPopup("Reference GNSS Ground Truth")
        .addTo(layerGroups.ref);
      boundsPoints.push(...refPts);
    }

    // 3. Pure Dead Reckoning
    const drPts = toLatLngPairs(s.dr_lat || [], s.dr_lon || []);
    if (drPts.length >= 2) {
      L.polyline(drPts, { color: "#dc2626", weight: 2.2, dashArray: "4 6", opacity: 0.85 })
        .bindPopup("Pure Dead Reckoning (No Recovery)")
        .addTo(layerGroups.dr);
      boundsPoints.push(...drPts);
    }

    // 4. Source Trajectory (EKF or DR)
    const srcPts = toLatLngPairs(s.source_lat || [], s.source_lon || []);
    if (srcPts.length >= 2) {
      L.polyline(srcPts, { color: "#0284c7", weight: 2.5, dashArray: "8 5", opacity: 0.9 })
        .bindPopup(`Source Trajectory (${escapeHtml(meta.source_trajectory.toUpperCase())})`)
        .addTo(layerGroups.src);
      boundsPoints.push(...srcPts);
    }

    // 5. Map-Matched Path
    const mmPts = toLatLngPairs(s.mm_lat || [], s.mm_lon || []);
    if (mmPts.length >= 2) {
      L.polyline(mmPts, { color: "#16a34a", weight: 4, opacity: 0.95 })
        .bindPopup("Map-Matched Trajectory (OSM Viterbi HMM)")
        .addTo(layerGroups.mm);
      boundsPoints.push(...mmPts);
    }

    // 6. Outage Start & Recovery Markers
    let outageStartIdx = -1;
    let outageEndIdx = -1;
    for (let i = 0; i < s.gnss_available.length; i++) {
      if (s.gnss_available[i] === 0) {
        if (outageStartIdx === -1) outageStartIdx = i;
        outageEndIdx = i;
      }
    }
    if (outageStartIdx >= 0 && s.mm_lat[outageStartIdx] !== null) {
      L.circleMarker([s.mm_lat[outageStartIdx], s.mm_lon[outageStartIdx]], {
        radius: 6,
        color: "#b91c1c",
        fillColor: "#ef4444",
        fillOpacity: 0.9,
      })
        .bindPopup(`<strong>GNSS Outage Start</strong><br>t = ${escapeHtml(s.t_sec[outageStartIdx])} s`)
        .addTo(layerGroups.markers);
    }
    if (outageEndIdx >= 0 && s.mm_lat[outageEndIdx] !== null) {
      L.circleMarker([s.mm_lat[outageEndIdx], s.mm_lon[outageEndIdx]], {
        radius: 6,
        color: "#0369a1",
        fillColor: "#0ea5e9",
        fillOpacity: 0.9,
      })
        .bindPopup(`<strong>GNSS Recovery</strong><br>t = ${escapeHtml(s.t_sec[outageEndIdx])} s`)
        .addTo(layerGroups.markers);
    }

    if (boundsPoints.length >= 2) {
      map.fitBounds(L.latLngBounds(boundsPoints), { padding: [28, 28] });
    }
    syncLayerVisibility();
    setTimeout(() => map.invalidateSize(), 120);
  }

  function renderResults(data) {
    const workspace = document.getElementById("mmResultsWorkspace");
    if (!data.ready || !data.meta || !data.series) {
      if (workspace) workspace.classList.add("d-none");
      return;
    }

    if (workspace) workspace.classList.remove("d-none");
    const meta = data.meta;
    const m = meta.metrics || {};
    const p = meta.parameters || {};

    if (p.source_trajectory) document.getElementById("mmSourceSelect").value = p.source_trajectory;
    if (p.max_snap_distance_m !== undefined) document.getElementById("mmMaxSnapInput").value = p.max_snap_distance_m;
    if (p.sigma_z_m !== undefined) document.getElementById("mmSigmaZInput").value = p.sigma_z_m;
    if (p.heading_weight !== undefined) document.getElementById("mmHeadingWeightInput").value = p.heading_weight;
    if (p.bbox_padding_m !== undefined) document.getElementById("mmBboxPadInput").value = p.bbox_padding_m;

    document.getElementById("mmKpiSnapRate").textContent = `${meta.snap_rate_pct}%`;
    document.getElementById("mmKpiSnapCount").textContent = `${meta.snapped_count} / ${meta.sample_count} samples snapped`;

    document.getElementById("mmKpiMeanSnap").textContent = formatMetric(meta.mean_snap_distance_m);
    document.getElementById("mmKpiMaxSnap").textContent = `Max shift: ${formatMetric(meta.max_snap_distance_m_observed)}`;

    document.getElementById("mmKpiFullRmse").textContent = formatMetric(m.full_trip?.map_matched?.rmse_m);
    document.getElementById("mmKpiFullSub").textContent =
      `Source (${meta.source_trajectory.toUpperCase()}) RMSE: ${formatMetric(m.full_trip?.source?.rmse_m)}`;

    document.getElementById("mmKpiOutageRmse").textContent = formatMetric(m.outage_window?.map_matched?.rmse_m);
    document.getElementById("mmKpiOutageSub").textContent =
      `Pure DR Outage RMSE: ${formatMetric(m.outage_window?.dead_reckoning?.rmse_m)}`;

    const summaryEl = document.getElementById("mmMapSummary");
    if (summaryEl) {
      summaryEl.innerHTML = `
        OSM Source: <code>${escapeHtml(meta.osm_source)}</code> &bull;
        Fetched <strong>${escapeHtml(meta.osm_way_count)}</strong> roads (<strong>${escapeHtml(meta.osm_segment_count)}</strong> segments) &bull;
        Outage: <strong>${escapeHtml(meta.outage_start_sec)} s &ndash; ${escapeHtml(meta.outage_end_sec)} s</strong>
      `;
    }

    const tbody = document.getElementById("mmMetricsTableBody");
    if (tbody) {
      const segments = [
        { key: "full_trip", label: "Full Trip" },
        { key: "outage_window", label: "Outage Window (GNSS-Denied)" },
        { key: "post_recovery", label: "Post-Recovery (GNSS Restored)" },
      ];
      tbody.innerHTML = segments
        .map(({ key, label }) => {
          const mm = m[key]?.map_matched || {};
          const src = m[key]?.source || {};
          const dr = m[key]?.dead_reckoning || {};
          return `
            <tr>
              <td class="fw-semibold">${escapeHtml(label)}</td>
              <td class="text-success fw-semibold">${escapeHtml(formatMetric(mm.rmse_m))}</td>
              <td>${escapeHtml(formatMetric(src.rmse_m))}</td>
              <td>${escapeHtml(formatMetric(dr.rmse_m))}</td>
              <td>${escapeHtml(formatMetric(mm.mae_m))}</td>
              <td>${escapeHtml(formatMetric(mm.max_m))}</td>
            </tr>
          `;
        })
        .join("");
    }

    const roadsBox = document.getElementById("mmRoadNamesBox");
    if (roadsBox) {
      const names = meta.unique_roads_matched || [];
      roadsBox.innerHTML = names.length
        ? names.map((name) => `<span class="badge text-bg-light border text-dark">${escapeHtml(name)}</span>`).join("")
        : '<span class="small text-muted">Matched roads had no street-name tags in OpenStreetMap.</span>';
    }

    renderMap(data);
  }

  async function loadStatus() {
    try {
      const resp = await fetch("/api/map-matching/status", { cache: "no-store" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.message || "Failed to load map-matching status.");

      renderPrereqs(data);
      renderResults(data);
    } catch (err) {
      showAlert("danger", "Load Error", err.message);
    }
  }

  function initControls() {
    document.querySelectorAll(".mm-layer-toggle").forEach((cb) => {
      cb.addEventListener("change", syncLayerVisibility);
    });

    const form = document.getElementById("mapMatchingForm");
    if (!form) return;

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const btn = document.getElementById("runMapMatchingBtn");
      if (btn) btn.disabled = true;
      showAlert("info", "Matching", "Querying OpenStreetMap road network and running Viterbi map matching...");

      const payload = {
        source_trajectory: document.getElementById("mmSourceSelect")?.value || "ekf",
        max_snap_distance_m: Number(document.getElementById("mmMaxSnapInput")?.value),
        sigma_z_m: Number(document.getElementById("mmSigmaZInput")?.value),
        heading_weight: Number(document.getElementById("mmHeadingWeightInput")?.value),
        bbox_padding_m: Number(document.getElementById("mmBboxPadInput")?.value),
        refresh_osm: Boolean(document.getElementById("mmRefreshOsmCheck")?.checked),
      };

      try {
        const resp = await fetch("/api/map-matching/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.message || "Map matching failed.");

        renderPrereqs(data);
        renderResults(data);
        showAlert("success", "Map Matching Complete", "Trajectory snapped to OpenStreetMap road segments.");
      } catch (err) {
        showAlert("danger", "Map Matching Error", err.message);
      } finally {
        if (btn) btn.disabled = false;
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initControls();
    loadStatus();
  });
})();
