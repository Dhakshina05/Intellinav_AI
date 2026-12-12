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
    vehicle: null,
  };
  let playbackPoints = [];
  let vehicleMarker = null;
  let playbackAnimationFrame = null;
  let playbackStartWallMs = 0;
  let playbackStartSec = 0;
  let playbackIsPlaying = false;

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

  function stopPlayback() {
    playbackIsPlaying = false;
    if (playbackAnimationFrame !== null) {
      cancelAnimationFrame(playbackAnimationFrame);
      playbackAnimationFrame = null;
    }
    const button = document.getElementById("mmPlaybackToggle");
    if (button) button.innerHTML = '<i class="bi bi-play-fill me-1"></i>Play';
  }

  function setPlaybackTimeLabel(relativeTimeSec) {
    const label = document.getElementById("mmPlaybackTime");
    if (!label || playbackPoints.length < 2) return;
    const duration = playbackPoints[playbackPoints.length - 1].time - playbackPoints[0].time;
    label.textContent = `Recorded track: ${relativeTimeSec.toFixed(1)} / ${duration.toFixed(1)} s`;
  }

  function vehicleIcon(bearingDeg) {
    return L.divIcon({
      className: "inav-vehicle-marker",
      html: `<span class="inav-vehicle-halo" aria-hidden="true"></span><span class="inav-vehicle-glyph" style="--vehicle-bearing:${bearingDeg}deg"><i class="bi bi-car-front-fill" aria-hidden="true"></i></span>`,
      iconSize: [42, 42],
      iconAnchor: [21, 21],
    });
  }

  function bearingBetween(a, b) {
    const lat1 = (a.lat * Math.PI) / 180;
    const lat2 = (b.lat * Math.PI) / 180;
    const deltaLon = ((b.lon - a.lon) * Math.PI) / 180;
    const y = Math.sin(deltaLon) * Math.cos(lat2);
    const x = Math.cos(lat1) * Math.sin(lat2) - Math.sin(lat1) * Math.cos(lat2) * Math.cos(deltaLon);
    return (Math.atan2(y, x) * 180) / Math.PI;
  }

  function positionAtPlaybackTime(time) {
    if (playbackPoints.length === 0) return null;
    let right = 0;
    while (right < playbackPoints.length && playbackPoints[right].time < time) right += 1;
    if (right === 0) return { point: playbackPoints[0], next: playbackPoints[1] || playbackPoints[0], index: 0 };
    if (right >= playbackPoints.length) {
      const lastIndex = playbackPoints.length - 1;
      return { point: playbackPoints[lastIndex], next: playbackPoints[lastIndex], index: lastIndex };
    }

    const before = playbackPoints[right - 1];
    const after = playbackPoints[right];
    const fraction = (time - before.time) / Math.max(after.time - before.time, 1e-9);
    return {
      point: {
        time,
        lat: before.lat + fraction * (after.lat - before.lat),
        lon: before.lon + fraction * (after.lon - before.lon),
      },
      next: after,
      index: right - 1,
    };
  }

  function updatePlaybackPosition(relativeTimeSec) {
    if (playbackPoints.length < 2 || !vehicleMarker) return;
    const firstTime = playbackPoints[0].time;
    const position = positionAtPlaybackTime(firstTime + relativeTimeSec);
    if (!position) return;
    vehicleMarker.setLatLng([position.point.lat, position.point.lon]);
    vehicleMarker.setIcon(vehicleIcon(bearingBetween(position.point, position.next)));

    const slider = document.getElementById("mmPlaybackSlider");
    if (slider) slider.value = String(relativeTimeSec);
    setPlaybackTimeLabel(relativeTimeSec);
  }

  function animatePlayback(now) {
    if (!playbackIsPlaying || playbackPoints.length < 2) return;
    const duration = playbackPoints[playbackPoints.length - 1].time - playbackPoints[0].time;
    const speed = Number(document.getElementById("mmPlaybackSpeed")?.value || 1);
    const relativeTime = Math.min(duration, playbackStartSec + ((now - playbackStartWallMs) / 1000) * speed);
    updatePlaybackPosition(relativeTime);

    if (relativeTime >= duration) {
      stopPlayback();
      return;
    }
    playbackAnimationFrame = requestAnimationFrame(animatePlayback);
  }

  function configurePlayback(series) {
    stopPlayback();
    const times = series.t_sec || [];
    const lats = series.source_lat || series.mm_lat || [];
    const lons = series.source_lon || series.mm_lon || [];
    playbackPoints = [];
    for (let i = 0; i < Math.min(times.length, lats.length, lons.length); i += 1) {
      if (Number.isFinite(times[i]) && Number.isFinite(lats[i]) && Number.isFinite(lons[i])) {
        playbackPoints.push({ time: times[i], lat: lats[i], lon: lons[i] });
      }
    }

    const slider = document.getElementById("mmPlaybackSlider");
    const toggle = document.getElementById("mmPlaybackToggle");
    const reset = document.getElementById("mmPlaybackReset");
    const speed = document.getElementById("mmPlaybackSpeed");
    const usable = playbackPoints.length >= 2 &&
      playbackPoints[playbackPoints.length - 1].time > playbackPoints[0].time;
    [slider, toggle, reset, speed].forEach((control) => {
      if (control) control.disabled = !usable;
    });

    if (!usable) {
      const label = document.getElementById("mmPlaybackTime");
      if (label) label.textContent = "No replayable trajectory";
      return;
    }

    const duration = playbackPoints[playbackPoints.length - 1].time - playbackPoints[0].time;
    slider.min = "0";
    slider.max = String(duration);
    slider.value = "0";
    vehicleMarker = L.marker([playbackPoints[0].lat, playbackPoints[0].lon], {
      icon: vehicleIcon(bearingBetween(playbackPoints[0], playbackPoints[1])),
      keyboard: false,
      title: "Uploaded-track vehicle replay marker",
    }).addTo(layerGroups.vehicle);
    updatePlaybackPosition(0);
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

    stopPlayback();
    vehicleMarker = null;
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
      L.polyline(mmPts, {
        color: "#f8fafc",
        weight: 2,
        opacity: 0.9,
        dashArray: "2 16",
        className: "map-route-flow",
      }).addTo(layerGroups.mm);
      boundsPoints.push(...mmPts);
    }

    configurePlayback(s);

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
      if (resp.status === 409 && data.error === "Dataset Required") {
        const prereq = document.getElementById("mmPrereqBanner");
        if (prereq) {
          prereq.innerHTML =
            '<div class="small text-muted">Choose and configure a dataset to load trip-specific map results.</div>';
        }
        return;
      }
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

    const playbackToggle = document.getElementById("mmPlaybackToggle");
    playbackToggle?.addEventListener("click", () => {
      if (playbackIsPlaying) {
        stopPlayback();
        return;
      }
      const slider = document.getElementById("mmPlaybackSlider");
      const duration = playbackPoints[playbackPoints.length - 1].time - playbackPoints[0].time;
      if (Number(slider.value) >= duration) updatePlaybackPosition(0);
      playbackStartSec = Number(slider.value);
      playbackStartWallMs = performance.now();
      playbackIsPlaying = true;
      playbackToggle.innerHTML = '<i class="bi bi-pause-fill me-1"></i>Pause';
      playbackAnimationFrame = requestAnimationFrame(animatePlayback);
    });

    document.getElementById("mmPlaybackReset")?.addEventListener("click", () => {
      stopPlayback();
      updatePlaybackPosition(0);
    });

    document.getElementById("mmPlaybackSlider")?.addEventListener("input", (event) => {
      stopPlayback();
      updatePlaybackPosition(Number(event.currentTarget.value));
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
    if (document.body.dataset.datasetActive !== "true") {
      const prereq = document.getElementById("mmPrereqBanner");
      if (prereq) {
        prereq.innerHTML =
          '<div class="small text-muted">Configure a dataset to load trip-specific map results.</div>';
      }
      return;
    }
    loadStatus();
  });
})();
