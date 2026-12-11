/**
 * IntelliNav AI - Dataset Upload, Inspection & Column Mapping UI (Phase 2)
 */

(function () {
  "use strict";

  let currentInspection = null;

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return "-";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function showAlert(containerId, kind, title, message) {
    const el = document.getElementById(containerId);
    if (!el) return;
    el.innerHTML = `
      <div class="alert alert-${escapeHtml(kind)} alert-dismissible fade show mb-0 small" role="alert">
        <strong>${escapeHtml(title)}:</strong> ${escapeHtml(message)}
        <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
      </div>
    `;
  }

  async function loadFileCatalog() {
    const tableBody = document.getElementById("datasetFilesTableBody");
    const activeBox = document.getElementById("activeDatasetSummary");
    const sampleSelect = document.getElementById("iovnbdSampleSelect");

    try {
      const resp = await fetch("/api/dataset/files", { cache: "no-store" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.message || "Failed to load file list.");

      // Populate IO-VNBD sample catalog dropdown
      if (sampleSelect && Array.isArray(data.sample_catalog)) {
        sampleSelect.innerHTML = data.sample_catalog
          .map(
            (item) =>
              `<option value="${escapeHtml(item.filename)}">${escapeHtml(item.label)}</option>`
          )
          .join("");
      }

      // Render Active Dataset Summary
      if (activeBox) {
        renderActiveSummary(activeBox, data.active_dataset);
      }

      // Render discovered files
      if (tableBody) {
        if (!data.files || data.files.length === 0) {
          tableBody.innerHTML = `
            <tr>
              <td colspan="4" class="text-center text-muted py-3 small">
                No CSV, TXT, or JSON files found in <code>data/raw/</code> or <code>data/uploads/</code>.
                Upload a file or fetch a sample IO-VNBD trip above.
              </td>
            </tr>
          `;
        } else {
          tableBody.innerHTML = data.files
            .map((file) => {
              const badge = file.is_configured
                ? '<span class="badge text-bg-success ms-1">Configured</span>'
                : "";
              return `
                <tr>
                  <td class="small fw-medium">
                    ${escapeHtml(file.filename)}${badge}
                  </td>
                  <td><span class="badge text-bg-light border text-dark">${escapeHtml(file.source)}</span></td>
                  <td class="small text-muted">${escapeHtml(formatBytes(file.size_bytes))}</td>
                  <td class="text-end">
                    <button type="button"
                            class="btn btn-sm btn-outline-primary inspect-file-btn"
                            data-source="${escapeHtml(file.source)}"
                            data-filename="${escapeHtml(file.filename)}">
                      <i class="bi bi-search me-1"></i>Inspect
                    </button>
                  </td>
                </tr>
              `;
            })
            .join("");

          tableBody.querySelectorAll(".inspect-file-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
              inspectExistingFile(btn.dataset.source, btn.dataset.filename);
            });
          });
        }
      }
    } catch (err) {
      showAlert("datasetActionAlert", "danger", "Catalog Error", err.message);
    }
  }

  function renderActiveSummary(container, active) {
    if (!active) {
      container.innerHTML = `
        <div class="text-muted small">
          <strong>No active dataset configured.</strong> Upload or inspect a file below,
          verify its column mapping, and click <em>Save &amp; Activate Dataset</em>.
        </div>
      `;
      return;
    }

    const hzText = active.timing?.estimated_hz ? `${active.timing.estimated_hz} Hz` : "N/A";
    const durText =
      active.timing?.duration_seconds !== undefined ? `${active.timing.duration_seconds} s` : "N/A";
    const gnssBadge = active.capabilities?.has_gnss_coordinates
      ? '<span class="badge text-bg-info">GNSS Coordinates Mapped</span>'
      : '<span class="badge text-bg-secondary">No GNSS Coords</span>';
    const speedBadge = active.capabilities?.has_reference_speed
      ? '<span class="badge text-bg-success">Reference Speed Mapped</span>'
      : '<span class="badge text-bg-warning">No Reference Speed</span>';

    container.innerHTML = `
      <div class="d-flex flex-wrap justify-content-between align-items-start gap-2">
        <div>
          <div class="fw-bold">${escapeHtml(active.filename)}
            <span class="badge text-bg-light border text-dark ms-1">${escapeHtml(active.source)}</span>
          </div>
          <div class="small text-muted mt-1">
            Rows: <strong>${escapeHtml(active.row_count)}</strong> &bull;
            Est. Rate: <strong>${escapeHtml(hzText)}</strong> &bull;
            Duration: <strong>${escapeHtml(durText)}</strong> &bull;
            Trips: <strong>${escapeHtml(active.trip_count)}</strong>
            (<code>${escapeHtml((active.trips_detected || []).join(", "))}</code>)
          </div>
        </div>
        <div class="d-flex flex-wrap gap-1">
          ${gnssBadge}
          ${speedBadge}
        </div>
      </div>
    `;
  }

  async function inspectExistingFile(source, filename) {
    showAlert("datasetActionAlert", "info", "Inspecting", `Reading schema of ${filename}...`);
    try {
      const resp = await fetch("/api/dataset/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source, filename }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.message || "Inspection failed.");

      renderInspection(data.inspection);
      showAlert(
        "datasetActionAlert",
        "success",
        "Inspected",
        `Loaded ${data.inspection.row_count} rows and ${data.inspection.column_count} columns from ${filename}.`
      );
    } catch (err) {
      showAlert("datasetActionAlert", "danger", "Inspection Error", err.message);
    }
  }

  function renderInspection(inspection) {
    currentInspection = inspection;
    const panel = document.getElementById("inspectionWorkspace");
    if (panel) panel.classList.remove("d-none");

    const metaBox = document.getElementById("inspectionMetaBadges");
    if (metaBox) {
      const presetBadge = inspection.detected_preset_label
        ? `<span class="badge text-bg-success">${escapeHtml(inspection.detected_preset_label)}</span>`
        : '<span class="badge text-bg-secondary">Custom / Unrecognized Schema</span>';
      metaBox.innerHTML = `
        <span class="badge text-bg-primary">${escapeHtml(inspection.filename)}</span>
        <span class="badge text-bg-light border text-dark">${escapeHtml(inspection.row_count)} rows</span>
        <span class="badge text-bg-light border text-dark">${escapeHtml(inspection.column_count)} columns</span>
        <span class="badge text-bg-light border text-dark">Encoding: ${escapeHtml(inspection.encoding)}</span>
        ${presetBadge}
      `;
    }

    // Render Column Schema Table
    const colBody = document.getElementById("schemaColumnsTableBody");
    if (colBody) {
      colBody.innerHTML = inspection.columns
        .map((col) => {
          const stats = col.numeric_stats
            ? `min=${col.numeric_stats.min}, max=${col.numeric_stats.max}, mean=${col.numeric_stats.mean}`
            : `samples: ${col.sample_values.join(", ")}`;
          return `
            <tr>
              <td class="small fw-semibold">${escapeHtml(col.name)}</td>
              <td class="small text-muted">${escapeHtml(col.dtype)}</td>
              <td class="small">${col.is_numeric ? "Yes" : "No"}</td>
              <td class="small">${escapeHtml(col.null_count)}</td>
              <td class="small text-muted"><code>${escapeHtml(stats)}</code></td>
            </tr>
          `;
        })
        .join("");
    }

    // Render Sample Rows Preview Table
    const previewHead = document.getElementById("previewTableHead");
    const previewBody = document.getElementById("previewTableBody");
    if (previewHead && previewBody) {
      const colNames = inspection.columns.map((c) => c.name);
      previewHead.innerHTML = `<tr>${colNames.map((n) => `<th class="small text-nowrap">${escapeHtml(n)}</th>`).join("")}</tr>`;
      previewBody.innerHTML = (inspection.preview_rows || [])
        .map((row) => {
          const cells = colNames
            .map((n) => `<td class="small text-nowrap">${escapeHtml(row[n] ?? "")}</td>`)
            .join("");
          return `<tr>${cells}</tr>`;
        })
        .join("");
    }

    // Render Configurable Column Mapping Form
    renderMappingForm(inspection);
  }

  function renderMappingForm(inspection) {
    const fieldsContainer = document.getElementById("mappingFieldsContainer");
    if (!fieldsContainer) return;

    const actualColumns = inspection.columns.map((c) => c.name);
    const suggested = inspection.suggested_mapping || {};

    const timeUnitEl = document.getElementById("mapTimeUnit");
    const speedUnitEl = document.getElementById("mapSpeedUnit");
    const tripIdEl = document.getElementById("mapTripId");
    if (timeUnitEl && inspection.suggested_units?.time_unit) {
      timeUnitEl.value = inspection.suggested_units.time_unit;
    }
    if (speedUnitEl && inspection.suggested_units?.speed_unit) {
      speedUnitEl.value = inspection.suggested_units.speed_unit;
    }
    if (tripIdEl) {
      tripIdEl.value = inspection.filename.replace(/\.[^.]+$/, "");
    }

    fieldsContainer.innerHTML = (inspection.semantic_fields || [])
      .map((field) => {
        const selectedVal = suggested[field.key] || "";
        const reqBadge = field.required
          ? '<span class="badge text-bg-danger ms-1">Required</span>'
          : "";
        const refBadge = field.reference_only
          ? '<span class="badge text-bg-warning ms-1">Reference / Masked in Outage</span>'
          : "";

        const optionsHtml = [
          `<option value="">-- Not Mapped --</option>`,
          ...actualColumns.map((col) => {
            const sel = col === selectedVal ? "selected" : "";
            return `<option value="${escapeHtml(col)}" ${sel}>${escapeHtml(col)}</option>`;
          }),
        ].join("");

        return `
          <div class="col-md-6">
            <label class="form-label small fw-semibold mb-1" for="map_${escapeHtml(field.key)}">
              ${escapeHtml(field.label)} ${reqBadge} ${refBadge}
            </label>
            <select class="form-select form-select-sm mapping-select"
                    id="map_${escapeHtml(field.key)}"
                    data-semantic-key="${escapeHtml(field.key)}">
              ${optionsHtml}
            </select>
            <div class="form-text" style="font-size: 0.73rem;">${escapeHtml(field.description)}</div>
          </div>
        `;
      })
      .join("");
  }

  function initEventListeners() {
    const uploadForm = document.getElementById("datasetUploadForm");
    if (uploadForm) {
      uploadForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        const fileInput = document.getElementById("datasetFileInput");
        if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
          showAlert("datasetActionAlert", "warning", "No File", "Choose a CSV, TXT, or JSON file first.");
          return;
        }

        const formData = new FormData();
        formData.append("file", fileInput.files[0]);
        showAlert("datasetActionAlert", "info", "Uploading", "Uploading and inspecting file...");

        try {
          const resp = await fetch("/api/dataset/upload", {
            method: "POST",
            body: formData,
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.message || "Upload failed.");

          await loadFileCatalog();
          renderInspection(data.inspection);
          showAlert(
            "datasetActionAlert",
            "success",
            "Uploaded & Inspected",
            `Saved ${data.inspection.filename} (${data.inspection.row_count} rows). Verify column mapping below.`
          );
        } catch (err) {
          showAlert("datasetActionAlert", "danger", "Upload Error", err.message);
        }
      });
    }

    const fetchBtn = document.getElementById("fetchIovnbdBtn");
    if (fetchBtn) {
      fetchBtn.addEventListener("click", async () => {
        const select = document.getElementById("iovnbdSampleSelect");
        const filename = select ? select.value : "S-S3b.csv";
        fetchBtn.disabled = true;
        showAlert(
          "datasetActionAlert",
          "info",
          "Downloading",
          `Fetching real IO-VNBD trip ${filename} from GitHub...`
        );

        try {
          const resp = await fetch("/api/dataset/fetch-iovnbd-sample", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename }),
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.message || "Download failed.");

          await loadFileCatalog();
          renderInspection(data.inspection);
          showAlert(
            "datasetActionAlert",
            "success",
            "Downloaded & Inspected",
            `Fetched ${data.inspection.filename} (${data.inspection.row_count} rows) into data/raw/.`
          );
        } catch (err) {
          showAlert("datasetActionAlert", "danger", "Download Error", err.message);
        } finally {
          fetchBtn.disabled = false;
        }
      });
    }

    const refreshFilesBtn = document.getElementById("refreshFilesBtn");
    if (refreshFilesBtn) {
      refreshFilesBtn.addEventListener("click", loadFileCatalog);
    }

    const mappingForm = document.getElementById("columnMappingForm");
    if (mappingForm) {
      mappingForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (!currentInspection) {
          showAlert("mappingSaveResult", "warning", "No File", "Inspect a dataset file first.");
          return;
        }

        const mapping = {};
        document.querySelectorAll(".mapping-select").forEach((sel) => {
          if (sel.value) {
            mapping[sel.dataset.semanticKey] = sel.value;
          }
        });

        const options = {
          time_unit: document.getElementById("mapTimeUnit")?.value || "ms",
          speed_unit: document.getElementById("mapSpeedUnit")?.value || "kmh",
          trip_id: document.getElementById("mapTripId")?.value || "",
        };

        try {
          const resp = await fetch("/api/dataset/configure", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              source: currentInspection.source,
              filename: currentInspection.filename,
              mapping,
              options,
            }),
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.message || "Configuration failed.");

          await loadFileCatalog();
          showAlert(
            "mappingSaveResult",
            "success",
            "Dataset Activated",
            `${data.active_dataset.filename} configured (${data.active_dataset.row_count} rows, est. ${data.active_dataset.timing.estimated_hz ?? "N/A"} Hz).`
          );
        } catch (err) {
          showAlert("mappingSaveResult", "danger", "Validation Error", err.message);
        }
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initEventListeners();
    loadFileCatalog();
  });
})();
