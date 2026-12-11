/**
 * IntelliNav AI - Frontend Core JavaScript (Phase 1)
 * Handles sidebar collapse, live backend health checks (/api/health),
 * and interactive module validation (/api/system/validate-request).
 */

(function () {
  "use strict";

  const SIDEBAR_STORAGE_KEY = "intellinav_sidebar_collapsed";

  /**
   * Toggle desktop sidebar visibility and persist preference in localStorage.
   */
  function initSidebarToggle() {
    const sidebar = document.getElementById("desktopSidebar");
    const toggleBtn = document.getElementById("sidebarToggleBtn");
    if (!sidebar || !toggleBtn) return;

    const savedState = localStorage.getItem(SIDEBAR_STORAGE_KEY);
    if (savedState === "true") {
      sidebar.classList.add("collapsed");
    }

    toggleBtn.addEventListener("click", () => {
      sidebar.classList.toggle("collapsed");
      localStorage.setItem(
        SIDEBAR_STORAGE_KEY,
        sidebar.classList.contains("collapsed") ? "true" : "false"
      );
    });
  }

  /**
   * Query /api/health and update the topbar indicator and any diagnostics panel.
   */
  async function refreshBackendHealth() {
    const badgeDot = document.getElementById("backendStatusDot");
    const badgeText = document.getElementById("backendStatusText");
    const diagContainer = document.getElementById("healthDiagnosticsOutput");

    if (badgeText) {
      badgeText.textContent = "Checking...";
    }

    try {
      const response = await fetch("/api/health", { cache: "no-store" });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data = await response.json();

      if (badgeDot) {
        badgeDot.className = `status-dot ${data.status === "ok" ? "online" : "warning"}`;
      }
      if (badgeText) {
        badgeText.textContent =
          data.status === "ok" ? `Backend Online (v${data.version})` : "Backend Degraded";
      }

      if (diagContainer) {
        renderDiagnosticsPanel(diagContainer, data);
      }
    } catch (err) {
      if (badgeDot) {
        badgeDot.className = "status-dot offline";
      }
      if (badgeText) {
        badgeText.textContent = "Backend Unreachable";
      }
      if (diagContainer) {
        diagContainer.innerHTML = `
          <div class="alert alert-danger mb-0">
            <strong>Health Check Failed:</strong> Unable to reach <code>/api/health</code> (${escapeHtml(err.message)}).
          </div>
        `;
      }
    }
  }

  /**
   * Render real directory and Python library status returned by /api/health.
   */
  function renderDiagnosticsPanel(container, data) {
    const dirRows = Object.entries(data.directories || {})
      .map(([name, info]) => {
        const ok = info.exists && info.writable;
        const badge = ok
          ? '<span class="badge text-bg-success">Ready</span>'
          : '<span class="badge text-bg-warning">Check Permissions</span>';
        return `
          <tr>
            <td class="fw-medium">${escapeHtml(name)}</td>
            <td><code class="small">${escapeHtml(info.path)}</code></td>
            <td class="text-end">${badge}</td>
          </tr>
        `;
      })
      .join("");

    const libBadges = Object.entries(data.libraries || {})
      .map(([pkg, installed]) => {
        const cls = installed ? "text-bg-success" : "text-bg-secondary";
        const label = installed ? `${pkg}: installed` : `${pkg}: missing`;
        return `<span class="badge ${cls} me-1 mb-1">${escapeHtml(label)}</span>`;
      })
      .join("");

    container.innerHTML = `
      <div class="mb-3">
        <div class="d-flex justify-content-between align-items-center mb-2">
          <span class="fw-semibold">Installed Scientific &amp; Web Packages</span>
          <span class="text-muted small">Checked UTC: ${escapeHtml(data.timestamp_utc)}</span>
        </div>
        <div>${libBadges}</div>
      </div>
      <div class="table-responsive">
        <table class="table table-sm align-middle mb-0">
          <thead class="table-light">
            <tr>
              <th>Storage Area</th>
              <th>Resolved Path</th>
              <th class="text-end">Status</th>
            </tr>
          </thead>
          <tbody>${dirRows}</tbody>
        </table>
      </div>
    `;
  }

  /**
   * Wire interactive diagnostics buttons and module validation form if present.
   */
  function initDiagnosticControls() {
    document.querySelectorAll("[data-action='refresh-health']").forEach((btn) => {
      btn.addEventListener("click", () => {
        refreshBackendHealth();
      });
    });

    const validateForm = document.getElementById("moduleValidateForm");
    if (validateForm) {
      validateForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        const selectEl = document.getElementById("moduleSelectInput");
        const resultEl = document.getElementById("moduleValidateResult");
        if (!selectEl || !resultEl) return;

        const moduleId = selectEl.value.trim();
        resultEl.innerHTML = '<div class="text-muted small">Validating with backend...</div>';

        try {
          const response = await fetch("/api/system/validate-request", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ module_id: moduleId }),
          });
          const payload = await response.json();

          if (!response.ok) {
            resultEl.innerHTML = `
              <div class="alert alert-warning mb-0 small">
                <strong>${escapeHtml(payload.error || "Error")}:</strong>
                ${escapeHtml(payload.message || "Validation failed.")}
              </div>
            `;
            return;
          }

          resultEl.innerHTML = `
            <div class="alert alert-info mb-0 small">
              <div class="fw-semibold">${escapeHtml(payload.module.title)} (${escapeHtml(payload.module.status)})</div>
              <div>${escapeHtml(payload.note)}</div>
            </div>
          `;
        } catch (err) {
          resultEl.innerHTML = `
            <div class="alert alert-danger mb-0 small">
              Request failed: ${escapeHtml(err.message)}
            </div>
          `;
        }
      });
    }
  }

  /**
   * Escape HTML special characters before inserting untrusted strings into DOM.
   */
  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  document.addEventListener("DOMContentLoaded", () => {
    initSidebarToggle();
    initDiagnosticControls();
    refreshBackendHealth();
  });
})();
