(() => {
  "use strict";

  const DIAGNOSTIC_UNAVAILABLE = "Unavailable";

  function clearElement(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function renderKeyValues(listNode, entries) {
    clearElement(listNode);
    for (const [label, value] of entries) {
      const row = document.createElement("div");
      row.className = "kv-row";
      const dt = document.createElement("dt");
      dt.textContent = label;
      const dd = document.createElement("dd");
      dd.textContent = value === null || value === undefined || value === "" ? DIAGNOSTIC_UNAVAILABLE : String(value);
      row.appendChild(dt);
      row.appendChild(dd);
      listNode.appendChild(row);
    }
  }

  function formatBytes(bytes) {
    if (typeof bytes !== "number" || !Number.isFinite(bytes)) {
      return DIAGNOSTIC_UNAVAILABLE;
    }
    const mib = bytes / (1024 * 1024);
    return `${bytes.toLocaleString()} B (${mib.toFixed(2)} MiB)`;
  }

  function formatNumber(value, digits = 3, unit = "") {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      return DIAGNOSTIC_UNAVAILABLE;
    }
    const formatted = value.toLocaleString(undefined, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
    return unit ? `${formatted} ${unit}` : formatted;
  }

  function showDiagnosticAlert(messages) {
    const banner = document.getElementById("error-banner");
    const detail = document.getElementById("error-banner-detail");
    if (!messages.length) {
      banner.classList.add("hidden");
      detail.textContent = "";
      return;
    }
    detail.textContent = messages.join(" | ");
    banner.classList.remove("hidden");
  }

  function renderEngineStatus(enginePayload, diagnosticErrors) {
    const pill = document.getElementById("engine-status-pill");
    const statusText = document.getElementById("engine-status-text");
    const kvList = document.getElementById("engine-kv-list");
    const chips = document.getElementById("kernel-chips");
    clearElement(chips);

    pill.classList.remove("is-loading", "is-ok", "is-error");

    if (enginePayload && enginePayload.available) {
      pill.classList.add("is-ok");
      statusText.textContent = "C++23 Engine Operational";
      const rt = enginePayload.runtime || {};
      renderKeyValues(kvList, [
        ["Status", enginePayload.status],
        ["Native Module", enginePayload.native_module_path || enginePayload.native_module_name],
        ["Analytical Probe", enginePayload.native_probe_passed ? "Verified (3x3 plane)" : "Failed"],
        ["Python", rt.python],
        ["NumPy / pybind11", `${rt.numpy || "?"} / ${rt.pybind11 || "?"}`],
        ["Rasterio / GDAL / PROJ", `${rt.rasterio || "?"} / ${rt.gdal || "?"} / ${rt.proj || "?"}`],
        ["Checked UTC", enginePayload.checked_at_utc],
      ]);

      for (const fn of enginePayload.verified_functions || []) {
        const chip = document.createElement("span");
        chip.className = "kernel-chip";
        chip.textContent = fn;
        chips.appendChild(chip);
      }
      return;
    }

    pill.classList.add("is-error");
    statusText.textContent = "C++23 Engine Unavailable";
    const err = (enginePayload && enginePayload.error) || {};
    const rt = (enginePayload && enginePayload.runtime) || {};
    renderKeyValues(kvList, [
      ["Status", (enginePayload && enginePayload.status) || "unavailable"],
      ["Error Code", err.code || "engine_unreachable"],
      ["Reason", err.message || "Native extension unavailable"],
      ["Recovery", err.recovery_hint || "Verify build output and PYTHONPATH"],
      ["Python Runtime", rt.python],
    ]);
    diagnosticErrors.push(err.message || "Native C++23 engine is unavailable.");
  }

  function renderLayers(layers) {
    const layerList = document.getElementById("layer-list");
    clearElement(layerList);
    for (const layer of layers || []) {
      const li = document.createElement("li");
      li.className = `layer-item ${layer.enabled ? "is-active" : "is-disabled"}`;

      const row = document.createElement("div");
      row.className = "layer-title-row";
      const name = document.createElement("span");
      name.className = "layer-name";
      name.textContent = `${layer.name} (${layer.unit})`;
      const status = document.createElement("span");
      status.className = "layer-status";
      status.textContent = layer.status;
      row.appendChild(name);
      row.appendChild(status);
      li.appendChild(row);
      layerList.appendChild(li);
    }
  }

  function renderPreview(preview) {
    const img = document.getElementById("preview-image");
    const errBox = document.getElementById("preview-error");
    const errMsg = document.getElementById("preview-error-message");
    const provenance = document.getElementById("preview-provenance");
    const caption = document.getElementById("preview-caption");
    const badge = document.getElementById("preview-badge");

    if (!preview || !preview.available) {
      img.classList.add("hidden");
      errBox.classList.remove("hidden");
      badge.textContent = "Preview Missing";
      badge.className = "tag tag-err";
      provenance.textContent = (preview && preview.notice) || "No static preview PNG available.";
      errMsg.textContent = `${(preview && preview.source_path) || "site04_elevation_preview.png"} was not found. ${(preview && preview.recovery_hint) || ""}`.trim();
      caption.textContent = "";
      return;
    }

    provenance.textContent = preview.notice;
    caption.textContent = `Artifact: ${preview.source_path} · ${formatBytes(preview.size_bytes)} · Modified ${preview.modified_at_utc}`;
    errBox.classList.add("hidden");
    img.classList.remove("hidden");
  }

  function renderDatasetInfo(datasetPayload, diagnosticErrors) {
    const datasetKv = document.getElementById("dataset-kv-list");
    const statsKv = document.getElementById("stats-kv-list");
    const spatialKv = document.getElementById("spatial-kv-list");
    const notesList = document.getElementById("scientific-notes-list");
    const datasetTag = document.getElementById("dataset-state-tag");
    const syncTag = document.getElementById("metadata-sync-tag");

    clearElement(notesList);

    if (!datasetPayload || !datasetPayload.available) {
      datasetTag.textContent = "Unavailable";
      datasetTag.className = "tag tag-err";
      syncTag.textContent = "Error";
      syncTag.className = "tag tag-err";

      const err = (datasetPayload && datasetPayload.error) || {};
      renderKeyValues(datasetKv, [
        ["Status", "Unavailable"],
        ["Dataset Path", datasetPayload && datasetPayload.dataset_path],
        ["Error", err.code || "dataset_unavailable"],
      ]);
      renderKeyValues(statsKv, [["Status", DIAGNOSTIC_UNAVAILABLE]]);
      renderKeyValues(spatialKv, [["Status", DIAGNOSTIC_UNAVAILABLE]]);
      renderPreview(datasetPayload && datasetPayload.preview);
      renderLayers([]);
      diagnosticErrors.push(err.message || "Site04 dataset metadata could not be loaded.");
      return;
    }

    datasetTag.textContent = "Loaded";
    datasetTag.className = "tag tag-ok";
    syncTag.textContent = "Synced";
    syncTag.className = "tag tag-ok";

    const acq = datasetPayload.acquisition_metadata || {};
    const raster = datasetPayload.raster || {};
    const spatial = datasetPayload.spatial || {};
    const stats = datasetPayload.elevation_statistics || {};

    renderKeyValues(datasetKv, [
      ["Filename", datasetPayload.filename],
      ["Site / Mission", `${acq.site || "Site04"} · ${acq.mission || "LRO LOLA"}`],
      ["Study Area", acq.study_area],
      ["Dimensions", `${raster.width} × ${raster.height} px`],
      ["Total Cells", raster.total_cells ? raster.total_cells.toLocaleString() : DIAGNOSTIC_UNAVAILABLE],
      ["Pixel Spacing", spatial.pixel_size_xy ? `${spatial.pixel_size_xy[0]} m × ${spatial.pixel_size_xy[1]} m` : DIAGNOSTIC_UNAVAILABLE],
      ["Sample Dtype", raster.dtype],
      ["NoData Tag", raster.nodata],
      ["Scale / Offset", `${raster.scale} / ${raster.offset}`],
      ["File Size", formatBytes(datasetPayload.file_size_bytes)],
      ["SHA-256 Prefix", acq.expected_sha256 ? `${acq.expected_sha256.slice(0, 16)}...` : DIAGNOSTIC_UNAVAILABLE],
    ]);

    if (stats.available) {
      renderKeyValues(statsKv, [
        ["Computation", stats.source],
        ["Valid Cells", stats.valid_cells.toLocaleString()],
        ["Invalid Cells", stats.invalid_cells.toLocaleString()],
        ["Minimum", formatNumber(stats.minimum_m, 3, "m")],
        ["Maximum", formatNumber(stats.maximum_m, 3, "m")],
        ["Mean", formatNumber(stats.mean_m, 3, "m")],
        ["Std. Dev. (pop.)", formatNumber(stats.standard_deviation_m, 3, "m")],
        ["Range", formatNumber(stats.range_m, 3, "m")],
      ]);
    } else {
      renderKeyValues(statsKv, [
        ["Status", "Unavailable"],
        ["Detail", stats.message || "Native C++23 engine required"],
      ]);
    }

    const bounds = spatial.bounds_left_bottom_right_top;
    const affine = spatial.affine_a_b_c_d_e_f;
    renderKeyValues(spatialKv, [
      ["Projection", spatial.is_projected ? `Projected (${spatial.linear_units || "unknown units"})` : "Unprojected"],
      ["Frame / Ephemeris", `${acq.reference_frame || "Unspecified"} / ${acq.ephemeris || "Unspecified"}`],
      ["Bounds (m)", bounds ? `[${bounds[0]}, ${bounds[1]}, ${bounds[2]}, ${bounds[3]}]` : DIAGNOSTIC_UNAVAILABLE],
      ["Affine (a..f)", affine ? `[${affine.join(", ")}]` : DIAGNOSTIC_UNAVAILABLE],
      ["Orientation", spatial.is_north_up_unrotated ? "North-up unrotated (+X East, -Y South)" : "Non-standard"],
      ["AREA_OR_POINT", raster.area_or_point],
      ["Compression", raster.compression],
    ]);

    for (const note of datasetPayload.scientific_notes || []) {
      const li = document.createElement("li");
      li.textContent = note;
      notesList.appendChild(li);
    }

    renderLayers(datasetPayload.layers);
    renderPreview(datasetPayload.preview);
  }

  async function fetchJsonSafely(url) {
    try {
      const response = await fetch(url, { cache: "no-store" });
      const payload = await response.json();
      return { ok: response.ok, status: response.status, payload };
    } catch (err) {
      return {
        ok: false,
        status: 0,
        payload: {
          available: false,
          error: {
            code: "network_or_parse_error",
            message: `Request to ${url} failed: ${err && err.message ? err.message : String(err)}`,
          },
        },
      };
    }
  }

  async function bootstrap() {
    const img = document.getElementById("preview-image");
    img.addEventListener("error", () => {
      img.classList.add("hidden");
      const errBox = document.getElementById("preview-error");
      const errMsg = document.getElementById("preview-error-message");
      errMsg.textContent = "Unable to decode or fetch /api/preview/site04-elevation.";
      errBox.classList.remove("hidden");
    });

    const [engineRes, datasetRes] = await Promise.all([
      fetchJsonSafely("/api/engine-status"),
      fetchJsonSafely("/api/dataset-info"),
    ]);

    const diagnostics = [];
    renderEngineStatus(engineRes.payload, diagnostics);
    renderDatasetInfo(datasetRes.payload, diagnostics);
    showDiagnosticAlert(diagnostics);
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
