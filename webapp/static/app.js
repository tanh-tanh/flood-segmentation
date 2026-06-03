// ====================================================================
//  Flood Segmentation — frontend logic
// ====================================================================

const $ = (id) => document.getElementById(id);

// ---------- Upload form ----------
const fileInput = $("file");
const dropZone = document.querySelector(".file-drop");
const fileNameEl = $("file-name");
const form = $("upload-form");
const resultBox = $("predict-result");
const errBox = $("predict-error");
const loadingBox = $("predict-loading");

fileInput.addEventListener("change", () => {
  fileNameEl.textContent = fileInput.files[0]?.name || "";
});

["dragenter", "dragover"].forEach((ev) =>
  dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((ev) =>
  dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
  })
);
dropZone.addEventListener("drop", (e) => {
  const f = e.dataTransfer?.files?.[0];
  if (f) {
    fileInput.files = e.dataTransfer.files;
    fileNameEl.textContent = f.name;
  }
});

form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  errBox.classList.add("hidden");
  resultBox.classList.add("hidden");
  loadingBox.classList.remove("hidden");

  const fd = new FormData();
  fd.append("image", fileInput.files[0]);

  try {
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const data = await res.json();

    if (!data.success) {
      errBox.textContent = data.error || "Lỗi không xác định.";
      errBox.classList.remove("hidden");
      return;
    }

    $("img-original").src = "data:image/png;base64," + data.original;
    $("img-mask").src = "data:image/png;base64," + data.mask;
    $("img-overlay").src = "data:image/png;base64," + data.overlay;

    const s = data.stats;
    $("stats-grid").innerHTML = `
      <div class="stat-card">
        <div class="label">Tỉ lệ vùng lũ</div>
        <div class="value red">${s.flood_percent.toFixed(1)}%</div>
      </div>
      <div class="stat-card">
        <div class="label">Độ tin cậy TB</div>
        <div class="value green">${(s.mean_confidence * 100).toFixed(1)}%</div>
      </div>
      <div class="stat-card">
        <div class="label">Kích thước</div>
        <div class="value blue">${s.image_size}×${s.image_size}</div>
      </div>
      <div class="stat-card">
        <div class="label">Thiết bị</div>
        <div class="value">${s.device.toUpperCase()}</div>
      </div>`;

    resultBox.classList.remove("hidden");
  } catch (err) {
    errBox.textContent = "Không kết nối được server: " + err.message;
    errBox.classList.remove("hidden");
  } finally {
    loadingBox.classList.add("hidden");
  }
});

// ---------- Charts ----------
async function loadHistory() {
  const res = await fetch("/api/history");
  const data = await res.json();
  const testBox = $("test-metrics");

  if (!data.available || !data.history) {
    $("history-missing").classList.remove("hidden");
    testBox.innerHTML = "Chưa có dữ liệu test.";
    return;
  }

  $("charts-grid").classList.remove("hidden");
  drawCharts(data.history);

  // ---- Test metrics ----
  if (data.test_metrics) {
    testBox.classList.remove("muted");
    testBox.innerHTML = Object.entries(data.test_metrics)
      .map(
        ([k, v]) => `
        <div class="metric-card">
          <div class="name">${k}</div>
          <div class="num">${(v * 100).toFixed(2)}%</div>
        </div>`
      )
      .join("");
  } else {
    testBox.innerHTML = "Chưa có file <code>test_metrics.json</code>.";
  }
}

function baseLineOptions(titleText) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      title: { display: true, text: titleText, color: "#e6ecf5",
               font: { size: 14, weight: "600" } },
      legend: { labels: { color: "#cdd6e6", boxWidth: 14 } },
      tooltip: { mode: "index", intersect: false },
    },
    interaction: { mode: "index", intersect: false },
    scales: {
      x: {
        title: { display: true, text: "Epoch", color: "#8b97b3" },
        grid: { color: "rgba(255,255,255,0.05)" },
        ticks: { color: "#8b97b3" },
      },
      y: {
        grid: { color: "rgba(255,255,255,0.05)" },
        ticks: { color: "#8b97b3" },
      },
    },
  };
}

function drawCharts(h) {
  const labels = h.epochs;

  const ds = (label, data, color, dashed = false) => ({
    label,
    data,
    borderColor: color,
    backgroundColor: color + "22",
    tension: 0.25,
    pointRadius: 2.5,
    borderWidth: 2,
    borderDash: dashed ? [6, 4] : undefined,
  });

  new Chart($("loss-chart"), {
    type: "line",
    data: {
      labels,
      datasets: [
        ds("Train Loss", h.train_loss, "#4cc2ff"),
        ds("Val Loss", h.val_loss, "#ff6b6b", true),
      ],
    },
    options: baseLineOptions("Loss"),
  });

  new Chart($("iou-chart"), {
    type: "line",
    data: {
      labels,
      datasets: [
        ds("Train IoU", h.train_iou, "#38d39f"),
        ds("Val IoU", h.val_iou, "#ffb454", true),
      ],
    },
    options: baseLineOptions("IoU (Jaccard)"),
  });

  new Chart($("acc-chart"), {
    type: "line",
    data: {
      labels,
      datasets: [
        ds("Train Acc", h.train_acc, "#4cc2ff"),
        ds("Val Acc", h.val_acc, "#ff6b6b", true),
      ],
    },
    options: baseLineOptions("Pixel Accuracy"),
  });
}

loadHistory();
