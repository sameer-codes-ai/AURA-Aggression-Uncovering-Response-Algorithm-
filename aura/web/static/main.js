// AURA Web Dashboard Interactive Logic

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initStatusCheck();
  initWebcamControls();
  initFileUpload();
  fetchAnalytics();
});

// Tab Navigation
function initTabs() {
  const buttons = document.querySelectorAll(".nav-btn");
  const panes = document.querySelectorAll(".tab-pane");

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const tabId = btn.getAttribute("data-tab");

      buttons.forEach((b) => b.classList.remove("active"));
      panes.forEach((p) => p.classList.remove("active"));

      btn.classList.add("active");
      document.getElementById(`tab-${tabId}`).classList.add("active");
    });
  });
}

// Check Backend Status
function initStatusCheck() {
  fetch("/api/status")
    .then((res) => res.json())
    .then((data) => {
      const statusText = document.getElementById("system-status-text");
      if (data.status === "online") {
        statusText.textContent = data.model_loaded ? "Model Ready" : "System Online (No Checkpoint)";
      }
    })
    .catch(() => {
      document.getElementById("system-status-text").textContent = "Offline";
    });
}

// Live Webcam Controls
let stream = null;

function initWebcamControls() {
  const toggleBtn = document.getElementById("btn-toggle-cam");
  const videoElem = document.getElementById("webcam-video");

  toggleBtn.addEventListener("click", () => {
    if (stream) {
      // Stop webcam
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
      videoElem.srcObject = null;
      toggleBtn.textContent = "Start Camera";
      logEvent("Camera stream stopped.");
    } else {
      // Start webcam
      navigator.mediaDevices
        .getUserMedia({ video: true, audio: false })
        .then((mediaStream) => {
          stream = mediaStream;
          videoElem.srcObject = mediaStream;
          toggleBtn.textContent = "Stop Camera";
          logEvent("Camera stream started successfully.");
        })
        .catch((err) => {
          logEvent(`Camera access error: ${err.message}`, "danger");
        });
    }
  });
}

// File Upload Analysis
function initFileUpload() {
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");

  dropZone.addEventListener("click", () => fileInput.click());

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.style.borderColor = "#38bdf8";
  });

  dropZone.addEventListener("dragleave", () => {
    dropZone.style.borderColor = "rgba(255, 255, 255, 0.08)";
  });

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.style.borderColor = "rgba(255, 255, 255, 0.08)";
    if (e.dataTransfer.files.length > 0) {
      uploadFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
      uploadFile(fileInput.files[0]);
    }
  });
}

function uploadFile(file) {
  const formData = new FormData();
  formData.append("video", file);

  const container = document.getElementById("file-progress-container");
  const filenameElem = document.getElementById("upload-filename");
  const statusElem = document.getElementById("upload-status-text");
  const fillElem = document.getElementById("upload-progress-fill");

  container.classList.remove("hidden");
  filenameElem.textContent = file.name;
  statusElem.textContent = "Uploading & Processing...";
  fillElem.style.width = "40%";

  fetch("/api/predict/video", {
    method: "POST",
    body: formData,
  })
    .then((res) => res.json())
    .then((data) => {
      fillElem.style.width = "100%";
      statusElem.textContent = "Complete!";

      if (data.annotated_video_url) {
        document.getElementById("result-placeholder").classList.add("hidden");
        const resultContent = document.getElementById("result-content");
        resultContent.classList.remove("hidden");

        const videoPlayer = document.getElementById("annotated-result-video");
        videoPlayer.src = data.annotated_video_url;
        videoPlayer.play();
      }
    })
    .catch((err) => {
      statusElem.textContent = `Error: ${err.message}`;
    });
}

// Fetch Metrics for Analytics Tab
function fetchAnalytics() {
  fetch("/api/metrics")
    .then((res) => res.json())
    .then((data) => {
      if (data.accuracy !== undefined) {
        document.getElementById("val-accuracy").textContent = `${(data.accuracy * 100).toFixed(1)}%`;
        document.getElementById("val-precision").textContent = `${(data.precision_macro * 100).toFixed(1)}%`;
        document.getElementById("val-recall").textContent = `${(data.recall_macro * 100).toFixed(1)}%`;
        document.getElementById("val-f1").textContent = `${(data.f1_macro * 100).toFixed(1)}%`;
      }
    })
    .catch(() => {});
}

// Event Log Helper
function logEvent(message, type = "info") {
  const feed = document.getElementById("event-log-feed");
  const now = new Date().toTimeString().split(" ")[0];

  const item = document.createElement("div");
  item.className = `log-item ${type}`;
  item.innerHTML = `<span class="time">${now}</span> <span class="msg">${message}</span>`;

  feed.prepend(item);
}
