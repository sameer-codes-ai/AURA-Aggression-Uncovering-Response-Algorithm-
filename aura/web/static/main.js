// AURA Web Dashboard Interactive Logic with Explicit State Machines

// Client-Side State Definitions
const UploadState = {
  IDLE: "idle",
  DRAGGING: "dragging",
  UPLOADING: "uploading",
  INFERRING: "inferring",
  COMPLETED: "completed",
  FAILED: "failed",
};

const WebcamState = {
  DISCONNECTED: "disconnected",
  REQUESTING: "requesting",
  STREAMING: "streaming",
  ERROR: "error",
};

// Global state trackers
let currentUploadState = UploadState.IDLE;
let currentWebcamState = WebcamState.DISCONNECTED;
let webcamStream = null;
let webcamTimer = null;
let webcamRequest = null;
let inferenceSettings = null;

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
      const targetPane = document.getElementById(`tab-${tabId}`);
      if (targetPane) targetPane.classList.add("active");
    });
  });
}

// System Status Check & Polling
function initStatusCheck() {
  fetch("/api/status")
    .then((res) => res.json())
    .then((data) => {
      const statusText = document.getElementById("system-status-text");
      const statusDot = document.querySelector(".status-indicator .status-dot");

      if (data.status === "online") {
        inferenceSettings = data.model_loaded ? data : null;
        if (data.model_loaded) {
          statusText.textContent = `Model Ready (${data.device.toUpperCase()})`;
          if (statusDot) statusDot.className = "status-dot online";
        } else {
          statusText.textContent = "Server Online (No Checkpoint)";
          if (statusDot) statusDot.className = "status-dot online";
        }
      }
    })
    .catch(() => {
      const statusText = document.getElementById("system-status-text");
      const statusDot = document.querySelector(".status-indicator .status-dot");
      if (statusText) statusText.textContent = "Server Offline";
      if (statusDot) statusDot.className = "status-dot offline";
    });
}

// Webcam Explicit State Transition Handler
function setWebcamState(nextState, context = {}) {
  const toggleBtn = document.getElementById("btn-toggle-cam");
  const threatBadge = document.getElementById("live-threat-badge");
  currentWebcamState = nextState;

  switch (nextState) {
    case WebcamState.DISCONNECTED:
      toggleBtn.disabled = false;
      toggleBtn.textContent = "Start Camera";
      threatBadge.textContent = "STATUS: STANDBY";
      threatBadge.className = "badge badge-normal";
      logEvent("Camera stream stopped.", "info");
      break;

    case WebcamState.REQUESTING:
      toggleBtn.disabled = true;
      toggleBtn.textContent = "Requesting Access...";
      threatBadge.textContent = "INITIALIZING FEED...";
      threatBadge.className = "badge badge-normal";
      logEvent("Requesting webcam device permissions...", "info");
      break;

    case WebcamState.STREAMING:
      toggleBtn.disabled = false;
      toggleBtn.textContent = "Stop Camera";
      threatBadge.textContent = inferenceSettings ? "BUFFERING FRAMES" : "CAMERA PREVIEW ONLY";
      threatBadge.className = "badge badge-normal";
      logEvent("Camera stream started.", "info");
      break;

    case WebcamState.ERROR:
      toggleBtn.disabled = false;
      toggleBtn.textContent = "Start Camera";
      threatBadge.textContent = "FEED ERROR";
      threatBadge.className = "badge badge-threat";
      logEvent(`Camera error: ${context.message || "Failed to initialize device"}`, "danger");
      break;
  }
}

// Live Webcam Controls
function initWebcamControls() {
  const toggleBtn = document.getElementById("btn-toggle-cam");
  const videoElem = document.getElementById("webcam-video");

  toggleBtn.addEventListener("click", () => {
    if (webcamStream) {
      clearInterval(webcamTimer);
      if (webcamRequest) webcamRequest.abort();
      webcamStream.getTracks().forEach((track) => track.stop());
      webcamStream = null;
      videoElem.srcObject = null;
      document.getElementById("fps-counter").textContent = "Sample FPS: --";
      document.getElementById("confidence-meter").textContent = "Confidence: --";
      document.getElementById("predicted-class-name").textContent = "--";
      document.getElementById("gauge-fill").style.width = "0%";
      setWebcamState(WebcamState.DISCONNECTED);
    } else {
      // Request webcam access
      setWebcamState(WebcamState.REQUESTING);
      navigator.mediaDevices
        .getUserMedia({ video: true, audio: false })
        .then((mediaStream) => {
          webcamStream = mediaStream;
          videoElem.srcObject = mediaStream;
          setWebcamState(WebcamState.STREAMING);
          if (inferenceSettings) startWebcamInference(videoElem, mediaStream, inferenceSettings);
        })
        .catch((err) => {
          setWebcamState(WebcamState.ERROR, { message: err.message });
        });
    }
  });
}

function startWebcamInference(video, stream, settings) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = settings.image_size;
  const context = canvas.getContext("2d");
  const frames = [];
  const intervalMs = 125;
  const started = performance.now();
  let sampled = 0;
  let lastVideoTime = -1;
  let inFlight = false;

  webcamTimer = setInterval(async () => {
    if (webcamStream !== stream || video.readyState < 2 || video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    frames.push(canvas.toDataURL("image/jpeg", 0.75).split(",", 2)[1]);
    if (frames.length > settings.clip_length) frames.shift();
    sampled += 1;
    const sampleFPS = sampled * 1000 / (performance.now() - started);
    document.getElementById("fps-counter").textContent = "Sample FPS: " + sampleFPS.toFixed(1);
    if (frames.length < settings.clip_length || inFlight) return;

    inFlight = true;
    const request = new AbortController();
    webcamRequest = request;
    try {
      const response = await fetch("/api/predict/clip", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({frames}),
        signal: request.signal,
      });
      const result = await response.json();
      if (webcamStream !== stream) return;
      const badge = document.getElementById("live-threat-badge");
      if (!response.ok) {
        badge.textContent = result.error || "Prediction unavailable";
        badge.className = "badge badge-normal";
        return;
      }
      const normal = result.class_name.toLowerCase() === "normal";
      badge.textContent = result.class_name;
      badge.className = normal ? "badge badge-normal" : "badge badge-threat";
      document.getElementById("predicted-class-name").textContent = result.class_name;
      document.getElementById("confidence-meter").textContent =
        "Confidence: " + (100 * result.confidence).toFixed(1) + "%";
      const anomaly = 1 - (result.probabilities.Normal ?? 0);
      document.getElementById("gauge-fill").style.width = (anomaly * 100).toFixed(1) + "%";
    } catch (error) {
      if (error.name !== "AbortError" && webcamStream === stream) {
        document.getElementById("live-threat-badge").textContent = "Prediction unavailable";
      }
    } finally {
      inFlight = false;
      if (webcamRequest === request) webcamRequest = null;
    }
  }, intervalMs);
}

// File Upload State Transition Handler
function setUploadState(nextState, context = {}) {
  const container = document.getElementById("file-progress-container");
  const filenameElem = document.getElementById("upload-filename");
  const statusElem = document.getElementById("upload-status-text");
  const fillElem = document.getElementById("upload-progress-fill");
  currentUploadState = nextState;

  switch (nextState) {
    case UploadState.IDLE:
      container.classList.add("hidden");
      fillElem.style.width = "0%";
      break;

    case UploadState.DRAGGING:
      // Visual drag indicator handled by style border
      break;

    case UploadState.UPLOADING:
      container.classList.remove("hidden");
      filenameElem.textContent = context.fileName || "video_upload.mp4";
      statusElem.textContent = "Transferring video bytes to server...";
      fillElem.style.width = "30%";
      fillElem.style.backgroundColor = "#38bdf8";
      logEvent(`Uploading file: ${context.fileName}`, "info");
      break;

    case UploadState.INFERRING:
      container.classList.remove("hidden");
      statusElem.textContent = "Extracting 16 frames & running VideoMAE classifier...";
      fillElem.style.width = "75%";
      fillElem.style.backgroundColor = "#818cf8";
      break;

    case UploadState.COMPLETED:
      container.classList.remove("hidden");
      statusElem.textContent = "Inference & annotation complete!";
      fillElem.style.width = "100%";
      fillElem.style.backgroundColor = "#22c55e";
      logEvent(`Video processed. Class: ${context.className || "Ready"}, Conf: ${((context.confidence || 1.0) * 100).toFixed(1)}%`, "info");
      break;

    case UploadState.FAILED:
      container.classList.remove("hidden");
      statusElem.textContent = `Error: ${context.error || "Processing failed"}`;
      fillElem.style.width = "100%";
      fillElem.style.backgroundColor = "#ef4444";
      logEvent(`Upload analysis error: ${context.error}`, "danger");
      break;
  }
}

// File Upload Drag & Drop Initialization
function initFileUpload() {
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");

  dropZone.addEventListener("click", () => fileInput.click());

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.style.borderColor = "#38bdf8";
    setUploadState(UploadState.DRAGGING);
  });

  dropZone.addEventListener("dragleave", () => {
    dropZone.style.borderColor = "rgba(255, 255, 255, 0.08)";
    if (currentUploadState === UploadState.DRAGGING) {
      setUploadState(UploadState.IDLE);
    }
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

  setUploadState(UploadState.UPLOADING, { fileName: file.name });

  // Simulate progress transition to inferring phase after dispatch
  setTimeout(() => {
    if (currentUploadState === UploadState.UPLOADING) {
      setUploadState(UploadState.INFERRING, { fileName: file.name });
    }
  }, 400);

  fetch("/api/predict/video", {
    method: "POST",
    body: formData,
  })
    .then(async (res) => {
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Video request failed.");
      return data;
    })
    .then((data) => {
      if (data.error) {
        throw new Error(data.error);
      }

      setUploadState(UploadState.COMPLETED, {
        fileName: file.name,
        className: data.class_name,
        confidence: data.confidence,
      });

      if (data.annotated_video_url) {
        document.getElementById("result-placeholder").classList.add("hidden");
        const resultContent = document.getElementById("result-content");
        resultContent.classList.remove("hidden");

        if (data.class_name) {
          const predLabel = document.getElementById("res-pred-label");
          if (predLabel) predLabel.textContent = data.class_name.toUpperCase();
        }
        if (data.confidence !== undefined) {
          const predConf = document.getElementById("res-pred-conf");
          if (predConf) predConf.textContent = `${(data.confidence * 100).toFixed(1)}% Confidence`;
        }

        const videoPlayer = document.getElementById("annotated-result-video");
        videoPlayer.src = data.annotated_video_url;
        videoPlayer.play().catch(() => {
          // Auto-play might be blocked by browser policy without user interaction
        });
      }
    })
    .catch((err) => {
      setUploadState(UploadState.FAILED, { error: err.message });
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
      const reportBlock = document.getElementById("report-code-block");
      if (reportBlock && data.classification_report_text) {
        reportBlock.textContent = data.classification_report_text;
      }
    })
    .catch(() => {});
}

// Event Log Helper
function logEvent(message, type = "info") {
  const feed = document.getElementById("event-log-feed");
  if (!feed) return;
  const now = new Date().toTimeString().split(" ")[0];

  const item = document.createElement("div");
  item.className = `log-item ${type}`;
  item.innerHTML = `<span class="time">${now}</span> <span class="msg">${message}</span>`;

  feed.prepend(item);
}
