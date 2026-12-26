"use strict";

const $ = id => document.getElementById(id);
const icon = name => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`;
const pct = n => (n * 100).toFixed(1) + "%";
const tones = ["#50e5c0", "#ff838e", "#a69bff", "#ffc16e", "#78b8ff", "#e78aea",
  "#78d5fc", "#ff9368", "#e8db76", "#f99ebd", "#92c88c", "#c09cf4"];
let model = null;
let checkingStatus = false;
let camera = null;
let pendingClip = null;
let requesting = false;
let uploading = false;
let liveResult = null;
let fileResult = null;
let report = null;
let scoreSource = null;
const events = [];

function element(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function elapsed(started) {
  const t = Math.floor((performance.now() - started) / 1000);
  return [Math.floor(t / 3600), Math.floor(t / 60) % 60, t % 60]
    .map(n => String(n).padStart(2, "0")).join(":");
}

async function api(path, options) {
  let response, data;
  try {
    response = await fetch("/api/" + path, options);
    data = await response.json();
  } catch (error) {
    if (path !== "status") offline();
    throw error;
  }
  if (response.status === 503 && path !== "status") connect();
  if (!response.ok || data.error) throw new Error(data.error || "Request failed.");
  return data;
}

function navigate(page) {
  if (page !== "live") stopCamera();
  if (page !== "upload") $("annotated-result-video").pause();
  for (const button of document.querySelectorAll("[data-page]")) {
    const active = button.dataset.page === page;
    $(button.dataset.page).hidden = !active;
    button.setAttribute("aria-pressed", String(active));
  }
  if (page === "analytics") loadMetrics();
  window.scrollTo(0, 0);
}

document.querySelectorAll("[data-page]").forEach(button => {
  button.onclick = () => navigate(button.dataset.page);
});
$("to-upload").onclick = () => navigate("upload");
$("to-camera").onclick = () => navigate("live");
$("details").onclick = () => navigate("analytics");

function updateControls() {
  $("btn-toggle-cam").disabled = !model || uploading || requesting;
  $("file-input").disabled = $("drop-zone").disabled = !model || uploading;
  $("btn-toggle-cam").classList.toggle("danger", !!camera);
  $("btn-toggle-cam").classList.toggle("primary", !camera);
  $("btn-toggle-cam").innerHTML = camera ? icon("stop") + "Stop camera" :
    icon("camera") + (requesting ? "Connecting…" : uploading ? "Video busy" : "Start camera");
}

function offline() {
  model = null;
  stopCamera();
  renderLive(null);
  $("system-status-text").textContent = "Offline";
  $("model-note").textContent = "The local server is unavailable. Restart it and try again.";
  for (const id of ["device", "epoch", "shape", "classes"]) $(id).textContent = "—";
  document.body.classList.remove("ready");
  $("alert").hidden = false;
  $("report").hidden = $("download-report").hidden = true;
  $("report-empty").hidden = false;
  $("report-empty").textContent = "The local server is offline.";
  updateControls();
}

async function connect() {
  if (checkingStatus) return;
  checkingStatus = true;
  $("retry").disabled = true;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 10000);
  try {
    const data = await api("status", {signal: controller.signal});
    if (data.status !== "online") throw new Error("Offline");
    // A successful heartbeat must not reset live scores or restart capture.
    if (model && data.model_loaded && model.checkpoint === data.checkpoint &&
        model.checkpoint_sha256 === data.checkpoint_sha256 &&
        model.epoch === data.epoch && model.image_size === data.image_size &&
        model.clip_length === data.clip_length && model.device === data.device &&
        JSON.stringify(model.labels) === JSON.stringify(data.labels)) return;
    stopCamera();
    model = data.model_loaded ? data : null;
    $("device").textContent = data.device?.toUpperCase() || "—";
    $("epoch").textContent = model?.epoch ? "Epoch " + model.epoch : model ? "Custom" : "Unavailable";
    $("shape").textContent = model ? `${model.clip_length} × ${model.image_size} × ${model.image_size}` : "—";
    $("classes").textContent = data.labels?.length || "—";
    $("system-status-text").textContent = model ? "Model ready" : "Model unavailable";
    if (model) {
      logEvent("check", "VideoMAE loaded on " + $("device").textContent);
      logEvent("camera", "Camera on standby", "quiet");
    } else {
      $("model-note").textContent = "Predictions need a trained checkpoint. Restart with --checkpoint or open the research report below.";
      logEvent("info", "No model loaded", "error");
    }
    renderLive(null);
    document.body.classList.toggle("ready", !!model);
    $("alert").hidden = !!model;
    updateControls();
    if (!$("analytics").hidden) loadMetrics();
  } catch {
    offline();
  } finally {
    clearTimeout(timeout);
    checkingStatus = false;
    $("retry").disabled = false;
  }
}
$("retry").onclick = connect;

function logEvent(symbol, message, style = "") {
  const time = new Date().toLocaleTimeString("en-GB", {hour12: false});
  events.unshift({time, message});
  const li = element("li", undefined, style);
  li.innerHTML = icon(symbol);
  li.append(element("span", message), element("span", time, "event-time"));
  $("log").prepend(li);
  if (events.length > 100) {
    events.pop();
    $("log").lastElementChild.remove();
  }
  updateLog();
}
function updateLog() {
  $("count").textContent = events.length;
  $("no-events").hidden = events.length > 0;
  $("export-log").disabled = $("clear").disabled = !events.length;
}
$("clear").onclick = () => {
  events.length = 0;
  $("log").replaceChildren();
  updateLog();
};
$("export-log").onclick = () => {
  const link = element("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(events, null, 2)], {type:"application/json"}));
  link.download = "aura-session.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};

function bar(value, tone) {
  const track = element("span", undefined, "bar");
  track.style.setProperty("--value", pct(value));
  if (tone) track.style.setProperty("--tone", tone);
  track.append(element("i"));
  return track;
}
function scores(target, result, limit) {
  const entries = result ? Object.entries(result.probabilities).sort((a,b) => b[1]-a[1])
    : (model?.labels || []).map(name => [name, null]);
  target.replaceChildren();
  for (const [name, value] of entries.slice(0, limit)) {
    const row = element("div", undefined, "score");
    const index = model?.labels?.indexOf(name) ?? -1;
    row.style.setProperty("--tone", tones[Math.max(0, index) % tones.length]);
    row.append(element("span", name), bar(value ?? 0), element("b", value === null ? "—" : pct(value)));
    target.append(row);
  }
  if (!entries.length) target.append(element("p", "No class scores available."));
}
function openModal(source) {
  scoreSource = source;
  $("modal-title").textContent = source ? "All class scores" : "Using AURA";
  $("guide").hidden = !!source;
  $("modal-scores").hidden = !source;
  if (source) scores($("modal-scores"), source === "live" ? liveResult : fileResult);
  $("modal").showModal();
}
$("modal").onclose = () => { scoreSource = null; };
$("all-live").onclick = () => openModal("live");
$("all-upload").onclick = () => openModal("upload");
$("help").onclick = $("explain").onclick = () => openModal(null);
$("close").onclick = () => $("modal").close();

// A tick every two percentage points, with major ticks every ten.
for (let n=0; n<=50; n++) {
  const tick = document.createElementNS("http://www.w3.org/2000/svg", "path");
  tick.setAttribute("d", n%5 ? "M26 120h3" : "M26 120h7");
  tick.setAttribute("transform", `rotate(${n*3.6} 120 120)`);
  $("ticks").append(tick);
}

function renderLive(result, label = "Awaiting input") {
  liveResult = result;
  $("prediction").textContent = result?.class_name ?? label;
  $("prediction").parentElement.classList.toggle("has-result", !!result);
  $("confidence").textContent = result ? (100*result.confidence).toFixed(1) : "—";
  $("confidence-arc").setAttribute("stroke-dasharray", (result?.confidence ?? 0)*100 + " 100");
  $("latency").textContent = result ? Math.round(result.latency_ms) + " ms" : "— ms";
  $("score-heading").textContent = result ? "Top class scores" : "Class scores";
  scores($("live-scores"), result, 4);
  if (scoreSource === "live") scores($("modal-scores"), result);
  if (!camera) {
    $("frames").textContent = model ? "0 / " + model.clip_length : "—";
    $("fps-counter").textContent = "— fps";
    $("duration").textContent = "00:00:00";
  }
}

const video = $("webcam-video");
function cameraError(message) {
  $("camera-error").hidden = false;
  $("camera-error").textContent = message;
  logEvent("info", message, "error");
}
function stopCamera() {
  if (!camera && !requesting) return;
  const session = camera;
  camera = null;
  requesting = false;
  if (session) {
    clearInterval(session.timer);
    session.stream.getTracks().forEach(track => track.stop());
  }
  video.srcObject = null;
  video.hidden = true;
  $("standby").hidden = false;
  $("viewport").classList.remove("streaming");
  $("camera-state").textContent = "Standby";
  $("source-name").textContent = "Camera off";
  renderLive(null);
  updateControls();
  logEvent("camera", "Camera stopped", "quiet");
}
async function startCamera() {
  const token = Symbol();
  requesting = token;
  $("camera-error").hidden = true;
  updateControls();
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera access is unavailable in this browser.");
    const stream = await navigator.mediaDevices.getUserMedia({ video:true, audio:false });
    if (requesting !== token) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    const session = {stream, started:performance.now()};
    camera = session;
    requesting = false;
    const track = stream.getVideoTracks()[0];
    track.onended = () => { if (camera === session) stopCamera(); };
    video.srcObject = stream;
    video.hidden = false;
    $("standby").hidden = true;
    $("viewport").classList.add("streaming");
    $("camera-state").textContent = "Live";
    $("source-name").textContent = track.label || "Camera";
    updateControls();
    logEvent("camera", "Camera started");
    renderLive(null, "Buffering frames");
    sampleCamera(session);
  } catch (error) {
    if (requesting !== token) return;
    requesting = false;
    updateControls();
    cameraError(error.name === "NotAllowedError" ? "Camera access was denied. Allow access in your browser to start." : error.message);
  }
}
$("btn-toggle-cam").onclick = () => camera ? stopCamera() : startCamera();
window.addEventListener("pagehide", stopCamera);
document.addEventListener("visibilitychange", () => { if (document.hidden) stopCamera(); });
$("expand").hidden = !document.fullscreenEnabled;
$("expand").onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await $("viewport").requestFullscreen();
  } catch { cameraError("Full screen is unavailable in this browser."); }
};

function sampleCamera(session) {
  const canvas = element("canvas");
  canvas.width = canvas.height = model.image_size;
  const context = canvas.getContext("2d");
  const frames = [];
  let sampled = 0, lastFrame = -1, previous = "";
  session.timer = setInterval(async () => {
    if (camera !== session) return;
    $("duration").textContent = elapsed(session.started);
    if (video.readyState < 2 || video.currentTime === lastFrame) return;
    lastFrame = video.currentTime;
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    frames.push(canvas.toDataURL("image/jpeg", 0.75).split(",")[1]);
    if (frames.length > model.clip_length) frames.shift();
    sampled++;
    $("frames").textContent = frames.length + " / " + model.clip_length;
    $("fps-counter").textContent = (sampled * 1000 / (performance.now() - session.started)).toFixed(1) + " fps";
    if (frames.length < model.clip_length || pendingClip) return;
    if (!liveResult) $("prediction").textContent = "Analyzing…";
    try {
      // The server runs one prediction at a time. Let a submitted clip finish
      // even when capture stops, and discard its result if the view changed.
      pendingClip = api("predict/clip", {
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({frames}),
      });
      const result = await pendingClip;
      if (session !== camera) return;
      renderLive(result);
      if (result.class_name !== previous) {
        logEvent("pulse", result.class_name + " · " + pct(result.confidence) + " confidence");
        previous = result.class_name;
      }
    } catch (error) {
      if (camera !== session) return;
      stopCamera();
      cameraError("Prediction unavailable. " + error.message);
    } finally { pendingClip = null; }
  },125);
}

const picker = $("file-input");
const drop = $("drop-zone");
function resetFile() {
  $("annotated-result-video").pause();
  $("file-status").hidden = $("file-summary").hidden = $("result").hidden = $("processing").hidden = true;
  $("picker").hidden = $("file-empty").hidden = false;
  $("file-status").classList.remove("error");
  fileResult = null;
}
async function uploadFile(file) {
  if (!file || !model || uploading) return;
  resetFile();
  picker.value = "";
  uploading = true;
  updateControls();
  $("file-status").hidden = false;
  $("upload-filename").textContent = file.name;
  $("upload-status-text").textContent = "Processing…";
  let timer;
  try {
    if (!file.size) throw new Error("The selected file is empty.");
    if (file.size > 64 * 1024 * 1024) throw new Error("Video exceeds the 64 MB limit.");
    if (!/\.(mp4|avi|mov|mkv|webm|mpeg|mpg)$/i.test(file.name)) throw new Error("Unsupported video format.");
    const form = new FormData();
    form.append("video", file);
    $("picker").hidden = true;
    $("processing").hidden = false;
    const started = performance.now();
    $("processing-time").textContent = "00:00:00";
    timer = setInterval(() => { $("processing-time").textContent = elapsed(started); }, 1000);
    if (pendingClip) {
      $("upload-status-text").textContent = "Finishing camera prediction…";
      await pendingClip.catch(() => {});
      $("upload-status-text").textContent = "Processing…";
    }
    logEvent("upload","Video analysis started", "quiet");
    const data = await api("predict/video", {method:"POST", body:form});
    fileResult = data;
    $("file-empty").hidden = true;
    $("file-summary").hidden = $("result").hidden = false;
    $("res-pred-label").textContent = data.class_name;
    $("res-pred-conf").textContent = pct(data.confidence);
    scores($("file-scores"), data, 6);
    const player = $("annotated-result-video");
    player.src = $("download-annotated-video").href = data.annotated_video_url;
    if (!$("upload").hidden) player.play().catch(() => {});
    $("upload-status-text").textContent = "Annotation complete · " + elapsed(started);
    logEvent("film", "Video analyzed · " + data.class_name + " · " + pct(data.confidence));
  } catch (error) {
    $("picker").hidden = false;
    $("file-status").classList.add("error");
    $("upload-status-text").textContent = error.message;
    logEvent("info", "Analysis failed · " + error.message, "error");
  } finally {
    clearInterval(timer);
    uploading = false;
    $("processing").hidden = true;
    updateControls();
  }
}
$("again").onclick = resetFile;
drop.onclick = () => picker.click();
picker.onchange = () => uploadFile(picker.files[0]);
drop.ondragover = event => {
  event.preventDefault();
  if (!drop.disabled) drop.classList.add("over");
};
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = event => {
  event.preventDefault();
  drop.classList.remove("over");
  uploadFile(event.dataTransfer.files[0]);
};

async function loadMetrics() {
  try {
    const data = await api("metrics");
    if (!data.confusion_matrix?.length || !data.total_samples) throw new Error(data.message || "Test report unavailable.");
    const list = data.confusion_labels.map((name,i) => ({
      name, correct:data.confusion_matrix[i][i], total:data.confusion_matrix[i].reduce((a,b) => a+b,0),
      f1:data.f1_per_class[name], precision:data.precision_per_class[name], recall:data.recall_per_class[name],
    }));
    const baseline = Math.max(...list.map(row => row.total)) / data.total_samples;
    const missed = list.filter(row => row.total && !row.correct).length;
    $("baseline").textContent = `${data.total_samples} test clips · ${(100*baseline).toFixed(2)}% accuracy for the majority baseline · ${missed} classes with zero recall`;
    const metrics = [
      ["Test accuracy",data.accuracy],["Macro F1",data.f1_macro],
      ["Macro precision",data.precision_macro],["Macro recall",data.recall_macro],
    ];
    $("metrics").replaceChildren(...metrics.map(([title,value],i) => {
      const card = element("article", title, "card");
      card.append(element("strong", pct(value)), bar(value, [tones[0],tones[4],tones[2],tones[3]][i]));
      return card;
    }));
    report = list;
    renderTable();
    $("report").hidden = $("download-report").hidden = false;
    $("report-empty").hidden = true;
  } catch (error) {
    $("report").hidden = $("download-report").hidden = true;
    $("report-empty").hidden = false;
    $("report-empty").textContent = error.message;
  }
}
function renderTable() {
  const key = $("sort").value;
  const headings = Array.from(document.querySelectorAll(".breakdown th"), th => th.textContent);
  const rows = [...report].sort((a,b) => key === "name" ? a.name.localeCompare(b.name) : b[key]-a[key]);
  $("class-rows").replaceChildren(...rows.map(row => {
    const tr = element("tr");
    const cell = element("td");
    cell.append(bar(row.f1), element("b", pct(row.f1)));
    tr.append(element("td", row.name), cell, element("td", pct(row.precision)),
      element("td", pct(row.recall)), element("td", row.correct), element("td", row.total));
    Array.from(tr.cells).forEach((td, i) => { td.dataset.label = headings[i]; });
    return tr;
  }));
}
$("sort").onchange = renderTable;
updateLog();
connect();
setInterval(() => { if (model && !document.hidden) connect(); }, 10000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) connect(); });
