const API = "/api";                       // same server (FastAPI also serves this page)
let cfg = null;
const model = () => $("#model").val() || "";
const mq = (m = model()) => `model=${encodeURIComponent(m)}`;

// ------------------------------------------------------------- helpers
function esc(s) { return $("<div>").text(s).html(); }

function showError(msg) {
  $("#alerts").append(`<div class="alert alert-danger alert-dismissible fade show" role="alert"><i class="bi bi-exclamation-triangle-fill me-2"></i>${esc(msg)}
    <button type="button" class="btn-close" data-bs-dismiss="alert"></button></div>`);
}
function showOk(msg) {
  const el = $(`<div class="alert alert-success alert-dismissible fade show" role="alert"><i class="bi bi-check-circle-fill me-2"></i>${esc(msg)}
    <button type="button" class="btn-close" data-bs-dismiss="alert"></button></div>`);
  $("#alerts").append(el);
  setTimeout(() => el.alert("close"), 4000);
}
function apiError(xhr) {
  const d = xhr.responseJSON && xhr.responseJSON.detail;
  if (xhr.status === 0) showError("Cannot reach the server. Is it running (uvicorn backend.main:app)?");
  else showError(d ? (typeof d === "string" ? d : JSON.stringify(d)) : `Server error (${xhr.status}).`);
}
function post(url, fd) {
  return $.ajax({ url: API + url, method: "POST", data: fd, processData: false, contentType: false });
}
function qs() { return `threshold=${$("#thr").val()}&method=${$("#method").val()}&${mq()}`; }
function setStatus(online, text) {
  $("#status").attr("class", "status-pill " + (online ? "online" : "offline")).html(`<span class="dot"></span>${esc(text)}`);
}

function drawFaces(canvas, faces) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const lw = Math.max(2, canvas.width / 250), fs = Math.max(14, Math.round(canvas.width / 38));
  ctx.lineWidth = lw; ctx.font = `bold ${fs}px sans-serif`; ctx.textBaseline = "top";
  faces.forEach(f => {
    const [x, y, w, h] = f.box, color = f.known ? "#22c55e" : "#ef4444";
    const label = f.known ? `${f.name} (${f.distance})` : (f.distance != null ? `Unknown (${f.distance})` : "Unknown");
    ctx.strokeStyle = color; ctx.strokeRect(x, y, w, h);
    const tw = ctx.measureText(label).width + 8, th = fs + 6;
    ctx.fillStyle = color; ctx.fillRect(x, Math.max(0, y - th), tw, th);
    ctx.fillStyle = "#fff"; ctx.fillText(label, x + 4, Math.max(0, y - th) + 3);
  });
}
function faceList($ul, faces) {
  $ul.empty();
  if (!faces.length) { $ul.append('<li class="empty">No face detected.</li>'); return; }
  const maxD = 1.2;
  faces.forEach(f => {
    const cls = f.known ? "known" : "unknown";
    const pct = f.distance == null ? 0 : Math.max(4, Math.min(100, f.distance / maxD * 100));
    $ul.append(`<li class="face-card ${cls}">
      <div class="avatar">${f.known ? esc(f.name.charAt(0).toUpperCase()) : "?"}</div>
      <div class="flex-fill">
        <div class="d-flex justify-content-between align-items-center">
          <span class="face-name">${esc(f.name)}</span><span class="tag ${cls}">${f.known ? "recognised" : "unknown"}</span>
        </div>
        <div class="face-meta">distance ${f.distance ?? "-"} (lower is closer)</div>
        <div class="dist-bar"><span style="width:${pct}%"></span></div>
      </div></li>`);
  });
}
function fillSkip($sel) {
  $sel.empty();
  (cfg.frame_skip_options).forEach(n => $sel.append(`<option value="${n}" ${n === cfg.default_frame_skip ? "selected" : ""}>Process every ${n}${n === 2 ? "nd" : n === 3 ? "rd" : "th"} frame</option>`));
}
function stopStream(video) {
  const s = video.srcObject;
  if (s) s.getTracks().forEach(t => t.stop());
  video.srcObject = null;
}
function openCamera(video) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("This browser cannot open the camera (use Chrome or Edge on http://127.0.0.1:8000)."); return Promise.reject();
  }
  return navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false })
    .then(stream => new Promise(res => { video.srcObject = stream; video.onloadedmetadata = () => { video.play(); res(); }; }))
    .catch(e => { showError("Camera error: " + (e && e.message ? e.message : "permission denied or no camera found.")); throw e; });
}
function frameBlob(video) {
  const c = document.createElement("canvas");
  c.width = video.videoWidth; c.height = video.videoHeight;
  c.getContext("2d").drawImage(video, 0, 0);
  return new Promise(res => c.toBlob(res, "image/jpeg", 0.85));
}
function wireDrop($stage, $zone, $input) {            // click on the drop area opens the file dialog, dropping a file loads it
  $zone.on("click", () => $input.trigger("click"));
  $stage.on("dragover dragenter", e => { e.preventDefault(); $zone.addClass("drag"); });
  $stage.on("dragleave drop", e => { e.preventDefault(); $zone.removeClass("drag"); });
  $stage.on("drop", e => {
    const files = e.originalEvent.dataTransfer.files;
    if (files && files.length) { $input[0].files = files; $input.trigger("change"); }
  });
}

// ------------------------------------------------------------- start up
$(function () {
  $("#thr").on("input", function () { $("#thrVal").text((+this.value).toFixed(2)); });
  wireDrop($("#imgStage"), $("#imgHint"), $("#imgFile"));
  wireDrop($("#vidStage"), $("#vidHint"), $("#vidFile"));

  $.getJSON(API + "/config").done(c => {
    cfg = c;
    fillSkip($("#vidSkip")); fillSkip($("#camSkip"));
    c.models.forEach(m => $("#model").append($("<option>").val(m.id).text(m.id)));
    setStatus(true, "server online");
    selectModel();
  }).fail(xhr => { setStatus(false, "server offline"); apiError(xhr); });

  // stop cameras when leaving their tab
  $('button[data-bs-toggle="tab"]').on("hide.bs.tab", e => {
    const t = $(e.target).data("bs-target");
    if (t === "#tab-webcam") stopWebcam();
    if (t === "#tab-gallery") { stopStream($("#enCam")[0]); $("#enCam").addClass("d-none"); $("#enCapture").prop("disabled", true); }
    if (t === "#tab-video") $("#vid")[0].pause();
  });
});

// ------------------------------------------------------------- MODEL SWITCH
function selectModel() {
  const sel = cfg.models.find(x => x.id === model()), m = sel.info;
  $("#thr").val(sel.default_threshold).trigger("input");
  $("#modelInfo").html([m.arch || "custom CNN", `${m.emb_dim}-D embedding`, `${m.img_size}px input`, `crop ${m.crop ?? "none"}`, `val acc ${m.best_val_acc}`]
    .map(t => `<span class="chip">${esc(String(t))}</span>`).join(""));
  // results of the previous model must not stay on screen
  const img = $("#imgCanvas").data("img");
  if (img) $("#imgCanvas")[0].getContext("2d").drawImage(img, 0, 0);
  $("#imgStats, #camStats").empty();
  $("#imgList, #camList").html('<li class="empty">Nothing yet</li>');
  vidResults = []; drawFaces($("#vidOverlay")[0], []);
  $("#vidStats").html('<span class="text-muted">Process the video with this model.</span>');
  camFaces = []; camTimes = []; camMiss = 0;
  $("#galList").empty(); $("#galCount").text(0);
  loadGallery();
}
$("#model").on("change", selectModel);

// ------------------------------------------------------------- IMAGE
$("#imgFile").on("change", function () {
  const f = this.files[0]; if (!f) return;
  const img = new Image();
  img.onload = () => {
    const c = $("#imgCanvas")[0]; c.width = img.naturalWidth; c.height = img.naturalHeight;
    c.getContext("2d").drawImage(img, 0, 0);
    $("#imgCanvas").show(); $("#imgHint").hide(); $("#imgGo").prop("disabled", false);
    $("#imgStats").empty(); $("#imgList").html('<li class="empty">Press "Recognise faces"</li>');
    $("#imgCanvas").data("img", img);
  };
  img.onerror = () => showError("This file could not be read as an image.");
  img.src = URL.createObjectURL(f);
});
$("#imgGo").on("click", function () {
  const f = $("#imgFile")[0].files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  const used = model();
  const $b = $(this).prop("disabled", true).html('<span class="spinner-border spinner-border-sm me-2"></span>Working...');
  post("/recognize/image?" + qs(), fd).done(r => {
    if (used !== model()) return;
    const c = $("#imgCanvas")[0], ctx = c.getContext("2d");
    ctx.drawImage($("#imgCanvas").data("img"), 0, 0);                  // redraw the clean picture, then the boxes
    const tmp = document.createElement("canvas"); tmp.width = c.width; tmp.height = c.height;
    drawFaces(tmp, r.faces); ctx.drawImage(tmp, 0, 0);
    faceList($("#imgList"), r.faces);
    $("#imgStats").html(`<b>${r.faces.length}</b> face(s) found<br>${r.process_ms} ms, <b>${r.fps}</b> FPS (server)`);
  }).fail(apiError).always(() => $b.prop("disabled", false).html('<i class="bi bi-search"></i> Recognise faces'));
});

// ------------------------------------------------------------- VIDEO
let vidResults = [];
$("#vidFile").on("change", function () {
  const f = this.files[0]; if (!f) return;
  const v = $("#vid")[0];
  v.src = URL.createObjectURL(f);
  $("#vid").removeClass("d-none"); $("#vidHint").hide();
  $("#vidGo").prop("disabled", false); $("#vidStats").html('<span class="text-muted">Press "Process video".</span>'); vidResults = [];
  v.onloadedmetadata = () => { const o = $("#vidOverlay")[0]; o.width = v.videoWidth; o.height = v.videoHeight; };
  v.onerror = () => showError("The browser cannot play this video. Convert it to mp4 (H.264) and try again.");
});
$("#vidGo").on("click", function () {
  const f = $("#vidFile")[0].files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  const used = model();
  $(this).prop("disabled", true); $("#vidBusy").removeClass("d-none");
  post(`/recognize/video?frame_skip=${$("#vidSkip").val()}&` + qs(), fd).done(r => {
    if (used !== model()) return;
    vidResults = r.results;
    const o = $("#vidOverlay")[0]; o.width = r.width; o.height = r.height;
    $("#vidStats").html(`Video: <b>${r.total_frames}</b> frames at ${r.video_fps} fps<br>
      Processed <b>${r.processed_frames}</b> frames (every ${r.frame_skip}) in ${r.seconds} s<br>
      Processing speed: <b>${r.processing_fps} FPS</b><br><span class="text-muted">Press play: boxes follow the video.</span>`);
  }).fail(apiError).always(() => { $("#vidGo").prop("disabled", false); $("#vidBusy").addClass("d-none"); });
});
(function vidLoop() {                                         // draw the latest processed result at the current time
  const v = $("#vid")[0], o = $("#vidOverlay")[0];
  if (v && vidResults.length && o.width) {
    let cur = null;
    for (let i = 0; i < vidResults.length; i++) { if (vidResults[i].time <= v.currentTime) cur = vidResults[i]; else break; }
    drawFaces(o, cur ? cur.faces : []);
  }
  requestAnimationFrame(vidLoop);
})();

// ------------------------------------------------------------- WEBCAM
let camRunning = false, camSending = false, camFrames = 0, camFaces = [], camTimes = [], camMiss = 0;
function stopWebcam() {
  camRunning = false; stopStream($("#cam")[0]);
  $("#camStart").prop("disabled", false); $("#camStop").prop("disabled", true);
  $("#fpsBadge, #liveTag").addClass("d-none"); $("#camPlaceholder").show();
  drawFaces($("#camOverlay")[0], []);
}
$("#camStart").on("click", function () {
  const v = $("#cam")[0];
  openCamera(v).then(() => {
    const o = $("#camOverlay")[0]; o.width = v.videoWidth; o.height = v.videoHeight;
    camRunning = true; camFrames = 0; camFaces = []; camTimes = []; camMiss = 0;
    $("#camStart").prop("disabled", true); $("#camStop").prop("disabled", false);
    $("#camPlaceholder").hide(); $("#liveTag").removeClass("d-none"); $("#fpsBadge").removeClass("d-none").text("-- FPS");
    schedule();
  }).catch(() => {});
});
$("#camStop").on("click", stopWebcam);
function schedule() {
  const v = $("#cam")[0];
  if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(onCamFrame); else requestAnimationFrame(onCamFrame);
}
function onCamFrame() {
  if (!camRunning) return;
  const v = $("#cam")[0], skip = +$("#camSkip").val();
  camFrames++;
  drawFaces($("#camOverlay")[0], camFaces);                  // boxes stay visible on the skipped frames
  if (camFrames % skip === 0 && !camSending) sendCamFrame(v);
  schedule();
}
function sendCamFrame(v) {
  camSending = true;
  const used = model();
  frameBlob(v).then(blob => {
    const fd = new FormData(); fd.append("file", blob, "frame.jpg");
    return post("/recognize/frame?" + qs(), fd);
  }).then(r => {
    if (used !== model()) return;
    if (r.faces.length) { camFaces = r.faces; camMiss = 0; }        // keep the last boxes for 2 missed frames (Haar detector flickers)
    else if (++camMiss >= 3) { camFaces = []; }
    faceList($("#camList"), camFaces);
    const now = performance.now(); camTimes.push(now); camTimes = camTimes.filter(t => now - t < 2000);
    const fps = camTimes.length > 1 ? (camTimes.length - 1) * 1000 / (now - camTimes[0]) : 0;
    $("#fpsBadge").text(`${fps.toFixed(1)} FPS`);
    $("#camStats").html(`Recognition rate: <b>${fps.toFixed(1)}</b> FPS<br>Server: ${r.process_ms} ms per frame<br>Every ${$("#camSkip").val()}th camera frame is processed`);
  }).catch(xhr => { if (xhr && xhr.status !== undefined) { apiError(xhr); stopWebcam(); } })
    .finally(() => { camSending = false; });
}

// ------------------------------------------------------------- GALLERY
function loadGallery() {
  const used = model();
  $.getJSON(API + "/gallery?" + mq(used)).done(list => {
    if (used !== model()) return;
    $("#galCount").text(list.length); $("#galList").empty(); $("#galEmpty").toggle(!list.length);
    list.forEach(p => $("#galList").append(`<li class="face-card known">
      <div class="avatar">${esc(p.name.charAt(0).toUpperCase())}</div>
      <div><div class="face-name">${esc(p.name)}</div><div class="face-meta">${p.images} photo(s) enrolled</div></div>
      <button class="btn btn-sm btn-outline-danger del" data-name="${esc(p.name)}" title="Remove"><i class="bi bi-trash"></i></button></li>`));
  }).fail(apiError);
}
$("#galList").on("click", ".del", function () {
  const name = $(this).data("name");
  const used = model();
  if (!confirm(`Remove ${name} from the ${used} gallery?`)) return;
  $.ajax({ url: API + "/gallery/" + encodeURIComponent(name) + "?" + mq(used), method: "DELETE" })
    .done(() => { showOk(`${name} removed.`); loadGallery(); }).fail(apiError);
});
function enrol(name, files, $btn, labelHtml, used = model()) {
  const fd = new FormData(); fd.append("name", name);
  files.forEach(f => fd.append("files", f.blob || f, f.name || "photo.jpg"));
  $btn.prop("disabled", true).html('<span class="spinner-border spinner-border-sm me-2"></span>Working...');
  return post("/enroll?" + mq(used), fd).done(r => { showOk(`${r.name} enrolled in ${used} (${r.images_used} of ${r.images_received} photos had a usable face).`); loadGallery(); })
    .fail(apiError).always(() => $btn.prop("disabled", false).html(labelHtml));
}
$("#enUpload").on("click", function () {
  const name = $("#enName").val().trim(), files = Array.from($("#enFiles")[0].files);
  if (!name) return showError("Enter a name first.");
  if (!files.length) return showError("Choose at least one photo.");
  enrol(name, files, $(this), '<i class="bi bi-upload"></i> Enrol from photos').done(() => $("#enFiles").val(""));
});
$("#enCamStart").on("click", function () {
  const v = $("#enCam")[0]; $(v).removeClass("d-none");
  openCamera(v).then(() => $("#enCapture").prop("disabled", false)).catch(() => {});
});
$("#enCapture").on("click", async function () {
  const name = $("#enName").val().trim();
  if (!name) return showError("Enter a name first.");
  const v = $("#enCam")[0], files = [], used = model();
  $(this).prop("disabled", true).html('<span class="spinner-border spinner-border-sm me-2"></span>Capturing...');
  for (let i = 0; i < 5; i++) { files.push({ blob: await frameBlob(v), name: `cap${i}.jpg` }); await new Promise(r => setTimeout(r, 500)); }
  enrol(name, files, $(this), '<i class="bi bi-camera-fill"></i> Capture 5 and enrol', used);
});