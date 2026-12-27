const API = "/api";                       // same server (FastAPI also serves this page)
let cfg = null;

// ------------------------------------------------------------- helpers
function esc(s) { return $("<div>").text(s).html(); }

function showError(msg) {
  $("#alerts").append(`<div class="alert alert-danger alert-dismissible fade show" role="alert">${esc(msg)}
    <button type="button" class="btn-close" data-bs-dismiss="alert"></button></div>`);
}
function showOk(msg) {
  const el = $(`<div class="alert alert-success alert-dismissible fade show" role="alert">${esc(msg)}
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
function qs() { return `threshold=${$("#thr").val()}&method=${$("#method").val()}`; }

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
  if (!faces.length) { $ul.append('<li class="list-group-item text-muted">No face detected.</li>'); return; }
  faces.forEach(f => $ul.append(`<li class="list-group-item face-item d-flex justify-content-between">
    <span>${f.known ? "✅" : "❓"} <b>${esc(f.name)}</b></span><span class="dist">distance ${f.distance ?? "-"}</span></li>`));
}
function fillSkip($sel) {
  $sel.empty();
  (cfg.frame_skip_options).forEach(n => $sel.append(`<option value="${n}" ${n === cfg.default_frame_skip ? "selected" : ""}>every ${n}${n === 2 ? "nd" : n === 3 ? "rd" : "th"} frame</option>`));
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

// ------------------------------------------------------------- start up
$(function () {
  $("#thr").on("input", function () { $("#thrVal").text((+this.value).toFixed(2)); });

  $.getJSON(API + "/config").done(c => {
    cfg = c;
    $("#thr").val(c.default_threshold).trigger("input");
    fillSkip($("#vidSkip")); fillSkip($("#camSkip"));
    const m = c.model;
    $("#modelInfo").text(`Model: ${m.emb_dim}-D embedding, ${m.img_size}px, crop ${m.crop ?? "none"}, val acc ${m.best_val_acc}`);
    $("#status").removeClass("text-bg-secondary").addClass("text-bg-success").text("server online");
    loadGallery();
  }).fail(xhr => {
    $("#status").removeClass("text-bg-secondary").addClass("text-bg-danger").text("server offline");
    apiError(xhr);
  });

  // stop cameras when leaving their tab
  $('button[data-bs-toggle="pill"]').on("hide.bs.tab", e => {
    const t = $(e.target).data("bs-target");
    if (t === "#tab-webcam") stopWebcam();
    if (t === "#tab-gallery") { stopStream($("#enCam")[0]); $("#enCam").addClass("d-none"); $("#enCapture").prop("disabled", true); }
    if (t === "#tab-video") $("#vid")[0].pause();
  });
});

// ------------------------------------------------------------- IMAGE
$("#imgFile").on("change", function () {
  const f = this.files[0]; if (!f) return;
  const img = new Image();
  img.onload = () => {
    const c = $("#imgCanvas")[0]; c.width = img.naturalWidth; c.height = img.naturalHeight;
    c.getContext("2d").drawImage(img, 0, 0);
    $("#imgCanvas").show(); $("#imgHint").hide(); $("#imgGo").prop("disabled", false);
    $("#imgStats").empty(); $("#imgList").empty();
    $("#imgCanvas").data("img", img);
  };
  img.onerror = () => showError("This file could not be read as an image.");
  img.src = URL.createObjectURL(f);
});
$("#imgGo").on("click", function () {
  const f = $("#imgFile")[0].files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  const $b = $(this).prop("disabled", true).text("Working...");
  post("/recognize/image?" + qs(), fd).done(r => {
    const c = $("#imgCanvas")[0];
    c.getContext("2d").drawImage($("#imgCanvas").data("img"), 0, 0);     // redraw clean image, then boxes
    const ctxImg = c.getContext("2d").getImageData(0, 0, c.width, c.height);
    drawFacesOver(c, ctxImg, r.faces);
    faceList($("#imgList"), r.faces);
    $("#imgStats").html(`<b>${r.faces.length}</b> face(s) | ${r.process_ms} ms | <b>${r.fps}</b> FPS (server)`);
  }).fail(apiError).always(() => $b.prop("disabled", false).text("Recognise faces"));
});
function drawFacesOver(canvas, baseImageData, faces) {   // keep the picture, draw boxes on top
  const tmp = document.createElement("canvas"); tmp.width = canvas.width; tmp.height = canvas.height;
  drawFaces(tmp, faces);
  canvas.getContext("2d").putImageData(baseImageData, 0, 0);
  canvas.getContext("2d").drawImage(tmp, 0, 0);
}

// ------------------------------------------------------------- VIDEO
let vidResults = [];
$("#vidFile").on("change", function () {
  const f = this.files[0]; if (!f) return;
  const v = $("#vid")[0];
  v.src = URL.createObjectURL(f);
  $("#vid").removeClass("d-none"); $("#vidHint").hide();
  $("#vidGo").prop("disabled", false); $("#vidStats").empty(); vidResults = [];
  v.onloadedmetadata = () => { const o = $("#vidOverlay")[0]; o.width = v.videoWidth; o.height = v.videoHeight; };
  v.onerror = () => showError("The browser cannot play this video. Convert it to mp4 (H.264) and try again.");
});
$("#vidGo").on("click", function () {
  const f = $("#vidFile")[0].files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  $(this).prop("disabled", true); $("#vidBusy").removeClass("d-none");
  post(`/recognize/video?frame_skip=${$("#vidSkip").val()}&` + qs(), fd).done(r => {
    vidResults = r.results;
    const o = $("#vidOverlay")[0]; o.width = r.width; o.height = r.height;
    $("#vidStats").html(`Video: ${r.total_frames} frames at ${r.video_fps} fps<br>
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
  $("#fpsBadge").addClass("d-none"); drawFaces($("#camOverlay")[0], []);
}
$("#camStart").on("click", function () {
  const v = $("#cam")[0];
  openCamera(v).then(() => {
    const o = $("#camOverlay")[0]; o.width = v.videoWidth; o.height = v.videoHeight;
    camRunning = true; camFrames = 0; camFaces = []; camTimes = []; camMiss = 0;
    $("#camStart").prop("disabled", true); $("#camStop").prop("disabled", false); $("#fpsBadge").removeClass("d-none").text("-- FPS");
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
  frameBlob(v).then(blob => {
    const fd = new FormData(); fd.append("file", blob, "frame.jpg");
    return post("/recognize/frame?" + qs(), fd);
  }).then(r => {
    if (r.faces.length) { camFaces = r.faces; camMiss = 0; }        // keep the last boxes for 2 missed frames (Haar detector flickers)
    else if (++camMiss >= 3) { camFaces = []; }
    faceList($("#camList"), camFaces);
    const now = performance.now(); camTimes.push(now); camTimes = camTimes.filter(t => now - t < 2000);
    const fps = camTimes.length > 1 ? (camTimes.length - 1) * 1000 / (now - camTimes[0]) : 0;
    $("#fpsBadge").text(`${fps.toFixed(1)} FPS`);
    $("#camStats").html(`Recognition rate: <b>${fps.toFixed(1)}</b> FPS | server: ${r.process_ms} ms per frame<br>
      Processing every ${$("#camSkip").val()}th frame of the camera stream`);
  }).catch(xhr => { if (xhr && xhr.status !== undefined) { apiError(xhr); stopWebcam(); } })
    .finally(() => { camSending = false; });
}

// ------------------------------------------------------------- GALLERY
function loadGallery() {
  $.getJSON(API + "/gallery").done(list => {
    $("#galCount").text(list.length); $("#galList").empty(); $("#galEmpty").toggle(!list.length);
    list.forEach(p => $("#galList").append(`<li class="list-group-item d-flex justify-content-between align-items-center">
      <span><b>${esc(p.name)}</b> <span class="text-muted small">${p.images} photo(s)</span></span>
      <button class="btn btn-sm btn-outline-danger del" data-name="${esc(p.name)}">Delete</button></li>`));
  }).fail(apiError);
}
$("#galList").on("click", ".del", function () {
  const name = $(this).data("name");
  if (!confirm(`Remove ${name} from the gallery?`)) return;
  $.ajax({ url: API + "/gallery/" + encodeURIComponent(name), method: "DELETE" })
    .done(() => { showOk(`${name} removed.`); loadGallery(); }).fail(apiError);
});
function enrol(name, files, $btn, label) {
  const fd = new FormData(); fd.append("name", name);
  files.forEach(f => fd.append("files", f.blob || f, f.name || "photo.jpg"));
  $btn.prop("disabled", true).text("Working...");
  return post("/enroll", fd).done(r => { showOk(`${r.name} enrolled (${r.images_used} of ${r.images_received} photos had a usable face).`); loadGallery(); })
    .fail(apiError).always(() => $btn.prop("disabled", false).text(label));
}
$("#enUpload").on("click", function () {
  const name = $("#enName").val().trim(), files = Array.from($("#enFiles")[0].files);
  if (!name) return showError("Enter a name first.");
  if (!files.length) return showError("Choose at least one photo.");
  enrol(name, files, $(this), "Enrol from photos").done(() => $("#enFiles").val(""));
});
$("#enCamStart").on("click", function () {
  const v = $("#enCam")[0]; $(v).removeClass("d-none");
  openCamera(v).then(() => $("#enCapture").prop("disabled", false)).catch(() => {});
});
$("#enCapture").on("click", async function () {
  const name = $("#enName").val().trim();
  if (!name) return showError("Enter a name first.");
  const v = $("#enCam")[0], files = [];
  $(this).prop("disabled", true).text("Capturing...");
  for (let i = 0; i < 5; i++) { files.push({ blob: await frameBlob(v), name: `cap${i}.jpg` }); await new Promise(r => setTimeout(r, 500)); }
  enrol(name, files, $(this), "Capture 5 photos and enrol");
});