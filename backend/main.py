import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"      # Windows OpenMP workaround

import tempfile, time
from contextlib import asynccontextmanager
from typing import List

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.face_service import FaceService, FACE_FRAC

MODEL_DIR = os.environ.get("MODEL_DIR", "saved_model")
DEFAULT_THRESHOLD = float(os.environ.get("ID_THRESHOLD", 0.6))   # identification threshold (adjustable in the UI)
MAX_PROCESSED_FRAMES = 3000                                       # safety limit for one video

svc = None


@asynccontextmanager
async def lifespan(app):
    global svc
    svc = FaceService(MODEL_DIR)          # the model is loaded ONCE here, not per request
    print(f"model loaded from {MODEL_DIR} on {svc.device} | gallery: {len(svc.gallery)} people")
    yield


app = FastAPI(title="Face Recognition API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def decode_image(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "This file is not a readable image (use jpg or png).")
    return img


# ---------------------------------------------------------------- info
@app.get("/api/health")
def health():
    return {"status": "ok", "device": svc.device, "gallery_people": len(svc.gallery)}


@app.get("/api/config")
def config():
    return {"default_threshold": DEFAULT_THRESHOLD, "frame_skip_options": [2, 3, 4], "default_frame_skip": 3,
            "methods": ["centroid", "nearest"], "face_frac": FACE_FRAC,
            "model": {k: svc.cfg.get(k) for k in ("arch", "emb_dim", "img_size", "crop", "margin", "mining", "best_val_acc")}}


# ---------------------------------------------------------------- gallery
@app.get("/api/gallery")
def gallery():
    return svc.list_gallery()


@app.post("/api/enroll")
def enroll(name: str = Form(...), files: List[UploadFile] = File(...)):
    name = name.strip()
    if not name or len(name) > 40:
        raise HTTPException(400, "Enter a name (1 to 40 characters).")
    images = [decode_image(f.file.read()) for f in files]
    used = svc.enroll(name, images)
    if used == 0:
        raise HTTPException(422, "No face found in the uploaded image(s). Use a clear, front-facing photo.")
    return {"name": name, "images_received": len(images), "images_used": used, "people_in_gallery": len(svc.gallery)}


@app.delete("/api/gallery/{name}")
def delete_person(name: str):
    if not svc.delete(name):
        raise HTTPException(404, f"{name} is not in the gallery.")
    return {"deleted": name}


# ---------------------------------------------------------------- recognition
@app.post("/api/recognize/image")
def recognize_image(file: UploadFile = File(...), threshold: float = Query(DEFAULT_THRESHOLD),
                    method: str = Query("centroid")):
    img = decode_image(file.file.read())
    t0 = time.perf_counter()
    faces = svc.recognize(img, threshold, method)
    ms = (time.perf_counter() - t0) * 1000
    return {"width": img.shape[1], "height": img.shape[0], "faces": faces,
            "process_ms": round(ms, 1), "fps": round(1000 / ms, 1) if ms > 0 else None}


@app.post("/api/recognize/frame")
def recognize_frame(file: UploadFile = File(...), threshold: float = Query(DEFAULT_THRESHOLD),
                    method: str = Query("centroid")):
    """One webcam frame (JPEG). The browser decides which frames to send (frame skipping)."""
    return recognize_image(file, threshold, method)


@app.post("/api/recognize/video")
def recognize_video(file: UploadFile = File(...), frame_skip: int = Query(3, ge=1, le=10),
                    threshold: float = Query(DEFAULT_THRESHOLD), method: str = Query("centroid")):
    """Processes every `frame_skip`-th frame (2, 3 or 4 in the UI). The browser draws the boxes on the video."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(file.file.read())
        path = tmp.name
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise HTTPException(400, "This video cannot be opened (try mp4 / H.264).")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        results, idx, t0 = [], 0, time.perf_counter()
        while True:
            if not cap.grab():                               # skipped frames are only grabbed, not decoded
                break
            if idx % frame_skip == 0:
                ok, frame = cap.retrieve()
                if ok:
                    results.append({"frame": idx, "time": round(idx / fps, 3),
                                    "faces": svc.recognize(frame, threshold, method)})
                if len(results) >= MAX_PROCESSED_FRAMES:
                    break
            idx += 1
        elapsed = time.perf_counter() - t0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return {"width": w, "height": h, "video_fps": round(fps, 2), "total_frames": total or idx,
                "frame_skip": frame_skip, "processed_frames": len(results), "seconds": round(elapsed, 2),
                "processing_fps": round(len(results) / elapsed, 1) if elapsed > 0 else None,
                "results": results}
    finally:
        cap.release()
        os.remove(path)


# ---------------------------------------------------------------- frontend (same server, same port)
if os.path.isdir("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
