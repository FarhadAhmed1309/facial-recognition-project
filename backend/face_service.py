"""Face detection (OpenCV Haar, crop only) + our own embedding network + gallery matching."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"      # Windows OpenMP workaround

import json, threading
import numpy as np
import cv2
import torch
from PIL import Image
from torchvision import transforms

from src.model import EmbeddingNet
from src.model_pretrained import PretrainedEmbeddingNet

# On LFW (250x250) the face found by the Haar detector is about this fraction of the image width.
# Run `python -m backend.calibrate` to measure it on your own copy of LFW.
FACE_FRAC = float(os.environ.get("FACE_FRAC", 0.44))
DETECT_MAX_SIDE = 640                              # frames are shrunk to this before detection (speed)


class FaceService:
    def __init__(self, model_dir="saved_model", gallery_path="backend/gallery.json"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cfg = json.load(open(os.path.join(model_dir, "config.json")))
        if self.cfg.get("arch", "custom") == "custom":              # network trained from scratch (original model)
            self.model = EmbeddingNet(self.cfg["emb_dim"])
        else:                                                       # pretrained backbone + 128-D layer
            self.model = PretrainedEmbeddingNet(self.cfg["arch"], self.cfg["emb_dim"], pretrained=False)
        self.model.load_state_dict(torch.load(os.path.join(model_dir, "model.pt"), map_location=self.device))
        self.model.to(self.device).eval()

        steps = []
        if self.cfg.get("crop"):
            steps.append(transforms.CenterCrop(self.cfg["crop"]))
        steps += [transforms.Resize((self.cfg["img_size"], self.cfg["img_size"])),
                  transforms.ToTensor(),
                  transforms.Normalize(self.cfg["mean"], self.cfg["std"])]
        self.tf = transforms.Compose(steps)

        # two Haar cascades: alt2 is more accurate, default catches some faces alt2 misses
        self.detectors = [cv2.CascadeClassifier(cv2.data.haarcascades + n)
                          for n in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml")]
        assert all(not d.empty() for d in self.detectors), "could not load the Haar cascades"
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self.lock = threading.Lock()
        self.gallery_path = gallery_path
        self.gallery = {}                          # name -> (k, emb_dim) array
        self._load_gallery()

    # ---------- gallery ----------
    def _load_gallery(self):
        if os.path.exists(self.gallery_path):
            data = json.load(open(self.gallery_path))
            self.gallery = {n: np.array(v, dtype=np.float32) for n, v in data.items()}

    def _save_gallery(self):
        os.makedirs(os.path.dirname(self.gallery_path) or ".", exist_ok=True)
        json.dump({n: v.tolist() for n, v in self.gallery.items()}, open(self.gallery_path, "w"))

    def list_gallery(self):
        return [{"name": n, "images": int(len(v))} for n, v in sorted(self.gallery.items())]

    def delete(self, name):
        with self.lock:
            if name not in self.gallery:
                return False
            del self.gallery[name]
            self._save_gallery()
            return True

    # ---------- detection and embedding ----------
    @staticmethod
    def _iou(a, b):
        ax, ay, aw, ah = a; bx, by, bw, bh = b
        iw = max(0, min(ax + aw, bx + bw) - max(ax, bx)); ih = max(0, min(ay + ah, by + bh) - max(ay, by))
        inter = iw * ih
        return inter / float(aw * ah + bw * bh - inter + 1e-9)

    def _find(self, gray):
        """Union of both cascades (so a second person is not missed); overlapping boxes are merged."""
        found = []
        for det in self.detectors:
            for b in det.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(40, 40)):
                found.append(tuple(int(v) for v in b))
        found.sort(key=lambda b: -b[2] * b[3])                  # biggest first, keep it, drop its duplicates
        keep = []
        for b in found:
            if all(self._iou(b, k) < 0.3 for k in keep):
                keep.append(b)
        return keep

    def detect(self, bgr):
        """Returns boxes (x, y, w, h) in the ORIGINAL image coordinates.
        Tries two cascades; if nothing is found it also tries the picture tilted by +-20 degrees."""
        h, w = bgr.shape[:2]
        scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
        small = cv2.resize(bgr, None, fx=scale, fy=scale) if scale < 1 else bgr
        gray = self.clahe.apply(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        boxes = self._find(gray)
        if not boxes:
            sh, sw = gray.shape
            for angle in (-20, 20):
                M = cv2.getRotationMatrix2D((sw / 2, sh / 2), angle, 1.0)
                rot = cv2.warpAffine(gray, M, (sw, sh))
                found = self._find(rot)
                if found:
                    inv = cv2.invertAffineTransform(M)
                    boxes = []
                    for (x, y, bw, bh) in found:
                        cx, cy = inv @ np.array([x + bw / 2.0, y + bh / 2.0, 1.0])
                        boxes.append((int(cx - bw / 2), int(cy - bh / 2), bw, bh))
                    break
        return [tuple(int(round(v / scale)) for v in b) for b in boxes]

    def crop_face(self, bgr, box):
        """Cut a square around the face that looks like a whole LFW picture (face + surroundings), 250x250."""
        x, y, w, h = box
        side = max(8, int(round(w / FACE_FRAC)))
        centre = (x + w / 2.0, y + h / 2.0)
        patch = cv2.getRectSubPix(bgr, (side, side), centre)       # replicates the border if it leaves the image
        patch = cv2.resize(patch, (250, 250), interpolation=cv2.INTER_AREA)
        return Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))

    @torch.no_grad()
    def embed(self, pil_images):
        x = torch.stack([self.tf(im) for im in pil_images]).to(self.device)
        return self.model(x).cpu().numpy()

    # ---------- matching ----------
    def identify(self, emb, threshold, method="centroid"):
        """Returns (name or 'Unknown', distance to the best person)."""
        if not self.gallery:
            return "Unknown", None
        best_name, best_d = None, 1e9
        for name, embs in self.gallery.items():
            if method == "nearest":
                d = float(np.linalg.norm(embs - emb, axis=1).min())
            else:                                                 # centroid (same definition as in evaluate.py)
                d = float(np.linalg.norm(embs.mean(0) - emb))
            if d < best_d:
                best_name, best_d = name, d
        return (best_name if best_d <= threshold else "Unknown"), round(best_d, 3)

    def recognize(self, bgr, threshold, method="centroid"):
        with self.lock:
            boxes = self.detect(bgr)
            if not boxes:
                return []
            embs = self.embed([self.crop_face(bgr, b) for b in boxes])
            faces = []
            for b, e in zip(boxes, embs):
                name, d = self.identify(e, threshold, method)
                faces.append({"box": list(b), "name": name, "distance": d, "known": name != "Unknown"})
            return faces

    def enroll(self, name, bgr_images):
        """Uses the largest face of every image. Returns how many images were used."""
        embs = []
        with self.lock:
            for bgr in bgr_images:
                boxes = self.detect(bgr)
                if not boxes:
                    continue
                biggest = max(boxes, key=lambda b: b[2] * b[3])
                embs.append(self.embed([self.crop_face(bgr, biggest)])[0])
            if not embs:
                return 0
            embs = np.stack(embs).astype(np.float32)
            self.gallery[name] = np.concatenate([self.gallery[name], embs]) if name in self.gallery else embs
            self._save_gallery()
        return len(embs)
