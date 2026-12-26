"""Measures how wide the OpenCV face box is on LFW images, as a fraction of the 250 px image.
Run once from the repo root:  python -m backend.calibrate --root data/lfw_funneled
Then start the server with e.g.  set FACE_FRAC=0.45   (PowerShell: $env:FACE_FRAC=0.45)."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse, random
import numpy as np
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/lfw_funneled")
ap.add_argument("--n", type=int, default=300)
args = ap.parse_args()

det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
paths = [os.path.join(args.root, d, f) for d in os.listdir(args.root)
         if os.path.isdir(os.path.join(args.root, d)) for f in os.listdir(os.path.join(args.root, d))]
random.seed(0); random.shuffle(paths)
fr = []
for p in paths[:args.n * 2]:
    img = cv2.imread(p)
    boxes = det.detectMultiScale(cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), 1.1, 5, minSize=(50, 50))
    if len(boxes):
        b = max(boxes, key=lambda b: b[2] * b[3])
        fr.append(b[2] / img.shape[1])
    if len(fr) >= args.n:
        break
print(f"faces found: {len(fr)} | median box width / image width = {np.median(fr):.3f} (min {min(fr):.2f}, max {max(fr):.2f})")
print("Use this number as FACE_FRAC (default in the code: 0.44).")
