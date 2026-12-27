# End-to-End Facial Recognition System on LFW

Semester project for **ANN & Deep Learning (Lab)**, Institute of Space Technology, Islamabad.
Individual project by **Farhad Ahmed** (roll no. 240901046). Instructor: Usman Khan.

A face-recognition system built from scratch with PyTorch: a Siamese embedding network trained with triplet loss on the
LFW dataset, a separate testing script (verification and identification), a FastAPI backend, and a web frontend that
recognises faces in images, videos and a live webcam stream.

> The embedding network is my own (no pretrained face-recognition models or weights). OpenCV is used **only** to detect
> and crop faces.

---

## Contents
1. [Project structure](#project-structure)
2. [Setup](#setup)
3. [Part A: data exploration and triplet mining](#part-a-data-exploration-and-triplet-mining)
4. [Part B: model and training](#part-b-model-and-training)
5. [Part C: testing (verification and identification)](#part-c-testing-verification-and-identification)
6. [Part D: backend (FastAPI)](#part-d-backend-fastapi)
7. [Part E: frontend](#part-e-frontend)
8. [Part F: running the whole system](#part-f-running-the-whole-system)
9. [Limitations and future work](#limitations-and-future-work)

---

## Project structure
```
facial-recognition-project/
├── backend/
│   ├── main.py             FastAPI app (endpoints, also serves the frontend)
│   ├── face_service.py     face detection + crop, embedding, gallery matching
│   ├── calibrate.py        measures the detector box size on LFW (FACE_FRAC)
│   └── eval_pipeline.py    accuracy of the app pipeline (detector + crop + model) on the test split
├── frontend/
│   ├── index.html          page (Bootstrap, jQuery)
│   ├── app.js              image / video / webcam / enrolment logic
│   └── style.css
├── src/
│   ├── dataset.py          TripletDataset, FaceDataset, PK batch sampler, transforms
│   ├── mining.py           triplet loss and easy / semi-hard / hard mining
│   ├── model.py            EmbeddingNet (own CNN, 128-D L2-normalised embedding)
│   ├── train.py            training script
│   └── evaluate.py         separate testing script (verification + identification)
├── notebooks/              01_eda, 02_triplets_mining, 03_training, 04_evaluation
├── configs/splits.json     identity-based train / val / test / unknown split (seed 42)
├── saved_model/            final model (model.pt, config.json, history.json, training curves)
├── saved_model_v1/         first model (trained on whole images), kept for comparison
├── results/                evaluation results of the final model
├── results_v1/             evaluation results of the first model
├── requirements.txt
└── README.md
```
The dataset is **not** part of the repository (`data/` is git-ignored).

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```
Download LFW (funneled, 250x250) from https://ndownloader.figshare.com/files/5976015 (`lfw-funneled.tgz`,
243,346,528 bytes) and extract it so that the folders are in `data/lfw_funneled/<Person_Name>/*.jpg`.

Note: `opencv-python` must be a 4.x version (`<5`); the Haar cascade detector is not available in OpenCV 5.

---

## Part A: data exploration and triplet mining
*Notebooks: `01_eda.ipynb`, `02_triplets_mining.ipynb`. Code: `src/dataset.py`, `src/mining.py`.*

**Data exploration.** LFW (funneled) has 13,233 images of 5,749 people (250x250 RGB). The distribution is very
unbalanced: most people have a single image, a few (e.g. politicians) have hundreds.

**Split.** The split is by **identity**, never by image, so test people are never seen in training:
people with at least 2 images are split 70 / 15 / 15 into train / validation / test (seed 42,
`configs/splits.json`). People with a single image form an `unknown` list that is used only for open-set testing.
Train: 6,375 images, validation: 1,322 images, test: 252 identities / 1,467 images.

**Triplet dataset.** `TripletDataset` returns (anchor, positive, negative): anchor and positive are two different
images of the same person, the negative is an image of another person.

**Mining.** With distance `d` (squared L2 between normalised embeddings) and margin `m`:
- **Easy:** `d(a,n) > d(a,p) + m` (loss is already 0, nothing to learn)
- **Semi-hard:** `d(a,p) < d(a,n) < d(a,p) + m` (inside the margin, most useful)
- **Hard:** `d(a,n) < d(a,p)` (negative closer than the positive, can be unstable)

Mining is **online**: batches contain P people x K images (PK sampling), all anchor-positive pairs of the batch are
used, and the negative is chosen by the chosen strategy. Easy triplets give zero loss by definition, so training
uses **semi-hard** mining. TODO: add the numbers from `02_triplets_mining.ipynb` (number of usable triplets and loss per strategy).

## Part B: model and training
*Notebook: `03_training.ipynb`. Code: `src/model.py`, `src/train.py`.*

**Network (`EmbeddingNet`).** 4 blocks of (Conv-BN-ReLU x2, MaxPool) with 32 / 64 / 128 / 256 channels, global average
pooling, a linear layer to a **128-D embedding**, then L2 normalisation. About 1.2 M parameters, trained from scratch.

**Loss.** Triplet loss `max(d(a,p) - d(a,n) + margin, 0)` with squared Euclidean distance. Optimiser: Adam
(lr 1e-3, halved every 10 epochs). Augmentation: horizontal flip and colour jitter.
Model selection: the epoch with the best **verification accuracy on the validation identities** (4,000 fixed pairs).

**Experiments (15 epochs, validation accuracy):**

| Margin | 0.2 | 0.3 | 0.5 |
|---|---|---|---|
| Val acc | 0.810 | 0.785 | 0.801 |

| Embedding size | 64 | 128 | 256 |
|---|---|---|---|
| Val acc | 0.762 | 0.803 | 0.786 |

Running the same configuration twice (margin 0.3, embedding 128) gave 0.785 and 0.803, so differences of about
2 points are within run-to-run noise. 128 dimensions is a good trade-off.

**Two final models:**

| Model | Input | Margin | Batch | Val acc | Threshold |
|---|---|---|---|---|---|
| v1 (`saved_model_v1/`) | whole 250x250 image, resized to 112 | 0.3 | 16x4 | 0.861 | 1.11 |
| **final** (`saved_model/`) | **centre crop 140 px**, resized to 112 | 0.2 | 32x4 | **0.895** | 1.12 |

v1 learned from the whole picture (face, clothes, background). The final model sees only the central 140x140 pixels,
which is much closer to a face crop and to what the face detector gives in the web application. Margin 0.2 and the
larger batch follow the FaceNet paper (Schroff et al., 2015).

```bash
python -m src.train --root data/lfw_funneled --out saved_model --crop 140 --margin 0.2 --P 32 --K 4 --epochs 40 --iters 200 --mining semi-hard
```

## Part C: testing (verification and identification)
*Notebook: `04_evaluation.ipynb`. Code: `src/evaluate.py` (separate script, no training code).*
The script loads `model.pt` and `config.json` and tests on **unseen test identities**.

```bash
python -m src.evaluate --root data/lfw_funneled --split val --out results_val        # choose the identification threshold
python -m src.evaluate --root data/lfw_funneled --split test --id_threshold 0.66 --method centroid --out results
```

**Verification (are these two images the same person?)** 6,000 test pairs, threshold chosen on validation:

| Model | Accuracy | AUC |
|---|---|---|
| v1 (whole image) | 0.861 | 0.932 |
| **final (crop)** | **0.892** | **0.959** |

The threshold found on the test set (1.11) is almost the same as the one chosen on validation (1.12), so the
threshold generalises. Outputs: `results/roc.png`, `distance_hist.png`, `embeddings_2d.png` (PCA and t-SNE).

**Identification (who is this, or Unknown?).** A gallery of up to 3 images per test person (252 people, 478 images),
989 known queries and 1,000 queries of people who are not in the gallery. Two matchers: nearest neighbour and class
centroid. A face is labelled **Unknown** if the best distance is above the identification threshold.
This threshold must be **lower** than the verification threshold (the minimum is taken over the whole gallery), so it
is chosen on the validation identities (0.66) and applied unchanged to the test set.

| Test, centroid matcher | Known correct | Known wrongly "Unknown" | Known misidentified | Unknown rejected |
|---|---|---|---|---|
| v1, threshold 0.54 | 12.8 % | 83.1 % | 4.0 % | 94.4 % |
| **final, threshold 0.66** | **30.4 %** | 63.0 % | 6.6 % | 90.5 % |

On validation, without any rejection (closed set) the final model identifies 55 % (nearest) and 59 % (centroid)
of the people correctly, against 31 % and 35 % for v1.

**Observations.**
- Verification is good (89 % accuracy, AUC 0.96). The centre-crop model improved every metric over the model trained
  on whole images, because it no longer relies on clothes and background.
- Open-set identification is much harder: to reject strangers the threshold has to be strict, and then many known
  people are rejected as well (security versus convenience trade-off). A small network trained from scratch on about
  6,000 images cannot separate 252 identities and 1,000 strangers perfectly.
- Wrong predictions come mostly from strong pose changes, glasses, heavy shadows, and people with very few images.

## Part D: backend (FastAPI)
*Code: `backend/main.py`, `backend/face_service.py`.*

The model is loaded **once** at start-up. Faces are detected with OpenCV (two Haar cascades, merged), cropped to look
like an LFW picture (scale `FACE_FRAC`, measured with `backend/calibrate.py`), and embedded by our own network.
The matcher uses the gallery of enrolled people (stored in `backend/gallery.json`) with the class centroid and an
adjustable threshold. All faces in a frame are recognised.

| Endpoint | Purpose |
|---|---|
| `POST /api/recognize/image` | boxes, names and distances for one image, plus processing time and FPS |
| `POST /api/recognize/video` | processes every N-th frame of an uploaded video (`frame_skip`, 2 to 4 in the UI) |
| `POST /api/recognize/frame` | one webcam frame (the browser sends every N-th frame) |
| `POST /api/enroll` | add a person (name + one or more photos) to the gallery |
| `GET /api/gallery`, `DELETE /api/gallery/{name}` | list or remove enrolled people |
| `GET /api/config`, `GET /api/health` | settings and status |

Errors (unreadable image, no face found, unreadable video) return clear messages. Interactive API docs: `/docs`.

## Part E: frontend
*Code: `frontend/` (HTML, JavaScript, jQuery, Bootstrap, custom CSS).*

Four tabs: **Image** (upload, boxes and names on a canvas), **Video** (upload, choose frame skip, boxes follow the
video during playback, processing FPS shown), **Webcam** (live recognition, frame-skip setting, FPS counter) and
**Gallery / Enrol** (enrol from photos or by capturing 5 webcam photos, delete people). A slider controls the
identification threshold and a selector chooses the matcher. Errors are shown as alerts.

## Part F: running the whole system
```bash
pip install -r requirements.txt
python -m backend.calibrate --root data/lfw_funneled       # optional: measure FACE_FRAC
uvicorn backend.main:app --reload
```
Open **http://127.0.0.1:8000** (frontend and API run on the same server). The webcam needs a secure origin, which
`127.0.0.1` / `localhost` is. Optional settings (environment variables): `MODEL_DIR`, `ID_THRESHOLD`, `FACE_FRAC`.

Check the accuracy of the application pipeline (detector + crop + model) on the test split:
```bash
python -m backend.eval_pipeline --root data/lfw_funneled
```
TODO: add the output here (detection rate and verification accuracy with the app pipeline) and the result of a small
live test with a few enrolled people.

## Limitations and future work
- The Haar cascade detector is weak on tilted, partly hidden or poorly lit faces; a stronger detector would help.
- The network is small and trained on a few thousand images; larger data, a deeper network or more training would
  improve open-set identification.
- The identification threshold depends on the lighting and camera; the slider in the UI lets the user adjust it.
- Training used only LFW, so faces very different from LFW (age, ethnicity, image quality) may be recognised less well.

## References
- F. Schroff, D. Kalenichenko, J. Philbin. *FaceNet: A Unified Embedding for Face Recognition and Clustering.* CVPR 2015.
- G. B. Huang et al. *Labeled Faces in the Wild.* UMass Amherst TR 07-49, 2007.

### Second model: ImageNet-pretrained ResNet18 (transfer learning)
Same pipeline and data split, but the network is an ImageNet-pretrained ResNet18 whose classification layer is
replaced by a new 128-neuron embedding layer (`src/model_pretrained.py`, `train_pretrained.py`,
`evaluate_pretrained.py`, notebook `05_pretrained.ipynb`). The from-scratch network is unchanged and is the baseline.
Fine-tuned for 15 epochs (learning rate 1e-3 for the new layer, 1e-4 for the backbone, cosine schedule).

| Test, 252 unseen identities | Custom CNN | ResNet18 pretrained |
|---|---|---|
| Verification accuracy | 0.892 | 0.905 |
| AUC | 0.959 | 0.965 |
| Identification: known correct / unknown rejected | 30.4 % / 90.5 % | 28.3 % / 89.9 % |
| Model size | 5 MB | 45 MB |

The pretrained backbone improves verification slightly, but open-set identification is not better (the differences
are within run-to-run noise). The limiting factor is the small amount of data per identity, not the capacity of the network.
The application uses the [custom / pretrained] model (`MODEL_DIR`).