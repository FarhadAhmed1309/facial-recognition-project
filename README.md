# facial-recognition-project
End-to-end face recognition on LFW using Siamese network + triplet loss (PyTorch, FastAPI)
## Part A: Data Exploration and Triplet Preparation

### Dataset
- **LFW (Labeled Faces in the Wild), funneled version** (`lfw-funneled.tgz`, ~243 MB, aligned face images).
- The dataset is **not** stored in this repository. Download and extract it into `data/`:
  ```bash
  curl -L "https://ndownloader.figshare.com/files/5976015" -o data/lfw-funneled.tgz
  tar -xzf data/lfw-funneled.tgz -C data
  ```
  (Mirror: http://vis-www.cs.umass.edu/lfw/lfw-funneled.tgz. Expected SHA256 of the archive: `b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a`.)
- After extraction the images are in `data/lfw_funneled/<Person_Name>/<Person_Name>_0001.jpg`.

### A1. Data exploration
Notebook: `notebooks/01_eda.ipynb`

Key findings:
- <5749> identities and <13233> images in total, all <250x250> RGB.
- The data is heavily imbalanced: <N> people have only 1 image, <N> have 2 or more, and the most frequent person (<name>) has <N> images.
- People with a single image cannot form an anchor-positive pair, so they cannot be used for triplet training.

Plots (images per person histogram, top-20 people, sample grid) are in the notebook.

### A2. Train / validation / test split
- The split is done **by identity**, not by image, so test people are never seen during training.
- Only people with at least 2 images are used for train/val/test (needed for anchor and positive). The people with 1 image are kept separately as `unknown` identities for open-set testing later.
- Split ratio: 70% train / 15% validation / 15% test of the eligible identities, random seed 42.

| Split | Identities |
|---|---|
| train | <N> |
| val | <N> |
| test | <N> |
| unknown (1 image) | <N> |

The split is stored in `configs/splits.json`, and the code asserts that train, val and test have no common identity.

### A3. Triplet Dataset and DataLoader
Code: `src/dataset.py`
- `TripletDataset` returns `(anchor, positive, negative, label_a, label_n)`. Every image is used once as an anchor, the positive is another image of the same person, and the negative is an image of a different person.
- `FaceDataset` + `PKBatchSampler` build batches of **P people x K images** (used for online mining, P=16, K=4).
- Preprocessing: resize to 112x112, normalize with mean 0.5 / std 0.5. Training augmentation: random horizontal flip and light brightness/contrast jitter.

### A4. Triplet mining: easy vs semi-hard vs hard
Code: `src/mining.py`, notebook: `notebooks/02_triplets_mining.ipynb`

Let `d(a,p)` be the anchor-positive distance and `d(a,n)` the anchor-negative distance. The triplet loss is `max(d(a,p) - d(a,n) + margin, 0)` (squared Euclidean distance on L2-normalised embeddings, margin = 0.3).

| Type | Condition | Meaning |
|---|---|---|
| Easy | `d(a,n) > d(a,p) + margin` | loss is 0, no learning signal |
| Semi-hard | `d(a,p) < d(a,n) < d(a,p) + margin` | loss > 0, stable learning |
| Hard | `d(a,n) < d(a,p)` | negative closer than positive, hardest, can be unstable |

Mining is **online**: for every batch, all embeddings are computed together, the pairwise distance matrix is built, and for each (anchor, positive) pair a negative is selected according to the strategy.

**Comparison** (8 epochs x 100 iterations per strategy, same model and margin):

![Mining comparison](results/mining_comparison.png)

| Strategy | Final train loss | Best val triplet acc | Avg mined triplets per batch |
|---|---|---|---|
| easy | <...> | <...> | <...> |
| semi-hard | <...> | <...> | <...> |
| hard | <...> | <...> | <...> |

*(Observations are written at the end of the notebook and summarised here: <your 3-4 lines>.)*

### How to reproduce Part A
1. Download the dataset as shown above.
2. Create the split: run the split cell in `notebooks/01_eda.ipynb` (writes `configs/splits.json`).
3. Open `notebooks/02_triplets_mining.ipynb` on Colab (GPU) and run all cells.