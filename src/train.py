import argparse, json, os, random
from collections import defaultdict
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from src.dataset import FaceDataset, PKBatchSampler, get_transforms
from src.mining import mine_triplets, triplet_loss
from src.model import EmbeddingNet


def embed_all(model, dataset, device, bs=128):
    model.eval(); embs, labels = [], []
    loader = DataLoader(dataset, batch_size=bs, num_workers=2)
    with torch.no_grad():
        for x, y in loader:
            embs.append(model(x.to(device)).cpu()); labels.append(y)
    return torch.cat(embs), torch.cat(labels)


def make_pairs(labels, n_pairs=2000, seed=0):
    """n_pairs same-person aur n_pairs different-person pairs (fixed seed)."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for i, l in enumerate(labels.tolist()):
        by[l].append(i)
    ids = list(by)
    pairs, same = [], []
    for _ in range(n_pairs):
        l = rng.choice(ids)
        i, j = rng.sample(by[l], 2)
        pairs.append((i, j)); same.append(1)
        l1, l2 = rng.sample(ids, 2)
        pairs.append((rng.choice(by[l1]), rng.choice(by[l2]))); same.append(0)
    return np.array(pairs), np.array(same)


def verification(emb, pairs, same):
    """Euclidean distance par best threshold aur accuracy."""
    d = (emb[pairs[:, 0]] - emb[pairs[:, 1]]).pow(2).sum(1).sqrt().numpy()
    best_acc, best_t = 0.0, 0.0
    for t in np.linspace(0, 2, 201):
        acc = ((d < t).astype(int) == same).mean()
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_acc, best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/data/lfw_funneled")
    ap.add_argument("--splits", default="configs/splits.json")
    ap.add_argument("--out", default="saved_model")
    ap.add_argument("--mining", default="semi-hard")
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    torch.manual_seed(0); random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    splits = json.load(open(args.splits))

    train_fd = FaceDataset(args.root, splits["train"], get_transforms(True, args.size))
    val_fd = FaceDataset(args.root, splits["val"], get_transforms(False, args.size))
    pairs, same = make_pairs(torch.tensor(val_fd.labels))        # val pairs ek baar

    model = EmbeddingNet(args.emb).to(device)
    opt = torch.optim.Adam(model.parameters(), args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)

    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "threshold": []}
    best_acc = 0.0

    for ep in range(args.epochs):
        # ---- train ----
        model.train()
        loader = DataLoader(train_fd, num_workers=2,
                            batch_sampler=PKBatchSampler(train_fd.labels, args.P, args.K, args.iters))
        losses = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            emb = model(x)
            a, p, n = mine_triplets(emb, y, args.margin, args.mining)
            if len(a) == 0:
                continue
            loss = triplet_loss(emb[a], emb[p], emb[n], args.margin)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        sched.step()

        # ---- validation loss (val identities par, wahi mining) ----
        model.eval(); vlosses = []
        vloader = DataLoader(val_fd, num_workers=2,
                             batch_sampler=PKBatchSampler(val_fd.labels, args.P, args.K, 20))
        with torch.no_grad():
            for x, y in vloader:
                x, y = x.to(device), y.to(device)
                emb = model(x)
                a, p, n = mine_triplets(emb, y, args.margin, args.mining)
                if len(a):
                    vlosses.append(triplet_loss(emb[a], emb[p], emb[n], args.margin).item())

        # ---- validation metric: verification accuracy ----
        val_emb, _ = embed_all(model, val_fd, device)
        acc, thr = verification(val_emb, pairs, same)

        hist["train_loss"].append(float(np.mean(losses)) if losses else 0.0)
        hist["val_loss"].append(float(np.mean(vlosses)) if vlosses else 0.0)
        hist["val_acc"].append(float(acc)); hist["threshold"].append(thr)
        print(f"epoch {ep+1:02d} | train {hist['train_loss'][-1]:.3f} | val {hist['val_loss'][-1]:.3f} "
              f"| val acc {acc:.3f} (thr {thr:.2f})")

        # ---- best model save ----
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            cfg = {"emb_dim": args.emb, "img_size": args.size, "mean": [0.5] * 3, "std": [0.5] * 3,
                   "margin": args.margin, "mining": args.mining, "threshold": thr,
                   "best_val_acc": float(acc), "epoch": ep + 1, "distance": "euclidean"}
            json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)

    json.dump(hist, open(os.path.join(args.out, "history.json"), "w"))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("Triplet loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["val_acc"]); ax[1].set_title("Validation verification accuracy"); ax[1].set_xlabel("epoch")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "training_curves.png"), dpi=150)
    print("best val acc:", best_acc)


if __name__ == "__main__":
    main()