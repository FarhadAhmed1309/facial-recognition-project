import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"      # Windows OpenMP workaround

import argparse, json, random
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dataset import FaceDataset, PKBatchSampler, get_transforms
from src.model import EmbeddingNet
from src.mining import mine_triplets, triplet_loss


def make_pairs(labels, n_each=2000, seed=0):
    """Fixed verification pairs: n_each same-person + n_each different-person (indices)."""
    rng = random.Random(seed)
    by = {}
    for i, l in enumerate(labels):
        by.setdefault(l, []).append(i)
    multi = [l for l in by if len(by[l]) >= 2]
    keys = list(by)
    pairs, same = [], []
    for _ in range(n_each):
        l = rng.choice(multi)
        a, b = rng.sample(by[l], 2)
        pairs.append((a, b)); same.append(1)
    for _ in range(n_each):
        l1, l2 = rng.sample(keys, 2)
        pairs.append((rng.choice(by[l1]), rng.choice(by[l2]))); same.append(0)
    return np.array(pairs), np.array(same)


@torch.no_grad()
def embed_all(model, ds, device, bs=128):
    model.eval()
    out = []
    for x, _ in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2):
        out.append(model(x.to(device)).cpu())
    return torch.cat(out).numpy()


def best_threshold(emb, pairs, same):
    d = np.linalg.norm(emb[pairs[:, 0]] - emb[pairs[:, 1]], axis=1)
    best_acc, best_t = 0, 0
    for t in np.linspace(0, 2, 201):
        acc = ((d < t) == same).mean()
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_acc, best_t


def run_batches(model, loader, opt, args, device, train):
    model.train(train)
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            emb = model(x)
            A, P, N = mine_triplets(emb.detach(), y, args.margin, args.mining)
            if len(A) == 0:
                continue
            loss = triplet_loss(emb[A], emb[P], emb[N], args.margin)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/lfw_funneled")
    ap.add_argument("--splits", default="configs/splits.json")
    ap.add_argument("--out", default="saved_model")
    ap.add_argument("--mining", default="semi-hard", choices=["easy", "semi-hard", "hard"])
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--crop", type=int, default=None, help="centre crop in pixels before resize (e.g. 140)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--iters", type=int, default=150, help="batches per epoch")
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    splits = json.load(open(args.splits))

    tr_ds = FaceDataset(args.root, splits["train"], get_transforms(True, args.size, args.crop))
    va_ds = FaceDataset(args.root, splits["val"], get_transforms(False, args.size, args.crop))
    print(f"device={device} | train images={len(tr_ds)} | val images={len(va_ds)} | crop={args.crop}")

    tr_loader = DataLoader(tr_ds, batch_sampler=PKBatchSampler(tr_ds.labels, args.P, args.K, args.iters), num_workers=2)
    va_loader = DataLoader(va_ds, batch_sampler=PKBatchSampler(va_ds.labels, args.P, args.K, 30), num_workers=2)
    pairs, same = make_pairs(va_ds.labels)

    model = EmbeddingNet(args.emb).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)

    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0
    for ep in range(1, args.epochs + 1):
        tl = run_batches(model, tr_loader, opt, args, device, train=True)
        vl = run_batches(model, va_loader, opt, args, device, train=False)
        acc, thr = best_threshold(embed_all(model, va_ds, device), pairs, same)
        sched.step()
        hist["train_loss"].append(tl); hist["val_loss"].append(vl); hist["val_acc"].append(float(acc))
        print(f"epoch {ep:02d} | train loss {tl:.4f} | val loss {vl:.4f} | val acc {acc:.4f} (thr {thr:.2f})")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            cfg = {"emb_dim": args.emb, "img_size": args.size, "crop": args.crop,
                   "mean": [0.5] * 3, "std": [0.5] * 3, "margin": args.margin, "mining": args.mining,
                   "threshold": round(thr, 3), "best_val_acc": round(float(acc), 4), "epoch": ep,
                   "distance": "euclidean"}
            json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)

    json.dump(hist, open(os.path.join(args.out, "history.json"), "w"), indent=2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("Triplet loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["val_acc"], color="green"); ax[1].set_title("Validation verification accuracy"); ax[1].set_xlabel("epoch")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "training_curves.png"), dpi=120)
    print(f"done. best val acc {best_acc:.4f} -> saved to {args.out}")


if __name__ == "__main__":
    main()