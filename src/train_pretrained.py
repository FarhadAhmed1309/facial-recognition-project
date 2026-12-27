"""Training script for the pretrained-backbone model (copy of src/train.py with a different network).
Same data split, PK batches, online triplet mining and validation protocol as the original script."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"      # Windows OpenMP workaround

import argparse, json, random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dataset import FaceDataset, PKBatchSampler
from src.model_pretrained import PretrainedEmbeddingNet, IMNET_MEAN, IMNET_STD, ARCHS
from src.train import make_pairs, embed_all, best_threshold, run_batches      # unchanged helpers of the original script


def make_tf(train, size, crop):
    steps = []
    if crop:
        steps.append(transforms.CenterCrop(crop))
    steps.append(transforms.Resize((size, size)))
    if train:
        steps += [transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.2, 0.2, 0.2)]
    steps += [transforms.ToTensor(), transforms.Normalize(IMNET_MEAN, IMNET_STD)]     # ImageNet statistics
    return transforms.Compose(steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/lfw_funneled")
    ap.add_argument("--splits", default="configs/splits.json")
    ap.add_argument("--out", default="saved_model_pretrained")
    ap.add_argument("--arch", default="resnet18", choices=ARCHS)
    ap.add_argument("--no_pretrained", action="store_true", help="random initialisation (for comparison)")
    ap.add_argument("--mining", default="semi-hard", choices=["easy", "semi-hard", "hard"])
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--crop", type=int, default=140)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--iters", type=int, default=150, help="batches per epoch")
    ap.add_argument("--P", type=int, default=32)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3, help="learning rate of the new 128-D layer")
    ap.add_argument("--lr_backbone", type=float, default=1e-4, help="learning rate of the pretrained backbone")
    args = ap.parse_args()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    splits = json.load(open(args.splits))

    tr_ds = FaceDataset(args.root, splits["train"], make_tf(True, args.size, args.crop))
    va_ds = FaceDataset(args.root, splits["val"], make_tf(False, args.size, args.crop))
    print(f"device={device} | arch={args.arch} pretrained={not args.no_pretrained} | train images={len(tr_ds)} | val images={len(va_ds)}")

    tr_loader = DataLoader(tr_ds, batch_sampler=PKBatchSampler(tr_ds.labels, args.P, args.K, args.iters), num_workers=2)
    va_loader = DataLoader(va_ds, batch_sampler=PKBatchSampler(va_ds.labels, args.P, args.K, 30), num_workers=2)
    pairs, same = make_pairs(va_ds.labels)

    model = PretrainedEmbeddingNet(args.arch, args.emb, pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": args.lr_backbone},
                             {"params": model.head.parameters(), "lr": args.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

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
            cfg = {"arch": args.arch, "pretrained_backbone": not args.no_pretrained, "emb_dim": args.emb,
                   "img_size": args.size, "crop": args.crop, "mean": IMNET_MEAN, "std": IMNET_STD,
                   "margin": args.margin, "mining": args.mining, "threshold": round(thr, 3),
                   "best_val_acc": round(float(acc), 4), "epoch": ep, "distance": "euclidean"}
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
