import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"      # Windows OpenMP workaround (torch + numpy)

import argparse, json, random
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from src.model import EmbeddingNet
from src.model_pretrained import PretrainedEmbeddingNet


def load_model(model_dir, device):
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    if cfg.get("arch", "custom") == "custom":
        model = EmbeddingNet(cfg["emb_dim"])
    else:                                                      # pretrained backbone (weights are loaded from model.pt)
        model = PretrainedEmbeddingNet(cfg["arch"], cfg["emb_dim"], pretrained=False)
    model.load_state_dict(torch.load(os.path.join(model_dir, "model.pt"), map_location=device))
    model.to(device).eval()
    steps = []
    if cfg.get("crop"):                                       # models trained with a centre crop (tight face area)
        steps.append(transforms.CenterCrop(cfg["crop"]))
    steps += [
        transforms.Resize((cfg["img_size"], cfg["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(cfg["mean"], cfg["std"]),
    ]
    return model, cfg, transforms.Compose(steps)


@torch.no_grad()
def embed(model, tf, paths, device, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]).to(device)
        out.append(model(x).cpu())
    return torch.cat(out).numpy()


def images_of(root, name):
    folder = os.path.join(root, name)
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".jpg"))


def pretty(name):
    return name.replace("_", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/lfw_funneled")
    ap.add_argument("--splits", default="configs/splits.json")
    ap.add_argument("--model_dir", default="saved_model")
    ap.add_argument("--out", default="results")
    ap.add_argument("--pairs", type=int, default=3000)          # same + different pairs each
    ap.add_argument("--max_gallery", type=int, default=3)       # gallery images per person
    ap.add_argument("--n_unknown", type=int, default=1000)      # unseen unknown queries
    ap.add_argument("--id_threshold", type=float, default=None) # default: threshold from config.json
    ap.add_argument("--method", default="nearest", choices=["nearest", "centroid"])
    ap.add_argument("--split", default="test", choices=["val", "test"])   # val: tune thresholds, test: final numbers
    args = ap.parse_args()

    random.seed(0); np.random.seed(0)
    os.makedirs(args.out, exist_ok=True)
    device = "cpu"
    model, cfg, tf = load_model(args.model_dir, device)
    thr = cfg["threshold"]                                     # threshold chosen on VALIDATION set
    id_thr = args.id_threshold if args.id_threshold is not None else thr
    splits = json.load(open(args.splits))
    print(f"model: {cfg.get('arch', 'custom')} emb={cfg['emb_dim']} size={cfg['img_size']} crop={cfg.get('crop')} threshold={thr:.3f}")

    # ---------------- embed all test images once ----------------
    test_paths = {n: images_of(args.root, n) for n in splits[args.split]}
    test_paths = {n: p for n, p in test_paths.items() if len(p) >= 2}
    all_paths, all_labels = [], []
    for n, ps in test_paths.items():
        all_paths += ps
        all_labels += [n] * len(ps)
    print("test identities:", len(test_paths), "| test images:", len(all_paths))
    E = embed(model, tf, all_paths, device)
    index = {p: i for i, p in enumerate(all_paths)}
    names = list(test_paths)

    # ---------------- C2: verification ----------------
    pairs, same = [], []
    for _ in range(args.pairs):
        n = random.choice(names)
        a, b = random.sample(test_paths[n], 2)
        pairs.append((index[a], index[b])); same.append(1)
        n1, n2 = random.sample(names, 2)
        pairs.append((index[random.choice(test_paths[n1])], index[random.choice(test_paths[n2])])); same.append(0)
    pairs, same = np.array(pairs), np.array(same)
    d = np.linalg.norm(E[pairs[:, 0]] - E[pairs[:, 1]], axis=1)

    acc = float(((d < thr).astype(int) == same).mean())        # fixed threshold from validation
    auc = float(roc_auc_score(same, -d))
    fpr, tpr, ths = roc_curve(same, -d)
    best = int(np.argmax(tpr - fpr))
    oracle_thr = float(-ths[best])
    oracle_acc = float(((d < oracle_thr).astype(int) == same).mean())
    print(f"\nVERIFICATION  acc@val-threshold({thr:.2f}) = {acc:.4f} | AUC = {auc:.4f} | "
          f"(test-tuned thr {oracle_thr:.2f} -> acc {oracle_acc:.4f}, optimistic)")

    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curve (test identities)"); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "roc.png"), dpi=150); plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(d[same == 1], bins=50, alpha=0.6, label="same person")
    plt.hist(d[same == 0], bins=50, alpha=0.6, label="different people")
    plt.axvline(thr, color="k", linestyle="--", label=f"threshold {thr:.2f}")
    plt.xlabel("embedding distance"); plt.ylabel("pairs"); plt.legend()
    plt.title("Distance distribution (test pairs)")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "distance_hist.png"), dpi=150); plt.close()

    # ---------------- C3: identification (gallery + Unknown) ----------------
    g_idx, g_lab, q_idx, q_lab = [], [], [], []
    for n, ps in test_paths.items():
        g = min(args.max_gallery, len(ps) - 1)                  # always keep >= 1 query
        for p in ps[:g]:
            g_idx.append(index[p]); g_lab.append(n)
        for p in ps[g:]:
            q_idx.append(index[p]); q_lab.append(n)
    G, gl = E[g_idx], np.array(g_lab)
    Q, ql = E[q_idx], np.array(q_lab)

    unk_all = sorted(splits["unknown"])                          # first half for val runs, second half for test runs
    unk_pool = unk_all[:len(unk_all) // 2] if args.split == "val" else unk_all[len(unk_all) // 2:]
    unk_names = random.sample(unk_pool, min(args.n_unknown, len(unk_pool)))
    unk_paths = [images_of(args.root, n)[0] for n in unk_names]  # people never in gallery, never trained on
    U = embed(model, tf, unk_paths, device)

    cent_names = np.array(sorted(set(g_lab)))
    C = np.stack([G[gl == n].mean(0) for n in cent_names])
    C /= np.linalg.norm(C, axis=1, keepdims=True)

    def predict(X, method):
        if method == "nearest":
            D = cdist(X, G); j = D.argmin(1); pred = gl[j]
        else:
            D = cdist(X, C); j = D.argmin(1); pred = cent_names[j]
        dist = D.min(1)
        return np.where(dist > id_thr, "Unknown", pred), dist

    ident = {}
    print(f"\nIDENTIFICATION  gallery: {len(cent_names)} people / {len(G)} images | "
          f"known queries: {len(Q)} | unknown queries: {len(U)} | threshold {id_thr:.2f}")
    for method in ["nearest", "centroid"]:
        pred, _ = predict(Q, method)
        upred, _ = predict(U, method)
        ident[method] = {
            "known_accuracy": float((pred == ql).mean()),
            "known_wrongly_rejected_as_unknown": float((pred == "Unknown").mean()),
            "known_misidentified": float(((pred != ql) & (pred != "Unknown")).mean()),
            "unknown_correctly_rejected": float((upred == "Unknown").mean()),
            "unknown_false_accept": float((upred != "Unknown").mean()),
        }
        print(f"  {method:9s}", {k: round(v, 3) for k, v in ident[method].items()})

    # ---- identification threshold sweep (choose it on --split val, then apply it on --split test) ----
    def nn_info(X, method):
        D = cdist(X, G if method == "nearest" else C)
        j = D.argmin(1)
        return D.min(1), (gl[j] if method == "nearest" else cent_names[j])

    ts = np.linspace(0.3, 1.3, 101)
    best_ident = {}
    plt.figure(figsize=(7, 4.5))
    for method in ["nearest", "centroid"]:
        dq, pq = nn_info(Q, method)
        du, _ = nn_info(U, method)
        known_ok = np.array([((pq == ql) & (dq <= t)).mean() for t in ts])
        unk_rej = np.array([(du > t).mean() for t in ts])
        score = (known_ok + unk_rej) / 2
        b = int(score.argmax())
        best_ident[method] = {"threshold": float(ts[b]), "known_accuracy": float(known_ok[b]),
                              "unknown_rejected": float(unk_rej[b]), "balanced_score": float(score[b])}
        plt.plot(ts, known_ok, label=f"{method}: known correct")
        plt.plot(ts, unk_rej, "--", label=f"{method}: unknown rejected")
    plt.xlabel("identification threshold"); plt.ylabel("rate"); plt.legend(fontsize=7)
    plt.title(f"Open-set identification vs threshold ({args.split})")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "id_threshold_sweep.png"), dpi=150); plt.close()
    print(f"\nBEST identification threshold on '{args.split}' (balanced: known correct + unknown rejected):")
    for k, v in best_ident.items():
        print(" ", k, {a_: round(b_, 3) for a_, b_ in v.items()})

    # ---------------- C4: plots ----------------
    # t-SNE and PCA of the 20 test people with most images
    top = sorted(test_paths, key=lambda n: -len(test_paths[n]))[:20]
    sel = [i for i, l in enumerate(all_labels) if l in top]
    X, lab = E[sel], np.array(all_labels)[sel]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for title, Z, a in [("PCA", PCA(2).fit_transform(X), ax[0]),
                        ("t-SNE", TSNE(2, init="pca", random_state=0,
                                       perplexity=min(30, len(X) - 1)).fit_transform(X), ax[1])]:
        for k, n in enumerate(top):
            m = lab == n
            a.scatter(Z[m, 0], Z[m, 1], s=14, color=plt.cm.tab20(k % 20), label=pretty(n))
        a.set_title(f"{title} of test embeddings (20 people)")
    ax[1].legend(fontsize=6, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "embeddings_2d.png"), dpi=150); plt.close()

    # correct and wrong identification examples
    pred, dist = predict(Q, args.method)
    ok = np.where(pred == ql)[0]; bad = np.where(pred != ql)[0]
    ok = np.random.choice(ok, min(6, len(ok)), replace=False)
    bad = np.random.choice(bad, min(6, len(bad)), replace=False)
    fig, axes = plt.subplots(2, 6, figsize=(14, 8))
    for row, (ids, tag) in enumerate([(ok, "CORRECT"), (bad, "WRONG")]):
        for col in range(6):
            a = axes[row, col]; a.axis("off")
            if col < len(ids):
                i = ids[col]
                a.imshow(Image.open(all_paths[q_idx[i]]).convert("RGB"))
                a.set_title(f"{tag}\ntrue: {pretty(ql[i])}\npred: {pretty(pred[i])}\nd={dist[i]:.2f}", fontsize=7)
    plt.suptitle(f"Identification examples ({args.method})")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "identification_examples.png"), dpi=150); plt.close()

    metrics = {"verification": {"threshold_from_val": thr, "accuracy": acc, "auc": auc,
                                "test_tuned_threshold": oracle_thr, "test_tuned_accuracy": oracle_acc,
                                "n_pairs": int(len(same))},
               "identification": {"threshold": id_thr, "gallery_people": int(len(cent_names)),
                                  "known_queries": int(len(Q)), "unknown_queries": int(len(U)), **ident,
                                  "best_threshold_sweep": best_ident, "split": args.split}}
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print("\nsaved plots and metrics.json to", args.out)


if __name__ == "__main__":
    main()
