import torch


def triplet_loss(a, p, n, margin):
    """max(d(a,p) - d(a,n) + margin, 0), squared euclidean distance."""
    d_ap = (a - p).pow(2).sum(1)
    d_an = (a - n).pow(2).sum(1)
    return torch.relu(d_ap - d_an + margin).mean()


@torch.no_grad()
def mine_triplets(emb, labels, margin, strategy):
    """Batch ke andar se (anchor, positive, negative) indices chunta hai."""
    d = torch.cdist(emb, emb).pow(2)                       # pairwise squared distances
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    A, P, N = [], [], []
    for a in range(len(labels)):
        neg_idx = (~same[a]).nonzero().squeeze(1)
        d_an_all = d[a, neg_idx]
        for p in (same[a] & ~eye[a]).nonzero().squeeze(1).tolist():
            d_ap = d[a, p]
            if strategy == "easy":
                pick = (d_an_all > d_ap + margin).nonzero().squeeze(1)
                j = pick[torch.randint(len(pick), (1,))] if len(pick) else None
            elif strategy == "semi-hard":
                pick = ((d_an_all > d_ap) & (d_an_all < d_ap + margin)).nonzero().squeeze(1)
                j = pick[d_an_all[pick].argmin()] if len(pick) else None
            else:  # hard
                pick = (d_an_all < d_ap).nonzero().squeeze(1)
                j = pick[d_an_all[pick].argmin()] if len(pick) else None
            if j is not None:
                A.append(a); P.append(p); N.append(neg_idx[j].item())
    return torch.tensor(A), torch.tensor(P), torch.tensor(N)