import os
import random
from collections import defaultdict
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms


class TripletDataset(Dataset):
    """Har item: (anchor, positive, negative) images + unke labels."""

    def __init__(self, root, names, transform=None):
        self.transform = transform

        # {person_name: [image_path, ...]}, sirf 2+ images wale log
        self.people = {}
        for name in names:
            folder = os.path.join(root, name)
            files = sorted(f for f in os.listdir(folder) if f.endswith(".jpg"))
            if len(files) >= 2:
                self.people[name] = [os.path.join(folder, f) for f in files]

        self.names = list(self.people.keys())
        self.label_of = {n: i for i, n in enumerate(self.names)}

        # har image ek baar anchor banegi
        self.samples = [(n, p) for n in self.names for p in self.people[n]]

    def __len__(self):
        return len(self.samples)

    def _load(self, path):
        img = Image.open(path).convert("RGB")
        return self.transform(img) if self.transform else img

    def __getitem__(self, idx):
        anchor_name, anchor_path = self.samples[idx]

        # positive: same person, alag image
        positive_path = random.choice(
            [p for p in self.people[anchor_name] if p != anchor_path]
        )

        # negative: alag person ki koi bhi image
        negative_name = random.choice(self.names)
        while negative_name == anchor_name:
            negative_name = random.choice(self.names)
        negative_path = random.choice(self.people[negative_name])

        return (
            self._load(anchor_path),
            self._load(positive_path),
            self._load(negative_path),
            self.label_of[anchor_name],
            self.label_of[negative_name],
        )


class FaceDataset(Dataset):
    """Ek image + uska label (online mining ke liye)."""

    def __init__(self, root, names, transform=None):
        self.transform, self.samples = transform, []
        label = 0
        for name in names:
            folder = os.path.join(root, name)
            files = sorted(f for f in os.listdir(folder) if f.endswith(".jpg"))
            if len(files) >= 2:
                self.samples += [(os.path.join(folder, f), label) for f in files]
                label += 1
        self.labels = [l for _, l in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        return (self.transform(img) if self.transform else img), label


class PKBatchSampler(Sampler):
    """Har batch: P alag log, har ke K images."""

    def __init__(self, labels, P, K, n_batches):
        self.by_label = defaultdict(list)
        for i, l in enumerate(labels):
            self.by_label[l].append(i)
        self.ids, self.P, self.K, self.n = list(self.by_label), P, K, n_batches

    def __iter__(self):
        for _ in range(self.n):
            batch = []
            for l in random.sample(self.ids, self.P):
                idx = self.by_label[l]
                batch += random.sample(idx, self.K) if len(idx) >= self.K else random.choices(idx, k=self.K)
            yield batch

    def __len__(self):
        return self.n


def get_transforms(train=True, size=112):
    if train:
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])