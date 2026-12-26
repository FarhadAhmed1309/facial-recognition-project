import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"      # Windows OpenMP workaround

import random
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms


def get_transforms(train=True, size=112, crop=None):
    """crop: centre-crop size in pixels (e.g. 140) applied before resize, keeps mostly the face."""
    steps = []
    if crop:
        steps.append(transforms.CenterCrop(crop))
    steps.append(transforms.Resize((size, size)))
    if train:
        steps += [transforms.RandomHorizontalFlip(),
                  transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)]
    steps += [transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
    return transforms.Compose(steps)


def images_of(root, name):
    folder = os.path.join(root, name)
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".jpg"))


def _load(path, transform):
    img = Image.open(path).convert("RGB")
    return transform(img) if transform else img


class TripletDataset(Dataset):
    """Random (anchor, positive, negative) triplets. Only people with >= 2 images are used."""

    def __init__(self, root, names, transform=None):
        self.root, self.transform = root, transform
        self.people = {n: images_of(root, n) for n in names}
        self.people = {n: p for n, p in self.people.items() if len(p) >= 2}
        self.names = sorted(self.people)
        self.label_of = {n: i for i, n in enumerate(self.names)}

    def __len__(self):
        return sum(len(p) for p in self.people.values())

    def __getitem__(self, idx):
        a_name = random.choice(self.names)
        a_path, p_path = random.sample(self.people[a_name], 2)
        n_name = random.choice(self.names)
        while n_name == a_name:
            n_name = random.choice(self.names)
        n_path = random.choice(self.people[n_name])
        return (_load(a_path, self.transform), _load(p_path, self.transform), _load(n_path, self.transform),
                self.label_of[a_name], self.label_of[n_name])


class FaceDataset(Dataset):
    """(image, label) for every image of the given people (>= 2 images). .labels is a list of ints."""

    def __init__(self, root, names, transform=None):
        self.transform = transform
        self.paths, self.labels = [], []
        label = 0
        for n in sorted(names):
            imgs = images_of(root, n)
            if len(imgs) < 2:
                continue
            self.paths += imgs
            self.labels += [label] * len(imgs)
            label += 1

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return _load(self.paths[i], self.transform), self.labels[i]


class PKBatchSampler(Sampler):
    """Each batch = P random people x K images each (batch size P*K)."""

    def __init__(self, labels, P=16, K=4, n_batches=150):
        self.P, self.K, self.n_batches = P, K, n_batches
        self.by_label = {}
        for i, l in enumerate(labels):
            self.by_label.setdefault(l, []).append(i)
        self.classes = list(self.by_label)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            batch = []
            for c in random.sample(self.classes, self.P):
                idxs = self.by_label[c]
                chosen = random.sample(idxs, self.K) if len(idxs) >= self.K else random.choices(idxs, k=self.K)
                batch += chosen
            yield batch


if __name__ == "__main__":
    print("This is a library file. Run it through train.py / evaluate.py instead.")