"""Embedding network built on an ImageNet-pretrained backbone (transfer learning).
The classification layer of the backbone is removed and a new Linear layer with `emb_dim` (128) outputs is attached.
The original from-scratch network stays in src/model.py (EmbeddingNet) and is not changed."""
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

IMNET_MEAN = [0.485, 0.456, 0.406]
IMNET_STD = [0.229, 0.224, 0.225]
ARCHS = ["resnet18", "resnet34", "resnet50", "efficientnet_b0", "efficientnet_b1"]


class PretrainedEmbeddingNet(nn.Module):
    def __init__(self, arch="resnet18", emb_dim=128, pretrained=True):
        super().__init__()
        assert arch in ARCHS, f"arch must be one of {ARCHS}"
        w = "DEFAULT" if pretrained else None            # DEFAULT = ImageNet weights
        net = getattr(models, arch)(weights=w)
        if arch.startswith("resnet"):
            in_f = net.fc.in_features
            net.fc = nn.Identity()                       # remove the 1000-class layer
        else:                                            # efficientnet
            in_f = net.classifier[1].in_features
            net.classifier = nn.Identity()
        self.backbone = net
        self.head = nn.Linear(in_f, emb_dim)             # new 128-neuron embedding layer

    def forward(self, x):
        return F.normalize(self.head(self.backbone(x)), p=2, dim=1)    # L2-normalised embedding
