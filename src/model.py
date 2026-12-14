"""ViT-B/16 + Swin-T feature-concatenation model and device helpers."""

import torch
import torch.nn as nn
import torchvision.models as models


def get_device() -> torch.device:
    """Select the best available compute device (CUDA, Apple MPS, or CPU).

    Returns:
        torch.device: Selected accelerator or CPU device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class VitSwinConcat(nn.Module):
    """Combined ViT-B/16 and Swin-T classifier with concatenated embeddings."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        """Initialize pretrained ViT and Swin feature extractors.

        Args:
            num_classes: Number of cell classes produced by the classifier.
            pretrained: Whether to load default ImageNet pretrained weights.
        """
        super().__init__()

        vit_weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        swin_weights = models.Swin_T_Weights.DEFAULT if pretrained else None

        self.vit = models.vit_b_16(weights=vit_weights)
        self.swin = models.swin_t(weights=swin_weights)

        vit_feature_dim = self.vit.heads.head.in_features
        swin_feature_dim = self.swin.head.in_features
        self.vit.heads = nn.Identity()
        self.swin.head = nn.Identity()

        self.classifier = nn.Linear(vit_feature_dim + swin_feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Combine ViT and Swin features and compute class logits.

        Args:
            x: Image tensor shaped ``[batch_size, channels, height, width]``.

        Returns:
            torch.Tensor: Logits shaped ``[batch_size, num_classes]``.
        """
        vit_features = self.vit(x)
        swin_features = self.swin(x)
        combined_features = torch.cat((vit_features, swin_features), dim=1)
        return self.classifier(combined_features)
