"""Model factory: ImageNet-pretrained backbones with a fresh 7-class head."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from .config import CLASS_CODES, IMAGENET_MEAN, IMAGENET_STD

SUPPORTED = ("efficientnet_b0", "efficientnet_b2", "resnet50", "mobilenet_v3_large")
# Any other architecture can be used through timm as "timm/<name>", e.g.
# "timm/convnextv2_tiny.fcmae_ft_in22k_in1k" or "timm/eva02_small_patch14_224.mim_in22k".
TIMM_PREFIX = "timm/"


def build_model(name: str = "efficientnet_b0", pretrained: bool = True,
                num_classes: int = len(CLASS_CODES), dropout: float = 0.3, drop_path: float = 0.0) -> nn.Module:
    if name.startswith(TIMM_PREFIX):
        import timm

        # drop_path (stochastic depth) is a training-time regulariser only; checkpoints load without it
        extra = {"drop_path_rate": drop_path} if drop_path > 0 else {}
        return timm.create_model(name[len(TIMM_PREFIX):], pretrained=pretrained,
                                 num_classes=num_classes, drop_rate=dropout, **extra)
    if name not in SUPPORTED:
        raise ValueError(f"Unsupported model '{name}'. Choose from {SUPPORTED}")

    weights = "DEFAULT" if pretrained else None
    model = getattr(models, name)(weights=weights)

    if name.startswith("efficientnet"):
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    elif name == "mobilenet_v3_large":
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    else:  # resnet50
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    return model


class MetaFusion(nn.Module):
    """Image backbone + patient metadata (age, sex, body site; see skinlesion/metadata.py).

    The backbone's pooled features are concatenated with a small MLP embedding of the metadata vector and
    classified by a new head. ``meta=None`` means "unknown" for every field, so callers that only have an
    image (the quick analyser, Grad-CAM, the out-of-scope gate) work unchanged.
    """

    def __init__(self, backbone: nn.Module, feat_dim: int, meta_dim: int, num_classes: int, hidden: int = 64):
        super().__init__()
        self.backbone, self.meta_dim = backbone, meta_dim
        self.meta = nn.Sequential(nn.Linear(meta_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(feat_dim + hidden, num_classes))

    def forward(self, x: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        from .metadata import unknown_batch
        if meta is None:
            meta = unknown_batch(x.shape[0], x.device)
        return self.head(torch.cat([penultimate_features(self.backbone, x), self.meta(meta.to(x.dtype))], dim=1))


def build_fusion_model(name: str, pretrained: bool = True, num_classes: int = len(CLASS_CODES),
                       meta_dim: int | None = None) -> MetaFusion:
    from .metadata import META_DIM
    backbone = build_model(name, pretrained=pretrained, num_classes=num_classes)
    with torch.no_grad():
        feat_dim = penultimate_features(backbone.eval(), torch.zeros(1, 3, 64, 64)).shape[1]
    return MetaFusion(backbone, feat_dim, meta_dim or META_DIM, num_classes)


def head_parameters(model: nn.Module, name: str):
    """Parameters of the classification head (for the frozen-backbone warm-up)."""
    if isinstance(model, MetaFusion):
        return list(model.meta.parameters()) + list(model.head.parameters())
    if name.startswith(TIMM_PREFIX):
        return model.get_classifier().parameters()
    return (model.fc if name == "resnet50" else model.classifier).parameters()


def set_backbone_trainable(model: nn.Module, name: str, trainable: bool) -> None:
    head = {id(p) for p in head_parameters(model, name)}
    for p in model.parameters():
        if id(p) not in head:
            p.requires_grad = trainable


def normalization_for(model: nn.Module, name: str):
    """(mean, std) the backbone's pretrained weights expect."""
    if name.startswith(TIMM_PREFIX):
        import timm

        cfg = timm.data.resolve_data_config({}, model=model)
        return tuple(cfg["mean"]), tuple(cfg["std"])
    return IMAGENET_MEAN, IMAGENET_STD


def save_checkpoint(path, model: nn.Module, name: str, img_size: int, metrics: dict,
                    mean=IMAGENET_MEAN, std=IMAGENET_STD) -> None:
    torch.save(
        {
            "arch": name,
            "mean": list(mean),
            "std": list(std),
            "state_dict": model.state_dict(),
            "meta_dim": getattr(model, "meta_dim", 0),
            "classes": CLASS_CODES,
            "img_size": img_size,
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path, device: str | torch.device = "cpu"):
    # weights_only=True: refuse to unpickle arbitrary objects from the file.
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get("meta_dim"):
        model = build_fusion_model(ckpt["arch"], pretrained=False, num_classes=len(ckpt["classes"]),
                                   meta_dim=ckpt["meta_dim"])
    else:
        model = build_model(ckpt["arch"], pretrained=False, num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def penultimate_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Pooled features just before the classification head, for timm and torchvision models alike."""
    if isinstance(model, MetaFusion):                         # image features only
        return penultimate_features(model.backbone, x)
    if hasattr(model, "forward_head"):                       # timm
        return model.forward_head(model.forward_features(x), pre_logits=True)
    if hasattr(model, "features") and hasattr(model, "avgpool"):  # torchvision EfficientNet / MobileNet
        return torch.flatten(model.avgpool(model.features(x)), 1)
    if hasattr(model, "fc"):                                 # torchvision ResNet
        return torch.flatten(nn.Sequential(*list(model.children())[:-1])(x), 1)
    raise ValueError(f"Don't know how to extract features from {type(model).__name__}")
