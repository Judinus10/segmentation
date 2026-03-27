from __future__ import annotations

import torch.nn as nn
import segmentation_models_pytorch as smp


def build_model(cfg: dict) -> nn.Module:
    model_cfg = cfg["model"]

    name = str(model_cfg.get("name", "unet")).lower()
    if name != "unet":
        raise ValueError(f"Unsupported model name: {name}")

    use_pretrained = bool(model_cfg.get("use_pretrained", True))
    encoder_name = model_cfg.get("encoder_name", "resnet34")
    encoder_weights = model_cfg.get("encoder_weights", "imagenet") if use_pretrained else None
    in_channels = int(model_cfg.get("in_channels", 3))
    out_channels = int(model_cfg.get("out_channels", 2))

    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=out_channels,
    )
    return model