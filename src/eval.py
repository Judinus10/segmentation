from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import SegmentationDataset
from src.losses.segmentation import BCEDiceLoss
from src.models.unet import build_model
from src.utils.logger import get_logger
from src.utils.metrics import compute_batch_metrics


def load_config(cfg_path: str) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def init_metric_sums(channel_names: list[str]):
    results = {
        "dice_mean": 0.0,
        "iou_mean": 0.0,
    }
    for ch in channel_names:
        results[f"dice_{ch}"] = 0.0
        results[f"iou_{ch}"] = 0.0
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg_path", type=str, default="configs/base.yaml")
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    cfg = load_config(args.cfg_path)

    device_cfg = str(cfg.get("device", "auto")).lower()
    if device_cfg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_cfg if torch.cuda.is_available() else "cpu")

    output_dir = Path(cfg["paths"]["outputs_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("seg_eval", str(output_dir / "eval.log"))

    ckpt_dir = Path(cfg["paths"].get("checkpoints_dir", output_dir / "checkpoints"))
    ckpt_path = args.ckpt_path or str(ckpt_dir / "best_model.pt")
    logger.info(f"Using checkpoint: {ckpt_path}")

    selected_channels = [str(x).lower() for x in cfg["data"]["selected_channels"]]
    threshold = float(cfg["eval"]["threshold"])
    smooth = float(cfg["loss"].get("smooth", 1.0))

    split_to_csv = {
        "train": cfg["paths"]["train_csv"],
        "val": cfg["paths"]["val_csv"],
        "test": cfg["paths"]["test_csv"],
    }

    dataset = SegmentationDataset(
        csv_path=split_to_csv[args.split],
        image_size=int(cfg["data"]["image_size"]),
        is_train=False,
        selected_channels=selected_channels,
    )

    loader = DataLoader(
        dataset,
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=bool(cfg["data"]["pin_memory"]),
        drop_last=False,
    )

    model = build_model(cfg).to(device)

    criterion = BCEDiceLoss(
        bce_weight=float(cfg["loss"]["bce_weight"]),
        dice_weight=float(cfg["loss"]["dice_weight"]),
        smooth=smooth,
    )

    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    total_loss = 0.0
    total_metrics = init_metric_sums(selected_channels)
    count = 0

    with torch.no_grad():
        for images, targets, _ in tqdm(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)

            metrics = compute_batch_metrics(
                logits=logits,
                targets=targets,
                channel_names=selected_channels,
                threshold=threshold,
                smooth=smooth,
            )

            total_loss += float(loss.item())
            for k in total_metrics:
                total_metrics[k] += metrics[k]
            count += 1

    results = {
        f"{args.split}_loss": total_loss / max(1, count),
        **{f"{args.split}_{k}": v / max(1, count) for k, v in total_metrics.items()},
    }

    logger.info(json.dumps(results, indent=2))

    out_json = output_dir / f"{args.split}_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()