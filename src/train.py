from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import SegmentationDataset
from src.losses.segmentation import BCEDiceLoss
from src.models.unet import build_model
from src.utils.logger import get_logger
from src.utils.metrics import compute_batch_metrics
from src.utils.seeds import set_seed


def load_config(cfg_path: str) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_optimizer(model: torch.nn.Module, cfg: dict):
    return AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )


def build_scheduler(optimizer, cfg: dict):
    scheduler_name = str(cfg["training"].get("scheduler", "cosine")).lower()

    if scheduler_name == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max=int(cfg["training"]["epochs"]),
            eta_min=float(cfg["training"].get("min_lr", 1e-6)),
        )

    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def make_loader(csv_path: str, cfg: dict, is_train: bool) -> DataLoader:
    ds = SegmentationDataset(
        csv_path=csv_path,
        image_size=int(cfg["data"]["image_size"]),
        is_train=is_train,
        selected_channels=cfg["data"]["selected_channels"],
    )
    return DataLoader(
        ds,
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=is_train,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=bool(cfg["data"]["pin_memory"]),
        drop_last=False,
    )


def init_metric_sums(channel_names: list[str]):
    results = {
        "dice_mean": 0.0,
        "iou_mean": 0.0,
    }
    for ch in channel_names:
        results[f"dice_{ch}"] = 0.0
        results[f"iou_{ch}"] = 0.0
    return results


def run_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    threshold: float,
    smooth: float,
    channel_names: list[str],
    scaler: GradScaler | None,
    use_amp: bool,
    train: bool,
):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_metrics = init_metric_sums(channel_names)
    num_batches = 0

    pbar = tqdm(loader, leave=False)

    for images, targets, _ in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with autocast(device_type="cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        metrics = compute_batch_metrics(
            logits=logits.detach(),
            targets=targets,
            channel_names=channel_names,
            threshold=threshold,
            smooth=smooth,
        )

        total_loss += float(loss.item())
        for k in total_metrics:
            total_metrics[k] += metrics[k]

        num_batches += 1
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            dice=f"{metrics['dice_mean']:.4f}",
            iou=f"{metrics['iou_mean']:.4f}",
        )

    avg_loss = total_loss / max(1, num_batches)
    avg_metrics = {k: v / max(1, num_batches) for k, v in total_metrics.items()}
    return avg_loss, avg_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg_path", type=str, default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_config(args.cfg_path)
    set_seed(int(cfg.get("seed", 42)))

    output_dir = Path(cfg["paths"]["outputs_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir = Path(cfg["paths"].get("checkpoints_dir", output_dir / "checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger("seg_train", str(output_dir / "train.log"))

    device_cfg = str(cfg.get("device", "auto")).lower()
    if device_cfg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_cfg if torch.cuda.is_available() else "cpu")

    logger.info("Starting segmentation training")
    logger.info(f"Using device: {device}")
    logger.info(f"Config:\n{yaml.dump(cfg, sort_keys=False)}")

    selected_channels = [str(x).lower() for x in cfg["data"]["selected_channels"]]
    threshold = float(cfg["eval"]["threshold"])
    smooth = float(cfg["loss"].get("smooth", 1.0))
    use_amp = bool(cfg["training"].get("use_amp", True)) and device.type == "cuda"

    train_loader = make_loader(cfg["paths"]["train_csv"], cfg, is_train=True)
    val_loader = make_loader(cfg["paths"]["val_csv"], cfg, is_train=False)

    model = build_model(cfg).to(device)

    criterion = BCEDiceLoss(
        bce_weight=float(cfg["loss"]["bce_weight"]),
        dice_weight=float(cfg["loss"]["dice_weight"]),
        smooth=smooth,
    )

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    best_val_dice = -1.0
    history = []

    epochs = int(cfg["training"]["epochs"])

    for epoch in range(1, epochs + 1):
        logger.info(f"Epoch [{epoch}/{epochs}]")

        train_loss, train_metrics = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            threshold=threshold,
            smooth=smooth,
            channel_names=selected_channels,
            scaler=scaler,
            use_amp=use_amp,
            train=True,
        )

        val_loss, val_metrics = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            threshold=threshold,
            smooth=smooth,
            channel_names=selected_channels,
            scaler=None,
            use_amp=False,
            train=False,
        )

        scheduler.step()

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(epoch_record)

        logger.info(
            f"train_loss={train_loss:.4f} | "
            f"train_dice_mean={train_metrics['dice_mean']:.4f} | "
            f"train_iou_mean={train_metrics['iou_mean']:.4f}"
        )

        channel_log = " | ".join(
            [f"val_dice_{ch}={val_metrics[f'dice_{ch}']:.4f}" for ch in selected_channels]
        )

        logger.info(
            f"val_loss={val_loss:.4f} | "
            f"val_dice_mean={val_metrics['dice_mean']:.4f} | "
            f"val_iou_mean={val_metrics['iou_mean']:.4f} | "
            f"{channel_log}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": cfg,
        }

        torch.save(checkpoint, ckpt_dir / "last_model.pt")

        if val_metrics["dice_mean"] > best_val_dice:
            best_val_dice = val_metrics["dice_mean"]
            best_checkpoint = {
                **checkpoint,
                "best_val_dice": best_val_dice,
            }
            torch.save(best_checkpoint, ckpt_dir / "best_model.pt")
            logger.info(f"Saved new best model with val_dice={best_val_dice:.4f}")

        with open(output_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    logger.info("Training completed")


if __name__ == "__main__":
    main()