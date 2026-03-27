from __future__ import annotations

import argparse
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yaml


CHANNEL_FOLDER_MAP = {
    "ex": "Hard Exudates",
    "he": "Haemorrhages",
    "ma": "Microaneurysms",
    "od": "Optic Disc",
}


def load_config(cfg_path: str) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_id(path: Path) -> Optional[str]:
    match = re.search(r"IDRiD_(\d+)", path.stem)
    if not match:
        return None
    return match.group(1).zfill(2)


def index_files(folder: Path) -> Dict[str, Path]:
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    indexed: Dict[str, Path] = {}
    for file_path in folder.iterdir():
        if file_path.is_file():
            image_id = extract_id(file_path)
            if image_id is not None:
                indexed[image_id] = file_path
    return indexed


def validate_selected_channels(selected_channels: List[str]) -> List[str]:
    if not isinstance(selected_channels, list) or len(selected_channels) != 2:
        raise ValueError(
            "Config error: data.selected_channels must contain exactly 2 channels."
        )

    normalized = [str(ch).strip().lower() for ch in selected_channels]

    for ch in normalized:
        if ch not in CHANNEL_FOLDER_MAP:
            raise ValueError(
                f"Invalid channel '{ch}'. Allowed: {list(CHANNEL_FOLDER_MAP.keys())}"
            )

    if len(set(normalized)) != 2:
        raise ValueError("Config error: selected_channels must contain 2 different channels.")

    return normalized


def build_rows(
    image_dir: Path,
    gt_root_split: Path,
    selected_channels: List[str],
    split_name: str,
) -> List[dict]:
    image_index = index_files(image_dir)

    mask_indices: Dict[str, Dict[str, Path]] = {}
    common_ids = set(image_index.keys())

    for channel in selected_channels:
        folder_name = CHANNEL_FOLDER_MAP[channel]
        mask_dir = gt_root_split / folder_name
        mask_index = index_files(mask_dir)
        mask_indices[channel] = mask_index
        common_ids &= set(mask_index.keys())

    common_ids = sorted(common_ids)

    rows: List[dict] = []
    for image_id in common_ids:
        row = {
            "image_id": image_id,
            "split": split_name,
            "image_path": str(image_index[image_id]),
        }

        for channel in selected_channels:
            row[f"{channel}_mask_path"] = str(mask_indices[channel][image_id])

        rows.append(row)

    return rows


def split_train_val(
    df_train_full: pd.DataFrame,
    val_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("data.train_val_split must be between 0 and 1.")

    indices = list(df_train_full.index)
    random.Random(seed).shuffle(indices)

    val_size = max(1, int(len(indices) * val_ratio))
    val_idx = set(indices[:val_size])

    df_train = df_train_full[~df_train_full.index.isin(val_idx)].copy().reset_index(drop=True)
    df_val = df_train_full[df_train_full.index.isin(val_idx)].copy().reset_index(drop=True)
    df_val["split"] = "val"

    return df_train, df_val


def main():
    parser = argparse.ArgumentParser(description="Create train/val/test CSV files for 2-channel IDRiD segmentation.")
    parser.add_argument("--cfg_path", type=str, default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_config(args.cfg_path)

    raw_root = Path(cfg["paths"]["raw_root"])
    out_train = Path(cfg["paths"]["train_csv"])
    out_val = Path(cfg["paths"]["val_csv"])
    out_test = Path(cfg["paths"]["test_csv"])

    seed = int(cfg.get("seed", 42))
    random.seed(seed)

    selected_channels = validate_selected_channels(
        cfg["data"].get("selected_channels", [])
    )

    original_images = raw_root / "Original_Images"
    gt_root = raw_root / "Segmentation_Groundtruths"

    train_img_dir = original_images / "Training Set"
    test_img_dir = original_images / "Testing Set"

    train_gt_root = gt_root / "Training Set"
    test_gt_root = gt_root / "Testing Set"

    train_rows_full = build_rows(
        image_dir=train_img_dir,
        gt_root_split=train_gt_root,
        selected_channels=selected_channels,
        split_name="train",
    )

    test_rows = build_rows(
        image_dir=test_img_dir,
        gt_root_split=test_gt_root,
        selected_channels=selected_channels,
        split_name="test",
    )

    if len(train_rows_full) == 0:
        raise RuntimeError("No training rows found. Check dataset folders and filenames.")

    if len(test_rows) == 0:
        raise RuntimeError("No test rows found. Check dataset folders and filenames.")

    df_train_full = pd.DataFrame(train_rows_full)
    df_test = pd.DataFrame(test_rows)

    val_ratio = float(cfg["data"].get("train_val_split", 0.2))
    df_train, df_val = split_train_val(df_train_full, val_ratio=val_ratio, seed=seed)

    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_val.parent.mkdir(parents=True, exist_ok=True)
    out_test.parent.mkdir(parents=True, exist_ok=True)

    df_train.to_csv(out_train, index=False)
    df_val.to_csv(out_val, index=False)
    df_test.to_csv(out_test, index=False)

    print("=" * 60)
    print("Segmentation CSV generation completed")
    print("=" * 60)
    print(f"Selected channels : {selected_channels}")
    print(f"Train rows        : {len(df_train)}")
    print(f"Val rows          : {len(df_val)}")
    print(f"Test rows         : {len(df_test)}")
    print(f"Train CSV         : {out_train}")
    print(f"Val CSV           : {out_val}")
    print(f"Test CSV          : {out_test}")
    print(f"Columns           : {list(df_train.columns)}")
    print("=" * 60)


if __name__ == "__main__":
    main()