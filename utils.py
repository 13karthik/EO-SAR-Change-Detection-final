from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image

from dataset import DEFAULT_LABEL_REMAP, ChangeDetectionDataset, matched_triplets


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_json(data: dict[str, Any] | list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def dice_loss_from_logits(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits).flatten(1)
    targets = targets.flatten(1)
    intersection = (probs * targets).sum(dim=1)
    dice = (2.0 * intersection + smooth) / (probs.sum(dim=1) + targets.sum(dim=1) + smooth)
    return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight: torch.Tensor | None = None, bce_weight: float = 0.5, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce_weight * self.bce(logits, targets) + self.dice_weight * dice_loss_from_logits(logits, targets)


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        return (alpha_t * (1.0 - p_t).pow(self.gamma) * bce).mean()


class FocalDiceLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.focal(logits, targets) + 0.5 * dice_loss_from_logits(logits, targets)


@torch.no_grad()
def estimate_pos_weight(dataset: ChangeDetectionDataset, max_samples: int | None = 512) -> float:
    positives = 0.0
    total = 0.0
    sample_count = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    for index in range(sample_count):
        _, mask = dataset[index]
        positives += mask.sum().item()
        total += mask.numel()
    negatives = total - positives
    if positives <= 0:
        return 1.0
    return max(1.0, negatives / positives)


@torch.no_grad()
def confusion_from_logits(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    preds = (torch.sigmoid(logits) >= threshold).bool()
    targets = targets.bool()
    tn = (~preds & ~targets).sum()
    fp = (preds & ~targets).sum()
    fn = (~preds & targets).sum()
    tp = (preds & targets).sum()
    return torch.tensor([[tn, fp], [fn, tp]], dtype=torch.long)


def metrics_from_confusion(confusion: torch.Tensor) -> dict[str, float]:
    tn, fp, fn, tp = confusion.flatten().tolist()
    eps = 1e-7
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "false_positive_pixels": int(fp),
        "false_negative_pixels": int(fn),
    }


def compute_batch_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    return metrics_from_confusion(confusion_from_logits(logits, targets, threshold))


def analyze_dataset_distribution(
    data_root: str | Path,
    output_dir: str | Path,
    label_remap: dict[int, int] | None = None,
    max_files_per_split: int | None = None,
) -> dict[str, Any]:
    label_remap = DEFAULT_LABEL_REMAP if label_remap is None else label_remap
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"splits": {}, "label_remap": label_remap}
    for split in ("train", "val", "test"):
        triplets = matched_triplets(data_root, split)
        if max_files_per_split is not None:
            triplets = triplets[:max_files_per_split]

        original_counts: Counter[int] = Counter()
        binary_counts: Counter[int] = Counter()
        for _, _, mask_path in triplets:
            mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
            values, counts = np.unique(mask, return_counts=True)
            original_counts.update({int(v): int(c) for v, c in zip(values, counts)})
            binary = np.zeros(mask.shape, dtype=np.uint8)
            for original_label, new_label in label_remap.items():
                binary[mask == int(original_label)] = int(new_label)
            values, counts = np.unique(binary, return_counts=True)
            binary_counts.update({int(v): int(c) for v, c in zip(values, counts)})

        no_change = binary_counts.get(0, 0)
        change = binary_counts.get(1, 0)
        total = no_change + change
        report["splits"][split] = {
            "samples": len(triplets),
            "original_label_counts": dict(sorted(original_counts.items())),
            "binary_label_counts": dict(sorted(binary_counts.items())),
            "change_ratio": change / total if total else 0.0,
            "no_change_ratio": no_change / total if total else 0.0,
            "pos_weight": no_change / change if change else 1.0,
        }

    save_json(report, output_dir / "dataset_statistics.json")
    print(json.dumps(report, indent=2))
    return report


def save_dataset_samples(
    dataset: ChangeDetectionDataset,
    output_path: str | Path,
    samples: int = 5,
) -> None:
    sample_count = min(samples, len(dataset))
    fig, axes = plt.subplots(sample_count, 3, figsize=(11, 3.5 * sample_count))
    if sample_count == 1:
        axes = np.expand_dims(axes, axis=0)

    for row in range(sample_count):
        pre, post, mask = dataset.get_raw_sample(row)
        for col, (image, title, cmap) in enumerate(
            [(pre, "Pre-event", None), (post, "Post-event", None), (mask, "Remapped mask", "gray")]
        ):
            axes[row, col].imshow(image, cmap=cmap, vmin=0, vmax=1 if cmap == "gray" else None)
            axes[row, col].set_title(title)
            axes[row, col].axis("off")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset statistics and sample visualization.")
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--output-dir", default="outputs/data_report")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--max-files-per-split", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analyze_dataset_distribution(args.data_root, args.output_dir, max_files_per_split=args.max_files_per_split)
    dataset = ChangeDetectionDataset(args.data_root, split="train", image_size=args.image_size, augment=False)
    save_dataset_samples(dataset, Path(args.output_dir) / "sample_visualization.png", samples=args.samples)
    print(f"Saved dataset report to {args.output_dir}")


if __name__ == "__main__":
    main()
