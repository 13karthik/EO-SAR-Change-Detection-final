from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ChangeDetectionDataset
from model import build_model
from utils import confusion_from_logits, load_config, metrics_from_confusion, save_json


def cfg_get(config: dict, section: str, key: str, default):
    return config.get(section, {}).get(key, default)


def save_prediction_visualizations(
    model: torch.nn.Module,
    dataset: ChangeDetectionDataset,
    device: torch.device,
    output_dir: Path,
    samples: int,
    threshold: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    sample_count = min(samples, len(dataset))
    fig, axes = plt.subplots(sample_count, 4, figsize=(14, 3.5 * sample_count))
    if sample_count == 1:
        axes = np.expand_dims(axes, axis=0)

    for row in range(sample_count):
        pre, post, gt = dataset.get_raw_sample(row)
        inputs, _ = dataset[row]
        with torch.no_grad():
            logits = model(inputs.unsqueeze(0).to(device))
            pred = (torch.sigmoid(logits)[0, 0].cpu().numpy() >= threshold).astype(np.float32)

        panels = [pre, post, gt, pred]
        titles = ["Pre-event", "Post-event", "Ground truth", "Prediction"]
        cmaps = [None, None, "gray", "gray"]
        for col, (panel, title, cmap) in enumerate(zip(panels, titles, cmaps)):
            axes[row, col].imshow(panel, cmap=cmap, vmin=0, vmax=1 if cmap == "gray" else None)
            axes[row, col].set_title(title)
            axes[row, col].axis("off")

    fig.tight_layout()
    fig.savefig(output_dir / "prediction_visualizations.png", dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    config = load_config("config.yaml")
    parser = argparse.ArgumentParser(description="Evaluate EO-SAR binary change detection model.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-root", default=cfg_get(config, "data", "root", "."))
    parser.add_argument("--checkpoint", default=cfg_get(config, "eval", "checkpoint", "outputs/best_model.pth"))
    parser.add_argument("--output-dir", default=cfg_get(config, "eval", "output_dir", "outputs/eval"))
    parser.add_argument("--split", choices=["train", "val", "test"], default=cfg_get(config, "eval", "split", "test"))
    parser.add_argument("--architecture", choices=["unet", "siamese_unet"], default=None)
    parser.add_argument("--encoder", choices=["resnet34", "resnet50"], default=None)
    parser.add_argument("--attention", action="store_true", default=False)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=cfg_get(config, "eval", "batch_size", 8))
    parser.add_argument("--num-workers", type=int, default=cfg_get(config, "data", "num_workers", 0))
    parser.add_argument("--threshold", type=float, default=cfg_get(config, "eval", "threshold", 0.5))
    parser.add_argument("--samples", type=int, default=cfg_get(config, "eval", "samples", 5))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    saved_args = checkpoint.get("args", {})

    architecture = args.architecture or saved_args.get("architecture", "unet")
    encoder = args.encoder or saved_args.get("encoder", "resnet34")
    attention = args.attention or saved_args.get("attention", False)
    dropout = args.dropout if args.dropout != 0.0 else saved_args.get("dropout", 0.0)
    image_size = args.image_size or saved_args.get("image_size", 256)

    dataset = ChangeDetectionDataset(args.data_root, split=args.split, image_size=image_size, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_model(architecture=architecture, encoder_name=encoder, pretrained=False, attention=attention, dropout=dropout).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    confusion = torch.zeros((2, 2), dtype=torch.long)
    for inputs, masks in tqdm(loader, desc=f"Evaluating {args.split}"):
        inputs = inputs.to(device)
        masks = masks.to(device)
        with torch.no_grad():
            logits = model(inputs)
        confusion += confusion_from_logits(logits, masks, args.threshold)

    metrics = metrics_from_confusion(confusion)
    results = {
        "split": args.split,
        "threshold": args.threshold,
        "metrics": metrics,
        "confusion_matrix": confusion.tolist(),
        "error_analysis": {
            "false_positives": "Pixels predicted as change where ground truth is no-change.",
            "false_negatives": "Pixels predicted as no-change where ground truth is change.",
            "fp_pixels": metrics["false_positive_pixels"],
            "fn_pixels": metrics["false_negative_pixels"],
        },
    }

    save_json(results, output_dir / f"{args.split}_metrics.json")
    save_prediction_visualizations(model, dataset, device, output_dir, args.samples, args.threshold)
    print(results)
    print(f"Saved metrics and visualizations to {output_dir}")


if __name__ == "__main__":
    main()
