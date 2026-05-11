from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import DEFAULT_LABEL_REMAP, ChangeDetectionDataset
from model import build_model
from utils import (
    BCEDiceLoss,
    FocalDiceLoss,
    analyze_dataset_distribution,
    compute_batch_metrics,
    estimate_pos_weight,
    load_config,
    save_dataset_samples,
    save_json,
    set_seed,
)


def cfg_get(config: dict, section: str, key: str, default):
    return config.get(section, {}).get(key, default)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    use_amp: bool = True,
    max_batches: int | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    scaler = GradScaler(device.type, enabled=training and use_amp and device.type == "cuda")

    total_loss = 0.0
    metric_sums = {"iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    batches = 0

    for batch_index, (inputs, masks) in enumerate(tqdm(loader, leave=False), start=1):
        inputs = inputs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            with autocast(device_type=device.type, enabled=training and use_amp and device.type == "cuda"):
                logits = model(inputs)
                loss = criterion(logits, masks)

            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        metrics = compute_batch_metrics(logits.detach(), masks.detach())
        total_loss += loss.item()
        for key in metric_sums:
            metric_sums[key] += metrics[key]
        batches += 1

        if max_batches is not None and batch_index >= max_batches:
            break

    return {"loss": total_loss / batches, **{key: value / batches for key, value in metric_sums.items()}}


def parse_args() -> argparse.Namespace:
    config = load_config("config.yaml")
    parser = argparse.ArgumentParser(description="Train EO-SAR binary change detection model.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-root", default=cfg_get(config, "data", "root", "."))
    parser.add_argument("--output-dir", default=cfg_get(config, "train", "output_dir", "outputs"))
    parser.add_argument("--architecture", choices=["unet", "siamese_unet"], default=cfg_get(config, "model", "architecture", "unet"))
    parser.add_argument("--encoder", choices=["resnet34", "resnet50"], default=cfg_get(config, "model", "encoder", "resnet34"))
    parser.add_argument("--pretrained", action="store_true", default=cfg_get(config, "model", "pretrained", False))
    parser.add_argument("--no-pretrained", action="store_true", help="Override config and disable pretrained weights.")
    parser.add_argument("--attention", action="store_true", default=cfg_get(config, "model", "attention", False))
    parser.add_argument("--loss", choices=["bce_dice", "focal_dice"], default=cfg_get(config, "train", "loss", "bce_dice"))
    parser.add_argument("--image-size", type=int, default=cfg_get(config, "data", "image_size", 256))
    parser.add_argument("--epochs", type=int, default=cfg_get(config, "train", "epochs", 30))
    parser.add_argument("--batch-size", type=int, default=cfg_get(config, "train", "batch_size", 8))
    parser.add_argument("--lr", type=float, default=cfg_get(config, "train", "lr", 1e-4))
    parser.add_argument("--weight-decay", type=float, default=cfg_get(config, "train", "weight_decay", 1e-5))
    parser.add_argument("--dropout", type=float, default=cfg_get(config, "train", "dropout", 0.0))
    parser.add_argument("--num-workers", type=int, default=cfg_get(config, "data", "num_workers", 0))
    parser.add_argument("--pos-weight", type=float, default=cfg_get(config, "train", "pos_weight", None))
    parser.add_argument("--seed", type=int, default=cfg_get(config, "train", "seed", 42))
    parser.add_argument("--early-stopping-patience", type=int, default=cfg_get(config, "train", "early_stopping_patience", 5))
    parser.add_argument("--skip-data-analysis", action="store_true", default=False)
    parser.add_argument("--max-train-batches", type=int, default=None, help="Optional limit for quick smoke tests.")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Optional limit for quick smoke tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.pretrained = False if args.no_pretrained else args.pretrained
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_data_analysis:
        report_dir = output_dir / "data_report"
        analyze_dataset_distribution(args.data_root, report_dir, DEFAULT_LABEL_REMAP)
        sample_dataset = ChangeDetectionDataset(args.data_root, "train", args.image_size, augment=False)
        save_dataset_samples(sample_dataset, report_dir / "sample_visualization.png", samples=5)

    train_dataset = ChangeDetectionDataset(args.data_root, split="train", image_size=args.image_size, augment=True)
    val_dataset = ChangeDetectionDataset(args.data_root, split="val", image_size=args.image_size, augment=False)

    pos_weight_value = args.pos_weight if args.pos_weight is not None else estimate_pos_weight(train_dataset)
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(
        architecture=args.architecture,
        encoder_name=args.encoder,
        pretrained=args.pretrained,
        attention=args.attention,
        dropout=args.dropout,
    ).to(device)

    criterion: nn.Module = BCEDiceLoss(pos_weight=pos_weight) if args.loss == "bce_dice" else FocalDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_iou = -1.0
    no_improve_epochs = 0
    history: list[dict[str, float | int]] = []
    print(f"Device: {device}")
    print(
        f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)} | "
        f"pos_weight: {pos_weight_value:.3f} | remap: {DEFAULT_LABEL_REMAP}"
    )

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            max_batches=args.max_train_batches,
        )
        val_metrics = run_epoch(model, val_loader, criterion, device, max_batches=args.max_val_batches)
        scheduler.step(val_metrics["iou"])

        row = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_iou={val_metrics['iou']:.4f} val_f1={val_metrics['f1']:.4f}"
        )

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "best_iou": best_iou,
            "pos_weight": pos_weight_value,
            "label_remap": DEFAULT_LABEL_REMAP,
        }
        torch.save(checkpoint, output_dir / "last_model.pth")

        if val_metrics["iou"] > best_iou:
            best_iou = val_metrics["iou"]
            no_improve_epochs = 0
            checkpoint["best_iou"] = best_iou
            torch.save(checkpoint, output_dir / "best_model.pth")
            print(f"Saved new best model with IoU={best_iou:.4f}")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= args.early_stopping_patience:
                print(
                    f"Early stopping after {epoch} epochs, no improvement in val_iou for "
                    f"{args.early_stopping_patience} epochs."
                )
                break

    save_json(history, output_dir / "history.json")


if __name__ == "__main__":
    main()
