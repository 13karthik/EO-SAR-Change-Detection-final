from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
DEFAULT_LABEL_REMAP = {0: 0, 1: 0, 2: 1, 3: 1}


def find_split_dir(root: str | Path, split: str) -> Path:
    root_path = Path(root)
    split_path = root_path / split
    if split_path.exists():
        return split_path
    if root_path.name.lower() == split.lower() and root_path.exists():
        return root_path
    raise FileNotFoundError(f"Could not find split directory: {split_path}")


def find_child_dir(split_dir: Path, candidates: Iterable[str]) -> Path:
    children = {path.name.lower(): path for path in split_dir.iterdir() if path.is_dir()}
    for candidate in candidates:
        match = children.get(candidate.lower())
        if match is not None:
            return match
    raise FileNotFoundError(f"None of {list(candidates)} found under {split_dir}. Found: {sorted(children)}")


def resolve_split_folders(root: str | Path, split: str) -> tuple[Path, Path, Path]:
    split_dir = find_split_dir(root, split)
    pre_dir = find_child_dir(split_dir, ("pre", "pre-event", "pre_event", "before"))
    post_dir = find_child_dir(split_dir, ("post", "post-event", "post_event", "after"))
    mask_dir = find_child_dir(split_dir, ("mask", "masks", "target", "targets", "label", "labels"))
    return pre_dir, post_dir, mask_dir


def index_image_files(directory: Path) -> dict[str, Path]:
    return {
        path.name: path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def matched_triplets(root: str | Path, split: str) -> list[tuple[Path, Path, Path]]:
    pre_dir, post_dir, mask_dir = resolve_split_folders(root, split)
    pre_files = index_image_files(pre_dir)
    post_files = index_image_files(post_dir)
    mask_files = index_image_files(mask_dir)

    names = sorted(set(pre_files) & set(post_files) & set(mask_files))
    if not names:
        raise RuntimeError(f"No matched filenames found in {pre_dir}, {post_dir}, and {mask_dir}")

    skipped_post = sorted(set(pre_files) - set(post_files))[:5]
    skipped_mask = sorted(set(pre_files) - set(mask_files))[:5]
    if skipped_post or skipped_mask:
        print(f"Warning: skipped unmatched files. missing_post={skipped_post}, missing_mask={skipped_mask}")

    return [(pre_files[name], post_files[name], mask_files[name]) for name in names]


def remap_mask(mask: np.ndarray, label_remap: dict[int, int] | None = None) -> np.ndarray:
    """Map original damage labels into binary no-change/change labels."""
    label_remap = DEFAULT_LABEL_REMAP if label_remap is None else label_remap
    output = np.zeros(mask.shape, dtype=np.float32)
    for original_label, new_label in label_remap.items():
        output[mask == int(original_label)] = float(new_label)
    return output


def load_rgb(path: str | Path, image_size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image_size is not None:
            image = image.resize(image_size, Image.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0


def load_mask(
    path: str | Path,
    image_size: tuple[int, int] | None = None,
    label_remap: dict[int, int] | None = None,
) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("L")
        if image_size is not None:
            image = image.resize(image_size, Image.NEAREST)
        mask = np.asarray(image, dtype=np.uint8)
    return remap_mask(mask, label_remap)


def normalize_image(
    image: np.ndarray,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> np.ndarray:
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    return (image - mean_arr) / std_arr


def _apply_color_jitter(image: np.ndarray, brightness: float, contrast: float, saturation: float, hue: float) -> np.ndarray:
    # Simple color jitter implementation
    image = image * brightness
    image = (image - 0.5) * contrast + 0.5
    # Saturation and hue are more complex, skip for now or implement if needed
    return np.clip(image, 0, 1)


class ChangeDetectionDataset(Dataset):
    """
    Dataset for paired EO-SAR binary change detection.

    It follows the fixed train/val/test folders and only matches files that
    exist with the same filename in pre, post, and mask folders.
    """

    def __init__(
        self,
        root: str | Path = ".",
        split: str = "train",
        image_size: int | tuple[int, int] = 256,
        augment: bool = False,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        label_remap: dict[int, int] | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.augment = augment
        self.mean = mean
        self.std = std
        self.label_remap = DEFAULT_LABEL_REMAP if label_remap is None else label_remap
        self.image_size = (image_size, image_size) if isinstance(image_size, int) else image_size
        self.samples = matched_triplets(self.root, split)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        pre_path, post_path, mask_path = self.samples[index]
        pre = load_rgb(pre_path, self.image_size)
        post = load_rgb(post_path, self.image_size)
        mask = load_mask(mask_path, self.image_size, self.label_remap)

        if self.augment:
            pre, post, mask = self._augment(pre, post, mask)

        pre = normalize_image(pre, self.mean, self.std)
        post = normalize_image(post, self.mean, self.std)
        stacked = np.concatenate([pre, post], axis=2)

        input_tensor = torch.from_numpy(stacked.transpose(2, 0, 1)).float()
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
        return input_tensor, mask_tensor

    @staticmethod
    def _augment(pre: np.ndarray, post: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Spatial transforms are applied identically to both dates and the mask.
        if random.random() < 0.5:
            pre = np.flip(pre, axis=1)
            post = np.flip(post, axis=1)
            mask = np.flip(mask, axis=1)
        if random.random() < 0.5:
            pre = np.flip(pre, axis=0)
            post = np.flip(post, axis=0)
            mask = np.flip(mask, axis=0)

        rotations = random.randint(0, 3)
        if rotations:
            pre = np.rot90(pre, rotations, axes=(0, 1))
            post = np.rot90(post, rotations, axes=(0, 1))
            mask = np.rot90(mask, rotations, axes=(0, 1))

        # Color jitter for pre and post images
        if random.random() < 0.5:
            brightness = random.uniform(0.8, 1.2)
            contrast = random.uniform(0.8, 1.2)
            saturation = random.uniform(0.8, 1.2)
            hue = random.uniform(-0.1, 0.1)
            pre = _apply_color_jitter(pre, brightness, contrast, saturation, hue)
            post = _apply_color_jitter(post, brightness, contrast, saturation, hue)

        # Gaussian noise
        if random.random() < 0.3:
            noise_std = random.uniform(0.01, 0.05)
            pre = np.clip(pre + np.random.normal(0, noise_std, pre.shape), 0, 1)
            post = np.clip(post + np.random.normal(0, noise_std, post.shape), 0, 1)

        return np.ascontiguousarray(pre), np.ascontiguousarray(post), np.ascontiguousarray(mask)

    def get_raw_sample(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pre_path, post_path, mask_path = self.samples[index]
        return (
            load_rgb(pre_path, self.image_size),
            load_rgb(post_path, self.image_size),
            load_mask(mask_path, self.image_size, self.label_remap),
        )
