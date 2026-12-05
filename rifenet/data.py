"""Explicit JSON manifests keep dataset partitions and poison provenance auditable."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


class SegmentationDataset(Dataset):
    def __init__(self, manifest, classes, size=None, augment=False, palette=None, ignore=255):
        self.path = Path(manifest).resolve()
        self.records = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(self.records, list) or not self.records:
            raise ValueError("Manifest must be a nonempty list of image/mask records")
        self.classes, self.size, self.augment, self.ignore = classes, size, augment, ignore
        self.palette = json.loads(Path(palette).read_text()) if palette else None
        for row in self.records:
            for key in ("image", "mask"):
                if not (self.path.parent / row[key]).is_file():
                    raise FileNotFoundError(self.path.parent / row[key])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        row = self.records[i]
        with Image.open(self.path.parent / row["image"]) as source:
            image = source.convert("RGB")
        with Image.open(self.path.parent / row["mask"]) as source:
            mask = np.array(source)
        if mask.ndim == 3:
            if not self.palette:
                raise ValueError("RGB masks require --palette JSON with RGB-to-class entries")
            labels = np.full(mask.shape[:2], self.ignore, dtype=np.int64)
            for item in self.palette:
                labels[(mask[..., :3] == item["rgb"]).all(-1)] = item["id"]
            mask = labels
        if mask.shape != (image.height, image.width):
            raise ValueError("Image and mask sizes differ")
        if not np.all(((mask >= 0) & (mask < self.classes)) | (mask == self.ignore)):
            raise ValueError("Mask contains class IDs outside the configured class range")
        mask = Image.fromarray(mask.astype(np.int32))
        if self.size:
            # CLI size is height,width; Pillow expects width,height.
            image = image.resize(tuple(reversed(self.size)), Image.Resampling.BILINEAR)
            mask = mask.resize(tuple(reversed(self.size)), Image.Resampling.NEAREST)
        if self.augment:
            if random.random() < 0.5:
                image, mask = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                image, mask = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
        x = torch.from_numpy(np.array(image).transpose(2, 0, 1).copy()).float() / 255
        if self.augment and random.random() < 0.2:
            h, w = x.shape[-2:]
            eh, ew = max(1, h // 10), max(1, w // 10)
            y, z = random.randrange(h - eh + 1), random.randrange(w - ew + 1)
            x[:, y:y + eh, z:z + ew] = 0
        return x, torch.from_numpy(np.array(mask, dtype=np.int64).copy())


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
