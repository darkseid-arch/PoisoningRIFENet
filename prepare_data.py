"""Build synthetic smoke data or mix externally generated poison images."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def demo(args):
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for split, n in (("train", 4), ("val", 2), ("test", 2)):
        records = []
        for i in range(n):
            mask = np.zeros((args.size, args.size), np.uint8)
            mask[:, args.size // 3:2 * args.size // 3] = 1
            mask[args.size // 2:, 2 * args.size // 3:] = 2
            color = np.array([[50, 70, 120], [150, 160, 170], [70, 170, 60]])[mask]
            image = np.clip(color + rng.normal(0, 8, color.shape), 0, 255).astype(np.uint8)
            image_name, mask_name = f"{split}_{i}.png", f"{split}_{i}_mask.png"
            Image.fromarray(image).save(out / image_name)
            Image.fromarray(mask).save(out / mask_name)
            records.append(dict(image=image_name, mask=mask_name))
        write_json(out / f"{split}.json", records)


def mix(args):
    """Use pre-generated poison images; never present this as an attack generator."""
    source = Path(args.clean).resolve()
    records = json.loads(source.read_text(encoding="utf-8"))
    replacements = json.loads(Path(args.replacements).read_text(encoding="utf-8"))
    # Mapping keys are original image paths as written in the clean manifest;
    # values are absolute paths to externally generated poison images.
    if not 0 <= args.ratio <= 1 or not records:
        raise ValueError("Require nonempty records and a ratio in [0,1]")
    count = round(len(records) * args.ratio)
    selected = set(random.Random(args.seed).sample(range(len(records)), count))
    out_records = []
    for i, row in enumerate(records):
        clean_image = (source.parent / row["image"]).resolve()
        image = Path(replacements[row["image"]]).resolve() if i in selected else clean_image
        mask = (source.parent / row["mask"]).resolve()
        if not image.is_file() or not mask.is_file():
            raise FileNotFoundError(image if not image.is_file() else mask)
        with Image.open(image) as a, Image.open(clean_image) as b:
            if a.size != b.size:
                raise ValueError("Poison replacement must preserve image dimensions")
        out_records.append(dict(image=str(image), mask=str(mask), poisoned=i in selected,
                                clean_image=str(clean_image), attack=args.attack if i in selected else None))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, out_records)
    write_json(destination.with_suffix(".audit.json"), dict(seed=args.seed, requested_ratio=args.ratio,
        realized_ratio=count / len(records), poison_count=count, total=len(records), attack=args.attack,
        note="External poison images; original segmentation labels retained."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    d = commands.add_parser("demo")
    d.add_argument("--output", required=True)
    d.add_argument("--size", type=int, default=64)
    m = commands.add_parser("mix")
    m.add_argument("--clean", required=True)
    m.add_argument("--replacements", required=True)
    m.add_argument("--ratio", type=float, default=0.3)
    m.add_argument("--attack", required=True, help="Provenance label for the external attack")
    for p in (d, m):
        p.add_argument("--seed", type=int, default=42)
    m.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "demo":
        if args.size < 32:
            parser.error("Demo size must be at least 32")
        demo(args)
    else:
        mix(args)
