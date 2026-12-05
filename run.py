"""Train, evaluate and predict using RIFENet. Run each subcommand with --help."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from rifenet import RIFENet
from rifenet.data import SegmentationDataset, seed_worker
from rifenet.losses import HierarchicalLoss
from rifenet.metrics import Confusion


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def load_checkpoint(path, device):
    # Checkpoints produced here contain tensors and primitive metadata only.
    return torch.load(path, map_location=device, weights_only=True)


def make_loader(args, manifest, classes, training=False):
    data = SegmentationDataset(manifest, classes, args.size, training, args.palette, args.ignore)
    generator = torch.Generator().manual_seed(args.seed)
    return DataLoader(data, batch_size=args.batch_size if training else 1, shuffle=training,
                      num_workers=args.workers, worker_init_fn=seed_worker, generator=generator)


@torch.no_grad()
def sliding_logits(model, image, tile=512, overlap=64):
    """Average overlapping tile logits without resizing the source image."""
    if tile < 32 or overlap < 0 or overlap >= tile:
        raise ValueError("Require tile >=32 and 0 <= overlap < tile")
    h, w = image.shape[-2:]
    def starts(length):
        return sorted(set(list(range(0, max(length - tile, 0) + 1, tile - overlap)) + [max(length - tile, 0)]))
    accum = image.new_zeros((1, model.config["num_classes"], h, w))
    count = image.new_zeros((1, 1, h, w))
    for y in starts(h):
        for x in starts(w):
            patch = image[:, :, y:y + tile, x:x + tile]
            ph, pw = patch.shape[-2:]
            patch = torch.nn.functional.pad(patch, (0, max(32 - pw, 0), 0, max(32 - ph, 0)), mode="replicate")
            logits = model(patch)["logits"][:, :, :ph, :pw]
            accum[:, :, y:y + ph, x:x + pw] += logits
            count[:, :, y:y + ph, x:x + pw] += 1
    return accum / count


@torch.no_grad()
def evaluate(model, loader, device, ignore, tile=0, overlap=64):
    model.eval()
    metrics = Confusion(model.config["num_classes"], ignore)
    for image, target in loader:
        image = image.to(device)
        logits = sliding_logits(model, image, tile, overlap) if tile else model(image)["logits"]
        metrics.update(logits.argmax(1), target)
    return metrics.compute()


def train(args):
    out = Path(args.output)
    if (out / "last.pt").exists() and not args.resume:
        raise FileExistsError("Output already contains a run; use a new directory or --resume")
    out.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    checkpoint = load_checkpoint(args.resume, args.device) if args.resume else None
    config = checkpoint["model_config"] if checkpoint else dict(num_classes=args.classes, base=args.base,
        fusion_channels=args.fusion_channels, window=args.window, texture=not args.no_texture,
        structure=not args.no_structure, global_features=not args.no_global, multires=not args.no_multires)
    if config["num_classes"] != args.classes:
        raise ValueError("Checkpoint class count differs from --classes")
    model = RIFENet(**config).to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    loss_fn = HierarchicalLoss(args.mix, args.alpha, args.ignore)
    start, best = 0, -1.
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start, best = checkpoint["epoch"] + 1, checkpoint["best_mIoU"]
    if start >= args.epochs:
        raise ValueError("--epochs must exceed the checkpoint epoch")
    train_loader = make_loader(args, args.train, args.classes, True)
    val_loader = make_loader(args, args.val, args.classes)
    save_json(out / "config.json", {**vars(args), "model_config": config})
    for epoch in range(start, args.epochs):
        # Per-epoch seed also makes augmentation/shuffle resumable at epoch boundaries.
        seed_all(args.seed + epoch)
        train_loader.generator.manual_seed(args.seed + epoch)
        model.train()
        total, seen = 0., 0
        for step, (image, target) in enumerate(train_loader):
            image, target = image.to(args.device), target.to(args.device)
            progress = (epoch + step / len(train_loader)) / args.epochs
            lr = args.lr * (1 - progress) ** args.power
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(image), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
            total += loss.item() * image.shape[0]
            seen += image.shape[0]
        scores = evaluate(model, val_loader, args.device, args.ignore, args.tile, args.overlap)
        improved = scores["mIoU"] is not None and scores["mIoU"] > best
        if improved:
            best = scores["mIoU"]
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), model_config=config,
                     epoch=epoch, best_mIoU=best, arguments=vars(args))
        torch.save(state, out / "last.pt")
        if improved:
            torch.save(state, out / "best.pt")
        record = dict(epoch=epoch + 1, loss=total / seen, lr=lr, **scores)
        with (out / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)


def restore(args):
    checkpoint = load_checkpoint(args.checkpoint, args.device)
    model = RIFENet(**checkpoint["model_config"]).to(args.device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--train", required=True)
    tr.add_argument("--val", required=True)
    tr.add_argument("--classes", type=int, required=True)
    tr.add_argument("--output", required=True)
    tr.add_argument("--epochs", type=int, default=2000)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--lr", type=float, default=0.001)
    tr.add_argument("--weight-decay", type=float, default=0.)
    tr.add_argument("--power", type=float, default=0.9)
    tr.add_argument("--base", type=int, default=64)
    tr.add_argument("--fusion-channels", type=int, default=256)
    tr.add_argument("--window", type=int, default=7)
    tr.add_argument("--mix", type=float, default=0.5)
    tr.add_argument("--alpha", type=float, nargs=3, default=[1., 1., 1.])
    tr.add_argument("--resume")
    for name in ("texture", "structure", "global", "multires"):
        tr.add_argument("--no-" + name, action="store_true")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--manifest", required=True)
    ev.add_argument("--output", default="metrics.json")
    pr = sub.add_parser("predict")
    pr.add_argument("--image", required=True)
    pr.add_argument("--output", required=True)
    for p in (tr, ev):
        p.add_argument("--size", nargs=2, type=int, metavar=("HEIGHT", "WIDTH"))
        p.add_argument("--palette")
        p.add_argument("--ignore", type=int, default=255)
        p.add_argument("--workers", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
    for p in (tr, ev, pr):
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--tile", type=int, default=0)
        p.add_argument("--overlap", type=int, default=64)
    for p in (ev, pr):
        p.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    if args.command == "train":
        if args.epochs < 1 or args.batch_size < 1:
            parser.error("epochs and batch size must be positive")
        train(args)
    elif args.command == "evaluate":
        model = restore(args)
        scores = evaluate(model, make_loader(args, args.manifest, model.config["num_classes"]), args.device,
                          args.ignore, args.tile, args.overlap)
        save_json(args.output, scores)
        print(json.dumps(scores))
    else:
        model = restore(args)
        with Image.open(args.image) as source:
            image = torch.from_numpy(np.array(source.convert("RGB")).transpose(2, 0, 1).copy()).float()[None].to(args.device) / 255
        with torch.no_grad():
            logits = sliding_logits(model, image, args.tile, args.overlap) if args.tile else model(image)["logits"]
            prediction = logits.argmax(1)[0].cpu().numpy()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(prediction.astype(np.uint8 if model.config["num_classes"] <= 256 else np.uint16)).save(args.output)


if __name__ == "__main__":
    main()
