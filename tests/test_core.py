import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from rifenet import RIFENet
from rifenet.data import SegmentationDataset
from rifenet.losses import HierarchicalLoss
from rifenet.metrics import Confusion
from rifenet.model import WindowBlock, MRSF
from run import sliding_logits

torch.set_num_threads(2)


@pytest.mark.parametrize("shape", [(32, 32), (35, 49)])
def test_model_backward_and_checkpoint(shape, tmp_path):
    torch.manual_seed(1)
    model = RIFENet(3, base=8, fusion_channels=8, window=4)
    image = torch.rand(2, 3, *shape)
    target = torch.randint(0, 3, (2, *shape))
    target[:, :3] = 255
    output = model(image)
    assert output["logits"].shape == (2, 3, *shape)
    assert len(output["aux"]) == 5
    loss = HierarchicalLoss()(output, target)
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
    model.eval()
    path = tmp_path / "model.pt"
    torch.save(dict(config=model.config, weights=model.state_dict()), path)
    state = torch.load(path, weights_only=True)
    restored = RIFENet(**state["config"]).eval()
    restored.load_state_dict(state["weights"])
    with torch.no_grad():
        torch.testing.assert_close(model(image)["logits"], restored(image)["logits"])


def test_ignore_and_metrics():
    logits = torch.randn(1, 3, 4, 5, requires_grad=True)
    out = dict(logits=logits, aux=[logits] * 5)
    loss = HierarchicalLoss()(out, torch.full((1, 4, 5), 255))
    loss.backward()
    assert loss.item() == 0 and torch.isfinite(logits.grad).all()
    m = Confusion(2)
    m.update(torch.tensor([0, 1, 1, 0]), torch.tensor([0, 0, 1, 255]))
    scores = m.compute()
    assert scores["PA"] == pytest.approx(2 / 3)
    assert scores["mIoU"] == pytest.approx(0.5)


def test_attention_and_selection():
    block = WindowBlock(8, window=4, shift=2, heads=2)
    x = torch.randn(2, 8, 7, 11, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    fusion = MRSF(8)
    a = torch.randn(2, 8, 7, 11)
    torch.testing.assert_close(fusion(a, a), a)


def test_palette_and_labels(tmp_path):
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[:, 16:] = [255, 0, 0]
    Image.fromarray(rgb).save(tmp_path / "image.png")
    Image.fromarray(rgb).save(tmp_path / "mask.png")
    manifest = tmp_path / "data.json"
    manifest.write_text(json.dumps([dict(image="image.png", mask="mask.png")]))
    palette = tmp_path / "palette.json"
    palette.write_text(json.dumps([dict(rgb=[0, 0, 0], id=0), dict(rgb=[255, 0, 0], id=1)]))
    x, y = SegmentationDataset(manifest, 2, palette=palette)[0]
    assert x.shape == (3, 32, 32) and set(y.unique().tolist()) == {0, 1}
    with pytest.raises(ValueError, match="palette"):
        SegmentationDataset(manifest, 2)[0]


def test_sliding_small_and_odd():
    model = RIFENet(3, base=8, fusion_channels=8, window=4).eval()
    with torch.no_grad():
        for h, w in ((17, 23), (43, 59)):
            logits = sliding_logits(model, torch.rand(1, 3, h, w), tile=32, overlap=8)
            assert logits.shape == (1, 3, h, w) and torch.isfinite(logits).all()


def test_external_poison_mix(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "prepare_data.py"), "demo", "--output", str(tmp_path)], check=True)
    records = json.loads((tmp_path / "train.json").read_text())
    replacements = {r["image"]: str(tmp_path / r["image"]) for r in records}
    (tmp_path / "replacements.json").write_text(json.dumps(replacements))
    subprocess.run([sys.executable, str(root / "prepare_data.py"), "mix", "--clean", str(tmp_path / "train.json"),
        "--replacements", str(tmp_path / "replacements.json"), "--attack", "synthetic-test-only",
        "--output", str(tmp_path / "poison.json")], check=True)
    rows = json.loads((tmp_path / "poison.json").read_text())
    assert sum(r["poisoned"] for r in rows) == 1
    assert all(Path(row["mask"]).name == orig["mask"] for row, orig in zip(rows, records))
