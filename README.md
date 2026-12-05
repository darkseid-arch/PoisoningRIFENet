# RIFENet: Robust Invariant Feature Enhancement

Official PyTorch implementation of **Defending against Poisoning Attacks in Aerial Image Semantic Segmentation with Robust Invariant Feature Enhancement**, Zhen Wang, Buhong Wang, Chuanlei Zhang, Yaohui Liu and Jianxin Guo, *Remote Sensing*, 2023, 15(12), 3157. [Paper](https://doi.org/10.3390/rs15123157).

The model combines a VGG16-style encoder with texture enhancement (T-FEM), structural enhancement (S-FEM), global context enhancement (G-FEM), multi-resolution fusion (MR-FFM), and hierarchical deep supervision.

This repository provides the RIFENet model, training and evaluation scripts, inference tools, and data preparation utilities. Read [IMPLEMENTATION.md](IMPLEMENTATION.md) for module details and configuration, and [VALIDATION.md](VALIDATION.md) for software validation. Pretrained weights, dataset split lists, and experiment outputs are not bundled in this release.

## Installation

Use Python 3.10 or newer and PyTorch 2.2 or newer. A virtual environment is recommended.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

For CPU-only systems, install PyTorch first with `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. Install the appropriate PyTorch build for your CUDA environment when using a GPU.

## Quick start with synthetic data

These commands check the software pipeline. Synthetic scores have no scientific interpretation.

```bash
python prepare_data.py demo --output data/demo --size 64
python run.py train --train data/demo/train.json --val data/demo/val.json --classes 3 --output runs/demo --epochs 1 --batch-size 2 --base 8 --fusion-channels 8 --window 4 --device cpu
python run.py evaluate --manifest data/demo/test.json --checkpoint runs/demo/best.pt --output runs/demo/test.json --device cpu
python run.py predict --image data/demo/test_0.png --checkpoint runs/demo/best.pt --output predictions/test_0.png --tile 32 --overlap 8 --device cpu
```

`--base 8 --fusion-channels 8` is a reduced smoke-test model. The default model uses VGG16 channel widths `[64,128,256,512,512]` and 256 fusion channels. It is substantially larger.

## Dataset preparation

Each split is an explicit JSON list. Image and mask paths are resolved relative to the manifest file; absolute paths also work.

```json
[
  {"image": "images/tile_001.png", "mask": "labels/tile_001.png"},
  {"image": "images/tile_002.png", "mask": "labels/tile_002.png"}
]
```

Masks must contain integer class IDs `0..classes-1`. The default ignore ID is 255. Indexed PNG masks retain their numeric indices. RGB masks require a palette JSON supplied with `--palette`:

```json
[
  {"rgb": [0, 0, 0], "id": 0},
  {"rgb": [128, 0, 0], "id": 1}
]
```

Define the complete palette from the dataset documentation; colors omitted from it become ignored pixels. The example is illustrative, not an official UDD/UAVid mapping. No datasets are bundled or automatically downloaded. Set the class count after checking your annotations (the article lists six UDD categories and eight UAVid categories, including background).

Images are RGB floats in `[0,1]`. Optional resizing uses bilinear sampling for images and nearest neighbor sampling for labels. Paired flips, brightness changes and image-only random erasing are enabled for training. Random crop augmentation is not implemented. Maintain split membership explicitly and avoid overlapping scenes across splits.

## Training

Example UDD configuration using the article's 512x1024 training size:

```bash
python run.py train --train data/udd/train.json --val data/udd/val.json --classes 6 --size 512 1024 --batch-size 16 --epochs 2000 --lr 0.001 --output runs/udd
```

`--size` is **height width** and applies to both training and validation within the training command. Leave it unset to preserve input resolution; equal shapes are then needed inside each training batch. For native-resolution validation during training, use pre-resized training images, omit `--size`, and optionally enable `--tile 512 --overlap 64`. The paper resizes UAVid images to 1024x2048. Dataset split lists for the 20 repeated experimental runs are not bundled in this release.

Default optimization: SGD, learning rate 0.001, momentum 0.9, 2000 epochs, batch size 16, polynomial LR decay. Additional defaults are polynomial exponent 0.9, loss mixture 0.5, equal group weights, zero weight decay and gradient clipping at norm 10. Configure `--mix`, `--alpha`, `--power`, `--weight-decay`, and model widths as needed. GPU memory use is high at full resolution; choose a feasible batch size or smaller prepared image patches. BatchNorm training requires more than one value per channel; with 32x32 images use batch size >=2.

```bash
python run.py train --train data/udd/train.json --val data/udd/val.json --classes 6 --output runs/udd --epochs 2000 --size 512 1024 --resume runs/udd/last.pt
```

`--epochs` means total epochs, not additional epochs. Use the original training, loss, optimizer and augmentation options when resuming. Checkpoint architecture is restored automatically. Learning rate is recalculated from the requested total schedule; changing total epochs changes the schedule. Epoch-level random seeds support restart continuity on the same software/hardware; bitwise equivalence across platforms is not promised.

Outputs: `last.pt`, best validation-mIoU `best.pt`, `config.json`, and per-epoch `history.jsonl`. Existing run directories require `--resume`. Use `--no-texture`, `--no-structure`, `--no-global`, and `--no-multires` for component ablations.

## Evaluation and prediction

```bash
python run.py evaluate --manifest data/udd/test.json --checkpoint runs/udd/best.pt --tile 512 --overlap 64 --output runs/udd/test.json
python run.py predict --image data/udd/images/example.png --checkpoint runs/udd/best.pt --tile 512 --overlap 64 --output predictions/example.png
```

Evaluation reports PA, mPA, macro F1, mIoU, per-class IoU and the confusion matrix. Scores are fractions in `[0,1]`; multiply by 100 for percentages. Classes with zero denominators are omitted from that metric's macro average and represented by JSON `null` where applicable. Predictions are numeric class-ID PNGs, not color visualizations. Splice logits use independent sigmoid/BCE during training; inference uses the maximum logit for an exclusive semantic class label. Auxiliary heads use categorical cross entropy.

With `--tile 0`, evaluation uses a whole image. With a positive tile size, overlapping raw logits are averaged. Tiling changes global context and is an engineering option, not the exact whole-image protocol reported in the paper. Image dimensions need not be divisible by 16; whole-image dimensions must be at least 32. Tiled inference pads smaller inputs temporarily.

## Poisoning experiments

The paper evaluates six external methods: clean-label, back-gradient, generative, feature selection, transferable clean-label and concealed poisoning, with 30% poisoned training images. Their complete generation procedures are in the cited attack papers. Use **externally generated poison images** with the manifest utilities in this release; attack-generation programs are maintained separately.

To mix a deterministic 30% subset into an existing training manifest, create a replacement mapping from each clean image path as written in the manifest to an absolute poison-image path:

```json
{"images/tile_001.png": "/absolute/path/to/poison/tile_001.png"}
```

```bash
python prepare_data.py mix --clean data/udd/train.json --replacements data/udd/replacements.json --ratio 0.3 --attack clean-label-external --seed 42 --output data/udd/train_poison.json
```

Supply replacements for every potentially selected record. The tool checks dimensions, retains original masks and writes selection/provenance plus a separate audit JSON. The count is rounded to the nearest integer, so the realized ratio is recorded. It does not verify attack validity or perturbation bounds. For protocols involving changed labels, prepare the image/mask pairs externally and document that protocol instead.

Train an independent model on the clean manifest and another on the poisoned training manifest with identical settings. Evaluate both on the **same held-out clean test split** to measure training-time poisoning degradation. Evaluating a clean model only on perturbed test images measures a different threat model. Also report the attack implementation, model knowledge, constraints, poison IDs, seeds and class mapping. Published performance tables are not included as generated results.

## Citation

```bibtex
@article{wang2023rifenet,
  title={Defending against Poisoning Attacks in Aerial Image Semantic Segmentation with Robust Invariant Feature Enhancement},
  author={Wang, Zhen and Wang, Buhong and Zhang, Chuanlei and Liu, Yaohui and Guo, Jianxin},
  journal={Remote Sensing},
  volume={15},
  number={12},
  pages={3157},
  year={2023},
  doi={10.3390/rs15123157}
}
```

Choose an appropriate code license before a public release. The article's publication license does not automatically determine the software license.
