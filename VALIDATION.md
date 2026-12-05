# Validation record

Checked on 2026-12-05 using Windows, Python 3.12.16, PyTorch 2.5.1+cpu, NumPy 2.3.5, Pillow 13.0.0 and pytest 9.2.0. Tests used CPU execution. No external model weights or real datasets were used.

## Automated tests

```text
python -m pytest -q
7 passed in 8.50s
```

Covered checks:

- Model output shapes and all trainable parameter gradients for 32x32 and 35x49 inputs, using a reduced-width network.
- Finite loss and finite gradients through all four enhancement/fusion components.
- Serialized checkpoint round-trip with identical evaluation logits.
- Zero loss and finite gradients for batches containing only ignored pixels.
- Confusion-matrix PA and mIoU against a manually calculated example.
- Shifted-window attention on padded dimensions and equal-input MRSF identity.
- RGB palette decoding and rejection of RGB masks without a palette.
- Sliding-window inference for smaller-than-tile and odd-sized images.
- External poison manifest selection count, metadata and original-label preservation. This tests data plumbing only; the synthetic replacement fixture is not a poisoning attack.

## Executed pipeline

Synthetic data were generated with `prepare_data.py demo --size 64`. The reduced model used base=8, fusion_channels=8, window=4, three classes, batch size 2, and seed 42.

1. One training epoch completed and wrote `last.pt`, `best.pt`, `config.json` and history.
2. A separate CLI process loaded `last.pt` with `--resume`, completed the second epoch and updated the checkpoint/history.
3. A separate evaluation process loaded `best.pt`, performed tiled test evaluation with tile=32 and overlap=8, and wrote JSON metrics.
4. A separate prediction process loaded `best.pt` and saved a 64x64 class-ID PNG.
5. The default model with six classes (86,544,145 parameters) completed evaluation-mode forward inference on a 1x3x32x48 tensor, producing finite logits of shape 1x6x32x48.

Reproduce the CLI pipeline using the README quick-start commands and then run the training command with `--epochs 2 --resume runs/demo/last.pt`. The checkpoint architecture is restored from its saved configuration.

All Python files passed AST parsing. All release text files were scanned for Chinese characters; none were found. The release archive excludes caches, local dependencies, datasets and generated checkpoints.

## Practical limits

This validation run covers software functionality on synthetic data. Full-width model training, CUDA operation, UDD/UAVid accuracy, poisoning resistance, the six referenced attack implementations, the 20-run statistics and publication-table values were not evaluated in this run. GitHub Actions is configured for future pushes; no remote CI run is claimed here. Module details and configuration are documented in IMPLEMENTATION.md.
