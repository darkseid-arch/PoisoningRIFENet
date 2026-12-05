# Model implementation

RIFENet accompanies Wang et al., Remote Sensing 2023, 15, 3157, DOI 10.3390/rs15123157. This document describes the modules and configuration included in this release.

| Component | Code | Implementation |
| --- | --- | --- |
| VGG16 encoder | RIFENet.stages | Five stages with convolution counts 2/2/3/3/3 and four inter-stage max pools. Default channels are 64/128/256/512/512. BatchNorm follows each convolution. |
| T-FEM, Eqs. (1)-(7) | TFEM, WindowBlock | Hybrid attention, regular and shifted window attention, relative position bias, LayerNorm, MLP and residual fusion. |
| S-FEM, Eqs. (8)-(16) | SFEM | Coordinate and channel descriptors calibrate structural features. |
| G-FEM, Eqs. (17)-(20) | GFEM, Context | Common-width projections, hierarchical fusion, spatial softmax-weighted global pooling and residual context transforms. |
| MR-FFM, Eqs. (21)-(26) | MRFFM, Up, Down, MRSF | Parallel resolution streams, residual upsampling, anti-alias downsampling and channel selection. |
| Hierarchical loss, Eqs. (27)-(30) | HierarchicalLoss | Auxiliary categorical cross entropy grouped by depth and splice-head binary cross entropy. |

## Texture feature enhancement

T-FEM projects its input into two equally sized channel branches. The local branch applies a 1x1/BatchNorm/sigmoid gate and channel mean-plus-max weighting. The Swin branch combines spatial features with broadcast global pooled context. Its default window size is 7, with four attention heads where the channel width permits, and an MLP expansion ratio of 4. Regular and shifted blocks mask shift boundaries and padded keys. Relative position bias uses a (2M-1)^2 table for window width M.

## Structural feature enhancement

S-FEM computes independent residual features for the X, Y and Z descriptors. Coordinate vectors are concatenated along the height axis after transposing the width descriptor, then split using the original height and width. The reduction ratio is 16, with at least eight bottleneck channels. The channel descriptor uses a 1x1 projection and sigmoid. The coordinate bottleneck uses a 3x3 convolution, BatchNorm and SiLU.

## Encoder and global feature fusion

The five VGG stages form a sequential backbone. Each stage also produces a T-FEM -> S-FEM enhanced skip feature. G-FEM projects all five scales to 256 channels by default. Deeper features are bilinearly aligned to a shallow running state, calibrated using pooled channel gates, and fused through convolution and residual addition. Each accumulated feature is returned to its native resolution for decoding. Context transforms use LayerNorm on 1x1 descriptors to support small batches.

## Multi-resolution decoding

Decoder streams use a common channel width. The upsampling path combines transposed convolution with a bilinear residual path. The downsampling path uses a normalized binomial blur kernel and stride-two sampling. MRSF produces two channel-wise weights with a softmax across branches. Four pairwise decoder modules restore resolution, and the deepest feature supplies the fifth supervised scale.

## Outputs and loss

The model returns final logits and five auxiliary logit maps. Auxiliary heads use categorical cross entropy. The splice head uses independent sigmoid probabilities through binary cross entropy with logits. For exclusive semantic labels, inference selects the class with the maximum logit.

The shallow group uses stage 1; the middle group averages stages 2-4; the deep group uses stage 5. Shallow and middle decoder features are concatenated and projected, then combined with the deepest feature for the splice head. Default loss settings are:

    total = lambda * splice_BCE + (1 - lambda) * sum(alpha[group] * group_CE)
    lambda = 0.5
    alpha = (1.0, 1.0, 1.0)

These settings are configurable through --mix and --alpha. Ignored pixels are excluded from all loss terms.

## Training and evaluation configuration

Training defaults are SGD with momentum 0.9, learning rate 0.001, 2000 epochs and batch size 16. Polynomial power is 0.9, weight decay is zero, and gradient norm clipping is 10. Modules use their PyTorch default initialization; pretrained weights are not loaded automatically. Images are RGB floats in [0,1]. Training augmentation includes paired flips, brightness changes and image-only random erasing.

Whole-image inference preserves full spatial context. Optional sliding-window inference averages overlapping logits and changes the context available to each prediction. Record the inference mode and configuration values with experimental results.

## Release contents

The release includes model code, training, checkpoint resumption, evaluation, prediction, tests, and manifest preparation utilities. Dataset split lists, pretrained weights, attack-generation programs, and experiment outputs are not bundled. The manifest mixer accepts externally generated poison images and retains the original segmentation labels. See README.md for the poisoning experiment workflow and VALIDATION.md for checks executed on this release.
