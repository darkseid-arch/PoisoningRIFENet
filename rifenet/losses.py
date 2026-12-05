import torch
from torch import nn
from torch.nn import functional as F


class HierarchicalLoss(nn.Module):
    """Eq. (30): one-vs-rest splice BCE plus grouped auxiliary CE."""
    def __init__(self, mix=0.5, alpha=(1., 1., 1.), ignore_index=255):
        super().__init__()
        if not 0 <= mix <= 1 or len(alpha) != 3 or min(alpha) < 0 or sum(alpha) <= 0:
            raise ValueError("Invalid hierarchical loss weights")
        self.mix, self.alpha, self.ignore = mix, tuple(alpha), ignore_index

    def forward(self, output, target):
        valid = target != self.ignore
        if not valid.any():
            return output["logits"].sum() * 0 + sum(a.sum() * 0 for a in output["aux"])
        classes = output["logits"].shape[1]
        clean = target.masked_fill(~valid, 0)
        onehot = F.one_hot(clean, classes).permute(0, 3, 1, 2).to(output["logits"].dtype)
        splice = F.binary_cross_entropy_with_logits(output["logits"], onehot, reduction="none")
        splice = (splice * valid[:, None]).sum() / (valid.sum() * classes)
        losses = [F.cross_entropy(a, target, ignore_index=self.ignore) for a in output["aux"]]
        groups = (losses[0], sum(losses[1:4]) / 3, losses[4])
        hierarchical = sum(a * loss for a, loss in zip(self.alpha, groups))
        return self.mix * splice + (1 - self.mix) * hierarchical
