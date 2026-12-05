"""RIFENet: Robust Invariant Feature Enhancement Network.

Wang et al., Remote Sensing 2023, 15, 3157.
See IMPLEMENTATION.md for equation mappings and module configuration.
"""
import torch
from torch import nn
from torch.nn import functional as F


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class Conv(nn.Sequential):
    def __init__(self, a, b, k=3, gelu=False):
        super().__init__(nn.Conv2d(a, b, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(b), nn.GELU() if gelu else nn.ReLU())


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(Conv(c, c), nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.body(x))


class WindowBlock(nn.Module):
    """Window MSA with relative position bias, cyclic shift and region/pad masks."""
    def __init__(self, c, window=7, shift=0, heads=4):
        super().__init__()
        self.window, self.shift, self.heads = window, shift, heads
        if c % heads:
            raise ValueError("Attention channels must be divisible by heads")
        self.norm1, self.norm2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.qkv, self.proj = nn.Linear(c, 3 * c), nn.Linear(c, c)
        self.mlp = nn.Sequential(nn.Linear(c, c * 4), nn.GELU(), nn.Linear(c * 4, c))
        self.bias = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        coords = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")).flatten(1)
        rel = coords[:, :, None] - coords[:, None, :]
        rel = rel.permute(1, 2, 0) + window - 1
        index = rel[..., 0] * (2 * window - 1) + rel[..., 1]
        self.register_buffer("index", index, persistent=False)
        nn.init.trunc_normal_(self.bias, std=0.02)

    def partition(self, x):
        b, h, w, c = x.shape
        m = self.window
        return x.reshape(b, h // m, m, w // m, m, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, m * m, c)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        b, h, w, c = x.shape
        m = self.window
        s = self.shift if min(h, w) > m else 0
        hp, wp = ((h + m - 1) // m) * m, ((w + m - 1) // m) * m
        z = F.pad(self.norm1(x), (0, 0, 0, wp - w, 0, hp - h))
        valid = torch.zeros((1, hp, wp, 1), device=x.device, dtype=x.dtype)
        valid[:, :h, :w] = 1
        regions = torch.zeros_like(valid)
        if s:
            for i, hs in enumerate((slice(0, -m), slice(-m, -s), slice(-s, None))):
                for j, ws in enumerate((slice(0, -m), slice(-m, -s), slice(-s, None))):
                    regions[:, hs, ws] = i * 3 + j
            z = torch.roll(z, (-s, -s), (1, 2))
            valid = torch.roll(valid, (-s, -s), (1, 2))
        tokens = self.partition(z)
        qkv = self.qkv(tokens).reshape(-1, m * m, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = (q * (c // self.heads) ** -0.5) @ k.transpose(-2, -1)
        attn = attn + self.bias[self.index].permute(2, 0, 1).unsqueeze(0)
        r = self.partition(regions).squeeze(-1)
        valid_keys = self.partition(valid).squeeze(-1)
        forbidden = (r[:, :, None] != r[:, None, :]) | (valid_keys[:, None, :] == 0)
        nw = r.shape[0]
        attn = attn.reshape(b, nw, self.heads, m * m, m * m)
        attn = attn.masked_fill(forbidden[None, :, None], -10000.0)
        attn = attn.reshape(-1, self.heads, m * m, m * m).softmax(-1)
        z = self.proj((attn @ v).transpose(1, 2).reshape(-1, m * m, c))
        z = z.reshape(b, hp // m, wp // m, m, m, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, c)
        if s:
            z = torch.roll(z, (s, s), (1, 2))
        x = x + z[:, :h, :w]
        return (x + self.mlp(self.norm2(x))).permute(0, 3, 1, 2).contiguous()


class TFEM(nn.Module):
    """Hybrid attention and two Swin blocks, equations (1)-(7)."""
    def __init__(self, c, window=7):
        super().__init__()
        d = c // 2
        self.local = Conv(c, d)
        self.global_proj = nn.Conv2d(c, d, 1)
        self.spatial = nn.Sequential(nn.Conv2d(d, d, 1), nn.BatchNorm2d(d), nn.Sigmoid())
        heads = next(n for n in (4, 2, 1) if d % n == 0)
        self.swin = nn.Sequential(WindowBlock(d, window, heads=heads),
                                  WindowBlock(d, window, window // 2, heads))
        self.fuse = Residual(c)

    def forward(self, x):
        local = self.local(x)
        local = local * self.spatial(local)
        local = local * (local.mean(1, keepdim=True) + local.amax(1, keepdim=True))
        # Preserve spatial variation for Swin; global pooled context is broadcast.
        global_x = self.global_proj(x + F.adaptive_avg_pool2d(x, 1))
        return self.fuse(torch.cat((local, self.swin(global_x)), 1))


class SFEM(nn.Module):
    """Coordinate structural attention with a channel gate, equations (8)-(16)."""
    def __init__(self, c, reduction=16):
        super().__init__()
        self.rx, self.ry, self.rz = Residual(c), Residual(c), Residual(c)
        self.z = nn.Conv2d(c, c, 1)
        mid = max(8, c // reduction)
        self.mix = nn.Sequential(nn.Conv2d(c, mid, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(mid), nn.SiLU())
        self.x_gate, self.y_gate = nn.Conv2d(mid, c, 1), nn.Conv2d(mid, c, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        z = self.z(F.adaptive_avg_pool2d(self.rz(x), 1)).sigmoid()
        zx = self.rx(x).mean(3, keepdim=True) * z
        zy = (self.ry(x).mean(2, keepdim=True) * z).transpose(2, 3)
        zx, zy = self.mix(torch.cat((zx, zy), 2)).split((h, w), 2)
        return x * self.x_gate(zx).sigmoid() * self.y_gate(zy).sigmoid().transpose(2, 3)


class Context(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.mask = nn.Conv2d(c, 1, 1)
        # LayerNorm on the 1x1 context supports batch size one.
        self.transform = nn.Sequential(nn.Conv2d(c, max(c // 4, 4), 1),
            nn.LayerNorm([max(c // 4, 4), 1, 1]), nn.ReLU(), nn.Conv2d(max(c // 4, 4), c, 1))

    def forward(self, x):
        weights = self.mask(x).flatten(2).softmax(-1)
        context = (x.flatten(2) @ weights.transpose(1, 2)).unsqueeze(-1)
        return x + self.transform(context)


class GFEM(nn.Module):
    """Shallow-to-deep hierarchical fusion and global context, equations (17)-(20)."""
    def __init__(self, channels, c=256):
        super().__init__()
        self.proj = nn.ModuleList(nn.Conv2d(a, c, 1) for a in channels)
        self.gates = nn.ModuleList(nn.Conv2d(2 * c, c, 1) for _ in channels[1:])
        self.refine = nn.ModuleList(Conv(c, c) for _ in channels[1:])
        self.context = nn.ModuleList(Context(c) for _ in channels)

    def forward(self, features):
        projected = [p(x) for p, x in zip(self.proj, features)]
        running = projected[0]
        results = [self.context[0](running)]
        for i, x in enumerate(projected[1:]):
            deeper = resize(x, running.shape[-2:])
            gate = self.gates[i](F.adaptive_avg_pool2d(torch.cat((running, deeper), 1), 1)).sigmoid()
            running = running + self.refine[i](deeper * gate)
            results.append(self.context[i + 1](resize(running, x.shape[-2:])))
        return results


class BlurDown(nn.Module):
    def __init__(self, c):
        super().__init__()
        k = torch.tensor([1., 2., 1.])
        self.register_buffer("kernel", (k[:, None] * k[None, :] / 16)[None, None].repeat(c, 1, 1, 1))
        self.c = c

    def forward(self, x):
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), self.kernel, stride=2, groups=self.c)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.main = nn.Sequential(Conv(c, c, 1, True), Conv(c, c, gelu=True),
                                  nn.ConvTranspose2d(c, c, 3, 2, 1, output_padding=1),
                                  Conv(c, c, gelu=True))
        self.skip = Conv(c, c, 1, True)

    def forward(self, x, size):
        return resize(self.main(x), size) + self.skip(resize(x, size))


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.main = nn.Sequential(Conv(c, c, 1, True), Conv(c, c, gelu=True), BlurDown(c), Conv(c, c, 1, True))
        self.skip = nn.Sequential(BlurDown(c), Conv(c, c, 1, True))

    def forward(self, x, size):
        return resize(self.main(x) + self.skip(x), size)


class MRSF(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.squeeze = nn.Sequential(nn.Conv2d(c, max(8, c // 4), 1), nn.Sigmoid())
        self.select = nn.Conv2d(max(8, c // 4), 2 * c, 1)

    def forward(self, a, b):
        n, c = a.shape[:2]
        weights = self.select(self.squeeze(F.adaptive_avg_pool2d(a + b, 1))).reshape(n, 2, c, 1, 1).softmax(1)
        return weights[:, 0] * a + weights[:, 1] * b


class MRFFM(nn.Module):
    """Two parallel resolution paths with cross-scale exchange and MRSF."""
    def __init__(self, c):
        super().__init__()
        self.up, self.down = Up(c), Down(c)
        self.high, self.low = Conv(c, c, gelu=True), Conv(c, c, gelu=True)
        self.fuse_h, self.fuse_l, self.output = MRSF(c), MRSF(c), MRSF(c)

    def forward(self, high, low):
        high0, low0 = self.high(high), self.low(low)
        h = self.fuse_h(high0, self.up(low0, high.shape[-2:]))
        l = self.fuse_l(low0, self.down(high0, low.shape[-2:]))
        return self.output(h, self.up(l, h.shape[-2:]))


class RIFENet(nn.Module):
    def __init__(self, num_classes, in_channels=3, base=64, fusion_channels=256, window=7,
                 texture=True, structure=True, global_features=True, multires=True):
        super().__init__()
        if num_classes < 2 or base < 8 or base % 2 or fusion_channels < 8:
            raise ValueError("Use >=2 classes, even base >=8, fusion_channels >=8")
        self.config = dict(num_classes=num_classes, in_channels=in_channels, base=base,
                           fusion_channels=fusion_channels, window=window, texture=texture,
                           structure=structure, global_features=global_features, multires=multires)
        channels = [base, 2 * base, 4 * base, 8 * base, 8 * base]
        self.stages, self.texture, self.structure = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        previous = in_channels
        for c, depth in zip(channels, (2, 2, 3, 3, 3)):
            self.stages.append(nn.Sequential(Conv(previous, c), *(Conv(c, c) for _ in range(depth - 1))))
            self.texture.append(TFEM(c, window) if texture else nn.Identity())
            self.structure.append(SFEM(c) if structure else nn.Identity())
            previous = c
        self.gfem = GFEM(channels, fusion_channels) if global_features else None
        self.projections = nn.ModuleList(nn.Conv2d(c, fusion_channels, 1) for c in channels) if not global_features else None
        self.multires = multires
        self.decoder = nn.ModuleList(MRFFM(fusion_channels) if multires else Conv(2 * fusion_channels, fusion_channels) for _ in range(4))
        self.heads = nn.ModuleList(nn.Conv2d(fusion_channels, num_classes, 1) for _ in range(5))
        self.splice_sm = Conv(4 * fusion_channels, fusion_channels, 1)
        self.splice = nn.Sequential(Conv(2 * fusion_channels, fusion_channels, 1), nn.Conv2d(fusion_channels, num_classes, 1))

    def forward(self, x):
        size = x.shape[-2:]
        if min(size) < 32:
            raise ValueError("Input height and width must be at least 32")
        features = []
        for i, (stage, texture, structure) in enumerate(zip(self.stages, self.texture, self.structure)):
            x = stage(x if i == 0 else F.max_pool2d(x, 2))
            # VGG backbone remains a standard sequential encoder.
            features.append(structure(texture(x)))
        features = self.gfem(features) if self.gfem is not None else [p(f) for p, f in zip(self.projections, features)]
        decoded = [None] * 5
        decoded[4] = features[4]
        for i in range(3, -1, -1):
            decoded[i] = self.decoder[i](features[i], decoded[i + 1]) if self.multires else self.decoder[i](torch.cat((features[i], resize(decoded[i + 1], features[i].shape[-2:])), 1))
        aux = [resize(head(f), size) for head, f in zip(self.heads, decoded)]
        aligned = [resize(f, decoded[0].shape[-2:]) for f in decoded]
        shallow_middle = self.splice_sm(torch.cat(aligned[:4], 1))
        fused = self.splice(torch.cat((shallow_middle, aligned[4]), 1))
        return {"logits": resize(fused, size), "aux": aux}
