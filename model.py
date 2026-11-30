"""VPFEM E18 inference model. See THIRD_PARTY_NOTICES.md for backbone credits."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CKPT, WEIGHT_SHA, require


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class ResNet(nn.Module):

    def __init__(self, block, layers, num_classes=1):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(conv1x1(self.inplanes, planes * block.expansion, stride), nn.BatchNorm2d(planes * block.expansion))
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        layers.extend((block(self.inplanes, planes) for _ in range(1, blocks)))
        return nn.Sequential(*layers)


class LocalPolynomialK(nn.Module):
    """Polynomial mixing on a k-by-k window, preserving spatial resolution."""

    def __init__(self, c, k, hidden=32):
        super().__init__()
        self.k = k
        self.down = nn.Conv2d(c, hidden, 1)
        self.norm = nn.GroupNorm(1, hidden)
        self.wh = nn.Conv2d(hidden, hidden, 1)
        self.ws = nn.Conv2d(hidden, hidden, 1)
        self.coeff = nn.Linear(hidden, hidden * 2)
        self.up = nn.Conv2d(hidden, c, 1)
        self.gain = nn.Parameter(torch.tensor(0.10033535))

    def forward(self, x):
        z = self.norm(self.down(x))
        h = F.gelu(self.wh(z)).tanh()
        a = self.coeff(z.mean((2, 3))).tanh().reshape(x.shape[0], 2, -1, 1, 1)
        pad = ((self.k - 1) // 2, self.k // 2)
        first = F.avg_pool2d(F.pad(h, pad + pad, mode='replicate'), self.k, 1)
        second = F.avg_pool2d(F.pad(h.square(), pad + pad, mode='replicate'), self.k, 1)
        delta = self.up(self.ws(z).sigmoid() * (a[:, 0] * first + a[:, 1] * second))
        ratio = x.flatten(1).norm(dim=1) / delta.flatten(1).norm(dim=1).clamp_min(1e-06)
        return x + 0.1 * self.gain.tanh() * ratio.clamp_max(1.0).view(-1, 1, 1, 1) * delta


class ChromaResidual(nn.Module):
    """Refine Low3 using a bounded RGB chroma residual, sharing weights across the two regions."""

    def __init__(self):
        super().__init__()
        self.rgb = nn.Conv2d(3, 8, 1, bias=False)
        self.spatial = nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False)
        self.proj = nn.Conv2d(8, 3, 1, bias=False)
        self.gain = nn.Parameter(torch.tensor(-2.0))

    def forward(self, low, rgb):
        color = rgb - rgb.mean(dim=1, keepdim=True)
        response = self.proj(F.gelu(self.spatial(self.rgb(color))))
        return low + 0.05 * self.gain.sigmoid() * response


class DualPatchMerge(nn.Module):
    """Merge the two selected regions with the K2 region as the residual reference."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(6, 3, 1, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            for c in range(3):
                self.conv.weight[c, c, 0, 0] = 1.0
        self.mix = nn.Parameter(torch.tensor(-2.0))

    def forward(self, k2, k4):
        delta = self.conv(torch.cat((k2, k4), 1)) - k2
        return k2 + 0.1 * self.mix.sigmoid() * delta


class HaarHighFrequency(nn.Module):
    """Sum the three signed Haar detail bands and return to the input resolution."""

    def __init__(self, channels: int):
        super().__init__()
        hl = torch.tensor([[1.0, 1.0], [-1.0, -1.0]]) * 0.5
        lh = torch.tensor([[1.0, -1.0], [1.0, -1.0]]) * 0.5
        hh = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]) * 0.5
        filters = torch.stack([hl, lh, hh], dim=0).view(3, 1, 2, 2)
        filters = filters.repeat(channels, 1, 1, 1)
        self.channels = channels
        self.register_buffer('filters', filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        high = F.conv2d(x, self.filters, stride=2, groups=c)
        high = high.view(b, c, 3, high.shape[-2], high.shape[-1]).sum(dim=2)
        return F.interpolate(high, size=(h, w), mode='nearest')


class WaveletDynamicEnhancer(nn.Module):
    """Modulate a depthwise value response with weights inferred from local Haar details."""

    def __init__(self, dim: int):
        super().__init__()
        self.value_dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.query_dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.haar_high = HaarHighFrequency(dim)
        self.high_proj = nn.Sequential(nn.Conv2d(dim, dim * 2, kernel_size=1), nn.GELU(), nn.Conv2d(dim * 2, dim, kernel_size=1), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = self.value_dw(x)
        query = self.query_dw(x)
        high = self.haar_high(query)
        weight = self.high_proj(high)
        return value * weight


def bounded_delta(x, d):
    ratio = x.flatten(1).norm(dim=1) / d.flatten(1).norm(dim=1).clamp_min(1e-06)
    return d * ratio.clamp_max(1.0).view(-1, 1, 1, 1)


class ParallelK24WDE(nn.Module):
    """Residual fusion for the two polynomial branches and a wavelet response supplied by wave()."""

    def __init__(self, c):
        super().__init__()
        self.k2 = LocalPolynomialK(c, 2)
        self.k4 = LocalPolynomialK(c, 4)
        self.wde = WaveletDynamicEnhancer(c)
        self.weights = nn.Parameter(torch.zeros(3))
        self.gain = nn.Parameter(torch.tensor(0.10033535))

    def forward(self, x):
        w = self.weights.softmax(0)
        return x + w[0] * (self.k2(x) - x) + w[1] * (self.k4(x) - x) + w[2] * 0.1 * self.gain.tanh() * bounded_delta(x, self.wave(x))


class ParallelK24WDESobel(ParallelK24WDE):
    """Compute a spatial Sobel gate for the wavelet branch only."""

    def __init__(self, c):
        super().__init__(c)
        self.register_buffer('sx', torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3))
        self.register_buffer('sy', self.sx.transpose(2, 3).clone())
        self.edge_gate = nn.Conv2d(1, 1, 1)
        nn.init.zeros_(self.edge_gate.weight)
        nn.init.zeros_(self.edge_gate.bias)

    def wave(self, x):
        gray = x.mean(1, keepdim=True)
        gx = F.conv2d(gray, self.sx, padding=1)
        gy = F.conv2d(gray, self.sy, padding=1)
        edge = (gx.square() + gy.square() + 1e-06).sqrt()
        edge = edge / edge.mean((2, 3), keepdim=True).clamp_min(1e-06)
        return self.wde(x) * (2 * self.edge_gate(edge).sigmoid())


class VPFEM(nn.Module):
    """ResNet-50 detector: two selected regions, one backbone, one real-positive logit."""

    def __init__(self):
        super().__init__()
        self.backbone = ResNet(Bottleneck, [3, 4, 6, 3], num_classes=1)
        self.color = ChromaResidual()
        self.merge = DualPatchMerge()
        self.dypom = ParallelK24WDESobel(64)

    def forward(self, x):
        low2, rgb2, low4, rgb4 = x.split(3, dim=1)
        p2 = self.color(low2, rgb2)
        p4 = self.color(low4, rgb4)
        selected = self.merge(p2, p4)
        b = self.backbone
        h = b.conv1(selected)
        h = b.bn1(h)
        h = b.relu(h)
        h = b.maxpool(h)
        h = self.dypom(h)
        h = b.layer1(h)
        h = b.layer2(h)
        h = b.layer3(h)
        h = b.layer4(h)
        h = b.avgpool(h)
        h = h.flatten(1)
        return b.fc(h)


FrozenDetector = VPFEM


def load_e18(path=CKPT, device="cpu"):
    """Load the released detector, checking the file digest and all tensor keys."""
    require(path, WEIGHT_SHA)
    state = torch.load(path, map_location="cpu", weights_only=True)
    detector = VPFEM()
    detector.load_state_dict(state, strict=True)
    if any(not torch.isfinite(v).all() for v in state.values() if v.is_floating_point()):
        raise ValueError("Nonfinite model state")
    return detector.eval().to(device)
