"""The SegResNet of MONAI's `brats_mri_segmentation` bundle (Myronenko 2018), written out so that the export needs
nothing but torch. The module names are the ones its weights are stored under; loading is strict."""

from torch import nn

from brain.upsample import Up2x


class Conv(nn.Module):
    def __init__(self, inputs, outputs, kernel=3, stride=1, bias=False):
        super().__init__()
        self.conv = nn.Conv3d(inputs, outputs, kernel, stride, kernel // 2, bias=bias)

    def forward(self, x):
        return self.conv(x)


class Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm1, self.norm2 = nn.GroupNorm(8, channels), nn.GroupNorm(8, channels)
        self.conv1, self.conv2 = Conv(channels, channels), Conv(channels, channels)

    def forward(self, x):
        y = self.conv1(nn.functional.relu(self.norm1(x)))
        return x + self.conv2(nn.functional.relu(self.norm2(y)))


class SegResNet(nn.Module):
    def __init__(self, inputs=4, outputs=3, filters=16, down=(1, 2, 2, 4)):
        super().__init__()
        self.convInit = Conv(inputs, filters)
        self.down_layers = nn.ModuleList(
            nn.Sequential(Conv(filters * 2 ** (i - 1), filters * 2**i, stride=2) if i else nn.Identity(), *[Block(filters * 2**i) for _ in range(n)])
            for i, n in enumerate(down)
        )
        widths = [filters * 2**i for i in range(len(down) - 1, 0, -1)]
        self.up_samples = nn.ModuleList(nn.Sequential(Conv(w, w // 2, kernel=1), Up2x()) for w in widths)
        self.up_layers = nn.ModuleList(nn.Sequential(Block(w // 2)) for w in widths)
        self.conv_final = nn.Sequential(nn.GroupNorm(8, filters), nn.ReLU(), Conv(filters, outputs, kernel=1, bias=True))

    def forward(self, x):
        x = self.convInit(x)
        kept = []
        for layer in self.down_layers:
            x = layer(x)
            kept.append(x)
        for up, layer, skip in zip(self.up_samples, self.up_layers, kept[-2::-1]):
            x = layer(up(x) + skip)
        return self.conv_final(x)
