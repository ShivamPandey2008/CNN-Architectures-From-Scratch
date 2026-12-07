import torch
import torch.nn as nn



# ConvNeXt
#
# ConvNeXt is a modern CNN architecture.
# It modernizes the ResNet design using ideas that became
# popular with Vision Transformers.
#
# Important:
# ConvNeXt is still a pure CNN.
# It does NOT use self-attention.
#
# ConvNeXt block:
#
# Input
#   ↓
# 7×7 Depthwise Conv
#   ↓
# LayerNorm
#   ↓
# 1×1 Conv
#   ↓
# GELU
#   ↓
# 1×1 Conv
#   ↓
# Layer Scale
#   ↓
# Residual Connection
#   ↓
# Output
#
# The 7×7 depthwise convolution provides a large
# spatial receptive field.
#
# The 1×1 layers perform channel mixing.
#
# Expansion:
#
# C → 4C → C
#
# Example:
#
# 96 → 384 → 96
#
# ConvNeXt uses:
# - Depthwise convolution.
# - Large 7×7 kernel.
# - LayerNorm.
# - GELU.
# - Residual connections.
# - Layer scaling.
#
# ConvNeXt-Tiny:
#
# Depths = 3 → 3 → 9 → 3
#
# Dimensions = 96 → 192 → 384 → 768
#
# What to remember:
# ConvNeXt = Modernized ResNet + 7×7 Depthwise Conv
#            + LayerNorm + GELU.

class LayerNorm2d(nn.Module):

    def __init__(self, channels, eps=1e-6):
        super().__init__()

        self.norm = nn.LayerNorm(
            channels,
            eps=eps
        )

    def forward(self, x):

        x = x.permute(0, 2, 3, 1)

        x = self.norm(x)

        x = x.permute(0, 3, 1, 2)

        return x


class ConvNeXtBlock(nn.Module):

    def __init__(
        self,
        channels,
        expansion=4,
        layer_scale=1e-6
    ):
        super().__init__()

        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=7,
            padding=3,
            groups=channels
        )

        self.norm = nn.LayerNorm(channels)

        self.pw1 = nn.Linear(
            channels,
            channels * expansion
        )

        self.act = nn.GELU()

        self.pw2 = nn.Linear(
            channels * expansion,
            channels
        )

        self.gamma = nn.Parameter(
            layer_scale * torch.ones(channels)
        )

    def forward(self, x):

        identity = x

        x = self.depthwise(x)

        x = x.permute(0, 2, 3, 1)

        x = self.norm(x)

        x = self.pw1(x)

        x = self.act(x)

        x = self.pw2(x)

        x = self.gamma * x

        x = x.permute(0, 3, 1, 2)

        x = x + identity

        return x


class ConvNeXt(nn.Module):

    def __init__(
        self,
        num_classes=1000,
        depths=[3, 3, 9, 3],
        dims=[96, 192, 384, 768]
    ):
        super().__init__()

        self.downsample_layers = nn.ModuleList()

        # Stem
        self.downsample_layers.append(
            nn.Sequential(
                nn.Conv2d(
                    3,
                    dims[0],
                    kernel_size=4,
                    stride=4
                ),
                LayerNorm2d(dims[0])
            )
        )

        # Downsampling between stages
        for i in range(3):

            self.downsample_layers.append(
                nn.Sequential(
                    LayerNorm2d(dims[i]),
                    nn.Conv2d(
                        dims[i],
                        dims[i + 1],
                        kernel_size=2,
                        stride=2
                    )
                )
            )

        self.stages = nn.ModuleList()

        for i in range(4):

            blocks = [
                ConvNeXtBlock(
                    channels=dims[i]
                )
                for _ in range(depths[i])
            ]

            self.stages.append(
                nn.Sequential(*blocks)
            )

        self.norm = nn.LayerNorm(dims[-1])

        self.fc = nn.Linear(
            dims[-1],
            num_classes
        )

    def forward(self, x):

        for i in range(4):

            x = self.downsample_layers[i](x)

            x = self.stages[i](x)

        x = x.mean(
            dim=(2, 3)
        )

        x = self.norm(x)

        x = self.fc(x)

        return x


model = ConvNeXt(num_classes=1000)

x = torch.randn(
    2,
    3,
    224,
    224
)

output = model(x)

print("Output shape:", output.shape)