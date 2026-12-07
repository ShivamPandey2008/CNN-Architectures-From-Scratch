import torch
import torch.nn as nn




# EfficientNet
#
# EfficientNet is designed to obtain high accuracy
# while keeping computation relatively efficient.
#
# Main idea:
# Compound Scaling.
#
# Instead of scaling only one dimension, EfficientNet
# scales three dimensions together:
#
# 1. Depth
# 2. Width
# 3. Input Resolution
#
# Compound scaling:
#
# depth   ∝ α^φ
# width   ∝ β^φ
# resolution ∝ γ^φ
#
# EfficientNet uses MBConv blocks.
#
# MBConv = Mobile Inverted Bottleneck Convolution.
#
# MBConv structure:
#
# Input
#   ↓
# 1×1 Expansion Conv
#   ↓
# Depthwise Conv
#   ↓
# Squeeze-and-Excitation
#   ↓
# 1×1 Projection Conv
#   ↓
# Residual Connection
#   ↓
# Output
#
# Expansion factor:
#
# MBConv6 means:
# Input channels × 6
#
# Example:
# 64 → 384 → ...
#
# EfficientNet also uses:
# - SiLU / Swish activation.
# - BatchNorm.
# - Squeeze-and-Excitation.
# - Global Average Pooling.
#
# EfficientNet family:
#
# B0 → B1 → B2 → B3 → B4 → B5 → B6 → B7
#
# Models become progressively larger.
#
# What to remember:
# EfficientNet = MBConv + SE + Compound Scaling.

class ConvBNAct(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        groups=1
    ):
        super().__init__()

        padding = kernel_size // 2

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                groups=groups,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class SqueezeExcitation(nn.Module):

    def __init__(self, channels, reduction=4):
        super().__init__()

        reduced_channels = max(
            1,
            channels // reduction
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(
                channels,
                reduced_channels,
                kernel_size=1
            ),
            nn.SiLU(inplace=True),

            nn.Conv2d(
                reduced_channels,
                channels,
                kernel_size=1
            ),
            nn.Sigmoid()
        )

    def forward(self, x):

        scale = self.pool(x)

        scale = self.fc(scale)

        return x * scale


class MBConv(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        expansion=6,
        stride=1,
        kernel_size=3
    ):
        super().__init__()

        self.use_residual = (
            stride == 1 and
            in_channels == out_channels
        )

        expanded_channels = in_channels * expansion

        layers = []

        # Expansion phase
        if expansion != 1:

            layers.append(
                ConvBNAct(
                    in_channels,
                    expanded_channels,
                    kernel_size=1
                )
            )

        # Depthwise convolution
        layers.append(
            ConvBNAct(
                expanded_channels,
                expanded_channels,
                kernel_size=kernel_size,
                stride=stride,
                groups=expanded_channels
            )
        )

        # Squeeze-and-Excitation
        layers.append(
            SqueezeExcitation(
                expanded_channels
            )
        )

        # Projection phase
        layers.append(
            nn.Conv2d(
                expanded_channels,
                out_channels,
                kernel_size=1,
                bias=False
            )
        )

        layers.append(
            nn.BatchNorm2d(out_channels)
        )

        self.block = nn.Sequential(*layers)

    def forward(self, x):

        out = self.block(x)

        if self.use_residual:
            out = out + x

        return out


class EfficientNetB0(nn.Module):

    def __init__(self, num_classes=1000):
        super().__init__()

        self.stem = ConvBNAct(
            3,
            32,
            kernel_size=3,
            stride=2
        )

        self.blocks = nn.Sequential(

            MBConv(
                32,
                16,
                expansion=1,
                stride=1,
                kernel_size=3
            ),

            MBConv(
                16,
                24,
                expansion=6,
                stride=2,
                kernel_size=3
            ),

            MBConv(
                24,
                24,
                expansion=6,
                stride=1,
                kernel_size=3
            ),

            MBConv(
                24,
                40,
                expansion=6,
                stride=2,
                kernel_size=5
            ),

            MBConv(
                40,
                40,
                expansion=6,
                stride=1,
                kernel_size=5
            ),

            MBConv(
                40,
                80,
                expansion=6,
                stride=2,
                kernel_size=3
            ),

            MBConv(
                80,
                80,
                expansion=6,
                stride=1,
                kernel_size=3
            ),

            MBConv(
                80,
                80,
                expansion=6,
                stride=1,
                kernel_size=3
            ),

            MBConv(
                80,
                112,
                expansion=6,
                stride=1,
                kernel_size=5
            ),

            MBConv(
                112,
                112,
                expansion=6,
                stride=1,
                kernel_size=5
            ),

            MBConv(
                112,
                112,
                expansion=6,
                stride=1,
                kernel_size=5
            ),

            MBConv(
                112,
                192,
                expansion=6,
                stride=2,
                kernel_size=5
            ),

            MBConv(
                192,
                192,
                expansion=6,
                stride=1,
                kernel_size=5
            ),

            MBConv(
                192,
                192,
                expansion=6,
                stride=1,
                kernel_size=5
            ),

            MBConv(
                192,
                192,
                expansion=6,
                stride=1,
                kernel_size=5
            ),

            MBConv(
                192,
                320,
                expansion=6,
                stride=1,
                kernel_size=3
            )
        )

        self.head = ConvBNAct(
            320,
            1280,
            kernel_size=1
        )

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.dropout = nn.Dropout(0.2)

        self.fc = nn.Linear(
            1280,
            num_classes
        )

    def forward(self, x):

        x = self.stem(x)

        x = self.blocks(x)

        x = self.head(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.dropout(x)

        x = self.fc(x)

        return x


model = EfficientNetB0(num_classes=1000)

x = torch.randn(2, 3, 224, 224)

output = model(x)

print("Output shape:", output.shape)