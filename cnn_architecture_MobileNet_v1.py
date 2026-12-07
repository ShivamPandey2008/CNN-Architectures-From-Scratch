import torch
import torch.nn as nn




# MobileNet
#
# MobileNet is designed for mobile devices and
# resource-constrained hardware.
#
# Main idea:
# Use Depthwise Separable Convolution to reduce computation.
#
# Normal convolution:
#
# Input
#   ↓
# 3×3 Conv
#   ↓
# Output
#
# MobileNet:
#
# Input
#   ↓
# Depthwise 3×3 Conv
#   ↓
# Pointwise 1×1 Conv
#   ↓
# Output
#
# Depthwise convolution:
# - One filter per input channel.
# - Performs spatial filtering.
#
# Pointwise convolution:
# - 1×1 convolution.
# - Mixes information between channels.
#
# Depthwise convolution in PyTorch:
#
# groups = in_channels
#
# MobileNetV1 also uses:
# - ReLU
# - BatchNorm
# - Global Average Pooling
#
# Width multiplier α:
# Controls the number of channels.
#
# α = 1.0 → full model
# α = 0.75 → smaller model
# α = 0.5 → smaller model
# α = 0.25 → very small model
#
# What to remember:
# MobileNet = Depthwise Conv + Pointwise 1×1 Conv.
#
# Main goal:
# Reduce computation and model size.

class DepthwiseSeparableConv(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.pointwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        x = self.depthwise(x)

        x = self.pointwise(x)

        return x


class MobileNetV1(nn.Module):

    def __init__(self, num_classes=1000):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        self.features = nn.Sequential(

            DepthwiseSeparableConv(32, 64),

            DepthwiseSeparableConv(
                64,
                128,
                stride=2
            ),

            DepthwiseSeparableConv(128, 128),

            DepthwiseSeparableConv(
                128,
                256,
                stride=2
            ),

            DepthwiseSeparableConv(256, 256),

            DepthwiseSeparableConv(
                256,
                512,
                stride=2
            ),

            DepthwiseSeparableConv(512, 512),

            DepthwiseSeparableConv(512, 512),

            DepthwiseSeparableConv(512, 512),

            DepthwiseSeparableConv(512, 512),

            DepthwiseSeparableConv(512, 512),

            DepthwiseSeparableConv(
                512,
                1024,
                stride=2
            ),

            DepthwiseSeparableConv(
                1024,
                1024
            )
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(
            1024,
            num_classes
        )

    def forward(self, x):

        x = self.stem(x)

        x = self.features(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x


model = MobileNetV1(num_classes=1000)

x = torch.randn(2, 3, 224, 224)

output = model(x)

print(output.shape)