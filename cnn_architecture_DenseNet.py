import torch
import torch.nn as nn



# DenseNet
#
# DenseNet = Densely Connected Convolutional Network.
#
# Main idea:
# Every layer receives the feature maps produced by
# all previous layers in the same dense block.
#
# Dense connectivity:
#
# x0 → Layer 1 → x1
#  ↓      ↓
#  └────→ Layer 2 → x2
#  ↓      ↓      ↓
#  └──────┴────→ Layer 3
#
# Mathematically:
#
# x_l = H_l([x0, x1, ..., x_(l-1)])
#
# [ ] means concatenation.
#
# Dense layer:
#
# Input
#   ↓
# BatchNorm
#   ↓
# ReLU
#   ↓
# 1×1 Conv
#   ↓
# BatchNorm
#   ↓
# ReLU
#   ↓
# 3×3 Conv
#   ↓
# Concatenate with previous features
#
# Growth rate k:
#
# Every dense layer adds k new feature maps.
#
# C_out = C_in + L × k
#
# DenseNet-121:
#
# Dense Blocks = 6 → 12 → 24 → 16
#
# Transition layers:
# - 1×1 convolution.
# - Average pooling.
# - Reduce spatial dimensions and usually channels.
#
# What to remember:
# DenseNet = Every layer reuses all previous feature maps.
# ResNet adds features.
# DenseNet concatenates features.

class DenseLayer(nn.Module):

    def __init__(self, in_channels, growth_rate):
        super().__init__()

        self.block = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels,
                4 * growth_rate,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(4 * growth_rate),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                4 * growth_rate,
                growth_rate,
                kernel_size=3,
                padding=1,
                bias=False
            )
        )

    def forward(self, x):

        new_features = self.block(x)

        # Concatenate old features with new features
        return torch.cat([x, new_features], dim=1)


class DenseBlock(nn.Module):

    def __init__(self, num_layers, in_channels, growth_rate):
        super().__init__()

        layers = []

        channels = in_channels

        for _ in range(num_layers):

            layers.append(
                DenseLayer(
                    channels,
                    growth_rate
                )
            )

            channels += growth_rate

        self.block = nn.Sequential(*layers)

        self.out_channels = channels

    def forward(self, x):

        return self.block(x)


class TransitionLayer(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.transition = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),

            nn.AvgPool2d(
                kernel_size=2,
                stride=2
            )
        )

    def forward(self, x):

        return self.transition(x)


class DenseNet121(nn.Module):

    def __init__(self, num_classes=1000, growth_rate=32):
        super().__init__()

        self.features = nn.Sequential(
            # Stem
            nn.Conv2d(
                3,
                64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(
                kernel_size=3,
                stride=2,
                padding=1
            )
        )

        channels = 64

        # Dense Block 1
        self.block1 = DenseBlock(
            num_layers=6,
            in_channels=channels,
            growth_rate=growth_rate
        )

        channels = self.block1.out_channels

        self.transition1 = TransitionLayer(
            channels,
            channels // 2
        )

        channels = channels // 2

        # Dense Block 2
        self.block2 = DenseBlock(
            num_layers=12,
            in_channels=channels,
            growth_rate=growth_rate
        )

        channels = self.block2.out_channels

        self.transition2 = TransitionLayer(
            channels,
            channels // 2
        )

        channels = channels // 2

        # Dense Block 3
        self.block3 = DenseBlock(
            num_layers=24,
            in_channels=channels,
            growth_rate=growth_rate
        )

        channels = self.block3.out_channels

        self.transition3 = TransitionLayer(
            channels,
            channels // 2
        )

        channels = channels // 2

        # Dense Block 4
        self.block4 = DenseBlock(
            num_layers=16,
            in_channels=channels,
            growth_rate=growth_rate
        )

        channels = self.block4.out_channels

        self.norm = nn.BatchNorm2d(channels)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(
            channels,
            num_classes
        )

    def forward(self, x):

        x = self.features(x)

        x = self.block1(x)
        x = self.transition1(x)

        x = self.block2(x)
        x = self.transition2(x)

        x = self.block3(x)
        x = self.transition3(x)

        x = self.block4(x)

        x = self.norm(x)
        x = torch.relu(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x


model = DenseNet121(num_classes=1000)

x = torch.randn(2, 3, 224, 224)

output = model(x)

print(output.shape)