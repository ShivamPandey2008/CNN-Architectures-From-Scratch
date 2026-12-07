import torch
import torch.nn as nn




# ResNeXt
#
# ResNeXt combines residual learning with grouped convolution.
#
# Main idea:
# Increase CARDINALITY instead of only increasing depth or width.
#
# ResNeXt block:
#
# Input
#   ↓
# 1×1 Conv
#   ↓
# 3×3 Grouped Conv
#   ↓
# 1×1 Conv
#   ↓
# Add Shortcut
#   ↓
# Output
#
# Grouped convolution divides channels into multiple groups.
#
# Example:
#
# groups = 32
# base width = 4
#
# 32 groups × 4 channels = 128 channels
#
# Important parameter:
# cardinality = number of groups.
#
# ResNet:
# - Standard convolution.
#
# ResNeXt:
# - Grouped convolution.
# - Multiple parallel transformations.
#
# Both use residual addition.
#
# What to remember:
# ResNeXt = ResNet + Grouped Convolution + Cardinality.
#
# Key PyTorch parameter:
# groups=32

class ResNeXtBottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, base_width=4, cardinality=32, stride=1, downsample=None):
        super().__init__()

        width = cardinality * base_width

        self.conv1 = nn.Conv2d(
            in_channels,
            width,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(width)

        self.conv2 = nn.Conv2d(
            width,
            width,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=cardinality,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(width)

        self.conv3 = nn.Conv2d(
            width,
            width * self.expansion,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )
        self.bn3 = nn.BatchNorm2d(width * self.expansion)

        self.relu = nn.ReLU(inplace=True)

        self.downsample = downsample

    def forward(self, x):

        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # Grouped convolution
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        # Match shortcut dimensions when necessary
        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity

        out = self.relu(out)

        return out


class ResNeXt(nn.Module):

    def __init__(self, num_classes=1000):
        super().__init__()

        self.in_channels = 64

        self.stem = nn.Sequential(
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

        self.layer1 = self.make_layer(
            out_channels=64,
            blocks=3,
            stride=1
        )

        self.layer2 = self.make_layer(
            out_channels=128,
            blocks=4,
            stride=2
        )

        self.layer3 = self.make_layer(
            out_channels=256,
            blocks=6,
            stride=2
        )

        self.layer4 = self.make_layer(
            out_channels=512,
            blocks=3,
            stride=2
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(
            512 * ResNeXtBottleneck.expansion,
            num_classes
        )

    def make_layer(self, out_channels, blocks, stride):

        downsample = None

        if stride != 1 or self.in_channels != out_channels * 4:

            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    out_channels * 4,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels * 4)
            )

        layers = []

        layers.append(
            ResNeXtBottleneck(
                self.in_channels,
                base_width=4,
                cardinality=32,
                stride=stride,
                downsample=downsample
            )
        )

        self.in_channels = out_channels * 4

        for _ in range(1, blocks):

            layers.append(
                ResNeXtBottleneck(
                    self.in_channels,
                    base_width=4,
                    cardinality=32
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x):

        x = self.stem(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x


model = ResNeXt(num_classes=1000)

x = torch.randn(2, 3, 224, 224)

output = model(x)

print(output.shape)