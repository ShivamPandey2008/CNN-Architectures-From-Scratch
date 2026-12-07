import torch
import torch.nn as nn


# Bottleneck Block


class Bottleneck(nn.Module):

    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # 1 × 1: reduce channels
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        # 3 × 3: feature extraction
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 1 × 1: expand channels
        self.conv3 = nn.Conv2d(
            out_channels,
            out_channels * 4,
            kernel_size=1,
            bias=False
        )
        self.bn3 = nn.BatchNorm2d(out_channels * 4)

        self.relu = nn.ReLU(inplace=True)

        # Skip connection
        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels * 4:

            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels * 4,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels * 4)
            )

    def forward(self, x):

        identity = x

        # Main path
        out = self.relu(self.bn1(self.conv1(x)))

        out = self.relu(self.bn2(self.conv2(out)))

        out = self.bn3(self.conv3(out))

        # Skip connection
        identity = self.shortcut(identity)

        # F(x) + x
        out += identity

        out = self.relu(out)

        return out



# ResNet-152


class ResNet152(nn.Module):

    def __init__(self, num_classes=1000):

        super().__init__()

        self.in_channels = 64

        # Initial layer
        self.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )

        # 3 Bottleneck blocks
        self.layer1 = self.make_layer(
            64,
            3,
            stride=1
        )

        # 8 Bottleneck blocks
        self.layer2 = self.make_layer(
            128,
            8,
            stride=2
        )

        # 36 Bottleneck blocks
        self.layer3 = self.make_layer(
            256,
            36,
            stride=2
        )

        # 3 Bottleneck blocks
        self.layer4 = self.make_layer(
            512,
            3,
            stride=2
        )

        # Global Average Pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier
        self.fc = nn.Linear(
            512 * 4,
            num_classes
        )

    def make_layer(
        self,
        out_channels,
        blocks,
        stride
    ):

        layers = []

        # First block
        layers.append(
            Bottleneck(
                self.in_channels,
                out_channels,
                stride
            )
        )

        self.in_channels = out_channels * 4

        # Remaining blocks
        for _ in range(1, blocks):

            layers.append(
                Bottleneck(
                    self.in_channels,
                    out_channels
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x):

        # Stem
        x = self.relu(
            self.bn1(
                self.conv1(x)
            )
        )

        x = self.maxpool(x)

        # Residual stages
        x = self.layer1(x)       # 3
        x = self.layer2(x)       # 8
        x = self.layer3(x)       # 36
        x = self.layer4(x)       # 3

        # Global average pooling
        x = self.avgpool(x)

        # Flatten
        x = torch.flatten(x, 1)

        # Classification
        x = self.fc(x)

        return x


# Test


model = ResNet152(num_classes=1000)

print(model)

x = torch.randn(1, 3, 224, 224)

output = model(x)

print("Output shape:", output.shape)