import torch
import torch.nn as nn



# Basic Residual Block

class BasicBlock(nn.Module):

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # First convolution
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        # Second convolution
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        # Skip connection
        self.shortcut = nn.Sequential()

        # Needed when size/channels change
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        # Main path
        out = self.relu(self.bn1(self.conv1(x)))

        out = self.bn2(self.conv2(out))

        # Skip connection
        out += self.shortcut(x)

        out = self.relu(out)

        return out



# ResNet-18

class ResNet18(nn.Module):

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

        # Residual layers
        self.layer1 = self.make_layer(
            64, 2, stride=1
        )

        self.layer2 = self.make_layer(
            128, 2, stride=2
        )

        self.layer3 = self.make_layer(
            256, 2, stride=2
        )

        self.layer4 = self.make_layer(
            512, 2, stride=2
        )

        # Global Average Pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Fully connected layer
        self.fc = nn.Linear(
            512,
            num_classes
        )

    def make_layer(
        self,
        out_channels,
        blocks,
        stride
    ):

        layers = []

        # First block may change size
        layers.append(
            BasicBlock(
                self.in_channels,
                out_channels,
                stride
            )
        )

        self.in_channels = out_channels

        # Remaining blocks
        for _ in range(1, blocks):

            layers.append(
                BasicBlock(
                    out_channels,
                    out_channels
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x):

        # Initial convolution
        x = self.relu(
            self.bn1(
                self.conv1(x)
            )
        )

        x = self.maxpool(x)

        # Residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Global average pooling
        x = self.avgpool(x)

        # Flatten
        x = torch.flatten(x, 1)

        # Classification
        x = self.fc(x)

        return x


# Create model
model = ResNet18(num_classes=1000)

print(model)