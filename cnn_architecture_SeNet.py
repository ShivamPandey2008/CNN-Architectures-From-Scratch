import torch
import torch.nn as nn




# SENet
#
# SENet = Squeeze-and-Excitation Network.
#
# Main idea:
# Learn how important each channel is and
# re-weight the channels accordingly.
#
# SE block:
#
# Feature Map
#     ↓
# Global Average Pooling
#     ↓
# Squeeze
#     ↓
# Fully Connected
#     ↓
# ReLU
#     ↓
# Fully Connected
#     ↓
# Sigmoid
#     ↓
# Channel Weights
#     ↓
# Multiply with original feature map
#
# Squeeze:
# Converts each channel into a single value using
# Global Average Pooling.
#
# Excitation:
# Learns a weight between approximately 0 and 1
# for each channel.
#
# Recalibration:
# Important channels receive larger weights.
# Less useful channels receive smaller weights.
#
# Important parameter:
# reduction ratio r
#
# Example:
# 256 channels
# ↓
# 256 / 16 = 16 channels
# ↓
# 256 channels
#
# What to remember:
# SENet = Channel Attention.
#
# Core operation:
# Feature Map × Channel Weights.

# Squeeze-and-Excitation block
class SEBlock(nn.Module):

    def __init__(self, channels, reduction=16):
        super().__init__()

        # Squeeze: global average pooling
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # Excitation: learn importance of each channel
        self.fc = nn.Sequential(
            nn.Linear(
                channels,
                channels // reduction,
                bias=False
            ),
            nn.ReLU(inplace=True),

            nn.Linear(
                channels // reduction,
                channels,
                bias=False
            ),
            nn.Sigmoid()
        )

    def forward(self, x):

        batch, channels, _, _ = x.size()

        # Squeeze spatial dimensions
        y = self.avg_pool(x)

        # Convert to [batch, channels]
        y = y.view(batch, channels)

        # Calculate channel weights
        y = self.fc(y)

        # Convert back to [batch, channels, 1, 1]
        y = y.view(batch, channels, 1, 1)

        # Scale the original feature maps
        return x * y


# Residual block with SE attention
class SEBlockResidual(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        reduction=16
    ):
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
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        # Squeeze-and-Excitation
        self.se = SEBlock(
            out_channels,
            reduction
        )

        # Skip connection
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

        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        # Save input for skip connection
        identity = self.shortcut(x)

        # Main path
        out = self.relu(
            self.bn1(
                self.conv1(x)
            )
        )

        out = self.bn2(
            self.conv2(out)
        )

        # Apply channel attention
        out = self.se(out)

        # Residual connection
        out = out + identity

        out = self.relu(out)

        return out


# SENet model
class SENet(nn.Module):

    def __init__(self, num_classes=1000):
        super().__init__()

        # Initial convolution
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

        # SE residual stages
        self.layer1 = self.make_layer(
            64,
            128,
            blocks=2,
            stride=1
        )

        self.layer2 = self.make_layer(
            128,
            256,
            blocks=2,
            stride=2
        )

        self.layer3 = self.make_layer(
            256,
            512,
            blocks=2,
            stride=2
        )

        self.layer4 = self.make_layer(
            512,
            1024,
            blocks=2,
            stride=2
        )

        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # Classifier
        self.fc = nn.Linear(
            1024,
            num_classes
        )

    def make_layer(
        self,
        in_channels,
        out_channels,
        blocks,
        stride
    ):

        layers = []

        # First block
        layers.append(
            SEBlockResidual(
                in_channels,
                out_channels,
                stride
            )
        )

        # Remaining blocks
        for _ in range(1, blocks):

            layers.append(
                SEBlockResidual(
                    out_channels,
                    out_channels
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x):

        # Stem
        x = self.stem(x)

        # SE residual layers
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
model = SENet(num_classes=1000)

print(model)


# Test
x = torch.randn(1, 3, 224, 224)

output = model(x)

print("Output shape:", output.shape)