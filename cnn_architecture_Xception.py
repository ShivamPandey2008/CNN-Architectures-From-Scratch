import torch
import torch.nn as nn



# Xception
#
# Xception stands for "Extreme Inception".
# It extends the idea of depthwise separable convolution.
#
# Main idea:
# Separate spatial convolution from channel mixing.
#
# Normal convolution:
#
# Input
#   ↓
# 3×3 Conv
#   ↓
# Output
#
# Xception:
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
# - One spatial filter is applied to each channel independently.
#
# Pointwise convolution:
# - 1×1 convolution mixes information between channels.
#
# Xception also uses:
# - Residual connections.
# - Entry flow.
# - Middle flow.
# - Exit flow.
#
# Architecture idea:
#
# Input
#   
# Entry Flow
#   ↓
# Middle Flow
#   ↓
# Exit Flow
#   ↓
# Global Average Pooling
#   ↓
# Classifier
#
# What to remember:
# Xception = Extreme Inception + Depthwise Separable Convolution
#           + Residual Connections.

# Depthwise Separable Convolution
class SeparableConv(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()

        # Depthwise convolution
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=in_channels,
            bias=False
        )

        # Pointwise convolution
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        # Apply depthwise convolution
        x = self.depthwise(x)

        # Apply pointwise convolution
        x = self.pointwise(x)

        x = self.bn(x)
        x = self.relu(x)

        return x


# Xception Residual Block
class XceptionBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        repetitions=2,
        stride=2
    ):
        super().__init__()

        layers = []

        # First separable convolution
        layers.append(
            SeparableConv(
                in_channels,
                out_channels
            )
        )

        # Additional separable convolutions
        for _ in range(repetitions - 1):
            layers.append(
                SeparableConv(
                    out_channels,
                    out_channels
                )
            )

        self.sepconv = nn.Sequential(*layers)

        # Max pooling for downsampling
        self.pool = nn.MaxPool2d(
            kernel_size=3,
            stride=stride,
            padding=1
        )

        # Skip connection
        self.skip = nn.Sequential(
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

        # Main branch
        residual = self.sepconv(x)
        residual = self.pool(residual)

        # Skip branch
        shortcut = self.skip(x)

        # Add residual and shortcut
        x = residual + shortcut

        x = self.relu(x)

        return x


# Xception Model
class Xception(nn.Module):

    def __init__(self, num_classes=1000):
        super().__init__()

        # Entry flow
        self.entry = nn.Sequential(

            # First convolution
            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                stride=2,
                padding=0,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # Second convolution
            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=0,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # Entry flow residual blocks
        self.block1 = XceptionBlock(
            64,
            128,
            repetitions=2
        )

        self.block2 = XceptionBlock(
            128,
            256,
            repetitions=2
        )

        self.block3 = XceptionBlock(
            256,
            728,
            repetitions=2
        )

        # Middle flow
        self.middle = nn.Sequential(
            XceptionBlock(
                728,
                728,
                repetitions=3
            ),
            XceptionBlock(
                728,
                728,
                repetitions=3
            ),
            XceptionBlock(
                728,
                728,
                repetitions=3
            ),
            XceptionBlock(
                728,
                728,
                repetitions=3
            ),
            XceptionBlock(
                728,
                728,
                repetitions=3
            ),
            XceptionBlock(
                728,
                728,
                repetitions=3
            ),
            XceptionBlock(
                728,
                728,
                repetitions=3
            ),
            XceptionBlock(
                728,
                728,
                repetitions=3
            )
        )

        # Exit flow
        self.exit = nn.Sequential(

            XceptionBlock(
                728,
                1024,
                repetitions=2
            ),

            SeparableConv(
                1024,
                1536
            ),

            SeparableConv(
                1536,
                2048
            )
        )

        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        # Final classifier
        self.fc = nn.Linear(
            2048,
            num_classes
        )

    def forward(self, x):

        # Entry flow
        x = self.entry(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        # Middle flow
        x = self.middle(x)

        # Exit flow
        x = self.exit(x)

        # Global average pooling
        x = self.avgpool(x)

        # Flatten
        x = torch.flatten(x, 1)

        # Classification
        x = self.fc(x)

        return x


# Create Xception model
model = Xception(num_classes=1000)

print(model)


# Test the model
x = torch.randn(1, 3, 299, 299)

output = model(x)

print("Output shape:", output.shape)