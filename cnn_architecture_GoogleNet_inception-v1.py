import torch
import torch.nn as nn




# GoogLeNet / Inception v1
#
# Introduced by Google.
# Won the ImageNet competition in 2014.
#
# Main idea:
# Instead of choosing only one convolution size,
# perform multiple operations in parallel.
#
# Inception module:
#
#                 ┌─ 1×1 Conv ──────────┐
#                 │                     │
# Input ──────────┼─ 1×1 → 3×3 Conv ───┤
#                 │                     │
#                 ├─ 1×1 → 5×5 Conv ───┤
#                 │                     │
#                 └─ MaxPool → 1×1 ─────┤
#                                       ↓
#                                  Concatenate
#
# The outputs of all branches are concatenated along
# the channel dimension.
#
# Important component:
# - 1×1 convolution is used for dimensionality reduction.
# - Multiple receptive-field sizes allow the network to
#   detect features at different scales.
# - Global Average Pooling is used near the end.
#
# What to remember:
# Inception = Parallel 1×1 + 3×3 + 5×5 + Pooling branches.

# Inception Module

class Inception(nn.Module):

    def __init__(
        self,
        in_channels,
        ch1x1,
        ch3x3_reduce,
        ch3x3,
        ch5x5_reduce,
        ch5x5,
        pool_proj
    ):
        super().__init__()

        # Branch 1: 1×1 convolution
        self.branch1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                ch1x1,
                kernel_size=1
            ),
            nn.ReLU(inplace=True)
        )

        # Branch 2: 1×1 → 3×3
        self.branch2 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                ch3x3_reduce,
                kernel_size=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                ch3x3_reduce,
                ch3x3,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True)
        )

        # Branch 3: 1×1 → 5×5
        self.branch3 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                ch5x5_reduce,
                kernel_size=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                ch5x5_reduce,
                ch5x5,
                kernel_size=5,
                padding=2
            ),
            nn.ReLU(inplace=True)
        )

        # Branch 4: MaxPool → 1×1
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.Conv2d(
                in_channels,
                pool_proj,
                kernel_size=1
            ),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)

        # Concatenate channels
        return torch.cat(
            [b1, b2, b3, b4],
            dim=1
        )


# GoogLeNet / Inception v1

class GoogLeNet(nn.Module):

    def __init__(self, num_classes=1000):

        super().__init__()

        # Stem

        self.conv1 = nn.Sequential(
            nn.Conv2d(
                3,
                64,
                kernel_size=7,
                stride=2,
                padding=3
            ),
            nn.ReLU(inplace=True)
        )

        self.pool1 = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )

        self.conv2 = nn.Sequential(

            nn.Conv2d(
                64,
                64,
                kernel_size=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                64,
                192,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True)
        )

        self.pool2 = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )

        # Inception 3

        self.inception3a = Inception(
            192,
            64,
            96, 128,
            16, 32,
            32
        )

        self.inception3b = Inception(
            256,
            128,
            128, 192,
            32, 96,
            64
        )

        self.pool3 = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )
 
        # Inception 4

        self.inception4a = Inception(
            480,
            192,
            96, 208,
            16, 48,
            64
        )

        self.inception4b = Inception(
            512,
            160,
            112, 224,
            24, 64,
            64
        )

        self.inception4c = Inception(
            512,
            128,
            128, 256,
            24, 64,
            64
        )

        self.inception4d = Inception(
            512,
            112,
            144, 288,
            32, 64,
            64
        )

        self.inception4e = Inception(
            528,
            256,
            160, 320,
            32, 128,
            128
        )

        self.pool4 = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )
      
        # Inception 5
        
        self.inception5a = Inception(
            832,
            256,
            160, 320,
            32, 128,
            128
        )

        self.inception5b = Inception(
            832,
            384,
            192, 384,
            48, 128,
            128
        )

       
        # Classifier
     

        self.avgpool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.dropout = nn.Dropout(0.4)

        self.fc = nn.Linear(
            1024,
            num_classes
        )

    def forward(self, x):

        x = self.conv1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.pool2(x)

        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.pool3(x)

        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        x = self.inception4e(x)
        x = self.pool4(x)

        x = self.inception5a(x)
        x = self.inception5b(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.dropout(x)

        x = self.fc(x)

        return x


# Test


model = GoogLeNet()

x = torch.randn(1, 3, 224, 224)

output = model(x)

print("Output shape:", output.shape)