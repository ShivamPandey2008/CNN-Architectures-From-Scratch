import torch
import torch.nn as nn



# LeNet-5
#
# Introduced by Yann LeCun and collaborators.
# One of the earliest successful CNN architectures.
#
# Main idea:
# - Use convolution to extract local features.
# - Use pooling to reduce spatial dimensions.
# - Use fully connected layers for classification.
#
# Original architecture:
#
# Input: 32 × 32 × 1
#      ↓
# Conv 5×5, 6 filters
#      ↓
# Average Pooling
#      ↓
# Conv 5×5, 16 filters
#      ↓
# Average Pooling
#      ↓
# Conv 5×5, 120 filters
#      ↓
# FC 120 → 84
#      ↓
# FC 84 → 10
#
# Important points:
# - Original LeNet-5 used Tanh activation.
# - Original LeNet-5 used average pooling.
# - Mainly designed for handwritten digit recognition.
#
# What to remember:
# LeNet = Early CNN + Convolution + Pooling + Fully Connected layers.



class LeNet5(nn.Module):

    def __init__(self):
        super().__init__()

        # C1: 1 × 32 × 32 → 6 × 28 × 28
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=6,
            kernel_size=5,
            stride=1
        )

        # S2: 6 × 28 × 28 → 6 × 14 × 14
        self.pool1 = nn.AvgPool2d(
            kernel_size=2,
            stride=2
        )

        # C3: 6 × 14 × 14 → 16 × 10 × 10
        self.conv2 = nn.Conv2d(
            in_channels=6,
            out_channels=16,
            kernel_size=5,
            stride=1
        )

        # S4: 16 × 10 × 10 → 16 × 5 × 5
        self.pool2 = nn.AvgPool2d(
            kernel_size=2,
            stride=2
        )

        # C5: 16 × 5 × 5 → 120 × 1 × 1
        self.conv3 = nn.Conv2d(
            in_channels=16,
            out_channels=120,
            kernel_size=5,
            stride=1
        )

        # F6
        self.fc1 = nn.Linear(120, 84)

        # Output
        self.fc2 = nn.Linear(84, 10)

        self.tanh = nn.Tanh()

    def forward(self, x):

        # C1 → S2
        x = self.tanh(self.conv1(x))
        x = self.pool1(x)

        # C3 → S4
        x = self.tanh(self.conv2(x))
        x = self.pool2(x)

        # C5
        x = self.tanh(self.conv3(x))

        # Flatten
        x = torch.flatten(x, 1)

        # F6
        x = self.tanh(self.fc1(x))

        # Output
        x = self.fc2(x)

        return x


# Create model
model = LeNet5()

print(model)