import torch
import torch.nn as nn



# VGGNet
#
# Developed by the Visual Geometry Group at Oxford.
# VGG showed that increasing depth with simple 3×3 convolutions
# can produce a very powerful CNN.
#
# VGG-16 architecture:
#
# Input: 224 × 224 × 3
#
# Block 1:
# Conv 3×3, 64
# Conv 3×3, 64
# MaxPool
#
# Block 2:
# Conv 3×3, 128
# Conv 3×3, 128
# MaxPool
#
# Block 3:
# Conv 3×3, 256
# Conv 3×3, 256
# Conv 3×3, 256
# MaxPool
#
# Block 4:
# Conv 3×3, 512
# Conv 3×3, 512
# Conv 3×3, 512
# MaxPool
#
# Block 5:
# Conv 3×3, 512
# Conv 3×3, 512
# Conv 3×3, 512
# MaxPool
#
# Classifier:
# FC 4096
# FC 4096
# FC 1000
#
# Important points:
# - VGG-16 has 13 convolutional layers + 3 fully connected layers.
# - Almost all convolutions use 3×3 kernels.
# - Uses ReLU and MaxPooling.
# - Architecture follows the pattern:
#   2 → 2 → 3 → 3 → 3 convolutional layers.
#
# What to remember:
# VGG = Very deep CNN + simple 3×3 convolutions.


class VGG16(nn.Module):

    def __init__(self, num_classes=1000):
        super().__init__()

        # Block 1
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 2
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 3
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 4
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 5
        self.block5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(4096, num_classes)
        )

    def forward(self, x):

        # Pass through convolutional blocks
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)

        # Flatten feature maps
        x = torch.flatten(x, 1)

        # Classification
        x = self.classifier(x)

        return x


# Create VGG-16
model = VGG16(num_classes=1000)

print(model)


# Test the model
x = torch.randn(1, 3, 224, 224)

output = model(x)

print("Output shape:", output.shape)