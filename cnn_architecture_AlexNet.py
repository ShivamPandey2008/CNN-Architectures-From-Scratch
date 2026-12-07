import torch
import torch.nn as nn



# AlexNet
#
# Won the ImageNet competition in 2012.
# It demonstrated the power of deep CNNs for large-scale image classification.
#
# Main ideas:
# - Deeper CNN than LeNet.
# - ReLU activation.
# - Max pooling.
# - Dropout in fully connected layers.
# - Data augmentation.
# - Large-scale GPU training.
#
# Architecture:
#
# Input: 227 × 227 × 3
#      ↓
# Conv 11×11, 96
#      ↓
# MaxPool
#      ↓
# Conv 5×5, 256
#      ↓
# MaxPool
#      ↓
# Conv 3×3, 384
#      ↓
# Conv 3×3, 384
#      ↓
# Conv 3×3, 256
#      ↓
# MaxPool
#      ↓
# FC 9216 → 4096
#      ↓
# FC 4096 → 4096
#      ↓
# FC 4096 → 1000
#
# Important points:
# - ReLU made training much faster than Tanh/Sigmoid.
# - Dropout helped reduce overfitting.
# - Uses large convolution kernels in the early layers.
#
# What to remember:
# AlexNet = Deep CNN + ReLU + Dropout + MaxPool + GPU training.


class AlexNet(nn.Module):

    def __init__(self, num_classes=1000):
        super().__init__()

        self.features = nn.Sequential(

            # Conv1
            # 3 × 227 × 227 → 96 × 55 × 55
            nn.Conv2d(
                in_channels=3,
                out_channels=96,
                kernel_size=11,
                stride=4
            ),
            nn.ReLU(),

            # Pool1
            # 96 × 55 × 55 → 96 × 27 × 27
            nn.MaxPool2d(
                kernel_size=3,
                stride=2
            ),

            # Conv2
            # 96 × 27 × 27 → 256 × 27 × 27
            nn.Conv2d(
                96,
                256,
                kernel_size=5,
                padding=2
            ),
            nn.ReLU(),

            # Pool2
            # 256 × 27 × 27 → 256 × 13 × 13
            nn.MaxPool2d(
                kernel_size=3,
                stride=2
            ),

            # Conv3
            # 256 × 13 × 13 → 384 × 13 × 13
            nn.Conv2d(
                256,
                384,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # Conv4
            # 384 × 13 × 13 → 384 × 13 × 13
            nn.Conv2d(
                384,
                384,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # Conv5
            # 384 × 13 × 13 → 256 × 13 × 13
            nn.Conv2d(
                384,
                256,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # Pool3
            # 256 × 13 × 13 → 256 × 6 × 6
            nn.MaxPool2d(
                kernel_size=3,
                stride=2
            )
        )

        self.classifier = nn.Sequential(

            # 256 × 6 × 6 = 9216
            nn.Dropout(),

            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(),

            nn.Dropout(),

            nn.Linear(4096, 4096),
            nn.ReLU(),

            nn.Linear(4096, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        # Flatten
        x = torch.flatten(x, 1)

        x = self.classifier(x)

        return x


# Create model
model = AlexNet()

print(model)