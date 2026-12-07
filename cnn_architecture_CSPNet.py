import torch
import torch.nn as nn



# CSPNet
#
# CSP = Cross Stage Partial Network.
#
# Main idea:
# Split the feature maps into two parts.
# Process only one part through the expensive block.
# Then concatenate the two parts.
#
# CSP structure:
#
#                 ┌─────────────────────┐
#                 │                     │
# Input → Split ──┤                     ↓
#                 │              Concatenate
#                 ↓                     ↑
#           Heavy Blocks ──────────────┘
#
# Example:
#
# Input = 256 channels
#
# Split:
# Part 1 = 128 channels
# Part 2 = 128 channels
#
# Part 1:
# - Bypasses the expensive blocks.
#
# Part 2:
# - Goes through bottleneck blocks.
#
# Finally:
#
# 128 + 128 = 256 channels
#
# Core PyTorch operation:
#
# part1, part2 = torch.chunk(x, 2, dim=1)
#
# Process:
#
# part2 = blocks(part2)
#
# Merge:
#
# x = torch.cat([part1, part2], dim=1)
#
# Main benefits:
# - Reduces unnecessary computation.
# - Improves gradient information flow.
# - Reduces duplicated gradient information.
#
# Important:
# CSPNet is a connectivity strategy that can be used
# to construct CNN backbones.
#
# What to remember:
# CSP = Split → Process one part → Concatenate.

class ConvBNAct(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1):
        super().__init__()

        padding = kernel_size // 2

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class Bottleneck(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv1 = ConvBNAct(
            channels,
            channels,
            kernel_size=1
        )

        self.conv2 = ConvBNAct(
            channels,
            channels,
            kernel_size=3
        )

    def forward(self, x):

        identity = x

        x = self.conv1(x)
        x = self.conv2(x)

        return x + identity


class CSPBlock(nn.Module):

    def __init__(self, in_channels, out_channels, num_blocks=3):
        super().__init__()

        hidden_channels = out_channels // 2

        # Convert input to the required number of channels
        self.conv = ConvBNAct(
            in_channels,
            out_channels,
            kernel_size=1
        )

        # Process only one half of the feature maps
        self.blocks = nn.Sequential(
            *[
                Bottleneck(hidden_channels)
                for _ in range(num_blocks)
            ]
        )

        # Combine the two paths
        self.merge = ConvBNAct(
            out_channels,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        x = self.conv(x)

        # Actual channel split
        part1, part2 = torch.chunk(x, 2, dim=1)

        # Only part2 goes through expensive blocks
        part2 = self.blocks(part2)

        # Join the processed and unprocessed features
        x = torch.cat(
            [part1, part2],
            dim=1
        )

        x = self.merge(x)

        return x


class CSPNet(nn.Module):

    def __init__(self, num_classes=1000):
        super().__init__()

        self.stem = ConvBNAct(
            3,
            64,
            kernel_size=3,
            stride=2
        )

        self.stage1 = nn.Sequential(
            ConvBNAct(
                64,
                128,
                kernel_size=3,
                stride=2
            ),
            CSPBlock(
                128,
                128,
                num_blocks=2
            )
        )

        self.stage2 = nn.Sequential(
            ConvBNAct(
                128,
                256,
                kernel_size=3,
                stride=2
            ),
            CSPBlock(
                256,
                256,
                num_blocks=4
            )
        )

        self.stage3 = nn.Sequential(
            ConvBNAct(
                256,
                512,
                kernel_size=3,
                stride=2
            ),
            CSPBlock(
                512,
                512,
                num_blocks=6
            )
        )

        self.stage4 = nn.Sequential(
            ConvBNAct(
                512,
                1024,
                kernel_size=3,
                stride=2
            ),
            CSPBlock(
                1024,
                1024,
                num_blocks=3
            )
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(
            1024,
            num_classes
        )

    def forward(self, x):

        x = self.stem(x)

        x = self.stage1(x)

        x = self.stage2(x)

        x = self.stage3(x)

        x = self.stage4(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x


model = CSPNet(num_classes=1000)

x = torch.randn(2, 3, 224, 224)

output = model(x)

print("Output shape:", output.shape)