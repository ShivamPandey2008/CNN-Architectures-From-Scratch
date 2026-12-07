import torch
import torch.nn as nn


class GRN(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        Gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)

        return self.gamma * (x * Nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim, drop_path=0.0):
        super().__init__()

        self.dwconv = nn.Conv2d(
            dim,
            dim,
            kernel_size=7,
            padding=3,
            groups=dim
        )

        self.norm = nn.LayerNorm(dim)

        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()

        self.grn = GRN(4 * dim)

        self.pwconv2 = nn.Linear(4 * dim, dim)

        self.gamma = nn.Parameter(
            1e-6 * torch.ones(dim)
        )

        self.drop_path = (
            DropPath(drop_path)
            if drop_path > 0
            else nn.Identity()
        )

    def forward(self, x):
        shortcut = x

        x = self.dwconv(x)

        x = x.permute(0, 2, 3, 1)

        x = self.norm(x)

        x = self.pwconv1(x)

        x = self.act(x)

        x = self.grn(x)

        x = self.pwconv2(x)

        x = x * self.gamma

        x = x.permute(0, 3, 1, 2)

        x = shortcut + self.drop_path(x)

        return x


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()

        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x

        keep_prob = 1 - self.drop_prob

        shape = (
            x.shape[0],
            1,
            1,
            1
        )

        random_tensor = keep_prob + torch.rand(
            shape,
            dtype=x.dtype,
            device=x.device
        )

        random_tensor.floor_()

        return x.div(keep_prob) * random_tensor


class ConvNeXtV2Huge(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()

        dims = [352, 704, 1408, 2816]

        depths = [3, 3, 27, 3]

        self.downsample_layers = nn.ModuleList()

        stem = nn.Sequential(
            nn.Conv2d(
                3,
                dims[0],
                kernel_size=4,
                stride=4
            ),
            nn.LayerNorm(
                dims[0],
                eps=1e-6
            )
        )

        self.downsample_layers.append(stem)

        for i in range(3):
            downsample = nn.Sequential(
                nn.LayerNorm(
                    dims[i],
                    eps=1e-6
                ),
                nn.Conv2d(
                    dims[i],
                    dims[i + 1],
                    kernel_size=2,
                    stride=2
                )
            )

            self.downsample_layers.append(
                downsample
            )

        total_blocks = sum(depths)

        drop_rates = torch.linspace(
            0,
            0.4,
            total_blocks
        ).tolist()

        self.stages = nn.ModuleList()

        index = 0

        for i in range(4):

            blocks = []

            for j in range(depths[i]):

                blocks.append(
                    ConvNeXtV2Block(
                        dims[i],
                        drop_path=drop_rates[index]
                    )
                )

                index += 1

            self.stages.append(
                nn.Sequential(*blocks)
            )

        self.norm = nn.LayerNorm(
            dims[-1],
            eps=1e-6
        )

        self.head = nn.Linear(
            dims[-1],
            num_classes
        )

    def forward(self, x):

        for i in range(4):

            x = self.downsample_layers[i](x)

            x = self.stages[i](x)

        x = x.mean(
            dim=(2, 3)
        )

        x = self.norm(x)

        x = self.head(x)

        return x


model = ConvNeXtV2Huge(
    num_classes=1000
)

print(model)

x = torch.randn(
    1,
    3,
    224,
    224
)

output = model(x)

print("Input shape :", x.shape)
print("Output shape:", output.shape)