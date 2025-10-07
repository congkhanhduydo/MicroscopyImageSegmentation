import torch
import torch.nn as nn
from torchvision.models import efficientnet_b5

class EfficientNetUNet(nn.Module):
    def __init__(self, num_classes, output_size):
        super(EfficientNetUNet, self).__init__()
        self.output_size = output_size

        # Instantiate EfficientNet-B5 WITHOUT pretrained weights
        encoder = efficientnet_b5(weights=None)

        # EfficientNet-B5 default output channels (torchvision 0.13+):
        # features[0] : 48
        # features[1] : 24
        # features[2] : 40
        # features[3] : 64
        # features[4] : 176
        # features[5] : 2048

        # Build skip connections and decoder blocks. Adjust in_channels if needed.
        self.stem = nn.Sequential(encoder.features[0])    # [B, 48, H/2, W/2]
        self.encoder2 = encoder.features[1]               # [B, 24, H/4, W/4]
        self.encoder3 = encoder.features[2]               # [B, 40, H/8, W/8]
        self.encoder4 = encoder.features[3]               # [B, 64, H/16, W/16]
        self.encoder5 = nn.Sequential(*encoder.features[4:]) # [B, 176→2048, H/32, W/32]

        # Up path: Use in_channels based on EfficientNet forward outputs
        self.upconv1 = nn.ConvTranspose2d(2048, 176, kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(176 + 64, 176, kernel_size=3, padding=1)

        self.upconv2 = nn.ConvTranspose2d(176, 64, kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(64 + 40, 64, kernel_size=3, padding=1)

        self.upconv3 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(32 + 24, 32, kernel_size=3, padding=1)

        self.upconv4 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.conv4 = nn.Conv2d(16 + 48, 16, kernel_size=3, padding=1)  # Merge stem output

        self.final_conv = nn.Conv2d(16, num_classes, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x0 = self.stem(x)            # [B, 48, H/2, W/2]
        x1 = self.encoder2(x0)       # [B, 24, H/4, W/4]
        x2 = self.encoder3(x1)       # [B, 40, H/8, W/8]
        x3 = self.encoder4(x2)       # [B, 64, H/16, W/16]
        x4 = self.encoder5(x3)       # [B, 2048, H/32, W/32]

        d1 = self.upconv1(x4)
        d1 = torch.cat([d1, x3], dim=1)
        d1 = self.relu(self.conv1(d1))

        d2 = self.upconv2(d1)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.relu(self.conv2(d2))

        d3 = self.upconv3(d2)
        d3 = torch.cat([d3, x1], dim=1)
        d3 = self.relu(self.conv3(d3))

        d4 = self.upconv4(d3)
        # Concatenate with initial stem output
        d4 = torch.cat([d4, x0], dim=1)
        d4 = self.relu(self.conv4(d4))

        out = self.final_conv(d4)
        out = nn.functional.interpolate(
            out,
            size=(self.output_size, self.output_size),
            mode="bilinear",
            align_corners=False,
        )
        return out
