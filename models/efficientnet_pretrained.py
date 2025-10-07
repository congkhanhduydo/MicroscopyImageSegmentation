import torch
import torch.nn as nn
from torchvision.models import efficientnet_b5, EfficientNet_B5_Weights

class EfficientNetUNet(nn.Module):
    def __init__(self, num_classes, output_size):
        super(EfficientNetUNet, self).__init__()
        self.output_size = output_size

        encoder = efficientnet_b5(weights=EfficientNet_B5_Weights.DEFAULT)

        # Encoder layers for skip connections, based on EfficientNet features
        self.stem = nn.Sequential(
            encoder.features[0],  # ConvStem
            encoder.features[1],  # MBConv blocks
        )
        self.encoder2 = encoder.features[2]  # MBConv blocks (downsample 1)
        self.encoder3 = encoder.features[3]  # MBConv blocks (downsample 2)
        self.encoder4 = nn.Sequential(*encoder.features[4:7])  # MBConv blocks (downsample 3)
        self.encoder5 = nn.Sequential(*encoder.features[7:])    # MBConv blocks (downsample 4)

        self.upconv1 = nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(1024 + 1120, 1024, kernel_size=3, padding=1)  # adjust channels based on output

        self.upconv2 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(512 + 480, 512, kernel_size=3, padding=1)

        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(256 + 112, 256, kernel_size=3, padding=1)

        self.upconv4 = nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2)
        self.conv4 = nn.Conv2d(64 + 48, 64, kernel_size=3, padding=1)

        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x0 = self.stem(x)       # Output: [B, 48, H/2, W/2] approx
        x1 = self.encoder2(x0)  # [B, 112, H/4, W/4]
        x2 = self.encoder3(x1)  # [B, 480, H/8, W/8]
        x3 = self.encoder4(x2)  # [B, 1120, H/16, W/16]
        x4 = self.encoder5(x3)  # [B, 2048, H/32, W/32]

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
