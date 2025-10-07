import torch
import torch.nn as nn
import timm

class EfficientNetV2UNet(nn.Module):
    def __init__(self, num_classes, output_size):
        super(EfficientNetV2UNet, self).__init__()
        self.output_size = output_size

        # Load EfficientNetV2-M pretrained on ImageNet-21k and fine-tuned on ImageNet-1k
        encoder = timm.create_model('tf_efficientnetv2_m.in21k_ft_in1k', pretrained=True, num_classes=0, global_pool='')

        # Following timm's EfficientNetV2 architecture for skip connections
        # Access the stem conv layers and blocks appropriately
        self.stem = nn.Sequential(
            encoder.conv_stem,
            encoder.bn1,
            encoder.act1,
        )
        # EfficientNetV2 uses a list of blocks - adjust based on model config
        self.encoder2 = encoder.blocks[0]   # First block group
        self.encoder3 = encoder.blocks[1]   # Second block group
        self.encoder4 = encoder.blocks[2]   # Third block group
        self.encoder5 = nn.Sequential(*encoder.blocks[3:])  # Remaining blocks

        # Adjust decoder channels based on output channels of these blocks
        # The channel dimensions below are generally for EfficientNetV2-M:
        # Stem output channels: 24
        # encoder2: 24-48 channels,
        # encoder3: 48-64 channels,
        # encoder4: 64-128 channels,
        # encoder5: 128-192-320 etc.

        self.upconv1 = nn.ConvTranspose2d(320, 128, kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(128 + 128, 128, kernel_size=3, padding=1)

        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1)

        self.upconv3 = nn.ConvTranspose2d(64, 48, kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(48 + 24, 48, kernel_size=3, padding=1)

        self.upconv4 = nn.ConvTranspose2d(48, 24, kernel_size=2, stride=2)
        self.conv4 = nn.Conv2d(24 + 24, 24, kernel_size=3, padding=1)

        self.final_conv = nn.Conv2d(24, num_classes, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x0 = self.stem(x)             # Output approx [B, 24, H/2, W/2]
        x1 = self.encoder2(x0)       # Output approx [B, 24/48, H/4, W/4]
        x2 = self.encoder3(x1)       # Output approx [B, 48/64, H/8, W/8]
        x3 = self.encoder4(x2)       # Output approx [B, 64/128, H/16, W/16]
        x4 = self.encoder5(x3)       # Output approx [B, 320, H/32, W/32]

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
