import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights

class ResUNet(nn.Module):
    def __init__(self, num_classes, output_size):
        super(ResUNet, self).__init__()
        self.output_size = output_size

        # Encoder: Wide ResNet50-2
        encoder = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.DEFAULT)
        self.initial = nn.Sequential(
            encoder.conv1,
            encoder.bn1,
            encoder.relu,
        )
        self.maxpool = encoder.maxpool
        self.encoder1 = encoder.layer1  # Output: [256, H/4, W/4]
        self.encoder2 = encoder.layer2  # Output: [512, H/8, W/8]
        self.encoder3 = encoder.layer3  # Output: [1024, H/16, W/16]
        self.encoder4 = encoder.layer4  # Output: [2048, H/32, W/32]

        # Decoder
        self.upconv1 = nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(2048, 1024, kernel_size=3, padding=1)

        self.upconv2 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(1024, 512, kernel_size=3, padding=1)

        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(512, 256, kernel_size=3, padding=1)

        self.upconv4 = nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2)
        self.conv4 = nn.Conv2d(128, 64, kernel_size=3, padding=1)

        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # Encoder
        x0 = self.initial(x)         # [B, 64, H/2, W/2]
        x1 = self.maxpool(x0)        # [B, 64, H/4, W/4]
        x2 = self.encoder1(x1)       # [B, 256, H/4, W/4]
        x3 = self.encoder2(x2)       # [B, 512, H/8, W/8]
        x4 = self.encoder3(x3)       # [B, 1024, H/16, W/16]
        x5 = self.encoder4(x4)       # [B, 2048, H/32, W/32]

        # Decoder
        d1 = self.upconv1(x5)        # [B, 1024, H/16, W/16]
        d1 = torch.cat([d1, x4], dim=1)       # [B, 2048, H/16, W/16]
        d1 = self.relu(self.conv1(d1))         # [B, 1024, H/16, W/16]

        d2 = self.upconv2(d1)        # [B, 512, H/8, W/8]
        d2 = torch.cat([d2, x3], dim=1)       # [B, 1024, H/8, W/8]
        d2 = self.relu(self.conv2(d2))         # [B, 512, H/8, W/8]

        d3 = self.upconv3(d2)        # [B, 256, H/4, W/4]
        d3 = torch.cat([d3, x2], dim=1)       # [B, 512, H/4, W/4]
        d3 = self.relu(self.conv3(d3))         # [B, 256, H/4, W/4]

        d4 = self.upconv4(d3)        # [B, 64, H/2, W/2]
        d4 = torch.cat([d4, x0], dim=1)       # [B, 128, H/2, W/2]
        d4 = self.relu(self.conv4(d4))         # [B, 64, H/2, W/2]

        out = self.final_conv(d4)              # [B, num_classes, H/2, W/2]

        out = nn.functional.interpolate(
            out,
            size=(self.output_size, self.output_size),
            mode="bilinear",
            align_corners=False,
        )
        return out
