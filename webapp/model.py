"""
Kiến trúc UNetPretrained (v7b) — ResNet34 encoder + custom decoder.
Giống hệt notebook flood_segmentation_v7b_custom_backbone.ipynb để load state_dict.
"""

import torch
import torch.nn as nn
from torchvision import models


# --------------------------------------------------------------------------- #
#  Khối conv cơ bản                                                            #
# --------------------------------------------------------------------------- #

class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv_block(x)


# --------------------------------------------------------------------------- #
#  Encoder — ResNet34 pretrained                                               #
# --------------------------------------------------------------------------- #

class ResNetEncoder(nn.Module):
    """
    5 stages từ ResNet34:
        stage0 : conv1 + bn1 + relu            → (B, 64,  H/2,  W/2)
        stage1 : maxpool + layer1              → (B, 64,  H/4,  W/4)
        stage2 : layer2                        → (B, 128, H/8,  W/8)
        stage3 : layer3                        → (B, 256, H/16, W/16)
        stage4 : layer4                        → (B, 512, H/32, W/32)
    """

    def __init__(self, encoder_name: str = "resnet34", pretrained: bool = True) -> None:
        super().__init__()
        if encoder_name == "resnet34":
            weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet34(weights=weights)
            self.channels = [64, 64, 128, 256, 512]
        else:
            raise ValueError(f"encoder_name '{encoder_name}' chưa được hỗ trợ.")

        self.stage0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.stage1 = nn.Sequential(backbone.maxpool, backbone.layer1)
        self.stage2 = backbone.layer2
        self.stage3 = backbone.layer3
        self.stage4 = backbone.layer4

    def forward(self, x):
        s0 = self.stage0(x)   # (B, 64,  H/2,  W/2)
        s1 = self.stage1(s0)  # (B, 64,  H/4,  W/4)
        s2 = self.stage2(s1)  # (B, 128, H/8,  W/8)
        s3 = self.stage3(s2)  # (B, 256, H/16, W/16)
        s4 = self.stage4(s3)  # (B, 512, H/32, W/32)
        return [s0, s1, s2, s3, s4]


# --------------------------------------------------------------------------- #
#  Decoder block (hỗ trợ skip_channels khác out_channels)                     #
# --------------------------------------------------------------------------- #

class Decoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        skip_channels: int | None = None,
    ) -> None:
        super().__init__()
        if skip_channels is None:
            skip_channels = out_channels
        self.conv_trans = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=4, stride=2, padding=1
        )
        self.conv_block = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.conv_trans(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv_block(x)


# --------------------------------------------------------------------------- #
#  UNetPretrained                                                              #
# --------------------------------------------------------------------------- #

class UNetPretrained(nn.Module):
    """
    UNet với ResNet34 làm encoder (pretrained=False khi inference).
    decoder_channels mặc định = (256, 128, 64, 64) khớp với checkpoint v7b.
    """

    def __init__(
        self,
        n_classes: int = 2,
        encoder_name: str = "resnet34",
        pretrained: bool = False,
        decoder_channels: tuple = (256, 128, 64, 64),
    ) -> None:
        super().__init__()
        self.encoder = ResNetEncoder(encoder_name, pretrained)
        ch = self.encoder.channels          # [64, 64, 128, 256, 512]
        d0, d1, d2, d3 = decoder_channels

        # dec_1: bottleneck 512 → d0, skip = ch[3]=256
        self.dec_1 = Decoder(ch[4], d0, skip_channels=ch[3])
        # dec_2: d0 → d1, skip = ch[2]=128
        self.dec_2 = Decoder(d0,  d1, skip_channels=ch[2])
        # dec_3: d1 → d2, skip = ch[1]=64
        self.dec_3 = Decoder(d1,  d2, skip_channels=ch[1])
        # dec_4: d2 → d3, skip = ch[0]=64
        self.dec_4 = Decoder(d2,  d3, skip_channels=ch[0])

        # upsample cuối: H/2 → H (khôi phục về ảnh gốc)
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(d3, d3 // 2, kernel_size=4, stride=2, padding=1),
            ConvBlock(d3 // 2, d3 // 2),
        )
        self.out_conv = nn.Conv2d(d3 // 2, n_classes, kernel_size=1)

    def forward(self, x):
        s0, s1, s2, s3, s4 = self.encoder(x)   # 5 feature maps
        x = self.dec_1(s4, s3)
        x = self.dec_2(x,  s2)
        x = self.dec_3(x,  s1)
        x = self.dec_4(x,  s0)
        x = self.final_up(x)
        return self.out_conv(x)
