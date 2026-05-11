from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        layers.extend(
            [
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        gate = F.interpolate(gate, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        attention = self.psi(F.relu(self.gate(gate) + self.skip(skip), inplace=True))
        return skip * attention


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, attention: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        self.attention = AttentionGate(in_channels, skip_channels, max(out_channels // 2, 1)) if attention else None
        self.conv = ConvBlock(in_channels + skip_channels, out_channels, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        if self.attention is not None:
            skip = self.attention(x, skip)
        return self.conv(torch.cat([x, skip], dim=1))


def _make_resnet_encoder(name: str, pretrained: bool) -> nn.Module:
    if name == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        return models.resnet34(weights=weights)
    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        return models.resnet50(weights=weights)
    raise ValueError(f"Unsupported encoder '{name}'. Use 'resnet34' or 'resnet50'.")


def _adapt_first_conv_to_six_channels(resnet: nn.Module) -> None:
    original = resnet.conv1
    adapted = nn.Conv2d(
        6,
        original.out_channels,
        kernel_size=original.kernel_size,
        stride=original.stride,
        padding=original.padding,
        bias=False,
    )
    with torch.no_grad():
        adapted.weight[:, :3] = original.weight
        adapted.weight[:, 3:] = original.weight
        adapted.weight *= 0.5
    resnet.conv1 = adapted


class ResNetEncoder(nn.Module):
    def __init__(self, name: str = "resnet34", pretrained: bool = True, in_channels: int = 6) -> None:
        super().__init__()
        self.resnet = _make_resnet_encoder(name, pretrained)
        if in_channels == 6:
            _adapt_first_conv_to_six_channels(self.resnet)
        elif in_channels != 3:
            raise ValueError("ResNetEncoder supports in_channels=3 or in_channels=6.")

        if name == "resnet34":
            self.channels = [64, 64, 128, 256, 512]
        else:
            self.channels = [64, 256, 512, 1024, 2048]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x0 = F.relu(self.resnet.bn1(self.resnet.conv1(x)), inplace=True)
        x1 = self.resnet.layer1(self.resnet.maxpool(x0))
        x2 = self.resnet.layer2(x1)
        x3 = self.resnet.layer3(x2)
        x4 = self.resnet.layer4(x3)
        return [x0, x1, x2, x3, x4]


class ResNetUNet(nn.Module):
    """U-Net decoder with a pretrained ResNet34/50 encoder for concatenated pre/post inputs."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        pretrained: bool = True,
        attention: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = ResNetEncoder(encoder_name, pretrained=pretrained, in_channels=6)
        ch = self.encoder.channels
        self.dec4 = DecoderBlock(ch[4], ch[3], 256, attention=attention, dropout=dropout)
        self.dec3 = DecoderBlock(256, ch[2], 128, attention=attention, dropout=dropout)
        self.dec2 = DecoderBlock(128, ch[1], 64, attention=attention, dropout=dropout)
        self.dec1 = DecoderBlock(64, ch[0], 64, attention=attention, dropout=dropout)
        self.out = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0, x1, x2, x3, x4 = self.encoder(x)
        x = self.dec4(x4, x3)
        x = self.dec3(x, x2)
        x = self.dec2(x, x1)
        x = self.dec1(x, x0)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.out(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


class SiameseUNet(nn.Module):
    """Advanced Siamese U-Net: separate pre/post encoders with feature fusion before decoding."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        pretrained: bool = True,
        attention: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pre_encoder = ResNetEncoder(encoder_name, pretrained=pretrained, in_channels=3)
        self.post_encoder = ResNetEncoder(encoder_name, pretrained=pretrained, in_channels=3)
        ch = [c * 2 for c in self.pre_encoder.channels]
        self.dec4 = DecoderBlock(ch[4], ch[3], 256, attention=attention, dropout=dropout)
        self.dec3 = DecoderBlock(256, ch[2], 128, attention=attention, dropout=dropout)
        self.dec2 = DecoderBlock(128, ch[1], 64, attention=attention, dropout=dropout)
        self.dec1 = DecoderBlock(64, ch[0], 64, attention=attention, dropout=dropout)
        self.out = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre, post = torch.chunk(x, chunks=2, dim=1)
        pre_feats = self.pre_encoder(pre)
        post_feats = self.post_encoder(post)
        feats = [torch.cat([pre_f, post_f], dim=1) for pre_f, post_f in zip(pre_feats, post_feats)]
        x0, x1, x2, x3, x4 = feats
        x = self.dec4(x4, x3)
        x = self.dec3(x, x2)
        x = self.dec2(x, x1)
        x = self.dec1(x, x0)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.out(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


def build_model(
    architecture: str = "unet",
    encoder_name: str = "resnet34",
    pretrained: bool = True,
    attention: bool = False,
    dropout: float = 0.0,
) -> nn.Module:
    if architecture == "unet":
        return ResNetUNet(
            encoder_name=encoder_name,
            pretrained=pretrained,
            attention=attention,
            dropout=dropout,
        )
    if architecture == "siamese_unet":
        return SiameseUNet(
            encoder_name=encoder_name,
            pretrained=pretrained,
            attention=attention,
            dropout=dropout,
        )
    raise ValueError("architecture must be 'unet' or 'siamese_unet'.")
