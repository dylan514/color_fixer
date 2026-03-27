import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)

class ResNetUNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        from torchvision.models import resnet34

        resnet = resnet34(pretrained=pretrained)

        # 修改第一层以适配 1 通道灰度图输入
        self.encoder0 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
            resnet.bn1,
            resnet.relu,
        )
        self.maxpool = resnet.maxpool
        self.encoder1 = resnet.layer1  # 64
        self.encoder2 = resnet.layer2  # 128
        self.encoder3 = resnet.layer3  # 256
        self.encoder4 = resnet.layer4  # 512

        def up_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        self.up4 = up_block(512, 256)
        self.conv4 = ConvBlock(512, 256)

        self.up3 = up_block(256, 128)
        self.conv3 = ConvBlock(256, 128)

        self.up2 = up_block(128, 64)
        self.conv2 = ConvBlock(128, 64)

        self.up1 = up_block(64, 64)
        self.conv1 = ConvBlock(64 + 64, 64)

        # 追加一次上采样回到原始分辨率
        self.up0 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.final = nn.Conv2d(64, 3, kernel_size=1)
        self.act = nn.Sigmoid()

    def forward(self, x):
        x0 = self.encoder0(x)               # 64xH/2xW/2
        x1 = self.maxpool(x0)               # 64xH/4xW/4
        x2 = self.encoder1(x1)              # 64xH/4xW/4
        x3 = self.encoder2(x2)              # 128xH/8xW/8
        x4 = self.encoder3(x3)              # 256xH/16xW/16
        x5 = self.encoder4(x4)              # 512xH/32xW/32

        y4 = self.up4(x5)
        y4 = self.conv4(torch.cat([y4, x4], dim=1))

        y3 = self.up3(y4)
        y3 = self.conv3(torch.cat([y3, x3], dim=1))

        y2 = self.up2(y3)
        y2 = self.conv2(torch.cat([y2, x2], dim=1))

        y1 = self.up1(y2)
        y1 = self.conv1(torch.cat([y1, x0], dim=1))

        y0 = self.up0(y1)

        out = self.final(y0)
        out = self.act(out)
        return out


# 为兼容现有代码旧名称
BasicColorizationNet = ResNetUNet

