#/home/ihjung/2026/ADLip2/models/discriminator.py
import torch.nn as nn
import torch.nn.functional as F


class MouthDiscriminator(nn.Module):
    """
    Weak Audio-Conditional PatchGAN
    - ndf=32, 3 block (이전 대비 capacity 축소)
    - in_ch=4 (lip 3ch + mel 1ch)
    - get_features()로 feature matching 지원
    """
    def __init__(self, ndf: int = 32, in_ch: int = 4):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(ndf,   ndf*2, 4, 2, 1),
            nn.InstanceNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(ndf*2, ndf*4, 4, 2, 1),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.out = nn.Conv2d(ndf*4, 1, 3, 1, 1)

    def forward(self, x):
        out, _ = self.get_features(x)
        return out

    def get_features(self, x):
        feats = []
        x = self.conv1(x); feats.append(x)
        x = self.conv2(x); feats.append(x)
        x = self.conv3(x); feats.append(x)
        return self.out(x), feats