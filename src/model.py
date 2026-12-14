"""Two views pass through a shared convolutional encoder, with a symmetric head."""
import torch
from torch import nn


class Siamese(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        channels = 1
        for width in [8,16,32]:
            blocks.extend([nn.Conv2d(channels,width,3,padding=1,bias=False),
                           nn.BatchNorm2d(width),nn.ReLU(),nn.MaxPool2d(2)])
            channels = width
        self.encoder = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d((2,4)),
                                     nn.Flatten(),nn.Linear(256,64),nn.LayerNorm(64))
        self.head = nn.Sequential(nn.Linear(128,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,1))

    def compare(self, a, b):
        return self.head(torch.cat([(a-b).abs(),a*b],1)).flatten()

    def forward(self,a,b):
        u,v=self.encoder(torch.cat([a,b])).chunk(2)
        return self.compare(u,v)
