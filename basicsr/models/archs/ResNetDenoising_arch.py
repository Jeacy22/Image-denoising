import torch
from torch import nn
import copy
from basicsr.models.archs.arch_util import (UNetUpBlock,
                                    UNetUpBlock_nocat,
                                    conv3x3)

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channel, out_channel, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel,
                               kernel_size=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU(inplace=True)
        # -----------------------------------------
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel,
                               kernel_size=3, stride=stride, bias=False, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU(inplace=True)
        # -----------------------------------------
        self.conv3 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel*self.expansion,
                               kernel_size=1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channel*self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self, block, blocks_num, include_top=False,num_classes=1000):
        super(ResNet, self).__init__()
        self.include_top = include_top
        self.in_channel = 64

        self.conv1 = nn.Conv2d(3, self.in_channel, kernel_size=7, stride=2,
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channel)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)


        self.layer1 = self._make_layer(block, 64, blocks_num[0])
        self.layer2 = self._make_layer(block, 128, blocks_num[1], stride=2)
        self.layer3 = self._make_layer(block, 256, blocks_num[2], stride=2)
        self.layer4 = self._make_layer(block, 512, blocks_num[3], stride=2)
        if self.include_top:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * block.expansion, num_classes)
    def _make_layer(self, block, channel, block_num, stride=1):
        downsample = None
        if stride != 1 or self.in_channel != channel * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channel, channel * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channel * block.expansion))

        layers = []
        layers.append(block(self.in_channel, channel, downsample=downsample, stride=stride))
        self.in_channel = channel * block.expansion

        for _ in range(1, block_num):
            layers.append(block(self.in_channel, channel))

        return nn.Sequential(*layers)

    def forward(self, x):
        out = []; out.append(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x); out.append(x)
        x = self.maxpool(x)
        x = self.layer1(x); out.append(x)
        x = self.layer2(x); out.append(x)
        x = self.layer3(x); out.append(x)
        return out



class ResNetDenoising(nn.Module):
    def __init__(self, num_blocks, inp_channels=3, out_channels=3, depth=5, wf=64, slope=0.2,
                 bias=True, model_path=None,aug_level=0.05):

        super(ResNetDenoising, self).__init__()

        self.sigmas = [aug_level * i for i in range(1, 6)]


        self.inp_channels = inp_channels
        if inp_channels == 1:
            self.first = nn.Conv2d(inp_channels, 3, kernel_size=1, bias=bias)
            inp_channels = 3

        self.encoder = ResNet(Bottleneck,blocks_num=num_blocks,include_top=False)
        if model_path is not None:
            self.encoder.load_state_dict(torch.load(model_path),strict=False)

        for params in self.encoder.parameters():
            params.requires_grad = False

        # learnable decoder
        self.up_path = nn.ModuleList()
        self.atten_blocks = nn.ModuleList()
        prev_channels = wf * 2 ** (len(num_blocks))
        self.atten_id=2

        for i in range(depth):
            if i == 0:
                self.up_path.append(UNetUpBlock_nocat(prev_channels, prev_channels // 2, slope, bias))

                prev_channels = prev_channels // 2
            elif i == depth - 2:
                self.up_path.append(UNetUpBlock(prev_channels * 3 // 2, prev_channels // 2, slope, bias))
                prev_channels = prev_channels // 2
            elif i == depth - 1:  # introduce noisy image as a dense feature
                self.up_path.append(UNetUpBlock(prev_channels + inp_channels, prev_channels, slope, bias))
            else:
                self.up_path.append(UNetUpBlock(prev_channels * 2, prev_channels // 2, slope, bias))
                prev_channels = prev_channels // 2

        self.last = conv3x3(prev_channels, out_channels, bias=bias)


    def forward(self, x):

        if self.inp_channels == 1:
            x = self.first(x)

        out = self.encoder(x)
        #out_nn = copy.deepcopy(out)
        # progressive feature augmentation
        if self.training:
            for idx in range(len(out)):
                if idx == 0: continue  #
                alpha = torch.randn_like(out[idx]) * self.sigmas[idx - 1] + 1.0
                out[idx] = out[idx] * alpha

        x = out[-1]

        for i, up in enumerate(self.up_path):
            if i != 0:
                x = up(x, out[-i-1])
                #out_nn.append(x)
            else:
                x = up(x)
                #out_nn.append(x)

        return self.last(x)

