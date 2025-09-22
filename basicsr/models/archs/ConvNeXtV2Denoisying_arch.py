# Copyright (c) Meta Platforms, Inc. and affiliates.
import copy

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_, DropPath
from collections import OrderedDict
from basicsr.models.archs.arch_util import (UNetUpBlock,UNetBlock_cat,
                                    UNetUpBlock_nocat,
                                    conv3x3,LayerNorm,GRN)

class Block(nn.Module):
    """ ConvNeXtV2 Block.

    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
    """

    def __init__(self, dim, drop_path=0.):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)  # depthwise conv
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x


class ConvNeXtV2(nn.Module):
    """ ConvNeXt V2

    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
    """

    def __init__(self, in_chans=3, num_classes=1000,
                 depths=[3, 3, 9, 3], dims=[96, 192, 384, 768],
                 drop_path_rate=0., head_init_scale=1.
                 ):
        super().__init__()
        self.depths = depths
        self.downsample_layers = nn.ModuleList()  # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first")
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()  # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[Block(dim=dims[i], drop_path=dp_rates[cur + j]) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)  # final norm layer
        self.head = nn.Linear(dims[-1], num_classes)

    def forward_features(self, x):
        out = []
        out.append(x)
        x = self.downsample_layers[0](x)
        out.append(x)
        x = self.stages[0](x)
        out.append(x)
        for i in range(1,4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            out.append(x)
        return self.norm(x.mean([-2, -1])),out[0:5]# global average pooling, (N, C, H, W) -> (N, C)

    def forward(self, x):
        x,out = self.forward_features(x)
        return out



def convnextv2_base(pretrain=True,model_path=None,**kwargs):
    model = ConvNeXtV2(depths=[3, 3, 27, 3], dims=[128, 256, 512, 1024], **kwargs)
    if pretrain:
        premodel_dict = torch.load(model_path)
        model.load_state_dict(premodel_dict['model'])

    return model


def convnextv2_large(pretrain=True,model_path=None,**kwargs):
    model = ConvNeXtV2(depths=[3, 3, 27, 3], dims=[192, 384, 768, 1536], **kwargs)
    if pretrain:
        premodel_dict = torch.load(model_path)
        model.load_state_dict(premodel_dict['model'])
    return model


def convnextv2_huge(**kwargs):
    model = ConvNeXtV2(depths=[3, 3, 27, 3], dims=[352, 704, 1408, 2816], **kwargs)
    return model

class ConvNeXtV2Denoising(nn.Module):
    def __init__(self, pretrain,inp_channels=3, out_channels=3, depth=5, wf=512, slope=0.2,
                 bias=True, model_path=None, aug_level=0.05):

        super(ConvNeXtV2Denoising, self).__init__()

        self.sigmas = [aug_level * i for i in range(1, 6)]

        self.inp_channels = inp_channels
        if inp_channels == 1:  # used for 1 channel input, eg. CT images
            self.first = nn.Conv2d(inp_channels, 3, kernel_size=1, bias=bias)
            inp_channels = 3

        self.encoder = convnextv2_large(pretrain=pretrain,model_path=model_path)

        for params in self.encoder.parameters():
            params.requires_grad = False

        # learnable decoder
        self.up_path = nn.ModuleList()

        prev_channels = wf
        for i in range(depth):
            if i == 0:
                self.up_path.append(UNetUpBlock_nocat(prev_channels, prev_channels // 2, slope, bias))
                prev_channels = prev_channels//2
            elif i == depth - 3:  # introduce noisy image as a dense feature
                self.up_path.append(UNetUpBlock(prev_channels * 2, prev_channels , slope, bias))
            elif i == depth - 2:  # introduce noisy image as a dense feature
                self.up_path.append(UNetBlock_cat(prev_channels * 2 , prev_channels , slope, bias))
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
                x = up(x, out[-i - 1])
                #out_nn.append(x)

            else:
                x = up(x)
                #out_nn.append(x)

        return self.last(x)

