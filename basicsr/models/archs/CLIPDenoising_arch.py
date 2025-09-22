import torch
from collections import OrderedDict
from torch import nn
import torch.nn.functional as F
from basicsr.models.archs.arch_util import (UNetUpBlock,
                                    UNetUpBlock_nocat,
                                    conv3x3)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1):
        super().__init__()

        # all conv layers have stride 1. an avgpool is performed after the second convolution when stride > 1
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2 = nn.ReLU(inplace=True)

        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu3 = nn.ReLU(inplace=True)

        self.downsample = None
        self.stride = stride

        if stride > 1 or inplanes != planes * Bottleneck.expansion:
            # downsampling layer is prepended with an avgpool, and the subsequent convolution has stride 1
            self.downsample = nn.Sequential(OrderedDict([
                ("-1", nn.AvgPool2d(stride)),
                ("0", nn.Conv2d(inplanes, planes * self.expansion, 1, stride=1, bias=False)),
                ("1", nn.BatchNorm2d(planes * self.expansion))
            ]))

    def forward(self, x: torch.Tensor):
        identity = x

        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.relu2(self.bn2(self.conv2(out)))
        out = self.avgpool(out)
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu3(out)
        return out


class ModifiedResNet_RemoveFinalLayer(nn.Module):
    """
    A ResNet class that is similar to torchvision's but contains the following changes:
    - There are now 3 "stem" convolutions as opposed to 1, with an average pool instead of a max pool.
    - Performs anti-aliasing strided convolutions, where an avgpool is prepended to convolutions with stride > 1
    - The final pooling layer is a QKV attention instead of an average pool (remove attentionpooling)
    """

    def __init__(self, layers, in_chn=3, width=64):
        super().__init__()

        # the 3-layer stem
        self.conv1 = nn.Conv2d(in_chn, width // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width // 2)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(width // 2, width // 2, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width // 2)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(width // 2, width, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.relu3 = nn.ReLU(inplace=True)
        self.avgpool = nn.AvgPool2d(2)

        # residual layers
        self._inplanes = width  # this is a *mutable* variable used during construction
        self.layer1 = self._make_layer(width, layers[0])
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=2)

    def _make_layer(self, planes, blocks, stride=1):
        layers = [Bottleneck(self._inplanes, planes, stride)]

        self._inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self._inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        out = []

        x = x.type(self.conv1.weight.dtype)
        out.append(x)
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.relu3(self.bn3(self.conv3(x)))
        out.append(x)
        x = self.avgpool(x)

        x = self.layer1(x)
        out.append(x)
        x = self.layer2(x)
        out.append(x)
        x = self.layer3(x)
        out.append(x)

        return out


    def load_pretrain_model(self, model_path):
        with open(model_path, 'rb') as opened_file:
            try:
                # loading JIT archive
                model = torch.jit.load(opened_file, map_location="cpu").eval()
                saved_state_dict = model.state_dict()
            except RuntimeError:
                saved_state_dict = torch.load(opened_file, map_location="cpu")

        saved_keys = saved_state_dict.keys()
        state_dict = self.state_dict()

        for key in state_dict.keys():
            saved_key = 'visual.' + key
            if saved_key in saved_keys:
                state_dict[key].copy_(saved_state_dict[saved_key].data)

class CLIPDenoising(nn.Module):
    def __init__(self, num_blocks, inp_channels=3, out_channels=3, depth=5, wf=64, slope=0.2,
                 bias=True, model_path=None, aug_level=0.05):

        super(CLIPDenoising, self).__init__()

        self.sigmas = [aug_level * i for i in range(1, 5)]

        self.inp_channels = inp_channels
        if inp_channels == 1:  # used for 1 channel input, eg. CT images
            self.first = nn.Conv2d(inp_channels, 3, kernel_size=1, bias=bias)
            inp_channels = 3

        self.encoder = ModifiedResNet_RemoveFinalLayer(num_blocks, inp_channels, width=wf)
        if model_path is not None:
            self.encoder.load_pretrain_model(model_path)

        for params in self.encoder.parameters():
            params.requires_grad = False
            self.encoder.eval()



        # learnable decoder
        self.up_path = nn.ModuleList()
        prev_channels = wf * 2 ** (len(num_blocks))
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
                x = up(x, out[-i - 1])
                #out_nn.append(x)
            else:
                x = up(x)
                #out_nn.append(x)

        return self.last(x)