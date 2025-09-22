# This implementation is based on the DenseNet-BC implementation in torchvision
# https://github.com/pytorch/vision/blob/master/torchvision/models/densenet.py
from basicsr.models.archs.arch_util import (UNetUpBlock,
                                    UNetUpBlock_nocat,
                                    conv3x3)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from collections import OrderedDict
import copy

def _bn_function_factory(norm, relu, conv):
    def bn_function(*inputs):
        concated_features = torch.cat(inputs, 1)
        bottleneck_output = conv(relu(norm(concated_features)))
        return bottleneck_output

    return bn_function


class _DenseLayer(nn.Module):
    def __init__(self, num_input_features, growth_rate, bn_size, drop_rate, efficient=False):
        super(_DenseLayer, self).__init__()
        self.add_module('norm1', nn.BatchNorm2d(num_input_features)),
        self.add_module('relu1', nn.ReLU(inplace=True)),
        self.add_module('conv1', nn.Conv2d(num_input_features, bn_size * growth_rate,
                        kernel_size=1, stride=1, bias=False)),
        self.add_module('norm2', nn.BatchNorm2d(bn_size * growth_rate)),
        self.add_module('relu2', nn.ReLU(inplace=True)),
        self.add_module('conv2', nn.Conv2d(bn_size * growth_rate, growth_rate,
                        kernel_size=3, stride=1, padding=1, bias=False)),
        self.drop_rate = drop_rate
        self.efficient = efficient

    def forward(self, *prev_features):
        bn_function = _bn_function_factory(self.norm1, self.relu1, self.conv1)
        if self.efficient and any(prev_feature.requires_grad for prev_feature in prev_features):
            bottleneck_output = cp.checkpoint(bn_function, *prev_features)
        else:
            bottleneck_output = bn_function(*prev_features)
        new_features = self.conv2(self.relu2(self.norm2(bottleneck_output)))
        if self.drop_rate > 0:
            new_features = F.dropout(new_features, p=self.drop_rate, training=self.training)
        return new_features


class _Transition(nn.Sequential):
    def __init__(self, num_input_features, num_output_features):
        super(_Transition, self).__init__()
        self.add_module('norm', nn.BatchNorm2d(num_input_features))
        self.add_module('relu', nn.ReLU(inplace=True))
        self.add_module('conv', nn.Conv2d(num_input_features, num_output_features,
                                          kernel_size=1, stride=1, bias=False))
        self.add_module('pool', nn.AvgPool2d(kernel_size=2, stride=2))


class _DenseBlock(nn.Module):
    def __init__(self, num_layers, num_input_features, bn_size, growth_rate, drop_rate, efficient=False):
        super(_DenseBlock, self).__init__()
        for i in range(num_layers):
            layer = _DenseLayer(
                num_input_features + i * growth_rate,
                growth_rate=growth_rate,
                bn_size=bn_size,
                drop_rate=drop_rate,
                efficient=efficient,
            )
            self.add_module('denselayer%d' % (i + 1), layer)

    def forward(self, init_features):
        features = [init_features]
        for name, layer in self.named_children():
            new_features = layer(*features)
            features.append(new_features)
        return torch.cat(features, 1)


class DenseNet(nn.Module):
    r"""Densenet-BC model class, based on
    `"Densely Connected Convolutional Networks" <https://arxiv.org/pdf/1608.06993.pdf>`
    Args:
        growth_rate (int) - how many filters to add each layer (`k` in paper)
        block_config (list of 3 or 4 ints) - how many layers in each pooling block
        num_init_features (int) - the number of filters to learn in the first convolution layer
        bn_size (int) - multiplicative factor for number of bottle neck layers
            (i.e. bn_size * k features in the bottleneck layer)
        drop_rate (float) - dropout rate after each dense layer
        num_classes (int) - number of classification classes
        small_inputs (bool) - set to True if images are 32x32. Otherwise assumes images are larger.
        efficient (bool) - set to True to use checkpointing. Much more memory efficient, but slower.
    """
    def __init__(self, growth_rate=12, block_config=(16, 16, 16), compression=0.5,
                 num_init_features=24, bn_size=4, drop_rate=0,
                 num_classes=10, small_inputs=True, efficient=False):

        super(DenseNet, self).__init__()
        assert 0 < compression <= 1, 'compression of densenet should be between 0 and 1'

        # First convolution
        if small_inputs:
            self.features = nn.Sequential(OrderedDict([
                ('conv0', nn.Conv2d(3, num_init_features, kernel_size=3, stride=1, padding=1, bias=False)),
            ]))
        else:
            self.features = nn.Sequential(OrderedDict([
                ('conv0', nn.Conv2d(3, num_init_features, kernel_size=7, stride=2, padding=3, bias=False)),
            ]))
            self.features.add_module('norm0', nn.BatchNorm2d(num_init_features))
            self.features.add_module('relu0', nn.ReLU(inplace=True))
            self.features.add_module('pool0', nn.MaxPool2d(kernel_size=3, stride=2, padding=1,
                                                           ceil_mode=False))

        # Each denseblock
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            block = _DenseBlock(
                num_layers=num_layers,
                num_input_features=num_features,
                bn_size=bn_size,
                growth_rate=growth_rate,
                drop_rate=drop_rate,
                efficient=efficient,
            )
            self.features.add_module('denseblock%d' % (i + 1), block)
            num_features = num_features + num_layers * growth_rate
            if i != len(block_config) - 1:
                trans = _Transition(num_input_features=num_features,
                                    num_output_features=int(num_features * compression))
                self.features.add_module('transition%d' % (i + 1), trans)
                num_features = int(num_features * compression)

    def forward(self, x):
        out = []
        out.append(x)
        x = self.features.conv0(x)
        x = self.features.norm0(x)
        x = self.features.relu0(x)
        out.append(x)
        x = self.features.pool0(x)

        x = self.features.denseblock1(x)
        out.append(x)
        x = self.features.transition1(x)

        x = self.features.denseblock2(x)
        out.append(x)
        x = self.features.transition2(x)

        x = self.features.denseblock3(x)
        out.append(x)
        x = self.features.transition3(x)

        x = self.features.denseblock4(x)
        out.append(x)

        return out

def densenet169(model_path,pretrain=True):  # DLA-34
    model = DenseNet(
        growth_rate=32,
        block_config=[6, 12, 32, 32],
        num_init_features=64,
        num_classes=1000,
        small_inputs=False,
        efficient=True,
    )
    if pretrain:
        new_dict = OrderedDict()
        premodel_dict = torch.load(model_path)
        model_dict = model.state_dict()
        del premodel_dict['classifier.weight']
        del premodel_dict['classifier.bias']
        del premodel_dict['features.norm5.weight']
        del premodel_dict['features.norm5.bias']
        del premodel_dict['features.norm5.running_mean']
        del premodel_dict['features.norm5.running_var']
        for key in premodel_dict.keys():
            if "denseblock" in key:
                key_o = copy.deepcopy(key)
                key = key.replace('conv.', 'conv')
                key = key.replace('norm.', 'norm')
                if key in model_dict.keys():
                    new_dict[key] = premodel_dict[key_o]
            else:
                new_dict[key] = premodel_dict[key]
        model.load_state_dict(new_dict)

    return model


class DenseNetDenoising(nn.Module):
    def __init__(self, pretrain,inp_channels=3, out_channels=3, depth=5, wf=512, slope=0.2,
                 bias=True, model_path=None, aug_level=0.05):

        super(DenseNetDenoising, self).__init__()

        self.sigmas = [aug_level * i for i in range(1, 6)]

        self.inp_channels = inp_channels
        if inp_channels == 1:  # used for 1 channel input, eg. CT images
            self.first = nn.Conv2d(inp_channels, 3, kernel_size=1, bias=bias)
            inp_channels = 3

        self.encoder = densenet169(pretrain=pretrain,model_path=model_path)

        for params in self.encoder.parameters():
            params.requires_grad = False

        # learnable decoder
        self.up_path = nn.ModuleList()

        prev_channels = wf
        for i in range(depth):
            if i == 0:
                self.up_path.append(UNetUpBlock_nocat(1664, 1280, slope, bias))
            elif i == 1:
                self.up_path.append(UNetUpBlock(1280 * 2, 512, slope, bias))
            elif i == depth - 3:  # introduce noisy image as a dense feature
                self.up_path.append(UNetUpBlock(prev_channels * 2, prev_channels // 4 , slope, bias))
                prev_channels = prev_channels // 4
            elif i == depth - 2:  # introduce noisy image as a dense feature
                self.up_path.append(UNetUpBlock(prev_channels * 2 , prev_channels , slope, bias))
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



