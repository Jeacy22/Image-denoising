import torch.nn as nn
import torch
import torch.nn.functional as F
import math
from torch.nn import init as init
from torch.nn.modules.batchnorm import _BatchNorm



def conv3x3(in_chn, out_chn, bias=True):
    layer = nn.Conv2d(in_chn, out_chn, kernel_size=3, stride=1, padding=1, bias=bias)
    return layer
def default_init_weights(module_list,scale=1,bias_fill=0,**kwargs):
    if not isinstance(module_list,list):
        module_list = [module_list]

    for moudle in module_list:
        for m in moudle.modules():
            if isinstance(m,nn.Conv2d):
                init.kaiming_normal_(m.weight,**kwargs)
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.fill_(bias_fill)

            elif isinstance(m,nn.Linear):
                init.kaiming_normal_(m.weight,**kwargs)
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.fill_(bias_fill)
            elif isinstance(m, _BatchNorm):
                init.constant_(m.weight,1)
                if m.bias is not None:
                    m.bias.data.fill_(bias_fill)

def make_layer(basic_block,num_basic_blocks,**kwargs):
    layers = []
    for _ in range(num_basic_blocks):
        layers.append(basic_block(**kwargs))
    return nn.Sequential(*layers)


class ResidualBlock(nn.Module):
    def __init__(self,num_feat=64,res_scale=1,pytorch_init=False):
        super(ResidualBlock, self).__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(num_feat,num_feat,3,1,1,bias=True)
        self.conv2 = nn.Conv2d(num_feat,num_feat,3,1,1,bias=True)
        self.relu = nn.ReLU(inplace=True)

        if not pytorch_init:
            default_init_weights([self.conv1,self.conv2],0.1)

    def forward(self,x):
        identity = x
        out = self.conv2(self.relu(self.conv1(x)))
        return identity+out*self.res_scale

class Upsample(nn.Sequential):
    def __init__(self,scale,num_feat):
        m = []
        if (scale & (scale-1)) == 0:
            for _ in range(int(math.log(scale,2))):
                m.append(nn.Conv2d(num_feat,num_feat*4,3,1,1,bias=True))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat,num_feat*9,3,1,1,bias=True))
            m.append(nn.PixelShuffle(2))
        else:
            raise ValueError(f'scale {scale} is not supported. '
                             'Supported scales: 2^n and 3.')

        super(Upsample,self).__init__(*m)




class UNetConvBlock(nn.Module):
    def __init__(self, in_size, out_size, slope=0.2, bias=True):
        super(UNetConvBlock, self).__init__()
        block = []

        block.append(nn.Conv2d(in_size, out_size, kernel_size=3, padding=1, bias=bias))
        block.append(nn.LeakyReLU(slope, inplace=bias))
        block.append(nn.Conv2d(out_size, out_size, kernel_size=3, padding=1, bias=bias))
        block.append(nn.LeakyReLU(slope, inplace=bias))

        self.block = nn.Sequential(*block)

    def forward(self, x):
        out = self.block(x)
        return out
class UNetUpBlock(nn.Module):
    def __init__(self, in_size, out_size, slope=0.2, bias=True):
        super(UNetUpBlock, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear',
                              align_corners=True)  # nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, bias=bias)
        self.conv_block = UNetConvBlock(in_size, out_size, slope, bias)

    def center_crop(self, layer, target_size):
        _, _, layer_height, layer_width = layer.size()
        diff_y = (layer_height - target_size[0]) // 2
        diff_x = (layer_width - target_size[1]) // 2
        return layer[:, :, diff_y:(diff_y + target_size[0]), diff_x:(diff_x + target_size[1])]

    def forward(self, x, bridge):
        up = self.up(x)
        if up.shape[2] != bridge.shape[2]:
            up = self.up(up)
        crop1 = self.center_crop(bridge, up.shape[2:])
        out = torch.cat([up, crop1], 1)
        out = self.conv_block(out)

        return out


class UNetUpBlock_nocat(nn.Module):
    def __init__(self, in_size, out_size, slope=0.2, bias=True):
        super(UNetUpBlock_nocat, self).__init__()
        self.conv_block = UNetConvBlock(in_size, out_size, slope, bias)

    def forward(self, x):
        out = self.conv_block(x)

        return out


class UNetBlock_cat(nn.Module):
    def __init__(self, in_size, out_size, slope=0.2, bias=True):
        super(UNetBlock_cat, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear',
                              align_corners=True)  # nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, bias=bias)
        self.conv_block = UNetConvBlock(in_size, out_size, slope, bias)

    def forward(self, x, bridge):
        out = torch.cat([x, bridge], 1)
        out = self.conv_block(out)

        return out


class GRN(nn.Module):
    """ GRN (Global Response Normalization) layer
    """

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        Gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x


class LayerNorm(nn.Module):
    """ LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


