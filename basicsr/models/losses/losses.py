from basicsr.models.losses.loss_util import weighted_loss
from torch.nn import functional as F
import torch.nn as nn
_reduction_modes = ['none', 'mean', 'sum']

@weighted_loss
def l1_loss(input, target):
    return F.l1_loss(input,target, reduction='none')

@weighted_loss
def mse_loss(input, target):
    return F.mse_loss(input,target, reduction='none')

class L1Loss(nn.Module):
    def __init__(self,loss_weight=1.0,reduction='mean'):
        super(L1Loss,self).__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self,pred,target,weight=None):
        return self.loss_weight * l1_loss(pred,target,weight=weight,reduction=self.reduction)

class MSELoss(nn.Module):
    def __init__(self,loss_weight=1.0,reduction='mean'):
        super(MSELoss, self).__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction
    def forward(self,pred,target,weight=None):
        return self.loss_weight * mse_loss(pred,target,weight=weight,reduction=self.reduction)




















