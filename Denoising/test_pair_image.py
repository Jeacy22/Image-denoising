import argparse
import numpy as np
import os
import cv2
import torch
import torch.nn.functional as F
import utils
from glob import glob
from scipy.ndimage import convolve
from tqdm import tqdm
from basicsr.models.archs.ConvNeXtV2Denoisying_arch import ConvNeXtV2Denoising
from basicsr.models.archs.CLIPDenoising_arch import CLIPDenoising

_default = {
    'input_dir_gt':r"G:\Siamese\data\new_data\MLdataset\training\derain\test\gt",
    "input_dir_lr":r"G:\Siamese\data\new_data\MLdataset\training\derain\test\rain",
    "save_image_path":r"G:\Siamese\data\new_data\MLdataset\testing\other\sample\test_nn\result\ours\WideField_BPAE\6"

}

def proc(tar_img, prd_img):
    PSNR = utils.calculate_psnr(tar_img, prd_img)
    SSIM = utils.calculate_ssim(tar_img, prd_img)
    return PSNR, SSIM


model_restoration = CLIPDenoising(num_blocks=[3, 4, 6, 3],inp_channels=3, out_channels=3, depth=5, wf=64, slope=0.2,
                                  bias=False,model_path = r'G:\Siamese\code\DP_CLIP\pretrained_model\RN50.pt')
'''model_restoration = ConvNeXtV2Denoising(pretrain=True, inp_channels=3, out_channels=3, depth=5, wf=768, slope=0.2,
                            bias=False,
                            model_path=r"G:\Siamese\code\DP_CLIP\pretrained_model\convnextv2_large_22k_224_ema.pt",
                            aug_level=0.05)'''
checkpoint = torch.load(r'G:\Siamese\code\DP_CLIP\weight\ours\derain\clip\net_g_223000.pth')
load_result = model_restoration.load_state_dict(checkpoint['params'])

model_restoration.cuda()
model_restoration.eval()
factor = 32
psnr_list = []; ssim_list = []
files_lr = glob(os.path.join(_default["input_dir_lr"], '*.jpg'))
for file_ in tqdm(files_lr):
    img_lr = utils.load_img(file_)
    filename = os.path.basename(file_)
    img_hr = utils.load_img(os.path.join(_default["input_dir_gt"], filename))

    img_lr = np.float32(img_lr) / 255.
    img_hr = np.float32(img_hr) / 255.

    img_lr = torch.from_numpy(img_lr).permute(2, 0, 1).float()
    input_ = img_lr.unsqueeze(0).cuda()

    h, w = input_.shape[2], input_.shape[3]
    H, W = ((h + factor) // factor) * factor, ((w + factor) // factor) * factor
    padh = H - h if h % factor != 0 else 0
    padw = W - w if w % factor != 0 else 0
    input_ = F.pad(input_, (0, padw, 0, padh), 'reflect')

    restored = model_restoration(input_)
    restored = restored[:, :, :h, :w]

    restored = torch.clamp(restored, 0, 1).cpu().detach().squeeze(0)
    restored =  restored.permute(1, 2, 0).numpy()
    restored = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)
    img_hr = cv2.cvtColor(img_hr, cv2.COLOR_BGR2RGB)
    img_lr = img_lr.permute(1, 2, 0).numpy()
    img_lr = cv2.cvtColor(img_lr, cv2.COLOR_BGR2RGB)
    #cv2.imwrite(os.path.join(_default['save_image_path'], "result.jpg"), restored*255)
    #cv2.imwrite(os.path.join(_default['save_image_path'], "input.jpg"), img_lr*255)
    #cv2.imwrite(os.path.join(_default['save_image_path'], "gt.jpg"), img_hr*255)
    psnr, ssim = proc(img_hr * 255.0, restored * 255.0)

    psnr_list.append(psnr)
    ssim_list.append(ssim)
print('psnr:{:.2f}, ssim:{:.3f}'.format(sum(psnr_list) / len(psnr_list),
                                                 sum(ssim_list) / len(ssim_list)))
