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
from basicsr.models.archs.arch_util import default_init_weights

from basicsr.models.archs.CLIPDenoising_arch import CLIPDenoising
from basicsr.models.archs.ResNetDenoising_arch import ResNetDenoising
from basicsr.models.archs.DenseNetDenoising_arch import DenseNetDenoising
from basicsr.models.archs.ConvNeXtV2Denoisying_arch import ConvNeXtV2Denoising

import transplant

matlab = transplant.Matlab(jvm=False, desktop=False,print_to_stdout=False)


parser = argparse.ArgumentParser(description='Synthetic Color Denoising')

parser.add_argument('--input_dir', default=r'G:\Siamese\data\new_data\MLdataset\testing\testing_SR', type=str, help='Directory of validation images')

args = parser.parse_args()


def load_dict(path1,path2,model):
    model.load_state_dict(torch.load(path1)['params'])
    dict_pre = torch.load(path2)['params']
    model_dict = model.state_dict()
    load_key, no_load_key, temp_dict = [], [], {}
    for k,v in model_dict.items():
        if "encoder" not in k:
            if k in dict_pre.keys() and np.shape(dict_pre[k]) == np.shape(v):
                temp_dict[k] = dict_pre[k]
                load_key.append(k)
            else:
                no_load_key.append(k)

    model_dict.update(temp_dict)
    model.load_state_dict(model_dict)
    print("\nFail To Load Key:", str(no_load_key)[:500], "……\nFail To Load Key num:", len(no_load_key))
    return model
def proc(tar_img, prd_img):        
    PSNR = utils.calculate_psnr(tar_img, prd_img)
    SSIM = utils.calculate_ssim(tar_img, prd_img)
    return PSNR, SSIM

# network arch
'''
type: CLIPDenoising
inp_channels: 3
out_channels: 3
depth: 5
wf: 64 
num_blocks: [3, 4, 6, 3] 
bias: false
model_path: /data0/cj/model_data/ldm/stable-diffusion/RN50.pt

aug_level: 0.025
'''

model_restoration = DenseNetDenoising(pretrain=False,inp_channels=3, out_channels=3, depth=6, wf=512, slope=0.2,
                                  bias=False,model_path = r"G:\Siamese\code\DP_CLIP\pretrained_model\densenet169.pth")
checkpoint = torch.load(r'G:\Siamese\code\DP_CLIP\weight\ours\DenseNet\fine_tune\net_g_1000.pth')
load_result = model_restoration.load_state_dict(checkpoint['params'])




model_restoration.cuda()
model_restoration.eval()
##########################

factor = 32
gt_size = 224

datasets = ["testing_SR"]
noise_types = ['speckle']

for dataset in datasets:
    for noise_type in noise_types:

        if noise_type == 'gauss':
            sigmas = [20,30,40, 50, 60, 70]
        elif noise_type == 'poisson':
            sigmas = [1,1.5,2,2.5,3,3.5]
        elif noise_type == 'spatial_gauss':
            sigmas = [30,35,40, 45, 50, 55]
        elif noise_type == 'speckle':
            sigmas = [0.075,0.08,0.085,0.09,0.095,0.1]
        elif noise_type == 's&p':
            sigmas = [0.01,0.015, 0.02, 0.025, 0.03,0.035]


        for sigma_test in sigmas:
            psnr_list = []; ssim_list = []
            inp_dir = os.path.join(args.input_dir)
            files = glob(os.path.join(inp_dir, '*.png'))

            with torch.no_grad():
                for file_ in tqdm(files):
                    img_clean = utils.load_img(file_)
                    """
                    h, w, _ = img_clean.shape
                    h_pad = max(0, gt_size - h)
                    w_pad = max(0, gt_size - w)
                    if h_pad == 0 and w_pad == 0:
                        img_clean = img_clean
                    else:
                        img_clean = cv2.copyMakeBorder(img_clean, 0, h_pad, 0, w_pad, cv2.BORDER_REFLECT)
                    
                    """
                    img_clean = np.float32(img_clean)/255.

                    np.random.seed(seed=0)  # for reproducibility

                    # gaussian noise
                    if noise_type == 'gauss':
                        img = img_clean + np.random.normal(0, sigma_test/255., img_clean.shape)

                    # poisson noise
                    elif noise_type == 'poisson':
                        img = utils.add_poisson_noise(img_clean, scale=sigma_test)

                    elif noise_type == 'spatial_gauss':
                        noise = np.random.normal(0, sigma_test/255., img_clean.shape)
                        kernel = np.ones((3,3))/9.0
                        for chn in range(img_clean.shape[-1]):
                            noise[...,chn] = convolve(noise[...,chn], kernel)
                        img = img_clean + noise
                    elif noise_type == 'speckle':
                        img = matlab.imnoise(img_clean, 'speckle', sigma_test)  # noisy_level=0.024
                    elif noise_type == "s&p":
                        img = matlab.imnoise(img_clean, 'salt & pepper', sigma_test)

                    img = torch.from_numpy(img).permute(2,0,1).float()
                    input_ = img.unsqueeze(0).cuda()

                    # Padding in case images are not multiples of 8
                    h,w = input_.shape[2], input_.shape[3]
                    H,W = ((h+factor)//factor)*factor, ((w+factor)//factor)*factor
                    padh = H-h if h%factor!=0 else 0
                    padw = W-w if w%factor!=0 else 0
                    input_ = F.pad(input_, (0,padw,0,padh), 'reflect')

                    restored = model_restoration(input_)
                    restored = restored[:,:,:h,:w]

                    restored = torch.clamp(restored,0,1).cpu().detach().permute(0, 2, 3, 1).squeeze(0).numpy()
                    psnr, ssim = proc(img_clean*255.0, restored*255.0)

                    psnr_list.append(psnr); ssim_list.append(ssim)

            print('noise_type:{}, dataset:{}, sigma:{}, psnr:{:.2f}, ssim:{:.3f}'.format(noise_type, dataset, sigma_test,
                                    sum(psnr_list)/len(psnr_list), sum(ssim_list)/len(ssim_list)))
