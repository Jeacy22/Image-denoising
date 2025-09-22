import argparse
import os
import torch
import random
import cv2
import numpy as np

from utils import calculate_psnr,calculate_ssim
import copy
from basicsr.models.archs.CLIPDenoising_arch import CLIPDenoising
from basicsr.models.archs.ConvNeXtV2Denoisying_arch import ConvNeXtV2Denoising
import torch.nn.functional as F
from basicsr.models.archs.DenseNetDenoising_arch import DenseNetDenoising
from basicsr.models.archs.ResNetDenoising_arch import ResNetDenoising
import utils
from basicsr.models.archs.arch_util import default_init_weights

def load_dict(path,model):
    model.apply(default_init_weights)
    dict_pre = torch.load(path)['params']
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



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluation')
    parser.add_argument('--save_image_path', default=r"G:\Siamese\figure\image_result")


    args = parser.parse_args()

    #model = CLIPDenoising(inp_channels=3, out_channels=3, depth=5, wf=64, num_blocks=[3, 4, 6, 3],
                        #bias=False,model_path=r'G:\Siamese\code\DP_CLIP\pretrained_model\RN50.pt', aug_level=0.025)
    #model = ConvNeXtV2Denoising(pretrain=True,inp_channels=3, out_channels=3, depth=5, wf=768, slope=0.2,
                 #bias=False, model_path=r"G:\Siamese\code\DP_CLIP\pretrained_model\convnextv2_large_22k_224_ema.pt", aug_level=0.05)
    model = DenseNetDenoising(pretrain=False,inp_channels=3, out_channels=3, depth=6, wf=512, slope=0.2,
                 bias=False, model_path=None, aug_level=0.05)
    #model = ResNetDenoising(num_blocks=[3, 4, 6, 3], inp_channels=3, out_channels=3, depth=5, wf=64,
                                        #slope=0.2,bias=False, model_path=None, aug_level=0.05)

    checkpoint = torch.load(r'G:\Siamese\code\DP_CLIP\weight\ours\DenseNet\random\net_g_96000.pth')
    load_result = model.load_state_dict(checkpoint['params'])

    model.cuda()
    model.eval()
    factor = 32

    while True:
        image_file_1 = input("Input image filename: ")
        image_file_2 = input("Input image filename: ")
        try:

            image = cv2.imread(image_file_1)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w = image.shape[0], image.shape[1]

            images = []
            gts = []
            gt = cv2.imread(image_file_2)
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)

            image = image.astype(np.uint8) / 255
            image = np.clip(image, 0, 1).astype(np.float32)
            image = np.ascontiguousarray(image.transpose(2, 0, 1))
            images.append(image)
            images = torch.from_numpy(np.array(images)).type(torch.FloatTensor)

            gt = gt.astype(np.uint8) / 255
            gt = np.clip(gt, 0, 1).astype(np.float32)
            gt = np.ascontiguousarray(gt.transpose(2, 0, 1))
            gts.append(gt)
            gts = torch.from_numpy(np.array(gts)).type(torch.FloatTensor)

            h, w = images.shape[2], images.shape[3]
            H, W = ((h + factor) // factor) * factor, ((w + factor) // factor) * factor
            padh = H - h if h % factor != 0 else 0
            padw = W - w if w % factor != 0 else 0
            images = F.pad(images, (0, padw, 0, padh), 'reflect')


        except:
            print("Image could not be open! Try again!")
        else:
            with torch.no_grad():
                images = images.cuda()
                gts = gts.cuda()
                outputs = model(images)
                outputs = outputs[:, :, :h, :w]
                images = images[:,:,:h,:w]
                gts = gts[:, :, :h, :w]
                output = outputs[0].detach().cpu().numpy()
                gt = gts[0].detach().cpu().numpy()
                image = images[0].detach().cpu().numpy()
                output = (output.transpose(1, 2, 0) * 255.0).round()

                image = (image.transpose(1, 2, 0) * 255.0).round()
                gt = (gt.transpose(1, 2, 0) * 255).round()
            psnr = calculate_psnr(output, gt)
            ssim = calculate_ssim(output, gt)
            print("PSNR:", psnr)
            print("SSIM:", ssim)
            output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
            cv2.imwrite(os.path.join(args.save_image_path, "result.jpg"), output)
            cv2.imwrite(os.path.join(args.save_image_path, "input.jpg"), image)
            cv2.imwrite(os.path.join(args.save_image_path, "gt.jpg"), gt)
