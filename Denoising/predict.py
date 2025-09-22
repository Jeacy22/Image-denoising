import argparse
import os
import torch
import random
import cv2
import numpy as np
from scipy.ndimage import convolve
from utils import calculate_psnr,calculate_ssim
import copy
import transplant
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
def generate_poisson_noise(img, gray_noise=False):
    """Generate poisson noise.
    Ref: https://github.com/scikit-image/scikit-image/blob/main/skimage/util/noise.py#L37-L219
    Args:
        img (Numpy array): Input image, shape (h, w, c), range [0, 1], float32.
        scale (float): Noise scale. Default: 1.0.
        gray_noise (bool): Whether generate gray noise. Default: False.
    Returns:
        (Numpy array): Returned noisy image, shape (h, w, c), range[0, 1],
            float32.
    """
    if gray_noise:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # round and clip image for counting vals correctly
    vals = len(np.unique(img))
    vals = 2**np.ceil(np.log2(vals))
    out = np.float32(np.random.poisson(img * vals) / float(vals))
    noise = out - img
    if gray_noise:
        noise = np.repeat(noise[:, :, np.newaxis], 3, axis=2)
    return noise




matlab = transplant.Matlab(jvm=False, desktop=False)
def make_noisy(image,noisy_level,type,matlab = matlab):
    if type=='gaussian':
        noise = np.random.randn(*image.shape) * noisy_level / 255
        image = image+noise
    elif type=='poisson':
        image = utils.add_poisson_noise(image, scale=noisy_level)

    elif type == 'spatial_gauss':
        noise = np.random.normal(0, noisy_level / 255., image.shape)
        kernel = np.ones((3, 3)) / 9.0
        for chn in range(image.shape[-1]):
            noise[..., chn] = convolve(noise[..., chn], kernel)
        image = image + noise
    elif type=='speckle':
        image = matlab.imnoise(image,'speckle', noisy_level)
    elif type =="s&p":
        image = matlab.imnoise(image, 'salt & pepper', noisy_level)
    else:
        print('Unknown noise')
    return image

def process_image(image,noisy_level,type):
    image_lrs = []
    image_gts = []
    h, w = image.shape[0:2]
    crop_pad_size = int(224)
    if h < crop_pad_size or w < crop_pad_size:
        pad_h = max(0, crop_pad_size - h)
        pad_w = max(0, crop_pad_size - w)
        image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    if image.shape[0] > crop_pad_size or image.shape[1] > crop_pad_size:
        h, w = image.shape[0:2]
        #top = random.randint(0, h - crop_pad_size)
        #left = random.randint(0, w - crop_pad_size)
        top = int((h - crop_pad_size)/2)
        left = int((w - crop_pad_size)/2)
        image = image[top:top + crop_pad_size, left:left + crop_pad_size, ...]

    image = image.astype(np.uint8) / 255
    if image.dtype == 'float64':
        image = image.astype('float32')
    gt = copy.deepcopy(image)

    image = make_noisy(image,noisy_level,type)
    image = np.clip(image, 0, 1).astype(np.float32)
    image = np.ascontiguousarray(image.transpose(2, 0, 1))
    image_lrs.append(image)
    image_lrs = torch.from_numpy(np.array(image_lrs)).type(torch.FloatTensor)

    gt = np.ascontiguousarray(gt.transpose(2, 0, 1))
    image_gts.append(gt)
    image_gts = torch.from_numpy(np.array(image_gts)).type(torch.FloatTensor)

    return image_lrs,image_gts

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluation')
    parser.add_argument('--save_image_path', default=r"G:\Siamese\figure\image_result")


    args = parser.parse_args()

    model = CLIPDenoising(inp_channels=3, out_channels=3, depth=5, wf=64, num_blocks=[3, 4, 6, 3],
                        bias=False,model_path=r'G:\Siamese\code\DP_CLIP\pretrained_model\RN50.pt', aug_level=0.025)
    #model = ConvNeXtV2Denoising(pretrain=True,inp_channels=3, out_channels=3, depth=5, wf=768, slope=0.2,
                 #bias=False, model_path=r"G:\Siamese\code\DP_CLIP\pretrained_model\convnextv2_large_22k_224_ema.pt", aug_level=0.05)
    #model = DenseNetDenoising(pretrain=False,inp_channels=3, out_channels=3, depth=6, wf=512, slope=0.2,
                 #bias=False, model_path=None, aug_level=0.05)
    #model = ResNetDenoising(num_blocks=[3, 4, 6, 3], inp_channels=3, out_channels=3, depth=5, wf=64,
                                        #slope=0.2,bias=False, model_path=None, aug_level=0.05)

    checkpoint = torch.load(r'G:\Siamese\code\DP_CLIP\weight\ours\DLIP\sigma20\net_g_236000.pth')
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

        except:
            print("Image could not be open! Try again!")
        else:
            images, gts = process_image(image, noisy_level=3, type="poisson")
            with torch.no_grad():
                images = images.cuda()
                gts = gts.cuda()
                outputs = model(images)
                outputs = torch.clamp(outputs, 0, 1)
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
