import random
import numpy as np
def paired_random_crop(img_gts,img_lqs,lq_patch_size,scale,gt_path):
    if not isinstance(img_gts,list):
        img_gts = [img_gts]
    if not isinstance(img_lqs,list):
        img_lqs=[img_lqs]

        h_lq,w_lq,_ = img_lqs[0].shape
        h_gt,w_gt,_ = img_gts[0].shape

        gt_patch_size = int(lq_patch_size*scale)
        if h_gt != h_lq * scale or w_gt != w_lq * scale:
            raise ValueError(
                f'Scale mismatches. GT ({h_gt}, {w_gt}) is not {scale}x ',
                f'multiplication of LQ ({h_lq}, {w_lq}).')
        if h_lq < lq_patch_size or w_lq < lq_patch_size:
            raise ValueError(f'LQ ({h_lq}, {w_lq}) is smaller than patch size '
                             f'({lq_patch_size}, {lq_patch_size}). '
                             f'Please remove {gt_path}.')

        top = random.randint(0, h_lq - lq_patch_size)
        left = random.randint(0, w_lq - lq_patch_size)
        img_lqs = [
            v[top:top + lq_patch_size, left:left + lq_patch_size,...]
            for v in img_lqs
        ]
        top_gt, left_gt = int(top * scale), int(left * scale)
        img_gts = [
            v[top_gt:top_gt + gt_patch_size, left_gt:left_gt + gt_patch_size, ...]
            for v in img_gts
        ]

        if len(img_lqs) == 1:
            img_lqs = img_lqs[0]
        if len(img_gts) == 1:
            img_gts = img_gts[0]

        return img_lqs, img_gts


def data_augmentation(image, mode):
    """
    Performs data augmentation of the input image
    Input:
        image: a cv2 (OpenCV) image
        mode: int. Choice of transformation to apply to the image
                0 - no transformation
                1 - flip up and down
                2 - rotate counterwise 90 degree
                3 - rotate 90 degree and flip up and down
                4 - rotate 180 degree
                5 - rotate 180 degree and flip
                6 - rotate 270 degree
                7 - rotate 270 degree and flip
    """
    if mode == 0:
        # original
        out = image
    elif mode == 1:
        # flip up and down
        out = np.flipud(image)
    elif mode == 2:
        # rotate counterwise 90 degree
        out = np.rot90(image)
    elif mode == 3:
        # rotate 90 degree and flip up and down
        out = np.rot90(image)
        out = np.flipud(out)
    elif mode == 4:
        # rotate 180 degree
        out = np.rot90(image, k=2)
    elif mode == 5:
        # rotate 180 degree and flip
        out = np.rot90(image, k=2)
        out = np.flipud(out)
    elif mode == 6:
        # rotate 270 degree
        out = np.rot90(image, k=3)
    elif mode == 7:
        # rotate 270 degree and flip
        out = np.rot90(image, k=3)
        out = np.flipud(out)
    else:
        raise Exception('Invalid choice of image transformation')

    return out

def random_augmentation(*args):
    out = []
    flag_aug = random.randint(0,7)
    for data in args:
        out.append(data_augmentation(data, flag_aug).copy())
    return out























































