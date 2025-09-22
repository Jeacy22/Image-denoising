import os
from os import path as osp
import cv2
import numpy as np
from basicsr.utils import scandir
def padding(img_lq,img_gt,gt_size):
    h,w,_ = img_lq.shape
    h_pad = max(0,h-gt_size)
    w_pad = max(0,w-gt_size)
    if h_pad == 0 and w_pad ==0:
        return img_lq,img_gt

    img_lq = cv2.copyMakeBorder(img_lq,0,h_pad,0,w_pad,cv2.BORDER_REFLECT)
    img_gt = cv2.copyMakeBorder(img_gt,0,h_pad,0,w_pad,cv2.BORDER_REFLECT)

    if img_lq.ndim == 2:
        img_lq = np.expand_dims(img_lq,axis=2)
    if img_gt.ndim == 2:
        img_gt = np.expand_dims(img_gt,axis=2)
    return img_lq,img_gt


def paired_paths_from_folder(folders, keys, filename_tmpl):
    """Generate paired paths from folders.

    Args:
        folders (list[str]): A list of folder path. The order of list should
            be [input_folder, gt_folder].
        keys (list[str]): A list of keys identifying folders. The order should
            be in consistent with folders, e.g., ['lq', 'gt'].
        filename_tmpl (str): Template for each filename. Note that the
            template excludes the file extension. Usually the filename_tmpl is
            for files in the input folder.

    Returns:
        list[str]: Returned path list.
    """
    assert len(folders) == 2, (
        'The len of folders should be 2 with [input_folder, gt_folder]. '
        f'But got {len(folders)}')
    assert len(keys) == 2, (
        'The len of keys should be 2 with [input_key, gt_key]. '
        f'But got {len(keys)}')
    input_folder, gt_folder = folders
    input_key, gt_key = keys

    input_paths = list(scandir(input_folder))
    gt_paths = list(scandir(gt_folder))

    assert len(input_paths) == len(gt_paths), (
        f'{input_key} and {gt_key} datasets have different number of images: '
        f'{len(input_paths)}, {len(gt_paths)}.')
    paths = []
    for idx in range(len(gt_paths)):
        gt_path = gt_paths[idx]
        basename, ext = osp.splitext(osp.basename(gt_path))
        input_path = input_paths[idx]
        basename_input, ext_input = osp.splitext(osp.basename(input_path))
        input_name = f'{filename_tmpl.format(basename)}{ext_input}'
        input_path = osp.join(input_folder, input_name)
        assert input_name in input_paths, (f'{input_name} is not in '
                                           f'{input_key}_paths.')
        gt_path = osp.join(gt_folder, gt_path)
        paths.append(
            dict([(f'{input_key}_path', input_path),
                  (f'{gt_key}_path', gt_path)]))
    return paths














































