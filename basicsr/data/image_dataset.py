import copy
import random
import cv2
import torch
import numpy as np
from torch.utils import data as data
from torchvision.transforms.functional import normalize
from basicsr.utils import (FileClient, imfrombytes, imfrombytesDP, img2tensor,
                           padding, padding_DP, scandir)
from basicsr.data.transforms import paired_random_crop,random_augmentation
from basicsr.data.data_utils import paired_paths_from_folder



class Dataset_PairedImage(data.Dataset):
    def __init__(self,opt):
        super(Dataset_PairedImage, self).__init__()
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None

        self.gt_folder,self.lq_folder = opt['dataroot_gt'],opt['dataroot_lq']
        if 'filename_tmpl' in opt:
            self.filename_tmpl = opt['filename_tmpl']
        else:
            self.filename_tmpl = '{}'

        self.paths = paired_paths_from_folder(
            [self.lq_folder, self.gt_folder], ['lq', 'gt'],
            self.filename_tmpl)

        if self.opt['phase'] == 'train':
            self.geometric_augs = opt['geometric_augs']

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(
                self.io_backend_opt.pop('type'), **self.io_backend_opt)

        scale = self.opt['scale']
        index = index % len(self.paths)
        gt_path = self.paths[index]['gt_path']
        img_bytes = self.file_client.get(gt_path,'gt')
        try:
            img_gt = imfrombytes(img_bytes,float32=True)
        except:
            raise Exception("gt path {} not working".format(gt_path))

        lq_path = self.paths[index]['lq_path']
        img_bytes = self.file_client.get(lq_path,'lq')
        try:
            img_lq = imfrombytes(img_bytes,float32=True)
        except:
            raise Exception("lq path {} not working".format(lq_path))

        if self.popt['phase'] == 'train':
            gt_size = self.opt['gt_size']

            img_gt,img_lq = padding(img_gt,img_lq,gt_size)

            img_gt,img_lq = paired_random_crop(img_gt,img_lq,gt_size,scale,gt_path)

            # flip, rotation augmentations
            if self.geometric_augs:
                img_gt, img_lq = random_augmentation(img_gt, img_lq)
        img_gt,img_lq = img2tensor([img_gt,img_lq],bgr2rgb=True,float32=True)

        return {
            'lq': img_lq,
            'gt': img_gt,
            'lq_path': lq_path,
            'gt_path': gt_path
        }

    def __len__(self):
        return len(self.paths)

class Dataset_GuassianDenoising(data.Dataset):
    def __init__(self,opt):
        super(Dataset_GuassianDenoising, self).__init__()
        self.opt = opt
        if self.opt['phase'] == 'train':
            self.sigma_type = self.opt['sigma_type']
            self.sigma_range = self.opt['sigma']
            assert self.sigma_type in ['constant','random','choice']
        else:
            self.sigma_test = opt['sigma_test']

        self.in_ch = opt['in_ch']
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None

        self.gt_folder = opt['dataroot_gt']

        self.paths = sorted(list(scandir(self.gt_folder,full_path=True)))

        if self.opt['phase'] == 'train':
            self.geometric_augs = self.opt['geometric_augs']

    def __getitem__(self,index):
        if self.file_client is None:
            self.file_client = FileClient(
                self.io_backend_opt.pop("type"),**self.io_backend_opt)

        scale = self.opt['scale']
        index = index % len(self.paths)
        gt_path = self.paths[index]
        img_bytes = self.file_client.get(gt_path,'gt')
        if self.in_ch==3:
            try:
                img_gt = imfrombytes(img_bytes,float32=True)
            except:
                raise Exception("gt path {} not working".format(gt_path))

            img_gt = cv2.cvtColor(img_gt,cv2.COLOR_BGR2RGB)
        else:
            try:
                img_gt = imfrombytes(img_bytes, flag='grayscale', float32=True)
            except:
                raise Exception("gt path {} not working".format(gt_path))
            img_gt = np.expand_dims(img_gt,axis=2)

        img_lq = copy.deepcopy(img_gt)

        # augmentation for training
        if self.opt['phase'] == 'train':
            gt_size = self.opt['gt_size']
            img_gt,img_lq = padding(img_gt,img_lq,gt_size)

            img_gt,img_lq = paired_random_crop(img_gt,img_lq,gt_size,scale,gt_path)

            # flip, rotation
            if self.geometric_augs:
                img_gt,img_lq = random_augmentation(img_gt,img_lq)

            img_gt,img_lq = img2tensor([img_gt,img_lq],bgr2rgb=False,float32=True)

            if self.sigma_type == 'constant':
                sigma_value = self.sigma_range
            elif self.sigma_type == 'random':
                sigma_value = np.random.uniform(self.sigma_range[0], self.sigma_range[1])
            elif self.sigma_type == 'choice':
                sigma_value = random.choice(self.sigma_range)

            noise_level = torch.FloatTensor([sigma_value])/255.0
            noise = torch.randn(img_lq.size()).mul_(noise_level).float()
            img_lq.add_(noise)
        else:
            np.random.seed(0)
            img_lq += np.random.normal(0,self.sigma_test/255.0,img_lq.shape)

            img_gt,img_lq = img2tensor([img_gt,img_lq],bgr2rgb=False,float32=True)

        return {
            'lq': img_lq,
            'gt': img_gt,
            'lq_path': gt_path,
            'gt_path': gt_path
        }

    def __len__(self):
        return len(self.paths)

































