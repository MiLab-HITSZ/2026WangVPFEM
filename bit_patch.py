"""Build the Low3/RGB input for VPFEM: 64 candidates, two variance-ranked regions."""

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import transforms, functional as TF


IMAGENET_MEAN = (.485, .456, .406)
IMAGENET_STD = (.229, .224, .225)
normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)


def local_k_moment(patch, k):
    a = np.asarray(patch, dtype=np.float32) / 255.0
    mean = cv2.boxFilter(a, -1, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT_101)
    var = np.maximum(0.0, cv2.boxFilter(a * a, -1, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT_101) - mean * mean)
    return float((var + 0.3 * var * var).mean())


def crop_bank(im):
    rgb = np.asarray(im.convert('RGB'), dtype=np.uint8)
    low = ((rgb & 7) * 36).astype(np.uint8)
    lowim = Image.fromarray(low)
    rgbim = Image.fromarray(rgb)
    if min(lowim.size) < 32:
        lowim = transforms.Resize((256, 256))(lowim)
        rgbim = transforms.Resize((256, 256))(rgbim)
    n = (256 // 32) ** 2
    pairs = []
    for _ in range(n):
        i, j, h, w = transforms.RandomCrop.get_params(lowim, (32, 32))
        pairs.append((TF.crop(lowim, i, j, h, w), TF.crop(rgbim, i, j, h, w)))
    return pairs


def tensor_patch(pil):
    arr = cv2.resize(np.asarray(pil, dtype=np.uint8), (256, 256), interpolation=cv2.INTER_LINEAR)
    return normalize(TF.to_tensor(Image.fromarray(arr)))


def eval_transform(im):
    bank = crop_bank(im)
    i = max(range(len(bank)), key=lambda t: local_k_moment(bank[t][0], 2))
    j = max(range(len(bank)), key=lambda t: local_k_moment(bank[t][0], 4))
    lo2, rg2 = bank[i]
    lo4, rg4 = bank[j]
    return torch.cat((tensor_patch(lo2), tensor_patch(rg2), tensor_patch(lo4), tensor_patch(rg4)), dim=0)
