"""Load the paired Low3/RGB evidence for each GenImage test entry."""
import random

import numpy as np
import torch
from PIL import Image
from bit_patch import eval_transform

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

class Images(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label, seed = self.rows[index]
        seed_all(seed)
        with Image.open(path) as image:
            image.load()
            return eval_transform(image.convert("RGB")), label
