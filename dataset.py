import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class GrayscaleColorizationDataset(Dataset):
    def __init__(self, root_dir, image_size=256):
        self.root_dir = root_dir
        self.paths = [os.path.join(root_dir, p) for p in os.listdir(root_dir) if p.lower().endswith(('png','jpg','jpeg'))]
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert('RGB')
        rgb = self.transform(img)  # 3xHxW

        # 生成灰度输入
        gray = 0.299 * rgb[0:1] + 0.587 * rgb[1:2] + 0.114 * rgb[2:3]

        return gray, rgb
