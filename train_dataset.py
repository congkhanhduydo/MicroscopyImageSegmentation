from torch.utils.data.dataset import Dataset
import numpy as np
from PIL import Image
import os

# Custom Dataset
class CustomDataset(Dataset):
    def __init__(self, img_path, mask_path, cfg, transform=None):
        self.image = img_path
        self.mask = mask_path
        n_samples = len(self.image)
        self.cfg = cfg
        np.random.seed(cfg["training"]["seed"])
        idxs = np.random.permutation(range(n_samples))
        idxs = np.array(idxs).astype(int)
        self.image = np.array(self.image)[idxs]
        self.mask = np.array(self.mask)[idxs]
        self.filenames = np.array([os.path.basename(p) for p in img_path])[idxs] #Shuffle file names with images
        self.transform = transform

    def __len__(self):
        return len(self.image)

    def __getitem__(self, i):
        image = np.array(Image.open(self.image[i]))
        mask = np.array(Image.open(self.mask[i]))
        #print(f"Image shape: {image.shape}, Mask shape: {mask.shape}")
        data = self.transform(image=image, mask=mask)
        image = data["image"]
        mask = data["mask"]
        filename = self.filenames[i]
        return image, mask, filename