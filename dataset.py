from torch.utils.data.dataset import Dataset
import numpy as np
from PIL import Image
import os
import cv2

def extract_patches(image, patch_size):
    h, w = image.shape[:2]
    patches = []
    coords = []
    for y in range(0, h, patch_size):
        for x in range(0, w, patch_size):
            patch = image[y:y+patch_size, x:x+patch_size]
            if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
                patch = cv2.copyMakeBorder(
                    patch,
                    0,
                    patch_size - patch.shape[0],
                    0,
                    patch_size - patch.shape[1],
                    cv2.BORDER_CONSTANT,
                    value=0)
            patches.append(patch)
            coords.append((y, x))
    return patches, coords

# Custom Dataset to load patches from images & masks
class CustomDataset(Dataset):
    def __init__(self, image_paths, mask_paths, cfg, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.cfg = cfg
        self.transform = transform
        
        self.patches = []
        self.patch_coords = []
        self.patch_labels = []
        np.random.seed(cfg["training"]["seed"])
        for img_path, mask_path in zip(image_paths, mask_paths):
            img = np.array(Image.open(img_path).convert('RGB'))
            mask = np.array(Image.open(mask_path))
            patches_img, coords = extract_patches(img, cfg["training"]["patch_size"])
            patches_mask, _ = extract_patches(mask, cfg["training"]["patch_size"])
            self.patches.extend(patches_img)
            self.patch_coords.extend([(img_path, c) for c in coords])
            self.patch_labels.extend(patches_mask)

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, i):
        image = self.patches[i]
        mask = self.patch_labels[i]
        filename, coord = self.patch_coords[i]
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        return image, mask, filename, coord
