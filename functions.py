import glob
import torch
import numpy as np
import os
from PIL import Image
import cv2
import matplotlib.pyplot as plt

def get_patch_paths(patch_dir):
    img_patch_paths = sorted(glob.glob(os.path.join(patch_dir, "*_original.png")))
    label_patch_paths = sorted(glob.glob(os.path.join(patch_dir, "*_masked.png")))
    return img_patch_paths, label_patch_paths

def extract_and_augment_patches(image, mask, patch_size, transform):
    h, w = image.shape[:2]
    patches_img = []
    patches_mask = []
    for y in range(0, h, patch_size):
        for x in range(0, w, patch_size):
            patch_img = image[y:y+patch_size, x:x+patch_size]
            patch_mask = mask[y:y+patch_size, x:x+patch_size]
            pad_h = patch_size - patch_img.shape[0]
            pad_w = patch_size - patch_img.shape[1]
            if pad_h > 0 or pad_w > 0:
                patch_img = np.pad(patch_img, ((0, pad_h), (0, pad_w), (0, 0)), 'constant', constant_values=0)
                patch_mask = np.pad(patch_mask, ((0, pad_h), (0, pad_w)), 'constant', constant_values=0)
            data = transform(image=patch_img, mask=patch_mask)
            patches_img.append(data["image"])
            patches_mask.append(data["mask"])
    return patches_img, patches_mask

def load_image_mask(img_path, mask_path):
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    return image, mask

def save_patch_image(patch, save_path):
    # patch is tensor or numpy ndarray in CxHxW or HxWxC format; handle accordingly
    if isinstance(patch, torch.Tensor):
        patch = patch.permute(1, 2, 0).cpu().numpy()  # C,H,W to H,W,C
    patch = (patch * 255).astype(np.uint8)  # Assuming normalized, scale to 0-255
    if patch.shape[2] == 1:  # grayscale image
        patch = patch.squeeze(axis=2)
    Image.fromarray(patch).save(save_path)

def save_patch_mask(patch, save_path):
    # patch is tensor or numpy array as mask of shape HxW or 1xHxW
    if isinstance(patch, torch.Tensor):
        patch = patch.squeeze().cpu().numpy()
    patch = (patch * 255).astype(np.uint8)  # mask binary to 0-255
    Image.fromarray(patch).save(save_path)

def save_aug(save_dir, train_set, n=50):
    os.makedirs(save_dir, exist_ok=True)
    k = 0
    for i in range(n):
        image, mask, fn = train_set[k]
        if hasattr(image, 'cpu'):
            image_np = image.cpu().numpy()
        else:
            image_np = image
        if image_np.shape[0] == 3:
            image_np = image_np.transpose(1, 2, 0)
        norm_image = (image_np.astype('float32') - image_np.min()) / (np.ptp(image_np) + 1e-8)
        if hasattr(mask, 'cpu'):
            mask_np = mask.cpu().numpy()
        else:
            mask_np = mask
        if len(mask_np.shape) == 3:
            mask_np = mask_np.squeeze()
        # Create a composite image (side by side)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(norm_image)
        axes[0].set_title('Augmented Image')
        axes[0].axis('off')
        axes[1].imshow(mask_np, cmap='gray')
        axes[1].set_title('Augmented Mask')
        axes[1].axis('off')
        fig.tight_layout()
        composite_path = os.path.join(save_dir, f"aug_pair{fn}_{i+1}.png")
        plt.savefig(composite_path, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)