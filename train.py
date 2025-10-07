import argparse
import yaml
import glob
import torch
import numpy as np
import torch.multiprocessing as mp
import random
import os
from albumentations.pytorch.transforms import ToTensorV2
import albumentations as A
from train_worker import main_worker
from train_dataset import CustomDataset
from functions import get_patch_paths, extract_and_augment_patches, load_image_mask, save_patch_image, save_patch_mask, save_aug
import matplotlib.pyplot as plt
from PIL import Image
import cv2

torch.cuda.empty_cache()

parser = argparse.ArgumentParser(description="project")
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--save_path", required=True)

args = parser.parse_args()

# Load configs
cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)

dataset = cfg.get("dataset", "all")
cluster_idx = cfg.get("cluster_idx", 0)

if dataset == "all":
    train_path = cfg["paths"]["all"]["train_path"]
    val_path = cfg["paths"]["all"]["val_path"]
    mean = np.array(cfg["paths"]["all"]["mean"])
    std = np.array(cfg["paths"]["all"]["std"])
else:
    cluster_keys = ["cluster0", "cluster1", "cluster2", "cluster3"]
    cluster_key = cluster_keys[cluster_idx]
    train_path = cfg["paths"]["cluster"][cluster_key]["train_path"]
    val_path = cfg["paths"]["cluster"][cluster_key]["val_path"]
    mean = np.array(cfg["paths"]["cluster"][cluster_key]["mean"])
    std = np.array(cfg["paths"]["cluster"][cluster_key]["std"])

device = "cuda" if torch.cuda.is_available() else "cpu"

log_dir = f"{args.save_path}/log_dir"
os.makedirs(log_dir, exist_ok=True)

pth_path = f"{args.save_path}/pth"
os.makedirs(pth_path, exist_ok=True)

lr_log_dir = os.path.join(args.save_path, "lr")
os.makedirs(lr_log_dir, exist_ok=True)

# Seed Fixing
def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

seed_everything(cfg["training"]["seed"])
    
# Load Data
train_path = sorted(glob.glob(f"{train_path}/*.png", recursive=False))
train_img_path = []
train_label_path = []

for file in train_path:
    if file.endswith("masked.png"):
        train_label_path.append(file)
    elif file.endswith("original.png"):
        train_img_path.append(file)

val_path = sorted(glob.glob(f"{val_path}/*.png", recursive=False))
val_img_path = []
val_label_path = []

for file in val_path:
    if file.endswith("masked.png"):
        val_label_path.append(file)
    elif file.endswith("original.png"):
        val_img_path.append(file)
    
patch_size = cfg["training"]["patch_size"]

train_patch_dir = os.path.join(os.path.dirname(train_path[0]), f"patches_{patch_size}")
os.makedirs(train_patch_dir, exist_ok=True)
train_img_patch_paths, train_label_patch_paths = get_patch_paths(train_patch_dir)
if len(train_img_patch_paths) == 0 or len(train_label_patch_paths) == 0:
    train_img_patch_paths = []
    train_label_patch_paths = []
    for img_p, label_p in zip(train_img_path, train_label_path):
        image = cv2.cvtColor(cv2.imread(img_p), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(label_p, cv2.IMREAD_GRAYSCALE)
        h, w = image.shape[:2]
        base_name = os.path.splitext(os.path.basename(img_p))[0].replace("original", "")
        for y in range(0, h, patch_size):
            for x in range(0, w, patch_size):
                patch_img = image[y:y+patch_size, x:x+patch_size]
                patch_mask = mask[y:y+patch_size, x:x+patch_size]
                pad_h = patch_size - patch_img.shape[0]
                pad_w = patch_size - patch_img.shape[1]
                if pad_h > 0 or pad_w > 0:
                    patch_img = np.pad(patch_img, ((0, pad_h), (0, pad_w), (0,0)), 'constant', constant_values=0)
                    patch_mask = np.pad(patch_mask, ((0, pad_h), (0, pad_w)), 'constant', constant_values=0)
                # Save patches to files with coordinates in name
                patch_img_name = f"{base_name}_y{y}_x{x}_original.png"
                patch_mask_name = f"{base_name}_y{y}_x{x}_masked.png"
                patch_img_path = os.path.join(train_patch_dir, patch_img_name)
                patch_mask_path = os.path.join(train_patch_dir, patch_mask_name)
                Image.fromarray(patch_img).save(patch_img_path)
                Image.fromarray(patch_mask).save(patch_mask_path)
                train_img_patch_paths.append(patch_img_path)
                train_label_patch_paths.append(patch_mask_path)

val_patch_dir = os.path.join(os.path.dirname(val_path[0]), f"patches_{patch_size}")
os.makedirs(val_patch_dir, exist_ok=True)
val_img_patch_paths, val_label_patch_paths = get_patch_paths(val_patch_dir)
if len(val_img_patch_paths) == 0 or len(val_label_patch_paths) == 0:
    val_img_patch_paths = []
    val_label_patch_paths = []
    for img_p, label_p in zip(val_img_path, val_label_path):
        image = cv2.cvtColor(cv2.imread(img_p), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(label_p, cv2.IMREAD_GRAYSCALE)
        h, w = image.shape[:2]
        base_name = os.path.splitext(os.path.basename(img_p))[0].replace("original", "")
        for y in range(0, h, patch_size):
            for x in range(0, w, patch_size):
                patch_img = image[y:y+patch_size, x:x+patch_size]
                patch_mask = mask[y:y+patch_size, x:x+patch_size]
                pad_h = patch_size - patch_img.shape[0]
                pad_w = patch_size - patch_img.shape[1]
                if pad_h > 0 or pad_w > 0:
                    patch_img = np.pad(patch_img, ((0, pad_h), (0, pad_w), (0,0)), 'constant', constant_values=0)
                    patch_mask = np.pad(patch_mask, ((0, pad_h), (0, pad_w)), 'constant', constant_values=0)
                patch_img_name = f"{base_name}_y{y}_x{x}_original.png"
                patch_mask_name = f"{base_name}_y{y}_x{x}_masked.png"
                patch_img_path = os.path.join(val_patch_dir, patch_img_name)
                patch_mask_path = os.path.join(val_patch_dir, patch_mask_name)
                Image.fromarray(patch_img).save(patch_img_path)
                Image.fromarray(patch_mask).save(patch_mask_path)
                val_img_patch_paths.append(patch_img_path)
                val_label_patch_paths.append(patch_mask_path)

# transform
train_transform = A.Compose(
    [
        A.Normalize(mean, std),
        A.HorizontalFlip(p=0.5), 
        A.RandomRotate90(p=0.5), 
        A.Rotate(limit=45, p=0.5),
        A.VerticalFlip(p=0.5),
        #A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=45, p=0.5),
        #A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.5),
        #A.ElasticTransform(alpha=1, sigma=50, p=0.5),
        ToTensorV2(transpose_mask=True),
    ]
)

val_transform = A.Compose(
    [
        A.Normalize(mean, std),
        A.HorizontalFlip(p=0.5), 
        A.RandomRotate90(p=0.5), 
        A.Rotate(limit=45, p=0.5),
        A.VerticalFlip(p=0.5),
        #A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=45, p=0.5),
        #A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.5),
        #A.ElasticTransform(alpha=1, sigma=50, p=0.5),
        ToTensorV2(transpose_mask=True),
    ]
)

train_set = CustomDataset(
    img_path=train_img_patch_paths,
    mask_path=train_label_patch_paths,
    cfg=cfg,
    transform=train_transform,
)

val_set = CustomDataset(
    img_path=val_img_patch_paths, 
    mask_path=val_label_patch_paths, 
    cfg=cfg, 
    transform=val_transform
)

"""
save_dir = 'augmented_composites'
save_aug(save_dir, train_set, n=50)
"""

print(f"Number of training samples: {len(train_set)}")
#print(f"Number of validation samples: {len(val_set)}")

# Distributed Data Parallel(DDP) RUN
if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    mp.spawn(
        main_worker,
        nprocs=world_size,
        args=(world_size, train_set, val_set, cfg, pth_path, log_dir, lr_log_dir),
        join=True,
    )
