import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import glob
import torch
import numpy as np
from tqdm.auto import tqdm
from torch.utils.data.dataloader import DataLoader
from torchvision.utils import save_image
from PIL import Image
from torchvision.transforms import ToPILImage
import random
import os
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
import argparse
import yaml
import matplotlib as mpl
import matplotlib.pyplot as plt
from dataset import CustomDataset
from collections import defaultdict
from collections import OrderedDict
import segmentation_models_pytorch as smp
from models.resunet import ResUNet
from models.ResNeXtUNet import ResNeXtUNet
from models.efficientnet import EfficientNetUNet
from util import *

parser = argparse.ArgumentParser(description="project")
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--save_path", required=True)
parser.add_argument("--pth_path", required=True)


args = parser.parse_args()
cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)

mean = np.array(cfg["paths"]["all"]["mean"]) if cfg["dataset"] == "all" else np.array(
    cfg["paths"]["cluster"][f"cluster{cfg.get('cluster_idx', 0)}"]["mean"])
std = np.array(cfg["paths"]["all"]["std"]) if cfg["dataset"] == "all" else np.array(
    cfg["paths"]["cluster"][f"cluster{cfg.get('cluster_idx', 0)}"]["std"])

device = "cuda" if torch.cuda.is_available() else "cpu"

figure_path = f"{args.save_path}/figure"
os.makedirs(figure_path, exist_ok=True)
patch_subfolder = os.path.join(args.save_path, "patched")
os.makedirs(patch_subfolder, exist_ok=True)

# Fix Seed
def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

seed_everything(cfg["training"]["seed"])

if cfg["dataset"] == "all":
    test_path = cfg["paths"]["all"].get("test_path", None)
else:
    cluster_key = f"cluster{cfg.get('cluster_idx', 0)}"
    test_path = cfg["paths"]["cluster"][cluster_key].get("test_path", None)
    
test_path = sorted(glob.glob(f"{test_path}/**/*.png", recursive=True))
test_img_path = [f for f in test_path if f.endswith("original.png")]
test_label_path = [f for f in test_path if f.endswith("masked.png")]
test_img_names = [os.path.basename(path) for path in test_img_path]

test_transform = A.Compose(
    [
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ]
)

# test data set
test_set = CustomDataset(
    image_paths=test_img_path,
    mask_paths=test_label_path,
    cfg=cfg,
    transform=test_transform
)
test_loader = DataLoader(test_set, batch_size=cfg["training"]["batch_size"], shuffle=False)
print(f"Number of test samples: {len(test_set)}")

# Set Model
if cfg["training"]["model"] == "unet":
    model = ResUNet(num_classes=1, output_size=cfg["training"]["patch_size"])
elif cfg["training"]["model"] == "efficientnet":
    model = smp.Unet(
        encoder_name="efficientnet-b5",  # EfficientNet-B5 backbone
        encoder_weights=None, #"imagenet",      # pretrained weights from ImageNet
        in_channels=3,                   # RGB input images
        classes=1,                      # number of output classes
        activation=None,                # no activation; apply in loss/postprocess if needed
    )
elif cfg["training"]["model"] == "resnetXt":
    model = smp.Unet(
        encoder_name="resnext101_32x8d",     # ResNeXt-101 32x8d backbone
        encoder_weights="imagenet",           # pretrained weights from ImageNet-1k
        in_channels=3,                        # RGB input images
        classes=1,                           # number of output classes
        activation=None,                     # no activation; apply in loss/postprocess if needed
        output_size=cfg["training"]["patch_size"],
    )
elif cfg["training"]["model"] == "fpn":
    model = smp.FPN(
        encoder_name=cfg["training"][
            "backbone"
        ],  # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
        encoder_weights="imagenet",  # use `imagenet` pre-trained weights for encoder initialization
        in_channels=3,  # model input channels (1 for gray-scale images, 3 for RGB, etc.)
        classes=1,  # model output channels (number of classes in your dataset)
        activation=None,
    )

elif cfg["training"]["model"] == "deeplabv3+":
    model = smp.DeepLabV3Plus(
        encoder_name=cfg["training"]["backbone"],
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None,
        decoder_atrous_rates=cfg["training"]["dilations"],
    )
elif cfg["training"]["model"] == "pspnet+":
    model = smp.PSPNet(
        encoder_name=cfg["training"][
            "backbone"
        ],  # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
        encoder_weights="imagenet",  # use `imagenet` pre-trained weights for encoder initialization
        in_channels=3,  # model input channels (1 for gray-scale images, 3 for RGB, etc.)
        classes=1,  # model output channels (number of classes in your dataset)
        activation=None,
        psp_use_batchnorm=True,
    )
else:
    raise ValueError("Unknown model type")
    
model = model.to(device)
loaded_state_dict = torch.load(args.pth_path)
new_state_dict = OrderedDict()
for n, v in loaded_state_dict["model"].items():
    name = n.replace("module.", "")
    new_state_dict[name] = v

model.load_state_dict(new_state_dict)
model.eval()

loss_meter = AverageMeter()
score_meter = AverageMeter()
sens_meter = AverageMeter()
metric = TverskyMetric().to(device)

# Figure output
def denormalize(tensor, mean=mean, std=std):
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor
    
def merge_patches(patch_preds, coords, img_size, patch_size):
    merged = np.zeros((img_size, img_size), dtype=np.float32)
    counts = np.zeros_like(merged)
    for pred, (y, x) in zip(patch_preds, coords):
        h, w = pred.shape
        merged_y_slice = slice(y, min(y+h, img_size))
        merged_x_slice = slice(x, min(x+w, img_size))
        pred_y_slice = slice(0, min(h, img_size - y))
        pred_x_slice = slice(0, min(w, img_size - x))
        merged[merged_y_slice, merged_x_slice] += pred[pred_y_slice, pred_x_slice]
        counts[merged_y_slice, merged_x_slice] += 1
    counts[counts == 0] = 1
    merged /= counts
    return merged

mpl.rcParams["image.cmap"] = "inferno"

def Test(model, metric, test_loader, device, test_img_names):
    count = 0
    model.eval()
    patch_preds_per_img = defaultdict(list)
    patch_coords_per_img = defaultdict(list)
    with torch.no_grad():
        for imgs, labels, filenames, coords in tqdm(test_loader):
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            outputs = torch.squeeze(outputs)
            preds = torch.ge(torch.sigmoid(outputs), 0.9).float()
            scores, losses, sens = metric(outputs, labels)
            loss_meter.update(losses.item(), imgs.size(0))
            score_meter.update(scores.item(), imgs.size(0))
            sens_meter.update(sens.item(), imgs.size(0))
            ys, xs = coords  # Assuming coords is list of tensors [ys_tensor, xs_tensor]
            ys = ys.tolist()
            xs = xs.tolist()
            coords_pairs = list(zip(ys, xs))
            for i in range(len(filenames)):
                fname = filenames[i]
                coord = coords_pairs[i]
                pred_np = preds[i].cpu().numpy()
                patch_preds_per_img[fname].append(pred_np)
                patch_coords_per_img[fname].append(coord)
                # Save individual patch prediction images
                pred_mask = preds[i].cpu()
                base_filename = os.path.basename(fname)
                pred_filename = f"{os.path.splitext(base_filename)[0]}_patch_{coord[0]}_{coord[1]}_pred.png"
                patch_save_path = os.path.join(patch_subfolder, pred_filename)
                save_image(pred_mask.unsqueeze(0), patch_save_path)
                sigmoid_outputs = torch.sigmoid(outputs[i]).flatten().cpu().numpy()

                plt.figure(figsize=(8, 6))
                plt.hist(sigmoid_outputs, bins=50, range=(0,1), color='blue', alpha=0.7)
                plt.yscale('log')
                plt.title(f"Histogram of Sigmoid Outputs: {base_filename}")
                plt.xlabel("Sigmoid Probability")
                plt.ylabel("Frequency (log scale)")
                plt.grid(True)
                
                hist_name = f"{base_filename}_sigmoid_histogram.png"
                hist_path = os.path.join(figure_path, hist_name)
                plt.savefig(hist_path, bbox_inches='tight')
                plt.close()
                """
                # Load and resize original full image for display
                raw_img = Image.open(fname).resize((cfg["training"]["img_size"], cfg["training"]["img_size"]))
                # Plot original, normalized, label, prediction for this patch
                plt.subplot(1, 3, 1)
                plt.title("original")
                plt.imshow(raw_img)
                plt.axis('off')

                plt.subplot(1, 3, 2)
                plt.title("label")
                plt.imshow(labels[i].cpu())
                plt.axis('off')

                plt.subplot(1, 3, 3)
                plt.title("predicted")
                plt.imshow(preds[i].cpu())
                plt.axis('off')

                plt.tight_layout()
                plot_filename = f"{os.path.splitext(base_filename)[0]}_patch_{coord[0]}_{coord[1]}_plot.png"
                plt.savefig(os.path.join(patch_subfolder, plot_filename), bbox_inches="tight")
                plt.clf()
                """
                count += 1

    # After all patches tested, merge and save full images
    for fname in patch_preds_per_img.keys():
        merged_pred = merge_patches(patch_preds_per_img[fname], patch_coords_per_img[fname], cfg["training"]["img_size"], cfg["training"]["patch_size"])
        plot_patched_filename = f"{os.path.splitext(os.path.basename(fname))[0]}_merged_pred.png"
        save_path_pred_merged = os.path.join(figure_path, plot_patched_filename)
        cv2.imwrite(save_path_pred_merged, (merged_pred * 255).astype(np.uint8))
        orig_img_path = fname
        label_img_path = fname.replace("original.png", "masked.png")
        
        orig_img = Image.open(orig_img_path).resize((cfg["training"]["img_size"], cfg["training"]["img_size"]))
        label_img = Image.open(label_img_path).convert('L').resize((cfg["training"]["img_size"], cfg["training"]["img_size"]))
        pred_img = Image.fromarray((merged_pred * 255).astype(np.uint8))
        
        # Plot all three side-by-side
        plt.figure(figsize=(15,5))
        
        plt.subplot(1,3,1)
        plt.title("Original Image")
        plt.imshow(orig_img)
        plt.axis('off')
        
        plt.subplot(1,3,2)
        plt.title("Label")
        plt.imshow(label_img, cmap='gray')
        plt.axis('off')
        
        plt.subplot(1,3,3)
        plt.title("Predicted")
        plt.imshow(pred_img, cmap='gray')
        plt.axis('off')
        
        plot_merged_filename = f"{os.path.splitext(os.path.basename(fname))[0]}_merged_plot.png"
        save_path_plot_merged = os.path.join(figure_path, plot_merged_filename)
        plt.tight_layout()
        plt.savefig(save_path_plot_merged, bbox_inches='tight')
        plt.close()
        
    print(f"Test Loss: {loss_meter.avg}")
    print(f"Test Score: {score_meter.avg}")
    print(f"Test Sensitivity: {sens_meter.avg}")

    loss_meter.reset()
    score_meter.reset()
    sens_meter.reset()

    return


# RUN
if __name__ == "__main__":
    Test(model, metric, test_loader, device, test_img_names)
