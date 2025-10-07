import torch
import os
from tqdm.auto import tqdm
import segmentation_models_pytorch as smp
from torch.optim.adam import Adam
from torch.utils.data.dataloader import DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from collections import OrderedDict
from models.resunet import ResUNet
from models.ResNeXtUNet import ResNeXtUNet
from models.efficientnet import EfficientNetUNet
from util import *
from torchvision.utils import save_image

def validation(model, metric, val_loader, device):
    val_loss_meter = AverageMeter()
    val_score_meter = AverageMeter()
    model.eval()
    with torch.no_grad():
        for img, label, filename in tqdm(val_loader):
            out = model(img.to(device))
            out = torch.squeeze(out)
            pred = torch.ge(out.sigmoid(), 0.5).float()
            label = torch.squeeze(label).to(device)
            score_criteria, criterion, _ = metric(out, label)
            score = score_criteria#(pred, label)
            loss = criterion#(out, label.type(torch.FloatTensor).to(device))
            val_score_meter.update(score.item())
            val_loss_meter.update(loss.item())
        val_score_mean = val_score_meter.avg
        val_loss_mean = val_loss_meter.avg
        val_score_meter.reset()
        val_loss_meter.reset()
    return val_score_mean, val_loss_mean


def train(
    model,
    metric,
    optimizer,
    train_loader,
    val_loader,
    scheduler,
    device,
    cfg,
    pth_path,
    log_dir,
    lr_log_dir,
    last_epoch,
):
    loss_meter = AverageMeter()
    score_meter = AverageMeter()
    previous_best = 0.0
    epoch = 0
    lr_log_file = os.path.join(lr_log_dir, "lr_log.txt")
    
    if os.path.exists(pth_path + "/latest.pth"):
        epoch = last_epoch + 1

    if device == 0:
        early_stopping = EarlyStop(patience=cfg["training"]["earlystop_patience"], delta=0.02)

    model.train()
    for epoch in range(epoch, cfg["training"]["epochs"]):
        train_loader.sampler.set_epoch(epoch)
        all_preds = []
        for img, label, filename in tqdm(train_loader):
            optimizer.zero_grad()
            # predict
            out = model(img.to(device))
            out = torch.squeeze(out)
            pred = torch.ge(out.sigmoid(), 0.5).float()
            preds = out.sigmoid().detach().cpu()  # detach and move to CPU
            all_preds.append(preds) 
            label = torch.squeeze(label).to(device)
            # evaluation
            score_criteria, criterion, _ = metric(out, label)
            score = score_criteria
            loss = criterion
            loss.backward()
            optimizer.step()

            score_meter.update(score.item())
            loss_meter.update(loss.item())
        current_lr = optimizer.param_groups[0]['lr']
        with open(lr_log_file, 'a') as f:
            f.write(f"Epoch {epoch+1}, LR: {current_lr}\n")
        train_score_mean = score_meter.avg
        train_loss_mean = loss_meter.avg
        score_meter.reset()
        loss_meter.reset()
        
        val_score, val_loss = validation(model, metric, val_loader, device)

        if scheduler is not None:
            scheduler.step(val_score)

        if device == 0:
            print(
                f"epoch{epoch+1}: Train_score:{train_score_mean} Train_loss:{train_loss_mean} Val_score:{val_score} Val_loss:{val_loss}"
            )
            writer = SummaryWriter(log_dir)
            writer.add_scalar("Score/Train_Score", train_score_mean, global_step=(epoch + 1))
            writer.add_scalar("Loss/Train_Loss", train_loss_mean, global_step=(epoch + 1))
            writer.add_scalar("Score/Validation_Score", val_score, global_step=(epoch + 1))
            writer.add_scalar("Loss/Validation_Loss", val_loss, global_step=(epoch + 1))
            writer.add_scalar("LR", current_lr, global_step=epoch + 1)
            writer.flush()

        is_best = val_score > previous_best
        previous_best = max(val_score, previous_best)

        if device == 0:
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "previous_best": previous_best,
            }
            torch.save(checkpoint, pth_path + "/latest.pth")
            if is_best:
                torch.save(checkpoint, pth_path + "/best.pth")
                print("Saved best!")

            early_stopping(val_score)
            if early_stopping.early_stop:
                print("Early stopping!")
                break

        torch.distributed.barrier()

    if device == 0:
        writer.close()
    return

import socket
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))  # Bind to any free port
        return s.getsockname()[1]

free_port = find_free_port()
init_method = f"tcp://127.0.0.1:{free_port}"

def main_worker(gpu, world_size, train_set, val_set, cfg, pth_path, log_dir, lr_log_dir):
    dist.init_process_group(
        backend="gloo",
        init_method=init_method, #cfg["training"]["port"],
        world_size=world_size,
        rank=gpu,
    )
    torch.cuda.set_device(gpu)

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
            output_size=cfg["training"]["patch_size"],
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
    elif cfg["training"]["model"] == "pspnet":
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
    optimizer = Adam(params=filter(lambda p: p.requires_grad, model.parameters()), lr=cfg["training"]["lr"])
    #optimizer = Adam(params=model.parameters(), lr=cfg["training"]["lr"])
    last_epoch = 0
    if os.path.exists(pth_path + "/latest.pth"):
        checkpoint = torch.load(pth_path + "/latest.pth")
        model_state_dict = OrderedDict()

        for n, v in checkpoint["model"].items():
            model_name = n.replace("module.", "")
            model_state_dict[model_name] = v

        model.load_state_dict(model_state_dict)
        optimizer.load_state_dict(checkpoint["optimizer"])
        last_epoch = checkpoint["epoch"]

        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(gpu)

    model = model.to(gpu)
    model = DistributedDataParallel(
        model, device_ids=[gpu], find_unused_parameters=True
    )

    batch_size = int(cfg["training"]["batch_size"] / world_size)
    num_worker = int(cfg["training"]["num_worker"] / world_size)

    train_sampler = DistributedSampler(
        dataset=train_set, num_replicas=world_size, shuffle=True
    )
    val_sampler = DistributedSampler(
        dataset=val_set, num_replicas=world_size, shuffle=True
    )

    train_loader = DataLoader(
        dataset=train_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_worker,
        sampler=train_sampler,
        pin_memory=True,
    )

    val_loader = DataLoader(
        dataset=val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_worker,
        sampler=val_sampler,
        pin_memory=True,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        threshold_mode="abs",
        min_lr=1e-10,
    )
    metric = FocalDiceMetric().to(gpu)
    train(
        model,
        metric,
        optimizer,
        train_loader,
        val_loader,
        scheduler,
        gpu,
        cfg,
        pth_path,
        log_dir,
        lr_log_dir,
        last_epoch,
    )

    return