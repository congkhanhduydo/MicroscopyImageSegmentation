import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import torch

class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()
    def forward(self, inputs, targets, smooth=1e-6):
        inputs = F.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        targets = (targets > 0).float()
        intersection = (inputs * targets).sum()
        dice = (2.0 * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)

        return 1 - dice

class DiceScore(nn.Module):
    def __init__(self):
        super(DiceScore, self).__init__()
    def forward(self, pred, target, smooth=1e-6):
        pred = F.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)
        target = (target > 0).float()
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)
        return dice

class DiceMetric(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceMetric, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        targets = (targets > 0).float()

        intersection = (inputs * targets).sum()
        dice_score = (2.0 * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)
        dice_loss = 1 - dice_score

        # Sensitivity = TP / (TP + FN)
        TP = intersection
        FN = ((1 - inputs) * targets).sum()
        sensitivity = TP / (TP + FN + self.smooth)

        return dice_score, dice_loss, sensitivity

class TverskyMetric(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-4):
        """
        alpha: weight for false positives
        beta: weight for false negatives
        Typically alpha + beta = 1, alpha > beta to penalize false positives more.
        """
        super(TverskyMetric, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        targets = (targets > 0).float()

        TP = (inputs * targets).sum()
        FP = (inputs * (1 - targets)).sum()
        FN = ((1 - inputs) * targets).sum()
        tversky_index = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        sensitivity = TP / (TP + FN + self.smooth)
        loss = 1 - tversky_index
        score = tversky_index
        return score, loss, sensitivity
"""        
class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-4):
        
        alpha: weight for false positives
        beta: weight for false negatives
        Typically alpha + beta = 1, alpha > beta to penalize false positives more.
        
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        targets = (targets > 0).float()
        TP = (inputs * targets).sum()
        FP = (inputs * (1 - targets)).sum()
        FN = ((1 - inputs) * targets).sum()
        tversky_index = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        return 1 - tversky_index

class TverskyScore(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-4):
        
        alpha: weight for false positives
        beta: weight for false negatives
        Typically alpha + beta = 1, alpha > beta to penalize false positives more.
        
        super(TverskyScore, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        targets = (targets > 0).float()
        TP = (inputs * targets).sum()
        FP = (inputs * (1 - targets)).sum()
        FN = ((1 - inputs) * targets).sum()
        tversky_index = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        return tversky_index
"""        
class SigmoidFocalLoss(nn.Module):
    """
    Focal Loss for binary segmentation with sigmoid activation.
    """
    def __init__(self, alpha=0.25, gamma=2, reduction='sum'):
        super(SigmoidFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        p = torch.sigmoid(inputs)
        targets = (targets > 0).float()

        # Focal loss computation
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)  # p if target = 1, 1-p if target=0
        loss = ce_loss * ((1 - p_t) ** self.gamma)
        if self.alpha >= 0:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            loss *= alpha_t

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
            
class FocalDiceMetric(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, smooth=1e-6):
        super(FocalDiceMetric, self).__init__()
        self.focal_loss = SigmoidFocalLoss(alpha=alpha, gamma=gamma)
        self.smooth = smooth

    def forward(self, inputs, targets):
        # Calculate Focal Loss
        focal_loss = self.focal_loss(inputs, targets)

        # Calculate Dice Score
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        targets = (targets > 0).float()
        intersection = (inputs * targets).sum()
        dice_score = (2.0 * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)

        # Sensitivity (recall)
        TP = intersection
        FN = ((1 - inputs) * targets).sum()
        sensitivity = TP / (TP + FN + self.smooth)

        return dice_score, focal_loss, sensitivity

class EarlyStop:
    def __init__(self, patience=5, delta=0):
        self.patience = patience
        self.delta = delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_score):
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0
"""            
def sensitivity_score(pred, target, smooth=1e-6):
    TP = (pred * target).sum()
    FN = ((1 - pred) * target).sum()
    sensitivity = TP / (TP + FN + smooth)
    return sensitivity
"""
class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
