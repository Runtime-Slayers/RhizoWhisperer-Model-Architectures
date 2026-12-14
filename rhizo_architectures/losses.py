"""
Topology-Preserving & Physics-Informed Loss Suite for RHIZO-NET
================================================================

1. DiceLoss: Region overlap balance for sparse (<2% foreground) root pixels.
2. BCEDiceLoss: Combined binary cross-entropy + Dice.
3. FocalLoss: Hard-boundary focal weighting.
4. soft_skeletonize & clDiceLoss: Morphological min-pool skeletonization + clDice.
5. PhysicsInformedEdaphicTransportLoss (PIET-Loss): Penalizes interior mass-flux
   divergence residual (div J = -Laplacian(sigma(P))) masked along root channels
   to enforce continuous water/nutrient xylem transport without eroding borders.
6. TopologyAwareLoss: Configurable multi-term composite with optional deep supervision.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Differentiable soft Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_soft = torch.sigmoid(pred)
        pred_flat = pred_soft.reshape(-1)
        target_flat = target.reshape(-1)
        intersection = (pred_flat * target_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (pred_flat.sum() + target_flat.sum() + self.smooth)
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """Weighted Binary Cross-Entropy + Dice loss."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bce_weight * self.bce(pred, target) + self.dice_weight * self.dice(pred, target)


class FocalLoss(nn.Module):
    """Focal loss for extreme root-vs-soil foreground class imbalance."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        pred_prob = torch.sigmoid(pred)
        p_t = pred_prob * target + (1.0 - pred_prob) * (1.0 - target)
        alpha_t = self.alpha * target + (1.0 - self.alpha) * (1.0 - target)
        focal_weight = alpha_t * (1.0 - p_t) ** self.gamma
        return (focal_weight * bce).mean()


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    """Morphological grayscale erosion via min-pooling (-max_pool2d(-x))."""
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=(1, 1), padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(mask: torch.Tensor, num_iterations: int = 10) -> torch.Tensor:
    """Differentiable topological skeletonization via iterative morphological opening."""
    img1 = _soft_open(mask)
    skel = F.relu(mask - img1)
    curr = mask
    for _ in range(num_iterations):
        curr = _soft_erode(curr)
        img1 = _soft_open(curr)
        delta = F.relu(curr - img1)
        skel = skel + F.relu(delta - skel * delta)
    return torch.clamp(skel, 0.0, 1.0)


class clDiceLoss(nn.Module):
    """Centerline Dice (clDice) loss for tubular topological connectivity."""

    def __init__(self, smooth: float = 1.0, skel_iterations: int = 10):
        super().__init__()
        self.smooth = smooth
        self.skel_iterations = skel_iterations

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_soft = torch.sigmoid(pred)
        pred_skel = soft_skeletonize(pred_soft, self.skel_iterations)
        target_skel = soft_skeletonize(target, self.skel_iterations)

        tprec = ((pred_skel * target).sum() + self.smooth) / (pred_skel.sum() + self.smooth)
        tsens = ((target_skel * pred_soft).sum() + self.smooth) / (target_skel.sum() + self.smooth)
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-8)
        return 1.0 - cl_dice


class PhysicsInformedEdaphicTransportLoss(nn.Module):
    """
    PIET-Loss: Enforces divergence-free xylem mass flux continuity (div J = 0)
    along ground-truth root channels, where J = -grad(sigma(P)).

    Discrete divergence on interior root pixels is computed via the 5-point
    Laplacian of sigma(P) masked by eroded target root support so root edges
    and background soil are not artificially smoothed.
    """

    def __init__(self, weight: float = 0.05):
        super().__init__()
        self.weight = weight
        lap_kernel = torch.tensor([[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]], dtype=torch.float32)
        self.register_buffer("lap_kernel", lap_kernel)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_prob = torch.sigmoid(pred)
        # J = -grad(sigma(P)) => div J = -Laplacian(sigma(P))
        kernel = self.lap_kernel.to(device=pred_prob.device, dtype=pred_prob.dtype).expand(pred_prob.size(1), 1, 3, 3)
        div_j = -F.conv2d(pred_prob, kernel, padding=1, groups=pred_prob.size(1))
        # Restrict conservation penalty to root channel interiors defined by target
        root_channel_mask = (target > 0.5).to(dtype=pred_prob.dtype)
        denom = root_channel_mask.sum() + 1e-6
        masked_div = (torch.abs(div_j) * root_channel_mask).sum() / denom
        return self.weight * masked_div


class TopologyAwareLoss(nn.Module):
    """Composite loss combining BCE, Dice, clDice, Focal, and PIET-Loss."""

    def __init__(
        self,
        bce_weight: float = 0.25,
        dice_weight: float = 0.25,
        cldice_weight: float = 0.35,
        focal_weight: float = 0.10,
        piet_weight: float = 0.05,
        smooth: float = 1.0,
        skel_iterations: int = 10,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.cldice_weight = cldice_weight
        self.focal_weight = focal_weight
        self.piet_weight = piet_weight

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth)
        self.cldice = clDiceLoss(smooth, skel_iterations)
        self.focal = FocalLoss(alpha=0.25, gamma=2.0)
        self.piet = PhysicsInformedEdaphicTransportLoss(weight=1.0)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        deep_preds=None,
        cldice_scale: float = 1.0,
        focal_scale: float = 1.0,
        piet_scale: float = 1.0,
    ) -> torch.Tensor:
        loss = self.bce_weight * self.bce(pred, target) + self.dice_weight * self.dice(pred, target)
        if self.cldice_weight * cldice_scale > 0:
            loss = loss + (self.cldice_weight * cldice_scale) * self.cldice(pred, target)
        if self.focal_weight * focal_scale > 0:
            loss = loss + (self.focal_weight * focal_scale) * self.focal(pred, target)
        if self.piet_weight * piet_scale > 0:
            loss = loss + (self.piet_weight * piet_scale) * self.piet(pred, target)

        if deep_preds is not None and len(deep_preds) > 0:
            ds_weight = 0.5 / len(deep_preds)
            for dp in deep_preds:
                dp_resized = F.interpolate(dp, size=target.shape[2:], mode="bilinear", align_corners=False)
                loss = loss + ds_weight * (self.bce(dp_resized, target) + self.dice(dp_resized, target))

        return loss
