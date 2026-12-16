import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedPrototypeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(4, 32))

    def forward(self, features, logits, targets):
        distances = (features.unsqueeze(1) - self.prototypes.unsqueeze(0)).square().sum(dim=-1)
        positive = (targets == 1).to(features.dtype)
        positive_count = positive.sum(dim=1, keepdim=True).clamp_min(1)
        weights = positive / positive_count + (1 - positive) * 0.4
        bce = (F.binary_cross_entropy_with_logits(logits, targets, reduction='none') * weights).mean()
        active_distances = distances * positive
        active_sum = active_distances.sum(dim=1, keepdim=True)
        safe_sum = torch.where(active_sum > 0, active_sum, torch.ones_like(active_sum))
        distance_weights = torch.where(active_sum > 0, active_distances / safe_sum,
                                       positive / positive_count)
        pl = (distance_weights * active_distances).sum(dim=1).mean()
        return bce + 2.0 * pl


class AsymmetricLoss(nn.Module):
    def forward(self, probabilities, targets):
        a, q = 2.0, 2.0
        pos = ((a - probabilities) ** q - (a - 1) ** q) / q
        neg = ((a - 1 + probabilities) ** q - (a - 1) ** q) / q
        return (targets * pos + (1 - targets) * neg).mean()


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.original_loss = MaskedPrototypeLoss()
        self.alf_loss = AsymmetricLoss()

    def forward(self, features, logits, targets):
        return self.original_loss(features, logits, targets) + 1.0 * self.alf_loss(torch.sigmoid(logits), targets)
