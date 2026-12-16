from collections import defaultdict
import numpy as np
import torch


@torch.no_grad()
def compute_pattern_stats(model, loader, device):
    model.eval()
    counts = defaultdict(int)
    retained = defaultdict(list)
    for X, y in loader:
        logits, features = model(X.to(device))
        candidate = (torch.sigmoid(logits) >= 0.6).cpu()
        matches = (candidate == y).all(dim=1).tolist()
        features = features.cpu()
        for i, label in enumerate(y.tolist()):
            pattern = tuple(map(int, label))
            counts[pattern] += 1
            if matches[i]:
                retained[pattern].append(features[i])
    centers, boundaries, rows = {}, {}, []
    for pattern, count in sorted(counts.items()):
        n = len(retained[pattern])
        radius = None
        status = 'insufficient_samples'
        if n >= 10:
            features = torch.stack(retained[pattern])
            center = features.mean(dim=0)
            distances = (features - center).square().sum(dim=1)
            boundary = torch.quantile(distances, 0.95)
            status = 'nonfinite_statistics'
            if bool(torch.isfinite(center).all() and torch.isfinite(boundary)):
                centers[pattern] = center.to(device)
                boundaries[pattern] = boundary.to(device)
                radius = boundary.item()
                status = 'ok'
        rows.append(dict(pattern=''.join(map(str, pattern)), n_before=count, n_retained=n,
                         retention_rate=n / count, radius_sq=radius,
                         acceptance_boundary_sq=None if radius is None else radius * (1.75 if any(pattern) else 1.2),
                         status=status))
    return centers, boundaries, rows


@torch.no_grad()
def open_set_predict(model, loader, centers, boundaries, device):
    model.eval()
    all_preds, all_targets, all_probs = [], [], []
    for X, y in loader:
        logits, features = model(X.to(device))
        probabilities = torch.sigmoid(logits)
        candidates = (probabilities >= 0.6).long().cpu().tolist()
        for i, bits in enumerate(candidates):
            pattern = tuple(bits)
            prediction = [-1] * 4
            if pattern in centers and pattern in boundaries:
                distance = (features[i] - centers[pattern]).square().sum()
                if any(pattern):
                    if bool(distance <= 1.75 * boundaries[pattern]):
                        prediction = bits
                elif bool(distance <= 1.2 * boundaries[pattern]) and probabilities[i].max().item() < 0.4:
                    prediction = bits
            all_preds.append(prediction)
        all_targets.extend(y.long().tolist())
        all_probs.extend(probabilities.cpu().tolist())
    return np.asarray(all_preds), np.asarray(all_targets), np.asarray(all_probs)
