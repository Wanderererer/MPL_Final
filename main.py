from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from data import make_loaders
from model import TransformerWithFeatureOut
from losses import CombinedLoss
from open_set import compute_pattern_stats, open_set_predict
from metrics import compute_metrics

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / 'MPL_Results'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_epoch(model, criterion, optimizer, loader):
    model.train()
    loss_sum = 0.0
    count = 0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        logits, features = model(X)
        loss = criterion(features, logits, y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(y)
        count += len(y)
    return loss_sum / count


@torch.no_grad()
def validate_epoch(model, criterion, loader):
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        logits, features = model(X)
        loss_sum += criterion(features, logits, y).item() * len(y)
        correct += ((torch.sigmoid(logits) >= 0.6) == y).all(dim=1).sum().item()
        count += len(y)
    return loss_sum / count, correct / count


def run_one(X_train, y_train, X_val, y_val, X_test, y_test, seed, output_dir):
    set_seed(seed)
    train_loader, val_loader, test_loader, stats_loader, scaler, known_patterns = make_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = TransformerWithFeatureOut().to(DEVICE)
    criterion = CombinedLoss().to(DEVICE)
    optimizer = torch.optim.AdamW([
        {'params': model.parameters(), 'lr': 1e-3, 'weight_decay': 0.01},
        {'params': criterion.original_loss.parameters(), 'lr': 1e-4, 'weight_decay': 0.0}
    ])
    print(f'Seed: {seed} | Device: {DEVICE}')
    print(f'Train: {len(train_loader.dataset)}, validation: {len(val_loader.dataset)}, test: {len(test_loader.dataset)}')
    history = []
    best_acc, best_loss, best_epoch = -1.0, float('inf'), 0
    best_model, best_criterion = None, None
    for epoch in range(1, 51):
        train_loss = train_epoch(model, criterion, optimizer, train_loader)
        val_loss, val_acc = validate_epoch(model, criterion, val_loader)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_exact_accuracy=val_acc))
        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
            best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_criterion = {k: v.detach().cpu().clone() for k, v in criterion.state_dict().items()}
        print(f'Epoch {epoch:02d}/50 | train loss={train_loss:.6f} | val loss={val_loss:.6f} | val acc={val_acc:.2%}')
    model.load_state_dict(best_model)
    criterion.load_state_dict(best_criterion)
    centers, boundaries, pattern_rows = compute_pattern_stats(model, stats_loader, DEVICE)
    predictions, raw_targets, probabilities = open_set_predict(model, test_loader, centers, boundaries, DEVICE)
    expected_shape = (len(X_test), 4)
    metrics, targets = compute_metrics(predictions, raw_targets, known_patterns)
    metrics.update(seed=seed, best_epoch=best_epoch, best_val_accuracy=best_acc, best_val_loss=best_loss,
                   n_train=len(train_loader.dataset), n_val=len(val_loader.dataset), n_test=len(test_loader.dataset))
    pd.DataFrame(history).to_csv(output_dir / 'training_history.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(pattern_rows).to_csv(output_dir / 'pattern_stats.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([metrics]).to_csv(output_dir / 'metrics.csv', index=False, encoding='utf-8-sig')
    columns = {}
    for k in range(4):
        columns[f'raw_true_b{k+1}'] = raw_targets[:, k]
        columns[f'true_b{k+1}'] = targets[:, k]
        columns[f'pred_b{k+1}'] = predictions[:, k]
        columns[f'prob_b{k+1}'] = probabilities[:, k]
    pd.DataFrame(columns).to_csv(output_dir / 'predictions.csv', index=False, encoding='utf-8-sig')
    torch.save(dict(seed=seed, model_state=best_model, loss_state=best_criterion,
                    scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                    centers={k: v.cpu() for k, v in centers.items()},
                    boundaries={k: v.cpu() for k, v in boundaries.items()},
                    known_patterns=sorted(known_patterns), block_dims=(24, 24, 24, 24, 24, 32),
                    tau_known=0.6, tau_unknown=0.4, xi=1.75, xi_0=1.2,
                    distance_quantile=0.95), output_dir / 'MPL_model.pt')
    for name in ('AS', 'AC', 'AU', 'NA'):
        print(f'{name}: {metrics[name]:.4%}')
    return metrics, predictions, targets


def run(X_train, y_train, X_val, y_val, X_test, y_test, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    predictions_by_seed = {}
    common_targets = None
    for seed in (42, 123, 456, 789, 1024, 2024, 2025, 2026, 3407, 999):
        metrics, predictions, targets = run_one(
            X_train, y_train, X_val, y_val, X_test, y_test, seed, output_dir / f'seed_{seed}')
        if common_targets is None:
            common_targets = targets.copy()
        rows.append(metrics)
        predictions_by_seed[seed] = predictions
    per_seed = pd.DataFrame(rows)
    per_seed = per_seed[['seed'] + [c for c in per_seed.columns if c != 'seed']]
    summary_rows = []
    for name in ('AS', 'AC', 'AU', 'NA'):
        values = per_seed[name].to_numpy(dtype=float)
        valid = values[np.isfinite(values)]
        mean = float(valid.mean()) if len(valid) else np.nan
        std = float(valid.std(ddof=1)) if len(valid) > 1 else np.nan
        summary_rows.append(dict(metric=name, n_valid_seeds=len(valid), mean=mean, std=std))
        print(f'{name}: {mean:.4%} ± {std * 100:.4f} percentage points | n={len(valid)}')
    summary = pd.DataFrame(summary_rows)
    per_seed.to_csv(output_dir / 'metrics_per_seed.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(output_dir / 'metrics_summary.csv', index=False, encoding='utf-8-sig')
    return per_seed, summary, predictions_by_seed, common_targets
