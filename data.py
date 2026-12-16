import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def read_data(features, labels, allow_unknown=False):
    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    valid = np.isin(y, [0, 1]).all(axis=1)
    return X, y.astype(np.float32, copy=True)


def pattern_set(labels):
    return {tuple(map(int, row)) for row in labels}


def make_loaders(X_train, y_train, X_val, y_val, X_test, y_test):
    X_train, y_train = read_data(X_train, y_train)
    X_val, y_val = read_data(X_val, y_val)
    X_test, y_test = read_data(X_test, y_test, allow_unknown=True)
    known_patterns = pattern_set(y_train)

    # noise_rate = 0.10
    # rng = np.random.default_rng(torch.initial_seed())
    # flip_mask = rng.random(y_train.shape) < noise_rate
    # flip_mask = (y_train == 1) & (rng.random(y_train.shape) < noise_rate)
    # y_train = y_train.copy()
    # y_train[flip_mask] = 1.0 - y_train[flip_mask]

    scaler = StandardScaler().fit(X_train.reshape(-1, 7))

    def transform(X, y):
        X = scaler.transform(X.reshape(-1, 7)).reshape(X.shape)
        return TensorDataset(torch.tensor(X, dtype=torch.float32),
                             torch.tensor(y, dtype=torch.float32))

    train_dataset = transform(X_train, y_train)
    val_dataset = transform(X_val, y_val)
    test_dataset = transform(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, drop_last=False)
    stats_loader = DataLoader(train_dataset, batch_size=32, shuffle=False, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, drop_last=False)
    return train_loader, val_loader, test_loader, stats_loader, scaler, known_patterns
