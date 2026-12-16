import numpy as np


def compute_metrics(predictions, raw_targets, known_patterns):
    targets = raw_targets.copy()
    for i, label in enumerate(targets):
        if tuple(label) not in known_patterns:
            targets[i] = -1
    unknown = (targets == -1).all(axis=1)
    normal = (targets == 0).all(axis=1)
    positive_count = (targets == 1).sum(axis=1)
    single = ~unknown & (positive_count == 1)
    compound = ~unknown & (positive_count >= 2)
    rejected = (predictions == -1).all(axis=1)
    exact = (predictions == targets).all(axis=1)
    AS = float((predictions[single] == targets[single]).mean()) if single.any() else np.nan
    AC = float((predictions[compound] == targets[compound]).mean()) if compound.any() else np.nan
    AU = float(rejected[unknown].mean()) if unknown.any() else np.nan
    NA = (AS + AC + AU) / 3
    metrics = dict(AS=AS, AC=AC, AU=AU, NA=NA,
                   normal_accuracy=float(exact[normal].mean()) if normal.any() else np.nan,
                   overall_exact_accuracy=float(exact.mean()),
                   n_single=int(single.sum()), n_compound=int(compound.sum()),
                   n_unknown=int(unknown.sum()), n_normal=int(normal.sum()),
                   TU=int((unknown & rejected).sum()), FU=int((unknown & ~rejected).sum()))
    return metrics, targets
