# Prototype-based multi-label learning for open-set compound fault diagnosis in fluid catalytic cracking catalyst loss

Prototype-based multi-label learning for open-set compound fault diagnosis
in fluid catalytic cracking catalyst loss (MPL)

1. Overview

MPL combines feature-domain multi-head self-attention (FMSA), convolutional
feedforward Transformer blocks, prototype-guided multi-label learning,
asymmetric loss regularization, and sigmoid-gated open-set inference.

2. Repository structure

main.py      Independent training runs, validation, evaluation and statistics.
data.py      Input validation, standardization and data loading.
model.py     FMSA, Transformer blocks, pooling and multi-label classification.
losses.py    Label-aware weighted BCE, distance-reweighted prototype loss.
open_set.py  Pattern statistics and open-set inference.
metrics.py   Diagnostic performance metrics.
requirements.txt  Python dependencies.

3. Installation

    python -m pip install -r requirements.txt

4. Data interface

The run function accepts six independent NumPy arrays with preconstructed
input sequences and their corresponding fault-bit labels:

    X_train  (N_train, 4, 7)    y_train  (N_train, 4)
    X_val    (N_val, 4, 7)      y_val    (N_val, 4)
    X_test   (N_test, 4, 7)     y_test   (N_test, 4)

Each feature sample contains four consecutive time steps and seven process
variables in a consistent order. Each label contains four fault bits.
The fault-bit order is:

    A  0000  Normal
    B  1000  VQS wall hole
    C  0100  Cyclone dipleg blockage
    D  0010  Trickle valve hole
    E  0001  Cyclone wall hole
    F  1001  VQS wall hole and cyclone wall hole
    G  1010  VQS wall hole and trickle valve hole
    H  0110  Cyclone dipleg blockage and trickle valve hole
    I  0011  Cyclone wall hole and trickle valve hole

Prepare chronological, independent partitions with the 600-sample
separation specified in the manuscript. Provide 2,000 training, 200
validation and 200 test sequences per applicable operating condition.
Standardization is fitted on training sequences only.
Label-noise injection is disabled.

5. Usage

After preparing the six input variables, call:

    from main import run
    per_seed, summary, predictions, targets = run(
        X_train, y_train, X_val, y_val, X_test, y_test)

The function returns per-seed metrics and their statistical summary as
DataFrames, a dictionary of predicted fault-bit vectors keyed by seed,
and the common evaluation targets. For every seed, predictions[seed] and
targets have shape (N_test, 4) and retain the order of X_test. The program checks
sample counts and the correspondence between input and inference labels.
The optional output_dir argument specifies the result directory; the default
is MPL_Results.

6. Implementation settings

Input sequence length: 4; process variables: 7; fault labels: 4.
FMSA: 2 heads; key and value dimensions: 2 per head.
Transformer: 3 blocks; 4 heads; key and value dimensions: 6 per head.
Attention/convolution dimensions: 24-24, 24-24, 24-32.
Pointwise convolution: kernel size 1, stride 1, zero padding, no activation.
Dropout: 0.1; learnable positional encoding; final embedding dimension: 32.
Batch size: 32; epochs: 50; optimizer: AdamW.
Network learning rate: 0.001; prototype learning rate: 0.0001.
Weight decay: 0.01 for the network; 0 for prototypes.
Loss weights: lambda_PL = 2.0; lambda_ALF = 1.0; eta_neg = 0.4.
ALF parameters: a = 2; q = 2.
Sigmoid thresholds: tau_known = 0.6; tau_unknown = 0.4.
Distance scaling factors: xi = 1.75; xi_0 = 1.2.
Distance quantile: 0.95; minimum retained samples per pattern: 10.
Random seeds: 42, 123, 456, 789, 1024, 2024, 2025, 2026, 3407, 999.
Each seed initializes a separate model, prototypes and optimizer.

The complete joint loss is used throughout training. Checkpoint selection
maximizes validation exact-match accuracy, with lower validation loss as the
tie-breaker.
7. Outputs

metrics_per_seed.csv  Diagnostic metrics for all ten seeds.
metrics_summary.csv   Mean, sample standard deviation (ddof=1) and number
                      of valid runs for AS, AC, AU and NA.

Each seed_<seed> directory contains:

training_history.csv   Epoch-level training loss and validation metrics.
pattern_stats.csv      Pattern counts, retention rates and distance boundaries.
metrics.csv            AS, AC, AU, NA and diagnostic sample counts.
predictions.csv        Targets, predicted fault bits and sigmoid probabilities.
MPL_model.pt           Network and loss parameters, standardization statistics,
                       pattern centers and distance boundaries.

AS and AC are per-label accuracies for known single and compound faults.
AU is the proportion of unknown samples rejected. NA = (AS + AC + AU) / 3.
Metrics are stored as fractions; console output reports percentages.
NA is computed separately for each run before calculating its mean and
sample standard deviation. NA is undefined if any constituent metric is
undefined. Undefined metric values are excluded from the corresponding
summary; n_valid_seeds reports the number of valid runs.
