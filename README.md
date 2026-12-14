# Spacecraft Telemetry Anomaly Detection (NASA SMAP & MSL)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)](app.py)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE.txt)
[![Paper](https://img.shields.io/badge/arXiv-1802.04431-b31b1b.svg)](https://arxiv.org/abs/1802.04431)

A PyTorch reproduction, controlled ablation study, and interactive telemetry explorer based on Hundman et al. (2018), *"Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding"* ([arXiv:1802.04431](https://arxiv.org/abs/1802.04431), [`khundman/telemanom`](https://github.com/khundman/telemanom)), evaluated across all **81 channels** and **105 labelled anomaly events** of NASA's Soil Moisture Active Passive (SMAP) satellite and Mars Science Laboratory (MSL) rover datasets.

---

## 1. Project Overview & Problem Statement

Modern spacecraft stream hundreds of high-dimensional telemetry channels alongside discrete command histories. Because telemetry behaviour shifts across mission phases and spacecraft modes, static thresholds and global unsupervised outlier detectors either miss subtle contextual faults or trigger excessive false alarms.

This project implements an independent **per-channel sequence forecasting and nonparametric dynamic thresholding** pipeline in PyTorch, benchmarks it against classical and neural baselines under identical evaluation rules, diagnoses variance across random seeds and anomaly types, and provides an interactive Streamlit + Plotly diagnostic dashboard.

---

## 2. Key Features

- **Faithful PyTorch Telemanom Reproduction (`paper.py`, `resume.py`):** Per-channel two-layer LSTM forecaster (`80 -> 80` units) with Keras-matched parameter initialization, EWMA error smoothing, sliding-window nonparametric thresholding, mirrored low-error checking, and sequence pruning.
- **Controlled Multi-Seed Evaluation (`ensemble.py`):** Checkpointed training and evaluation across seeds `0`, `1`, and `2`, isolating stochastic run-to-run variance from algorithmic changes.
- **Baseline & Neural Model Comparisons (`baselines.py`, `autoencoder.py`):** Head-to-head comparison against `z-score`, `Isolation Forest`, `LSTM + fixed threshold`, and a sequence-to-sequence `LSTM Autoencoder` on identical test time steps.
- **Cross-Half Threshold Evaluation (`tune.py`):** Alternating spacecraft-stratified 2-fold selection over pruning margin $p$ and window error cut-off (`gate`), eliminating retraining while separating selection from evaluation halves.
- **Diagnostic Breakdown & Interactive Dashboard (`analyze.py`, `app.py`):** Spacecraft (`SMAP` vs. `MSL`) and anomaly-class (`point` vs. `contextual`) error analysis backed by a Streamlit + Plotly explorer.

---

## 3. Dataset Information (NASA SMAP & MSL)

The dataset is the [NASA SMAP/MSL Anomaly Detection Dataset](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) (`data/train/`, `data/test/`, `data/labeled_anomalies.csv`):

| Property | SMAP | MSL | Total |
| :--- | :---: | :---: | :---: |
| **Unique Telemetry Channels** | 54 | 27 | **81** |
| **Rows in `labeled_anomalies.csv`** | 55 *(channel `P-2` has 2 rows)* | 27 | **82** |
| **Input Features per Step** | 25 *(telemetry + 1-hot commands)* | 55 *(telemetry + 1-hot commands)* | — |
| **Labelled Anomaly Events** | 69 | 36 | **105** |
| **Total Training Time Steps** | — | — | **196,321** |
| **Total Test Time Steps** | — | — | **509,555** |

- **Target Signal:** Column `0` of each channel array is the primary telemetry signal; the remaining columns encode spacecraft command / contextual features.
- **Anomaly Classes (`105` events total):** `62` **point** anomalies and `43` **contextual** anomalies (from `anomalies.csv` / `readme_assets/recall_by_anomaly_class.csv`).
- **Pre-Scaling Caveat:** As distributed, the `.npy` series are already normalized into `[-1, 1]` using test-set extrema, meaning scaling bounds from the test split are baked into the raw inputs.

---

## 4. System Architecture & Detection Pipeline

```text
NASA Telemetry (.npy)
   │
   ▼
Channel-Wise Sliding Windows (L_S = 250 past steps ──► N_PRED = 10 future steps of col 0)
   │
   ▼
2-Layer LSTM Forecaster (80 ──► 80 units, dropout 0.3, Linear head)
   │
   ▼
1-Step-Ahead Prediction Residuals: e_t = |y_hat[t, 0] - y_true[t, 0]|
   │
   ▼
EWMA Smoothing (span = int(70 * 30 * 0.05) = 105; initial L_S mean-padded except C-2)
   │
   ▼
Sliding Detection Windows (size = 2,100, stride = 70; min-error gate > 0.05)
   │   ├── Normal pass: win = e_s[start:end]
   │   └── Mirrored pass: 2 * mean(win) - win (catches abnormally flat/low residuals)
   ▼
Nonparametric Dynamic Thresholding (pick_epsilon over z = 2.5 .. 11.5) + Buffer (±100 steps)
   │
   ▼
Anomaly Sequence Pruning (drop peaks < 13% above next-highest peak / normal_max)
   │
   ▼
Merged Anomaly Intervals (shifted by +L_S to test-file indices) ──► Event-Level Scoring
```

---

## 5. Model Architecture & Hyperparameters

### LSTM Forecaster (`paper.py`)

| Component / Setting | Value in Source | Details |
| :--- | :---: | :--- |
| **Input Window (`L_S`)** | `250` | Past multivariate time steps (`25` features SMAP, `55` MSL) |
| **Prediction Horizon (`N_PRED`)** | `10` | Trained on 10 future steps of col `0`; first step (`[:, 0]`) scored |
| **Recurrent Stack (`LAYERS`)** | `(80, 80)` | Two stacked `nn.LSTM` layers (`batch_first=True`) |
| **Dropout (`DROPOUT`)** | `0.3` | Applied after `lstm1` and before `Linear(80, 10)` |
| **Weight Initialization** | Keras-matched | Xavier uniform (`weight_ih`, `out.weight`), orthogonal (`weight_hh`), forget-gate bias `1.0` |
| **Optimizer & Loss** | `Adam` / `MSELoss` | `lr=0.001`, `eps=1e-7`, `batch_size=64` |
| **Training Schedule** | Up to `35` epochs | `VAL_SPLIT=0.2` (shuffled), early stopping `PATIENCE=10`, `MIN_DELTA=0.0003` |
| **Checkpoint Selection** | Best validation MSE | Restores lowest-validation `state_dict` (Step 1 improvement over `results_v1`) |

### Dynamic Thresholding & Pruning (`paper.py`)

| Parameter | Paper Default | Role in `detect()` |
| :--- | :---: | :--- |
| `BATCH`, `WINDOW` | `70`, `30` | Sliding evaluation window of `2,100` steps (`stride = 70`) |
| `SMOOTHING` | `0.05` | EWMA span = `int(70 * 30 * 0.05) = 105` |
| Window Error Cut-off (`gate`) | `0.05` | Skips windows if `max(win) <= 0.05` or variance/range checks fail |
| `ERROR_BUFFER` | `100` | Expands flagged indices by `±100` steps (and `±99` inside `pick_epsilon`) |
| Pruning Margin (`P`) | `0.13` | Prunes flagged runs unless peak exceeds next peak by $\ge 13\%$ |

### LSTM Autoencoder Comparison Model (`autoencoder.py`)

| Parameter | Value | Details |
| :--- | :---: | :--- |
| **Window (`W`)** | `100` | Reconstruction window length |
| **Hidden / Latent Size** | `64` / `16` | `LSTM(n_in, 64)` encoder → `Linear(64, 16)` bottleneck repeated `100×` → `LSTM(16, 64)` → `Linear(64, 1)` |
| **Scoring Alignment** | `L_S : L_S + len(y)` | Averages overlapping window reconstructions per step, then runs identical `paper.detect()` |

---

## 6. Training & Anomaly Detection Methodology

1. **Per-Channel Isolation:** Each of the 81 channels trains its own independent model on its channel-specific `train/<chan>.npy` sequence.
2. **Shuffled Validation Split & Best-Weight Restore:** Windows are shuffled (`VAL_SPLIT = 0.2`), trained with early stopping (`PATIENCE = 10`, `MIN_DELTA = 0.0003`), and the weights achieving the lowest validation MSE are restored before test inference.
3. **EWMA Error Smoothing:** Absolute 1-step-ahead test residuals are smoothed with `pd.Series(e).ewm(span=105).mean()`. For all channels except `C-2` (which contains an early anomaly), the first `250` smoothed errors are replaced by `e_s[:500].mean()`.
4. **Nonparametric Threshold Search:** Within each `2,100`-step window (skipping low-error windows), `pick_epsilon` evaluates $\varepsilon = \mu + z\sigma$ for $z \in \{2.5, 3.0, \dots, 11.5\}$, maximizing the normalized mean/std reduction penalized by `n_seq**2 + len(idx)` subject to `n_seq <= 5` and `len(idx) < 0.5 * len(e)`.
5. **Sequence Pruning & Merging:** Adjacent flagged indices (buffered by `±100`) form contiguous intervals; single-point runs are dropped (`groups()`), and `prune()` suppresses minor peaks that fail to clear the next-highest peak (or `normal_max`) by at least `P`.

---

## 7. Evaluation Methodology

- **Event-Level Overlap Scoring (`paper.score`):** A predicted interval `(s, e)` counts as a True Positive (`TP`) if it overlaps at least one labelled interval `(a, b)` ($s \le b$ and $e \ge a$); otherwise it is a False Positive (`FP`). Labelled intervals without a matching detection are False Negatives (`FN`).
- **Metrics Reported:** Event-level **Precision**, **Recall**, and **$F_\beta$** scores ($F_{0.5}$ emphasizes precision, $F_1$ balances precision/recall, $F_2$ emphasizes recall):
  $$F_\beta = (1 + \beta^2) \cdot \frac{\text{Precision} \cdot \text{Recall}}{\beta^2 \cdot \text{Precision} + \text{Recall}}$$
- **Pooled vs. Seed-Averaged Metrics:** Tables below explicitly distinguish **arithmetic mean ± sample std across seeds 0–2** (from `forecaster_by_seed.csv`, `autoencoder_by_seed.csv`, `cross_half_all_channel_summary.csv`) from **pooled event counts** summed across all `81 × 3 = 315` event-seed evaluations (`threshold_grid_metrics.csv`).
- **Overlap Scoring Caveat & Counting Difference (`227` vs. `231` hits):**
  1. Overlap scoring is lenient toward wide predicted intervals because any single-step intersection counts as a full hit.
  2. In `paper.py`'s `score()`, a predicted interval overlapping multiple labelled events credits only `matches[0]` (`hit.add(matches[0])`). For example, `P-2` has two overlapping labels (`[5350, 6575]` and `[5300, 6420]`), and one wide detection (`[5290, 5752]` on seed 0) scores `TP=1, FN=1` per seed in `paper.score()` (`227` TPs across 3 seeds), whereas `analyze.py` (`anomalies.csv`, `recall_by_spacecraft.csv`, `recall_by_anomaly_class.csv`) tests each labelled event independently (`231` recalled event-seeds under `paper`, `221` under `tuned`).

---

## 8. Main Experimental Results

### PyTorch Implementation (81 Channels, 105 Labelled Events per Seed)

#### Controlled Per-Seed & Aggregate Summary (from `readme_assets/forecaster_by_seed.csv` & `readme_assets/autoencoder_by_seed.csv`)

| Model Family | Seed / Aggregation | TP | FP | FN | Precision | Recall | F0.5 | F1 | F2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM Forecaster (paper setting)** | Seed 0 | 73 | 21 | 32 | 0.777 | 0.695 | 0.759 | 0.734 | 0.710 |
| **LSTM Forecaster (paper setting)** | Seed 1 | 77 | 23 | 28 | 0.770 | 0.733 | 0.762 | 0.751 | 0.740 |
| **LSTM Forecaster (paper setting)** | Seed 2 | 77 | 17 | 28 | 0.819 | 0.733 | 0.800 | 0.774 | 0.749 |
| **LSTM Forecaster (paper setting)** | **Mean ± Std (3 seeds)** | **75.7 ± 2.3** | **20.3 ± 3.1** | **29.3 ± 2.3** | **0.789 ± 0.027** | **0.721 ± 0.022** | **0.774 ± 0.023** | **0.753 ± 0.020** | **0.733 ± 0.020** |
| **LSTM Forecaster (paper setting)** | **Pooled (315 event-seeds)** | **227** | **61** | **88** | **0.788** | **0.721** | **0.774** | **0.753** | **0.733** |
| **LSTM Autoencoder** | Seed 0 | 61 | 13 | 44 | 0.824 | 0.581 | 0.761 | 0.682 | 0.617 |
| **LSTM Autoencoder** | Seed 1 | 62 | 22 | 43 | 0.738 | 0.590 | 0.703 | 0.656 | 0.615 |
| **LSTM Autoencoder** | Seed 2 | 66 | 20 | 39 | 0.767 | 0.629 | 0.735 | 0.691 | 0.652 |
| **LSTM Autoencoder** | **Mean ± Std (3 seeds)** | **63.0 ± 2.6** | **18.3 ± 4.7** | **42.0 ± 2.6** | **0.777 ± 0.044** | **0.600 ± 0.025** | **0.733 ± 0.029** | **0.676 ± 0.018** | **0.628 ± 0.021** |
| **LSTM Autoencoder** | **Pooled (315 event-seeds)** | **189** | **55** | **126** | **0.775** | **0.600** | **0.732** | **0.676** | **0.628** |

> **Reference Note (Not a Controlled Local Run):** Hundman et al. (2018) reported **87.0% precision**, **82.9% recall**, and **0.861 F0.5** from a single saved Keras Telemanom run. Our PyTorch reproduction under the paper's threshold settings (`p=0.13, cut-off=0.05`) achieves **0.774 mean F0.5** (`0.759–0.800` across seeds). Differences include framework implementation, weight initialization/data shuffling randomness, scoring-horizon selection (first step vs. multi-step aggregation), and validation-checkpoint selection.

---

## 9. Model Comparison Graphs

### Seed-Wise Forecaster vs. Autoencoder Performance

- **What is measured:** Event-level Precision, Recall, and $F_{0.5}$ across seeds `0`, `1`, and `2` for both the `LSTM forecaster` (`paper.py`) and `LSTM autoencoder` (`autoencoder.py`) using identical dynamic thresholding (`p=0.13, gate=0.05`).
- **Interpretation:** The forecaster consistently outperforms the autoencoder on **Recall** (`0.695–0.733` vs. `0.581–0.629`) and **$F_{0.5}$** (`0.774 ± 0.023` vs. `0.733 ± 0.029`). Meanwhile, seed-level variance within the forecaster alone spans `0.042` in $F_{0.5}$ (`0.759` to `0.800`), demonstrating that single-seed improvements smaller than ~0.03–0.04 cannot be separated from initialization noise.

![Seed-wise model performance comparing LSTM forecaster and LSTM autoencoder](readme_assets/seed_model_comparison.png)

---

## 10. Baseline Comparison

All baselines are evaluated on **seed 0** over the identical test time steps `[L_S : L_S + len(y_test)]` with `±100` step interval buffering (`baselines.py`, `readme_assets/baseline_metrics.csv`):

| Method | TP | FP | FN | Precision | Recall | F0.5 | F1 | F2 | Time Flagged |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM + dynamic (paper)** | **73** | **21** | **32** | **0.777** | **0.695** | **0.759** | **0.734** | **0.710** | **5.5%** |
| **z-score** | 56 | 55 | 49 | 0.505 | 0.533 | 0.510 | 0.519 | 0.527 | 18.3% |
| **LSTM + fixed threshold** | 90 | 105 | 15 | 0.462 | 0.857 | 0.508 | 0.600 | 0.732 | 47.0% |
| **Isolation Forest** | 70 | 187 | 35 | 0.272 | 0.667 | 0.309 | 0.387 | 0.517 | 45.4%* |

*\*Note on minor discrepancy: the original Colab baseline run logged `45.3%` time steps flagged for Isolation Forest, while the local `results/baselines.csv` run (`scikit-learn==1.10.0`) logged `45.4%`; all event counts (`TP=70, FP=187, FN=35`) and precision/recall/F-scores are identical.*

### Baseline Detector Comparison Chart

- **What is measured:** Seed-0 event-level Precision, Recall, and $F_{0.5}$ across the four detectors (`z-score`, `Isolation Forest`, `LSTM + fixed threshold`, and `LSTM + dynamic`).
- **Interpretation:** Using the exact same trained LSTM forecaster with a static $\mu + 3\sigma$ training-error threshold achieves high recall (`0.857`) only by flagging **47.0%** of all test time steps (`105` false positives). Nonparametric dynamic thresholding and sequence pruning raise precision from `0.462` to `0.777` while cutting flagged time steps to **5.5%**.

![Baseline detector comparison across z-score, isolation forest, fixed threshold, and dynamic threshold](readme_assets/baseline_comparison.png)

---

## 11. Threshold Sensitivity Analysis *(In-Sample Exploratory Analysis)*

> **Evaluation Scope:** The heatmap and 20-cell grid below pool event counts across **all 81 channels and 3 seeds (`315` event-seed pairs)** without held-out splitting (`readme_assets/threshold_grid_metrics.csv`). Treat this strictly as **in-sample exploratory sensitivity analysis**, not an unbiased generalization score.

### $F_{0.5}$ Sensitivity Across $(p, \text{gate})$ Grid

- **What is measured:** Pooled $F_{0.5}$ across 20 combinations of pruning margin $p \in \{0.07, 0.10, 0.13, 0.16, 0.20\}$ and minimum-error window cut-off $\text{gate} \in \{0.0, 0.007, 0.03, 0.05\}$ using the saved forecasters (no retraining).
- **Interpretation:** Higher pruning thresholds $p$ monotonically suppress marginal false-alarm peaks (`FP` drops from `163` at `(0.07, 0.0)` to `28–29` at `p = 0.20`), driving $F_{0.5}$ upward across every gate value. Lowering the window cut-off slightly from `0.05` to `0.03` recovers low-amplitude anomalies like `A-1` (where smoothed error peaks near `0.045`) without inflating false positives. Because `p = 0.20` sits on the upper boundary of the pre-specified grid, larger values were deliberately not explored post-hoc.

![In-sample F0.5 sensitivity heatmap across pruning parameter p and cut-off gate](readme_assets/threshold_sensitivity_heatmap.png)

<details>
<summary>Full 20-setting pooled grid metrics (from <code>readme_assets/threshold_grid_metrics.csv</code>)</summary>

| $p$ | Gate | TP | FP | FN | Precision | Recall | F0.5 | F1 | F2 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.07 | 0.000 | 252 | 163 | 63 | 0.607 | 0.800 | 0.638 | 0.690 | 0.752 |
| 0.07 | 0.007 | 252 | 151 | 63 | 0.625 | 0.800 | 0.654 | 0.702 | 0.758 |
| 0.07 | 0.030 | 252 | 124 | 63 | 0.670 | 0.800 | 0.693 | 0.729 | 0.770 |
| 0.07 | 0.050 | 242 | 116 | 73 | 0.676 | 0.768 | 0.693 | 0.719 | 0.748 |
| 0.10 | 0.000 | 247 | 110 | 68 | 0.692 | 0.784 | 0.709 | 0.735 | 0.764 |
| 0.10 | 0.007 | 247 | 100 | 68 | 0.712 | 0.784 | 0.725 | 0.746 | 0.769 |
| 0.10 | 0.030 | 247 | 80 | 68 | 0.755 | 0.784 | 0.761 | 0.769 | 0.778 |
| 0.10 | 0.050 | 237 | 77 | 78 | 0.755 | 0.752 | 0.754 | 0.754 | 0.753 |
| 0.13 | 0.000 | 237 | 81 | 78 | 0.745 | 0.752 | 0.747 | 0.749 | 0.751 |
| 0.13 | 0.007 | 237 | 74 | 78 | 0.762 | 0.752 | 0.760 | 0.757 | 0.754 |
| 0.13 | 0.030 | 237 | 61 | 78 | 0.795 | 0.752 | 0.786 | 0.773 | 0.761 |
| **0.13** | **0.050** *(paper)* | **227** | **61** | **88** | **0.788** | **0.721** | **0.774** | **0.753** | **0.733** |
| 0.16 | 0.000 | 226 | 54 | 89 | 0.807 | 0.717 | 0.787 | 0.760 | 0.734 |
| 0.16 | 0.007 | 226 | 52 | 89 | 0.813 | 0.717 | 0.792 | 0.762 | 0.735 |
| 0.16 | 0.030 | 226 | 44 | 89 | 0.837 | 0.717 | 0.810 | 0.773 | 0.739 |
| 0.16 | 0.050 | 216 | 44 | 99 | 0.831 | 0.686 | 0.797 | 0.751 | 0.711 |
| 0.20 | 0.000 | 217 | 38 | 98 | 0.851 | 0.689 | 0.813 | 0.761 | 0.716 |
| 0.20 | 0.007 | 217 | 37 | 98 | 0.854 | 0.689 | 0.815 | 0.763 | 0.717 |
| **0.20** | **0.030** *(tuned)* | **217** | **29** | **98** | **0.882** | **0.689** | **0.835** | **0.774** | **0.720** |
| 0.20 | 0.050 | 207 | 28 | 108 | 0.881 | 0.657 | 0.825 | 0.753 | 0.692 |

</details>

---

## 12. Cross-Half Threshold Evaluation

To check whether threshold selection generalizes across channels without overfitting per-channel quirks, `tune.py` splits the 81 channels into two spacecraft-stratified halves (`A` and `B`, alternating alphabetically within SMAP and MSL), selects $(p, \text{gate})$ maximizing 3-seed mean $F_{0.5}$ on one half, and evaluates it on the opposite half (`readme_assets/cross_half_threshold_results.csv` & `readme_assets/cross_half_all_channel_summary.csv`):

| Tuned On | Evaluated On | Selected $(p, \text{gate})$ | Evaluation Setting | Precision | Recall | F0.5 | F1 | F2 |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| A | B | `(0.20, 0.03)` | Paper `(0.13, 0.05)` | 0.786 | 0.741 | 0.776 | 0.762 | 0.749 |
| A | B | `(0.20, 0.03)` | **Selected on opposite half** | **0.865** | **0.710** | **0.828** | **0.779** | **0.736** |
| B | A | `(0.20, 0.03)` | Paper `(0.13, 0.05)` | 0.793 | 0.699 | 0.772 | 0.743 | 0.716 |
| B | A | `(0.20, 0.03)` | **Selected on opposite half** | **0.903** | **0.667** | **0.843** | **0.767** | **0.703** |
| — | **All 81 (mean of 3 seeds)** | — | Paper `(0.13, 0.05)` | 0.789 | 0.721 | 0.774 | 0.753 | 0.733 |
| — | **All 81 (mean of 3 seeds)** | — | **Cross-half tuned `(0.20, 0.03)`** | **0.882** | **0.689** | **0.835** | **0.774** | **0.720** |

### Paper vs. Cross-Half Tuned Comparison

- **What is measured:** Mean Precision, Recall, and $F_{0.5}$ across seeds `0–2` for the paper default `(0.13, 0.05)` vs. cross-half selected `(0.20, 0.03)`.
- **Interpretation:** Both halves independently selected `(0.20, 0.03)`, improving cross-half $F_{0.5}$ by **+0.061** (`0.774 -> 0.835`) and $F_1$ (`0.753 -> 0.774`). This represents a deliberate **precision–recall trade-off**: false positives drop substantially (`88.2%` vs. `78.9%` precision), while recall decreases by `3.2` percentage points (`68.9%` vs. `72.1%`). It should **not** be treated as universally optimal (since `F0.5` weights precision 4× relative to recall, prior channel results had already been observed before designing the grid, and the authors' `0.861` benchmark used the untuned `0.13 / 0.05` setting).

![Comparison between paper thresholds and cross-half tuned thresholds across 3 seeds](readme_assets/cross_half_threshold_comparison.png)

---

## 13. Per-Spacecraft Performance

From `readme_assets/recall_by_spacecraft.csv` (computed by `analyze.py` per labelled event independently across 3 seeds):

| Setting | Spacecraft | Labelled Events | Event-Seed Evaluations | Mean Event Recall |
| :--- | :--- | :---: | :---: | :---: |
| Paper `(0.13, 0.05)` | **SMAP** | 69 | 207 | **0.807** |
| Paper `(0.13, 0.05)` | **MSL** | 36 | 108 | **0.593** |
| Tuned `(0.20, 0.03)` | **SMAP** | 69 | 207 | **0.792** |
| Tuned `(0.20, 0.03)` | **MSL** | 36 | 108 | **0.528** |

### Mean Event Recall by Spacecraft

- **What is measured:** Mean fraction of the 3 seeds detecting each labelled anomaly event, grouped by spacecraft (`SMAP` vs. `MSL`), under both `paper` and `tuned` thresholds.
- **Interpretation:** Performance is markedly higher on **SMAP** (`80.7%` paper, `79.2%` tuned) than on **MSL** (`59.3%` paper, `52.8%` tuned). MSL channels are more sparsely sampled, carry higher feature dimensionality (`55` vs. `25`), and contain subtle contextual shifts where stricter pruning (`p=0.20`) drops recall by `6.5` percentage points.

![Mean event recall by spacecraft (MSL vs SMAP) for paper and tuned thresholds](readme_assets/recall_by_spacecraft.png)

---

## 14. Per-Anomaly-Class Performance

From `readme_assets/recall_by_anomaly_class.csv` (independent per-event recall across 3 seeds via `analyze.py`):

| Setting | Anomaly Class | Labelled Events | Event-Seed Evaluations | Mean Event Recall | Missed by All 3 Seeds (`anomalies.csv`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Paper `(0.13, 0.05)` | **Point** | 62 | 186 | **0.801** | **5** (`F-1`, `T-2`, `T-4`, `T-9` ×2) |
| Paper `(0.13, 0.05)` | **Contextual** | 43 | 129 | **0.636** | **12** (`E-13`, `G-1`, `A-9`, `F-3`, `M-1`, `M-2`, `F-7` ×2, `C-1`, `C-2`, `T-13` ×2) |
| Tuned `(0.20, 0.03)` | **Point** | 62 | 186 | **0.823** | **8** (`E-9`, `F-1`, `T-1`, `T-2`, `T-4`, `T-9` ×2, `D-15`) |
| Tuned `(0.20, 0.03)` | **Contextual** | 43 | 129 | **0.527** | **17** (`P-1` ×2, `E-13` ×2, `G-1`, `T-1`, `A-9`, `F-3`, `M-1`, `M-2`, `F-7` ×3, `C-1`, `C-2`, `T-13` ×2) |

*Total missed across all 3 seeds: `17` events (`5` point, `12` contextual) under `paper` vs. `25` events (`8` point, `17` contextual) under `tuned`.*

- **Key Takeaway:** Lowering `gate` from `0.05` to `0.03` improves **point** anomaly recall (`0.801 -> 0.823`, rescuing `A-1`, `G-2`, `G-3`, `D-8`, `R-1` to `3/3` seeds), whereas raising pruning `p` from `0.13` to `0.20` disproportionately suppresses lower-amplitude **contextual** anomalies (`0.636 -> 0.527`).

---

## 15. Experiments & Ablation Studies

Each modification was tested sequentially and retained only when overall metrics improved (`results/results_v1.csv`, `results/results_v2.csv`, `results/ensemble.csv`, `results/autoencoder.csv`, `results/tune.csv`):

| Step | Modification Tested | Scope | TP / FP / FN | Precision | Recall | F0.5 | Decision & Reasoning |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **0** | Baseline reproduction (last-epoch weights) | Seed 0 (`results_v1.csv`) | `76 / 27 / 29` | 0.738 | 0.724 | **0.735** | Starting baseline (`historical_run_metrics.csv`) |
| **1** | **Keep best validation weights** instead of last epoch | Seed 0 (`results_v2.csv`) | `73 / 21 / 32` | 0.777 | 0.695 | **0.759** | **Kept** (`+0.024` $F_{0.5}$, MSL FPs `9 -> 4`), though smaller than seed spread |
| **2** | **3-seed error averaging** (`ensemble.py`) | Seeds 0–2 (`ensemble.csv`) | `75 / 20 / 30` | 0.789 | 0.714 | **0.773** | **Rejected** — did not beat the single-seed mean (`0.774`) |
| **3** | **Train up to 100 epochs** instead of 35 | 3 seeds (Colab ablation) | — | — | — | **0.743** | **Rejected** — worse than 35 epochs (`0.774`); more overfitting on short channels |
| **4** | **LSTM Autoencoder** (`W=100, latent=16`) | 3 seeds (`autoencoder.csv`) | `63.0 / 18.3 / 42.0` *(mean)* | 0.777 | 0.600 | **0.733** | **Rejected** — misses longer temporal shifts (`-0.121` recall vs. forecaster) |
| **5** | **Cross-half threshold tuning** (`p=0.20, gate=0.03`) | 3 seeds (`tune.csv`) | `217 / 29 / 98` *(pooled)* | 0.882 | 0.689 | **0.835** | **Kept** — `+0.061` $F_{0.5}$ consistently across both halves (with recall trade-off) |

<details>
<summary>Per-channel changes from Step 1 (<code>results_v1.csv</code> → <code>results_v2.csv</code>, 11 of 81 channels changed)</summary>

- **Improved (−7 FP, +1 TP):** `E-9` `(0,0,1) → (1,0,0)`, `E-12` `(2,2,0) → (2,1,0)`, `D-5` `(1,1,0) → (1,0,0)`, `T-4` `(0,2,1) → (0,0,1)`, `T-12` `(1,3,0) → (1,0,0)`
- **Regressed (+1 net FP, −4 TP):** `E-1` `(2,0,0) → (2,1,0)`, `G-2` `(1,0,0) → (0,0,1)`, `G-3` `(1,2,0) → (0,1,1)`, `T-2` `(1,0,0) → (0,0,1)`, `R-1` `(1,0,0) → (0,0,1)`, `A-7` `(1,0,0) → (1,1,0)`
- **Spacecraft effect:** SMAP `0.767 → 0.759` $F_{0.5}$; MSL `0.658 → 0.758` $F_{0.5}$ (MSL FPs `9 → 4`).

</details>

---

## 16. Interactive Streamlit Dashboard (`app.py`)

`app.py` provides a local interactive explorer built with **Streamlit** and **Plotly** (using pre-exported `dashboard_data/` and `anomalies.csv`, no model retraining required).

### Implemented Capabilities (Verified in `app.py`)
- **Spacecraft & Channel Selection:** Sidebar filter by `All`, `SMAP`, or `MSL` and selector across all `81` channels (defaulting to `A-1`).
- **Synchronized Two-Panel Plotly Chart:**
  - **Top panel:** Raw test telemetry (`data/test/<chan>.npy[:, 0]`).
  - **Bottom panel:** Seed-0 EWMA-smoothed prediction error (`dashboard_data/<chan>.npy`, aligned with `250` leading `NaN`s).
- **Interval Overlays:** Toggle labelled anomaly intervals (annotated with `point` or `contextual` kind) and switch between `Both`, `Paper (p=0.13, cut-off=0.05)`, `Tuned (p=0.20, cut-off=0.03)`, or `None`.
- **Per-Channel & Dataset Tables:** KPI metrics (`TP · FP · FN` on seed 0 for both `paper` and `tuned`), 3-seed per-anomaly detection consistency from `anomalies.csv`, seed-0 detected ranges table, and an expandable dataset-wide recall summary.

### Dashboard Screenshot

> *Local-only application (not deployed to a public URL). No dashboard screenshot image is currently committed in `readme_assets/`.*
>
> To add a screenshot of `A-1` (where the seed-0 EWMA error peaks near `0.045`, missed at `gate=0.05` and caught at `gate=0.03`), run `streamlit run app.py`, capture the chart, save it to `readme_assets/dashboard_a1.png`, and embed it in this section.

---

## 17. Installation & Execution Instructions

### 1. Environment Setup

```powershell
git clone https://github.com/princygupta-01/spacecraft-anomaly-detection.git
cd spacecraft-anomaly-detection
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install plotly
```

*(Minimum packages for scripts alone: `pip install torch numpy pandas scikit-learn streamlit plotly`.)*

### 2. Dataset Placement

Download the [NASA SMAP/MSL dataset](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) and place `train/`, `test/`, and `labeled_anomalies.csv` inside `data/`:

```text
data/
├── labeled_anomalies.csv
├── train/   # 81 .npy files (A-1.npy ... T-9.npy)
└── test/    # 81 .npy files (A-1.npy ... T-9.npy)
```

### 3. Running Experiments & Dashboard

```powershell
# Single channel (e.g., A-1)
python paper.py --labels data/labeled_anomalies.csv --channels A-1 --seed 0

# Full 81-channel seed-0 forecaster (resumable; writes results.csv and models/)
python resume.py

# 3-seed ensemble evaluation (trains seeds 1 & 2, writes ensemble.csv)
python ensemble.py

# Classical & fixed-threshold baselines on seed 0 (writes baselines.csv)
python baselines.py

# 3-seed LSTM autoencoder ablation (writes autoencoder.csv)
python autoencoder.py

# Cross-half threshold grid evaluation (reads saved models, writes tune.csv)
python tune.py

# Per-spacecraft / per-class diagnostics + dashboard_data/ export
python analyze.py

# Launch interactive Streamlit dashboard locally
streamlit run app.py
```

---

## 18. Project Folder Structure

```text
spacecraft-anomaly-detection/
├── README.md
├── LICENSE.txt                  # Caltech BSD-3-Clause license (from Telemanom)
├── requirements.txt             # Python environment dependencies
├── .gitignore                   # Excludes venv/, data/, models*/, *.zip, dashboard_data/
├── paper.py                     # Core PyTorch LSTM forecaster, EWMA, dynamic thresholding & pruning
├── resume.py                    # Checkpoint-safe 81-channel seed-0 runner (supports log recovery)
├── ensemble.py                  # 3-seed training and prediction-error averaging
├── baselines.py                 # z-score, Isolation Forest, LSTM+fixed vs. LSTM+dynamic comparison
├── autoencoder.py               # 3-seed LSTM sequence autoencoder ablation
├── tune.py                      # Cross-half grid search over pruning p and window error gate
├── analyze.py                   # Spacecraft/class recall diagnostics & dashboard export
├── app.py                       # Interactive Streamlit + Plotly anomaly explorer
├── anomalies.csv                # Per-event 3-seed detection table read by app.py
├── results/                     # Saved per-channel experiment CSV outputs
│   ├── results_v1.csv           # Seed 0 baseline (last-epoch weights, F0.5 = 0.735)
│   ├── results_v2.csv           # Seed 0 best-val weights (F0.5 = 0.759)
│   ├── ensemble.csv             # Seeds 0–2 and error-averaged ensemble counts
│   ├── baselines.csv            # Baseline detector counts per channel
│   ├── autoencoder.csv          # Autoencoder seeds 0–2 counts
│   └── tune.csv                 # Full 4,860-row threshold grid counts
└── readme_assets/               # Aggregated metric CSVs and matplotlib figures used in README
    ├── all_metrics.csv
    ├── forecaster_by_seed.csv
    ├── autoencoder_by_seed.csv
    ├── baseline_metrics.csv
    ├── historical_run_metrics.csv
    ├── threshold_grid_metrics.csv
    ├── cross_half_threshold_results.csv
    ├── cross_half_all_channel_summary.csv
    ├── recall_by_spacecraft.csv
    ├── recall_by_anomaly_class.csv
    ├── seed_model_comparison.png
    ├── baseline_comparison.png
    ├── threshold_sensitivity_heatmap.png
    ├── cross_half_threshold_comparison.png
    └── recall_by_spacecraft.png
```

---

## 19. Limitations & Future Improvements

- **Gap to Authors' Keras Benchmark:** Our PyTorch reproduction reaches `0.774` mean $F_{0.5}$ (`0.759–0.800`) under paper settings versus the authors' `0.861` saved Keras run; multi-step prediction error aggregation (all 10 steps vs. step 1) and Keras/PyTorch optimization differences were not fully isolated.
- **Seed Sensitivity:** Random initialization and batch shuffling shift overall $F_{0.5}$ by `0.042` (`0.759` to `0.800`), meaning small deltas on single runs are noisy.
- **Test-Label Exposure & Pre-Scaled Inputs:** There is no separate held-out validation label set for thresholds, prior channel scores were visible before designing the tuning grid, and the published `.npy` files use test-set min/max scaling.
- **Overlap Scoring Leniency:** Event-level overlap does not penalize overly wide intervals; future evaluation should include point-adjusted or time-tolerant range-based $F$-scores (e.g., Tatbul et al. range-precision/recall).
- **Future Directions:** Evaluate multi-horizon residual aggregation across all `N_PRED = 10` steps, replace per-channel models with a shared multi-channel or Transformer-based forecaster, and test post-tuning settings on an unseen spacecraft split.

---

## 20. Research References

1. Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (2018). *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*. KDD 2018. [arXiv:1802.04431](https://arxiv.org/abs/1802.04431)
2. Official Telemanom Reference Implementation (Caltech / NASA JPL): [`khundman/telemanom`](https://github.com/khundman/telemanom) ([LICENSE.txt](LICENSE.txt))
3. NASA SMAP/MSL Telemetry Anomaly Dataset: [Kaggle Mirror](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)
