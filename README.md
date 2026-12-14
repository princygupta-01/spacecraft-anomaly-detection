# Spacecraft telemetry anomaly detection (NASA SMAP/MSL)

A PyTorch implementation of Hundman et al. (2018), "Detecting Spacecraft Anomalies Using LSTMs and
Nonparametric Dynamic Thresholding" (https://arxiv.org/abs/1802.04431), following the authors' code
(https://github.com/khundman/telemanom), with baselines and follow-up experiments.

## Method
1. One model per channel. Input: 250 past steps of telemetry and command features.
2. Two LSTM layers (80 units, dropout 0.3) trained to predict 10 steps; the first step is scored.
3. Absolute prediction error, smoothed with an EWMA.
4. Dynamic threshold and pruning (rewritten from the authors' code).

Evaluation: 81 channels, 105 labelled anomalies. A detection overlapping a labelled range is a hit.

## Results
| Method | Seeds | Precision | Recall | F0.5 |
|---|---|---|---|---|
| Authors' saved results (Keras) | 1 run | 87.0% | 82.9% | 0.861 |
| **LSTM forecaster + dynamic threshold** | 3 | 78.9% | 72.1% | **0.774** |
| LSTM autoencoder + dynamic threshold | 3 | 77.6% | 60.0% | 0.733 |

Averages over seeds 0, 1, 2. The forecaster's individual F0.5 scores were 0.759, 0.762 and 0.800.

### Threshold tuning (3 seeds, no retraining)
| Setting | Precision | Recall | F0.5 |
|---|---|---|---|
| Paper: p = 0.13, cut-off 0.05 | 78.9% | 72.1% | 0.774 |
| Tuned: p = 0.20, cut-off 0.03 | 88.2% | 68.9% | 0.835 |

Channels were split into two fixed halves (alternating within each spacecraft). Settings were chosen from
p in {0.07, 0.10, 0.13, 0.16, 0.20} and cut-off in {0.05, 0.03, 0.007, 0} on one half and scored on the
other. Both halves chose the same setting. p = 0.20 is the edge of the grid. The authors' 0.861 uses the
paper setting, so compare it with 0.774, not with the tuned score.

### Baselines (seed 0, not tuned)
| Method | Precision | Recall | F0.5 | Time steps flagged |
|---|---|---|---|---|
| LSTM + dynamic threshold | 77.7% | 69.5% | 0.759 | 5.5% |
| z-score | 50.5% | 53.3% | 0.510 | 18.3% |
| LSTM + fixed threshold | 46.2% | 85.7% | 0.508 | 47.0% |
| Isolation Forest | 27.2% | 66.7% | 0.309 | 45.3% |

The fixed threshold's high recall comes with flagging almost half of all time steps.

## Experiments
| Change | F0.5 | Outcome |
|---|---|---|
| Last-epoch weights (starting point, seed 0) | 0.735 | |
| Best-validation weights (seed 0) | 0.759 | Kept, but the gain is smaller than the spread between seeds |
| Average errors of 3 seeds | 0.773 (single-seed mean 0.774) | Rejected |
| Up to 100 epochs instead of 35 (3 seeds) | 0.743 | Rejected |
| LSTM autoencoder (window 100, latent 16, 3 seeds) | 0.733 | Lower than the forecaster |
| Tune p and cut-off on held-out halves (3 seeds) | 0.835 | Kept |

## Limitations
- The result is below the authors' and I have not found the cause.
- Seed alone moved F0.5 from 0.759 to 0.800, so small differences are not meaningful.
- Changes were judged on test labels (there is no separate labelled set), so scores may be optimistic.
  The tuning split reduces this, but results on all channels had been seen before tuning.
- The dataset is pre-scaled using test-set min/max, so some test information reaches the inputs.
- Overlap-based scoring is lenient towards long detections.
- Seed 0 was trained on a CPU; seeds 1 and 2 of the 35-epoch forecaster on a GPU.

## Run it
Put the dataset (https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)
in `data/train`, `data/test` and `data/labeled_anomalies.csv`, then:

    pip install torch numpy pandas scikit-learn
    python resume.py        # seed 0 forecaster, all channels
    python ensemble.py      # seeds 0-2 and their average
    python baselines.py     # baseline table
    python autoencoder.py   # autoencoder, seeds 0-2
    python tune.py          # threshold tuning (after ensemble.py)

Saved per-channel results are in the `results/` folder.
