"""Simple detectors scored the same way as the paper pipeline. No thresholds are tuned on test labels."""
import argparse, ast, csv, os
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
import paper

FLOOR = 0.05  # smallest spread / threshold, for flat channels (data lies in -1..1)
NAMES = ["z-score", "isolation forest", "LSTM + fixed threshold", "LSTM + dynamic (paper)"]


def smooth(e):
    span = int(paper.BATCH * paper.WINDOW * paper.SMOOTHING)
    return pd.Series(e).ewm(span=span).mean().to_numpy()


def to_ranges(flags):
    """Same +-100 step buffer as the paper, then shift to test-file indices."""
    idx = np.where(flags)[0]
    if len(idx) == 0:
        return []
    idx = paper.widen(idx, paper.ERROR_BUFFER, len(flags))
    return [(a + paper.L_S, b + paper.L_S) for a, b in paper.groups(idx)]


def features(x):
    s = pd.Series(x)
    r = s.rolling(50, min_periods=1)
    return np.column_stack([x, s.diff().fillna(0), r.mean(), r.std().fillna(0)])


def zscore(train, test):
    x = train[:, 0]
    return np.abs(test[:, 0] - x.mean()) / max(x.std(), FLOOR) > 3


def iforest(train, test):
    f_train = features(train[:, 0])
    model = IsolationForest(n_estimators=100, random_state=0).fit(f_train)
    cut = np.quantile(-model.score_samples(f_train), 0.99)
    return -model.score_samples(features(test[:, 0])) > cut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--labels", default=os.path.join("data", "labeled_anomalies.csv"))
    ap.add_argument("--models", default="models", help="saved LSTM models (seed 0)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    labels = {}
    with open(args.labels) as f:
        for row in csv.DictReader(f):
            labels.setdefault(row["chan_id"], []).extend(ast.literal_eval(row["anomaly_sequences"]))

    totals = {n: np.zeros(3, int) for n in NAMES}
    flagged = {n: 0 for n in NAMES}
    steps, rows = 0, []
    for i, chan in enumerate(labels, 1):
        train = np.load(os.path.join(args.data, "train", f"{chan}.npy"))
        test = np.load(os.path.join(args.data, "test", f"{chan}.npy"))
        X_train, y_train = paper.windows(train)
        X_test, y_test = paper.windows(test)
        n = len(y_test)
        part = slice(paper.L_S, paper.L_S + n)  # the same time steps the LSTM is scored on

        model = paper.Forecaster(train.shape[1]).to(device)
        model.load_state_dict(torch.load(os.path.join(args.models, f"{chan}.pt"), map_location=device))
        e_train = smooth(np.abs(paper.predict(model, X_train, device)[:, 0].numpy() - y_train[:, 0].numpy()))
        y_hat = paper.predict(model, X_test, device)[:, 0].numpy()
        cut = max(e_train.mean() + 3 * e_train.std(), FLOOR)

        found = {
            "z-score": to_ranges(zscore(train, test[part])),
            "isolation forest": to_ranges(iforest(train, test)[part]),
            "LSTM + fixed threshold": to_ranges(smooth(np.abs(y_hat - y_test[:, 0].numpy())) > cut),
            "LSTM + dynamic (paper)": paper.detect(chan, y_hat, y_test.numpy()),
        }
        steps += n
        for name in NAMES:
            counts = paper.score(found[name], labels[chan])
            totals[name] += counts
            flagged[name] += sum(b - a + 1 for a, b in found[name])
            rows.append([chan, name, *counts])
        print(f"{i}/{len(labels)} {chan}", flush=True)

    with open("baselines.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["channel", "method", "tp", "fp", "fn"])
        w.writerows(rows)
    print(f"\n{'method':24s}  TP  FP  FN  precision  recall   F0.5  time flagged")
    for name in NAMES:
        tp, fp, fn = map(int, totals[name])
        p, r, f = paper.metrics(tp, fp, fn)
        print(f"{name:24s} {tp:3d} {fp:3d} {fn:3d}  {p:9.3f}  {r:6.3f}  {f:.3f}  {flagged[name] / steps:11.1%}")


if __name__ == "__main__":
    main()
