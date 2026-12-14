"""Hundman et al. (2018), "Detecting Spacecraft Anomalies Using LSTMs and
Nonparametric Dynamic Thresholding", in PyTorch. Follows khundman/telemanom."""
import argparse, ast, copy, csv, os, random
import numpy as np
import pandas as pd
import torch
from torch import nn

# ---------- 0. settings (from the official config.yaml) ----------
L_S, N_PRED = 250, 10          # input length, steps predicted
LAYERS, DROPOUT = (80, 80), 0.3
BATCH_TRAIN, EPOCHS = 64, 35
PATIENCE, MIN_DELTA, VAL_SPLIT = 10, 0.0003, 0.2
BATCH, WINDOW, SMOOTHING = 70, 30, 0.05
ERROR_BUFFER, P = 100, 0.13

# ---------- model ----------
class Forecaster(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        h1, h2 = LAYERS
        self.lstm1 = nn.LSTM(n_in, h1, batch_first=True)
        self.lstm2 = nn.LSTM(h1, h2, batch_first=True)
        self.drop = nn.Dropout(DROPOUT)
        self.out = nn.Linear(h2, N_PRED)
        # match Keras initialisation
        for name, p in self.named_parameters():
            if "weight_ih" in name or name == "out.weight":
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
                if "lstm" in name and name.startswith(("lstm1.bias_ih", "lstm2.bias_ih")):
                    n = p.numel() // 4
                    p.data[n:2 * n] = 1.0  # forget gate bias

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(self.drop(x))
        return self.out(self.drop(x[:, -1]))


# ---------- 2. windows ----------
def windows(arr):
    """(inputs, targets): l_s past steps -> next n_predictions values of column 0."""
    n = len(arr) - L_S - N_PRED
    w = np.stack([arr[i:i + L_S + N_PRED] for i in range(n)])
    w = torch.tensor(w, dtype=torch.float32)
    return w[:, :L_S], w[:, L_S:, 0]


# ---------- 3. training and prediction ----------
def predict(model, X, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b.to(device)).cpu() for b in X.split(512)])


def train_model(X, y, device, epochs):
    order = torch.randperm(len(X))
    X, y = X[order], y[order]
    cut = int(len(X) * (1 - VAL_SPLIT))
    model = Forecaster(X.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    loss_fn = nn.MSELoss()
    best, wait = float("inf"), 0
    low, best_state = float("inf"), None
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(cut).split(BATCH_TRAIN):
            opt.zero_grad()
            loss = loss_fn(model(X[idx].to(device)), y[idx].to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val = loss_fn(predict(model, X[cut:], device), y[cut:]).item()
        if val < low:
            low, best_state = val, copy.deepcopy(model.state_dict())
        print(f"  epoch {epoch + 1:2d}  train {total / cut:.5f}  val {val:.5f}", flush=True)
        if val < best - MIN_DELTA:
            best, wait = val, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


# ---------- 4. smoothing, dynamic threshold, pruning ----------
def groups(idx):
    """Split sorted indices into (start, end) runs; single points are dropped."""
    if len(idx) == 0:
        return []
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    return [(int(r[0]), int(r[-1])) for r in runs if r[0] != r[-1]]


def widen(idx, k, n):
    """Add k neighbours on each side of every index."""
    out = np.unique((idx[:, None] + np.arange(-k, k + 1)).ravel())
    return out[(out >= 0) & (out < n)]


def pick_epsilon(e, mean, sd):
    """Try mean + z*sd for z = 2.5 ... 11.5 and keep the best-scoring one."""
    best, eps = -np.inf, mean + 12 * sd
    for z in np.arange(2.5, 12.0, 0.5):
        cand = mean + z * sd
        idx = widen(np.where(e >= cand)[0], ERROR_BUFFER - 1, len(e))
        if len(idx) == 0:
            continue
        kept, n_seq = e[e < cand], len(groups(idx))
        value = (((mean - kept.mean()) / mean + (sd - kept.std()) / sd)
                 / (n_seq ** 2 + len(idx)))
        if value >= best and n_seq <= 5 and len(idx) < 0.5 * len(e):
            best, eps = value, cand
    return eps


def prune(idx, seqs, e, normal_max):
    """Drop sequences whose peak is not P (13%) above the next highest peak."""
    if not seqs:
        return idx
    peaks = np.array([e[a:b + 1].max() for a, b in seqs])
    ranked = np.append(np.sort(peaks)[::-1], normal_max)
    drop = set()
    for i in range(len(ranked) - 1):
        if (ranked[i] - ranked[i + 1]) / ranked[i] < P:
            drop.update(np.where(peaks == ranked[i])[0])
        else:
            drop = set()
    keep = [np.arange(a, b + 1) for j, (a, b) in enumerate(seqs) if j not in drop]
    return idx[np.isin(idx, np.concatenate(keep))] if keep else idx[:0]


def detect(chan, y_hat, y_true):
    """y_true has shape (time, N_PRED). Returns anomaly ranges in test-file indices."""
    e = np.abs(y_hat - y_true[:, 0])
    e_s = pd.Series(e).ewm(span=int(BATCH * WINDOW * SMOOTHING)).mean().to_numpy().copy()
    if chan != "C-2":  # C-2 has an anomaly right at the start
        e_s[:L_S] = e_s[:2 * L_S].mean()

    n = len(e_s)
    ignore = 0 if n < 1800 else L_S if n < 2500 else 2 * L_S
    n_windows = max(int((n - BATCH * WINDOW) / BATCH), 0)
    found = np.array([], dtype=int)

    for w in range(n_windows + 1):
        start = w * BATCH
        end = n if w == n_windows else start + BATCH * WINDOW
        win, y = e_s[start:end], y_true[start:end]
        mean, sd = win.mean(), win.std()
        high, low = np.percentile(y, [95, 5])
        span = high - low
        # skip windows where the errors are too small to matter
        if not (sd > 0.05 * y.std() or win.max() > 0.05 * span) or not win.max() > 0.05:
            continue

        here = np.array([], dtype=int)
        for e_w in (win, 2 * mean - win):  # normal, then mirrored (unusually low errors)
            eps = pick_epsilon(e_w, mean, sd)
            idx = np.where((e_w >= eps) & (e_w > 0.05 * span))[0]
            if len(idx) == 0:
                continue
            idx = widen(idx, ERROR_BUFFER, len(e_w))
            idx = idx[idx >= (ignore if w == 0 else len(e_w) - BATCH)]
            rest = np.setdiff1d(np.arange(len(e_w)), np.union1d(found - start, idx))
            normal_max = e_w[rest].max() if len(rest) else -1e6
            here = np.union1d(here, prune(idx, groups(idx), e_w, normal_max))
        found = np.union1d(found, here + start).astype(int)

    return [(a + L_S, b + L_S) for a, b in groups(found)]


# ---------- 5. scoring ----------
def score(detected, labelled):
    """Event-level counts, same rules as the original detector.py."""
    hit, fp = set(), 0
    for s, e in detected:
        matches = [i for i, (a, b) in enumerate(labelled) if s <= b and e >= a]
        if matches:
            hit.add(matches[0])
        else:
            fp += 1
    return len(hit), fp, len(labelled) - len(hit)


def metrics(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 1.25 * p * r / (0.25 * p + r) if p + r else 0.0
    return p, r, f


# ---------- 6. run ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder containing train/ and test/")
    ap.add_argument("--channels", nargs="+", default=["A-1"], help="channel ids, or all")
    ap.add_argument("--labels", default="labeled_anomalies.csv")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    labels = {}
    with open(args.labels) as f:
        for row in csv.DictReader(f):
            labels.setdefault(row["chan_id"], []).extend(ast.literal_eval(row["anomaly_sequences"]))
    chans = list(labels) if args.channels == ["all"] else args.channels

    totals = [0, 0, 0]
    for chan in chans:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        # ---------- 1. load ----------
        train = np.load(os.path.join(args.data, "train", f"{chan}.npy"))
        test = np.load(os.path.join(args.data, "test", f"{chan}.npy"))
        print(f"{chan}: train {train.shape}, test {test.shape}")

        model = train_model(*windows(train), device, args.epochs)
        X_test, y_test = windows(test)
        y_hat = predict(model, X_test, device)[:, 0].numpy()
        found = detect(chan, y_hat, y_test.numpy())

        counts = score(found, labels[chan])
        totals = [a + b for a, b in zip(totals, counts)]
        print(f"  labelled: {labels[chan]}\n  detected: {found}")
        print("  TP {}  FP {}  FN {}".format(*counts))

    p, r, f = metrics(*totals)
    print(f"\nTOTAL: TP {totals[0]}  FP {totals[1]}  FN {totals[2]}")
    print(f"precision {p:.3f}  recall {r:.3f}  F0.5 {f:.3f}")


if __name__ == "__main__":
    main()
