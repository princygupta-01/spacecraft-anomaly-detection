"""LSTM autoencoder, seeds 0-2. Only the model differs from the paper pipeline:
same time steps, same dynamic threshold, same scoring. Safe to stop and restart."""
import argparse, ast, copy, csv, os, random
import numpy as np
import torch
from torch import nn
import paper

W, HIDDEN, LATENT = 100, 64, 16   # fixed before seeing any result
SEEDS = (0, 1, 2)
OUT = "autoencoder.csv"


class AutoEncoder(nn.Module):
    """Squeeze a window into LATENT numbers, then rebuild its telemetry from them."""
    def __init__(self, n_in):
        super().__init__()
        self.enc = nn.LSTM(n_in, HIDDEN, batch_first=True)
        self.to_z = nn.Linear(HIDDEN, LATENT)
        self.dec = nn.LSTM(LATENT, HIDDEN, batch_first=True)
        self.out = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        z = self.to_z(h[-1]).unsqueeze(1).repeat(1, x.shape[1], 1)
        y, _ = self.dec(z)
        return self.out(y).squeeze(-1)


def make_windows(arr):
    w = np.stack([arr[i:i + W] for i in range(len(arr) - W + 1)])
    return torch.tensor(w, dtype=torch.float32)


def run_model(model, X, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b.to(device)).cpu() for b in X.split(512)])


def train_ae(X, device, epochs):
    X = X[torch.randperm(len(X))]
    cut = int(len(X) * (1 - paper.VAL_SPLIT))
    model = AutoEncoder(X.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    low, best, wait, state = float("inf"), float("inf"), 0, None
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(cut).split(paper.BATCH_TRAIN):
            x = X[idx].to(device)
            opt.zero_grad()
            loss_fn(model(x), x[:, :, 0]).backward()
            opt.step()
        val = loss_fn(run_model(model, X[cut:], device), X[cut:, :, 0]).item()
        if val < low:
            low, state = val, copy.deepcopy(model.state_dict())
        if val < best - paper.MIN_DELTA:
            best, wait = val, 0
        else:
            wait += 1
            if wait >= paper.PATIENCE:
                break
    model.load_state_dict(state)
    return model


def reconstruct(model, test, device):
    """Average the rebuilt value of each time step over all windows that contain it."""
    rec = run_model(model, make_windows(test), device).numpy()
    total, count = np.zeros(len(test)), np.zeros(len(test))
    for i, r in enumerate(rec):
        total[i:i + W] += r
        count[i:i + W] += 1
    return total / count


def done():
    if not os.path.exists(OUT):
        return []
    with open(OUT) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--labels", default=os.path.join("data", "labeled_anomalies.csv"))
    ap.add_argument("--epochs", type=int, default=paper.EPOCHS)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    labels = {}
    with open(args.labels) as f:
        for row in csv.DictReader(f):
            labels.setdefault(row["chan_id"], []).extend(ast.literal_eval(row["anomaly_sequences"]))

    for seed in SEEDS:
        for n, chan in enumerate(labels, 1):
            if any(r["channel"] == chan and r["seed"] == str(seed) for r in done()):
                continue
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            train = np.load(os.path.join(args.data, "train", f"{chan}.npy"))
            test = np.load(os.path.join(args.data, "test", f"{chan}.npy"))
            model = train_ae(make_windows(train), device, args.epochs)
            y = paper.windows(test)[1].numpy()  # identical targets to the paper pipeline
            y_hat = reconstruct(model, test, device)[paper.L_S:paper.L_S + len(y)]
            counts = paper.score(paper.detect(chan, y_hat, y), labels[chan])
            new = not os.path.exists(OUT)
            with open(OUT, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["seed", "channel", "tp", "fp", "fn"])
                w.writerow([seed, chan, *counts])
            print(f"seed {seed}  {n}/{len(labels)} {chan}  TP FP FN {counts}", flush=True)

    scores = []
    print()
    for seed in SEEDS:
        rows = [r for r in done() if r["seed"] == str(seed)]
        tp, fp, fn = (sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn"))
        p, r, f = paper.metrics(tp, fp, fn)
        scores.append(f)
        print(f"seed{seed}  TP {tp}  FP {fp}  FN {fn}  precision {p:.3f}  recall {r:.3f}  F0.5 {f:.3f}")
    print(f"average F0.5 {np.mean(scores):.3f}")


if __name__ == "__main__":
    main()
