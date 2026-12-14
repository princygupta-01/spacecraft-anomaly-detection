"""Step 2: average prediction errors over seeds 0, 1, 2. Safe to stop and restart.
Seed 0 is loaded from models/; seeds 1 and 2 are trained into models_seed1/ and models_seed2/."""
import argparse, ast, csv, os, random
import numpy as np
import torch
import paper

SEEDS = (0, 1, 2)
NAMES = ["seed0", "seed1", "seed2", "ensemble"]
OUT = "ensemble.csv"


def folder(seed):
    return "models" if seed == 0 else f"models_seed{seed}"


def get_model(chan, seed, train, device, epochs):
    path = os.path.join(folder(seed), f"{chan}.pt")
    if os.path.exists(path):
        model = paper.Forecaster(train.shape[1]).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        return model
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f" training seed {seed}")
    model = paper.train_model(*paper.windows(train), device, epochs)
    os.makedirs(folder(seed), exist_ok=True)
    torch.save(model.state_dict(), path + ".tmp")
    os.replace(path + ".tmp", path)  # never leaves a half-written model
    return model


def read_done():
    if not os.path.exists(OUT):
        return {}
    with open(OUT) as f:
        return {r["channel"]: r for r in csv.DictReader(f)}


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

    fields = ["channel"] + [f"{n}_{k}" for n in NAMES for k in ("tp", "fp", "fn")]
    for chan in labels:
        if chan in read_done():
            continue
        train = np.load(os.path.join(args.data, "train", f"{chan}.npy"))
        test = np.load(os.path.join(args.data, "test", f"{chan}.npy"))
        print(f"{chan}  ({len(read_done())}/{len(labels)} done)", flush=True)
        X_test, y_test = paper.windows(test)
        y = y_test.numpy()

        errors, row = [], {"channel": chan}
        for seed in SEEDS:
            model = get_model(chan, seed, train, device, args.epochs)
            y_hat = paper.predict(model, X_test, device)[:, 0].numpy()
            errors.append(np.abs(y_hat - y[:, 0]))
        # detect() takes predictions, so pass "truth + error" to feed it the averaged error
        candidates = [y[:, 0] + e for e in errors] + [y[:, 0] + np.mean(errors, axis=0)]
        for name, pred in zip(NAMES, candidates):
            counts = paper.score(paper.detect(chan, pred, y), labels[chan])
            row.update({f"{name}_{k}": v for k, v in zip(("tp", "fp", "fn"), counts)})

        new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as f:
            w = csv.DictWriter(f, fields)
            if new:
                w.writeheader()
            w.writerow(row)

    rows = read_done().values()
    print(f"\n{len(rows)} channels")
    for name in NAMES:
        tp, fp, fn = (sum(int(r[f"{name}_{k}"]) for r in rows) for k in ("tp", "fp", "fn"))
        p, r, f = paper.metrics(tp, fp, fn)
        print(f"{name:9s} TP {tp}  FP {fp}  FN {fn}  precision {p:.3f}  recall {r:.3f}  F0.5 {f:.3f}")


if __name__ == "__main__":
    main()
