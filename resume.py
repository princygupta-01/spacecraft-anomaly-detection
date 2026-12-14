"""Run all channels with paper.py, saving each result to results.csv. Safe to stop and restart."""
import argparse, ast, csv, os, random, re
import numpy as np
import torch
import paper

OUT = "results.csv"


def read_text(path):
    raw = open(path, "rb").read()
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    return raw.decode(enc, errors="ignore")


def from_log(path):
    """Finished channels in an earlier paper.py log: {channel: (tp, fp, fn)}."""
    found, chan = {}, None
    for line in read_text(path).splitlines():
        start = re.search(r"\b([A-Z]-\d+): train \(", line)
        counts = re.search(r"TP (\d+)\s+FP (\d+)\s+FN (\d+)", line)
        if start:
            chan = start.group(1)
        elif counts and chan:
            found[chan] = tuple(map(int, counts.groups()))
            chan = None
    return found


def save(chan, counts):
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["channel", "tp", "fp", "fn"])
        w.writerow([chan, *counts])


def done():
    if not os.path.exists(OUT):
        return {}
    with open(OUT) as f:
        return {r["channel"]: (int(r["tp"]), int(r["fp"]), int(r["fn"])) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="log of the interrupted seed-0 run")
    ap.add_argument("--data", default="data")
    ap.add_argument("--labels", default=os.path.join("data", "labeled_anomalies.csv"))
    ap.add_argument("--epochs", type=int, default=paper.EPOCHS)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    labels = {}
    with open(args.labels) as f:
        for row in csv.DictReader(f):
            labels.setdefault(row["chan_id"], []).extend(ast.literal_eval(row["anomaly_sequences"]))

    if args.log:
        old = from_log(args.log)
        for chan, counts in old.items():
            if chan not in done():
                save(chan, counts)
        print(f"recovered {len(old)} finished channels from the log")

    os.makedirs("models", exist_ok=True)
    for chan in labels:
        if chan in done():
            continue
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        train = np.load(os.path.join(args.data, "train", f"{chan}.npy"))
        test = np.load(os.path.join(args.data, "test", f"{chan}.npy"))
        print(f"{chan}: train {train.shape}, test {test.shape}  ({len(done())}/{len(labels)} done)")
        model = paper.train_model(*paper.windows(train), device, args.epochs)
        torch.save(model.state_dict(), os.path.join("models", f"{chan}.pt"))
        X_test, y_test = paper.windows(test)
        y_hat = paper.predict(model, X_test, device)[:, 0].numpy()
        counts = paper.score(paper.detect(chan, y_hat, y_test.numpy()), labels[chan])
        save(chan, counts)
        print("  TP {}  FP {}  FN {}".format(*counts))

    results = done()
    tp, fp, fn = (sum(c[i] for c in results.values()) for i in range(3))
    p, r, f = paper.metrics(tp, fp, fn)
    print(f"\n{len(results)} channels: TP {tp}  FP {fp}  FN {fn}")
    print(f"precision {p:.3f}  recall {r:.3f}  F0.5 {f:.3f}")


if __name__ == "__main__":
    main()
