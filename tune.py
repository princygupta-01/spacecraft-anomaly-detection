"""Tune p and the 0.05 cut-off on one half of the channels, score on the other half, then swap.
No training: reuses the saved forecasters of seeds 0-2. Safe to stop and restart."""
import argparse, ast, csv, inspect, os
import numpy as np
import torch
import paper

# fixed before seeing any result
P_VALUES = [0.07, 0.10, 0.13, 0.16, 0.20]
GATES = [0.05, 0.03, 0.007, 0.0]
DEFAULT = (0.13, 0.05)
FOLDERS = ["models", "models_seed1", "models_seed2"]
OUT = "tune.csv"

# paper.detect with the fixed 0.05 cut-off turned into a variable
source = inspect.getsource(paper.detect)
assert "not win.max() > 0.05:" in source
exec(source.replace("not win.max() > 0.05:", "not win.max() > GATE:"), paper.__dict__)


def read_rows():
    if not os.path.exists(OUT):
        return []
    with open(OUT) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--labels", default=os.path.join("data", "labeled_anomalies.csv"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    labels, craft = {}, {}
    with open(args.labels) as f:
        for row in csv.DictReader(f):
            labels.setdefault(row["chan_id"], []).extend(ast.literal_eval(row["anomaly_sequences"]))
            craft[row["chan_id"]] = row["spacecraft"]

    # alternate channels within each spacecraft, so both halves get SMAP and MSL
    half = {}
    for name in sorted(set(craft.values())):
        for i, chan in enumerate(sorted(c for c in craft if craft[c] == name)):
            half[chan] = "AB"[i % 2]

    finished = {r["channel"] for r in read_rows()}
    for n, chan in enumerate(labels, 1):
        if chan in finished:
            continue
        test = np.load(os.path.join(args.data, "test", f"{chan}.npy"))
        X, y = paper.windows(test)
        y = y.numpy()
        rows = []
        for seed, folder in enumerate(FOLDERS):
            model = paper.Forecaster(test.shape[1]).to(device)
            model.load_state_dict(torch.load(os.path.join(folder, f"{chan}.pt"), map_location=device))
            y_hat = paper.predict(model, X, device)[:, 0].numpy()
            for p in P_VALUES:
                for gate in GATES:
                    paper.P, paper.GATE = p, gate
                    counts = paper.score(paper.detect(chan, y_hat, y), labels[chan])
                    rows.append([chan, seed, p, gate, *counts])
        new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as f:  # one write per channel
            w = csv.writer(f)
            if new:
                w.writerow(["channel", "seed", "p", "gate", "tp", "fp", "fn"])
            w.writerows(rows)
        print(f"{n}/{len(labels)} {chan}", flush=True)

    table = {}
    for r in read_rows():
        key = (r["channel"], int(r["seed"]), float(r["p"]), float(r["gate"]))
        table[key] = np.array([int(r["tp"]), int(r["fp"]), int(r["fn"])])

    def evaluate(choice):
        """choice maps channel -> (p, gate). Returns mean precision, recall, F0.5 over seeds."""
        return np.mean([paper.metrics(*sum(table[(c, s, *s_)] for c, s_ in choice.items()))
                        for s in range(len(FOLDERS))], axis=0)

    held_out = {}
    for tune_on, test_on in (("A", "B"), ("B", "A")):
        tuning = [c for c in labels if half[c] == tune_on]
        testing = [c for c in labels if half[c] == test_on]
        settings = [(p, g) for p in P_VALUES for g in GATES]
        # ties go to the paper's setting
        best = max(settings, key=lambda s: (round(evaluate({c: s for c in tuning})[2], 6), s == DEFAULT))
        held_out.update({c: best for c in testing})
        print(f"\nchosen on half {tune_on}: p={best[0]}, cut-off={best[1]}")
        for name, s in (("paper setting", DEFAULT), ("chosen setting", best)):
            p, r, f = evaluate({c: s for c in testing})
            print(f"  half {test_on}, {name:15s} precision {p:.3f}  recall {r:.3f}  F0.5 {f:.3f}")

    print("\nALL channels, mean of 3 seeds (each half scored with settings chosen on the other)")
    for name, choice in (("paper setting", {c: DEFAULT for c in labels}), ("tuned", held_out)):
        p, r, f = evaluate(choice)
        print(f"  {name:15s} precision {p:.3f}  recall {r:.3f}  F0.5 {f:.3f}")


if __name__ == "__main__":
    main()
