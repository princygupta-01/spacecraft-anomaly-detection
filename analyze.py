"""Which anomalies are missed, and export results for the dashboard. No training."""
import ast, csv, json, os
import numpy as np
import pandas as pd
import torch
import paper
import tune  # makes the cut-off adjustable: paper.GATE

SETTINGS = {"paper": (0.13, 0.05), "tuned": (0.20, 0.03)}
FOLDERS = tune.FOLDERS


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = {}
    with open(os.path.join("data", "labeled_anomalies.csv")) as f:
        for row in csv.DictReader(f):
            item = info.setdefault(row["chan_id"], {"craft": row["spacecraft"], "labels": [], "kinds": []})
            item["labels"] += ast.literal_eval(row["anomaly_sequences"])
            item["kinds"] += [k.strip() for k in row["class"].strip("[]").split(",")]

    os.makedirs("dashboard_data", exist_ok=True)
    anomalies, alarms, export = [], [], {}
    for n, (chan, item) in enumerate(info.items(), 1):
        test = np.load(os.path.join("data", "test", f"{chan}.npy"))
        X, y = paper.windows(test)
        y = y.numpy()
        found = {name: [] for name in SETTINGS}  # one list of ranges per seed
        for seed, folder in enumerate(FOLDERS):
            model = paper.Forecaster(test.shape[1]).to(device)
            model.load_state_dict(torch.load(os.path.join(folder, f"{chan}.pt"), map_location=device))
            y_hat = paper.predict(model, X, device)[:, 0].numpy()
            for name, (p, gate) in SETTINGS.items():
                paper.P, paper.GATE = p, gate
                found[name].append(paper.detect(chan, y_hat, y))
            if seed == 0:
                span = int(paper.BATCH * paper.WINDOW * paper.SMOOTHING)
                err = pd.Series(np.abs(y_hat - y[:, 0])).ewm(span=span).mean().to_numpy()
                np.save(os.path.join("dashboard_data", f"{chan}.npy"),
                        np.concatenate([np.full(paper.L_S, np.nan), err]))

        export[chan] = {"spacecraft": item["craft"], "labels": item["labels"], "kinds": item["kinds"],
                        **{name: runs[0] for name, runs in found.items()}}
        for name, runs in found.items():
            for (a, b), kind in zip(item["labels"], item["kinds"]):
                hits = sum(any(s <= b and e >= a for s, e in run) for run in runs)
                anomalies.append([name, chan, item["craft"], kind, a, b, b - a + 1, hits])
            false = np.mean([paper.score(run, item["labels"])[1] for run in runs])
            alarms.append([name, chan, item["craft"], false])
        print(f"{n}/{len(info)} {chan}", flush=True)

    a = pd.DataFrame(anomalies, columns=["setting", "channel", "spacecraft", "kind", "start", "end",
                                          "length", "seeds_detected"])
    f = pd.DataFrame(alarms, columns=["setting", "channel", "spacecraft", "false_alarms"])
    a.to_csv("anomalies.csv", index=False)
    with open(os.path.join("dashboard_data", "detections.json"), "w") as out:
        json.dump(export, out)

    a["recall"] = a.seeds_detected / len(FOLDERS)
    for column in ("kind", "spacecraft"):
        print(f"\nRecall by {column} (mean of seeds), and number of anomalies")
        print(a.groupby(["setting", column])["recall"].agg(["mean", "size"]).round(3).to_string())
    print("\nAnomalies missed by all 3 seeds:")
    print(a[a.seeds_detected == 0].groupby(["setting", "kind"]).size().to_string())
    print("\nFalse alarms per run:")
    print(f.groupby(["setting", "spacecraft"]).false_alarms.sum().round(1).to_string())
    print("\nChannels with most false alarms (tuned):")
    print(f[f.setting == "tuned"].nlargest(5, "false_alarms")[["channel", "false_alarms"]].to_string(index=False))


if __name__ == "__main__":
    main()
