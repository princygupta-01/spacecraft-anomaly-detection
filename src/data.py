
from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = ROOT_DIR / "data" / "train"
TEST_DIR = ROOT_DIR / "data" / "test"
LABEL_PATH = ROOT_DIR / "data" / "labeled_anomalies.csv"


def load_channel(channel_id):
    """
    Load training data, testing data and anomaly labels
    for one spacecraft telemetry channel.
    """

    train_path = TRAIN_DIR / f"{channel_id}.npy"
    test_path = TEST_DIR / f"{channel_id}.npy"

    train_data = np.load(train_path)
    test_data = np.load(test_path)

    labels = pd.read_csv(LABEL_PATH)
    channel_labels = labels[labels["chan_id"] == channel_id]

    return train_data, test_data, channel_labels


if __name__ == "__main__":

    train, test, labels = load_channel("A-1")

    print("Channel: A-1")
    print("Training shape:", train.shape)
    print("Testing shape:", test.shape)
    print("Anomaly labels:")
    print(labels[["chan_id", "anomaly_sequences"]])
