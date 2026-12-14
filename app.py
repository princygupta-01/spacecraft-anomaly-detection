"""Streamlit dashboard for exploring NASA SMAP/MSL telemetry, labels, and LSTM detections."""
import json
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

DATA_DIR = "data"
DASH_DIR = "dashboard_data"
ANOMALIES_CSV = "anomalies.csv"

st.set_page_config(page_title="SMAP / MSL Telemetry Anomaly Explorer", layout="wide")


@st.cache_data
def load_metadata():
    with open(os.path.join(DASH_DIR, "detections.json")) as f:
        detections = json.load(f)
    anomalies = pd.read_csv(ANOMALIES_CSV) if os.path.exists(ANOMALIES_CSV) else pd.DataFrame()
    return detections, anomalies


@st.cache_data
def load_series(chan):
    test = np.load(os.path.join(DATA_DIR, "test", f"{chan}.npy"))[:, 0]
    err = np.load(os.path.join(DASH_DIR, f"{chan}.npy"))
    return test, err


def score_events(detected, labelled):
    hit, fp = set(), 0
    for s, e in detected:
        matches = [i for i, (a, b) in enumerate(labelled) if s <= b and e >= a]
        if matches:
            hit.add(matches[0])
        else:
            fp += 1
    return len(hit), fp, len(labelled) - len(hit)


def add_intervals(fig, intervals, color, label, row_count=2, y_label_pos=1.0):
    for i, (a, b) in enumerate(intervals):
        for r in range(1, row_count + 1):
            fig.add_vrect(
                x0=a,
                x1=b,
                fillcolor=color,
                opacity=0.22,
                line_width=1,
                line_color=color,
                row=r,
                col=1,
            )
        fig.add_annotation(
            x=(a + b) / 2,
            y=y_label_pos,
            yref="y domain",
            text=label if i == 0 else f"{label} #{i + 1}",
            showarrow=False,
            font=dict(size=11, color=color),
            bgcolor="rgba(255,255,255,0.75)",
            row=1,
            col=1,
        )


def build_figure(telemetry, err, info, show_labels, overlay):
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.6, 0.4],
        subplot_titles=("Telemetry (channel column 0)", "Smoothed Prediction Error (EWMA, seed 0)"),
    )
    t_idx = np.arange(len(telemetry))
    e_idx = np.arange(len(err))

    fig.add_trace(
        go.Scatter(x=t_idx, y=telemetry, mode="lines", name="Telemetry", line=dict(color="#1f77b4", width=1.2)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=e_idx, y=err, mode="lines", name="Smoothed Error", line=dict(color="#ff7f0e", width=1.4)),
        row=2,
        col=1,
    )

    if show_labels:
        for i, ((a, b), kind) in enumerate(zip(info["labels"], info["kinds"])):
            add_intervals(fig, [(a, b)], "#d62728", f"Label ({kind})", y_label_pos=0.97)

    if overlay in ("Both", "Paper (p=0.13, cut-off=0.05)"):
        add_intervals(fig, info.get("paper", []), "#2ca02c", "Paper", y_label_pos=0.86)
    if overlay in ("Both", "Tuned (p=0.20, cut-off=0.03)"):
        add_intervals(fig, info.get("tuned", []), "#9467bd", "Tuned", y_label_pos=0.75)

    fig.update_layout(
        height=640,
        margin=dict(l=40, r=20, t=50, b=80),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5),
    )
    fig.update_xaxes(title_text="Test time step", row=2, col=1)
    fig.update_yaxes(title_text="Value", row=1, col=1)
    fig.update_yaxes(title_text="|y - y_hat| EWMA", row=2, col=1)
    return fig


def main():
    st.title("NASA SMAP / MSL Telemetry Anomaly Explorer")
    detections, anomalies = load_metadata()

    with st.sidebar:
        st.header("Channel Selection")
        spacecraft = st.selectbox("Spacecraft", ["All", "SMAP", "MSL"])
        chans = [
            c for c, v in detections.items()
            if spacecraft == "All" or v["spacecraft"] == spacecraft
        ]
        default_idx = chans.index("A-1") if "A-1" in chans else 0
        chan = st.selectbox("Channel", chans, index=default_idx)

        st.header("Overlays (seed 0)")
        show_labels = st.checkbox("Show labelled anomalies", value=True)
        overlay = st.radio(
            "Detected intervals",
            ["Both", "Paper (p=0.13, cut-off=0.05)", "Tuned (p=0.20, cut-off=0.03)", "None"],
        )

    info = detections[chan]
    telemetry, err = load_series(chan)
    labels = [tuple(x) for x in info["labels"]]
    p_tp, p_fp, p_fn = score_events(info.get("paper", []), labels)
    t_tp, t_fp, t_fn = score_events(info.get("tuned", []), labels)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Channel", f"{chan} ({info['spacecraft']})")
    c2.metric("Test Steps / Labels", f"{len(telemetry):,} / {len(labels)}")
    c3.metric("Paper (seed 0)", f"TP {p_tp} · FP {p_fp} · FN {p_fn}")
    c4.metric("Tuned (seed 0)", f"TP {t_tp} · FP {t_fp} · FN {t_fn}")

    st.plotly_chart(build_figure(telemetry, err, info, show_labels, overlay), width="stretch")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader(f"Anomalies in {chan} (3-seed summary)")
        if not anomalies.empty:
            sub = anomalies[anomalies["channel"] == chan][
                ["setting", "kind", "start", "end", "length", "seeds_detected"]
            ]
            st.dataframe(sub, width="stretch", hide_index=True)

    with col_right:
        st.subheader("Seed 0 Detected Ranges")
        rows = []
        for name in ("paper", "tuned"):
            for s, e in info.get(name, []):
                rows.append({"setting": name, "start": s, "end": e, "length": e - s + 1})
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.info("No detections on seed 0 for this channel.")

    if not anomalies.empty:
        with st.expander("Dataset-wide Anomaly Recall (all 81 channels, 3 seeds)"):
            summary = (
                anomalies.assign(recall=anomalies["seeds_detected"] / 3.0)
                .groupby(["setting", "spacecraft", "kind"], as_index=False)
                .agg(anomalies=("recall", "size"), mean_recall=("recall", "mean"))
            )
            summary["mean_recall"] = summary["mean_recall"].round(3)
            st.dataframe(summary, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
