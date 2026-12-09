"""Shared loading and statistics for the Phase II notebooks (pair: Ammar, Omer)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ACTIVITY = ROOT / "phase2" / "ai-gabriel-yoshi" / "results" / "layers_activity.csv"
PRED = ROOT / "phase1" / "gabriel-yoshi" / "results_card" / "predictions.csv"
SALIENCY = HERE / "results" / "saliency.npz"
FIG = ROOT / "figures" / "phase2_ammar_omer"

CORRUPTIONS = ["fog", "gaussian_noise", "contrast"]
SEVERITIES = [1, 2, 3, 4, 5]
COND = ["corruption", "severity"]
KEY = ["image_id", "corruption", "severity"]
COL = {"fog": "#4C78A8", "gaussian_noise": "#E45756", "contrast": "#54A24B"}
SINK_SHARE = 0.05
LAST_SPATIAL = "separable_12"
EARLY = ["conv_0", "conv_1", "conv_2", "conv_3"]
B = 1000


def predictions():
    p = pd.read_csv(PRED)
    p["disagree"] = p.keras_pred != p.akida_pred
    sinks = {}
    for (c, s), g in p.groupby(COND):
        share = g.keras_pred.value_counts(normalize=True)
        sinks[(c, s)] = set(share.index[share >= SINK_SHARE])
    p["cnn_sink"] = [k in sinks[(c, s)] for c, s, k in zip(p.corruption, p.severity, p.keras_pred)]
    p["snn_sink"] = [a in sinks[(c, s)] for c, s, a in zip(p.corruption, p.severity, p.akida_pred)]
    p["both_same_sink"] = p.cnn_sink & ~p.disagree
    return p, sinks


def activity():
    """Wide table: one row per image and condition, one column per layer (share of non-zero units).
    The classifier is dropped (potentials, not activations)."""
    a = pd.read_csv(ACTIVITY)
    a = a[a.layer_name != "classifier"]
    a["share"] = a.nonzero_count / a.total_units
    order = a.drop_duplicates("layer_index").sort_values("layer_index").layer_name.tolist()
    w = a.pivot_table(index=KEY, columns="layer_name", values="share").reset_index()
    w.columns.name = None
    return w[KEY + order], order


def boot_mean(x, b=B, seed=0):
    """Mean with a 95 % percentile bootstrap interval."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (b, len(x)))].mean(1)
    return x.mean(), *np.percentile(bs, [2.5, 97.5])


def auroc_ci(y, score, b=B, seed=0):
    y, score = np.asarray(y, bool), np.asarray(score, float)
    rng = np.random.default_rng(seed)
    a = roc_auc_score(y, score)
    boots = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].all() or (~y[i]).all():
            continue
        boots.append(roc_auc_score(y[i], score[i]))
    return a, *np.percentile(boots, [2.5, 97.5])
