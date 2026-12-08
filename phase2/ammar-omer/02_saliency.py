# %% [markdown]
# # 02 Occlusion saliency (technique 2) and the combination with layer activity
#
# Claims S1–S3 and X1–X2 in `claims.md`. Data: `results/saliency.npz` from
# `export_saliency.py` (card machine): 200 images x 15 conditions, occlusion maps (7x7) on both
# models and Grad-CAM on the CNN, each for three target classes (true label, CNN answer, SNN
# answer). Model index: 0 = CNN (quantized Keras), 1 = SNN (Akida). Target index: 0 = label,
# 1 = CNN answer, 2 = SNN answer.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import (
    COL,
    CORRUPTIONS,
    FIG,
    KEY,
    LAST_SPATIAL,
    ROOT,
    SALIENCY,
    SEVERITIES,
    activity,
    boot_mean,
    predictions,
)
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 160)
z = np.load(SALIENCY)
OCC, GCAM = z["occ"], z["gcam"]                     # (n, 2, 3, 7, 7), (n, 3, 7, 7)
s = pd.DataFrame({k: z[k] for k in ["image_id", "corruption", "severity", "label", "keras_pred",
                                    "keras_pred_phase1", "akida_pred", "keras_margin", "akida_margin"]})
s["row"] = np.arange(len(s))
p, sinks = predictions()
w, LAYERS = activity()
s = s.merge(p[KEY + ["disagree", "cnn_sink", "snn_sink"]], on=KEY, validate="1:1")
s = s.merge(w[KEY + [LAST_SPATIAL]], on=KEY, validate="1:1").sort_values("row").reset_index(drop=True)
# The Keras model is float: on a near-tie its answer can flip between machines or batches. Such
# rows are dropped, because their "CNN answer" maps are for a class Phase I did not report.
flip = s.keras_pred != s.keras_pred_phase1
print(f"CNN answer differs from Phase I on {flip.sum()} of {len(s)} rows; median CNN top-1 margin "
      f"there {s[flip].keras_margin.median():.3f} vs {s[~flip].keras_margin.median():.3f} elsewhere")
OCC, GCAM = OCC[~flip.values], GCAM[~flip.values]
s = s[~flip].reset_index(drop=True)
s["row"] = np.arange(len(s))
assert (s.disagree == (s.keras_pred != s.akida_pred)).all()
print(f"{len(s)} rows, {s.image_id.nunique()} images, {s.groupby(['corruption', 'severity']).ngroups} conditions")
print("disagreeing share per condition:", s.groupby(["corruption", "severity"]).disagree.mean().round(2).to_dict())


def rho(a, b):
    """Spearman over the 49 cells, row by row. NaN if a map is constant."""
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        if np.ptp(a[i]) > 0 and np.ptp(b[i]) > 0:
            out[i] = spearmanr(a[i], b[i]).statistic
    return out


def focus(m, k=5):
    """Share of the positive score drop in the k strongest cells (uniform map: k/49)."""
    m = np.clip(m.reshape(len(m), -1), 0, None)
    tot = m.sum(1)
    top = np.sort(m, 1)[:, -k:].sum(1)
    return np.where(tot > 0, top / np.where(tot > 0, tot, 1), np.nan)


# per-row metrics
s["sim_cnnans"] = rho(OCC[:, 0, 1], OCC[:, 1, 1])     # CNN vs SNN map, both for the CNN's answer
s["sim_snnans"] = rho(OCC[:, 0, 2], OCC[:, 1, 2])     # ... for the SNN's answer
s["focus_cnn"] = focus(OCC[:, 0, 1])                  # CNN map for its own answer
s["focus_snn"] = focus(OCC[:, 1, 2])                  # SNN map for its own answer
s["gcam_vs_occ"] = rho(GCAM[:, 1], OCC[:, 0, 1])      # validity: two CNN methods, CNN answer
ref = s[s.severity == 1].set_index(["image_id", "corruption"]).row
r1 = ref.reindex(pd.MultiIndex.from_frame(s[["image_id", "corruption"]])).values
has1 = ~np.isnan(r1)                                   # severity-1 row may have been dropped
r1 = np.where(has1, r1, 0).astype(int)
for m, name in ((0, "cnn"), (1, "snn")):
    st = rho(OCC[:, m, 0], OCC[r1, m, 0])               # label map vs same image at severity 1
    s[f"stab_{name}"] = np.where(has1, st, np.nan)
s.loc[s.severity == 1, ["stab_cnn", "stab_snn"]] = np.nan

# %% [markdown]
# ## Validity: does Grad-CAM agree with occlusion on the CNN?
# Rule fixed in `claims.md`: if the median Spearman is below 0.3, we report occlusion only.

# %%
v = s.groupby(["corruption", "severity"]).gcam_vs_occ.median().unstack()
print(v.round(2).to_string())
GC_OK = s.gcam_vs_occ.median() >= 0.3
print(f"overall median {s.gcam_vs_occ.median():.2f} -> Grad-CAM used as a check: {GC_OK}")

# %% [markdown]
# ## Example maps
# Rows: one agreeing and one disagreeing image, at severity 1 and 5 of each corruption. Maps are
# for the **CNN's answer** on both models, so a difference is a difference in where the evidence is,
# not in which class is explained. Needs the ImageNet-C subset (card machine); skipped otherwise.

# %%
C_DIR = ROOT / "data" / "imagenet_subset" / "imagenet-c"
if C_DIR.is_dir():
    import tensorflow as tf
    cases = []
    for c in CORRUPTIONS:
        for sev in (1, 5):
            g = s[(s.corruption == c) & (s.severity == sev)]
            for dis in (False, True):
                h = g[g.disagree == dis]
                if len(h):
                    cases.append(h.sample(1, random_state=0).iloc[0])
    fig, ax = plt.subplots(len(cases), 3, figsize=(7, 2.3 * len(cases)))
    for i, r in enumerate(cases):
        img = tf.io.decode_jpeg(tf.io.read_file(str(C_DIR / r.corruption / str(r.severity) / r.image_id))).numpy()
        ax[i, 0].imshow(img)
        ax[i, 0].set_title(f"{r.corruption} {r.severity}, {'disagree' if r.disagree else 'agree'}\n"
                           f"CNN {r.keras_pred}, SNN {r.akida_pred}, label {r.label}", fontsize=7)
        for k, (m, name) in enumerate(((0, "CNN"), (1, "SNN"))):
            ax[i, k + 1].imshow(img, alpha=.35)
            mp = np.clip(OCC[r.row, m, 1], 0, None)
            ax[i, k + 1].imshow(mp, cmap="inferno", alpha=.65, extent=(0, 224, 224, 0),
                                interpolation="bilinear")
            ax[i, k + 1].set_title(f"{name} occlusion, CNN answer", fontsize=7)
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "s_examples.png", dpi=150)
else:
    print("ImageNet-C subset not found, example figure skipped")

# %% [markdown]
# ## S1: do the two models look at the same places, even when they disagree?

# %%
rows = []
for c in CORRUPTIONS:
    g = s[s.corruption == c]
    a, dz = g[~g.disagree].sim_cnnans.dropna(), g[g.disagree].sim_cnnans.dropna()
    rows.append({"corruption": c, "n_agree": len(a), "n_dis": len(dz), "med_agree": a.median(),
                     "med_dis": dz.median(), "gap": a.median() - dz.median(),
                     "p": mannwhitneyu(a, dz, alternative="greater").pvalue})
s1 = pd.DataFrame(rows)
print(s1.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
S1 = bool((s1.med_dis >= 0.7).all() and (s1.gap < 0.10).all())
print("S1 supported:", S1)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for j, c in enumerate(CORRUPTIONS):
    g = s[s.corruption == c]
    data, pos = [], []
    for k, sev in enumerate(SEVERITIES):
        for dd, off in ((False, -.18), (True, .18)):
            data.append(g[(g.severity == sev) & (g.disagree == dd)].sim_cnnans.dropna())
            pos.append(k + 1 + off)
    bp = ax[j].boxplot(data, positions=pos, widths=.3, patch_artist=True, showfliers=False)
    for b, colr in zip(bp["boxes"], ["#72B7B2", "#F58518"] * 5):
        b.set_facecolor(colr)
    ax[j].set(title=c, xlabel="severity", xticks=range(1, 6), xticklabels=SEVERITIES)
ax[0].set_ylabel("Spearman, CNN map vs SNN map\n(both for the CNN's answer)")
ax[0].legend(bp["boxes"][:2], ["agree", "disagree"], frameon=False)
fig.tight_layout()
fig.savefig(FIG / "s1_map_similarity.png", dpi=150)

# %% [markdown]
# ## S2: does the evidence drift away from its severity-1 place?

# %%
rows = []
for c in CORRUPTIONS:
    for m in ("cnn", "snn"):
        g = s[s.corruption == c].pivot(index="image_id", columns="severity", values=f"stab_{m}")
        diff = (g[5] - g[2]).dropna()
        mean, lo, hi = boot_mean(diff)
        rows.append({"corruption": c, "model": m, "sev2": g[2].mean(), "sev5": g[5].mean(), "diff": mean, "lo": lo, "hi": hi})
s2 = pd.DataFrame(rows)
print(s2.round(3).to_string(index=False))
ok_drop = (s2.hi < 0).all()
fog_least = all(s2[(s2.model == m)].set_index("corruption")["diff"].idxmax() == "fog" for m in ("cnn", "snn"))
S2 = bool(ok_drop and fog_least)
print(f"all drops below 0: {ok_drop}; fog smallest drop for both models: {fog_least} -> S2 supported: {S2}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for k, m in enumerate(("cnn", "snn")):
    for c in CORRUPTIONS:
        t = s[s.corruption == c].groupby("severity")[f"stab_{m}"].mean()
        ax[k].plot(t.index, t.values, "o-", color=COL[c], label=c)
    ax[k].set(title=f"{m.upper()}: label-class map vs its severity-1 map", xlabel="severity",
              xticks=SEVERITIES[1:])
ax[0].set_ylabel("mean Spearman (stability)")
ax[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "s2_stability.png", dpi=150)

# %% [markdown]
# ## S3: are sink answers texture answers (spread-out maps)?

# %%
rows = []
for c in ("gaussian_noise", "contrast", "fog"):
    g = s[(s.corruption == c) & (s.severity == 5)]
    for m, sink in (("cnn", "cnn_sink"), ("snn", "snn_sink")):
        a, b = g[g[sink]][f"focus_{m}"].dropna(), g[~g[sink]][f"focus_{m}"].dropna()
        pv = mannwhitneyu(a, b, alternative="less").pvalue if len(a) and len(b) else np.nan
        rows.append({"corruption": c, "model": m, "n_sink": len(a), "focus_sink": a.median(),
                         "focus_other": b.median(), "p": pv})
s3 = pd.DataFrame(rows)
print(s3.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
S3 = bool((s3[s3.corruption != "fog"].p < 0.01).all())
print("S3 supported (noise 5 and contrast 5, both models):", S3)

# %% [markdown]
# ## X1: where activity collapsed, did the evidence also leave its place?
# Quarters of `separable_12` share within each condition; severities 3–5 pooled per corruption.

# %%
s["q12"] = s.groupby(["corruption", "severity"])[LAST_SPATIAL].transform(
    lambda x: pd.qcut(x.rank(method="first"), 4, labels=False))
rows = []
for c in CORRUPTIONS:
    g = s[(s.corruption == c) & (s.severity >= 3)]
    for m in ("cnn", "snn"):
        lo_, hi_ = g[g.q12 == 0][f"stab_{m}"].dropna(), g[g.q12 == 3][f"stab_{m}"].dropna()
        rows.append({"corruption": c, "model": m, "stab_lowact": lo_.mean(), "stab_highact": hi_.mean(),
                         "p": mannwhitneyu(lo_, hi_, alternative="less").pvalue})
x1 = pd.DataFrame(rows)
print(x1.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
X1 = bool(all((x1[x1.model == m].p < 0.01).sum() >= 2 for m in ("cnn", "snn")))
print("X1 supported:", X1)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for k, m in enumerate(("cnn", "snn")):
    for c in CORRUPTIONS:
        t = s[(s.corruption == c) & (s.severity >= 3)].groupby("q12")[f"stab_{m}"].mean()
        ax[k].plot(t.index + 1, t.values, "o-", color=COL[c], label=c)
    ax[k].set(title=f"{m.upper()} map stability, severities 3-5", xticks=[1, 2, 3, 4],
              xlabel=f"quarter of {LAST_SPATIAL} activity (1 = least active)")
ax[0].set_ylabel("mean Spearman vs severity-1 map")
ax[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "x1_activity_vs_stability.png", dpi=150)

# %% [markdown]
# ## X2 (exploratory): do activity and map similarity carry different information about disagreement?
# Cross-validated AUROC of a logistic model, 5 folds grouped by image (the same image appears at
# all five severities, so it must not sit in both the training and the test fold).

# %%
rows = []
for c in CORRUPTIONS:
    g = s[s.corruption == c].dropna(subset=["sim_cnnans"])
    y = g.disagree.values
    res = {"corruption": c}
    for name, cols in (("similarity", ["sim_cnnans"]), ("activity", [LAST_SPATIAL]),
                       ("both", ["sim_cnnans", LAST_SPATIAL])):
        X = g[cols].values
        pr = cross_val_predict(LogisticRegression(), X, y, groups=g.image_id, cv=GroupKFold(5),
                               method="predict_proba")[:, 1]
        res[name] = roc_auc_score(y, pr)
    rows.append(res)
x2 = pd.DataFrame(rows)
print(x2.round(3).to_string(index=False))

# %%
verdict = pd.Series({"S1": S1, "S2": S2, "S3": S3, "X1": X1})
print(verdict.map({True: "supported", False: "not supported"}).to_string())
