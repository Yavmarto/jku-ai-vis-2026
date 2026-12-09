# %% [markdown]
# # 01 Layer-wise activity (technique 1)
#
# Claims A1–A4 in `claims.md` (written before this notebook was run). Share = non-zero units /
# all units of a layer, per image. Data: `phase2/ai-gabriel-yoshi/results/layers_activity.csv`
# (Akida simulator) joined with the Phase I card answers.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import (
    COL,
    COND,
    CORRUPTIONS,
    EARLY,
    FIG,
    KEY,
    LAST_SPATIAL,
    SEVERITIES,
    activity,
    auroc_ci,
    boot_mean,
    predictions,
)
from scipy.stats import mannwhitneyu

FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 160)
p, sinks = predictions()
w, LAYERS = activity()
d = w.merge(p, on=KEY, validate="1:1")
assert len(d) == 30000, len(d)
d["early"] = d[EARLY].mean(1)
print(len(d), "rows;", len(LAYERS), "layers:", ", ".join(LAYERS))

# %% [markdown]
# ## Overview: where does activity change?
# Top row: mean share per layer and severity. Bottom row: change relative to severity 1, so a
# layer that is always sparse is still readable. Blue = less active than at severity 1.

# %%
m = d.groupby(COND)[LAYERS].mean()
fig, ax = plt.subplots(2, 3, figsize=(14, 7.5), sharey=True)
for j, c in enumerate(CORRUPTIONS):
    t = m.loc[c].T                                    # layers x severities
    im0 = ax[0, j].imshow(t, aspect="auto", cmap="viridis", vmin=0, vmax=m.values.max())
    rel = (t.div(t[1], axis=0) - 1) * 100
    im1 = ax[1, j].imshow(rel, aspect="auto", cmap="RdBu_r", vmin=-50, vmax=50)
    for (i, k), v in np.ndenumerate(rel.values):
        if abs(v) >= 10:
            ax[1, j].text(k, i, f"{v:+.0f}", ha="center", va="center", fontsize=7)
    for r in (0, 1):
        ax[r, j].set_xticks(range(5), SEVERITIES)
        ax[r, j].set_yticks(range(len(LAYERS)), LAYERS, fontsize=8)
    ax[0, j].set_title(c)
    ax[1, j].set_xlabel("severity")
fig.colorbar(im0, ax=ax[0], label="mean share of active units", shrink=.8)
fig.colorbar(im1, ax=ax[1], label="% change vs severity 1", shrink=.8)
fig.suptitle("Layer activity by corruption and severity (Akida simulator, 2000 images per cell)")
fig.savefig(FIG / "a_layer_heatmap.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## A1: activity dies in `separable_12` under contrast and noise, much less under fog

# %%
def paired(col, c, s0=1, s1=5):
    a = d[(d.corruption == c) & (d.severity == s0)].set_index("image_id")[col]
    b = d[(d.corruption == c) & (d.severity == s1)].set_index("image_id")[col]
    diff = (b - a.reindex(b.index)).values
    mean, lo, hi = boot_mean(diff)
    return {"corruption": c, "sev1": a.mean(), "sev5": b.mean(), "diff": mean, "lo": lo, "hi": hi,
                "rel": b.mean() / a.mean() - 1}

a1 = pd.DataFrame([paired(LAST_SPATIAL, c) for c in CORRUPTIONS])
print(a1.round(4).to_string(index=False))
r = a1.set_index("corruption")
A1 = (r.loc["contrast", "hi"] < 0 and r.loc["gaussian_noise", "hi"] < 0
      and r.loc["fog", "rel"] > max(r.loc["contrast", "rel"], r.loc["gaussian_noise", "rel"]))
print("A1 supported:", A1)

# %% [markdown]
# ## A2: noise adds early activity, contrast removes it

# %%
a2 = pd.DataFrame([paired("early", c) for c in CORRUPTIONS])
print(a2.round(4).to_string(index=False))
r2 = a2.set_index("corruption")
A2 = r2.loc["gaussian_noise", "lo"] > 0 and r2.loc["contrast", "hi"] < 0
print("A2 supported:", A2)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for c in CORRUPTIONS:
    for k, col in enumerate(["early", LAST_SPATIAL]):
        t = d[d.corruption == c].groupby("severity")[col].mean()
        ax[k].plot(t.index, t.values, "o-", color=COL[c], label=c)
ax[0].set(title="Early layers (conv_0 to conv_3)", xlabel="severity", ylabel="mean share",
          xticks=SEVERITIES)
ax[1].set(title=f"{LAST_SPATIAL} (last 7x7 layer)", xlabel="severity", ylabel="mean share",
          xticks=SEVERITIES)
ax[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "a_early_vs_last.png", dpi=150)

# %% [markdown]
# ## A3: do disagreeing images have lower `separable_12` activity?
# AUROC of −share for "the two models disagree": above 0.5 means lower share marks disagreement.
# The figure shows this for every layer, so the answer is not tied to one layer.

# %%
rows = []
for (c, s), g in d.groupby(COND):
    for L in LAYERS:
        a, lo, hi = auroc_ci(g.disagree, -g[L], b=300 if L != LAST_SPATIAL else 1000)
        rows.append({"corruption": c, "severity": s, "layer": L, "auc": a, "lo": lo, "hi": hi})
a3 = pd.DataFrame(rows)
t = a3[a3.layer == LAST_SPATIAL]
print(t.round(3).to_string(index=False))
n_ok = int((t.lo > 0.5).sum())
A3 = n_ok >= 10
print(f"A3: interval above 0.5 in {n_ok} of 15 conditions -> supported: {A3}")
print(f"interval below 0.5 (higher share marks disagreement) in {int((t.hi < 0.5).sum())} of 15")

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
for j, c in enumerate(CORRUPTIONS):
    h = a3[a3.corruption == c].pivot(index="layer", columns="severity", values="auc").loc[LAYERS]
    im = ax[j].imshow(h, aspect="auto", cmap="RdBu_r", vmin=.35, vmax=.65)
    ax[j].set(title=c, xlabel="severity", xticks=range(5), xticklabels=SEVERITIES)
    ax[j].set_yticks(range(len(LAYERS)), LAYERS, fontsize=8)
fig.colorbar(im, ax=ax, label="AUROC of low activity for disagreement (0.5 = no signal)")
fig.suptitle("Is low activity a sign that the CNN and SNN will disagree?")
fig.savefig(FIG / "a_disagreement_auroc_by_layer.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## A4: noise 5 rebound and sinks
# Images on which both models give the same sink class vs all others, `separable_12` share.

# %%
rows = []
for c in CORRUPTIONS:
    g = d[(d.corruption == c) & (d.severity == 5)]
    x, y = g[g.both_same_sink][LAST_SPATIAL], g[~g.both_same_sink][LAST_SPATIAL]
    rows.append({"corruption": c, "n_sink": len(x), "sink_share": x.mean(), "other_share": y.mean(),
                     "p_less": mannwhitneyu(x, y, alternative="less").pvalue,
                     "p_greater": mannwhitneyu(x, y, alternative="greater").pvalue})
a4 = pd.DataFrame(rows)
print(a4.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
A4 = a4.set_index("corruption").loc["gaussian_noise", "p_less"] < 0.01
print("A4 supported:", A4)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for j, c in enumerate(CORRUPTIONS):
    g = d[d.corruption == c]
    grp = np.select([g.both_same_sink, g.disagree], ["both: same sink", "disagree"], "both: same, not sink")
    for k, lab in enumerate(["both: same sink", "both: same, not sink", "disagree"]):
        t = g[grp == lab].groupby("severity")[LAST_SPATIAL].mean()
        ax[j].plot(t.index, t.values, "o-", label=lab, color=["#B279A2", "#72B7B2", "#F58518"][k])
    ax[j].set(title=c, xlabel="severity", xticks=SEVERITIES)
ax[0].set_ylabel(f"mean share, {LAST_SPATIAL}")
ax[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "a_sink_activity.png", dpi=150)

# %%
verdict = pd.Series({"A1": A1, "A2": A2, "A3": A3, "A4": A4})
print(verdict.map({True: "supported", False: "not supported"}).to_string())
