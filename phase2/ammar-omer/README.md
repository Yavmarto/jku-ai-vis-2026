# Phase II – pair Ammar, Omer

Question (Phase I): why do the quantized Keras AkidaNet (CNN) and its Akida conversion (SNN) give
different answers on 21–37 % of ImageNet-C images, at almost the same accuracy?

Techniques: (1) layer-wise activity, the shared Phase II technique; (2) occlusion saliency on
both models, with Grad-CAM on the CNN as a check. The other pair's second technique is kNN, so
ours is different. 

| File | What |
|---|---|
| `claims.md` | Claims A1–A4, S1–S3, X1–X2 with decision rules, written before any plot; verdicts |
| `01_layer_activity.ipynb` / `.py` | Technique 1 (A1–A4). Runs anywhere; data already in the repo |
| `export_saliency.py` | Technique 2 export. **Card machine only** (ImageNet-C subset, pretrained Keras download) |
| `02_saliency.ipynb` / `.py` | Technique 2 and the combination (S1–S3, X1, X2). Needs `results/saliency.npz` |
| `common.py` | Loading, sink definition, bootstrap helpers |
| `findings/01.md` | Findings of technique 1 |
| `findings/02.md` | Findings of technique 2 and the combination (X1, X2) |
| `process-log.md` | Steps, time spent, dead ends |

Figures: `../../figures/phase2_ammar_omer/`. The `.py` files are the source (jupytext percent
format). After editing one, rebuild with `jupytext --to ipynb <file>.py` and re-execute.

## Data

- Activity: `phase2/ai-gabriel-yoshi/results/layers_activity.csv` (the other pair's simulator export, not copied).
- Answers: `phase1/gabriel-yoshi/results_card/predictions.csv`.
- Saliency: `results/saliency.npz` (written by `export_saliency.py`): 200 images (seed 0) x 15
  conditions; `occ` (n, model[CNN, SNN], target[label, CNN answer, SNN answer], 7, 7) and `gcam`
  (n, target, 7, 7), plus both answers and top-1 − top-2 score margins.

## Run

```bash
# technique 1 (anywhere, Phase I env or pip install pandas scipy scikit-learn matplotlib)
cd phase2/ammar-omer
jupyter nbconvert --to notebook --execute --inplace 01_layer_activity.ipynb

# technique 2 (card machine, Phase I env, TF_USE_LEGACY_KERAS=1, akida 2.19.3)
python phase2/ammar-omer/export_saliency.py --check   # 4 images, 2 conditions: answers must equal Phase I
python phase2/ammar-omer/export_saliency.py           # ~10 min per condition on the simulator here; faster on the card
# or in parallel / resumable: one part file per condition, then join
python phase2/ammar-omer/export_saliency.py --cond fog:1 fog:2 ...   # skips parts already written
python phase2/ammar-omer/export_saliency.py --merge
cd phase2/ammar-omer
jupyter nbconvert --to notebook --execute --inplace 02_saliency.ipynb
```

`--check` stops if either model's answer differs from `predictions.csv` (e.g. wrong JPEG decoder),
or if Grad-CAM is empty (gradients not reaching `separable_13`). `--n 100` halves the run time.

## Status (7.12)

- Technique 1: done. A1 supported (die-off in `separable_12`: contrast −44 %, noise −35 %, fog −6 %);
  A2–A4 not supported. Activity follows the corruption and the collapse onto sinks, **not** the
  disagreement (`findings/01.md`).
- Technique 2: run 7.12 (200 images x 15 conditions, simulator). S2 supported (evidence drifts,
  contrast most); S1 nearly (same regions even when the models disagree); S3 reversed (sink maps are
  focused); X1 only under noise (`findings/02.md`).
- Together: corruption changes both models the same way; disagreement shows in neither activity nor
  saliency, so it sits in the near-tie decision (fits the other pair's C1).
