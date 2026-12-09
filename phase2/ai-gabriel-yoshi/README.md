# Phase II – AI-aided pair (Yoshi, Gabriel)

The pairs switched roles after the midpoint: this pair was human-only in Phase I and is
AI-aided in Phase II. Tool use is logged in `../../ai4vis/ai-interaction-record.md` (Phase II
rows).

Question: *why* do the quantized Keras AkidaNet (CNN) and its Akida conversion (SNN) give
different answers on 21–37 % of ImageNet-C images, at almost the same accuracy (Phase I)?

| File | What |
|---|---|
| `claims.md` | Testable claims C1–C3 and L1 with decision rules, written before the full run; verdicts |
| `01_knn_embedding.ipynb` | Technique: kNN in embedding space, combined with CNN confidence. Embedding sanity check, collapse and sinks (C2), near-ties (C1), confidence vs neighbourhood (C3), UMAP maps |
| `02_layer_activity.ipynb` | Technique: layer-wise sparsity (L1). Heatmaps layer x severity, last-layer tests, activity vs disagreement per layer, combined with notebook 01. Data: `results/layers_activity.csv` (simulator export, 4.12) |
| `findings/01.md`, `findings/02.md` | Findings of notebooks 01 and 02, also pasted into their last cells |
| `verify_numbers.py` | Recomputes the headline numbers by a separate path (numpy brute-force kNN, rank AUROC) |
| `aiv2/knn.py`, `aiv2/stats.py` | Neighbour features per condition; bootstrap AUROC intervals |
| `export_layer_activity.py` | Per-image layer export (needs akida, Linux); run 4.12, fixes in the AI record |
| `match_embedding.py`, `results/embedding_sample.npz` | Identifies the embedding's model and layer (needs akida; run 5.12) |
| `build_notebooks.py` | Generates both notebooks (rebuilding clears outputs, so re-execute after). Edit this file, not the `.ipynb` |

Figures: `../../figures/phase2_ai/` (PNG, `umap_interactive.html` with hover, and
`linked_view.html`: brush a region of the map, linked panels compare it with the whole condition).

## Run (from this folder)

```bash
pip install -r requirements.txt
python build_notebooks.py
jupyter nbconvert --to notebook --execute --inplace 01_knn_embedding.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_layer_activity.ipynb
python verify_numbers.py
```

## Status (4.12)

- kNN technique: done, C1 supported, C2 and C3 partly supported (`findings/01.md`).
- Layer-wise sparsity (4.12): L1 not supported, the effect is reversed (`findings/02.md`).
- Embedding source (5.12): quantized Keras AkidaNet, `separable_13/global_avg` before the ReLU (`match_embedding.py`, `aiv2/knn.py` docstring).
