# Phase I – human-only pair (Gabriel, Yoshi)

Black-box views of the quantized Keras AkidaNet vs its Akida conversion on the AKD1000, without
generative AI (light code completion and documentation lookup only, noted in `process-log.md`).

| File | What |
|---|---|
| `hypotheses.md` | H1–H4 with decision rules, and the verdicts table |
| `view_hypotheses.ipynb` | H1 (dogs vs devices) and H2 (noise vs fog/contrast on animals) with bootstrap intervals, top-two score gaps, card energy |
| `view_confusion.ipynb` | Keras vs Akida deviation matrix and the H4 drill-down |
| `view_projections.ipynb` | UMAP and the H3 drill-down (see the caveats in `hypotheses.md`) |
| `view_embeddings.ipynb` | Embedding extraction for the UMAP (float model) |
| `akidanet-imagenetc.ipynb` | Evaluation on the card or the simulator. Executed copies: `-card-executed`, `-sim-executed` |
| `export_h1_scores.py` | Keras top-two scores for H1 (`results_card/keras_top2_h1.csv`) |
| `build_superclasses.py`, `imagenet_superclasses.csv` | The 16 superclasses used in H1/H2 |
| `results_card/`, `results_sim/` | Shared results that both pairs read |
| `team-plan.md`, `process-log.md` | Plan, and steps with time spent and dead ends |

The views run from the CSV and parquet files in this folder. The drill-down images need the
ImageNet-C subset in `data/imagenet_subset/` (see `scripts/make_imagenet_subset.py`).
