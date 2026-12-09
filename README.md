# AI and Visualization Lab: quantized AkidaNet vs its Akida SNN on ImageNet-C

Team: **Team without a name** (`team-info.json`). Proposal: `akida-ai-vis-proposal.md`.

We compare BrainChip's pretrained, quantized **AkidaNet** (ImageNet, alpha 0.5, 224x224, 4-bit) as
a Keras CNN with the same model converted by MetaTF to **Akida 1.0** and run on the **AKD1000** card,
on ImageNet-C fog, Gaussian noise and contrast at severities 1 to 5. No training.

MobileNetV2 on CIFAR-10-C was the original plan. It was dropped because MobileNetV2 converts only
for Akida 2.0; the AKD1000 is Akida 1.0 (see the proposal, "Task and models").

## Who did what

| Phase | AI-aided pair | Human-only pair |
|---|---|---|
| I: How does the model behave? | Ammar, Omer: `phase1/ai-ammar-omer/` | Gabriel, Yoshi: `phase1/gabriel-yoshi/` |
| II: What did the model learn? | Gabriel, Yoshi: `phase2/ai-gabriel-yoshi/` | Ammar, Omer: `phase2/ammar-omer/` |

AI4VIS: AI interaction record and reflection (both phases, with the pair comparison) in `ai4vis/`.

## Reading path

1. **Phase I, human-only:** [hypotheses](phase1/gabriel-yoshi/hypotheses.md) and the views in
   [`view_hypotheses.ipynb`](phase1/gabriel-yoshi/view_hypotheses.ipynb); process in
   [`process-log.md`](phase1/gabriel-yoshi/process-log.md).
2. **Phase I, AI-aided:** [hypotheses](phase1/ai-ammar-omer/hypotheses.md), findings
   [01](phase1/ai-ammar-omer/findings/01.md) · [02](phase1/ai-ammar-omer/findings/02.md) ·
   [03](phase1/ai-ammar-omer/findings/03.md).
3. **Phase II, AI-aided:** [claims](phase2/ai-gabriel-yoshi/claims.md), findings
   [01 kNN embedding](phase2/ai-gabriel-yoshi/findings/01.md) ·
   [02 layer activity](phase2/ai-gabriel-yoshi/findings/02.md).
   Interactive: [linked view](figures/phase2_ai/linked_view.html) (brush a region of the
   embedding map; download and open in a browser).
4. **Phase II, human-only:** [claims](phase2/ammar-omer/claims.md), findings
   [01 layer activity](phase2/ammar-omer/findings/01.md) ·
   [02 occlusion saliency](phase2/ammar-omer/findings/02.md).
5. **AI4VIS:** [GenAI reflection](ai4vis/genai-reflection.md) (failure patterns, best practices,
   Phase I and Phase II pair comparisons) and the [AI interaction record](ai4vis/ai-interaction-record.md).

Each pair folder's README says how to run its notebooks. The analysis notebooks run on any
machine from the CSV/parquet files in the repo; only the exports (`export_*.py`, the evaluation
notebook) need `akida` (Linux) and the ImageNet-C subset.

## What goes where

| Path | What |
|---|---|
| `Model prep/` | Load the pretrained AkidaNet, convert for Akida 1.0, save `akidanet_imagenet_a05_224_v1.fbz`, check it on the card. `check_forward_vs_predict.py` shows why class scores come from `predict`, not `forward`. |
| `scripts/make_imagenet_subset.py` | Cuts 2 images per class per condition out of the ImageNet-C archives. |
| `phase1/gabriel-yoshi/akidanet-imagenetc.ipynb` | Evaluation: Keras baseline vs converted model, on the card or the simulator. Executed copies: `-card-executed.ipynb`, `-sim-executed.ipynb`. |
| `phase1/gabriel-yoshi/results_card/`, `results_sim/` | Shared Phase I results (card and simulator): `accuracy.csv`, `agreement.csv`, `predictions.csv`, plus `energy.csv` (card) and `layers.csv` (simulator, layer metadata). Both pairs read these. |
| `phase1/*/`, `phase2/*/` | Each pair's notebooks, hypotheses or claims, findings and process log. Each folder has a README. |
| `results/akidanet_imagenetc.parquet` | Card run with CNN confidences and 512-d embeddings (Phase II kNN). Tracked on purpose (93 MB). |
| `figures/` | Exported figures per pair and phase. |
| `ai4vis/` | `ai-interaction-record.md` (prompts, accepted/rejected suggestions), `genai-reflection.md`. |
| `lab/`, `requirements-mobilenet.txt` | Legacy MobileNetV2/CIFAR-10 code from the original plan. Not used by the analysis. |
| `data/`, `models/*.fbz` | ImageNet-C subset and converted models. Gitignored. |

Run names in the CSVs: `akidanet_keras_quantized` (CNN baseline, CPU), `akidanet_akida_akd1000`
(card), `akidanet_akida_simulator` (software simulator). Never mix card and simulator rows.

## Rebuilding the data (card machine only)

```bash
# once, where the ImageNet-C archives are
python scripts/make_imagenet_subset.py --c-dir <archives> --out data/imagenet_subset --n-per-class 2
# convert and check on the card: run Model prep/akidanet-model-prep.ipynb
# evaluate: run phase1/gabriel-yoshi/akidanet-imagenetc.ipynb (FORCE_SIMULATOR = True for the simulator)
```

Environment of the card runs: Python 3.11, TensorFlow 2.19.1, akida/cnn2snn 2.19.3,
quantizeml 1.2.5, akida_models 1.14.2, `TF_USE_LEGACY_KERAS=1`.

## Limitations

- **No clean baseline.** The clean ImageNet validation images were not on the card machine.
  BrainChip publishes 61.30% clean top-1 for this model (cited, not measured).
