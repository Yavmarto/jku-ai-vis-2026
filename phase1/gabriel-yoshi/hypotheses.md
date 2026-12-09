# Hypotheses

## H1: Dogs vs. devices

Dogs get a higher disagreement rate between the Keras model and the Akida model (keras_pred != akida_pred) than devices/instruments, in each corruption and severity. Dog breeds look alike, so many images are near-ties that the conversion rounding can flip.

We reject H1 if dogs are not higher (bootstrap 95% CI) in most of the 15 conditions.

To dig deeper, we look at which breeds the disagreements come from and whether they have a small margin between the top two classes. For this we show the dog classes as a disagreement matrix (Keras prediction vs. Akida prediction), ordered by similarity, next to the same matrix for devices.

## H2: Noise vs. fog and contrast on animals

For animal images, a smaller share of the disagreements under gaussian noise cross superclasses than under fog and contrast. Noise removes texture but keeps the shape, so flips stay among similar species. Fog and contrast remove edges and color.

We reject H2 if the share for noise is not lower than both others (non-overlapping CIs) in most of severities 1-3.

To dig deeper, we look at where the crossing disagreements end up and whether fog and contrast send them to the same few classes. For this we show the superclass confusion of disagreements only, with one panel per corruption.


## H3: Fog creates background-driven error sub-clusters (UMAP View)
Under high severity fog, the latent embeddings of misclassified images do not just form one random mass; they form distinct, dense sub-clusters grouped by shared background colors (e.g., all sky/outdoor backgrounds) rather than primary objects. 

We reject H3 if: The UMAP error clusters do not visually correlate with shared background traits.

To dig deeper: We will isolate the densest error clusters in the 2D projection, inspect the original input images within them, and determine exactly what visual features (like color palettes or backgrounds) distinguish these dense sub-clusters from the sparser regions of the latent space.


## H4: Low contrast forces a systemic collapse into "textureless" fallback classes (Confusion Matrix View)
The top classes most degraded by low contrast will systematically shift their predictions into a few specific "fallback" classes that naturally lack fine internal edges or details.

We reject H4 if: The difference matrix shows the false predictions spreading uniformly across many classes rather than concentrating in 1 or 2 distinct columns.

To dig deeper: We will identify the specific fallback classes dominating the columns of the difference matrix and inspect the images to understand the shared visual properties (e.g., smooth shapes, gray tones) that cause the model's behavior to default to them.

## Verdicts

H1 and H2 were written on 08.11, before the tests. H3 and H4 were written on 11.11, after the first
UMAP and confusion views existed, so they are not blind.

| ID | Our verdict (Phase I) | Caveats found in the final review (09.12) |
|---|---|---|
| H1 | **Rejected.** Interval above 0 in 3 of 15 conditions, 8 needed (`view_hypotheses.ipynb`) | — |
| H2 | **Rejected.** Noise met the rule at 0 of 3 severities (`view_hypotheses.ipynb`) | — |
| H3 | Not rejected, by eye (`view_projections.ipynb`) | **Not tested well enough to keep.** (1) The UMAP uses penultimate-layer embeddings, which opens the black box that Phase I should keep closed. (2) They come from the *float* AkidaNet (`quantized=False`, `view_embeddings.ipynb`), not the quantized model we compare. (3) It pools all three corruptions, 100 images per condition (1500 in all). The drill-down is one hand-picked box with 47 misclassified images, and the notebook shows 5 of them. (4) The conclusion is about the fog overlay itself, not the shared background colours the hypothesis named. Phase II measured the quantized model's own embedding (C2, `phase2/ai-gabriel-yoshi/findings/01.md`): fog collapses it *least* of the three corruptions (spread 0.89 → 0.73, against 0.37 for noise and 0.47 for contrast). |
| H4 | Not rejected (`view_confusion.ipynb`) | **Half right.** The collapse onto a fallback class is real, but it is not specific to the chip. The largest off-diagonal cell is Keras "barn spider" (73) → Akida "nematode" (111). Nematode is the top class at contrast 5 for *both* models (Keras 16.4 %, Akida 18.0 %), which matches the AI-aided pair's H4 (same top class in 13 of 15 conditions). The notebook calls Keras a "simulation". It is the quantized Keras model on the CPU, not a simulator: the Akida simulator gives the same answers as the card on all 30 000 rows. The proposed mechanism ("spike death" on the chip) was tested in Phase II and did not hold: disagreeing images are not less active (`separable_13`: L1 (d), the reverse holds; `separable_12`: A3, 1 of 15 conditions). Only images that *both* models send to a sink show a quieter `separable_12` (A4, contrast 5: 0.054 vs 0.069). |

The notebook conclusions are left as we wrote them in Phase I. This table is the correction.
*Caveats drafted by Claude during the final review on 09.12 (AI record, last Phase II row) and
checked against the CSVs.*

