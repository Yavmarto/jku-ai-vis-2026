# Phase II claims (pair: Ammar, Omer)

Question (Phase I, finding 1): the quantized Keras AkidaNet (CNN) and its Akida conversion (SNN)
differ by at most ~1 point in accuracy, yet give different classes for 21–37 % of images. Why?

Written **7.12, before any plot or statistic of ours.** We had read the other pair's
`phase2/ai-gabriel-yoshi/findings/02.md`, so A1 tests a pattern they saw *after* fixing their rules
(the die-off in `separable_12`). On the same data that is a check of their number with a rule
fixed in advance, not independent evidence. Everything else is new. Verdicts follow the rules
below and are filled in afterwards; any rule changed after seeing data is marked as such.

## Data and definitions

- Activity: `phase2/ai-gabriel-yoshi/results/layers_activity.csv` (Akida simulator, 2000 images x 15
  conditions x 15 layers). `share = nonzero_count / total_units`, per image and layer. The
  classifier (layer 14) is left out: it outputs potentials, not activations.
- Answers: `phase1/gabriel-yoshi/results_card/predictions.csv`. `disagree = keras_pred != akida_pred`.
- Sink class: a class that takes >= 5 % of the CNN's answers in a condition (the other pair's
  definition, so results can be compared).
- Saliency: see technique 2. 95 % intervals are percentile bootstrap over images, 1000 resamples.

## Technique 1: layer-wise activity

| ID | Claim | Test and decision rule | Verdict |
|---|---|---|---|
| A1 | Activity dies in the last spatial layer: `separable_12` share falls with severity under contrast and noise, and much less under fog. | Paired difference sev 5 − sev 1 of `separable_12` share has its interval below 0 for contrast and for noise, **and** fog's relative drop is smaller than both. | **supported**: contrast −44 %, noise −35 %, fog −6 % (`findings/01.md`) |
| A2 | The two corruptions act in opposite ways at the input: noise *adds* activity in the early layers (it creates edges), contrast *removes* it (fewer pixels cross a threshold). | Mean share of `conv_0`–`conv_3` per image. Paired difference sev 5 − sev 1: interval above 0 for noise, below 0 for contrast. | **not supported**: noise *falls* (−6.5 %), contrast flat |
| A3 | Disagreeing images have thinner evidence before pooling: lower `separable_12` share than agreeing images in the same condition. | AUROC of −share(`separable_12`) for disagreement > 0.5 with interval above 0.5 in at least 10 of 15 conditions. | **not supported**: 1 of 15; agree and disagree have the same activity |
| A4 | The agreement rebound at noise 5 comes from collapse: images on which both models give the same sink class have the lowest `separable_12` activity. | At noise 5, these images have lower `separable_12` share than all other images (one-sided Mann-Whitney p < 0.01). Same test reported for fog 5 and contrast 5, but only noise 5 decides. | **not supported** at noise 5 (p = 0.015, 65 % of images are in a sink); strong at fog 5 and contrast 5 |

## Technique 2: occlusion saliency (both models) and Grad-CAM (CNN)

Grad-CAM needs gradients, and the Akida model has none. So the main technique is
**occlusion**, which only needs class scores and runs on both models in the same way. A 56 x 56
patch (stride 28, so a 7 x 7 grid) is filled with the image's mean colour, and the map value is
the drop in the class score. The mean colour is used instead of grey because a contrast-5 image
is already almost grey, and a grey patch would remove nothing. Grad-CAM on the CNN
(`separable_13` conv output, also 7 x 7) is a validity check: if it disagrees with the CNN's
occlusion map (median Spearman < 0.3), we report occlusion only.

Sample: 200 images (seeded, drawn from the 2000) in all 15 conditions. For every image we store
maps for three target classes (true label, CNN answer, SNN answer) on both models, so two maps
can be compared *for the same class*.

Metrics per map (49 cells): *similarity* = Spearman ρ between two maps; *focus* = share of the
positive score drop that sits in the 5 strongest cells (uniform map: 0.10); *stability* =
Spearman ρ between the label-class map at severity s and the same image's map at severity 1.

| ID | Claim | Test and decision rule | Verdict |
|---|---|---|---|
| S1 | Disagreement is not about *where* the models look. CNN and SNN use the same image regions even when they answer differently (this fits Phase I finding 4, near misses). | CNN vs SNN map for the **CNN's answer**: median ρ ≥ 0.7 on disagreeing images in every corruption (pooled over severities), and median(agree) − median(disagree) < 0.10 in every corruption. | **not supported** (contrast disagree median 0.676 < 0.7); gap < 0.10 everywhere: same regions (`findings/02.md`) |
| S2 | Corruption moves the evidence away from where it was: the label-class map drifts from its severity-1 version, most under contrast and noise, least under fog. | Stability at sev 5 (CNN and SNN separately): paired interval of sev 5 − sev 2 below 0 for every corruption, and fog has the smallest drop for both models. | **supported**: sev 2 → 5 contrast 0.71 → 0.09, noise 0.60 → 0.17, fog 0.71 → 0.41 |
| S3 | Sink answers are texture answers: the map for a sink class is spread over the whole image. | At noise 5 and contrast 5, focus of the predicted class's map is lower for sink answers than for other answers (one-sided Mann-Whitney p < 0.01), for both models. | **not supported**, reversed: sink maps are *more* focused |

## Combining the techniques

| ID | Claim | Test and decision rule | Verdict |
|---|---|---|---|
| X1 | Where activity collapsed, the evidence also left its place: images in the bottom quarter of `separable_12` share (within a condition) have lower saliency stability than the top quarter. | Severities 3–5 pooled per corruption, CNN and SNN maps. One-sided Mann-Whitney p < 0.01 in at least 2 of 3 corruptions, for both models. | **not supported**: noise only; direction right in all 6 |
| X2 | Activity and saliency explain different things: adding `separable_12` share to CNN–SNN map similarity does not improve on similarity alone for predicting disagreement (or the other way round). | Exploratory, no decision rule: cross-validated AUROC of a logistic model on each signal and both, per corruption. | similarity 0.45–0.59, activity 0.43–0.53, both = similarity |
