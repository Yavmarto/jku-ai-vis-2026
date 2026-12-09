# Reflection on GenAI usage

AI-aided pairs by phase:

- **Phase I (until ~11.11.2026):** Ammar Sjekirica (`k12142142`) and Omer Becirovic (`k12020273`).
- **Phase II (from ~12.11.2026):** Yoshikatsu Martodihardjo (`k12512727`) and Gabriel Zeisz (`k12110695`).

Failure patterns observed:

- **It builds beside the contract instead of on it.** The first version invented its own schema,
  model names and folder layout. The shared `lab/` was not in the clone it was working from, and
  it built anyway instead of asking. That cost one full rejected version.
- **Works on stale context.** The second version was built on `main` and never looked at the
  other branches, so it missed the team's switch to AkidaNet / ImageNet-C. A teammate caught it
  in review. The AI does not know what the team decided outside the files it was shown.
- **Plausible API from memory.** Akida energy via `statistics.energy` (does not exist on the
  simulator), `cnn2snn.quantize` for MobileNetV2 (fails), "MobileNetV2 runs on the AKD1000"
  (it cannot: Akida 1.0 has no residual adds). The AI-assisted shared code had the same problem.
  Nothing about the toolchain held until it was run.
- **Demo data that looks like evidence.** Synthetic data with injected patterns produced
  convincing views that showed only what had been put in. Labels and images did not even match.
- **Carrying a design over to data where it no longer fits.** Class-level confusion matrices
  (fine for CIFAR-10) would be pure noise with 1000 classes and 2 images each. Softmax
  probability and raw Akida potential would have been plotted on one scale.
- **Views without uncertainty.** The first views showed point estimates only. With about 1000
  images per class per condition, many visible CNN−SNN differences are within noise.
- **Overclaiming status.** "Notebooks run" meant "run on synthetic data". A hypothesis's mechanism
  was written as if it were part of the claim.
- **Hidden preprocessing and serialization mismatches.** In Phase II `export_layer_activity.py`,
  the AI draft used `PIL.Image.open` while claiming equivalence to Phase I's `tf.io.decode_jpeg`,
  shifting uint8 inputs by up to +/-4 levels and flipping borderline Akida predictions on `--check`
  (image 0: `149` vs `669`). Similarly, in Phase I (`09.11.2026`), BrainChip `QFloat` objects
  crashed PyArrow serialization and forced a fallback to `quantized=False`, which complicated
  embedding provenance in Phase II.
- **Premature "corrections" by partial exclusion.** When the Phase II parquet failed to match
  Gabriel's Phase I float-model extraction (`cosine 0.12`), the 27.11 AI draft rewrote it as
  "unknown model and layer, not quantized Keras penultimate." Recomputing every 512-wide layer
  with `match_embedding.py` on 5.12 proved the original guess was nearly exact: quantized Keras
  `separable_13/global_avg` pre-ReLU (`cosine 1.0000` on 30/30; float model `0.91`).
- **Stale status and miscounted details in AI-drafted prose.** Independent audit caught a stale
  "blocked" label and missing table verdicts in `claims.md`, a wrong AI record reference (`row 7`
  instead of `row 9`), an unescaped `\n\n` in `build_notebooks.py`, and missing severity/sink-subset
  scope qualifiers in `findings/01.md` (`0.003-0.008` at severity 1 only; `48-71%` non-sink
  agreement in the 9 sink conditions only).

Emerging best practices:

- Give the AI the shared contract (results layout, which branch is current) first, and make it
  read the code *and list the branches* before it generates anything.
- Every AI claim about an external API gets a run, not a doc check. Log the check and its result
  next to the claim (see the checks table in the record).
- No synthetic data in a view. If the views must exist before the data, run them on a small real
  run instead.
- Intervals on every rate and paired intervals on every CNN−SNN difference. Mark only what
  survives them.
- Separate what was tested from the suspected mechanism in every hypothesis.
- Review the AI's output against a checklist (schema, names, scales, uncertainty, provenance).
  That review is what caught the problems here, not the AI.
- Separate rule stress-testing from published evidence: synthetic data is valid for catching
  broken decision rules before a real export exists (as in L1 rules (c) and (d)), provided
  synthetic plots are discarded and every assertion is re-run on real data (`--check`).
- Recompute headline numbers independently (`verify_numbers.py`) and audit every markdown claim,
  cross-reference, and scope qualifier directly against executed notebook stdout.

## Phase I comparison of the two pairs

### Shared question and different approaches

Both pairs asked how model behavior changes as inputs get harder to recognize and where the
quantized Keras AkidaNet and its converted AKD1000 counterpart give different answers. We used the
same card-run predictions for fog, Gaussian noise and contrast, each at five severities, with
2,000 images per condition and two images per class. Severity 1 was the mild-corruption reference.
The shared benchmark made it possible to compare what each analysis uncovered. [Card-run results](../phase1/gabriel-yoshi/results_card/)

The human-only pair used a hardware deviation matrix to trace individual label changes, then
used bootstrap intervals to test two specific hypotheses about groups of images. The AI-aided
pair explored a wider set of views, including prediction frequencies by condition, WordNet group
confusions, small multiples with uncertainty bands, and a projection of per-image prediction
outcomes across severities. The matrix made particular Keras-to-card label changes easy to
inspect. The condition-by-condition views made trends and reversals across severities easier to
see. [Human-only deviation matrix](../phase1/gabriel-yoshi/view_confusion.ipynb) ·
[AI-aided notebooks](../phase1/ai-ammar-omer/README.md)

### What each pair uncovered

The human-only pair found that dogs had a higher disagreement rate than devices and instruments
under its interval rule in only 3 of 15 conditions. Gaussian noise met the rule for fewer
cross-superclass disagreements on animal images in 0 of the 3 severities tested. The score
follow-up gave a more specific result. For dog images whose two leading Keras labels were both
breeds, the median top-two score gap was 0.212 on disagreements and 0.726 on agreements. The gap
was also smaller on device disagreements. This makes close scores a useful lead to investigate
in both groups. The AI-aided pair's broader group analysis also found little evidence that
fine-grained animal groups lost agreement faster, although it used different group definitions
and asked a different question. [Human-only hypothesis notebook](../phase1/gabriel-yoshi/view_hypotheses.ipynb) ·
[AI-aided group findings](../phase1/ai-ammar-omer/findings/03.md)

The AI-aided pair followed a reversal under Gaussian noise. Agreement rose from 65.9% at severity 3
to 72.8% at severity 5, even though both models were below 1% accuracy at severity 5. The label
frequencies showed that both models increasingly chose prayer rug, poncho and doormat. This
explains how they could agree more often as their predictions got worse. In the human-only
analysis, both models were wrong in 86.5% of disagreements across all conditions. Together these
results show why accuracy and agreement answer different questions. The score follow-up explains
where to look for closely ranked alternatives, and the frequency plots show how common wrong
labels can dominate a condition. [AI-aided divergence findings](../phase1/ai-ammar-omer/findings/01.md) ·
[Human-only hypothesis notebook](../phase1/gabriel-yoshi/view_hypotheses.ipynb)

The human-only pair's two later hypotheses are weaker, and the final review says so
([verdicts](../phase1/gabriel-yoshi/hypotheses.md#verdicts)). H3 (fog error sub-clusters) was
judged by eye on one hand-picked UMAP box, using embeddings from the float model rather than the
quantized model that was compared, and it opened the black box in Phase I. H4 (a fallback class
under low contrast) found a real sink, nematode at contrast 5. But it explained the sink as a
chip-only "spike death", while both models send 16–18 % of their answers there. Both hypotheses
were written after the first views. The AI-aided pair's group and sink views had found the same
shared collapse with intervals (H4 there). Here, the human-only pair's single drill-downs led to
a stronger explanation than the evidence supported.

### What AI changed and what verification cost

Claude helped the AI-aided pair explore visualization options and draft plotting code. The pair
discarded the first version because it used an invented data schema and synthetic examples with
patterns built into them. A teammate caught that a later version had missed the switch to
AkidaNet. The usable views came after rebuilding around the shared card CSVs and checking the
paired counts, labels and uncertainty. The human-only pair also spent time revising its approach.
It reduced an unwieldy 1,000-class matrix to a focused comparison and reran Keras to recover
the leading scores. The logs show different sources of rework, and they lack a common measure
of total time. The benefit we can point to is the breadth of the verified AI-aided views. The
clearest practice to carry forward is to give the tool the current model and data schema first,
then verify generated findings on the shared data before reporting them. [AI interaction record](ai-interaction-record.md) ·
[Human-only process log](../phase1/gabriel-yoshi/process-log.md)

### Confidence and Phase II

Direct counts support the shared-label pattern on this benchmark. The hypothesis verdicts
depend on the specified interval rules, and the small number of images per class limits
class-level conclusions. The top-two gaps are raw scores from a Keras rerun and establish
an association with disagreement. To test possible explanations in Phase II, we can compare
per-layer activity on matched examples where the models disagree and where both choose the
same wrong label, using the same corruption and severity within each comparison.

*Drafted by Claude, reviewed and edited by both pairs*

## Phase II reflection (AI-aided pair: Yoshikatsu Martodihardjo, Gabriel Zeisz)

After switching roles on 12.11.2026, we applied Phase I's lessons up front: Claude inspected all
branches and schemas before generating code, flagged that `akida` lacked macOS wheels and that
the ImageNet-C subset sat on the wiped card server, and avoided mock views. Instead, we ran
kNN and confidence analyses on the existing 512-d parquet embeddings (`01_knn_embedding.ipynb`),
staged `export_layer_activity.py` with fail-loud `--check` assertions, and used Gemini on the
card server to fix the PIL vs `tf.io.decode_jpeg` mismatch and cut export runtime from ~138 min
to ~16 min (`layers_activity.csv`, 450,000 rows).

Two verification steps made the biggest difference:

- **Pre-registering rules on synthetic data without keeping synthetic views:** Testing
  `02_layer_activity.ipynb` on a temporary synthetic CSV on 27.11 exposed a floor effect in L1
  rule (c) and a degenerate 0.50 AUROC on constant layers in rule (d) before any real data ran;
  all synthetic artifacts were deleted immediately.
- **Closing provenance and prose drift (`QFloat` -> `match_embedding.py` -> peer audit):**
  Recomputing candidate layers resolved the mismatch between Gabriel's Phase I `quantized=False`
  workaround and the parquet (`separable_13/global_avg` pre-ReLU, `cosine 1.0000`), and a
  subsequent audit against notebook stdout fixed `claims.md`, `findings/01.md`/`02.md`, and
  `build_notebooks.py`.

Further lessons from Phase II:

- We broke one of our own Phase I rules on purpose: notebook 02 was tested on a synthetic CSV
  before the layer export existed. No synthetic figure was kept or reported. It paid off: the
  test showed that two of the L1 decision rules would have misread a layer that is already dead
  at low severity. Lesson: synthetic data is fine for testing *rules and code*, never for
  *views or findings*, and the real run must repeat the test (`--check` first).
- An assumption we had marked "plausible" (embedding = quantized Keras penultimate layer) was
  wrong, and we only found out a day later by comparing against the extraction code in the repo.
  "Plausible, not proven" needs a check scheduled, not just a note.
  **Update 5.12:** the "correction" was itself an overreach. Recomputing every candidate layer
  (`match_embedding.py`) showed the first guess was nearly right: quantized Keras, last block,
  pooled features *before* the ReLU (cosine 1.0000). The 27.11 check only ruled out the float
  model, but we wrote "unknown" as if it had ruled out more. A mismatch with one alternative
  is not evidence against the original claim; test the claim itself.
- **Richer interaction came late.** The assignment expects the AI-aided pair to spend the time
  AI saves on richer interaction. Most of that time went into rebuilding the export after the card
  server was wiped (server setup, the 138 → 16 min export speed-up) and into
  verification (`verify_numbers.py`, `match_embedding.py`, the audit). Until 09.12 the only
  interactive view was `figures/phase2_ai/umap_interactive.html` (hover). On 09.12 we added
  `figures/phase2_ai/linked_view.html`: pick a condition, brush a region of the UMAP, and the side
  panels compare it with the whole condition on disagreement and sink share, CNN confidence,
  neighbour consensus, `separable_12` and `separable_13` activity (the other pair's A1–A4 signal)
  and the most common CNN→SNN answer pairs. Brushing the dense sink lobe at contrast 5, for
  example, shows mostly sink answers, high consensus and a quieter `separable_12`, which is
  what C2 and A4 found. It is a tool for asking "what distinguishes this region?", not a test:
  no finding rests on a hand-brushed region. Claude wrote it in one session; the two bugs it
  had (selection drawn in the wrong colour, an overflowing list) were only visible in the
  rendered page.

## Phase II comparison of the two pairs

### Shared question and different approaches

Both pairs took Phase I's open question: why do the quantized Keras AkidaNet (CNN) and its Akida
conversion (SNN) give different answers on 21–37 % of ImageNet-C images at almost the same
accuracy? The agreed common technique was layer-wise activity on the AI-aided pair's simulator
export (`layers_activity.csv`, 2000 images × 15 conditions). Each pair then picked its own second
technique:

- **AI-aided (Yoshi, Gabriel):** kNN in the CNN's 512-d embedding, combined with CNN confidence
  (C1–C3), and layer-wise sparsity with rule L1.
- **Human-only (Ammar, Omer):** layer activity again with new claims fixed in advance (A1–A4),
  and occlusion saliency on *both* models with Grad-CAM on the CNN as a check (S1–S3, X1–X2).

The pairs were not fully independent. The human-only pair started on 07.12, after the AI-aided
pair's findings were in the repo, and chose to build on them: A1 re-tests the AI-aided pair's
exploratory `separable_12` die-off with a rule fixed in advance. Their own findings say this is
a confirmation on the same data, not independent evidence.

### What each pair uncovered

- **Both reached the same answer by different routes:** disagreement is a *decision-level near-tie*
  that 4-bit rounding tips, not a loss of signal on the chip. The AI-aided pair showed it from
  the representation: the CNN's neighbours vote for the SNN's answer almost as often as for the
  CNN's own (C1), and low confidence flags disagreement (AUROC 0.77–0.80 at severity 1). The
  human-only pair showed it by elimination: neither where the models look (S1) nor how active the
  chip is (A3) separates agreeing from disagreeing images. They also saw the mechanism directly
  when two CNN near-ties (margin 0.05) flipped only because the run was on another CPU.
- **Found only by the AI-aided pair:** the SNN picks the CNN's runner-up class; the embedding
  contracts with severity and sink answers sit in denser regions in 7 of 9 sink conditions (C2);
  neighbour consensus catches up with confidence as a disagreement signal at high severity but
  does not overtake it (C3); at severities 1–4, higher, not lower, last-layer (`separable_13`)
  activity goes with disagreement (L1 d). They also identified exactly which layer the stored embedding comes
  from (`match_embedding.py`).
- **A Phase I guess that did not survive:** the human-only Phase I pair explained its H4
  fallback class by "spike death" on the chip. Phase II tested that guess from both sides.
  Disagreeing images are not less active on the chip: the reverse holds at `separable_13` (L1 d),
  and `separable_12` separates them in only 1 of 15 conditions (A3). A quieter `separable_12`
  marks only images that *both* models send to a sink (A4). The guess was plausible and was
  written down in Phase I, and it was settled only once the box was opened.
- **Found only by the human-only pair:** the early layers are almost unaffected by corruption (A2,
  their guessed input-level mechanism was wrong); images that fall into a sink have the quietest
  `separable_12` (A4, at fog 5 and contrast 5); both models' evidence drifts away from its
  severity-1 place in the same order as Phase I's agreement curves (S2); at noise 5 and fog 5,
  sink answers come with *focused* maps, not spread-out texture maps (S3, reversed). The spatial view (where the models
  look) is missing from the AI-aided pair's work.

### Visualization choices

The AI-aided pair worked in representation space: layer × severity heatmaps, AUROC curves with
bootstrap bands, static UMAP maps, an interactive UMAP with hover and a
linked brushing view that joins both pairs' signals per image. The human-only pair
worked in image space and across layers: layer heatmap, AUROC by layer, agree/disagree activity
curves, map-similarity and stability curves, and a grid of saliency examples. All their views are
static. Both pairs report bootstrap intervals on their rates and paired differences, a practice
carried over from Phase I.

### What AI changed and what verification cost

- **Breadth.** The AI-aided pair built more infrastructure than analysis would strictly need: the
  layer export (debugged on the card machine, 138 → 16 min), a server setup prompt (and a Docker
  simulator route that was worked out but not needed), an independent recomputation script (`verify_numbers.py`) and the embedding
  identification. The human-only pair wrote nine claims and two techniques in about a day, on top
  of that export.
- **Speed is not directly comparable.** The AI-aided pair's work ran from the role switch (12.11) to 07.12 and
  included the card server wipe. The human-only pair logged about 9.6 h, all on 07.12–08.12, but
  started from the AI-aided pair's export and findings.
- **Verification cost.** The AI record lists the corrections: the embedding source was stated,
  "corrected" and corrected back (27.11 → 5.12); a PIL vs `tf.io.decode_jpeg` mismatch flipped
  predictions until `--check` caught it; three miscounts and a missing legend entry in the first
  findings drafts; an authorship claim about the parquet that the user had to correct. Each was
  caught by a check that was actually run (a script, a recount, looking at the figure) or by a
  team member, never by the first AI draft itself. The human-only pair's blockers were
  practical (model download, image transfer, a resumable export, a string bug), and they logged no
  wrong claims that had to be withdrawn.

### Confidence

Both pairs fixed their decision rules before looking and reported "not supported" verdicts as
written (L1 for the AI-aided pair; A2, A3, A4, S1, S3, X1 for the human-only pair). The AI-aided pair's
confidence rests on independent recomputation and an audit against notebook output. The
human-only pair's rests on pre-registered rules and on the fact that two different techniques gave
the same answer. The shared conclusion is stronger than either pair's alone: one pair shows the
near-tie from inside the CNN's representation, the other rules out the main alternatives
(different evidence, signal loss on the chip).
