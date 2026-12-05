"""Which model and layer made the 512-d `embedding` in results/akidanet_imagenetc.parquet?

The generating script is lost (see TODO-yoshi.md). This recomputes every 512-wide layer output
of the candidate models on 30 stored images (results/embedding_sample.npz, 2 per condition,
taken from the parquet) and prints the cosine similarity to the stored vectors. The right
candidate scores about 1.0. Cosine ignores scale, so a rescaled copy still matches.

Candidates: the Akida zoo AkidaNet 0.5/224 (the Phase I model, Model prep), as
  quantized Keras (4-bit, Akida 1.0), float Keras, and the converted .fbz (Akida simulator).
Every layer whose output has 512 values per image is tried, before and after activations.

DRAFT by Claude, not run (akida has no macOS wheels). Run on the card machine, env akida-jku:
    TF_USE_LEGACY_KERAS=1 python phase2/ai-aided/match_embedding.py
"""
import os
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import akida  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from akida_models import akidanet_imagenet_pretrained  # noqa: E402
from cnn2snn import AkidaVersion, set_akida_version  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FBZ = ROOT / "Model prep" / "akidanet_imagenet_a05_224_v1.fbz"
C_DIR = ROOT / "data" / "imagenet_subset" / "imagenet-c"
S = np.load(Path(__file__).parent / "results" / "embedding_sample.npz")


def unit(E):
    E = np.asarray(E, dtype=np.float64).reshape(len(E), -1)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def to_numpy(t):
    # quantizeml layers return QFloat/FixedPoint objects, not plain tensors
    return np.asarray(t.to_float() if hasattr(t, "to_float") else t)


# same decoding as Phase I and the layer export (PIL differs by a few levels)
x = np.stack([tf.io.decode_jpeg(tf.io.read_file(str(C_DIR / c / str(s) / i)), channels=3).numpy()
              for i, c, s in zip(S["image_id"], S["corruption"], S["severity"])])
assert x.shape == (30, 224, 224, 3), x.shape
ref = unit(S["embedding"])
rows = []


def score(model, layer, E):
    cos = (unit(E) * ref).sum(1)
    rows.append((cos.mean(), cos.min(), float((np.asarray(E) < 0).mean()), model, layer))


for name, quant in [("keras-quantized", True), ("keras-float", False)]:
    with set_akida_version(AkidaVersion.v1):
        m = akidanet_imagenet_pretrained(0.5, quantized=quant, bitwidth=4)
        for layer in m.layers:
            try:
                outs = [("output", layer.output), ("input", layer.input)]
            except AttributeError:  # layers with several inputs/outputs
                continue
            for side, t in outs:
                if not hasattr(t, "shape") or int(np.prod(t.shape[1:])) != 512:
                    continue
                try:
                    E = to_numpy(tf.keras.Model(m.input, t)(x, training=False))
                    score(name, f"{layer.name} ({side})", E)
                except Exception as e:  # report and keep going
                    print(f"skip {name} {layer.name} {side}: {type(e).__name__}: {e}")

# same cut as export_layer_activity.py (verified there): pop layers until L is the last
for L in range(len(akida.Model(str(FBZ)).layers)):
    cut = akida.Model(str(FBZ))
    while len(cut.layers) > L + 1:
        cut.pop_layer()
    if int(np.prod(cut.output_shape)) == 512:
        score("akida-sim", cut.layers[-1].name, cut.forward(x))

print(f"stored embedding: {ref.shape[1]} values, {(S['embedding'] < 0).mean():.1%} negative\n")
print(f"{'mean cos':>8} {'min cos':>8} {'neg':>5}  model / layer")
for mean, lo, neg, model, layer in sorted(rows, reverse=True):
    print(f"{mean:8.4f} {lo:8.4f} {neg:5.1%}  {model} / {layer}")
best = max(rows)
print("\nMATCH" if best[0] > 0.99 else "\nNO MATCH (best < 0.99)", "->", best[3], "/", best[4])
