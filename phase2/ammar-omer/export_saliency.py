"""Occlusion saliency for both models and Grad-CAM for the CNN, on a fixed sample of images.

Runs on the card machine (needs the ImageNet-C subset and the pretrained AkidaNet download).
Uses the AKD1000 if one is free, else the Akida simulator (Phase I: identical predictions).

Occlusion: a 56x56 patch, stride 28 (7x7 grid), filled with the image's per-channel mean colour.
Map value = score of the target class on the full image minus the score with the patch.
Targets: true label, CNN answer, SNN answer, on both models, so maps for the *same* class can be
compared across models. CNN score = Keras logit; SNN score = akida `predict` output (scaled
potentials; `forward` is wrong for this, see Model prep/check_forward_vs_predict.py).

Grad-CAM: CNN only (the Akida model has no gradients), on the `separable_13` conv output
(7x7x512, before the global average pool), same three targets.

    # card machine, Phase I env (TF_USE_LEGACY_KERAS=1, akida 2.19.3)
    python phase2/ammar-omer/export_saliency.py --check        # 4 images of fog 1, asserts
    python phase2/ammar-omer/export_saliency.py                # 200 images x 15 conditions
    # test anywhere, without images or the pretrained download:
    python phase2/ammar-omer/export_saliency.py --synthetic --keras-h5 random.h5
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import akida  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FBZ = ROOT / "Model prep" / "akidanet_imagenet_a05_224_v1.fbz"
C_DIR = ROOT / "data" / "imagenet_subset" / "imagenet-c"
PRED = ROOT / "Phase 1 - No AI" / "results_card" / "predictions.csv"
OUT = HERE / "results" / "saliency.npz"
CORRUPTIONS = ["fog", "gaussian_noise", "contrast"]
SEVERITIES = [1, 2, 3, 4, 5]
PATCH, STRIDE, GRID = 56, 28, 7
CAM_LAYER = "separable_13"
IMGS_PER_CALL = 4          # 4 x (1 + 49) = 200 inputs per predict call


def load_keras(h5):
    from cnn2snn import AkidaVersion, set_akida_version
    with set_akida_version(AkidaVersion.v1):
        if h5:
            from cnn2snn import load_quantized_model
            return load_quantized_model(h5)
        from akida_models import akidanet_imagenet_pretrained
        return akidanet_imagenet_pretrained(0.5, quantized=True, bitwidth=4)


def load_images(paths):
    # same decoder as Phase I (tf.io.decode_jpeg); PIL differs by up to +-4 and flips answers
    x = np.stack([tf.io.decode_jpeg(tf.io.read_file(str(p)), channels=3).numpy() for p in paths])
    assert x.shape[1:] == (224, 224, 3), x.shape
    return x


def occluded(x):
    """(1 + 49) inputs per image: the image, then one patch per grid cell (row-major)."""
    out = [x]
    mean = x.reshape(-1, 3).mean(0).round().astype(np.uint8)
    for i in range(GRID):
        for j in range(GRID):
            o = x.copy()
            o[i * STRIDE:i * STRIDE + PATCH, j * STRIDE:j * STRIDE + PATCH] = mean
            out.append(o)
    return np.stack(out)


def scores_keras(model, x):
    return np.asarray(model.predict_on_batch(x), np.float32).reshape(len(x), -1)


def scores_akida(model, x):
    return np.asarray(model.predict(x), np.float32).reshape(len(x), -1)


def gradcam(cam_model, x, targets):
    """Grad-CAM for each image and each of its targets -> (n, n_targets, 7, 7), unnormalized."""
    x = tf.convert_to_tensor(x, tf.float32)
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(x)
        a, logits = cam_model(x, training=False)
        picked = [tf.gather(logits, targets[:, k], axis=1, batch_dims=1) for k in range(targets.shape[1])]
    out = []
    for k in range(targets.shape[1]):
        g = tape.gradient(picked[k], a)                      # n x 7 x 7 x 512
        w = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
        out.append(tf.nn.relu(tf.reduce_sum(w * a, -1)).numpy())
    del tape
    return np.stack(out, 1).astype(np.float32)


def run_condition(c, s, sample, pred, keras, cam_model, snn, synthetic=False):
    """Maps for one corruption x severity -> dict of arrays (one row per image)."""
    rec = {k: [] for k in ["image_id", "corruption", "severity", "label", "keras_pred", "keras_pred_phase1", "akida_pred",
                           "keras_margin", "akida_margin", "occ", "gcam"]}
    rng = np.random.default_rng(1)
    p = pred[(pred.corruption == c) & (pred.severity == s)].set_index("image_id").loc[sample]
    t0 = time.time()
    for i in range(0, len(sample), IMGS_PER_CALL):
        b = p.iloc[i:i + IMGS_PER_CALL]
        if synthetic:
            x = rng.integers(0, 256, (len(b), 224, 224, 3), dtype=np.uint8)
        else:
            x = load_images([C_DIR / c / str(s) / iid for iid in b.index])
        big = np.concatenate([occluded(xi) for xi in x])            # n * 50 inputs
        sk = scores_keras(keras, big).reshape(len(b), 1 + GRID * GRID, -1)
        sa = scores_akida(snn, big).reshape(len(b), 1 + GRID * GRID, -1)
        kp, ap_ = sk[:, 0].argmax(1), sa[:, 0].argmax(1)
        if not synthetic:   # Akida is integer arithmetic: must be exact. Keras is float: near-ties
            # can flip with batch composition or CPU (oneDNN), so CNN mismatches are recorded, not fatal
            assert (ap_ == b.akida_pred.values).all(), ("SNN answers differ from Phase I", c, s, ap_, b.akida_pred.values)
        tg = np.stack([b.label.values, kp, ap_], 1)                   # n x 3 targets
        occ = np.empty((len(b), 2, 3, GRID, GRID), np.float32)
        for m, sc in enumerate([sk, sa]):
            base = np.take_along_axis(sc[:, 0], tg, 1)                # n x 3
            part = np.take_along_axis(sc[:, 1:], tg[:, None, :], 2)   # n x 49 x 3
            occ[:, m] = (base[:, None, :] - part).transpose(0, 2, 1).reshape(len(b), 3, GRID, GRID)
        rec["occ"].append(occ)
        rec["gcam"].append(gradcam(cam_model, x, tg))
        for m, sc in (("keras", sk), ("akida", sa)):
            top2 = np.sort(sc[:, 0], 1)[:, -2:]
            rec[f"{m}_margin"].append(top2[:, 1] - top2[:, 0])
        rec["keras_pred"].append(kp)
        rec["keras_pred_phase1"].append(b.keras_pred.values)
        rec["akida_pred"].append(ap_)
        rec["label"].append(b.label.values)
        rec["image_id"].append(np.array([str(v) for v in b.index], dtype="U"))
        rec["corruption"].append(np.array([c] * len(b), dtype="U"))
        rec["severity"].append(np.full(len(b), s))
    out = {k: np.concatenate(v) for k, v in rec.items()}
    n_diff = int((out["keras_pred"] != out["keras_pred_phase1"]).sum())
    print(f"{c} {s}: {len(sample)} images, {time.time() - t0:.0f}s, CNN answer differs from Phase I "
          f"on {n_diff} (float near-ties; the SNN must match exactly)", flush=True)
    return out


def part_path(c, s):
    return OUT.parent / "parts" / f"saliency_{c}_{s}.npz"


def save(path, out, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out, patch=PATCH, stride=STRIDE, seed=seed)


def merge():
    parts = [part_path(c, s) for c in CORRUPTIONS for s in SEVERITIES]
    missing = [p.name for p in parts if not p.exists()]
    assert not missing, f"missing parts: {missing}"
    zs = [dict(np.load(p)) for p in parts]
    for z, (c, sv) in zip(zs, [(c, sv) for c in CORRUPTIONS for sv in SEVERITIES]):
        # the part's own name is authoritative (early parts stored the corruption truncated)
        z["corruption"] = np.array([c] * len(z["image_id"]), dtype="U")
        assert (z["severity"] == sv).all(), (c, sv)
    keys = [k for k in zs[0] if np.ndim(zs[0][k]) > 0]
    out = {k: np.concatenate([z[k] for z in zs]) for k in keys}
    save(OUT, out, int(zs[0]["seed"]))
    print("wrote", OUT, {k: v.shape for k, v in out.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="images in the sample (same in every condition)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="4 images of fog 1 and 2, assertions only")
    ap.add_argument("--synthetic", action="store_true", help="random images, for testing the code")
    ap.add_argument("--keras-h5", default=None, help="quantized Keras model file instead of the download")
    ap.add_argument("--simulator", action="store_true", help="do not use the AKD1000 even if present")
    ap.add_argument("--cond", nargs="+", default=None,
                    help="only these conditions, e.g. fog:1 contrast:5; one part file each in "
                         "results/parts/ (existing parts are skipped); join them with --merge")
    ap.add_argument("--merge", action="store_true", help="join results/parts/ into saliency.npz")
    args = ap.parse_args()
    if args.merge:
        return merge()

    keras = load_keras(args.keras_h5)
    cam_model = tf.keras.Model(keras.input, [keras.get_layer(CAM_LAYER).output, keras.output])
    snn = akida.Model(str(FBZ))
    devs = [] if args.simulator else akida.devices()
    if devs:
        snn.map(devs[0])
    print("SNN backend:", "AKD1000" if devs else "simulator")

    pred = pd.read_csv(PRED)
    ids = np.sort(pred.image_id.unique())
    sample = np.sort(np.random.default_rng(args.seed).choice(ids, args.n, replace=False))
    conds = [(c, s) for c in CORRUPTIONS for s in SEVERITIES]
    test = args.check or args.synthetic
    if test:
        sample, conds = sample[:4], conds[:2]
    elif args.cond:
        conds = [(c, int(v)) for c, v in (x.split(":") for x in args.cond)]

    recs = []
    for c, s in conds:
        if args.cond and not test:
            if part_path(c, s).exists():
                print("exists, skipped:", part_path(c, s).name)
                continue
            save(part_path(c, s), run_condition(c, s, sample, pred, keras, cam_model, snn), args.seed)
        else:
            recs.append(run_condition(c, s, sample, pred, keras, cam_model, snn, args.synthetic))
    if not recs:
        return
    out = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
    path = OUT.with_suffix(".check.npz") if test else OUT
    save(path, out, args.seed)
    print("wrote", path, {k: v.shape for k, v in out.items()})
    if args.check:
        assert (out["gcam"] > 0).any(axis=(2, 3)).mean() > 0.5, \
            "Grad-CAM is empty on most maps: gradients do not reach separable_13"
        assert np.abs(out["occ"]).max() > 0, "occlusion changes no score"
        print("check passed: SNN reproduces the Phase I answers; Grad-CAM and occlusion non-empty")


if __name__ == "__main__":
    main()
