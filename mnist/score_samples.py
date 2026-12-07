"""Score generated digits with the classifier.

  python -m mnist.score_samples --samples path/to/raw.npz --ckpt checkpoints_mnist/classifier.pt

raw.npz comes from sample_image.py --raw_out (images in [0, 1], labels = requested class).
Reports the fraction whose predicted class equals the requested class, the mean
max-probability, and a per-class breakdown.
"""
import argparse
import json

import numpy as np

from mnist.classifier import load_classifier, predict_proba


def score(samples, labels, ckpt, device="cpu"):
    model = load_classifier(ckpt, device)
    probs = predict_proba(model, samples)
    pred = probs.argmax(1)
    labels = np.asarray(labels)
    per_class = {}
    for c in np.unique(labels):
        m = labels == c
        per_class[int(c)] = {"n": int(m.sum()),
                             "match_rate": float((pred[m] == c).mean()),
                             "mean_max_prob": float(probs[m].max(1).mean())}
    return {
        "n": int(len(labels)),
        "match_rate": float((pred == labels).mean()),
        "mean_max_prob": float(probs.max(1).mean()),
        "mean_prob_of_requested_class": float(probs[np.arange(len(labels)), labels].mean()),
        "per_class": per_class,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--ckpt", default="checkpoints_mnist/classifier.pt")
    ap.add_argument("--json_out", default="")
    args = ap.parse_args()
    d = np.load(args.samples)
    res = score(d["images"], d["labels"], args.ckpt)
    print(json.dumps({k: v for k, v in res.items() if k != "per_class"}, indent=2))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
