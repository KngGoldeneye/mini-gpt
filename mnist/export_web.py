"""Export the MNIST diffusion model and classifier for the browser demo (web/mnist/).

  python -m mnist.export_web

Writes:
  web/mnist/diffusion.json, diffusion.bin   U-Net weights (float32) + config + noise schedule
  web/mnist/classifier.json, classifier.bin CNN weights (float32), BatchNorm folded into the convs
  web/mnist/ref.json                        PyTorch reference outputs for the JS parity test

The binary files are flat little-endian float32 arrays. The JSON manifest maps each
tensor name to its shape and offset (in floats).
"""
import argparse
import json
import os

import numpy as np
import torch

from diffusion.gaussian import Diffusion
from diffusion.unet import UNet, UNetConfig
from mnist.classifier import DigitCNN, load_classifier

STEP_OPTIONS = [20, 50]  # DDIM step counts the browser demo offers (50 matches results.md)


def pack(tensors, bin_path, json_path, extra):
    manifest, chunks, off = {}, [], 0
    for name, t in tensors.items():
        a = np.ascontiguousarray(t.detach().cpu().float().numpy()).reshape(-1)
        manifest[name] = {"shape": list(t.shape), "offset": off}
        chunks.append(a)
        off += a.size
    np.concatenate(chunks).astype("<f4").tofile(bin_path)
    with open(json_path, "w") as f:
        json.dump({**extra, "tensors": manifest, "total_floats": off}, f)
    print(f"{json_path}: {len(manifest)} tensors, {off} floats ({off * 4 / 1e6:.2f} MB)")


def fold_bn(state, prefix_conv, prefix_bn, bn_eps=1e-5):
    """Return (weight, bias) of conv folded with its following BatchNorm (eval mode)."""
    w = state[prefix_conv + ".weight"]
    b = state.get(prefix_conv + ".bias", torch.zeros(w.shape[0]))
    g = state[prefix_bn + ".weight"]
    be = state[prefix_bn + ".bias"]
    mu = state[prefix_bn + ".running_mean"]
    var = state[prefix_bn + ".running_var"]
    s = g / torch.sqrt(var + bn_eps)
    return w * s[:, None, None, None], (b - mu) * s + be


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diffusion", default="checkpoints_mnist/last.pt")
    ap.add_argument("--classifier", default="checkpoints_mnist/classifier.pt")
    ap.add_argument("--out", default="web/mnist")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)

    # ---- diffusion U-Net
    ck = torch.load(args.diffusion, map_location="cpu")
    cfg = UNetConfig.from_dict(ck["model_cfg"])
    model = UNet(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    diff = Diffusion(T=ck["diffusion"]["T"], schedule=ck["diffusion"]["schedule"])
    # DDIM timesteps for each step count, exactly as Diffusion.sample computes them
    ts_by_steps = {str(n): torch.linspace(diff.T - 1, 0, n).round().long().tolist() for n in STEP_OPTIONS}
    pack(model.state_dict(), os.path.join(args.out, "diffusion.bin"),
         os.path.join(args.out, "diffusion.json"),
         {"model_cfg": cfg.to_dict(), "T": diff.T, "ts_by_steps": ts_by_steps,
          "alpha_bar": diff.alpha_bar.double().tolist(), "step": ck["step"]})

    # ---- classifier, with BatchNorm folded into the convs
    clf_ck = torch.load(args.classifier, map_location="cpu")
    st = clf_ck["model"]
    clf = DigitCNN()
    clf.load_state_dict(st)
    clf.eval()
    sd = {}
    convs = [("features.0", "features.1"), ("features.3", "features.4"),
             ("features.7", "features.8"), ("features.10", "features.11")]
    for i, (c, bn) in enumerate(convs):
        w, b = fold_bn(st, c, bn)
        sd[f"conv{i}.weight"], sd[f"conv{i}.bias"] = w, b
    sd["fc1.weight"], sd["fc1.bias"] = st["head.2.weight"], st["head.2.bias"]
    sd["fc2.weight"], sd["fc2.bias"] = st["head.5.weight"], st["head.5.bias"]
    pack(sd, os.path.join(args.out, "classifier.bin"), os.path.join(args.out, "classifier.json"),
         {"mean": 0.1307, "std": 0.3081})

    # ---- PyTorch reference outputs for the JS test
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 1, 28, 28, generator=g)
    labels = torch.tensor([3, 7])
    with torch.no_grad():
        t = torch.full((2,), ts_by_steps["50"][0], dtype=torch.long)
        eps_cond = model(x, t, labels)
        eps_null = model(x, t, torch.full_like(labels, cfg.num_classes))
        # the JS sampler starts from this noise, the same draw diff.sample makes for this seed
        x_T = torch.randn(2, 1, 28, 28, generator=torch.Generator().manual_seed(2))
        sample_from_xT = diff.sample(model, labels, (2, 1, 28, 28), steps=50, guidance=2.0,
                                     generator=torch.Generator().manual_seed(2))
        imgs = torch.rand(4, 1, 28, 28, generator=torch.Generator().manual_seed(3))
        probs = clf(((imgs - 0.1307) / 0.3081)).softmax(1)
    ref = {
        "unet_x": x.reshape(-1).tolist(), "unet_t": ts_by_steps["50"][0], "unet_y": labels.tolist(),
        "unet_eps_cond": eps_cond.reshape(-1).tolist(), "unet_eps_null": eps_null.reshape(-1).tolist(),
        "sample_guidance": 2.0, "sample_labels": labels.tolist(),
        "sample_x": x_T.reshape(-1).tolist(), "sample_out": sample_from_xT.reshape(-1).tolist(),
        "clf_x": imgs.reshape(-1).tolist(), "clf_probs": probs.reshape(-1).tolist(),
    }
    with open(os.path.join(args.out, "ref.json"), "w") as f:
        json.dump(ref, f)
    print("wrote reference outputs")


if __name__ == "__main__":
    main()
