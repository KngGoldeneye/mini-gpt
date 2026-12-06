# MNIST: digit classifier and class-conditional diffusion

Everything here was run on 4 shared CPU cores with no GPU.

## 1. Digit classifier

Small CNN (`mnist/classifier.py`): two 3x3 conv blocks with 32 and 64 channels, BatchNorm,
max-pool, then FC 128 and FC 10, dropout 0.3. 6 epochs, AdamW with one-cycle LR (max 3e-3),
batch 128, label smoothing 0.05, random 2-pixel shifts. Trained on the 60k MNIST train
split only.

| Metric | Value |
|---|---|
| Test accuracy (10k MNIST test images) | **99.56%** |
| Training CPU time | 701 s (about 11.7 min, budget was 20) |
| Final train accuracy (augmented, last epoch) | 99.40% |
| Weights | `checkpoints_mnist/classifier.pt` (not committed, 1.9 MB) |

Reproduce: `python3 -m mnist.data` then `python3 -m mnist.classifier train` and
`python3 -m mnist.classifier eval`.

## 2. Class-conditional diffusion on MNIST

Trained with `diffusion/train_image.py` on `data_mnist/mnist_train.npz` (60k images, 28x28x1).

| Setting | Value |
|---|---|
| Model | U-Net, 1.00M params, base 32 channels, mult 1,2, 2 res blocks per level, attention at 14x14 |
| Optimizer | AdamW, lr 5e-4, warmup 200 steps, batch 64 |
| EMA | 0.999 (sampling uses EMA weights) |
| Horizontal flips | off (`--flip 0`; mirroring digits would change their class) |
| Label dropout for guidance | 0.1 (default) |
| Time limit | 100 min wall clock (stopped by the limit, not by the step count) |
| Training steps | **8,840** (about 1.5 steps/s on the shared CPU) |
| Final training loss (mean over last 100 steps) | 0.040 |
| Checkpoint | `checkpoints_mnist/last.pt` (not committed) |

### Samples

Grid: 10 rows (class 0 at the top, class 9 at the bottom) x 8 samples per class.
DDIM, 50 steps, classifier-free guidance scale 2, seed 0.

![MNIST samples](samples/mnist_grid_10x8.png)

File: `mnist/samples/mnist_grid_10x8.png`

### Scores from the classifier (80 samples)

Scored with the classifier from section 1 (`mnist/score_samples.py`).

| Metric | Value |
|---|---|
| Fraction predicted as the requested class | **85.0%** (68 of 80) |
| Mean max-probability | **0.943** |
| Mean probability of the requested class | 0.824 |

Per class (fraction predicted as the requested class / mean max-probability):

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Match | 0.75 | 0.875 | 0.875 | 0.875 | 1.00 | 0.75 | 1.00 | 0.75 | 1.00 | 0.625 |
| Max-prob | 0.884 | 0.887 | 0.915 | 0.974 | 0.938 | 0.954 | 0.969 | 0.966 | 0.983 | 0.964 |

Raw numbers: `mnist/samples/mnist_scores.json`.

### Caveats

- 8.8k steps is short for a diffusion model. The samples are recognisable, but some are
  malformed, which is what the 85% match rate reflects. The 9s and 0s are weakest.
- The classifier is very confident on the samples (mean max-probability 0.94). That
  confidence says the classifier sees a digit-like shape, not that the sample is
  correct. The match rate is the more useful number.
- 80 samples is a small sample. The per-class numbers move by about 0.125 per error.
- Only one seed and one guidance scale were run. No guidance sweep was done.
- The training log is outside the repo (`/tmp/claude-0/s/826204656147/scratchpad/logs/train_mnist_diffusion.log`).

## Reproduce

```bash
python3 -m mnist.data                                    # data_mnist/mnist_{train,test}.npz
python3 -m mnist.classifier train                        # checkpoints_mnist/classifier.pt
python3 -m mnist.classifier eval
python3 -m diffusion.train_image --data data_mnist/mnist_train.npz --out checkpoints_mnist \
  --ch 32 --ch_mult 1,2 --attn_res 14 --batch 64 --lr 5e-4 --warmup 200 --ema 0.999 \
  --flip 0 --minutes 100 --sample_every 2000 --ckpt_every 500
python3 -m diffusion.sample_image --ckpt checkpoints_mnist/last.pt --out mnist/samples/mnist_grid_10x8.png \
  --per_class 8 --steps 50 --guidance 2 --raw_out samples_raw.npz
python3 -m mnist.score_samples --samples samples_raw.npz --json_out mnist/samples/mnist_scores.json
```
