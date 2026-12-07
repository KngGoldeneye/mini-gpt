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
| Time limit | 100 min wall clock, then resumed for 50 more min (both stopped by the limit, not by the step count) |
| Training steps | **13,601** total: 8,840 (first 100-min run) + 4,761 (resumed for 50 min) |
| Final training loss (mean over last 100 steps) | 0.039 (was 0.040 at 8,840 steps) |
| Checkpoint | `checkpoints_mnist/last.pt` (not committed) |

### Samples

Grid: 10 rows (class 0 at the top, class 9 at the bottom) x 8 samples per class.
DDIM, 50 steps, classifier-free guidance scale 2, seed 0.

![MNIST samples](samples/mnist_grid_10x8.png)

File: `mnist/samples/mnist_grid_10x8.png` (now at 13,601 steps; the 8,840-step grid is replaced)

### Scores from the classifier (80 samples)

Scored with the classifier from section 1 (`mnist/score_samples.py`).

| Metric | 8,840 steps | 13,601 steps |
|---|---|---|
| Fraction predicted as the requested class | 85.0% (68 of 80) | **92.5%** (74 of 80) |
| Mean max-probability | 0.943 | **0.954** |
| Mean probability of the requested class | 0.824 | 0.880 |

Per class, match rate at 8,840 → 13,601 steps:

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Match, 8,840 | 0.75 | 0.875 | 0.875 | 0.875 | 1.00 | 0.75 | 1.00 | 0.75 | 1.00 | 0.625 |
| Match, 13,601 | 0.875 | 1.00 | 1.00 | 0.875 | 1.00 | 0.875 | 1.00 | 0.875 | 1.00 | 0.75 |
| Max-prob, 8,840 | 0.884 | 0.887 | 0.915 | 0.974 | 0.938 | 0.954 | 0.969 | 0.966 | 0.983 | 0.964 |
| Max-prob, 13,601 | 0.963 | 0.951 | 0.960 | 0.974 | 0.950 | 0.948 | 0.954 | 0.888 | 0.978 | 0.974 |

Raw numbers: `mnist/samples/mnist_scores.json` (13,601 steps). The 8,840-step file is kept as
`mnist/samples/mnist_scores_step8840.json`.

### Long run: final checkpoint at step 14,000

The long run was meant to go to about 9:15am PST. It stopped twice when the container
restarted: once at step 14,300 (04:09 UTC) after resuming from 13,601, and again at step
14,400 (06:08 UTC) after resuming from 14,000. The newest checkpoint is therefore step
14,000 (saved 04:06 UTC). Results below are from that checkpoint.

| Metric | 8,840 steps | 13,601 steps | 14,000 steps (final) |
|---|---|---|---|
| Fraction predicted as the requested class | 85.0% (68 of 80) | 92.5% (74 of 80) | **92.5%** (74 of 80) |
| Mean max-probability | 0.943 | 0.954 | **0.954** |
| Mean probability of the requested class | 0.824 | 0.880 | 0.880 |
| Training loss (logged at that step) | 0.040 (mean of last 100 steps) | 0.039 (mean of last 100 steps) | 0.0387 (single logged value at step 14,000) |

Per class at 14,000 steps, match rate: 0 0.875, 1 1.00, 2 1.00, 3 0.875, 4 1.00,
5 0.875, 6 1.00, 7 0.875, 8 1.00, 9 0.75. The 13,601-step grid and scores are kept as
`mnist/samples/mnist_grid_10x8_step13601.png` and `mnist/samples/mnist_scores_step13601.json`.

Going from 13,601 to 14,000 steps changed nothing measurable on this 80-sample set.
The gain from the resume is therefore established only up to about 13.6k steps. The
long run's remaining hours were lost to the restarts, so no further steps were trained.

Checkpoints: the step-14,000 weights are on the `claude/mnist-checkpoints` branch as
`mnist_checkpoint/last.pt`. The hourly commits planned for the long run never ran, so
that is the only checkpoint on GitHub past 13,601.

### Continued training, final checkpoint at step 14,500

The run was resumed twice more after step 14,000, and both times the processes stopped
after a few minutes. A restart at about 06:08 UTC stopped it at 14,400, and a restart at
about 18:23 UTC stopped it at 14,500. The final checkpoint is step 14,500. There was not
enough time left before the 3pm PST deadline to resume a third time.

Scores below are on 500 samples (50 per class, guidance 2, seed 1), which is the same
setup for every row in this table.

| Checkpoint | Match rate (500) | Mean max-probability (500) |
|---|---|---|
| Step 14,000 | 91.6% | 0.957 |
| Step 14,500 (final) | **91.6%** | **0.958** |

Final training loss at step 14,500: 0.0385 (single logged value).
Per class at 14,500: 0 0.92, 1 0.94, 2 0.94, 3 0.90, 4 0.88, 5 0.94, 6 0.90, 7 0.92, 8 0.98, 9 0.84.

Guidance sweep at step 14,000 (500 samples each, seed 1):

| Guidance | Match rate | Mean max-probability |
|---|---|---|
| 1.5 | 90.0% | 0.947 |
| 2 (default) | 91.6% | 0.957 |
| 3 | 92.8% | 0.962 |
| 4 | 93.4% | 0.962 |

The match rate rises with guidance, but the step from 3 to 4 is within noise (about
±1.2 points with 500 samples). The default was kept at 2 so results stay comparable.
Raw scores are in `mnist/samples/guidance_sweep_step14000_*.json` and
`mnist/samples/mnist_scores_step14500_500.json`.

Overall: after 8,840 steps the match rate was 85% (80 samples), and it stayed at about
91–92% from 13,601 steps onwards. More steps did not give a clear further gain.

Final checkpoint: the step-14,500 weights are on the `claude/mnist-checkpoints` branch.

### Caveats

- 13.6k steps is still short for a diffusion model. The samples are recognisable; the
  remaining misses are mostly on 0, 3, 5, 7 and 9. Class 9 is weakest at 0.75.
- The classifier is very confident on the samples (mean max-probability 0.94). That
  confidence says the classifier sees a digit-like shape, not that the sample is
  correct. The match rate is the more useful number.
- 80 samples is a small sample. The per-class numbers move by about 0.125 per error.
- Only one seed and one guidance scale were run. No guidance sweep was done.
- The training logs are outside the repo (`/tmp/claude-0/s/826204656147/scratchpad/logs/train_mnist_diffusion.log` and `..._resume.log`).

## Reproduce

```bash
python3 -m mnist.data                                    # data_mnist/mnist_{train,test}.npz
python3 -m mnist.classifier train                        # checkpoints_mnist/classifier.pt
python3 -m mnist.classifier eval
python3 -m diffusion.train_image --data data_mnist/mnist_train.npz --out checkpoints_mnist \
  --ch 32 --ch_mult 1,2 --attn_res 14 --batch 64 --lr 5e-4 --warmup 200 --ema 0.999 \
  --flip 0 --minutes 100 --sample_every 2000 --ckpt_every 500
# resume for 50 more minutes (13,601 steps total)
python3 -m diffusion.train_image --resume checkpoints_mnist/last.pt --data data_mnist/mnist_train.npz --out checkpoints_mnist \
  --ch 32 --ch_mult 1,2 --attn_res 14 --batch 64 --lr 5e-4 --warmup 200 --ema 0.999 \
  --flip 0 --minutes 50 --sample_every 2000 --ckpt_every 500
python3 -m diffusion.sample_image --ckpt checkpoints_mnist/last.pt --out mnist/samples/mnist_grid_10x8.png \
  --per_class 8 --steps 50 --guidance 2 --raw_out samples_raw.npz
python3 -m mnist.score_samples --samples samples_raw.npz --json_out mnist/samples/mnist_scores.json
```
