# Image diffusion (and video, later)

A class-conditional denoising diffusion model for small images, written in plain
PyTorch and separate from the text GPT in the repo root.

| File | What it does |
|---|---|
| `prepare_cifar.py` | Converts the CIFAR-10 train split (parquet from Hugging Face) to `data_image/cifar10_train.npz` |
| `unet.py` | Class-conditional U-Net that predicts the noise in a noisy image. Includes a null class for classifier-free guidance |
| `gaussian.py` | Noise schedules (cosine or linear), the epsilon-prediction training loss, and DDIM sampling with guidance |
| `train_image.py` | Training loop: AdamW, warmup, EMA weights, AMP on CUDA, label dropout for guidance, checkpoints and sample grids |
| `sample_image.py` | Generates a PNG grid from a checkpoint, with a choice of classes, steps and guidance scale |

## Run it (GPU recommended; a Colab T4 works)

```bash
pip install torch torchvision pyarrow pillow
curl -L -o data_image/cifar10_train.parquet \
  https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet
python -m diffusion.prepare_cifar
python -m diffusion.train_image --steps 100000 --out checkpoints_image
python -m diffusion.sample_image --ckpt checkpoints_image/last.pt --out samples.png --guidance 2
```

Default model: 128 base channels, channel multipliers 1,2,2, two residual blocks per
level, attention at 16x16, about 20M parameters. For a quick check on CPU, use
`--ch 32` (1.6M parameters); that is slow and only meant for testing.

Tests (CPU, a few seconds): `python -m unittest tests.test_diffusion -v`

## Status

- Code paths tested: U-Net shapes, schedules, a loss that goes down, DDIM sampling,
  and a 60-step CPU training run that writes a checkpoint and samples from it.
- Not yet trained to useful quality. The sample quality and training time on a GPU
  have not been measured here.
