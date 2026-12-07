# Image and video diffusion

A class-conditional denoising diffusion model for small images, written in plain
PyTorch and separate from the text GPT in the repo root.

| File | What it does |
|---|---|
| `prepare_cifar.py` | Converts the CIFAR-10 train split (parquet from Hugging Face) to `data_image/cifar10_train.npz` |
| `unet.py` | Class-conditional U-Net that predicts the noise in a noisy image. Includes a null class for classifier-free guidance |
| `gaussian.py` | Noise schedules (cosine or linear), the epsilon-prediction training loss, and DDIM sampling with guidance |
| `train_image.py` | Training loop: AdamW, warmup, EMA weights, AMP on CUDA, label dropout for guidance, checkpoints and sample grids |
| `sample_image.py` | Generates a PNG grid from a checkpoint, with a choice of classes, steps and guidance scale. For video checkpoints it also writes one GIF per clip (`--gif_dir`) |
| `prepare_video.py` | Builds a "moving digits" video set: MNIST digits bouncing on a 32x32 canvas for 8 frames (`data_video/moving_digits.npz`) |
| `video.py` | Frame helpers: splits clips into frames, saves frame grids and GIFs |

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

## Video

A video is a clip of T grayscale frames, stored as T channels. The same U-Net and
training loop handle it: `--frames T` tells the trainer and sampler how the channels
split into frames. The clips in the data are 32x32, 8 frames, labelled with the digit.

```bash
python -m diffusion.prepare_video --clips 20000 --frames 8 --out data_video/moving_digits.npz
python -m diffusion.train_image --data data_video/moving_digits.npz --frames 8 \
  --ch 128 --steps 100000 --out checkpoints_video
python -m diffusion.sample_image --ckpt checkpoints_video/last.pt --out clips.png \
  --per_class 4 --gif_dir clips_gif --guidance 2
```

Limits, stated plainly:

- The model has no temporal layers. Frames are just input channels, so it learns motion
  only from what the 2-D network can pick up across channels. It works for simple, regular
  motion like bouncing digits, and it will not produce real-world video.
- The clip length is fixed when the model is trained.
- The dataset is synthetic. It tests that the pipeline learns motion, not that it can
  generate natural video.
- Next steps for real video would be factorized space-time attention or 3-D convolutions,
  a larger and real dataset, and a video VAE to compress frames first.

Tests (CPU, a few seconds): `python -m unittest tests.test_diffusion -v`

## Status

- Code paths tested: U-Net shapes, schedules, a loss that goes down, DDIM sampling,
  clip-to-frame splitting, moving-digit generation, and 60-step CPU training runs for both
  image and video that write checkpoints and samples (grids and GIFs).
- Not yet trained to useful quality. The sample quality and training time on a GPU
  have not been measured here.
