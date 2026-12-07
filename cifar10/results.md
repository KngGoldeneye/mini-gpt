# CIFAR-10 class-conditional diffusion: CPU training results

## Run
- Command: `python3 -m diffusion.train_image --data data_image/cifar10_train.npz --ch 32 --ch_mult 1,2,2 --attn_res 16 --batch 32 --lr 5e-4 --warmup 200 --ema 0.999 --minutes 60 --log_every 200 --sample_every 2000 --ckpt_every 500 --out checkpoints_image`
- Model: 1.63M parameters (U-Net, base 32 channels, multipliers 1,2,2, attention at 16x16)
- Hardware: 4 CPU cores, no GPU
- Data: CIFAR-10 train split, 50,000 images (`diffusion/prepare_cifar.py`)
- Wall-clock: stopped by `--minutes 60` at 60.0 min (started about 02:33 UTC, finished 03:33 UTC)
- Steps reached: **9,394** (about 2.6 steps/s on average)

## Loss
- The log reports the loss of a single batch every 200 steps, so it is noisy.
- Last logged values: step 9000 = 0.0628, step 9200 = 0.0607.
- Typical range over the last 4,000 steps: about 0.06 to 0.066.
- Early values: step 200 = 0.496, step 400 = 0.090.
- The loss plateaued early and drifted only slightly afterwards. It is a noisy per-batch value, not a validation metric.

## Samples
- Command: `python3 -m diffusion.sample_image --ckpt checkpoints_image/last.pt --out samples/cifar10_grid.png --per_class 8 --steps 50 --guidance 2 --raw_out samples_raw.npz`
- Grid: `samples/cifar10_grid.png`. One row per class (0 to 9, airplane through truck), 8 samples per row.
- What it shows, honestly: the samples are not recognisable CIFAR-10 objects. Most are saturated colour fields with high-frequency noise or swirling texture. A few cells have smoother colour blobs, and some rows have a faint centre-of-frame shape, but none reads clearly as an airplane, car, animal or truck. The classes do not visibly differ from each other.
- Conclusion: after about 9,400 steps at this size on CPU, the model has learned colour and rough texture statistics but not object shapes. The output does not look good, and this run should not be read as a working CIFAR-10 generator.

## Limits of this run
- 1.63M parameters, not the 20M default. The default is not trainable on CPU in an hour.
- About 9,400 steps at batch 32 is roughly 6 epochs. Diffusion models on CIFAR-10 usually need hundreds of thousands of steps.
- Intermediate sample grids were written at steps 2000, 4000, 6000, 8000 and 9394 (in `checkpoints_image/`, not committed).
- No FID or other quantitative evaluation was run.

## Resumed run (overnight, to step 117,066)
- Resumed from the step-9,394 checkpoint with the same settings, run for 745 minutes on CPU, ending at **117,066 steps** (about 2.2 steps/s on average, with slowdowns to about 1.9 steps/s).
- Logged loss over the resumed run stayed between about 0.055 and 0.066 (single-batch values). It did not clearly fall further after about 20k steps, so more steps alone did not lower the loss.
- Final grid: `samples/cifar10_grid_step117k.png` (same sampling settings: 50 DDIM steps, guidance 2, 8 per class).
- Honest description: compared with the 9.4k grid, several cells now show clearer silhouettes. Some look like vehicles (red and blue cars or trucks in the automobile and truck rows), and some look like animal shapes on green backgrounds, which could be horses or deer. Most cells are still textured noise or colour fields. The classes are still not reliable: an animal-looking silhouette does not reliably land in the animal rows. This is a partial improvement, not a working CIFAR-10 generator.
- Checkpoints are committed hourly to `cifar10/checkpoints/last.pt` at the user's request (each ~20 MB; the git history is now several hundred MB).

## Decay run (dropout 0, cosine LR decay to zero, to step 160,256)
- Resumed from step 117,066 with `--resume_dropout 0 --decay --minutes 285`. Dropout was set to 0 and the learning rate cosine-decayed from 5e-4 to about zero over the 285 minutes.
- Logged loss stayed between about 0.055 and 0.060 (single-batch values), so the decay did not clearly lower the loss. It ended with the learning rate near zero.
- Final grid: `samples/cifar10_grid_step160k_g3.png` (50 DDIM steps, guidance 3, 8 per class).
- Honest description: compared with the 117k guidance-3 grid, more cells look like objects. Horse silhouettes are clearer, several automobiles and trucks are recognisable as vehicles, and some ship cells look like boats on water. Many cells are still blurry blobs or noise, and some classes are confused with each other. This is the best grid from the run, but it is still not a reliable CIFAR-10 generator.

## v2 run (64 channels, min-SNR γ=5, EMA 0.9999, cosine LR decay), to step 35,063
- Fresh start, 6.48M parameters, batch 32, LR 5e-4 with the decay ending near zero. Dropout 0.1 (default; v2 did not set it to 0).
- Ran 14h, stopped at a 7am PST limit. The run was restarted from checkpoints at steps 5,000 and 19,000 after container restarts and a deliberate end-time change; the restarts lost about 200 steps each time.
- Logged loss stayed between about 0.024 and 0.028 (single-batch values). Min-SNR weighting changes the loss scale, so it can't be compared directly with the earlier runs. The learning rate reached about zero by the end.
- Final grid: `samples/cifar10_grid_v2_step35k_g3.png` (50 DDIM steps, guidance 3, 8 per class).
- Honest description: this is the best grid from any run. Most rows show recognisable objects: airplanes against sky, cars and trucks, birds, cats, deer, dogs, frogs, horses, and boats on water. Some cells are still soft or blurry, and a few classes are confused with neighbours, but the shapes read as the right kind of object.
- Caveat: this run changed several things at once (wider model, min-SNR, EMA, decay, and more steps relative to run 1), so the gain can't be attributed to any one of them. One grid is also a single draw.
