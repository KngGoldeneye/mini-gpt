# Video diffusion: continued training from step 4,500

## Run
- Starting step: 4,500 (checkpoint `checkpoints_video/last.pt`, committed as `67004f7`)
- Final saved step: 9,250 (last checkpoint written; committed as `4e9bbba`)
- Last logged step: 9,400 (loss 0.0273). The run stopped before step 9,500, so the 9,250 checkpoint is the final one.
- Time: the first 60-minute block ran 03:55 to about 04:55 UTC. Later blocks ran under the hourly driver. The log has no timestamps after that, and the run was no longer running when checked at 17:51 UTC, so the stop time is unknown. It was planned to run until 9:15 am PST (17:15 UTC).
- Why it stopped: the processes were gone with no completion or error line in the log, and the clock had jumped from 04:28 to 17:51 UTC. This suggests the container was suspended and the job was lost. It was not a clean finish.
- Settings: `--ema 0.999 --lr 5e-4 --batch 32 --frames 8`. The checkpoint's stored config is 1.63M parameters (`ch 32`), so the model architecture did not change.
- Training loss (per-batch values from the log): 0.0352 at step 4,600, 0.0338 at 5,000, 0.0280 at 9,000, 0.0273 at 9,400. This is a single-batch value, not a smoothed average.

## Samples (`samples/video_grid_continued.png`, `samples/video_gifs_continued/`)
Sampled from the step-9,250 checkpoint with 50 DDIM steps and guidance 2. Each row is one digit class (0 to 9), with four clips per class and eight frames per clip.

Honest description:
- Most frames still carry strong speckled noise. The samples are not clean.
- Many frames show bright, thin strokes and blob shapes that are roughly digit-like. Some rows show ring-like shapes (0-like) and near-vertical strokes (1-like).
- No clip is clearly a readable digit across its frames.
- Motion across frames is not clearly coherent. Shapes change between frames, but do not consistently move the way a bouncing digit should.
- Loss is still going down slowly, so more training would probably help, but the samples show the model is far from producing recognisable moving digits.

## Limits
- The model has no temporal layers. Frames are input channels, as stated in `diffusion/README.md`.
- The dataset is synthetic (moving MNIST digits on 32×32 canvases).
- Only one run; no held-out evaluation was done.
