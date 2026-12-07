# Caption-conditioned shape video: training results

## Run summary

| Item | Value |
|---|---|
| Starting step | 0 (fresh model) |
| Final step | 9000 (`checkpoints_text_video/last.pt`) |
| Wall time | Started 03:06 UTC, 7 Dec 2026. Trainer ran until about 04:14 UTC, then the container restarted. Resumed from the step-8500 checkpoint at 04:30 UTC, and the trainer stopped again at about 04:35 UTC. |
| Trainer CPU time | about 72 minutes in total, short of the 75-minute target and far short of the run to 15:00 UTC that was requested |
| Final loss | 0.0268 (average over steps 8800–9000, from `logs_text_video.txt`) |
| Model | 1.68M parameters, caption-conditioned UNet, 8 frames of 32×32 |
| Data | 10,000 synthetic clips (colour × shape × direction, 4 × 3 × 4 = 48 combinations) |

The run did not finish as planned. The first 75-minute run was supposed to end at about 04:21 UTC. Its process was killed by a container restart, and no time-limit line was logged. A continuation to 15:00 UTC was set up but was killed by a second restart at about 04:35 UTC. The log has no `time limit` or `Traceback` line for either stop, so the cause is not confirmed. The hourly checkpoint commit loop never ran, so no hourly checkpoints were committed.

## Caption match rates

Evaluation used all 48 colour/shape/direction combinations, with 4 clips each (192 clips), 50 sampling steps, from `checkpoints_text_video/last.pt` at step 9000.

```
guidance 1: color 28.1%, shape 34.4%, direction 28.1%, all 3.6%
guidance 2: color 27.1%, shape 35.4%, direction 28.1%, all 2.6%
guidance 3: color 27.1%, shape 35.4%, direction 30.7%, all 2.1%
```

Chance levels are 25% for colour (4 options), 33% for shape (3 options), 25% for direction (4 options), and 2.1% for all three (1 in 48).

The scores are at or only slightly above chance on every attribute, and guidance scale made little difference. This is the main result: the model did not learn to follow captions in this run.

## Honest description of the samples

I looked at `samples/text_video_all.png` (guidance 2). Each row is one clip, with its 8 frames side by side.

- The frames look like coloured noise on a textured background, with a faint bright spot in the middle of many frames.
- I could not reliably see distinct circles, squares or triangles, or consistent motion in a direction.
- Background colours are varied across clips and don't obviously match the caption colour.
- The samples look like an early, under-trained diffusion output, not a working caption-conditioned video model.

The training loss (0.027) shows the model fits the denoising objective, but the match rates show it is not using the caption to control colour, shape or direction.

## What the scores measure, and their limits

- The scores come from `parse_clip` and `score_clips` in `diffusion/text_video.py`. They measure only three attributes: colour, shape and direction. They do not measure image quality, frame consistency or speed.
- `parse_clip` reads clean renders with 100% accuracy. These are noisy generated clips, so the parser may fail or misread some of them. Some of the low scores may therefore come from the parser and not the model. I did not check this separately.
- The sample size is small: 4 clips per combination, 192 in total.

## Artefacts

- `samples/text_video_all.png`: guidance 2 grid
- `samples/text_video_g1.png`, `samples/text_video_g3.png`: guidance 1 and 3 grids
- `samples/text_video_gifs/`, `samples/text_video_gifs_g1/`, `samples/text_video_gifs_g3/`: GIFs
- `checkpoints_text_video/last.pt`: step-9000 checkpoint (force-added)
- `logs_text_video.txt`: training log (not committed; it is excluded by `.gitignore`)
