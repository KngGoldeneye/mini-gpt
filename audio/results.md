# Caption-conditioned audio model: training and evaluation results

## Run

- Starting step: 0 (fresh run, no resume)
- Final step: 3244 (stopped by the 75-minute time limit)
- Wall time: about 75 minutes on 4 CPU cores, no GPU (started 01:25 UTC, finished about 02:40 UTC)
- Final loss: 0.0646 at step 3200, the last logged line (averaged over steps 3101 to 3200). Losses in the last 1000 steps ranged from about 0.061 to 0.066.
- Data: 10,000 synthetic 0.5 s tones at 8 kHz, rendered as 64x64 log-spectrograms. Captions are "a <low|high> <pure|buzzy> tone" (low = 220 Hz, high = 880 Hz; pure = sine, buzzy = odd harmonics).
- Model: 1.67M parameters, cond_dim 128, classifier-free guidance with 10% caption dropout.

## Caption-following scores

Evaluated with 8 samples per caption (32 clips), 50 sampling steps, at three guidance settings:

```
guidance 1: match rate vs prompt: pitch 87.5%, timbre 46.9%, all 40.6%
guidance 2: match rate vs prompt: pitch 93.8%, timbre 59.4%, all 53.1%
guidance 3: match rate vs prompt: pitch 93.8%, timbre 56.2%, all 50.0%
```

What these scores measure: only pitch and timbre, read back from the generated waveform by `parse_wave` in `diffusion/audio.py`. The parser is 100% accurate on clean tones and Griffin-Lim reconstructions of them. It does not measure whether the sound is clean, speech-like, or realistic. Chance level is 50% for pitch and 50% for timbre, so the timbre scores at guidance 1 are near chance, and guidance 2 is only modestly above it.

## Spectrograms (guidance 2)

`samples/audio_guidance_2.png` is a 4 x 8 grid with one row per caption, in the order low pure, low buzzy, high pure, high buzzy.

What it shows, honestly:
- Several samples have clear horizontal bands, which is the kind of structure a tone produces. Band positions differ from sample to sample within a row, so the pitch cue is not consistent across the grid.
- The buzzy rows show multiple stripes in some samples, consistent with harmonics, but the stripe pattern is not consistent enough to call the timbre reliable.
- A large share of samples look like speckle noise or are nearly black. Those cannot carry any pitch or timbre, and they are the main reason the match rates are well below 100%.
- The image alone does not settle pitch. The 93.8% pitch score is what the parser reports, and I did not verify it by inspecting band positions by eye.

In short: the model has learned some tone-like structure, but many samples are noise. The results show partial caption following, not a clean result.

## Files

- `samples/audio_guidance_1.png`, `samples/audio_guidance_2.png`, `samples/audio_guidance_3.png`: spectrogram grids
- `samples/audio_wav_guidance_2/`: 32 WAV files from guidance 2 (8 kHz)
- `checkpoints_audio/last.pt`: final checkpoint (step 3244)
- `logs_audio.txt`: training log (not committed)
