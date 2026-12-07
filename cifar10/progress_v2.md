# CIFAR-10 v2 training progress (64ch, min-SNR 5, EMA 0.9999, LR decay)

Updated: 2026-12-07 01:15 PST (Pacific)

```
step 18200 loss 0.0254 lr 3.19e-04 0.84 it/s
step 18400 loss 0.0253 lr 3.15e-04 1.06 it/s
step 18600 loss 0.0255 lr 3.11e-04 1.04 it/s
step 18800 loss 0.0253 lr 3.08e-04 1.06 it/s
step 19000 loss 0.0258 lr 3.04e-04 1.09 it/s
step 19200 loss 0.0255 lr 3.01e-04 1.09 it/s
=== restart after container reset Mon Dec  7 00:45:55 PST 2026
data: (50000, 3, 32, 32), 10 classes, frames 1, device cpu
model: 6.48M params, config {'img_size': 32, 'in_ch': 3, 'ch': 64, 'ch_mult': [1, 2, 2], 'num_res': 2, 'attn_res': [16], 'dropout': 0.1, 'num_classes': 10}
step 19200 loss 0.0255 lr 3.00e-04 0.78 it/s
step 19400 loss 0.0250 lr 3.00e-04 0.75 it/s
step 19600 loss 0.0251 lr 2.99e-04 0.75 it/s
step 19800 loss 0.0262 lr 2.98e-04 0.69 it/s
step 20000 loss 0.0253 lr 2.97e-04 0.68 it/s
step 20200 loss 0.0257 lr 2.96e-04 0.68 it/s
```
