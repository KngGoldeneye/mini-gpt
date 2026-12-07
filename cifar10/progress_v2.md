# CIFAR-10 v2 training progress (64ch, min-SNR 5, EMA 0.9999, LR decay)

Updated: 2026-12-06 18:39 PST (Pacific)

```
data: (50000, 3, 32, 32), 10 classes, frames 1, device cpu
model: 6.48M params, config {'img_size': 32, 'in_ch': 3, 'ch': 64, 'ch_mult': [1, 2, 2], 'num_res': 2, 'attn_res': [16], 'dropout': 0.1, 'num_classes': 10}
step 200 loss 0.2776 lr 5.00e-04 0.80 it/s
step 400 loss 0.0331 lr 5.00e-04 0.84 it/s
step 600 loss 0.0309 lr 5.00e-04 0.86 it/s
step 800 loss 0.0311 lr 5.00e-04 0.84 it/s
step 1000 loss 0.0294 lr 4.99e-04 0.84 it/s
step 1200 loss 0.0295 lr 4.99e-04 0.90 it/s
step 1400 loss 0.0287 lr 4.99e-04 0.87 it/s
```
