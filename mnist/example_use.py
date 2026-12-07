import torch
from diffusion.gaussian import Diffusion
from diffusion.unet import UNet, UNetConfig
from mnist.classifier import load_classifier, predict_proba

# 1. Load the diffusion model and the classifier
ck = torch.load("checkpoints_mnist/last.pt", map_location="cpu")
cfg = UNetConfig.from_dict(ck["model_cfg"])
model = UNet(cfg); model.load_state_dict(ck["model"]); model.eval()
diff = Diffusion(T=ck["diffusion"]["T"], schedule=ck["diffusion"]["schedule"])
clf = load_classifier("checkpoints_mnist/classifier.pt")

# 2. Ask for 8 samples of digit 3 and 8 samples of digit 7
labels = torch.tensor([3] * 8 + [7] * 8)
g = torch.Generator().manual_seed(0)
x = diff.sample(model, labels, (16, 1, 28, 28), steps=50, guidance=2.0, generator=g)
images01 = (x + 1) / 2                      # diffusion output is in [-1, 1]

# 3. Score with the classifier
probs = predict_proba(clf, images01)        # (16, 10)
pred = probs.argmax(1)
for i, (want, got, p) in enumerate(zip(labels.tolist(), pred.tolist(), probs.max(1))):
    print(f"sample {i:2d}: asked {want}, classifier says {got} ({p:.2f})")
print(f"match rate: {(pred == labels.numpy()).mean():.2f}")
