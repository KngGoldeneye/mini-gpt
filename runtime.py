"""
Shared settings for every script: where the data is, where checkpoints go, and
which device to use. Defaults work locally; point them elsewhere (e.g. Google
Drive on Colab) with a command-line flag or an environment variable.

  data directory   --data_dir  or MINI_GPT_DATA_DIR   (default: data)
  output directory --out_dir   or MINI_GPT_OUT_DIR    (default: checkpoints)
  device           --device    or MINI_GPT_DEVICE     (default: auto = cuda > mps > cpu)

Relative defaults are resolved against the repository folder, so scripts work
from any working directory.
"""
import os
import tempfile

import torch

REPO = os.path.dirname(os.path.abspath(__file__))


def _resolve(path):
    path = os.path.expanduser(path)
    return path if os.path.isabs(path) else os.path.join(REPO, path)


def data_dir(arg=None):
    return _resolve(arg or os.environ.get("MINI_GPT_DATA_DIR") or "data")


def out_dir(arg=None, create=True):
    d = _resolve(arg or os.environ.get("MINI_GPT_OUT_DIR") or "checkpoints")
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def device(arg=None):
    """'auto' picks CUDA, then Apple MPS, then CPU."""
    choice = (arg or os.environ.get("MINI_GPT_DEVICE") or "auto").lower()
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe(dev):
    if dev.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(dev)})"
    if dev.type == "cpu":
        return f"cpu ({torch.get_num_threads()} threads)"
    return dev.type


def atomic_save(obj, path):
    """torch.save to a temporary file, then rename over the target. A disconnect
    mid-write (common with Colab + Drive) can't leave a half-written checkpoint."""
    d = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-", suffix=".pt")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
