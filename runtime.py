"""
Shared settings for every script: where the data is, where checkpoints go, and
which device to use. Defaults work locally; point them elsewhere (e.g. Google
Drive on Colab) with a command-line flag or an environment variable.

  data directory   --data_dir  or MINI_GPT_DATA_DIR   (default: data)
  output directory --out_dir   or MINI_GPT_OUT_DIR    (default: checkpoints)
  device           --device    or MINI_GPT_DEVICE     (default: auto = cuda > tpu > mps > cpu)

--device accepts auto, cuda, tpu (or xla), mps, cpu, or a torch device string
such as cuda:1. TPUs are used through PyTorch/XLA (the torch_xla package).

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


# ---------------------------------------------------------------- PyTorch/XLA (TPU)
def xla():
    """The torch_xla.core.xla_model module, or None if PyTorch/XLA isn't installed."""
    try:
        import torch_xla.core.xla_model as xm
        return xm
    except Exception:          # not installed, or installed without a usable backend
        return None


def _xla_device():
    import torch_xla
    if hasattr(torch_xla, "device"):                  # torch_xla >= 2.5
        return torch_xla.device()
    return xla().xla_device()


def _xla_hardware(dev):
    xm = xla()
    try:
        return xm.xla_device_hw(dev)                  # "TPU", "CPU", "CUDA", ...
    except Exception:
        return os.environ.get("PJRT_DEVICE", "XLA")


def tpu_available():
    """True if PyTorch/XLA is installed and its device is a real TPU."""
    if xla() is None:
        return False
    try:
        return _xla_hardware(_xla_device()) == "TPU"
    except Exception:
        return False


def is_xla(dev):
    return getattr(dev, "type", None) == "xla"


def device(arg=None):
    """auto picks CUDA, then a TPU (via PyTorch/XLA), then Apple MPS, then CPU."""
    choice = (arg or os.environ.get("MINI_GPT_DEVICE") or "auto").lower()
    if choice in ("tpu", "xla"):
        if xla() is None:
            raise SystemExit("--device tpu needs PyTorch/XLA: pip install 'torch_xla[tpu]' "
                             "(the version must match your torch version; see colab_setup.md)")
        return _xla_device()
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if tpu_available():
        return _xla_device()
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe(dev):
    if dev.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(dev)})"
    if dev.type == "cpu":
        return f"cpu ({torch.get_num_threads()} threads)"
    if is_xla(dev):
        return f"xla ({_xla_hardware(dev)}, via PyTorch/XLA)"
    return dev.type


def sync(dev):
    """On XLA, cut the lazily-recorded graph here and run it; a no-op elsewhere."""
    if is_xla(dev):
        import torch_xla
        if hasattr(torch_xla, "sync"):                # torch_xla >= 2.6
            torch_xla.sync()
        else:
            xla().mark_step()


# ---------------------------------------------------------------- checkpoints
def to_cpu(obj, _memo=None):
    """Copy every tensor in a (nested) checkpoint to CPU, keeping shared tensors shared
    (e.g. the tied embedding / output weights). Checkpoints are then device-independent:
    saved on CUDA, TPU or CPU, they load anywhere with map_location="cpu"."""
    memo = {} if _memo is None else _memo
    if isinstance(obj, torch.Tensor):
        key = id(obj)
        if key not in memo:
            memo[key] = obj.detach().cpu()
        return memo[key]
    if isinstance(obj, dict):
        out = type(obj)((k, to_cpu(v, memo)) for k, v in obj.items())
        if hasattr(obj, "_metadata"):                 # state_dict version info
            out._metadata = obj._metadata
        return out
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v, memo) for v in obj)
    return obj


def atomic_save(obj, path):
    """Save to a temporary file, then rename over the target. A disconnect mid-write
    (common with Colab + Drive) can't leave a half-written checkpoint. Tensors are
    moved to CPU first, which XLA tensors require and which keeps files portable."""
    obj = to_cpu(obj)
    d = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-", suffix=".pt")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
