"""Choosing where the extractor's model runs: MLX, a GPU, or the CPU.

    backend = "mlx"                          -> mlx (Apple Silicon only)
    backend = "gguf":
      device = "cpu"                         -> cpu
      llama.cpp built without GPU support    -> cpu
      Apple Silicon                          -> metal, every layer offloaded
      a CUDA GPU with enough memory FREE     -> that GPU (llama.cpp offload)
      otherwise                              -> cpu
    any other backend                        -> no local model

MLX is never chosen on its own: it is a backend, picked in the config.
`device = "gpu"` refuses to start where "auto" would fall back to the CPU.

"GPU found" is not "GPU available". A box serving another model can have every
card nearly full; taking memory from that server, or failing with out-of-memory
halfway through a load, is worse than running on the CPU. So the check is free
memory against `gpu_min_free_mb`, read from nvidia-smi, never mere presence.

The choice is reported -- in the daemon's hello and status -- rather than
assumed. llama-cpp-python's own default is no offload at all, and it warns
about nothing; a figure taken at that default is off by an order of magnitude.
"""

import platform
import shutil
import subprocess
import sys


def apple_silicon():
    return sys.platform == "darwin" and platform.machine() == "arm64"


def mlx_available():
    if not apple_silicon():
        return False
    try:
        import mlx.core  # noqa: F401
        return True
    except Exception:
        return False


def cuda_free_mb():
    """[(gpu index, free MB)] from nvidia-smi, or [] when there is none."""
    tool = shutil.which("nvidia-smi")
    if not tool:
        return []
    try:
        output = subprocess.run(
            [tool, "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
    except Exception:
        return []
    out = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            try:
                out.append((int(parts[0]), int(float(parts[1]))))
            except ValueError:
                continue
    return out


def llama_supports_gpu():
    try:
        import llama_cpp
        return bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:
        return False


class Placement:
    def __init__(self, device, n_gpu_layers=0, main_gpu=0, reason=""):
        self.device = device            # "mlx" | "cuda:N" | "metal" | "cpu"
        self.n_gpu_layers = n_gpu_layers
        self.main_gpu = main_gpu
        self.reason = reason

    def to_json(self):
        return {"device": self.device, "n_gpu_layers": self.n_gpu_layers,
                "main_gpu": self.main_gpu, "reason": self.reason}

    def __repr__(self):
        return f"<Placement {self.device} ({self.reason})>"


def choose(backend, preference="auto", gpu_min_free_mb=6000, free=None,
           supports_gpu=None):
    """Where to run. `free` and `supports_gpu` are injectable for tests."""
    if backend == "mlx":
        if not apple_silicon():
            raise RuntimeError("backend = \"mlx\" needs Apple Silicon")
        return Placement("mlx", reason="Apple Silicon")
    if backend != "gguf":
        return Placement("none", reason=f"backend {backend} runs no local model")

    if preference == "cpu":
        return Placement("cpu", reason="device = cpu")

    gpu_ok = llama_supports_gpu() if supports_gpu is None else supports_gpu
    if not gpu_ok:
        if preference == "gpu":
            raise RuntimeError("device = \"gpu\" but this llama-cpp-python build has no GPU "
                               "support (rebuild with CMAKE_ARGS=\"-DGGML_CUDA=on\")")
        return Placement("cpu", reason="llama.cpp built without GPU support")

    if apple_silicon():
        return Placement("metal", n_gpu_layers=-1, reason="Apple Silicon (Metal)")

    cards = cuda_free_mb() if free is None else free
    if not cards:
        if preference == "gpu":
            raise RuntimeError("device = \"gpu\" but nvidia-smi reports no GPU")
        return Placement("cpu", reason="no CUDA GPU found")
    index, most = max(cards, key=lambda card: card[1])
    if most < gpu_min_free_mb:
        if preference == "gpu":
            raise RuntimeError(f"device = \"gpu\" but the emptiest GPU has {most} MB free, "
                               f"below gpu_min_free_mb = {gpu_min_free_mb}")
        return Placement("cpu", reason=f"emptiest GPU has {most} MB free, "
                                       f"below {gpu_min_free_mb} MB")
    return Placement(f"cuda:{index}", n_gpu_layers=-1, main_gpu=index,
                     reason=f"GPU {index} has {most} MB free")
