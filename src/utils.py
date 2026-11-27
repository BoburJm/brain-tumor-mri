"""Config loading, seeding and environment information."""
import copy
import platform
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path):
    """YAML config; `inherit: other.yaml` loads that file first and overrides it."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "inherit" in cfg:
        base = load_config(path.parent / cfg.pop("inherit"))
        cfg = _merge(base, cfg)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def environment():
    import torchvision
    env = {"python": platform.python_version(), "torch": str(torch.__version__),
           "torchvision": str(torchvision.__version__), "os": platform.platform(),
           "cpu": platform.processor()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env |= {"gpu": str(p.name), "gpu_memory_gb": round(p.total_memory / 2**30, 2),
                "cuda": str(torch.version.cuda), "cudnn": int(torch.backends.cudnn.version())}
    return env
