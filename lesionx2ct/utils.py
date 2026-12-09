"""Small helpers shared by every command: configuration, logging, seeding, devices, files."""
import copy
import json
import os
import random
import sys
import time

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------------------ logging
def log(*args):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *args, flush=True)


def fail(message):
    print(f"error: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)


# ------------------------------------------------------------------------------------------------ config
def _parse_value(text):
    """Parse a command-line override value with YAML rules (numbers, booleans, lists, null)."""
    return yaml.safe_load(text)


def set_by_path(cfg, dotted, value):
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"unknown config key '{dotted}'")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"unknown config key '{dotted}'")
    node[keys[-1]] = value


def deep_update(base, extra):
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path, overrides=()):
    """Load a YAML config. A top-level 'inherit' key names a config (relative to this file) that is loaded first.
    overrides: iterable of 'a.b.c=value' strings; every key must already exist (typos fail loudly)."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = deep_update(load_config(os.path.join(os.path.dirname(os.path.abspath(path)), parent)), cfg)
    for item in overrides or ():
        if "=" not in item:
            raise ValueError(f"override '{item}' must look like key=value")
        key, value = item.split("=", 1)
        set_by_path(cfg, key.strip(), _parse_value(value))
    return cfg


def save_config(cfg, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


# ------------------------------------------------------------------------------------------------ runtime
def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(requested="auto"):
    """'auto' = CUDA if available, else CPU. 'cpu' or 'cuda' force a device."""
    import torch
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        fail("CUDA was requested but no GPU is visible (check --gpu and CUDA_VISIBLE_DEVICES)")
    return torch.device(requested)


def strict_fp32():
    """True FP32 everywhere (no TF32), as in the paper's training recipe; cuDNN autotune off."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


# ------------------------------------------------------------------------------------------------ files
def read_list(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def write_list(items, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(items) + ("\n" if items else ""))


def atomic_torch_save(obj, path):
    """Write to a temporary file first, so an interrupted save never leaves a broken file under the final name."""
    import torch
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)
