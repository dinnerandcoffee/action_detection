from __future__ import annotations
import os
import random
import yaml
import numpy as np
import torch

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def pick_train_or_val(val_ratio: float) -> str:
    return "val" if random.random() < val_ratio else "train"
