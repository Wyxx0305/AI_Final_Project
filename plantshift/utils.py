import json
import os
import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Both can be moved with environment variables (e.g. data on Colab's local disk).
DATA_ROOT = Path(os.environ.get("PLANTSHIFT_DATA", PROJECT_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("PLANTSHIFT_OUTPUT", PROJECT_ROOT / "outputs"))
SPLIT_DIR = DATA_ROOT / "splits"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)
