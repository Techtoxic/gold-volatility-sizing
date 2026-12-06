"""Load the project settings from configs/config.yaml and turn relative paths into absolute ones.

Why: every command reads the same file, so dates, thresholds and seeds live in one place and can be cited.
"""

from pathlib import Path
import random

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path=DEFAULT_CONFIG):
    """Read the YAML config and return it as a dict. Paths under `paths` become absolute `Path` objects."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {name: PROJECT_ROOT / rel for name, rel in cfg["paths"].items()}
    return cfg


def set_seeds(seed):
    """Fix the random seeds of python, numpy and (if installed) torch so runs repeat exactly.

    LightGBM takes its seed as a model parameter; the model code passes `cfg["seed"]` there.
    """
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
