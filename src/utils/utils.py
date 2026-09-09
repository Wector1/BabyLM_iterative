import os
import random

import numpy as np
import torch

from src.logger import custom_logger


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    custom_logger.info(f"Global seed set to {seed}")
