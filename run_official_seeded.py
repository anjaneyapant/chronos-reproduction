import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

script = (
    Path(__file__).resolve().parent
    / "official_chronos"
    / "scripts"
    / "evaluation"
    / "evaluate.py"
)

sys.argv[0] = str(script)
runpy.run_path(str(script), run_name="__main__")
