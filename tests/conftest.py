"""Keep pipeline tests off the W&B network."""

from __future__ import annotations

import os

os.environ["WANDB_MODE"] = "disabled"
