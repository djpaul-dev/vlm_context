"""Run a scale script on CPU for a code-path smoke test: python scale/cpu_smoke.py scale/x.py args..."""
import runpy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dvk.common as C  # noqa: E402

_orig = C.YesNoScorer.__init__


def _init(self, model_id=None, device="cuda", dtype=torch.bfloat16):
    _orig(self, model_id or C.config.MODEL_ID, device="cpu", dtype=torch.float32)


C.YesNoScorer.__init__ = _init
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
