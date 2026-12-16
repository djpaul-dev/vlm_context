"""Step 6: rerun an original vlm_context script for Gemma with eager attention, without editing it.

Importing dvk.common with DVK_ATTN=eager wraps the model loader (see dvk/common.py), then the original
script runs unchanged from ~/vlm_context/scripts. Pass --out to a folder under dark_visual_knowledge/runs/.
  python scripts/rerun_eager.py run.py --exp erase --out runs/eager_rerun/gemma-4-12b-it
"""
import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault("DVK_ATTN", "eager")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dvk.common  # noqa: E402,F401  (applies the attention wrapper)
from dvk.common import VLMCTX  # noqa: E402

script = VLMCTX / "scripts" / sys.argv[1]
sys.argv = [str(script)] + sys.argv[2:]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
