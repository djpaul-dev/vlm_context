"""Paths and constants. Large files live in scratch, never in the git repo."""
import os
from pathlib import Path

SCRATCH = Path(os.environ.get("CAPSWAY_SCRATCH", "/insomnia001/depts/free/users/dp3449/caption-sway"))
DATA_DIR = SCRATCH / "data"
IMG_DIR = DATA_DIR / "images"
CLAIMS = DATA_DIR / "claims.jsonl"
ITEMS = DATA_DIR / "items.jsonl"
MODEL_ID = os.environ.get("CAPSWAY_MODEL", "Qwen/Qwen3-VL-4B-Instruct")
MODEL_SLUG = MODEL_ID.split("/")[-1].lower()
OUT_DIR = Path(os.environ.get("CAPSWAY_OUT", SCRATCH / "outputs" / MODEL_SLUG))  # one folder per model

DATASET_REPO = "DJPAUL25/fsa-owi-caption-claims"
DATASET_REVISION = "20ce6a55abda6dead23af8733dd7522246604ce9"  # pinned for reproducibility

SYSTEM_PROMPT = "Answer with yes or no."
SEED = 0

# Caption conditions, in display order. "none" = image + question, no caption line.
# "asserted" = "There is a X." (true for present items, FALSE for absent ones: the yes/no
# analogue of the misaligned prompts in Rudman et al., ACL 2026).
CONDITIONS = ["none", "visual", "inferable", "unrelated", "nonvisual", "answer", "asserted"]

# Question wordings. "exist" is the original neutral wording.
WORDINGS = ["exist", "visible_def", "visible_indef", "see", "contain", "tag"]
