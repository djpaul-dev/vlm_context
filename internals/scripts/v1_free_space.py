"""Print the free space in home and stop if it is under a limit (V1 brief section 4: 8 GB; 30 GB before
the 8B download).   python internals/scripts/v1_free_space.py 8"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harness as H  # noqa: E402

need = float(sys.argv[1]) if len(sys.argv) > 1 else H.MIN_FREE_GB
print(f"free in home: {H.require_free_space(need):.1f} GB (limit {need:g} GB); quota {H.quota()}")
