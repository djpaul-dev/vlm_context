"""Push-back: every stage on a few cases in one GPU job, in the separate folder runs/<model>/pushback_smoke/.
All candidates pass the gate here, so that all code runs. The numbers have no meaning."""
import os
import shutil
import sys

os.environ["PUSHBACK_SMOKE"] = "1"   # before the import of pushback_lib

import analyze_pushback  # noqa: E402
import neuron_attr  # noqa: E402
import path_patch  # noqa: E402
import pushback_ablate  # noqa: E402
from pushback_lib import config, out_dir  # noqa: E402


def main():
    bs = sys.argv[sys.argv.index("--batch-size") + 1] if "--batch-size" in sys.argv else "8"
    shutil.rmtree(out_dir())  # only the smoke folder: always start from nothing
    for mod, *args in ((pushback_ablate, "--stage", "means"), (pushback_ablate, "--stage", "check", "--batch-size", bs),
                       (pushback_ablate, "--stage", "ablate", "--split", "val", "--batch-size", bs),
                       (pushback_ablate, "--stage", "ablate", "--split", "test", "--batch-size", bs), (analyze_pushback, "--stage", "gate"),
                       (neuron_attr, "--stage", "attr"), (neuron_attr, "--stage", "swap", "--batch-size", bs),
                       (path_patch, "--stage", "blocks", "--batch-size", bs), (path_patch, "--stage", "heads", "--batch-size", bs),
                       (path_patch, "--stage", "final", "--batch-size", bs), (analyze_pushback, "--stage", "report")):
        print(f"\n#### {mod.__name__} {' '.join(args)}", flush=True)
        sys.argv = [mod.__name__, *args]
        mod.main()  # a failed stage ends the job
    print(f"PUSHBACK_SMOKE OK {config.MODEL_SLUG}: all stages ran", flush=True)


if __name__ == "__main__":
    main()
