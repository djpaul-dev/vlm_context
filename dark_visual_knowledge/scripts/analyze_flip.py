"""Does the dark/lost call predict the answer? (CPU; reads analyze_darklost.py output.)

Within the push set, P(flip | dark) vs P(flip | lost), where flip = L(caption) > 0, overall and within
L0 bins (the boundary confound: items near 0 flip more easily and may also be harder to decode).
Also the mean final L for dark vs lost. Photo-clustered bootstrap CIs on the difference.
Writes readout/flip_by_call.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvk.common import OUT_ROOT, config  # noqa: E402
from dvk.stats import boot_ci  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    d = OUT_ROOT / config.MODEL_SLUG / a.name / "readout"
    hl = json.load(open(d / "headline.json"))
    I = pd.read_csv(d / "item_calls_x.csv.gz")
    I = I[I.push].rename(columns={f"call_{hl['layer']}": "call"})
    I = I[I.call.isin(["dark", "lost"])].copy()
    I["flip"] = (I.L1 > 0).astype(float)
    I["pair"] = I.source + "/" + I.variant + "/" + I.cond
    rows = []
    groups = [("ALL", "all", I)] + [(p, "all", g) for p, g in I.groupby("pair")] + \
             [("ALL", str(b), g) for b, g in I.groupby("L0bin", observed=True)]
    for pair, b, g in groups:
        if g.call.nunique() < 2:
            continue
        r = dict(pair=pair, L0bin=b, n_dark=int((g.call == "dark").sum()), n_lost=int((g.call == "lost").sum()))
        for c in ("dark", "lost"):
            x = g[g.call == c]
            r[f"pflip_{c}"] = x.flip.mean()
            r[f"meanL1_{c}"] = x.L1.mean()
            r[f"meanL0_{c}"] = x.L0.mean()
        est, lo, hi = boot_ci(g, lambda z: z[z.call == "lost"].flip.mean() - z[z.call == "dark"].flip.mean(), n=a.nboot)
        r.update(diff_lost_minus_dark=est, lo=lo, hi=hi)
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(d / "flip_by_call.csv", index=False)
    print(f"probe x layer {hl['layer']}, push set, all splits")
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
