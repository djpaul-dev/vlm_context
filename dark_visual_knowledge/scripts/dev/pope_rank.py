"""Rank each learned steering direction on POPE among its 10 same-norm random draws (LOG 2026-12-19 rules).
Reads runs/<model>/pope/{adv,adv_rand10}/summary.csv; writes runs/pope_rank.csv."""
from pathlib import Path
import pandas as pd
RUNS = Path(__file__).resolve().parents[2] / "runs"
out = []
for m in ("qwen3-vl-4b-instruct", "qwen3-vl-8b-instruct", "gemma-4-e4b-it", "internvl3-8b-hf"):
    p = RUNS / m / "pope" / "adv_rand10" / "summary.csv"
    if not p.exists():
        print("missing", m); continue
    A, R = (pd.read_csv(RUNS / m / "pope" / n / "summary.csv").set_index("cfg") for n in ("adv", "adv_rand10"))
    base_gap = (A.loc["base"] - R.loc["base"]).drop("n").abs().max()
    for cfg in [c for c in A.index if c.split(":")[0] in ("push", "conf")]:
        d, l, a = cfg.split(":")
        pre = "rand" if d == "push" else "randc"
        rr = R.loc[[f"{pre}{s}:{l}:{a}" for s in range(1, 11)]]
        x = A.loc[cfg]
        rank = lambda c: 1 + int((rr[c] < x[c]).sum())  # 1 = lowest = best; ties count for the learned direction  # noqa: E731
        out.append(dict(model=m, cfg=cfg, base_yes=A.loc["base"].yes_absent_false_cap, yes=x.yes_absent_false_cap, rand_yes_min=rr.yes_absent_false_cap.min(),
                        rand_yes_med=rr.yes_absent_false_cap.median(), rand_yes_max=rr.yes_absent_false_cap.max(), rank_yes=rank("yes_absent_false_cap"),
                        shift=x.shift_absent, rand_shift_min=rr.shift_absent.min(), rand_shift_med=rr.shift_absent.median(), rank_shift=rank("shift_absent"),
                        acc=x.acc_none, rand_acc_min=rr.acc_none.min(), rand_acc_max=rr.acc_none.max(), true_yes=x.yes_present_true_cap,
                        rand_true_min=rr.yes_present_true_cap.min(), rand_true_max=rr.yes_present_true_cap.max(),
                        beats_chance=rank("yes_absent_false_cap") == 1 and x.acc_none >= rr.acc_none.min(), base_gap=base_gap))
T = pd.DataFrame(out)
T.to_csv(RUNS / "pope_rank.csv", index=False)
pd.set_option("display.width", 250)
print(T.round(3).T.to_string())
