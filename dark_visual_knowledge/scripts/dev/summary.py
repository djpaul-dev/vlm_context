"""Print the key readout numbers for one model: best layer per group, x-probe validation at l*."""
import json, sys, pandas as pd
d = sys.argv[1]
A = pd.read_csv(f'{d}/probe_auc.csv')
for g, a in A.groupby('group'):
    b = a.loc[a.auc_val.idxmax()]
    print(f"{g:7s} best layer {int(b.layer):2d} val {b.auc_val:.3f} test {b.auc_test:.3f} shuffled {b.auc_val_shuffled:.3f} n_train {int(b.n_train)} n_val {int(b.n_val)}")
print(A.pivot_table(index='layer', columns='group', values='auc_val').iloc[::3].round(3).to_string())
hl = json.load(open(f'{d}/headline.json'))
V = pd.read_csv(f'{d}/validation.csv')
for g in ('x', 'last', 'suffix'):
    gb = A[A.group == g]; l = int(gb.loc[gb.auc_val.idxmax(), 'layer'])
    v = V[(V.group == g) & (V.layer == l)]
    print(f"--- validation, group {g} layer {l} (frac called present)")
    print(v.pivot_table(index='set', columns='split', values=['frac_called_present', 'n']).round(3).to_string())
for g in ('img', 'box'):
    gb = A[A.group == g]
    if len(gb) == 0: continue
    l = int(gb.loc[gb.auc_val.idxmax(), 'layer'])
    v = V[(V.group == g) & (V.layer == l) & (V.split == 'all')]
    print(f"--- validation, group {g} layer {l}, all splits"); print(v[['set', 'n', 'frac_called_present']].round(3).to_string(index=False))
