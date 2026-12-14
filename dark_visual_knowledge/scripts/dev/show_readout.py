import sys, pandas as pd
d=sys.argv[1]
A=pd.read_csv(f'{d}/probe_auc.csv'); print(A.pivot_table(index='layer',columns='group',values='auc_val').iloc[::3].round(2).to_string()); print("shuffled:"); print(A.pivot_table(index='layer',columns='group',values='auc_val_shuffled').iloc[::6].round(2).to_string())
V=pd.read_csv(f'{d}/validation.csv'); v=V[(V.split=='all')&(V.layer.isin([4,12,16,20,24,30,35,40,47]))]
print(v.pivot_table(index=['group','layer'],columns='set',values='frac_called_present').round(2).to_string())
print(v.groupby('set').n.max())
