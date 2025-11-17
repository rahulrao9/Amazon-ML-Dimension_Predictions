import pandas as pd
import glob

files = sorted(glob.glob("stage1_part*.csv"))
df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
df.to_csv("stage1_train.csv", index=False)
print("Saved → stage1_train.csv")

files = sorted(glob.glob("non_dim_part*.csv"))
df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
df.to_csv("non_dim_train.csv", index=False)
print("Saved → non_dim_train.csv")