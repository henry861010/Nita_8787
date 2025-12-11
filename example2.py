import numpy as np
import pandas as pd
from merge import merge_compustat_trucost, get_treat_post, clean_bny_table

path = "~/Downloads"
df_c = pd.read_csv(f"{path}/compustat.csv")   # or read_parquet, etc.
df_t = pd.read_csv(f"{path}/trucost.csv")
df_b = pd.read_csv(f"{path}/bny.csv")   # (ISIN, year_dr)

print(f"[Filter BNY]")
df_b, remain_count, missing_count, duplicate_count = clean_bny_table(df_b)
print(f"  The number of row missing ISIN: {missing_count} ({100 * missing_count / len(df_b)})%")
print(f"  The number of duplicat row {duplicate_count} ({100 * duplicate_count / len(df_b)})%")
print("")

print(f"[Merge compustat & trucost]")
df_m, miss_c, miss_t = merge_compustat_trucost(df_c, df_t)
df_m_flagged, treat, post = get_treat_post(df_b, df_m)
print(f"  Total Row: {len(df_m)}")
print(f"  Row miss col from compustat: {miss_c.sum()} ({miss_c.sum()/len(df_m)}%)")
print(f"  Row miss col from Miss on trucost: {miss_t.sum()} ({miss_t.sum()/len(df_m)}%)")

print("")
print("[Result]")
#print(df_m_flagged)