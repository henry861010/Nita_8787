import numpy as np
import pandas as pd
from merge import merge_compustat_trucost, get_treat_post, clean_bny_table

db_b = np.array([
    [None, 1997],
    ["c11111111111", 1997],
    ["c11111111112", 2007],
    ["c11111111113", 1987],
], dtype=object)

db_c = np.array([
    [0, 1996, "c11111111111", 1, 1, 1],
    [0, 1997, "c11111111111", 3, 3, 3],
    [0, 1998, None, 4, 4, 4],
    [1, 1998, "c11111111112", 0, 0, 0],
    [2, 1998, "c11111111114", 5, 5, 5],
], dtype=object)

db_t = np.array([
    [0, 1997, 4, 4, 4],
    [0, 1998, 3, 3, 3],
    [2, 1997, 5, 5, 5]
], dtype=object)

# For this example I'll call the first column 'gvkey'
df_c = pd.DataFrame(db_c, columns=['GVKEY', 'FYEAR', 'ISIN', 'd1', 'd2', 'd3'])
df_t = pd.DataFrame(db_t, columns=['GVKEY', 'FYEAR', 'd4', 'd5', 'd6'])

df_b = pd.DataFrame(db_b, columns=['ORIGISIN', 'USYEAR'])

# Make numeric columns numeric
df_c['GVKEY'] = df_c['GVKEY'].astype(int)
df_c['FYEAR'] = df_c['FYEAR'].astype(int)
df_t['GVKEY'] = df_t['GVKEY'].astype(int)
df_t['FYEAR'] = df_t['FYEAR'].astype(int)
df_b['USYEAR'] = df_b['USYEAR'].astype(int)

print(f"[Filter BNY]")
df_b, remain_count, missing_count, duplicate_count = clean_bny_table(df_b)
print(f"  The number of row missing ISIN: {missing_count} ({100 * missing_count / len(df_b)})%")
print(f"  The number of duplicat row {duplicate_count} ({100 * duplicate_count / len(df_b)})%")
print("")

print(f"[Merge compustat & trucost]")
df_m, miss_c, miss_t = merge_compustat_trucost(df_c, df_t)
df_m_flagged, treat, post = get_treat_post(df_b, df_m)
print(f"  Total Row: {len(df_m)}")
print(f"  Miss on compustat: {miss_c.sum()} ({miss_c.sum()/len(df_m)}%)")
print(f"  Miss on trucost: {miss_t.sum()} ({miss_t.sum()/len(df_m)}%)")

print("")
print("[Result]")
#print(df_m_flagged)