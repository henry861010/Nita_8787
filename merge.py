import pandas as pd
import pandas as pd

def merge_compustat_trucost(df_c, df_t,
                            gvkey_col='GVKEY',
                            year_col='FYEAR',
                            isin_col='ISIN'):
    """
    Merge Compustat (df_c) and Trucost (df_t) on (gvkey, year).

    Behavior:
      - Full outer join on (gvkey_col, year_col)
      - Result has a single ISIN column:
          * If both sides have ISIN, prefer df_c's ISIN, then df_t's
          * If only one side has ISIN, that one is used
      - Within each gvkey_col group, if any row has a non-null ISIN,
        that ISIN is propagated to all rows of that gvkey (ffill + bfill).

    Returns:
      merged_df      : merged DataFrame
      mask_missing_c : boolean numpy array, True where row is only from df_t
      mask_missing_t : boolean numpy array, True where row is only from df_c
    """
    # ---- 1. Outer join ----
    merged = df_c.merge(
        df_t,
        on=[gvkey_col, year_col],
        how='outer',
        suffixes=('_c', '_t'),
        indicator=True,
    )

    isin_c = f'{isin_col}_c'
    isin_t = f'{isin_col}_t'

    # ---- 2. Unify ISIN columns into a single one ----
    if isin_col in merged.columns:
        # Case 1: Only df_c had ISIN (no conflict), already named isin_col
        pass
    else:
        # Case 2: Suffix columns exist
        if isin_c in merged.columns and isin_t in merged.columns:
            # Prefer ISIN from df_c, fallback to df_t
            merged[isin_col] = merged[isin_c].combine_first(merged[isin_t])
            merged = merged.drop(columns=[isin_c, isin_t])
        elif isin_c in merged.columns:
            merged = merged.rename(columns={isin_c: isin_col})
        elif isin_t in merged.columns:
            merged = merged.rename(columns={isin_t: isin_col})
        # else: neither side had ISIN → nothing to do

    # ---- 3. Propagate ISIN within each GVKEY group ----
    if isin_col in merged.columns:
        # Ensure consistent, non-object dtype before ffill/bfill
        merged[isin_col] = merged[isin_col].astype("string")

        merged[isin_col] = (
            merged
            .groupby(gvkey_col, dropna=False)[isin_col]
            .transform(lambda s: s.ffill().bfill())
        )

    # ---- 4. Build masks for "only in df_t" and "only in df_c" ----
    mask_missing_c = merged['_merge'].eq('right_only').to_numpy()  # row came only from df_t
    mask_missing_t = merged['_merge'].eq('left_only').to_numpy()   # row came only from df_c

    merged = merged.drop(columns=['_merge'])
    return merged, mask_missing_c, mask_missing_t

def clean_bny_table(df_b, isin_col='ORIGISIN', year_dr_col='USYEAR'):
    """
    Clean BNY DR table.

    Steps:
      1. Remove rows where ISIN is missing, empty, or equals '--'.
      2. If duplicates exist by ISIN (same ISIN appears multiple times),
         collapse them by taking the *minimum* year_dr.
    
    Returns:
        df_b_clean     : cleaned DataFrame with unique ISIN
        remain_count   : number of unique ISIN kept
        missing_count  : number of rows removed due to invalid ISIN
        duplicate_count: number of rows removed due to collapsing duplicates
    """
    # ---- 1. Remove invalid ISINs ----
    isin_str = df_b[isin_col].astype(str).str.strip()

    mask_missing = (
        df_b[isin_col].isna() |
        (isin_str == '') |
        (isin_str == '--')
    )

    missing_count = mask_missing.sum()
    df_cleaned = df_b.loc[~mask_missing].copy()

    # ---- 2. Collapse duplicate ISINs by keeping MIN(year_dr) ----
    before_unique = len(df_cleaned)

    df_unique = (
        df_cleaned
        .groupby(isin_col, as_index=False)[year_dr_col]
        .min()
    )

    duplicate_count = before_unique - len(df_unique)

    # ---- Final counts ----
    remain_count = len(df_unique)

    return df_unique, remain_count, missing_count, duplicate_count

def get_treat_post(df_dr,
                   df_data,
                   isin_dr_col='ORIGISIN',
                   isin_col='ISIN',
                   year_col='FYEAR',
                   year_dr_col='USYEAR'):
    """
    df_dr: DataFrame with columns [isin_dr_col, year_dr_col]
    df_data: DataFrame that has at least [isin_col, year_col]

    Adds to df_data:
      treat = 1 if isin in df_dr (after cleaning) else 0
      post  = 1 if isin in df_dr and data_year > year_dr
    """

    # --- Clean and collapse df_dr to ensure unique ISIN -> year_dr mapping ---

    # Remove empty / '--' / NaN ISINs
    isin_str = df_dr[isin_dr_col].astype(str).str.strip()
    mask_valid = (~df_dr[isin_dr_col].isna()) & (isin_str != '') & (isin_str != '--')
    df_dr_clean = df_dr.loc[mask_valid].copy()

    # Collapse duplicates: min(year_dr) per ISIN
    df_dr_unique = (
        df_dr_clean
        .groupby(isin_dr_col, as_index=False)[year_dr_col]
        .min()
    )

    # Build mapping ISIN -> year_dr with a UNIQUE index
    dr_map = df_dr_unique.set_index(isin_dr_col)[year_dr_col]

    # --- Map year_dr for each row in df_data based on ISIN ---

    # Make sure ISIN types are comparable (strings on both sides is safest)
    isin_series = df_data[isin_col].astype(str).str.strip()
    year_dr = isin_series.map(dr_map)

    # --- Compute treat and post flags ---

    # treat: ISIN exists in df_dr
    treat = year_dr.notna().astype(int)

    # post: ISIN exists and year > year_dr
    year_series = df_data[year_col].astype(float)  # in case it's int/float mix
    post = ((year_series > year_dr) & year_dr.notna()).astype(int)

    df_out = df_data.copy()
    df_out['treat'] = treat
    df_out['post'] = post

    return df_out, treat.to_numpy(), post.to_numpy()
