import pandas as pd
import numpy as np
import re
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
import os
from collections import defaultdict
from itertools import combinations


# -----------------------------
# Logging
# -----------------------------
def log_report(message, log_file):
    print(message)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(message + "\n")


# -----------------------------
# Step 1: Metadata extraction
# -----------------------------
def extract_metadata_columns(df):

    abundance_cols = [
        col for col in df.columns
        if col.startswith("Abundances (Normalized):")
    ]

    pattern = re.compile(
            r"""
            ^(?:Abundances\s*\(Normalized\):|
            Abundances\s*\(Scaled\):|
            Abundance:)                # abundance prefix
            \s*
            (?P<treatment>AAV|PBS|Naive)  # treatment
            -
            (?P<weeks>\d+)                # weeks
            _
            \d+                            # sample ID
            _
            (?P<area>ipsi|contra)          # area
            (?:_[xy])?                     # optional replicate suffix
            $                              # end of string
            """,
            re.IGNORECASE | re.VERBOSE
        )

    records = []
    for col in abundance_cols:
        match = pattern.search(col)
        if not match:
            raise ValueError(f"Column header not recognized: {col}")

        records.append({
            "col_name": col,
            "treatment": match.group("treatment"),
            "area": match.group("area"),
            "weeks": int(match.group("weeks")),
        })

    meta_df = pd.DataFrame(records)
    meta_df["group_id"] = meta_df.groupby(
        ["treatment", "area", "weeks"]
    ).ngroup() + 1

    return meta_df



def group_columns_by_similarity(columns):
    """
    Group columns that differ only by the numeric sample ID
    immediately before the last underscore.
    """

    groups = defaultdict(list)

    for col in columns:
        # Replace ONLY the number before the last underscore
        # Example: AAV-4_137_ipsi → AAV-4_*_ipsi
        group_key = re.sub(r'_(\d+)(?=_[^_]+$)', '_*', col)
        groups[group_key].append(col)

    return dict(groups)


# -----------------------------
# Step 2: Normalization
# -----------------------------
def log2_median_normalize(df, abundance_cols):
    df = df.copy()
    df[abundance_cols] = np.log2(df[abundance_cols] + 1)
    df[abundance_cols] = df[abundance_cols].subtract(
        df[abundance_cols].median(axis=0), axis=1
    )
    return df


# -----------------------------
# Step 2.5: Merge duplicates
# -----------------------------
def merge_duplicate_proteins(df, abundance_cols):

    def mean_nonzero(series):
        nonzero = series[series != 0]
        return nonzero.mean() if len(nonzero) else 0

    grouped = df.groupby(["Gene Symbol", "Accession"], as_index=False)
    agg_dict = {col: mean_nonzero for col in abundance_cols}

    merged_df = grouped.agg(agg_dict)
    return merged_df


# -----------------------------
# Step 3: Filtering
# -----------------------------
def filter_low_expression(df, sample_dict, threshold=0.3):

    keep_mask = pd.Series(False, index=df.index)

    for _, samples in sample_dict.items():
        existing = [s for s in samples if s in df.columns]
        if not existing:
            continue

        frac = (df[existing] > 0).mean(axis=1)
        keep_mask |= (frac >= threshold)

    return df[keep_mask]


# -----------------------------
# Step 4: Differential testing
# -----------------------------
def group_columns_by_pattern(columns):
    groups = defaultdict(list)
    for col in columns:
        key = re.sub(r'_(\d+)(?=_[^_]+$)', '_*', col)
        groups[key].append(col)
    return dict(groups)


def pairwise_t_tests(df, log_file):

    results = []

    abundance_cols = [
        c for c in df.columns
        if c.startswith("Abundance:")
        or c.startswith("Abundances (Normalized):")
    ]

    if not abundance_cols:
        raise ValueError("No abundance columns found for differential testing")

    groups = group_columns_by_pattern(abundance_cols)

    # 🔹 LOG GROUP STRUCTURE ONCE
    log_report(
        f"\nDifferential testing: {len(groups)} groups detected",
        log_file
    )

    for (g1, cols1), (g2, cols2) in combinations(groups.items(), 2):

        # 🔹 LOG GROUP COMPARISON
        log_report(
            f"\nComparing groups:\n"
            f"  Group1 key: {g1}\n"
            f"  Group1 cols: {cols1}\n"
            f"  Group2 key: {g2}\n"
            f"  Group2 cols: {cols2}",
            log_file
        )

        for protein_id in df.index:

            d1 = pd.to_numeric(
                df.loc[protein_id, cols1], errors="coerce"
            ).dropna()

            d2 = pd.to_numeric(
                df.loc[protein_id, cols2], errors="coerce"
            ).dropna()

            if len(d1) < 2 or len(d2) < 2:
                continue

            # 🔹 LOG DATA VECTORS (LIMITED OUTPUT)
            log_report(
                f"Protein: {protein_id}\n"
                f"  d1 (n={len(d1)}): {d1.values.tolist()[:5]}{' ...' if len(d1) > 5 else ''}\n"
                f"  d2 (n={len(d2)}): {d2.values.tolist()[:5]}{' ...' if len(d2) > 5 else ''}",
                log_file
            )

            t_stat, p_value = ttest_ind(d1, d2, equal_var=False)

            results.append({
                "protein_id": protein_id,
                "group1": g1,
                "group2": g2,
                "group1_mean": d1.mean(),
                "group2_mean": d2.mean(),
                "group1_n": len(d1),
                "group2_n": len(d2),
                "mean_difference": d2.mean() - d1.mean(),
                "t_stat": t_stat,
                "p_value": p_value,
                "Log2FoldChange": d2.mean() - d1.mean(),
                "Accession": df.loc[protein_id, "Accession"],
                "Gene_symbol": df.loc[protein_id, "Gene Symbol"],
            })

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        results_df["p_adj"] = multipletests(
            results_df["p_value"], method="fdr_bh"
        )[1]

    return results_df


   # if not results_df.empty:
   #     results_df["p_adj"] = multipletests(
   #         results_df["p_value"], method="fdr_bh"
   #     )[1]

    return results_df


# -----------------------------
# Step 5: Pipeline
# -----------------------------
def run_pipeline(master_df, selected_treatment, selected_area,
                 selected_weeks, group_by_column,
                 output_filename, log_file):

    base = output_filename.replace(".csv", "")
    os.makedirs("Intermediate", exist_ok=True)

    meta_df = extract_metadata_columns(master_df)
    meta_df.to_csv(f"Intermediate/{base}_metadata_all.csv", index=False)

    meta_filtered = meta_df[
        meta_df["treatment"].isin(selected_treatment) &
        meta_df["area"].isin(selected_area) &
        meta_df["weeks"].isin(selected_weeks)
    ]
    meta_filtered.to_csv(f"Intermediate/{base}_metadata_filtered.csv", index=False)

    sample_dict = {
        k: g["col_name"].tolist()
        for k, g in meta_filtered.groupby(group_by_column)
    }

    abundance_cols = sum(sample_dict.values(), [])
    expression_df = master_df[["Gene Symbol", "Accession"] + abundance_cols]
    expression_df.to_csv(f"Intermediate/{base}_expression_matrix.csv", index=False)

    expression_df = log2_median_normalize(expression_df, abundance_cols)
    expression_df.to_csv(f"Intermediate/{base}_after_normalization.csv", index=False)

    expression_df = merge_duplicate_proteins(expression_df, abundance_cols)
    expression_df.to_csv(f"Intermediate/{base}_after_merging_duplicates.csv", index=False)

    expression_df = filter_low_expression(expression_df, sample_dict)
    expression_df.to_csv(f"Intermediate/{base}_after_filtering.csv", index=False)

    return pairwise_t_tests(expression_df)


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":

    log_file = "analysis_report.txt"
    with open(log_file, "w") as f:
        f.write("PROTEOMICS ANALYSIS REPORT\n\n")

    master_df = pd.read_csv("merged_proteomics.csv")   #### MASTER FILE LOCATION!
    condition_df = pd.read_excel("Condition_List.xlsx")
    condition_df.columns = condition_df.columns.str.strip().str.lower()


    for idx in range(len(condition_df)):

        try:
            row = condition_df.iloc[idx]

            selected_treatment = [x.strip() for x in str(row["treatment"]).split(",")]
            selected_area = [x.strip() for x in str(row["area"]).split(",")]
            selected_weeks = [int(x) for x in str(row["weeks"]).split(",")]
            group_by_column = str(row["group_by"]).strip().lower()

            if group_by_column not in {"treatment", "area", "weeks"}:
                raise ValueError(
                    f"Invalid group_by value: '{row['group_by']}'. "
                    "Must be one of: treatment, area, weeks"
                )


            output_filename = (
                f"{'-'.join(selected_treatment)}_"
                f"{'-'.join(selected_area)}_"
                f"{'-'.join(map(str, selected_weeks))}.csv"
            )

            log_report(f"\nRunning analysis {idx + 1}", log_file)

            results = run_pipeline(
                master_df,
                selected_treatment,
                selected_area,
                selected_weeks,
                group_by_column,
                output_filename,
                log_file
            )

            results.to_csv(output_filename, index=False)
            log_report(f"✓ Saved {output_filename}", log_file)

        except Exception as e:
            log_report(f"❌ Error: {e}", log_file)
