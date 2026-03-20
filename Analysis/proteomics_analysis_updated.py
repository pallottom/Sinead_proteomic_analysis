import pandas as pd
import numpy as np
import re
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
import os
from collections import defaultdict
from itertools import combinations

# Import quality control module
from qc_module import generate_qc_report


# -----------------------------
# Step 1: Metadata extraction
# -----------------------------
def extract_metadata_columns(df):
    """
    Extract metadata (treatment, area, weeks) from per-sample abundance columns
    and return a metadata DataFrame indexed by column name.
    """

    """ # --- Step 1: detect which abundance columns exist ---
    abundance_patterns = {
        "normalized": re.compile(r"^Abundances \(Normalized\):"),
        "scaled": re.compile(r"^Abundances \(Scaled\):"),
        "raw": re.compile(r"^Abundance:")
    }

    abundance_cols = []
    used_pattern = None

    for name, pat in abundance_patterns.items():
        matches = [col for col in df.columns if pat.match(col)]
        if matches:
            abundance_cols = matches
            used_pattern = name
            break

    if not abundance_cols:
        raise ValueError("No abundance columns found in the dataset")
    """

    abundance_cols = [
    col for col in df.columns
    if col.startswith("Abundance:") #and 
       #"(Scaled)" not in col and 
       #"(Normalized)" not in col   #### Check here the Abundance and Abundances
]
    #print(f"DEBUG: Found {len(abundance_cols)} simple Abundance columns")
    #print(f"DEBUG: First 5: {abundance_cols[:5]}")

    # --- Step 2: regex to parse metadata from column names ---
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

    # --- Step 3: extract metadata ---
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

    # --- Step 4: create numeric group IDs ---
    meta_df["group_id"] = (
        meta_df
        .groupby(["treatment", "area", "weeks"])
        .ngroup() + 1
    )

    return meta_df



# -----------------------------
# Step 2: Normalization
# -----------------------------
def log2_median_normalize(df, abundance_cols):
    df_norm = df.copy()
    # Log2 transform
    df_norm[abundance_cols] = np.log2(df_norm[abundance_cols] + 1)
    # Median normalization (subtract median per sample)
    df_norm[abundance_cols] = df_norm[abundance_cols].subtract(
        df_norm[abundance_cols].median(axis=0), axis=1
    )
    return df_norm


# -----------------------------
# Step 2.5: Merge duplicate rows
# -----------------------------
def merge_duplicate_proteins(df, abundance_cols):
    """
    Merge rows with the same Gene Symbol and Accession by taking the mean of non-zero values.
    
    Args:
        df (DataFrame): Expression data with potential duplicate rows
        abundance_cols (list): List of abundance column names
    
    Returns:
        DataFrame: Deduplicated expression data
    """
    # Group by Gene Symbol and Accession
    grouped = df.groupby(['Gene Symbol', 'Accession'], as_index=False)
    
    # For abundance columns: take mean of non-zero values
    def mean_nonzero(series):
        """Calculate mean of non-zero values, return 0 if all zeros"""
        non_zero = series[series != 0]
        if len(non_zero) == 0:
            return 0
        return non_zero.mean()
    
    # Aggregate: for abundance columns use mean_nonzero, for others take first
    agg_dict = {col: mean_nonzero for col in abundance_cols}
    
    merged_df = grouped.agg(agg_dict).reset_index()
    
    return merged_df


# -----------------------------
# Step 3: Filtering
# -----------------------------
def filter_low_expression(df, sample_dict, threshold=0.1):
    """
    Filter out proteins with low expression in too many samples.
    
    Args:
        df (DataFrame): Expression data with proteins as rows, samples as columns
        sample_dict (dict): Dictionary mapping groups to sample lists
        threshold (float): Minimum fraction of samples that must meet criteria (0-1)
    
    Returns:
        tuple: (filtered_df, keep_mask, n_proteins_before, n_proteins_after)
    """
    n_proteins_before = len(df)
    
    # Create a boolean mask for each protein (row)
    keep_mask = pd.Series(False, index=df.index)

    
    for samples in sample_dict.items():
        if samples:  # Only process if there are samples in this group
            # Check which samples exist in the DataFrame
            existing_samples = [s for s in samples if s in df.columns]
            if not existing_samples:
                continue
                
            # Calculate the fraction of samples with expression > 0 for each protein
            expression_fraction = (df[existing_samples] > 0).mean(axis=1)
            
            # Proteins that meet the threshold in this group
            group_mask = expression_fraction >= threshold
            
            # Combine with OR logic (keep if protein passes in any group)
            keep_mask = keep_mask | group_mask
    
    # If no groups had samples or no proteins passed, return empty DataFrame with same columns
    if not keep_mask.any():
        filtered_df = df.iloc[0:0]  # Return empty DataFrame with same structure
    else:
        # Filter the DataFrame using the boolean mask
        filtered_df = df[keep_mask]
    
    n_proteins_after = len(filtered_df)
    
    return filtered_df, keep_mask, n_proteins_before, n_proteins_after


# -----------------------------
# Step 4: Differential testing
# -----------------------------

#Helper function to extract groups
def group_columns_by_pattern(columns):
    """
    Groups column names that differ only by the number before the last '_'
    """
    groups = defaultdict(list)

    for col in columns:
        # Replace the number before the last underscore with '*'
        group_key = re.sub(r'_(\d+)(?=_[^_]+$)', '_*', col)
        groups[group_key].append(col)

    return dict(groups)


def pairwise_t_tests(df):
    results = []

    # Only abundance columns
    abundance_cols = [
        c for c in df.columns
        if c.startswith("Abundances (Normalized):")
    ]

    # Build general groups
    groups = group_columns_by_pattern(abundance_cols)

    # Pairwise group comparisons
    for (key1, cols1), (key2, cols2) in combinations(groups.items(), 2):

        for protein_id in df.index:
            group1_data = pd.to_numeric(
                df.loc[protein_id, cols1], errors='coerce'
            ).dropna()

            group2_data = pd.to_numeric(
                df.loc[protein_id, cols2], errors='coerce'
            ).dropna()

            if len(group1_data) >= 2 and len(group2_data) >= 2:
                t_stat, p_value = ttest_ind(
                    group1_data, group2_data, equal_var=False
                )

                group1_mean = group1_data.mean()
                group2_mean = group2_data.mean()

                pseudo = 1e-6
                log2fc = np.log2(group2_mean + pseudo / group1_mean + pseudo)

                results.append({
                    'protein_id': protein_id,
                    'group1': key1,
                    'group2': key2,
                    'group1_mean': group1_mean,
                    'group2_mean': group2_mean,
                    'mean_difference': group2_mean - group1_mean,
                    't_stat': t_stat,
                    'p_value': p_value,
                    'group1_n': len(group1_data),
                    'group2_n': len(group2_data),
                    'Log2FoldChange': log2fc,
                    'Accession': df.loc[protein_id, 'Accession'],
                    'Gene_symbol': df.loc[protein_id, 'Gene Symbol']
                        if 'Gene Symbol' in df.columns else None,
                })

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        results_df['p_adj'] = multipletests(
            results_df['p_value'], method='fdr_bh'
        )[1]

    return results_df


# -----------------------------
# Step 5: Orchestration
# -----------------------------
def run_pipeline(master_df, selected_treatment, selected_area, selected_weeks, group_by_column, 
                 output_filename, filter_threshold=0.3, normalized_folder='Normalized', 
                 results_folder='Results_Normalized'):
    """
    Run the complete proteomics analysis pipeline.
    
    Parameters:
        normalized_folder: Folder to save before/after filtering files (default: 'Normalized')
        results_folder: Folder to save final results (default: 'Results')
    
    Returns:
        tuple: (results_df, filter_stats_dict)
    """
    # Create output directories if they don't exist
    os.makedirs(normalized_folder, exist_ok=True)
    os.makedirs(results_folder, exist_ok=True)
    
    meta_df = extract_metadata_columns(master_df)

    # Filter metadata
    meta_filtered = meta_df[
        (meta_df['treatment'].isin(selected_treatment)) &
        (meta_df['area'].isin(selected_area)) &
        (meta_df['weeks'].isin(selected_weeks))
    ]


    # Save metadata

    base_name = output_filename.replace('.csv', '')

    meta_all_file = os.path.join(
        normalized_folder,
        f"{base_name}_metadata_all.csv"
    )
    meta_filtered_file = os.path.join(
        normalized_folder,
        f"{base_name}_metadata_filtered.csv"
    )

    meta_df.to_csv(meta_all_file, index=False)
    meta_filtered.to_csv(meta_filtered_file, index=False)


    # Group dictionary
    sample_dict = {
        key: group['col_name'].tolist()
        for key, group in meta_filtered.groupby(group_by_column)
    }

    # Expression matrix
    abundance_cols = sum(sample_dict.values(), [])
    expression_df = master_df[['Gene Symbol', 'Accession'] + abundance_cols].copy()

    # Save expression matrix

    expression_file = os.path.join(
    normalized_folder,
    f"{base_name}_expression_matrix.csv")

    expression_df.to_csv(expression_file, index=True)


    # Normalize
    #expression_df = log2_median_normalize(expression_df, abundance_cols)
    
    # Merge duplicate proteins (same Gene Symbol + Accession)
    n_before_merge = len(expression_df)
    expression_df = merge_duplicate_proteins(expression_df, abundance_cols)
    n_after_merge = len(expression_df)
    n_duplicates_merged = n_before_merge - n_after_merge
    
    # Save normalized data BEFORE filtering (but after merging duplicates)
    base_name = output_filename.replace('.csv', '')
    before_filter_file = os.path.join(normalized_folder, f"{base_name}_before_filtering.csv")
    expression_df.to_csv(before_filter_file, index=True)

    # Filter with threshold
    filtered_df, keep_mask, n_before, n_after = filter_low_expression(
        expression_df, sample_dict, threshold=filter_threshold
    )
    
    # Save normalized data AFTER filtering
    after_filter_file = os.path.join(normalized_folder, f"{base_name}_after_filtering.csv")
    filtered_df.to_csv(after_filter_file, index=True)
    
    # Generate Quality Control Report
    qc_folder = os.path.join("QC", base_name)
    print(f"\n  Generating Quality Control Report...")
    qc_summary = generate_qc_report(
        df=filtered_df,
        abundance_cols=abundance_cols,
        metadata_df=meta_filtered,
        group_column=group_by_column,
        output_folder=qc_folder,
        sample_dict=sample_dict
    )
    
    # Create filter statistics dictionary
    filter_stats = {
        'threshold': filter_threshold,
        'n_duplicates_merged': n_duplicates_merged,
        'n_proteins_after_merge': n_after_merge,
        'n_proteins_before': n_before,
        'n_proteins_after': n_after,
        'n_proteins_removed': n_before - n_after,
        'percent_kept': (n_after / n_before * 100) if n_before > 0 else 0,
        'before_filter_file': before_filter_file,
        'after_filter_file': after_filter_file,
        'metadata_all_file': meta_all_file,
        'metadata_filtered_file': meta_filtered_file,
        'expression_matrix_file': expression_file,
        'qc_folder': qc_folder
    }

    # Differential test 
    group_keys = list(sample_dict.keys())
    if len(group_keys) >= 2:
        results_df = pairwise_t_tests(filtered_df) #, sample_dict[group_keys[0]], sample_dict[group_keys[1]])
        # Update output_filename to include results folder
        filter_stats['results_file'] = os.path.join(results_folder, output_filename)
        return results_df, filter_stats
    else:
        raise ValueError("Need at least two groups for comparison")


# -----------------------------
# User Input Function (Excel)
# -----------------------------
def get_user_input(excel_path, row_id=0):
    """
    Read filtering and grouping parameters from an Excel file.

    Parameters
    ----------
    excel_path : str
        Path to Excel configuration file
    row_id : int, optional
        Row index to read (default = first row)

    Returns
    -------
    selected_treatment : list[str]
    selected_area : list[str]
    selected_weeks : list[int]
    group_by_column : str
    output_filename : str
    filter_threshold : float
    """

    config_df = pd.read_excel(excel_path)

    required_cols = {"treatment", "area", "weeks", "group_by"}
    missing = required_cols - set(config_df.columns)

    if missing:
        raise ValueError(f"Missing required columns in Excel file: {missing}")

    row = config_df.iloc[row_id]

    # Parse comma-separated values
    selected_treatment = [t.strip() for t in str(row["treatment"]).split(",")]
    selected_area = [a.strip() for a in str(row["area"]).split(",")]
    selected_weeks = [int(w.strip()) for w in str(row["weeks"]).split(",")]

    group_by_column = str(row["group_by"]).strip().lower()

    if group_by_column not in {"treatment", "area", "weeks"}:
        raise ValueError(
            "group_by must be one of: 'treatment', 'area', 'weeks'"
        )

    # Get filter threshold if it exists, otherwise use default
    filter_threshold = float(row.get("filter_threshold", 0.3))

    # Build output filename from conditions
    treatment_str = "-".join(selected_treatment)
    area_str = "-".join(selected_area)
    weeks_str = "-".join(map(str, selected_weeks))

    output_filename = f"{treatment_str}_{area_str}_{weeks_str}.csv"
    return (
        selected_treatment,
        selected_area,
        selected_weeks,
        group_by_column,
        output_filename,
        filter_threshold,
    )


# -----------------------------
# Printing and Logging
# -----------------------------

def log_report(message, log_file="analysis_report.txt"):
    print(message)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(message + "\n")


# -----------------------------
# Main Execution (Batch Mode)
# -----------------------------
if __name__ == "__main__":

    # Define output folders
    normalized_folder = "Normalized_Rerun_0.3"#### Folder Name
    results_folder = "Results_normalized_Rerun" #### Folder Name
    
    # Create folders if they don't exist
    os.makedirs(normalized_folder, exist_ok=True)
    os.makedirs(results_folder, exist_ok=True)
    
    # Log file in Results folder
    log_file = os.path.join(results_folder, "normalized_analysis_report.txt")

    try:
        # Initialize report file
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("PROTEOMICS ANALYSIS REPORT\n\n")

        # Load master data once
        master_df = pd.read_csv("merged_proteomics.csv") #################### Load master_file!!!
        
        log_report("✓ Master data loaded successfully", log_file)

        # Load condition list
        condition_df = pd.read_excel("Condition_List.xlsx")  ########## Load condition list
        
        log_report(f"✓ Loaded {len(condition_df)} analysis configurations", log_file)

        # Loop over each row (each analysis condition)
        for idx in range(len(condition_df)):

            header = (
                "\n" + "=" * 60 + "\n"
                f"RUNNING ANALYSIS {idx + 1} / {len(condition_df)}\n"
                + "=" * 60
            )
            log_report(header, log_file)

            try:
                (
                    selected_treatment,
                    selected_area,
                    selected_weeks,
                    group_by_column,
                    output_filename,
                    filter_threshold,
                ) = get_user_input("Condition_List.xlsx", row_id=idx)

                params = (
                    "Parameters:\n"
                    f"  Treatments       : {selected_treatment}\n"
                    f"  Areas            : {selected_area}\n"
                    f"  Weeks            : {selected_weeks}\n"
                    f"  Group by         : {group_by_column}\n"
                    f"  Filter threshold : {filter_threshold}\n"
                    f"  Output           : {output_filename}"
                )
                log_report(params, log_file)

                # Run pipeline with folder paths
                output_df, filter_stats = run_pipeline(
                    master_df,
                    selected_treatment,
                    selected_area,
                    selected_weeks,
                    group_by_column,
                    output_filename,
                    filter_threshold,
                    normalized_folder=normalized_folder,
                    results_folder=results_folder,
                )

                # Save results to Results folder
                results_filepath = filter_stats['results_file']
                output_df.to_csv(results_filepath, index=False)

                # Log filtering statistics
                filter_msg = (
                    "\nMerging & Filtering Statistics:\n"
                    f"  Duplicates merged : {filter_stats['n_duplicates_merged']}\n"
                    f"  Proteins after merge: {filter_stats['n_proteins_after_merge']}\n"
                    f"  Filter threshold  : {filter_stats['threshold']}\n"
                    f"  Proteins before   : {filter_stats['n_proteins_before']}\n"
                    f"  Proteins after    : {filter_stats['n_proteins_after']}\n"
                    f"  Proteins removed  : {filter_stats['n_proteins_removed']}\n"
                    f"  Percent kept      : {filter_stats['percent_kept']:.1f}%\n"
                    f"  Before filter file: {filter_stats['before_filter_file']}\n"
                    f"  After filter file : {filter_stats['after_filter_file']}\n"
                    f"  QC report folder  : {filter_stats['qc_folder']}"
                )
                log_report(filter_msg, log_file)

                success_msg = (
                    "\n✓ Completed successfully\n"
                    f"✓ Proteins analyzed: {len(output_df)}\n"
                    f"✓ Saved to: {results_filepath}"
                )
                log_report(success_msg, log_file)

            except Exception as e:
                error_msg = (
                    f"❌ Analysis {idx + 1} failed\n"
                    f"❌ Error: {e}\n"
                    "⏭️  Moving to next configuration"
                )
                log_report(error_msg, log_file)

        footer = (
            "\n" + "=" * 60 + "\n"
            "✓ ALL ANALYSES COMPLETED\n"
            + "=" * 60
        )
        log_report(footer, log_file)

    except FileNotFoundError as e:
        log_report(f"❌ File not found: {e}", log_file)
    except Exception as e:
        log_report(f"❌ Unexpected fatal error: {e}", log_file)
