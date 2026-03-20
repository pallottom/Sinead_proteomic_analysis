import pandas as pd
import numpy as np
import re
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
import os


# -----------------------------
# Step 1: Metadata extraction
# -----------------------------
def extract_metadata_columns(df):
    abundance_cols = [col for col in df.columns if "Abundances (Normalized)" in col]
    data = []

    for col in abundance_cols:
        # Area
        area_count = {
            'ipsi': len(re.findall(r'ipsi', col, re.IGNORECASE)),
            'contra': len(re.findall(r'contra', col, re.IGNORECASE))
        }
        area = max(area_count, key=area_count.get)

        # Treatment
        treatment_count = {
            'Naive': len(re.findall(r'naive', col, re.IGNORECASE)),
            'PBS': len(re.findall(r'pbs', col, re.IGNORECASE)),
            'AAV': len(re.findall(r'aav', col, re.IGNORECASE))
        }
        treatment = max(treatment_count, key=treatment_count.get)

        # Weeks
        weeks_match = re.search(r'(\d+)\s*weeks', col)
        if not weeks_match:
            weeks_match = re.search(r'AAV\s*?(\d+)', col, re.IGNORECASE)
        weeks = int(weeks_match.group(1)) if weeks_match else None

        data.append({
            'col_name': col,
            'area': area,
            'treatment': treatment,
            'weeks': weeks
        })

    return pd.DataFrame(data)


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
# Step 3: Filtering
# -----------------------------
def filter_low_expression(df, sample_dict, threshold=0.5):
    """
    Filter out proteins with low expression in too many samples.
    
    Args:
        df (DataFrame): Expression data with proteins as rows, samples as columns
        sample_dict (dict): Dictionary mapping groups to sample lists
        threshold (float): Minimum fraction of samples that must meet criteria (0-1)
    
    Returns:
        DataFrame: Filtered expression data
    """
    # Create a boolean mask for each protein (row)
    keep_mask = pd.Series(False, index=df.index)
    
    for group, samples in sample_dict.items():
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
        return df.iloc[0:0]  # Return empty DataFrame with same structure
    
    # Filter the DataFrame using the boolean mask
    return df[keep_mask]


# -----------------------------
# Step 4: Differential testing
# -----------------------------
def pairwise_t_tests(df, group1_cols, group2_cols):
    results = []

    for protein_id in df.index:
        group1_raw = df.loc[protein_id, group1_cols]
        group2_raw = df.loc[protein_id, group2_cols]

        group1_data = pd.to_numeric(group1_raw, errors='coerce').dropna()
        group2_data = pd.to_numeric(group2_raw, errors='coerce').dropna()

        if len(group1_data) >= 2 and len(group2_data) >= 2:
            t_stat, p_value = ttest_ind(group1_data, group2_data, equal_var=False)

            group1_mean = group1_data.mean()
            group2_mean = group2_data.mean()

            # Fold change on log2-normalized scale (difference of means)
            log2fc = group2_mean - group1_mean

            results.append({
                'protein_id': protein_id,
                'group1_mean': group1_mean,
                'group2_mean': group2_mean,
                'mean_difference': group2_mean - group1_mean,
                't_stat': t_stat,
                'p_value': p_value,
                'group1_n': len(group1_data),
                'group2_n': len(group2_data),
                'Log2FoldChange': log2fc,
                'Accession': df.loc[protein_id, 'Accession'],
                'Gene_symbol': df.loc[protein_id, 'Gene Symbol_x'] if 'Gene Symbol_x' in df.columns else None,
            })

    results_df = pd.DataFrame(results)

    # Adjusted p-values (FDR, Benjamini-Hochberg)
    if not results_df.empty:
        results_df['p_adj'] = multipletests(results_df['p_value'], method='fdr_bh')[1]
    else:
        results_df['p_adj'] = []

    return results_df


# -----------------------------
# Step 5: Orchestration
# -----------------------------
def run_pipeline(master_df, selected_treatment, selected_area, selected_weeks, group_by_column):
    meta_df = extract_metadata_columns(master_df)

    # Filter metadata
    meta_filtered = meta_df[
        (meta_df['treatment'].isin(selected_treatment)) &
        (meta_df['area'].isin(selected_area)) &
        (meta_df['weeks'].isin(selected_weeks))
    ]

    # Group dictionary
    sample_dict = {
        key: group['col_name'].tolist()
        for key, group in meta_filtered.groupby(group_by_column)
    }

    # Expression matrix
    abundance_cols = sum(sample_dict.values(), [])
    expression_df = master_df[['Gene Symbol_x', 'Accession'] + abundance_cols].copy()

    # Normalize
    expression_df = log2_median_normalize(expression_df, abundance_cols)
    #expression_df = expression_df.set_index('Accession')

    # Filter
    filtered_df = filter_low_expression(expression_df, sample_dict)

    # Differential test (only first 2 groups for now)
    group_keys = list(sample_dict.keys())
    if len(group_keys) >= 2:
        return pairwise_t_tests(filtered_df, sample_dict[group_keys[0]], sample_dict[group_keys[1]])
    else:
        raise ValueError("Need at least two groups for comparison")





# -----------------------------
# User Input Function
# -----------------------------
def get_user_input():
    """Get filtering conditions from user input."""
    print("=" * 50)
    print("PROTEOMICS ANALYSIS PIPELINE")
    print("=" * 50)
    
    # Get user input for filtering conditions
    print("\nAvailable treatments: Naive, PBS, AAV")
    selected_treatment = input("Enter treatments to analyze (comma-separated, e.g. 'AAV,PBS' or 'Naive'): ").strip().split(',')
    selected_treatment = [t.strip() for t in selected_treatment]
    
    print("\nAvailable areas: ipsi, contra")
    selected_area = input("Enter areas to analyze (comma-separated, e.g. 'ipsi,contra'): ").strip().split(',')
    selected_area = [a.strip() for a in selected_area]
    
    print("\nAvailable weeks (enter numbers only)")
    selected_weeks = input("Enter weeks to analyze (comma-separated, e.g. '4,12' or '24'): ").strip().split(',')
    selected_weeks = [int(w.strip()) for w in selected_weeks]

    # Get grouping preference
    print("\nGroup samples by:")
    print("1. Treatment")
    print("2. Area")
    print("3. Weeks")
    group_by = input("Enter your choice (1-3): ").strip()
    group_options = {'1': 'treatment', '2': 'area', '3': 'weeks'}
    group_by_column = group_options.get(group_by, 'weeks')  # default to weeks
    
    # Get output filename
    output_filename = input("\nEnter output filename (e.g. 'results.csv'): ").strip()
    if not output_filename:
        output_filename = "results.csv"
    
    return selected_treatment, selected_area, selected_weeks, group_by_column, output_filename


def parse_condition_value(value, cast_type=str):
    if pd.isna(value):
        return []
    parts = [part.strip() for part in str(value).split(',') if part.strip()]
    if cast_type is int:
        return [int(part) for part in parts]
    return parts


def get_output_filename_from_condition(row, row_number):
    if 'output_filename' in row.index and pd.notna(row['output_filename']) and str(row['output_filename']).strip():
        return str(row['output_filename']).strip()

    row_id = row['ID'] if 'ID' in row.index and pd.notna(row['ID']) else row_number
    return f"condition_{int(row_id)}.csv"


def process_conditions_file(master_df, condition_file="condition_list.csv", output_dir="."):
    if not os.path.exists(condition_file):
        raise FileNotFoundError(
            f"{condition_file} not found. Please create it with columns: treatment, area, weeks, group_by"
        )

    conditions_df = pd.read_csv(condition_file)
    required_cols = ['treatment', 'area', 'weeks', 'group_by']
    missing = [col for col in required_cols if col not in conditions_df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {condition_file}: {', '.join(missing)}")

    group_options = {'1': 'treatment', '2': 'area', '3': 'weeks'}
    summary_rows = []

    for idx, row in conditions_df.iterrows():
        selected_treatment = parse_condition_value(row['treatment'], str)
        selected_area = parse_condition_value(row['area'], str)
        selected_weeks = parse_condition_value(row['weeks'], int)

        group_raw = str(row['group_by']).strip().lower()
        group_by_column = group_options.get(group_raw, group_raw)
        if group_by_column not in ['treatment', 'area', 'weeks']:
            raise ValueError(
                f"Invalid group_by value '{row['group_by']}' at row {idx + 1}. Use treatment, area, weeks or 1/2/3"
            )

        output_filename = get_output_filename_from_condition(row, idx + 1)
        output_path = os.path.join(output_dir, output_filename)

        print("\n" + "=" * 50)
        print(f"Running condition row {idx + 1}")
        print(f"Treatments: {selected_treatment}")
        print(f"Areas: {selected_area}")
        print(f"Weeks: {selected_weeks}")
        print(f"Group by: {group_by_column}")
        print(f"Output file: {output_path}")

        output_df = run_pipeline(
            master_df,
            selected_treatment,
            selected_area,
            selected_weeks,
            group_by_column
        )
        output_df.to_csv(output_path, index=False)

        print(f"✓ Saved {len(output_df)} proteins to {output_path}")

        summary_rows.append({
            'row_number': idx + 1,
            'output_file': output_path,
            'proteins_analyzed': len(output_df)
        })

    return pd.DataFrame(summary_rows)


# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":
    try:
        # Load master data
        master_df = pd.read_csv("master_proteomics_data.csv")
        print("✓ Master data loaded successfully")

        output_folder = input("\nEnter output folder name for analysis results (default: analysis_results): ").strip()
        if not output_folder:
            output_folder = "analysis_results"
        os.makedirs(output_folder, exist_ok=True)
        print(f"✓ Output folder ready: {output_folder}")

        print("\nRunning analysis pipeline from condition_list.csv...")
        summary_df = process_conditions_file(master_df, "Condition_List.csv", output_folder)

        summary_path = os.path.join(output_folder, "condition_run_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print("\n✓ Batch analysis completed successfully!")
        print(f"✓ Summary saved to {summary_path}")
        print(f"✓ Total conditions processed: {len(summary_df)}")
        
    except FileNotFoundError:
        print("❌ Error: required input file not found!")
        print("Please make sure master_proteomics_data.csv and condition_list.csv exist in the current directory.")
    except ValueError as e:
        print(f"❌ Error: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        print("Please check your input parameters and try again.")