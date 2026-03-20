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
def pairwise_t_tests(norm_df, raw_df, group1_cols, group2_cols):
    results = []

    for protein_id in norm_df.index:
        group1_norm = norm_df.loc[protein_id, group1_cols]
        group2_norm = norm_df.loc[protein_id, group2_cols]

        group1_data = pd.to_numeric(group1_norm, errors='coerce').dropna()
        group2_data = pd.to_numeric(group2_norm, errors='coerce').dropna()

        if len(group1_data) >= 2 and len(group2_data) >= 2:
            t_stat, p_value = ttest_ind(group1_data, group2_data, equal_var=False)

            group1_log_mean = group1_data.mean()
            group2_log_mean = group2_data.mean()

            # Raw means
            group1_raw = raw_df.loc[protein_id, group1_cols]
            group2_raw = raw_df.loc[protein_id, group2_cols]
            group1_raw_mean = pd.to_numeric(group1_raw, errors='coerce').dropna().mean()
            group2_raw_mean = pd.to_numeric(group2_raw, errors='coerce').dropna().mean()

            # Fold change on log2-normalized scale (difference of means)
            log2fc = group1_log_mean - group2_log_mean

            results.append({
                'protein_id': protein_id,
                'group1_log_mean': group1_log_mean,
                'group2_log_mean': group2_log_mean,
                'group1_raw_mean': group1_raw_mean,
                'group2_raw_mean': group2_raw_mean,
                't_stat': t_stat,
                'p_value': p_value,
                'group1_n': len(group1_data),
                'group2_n': len(group2_data),
                'Log2FoldChange': log2fc,
                'Accession': norm_df.loc[protein_id, 'Accession'],
                'Gene_symbol': norm_df.loc[protein_id, 'Gene Symbol_x'] if 'Gene Symbol_x' in norm_df.columns else None,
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
    raw_expression_df = expression_df.copy()  # Keep raw data for means

    # Normalize
    expression_df = log2_median_normalize(expression_df, abundance_cols)
    #expression_df = expression_df.set_index('Accession')

    # Filter both normalized and raw data
    filtered_norm_df = filter_low_expression(expression_df, sample_dict)
    filtered_raw_df = filter_low_expression(raw_expression_df, sample_dict)

    # Differential test (only first 2 groups for now)
    group_keys = list(sample_dict.keys())
    if len(group_keys) >= 2:
        return pairwise_t_tests(filtered_norm_df, filtered_raw_df, sample_dict[group_keys[0]], sample_dict[group_keys[1]])
    else:
        raise ValueError("Need at least two groups for comparison")





# -----------------------------
# Load Conditions from CSV
# -----------------------------
def load_conditions_from_csv(csv_file="Condition_List.csv"):
    """Load analysis parameters from a CSV file."""
    try:
        df = pd.read_csv(csv_file)
        if df.empty:
            raise ValueError("CSV file is empty")
        
        conditions = []
        for idx, row in df.iterrows():
            # Parse treatment (comma-separated if multiple)
            selected_treatment = [t.strip() for t in str(row['treatment']).split(',')]
            
            # Parse area (comma-separated if multiple)
            selected_area = [a.strip() for a in str(row['area']).split(',')]
            
            # Parse weeks (comma-separated numbers)
            weeks_str = str(row['weeks'])
            selected_weeks = [int(w.strip()) for w in weeks_str.split(',') if w.strip().isdigit()]
            
            # Group by column
            group_by_column = str(row['group_by']).strip()
            
            # ID for output filename
            condition_id = str(row['ID']).strip()
            output_filename = f"results_{condition_id}.csv"
            
            conditions.append({
                'selected_treatment': selected_treatment,
                'selected_area': selected_area,
                'selected_weeks': selected_weeks,
                'group_by_column': group_by_column,
                'output_filename': output_filename,
                'condition_id': condition_id
            })
        
        return conditions
    
    except FileNotFoundError:
        raise FileNotFoundError(f"Condition_List.csv file not found in the current directory.")
    except KeyError as e:
        raise ValueError(f"Missing required column in CSV: {e}")
    except Exception as e:
        raise ValueError(f"Error reading CSV: {e}")


# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":
    try:
        # Ask user for results directory
        results_dir = input("Enter the directory name for results: ").strip()
        if not results_dir:
            results_dir = "results"
        os.makedirs(results_dir, exist_ok=True)
        print(f"✓ Created results directory: {results_dir}")
        
        # Load master data
        master_df = pd.read_csv("master_proteomics_data.csv")
        print("✓ Master data loaded successfully")
        
        # Load all conditions from CSV
        conditions_list = load_conditions_from_csv()
        
        print(f"✓ Found {len(conditions_list)} conditions to analyze")
        
        # Process each condition
        for i, condition in enumerate(conditions_list, 1):
            print(f"\n{'='*50}")
            print(f"ANALYZING CONDITION {i}/{len(conditions_list)} (ID: {condition['condition_id']})")
            print(f"{'='*50}")
            
            # Update output filename to include results directory
            condition['output_filename'] = os.path.join(results_dir, condition['output_filename'])
            
            # Display selected parameters
            print(f"Treatments: {condition['selected_treatment']}")
            print(f"Areas: {condition['selected_area']}")
            print(f"Weeks: {condition['selected_weeks']}")
            print(f"Group by: {condition['group_by_column']}")
            print(f"Output file: {condition['output_filename']}")
            
            # Confirm before proceeding (optional - can be removed for batch processing)
            # confirm = input("\nProceed with this condition? (y/n): ").strip().lower()
            # if confirm != 'y':
            #     print(f"Skipping condition {condition['condition_id']}.")
            #     continue
            
            try:
                # Run pipeline
                print("\nRunning analysis pipeline...")
                output_df = run_pipeline(
                    master_df, 
                    condition['selected_treatment'], 
                    condition['selected_area'], 
                    condition['selected_weeks'], 
                    condition['group_by_column']
                )
                
                # Save results
                output_df.to_csv(condition['output_filename'], index=False)
                print(f"✓ Analysis completed successfully!")
                print(f"✓ Results saved to {condition['output_filename']}")
                print(f"✓ Total proteins analyzed: {len(output_df)}")
                
            except Exception as e:
                print(f"❌ Error processing condition {condition['condition_id']}: {e}")
                continue
        
        print(f"\n{'='*50}")
        print("BATCH ANALYSIS COMPLETED")
        print(f"Processed {len(conditions_list)} conditions")
        print(f"All results saved in '{results_dir}' folder")
        print(f"{'='*50}")
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
    except ValueError as e:
        print(f"❌ Error: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        print("Please check your input parameters and try again.")