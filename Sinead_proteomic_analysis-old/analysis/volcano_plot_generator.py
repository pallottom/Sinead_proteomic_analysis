import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os
import logging
from datetime import datetime

def setup_logging(output_dir='volcano_plots'):
    """Set up logging configuration"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Create log filename with timestamp for this run
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_log_file = os.path.join(output_dir, f'volcano_plot_log_{timestamp}.log')
    summary_log_file = os.path.join(output_dir, 'volcano_log.txt')
    
    # Configure logging with multiple handlers
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers
    logger.handlers.clear()
    
    # Handler for the run-specific log file
    run_handler = logging.FileHandler(run_log_file)
    run_handler.setLevel(logging.INFO)
    run_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    run_handler.setFormatter(run_formatter)
    
    # Handler for console output
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(run_formatter)
    
    # Add handlers
    logger.addHandler(run_handler)
    logger.addHandler(console_handler)
    
    logging.info("="*70)
    logging.info("Volcano Plot Generation Script Started")
    logging.info("="*70)
    
    return run_log_file, summary_log_file, timestamp

def find_gene_column(df):
    """Try to automatically identify the gene identifier column"""
    common_gene_columns = ['gene_symbol', 'gene', 'Gene', 'Gene_Symbol', 
                          'GeneSymbol', 'gene_name', 'Gene_Name', 'ID', 'Accession']
    for col in common_gene_columns:
        if col in df.columns:
            logging.info(f"Automatically detected gene column: '{col}'")
            return col
    logging.warning("Could not automatically detect gene column")
    return None

def create_volcano_plot(csv_file):
    """Create volcano plot from CSV file with differential expression data"""
    logging.info(f"\n{'='*70}")
    logging.info(f"Processing file: {csv_file}")
    logging.info(f"{'='*70}")
    
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
        logging.info(f"Successfully read CSV file")
        logging.info(f"Data shape: {df.shape[0]} rows x {df.shape[1]} columns")
    except FileNotFoundError:
        logging.error(f"File '{csv_file}' not found.")
        return False, None, "File not found"
    except Exception as e:
        logging.error(f"Error reading file: {e}")
        return False, None, str(e)
    
    # Try to automatically detect gene column
    gene_col = find_gene_column(df)
    
    # If not found, log available columns
    if gene_col is None:
        logging.info("\nAvailable columns in CSV file:")
        for col in df.columns:
            logging.info(f"  - {col}")
        error_msg = "Gene column not found"
        logging.error(error_msg)
        return False, None, error_msg
    
    # Check for required columns
    required_cols = ['p_value', 'Log2FoldChange']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        error_msg = f"Missing required columns: {missing_cols}"
        logging.error(error_msg)
        logging.info(f"Available columns: {df.columns.tolist()}")
        return False, None, error_msg
    
    logging.info(f"All required columns found: {required_cols}")
    
    # Ensure we have -log10(p-value) column
    df['nlog10_pvalue'] = -np.log10(df['p_value'])
    logging.info("Calculated -log10(p-value)")
    
    # Check for any infinite or NaN values
    inf_count = np.isinf(df['nlog10_pvalue']).sum()
    nan_count = df['nlog10_pvalue'].isna().sum()
    if inf_count > 0:
        logging.warning(f"Found {inf_count} infinite -log10(p-value) values (p-value = 0)")
    if nan_count > 0:
        logging.warning(f"Found {nan_count} NaN -log10(p-value) values")
    
    # Assign colors and categories based on conditions
    df['color'] = 'gray'
    df['category'] = 'Not significant'
    df.loc[(df['Log2FoldChange'] > 1) & (df['nlog10_pvalue'] > 2), ['color', 'category']] = 'red', 'Upregulated'
    df.loc[(df['Log2FoldChange'] < -1) & (df['nlog10_pvalue'] > 2), ['color', 'category']] = 'blue', 'Downregulated'
    
    logging.info("Gene categorization complete")
    
    # Create publication-style plot
    sns.set_style("whitegrid")
    sns.set_context("talk", font_scale=1.2)
    
    plt.figure(figsize=(10, 7))
    ax = sns.scatterplot(
        data=df,
        x='Log2FoldChange',
        y='nlog10_pvalue',
        hue='color',
        palette={'red': 'red', 'blue': 'blue', 'gray': 'lightgray'},
        edgecolor=None,
        s=60,
        alpha=0.8
    )
    
    # Threshold lines
    ax.axhline(2, zorder=0, c='black', lw=1.5, ls='--')
    ax.axvline(1, zorder=0, c='black', lw=1.5, ls='--')
    ax.axvline(-1, zorder=0, c='black', lw=1.5, ls='--')
    
    # Labels
    ax.set_xlabel('Log2 Fold Change', fontsize=14, weight='bold')
    ax.set_ylabel('-log10(p-value)', fontsize=14, weight='bold')
    
    # Remove legend title and reorder
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        ['Not Significant', 'Downregulated', 'Upregulated'],
        title=None,
        loc='upper right',
        frameon=True
    )
    
    logging.info("Volcano plot created successfully")
    
    # Create output directory if it doesn't exist
    os.makedirs('volcano_plots', exist_ok=True)
    
    # Generate output filenames
    base_name = os.path.splitext(os.path.basename(csv_file))[0]
    plot_file = f"volcano_plots/{base_name}_volcano_plot.png"
    gene_list_file = f"volcano_plots/{base_name}_gene_list.txt"
    
    # Save the plot
    try:
        plt.tight_layout()
        plt.savefig(plot_file, dpi=300)
        plt.close()
        logging.info(f"Plot saved: {plot_file}")
    except Exception as e:
        error_msg = f"Error saving plot: {e}"
        logging.error(error_msg)
        return False, None, error_msg
    
    # Create gene list file
    upregulated = df[(df['category'] == 'Upregulated')]
    downregulated = df[(df['category'] == 'Downregulated')]
    not_significant = df[(df['category'] == 'Not significant')]
    
    try:
        with open(gene_list_file, 'w') as f:
            f.write("Upregulated Genes:\n")
            f.write("=================\n")
            if not upregulated.empty:
                for gene in upregulated[gene_col]:
                    f.write(f"{gene}\n")
            else:
                f.write("No upregulated genes found\n")
            
            f.write("\nDownregulated Genes:\n")
            f.write("===================\n")
            if not downregulated.empty:
                for gene in downregulated[gene_col]:
                    f.write(f"{gene}\n")
            else:
                f.write("No downregulated genes found\n")
        
        logging.info(f"Gene list saved: {gene_list_file}")
    except Exception as e:
        error_msg = f"Error saving gene list: {e}"
        logging.error(error_msg)
        return False, None, error_msg
    
    # Collect statistics
    stats = {
        'total': len(df),
        'upregulated': len(upregulated),
        'downregulated': len(downregulated),
        'not_significant': len(not_significant)
    }
    
    # Log summary statistics
    logging.info("\nSummary Statistics:")
    logging.info(f"  Total genes: {len(df)}")
    logging.info(f"  Upregulated genes: {len(upregulated)} ({len(upregulated)/len(df)*100:.1f}%)")
    logging.info(f"  Downregulated genes: {len(downregulated)} ({len(downregulated)/len(df)*100:.1f}%)")
    logging.info(f"  Not significant: {len(not_significant)} ({len(not_significant)/len(df)*100:.1f}%)")
    
    # Log fold change statistics
    logging.info("\nFold Change Statistics:")
    logging.info(f"  Mean Log2FC: {df['Log2FoldChange'].mean():.3f}")
    logging.info(f"  Median Log2FC: {df['Log2FoldChange'].median():.3f}")
    logging.info(f"  Min Log2FC: {df['Log2FoldChange'].min():.3f}")
    logging.info(f"  Max Log2FC: {df['Log2FoldChange'].max():.3f}")
    
    # Log p-value statistics
    logging.info("\nP-value Statistics:")
    logging.info(f"  Mean -log10(p): {df['nlog10_pvalue'].mean():.3f}")
    logging.info(f"  Median -log10(p): {df['nlog10_pvalue'].median():.3f}")
    logging.info(f"  Max -log10(p): {df['nlog10_pvalue'].max():.3f}")
    
    logging.info(f"\n✓ Successfully processed {csv_file}")
    return True, stats, None

def write_summary_to_file(summary_log_file, timestamp, folder_path, csv_files, success_count, failed_count, file_results):
    """Append run summary to the persistent volcano_log.txt file"""
    try:
        with open(summary_log_file, 'a') as f:
            f.write("\n" + "="*70 + "\n")
            f.write(f"RUN SUMMARY - {timestamp}\n")
            f.write("="*70 + "\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Folder: {folder_path}\n")
            f.write(f"Total files found: {len(csv_files)}\n")
            f.write(f"Successfully processed: {success_count}\n")
            f.write(f"Failed: {failed_count}\n")
            f.write("\nFile Processing Details:\n")
            f.write("-" * 70 + "\n")
            for file_info in file_results:
                status = "✓ SUCCESS" if file_info['success'] else "✗ FAILED"
                f.write(f"{status}: {file_info['filename']}\n")
                if 'stats' in file_info and file_info['stats']:
                    stats = file_info['stats']
                    f.write(f"  Total genes: {stats['total']}, ")
                    f.write(f"Upregulated: {stats['upregulated']}, ")
                    f.write(f"Downregulated: {stats['downregulated']}\n")
                if 'error' in file_info:
                    f.write(f"  Error: {file_info['error']}\n")
            f.write("="*70 + "\n\n")
        logging.info(f"Summary appended to: {summary_log_file}")
    except Exception as e:
        logging.error(f"Error writing to summary file: {e}")

if __name__ == "__main__":
    # Set up logging
    run_log_file, summary_log_file, timestamp = setup_logging()
    logging.info(f"Run log file: {run_log_file}")
    logging.info(f"Summary log file: {summary_log_file}")
    
    # Process files
    folder_path = "C:\\Users\\pallottom\\Documents\\Projects\\Sinead\\Sinead_proteomic_analysis-main\\analysis\\10_03_2026" ##### Change folder
    logging.info(f"Scanning folder: {folder_path}")
    
    # Check if folder exists
    if not os.path.exists(folder_path):
        logging.error(f"Folder not found: {folder_path}")
        logging.info("Script terminated")
        exit(1)
    
    # Get list of CSV files
    csv_files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]
    logging.info(f"Found {len(csv_files)} CSV files to process")
    
    if len(csv_files) == 0:
        logging.warning("No CSV files found in the specified folder")
        logging.info("Script terminated")
        exit(0)
    
    # Process each file
    success_count = 0
    failed_count = 0
    file_results = []
    
    for filename in csv_files:
        filepath = os.path.join(folder_path, filename)
        success, stats, error = create_volcano_plot(filepath)
        
        file_info = {
            'filename': filename,
            'success': success
        }
        
        if success:
            success_count += 1
            file_info['stats'] = stats
        else:
            failed_count += 1
            if error:
                file_info['error'] = error
        
        file_results.append(file_info)
    
    # Final summary in log
    logging.info("\n" + "="*70)
    logging.info("FINAL SUMMARY")
    logging.info("="*70)
    logging.info(f"Total files processed: {len(csv_files)}")
    logging.info(f"Successfully processed: {success_count}")
    logging.info(f"Failed: {failed_count}")
    logging.info(f"Run log file: {run_log_file}")
    logging.info(f"Summary log file: {summary_log_file}")
    logging.info("="*70)
    logging.info("Script completed successfully")
    logging.info("="*70)
    
    # Write summary to persistent volcano_log.txt
    write_summary_to_file(summary_log_file, timestamp, folder_path, csv_files, 
                         success_count, failed_count, file_results)