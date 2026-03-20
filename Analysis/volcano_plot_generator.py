import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os

def find_gene_column(df):
    """Try to automatically identify the gene identifier column"""
    common_gene_columns = ['gene_symbol', 'gene', 'Gene', 'Gene_Symbol', 
                          'GeneSymbol', 'gene_name', 'Gene_Name', 'ID', 'Accession']
    for col in common_gene_columns:
        if col in df.columns:
            return col
    return None

def create_volcano_plot(csv_file):
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"Error: File '{csv_file}' not found.")
        return
    except Exception as e:
        print(f"Error reading file: {e}")
        return
    
    # Try to automatically detect gene column
    gene_col = find_gene_column(df)
    
    # If not found, ask user to specify
    if gene_col is None:
        print("\nAvailable columns in your CSV file:")
        print(df.columns.tolist())
        gene_col = input("Please enter the exact name of the column containing gene identifiers: ")
        if gene_col not in df.columns:
            print(f"Error: Column '{gene_col}' not found in the CSV file.")
            return
    
    # Check for required columns
    required_cols = ['p_value', 'Log2FoldChange']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"Error: Missing required columns: {missing_cols}")
        return
    
    # Ensure we have -log10(p-value) column
    df['nlog10_pvalue'] = -np.log10(df['p_value'])
    
    # Assign colors and categories based on conditions
    df['color'] = 'gray'
    df['category'] = 'Not significant'
    df.loc[(df['Log2FoldChange'] > 1) & (df['nlog10_pvalue'] > 2), ['color', 'category']] = 'red', 'Upregulated'
    df.loc[(df['Log2FoldChange'] < -1) & (df['nlog10_pvalue'] > 2), ['color', 'category']] = 'blue', 'Downregulated'
    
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
    
    # Create output directory if it doesn't exist
    os.makedirs('volcano_plots', exist_ok=True)
    
    # Generate output filenames
    base_name = os.path.splitext(os.path.basename(csv_file))[0]
    plot_file = f"volcano_plots/{base_name}_volcano_plot.png"
    gene_list_file = f"volcano_plots/{base_name}_gene_list.txt"
    
    # Save the plot
    plt.tight_layout()
    plt.savefig(plot_file, dpi=300)
    plt.close()
    
    # Create gene list file
    upregulated = df[(df['category'] == 'Upregulated')]
    downregulated = df[(df['category'] == 'Downregulated')]
    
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
    
    print(f"\nResults saved in 'vulcano_plots' folder:")
    print(f"- Volcano plot: {plot_file}")
    print(f"- Gene list: {gene_list_file}")
    print(f"\nSummary statistics:")
    print(f"- Total genes: {len(df)}")
    print(f"- Upregulated genes: {len(upregulated)}")
    print(f"- Downregulated genes: {len(downregulated)}")

if __name__ == "__main__":
    #csv_file = input("Enter the CSV file name (e.g., AAV_ipsi_W4_24.csv): ")
    folder_path= r"C:\Users\pallottom\Documents\Projects\Sinead\Proteomic_analysis\Final_analysis\Rerun" ## CHANGE FOLDER
    for filename in os.listdir(folder_path):
        if filename.endswith(".csv"): ###
            filepath = os.path.join(folder_path, filename)
            print(f"Processing file: {filepath}")
            # Call the function to create the volcano plot
            create_volcano_plot(filepath)
            print(f"Created volcano plot for {filepath}")