"""
Quality Control Module for Proteomics Analysis

Provides comprehensive QC visualizations and metrics including:
- Missing value analysis and heatmaps
- Protein expression distribution plots
- Sample correlation analysis
- PCA visualization
- Coefficient of variation analysis
- Intensity distribution boxplots
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os


# Set default style for all plots
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10


def create_missing_value_heatmap(df, abundance_cols, output_file, title="Missing Values Heatmap"):
    """
    Create a binary heatmap showing missing/present values for each protein across samples.
    
    Args:
        df (DataFrame): Expression data
        abundance_cols (list): List of abundance column names
        output_file (str): Path to save the plot
        title (str): Plot title
    """
    # Create binary matrix (1 = present, 0 = missing/zero)
    binary_matrix = (df[abundance_cols] != 0).astype(int)
    
    # Calculate missing percentage per sample
    missing_pct = ((df[abundance_cols] == 0).sum() / len(df) * 100)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), 
                                     gridspec_kw={'height_ratios': [4, 1]})
    
    # Main heatmap
    sns.heatmap(binary_matrix.T, 
                cmap=['#d62728', '#2ca02c'],  # Red for missing, green for present
                cbar_kws={'label': 'Value Present', 'ticks': [0, 1]},
                yticklabels=True,
                xticklabels=False,
                ax=ax1)
    
    ax1.set_title(f"{title}\n({len(df)} proteins × {len(abundance_cols)} samples)", 
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel('Proteins', fontsize=12)
    ax1.set_ylabel('Samples', fontsize=12)
    
    # Missing values bar chart per sample
    colors = ['#2ca02c' if x < 20 else '#ff7f0e' if x < 50 else '#d62728' 
              for x in missing_pct]
    ax2.bar(range(len(missing_pct)), missing_pct, color=colors, alpha=0.7)
    ax2.axhline(y=20, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='20% threshold')
    ax2.axhline(y=50, color='red', linestyle='--', linewidth=1, alpha=0.5, label='50% threshold')
    ax2.set_xlabel('Sample Index', fontsize=12)
    ax2.set_ylabel('Missing %', fontsize=12)
    ax2.set_title('Missing Values per Sample', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.set_ylim([0, 100])
    
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    plt.close()
    
    # Return statistics
    stats_dict = {
        'total_proteins': len(df),
        'total_samples': len(abundance_cols),
        'avg_missing_pct': missing_pct.mean(),
        'max_missing_pct': missing_pct.max(),
        'samples_above_20pct': (missing_pct > 20).sum(),
        'samples_above_50pct': (missing_pct > 50).sum()
    }
    
    return stats_dict


def plot_protein_distributions_per_sample(df, abundance_cols, output_folder, 
                                          max_plots_per_page=6):
    """
    Create distribution plots (histogram + Q-Q plot) for each sample to check normality.
    
    Args:
        df (DataFrame): Expression data
        abundance_cols (list): List of abundance column names
        output_folder (str): Folder to save the plots
        max_plots_per_page (int): Number of samples per figure
    """
    os.makedirs(output_folder, exist_ok=True)
    
    normality_results = []
    n_cols = 2  # histogram and Q-Q plot
    n_samples = len(abundance_cols)
    n_pages = int(np.ceil(n_samples / max_plots_per_page))
    
    for page in range(n_pages):
        start_idx = page * max_plots_per_page
        end_idx = min((page + 1) * max_plots_per_page, n_samples)
        samples_in_page = abundance_cols[start_idx:end_idx]
        n_rows = len(samples_in_page)
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
        
        # Handle single row case
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx, sample in enumerate(samples_in_page):
            # Get non-zero values
            data = df[sample][df[sample] != 0].values
            
            if len(data) < 3:
                continue
            
            # Histogram
            ax_hist = axes[idx, 0]
            ax_hist.hist(data, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
            ax_hist.axvline(data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {data.mean():.2f}')
            ax_hist.axvline(np.median(data), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(data):.2f}')
            ax_hist.set_xlabel('Log2 Expression', fontsize=10)
            ax_hist.set_ylabel('Frequency', fontsize=10)
            ax_hist.set_title(f'{sample}\n(n={len(data)} proteins)', fontsize=10)
            ax_hist.legend(fontsize=8)
            ax_hist.grid(True, alpha=0.3)
            
            # Q-Q plot
            ax_qq = axes[idx, 1]
            stats.probplot(data, dist="norm", plot=ax_qq)
            ax_qq.set_title(f'Q-Q Plot: {sample}', fontsize=10)
            ax_qq.grid(True, alpha=0.3)
            
            # Shapiro-Wilk test for normality
            if len(data) >= 3 and len(data) <= 5000:  # Shapiro-Wilk works best for n=3 to 5000
                statistic, p_value = stats.shapiro(data)
                normality_results.append({
                    'sample': sample,
                    'n_proteins': len(data),
                    'mean': data.mean(),
                    'median': np.median(data),
                    'std': data.std(),
                    'skewness': stats.skew(data),
                    'kurtosis': stats.kurtosis(data),
                    'shapiro_statistic': statistic,
                    'shapiro_pvalue': p_value,
                    'is_normal': 'Yes' if p_value > 0.05 else 'No'
                })
        
        plt.tight_layout()
        output_file = os.path.join(output_folder, f'distribution_analysis_page_{page + 1}.png')
        plt.savefig(output_file, bbox_inches='tight')
        plt.close()
    
    # Save normality test results
    normality_df = pd.DataFrame(normality_results)
    normality_file = os.path.join(output_folder, 'normality_test_results.csv')
    normality_df.to_csv(normality_file, index=False)
    
    return normality_df


def plot_sample_correlation_heatmap(df, abundance_cols, output_file, 
                                    title="Sample Correlation Heatmap"):
    """
    Create correlation heatmap between samples with hierarchical clustering.
    
    Args:
        df (DataFrame): Expression data
        abundance_cols (list): List of abundance column names
        output_file (str): Path to save the plot
        title (str): Plot title
    """
    # Calculate correlation matrix (only non-zero values)
    data_matrix = df[abundance_cols].replace(0, np.nan)
    corr_matrix = data_matrix.corr(method='pearson')
    
    # Hierarchical clustering
    linkage_matrix = linkage(corr_matrix, method='average')
    
    # Create figure
    fig = plt.figure(figsize=(14, 12))
    
    # Dendrogram
    ax1 = fig.add_axes([0.05, 0.1, 0.15, 0.6])
    dendrogram(linkage_matrix, orientation='left', ax=ax1)
    ax1.set_xticks([])
    ax1.set_yticks([])
    
    # Heatmap
    ax2 = fig.add_axes([0.22, 0.1, 0.6, 0.6])
    dendro_idx = dendrogram(linkage_matrix, no_plot=True)['leaves']
    corr_sorted = corr_matrix.iloc[dendro_idx, dendro_idx]
    
    im = ax2.imshow(corr_sorted, cmap='coolwarm', aspect='auto', vmin=0, vmax=1)
    ax2.set_xticks(range(len(corr_sorted)))
    ax2.set_yticks(range(len(corr_sorted)))
    ax2.set_xticklabels(corr_sorted.columns, rotation=90, fontsize=8)
    ax2.set_yticklabels(corr_sorted.index, fontsize=8)
    ax2.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Colorbar
    ax3 = fig.add_axes([0.85, 0.1, 0.03, 0.6])
    plt.colorbar(im, cax=ax3, label='Pearson Correlation')
    
    plt.savefig(output_file, bbox_inches='tight')
    plt.close()
    
    # Calculate statistics
    correlation_stats = {
        'mean_correlation': corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].mean(),
        'min_correlation': corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].min(),
        'max_correlation': corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].max()
    }
    
    return correlation_stats


def plot_pca(df, abundance_cols, metadata_df, group_column, output_file, 
             title="PCA Analysis"):
    """
    Perform PCA and visualize the first two principal components.
    
    Args:
        df (DataFrame): Expression data
        abundance_cols (list): List of abundance column names
        metadata_df (DataFrame): Metadata with sample information
        group_column (str): Column name for coloring points (e.g., 'treatment', 'group_id')
        output_file (str): Path to save the plot
        title (str): Plot title
    """
    # Prepare data (transpose so samples are rows)
    data_matrix = df[abundance_cols].T.replace(0, np.nan).fillna(df[abundance_cols].mean(axis=1))
    
    # Standardize
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data_matrix)
    
    # PCA
    pca = PCA(n_components=min(len(abundance_cols), 10))
    pca_result = pca.fit_transform(data_scaled)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # PC1 vs PC2
    if metadata_df is not None and group_column in metadata_df.columns:
        # Map sample names to groups
        sample_to_group = dict(zip(metadata_df['col_name'], metadata_df[group_column]))
        groups = [sample_to_group.get(col, 'Unknown') for col in abundance_cols]
        
        unique_groups = list(set(groups))
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_groups)))
        
        for i, group in enumerate(unique_groups):
            mask = [g == group for g in groups]
            ax1.scatter(pca_result[mask, 0], pca_result[mask, 1], 
                       c=[colors[i]], label=group, s=100, alpha=0.7, edgecolors='black')
    else:
        ax1.scatter(pca_result[:, 0], pca_result[:, 1], 
                   c='steelblue', s=100, alpha=0.7, edgecolors='black')
    
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12)
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12)
    ax1.set_title(title, fontsize=14, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Scree plot
    ax2.bar(range(1, len(pca.explained_variance_ratio_) + 1), 
            pca.explained_variance_ratio_ * 100, 
            color='steelblue', alpha=0.7, edgecolor='black')
    ax2.plot(range(1, len(pca.explained_variance_ratio_) + 1), 
             pca.explained_variance_ratio_ * 100, 
             'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('Principal Component', fontsize=12)
    ax2.set_ylabel('Variance Explained (%)', fontsize=12)
    ax2.set_title('Scree Plot', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    plt.close()
    
    # Return variance explained
    pca_stats = {
        'pc1_variance': pca.explained_variance_ratio_[0] * 100,
        'pc2_variance': pca.explained_variance_ratio_[1] * 100,
        'cumulative_variance_2pc': sum(pca.explained_variance_ratio_[:2]) * 100
    }
    
    return pca_stats


def plot_cv_analysis(df, abundance_cols, metadata_df, group_column, output_file, 
                     title="Coefficient of Variation Analysis"):
    """
    Calculate and plot coefficient of variation (CV) for each protein within groups.
    
    Args:
        df (DataFrame): Expression data
        abundance_cols (list): List of abundance column names
        metadata_df (DataFrame): Metadata with sample information
        group_column (str): Column name for grouping (e.g., 'treatment', 'group_id')
        output_file (str): Path to save the plot
        title (str): Plot title
    """
    if metadata_df is None:
        print("Metadata required for CV analysis")
        return None
    
    # Map samples to groups
    sample_to_group = dict(zip(metadata_df['col_name'], metadata_df[group_column]))
    
    # Calculate CV for each group
    cv_results = []
    
    for protein_idx in df.index:
        for group in metadata_df[group_column].unique():
            group_samples = [col for col in abundance_cols if sample_to_group.get(col) == group]
            values = df.loc[protein_idx, group_samples]
            values_nonzero = values[values != 0]
            
            if len(values_nonzero) >= 2:
                cv = (values_nonzero.std() / values_nonzero.mean()) * 100 if values_nonzero.mean() != 0 else np.nan
                cv_results.append({
                    'protein': protein_idx,
                    'group': group,
                    'cv': cv,
                    'mean': values_nonzero.mean(),
                    'n_samples': len(values_nonzero)
                })
    
    cv_df = pd.DataFrame(cv_results)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Box plot of CV by group
    cv_df.boxplot(column='cv', by='group', ax=ax1)
    ax1.set_xlabel('Group', fontsize=12)
    ax1.set_ylabel('Coefficient of Variation (%)', fontsize=12)
    ax1.set_title('CV Distribution by Group', fontsize=12)
    ax1.axhline(y=20, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='20% CV')
    ax1.axhline(y=30, color='red', linestyle='--', linewidth=1, alpha=0.5, label='30% CV')
    ax1.legend()
    plt.suptitle('')  # Remove automatic title
    
    # Histogram of CV
    ax2.hist(cv_df['cv'].dropna(), bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax2.axvline(x=20, color='orange', linestyle='--', linewidth=2, label='20% CV')
    ax2.axvline(x=30, color='red', linestyle='--', linewidth=2, label='30% CV')
    ax2.set_xlabel('Coefficient of Variation (%)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('CV Distribution (All Groups)', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    plt.close()
    
    # Statistics
    cv_stats = {
        'median_cv': cv_df['cv'].median(),
        'mean_cv': cv_df['cv'].mean(),
        'proteins_above_20pct': (cv_df['cv'] > 20).sum(),
        'proteins_above_30pct': (cv_df['cv'] > 30).sum()
    }
    
    return cv_stats, cv_df


def plot_intensity_boxplots(df, abundance_cols, output_file, 
                            title="Expression Intensity Distribution"):
    """
    Create boxplots showing expression intensity distribution across samples.
    
    Args:
        df (DataFrame): Expression data
        abundance_cols (list): List of abundance column names
        output_file (str): Path to save the plot
        title (str): Plot title
    """
    # Prepare data for boxplot
    data_for_plot = []
    labels = []
    
    for col in abundance_cols:
        values = df[col][df[col] != 0].values
        if len(values) > 0:
            data_for_plot.append(values)
            labels.append(col.split(':')[-1] if ':' in col else col)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(max(14, len(abundance_cols) * 0.5), 8))
    
    bp = ax.boxplot(data_for_plot, labels=labels, patch_artist=True)
    
    # Color boxes
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.7)
    
    ax.set_xlabel('Sample', fontsize=12)
    ax.set_ylabel('Log2 Expression', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Rotate labels if too many samples
    if len(labels) > 10:
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=90, fontsize=8)
    else:
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    plt.close()


def generate_qc_report(df, abundance_cols, metadata_df, group_column, output_folder, 
                       sample_dict=None):
    """
    Generate comprehensive quality control report with all visualizations.
    
    Args:
        df (DataFrame): Expression data (after normalization, after filtering)
        abundance_cols (list): List of abundance column names
        metadata_df (DataFrame): Metadata with sample information
        group_column (str): Column for grouping samples
        output_folder (str): Folder to save QC outputs
        sample_dict (dict): Optional dictionary mapping groups to sample lists
    
    Returns:
        dict: Summary statistics from all QC analyses
    """
    os.makedirs(output_folder, exist_ok=True)
    
    qc_summary = {}
    
    print("  → Generating missing value heatmap...")
    missing_stats = create_missing_value_heatmap(
        df, abundance_cols, 
        os.path.join(output_folder, 'missing_values_heatmap.png')
    )
    qc_summary['missing_values'] = missing_stats
    
    print("  → Analyzing protein distributions per sample...")
    normality_df = plot_protein_distributions_per_sample(
        df, abundance_cols, 
        os.path.join(output_folder, 'distributions')
    )
    qc_summary['normality_tests'] = normality_df.to_dict('records')
    
    print("  → Creating sample correlation heatmap...")
    corr_stats = plot_sample_correlation_heatmap(
        df, abundance_cols,
        os.path.join(output_folder, 'sample_correlation.png')
    )
    qc_summary['correlation'] = corr_stats
    
    print("  → Performing PCA analysis...")
    pca_stats = plot_pca(
        df, abundance_cols, metadata_df, group_column,
        os.path.join(output_folder, 'pca_analysis.png')
    )
    qc_summary['pca'] = pca_stats
    
    print("  → Calculating coefficient of variation...")
    cv_stats, cv_df = plot_cv_analysis(
        df, abundance_cols, metadata_df, group_column,
        os.path.join(output_folder, 'cv_analysis.png')
    )
    cv_df.to_csv(os.path.join(output_folder, 'cv_values.csv'), index=False)
    qc_summary['cv'] = cv_stats
    
    print("  → Creating intensity boxplots...")
    plot_intensity_boxplots(
        df, abundance_cols,
        os.path.join(output_folder, 'intensity_boxplots.png')
    )
    
    # Save summary report
    summary_file = os.path.join(output_folder, 'qc_summary.txt')
    with open(summary_file, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("QUALITY CONTROL SUMMARY REPORT\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("MISSING VALUES:\n")
        f.write(f"  Total proteins: {missing_stats['total_proteins']}\n")
        f.write(f"  Total samples: {missing_stats['total_samples']}\n")
        f.write(f"  Average missing %: {missing_stats['avg_missing_pct']:.2f}%\n")
        f.write(f"  Max missing %: {missing_stats['max_missing_pct']:.2f}%\n")
        f.write(f"  Samples with >20% missing: {missing_stats['samples_above_20pct']}\n")
        f.write(f"  Samples with >50% missing: {missing_stats['samples_above_50pct']}\n\n")
        
        f.write("SAMPLE CORRELATION:\n")
        f.write(f"  Mean correlation: {corr_stats['mean_correlation']:.3f}\n")
        f.write(f"  Min correlation: {corr_stats['min_correlation']:.3f}\n")
        f.write(f"  Max correlation: {corr_stats['max_correlation']:.3f}\n\n")
        
        f.write("PCA:\n")
        f.write(f"  PC1 variance explained: {pca_stats['pc1_variance']:.2f}%\n")
        f.write(f"  PC2 variance explained: {pca_stats['pc2_variance']:.2f}%\n")
        f.write(f"  Cumulative (PC1+PC2): {pca_stats['cumulative_variance_2pc']:.2f}%\n\n")
        
        f.write("COEFFICIENT OF VARIATION:\n")
        f.write(f"  Median CV: {cv_stats['median_cv']:.2f}%\n")
        f.write(f"  Mean CV: {cv_stats['mean_cv']:.2f}%\n")
        f.write(f"  Proteins with CV >20%: {cv_stats['proteins_above_20pct']}\n")
        f.write(f"  Proteins with CV >30%: {cv_stats['proteins_above_30pct']}\n\n")
    
    print(f"  ✓ QC report saved to: {output_folder}")
    
    return qc_summary


# Example usage when integrated into the main pipeline:
if __name__ == "__main__":
    # This is an example of how to use the QC module
    # In practice, this would be called from your main analysis script
    
    print("Quality Control Module loaded successfully!")
    print("\nAvailable QC functions:")
    print("  - create_missing_value_heatmap()")
    print("  - plot_protein_distributions_per_sample()")
    print("  - plot_sample_correlation_heatmap()")
    print("  - plot_pca()")
    print("  - plot_cv_analysis()")
    print("  - plot_intensity_boxplots()")
    print("  - generate_qc_report() [runs all QC analyses]")
