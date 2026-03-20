#!/usr/bin/env python3
"""
GO Enrichment Analysis Tool

Performs Gene Ontology enrichment analysis on a list of UniProt IDs from an input file,
generating both statistical results and visualization plots.
"""

from UniProtMapper import ProtMapper
import pandas as pd
from pathlib import Path

from goatools.obo_parser import GODag
from goatools.anno.genetogo_reader import Gene2GoReader
from goatools.go_enrichment import GOEnrichmentStudy
from goatools.godag_plot import plot_gos, plot_results, plot_goid2goobj

import matplotlib.pyplot as plt
import numpy as np

import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="pkg_resources is deprecated")

# function to convert UniProt to EnterGene ID

def map_uniprot_to_entrez(uniprot_ids, from_db='UniProtKB_AC-ID', to_db='GeneID'):
    """
    Maps UniProt IDs to Entrez Gene IDs using UniProtMapper.
    
    Parameters:
    - uniprot_ids: list of UniProt IDs (e.g., ['P12345', 'Q67890']) OR path to file
    - from_db: source ID type (default: 'UniProtKB_AC-ID')
    - to_db: target ID type (default: 'GeneID')
    """
    # If input is a path, read the file
    if isinstance(uniprot_ids, (str, Path)):
        with open(uniprot_ids) as f:
            uniprot_ids = [line.strip() for line in f if line.strip()]
    
    mapper = ProtMapper()
    result, failed = mapper.get(ids=uniprot_ids, from_db=from_db, to_db=to_db)
    
    return (result if isinstance(result, pd.DataFrame) 
            else pd.DataFrame(columns=["From", "To"])), failed



def open_file():
    """
    Opens a file dialog to select a file containing gene names.
    
    Returns:
    - uniprot_ids: list of gene names (str), with headers removed
    """
    while True:
        filepath = input("Enter file path: ").strip()
        if Path(filepath).exists():
            break
        print("File not found. Please try again.")

    with open(filepath, "r") as f:
        uniprot_ids = [
            line.strip()
            for line in f
            if line.strip()                           # skip empty lines
            and not line.startswith("Upregulated")    # skip header
            and not line.startswith("Downregulated")  # skip header
            and not set(line.strip()) == {"="}        # skip separator lines
        ]

    return uniprot_ids
    


def prepare_data(uniprot_ids):
    
    # 1. Load GO ontology
    obo_file = "../go_data/go-basic.obo"
    go_dag = GODag(obo_file)
    namespace= 'None'  # Use 'BP', 'MF', 'CC' or None for all

    # 2. Load annotations using the recommended Gene2GoReader
    gene2go_file = "../go_data/gene2go"
    obj_anno = Gene2GoReader(gene2go_file, taxids=[10090])  # Mouse taxid
    geneid2gos_mouse = obj_anno.get_id2gos(namespace=namespace)  # Use 'BP', 'MF', 'CC' or None for all ++++ CHECK HERE!!!++++

    # 3. Define population 
    pop_genes = list(geneid2gos_mouse.keys())  # Background genes (all annotated mouse genes)

    # 4. Load study genes
    mapping_df, failed_ids = map_uniprot_to_entrez(uniprot_ids)

    # Convert to dictionary
    uniprot2entrez = dict(zip(mapping_df['From'], mapping_df['To']))
    study_genes_entrez = set(uniprot2entrez.values())


    # Convert all Entrez IDs to integers (to match geneid2gos_mouse keys)
    study_genes_entrez = {int(entrez) for entrez in uniprot2entrez.values() if entrez.isdigit()}

        # 4. Run enrichment analysis - try different method specifications
    try:
        # Finally try with FDR
        goea_obj = GOEnrichmentStudy(
            pop_genes,
            geneid2gos_mouse,
            go_dag,
            methods=['bonferroni'], # 'fdr_br'
            propagate_counts=True,
            alpha=0.05)
    except Exception as e:
        print(f"Error: {e}")
        # Try with a very basic configuration
        goea_obj = GOEnrichmentStudy(pop_genes, geneid2gos_mouse, go_dag)

    return goea_obj, study_genes_entrez


def save_go_results(sig_results_sorted, study_genes_entrez, input_file=None, output_file=None):
    """
    Save all significant GO enrichment results to a CSV file.
    
    Parameters:
    - sig_results_sorted: List of significant GOEA results (sorted by p-value)
    - study_genes_entrez: Set of Entrez IDs used in the study
    - input_file: (Optional) Input file path used to generate output filename
    - output_file: (Optional) Explicit output file path
    
    Returns:
    - Path to the created CSV file
    """
    # Convert results to dictionary format
    results_data = []
    for r in sig_results_sorted:
        results_data.append({
            'GO_ID': f"GO:{r.GO}",
            'Term': r.name,
            'p_value': r.p_bonferroni,
            'p_fdr': getattr(r, 'p_fdr_bh', None),
            'study_count': getattr(r, 'study_count', '?'),
            'study_ratio': f"{getattr(r, 'study_count', '?')}/{len(study_genes_entrez)}",
            'enrichment_ratio': getattr(r, 'ratio_in_study', (None, None))[0] / 
                              getattr(r, 'ratio_in_study', (1, 1))[1] if hasattr(r, 'ratio_in_study') else None,
            'namespace': getattr(r, 'namespace', None)
        })
    
    # Create DataFrame
    results_df = pd.DataFrame(results_data)
    
    # Determine output filename
    if output_file:
        csv_path = Path(output_file)
    elif input_file:
        csv_path = Path(input_file).with_name(Path(input_file).stem + "_GO_enrichment_results.csv")
    else:
        csv_path = Path("GO_enrichment_results.csv")
    
    # Save to CSV
    results_df.to_csv(csv_path, index=False, float_format="%.3g")  # 3 significant digits
    
    print(f"✅ Saved {len(results_df)} significant GO terms to: {csv_path}")
    return csv_path



def plot_go_enrichment(sig_results_sorted, top_n=20, filename='go_enrichment.png'):
    """
    Plot a horizontal bar chart of the top enriched GO terms.

    Parameters
    ----------
    sig_results_sorted : list
        A sorted list of results objects with attributes:
        - GO (GO term ID)
        - name (GO term name)
        - p_bonferroni (adjusted p-value)
        - study_count (gene count)
    top_n : int, optional
        Number of top terms to display (default=20).
    filename : str, optional
        Name of the output PNG file (default='go_enrichment.png').
    """
    
    # Prepare data
    terms = [f"{r.GO}\n{r.name}" for r in sig_results_sorted[:top_n]]
    p_values = [-np.log10(r.p_bonferroni) for r in sig_results_sorted[:top_n]]
    counts = [r.study_count for r in sig_results_sorted[:top_n]]

    # Create plot
    plt.figure(figsize=(10, 8))
    bars = plt.barh(terms, p_values, color='dodgerblue')
    plt.xlabel('-log10(p-value)')
    plt.title('Top Enriched GO Terms')
    plt.gca().invert_yaxis()  # Highest p-value at top

    # Add gene counts to bars
    for bar, count in zip(bars, counts):
        width = bar.get_width()
        plt.text(width * 0.95, bar.get_y() + bar.get_height() / 2,
                 f"{count} genes", ha='right', va='center', color='white')

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()




uniprot= open_file()
goea_obj, study_genes_entrez = prepare_data(uniprot)
goea_results = goea_obj.run_study(study_genes_entrez)

# Get significant results (adjust threshold if needed)
sig_results = [r for r in goea_results if r.p_bonferroni < 0.05] #p_fdr_bh

# Sort by p-value (most significant first)
sig_results_sorted = sorted(sig_results, key=lambda x: x.p_bonferroni) #p_fdr_bh

output_csv = save_go_results(
    sig_results_sorted,
    study_genes_entrez,
    output_file="custom_results.csv"
)

plot_go_enrichment(sig_results_sorted, top_n=15, filename="my_GO_plot.png")