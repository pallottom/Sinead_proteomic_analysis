#!/usr/bin/env python3
"""
Batch GO Enrichment Analysis Tool

- Scans a folder for all *_gene_list.txt files
- Performs Gene Ontology enrichment analysis
- Saves results (CSV + figure) to GOA_results/
"""

from UniProtMapper import ProtMapper
import pandas as pd
from pathlib import Path

from goatools.obo_parser import GODag
from goatools.anno.genetogo_reader import Gene2GoReader
from goatools.go_enrichment import GOEnrichmentStudy

import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="pkg_resources is deprecated")

namespace="CC" #"BP", "CC", ""MF", or "None"


# -------------------------
# Mapping function
# -------------------------
def map_uniprot_to_entrez(uniprot_ids, from_db='UniProtKB_AC-ID', to_db='GeneID'):
    if isinstance(uniprot_ids, (str, Path)):
        with open(uniprot_ids) as f:
            uniprot_ids = [line.strip() for line in f if line.strip()]

    mapper = ProtMapper()
    result, failed = mapper.get(ids=uniprot_ids, from_db=from_db, to_db=to_db)

    return (result if isinstance(result, pd.DataFrame)
            else pd.DataFrame(columns=["From", "To"])), failed


# -------------------------
# File reader
# -------------------------
def open_file(filepath):
    with open(filepath, "r") as f:
        uniprot_ids = [
            line.strip()
            for line in f
            if line.strip()
            and not line.startswith("Upregulated")
            and not line.startswith("Downregulated")
            and not set(line.strip()) == {"="}
        ]
    return uniprot_ids


# -------------------------
# Data preparation
# -------------------------
def prepare_data(uniprot_ids, namespace=namespace):
    obo_file = "../go_data/go-basic.obo"
    go_dag = GODag(obo_file)


    gene2go_file = "../go_data/gene2go"
    obj_anno = Gene2GoReader(gene2go_file, taxids=[10090], godag=go_dag)
    geneid2gos_mouse = obj_anno.get_id2gos(namespace=namespace)

    pop_genes = list(geneid2gos_mouse.keys())

    mapping_df, failed_ids = map_uniprot_to_entrez(uniprot_ids)
    uniprot2entrez = dict(zip(mapping_df['From'], mapping_df['To']))

    study_genes_entrez = {int(e) for e in uniprot2entrez.values() if str(e).isdigit()}

    goea_obj = GOEnrichmentStudy(
        pop_genes,
        geneid2gos_mouse,
        go_dag,
        methods=['bonferroni'],
        propagate_counts=True,
        alpha=0.05
    )

    return goea_obj, study_genes_entrez


# -------------------------
# Save results
# -------------------------
def save_go_results(sig_results_sorted, study_genes_entrez, output_file):
    results_data = []
    for r in sig_results_sorted:
        results_data.append({
            'GO_ID': f"GO:{r.GO}",
            'Term': r.name,
            'p_value': r.p_bonferroni,
            'p_fdr': getattr(r, 'p_fdr_bh', None),
            'study_count': getattr(r, 'study_count', '?'),
            'study_ratio': f"{getattr(r, 'study_count', '?')}/{len(study_genes_entrez)}",
            'namespace': getattr(r, 'namespace', None)
        })

    results_df = pd.DataFrame(results_data)
    results_df.to_csv(output_file, index=False, float_format="%.3g")

    print(f"✅ Saved {len(results_df)} significant GO terms to: {output_file}")


# -------------------------
# Plot results
# -------------------------
def plot_go_enrichment(sig_results_sorted, top_n, filename):
    terms = [f"{r.GO}\n{r.name}" for r in sig_results_sorted[:top_n]]
    p_values = [-np.log10(r.p_bonferroni) for r in sig_results_sorted[:top_n]]
    counts = [r.study_count for r in sig_results_sorted[:top_n]]

    plt.figure(figsize=(10, 8))
    bars = plt.barh(terms, p_values, color='dodgerblue')
    plt.xlabel('-log10(p-value)')
    plt.title('Top Enriched GO Terms')
    plt.gca().invert_yaxis()

    for bar, count in zip(bars, counts):
        width = bar.get_width()
        plt.text(width * 0.95, bar.get_y() + bar.get_height() / 2,
                 f"{count} genes", ha='right', va='center', color='white')

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"📊 Figure saved to: {filename}")


# -------------------------
# Main loop over folder
# -------------------------
def main(folder):
    folder = Path(folder)
    output_dir = folder / "GOA_results_CC"
    output_dir.mkdir(exist_ok=True)

    files = list(folder.glob("*_gene_list.txt"))
    if not files:
        print("⚠️ No *_gene_list.txt files found.")
        return

    for file in files:
        print(f"\n🔎 Processing {file.name} ...")
        uniprot = open_file(file)
        goea_obj, study_genes_entrez = prepare_data(uniprot)
        goea_results = goea_obj.run_study(study_genes_entrez)

        sig_results = [r for r in goea_results if r.p_bonferroni < 0.05]
        sig_results_sorted = sorted(sig_results, key=lambda x: x.p_bonferroni)

        base_name = file.stem
        csv_out = output_dir / f"{base_name}_GO_results_CC.csv"
        fig_out = output_dir / f"{base_name}_GO_results_CC.png"

        save_go_results(sig_results_sorted, study_genes_entrez, csv_out)
        if sig_results_sorted:
            plot_go_enrichment(sig_results_sorted, top_n=20, filename=fig_out)


if __name__ == "__main__":
    folder = input("Enter folder path containing *_gene_list.txt files: ").strip()
    main(folder)
