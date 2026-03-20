# Additional Quality Control Recommendations for Proteomics Analysis

## Currently Implemented QC Checks

### 1. **Missing Value Analysis** ✅
- **Binary heatmap** showing protein detection across samples
- **Per-sample missing value percentage**
- **Interpretation**: 
  - Samples with >50% missing values may need exclusion
  - Consistent patterns may indicate technical issues

### 2. **Protein Expression Distribution** ✅
- **Histogram + Q-Q plots** for each sample
- **Shapiro-Wilk normality test**
- **Interpretation**:
  - Log2-transformed data should approximate normal distribution
  - Skewness/kurtosis values help identify data quality issues

### 3. **Sample Correlation** ✅
- **Pearson correlation heatmap** with hierarchical clustering
- **Interpretation**:
  - Biological replicates should cluster together (correlation >0.8)
  - Unexpected clustering may indicate batch effects or sample swaps

### 4. **Principal Component Analysis (PCA)** ✅
- **PC1 vs PC2 scatter plot** colored by groups
- **Scree plot** showing variance explained
- **Interpretation**:
  - Samples should cluster by experimental condition
  - Outliers may indicate technical problems

### 5. **Coefficient of Variation (CV)** ✅
- **CV distribution** within groups
- **Interpretation**:
  - Technical replicates: CV <15% expected
  - Biological replicates: CV 20-30% acceptable
  - CV >30% suggests high variability

### 6. **Intensity Distribution** ✅
- **Boxplots** showing overall expression levels per sample
- **Interpretation**:
  - Median intensity should be similar across samples
  - Large differences may indicate loading/normalization issues

---

## Additional QC Checks to Consider

### 7. **Batch Effect Detection**
**What**: Identify systematic non-biological variation between sample batches

**How to implement**:
```python
def plot_batch_effects(df, abundance_cols, batch_info, output_file):
    """
    Use PCA colored by batch (run date, MS instrument, etc.)
    If batch explains more variance than biology → correction needed
    """
    # Color PCA by batch_info instead of biological group
    # If batches cluster together, apply batch correction (e.g., ComBat)
```

**When to use**: 
- Samples processed on different days/instruments
- Large studies with multiple MS runs

**Tools**: `pycombat` or R's `sva` package

---

### 8. **Replicate Reproducibility**
**What**: Assess consistency between technical/biological replicates

**How to implement**:
```python
def assess_replicate_concordance(df, replicate_pairs):
    """
    Calculate:
    - Pearson correlation between replicates
    - Median absolute deviation (MAD)
    - Bland-Altman plots
    """
    # Scatter plots comparing replicate pairs
    # Expected correlation: >0.95 for technical, >0.8 for biological
```

**Interpretation**:
- Low correlation (<0.7) suggests technical problems
- Identify and potentially exclude low-quality replicates

---

### 9. **Dynamic Range Analysis**
**What**: Assess the detection range of the MS instrument

**How to implement**:
```python
def plot_dynamic_range(df, abundance_cols, output_file):
    """
    Plot min-max intensity range per sample
    Histogram of all intensity values
    """
    # Check for saturation (clipping at high end)
    # Check for noise floor (minimum detectable signal)
```

**Expected**: 3-4 orders of magnitude for most MS platforms

---

### 10. **Protein Identification Overlap**
**What**: Venn diagrams showing protein detection across samples/groups

**How to implement**:
```python
from matplotlib_venn import venn2, venn3

def plot_protein_overlap(df, group1_samples, group2_samples, output_file):
    """
    Show how many proteins are unique/shared between conditions
    """
    # Helps identify condition-specific proteins
    # Low overlap may indicate data quality issues
```

---

### 11. **Peptide-to-Protein Ratio**
**What**: Number of peptides per protein (if available in raw data)

**Why important**:
- Proteins with only 1 peptide are less reliable
- Filter out "one-hit wonders" in discovery proteomics

**Recommendation**: Require ≥2 unique peptides for confident identification

---

### 12. **Fold-Change vs Expression Plot**
**What**: MA plot (M = log fold-change, A = mean expression)

**How to implement**:
```python
def plot_ma_plot(results_df, output_file):
    """
    X-axis: mean expression
    Y-axis: log2 fold-change
    Color by significance
    """
    # Identifies expression-dependent bias
    # Should see symmetric distribution around y=0
```

**Interpretation**: Systematic trends suggest normalization issues

---

### 13. **Volcano Plot with QC Overlay**
**What**: Enhanced volcano plot showing data quality metrics

**How to implement**:
```python
def plot_volcano_with_qc(results_df, cv_df, output_file):
    """
    Standard volcano plot but:
    - Point size = number of valid values
    - Color intensity = CV
    - Shape = passed QC filters
    """
    # Highlights if significant hits are also high-quality
```

---

### 14. **Contaminant Detection**
**What**: Flag common lab contaminants (keratins, albumin, IgG)

**How to implement**:
```python
COMMON_CONTAMINANTS = [
    'KRT1', 'KRT2', 'KRT10',  # Keratins (skin)
    'ALB', 'ALBU',             # Albumin (serum)
    'IGHG', 'IGKC',            # Immunoglobulins
    'TRY', 'TRYP'              # Trypsin
]

def flag_contaminants(df, gene_symbol_col='Gene Symbol'):
    """
    Add 'is_contaminant' column
    Report contamination levels
    """
```

**Action**: Exclude or report separately

---

### 15. **Sample Loading Check**
**What**: Total protein intensity per sample

**How to implement**:
```python
def plot_total_intensity(df, abundance_cols, output_file):
    """
    Sum all protein intensities per sample
    Should be similar across samples
    """
    # Large differences (>2-fold) indicate loading errors
    # May need re-normalization
```

---

### 16. **Missing Value Pattern Analysis**
**What**: Check if missing values are random (MCAR) or systematic (MNAR)

**How to implement**:
```python
def analyze_missing_patterns(df, abundance_cols):
    """
    - Are low-abundance proteins more likely missing? (MNAR)
    - Are missing values random across samples? (MCAR)
    """
    # Plot: % missing vs mean expression
    # If negative correlation → MNAR (consider imputation)
```

**Impact**: Determines appropriate imputation strategy

---

### 17. **Retention Time QC** (if available)
**What**: Check consistency of peptide retention times across runs

**Requires**: LC-MS retention time data

**Why**: Drift in retention times indicates chromatography issues

---

### 18. **Mass Accuracy Check** (if available)
**What**: Distribution of mass errors (ppm)

**Expected**: Most peptides within ±5 ppm for high-resolution MS

**Indicates**: Instrument calibration quality

---

## Suggested Workflow Integration

```python
# In your main pipeline, add QC at these stages:

# 1. After data loading (raw data QC)
qc_raw = generate_qc_report(raw_df, ..., output_folder="QC/01_raw")

# 2. After normalization (check normalization effectiveness)
qc_normalized = generate_qc_report(norm_df, ..., output_folder="QC/02_normalized")

# 3. After filtering (final dataset QC)
qc_filtered = generate_qc_report(filtered_df, ..., output_folder="QC/03_filtered")

# 4. After differential analysis (results QC)
plot_ma_plot(results_df, "QC/04_ma_plot.png")
plot_volcano_with_qc(results_df, cv_df, "QC/04_volcano_qc.png")
```

---

## Red Flags to Watch For

| Issue | Threshold | Action |
|-------|-----------|--------|
| Sample correlation | <0.7 for replicates | Exclude sample |
| Missing values | >50% per sample | Exclude sample |
| CV within group | >50% for many proteins | Check technical variation |
| PCA outliers | >3 SD from group centroid | Investigate/exclude |
| Total intensity | >2-fold difference | Re-normalize or exclude |
| Failed normality | Shapiro p < 0.001 for all samples | Check log transformation |

---

## Recommended Software/Packages

- **Perseus** (MaxQuant ecosystem): Comprehensive proteomics QC
- **MSstats**: Statistical analysis with built-in QC
- **Progenesis QI**: Commercial with extensive QC dashboards
- **LFQ-Analyst**: Web-based QC and analysis
- **R/Bioconductor**: `MSnbase`, `proteomics`, `limma`

---

## Final Recommendations

### Minimal QC Report Should Include:
1. ✅ Missing value heatmap
2. ✅ Sample correlation heatmap
3. ✅ PCA plot
4. ✅ CV analysis
5. ✅ Intensity boxplots
6. ✅ Normality tests

### Extended QC (for publication):
Add items 7-10 from above, plus:
- Peptide counts per protein
- MA plot
- Batch effect analysis
- Contaminant report

### Critical for Multi-Batch Studies:
- Batch effect PCA (item 7)
- Batch-corrected normalization
- QC samples (pooled standards) tracked across runs
