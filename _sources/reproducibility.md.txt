# Manuscript Reproducibility

The `paper/` directory organizes every figure, table, and supplementary analysis from the manuscript into self-contained numbered stages:

| Stage | Directory | Description |
|---|---|---|
| **00** | `paper/00_data/` | Full data schema and `p13` curation documentation (`data_README.md`) |
| **01** | `paper/01_benchmark_p13/` | 5-fold CV and held-out test benchmarking of PAIRWISE vs. deep and classical baselines |
| **02** | `paper/02_wetlab_btki/` | Wet-lab validation of predicted BTKi combinations |
| **03** | `paper/03_network_pathway/` | RWR restart-probability sweep and PPI/network null-model evaluations |
| **04** | `paper/04_patient_stratification/` | DLBCL patient stratification (Lenz/Staudt cohort, $n = 229$), Kaplan–Meier & multivariable Cox |
| **05** | `paper/05_dlbcl_hts/` | External DLBCL high-throughput combination screening benchmark (Griner TMD8) |
| **06** | `paper/06_dream_benchmark/` | AstraZeneca-Sanger DREAM Drug Combination Challenge benchmark (DIGRE, RACS, DrugComboRanker, SynGen) |
| **07** | `paper/07_ablation_sensitivity/` | Modality ablation studies and Loewe synergy threshold sensitivity (`0, 5, 10, 20`) |
| **08** | `paper/08_explainability_shap/` | SHAP modality share decomposition and pathway enrichment modules |
| **09** | `paper/09_supplement_analyses/` | Scaffold splits, cell-lineage analyses, permutation tests, and bootstrap PR-AUC CIs |
