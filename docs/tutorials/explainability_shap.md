# SHAP Explainability & Pathway Attribution

PAIRWISE supports feature-level SHAP attributions across all three input modalities to identify the biological pathways driving predicted drug synergy.

## Run SHAP Attribution

```bash
python -m pairwise.main \
  --model pairwise \
  --synergy_df p13 \
  --train_test_mode test \
  --SHAP_analysis True
```

Outputs are written to `results/shap_df_<model>_<expected_value>_<dataset>.txt` together with the matched feature matrix `feat_df_*`.

## Modality Attribution Shares (30-Combination Analysis)

| Input Modality | Share of Total $|$SHAP$|$ |
|---|---:|
| **Drug–Target Network (RWR-DTI)** | **59.2%** |
| **Tumour Transcriptome** | **21.7%** |
| **Chemical Structure (GROVER)** | **19.1%** |

Enrichment of top SHAP-ranked genes recovers **B-cell receptor (BCR) signalling**, **PI3K–AKT–mTOR**, and **NF-$\kappa$B** pathway modules for BTKi combinations (see `paper/08_explainability_shap/results/`).
