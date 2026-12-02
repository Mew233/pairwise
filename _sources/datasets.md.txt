# Datasets & Weights

All training inputs, pretrained checkpoints, and benchmark predictions are archived on Figshare: **[https://doi.org/10.6084/m9.figshare.33950731](https://doi.org/10.6084/m9.figshare.33950731)**.

## Gold-Standard `p13` Synergy Dataset

- **File**: `data/synergy_data/p13/p13_trueset.csv`
- **Scale**: **304,632** drug1–drug2–cell-line records spanning **1,275 drugs** × **163 cancer cell lines**, harmonized from 13 public high-throughput screens with recomputed Loewe, Bliss, ZIP, and HSA synergy scores (SynergyFinder v3.0).

## Feature Banks (`data/`)

| Directory | Key Files | Description |
|---|---|---|
| `data/drug_data/` | `input_drug_data.npy`, `structures.sdf`, `smiles.grover/`, `rwr_sweep/` | GROVER molecular embeddings, Morgan fingerprints, SMILES graphs, DrugTargetCommons v2.0 DTI profiles, and RWR-propagated DTI matrices ($\alpha \in [0.1, 0.9]$) |
| `data/cell_line_data/CCLE/` | `CCLE_exp.csv`, `CCLE_cn.csv`, `CCLE_mut.csv`, `CCLE_GSVA_scores.csv`, `input_cellline_data.npy` | CCLE multi-omics profiles and GSVA pathway scores |
| `data/cell_line_data/PPI/` | `string_network`, `protein-protein_network.csv`, `edge_index_PPI_0.95.npy` | STRING human PPI network used for RWR propagation and null controls |
| `data/cell_line_data/tcga/` | `tcga_exp.csv`, `tcga_encoder.pth` | Pan-cancer TCGA transcriptomes and frozen pretrained autoencoder |
| `data/cell_line_data/Customized/` | `TCGA_PAN_RNA_TPM`, `tcga_DLBC_exp.csv`, `crc_exp.csv` | Bulk patient transcriptomes for clinical stratification |

## Pretrained Model Checkpoints (`weights/`)

- `best_model_pairwise.pth` — Main PAIRWISE model trained on `p13` (**held-out AUROC 0.8444**, 5-fold CV **0.8520 ± 0.0030**).
- Baseline checkpoints: `best_model_transynergy_liu.pth`, `best_model_multitaskdnn_kim.pth`, `best_model_deepsynergy_preuer.pth`, `best_model_deepdds_wang.pth`, `best_model_matchmaker_brahim.pth`, `best_model_TGSynergy.pth`, `best_model_graphsynergy.pth`, and scikit-learn baselines (`LR`, `RF`, `ERT`, `XGBOOST`).
