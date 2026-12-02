# About PAIRWISE

**PAIRWISE** predicts whether a drug pair $(D_1, D_2)$ acts synergistically in a specific tumour sample $C$ by integrating chemical structure, network-propagated drug–target biology, and tumour transcriptomics inside a multi-modal transformer architecture.

## Multi-Modal Architecture

1. **Chemical Structure Stream (GROVER)**: Each drug's SMILES graph is encoded into a 3,285-dimensional pretrained GROVER molecular representation and projected into the shared latent dimension $d_{\text{model}}$.
2. **Drug–Target Network Stream (RWR-DTI)**: Known drug–target interactions from DrugTargetCommons v2.0 are seeded on the STRING human protein–protein interaction (PPI) network and propagated via Random Walk with Restart (RWR):

$$
p_{t+1} = (1 - \alpha) W p_t + \alpha p_0,
$$

capturing both direct targets and downstream signalling neighbourhoods.
3. **Tumour Transcriptome Stream (TCGA Autoencoder)**: Bulk or cell-line expression profiles are encoded through an autoencoder (`AE`) pretrained on pan-cancer TCGA transcriptomes (`tcga_encoder.pth`), yielding a compact cellular context representation.
4. **Attention Fusion & Synergy Head**: Drug-1, Drug-2, and cell-state tokens are fused through stacked multi-head self-attention layers (`Encoder`), producing a calibrated synergy probability $\hat{y} = P(\text{synergy} \mid D_1, D_2, C)$.

## Included Models & Baselines

The `pairwise` package ships with a unified training and evaluation harness (`--model <name>`) covering PAIRWISE and 11 reference baselines:

| Model | Cell features | Drug features | Reference |
|---|---|---|---|
| `pairwise` | Expression → TCGA autoencoder | GROVER embeddings + RWR-propagated DTI | This work |
| `transynergy_liu` | Expression → Transformer | RWR-propagated DTI | Liu & Xie (2021) |
| `multitaskdnn_kim` | Expression → DNN | Fingerprints + DTI | Kim et al. (2021) |
| `deepsynergy_preuer` | Expression → DNN | Chemical descriptors | Preuer et al. (2018) |
| `deepdds_wang` | Expression → MLP | SMILES → Graph → GCN | Wang et al. (2021) |
| `matchmaker_brahim` | Expression → DNN | Chemical descriptors | Kuru et al. (2021) |
| `TGSynergy` | Expression → GCN | SMILES → Graph → GCN | Zhu et al. (2022) |
| `graphsynergy` | Cell–protein + PPI → GCN | Drug–protein + PPI → GCN | Yang et al. (2021) |
| `LR`, `RF`, `ERT`, `XGBOOST` | Expression / CNV / mutation | DTI | Classical ML baselines |

## Citation

> Chengqi X., et al. *PAIRWISE: Deep Learning-based Prediction of Effective Personalized Drug Combinations in Cancer.*
