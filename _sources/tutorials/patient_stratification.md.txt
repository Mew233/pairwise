# DLBCL Patient Stratification & Survival

PAIRWISE can score bulk patient tumour transcriptomes to stratify patients into predicted responders (`BTKiCombo(+)`) and non-responders (`BTKiCombo(-)`). In `paper/04_patient_stratification/`, PAIRWISE is applied to the Lenz/Staudt DLBCL cohort ($n = 229$).

## Run the Stratification Pipeline

```bash
cd paper/04_patient_stratification

# 1. Score each patient and assign BTKiCombo(+/-)
python pairwise_patient_inference.py

# 2. Kaplan-Meier survival curves
Rscript fig_ls_km_n229.R

# 3. Multivariable Cox proportional hazards regression
python fit_ls_cox.py
```

## Multivariable Cox Results ($n = 229$)

`fit_ls_cox.py` fits $\text{PFS} \sim \text{BTKiCombo} + \text{age} + \text{COO} + \text{genetic subtype}$:

| Covariate | Hazard Ratio (HR) | 95% CI | $p$-value |
|---|---:|---|---:|
| **BTKiCombo(+)** | **0.641** | [0.424, 0.969] | **0.035** |
| Age (per year) | 1.019 | [1.006, 1.033] | 0.0046 |
| COO: GCB (vs ABC) | 0.366 | [0.196, 0.685] | 0.0017 |
| Genetic subtype: MCD (vs Other) | 2.287 | [1.239, 4.223] | 0.0082 |

The predicted `BTKiCombo(+)` group retains a significantly lower hazard after adjusting for age, cell-of-origin (COO), and genetic subtype.
