# Welcome to PAIRWISE's documentation!

```{figure} _static/pairwise_logo.svg
:align: right
:width: 130px
```

**PAIRWISE** is a deep learning framework for predicting effective personalized drug combinations in cancer. It fuses three biological modalities—molecular graphs of the two compounds (**GROVER** embeddings), their drug–target interaction (DTI) profiles propagated over a **STRING** protein–protein interaction network via Random Walk with Restart (RWR), and the tumour sample transcriptome encoded by a TCGA-pretrained autoencoder—through a multi-head attention architecture into a single synergy probability.

- **Source code**: [github.com/Mew233/pairwise](https://github.com/Mew233/pairwise)
- **Data & pretrained weights**: [Figshare (10.6084/m9.figshare.33950731)](https://doi.org/10.6084/m9.figshare.33950731)
- **Interactive web explorers**: [Synergy Explorer](https://mew233.shinyapps.io/synergyy_shinyr/) · [BTKi Explorer](https://mew233.shinyapps.io/PAIRWISE_Explorer/)

```{toctree}
:maxdepth: 2
:caption: Getting started

about
installation
tutorials
```

```{toctree}
:maxdepth: 2
:caption: API Reference

api
```

```{toctree}
:maxdepth: 2
:caption: Datasets

datasets
```

```{toctree}
:maxdepth: 2
:caption: Reproducibility

reproducibility
```
