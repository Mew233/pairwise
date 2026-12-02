# Installation

## System dependencies

`pairwise` requires **Python 3.10+**, PyTorch, and DGL (with CUDA wheels matching your GPU driver if training on GPU).

```bash
conda create -n pairwise python=3.10
conda activate pairwise

# Install PyTorch and DGL with CUDA 12.1 wheels first
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install dgl==2.4.0 -f https://data.dgl.ai/wheels/torch-2.3/cu121/repo.html
```

## Install PAIRWISE

```bash
git clone https://github.com/Mew233/pairwise.git
cd pairwise
pip install -e .
```

Verify installation:

```bash
python -c "import pairwise; print(pairwise.__version__)"
```

## Data and Pretrained Weights

Download the curated `data/`, pretrained `weights/`, and reference `results/` from Figshare ([10.6084/m9.figshare.33950731](https://doi.org/10.6084/m9.figshare.33950731)) and place them in the repository root (or configure `PAIRWISE_HOME`, `PAIRWISE_DATA_ROOT`, `PAIRWISE_WEIGHTS_DIR`, `PAIRWISE_RESULTS_DIR`):

```
data/
├── synergy_data/p13/p13_trueset.csv
├── cell_line_data/CCLE/
├── cell_line_data/tcga/tcga_encoder.pth
├── drug_data/
└── gene_sets/
```

To fetch optional GROVER and DLBCL classifier assets:

```bash
python scripts/download_grover.py
```
