# Quickstart: Inference & Training

PAIRWISE exposes both a clean Python API (`loadpairwise`, `Trainer`) and a command-line entry point (`pairwise-train` / `python -m pairwise.main`).

## 1. Python API: Load Pretrained Model and Predict

```python
from pairwise import loadpairwise

# Load trained checkpoint on CPU or GPU
model = loadpairwise("best_model_pairwise.pth", map_location="cpu")

# Predict synergy probabilities on assembled drug/cell features
probs, df_pred = model.predict(meta_df, features)
print(df_pred.head())
```

## 2. Python API: Train from Scratch

```python
from pairwise import Trainer

trainer = Trainer(
    model_name="pairwise",
    synergy_df="p13",
    lr=1e-4,
    batch_size=256,
    epochs=50,
    cv_folds=5,
    seed=42,
)
model, ckpt_path, val_results = trainer.train()
```

## 3. Command-Line Interface

Train on the `p13` benchmark (feature settings are loaded automatically from `pairwise/configs/config_<model>.json`):

```bash
python -m pairwise.main --model pairwise --synergy_df p13 --train_test_mode train
```

Evaluate a saved checkpoint on the held-out split:

```bash
python -m pairwise.main --model pairwise --synergy_df p13 --train_test_mode test
```

Predictions are saved to `results/predicts_{model}_{dataset}.txt` and checkpoints to `weights/best_model_{model}.pth`.
