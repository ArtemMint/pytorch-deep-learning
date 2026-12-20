# Modular PyTorch Image Classification Package

Modular PyTorch scripts built for the **05 — PyTorch Going Modular** and **08 — PyTorch Paper Replicating (ViT)** exercises.

## Structure

| File | Description |
| --- | --- |
| `__init__.py` | Re-exports `create_dataloaders`, `train`, `TinyVGG`, `ViT`, and `save_model`. |
| `get_data.py` | Downloads and extracts the `pizza_steak_sushi` image dataset into `data/pizza_steak_sushi/`. |
| `data_setup.py` | Builds PyTorch `ImageFolder` datasets and `DataLoader`s (`create_dataloaders`). |
| `model_builder.py` | Implements the `TinyVGG` CNN architecture. |
| `vit.py` | Implements `PatchEmbedding` and the `ViT` (Vision Transformer) architecture. |
| `engine.py` | Contains `train_step`, `test_step`, and the multi-epoch `train` loop with accuracy/loss tracking. |
| `train.py` | CLI script to train `TinyVGG` end-to-end and save weights to `models/`. |
| `predict.py` | CLI script to load a saved `TinyVGG` checkpoint and predict the class of a single image. |
| `utils.py` | Helper utilities (`save_model`) for persisting `state_dict` checkpoints. |

## Usage

Run commands from the `extras/exercises/modular_model/` directory (or adjust paths accordingly):

### 1. Download the dataset

```bash
python get_data.py
```

### 2. Train a TinyVGG model

```bash
python train.py \
  --num_epochs 10 \
  --batch_size 32 \
  --hidden_units 128 \
  --learning_rate 0.001 \
  --train_dir data/pizza_steak_sushi/train \
  --test_dir data/pizza_steak_sushi/test
```

The trained weights are saved to `models/05_going_modular_script_mode_tinyvgg_model.pth`.

### 3. Run inference on an image

```bash
python predict.py \
  --image path/to/image.jpg \
  --model_path models/05_going_modular_script_mode_tinyvgg_model.pth
```

### 4. Import as a Python package

```python
from extras.exercises.modular_model import (
    TinyVGG,
    ViT,
    create_dataloaders,
    train,
    save_model,
)
```
