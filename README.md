# cell_segmentation
By Ben Beckschäfer and Joelle Enkelmann

## Setup (Python 3.14)

```bash
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp example.env .env
```

- Activate the virtual environment in every new terminal.
- Deactivate it using `deactivate`.
- VS Code: select the `.venv` interpreter via "Python: Select Interpreter".

## Configuration

Set the following two absolute paths in `.env`:

```dotenv
PROJECT_ROOT="Your absolute path to the project root"
DATASET_ROOT="Your absolute path to the dataset"

# Dataset splits
DATASET_TRAIN=${DATASET_ROOT}/train
DATASET_VAL=${DATASET_ROOT}/val
```

All generated files are stored in subdirectories relative to `PROJECT_ROOT`.

## Dataset

The dataset is not part of the repo (`dataset/` is git-ignored). Get it from the course materials and place it like this:
```
dataset/
├── train/
│   ├── imgs/
│   └── masks/
└── val/
    ├── imgs/
    └── masks/
```

In `.env`, set `DATASET_TRAIN` and `DATASET_VAL` to the **absolute** paths of `train/` and `val/`.

## Phase 1: Dataset and Visualization

Run the following command from the project root to visualize a single image and its six segmentation masks:

```bash
python -m src.visualizer --id 3
```

The ID can be specified using `--id`. If no ID is provided, the default sample ID is `0`.
The visualization is saved to:

```text
${PROJECT_ROOT}/outputs/visualization_<id>.png
```

## Rules

- Installed a new package? Update `requirements.txt` in the same commit, with an exact version (`package==x.y.z`).
