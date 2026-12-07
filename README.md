# cell_segmentation

## Setup (Python 3.14)

```bash
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp example.env .env          # set DATASET_TRAIN and DATASET_VAL
```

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

## Using the venv

- Activate (in every new terminal): `source .venv/bin/activate`
- Deactivate: `deactivate`
- VS Code: select the `.venv` interpreter (Cmd+Shift+P → "Python: Select Interpreter")

## Rules

- Installed a new package? Update `requirements.txt` in the same commit, with an exact version (`package==x.y.z`).

