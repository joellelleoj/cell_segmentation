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
python -m src.main --id 3
```

The ID can be specified using `--id`. If no ID is provided, the default sample ID is `0`.
The visualization is saved to:

```text
${PROJECT_ROOT}/outputs/visualization_<id>.png
```

## Phase 2: Similarity Search and Proxy Evaluation

```bash
python -m src.main --phase2
```

Performs the complete Phase 2 evaluation:

- Loads the original pretrained ResNet-50 model.
- Selects or loads 10 fixed search patches and 250 fixed candidates
  from the validation dataset.
- Ranks all candidates for each search patch using cosine similarity
  of the extracted feature vectors.
- Computes the six mask-based proxy measures for each search patch:
  - Negative RMSE: top-5, top-20 and inverse-rank-weighted average.
  - Chi-square kernel: top-5, top-20 and inverse-rank-weighted average.
- Averages the six measures across all 10 search patches.
- Generates top-10 and bottom-10 ranking visualizations for each
  search patch.

The averaged proxy measures are printed to the terminal. The complete rankings, cosine similarity scores, individual proxy measures and averaged measures are saved to a JSON file.

### Outputs

```text
${PROJECT_ROOT}/outputs/
├── phase2_eval_indices.json
├── phase2_results.json
├── phase2_top10_pattern<id>.png
├── phase2_bottom10_pattern<id>.png
└── ...
```

The evaluation indices are saved to `phase2_eval_indices.json` to ensure that the same search patches and candidates are used when evaluating the fine-tuned model in Phase 3.

## Phase 2: Similarity Search

Rank a set of candidate images by their similarity to a search pattern (cosine similarity of pretrained ResNet-50 features). Run from the project root:

```bash
python -m src.main --candidates color            # top 10
python -m src.main --candidates color --bottom   # bottom 10
```

| Argument       | Description                                                                                               | Default |
| -------------- | --------------------------------------------------------------------------------------------------------- | ------- |
| `--candidates` | Candidate set: `color` or `spread`. Required for the ranking; without it, the Phase 1 visualization runs. | –       |
| `--pattern`    | ID of the search pattern.                                                                                 | `2045`  |
| `--k`          | Number of ranked images to show.                                                                          | `10`    |
| `--bottom`     | Show the least similar images instead of the most similar.                                                | off     |
| `--device`     | Device to run the model on: `cpu`, `cuda` (NVIDIA GPU) or `mps` (Apple GPU).                              | `cpu`   |

Candidate sets (IDs refer to the training split, defined in `src/main.py`):

- `color`: images picked by color (pink/eosin, blue/hematoxylin, mostly white background)
- `spread`: images spread evenly across the dataset

Both sets contain the default pattern `2045` as a plausibility test: in the top ranking it must appear at rank 1 with a score of 1.0.

The pretrained weights are downloaded on the first run. The ranking is saved to:

```text
${PROJECT_ROOT}/outputs/ranking_<candidates>_<top|bottom><k>_pattern<pattern>.png
```

## Rules

- Installed a new package? Update `requirements.txt` in the same commit, with an exact version (`package==x.y.z`).
