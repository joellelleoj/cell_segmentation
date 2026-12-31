# Cell Segmentation

By Ben Beckschäfer and Joelle Enkelmann

## Setup

From the project root, create and activate a Python virtual environment, install the dependencies and copy the environment-file template:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp example.env .env
```

Set the following two absolute paths in `.env`. The dataset root is the directory containing both splits, not an individual split directory.

```dotenv
PROJECT_ROOT=/absolute/path/to/this/project
DATASET_ROOT=/absolute/path/to/dataset
```

Expected dataset structure:

```
DATASET_ROOT/
├── train/
│   ├── imgs/      # PNG images
│   └── masks/     # NumPy mask files (.npy)
└── val/
    ├── imgs/
    └── masks/
```

## Execution

- All commands must be executed from the project root and run `src/main.py`.
- The computation device defaults to CPU and can optionally be specified using `--device cpu`, `--device cuda` or `--device mps`.
- All generated files are stored under `PROJECT_ROOT/outputs/` in phase-specific directories.
- Pretrained weights are cached under `PROJECT_ROOT/models/torch` and the selected fine-tuned model is stored under `PROJECT_ROOT/models`.

### Phase 1: Visualization

To visualize a single image and its six segmentation masks from the training dataset, run:

```bash
python -m src.main --phase1 3
```

The optional argument specifies the dataset index and defaults to 0:

```bash
python -m src.main --phase1
```

The resulting visualization is saved to `phase1/visualization_<id>.png`.

### Phase 2: Similarity Search and Proxy Evaluation

To perform the complete phase 2 evaluation, run:

```bash
python -m src.main --phase2
```

1. Loads the original pretrained ResNet50 model (if not cached).
2. Selects or loads 10 search patches and 250 candidates from the validation dataset. The selected indices are saved in `phase2/eval_indices.json` and reused in Phase 3.
3. Ranks the 250 candidates for each search patch by descending cosine similarity.
4. Computes the 6 proxy measures for each ranking and averages them across the 10 search patches. The complete rankings, cosine similarity scores, individual proxy measures and averaged proxy measures are saved in `phase2/results.json`. The 6 averaged proxy measures are printed to the terminal.
5. Generates top-k and bottom-k ranking visualizations for each search patch, saved as `phase2/top<k>_pattern<ID>.png` and `phase2/bottom<k>_pattern<ID>.png`.

Additional plausibility tests can be executed to evaluate the visual consistency of the similarity rankings for a single search pattern. They do not compute proxy measures.

```bash
python -m src.main --candidates color           # top 10
python -m src.main --candidates color --bottom  # bottom 10
python -m src.main --candidates spread          # top 10
python -m src.main --candidates spread --bottom # bottom 10
```

| Parameter      | Description                                                            | Default  |
| -------------- | ---------------------------------------------------------------------- | -------- |
| `--candidates` | Candidate set: `color` or `spread`. Required for the ranking.          | –        |
| `--pattern ID` | Dataset index of the search pattern.                                   | `2045`   |
| `--k K`        | Number of candidates displayed in each ranking figure.                 | `10`     |
| `--bottom`     | Display the least similar candidates instead of the most similar ones. | disabled |

The parameters `--k` can also be used with `--phase2`. Changing it only affects the visualizations. The candidate sets are defined in `src/main.py` and contain indices from the validation dataset:

- `color`: images picked by color (pink/eosin, blue/hematoxylin, mostly white background)
- `spread`: images spread evenly across the dataset

Both sets contain the default pattern `2045`. The plausibility figures are saved in `phase2/color/` and `phase2/spread/`, respectively.

### Phase 3: Fine-tuning and Re-evaluation

The fine-tuned model (98 MB) can be downloaded here and must be saved as `models/finetuned_resnet50.pt`:

<https://github.com/joellelleoj/cell_segmentation/raw/730d101/models/finetuned_resnet50.pt>

SHA-256: b060ffc8ded06521597295c16e46ed7c6616ff44516feb072c5dfe097b484061

The training code can be run with the following command. It is not needed for the steps below and **overwrites** the submitted model, after which the checksum and the reference logits no longer match:

```bash
python -m src.main --finetune
```

To execute reproduction routine, run:

```bash
python -m src.main --reproduce
```

Required files are `models/finetuned_resnet50.pt`, `outputs/phase3/reference_logits.pt` and the same validation split. Mean and maximum of the 100 distances are printed and saved in `phase3/reproduction.json`.

To compute search ranking, the 6 measures and the visualization of top and bottom ranking using the finetuned model, run:

```bash
python -m src.main --reevaluate
```

Required files are `models/finetuned_resnet50.pt`, `outputs/phase2/eval_indices.json` and `outputs/phase2/results.json`.

Additionally, to measure accuracy on 100 validation images and save the original logits to create `outputs/phase3/accuracy.json` and `outputs/phase3/reference_logits.pt`, run:

```bash
python -m src.main --accuracy
```
