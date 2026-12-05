# cell_segmentation

## Setup (Python 3.14)

```bash
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env         # adjust DATASET_ROOT
```

## Using the venv

- Activate (in every new terminal): `source .venv/bin/activate`
- Deactivate: `deactivate`
- VS Code: select the `.venv` interpreter (Cmd+Shift+P → "Python: Select Interpreter")

## Rules

- Installed a new package? Update `requirements.txt` in the same commit, with an exact version (`package==x.y.z`).
- After `git pull`, rerun `pip install -r requirements.txt` if `requirements.txt` changed.
- PyTorch on Linux/Windows with a GPU: use the command from pytorch.org, but install the same version as in `requirements.txt`.
