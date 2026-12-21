# – Fine-tuning groundtruth: 0-1 presence labels for the first three classes, as multilabel
# classification. Class c has label 1 if the image has at least one pixel belonging to class c.
# This can be derived easily from the mask.
# – Fine-tuning loss: a sum of binary cross entropies with logits over the 3 classes.
# – fine-tuning layers: the top-layer and at least one trainable layer further below. If you got
# enough memory, you can train all layers but we do not require this.

from src.dataset import CellData, test_dataset
import os
from pathlib import Path
from dotenv import load_dotenv
import torch


def classes_present(sample):
    _image, mask = sample

    # (3, H, W) -> (3,), bool -> float32 (BCE with logits needs float targets)
    return torch.any(mask[:3], dim=(1, 2)).to(torch.float32)

if __name__ == "__main__":
    load_dotenv()
    project_root = Path(os.environ["PROJECT_ROOT"])
    dataset_root = Path(os.environ["DATASET_ROOT"])

    dataset_train = dataset_root / "train"
    dataset_val = dataset_root / "val"

    dataset = CellData(dataset_train)
    ds_val = CellData(dataset_val)

    labels = classes_present(dataset[0])

    print(labels, labels.dtype)
  
    
    




