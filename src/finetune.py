# – Fine-tuning groundtruth: 0-1 presence labels for the first three classes, as multilabel
# classification. Class c has label 1 if the image has at least one pixel belonging to class c.
# This can be derived easily from the mask.
# – Fine-tuning loss: a sum of binary cross entropies with logits over the 3 classes.
# – fine-tuning layers: the top-layer and at least one trainable layer further below. If you got
# enough memory, you can train all layers but we do not require this.

from torch import nn

from src.dataset import CellData, test_dataset
import os
from pathlib import Path
from dotenv import load_dotenv
import torch
from src.similarity import load_model
# mask channels 0-4: cell classes, each pixel holds a cell instance id (0 = no cell),
# channel 5: background (0/1). Only the first three classes are used for fine-tuning.
NUM_PRESENCE_CLASSES = 3


def presence_labels(mask):
    """0-1 presence label per class: 1 if at least one pixel of the class is in the mask.

    mask:       (C, H, W) tensor with C >= NUM_PRESENCE_CLASSES
    returns:    float32 tensor (NUM_PRESENCE_CLASSES,)
    """
    # (3, H, W) -> (3,), bool -> float32 (BCE with logits needs float targets)
    return torch.any(mask[:NUM_PRESENCE_CLASSES], dim=(1, 2)).to(torch.float32)


def presence_loss(logits, labels):
    """Sum of binary cross entropies with logits over the classes, mean over the batch.

    logits:     (B, NUM_PRESENCE_CLASSES) raw network outputs (no sigmoid)
    labels:     (B, NUM_PRESENCE_CLASSES) float32 0-1 presence labels
    returns:    scalar tensor ()
    """
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    losses = criterion(logits, labels)  # (B, C): one loss per image and class
    per_image = losses.sum(dim=1)       # (B, C) -> (B,): sum over classes
    return per_image.mean()    # (B,) -> (): mean over the batch

def layers():
    pass

if __name__ == "__main__":
    load_dotenv()
    project_root = Path(os.environ["PROJECT_ROOT"])
    dataset_root = Path(os.environ["DATASET_ROOT"])

    dataset_train = dataset_root / "train"
    dataset_val = dataset_root / "val"

    ds_train = CellData(dataset_train)
    ds_val = CellData(dataset_val)

    _image, mask = ds_train[0]
    labels = presence_labels(mask)

    test_logits =  torch.randn(4,3).to(torch.float32)
    test_labels = torch.tensor([[0., 1., 1.],
                                [1., 1., 1.],
                                [0., 0., 1.],
                                [1., 0., 0.]], dtype=torch.float32)  # (4, 3) like the logits
    loss = presence_loss(test_logits, test_labels)
    print(loss, loss.shape)
    model, preprocess = load_model()

    print(model.fc.in_features)
