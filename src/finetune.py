# – Fine-tuning groundtruth: 0-1 presence labels for the first three classes, as multilabel
# classification. Class c has label 1 if the image has at least one pixel belonging to class c.
# This can be derived easily from the mask.
# – Fine-tuning loss: a sum of binary cross entropies with logits over the 3 classes.
# – fine-tuning layers: the top-layer and at least one trainable layer further below. If you got
# enough memory, you can train all layers but we do not require this.

import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from torch import nn

from src.dataset import CellData, test_dataset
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

def count_parameters(model):
    """Count the parameters of a model.

    returns:    (total, trainable); trainable = parameters with requires_grad=True
    """
    total = 0
    trainable = 0
    for p in model.parameters():  # one tensor per weight / bias
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return total, trainable


class PresenceClassifier(nn.Module):
    """Feature extractor from load_model() plus a linear head for the presence labels.

    backbone:   model from load_model(), maps (B, 3, H, W) to features (B, D)
    forward:    (B, 3, H, W) -> logits (B, NUM_PRESENCE_CLASSES), no sigmoid
    """

    def __init__(self, backbone, num_classes=NUM_PRESENCE_CLASSES):
        super().__init__()
        self.backbone = backbone
        # the patched forward skips the original fc, but it still knows the feature size D
        self.head = nn.Linear(backbone.fc.in_features, num_classes)

    def forward(self, x):
        features = self.backbone(x)    # (B, 3, H, W) -> (B, D)
        return self.head(features)     # (B, D) -> (B, NUM_PRESENCE_CLASSES)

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
    # finetune layers
    total, trainable = count_parameters(model)
    print(f"parameters: {total:,} total, {trainable:,} trainable")

    # freeze all parameters of the model
    model.requires_grad_(False)  # sets requires_grad=False on every parameter
    total, trainable = count_parameters(model)
    print(f"after freezing: {total:,} total, {trainable:,} trainable")
    
    model.layer4.requires_grad_(True)      # der letzte Block, selbst ein nn.Module
    model.layer3.requires_grad_(True)
    total, trainable = count_parameters(model)

    print(f"after defrost: {total:,} total, {trainable:,} trainable")
    classifier = PresenceClassifier(model)  # new head is trainable by default
    total, trainable = count_parameters(classifier)
    print(f"with head: {total:,} total, {trainable:,} trainable")

    images = torch.stack([ds_train[i][0] for i in range(4)])  # (4, 3, H, W)
    logits = classifier(preprocess(images))
    print(logits.shape)