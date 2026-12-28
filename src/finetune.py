import copy

import torch
from torch import nn

from .similarity import load_model

NUM_PRESENCE_CLASSES = 3
BATCH_SIZE = 16
LEARNING_RATE = 1e-4  # small: fine-tuning should only nudge the pretrained weights
NUM_EPOCHS = 5        # task: 5-10 epochs
# ResNet blocks trained besides the head; "all" = nothing frozen
TRAINABLE_BLOCKS = ("layer3", "layer4")

class CellDataLabels(torch.utils.data.Dataset):
    """Wraps a CellData dataset and replaces each mask by its presence labels.

    base:       CellData, base[i] is (image (3, H, W), mask (C, H, W))
    item i:     (image (3, H, W), labels float32 (NUM_PRESENCE_CLASSES,))
    """
    def __init__(self, base):
        self.base = base                      

    def __len__(self):
        return len(self.base)                

    def __getitem__(self, index):
        image, mask = self.base[index]       
        return image, presence_labels(mask)         
    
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

def train_epoch(classifier, loader_train, preprocess, optimizer, device,
                criterion=presence_loss, log_every=20):
    """Train the classifier for one epoch over loader_train.

    classifier:     PresenceClassifier, already on `device`
    loader_train:   DataLoader of (images (B, 3, H, W), labels (B, NUM_PRESENCE_CLASSES))
    preprocess:     normalization from load_model(), same as in Phase 2
    optimizer:      optimizer over the trainable parameters of the classifier
    device:         device to train on
    criterion:      loss(logits, labels) -> scalar
    returns:        list of the loss of every batch (floats)
    """
    classifier.train()

    losses = []
    for batch_idx, (images, labels) in enumerate(loader_train):
        images = preprocess(images).to(device)
        labels = labels.to(device)

        optimizer.zero_grad()                 # reset accumulated gradients
        logits = classifier(images)           # (B, NUM_PRESENCE_CLASSES)
        loss = criterion(logits, labels)
        loss.backward()                       # compute new gradients
        optimizer.step()                      # update the trainable parameters

        losses.append(loss.item())            # float, detached from the graph
        if batch_idx % log_every == 0:
            print(f"  batch {batch_idx:4d}/{len(loader_train)}  loss {loss.item():.4f}")

    return losses

def evaluate(classifier, loader_val, preprocess, device, criterion=presence_loss):
    """Mean loss of the classifier over loader_val, without training.

    classifier:     PresenceClassifier, already on `device`
    loader_val:     DataLoader of (images (B, 3, H, W), labels (B, NUM_PRESENCE_CLASSES))
    preprocess:     normalization from load_model(), same as in Phase 2
    device:         device to evaluate on
    criterion:      loss(logits, labels) -> scalar
    returns:        mean loss per image over the whole loader (float)
    """
    classifier.eval()  # BatchNorm uses its running statistics

    with torch.no_grad():  # no gradients needed, saves memory and time
        num_images = 0
        mean_loss = 0.0
        for images, labels in loader_val:
            images = preprocess(images).to(device)
            labels = labels.to(device)

            logits = classifier(images)
            loss = criterion(logits, labels).item()

            # running mean weighted by batch size (the last batch can be smaller)
            batch_size = labels.shape[0]
            mean_loss = (mean_loss * num_images + loss * batch_size) / (num_images + batch_size)
            num_images += batch_size

    return mean_loss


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

def train_model(classifier, loader_train, loader_val, preprocess, optimizer, device,
                num_epochs=NUM_EPOCHS):
    """Fine-tune for num_epochs and keep the weights of the epoch with the lowest val loss.

    classifier:     PresenceClassifier, already on `device`
    loader_train:   DataLoader for training (shuffled)
    loader_val:     DataLoader for validation (not shuffled)
    preprocess:     normalization from load_model()
    optimizer:      optimizer over the trainable parameters, created once before training
    device:         device to train on
    num_epochs:     number of epochs
    returns:        (best_epoch, best_val_loss, best_weights, history);
                    best_weights is a state_dict of the classifier,
                    history a list of {"epoch", "train_loss", "val_loss"} per epoch
    """
    best_val_loss = float("inf")
    best_epoch = -1
    best_weights = None
    history = []

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")

        batch_losses = train_epoch(classifier, loader_train, preprocess, optimizer, device)
        train_loss = sum(batch_losses) / len(batch_losses)
        val_loss = evaluate(classifier, loader_val, preprocess, device)

        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        print(f"  train loss {train_loss:.4f}  val loss {val_loss:.4f}")

        # loss: lower is better
        if val_loss < best_val_loss:
            # deepcopy: state_dict() only references the live tensors, which keep changing
            best_weights = copy.deepcopy(classifier.state_dict())
            best_val_loss = val_loss
            best_epoch = epoch + 1
            print(f"  new best val loss at epoch {best_epoch}")

    return best_epoch, best_val_loss, best_weights, history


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

def set_trainable_blocks(backbone, trainable_blocks=TRAINABLE_BLOCKS):
    """Freeze the backbone except for the given blocks (changes the backbone in place).

    backbone:           model from load_model()
    trainable_blocks:   "all" to train the whole backbone, or names of top-level blocks,
                        e.g. ("layer4",) or ("layer3", "layer4")
    """
    if trainable_blocks == "all":
        backbone.requires_grad_(True)
        return

    # the task needs at least one layer below the head
    if len(trainable_blocks) == 0:
        raise ValueError("trainable_blocks must name at least one block or be 'all'")

    backbone.requires_grad_(False)
    for name in trainable_blocks:
        getattr(backbone, name).requires_grad_(True)  # typo in a name -> AttributeError


def run_finetune(ds_train, ds_val, device, *, num_epochs=NUM_EPOCHS,
                 trainable_blocks=TRAINABLE_BLOCKS):
    """Build the model, fine-tune it and return it with the best weights loaded.

    ds_train:           CellData of the training split
    ds_val:             CellData of the validation split
    device:             device to train on
    num_epochs:         number of epochs
    trainable_blocks:   see set_trainable_blocks
    returns:            (classifier, preprocess, history)
    """
    # batches of (images (B, 3, H, W), labels (B, NUM_PRESENCE_CLASSES))
    loader_train = torch.utils.data.DataLoader(
        CellDataLabels(ds_train), batch_size=BATCH_SIZE, shuffle=True
    )
    loader_val = torch.utils.data.DataLoader(
        CellDataLabels(ds_val), batch_size=BATCH_SIZE, shuffle=False
    )

    # backbone: freeze everything except the blocks that are fine-tuned
    backbone, preprocess = load_model()
    set_trainable_blocks(backbone, trainable_blocks)

    # backbone + new head (trainable by default)
    classifier = PresenceClassifier(backbone).to(device)
    total, trainable = count_parameters(classifier)
    print(f"parameters: {total:,} total, {trainable:,} trainable")

    # optimizer gets exactly the parameters that are not frozen (chosen blocks + head)
    trainable_params = [p for p in classifier.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=LEARNING_RATE)

    val_before = evaluate(classifier, loader_val, preprocess, device)
    print(f"val loss before training: {val_before:.4f}")

    best_epoch, best_val_loss, best_weights, history = train_model(
        classifier, loader_train, loader_val, preprocess, optimizer, device,
        num_epochs=num_epochs,
    )
    print(f"best epoch {best_epoch} with val loss {best_val_loss:.4f}")

    classifier.load_state_dict(best_weights)
    return classifier, preprocess, history


def load_finetuned_model(model_path, device="cpu"):
    """Load a previously fine-tuned presence classifier."""

    backbone, preprocess = load_model(pretrained=False)

    classifier = PresenceClassifier(backbone)

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    classifier.load_state_dict(state_dict)
    classifier = classifier.to(device)
    classifier.eval()

    return classifier, preprocess
