import types

import torch
import torch.linalg
import torchvision.transforms.v2 as T
from torchvision.models import ResNet50_Weights, resnet50

from .dataset import CellData


def load_model(*, pretrained: bool = True):
    """Create a ResNet50 feature extractor, optionally with pretrained weights.

    The original classification layer is retained but bypassed during
    the forward pass.

    Returns:
        model: ResNet50 mapping (B, 3, H, W) to (B, 2048) feature vectors.
        preprocess: Image normalization without resizing or cropping.
    """
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights if pretrained else None)
    # intentionally replace the forward pass so the classification layer is skipped
    model._forward_impl = types.MethodType(  # pylint: disable=protected-access
        new_forward_impl, model
    )
    model.eval()
    # only the value normalization of the network's preprocessing:
    # no resizing/cropping, images are already float tensors in [0, 1]
    default_preprocess = weights.transforms()
    preprocess = T.Normalize(
        mean=default_preprocess.mean, std=default_preprocess.std
    )

    return model, preprocess


def new_forward_impl(self, x: torch.Tensor) -> torch.Tensor:
    """Forward pass of ResNet without the output layer: (B, C, H, W) -> (B, D)."""
    x = self.conv1(x)
    x = self.bn1(x)
    x = self.relu(x)
    x = self.maxpool(x)

    x = self.layer1(x)
    x = self.layer2(x)
    x = self.layer3(x)
    x = self.layer4(x)

    x = self.avgpool(x)
    x = torch.flatten(x, 1)

    return x


def cosine_similarity(f_a, f_b):
    """Cosine similarity of two feature vectors of shape (D,) -> scalar tensor."""
    return torch.dot(f_a, f_b) / (
        torch.linalg.norm(f_a) * torch.linalg.norm(f_b)  # pylint: disable=not-callable
    )


def score_indexedset(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    exemplar, model, preproc, simfct, indexset, ds, device, *, batch_size=50
):
    """Score the dataset images at `indexset` against the exemplar.

    exemplar:   4-tensor (1, C, H, W)
    model:      network that maps a batch (B, C, H, W) to features (B, D)
    preproc:    preprocessing of the network (no cropping/resizing)
    simfct:     similarity of two feature vectors (D,), (D,) -> scalar
    indexset:   list of ints for indexing into ds
    ds:         dataset class, ds[i][0] is the image (C, H, W)
    device:     device to run the model on
    returns:    scores for indexset in the same order (unsorted), shape (N,)
    """
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        # features of the exemplar: (1, D) -> (D,)
        f_exemplar = model(preproc(exemplar).to(device))[0]

        scores = []
        for i in range(0, len(indexset), batch_size):
            # load only the current batch from the dataset, not all images at once
            batch = [ds[j][0] for j in indexset[i : i + batch_size]]
            batch = torch.stack([preproc(img) for img in batch]).to(device)
            f_batch = model(batch)  # (B, D)
            scores.extend(simfct(f_exemplar, f_cand) for f_cand in f_batch)

    return torch.stack(scores).cpu()  # list of N scalars -> (N,)


def rank_indexedset(
    pattern: torch.Tensor,
    indexset: list[int],
    ds: CellData,
    *,
    model,
    preproc,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return dataset indices and cosine scores in descending order."""
    if not indexset:
        raise ValueError("Expected at least one candidate.")

    scores = score_indexedset(
        pattern.unsqueeze(0),
        model,
        preproc,
        cosine_similarity,
        indexset,
        ds,
        device,
    )
    if scores.shape != (len(indexset),):
        raise ValueError("Expected one score per candidate.")
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite similarity scores.")

    order = torch.argsort(scores, descending=True, stable=True)
    indices = torch.tensor(indexset, dtype=torch.long, device=scores.device)
    return indices[order].cpu(), scores[order].cpu()
