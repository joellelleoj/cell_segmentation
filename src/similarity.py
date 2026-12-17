import os
import types
from pathlib import Path

import torch.linalg 
import torch
import torchvision.transforms.v2 as T
from torchvision.models import resnet50, ResNet50_Weights

from src.dataset import CellData

def load_model():
    # Activate and initalize pretrained model
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model._forward_impl = types.MethodType(new_forward_impl, model)
    model.eval()
    # only the value normalization of the network's preprocessing:
    # no resizing/cropping, images are already float tensors in [0, 1]
    default_preprocess = weights.transforms()
    preprocess = T.Normalize(
        mean=default_preprocess.mean, std=default_preprocess.std
    )

    return model, preprocess


# adjust forward pass of ResNet (removed output layer)
def new_forward_impl(self, x: torch.Tensor) -> torch.Tensor:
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


def score_indexedset(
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


if __name__ == "__main__":
    dataset_train = Path(os.environ["DATASET_TRAIN"])
    dataset = CellData(dataset_train)
    model, preprocess = load_model()
    pattern = dataset[0][0].unsqueeze(0)  # (C, H, W) -> (1, C, H, W)
    indexset = list(range(1, 21))

    scores = score_indexedset(
        pattern, model, preprocess, cosine_similarity, indexset, dataset, "cpu",
        batch_size=5,
    )
    # create sorting tensor
    scores_sorted_index = torch.argsort(scores, descending=True)

    # positions in the scores -> dataset indices (list indexing needs python ints)
    indexset_sorted = [indexset[i] for i in scores_sorted_index.tolist()]
    scores_sorted = scores[scores_sorted_index]
    print(indexset_sorted)
    print(scores_sorted)
