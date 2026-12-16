import os
import types
from pathlib import Path

import numpy as np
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


def similarity(pattern, candidates, model, preprocess, batch_size=50):
    # ResNet features of the pattern: (1, 2048)
    with torch.no_grad():
        pattern_pred = model(preprocess(pattern).unsqueeze(0))

    # ResNet features of the candidates, one forward pass per batch
    candidate_preds = []
    for i in range(0, len(candidates), batch_size):
        batch = candidates[i : i + batch_size]
        # conversion from list of tensors to tensor necessary for model compatability
        batch = torch.stack([preprocess(c) for c in batch])
        with torch.no_grad():
            candidate_preds.append(model(batch))  

    # list of batch tensors (B, 2048) -> one tensor (N, 2048)
    candidate_preds = torch.cat(candidate_preds, dim=0)

    # cosine similarity: (f(x_pattern) . f(x_cand,i)) / (||f(x_pattern)||_2 * ||f(x_cand,i)||_2)
    f_pattern = pattern_pred[0]  # (2048,)
    scores = []
    for f_cand in candidate_preds:  # f_cand: (2048,)
        score = torch.dot(f_pattern, f_cand) / (
            torch.linalg.norm(f_pattern) * torch.linalg.norm(f_cand)  # pylint: disable=not-callable
        )
        scores.append(score)

    scores =torch.stack(scores) # list of N scalars -> (N,)
    
    return  scores


if __name__ == "__main__":
    dataset_train = Path(os.environ["DATASET_TRAIN"])
    dataset = CellData(dataset_train)
    candidates = []
    model, preprocess = load_model()
    pattern =  dataset[0][0]

    for i in range (1,21):
        candidates.append(dataset[i][0])

    print(pattern.shape)
    print(np.asarray(candidates).shape)
    scores = similarity(
         pattern, candidates, model, preprocess, batch_size=5
     )
    # create sorting tensor
    scores_sorted_index = torch.argsort(scores, descending= True)

    # list indexing needs python ints -> tensor of indices to list of ints
    # (the list only holds references to the images, no copies)
    candidates_sorted = [candidates[i] for i in scores_sorted_index.tolist()]
    scores_sorted = scores[scores_sorted_index]

    print(preprocess)


