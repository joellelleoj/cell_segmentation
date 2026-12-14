from torchvision.models import resnet50, ResNet50_Weights

import torch.linalg as linalg
import torch
import os

import types


from src.dataset import CellData
from pathlib import Path

dataset_train = Path(os.environ["DATASET_TRAIN"])


def load_model():
    # Activate and initalize pretrained model
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model._forward_impl = types.MethodType(new_forward_impl, model)
    preprocess = weights.transforms()

    return model, preprocess


# adjust forward pass of ResNet (removed output layer  )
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



def similarity(pattern, candidates, batch_size=32):

    model, preprocess = load_model()
    model.eval()

    # get ResNet result of pattern
    with torch.no_grad():
        pattern_pred = model(preprocess(pattern).unsqueeze(0))
    
    candidate_preds = []
    # get ResNet result for every candidate
    for c in candidates: 
        with torch.no_grad():
            candidate_preds.append(model(preprocess(c).unsqueeze(0)))

    # list of N tensors (1, 2048) -> one tensor (N, 2048)
    candidate_preds = torch.cat(candidate_preds, dim=0)


if __name__ == "__main__":
    pass


# def score_indexedset(exemplar, model, preproc, simfct, indexset, ds, device):
#     pass