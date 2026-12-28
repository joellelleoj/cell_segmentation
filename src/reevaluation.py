import json
import random
from pathlib import Path

import torch

from .finetune import presence_labels


def select_validation_indices(
    ds,
    n_images: int = 100,
) -> list[int]:
    """Select n = 100 validation images containing classes 0, 1 or 2."""
    indices = list(range(len(ds)))
    random.Random(3770838).shuffle(indices)

    selected = []

    for i in indices:
        _, mask = ds[i]

        labels = presence_labels(mask)

        if labels.any().item():
            selected.append(i)

        if len(selected) == n_images:
            return selected

    raise ValueError(f"Only {len(selected)} eligible images found.")

@torch.inference_mode()
def predict_logits(
    classifier,
    preprocess,
    ds,
    indices: list[int],
    device: str,
    batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute logits and ground-truth labels."""

    classifier = classifier.to(device)
    classifier.eval()

    all_logits = []
    all_labels = []

    for start in range(0, len(indices), batch_size):

        batch_indices = indices[start:start + batch_size]

        samples = [ds[i] for i in batch_indices]

        images = torch.stack([image for image, _ in samples])
        labels = torch.stack([presence_labels(mask) for _, mask in samples])

        images = preprocess(images).to(device)
        logits = classifier(images)

        all_logits.append(logits.cpu())
        all_labels.append(labels)

    return torch.cat(all_logits), torch.cat(all_labels)

def evaluate_accuracy(
    classifier,
    preprocess,
    ds,
    indices: list[int],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate binary classification accuracy per class."""
    logits, labels = predict_logits(
        classifier,
        preprocess,
        ds,
        indices,
        device,
    )
    
    if logits.shape != labels.shape:
        raise ValueError("Logits and labels have different shapes.")

    predictions = logits >= 0
    accuracy = (predictions == labels.bool()).float().mean(dim=0)

    return accuracy, logits, labels

def reproduce(
    classifier,
    preprocess,
    ds,
    reference_path: Path,
    device: str,
) -> dict[str, int | float]:
    """Recompute validation logits and compare them with saved reference logits."""

    reference = torch.load(
        reference_path,
        map_location="cpu",
        weights_only=True,
    )

    indices = reference["indices"]
    saved_logits = reference["logits"]

    if len(indices) != 100 or len(set(indices)) != 100:
        raise ValueError("Expected 100 distinct reference indices.")
    if any(not isinstance(i, int) or not 0 <= i < len(ds) for i in indices):
        raise ValueError("Invalid reference dataset indices.")
    if saved_logits.shape != (100, 3):
        raise ValueError("Expected saved logits of shape (100, 3).")
    if not torch.isfinite(saved_logits).all():
        raise ValueError("Non-finite reference logits.")

    # recompute logits for exactly the same validation images
    new_logits, _ = predict_logits(
        classifier,
        preprocess,
        ds,
        indices,
        device,
    )

    if new_logits.shape != saved_logits.shape:
        raise ValueError("Logit shapes do not match.")
    if not torch.isfinite(new_logits).all():
        raise ValueError("Non-finite predicted logits.")

    # Calculate one Euclidean distance per image
    distances = torch.linalg.vector_norm(new_logits - saved_logits, dim=1)

    return {
        "num_images": len(indices),
        "mean_distance": distances.mean().item(),
        "max_distance": distances.max().item(),
    }
    
def compare_proxy_results(project_root: Path) -> dict:
    """Compare the proxy measures before and after fine-tuning."""
    output_dir = project_root / "outputs"

    with (output_dir / "phase2" / "results.json").open("r", encoding="utf-8") as file:
        phase2 = json.load(file)
    with (output_dir / "phase3" / "results.json").open("r", encoding="utf-8") as file:
        phase3 = json.load(file)

    # ensure that both experiments used the same images
    for key in ("query_indices", "candidate_indices"):
        if phase2[key] != phase3[key]:
            raise ValueError(f"Different {key} used in Phase 2 and 3.")

    baseline = phase2["mean_measures"]
    finetuned = phase3["mean_measures"]

    if baseline.keys() != finetuned.keys():
        raise ValueError("Different proxy measures used.")

    comparison = {}
    for name in baseline:
        comparison[name] = {
            "phase2": baseline[name],
            "phase3": finetuned[name],
            "difference": finetuned[name] - baseline[name],
        }

    return comparison