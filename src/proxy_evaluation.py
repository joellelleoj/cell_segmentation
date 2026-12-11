import json
import os
import random
from pathlib import Path

import torch
from dotenv import load_dotenv

from .segmentation import CellData

# ground truth masks -> pixel proportions per class -> six demensional vectors -> negative rmse adn chi^2 -> evaluate ranked indices -> six evaluation measures averages over 10 search images

# map argsort positions to dataset indices
# rank candidates for each query: depends on similarity daeach
# evaluate all 10 queries
# average results across 10 queries
# unit tests with artificial rankings
# evaluate actual serach rankings
# average results across 10 queries
# reuse evaluation after fine tuning

def pixel_fractions(mask: torch.Tensor) -> torch.Tensor:
    """Calculates fraction of pixels for every class."""
    return (mask > 0).float().mean(dim=(-2, -1))

def neg_rmse(pattern: torch.Tensor, candidate: torch.Tensor):
    """Negative RMSE over classes 0 to 4, works also for candidate batches"""
    difference = pattern[..., :5] - candidate[..., :5]
    return -difference.square().mean(dim=-1).sqrt()
    
def chi2_kernel(pattern: torch.Tensor, candidate: torch.Tensor, width: float=1.0):
    """Chi-square kernel over classes 0, 1 and 2, works also for candidate batches"""
    x = pattern[..., :3]
    y = candidate[..., :3]
    denominator = x + y
    indicator = denominator > 0
    terms = torch.zeros_like(denominator)
    terms[indicator] = (x - y).square()[indicator] / denominator[indicator]
    return torch.exp(-width * terms.sum(dim=-1))

# TODO: Confirm that sortedinds contains actual dataset indices
# ordered by decreasing neural network similarity
# (most similar candidate first).
def ranked_scores(scores: torch.Tensor) -> torch.Tensor:
    """Aggregate similarity scores of one already ranked candidate set."""
    if scores.ndim != 1 or scores.numel() < 20:
        raise ValueError("Expected at least 20 scores in a 1D tensor.")

    top5 = scores[:5].mean()
    top20 = scores[:20].mean()
    
    ranks = torch.arange(
        1, len(scores) + 1,
        dtype=scores.dtype,
        device=scores.device
    )
    weights = 1.0 / ranks
    weighted = (weights * scores).sum() / weights.sum()

    return torch.stack((top5, top20, weighted))

def sortedinds_masksim(
    mask_exemplar: torch.Tensor,
    sortedinds: torch.Tensor,
    ds: CellData
) -> torch.Tensor:
    """Calculate all six proxy measures for one search image/pattern."""

    pattern = pixel_fractions(mask_exemplar)
    
    # TODO: Confirm the index mapping with similarity search.
    candidates = torch.stack([
        pixel_fractions(ds[int(index)][1])
        for index in sortedinds
    ])

    scores_i = neg_rmse(pattern, candidates)
    scores_ii = chi2_kernel(pattern, candidates)

    measures_i = ranked_scores(scores_i)
    measures_ii = ranked_scores(scores_ii)

    return torch.cat((measures_i, measures_ii))

def select_eval_indices(
    ds: CellData,
    n_patches: int = 10,
    n_candidates: int = 250
) -> tuple[list[int], list[int]]:
    """Select eligible search patches and candidates."""
    load_dotenv()
    project_root = Path(os.environ["PROJECT_ROOT"])
    output_dir = Path(project_root) / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "phase2_eval_indices.json"
    
    if output_path.exists():
        with output_path.open("r") as file:
            data = json.load(file)
        return data["query_indices"], data["candidate_indices"]
    
    indices = list(range(len(ds)))
    random.Random(3770838).shuffle(indices)
    selected = []
    required = n_patches + n_candidates

    for i in indices:
        _, mask = ds[i]
        if (mask[:3] > 0).any().item():
            selected.append(i)
        if len(selected) == required:
            break
    if len(selected) < required:
        raise ValueError(
            f"Found only {len(selected)} eligible images, "
            f"but {required} are required."
        )
    query_indices = selected[:n_patches]
    candidate_indices = selected[n_patches:]
    
    data = {
        "query_indices": query_indices,
        "candidate_indices": candidate_indices
    }

    with output_path.open("w") as file:
        json.dump(data, file, indent=4)
    return query_indices, candidate_indices

@torch.no_grad()
def evaluate_proxy(
    ds: CellData,
    query_indices: list[int],
    candidate_indices: list[int],
    score_indexedset,
    *,
    model,
    preproc,
    simfct,
    device
) -> torch.Tensor:
    """Calculate the six proxy measures averaged over 10 search patches."""

    if len(query_indices) != 10:
        raise ValueError("Expected exactly 10 search patches.")

    if len(candidate_indices) < 200:
        raise ValueError("Expected at least 200 candidates.")

    model.eval()
    all_results = []

    candidate_tensor = torch.tensor(
        candidate_indices, dtype=torch.long
    )

    for query_index in query_indices:
        image, mask = ds[query_index]

        # 1. Calculate neural network similarity scores.
        # TODO: Confirm interface with partner's implementation.
        scores = score_indexedset(
            image.unsqueeze(0),
            model,
            preproc,
            simfct,
            candidate_indices,
            ds,
            device
        )

        scores = torch.as_tensor(scores).detach().cpu()

        if scores.shape != (len(candidate_indices),):
            raise ValueError("Expected one score per candidate.")

        # 2. Rank candidates by decreasing cosine similarity.
        order = torch.argsort(scores, descending=True)

        # 3. Map ranking positions to actual dataset indices.
        sortedinds = candidate_tensor[order]

        # 4. Calculate six proxy measures for this search patch.
        results = sortedinds_masksim(mask, sortedinds, ds)
        all_results.append(results)

    # 5. Average each measure over all 10 search patches.
    return torch.stack(all_results).mean(dim=0)
        
def main() -> None:
    """Run the Phase 2 proxy evaluation."""
    load_dotenv()

    # 1. Load validation dataset.
    dataset_val = Path(os.environ["DATASET_VAL"])
    ds = CellData(dataset_val)

    # 2. Load or select evaluation images.
    query_indices, candidate_indices = select_eval_indices(ds)

    print(f"Validation dataset: {len(ds)} images")
    print(f"Search patches: {len(query_indices)}")
    print(f"Candidates: {len(candidate_indices)}")

    # TODO: Import score_indexedset from partner's module.
    # TODO: Initialize model, preproc, simfct and device
    #       using partner's implementation.

    # 3. Perform similarity search and proxy evaluation.
    # TODO: Uncomment once similarity search is available.
    #
    # results = evaluate_proxy(
    #     ds,
    #     query_indices,
    #     candidate_indices,
    #     score_indexedset,
    #     model=model,
    #     preproc=preproc,
    #     simfct=simfct,
    #     device=device
    # )
    #
    # 4. Print the six final evaluation measures.
    # print("I.1  Negative RMSE - Top 5:", results[0].item())
    # print("I.2  Negative RMSE - Top 20:", results[1].item())
    # print("I.3  Negative RMSE - Weighted:", results[2].item())
    # print("II.1 Chi2 kernel - Top 5:", results[3].item())
    # print("II.2 Chi2 kernel - Top 20:", results[4].item())
    # print("II.3 Chi2 kernel - Weighted:", results[5].item())


if __name__ == "__main__":
    main()