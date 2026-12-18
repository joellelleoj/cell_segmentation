import json
import random
from pathlib import Path

import torch

from .dataset import CellData
from .similarity import cosine_similarity, score_indexedset


def pixel_fractions(mask: torch.Tensor) -> torch.Tensor:
    """Calculates fraction of pixels for every class."""
    return (mask > 0).float().mean(dim=(-2, -1))

def neg_rmse(pattern: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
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
    n_candidates: int = 250,
    *,
    project_root: Path,
) -> tuple[list[int], list[int]]:
    """Select eligible search patches and candidates."""
    output_dir = Path(project_root) / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "phase2_eval_indices.json"
    
    if output_path.exists():
        print("Loading saved evaluation indices.", flush=True)
        with output_path.open("r") as file:
            data = json.load(file)
        
        queries = data["query_indices"]
        candidates = data["candidate_indices"] 
        
        if len(queries) != n_patches:
            raise ValueError("Invalid number of saved queries.")

        if len(candidates) != n_candidates:
            raise ValueError("Invalid number of saved candidates.")

        indices = queries + candidates
        
        if len(set(indices)) != len(indices):
            raise ValueError("Duplicate or overlapping indices.")

        print("Validating saved evaluation indices.", flush=True)
        if any(
            not (ds[i][1][:3] > 0).any().item()
            for i in indices
        ):
            raise ValueError("Saved image is not eligible.")

        return queries, candidates

    print("Selecting eligible validation patches.", flush=True)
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
    print(f"Saved evaluation indices to {output_path}", flush=True)

    return query_indices, candidate_indices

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


def evaluate_proxy(
    ds: CellData,
    query_indices: list[int],
    candidate_indices: list[int],
    *,
    model,
    preproc,
    device: str,
) -> dict:
    """Calculate the six proxy measures averaged over 10 search patches."""
    if len(query_indices) != 10:
        raise ValueError("Expected exactly 10 search patches.")
    if len(candidate_indices) < 250:
        raise ValueError("Expected at least 250 candidates.")

    all_ranked_indices = []
    all_ranked_scores = []
    all_measures = []

    for query_index in query_indices:
        image, mask = ds[query_index]
        indices, scores = rank_indexedset(
            image,
            candidate_indices,
            ds,
            model=model,
            preproc=preproc,
            device=device,
        )
        measures = sortedinds_masksim(mask, indices, ds)
        
        all_ranked_indices.append(indices)
        all_ranked_scores.append(scores)
        all_measures.append(measures)
        
    # average the results over all 10 search patches
    per_query_measures = torch.stack(all_measures)
    mean_measures = per_query_measures.mean(dim=0)

    return {
        "query_indices": query_indices,
        "candidate_indices": candidate_indices,
        "ranked_indices": torch.stack(all_ranked_indices),
        "ranked_scores": torch.stack(all_ranked_scores),
        "per_query_measures": per_query_measures,
        "mean_measures": mean_measures,
    }