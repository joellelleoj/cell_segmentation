"""Entry point: visualize a sample, rank candidate images by similarity or fine-tune."""
import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from dotenv import load_dotenv

from src.dataset import CellData, test_dataset
from src.finetune import NUM_EPOCHS, TRAINABLE_BLOCKS, run_finetune
from src.proxy_evaluation import evaluate_proxy, select_eval_indices
from src.similarity import cosine_similarity, load_model, score_indexedset
from src.visualizer import ranking_routine, visualize_ranking, visualize_sample

# task 2 plausibility tests: search pattern, contained in both candidate sets
PATTERN_ID = 2045  # typical H&E image

# candidate set 1: chosen by color (pink/eosin, blue/hematoxylin, white background)
CANDIDATES_COLOR = [
    1078, 1139,                     # mostly white background
    2502, 1241,                     # partly white
    1574, 519, 2615, 1598,          # blue (hematoxylin)
    839, 610, 1309,                 # strong pink/red (eosin)
    1355, 581, 1685, 1556,          # moderate pink (eosin)
    2045, 1043, 499, 313, 1521,     # typical H&E (incl. the pattern)
    1628, 2382,                     # outliers: other staining, dark pigment
]

# candidate set 2: general, every 125th image across the dataset
CANDIDATES_SPREAD = [
    2045,                           # the pattern
    1078,                           # mostly white background
    100, 225, 350, 475, 600, 725, 850, 975, 1100, 1225, 1350,
    1475, 1600, 1725, 1850, 1975, 2100, 2225, 2350, 2475, 2600,
]

# names that can be selected with --candidates
CANDIDATE_SETS = {
    "color": CANDIDATES_COLOR,
    "spread": CANDIDATES_SPREAD,
}

MEASURE_NAMES = (
    "I.1 Negative RMSE - Top 5",
    "I.2 Negative RMSE - Top 20",
    "I.3 Negative RMSE - Weighted",
    "II.1 Chi2 kernel - Top 5",
    "II.2 Chi2 kernel - Top 20",
    "II.3 Chi2 kernel - Weighted",
)

def run_visualize(
    sample_id: int,
    dataset: CellData,
    project_root: Path,
) -> None:
    """Load and visualize one training sample."""

    test_dataset(dataset)
    image, mask = dataset[sample_id]
    fig = visualize_sample(image, mask)

    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"visualization_{sample_id}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved {output_path}")


def run_ranking_topk(  # pylint: disable=too-many-arguments
    pattern_id: int,
    indexset: list[int],
    name: str,
    dataset: CellData,
    project_root: Path,
    *,
    k: int = 10,
    top: bool = True,
    device: str = "cpu",
) -> None:
    """Search the most (top) or least (bottom) similar images to a pattern.

    The pattern is dataset[pattern_id]. It is compared with the images in
    `indexset`. The k best/worst matches are visualized together with the
    pattern and saved to outputs/; `name` labels the candidate set in the file name.
    """
    pattern = dataset[pattern_id][0]  # (3, H, W)

    model, preprocess = load_model()
    scores = score_indexedset(
        pattern.unsqueeze(0),  # (3, H, W) -> (1, 3, H, W)
        model, preprocess, cosine_similarity, indexset, dataset, device,
    )

    candidates = [dataset[i][0] for i in indexset]
    fig = ranking_routine(k, pattern, candidates, scores, top=top)

    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    kind = "top" if top else "bottom"
    output_path = output_dir / f"ranking_{name}_{kind}{k}_pattern{pattern_id}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def save_rankings(
    ds: CellData,
    pattern_id: int,
    ranked_indices: torch.Tensor,
    ranked_scores: torch.Tensor,
    project_root: Path,
    *,
    name: str,
    k: int,
) -> None:
    """Visualize top-k and bottom-k of an existing ranking."""
    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = ds[pattern_id][0]
    k = min(k, len(ranked_indices))

    for top in (True, False):
        if top:
            indices = ranked_indices[:k]
            scores = ranked_scores[:k]
        else:
            indices = ranked_indices[-k:].flip(0)
            scores = ranked_scores[-k:].flip(0)

        images = torch.stack([
            ds[int(index)][0]
            for index in indices
        ])

        fig = visualize_ranking(
            images, pattern, scores, top=top
        )

        kind = "top" if top else "bottom"

        output_path = (
            output_dir
            / f"{name}_{kind}{k}_pattern{pattern_id}.png"
        )

        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {output_path}")


def run_proxy(
    ds: CellData,
    project_root: Path,
    *,
    model,
    preproc,
    device: str,
    k: int,
    name: str = "phase2",
) -> dict:
    """Run proxy evaluation and save results and rankings."""
    
    query_indices, candidate_indices = select_eval_indices(
        ds,
        project_root=project_root,
    )

    results = evaluate_proxy(
        ds,
        query_indices,
        candidate_indices,
        model=model,
        preproc=preproc,
        device=device,
    )
    
    result_dict = {
        "query_indices": results["query_indices"],
        "candidate_indices": results["candidate_indices"],
        "ranked_indices": results["ranked_indices"].tolist(),
        "ranked_scores": results["ranked_scores"].tolist(),
        "per_query_measures": [
            dict(zip(MEASURE_NAMES, measures.tolist()))
            for measures in results["per_query_measures"]
        ],
        "mean_measures": dict(
            zip(MEASURE_NAMES, results["mean_measures"].tolist())
        ),
    }

    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{name}_results.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result_dict, file, indent=4, allow_nan=False)

    for measure, value in result_dict["mean_measures"].items():
        print(f"{measure}: {value:.6f}")
    print(f"Saved {output_path}")
    
    for i, query_index in enumerate(query_indices):
        save_rankings(
            ds,
            query_index,
            results["ranked_indices"][i],
            results["ranked_scores"][i],
            project_root,
            name=name,
            k=k,
        )
    
    return results


def main() -> None:
    """Parse the command line arguments and run the selected task."""
    parser = argparse.ArgumentParser(
        description="Visualize an image with its masks, rank candidate images, or fine-tune."
    )
    # phase 1: visualize one sample
    parser.add_argument(
        "--id",
        type=int,
        default=0,
        help="ID of the sample to visualize (default: 0).",
    )
    
    # Phase 2 modes
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--candidates",
        choices=list(CANDIDATE_SETS),
        help="Run a qualitative plausibility test.",
    )
    mode.add_argument(
        "--phase2",
        action="store_true",
        help="Run the complete Phase 2 proxy evaluation.",
    )
    mode.add_argument(
        "--phase3",
        action="store_true",
        help="Fine-tune the network on the presence labels (Phase 3).",
    )

    # Phase 2 parameters
    parser.add_argument(
        "--pattern",
        type=int,
        default=PATTERN_ID,
        help=f"Search pattern ID (default: {PATTERN_ID}).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Number of ranked images to visualize (default: 10)."
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default="cpu",
        help="Computation device (default: cpu)."
    )
    # Phase 3 parameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
        help=f"Number of fine-tuning epochs (default: {NUM_EPOCHS}).",
    )
    parser.add_argument(
        "--trainable-blocks",
        nargs="+",
        default=list(TRAINABLE_BLOCKS),
        help=(
            "ResNet blocks trained besides the head, e.g. layer4 or layer3 layer4; "
            f"'all' trains the whole backbone (default: {' '.join(TRAINABLE_BLOCKS)})."
        ),
    )
    parser.add_argument(
        "--bottom",
        action="store_true",
        help="Show bottom-k instead of top-k for plausibility tests.",
    )

    args = parser.parse_args()
    
    if args.k <= 0:
        parser.error("--k must be positive.")
    if args.bottom and args.candidates is None:
        parser.error("--bottom requires --candidates.")
    if args.epochs <= 0:
        parser.error("--epochs must be positive.")
    
    load_dotenv()
    if not os.getenv("PROJECT_ROOT") or not os.getenv("DATASET_ROOT"):
        parser.error(
            "Set PROJECT_ROOT and DATASET_ROOT in .env."
        )
    project_root = Path(os.environ["PROJECT_ROOT"])
    dataset_root = Path(os.environ["DATASET_ROOT"])
    
    # Derive the dataset split paths automatically.
    dataset_train = dataset_root / "train"
    dataset_val = dataset_root / "val"
    
    torch.hub.set_dir(
        str(project_root / "models" / "torch_hub")
    )
    
    if args.phase2:
        ds = CellData(dataset_val)
        print("Loading pretrained ResNet50.", flush=True)
        model, preproc = load_model()
        run_proxy(
            ds,
            project_root,
            model=model,
            preproc=preproc,
            device=args.device,
            k=args.k,
        )

    elif args.phase3:
        # "all" alone means: train the whole backbone
        if args.trainable_blocks == ["all"]:
            trainable_blocks = "all"
        else:
            trainable_blocks = tuple(args.trainable_blocks)

        run_finetune(
            CellData(dataset_train),
            CellData(dataset_val),
            device=args.device,
            num_epochs=args.epochs,
            trainable_blocks=trainable_blocks,
        )

    elif args.candidates is None:
        dataset = CellData(dataset_train)

        run_visualize(
            args.id,
            dataset,
            project_root,
        )
    else:
        dataset = CellData(dataset_train)

        run_ranking_topk(
            args.pattern,
            CANDIDATE_SETS[args.candidates],
            args.candidates,
            dataset,
            project_root,
            k=args.k,
            top=not args.bottom,
            device=args.device,
        )


if __name__ == "__main__":
    main()
