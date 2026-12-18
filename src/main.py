"""Entry point: visualize a sample or rank candidate images by similarity."""
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
from dotenv import load_dotenv

from src.dataset import CellData, test_dataset
from src.similarity import cosine_similarity, load_model, score_indexedset
from src.visualizer import ranking_routine, visualize_sample


project_root = Path(os.environ["PROJECT_ROOT"])
dataset_train = Path(os.environ["DATASET_TRAIN"])

dataset = CellData(dataset_train)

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


def run_visualize(sample_id: int) -> None:
    """Load and visualize one training sample."""

    test_dataset(dataset)
    image, mask = dataset[sample_id]
    fig = visualize_sample(image, mask)

    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"visualization_{sample_id}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")


def run_ranking_topk(  # pylint: disable=too-many-arguments
    pattern_id: int,
    indexset: list[int],
    name: str,
    *,
    k: int = 5,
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


def main() -> None:
    """Parse the command line arguments and run the selected task."""
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Visualize an image with its masks, or rank candidate images."
    )
    # phase 1: visualize one sample
    parser.add_argument(
        "--id",
        type=int,
        default=0,
        help="ID of the sample to visualize (default: 0).",
    )
    # phase 2: ranking, only runs if --candidates is given
    parser.add_argument(
        "--candidates",
        choices=list(CANDIDATE_SETS),
        help="Run the ranking on this candidate set instead of visualizing --id.",
    )
    parser.add_argument(
        "--pattern",
        type=int,
        default=PATTERN_ID,
        help=f"Ranking: ID of the search pattern (default: {PATTERN_ID}).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Ranking: number of images to show (default: 10).",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default="cpu",
        help="Ranking: device to run the model on (default: cpu).",
    )
    parser.add_argument(
        "--bottom",
        action="store_true",
        help="Ranking: show the least similar images instead of the most similar.",
    )
    args = parser.parse_args()

    if args.candidates is None:
        run_visualize(args.id)
    else:
        run_ranking_topk(
            args.pattern,
            CANDIDATE_SETS[args.candidates],
            args.candidates,
            k=args.k,
            top=not args.bottom,
            device=args.device,
        )


if __name__ == "__main__":
    main()
