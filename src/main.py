import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from src.dataset import CellData, test_dataset
from src.visualizer import visualize_sample
from src.similarity import score_indexedset
from src.similarity import load_model
from src.similarity import cosine_similarity


project_root = Path(os.environ["PROJECT_ROOT"])
dataset_train = Path(os.environ["DATASET_TRAIN"])

dataset = CellData(dataset_train)

def run_visualize(sample_id: int) -> None:
    """Load and visualize one training sample."""

    test_dataset(dataset)
    image, mask = dataset[sample_id]
    fig = visualize_sample(image, mask)

    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"visualization_{sample_id}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Visualize an image and its segmentation masks."
    )
    parser.add_argument(
        "--id",
        type=int,
        default=0,
        help="ID of the sample to visualize (default: 0).",
    )
    args = parser.parse_args()

    run_visualize(args.id)

    # task 2 routines: 
    # test set 
    pattern = dataset[0][0].unsqueeze(0)  # (C, H, W) -> (1, C, H, W)
    indexset = list(range(1, 21))
    model, preprocess = load_model()
    #!Change device if ur device supports GPU!
    scores = score_indexedset(
        pattern, model, preprocess, cosine_similarity, indexset, dataset, "cpu",
     
    )




if __name__ == "__main__":
    main()
