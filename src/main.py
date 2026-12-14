import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from .dataset import CellData, test_dataset
from .visualizer import visualize_sample




def run_visualize(sample_id: int) -> None:
    """Load and visualize one training sample."""
    project_root = Path(os.environ["PROJECT_ROOT"])
    dataset_train = Path(os.environ["DATASET_TRAIN"])

    dataset = CellData(dataset_train)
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


if __name__ == "__main__":
    main()
