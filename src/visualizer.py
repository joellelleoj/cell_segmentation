import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure

CLASS_LABELS = (
    "Neoplastic cells (cancer)",
    "Inflammatory (lymphocytes / plasma cells)",
    "Connective / Soft tissue cells",
    "Dead cells",
    "Epithelial cells",
)


def visualize_sample(image: torch.Tensor, mask: torch.Tensor) -> Figure:
    """Within a figure visualize an image and its 6 masks each in
    separate subplots with its corresponding class label. 

    Parameters
    ----------
    image : torch.Tensor
        RGB image of shape (3, H, W), with values in [0, 1].
    mask : torch.Tensor
        Instance segmentation masks of shape (6, H, W).
        Zero indicates absence of the class. Positive values
        identify individual cell instances.

    Returns
    -------
    Figure
        Matplotlib figure containing the image and class masks.
    """
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"Expected image shape (3, H, W), got {tuple(image.shape)}")
    
    if mask.ndim != 3 or mask.shape[0] != 6:
        raise ValueError(f"Expected mask shape (6, H, W), got {tuple(mask.shape)}")

    if image.shape[1:] != mask.shape[1:]:
        raise ValueError("Image and mask must have the same spatial dimensions.")
    
    # changes tensors CHW to HWC numpy arrays for matplotlib
    image_np = image.detach().cpu().permute(1, 2, 0).numpy()
    mask_np = mask.detach().cpu().numpy()
    
    # create one figure with eight subplot positions.
    fig, axes = plt.subplots(
        nrows=2,
        ncols=4,
        figsize=(16, 8),
        layout="constrained",
    )
    axes = axes.flatten()
    
    # visualize original image
    axes[0].imshow(image_np)
    axes[0].set_title("Original image")
    axes[0].axis("off")
    
    # visualize binary background mask
    axes[6].imshow(
        mask_np[5] > 0,
        cmap="gray_r",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    axes[6].set_title("Background [5]")
    axes[6].axis("off")
    
    cmap = plt.get_cmap("plasma").with_extremes(under="white")
    
    for class_id, class_label in enumerate(CLASS_LABELS):
        ax = axes[class_id + 1]
        class_mask = mask_np[class_id]

        ax.imshow(
            class_mask,
            cmap=cmap,
            vmin=1,
            vmax=max(2, class_mask.max()),
            interpolation="nearest",
        )
        ax.set_title(f"{class_label} [{class_id}]")
        ax.set_xticks([])
        ax.set_yticks([])

    axes[7].set_visible(False)

    return fig

def main() -> None:
    """Load and visualize one training sample."""
    import argparse
    import os
    from pathlib import Path

    import numpy as np
    import torchvision.transforms.v2 as T
    from dotenv import load_dotenv
    from PIL import Image

    # from .segmentation import Dataset
    
    load_dotenv()
    project_root = Path(os.environ["PROJECT_ROOT"])
    dataset_train = Path(os.environ["DATASET_TRAIN"])
    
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
    sample_id = args.id

    # TODO: Replace manual image and mask loading with the dataset
    # class from segmentation.py once its implementation is finalized.
    image_path = dataset_train / "imgs" / f"img_{sample_id}.png"
    mask_path = dataset_train / "masks" / f"mask_{sample_id}.npy"

    with Image.open(image_path) as img:
        image = T.ToImage()(img.convert("RGB"))
    image = T.ToDtype(torch.float32, scale=True)(image)
    mask = torch.from_numpy(np.load(mask_path))
    mask = mask.to(torch.float32).permute(2, 0, 1)

    fig = visualize_sample(image, mask)

    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"visualization_{sample_id}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")

if __name__ == "__main__":
    main()