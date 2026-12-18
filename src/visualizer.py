"""Visualization of samples with their masks and of similarity rankings."""
import math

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


def ranking_routine(k, pattern, candidates, scores, top=True):
    """Sort the candidates by score and visualize the k best (top) or worst ones.

    k:          number of candidates to show
    pattern:    search pattern (3, H, W)
    candidates: list of candidate images, each (3, H, W)
    scores:     scores of the candidates in the same order, shape (N,)
    top:        True for the highest scores, False for the lowest
    returns:    matplotlib figure
    """
    scores_sorted_index = torch.argsort(scores, descending=top)

    # positions in the scores -> candidate images (list indexing needs python ints)
    images_sorted = [candidates[i] for i in scores_sorted_index.tolist()]
    scores_sorted = scores[scores_sorted_index]

    fig = visualize_ranking(
        torch.stack(images_sorted[:k]), pattern, scores_sorted[:k], top
    )
    return fig



def visualize_ranking(
    images: torch.Tensor, pattern: torch.Tensor, scores: torch.Tensor, top
) -> Figure:
    """Show the pattern followed by the ranked images with their scores.

    images:     ranked images (N, 3, H, W)
    pattern:    search pattern (3, H, W)
    scores:     scores of the images in the same order, shape (N,)
    top:        only used for the title (Top/Bottom)
    returns:    matplotlib figure
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected candidates shape (N, 3, H, W), got {tuple(images.shape)}")

    if pattern.ndim != 3 or pattern.shape[0] != 3:
        raise ValueError(f"Expected pattern shape (3, H, W), got {tuple(pattern.shape)}")

    if images.shape[1:] != pattern.shape:
        raise ValueError("Pattern and candidates must have the same shape (3, H, W).")

    if len(images) != len(scores):
        raise ValueError(
            f"Number of images ({len(images)}) and scores ({len(scores)}) must match."
        )

    # changes tensors NCHW to NHWC numpy arrays for matplotlib
    candidates_np = images.detach().cpu().permute(0,2, 3, 1).numpy()
    pattern_np = pattern.detach().cpu().permute(1, 2, 0).numpy()


    # create one figure with k + 1 positions.
    ncols = 4
    nrows = math.ceil((len(candidates_np ) + 1) / ncols)

    fig, axes = plt.subplots(
        ncols=ncols,
        nrows=nrows,
        figsize=(4 * ncols, 4 * nrows),
        layout="constrained",
    )
    fig.suptitle(f"{'Top' if top else 'Bottom'} -k  k = {len(images)} ")

    axes = axes.flatten()

    # Visualize pattern
    axes[0].imshow(pattern_np)
    axes[0].set_title("Search Pattern")
    axes[0].axis("off")


    #Visualize images
    for i, candidate in enumerate(candidates_np):
        axes[i + 1].imshow(candidate)
        axes[i + 1].set_title(f"Rank {i + 1} Score: {scores[i].item():.3f}")
        axes[i + 1].axis("off")

    # hide the unused axes (pattern + k candidates are used)
    for ax in axes[len(candidates_np) + 1:]:
        ax.set_visible(False)


    return fig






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
