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
    "Background",
)

def visualize_sample(image: torch.Tensor, mask: torch.Tensor) -> Figure:
    """Return one figure containing the RGB image and all six class masks.

    image: (3, H, W), RGB values in [0, 1]
    mask:  (6, H, W), positive instance IDs; zero means absent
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

    cmap = plt.get_cmap("plasma").with_extremes(under="white")

    for class_id, class_label in enumerate(CLASS_LABELS):
        ax = axes[class_id + 1]
        class_mask = mask_np[class_id]
        
        if class_id == 5:
            # visualize binary background mask
            ax.imshow(class_mask > 0,
                      cmap="gray_r",
                      vmin=0,
                      vmax=1,
                      interpolation="nearest"
            )
        else:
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


def visualize_ranking(
    images: torch.Tensor,
    pattern: torch.Tensor,
    scores: torch.Tensor,
    top: bool,
) -> Figure:
    """Show the pattern followed by the ranked images with their scores.

    images:     ranked images (N, 3, H, W)
    pattern:    search pattern (3, H, W)
    scores:     (N,), in the same order as images
    top:        Whether to label the displayed ranking as top-k or bottom-k.
                Images and scores must already be ordered accordingly.
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected candidates shape (N, 3, H, W), got {tuple(images.shape)}")
    if pattern.ndim != 3 or pattern.shape[0] != 3:
        raise ValueError(f"Expected pattern shape (3, H, W), got {tuple(pattern.shape)}")
    if images.shape[1:] != pattern.shape:
        raise ValueError("Pattern and candidates must have the same shape (3, H, W).")
    if scores.ndim != 1 or len(images) != len(scores):
        raise ValueError("Expected one score for every displayed candidate.")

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
    fig.suptitle(f"{'Top' if top else 'Bottom'} {len(images)} candidates")
    axes = axes.flatten()

    # Visualize pattern
    axes[0].imshow(pattern_np)
    axes[0].set_title("Search Pattern")
    axes[0].axis("off")
    
    rank_label = "Rank" if top else "Worst"

    #Visualize images
    for i, candidate in enumerate(candidates_np):
        ax = axes[i + 1]
        ax.imshow(candidate)
        ax.set_title(
            f"{rank_label} {i + 1} | Score: {scores[i].item():.3f}"
        )
        ax.axis("off")

    # hide the unused axes (pattern + k candidates are used)
    for ax in axes[len(candidates_np) + 1:]:
        ax.set_visible(False)

    return fig


def visualize_proxy_comparison(comparison: dict) -> Figure:
    """Visualize proxy measures before and after fine-tuning."""
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
        layout="constrained",
    )
    groups = (("I.", "Negative RMSE"), ("II.", "Chi-square kernel"))
    for ax, (prefix, title) in zip(axes, groups):
        names = [name for name in comparison if name.startswith(prefix)]

        labels = [name.rsplit(" - ", 1)[-1] for name in names]
        baseline = [comparison[name]["phase2"] for name in names]
        finetuned = [comparison[name]["phase3"] for name in names]

        x = range(len(names))
        width = 0.35

        ax.bar(
            [i - width / 2 for i in x],
            baseline,
            width,
            label="Pretrained",
        )

        ax.bar(
            [i + width / 2 for i in x],
            finetuned,
            width,
            label="Fine-tuned",
        )

        ax.set_xticks(list(x), labels)
        ax.set_title(title)
        ax.set_ylabel("Mean proxy measure")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.legend()

        if prefix == "II.":
            ax.set_ylim(0, 1)

    fig.suptitle("Similarity search before and after fine-tuning")

    return fig