import argparse
import json
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from dotenv import load_dotenv

from src.dataset import CellData, test_dataset
from src.finetune import (
    NUM_EPOCHS,
    TRAINABLE_BLOCKS,
    load_finetuned_model,
    run_finetune,
)
from src.proxy_evaluation import evaluate_proxy, select_eval_indices
from src.reevaluation import (
    compare_proxy_results,
    evaluate_accuracy,
    reproduce,
    select_validation_indices,
)
from src.similarity import load_model, rank_indexedset
from src.visualizer import (
    visualize_proxy_comparison,
    visualize_ranking,
    visualize_sample,
)

# task 2 plausibility tests: search pattern, contained in both candidate sets
PATTERN_ID = 2045  # typical H&E image

# candidate set 1: chosen by color (pink/eosin, blue/hematoxylin, white background)
CANDIDATES_COLOR = [
    600, 975, 528, 281, 2245,                                 # mostly white background
    313, 1038, 2259, 385, 581, 949,                           # partly white
    2184, 2222, 974, 800, 661, 1685, 1078,                    # blue (hematoxylin)
    1139, 625, 34, 2350, 1574, 1556,                          # strong pink/red (eosin)
    2502, 1843, 2175, 1225, 1881, 1157, 2521, 1598,           # moderate pink (eosin)
    1250, 114, 902, 2122, 2045, 850, 225, 2310, 610, 499,     # typical H&E (incl. the pattern)
    1429, 432, 1600, 776, 2459, 1043,                         # outliers: other staining, dark pigment
]

# candidate set 2: general, every 125th image across the dataset
CANDIDATES_SPREAD = [
    2045,                           # the pattern
    281,                            # mostly white background
    100, 225, 350, 475, 600, 725, 850, 975, 1100, 1225, 1350,
    1475, 1600, 1725, 1850, 1975, 2100, 2225, 2350, 2475,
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

    output_dir = project_root / "outputs" / "phase1"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"visualization_{sample_id}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved {output_path}")


def run_ranking_topk(  # pylint: disable=too-many-arguments
    pattern_id: int,
    indexset: list[int],
    dataset: CellData,
    output_dir: Path,
    *,
    k: int = 10,
    top: bool | None = None,
    device: str = "cpu",
) -> None:
    """Rank validation candidates and save top-k, bottom-k or both."""
    indexset = list(dict.fromkeys([pattern_id, *indexset]))
    pattern = dataset[pattern_id][0]  # (3, H, W)

    model, preprocess = load_model()
    ranked_indices, ranked_scores = rank_indexedset(
        pattern,
        indexset,
        dataset,
        model=model,
        preproc=preprocess,
        device=device,
    )

    save_rankings(
        dataset,
        pattern_id,
        ranked_indices,
        ranked_scores,
        output_dir,
        k=k,
        top=top,
    )


def save_rankings(
    ds: CellData,
    pattern_id: int,
    ranked_indices: torch.Tensor,
    ranked_scores: torch.Tensor,
    output_dir: Path,
    *,
    k: int,
    top: bool | None = None,
) -> None:
    """Save top-k, bottom-k or both visualizations of an existing ranking."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = ds[pattern_id][0]
    k = min(k, len(ranked_indices))

    for show_top in (True, False) if top is None else (top,):
        if show_top:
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
            images, pattern, scores, top=show_top
        )

        kind = "top" if show_top else "bottom"

        output_path = (
            output_dir
            / f"{kind}{k}_pattern{pattern_id}.png"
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

    output_dir = project_root / "outputs" / name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "results.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result_dict, file, indent=4, allow_nan=False)
    print("\nMean proxy measures over all 10 search patches:")
    for measure, value in result_dict["mean_measures"].items():
        print(f"{measure}: {value:.6f}")
    print(f"\nSaved {output_path}")
    
    for i, query_index in enumerate(query_indices):
        save_rankings(
            ds,
            query_index,
            results["ranked_indices"][i],
            results["ranked_scores"][i],
            output_dir,
            k=k,
        )
    
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Image visualization, similarity search, fine-tuning and evaluation."
    )    
    mode = parser.add_mutually_exclusive_group(required=True)
    
    # phase 1: visualize one sample
    mode.add_argument(
        "--phase1",
        type=int,
        nargs="?",
        const=0,
        default=None,
        metavar="ID",
        help="Visualize a sample and its six class masks (default ID: 0).",
    )
    # phase 2 modes
    mode.add_argument(
        "--phase2",
        action="store_true",
        help="Run similarity search and quantitative proxy evaluation.",
    )
    mode.add_argument(
        "--candidates",
        choices=list(CANDIDATE_SETS),
        help="Run a qualitative plausibility test.",
    )
    # phase 3 modes
    mode.add_argument(
        "--finetune",
        action="store_true",
        help="Fine-tune the network and save the selected model.",
    )
    mode.add_argument(
        "--accuracy",
        action="store_true",
        help="Evaluate per-class accuracy and save reference logits.",
    )
    mode.add_argument(
        "--reproduce",
        action="store_true",
        help="Recompute and compare the saved reference logits.",
    )
    mode.add_argument(
        "--reevaluate",
        action="store_true",
        help="Repeat Phase 2 evaluation using the fine-tuned model.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default="cpu",
        help="Computation device (default: cpu)."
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
        "--bottom",
        action="store_true",
        help="Show bottom-k instead of top-k for plausibility tests.",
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

    args = parser.parse_args()
    
    if args.k <= 0:
        parser.error("--k must be positive.")
    if args.bottom and args.candidates is None:
        parser.error("--bottom requires --candidates.")
    if args.epochs <= 0:
        parser.error("--epochs must be positive.")
    
    load_dotenv()
    if not os.getenv("PROJECT_ROOT") or not os.getenv("DATASET_ROOT"):
        parser.error("Set PROJECT_ROOT and DATASET_ROOT in .env.")
    project_root = Path(os.environ["PROJECT_ROOT"])
    dataset_root = Path(os.environ["DATASET_ROOT"])
    dataset_train = dataset_root / "train"
    dataset_val = dataset_root / "val"
    torch.hub.set_dir(str(project_root / "models" / "torch"))
    
    if args.phase1 is not None:
        dataset = CellData(dataset_train)
        run_visualize(args.phase1, dataset, project_root)
    
    elif args.phase2:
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

    elif args.finetune:
        # "all" alone means: train the whole backbone
        if args.trainable_blocks == ["all"]:
            trainable_blocks = "all"
        else:
            trainable_blocks = tuple(args.trainable_blocks)
            
        seed = 3770838
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        classifier, _, history = run_finetune(
            CellData(dataset_train),
            CellData(dataset_val),
            device=args.device,
            num_epochs=args.epochs,
            trainable_blocks=trainable_blocks,
        )
        # save the trained model weights
        model_dir = project_root / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "finetuned_resnet50.pt"
        torch.save(classifier.state_dict(), model_path)
        print(f"Saved fine-tuned model to {model_path}")

        # save the training history
        output_dir = project_root / "outputs" / "phase3"
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "training_history.json").open("w") as file:
            json.dump(history, file, indent=4)
        print(f"Saved training history to {output_dir}")

    elif args.accuracy:
        ds = CellData(dataset_val)
        model_path = (project_root / "models" / "finetuned_resnet50.pt")
        classifier, preprocess = load_finetuned_model(model_path, args.device)
        
        output_dir = project_root / "outputs" / "phase3"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        reference_path = output_dir / "reference_logits.pt"

        # if reference logits already exist, use the same images
        if reference_path.exists():
            reference = torch.load(
                reference_path,
                map_location="cpu",
                weights_only=True,
            )
            indices = reference["indices"]

            if len(indices) != 100 or len(set(indices)) != 100:
                raise ValueError("Expected 100 distinct reference indices.")
        else:
            indices = select_validation_indices(ds)
            
        if any(not 0 <= i < len(ds) for i in indices):
            raise ValueError("Invalid validation index.")

        accuracy, logits, labels = evaluate_accuracy(
            classifier,
            preprocess,
            ds,
            indices,
            args.device,
        )

        # report classification accuracy
        print(f"\nAccuracy on {len(indices)} validation images:")
        for c, value in enumerate(accuracy.tolist()):
            print(f"Class {c}: {value:.2%}")
        # save accuracy results
        result = {
            "num_images": len(indices),
            "indices": indices,
            "accuracy_per_class": accuracy.tolist(),
            "ground_truth_positives": labels.sum(dim=0).int().tolist(),
            "predicted_positives": (logits >= 0).sum(dim=0).tolist(),
        }

        accuracy_path = output_dir / "accuracy.json"
        with accuracy_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=4, allow_nan=False)
        print(f"Saved {accuracy_path}")

        # save the original logits for the reproduction routine once
        if not reference_path.exists():
            torch.save(
                {
                    "indices": indices,
                    "logits": logits,
                },
                reference_path,
            )
            print(f"Saved reference logits to {reference_path}")
        else:
            print("Existing reference logits were preserved.")
            
    elif args.reproduce:
        ds = CellData(dataset_val)
        model_path = (project_root / "models" / "finetuned_resnet50.pt")
        classifier, preprocess = load_finetuned_model(model_path, args.device)

        output_dir = project_root / "outputs" / "phase3"
        reference_path = (output_dir / "reference_logits.pt")

        results = reproduce(
            classifier,
            preprocess,
            ds,
            reference_path,
            args.device,
        )
        print(
            f"\nLogit reproduction on "
            f"{results['num_images']} validation images:"
        )
        print(f"Mean distance: {results['mean_distance']:.10e}")
        print(f"Max distance: {results['max_distance']:.10e}")

        with (output_dir / "reproduction.json").open("w") as file:
            json.dump(results, file, indent=4)
    
    elif args.reevaluate:

        phase2_dir = project_root / "outputs" / "phase2"
        output_dir = project_root / "outputs" / "phase3"
        indices_path = phase2_dir / "eval_indices.json"
        baseline_path = phase2_dir / "results.json"

        if not indices_path.exists() or not baseline_path.exists():
            raise FileNotFoundError("Phase 2 indices and results must exist before re-evaluation. Run --phase2")

        # verify that the saved selection matches the baseline.
        with indices_path.open("r", encoding="utf-8") as file:
            selection = json.load(file)
        with baseline_path.open("r", encoding="utf-8") as file:
            baseline = json.load(file)
        for key in ("query_indices", "candidate_indices"):
            if selection[key] != baseline[key]:
                raise ValueError(f"Phase 2 selection does not match {key}.")

        ds = CellData(dataset_val)
        model_path = (project_root / "models" / "finetuned_resnet50.pt")
        classifier, preprocess = load_finetuned_model(model_path, args.device)

        # reuse Phase 2 evaluation with the fine-tuned model
        run_proxy(
            ds,
            project_root,
            model=classifier.backbone,
            preproc=preprocess,
            device=args.device,
            k=args.k,
            name="phase3",
        )

        # compare the six proxy measures before and after fine-tuning
        comparison = compare_proxy_results(project_root)
        for name, values in comparison.items():
            print(f"\n{name}")
            print(f"  Phase 2: {values['phase2']:.6f}")
            print(f"  Phase 3: {values['phase3']:.6f}")
            print(f"  Difference: {values['difference']:+.6f}")

        comparison_path = output_dir / "comparison.json"
        with comparison_path.open("w") as file:
            json.dump(comparison, file, indent=4)
        print(f"Saved comparison to {comparison_path}")
        
        # create visualization for proxy comparison
        fig = visualize_proxy_comparison(comparison)
        figure_path = output_dir / "comparison.png"
        fig.savefig(figure_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {figure_path}")
    
    elif args.candidates is not None:
        dataset = CellData(dataset_val)
        run_ranking_topk(
            args.pattern,
            CANDIDATE_SETS[args.candidates],
            dataset,
            project_root / "outputs" / "phase2" / args.candidates,
            k=args.k,
            top=not args.bottom,
            device=args.device,
        )

if __name__ == "__main__":
    main()
