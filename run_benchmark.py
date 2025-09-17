import argparse
import os
from pathlib import Path
import warnings
import torch
import tabulate
from utils.experiment_manager import ExperimentManager
from utils.common import load_config
from utils.evalation_utils import (
    get_gt_data,
    get_dataloader,
    get_eval_metrics,
    get_eval_metrics_with_rscin,
)

warnings.filterwarnings(
    "ignore", message="You are using `torch.load` with `weights_only=False`"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate metrics from saved scores")
    parser.add_argument(
        "--configs",
        type=str,
        default="./configs/seiko.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Output directory override"
    )
    parser.add_argument(
        "--class-names",
        type=str,
        default=None,
        help="Comma-separated list of class names",
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def print_metrics_table(metrics):
    """Print metrics as an aligned table to stdout."""
    headers = ["Class", "Metric Type", "AUROC", "F1", "AP", "AUPRO"]
    rows = []
    for m in metrics:
        cls = m.get("class_name", "unknown")
        for t in ["anomaly_classification_rscin", "anomaly_segmentation"]:
            row = [
                cls,
                t,
                f'{m[t]["auroc"]:.4f}',
                f'{m[t]["f1"]:.4f}',
                f'{m[t]["ap"]:.4f}',
                f'{m[t].get("aupro", "n/a"):.4f}' if t == "anomaly_segmentation" else "n/a",
            ]
            rows.append(row)
    print(tabulate.tabulate(rows, headers=headers, floatfmt=".4f"))


def main():
    args = parse_args()
    base_config = load_config(args.configs)
    classes_to_process = (
        [c.strip() for c in args.class_names.split(",")]
        if args.class_names
        else [base_config.class_name]
    )

    all_metrics = []  # Store metrics for all classes

    for current_class_name in classes_to_process:
        base_config.class_name = current_class_name
        exp_manager = ExperimentManager(
            base_path=os.path.join(Path.home(), base_config.output_dir),
            dataset_folder=base_config.data_folder,
            class_name=current_class_name,
            backbone_model=base_config.models.backbone_name,
        )

        dataloader = get_dataloader(
            base_config.dataset, base_config.data_folder, current_class_name, base_config.image_size
        )
        gt_patches, gt_img = get_gt_data(dataloader, base_config.image_size)

        try:
            final_scores = exp_manager.load_anomaly_scores()
            print(f"Loaded scores for {current_class_name}")
        except FileNotFoundError:
            print(f"Saved scores not found for {current_class_name}")
            return

        standard_metrics = get_eval_metrics(
            final_scores, gt_img, gt_patches, base_config.image_size, verbose=False
        )
        pixel_metrics = standard_metrics["pixel"]

        try:
            cls_tokens = exp_manager.load_cls_tokens()
            print(f"Shape of cls_tokens: {cls_tokens.shape}")
            rscin_metrics = get_eval_metrics_with_rscin(
                final_scores,
                gt_img,
                base_config.image_size,
                cls_tokens=cls_tokens,
                dataset_name=base_config.dataset,
                verbose=False,
                pixel_metrics=list(pixel_metrics.values()),
            )
            image_metrics = rscin_metrics["image"]
        except Exception as e:
            print(f"Error loading CLS tokens: {e}. Using standard image metrics.")
            image_metrics = standard_metrics["image"]

        evaluation_metrics = {
            "anomaly_classification_rscin": {
                "auroc": image_metrics.get("auroc", float("nan")),
                "f1": image_metrics.get("f1", float("nan")),
                "ap": image_metrics.get("ap", float("nan")),
            },
            "anomaly_segmentation": {
                "auroc": pixel_metrics.get("auroc", float("nan")),
                "f1": pixel_metrics.get("f1", float("nan")),
                "ap": pixel_metrics.get("ap", float("nan")),
                "aupro": pixel_metrics.get("aupro", float("nan")),
            },
        }
        all_metrics.append({
            "class_name": current_class_name,
            **evaluation_metrics
        })
        print(f"Metrics for {current_class_name}: {evaluation_metrics}")

    print_metrics_table(all_metrics)

    # Calculate and print average metrics
    if len(all_metrics) > 1:
        avg_metrics = {
            "anomaly_classification_rscin": {
                "auroc": sum(m["anomaly_classification_rscin"]["auroc"] for m in all_metrics) / len(all_metrics),
                "f1": sum(m["anomaly_classification_rscin"]["f1"] for m in all_metrics) / len(all_metrics),
                "ap": sum(m["anomaly_classification_rscin"]["ap"] for m in all_metrics) / len(all_metrics),
            },
            "anomaly_segmentation": {
                "auroc": sum(m["anomaly_segmentation"]["auroc"] for m in all_metrics) / len(all_metrics),
                "f1": sum(m["anomaly_segmentation"]["f1"] for m in all_metrics) / len(all_metrics),
                "ap": sum(m["anomaly_segmentation"]["ap"] for m in all_metrics) / len(all_metrics),
                "aupro": sum(m["anomaly_segmentation"]["aupro"] for m in all_metrics) / len(all_metrics),
            },
        }
        print(f"\nAverage metrics across all classes: {avg_metrics}")


if __name__ == "__main__":
    main()
