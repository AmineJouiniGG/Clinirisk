"""Command-line entry point for the HAM10000 skin-lesion project."""

import argparse
import json
from pathlib import Path

from ml.skin_cancer.download_ham10000 import download
from ml.skin_cancer.load_data import (
    get_group_ids,
    grouped_split,
    load_ham10000,
)
from ml.skin_cancer.train import (
    CLASS_WEIGHTING_STRATEGIES,
    SAMPLING_STRATEGIES,
    train_cnn,
)


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def prepare_training_config(
    config: dict,
    experiment_dir: Path | None = None,
    class_weighting: str | None = None,
    sampling_strategy: str | None = None,
    split_dir: Path | None = None,
    validation_only: bool = False,
) -> dict:
    run_config = dict(config)
    if class_weighting is not None:
        run_config["class_weighting"] = class_weighting
    if sampling_strategy is not None:
        run_config["sampling_strategy"] = sampling_strategy
    selected_weighting = run_config.get("class_weighting", "inverse_frequency")
    if selected_weighting not in CLASS_WEIGHTING_STRATEGIES:
        raise ValueError(
            f"class_weighting must be one of {CLASS_WEIGHTING_STRATEGIES}."
        )
    selected_sampling = run_config.get("sampling_strategy", "none")
    if selected_sampling not in SAMPLING_STRATEGIES:
        raise ValueError(
            f"sampling_strategy must be one of {SAMPLING_STRATEGIES}."
        )

    requested_isolated_run = (
        class_weighting is not None
        or sampling_strategy is not None
        or split_dir is not None
        or validation_only
    )
    if requested_isolated_run and experiment_dir is None:
        raise ValueError(
            "Class-weight experiments require a separate --experiment-dir."
        )
    if validation_only and split_dir is None:
        raise ValueError(
            "--validation-only requires the saved --split-dir."
        )
    if split_dir is not None and not validation_only:
        raise ValueError(
            "Using saved splits requires --validation-only."
        )

    if experiment_dir is not None:
        experiment_dir = Path(experiment_dir)
        if experiment_dir.exists():
            if not experiment_dir.is_dir():
                raise NotADirectoryError(
                    f"Experiment output path is not a directory: {experiment_dir}"
                )
            if any(experiment_dir.iterdir()):
                raise FileExistsError(
                    "Refusing to overwrite an existing experiment directory: "
                    f"{experiment_dir}"
                )
        run_config["artifacts_dir"] = str(experiment_dir / "artifacts")
        run_config["results_dir"] = str(experiment_dir / "results")
        run_config["figures_dir"] = str(experiment_dir / "figures")

    if split_dir is not None:
        run_config["split_dir"] = str(split_dir)
        run_config["validation_only"] = True
    return run_config


def main() -> None:
    parser = argparse.ArgumentParser()
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("download")
    subcommands.add_parser("validate")
    train_parser = subcommands.add_parser("train")
    train_parser.add_argument(
        "--class-weighting",
        choices=CLASS_WEIGHTING_STRATEGIES,
    )
    train_parser.add_argument(
        "--sampling-strategy",
        choices=SAMPLING_STRATEGIES,
    )
    train_parser.add_argument("--experiment-dir", type=Path)
    train_parser.add_argument("--split-dir", type=Path)
    train_parser.add_argument("--validation-only", action="store_true")
    explain_parser = subcommands.add_parser("explain")
    explain_parser.add_argument("--image", type=Path, required=True)
    explain_parser.add_argument("--target-category", type=int)
    explain_parser.add_argument("--output", type=Path)
    predict_parser = subcommands.add_parser("predict")
    predict_parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()

    config = load_config(Path("config/skin_cancer.json"))
    if args.command == "download":
        download(Path(config["raw_data_dir"]))
        print("HAM10000 download/extraction completed.")
    elif args.command == "validate":
        metadata = load_ham10000(Path(config["raw_data_dir"]))
        print(metadata[["image_id", "dx", "image_path"]].head())
        print(f"Rows with matched images: {len(metadata)}")
        print(metadata["dx"].value_counts().to_string())
        group_column, groups = get_group_ids(metadata)
        partitions = grouped_split(
            metadata,
            seed=int(config["seed"]),
            test_fraction=float(config["test_fraction"]),
            validation_fraction=float(config["validation_fraction"]),
        )
        print(f"Leakage grouping: {group_column}")
        for name, indices in zip(("train", "validation", "test"), partitions):
            print(
                f"{name}: rows={len(indices)}, "
                f"groups={len(set(groups[indices]))}"
            )
    elif args.command == "train":
        run_config = prepare_training_config(
            config,
            experiment_dir=args.experiment_dir,
            class_weighting=args.class_weighting,
            sampling_strategy=args.sampling_strategy,
            split_dir=args.split_dir,
            validation_only=args.validation_only,
        )
        checkpoint = train_cnn(run_config)
        print(f"Experiment complete. Best CNN checkpoint saved to: {checkpoint}")
    elif args.command == "predict":
        from ml.skin_cancer.predict import predict_image

        print(json.dumps(predict_image(args.image, config), indent=2))
    elif args.command == "explain":
        import torch
        from torch import nn
        from torchvision import models

        from ml.skin_cancer.explain import generate_gradcam

        checkpoint_path = Path(config["artifacts_dir"]) / "ham10000_resnet18.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, checkpoint["class_count"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.image_size = checkpoint["image_size"]
        model.eval()
        if args.target_category is not None and not (
            0 <= args.target_category < checkpoint["class_count"]
        ):
            raise ValueError(
                f"target-category must be between 0 and "
                f"{checkpoint['class_count'] - 1}."
            )
        output_path = args.output or (
            Path(config["figures_dir"]) / f"{args.image.stem}_gradcam.jpg"
        )
        generate_gradcam(
            model,
            args.image,
            args.target_category,
            output_path,
        )
        print(f"Grad-CAM explanation saved to: {output_path}")


if __name__ == "__main__":
    main()
