"""Exploratory analysis and non-destructive data-quality reporting."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ckd.data_loader import (
    CATEGORICAL_FEATURES,
    CATEGORICAL_DOMAINS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    default_raw_path,
    load_dataset,
    remove_exact_duplicates,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CATEGORIES = {
    name: set(values) for name, values in CATEGORICAL_DOMAINS.items()
}


def run_eda(
    raw_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    raw_path = Path(raw_path) if raw_path else default_raw_path()
    frame = load_dataset(raw_path)
    cleaned, duplicates_removed = remove_exact_duplicates(frame)

    output_root = Path(output_dir) if output_dir else PROJECT_ROOT
    eda_dir = output_root / "reports" / "eda"
    processed_path = output_root / "data" / "processed" / "ckd_cleaned.csv"
    outputs = [
        processed_path,
        eda_dir / "missing_values.csv",
        eda_dir / "numeric_summary.csv",
        eda_dir / "class_distribution.csv",
        eda_dir / "unexpected_categories.csv",
        eda_dir / "negative_numeric_values.csv",
        eda_dir / "summary.md",
        eda_dir / "class_distribution.png",
        eda_dir / "missing_values.png",
        eda_dir / "numeric_distributions.png",
        eda_dir / "categorical_distributions.png",
    ]
    _ensure_outputs_available(outputs, eda_dir, overwrite)
    eda_dir.mkdir(parents=True, exist_ok=True)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(processed_path, index=False, na_rep="")

    missing = cleaned.isna().sum().rename("missing_count").to_frame()
    missing["missing_percent"] = 100 * missing["missing_count"] / len(cleaned)
    missing.to_csv(eda_dir / "missing_values.csv")
    cleaned[NUMERIC_FEATURES].describe().T.to_csv(eda_dir / "numeric_summary.csv")
    cleaned[TARGET_COLUMN].value_counts(dropna=False).rename_axis(
        "class"
    ).to_csv(eda_dir / "class_distribution.csv")
    _write_category_quality(cleaned, eda_dir / "unexpected_categories.csv")
    _write_negative_numeric_checks(cleaned, eda_dir / "negative_numeric_values.csv")
    _make_plots(cleaned, eda_dir)
    _write_summary(cleaned, duplicates_removed, eda_dir / "summary.md")

    print(f"Raw shape: {frame.shape[0]} rows × {frame.shape[1]} columns")
    print(f"Feature types: {len(NUMERIC_FEATURES)} numeric, "
          f"{len(CATEGORICAL_FEATURES)} categorical")
    print(f"Exact duplicate rows removed: {duplicates_removed}")
    print(f"Missing cells: {int(cleaned.isna().sum().sum())}")
    print(f"Class counts: {cleaned[TARGET_COLUMN].value_counts().to_dict()}")
    print(f"EDA outputs: {eda_dir}")
    return cleaned


def _ensure_outputs_available(
    output_paths: list[Path], eda_dir: Path, overwrite: bool
) -> None:
    if overwrite:
        return
    existing = [path for path in output_paths if path.exists()]
    if eda_dir.is_dir() and any(eda_dir.iterdir()):
        existing.append(eda_dir)
    if existing:
        paths = "\n".join(f"- {path}" for path in existing)
        raise FileExistsError(
            "EDA outputs already exist; refusing to overwrite them. "
            "Choose a separate output directory or pass --overwrite:\n"
            f"{paths}"
        )


def _write_category_quality(frame: pd.DataFrame, path: Path) -> None:
    rows = []
    for column, expected in EXPECTED_CATEGORIES.items():
        observed = set(frame[column].dropna().astype(str).unique())
        for value in sorted(observed - expected):
            rows.append({"column": column, "unexpected_value": value})
    pd.DataFrame(rows, columns=["column", "unexpected_value"]).to_csv(
        path, index=False
    )


def _write_negative_numeric_checks(frame: pd.DataFrame, path: Path) -> None:
    rows = []
    for column in NUMERIC_FEATURES:
        negative = frame.loc[frame[column] < 0, column]
        if not negative.empty:
            rows.append(
                {
                    "column": column,
                    "negative_count": len(negative),
                    "observed_minimum": negative.min(),
                }
            )
    pd.DataFrame(
        rows, columns=["column", "negative_count", "observed_minimum"]
    ).to_csv(path, index=False)


def _make_plots(frame: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")

    fig, axis = plt.subplots(figsize=(6, 4))
    order = ["notckd", "ckd"]
    sns.countplot(data=frame, x=TARGET_COLUMN, order=order, ax=axis, color="#4472C4")
    axis.set(title="CKD class distribution", xlabel="Class", ylabel="Patients")
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=160)
    plt.close(fig)

    missing = frame.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    fig, axis = plt.subplots(figsize=(10, 5))
    missing.plot.bar(ax=axis, color="#ED7D31")
    axis.set(title="Missing values by column", ylabel="Missing cells", xlabel="")
    axis.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_dir / "missing_values.png", dpi=160)
    plt.close(fig)

    frame[NUMERIC_FEATURES].hist(figsize=(14, 11), bins=20, color="#4472C4")
    plt.suptitle("Numeric feature distributions")
    plt.tight_layout()
    plt.savefig(output_dir / "numeric_distributions.png", dpi=160)
    plt.close("all")

    categorical = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
    fig, axes = plt.subplots(5, 2, figsize=(12, 16))
    for column, axis in zip(categorical, axes.flat):
        sns.countplot(data=frame, x=column, hue=TARGET_COLUMN, ax=axis)
        axis.set_title(column)
        axis.tick_params(axis="x", rotation=25)
        axis.legend(title="class", fontsize="small")
    fig.tight_layout()
    fig.savefig(output_dir / "categorical_distributions.png", dpi=160)
    plt.close(fig)


def _write_summary(frame: pd.DataFrame, duplicates_removed: int, path: Path) -> None:
    missing_total = int(frame.isna().sum().sum())
    class_counts = frame[TARGET_COLUMN].value_counts()
    rows = [
        "# CKD EDA summary",
        "",
        f"- Cleaned shape: {len(frame)} rows × {frame.shape[1]} columns.",
        f"- Predictors: {len(NUMERIC_FEATURES)} numeric and "
        f"{len(CATEGORICAL_FEATURES)} categorical.",
        f"- Target: `{TARGET_COLUMN}`; class counts: "
        + ", ".join(f"`{label}` {count}" for label, count in class_counts.items())
        + ".",
        f"- Missing cells: {missing_total}; missing values are not imputed in this "
        "saved dataset.",
        f"- Exact duplicate rows removed before training: {duplicates_removed}.",
        "- Numeric features with negative values are listed in "
        "`negative_numeric_values.csv`; unrecognized categorical values are listed "
        "in `unexpected_categories.csv`.",
        "- The cleanup trims/case-normalizes strings and fixes types but does not "
        "apply speculative clinical cutoffs.",
        "",
    ]
    path.write_text("\n".join(rows), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT,
        help="Output root (default: CKD research project directory).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace existing EDA outputs.",
    )
    args = parser.parse_args(argv)
    run_eda(output_dir=args.output_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
