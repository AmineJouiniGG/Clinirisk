"""HAM10000 metadata and image loading utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

EXPECTED_TARGETS = {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}


def find_metadata(data_dir: Path) -> Path:
    matches = sorted(data_dir.rglob("*.csv"))
    expected = [path for path in matches if "metadata" in path.name.lower()]
    if expected:
        return expected[0]
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"No unambiguous HAM10000 metadata CSV was found under {data_dir}. "
        "Download/extract HAM10000 first."
    )


def load_ham10000(data_dir: Path) -> pd.DataFrame:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"HAM10000 directory does not exist: {data_dir}")

    metadata_path = find_metadata(data_dir)
    metadata = pd.read_csv(metadata_path)
    required = {"image_id", "dx"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")
    if metadata["image_id"].duplicated().any():
        duplicates = metadata.loc[
            metadata["image_id"].duplicated(keep=False),
            "image_id",
        ].head(5).tolist()
        raise ValueError(f"Metadata contains duplicate image IDs: {duplicates}")

    image_paths: dict[str, Path] = {}
    for path in data_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.stem in image_paths:
                raise ValueError(f"Duplicate image ID found: {path.stem}")
            image_paths[path.stem] = path

    metadata = metadata.copy()
    metadata["image_path"] = metadata["image_id"].map(image_paths)
    missing_images = metadata["image_path"].isna()
    if missing_images.any():
        missing_ids = metadata.loc[missing_images, "image_id"].head(5).tolist()
        raise RuntimeError(
            f"{int(missing_images.sum())} metadata rows have no matching image; "
            f"examples: {missing_ids}"
        )
    if metadata.empty:
        raise RuntimeError("No metadata rows matched downloaded image files.")

    unknown = set(metadata["dx"].unique()).difference(EXPECTED_TARGETS)
    if unknown:
        raise ValueError(f"Unexpected target labels: {sorted(unknown)}")

    metadata["image_path"] = metadata["image_path"].map(str)
    metadata["label"] = metadata["dx"].astype("category")
    metadata["label_id"] = metadata["label"].cat.codes
    return metadata


def get_group_ids(metadata: pd.DataFrame) -> tuple[str, np.ndarray]:
    identity_columns = [
        column
        for column in ("patient_id", "lesion_id")
        if column in metadata and metadata[column].notna().any()
    ]
    if not identity_columns:
        raise ValueError("HAM10000 metadata has neither patient_id nor lesion_id.")

    row_count = len(metadata)
    parents = list(range(row_count))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first, second):
        root_first = find(first)
        root_second = find(second)
        if root_first != root_second:
            parents[root_second] = root_first

    seen = {}
    for column in identity_columns:
        for index, value in enumerate(metadata[column]):
            if pd.isna(value):
                continue
            identity = (column, str(value))
            if identity in seen:
                union(index, seen[identity])
            else:
                seen[identity] = index

    groups = np.asarray([f"group:{find(index)}" for index in range(row_count)])
    return "+".join(identity_columns), groups


def grouped_split(
    metadata: pd.DataFrame,
    seed: int,
    test_fraction: float = 0.15,
    validation_fraction: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    if not 0 < validation_fraction < 1 - test_fraction:
        raise ValueError(
            "validation_fraction must be positive and smaller than the "
            "remaining fraction after the test split."
        )

    _, groups = get_group_ids(metadata)
    indices = np.arange(len(metadata))

    test_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_fraction,
        random_state=seed,
    )
    train_validation_idx, test_idx = next(test_splitter.split(indices, groups=groups))

    train_validation_groups = groups[train_validation_idx]
    validation_relative = validation_fraction / (1.0 - test_fraction)

    validation_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_relative,
        random_state=seed + 1,
    )
    train_relative_idx, validation_relative_idx = next(
        validation_splitter.split(
            np.arange(len(train_validation_idx)),
            groups=train_validation_groups,
        )
    )
    train_idx = train_validation_idx[train_relative_idx]
    validation_idx = train_validation_idx[validation_relative_idx]

    partitions = (train_idx, validation_idx, test_idx)
    if set(np.concatenate(partitions)) != set(indices):
        raise RuntimeError("Grouped split did not assign every row exactly once.")

    split_groups = [set(groups[index]) for index in partitions]
    if any(
        split_groups[left].intersection(split_groups[right])
        for left, right in ((0, 1), (0, 2), (1, 2))
    ):
        raise RuntimeError("Grouped split leaked patients or lesions between splits.")

    return partitions
