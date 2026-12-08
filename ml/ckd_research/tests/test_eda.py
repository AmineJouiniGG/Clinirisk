from pathlib import Path

import pytest

from ckd.eda import run_eda

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATASET = PROJECT_ROOT / "data" / "raw" / "ckd.csv"


def test_eda_refuses_to_overwrite_existing_outputs(tmp_path):
    existing = tmp_path / "reports" / "eda" / "summary.md"
    existing.parent.mkdir(parents=True)
    existing.write_text("preserve this EDA report\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run_eda(raw_path=RAW_DATASET, output_dir=tmp_path)

    assert existing.read_text(encoding="utf-8") == "preserve this EDA report\n"
    assert not (tmp_path / "data" / "processed").exists()
