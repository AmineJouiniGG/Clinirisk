"""Independently compare a reloaded model bundle against saved holdout results."""

import argparse
import json
from pathlib import Path

from ckd.inference import verify_saved_holdout


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-path", type=Path, required=True)
    parser.add_argument("--features-path", type=Path, required=True)
    parser.add_argument("--predictions-path", type=Path, required=True)
    parser.add_argument("--metrics-path", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Optional path to save the verification summary.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace an existing verification summary.",
    )
    args = parser.parse_args(argv)
    result = verify_saved_holdout(
        bundle_path=args.bundle_path,
        features_path=args.features_path,
        predictions_path=args.predictions_path,
        metrics_path=args.metrics_path,
        tolerance=args.tolerance,
    )
    serialized = json.dumps(result, indent=2)
    if args.output_json:
        if args.output_json.exists() and not args.overwrite:
            parser.error(
                f"Verification output already exists: {args.output_json}; "
                "pass --overwrite to replace it."
            )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
