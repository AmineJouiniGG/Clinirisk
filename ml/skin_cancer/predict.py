"""Research-only inference for a trained HAM10000 model."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from ml.skin_cancer.ensemble import predict_embedding_model
from ml.skin_cancer.preprocess import build_transform, pil_to_rgb


def predict_image(image_path: Path, config: dict) -> dict:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {image_path}")
    return _predict_rgb_image(pil_to_rgb(image_path), config)


def predict_image_bytes(image_bytes: bytes, config: dict) -> dict:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Upload a JPEG, PNG, or WebP image.")
            if image.width * image.height > 25_000_000:
                raise ValueError("Image dimensions exceed the 25-megapixel limit.")
            image.load()
            rgb_image = image.convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("The uploaded file is not a valid supported image.") from exc
    except Image.DecompressionBombError as exc:
        raise ValueError("Image dimensions exceed the safe decoding limit.") from exc
    except OSError as exc:
        raise ValueError("The uploaded image could not be decoded.") from exc
    return _predict_rgb_image(rgb_image, config)


def _predict_rgb_image(image: Image.Image, config: dict) -> dict:
    try:
        import torch
        from torch import nn
        from torchvision import models
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch/torchvision is not installed. Run "
            "pip install -r ml/skin_cancer/requirements.txt"
        ) from exc

    artifacts_dir = Path(config["artifacts_dir"])
    with (artifacts_dir / "model_selection.json").open(
        "r",
        encoding="utf-8",
    ) as handle:
        selection = json.load(handle)
    with (artifacts_dir / "preprocessing.json").open(
        "r",
        encoding="utf-8",
    ) as handle:
        preprocessing = json.load(handle)
    checkpoint = torch.load(
        artifacts_dir / "ham10000_resnet18.pt",
        map_location="cpu",
    )
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, checkpoint["class_count"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tensor = build_transform(int(preprocessing["resize"][0]))(image).unsqueeze(0)
    with torch.inference_mode():
        selected = selection["selected_model"]
        if selected == "cnn":
            scores = torch.softmax(model(tensor), dim=1).cpu().numpy()[0]
        else:
            feature_extractor = nn.Sequential(*list(model.children())[:-1])
            embeddings = feature_extractor(tensor).flatten(start_dim=1).cpu().numpy()
            if selected == "stacking":
                import joblib

                ensemble = joblib.load(
                    artifacts_dir / "ham10000_embedding_stacking.joblib"
                )
                probabilities = predict_embedding_model(
                    selected,
                    ensemble["estimators"],
                    ensemble["classes"],
                    embeddings,
                )
                scores = probabilities[0]
            else:
                import joblib

                estimator = joblib.load(
                    artifacts_dir / f"ham10000_{selected}.joblib"
                )
                classes = np.asarray(estimator.classes_)
                probabilities = estimator.predict_proba(embeddings)[0]
                scores = np.zeros(checkpoint["class_count"], dtype=np.float64)
                scores[classes.astype(int)] = probabilities

    id_to_label = {
        int(label_id): label
        for label, label_id in preprocessing["label_to_id"].items()
    }
    return {
        "warning": (
            "Research prototype only; this output is not a diagnosis. "
            "Scores are not clinically calibrated."
        ),
        "selected_model": selection["selected_model"],
        "scores": {
            id_to_label[index]: float(scores[index])
            for index in range(len(id_to_label))
        },
    }
