"""HAM10000 image preprocessing and augmentation."""

from pathlib import Path

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def pil_to_rgb(path: Path):
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is missing. Install ml/skin_cancer/requirements.txt."
        ) from exc
    with Image.open(path) as image:
        return image.convert("RGB")


def build_transform(image_size: int, augment: bool = False):
    try:
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch/torchvision is missing. Install "
            "ml/skin_cancer/requirements.txt."
        ) from exc

    operations = [transforms.Resize((image_size, image_size))]
    if augment:
        operations.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1,
            ),
        ])
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(operations)


def describe_preprocessing(image_size: int) -> dict:
    return {
        "resize": [image_size, image_size],
        "normalization": {
            "name": "ImageNet mean/std",
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        "training_augmentation": [
            "random horizontal flip",
            "random vertical flip",
            "small rotation",
            "color jitter",
        ],
        "validation_test_augmentation": "none",
    }
