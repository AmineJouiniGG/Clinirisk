"""Grad-CAM explainability for HAM10000 CNN predictions."""

from pathlib import Path

from ml.skin_cancer.preprocess import build_transform, pil_to_rgb


def generate_gradcam(
    model,
    image_path: Path,
    target_category: int | None,
    output_path: Path,
) -> None:
    try:
        from PIL import Image
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError(
            "Grad-CAM dependencies are missing. Install "
            "ml/skin_cancer/requirements.txt."
        ) from exc

    image_size = int(getattr(model, "image_size", 224))
    preprocessing = build_transform(image_size)
    image = pil_to_rgb(Path(image_path))
    device = next(model.parameters()).device
    rgb = preprocessing(image).unsqueeze(0).to(device).requires_grad_(True)

    target_layers = [model.layer4[-1]]
    model.eval()
    cam = GradCAM(model=model, target_layers=target_layers)
    targets = (
        [ClassifierOutputTarget(target_category)]
        if target_category is not None
        else None
    )
    grayscale_cam = cam(input_tensor=rgb, targets=targets)[0]

    original = image.resize((image_size, image_size))
    original_array = transforms.ToTensor()(original).permute(1, 2, 0).numpy()
    visualization = show_cam_on_image(original_array, grayscale_cam, use_rgb=True)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(visualization).save(output_path)
