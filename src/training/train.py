"""Training pipeline module for fine-tuning YOLO models on civic datasets."""
import os
import torch
from ultralytics import YOLO


def _auto_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_civic_detector(
    base_model: str = "yolov8n.pt",
    data_yaml: str = "datasets/civic_detection/data.yaml",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 16,
    project_name: str = "civora_yolo",
    device: str = None
):
    """
    Standard training pipeline wrapper.
    """
    target_device = device or _auto_device()
    model = YOLO(base_model)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name=project_name,
        patience=10,
        device=target_device,
    )
    return results

if __name__ == "__main__":
    train_civic_detector()
