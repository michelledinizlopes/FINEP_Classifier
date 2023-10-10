import logging
import os
import time
from typing import Literal, Optional


def get_project_root() -> str:
    """
    Gets the project's root directory.

    Returns
    -------
    str
        The absolute path to the project's root directory.
    """
    current_dir = os.path.abspath(os.path.dirname(__file__))
    root = os.path.abspath(os.path.join(current_dir, "..", ".."))
    return root


def params_to_settings(
    dataset_path: str,
    model_name: str,
    test_split: float = 0.3,
    outputs_path: Optional[str] = None,
    device: Literal["cuda", "cpu"] = "cuda",
    num_channels: int = 1,
    num_classes: int = 1,
    num_levels: int = 3,
    learning_rate: float = 0.001,
    num_epochs: int = 30,
    batch_size: int = 20,
    threshold: float = 0.5,
    pin_memory: Optional[bool] = True,
    image_width: int = 128,
    image_height: int = 128,
):
    config = {
        "dataset": {
            "path": dataset_path,
            "test_split": test_split,
            "slices": model_name,
        },
        "outputs": {
            "path": outputs_path,
            "mdl_name": model_name,
        },
        "params": {
            "device": device,
            "num_channels": num_channels,
            "num_classes": num_classes,
            "num_levels": num_levels,
            "learning_rate": learning_rate,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "threshold": threshold,
            "pin_memory": pin_memory,
        },
        "input_image": {
            "width": image_width,
            "height": image_height,
        },
    }

    return config


def measure_runtime(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        logging.info(
            f"{func.__name__} took {end_time - start_time:.6f} seconds to run"
        )
        return result

    return wrapper
