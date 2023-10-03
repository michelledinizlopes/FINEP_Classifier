import logging
import os
from typing import Literal, Optional

import torch
from pydantic import BaseModel, field_validator, root_validator


class DatasetSettings(BaseModel):
    path: str
    test_split: float
    slices: Literal["axial", "coronal", "sagittal"]

    @field_validator("path")
    def path_validator(cls, path: str) -> str:
        if isinstance(path, str) is not True:
            logging.critical(
                "The path valeu from 'dataset' field needs to be a string"
            )
            raise ValueError(
                "The path valeu from 'dataset' field needs to be a string"
            )
        if os.path.exists(path) is not True:
            logging.critical("The dataset path directory does not exists")
            raise
        return path

    @field_validator("test_split")
    def test_split_validator(cls, split: float):
        if isinstance(split, float) is not True:
            logging.critical(
                "The test_split valeu from 'dataset' field needs to be a float"
            )
            raise ValueError(
                "The test_split valeu from 'dataset' field needs to be a float"
            )
        if split < 0 or split >= 1:
            logging.critical("The test_split value must be >= 0 and < 1")
            raise

        return split


class OutputsSettings(BaseModel):
    path: str
    mdl_name: str

    @field_validator("path")
    def path_validator(cls, path: str) -> str:
        if isinstance(path, str) is not True:
            logging.critical(
                "The path valeu from 'outputs' field needs to be a string"
            )
            raise
        if os.path.exists(path) is not True:
            try:
                os.makedirs(path)
            except Exception:
                logging.critical(
                    (
                        "The output.path directory does not exists or "
                        "it could not be created based on dataset.path value"
                    )
                )
        return path

    @field_validator("mdl_name")
    def mdl_name_validator(cls, name: str) -> str:
        if isinstance(name, str) is not True:
            logging.critical(
                "The mdl_name valeu from 'outputs' "
                "field needs to be a string"
            )
            raise
        if name.endswith(".pth") is not True:
            name += ".pth"
            logging.warning(
                "The extension .pth was not found in outputs.mdl_name "
                f"the extension was inserted, than the current name is {name}"
            )
        return name

    # class Config:
    #     # model_name is a protected namespace
    #     # Set protected_namespaces to an empty tuple to avoid conflicts
    #     protected_namespaces = ()


class ParamsSettings(BaseModel):
    device: Literal["cuda", "cpu"]
    num_channels: int
    num_classes: int
    num_levels: int
    learning_rate: float
    num_epochs: int
    batch_size: int
    threshold: float
    pin_memory: Optional[bool] = None

    @field_validator("device", mode="before")
    def device(cls, device: str):
        if device.lower() not in ["cuda", "cpu"]:
            logging.critical(
                "The device input should be one of 'cuda' or 'cpu'"
            )
            raise
        if device == "cuda":
            d = "cuda" if torch.cuda.is_available() else "cpu"
            if d == "cpu":
                logging.warning("GPU was not found, running project with CPU")
            return d
        return device

    @field_validator("pin_memory", mode="before", check_fields=False)
    def update_pin_memory(cls, pin, values):
        device = values.data["device"]
        pin = True if device == "cuda" else False
        if pin:
            logging.info(
                "The field pin_memory was set as True "
                "because the device is 'cuda'"
            )
        else:
            logging.info(
                "The field pin_memory was set as False "
                "because the device is 'cpu'"
            )
        return pin


class InputImageSettings(BaseModel):
    width: int
    height: int


class Settings(BaseModel):
    dataset: DatasetSettings
    outputs: OutputsSettings
    params: ParamsSettings
    input_image: InputImageSettings

    @root_validator(pre=True)
    def fill_outputs_path(cls, values):
        # if not outputs["path"]:
        if values["outputs"]["path"] in ["", " ", None]:
            # Combine "dataset.path" and "output" if "outputs.path" is blank
            dataset_path = values["dataset"]["path"]
            values["outputs"]["path"] = f"{dataset_path}/output"
        return values
