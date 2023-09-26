from pydantic import BaseModel, validator


class DatasetSettings(BaseModel):
    path: str
    test_split: float


class OutputsSettings(BaseModel):
    path: str
    model_name: str


class ParamsSettings(BaseModel):
    device: str
    num_channels: int
    num_classes: int
    num_levels: int
    learning_rate: float
    num_epochs: int
    batch_size: int
    threshold: float


class InputImageSettings(BaseModel):
    width: int
    height: int


class Settings(BaseModel):
    dataset: DatasetSettings
    outputs: OutputsSettings
    params: ParamsSettings
    input_image: InputImageSettings

    @validator("outputs", pre=True, always=True)
    def fill_outputs_path(cls, outputs, values):
        if not outputs.path:
            # Combine "dataset.path" and "output" if "outputs.path" is blank
            dataset_path = values.get("dataset").path
            outputs.path = f"{dataset_path}/output"
        return outputs
