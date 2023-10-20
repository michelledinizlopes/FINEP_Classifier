from itertools import product

from classifier.core.logger.logger import setup_logger
from classifier.train import TrainUnet

datasets = ["/home/michelle/FINEP/DATASETS/splitted_classifier_3"]
test_splits = [0.1, 0.2, 0.3]
learning_rate = [0.01, 0.001, 0.0001]
num_epochs = [n for n in range(10, 81, 10)]

i = 0
for dataset, t_split, lr, n_epochs in product(
    datasets, test_splits, learning_rate, num_epochs
):
    params = {
        "dataset": {
            "path": dataset,
            "test_split": t_split,
            "slices": "axial",
        },
        "outputs": {
            "path": f"/home/michelle/FINEP/OUTPUTS/mlflow_output/outputs{i}",
            "mdl_name": "unet_train.pth",
        },
        "params": {
            "device": "cuda",
            "num_channels": 1,
            "num_classes": 1,
            "num_levels": 3,
            "learning_rate": lr,
            "num_epochs": n_epochs,
            "batch_size": 64,
            "threshold": 0.5,
            "pin_memory": True,
        },
        "input_image": {"width": 128, "height": 128},
    }
    setup_logger(
        logger_name="FINEP-Classifier",
        service_name="unet-classifier",
        filename="logging.log",
        level="debug",
    )
    unet = TrainUnet(config=params)

    unet.train()
    i += 1
