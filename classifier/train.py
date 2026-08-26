import csv
import logging
import os
from typing import Literal, Optional, Union

import mlflow
import mlflow.sklearn
import torch
from dotenv import load_dotenv

# from mlflow.models import infer_signature
from torch.nn import BCELoss, BCEWithLogitsLoss
from torch.nn.functional import normalize
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# from classifier import config
from classifier.core.config import parse_settings
from classifier.core.logger import setup_logger
from classifier.core.validation import Settings
from classifier.dataset import SegmentationDataset
from classifier.dataset_setup import build_dataset, join_jpg_files
from classifier.model import UNet
from classifier.utils import params_to_settings
from classifier.utils.utils import measure_runtime

# from urllib.parse import urlparse


load_dotenv()

EVAL_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]


class TrainUnet:
    def __init__(
        self,
        config: Optional[Union[str, dict]] = None,
        dataset_path: Optional[str] = None,
        test_split: Optional[float] = None,
        outputs_path: Optional[str] = None,
        model_name: Optional[str] = None,
        device: Literal["cuda", "cpu"] = "cuda",
        num_channels: Optional[int] = 1,
        num_classes: Optional[int] = 1,
        num_levels: Optional[int] = 3,
        learning_rate: Optional[float] = 0.001,
        num_epochs: Optional[int] = 30,
        batch_size: Optional[int] = 20,
        threshold: Optional[float] = 0.5,
        pin_memory: Optional[bool] = True,
        image_width: Optional[int] = 128,
        image_height: Optional[int] = 128,
    ) -> None:
        if config:
            if isinstance(config, str):
                self.config = parse_settings(config)
            elif isinstance(config, dict):
                self.config = Settings(**config)
        else:
            conf = params_to_settings(
                dataset_path=dataset_path,
                model_name=model_name,
                test_split=test_split,
                outputs_path=outputs_path,
                device=device,
                num_channels=num_channels,
                num_classes=num_classes,
                num_levels=num_levels,
                learning_rate=learning_rate,
                num_epochs=num_epochs,
                batch_size=batch_size,
                threshold=threshold,
                pin_memory=pin_memory,
                image_width=image_width,
                image_height=image_height,
            )
            self.config = Settings(**conf)
        self.history = {
            "epoch": [],
            "train_loss": [],
            "test_loss": [],
            "train_dice": [],
            "test_dice": [],
        }
        self.model_path = os.path.join(self.config.outputs.path, "model")
        if os.path.exists(self.model_path) is not True:
            os.makedirs(self.model_path)

    def split_dataset(self, config):
        file_pairs = join_jpg_files(root_dir=config.path, cut=config.slices)
        train_images, test_images, train_masks, test_masks = build_dataset(
            file_pairs=file_pairs,
            test_split=config.test_split,
        )

        try:
            print("[INFO] saving testing image paths...")
            with open(
                os.path.join(self.model_path, "test_images.txt"), "w"
            ) as f:
                f.write("\n".join(test_images))
        except Exception as e:
            logging.critical("Was not possible to save the test images paths")
            raise RuntimeError(f"The saving process raised the error: {e}")
        return train_images, test_images, train_masks, test_masks

    def transform_dataset(self, config):
        # define transformations
        transformations = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((config.height, config.width)),
                transforms.ToTensor(),
            ]
        )
        return transformations

    def setup_dataset(
        self,
        config,
        train_images,
        train_masks,
        test_images,
        test_masks,
        transformations,
    ):
        # create the train and test datasets
        train_ds = SegmentationDataset(
            imagePaths=train_images,
            maskPaths=train_masks,
            transforms=transformations,
        )
        test_ds = SegmentationDataset(
            imagePaths=test_images,
            maskPaths=test_masks,
            transforms=transformations,
        )
        logging.info(f"Found {len(train_ds)} examples in the training set")
        logging.info(f"Found {len(test_ds)} examples in the test set")
        # create the training and test data loaders
        train_loader = DataLoader(
            dataset=train_ds,
            shuffle=True,
            batch_size=config.batch_size,
            pin_memory=config.pin_memory,
            num_workers=os.cpu_count(),
        )
        test_loader = DataLoader(
            dataset=test_ds,
            shuffle=False,
            batch_size=config.batch_size,
            pin_memory=config.pin_memory,
            num_workers=os.cpu_count(),
        )

        # calculate steps per epoch for training and test set
        self.train_steps = len(train_ds) // config.batch_size
        self.test_steps = len(test_ds) // config.batch_size

        return train_loader, test_loader

    def init_unet(self, config, out_size):
        # initialize our UNet model
        return UNet(outSize=(out_size.width, out_size.height)).to(
            config.device
        )

    def init_optmizer_and_loss(self, unet, config):
        # initialize loss function and optimizer
        loss_func = BCEWithLogitsLoss()
        opt = Adam(params=unet.parameters(), lr=config.learning_rate)
        return opt, loss_func

    @staticmethod
    def dice_coef(y_true, y_pred, thr=0.5, dim=(2, 3), epsilon=0.001):
        y_true = y_true.to(torch.float32)
        y_pred = (torch.sigmoid(y_pred) > thr).to(torch.float32)
        inter = (y_true * y_pred).sum(dim=dim)
        den = y_true.sum(dim=dim) + y_pred.sum(dim=dim)
        dice = ((2 * inter + epsilon) / (den + epsilon)).mean(dim=(1, 0))
        return dice

    @measure_runtime
    def train_unet(
        self, config, model, opt, loss_func, train_loader, test_loader, params
    ):
        dataset_name = os.path.basename(os.path.normpath(params.dataset.path))
        mlflow.set_experiment(f"unet-{dataset_name}-{params.dataset.slices}")
        run_name = (
            f"lr{config.learning_rate}"
            f"_split{params.dataset.test_split}"
            f"_ep{config.num_epochs}"
            f"_bs{config.batch_size}"
        )
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tags({
                "learning_rate": config.learning_rate,
                "num_epochs": config.num_epochs,
                "batch_size": config.batch_size,
                "threshold": config.threshold,
                "test_split": params.dataset.test_split,
                "slices": params.dataset.slices,
            })
            logging.info("Network training started")
            mlflow.log_params(params=dict(params))
            logging.info(f"Training params: {params}")
            for e in tqdm(range(config.num_epochs)):
                # set the model in training mode
                model.train()
                # initialize the total training and validation loss
                total_train_loss = 0
                total_test_loss = 0
                total_train_dice = 0
                total_test_dice = 0
                total_test_dice_per_thr = {t: 0 for t in EVAL_THRESHOLDS}
                # loop over the training set
                for i, (x, y) in enumerate(train_loader):
                    # send the input to the device
                    (x, y) = (
                        x.to(config.device),
                        y.to(config.device, dtype=torch.float),
                    )
                    # perform a forward pass and calculate the training loss
                    pred = model(x)
                    # pred_loss = torch.sigmoid(pred)
                    loss = loss_func(pred, y)
                    # first, zero out any previously accumulated
                    # gradients, then perform backpropagation, and
                    # then update model parameters
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    # add the loss to the total training loss so far
                    total_train_loss += loss
                    total_train_dice += self.dice_coef(y_true=y, y_pred=pred, thr=config.threshold)

                # switch off autograd
                with torch.no_grad():
                    # set the model in evaluation mode
                    model.eval()
                    # loop over the validation set
                    for x, y in test_loader:
                        # send the input to the device
                        (x, y) = (
                            x.to(config.device),
                            y.to(config.device, dtype=torch.float),
                        )
                        # make the predictions and calculate the
                        # validation loss
                        pred = model(x)
                        # pred_loss = torch.sigmoid(pred)
                        total_test_loss += loss_func(pred, y)
                        total_test_dice += self.dice_coef(y_true=y, y_pred=pred, thr=config.threshold)
                        for t in EVAL_THRESHOLDS:
                            total_test_dice_per_thr[t] += self.dice_coef(y_true=y, y_pred=pred, thr=t)
                # calculate the average training and validation loss
                avg_train_loss = total_train_loss / len(train_loader)
                avg_test_loss = total_test_loss / len(test_loader)
                avg_train_dice = total_train_dice / len(train_loader)
                avg_test_dice = total_test_dice / len(test_loader)
                # update our training history
                self.history["epoch"].append(e + 1)
                self.history["train_loss"].append(
                    avg_train_loss.cpu().detach().numpy()
                )
                self.history["test_loss"].append(
                    avg_test_loss.cpu().detach().numpy()
                )
                self.history["train_dice"].append(
                    avg_train_dice.cpu().detach().numpy()
                )
                self.history["test_dice"].append(
                    avg_test_dice.cpu().detach().numpy()
                )
                mlflow.log_metrics(
                    metrics={
                        "epoch": e + 1,
                        "train_loss": float(
                            avg_train_loss.cpu().detach().numpy()
                        ),
                        "test_loss": float(
                            avg_test_loss.cpu().detach().numpy()
                        ),
                        "train_dice": float(avg_train_dice.cpu().detach().numpy()),
                        "test_dice": float(avg_test_dice.cpu().detach().numpy()),
                    },
                    step=e + 1,
                )
                for t in EVAL_THRESHOLDS:
                    avg_thr = total_test_dice_per_thr[t] / len(test_loader)
                    mlflow.log_metric(
                        f"test_dice_thr{t}",
                        float(avg_thr.cpu().detach().numpy()),
                        step=e + 1,
                    )
                # print the model training and validation information
                logging.debug(
                    "[INFO] EPOCH: {}/{}".format(e + 1, config.num_epochs)
                )
                logging.debug(
                    f"Train loss: {avg_train_loss:.6f}, "
                    f"Test loss: {avg_test_loss:.4f}, "
                    f"Train dice: {avg_train_dice:.6f}, "
                    f"Test dice: {avg_test_dice:.4f}"
                )

        return model

    def save_model(self, config, model):
        try:
            model_path = os.path.join(self.model_path, config.mdl_name)
            torch.save(model, model_path)
        except Exception as e:
            logging.critical(
                f"The model could not be saved with the error:\n{e}"
            )
            raise SystemError(
                f"The model could not be saved with the error:\n{e}"
            )
        else:
            logging.info(f"Model saved succesfully at the path '{model_path}'")

    def save_metrics(self):
        csv_filename = os.path.join(self.model_path, "metrics.csv")
        with open(csv_filename, mode="w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "test_loss",
                    "train_dice",
                    "test_dice",
                ],
            )
            writer.writeheader()
            for i in range(len(self.history["epoch"])):
                writer.writerow(
                    {
                        "epoch": self.history["epoch"][i],
                        "train_loss": self.history["train_loss"][i],
                        "test_loss": self.history["test_loss"][i],
                        "train_dice": self.history["train_dice"][i],
                        "test_dice": self.history["test_dice"][i],
                    }
                )

    def train(self):
        config = self.config
        (
            train_images,
            test_images,
            train_masks,
            test_masks,
        ) = self.split_dataset(config=config.dataset)
        trasnformations = self.transform_dataset(config=config.input_image)
        (
            train_loader,
            test_loader,
        ) = self.setup_dataset(
            config=config.params,
            train_images=train_images,
            train_masks=train_masks,
            test_images=test_images,
            test_masks=test_masks,
            transformations=trasnformations,
        )
        unet = self.init_unet(
            config=config.params, out_size=config.input_image
        )
        opt, loss = self.init_optmizer_and_loss(
            unet=unet, config=config.params
        )
        unet = self.train_unet(
            config=config.params,
            opt=opt,
            model=unet,
            loss_func=loss,
            train_loader=train_loader,
            test_loader=test_loader,
            params=config,
        )
        self.save_model(config=config.outputs, model=unet)
        self.save_metrics()


if __name__ == "__main__":
    setup_logger(
        logger_name="FINEP-Classifier",
        service_name="unet-classifier",
        filename="logging.log",
        level="debug",
    )
    unet = TrainUnet(config="settings.json")

    unet.train()
