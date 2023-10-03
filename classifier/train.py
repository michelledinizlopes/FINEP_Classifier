import csv
import logging
import os
import time
from typing import Literal, Optional, Union

import torch
from torch.nn import BCEWithLogitsLoss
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
        setup_logger(filename="logging.log")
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

        self.set_dataset(config=self.config.dataset)

    def split_dataset(self, config):
        config = self.config
        file_pairs = join_jpg_files(root_dir=config.path, cut=config.slices)
        train_images, test_images, train_masks, test_masks = build_dataset(
            file_pairs=file_pairs,
            test_split=config.test_split,
        )

        #     print("[INFO] saving testing image paths...")
        #     f = open(config.TEST_PATHS, "w")
        #     f.write("\n".join(testImages))
        #     f.close()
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
        trainDS = SegmentationDataset(
            imagePaths=train_images,
            maskPaths=train_masks,
            transforms=transformations,
        )
        testDS = SegmentationDataset(
            imagePaths=test_images,
            maskPaths=test_masks,
            transforms=transformations,
        )
        logging.info(f"Found {len(trainDS)} examples in the training set...")
        logging.info(f"Found {len(testDS)} examples in the test set...")
        # create the training and test data loaders
        train_loader = DataLoader(
            trainDS,
            shuffle=True,
            batch_size=config.batch_size,
            pin_memory=config.pin_memory,
            num_workers=os.cpu_count(),
        )
        test_loader = DataLoader(
            testDS,
            shuffle=False,
            batch_size=config.batch_size,
            pin_memory=config.pin_memory,
            num_workers=os.cpu_count(),
        )

        return train_loader, test_loader

    # def initialize_unet(self):
    #     # initialize our UNet model
    #     unet = UNet().to(config.DEVICE)
    #     # initialize loss function and optimizer
    #     lossFunc = BCEWithLogitsLoss()
    #     opt = Adam(unet.parameters(), lr=config.INIT_LR)
    #     # calculate steps per epoch for training and test set
    #     trainSteps = len(trainDS) // config.BATCH_SIZE
    #     testSteps = len(testDS) // config.BATCH_SIZE
    #     # initialize a dictionary to store training history
    #     H = {"epoch": [], "train_loss": [], "test_loss": []}

    # def train(self):
    #     print("[INFO] training the network...")
    #     startTime = time.time()
    #     for e in tqdm(range(config.NUM_EPOCHS)):
    #         # set the model in training mode
    #         unet.train()
    #         # initialize the total training and validation loss
    #         totalTrainLoss = 0
    #         totalTestLoss = 0
    #         # loop over the training set
    #         for i, (x, y) in enumerate(trainLoader):
    #             # send the input to the device
    #             (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))
    #             # perform a forward pass and calculate the training loss
    #             pred = unet(x)
    #             loss = lossFunc(pred, y)
    #             # first, zero out any previously accumulated gradients, then
    #             # perform backpropagation, and then update model parameters
    #             opt.zero_grad()
    #             loss.backward()
    #             opt.step()
    #             # add the loss to the total training loss so far
    #             totalTrainLoss += loss
    #         # switch off autograd
    #         with torch.no_grad():
    #             # set the model in evaluation mode
    #             unet.eval()
    #             # loop over the validation set
    #             for x, y in testLoader:
    #                 # send the input to the device
    #                 (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))
    #                 # make the predictions and calculate the validation loss
    #                 pred = unet(x)
    #                 totalTestLoss += lossFunc(pred, y)
    #         # calculate the average training and validation loss
    #         avgTrainLoss = totalTrainLoss / trainSteps
    #         avgTestLoss = totalTestLoss / testSteps
    #         # update our training history
    #         H["epoch"].append(e + 1)
    #         H["train_loss"].append(avgTrainLoss.cpu().detach().numpy())
    #         H["test_loss"].append(avgTestLoss.cpu().detach().numpy())
    #         # print the model training and validation information
    #         print("[INFO] EPOCH: {}/{}".format(e + 1, config.NUM_EPOCHS))
    #         print(
    #             "Train loss: {:.6f}, Test loss: {:.4f}".format(
    #                 avgTrainLoss, avgTestLoss
    #             )
    #         )


if __name__ == "__main__":
    unet = TrainUnet(config="settings.json")
