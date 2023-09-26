import csv
import os
import time

import torch
from torch.nn import BCEWithLogitsLoss
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from classifier import config
from classifier.dataset import SegmentationDataset
from classifier.dataset_setup import build_dataset, join_jpg_files
from classifier.model import UNet

file_pairs = join_jpg_files(root_dir=config.DATASET_PATH, cut="sagittal")
trainImages, testImages, trainMasks, testMasks = build_dataset(
    file_pairs=file_pairs,
    test_split=config.TEST_SPLIT,
)


print("[INFO] saving testing image paths...")
f = open(config.TEST_PATHS, "w")
f.write("\n".join(testImages))
f.close()

# define transformations
transforms = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize(
            (config.INPUT_IMAGE_HEIGHT, config.INPUT_IMAGE_WIDTH)
        ),
        transforms.ToTensor(),
    ]
)
# create the train and test datasets
trainDS = SegmentationDataset(
    imagePaths=trainImages, maskPaths=trainMasks, transforms=transforms
)
testDS = SegmentationDataset(
    imagePaths=testImages, maskPaths=testMasks, transforms=transforms
)
print(f"[INFO] found {len(trainDS)} examples in the training set...")
print(f"[INFO] found {len(testDS)} examples in the test set...")
# create the training and test data loaders
trainLoader = DataLoader(
    trainDS,
    shuffle=True,
    batch_size=config.BATCH_SIZE,
    pin_memory=config.PIN_MEMORY,
    num_workers=os.cpu_count(),
)
testLoader = DataLoader(
    testDS,
    shuffle=False,
    batch_size=config.BATCH_SIZE,
    pin_memory=config.PIN_MEMORY,
    num_workers=os.cpu_count(),
)


# initialize our UNet model
unet = UNet().to(config.DEVICE)
# initialize loss function and optimizer
lossFunc = BCEWithLogitsLoss()
opt = Adam(unet.parameters(), lr=config.INIT_LR)
# calculate steps per epoch for training and test set
trainSteps = len(trainDS) // config.BATCH_SIZE
testSteps = len(testDS) // config.BATCH_SIZE
# initialize a dictionary to store training history
H = {"epoch": [], "train_loss": [], "test_loss": []}


# loop over epochs
print("[INFO] training the network...")
startTime = time.time()
for e in tqdm(range(config.NUM_EPOCHS)):
    # set the model in training mode
    unet.train()
    # initialize the total training and validation loss
    totalTrainLoss = 0
    totalTestLoss = 0
    # loop over the training set
    for i, (x, y) in enumerate(trainLoader):
        # send the input to the device
        (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))
        # perform a forward pass and calculate the training loss
        pred = unet(x)
        loss = lossFunc(pred, y)
        # first, zero out any previously accumulated gradients, then
        # perform backpropagation, and then update model parameters
        opt.zero_grad()
        loss.backward()
        opt.step()
        # add the loss to the total training loss so far
        totalTrainLoss += loss
    # switch off autograd
    with torch.no_grad():
        # set the model in evaluation mode
        unet.eval()
        # loop over the validation set
        for x, y in testLoader:
            # send the input to the device
            (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))
            # make the predictions and calculate the validation loss
            pred = unet(x)
            totalTestLoss += lossFunc(pred, y)
    # calculate the average training and validation loss
    avgTrainLoss = totalTrainLoss / trainSteps
    avgTestLoss = totalTestLoss / testSteps
    # update our training history
    H["epoch"].append(e + 1)
    H["train_loss"].append(avgTrainLoss.cpu().detach().numpy())
    H["test_loss"].append(avgTestLoss.cpu().detach().numpy())
    # print the model training and validation information
    print("[INFO] EPOCH: {}/{}".format(e + 1, config.NUM_EPOCHS))
    print(
        "Train loss: {:.6f}, Test loss: {:.4f}".format(
            avgTrainLoss, avgTestLoss
        )
    )
# display the total time needed to perform the training
endTime = time.time()
print(
    "[INFO] total time taken to train the model: {:.2f}s".format(
        endTime - startTime
    )
)


torch.save(unet, config.MODEL_PATH)


csv_filename = os.path.join(
    config.BASE_OUTPUT,
    f"training_history_epochs_{config.NUM_EPOCHS}_sagittal_64.csv",
)
with open(csv_filename, mode="w", newline="") as file:
    writer = csv.DictWriter(
        file, fieldnames=["epoch", "train_loss", "test_loss"]
    )
    writer.writeheader()
    for i in range(len(H["epoch"])):
        writer.writerow(
            {
                "epoch": H["epoch"][i],
                "train_loss": H["train_loss"][i],
                "test_loss": H["test_loss"][i],
            }
        )

print(f"[INFO] Training history saved to {csv_filename}")
