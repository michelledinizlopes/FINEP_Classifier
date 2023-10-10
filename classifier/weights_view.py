import os

import torch

from unet_pytorch import config


model = torch.load(os.path.join(config.BASE_OUTPUT, "unet_tgs_salt.pth"))

print(model)

