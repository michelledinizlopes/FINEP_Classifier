import torch
import cv2
import os
import numpy as np
from unet_pytorch import config

def make_prediction(model, image_path, output_path):
    # Set the model to evaluation mode and disable gradient tracking
    model.eval()
    with torch.no_grad():
        try:
            # Load the image, preprocess it, and convert it to a PyTorch tensor
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = image.astype("float32") / 255.0
            image = cv2.resize(image, (128, 128))
            image = np.transpose(image, (2, 0, 1))
            image = np.expand_dims(image, 0)
            image = torch.from_numpy(image).to(config.DEVICE)


            # Make the prediction, apply sigmoid, and convert to a NumPy array
            pred_mask = model(image).squeeze()
            pred_mask = torch.sigmoid(pred_mask)
            pred_mask = pred_mask.cpu().numpy()

            # Threshold the prediction and save it
            pred_mask = (pred_mask > config.THRESHOLD) * 255
            pred_mask = pred_mask.astype(np.uint8)
            pred_mask = cv2.resize(pred_mask, (256, 256))
            cv2.imwrite(output_path, pred_mask)
        except Exception as e:
            print(f"Error processing image: {e}")
            
#model_path = "/home/michelle/FINEP/OUTPUTS/torch_output/64_features/sagittal/unet_run_epochs_10_sagittal_64.pth"
model_path = config.MODEL_PATH

# Load your model from disk and move it to the current device
print("[INFO] Loading model...")
unet = torch.load(model_path).to(config.DEVICE)

# Specify the directory containing input images
input_images_dir = "/home/michelle/FINEP/DATASETS/Images_teste/OAS30318/sagittal/originais"

# Specify the directory where you want to save the predicted masks
output_masks_dir = "/home/michelle/FINEP/OUTPUTS/torch_output/pred_10epochs_sagittal"

# List all files in the input_images_dir directory recursively
for root, dirs, files in os.walk(input_images_dir):
    for file in files:
        if "mask" not in root:
            # Generate the output path for the predicted mask
            input_image_path = os.path.join(root, file)
            base_name = os.path.splitext(file)[0]
            output_mask_path = os.path.join(output_masks_dir, f"{base_name}.png")

            # Make a prediction and save the result
            make_prediction(unet, input_image_path, output_mask_path)

            print(f"Predicted mask saved to {output_mask_path}")

