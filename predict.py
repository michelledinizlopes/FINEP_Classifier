import torch
import cv2
import os
import numpy as np
import pandas as pd
import os
#from unet_pytorch import config

 

def calculate_dice_coefficient(pred_mask, gt_mask):
    # Ensure both masks are of the same data type and shape
    pred_mask = pred_mask.astype(bool)
    gt_mask = gt_mask.astype(bool)

    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = pred_mask.sum() + gt_mask.sum()
    dice_coefficient = (2.0 * intersection) / (union)

    # Check if the dice_coefficient is NaN, and if so, set it to 1
    if np.isnan(dice_coefficient):
        dice_coefficient = 1.0

    return dice_coefficient
    
def fit_circles(input_file_path, output_dir):
    # Load the input image in grayscale
    input_image = cv2.imread(input_file_path, cv2.IMREAD_GRAYSCALE)

    # Find contours in the image
    contours, _ = cv2.findContours(input_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Create a copy of the input image to draw circles on
    output_image = input_image.copy()

    # Find the smallest enclosing circle around each white contour
    for contour in contours:
        if cv2.contourArea(contour) > 0:
            center, radius = cv2.minEnclosingCircle(contour)
            center = tuple(map(int, center))
            radius = int(radius)

            # Draw the smallest possible circle filled in white
            cv2.circle(output_image, center, radius, 255, thickness=cv2.FILLED)

    # Get the base name of the input file
    base_name = os.path.splitext(os.path.basename(input_file_path))[0]

    # Construct the output file path
    output_file_path = os.path.join(output_dir, f"{base_name}_filled.png")

    # Save the processed image in the output folder
    cv2.imwrite(output_file_path, output_image)

    # Return the path of the saved image
    return output_image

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
            image = torch.from_numpy(image).to("cpu")


            # Make the prediction, apply sigmoid, and convert to a NumPy array
            pred_mask = model(image).squeeze()
            pred_mask = torch.sigmoid(pred_mask)
            pred_mask = pred_mask.cpu().numpy()


            # Threshold the prediction and save it
            pred_mask = (pred_mask > 0.6)*255
            pred_mask = pred_mask.astype(np.uint8)
            pred_mask = cv2.resize(pred_mask, (128, 128))
            cv2.imwrite(output_path, pred_mask)

            return True

 

        except Exception as e:
            print(f"Error processing image: {e}")
            return False

 

# Base directory of the training run to evaluate.
# Matches the layout produced by TrainUnet: <outputs.path>/model
# Override with the FINEP_RUN_DIR environment variable.
RUN_DIR = os.environ.get("FINEP_RUN_DIR", "outputs/mri/model")

# Load your model from disk and move it to the current device
model_path = os.path.join(RUN_DIR, "unet_train.pth")
print("[INFO] Loading model...")
unet = torch.load(model_path, map_location=torch.device('cpu'))

 

# Specify the path to the text file containing image paths
text_file_path = os.path.join(RUN_DIR, "test_images.txt")

 

# Specify the directory where you want to save the predicted masks
output_masks_dir = os.path.join(RUN_DIR, "pred_dice")

 

# Create a DataFrame to store the results
results_df = pd.DataFrame(columns=["Image", "Dice", "Dice_2"])


 

# Read the list of image paths from the text file
with open(text_file_path, "r") as file:
    image_paths = [line.strip() for line in file]

 

# Process each image path
for image_path in image_paths:
    if "mask" not in image_path:
        # Generate the output path for the predicted mask
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_mask_path = os.path.join(output_masks_dir, f"{base_name}.png")

 

        # Find the corresponding ground truth mask path
        gt_mask_path = image_path.replace("/images/", "/masks/")

 

        # Print the images being compared for Dice coefficient
        print(f"Comparing: {gt_mask_path} with {output_mask_path}")

 

        # Make a prediction and get the Dice coefficient
        if make_prediction(unet, image_path, output_mask_path):

            dice_mask = cv2.imread(output_mask_path, cv2.IMREAD_GRAYSCALE)
            #dice_mask = dice_mask.astype(bool)
            
            dice_mask_filled = fit_circles(output_mask_path, output_masks_dir)
            #dice_mask_filled = dice_mask_filled.astype(bool)
            
            dice_mask_gt = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)
            dice_mask_gt = cv2.resize(dice_mask_gt, (128, 128))
            #dice_mask_gt = dice_mask_gt.astype(bool)
            
            dice_coefficient = calculate_dice_coefficient(dice_mask, dice_mask_gt)
            dice_coefficient_2 = calculate_dice_coefficient(dice_mask_filled, dice_mask_gt)

 

            # Append the results to the DataFrame
            results_df = pd.concat([results_df, pd.DataFrame({"Image": [image_path], "Dice": [dice_coefficient], "Dice_2":[dice_coefficient_2]})], ignore_index=True)

 

            print(f"Predicted mask saved to {output_mask_path}")
            print(f"Dice Coefficient: {dice_coefficient}")

 

# Save the results to a CSV file
results_csv_path = os.path.join(RUN_DIR, "test_images_dice.csv")
results_df.to_csv(results_csv_path, index=False)
print(f"Results saved to {results_csv_path}")
