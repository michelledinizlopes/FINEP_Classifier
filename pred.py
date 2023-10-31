import cv2
import numpy as np
import torch


# Define the make_prediction function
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
            pred_mask = (pred_mask > 0.01) * 255
            pred_mask = pred_mask.astype(np.uint8)
            pred_mask = cv2.resize(pred_mask, (256, 256))
            cv2.imwrite(output_path, pred_mask)
            print(f"Prediction saved to {output_path}")
        except Exception as e:
            print(f"Error processing image: {e}")


# Load the pre-trained model
model_path = "/home/andre/gitworkspace/ENACOM/FINEP/FINEP-Classifier/outputs/mri/model/unet_train.pth"  # Replace with the path to your model.pth file
model = torch.load(
    model_path, map_location="cpu"
)  # Change 'cpu' to 'cuda' if using GPU

# Define the input and output image paths
# input_image_path = "/home/andre/Downloads/fe9adb627a6f45747c5a8223b671774791ededf9364f6544be487c540107fa4f/images/fe9adb627a6f45747c5a8223b671774791ededf9364f6544be487c540107fa4f.png"
input_image_path = "/home/andre/Downloads/OAS30257/coronal/sub-OAS30257_ses-d0610_run-01_T1w.nii_slice_209.jpg"
output_image_path = "outputs/mri/model/07.png"

# Make a prediction
make_prediction(model, input_image_path, output_image_path)
