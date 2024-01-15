import cv2
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import tensorflow as tf
import torch
from PIL import Image
from tensorflow.keras.models import load_model

#sys.path.append('/home/enacom/')
# from classifier import config
#model_path = '/home/enacom/Axes_classifier/model/fast_sufer_conformed_model.h5'
#classifier_model = tf.keras.models.load_model(model_path)

# Function to predict a single slice

#def Single_Slice_Prediction(slice_data, model):
    # Assuming your model is already loaded, you can make predictions
 #   pred_value = model.predict(np.expand_dims(slice_data, axis=0))
  #  predicted_class = np.argmax(pred_value, axis=1)[0]
   # return predicted_class

# Function to classify a vector

#def classify_vector(slice_data_list, model, start, end, axis):
    # Create a list to store slice predictions within the specified range (start-end)
 #   predictions = []

    # Loop through slices in the specified range
  #  if axis == 'x':
   #     for i in range(start, end):
    #        slice_data = slice_data_list[i, :, :]
    #elif axis == 'y':
     #   for i in range(start, end):
      #      slice_data = slice_data_list[:, i, :]
    #elif axis == 'z':
     #   for i in range(start, end):
      #      slice_data = slice_data_list[:, :, i]

    #predicted_class = Single_Slice_Prediction(slice_data, model)
    #return predicted_class

def generate_and_predict(model, slice_data):
    # Set the model to evaluation mode and disable gradient tracking
    model.eval()
    with torch.no_grad():
        try:
            # Convert the grayscale slice to RGB format
            slice_data = np.uint8(255*(slice_data / np.max(slice_data)))

            image = cv2.cvtColor(slice_data, cv2.COLOR_GRAY2RGB)
            # plt.subplot(1, 2, 1)
            #plt.imshow(image, cmap='gray')
            #plt.title('Original Slice')


            # Continue with your image processing and prediction as before
            image = image.astype("float32") / 255
            image = cv2.resize(image, (128, 128))
#             image_filename = os.path.join(output_folder, f"slice_{i}.png")
#             cv2.imwrite(image_filename, image)
            image = np.transpose(image, (2, 0, 1))
            image = np.expand_dims(image, 0)
            image = torch.from_numpy(image).to('cpu')

            # Make the prediction, apply sigmoid, and convert to a NumPy array
            pred_mask = model(image).squeeze()
            pred_mask = torch.sigmoid(pred_mask)
            pred_mask = pred_mask.cpu().numpy()

            # Threshold the prediction
            pred_mask = (pred_mask > 0.4)
            pred_mask = pred_mask.astype(np.uint8)
            pred_mask = cv2.resize(pred_mask, (256, 256))
            

            # Plot the predicted mask
#             plt.subplot(1, 2, 2)
#             plt.imshow(pred_mask, cmap='gray')
#             plt.title('Predicted Mask')

#             plt.show()  # Display the plots
            # Now, 'pred_mask' contains the predicted mask for the slice
            return pred_mask

        except Exception as e:
            print(f"Error processing image: {e}")
            
# Load the NIfTI file
nifti_img = nib.load('/home/enacom/Downloads/Conformed_images_256_ocular_masks (2)/Conformed_images_256_ocular_masks/sub-OAS30007/sub-OAS30007_ses-d0061_run-01_T1w.nii.gz')

# Extract 3D data
nifti_data = nifti_img.get_fdata()

# Perform classification for each axis (X, Y, Z)
#x_classification = classify_vector(nifti_data, classifier_model, 128, 139, 'x')
#y_classification = classify_vector(nifti_data, classifier_model, 128, 139, 'y')
#z_classification = classify_vector(nifti_data, classifier_model, 128, 139, 'z')

#print(x_classification)
#print(y_classification)
#print(z_classification)
# Check for various combinations of classifications and swap axes as needed
# if (x_classification, y_classification, z_classification) == (1, 0, 2):
#      nifti_data = np.transpose(nifti_data, (2, 0, 1))

#sagittal_segmentation_model_path = "/home/enacom/Downloads/unet_run_epochs_30_coronal_64_0.001.pth"
#sagittal_segmentation_model = torch.load(sagittal_segmentation_model_path, map_location=torch.device('cpu'))
#axial_segmentation_model_path = "/home/enacom/Downloads/unet_run_epochs_25_axial_64_0.001.pth"
#axial_segmentation_model = torch.load(axial_segmentation_model_path, map_location=torch.device('cpu'))
coronal_segmentation_model_path = "/home/enacom/output_eyeclassifier_0501/output68/unet_train.pth"
coronal_segmentation_model = torch.load(coronal_segmentation_model_path, map_location=torch.device('cpu'))
                                         

image_shape = nifti_data.shape

# # Loop through all slices
# for i in range(image_shape[2]):
#     # Sagittal Model
#     sagittal_slice = nifti_data[i, :, :]
#     sagittal_slice_mask = generate_and_predict(sagittal_segmentation_model, sagittal_slice)  # Use sagittal_segmentation_model

# #     # Create a figure and axes for plotting
# #     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

# #     # Plot the original slice
# #     ax1.imshow(sagittal_slice, cmap='gray')
# #     ax1.set_title(f"Original Slice - {i}")

# #     # Plot the segmentation mask
# #     ax2.imshow(sagittal_slice_mask, cmap='viridis')  # Assuming sagittal_slice_mask is (1, 256, 256)
# #     ax2.set_title(f"Segmentation Mask - {i}")

# #     plt.show()
# for i in range(image_shape[2]):
#     # Coronal Model
#     coronal_slice = nifti_data[:, i, :]
#     coronal_slice_mask = generate_and_predict(coronal_segmentation_model, coronal_slice)  # Use coronal_segmentation_model
#     result_nifti_data[:, i, :] = coronal_slice_mask[0, :, :]  # Assuming coronal_slice_mask is (1, 256, 256)
    
# #     # Create a figure and axes for plotting
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

#     # Plot the original slice
#     ax1.imshow(coronal_slice, cmap='gray')
#     ax1.set_title(f"Original Slice - {i}")

#     # Plot the segmentation mask
#     ax2.imshow(coronal_slice_mask, cmap='viridis')  # Assuming sagittal_slice_mask is (1, 256, 256)
#     ax2.set_title(f"Segmentation Mask - {i}")

# for i in range(93, 118):
# #     # Axial Model
#     axial_slice = nifti_data[:, :, i]
#     axial_slice_mask = generate_and_predict(axial_segmentation_model, axial_slice)  # Use axial_segmentation_model]
# #     result_nifti_data[:, :, i] = axial_slice_mask[0, :, :]  # Assuming axial_slice_mask is (1, 256, 256)
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

#     # Plot the original slice
#     ax1.imshow(axial_slice, cmap='gray')
#     ax1.set_title(f"Original Slice - {i}")

#     # Plot the segmentation mask
#     ax2.imshow(axial_slice_mask, cmap='viridis')  # Assuming sagittal_slice_mask is (1, 256, 256)
#     ax2.set_title(f"Segmentation Mask - {i}")


# Create an empty 3D volume to store the segmented data
result_nifti_data = np.zeros_like(nifti_data)

# Loop through all slices and insert the segmented masks into the appropriate positions
#for i in range(image_shape[2]):
#     sagittal_slice = nifti_data[i, :, :]
#     sagittal_slice_mask = generate_and_predict(sagittal_segmentation_model, sagittal_slice)
#     result_nifti_data[i, :, :] = sagittal_slice_mask

for i in range(image_shape[1]):
    coronal_slice = nifti_data[:, :, i]
    
    # plt.imshow(coronal_slice, cmap='gray')
    # plt.title(f'Slice {i}')
    # plt.show()

    coronal_slice_mask = generate_and_predict(coronal_segmentation_model, coronal_slice)
    result_nifti_data[:, :, i] = coronal_slice_mask


# for i in range(image_shape[0]):
#     axial_slice = nifti_data[:, :, i]
#     axial_slice_mask = generate_and_predict(axial_segmentation_model, axial_slice)
#     result_nifti_data[:, :, i] = axial_slice_mask

threshold = 0.5

# Binarize the result_nifti_data
binary_result_nifti_data = (result_nifti_data > threshold).astype(np.uint8)  # You can adjust the data type (uint8) as needed

# Create a NIfTI image with the binary segmented data
result_nifti_data = nib.Nifti1Image(binary_result_nifti_data, nifti_img.affine)

# Save the binary NIfTI image to a file
binary_result_nifti_filename = '/home/enacom/output_eyeclassifier_0501/output68/ocular_mask_0.4_OAS3007_d0061.nii.gz'
nib.save(result_nifti_data, binary_result_nifti_filename)
