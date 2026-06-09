import os
import numpy as np
import nibabel as nib
import cv2
import torch
import csv
from scipy import ndimage
from skimage.measure import centroid

threshold = 0.5

def find_first_white_slice(data):

    # Iterate through slices
    for i in range(data.shape[2]):
        # Extract the slice
        slice_data = data[:, :, i]
        
        # Check if the slice has any white region (assuming white as value 1)
        if np.any(slice_data > 1):
            return i  # Returning the index of the first slice with a white region
    return None  # Return None if no slice with a white region is found

def find_last_white_slice(data):

    # Iterate through slices in reverse
    for i in range(data.shape[2] - 1, -1, -1):
        # Extract the slice
        slice_data = data[:, :, i]
        
        # Check if the slice has any value greater than 1
        if np.any(slice_data > 1):
            return i  # Returning the index of the last slice with a value greater than 1
    return None  # Return None if no slice with a value greater than 1 is found

def extract_subcortical_region(data, label_to_extract):

    # Create a mask for the desired label
    mask = (data == label_to_extract)

    # Apply the mask to extract the desired region
    extracted_region = np.zeros_like(data)
    extracted_region[mask] = data[mask]

    return extracted_region



def output_files_name(filepath: str, suffix: str = "") -> str:
    if not filepath.endswith(".nii.gz"):
        raise ValueError(
            "The passed image needs to be a Nifti image with extension .nii.gz"
        )
    # Extract directory path, file name, and extension
    directory, filename_ext = os.path.split(filepath)
    extension = ".nii.gz"
    filename, _ = filename_ext.split(extension)
 
    # Add suffixes to the file name
    if suffix:
        output = os.path.join(directory, filename + f"_{suffix}" + extension)
    else:
        output = os.path.join(directory, filename + extension)
 
    return output


def split_segmented_eyes_by_hemisphere(image_path: str) -> None:

    raw_imagem_original = nib.load(image_path)
    imagem_original = raw_imagem_original.get_fdata()
 
    # Threshold the image to ensure it's binary
    imagem_original = np.where(imagem_original > 0.5, 1, 0)
 
    # Label connected components
    labeled_image, num_labels = ndimage.label(imagem_original)
 
    # Assuming left and right eyes are the two largest connected components
    # Find the sizes of the connected components
    sizes = ndimage.sum(imagem_original, labeled_image, range(num_labels + 1))

    index_and_volumes = {i: value for i, value in enumerate(sizes)}

    indices = []

    for index, value in index_and_volumes.items():

        if value > 2000 and value < 10000:
            
            indices.append(index)

 
    # Get the two largest labels
    eye_label_1, eye_label_2 = indices[:2]
 
    # Create masks for left and right eyes
    eye_mask = np.where(labeled_image == eye_label_1, 1, 0).astype(np.uint8)

    centroid_mask = centroid(eye_mask)

    if centroid_mask[1] < 128:

        left_eye_mask = eye_mask
        right_eye_mask = np.where(labeled_image == eye_label_2, 1, 0).astype(np.uint8)

    else:

        right_eye_mask = eye_mask
        left_eye_mask = np.where(labeled_image == eye_label_2, 1, 0).astype(np.uint8)

    eye_mask_filtered = left_eye_mask + right_eye_mask

 
    # Create NIfTI images for left and right eyes
    left_eye_nifti = nib.Nifti1Image(left_eye_mask, affine=raw_imagem_original.affine)
    right_eye_nifti = nib.Nifti1Image(right_eye_mask, affine=raw_imagem_original.affine)
    eye_mask_filtered_nifti = nib.Nifti1Image(eye_mask_filtered, affine=raw_imagem_original.affine)
 
    # Save the NIfTI images to separate files
    nib.save(left_eye_nifti, output_files_name(filepath=image_path, suffix="lh"))
    nib.save(right_eye_nifti, output_files_name(filepath=image_path, suffix="rh"))
    nib.save(eye_mask_filtered_nifti, output_files_name(filepath=image_path))

    return right_eye_mask, left_eye_mask, eye_mask_filtered

# Define your functions
def calculate_white_volume(data):  
    white_volume = np.sum(data)
    return white_volume

def generate_and_predict(model, slice_data, threshold):
    model.eval()
    with torch.no_grad():
        try:
            slice_data = np.uint8(255*(slice_data / np.max(slice_data)))
            image = cv2.cvtColor(slice_data, cv2.COLOR_GRAY2RGB)
            image = image.astype("float32") / 255
            image = cv2.resize(image, (256, 256))
            image = np.transpose(image, (2, 0, 1))
            image = np.expand_dims(image, 0)
            image = torch.from_numpy(image).to('cpu')

            pred_mask = model(image).squeeze()
            pred_mask = torch.sigmoid(pred_mask)
            pred_mask = pred_mask.cpu().numpy()

            pred_mask = (pred_mask > threshold)
            pred_mask = pred_mask.astype(np.uint8)
            pred_mask = cv2.resize(pred_mask, (256, 256))

            return pred_mask

        except Exception as e:
            print(f"Error processing image: {e}")



def generate_directory_path(subject, session, run):
    if run and run != 'None':
        return f"sub-{subject}/{run}/fs_d{session}/mri"
    else:
        return f"sub-{subject}/fs_d{session}/mri"


main_folder = '/home/michelle/FINEP/OUTPUTS/FINEPrep_OASIS/OASIS3'

csv_file_ = '/home/michelle/FINEP/CLASSIFIERS/FINEP-Classifier/non_common_elements.csv'

# List to store results
results = []
file_paths = []
eye_coronal_segmentation_model_path = "/home/michelle/FINEP/OUTPUTS/mlflow_output_orig_nu_classifier_256x256/outputs108/model/unet_train.pth"
eye_coronal_segmentation_model = torch.load(eye_coronal_segmentation_model_path, map_location=torch.device('cpu'))

right_choroid_segmentation_model_path = "/home/michelle/FINEP/OUTPUTS/mlflow_output_right_choroid_fissure_256x256/outputs6/model/unet_train.pth"
right_coronal_segmentation_model = torch.load(right_choroid_segmentation_model_path, map_location=torch.device('cpu'))

left_choroid_segmentation_model_path = "/home/michelle/FINEP/OUTPUTS/left_choroid_256x256/outputs86/model/unet_train.pth"
left_coronal_segmentation_model = torch.load(left_choroid_segmentation_model_path, map_location=torch.device('cpu'))





# Open the CSV file
with open(csv_file_, 'r') as file:
    reader = csv.DictReader(file)
    
    for row in reader:
        try:

            subject = row['Subject']
            print(subject)
            session = int(row['Session'])  # Convert session to integer
            print(session)
            if session > 0 and session < 100:
                session = "00" + f"{session}"

            elif session == 0: 
                session = "000" + f"{session}"

            elif session > 100 and session < 1000:
                session = "0" + f"{session}"
            else:
                session = str(session)  # Convert session back to string

            run = row['Run']
            print(run)
            
            directory_path = os.path.join(main_folder, generate_directory_path(subject, session, run))

            atlas_path = os.path.join(directory_path, "aparc.DKTatlas+aseg.deep.mgz")


            atlas_img = nib.load(atlas_path)
            atlas_data = atlas_img.get_fdata()

            third_ventricle = extract_subcortical_region(data = atlas_data, label_to_extract=14)

            first_slice = find_first_white_slice(third_ventricle)
            last_slice =  find_last_white_slice(third_ventricle)

            nifti_path = os.path.join(directory_path, 'orig_nu.mgz')

                        
            nifti_img = nib.load(nifti_path)
            nifti_data = nifti_img.get_fdata()

                    
            result_nifti_eye = np.zeros_like(nifti_data)

                        # Process slices
            for i in range(nifti_data.shape[2]):
                coronal_slice = nifti_data[:, :, i]
                coronal_slice_mask_eye = generate_and_predict(eye_coronal_segmentation_model, coronal_slice, threshold = 0.6)
                result_nifti_eye[:, :, i] = coronal_slice_mask_eye

            

            binary_result_nifti_data = (result_nifti_eye > threshold).astype(np.uint8)

            binary_result_nifti_img = nib.Nifti1Image(binary_result_nifti_data, affine = nifti_img.affine)

            mask_path = os.path.join(directory_path, "eye_mask.nii.gz")

            nib.save(binary_result_nifti_img, mask_path)


            right_eye_mask, left_eye_mask, filtered_eye_mask = split_segmented_eyes_by_hemisphere(mask_path)

            volume_eye_right = calculate_white_volume(right_eye_mask)

            volume_eye_left = calculate_white_volume(left_eye_mask)

            volume_eye_both = calculate_white_volume(filtered_eye_mask)

            result_nifti_right_choroid = np.zeros_like(nifti_data)
            result_nifti_left_choroid = np.zeros_like(nifti_data)

            for i in range(first_slice + 1, last_slice + 1):

                coronal_slice = nifti_data[:, :, i]

                right_choroid_slice = generate_and_predict(right_coronal_segmentation_model, coronal_slice, threshold=0.5)
                result_nifti_right_choroid[:, :, i] = right_choroid_slice

                left_choroid_slice = generate_and_predict(left_coronal_segmentation_model, coronal_slice, threshold=0.4)
                result_nifti_left_choroid[:, :, i] = left_choroid_slice

            binary_result_nifti_data_right_choroid = (result_nifti_right_choroid > threshold).astype(np.uint8)
            binary_result_nifti_data_left_choroid = (result_nifti_left_choroid > threshold).astype(np.uint8)

            binary_result_nifti_img_right_choroid = nib.Nifti1Image(binary_result_nifti_data_right_choroid, affine = nifti_img.affine)
            binary_result_nifti_img_left_choroid = nib.Nifti1Image(binary_result_nifti_data_left_choroid, affine = nifti_img.affine)

            mask_path_right_choroid = os.path.join(directory_path, "right_choroid.nii.gz")
            mask_path_left_choroid = os.path.join(directory_path, "left_choroid.nii.gz")

            nib.save(binary_result_nifti_img_right_choroid, mask_path_right_choroid)
            nib.save(binary_result_nifti_img_left_choroid, mask_path_left_choroid)

            volume_choroid_right = calculate_white_volume(binary_result_nifti_data_right_choroid)

            volume_choroid_left = calculate_white_volume(binary_result_nifti_data_left_choroid)

            results.append([subject, session, run, volume_eye_both, volume_eye_right, volume_eye_left, volume_choroid_right, volume_choroid_left])

        except Exception as e:
            print(e)

            
csv_file_path = '/home/michelle/FINEP/CLASSIFIERS/FINEP-Classifier/OASIS3_eye_choroid_missing_v2.csv'
with open(csv_file_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Subject', 'Session', "Run", 'Volume_eye_both', "Right_eye_volume", "Left_eye_volume", "Right_choroid_volume", "Left_choroid_volume"])
    writer.writerows(results)

print("CSV file created successfully.")
