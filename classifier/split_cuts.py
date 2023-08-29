import os
import re

import cv2
import nibabel as nib
import numpy as np


def save_slices(data, output_dir, oas_number, day, data_type, plane):
    if plane == "sagittal":
        slices = data.transpose(1, 2, 0)
    elif plane == "coronal":
        slices = data.transpose(0, 2, 1)
    elif plane == "axial":
        slices = data

    os.makedirs(os.path.join(output_dir, oas_number, day, data_type, plane), exist_ok=True)

    for i in range(slices.shape[2]):
        slice_image = slices[:, :, i]
        slice_image = ((slice_image - np.min(slice_image)) / (np.max(slice_image) - np.min(slice_image)) * 255).astype(np.uint8)
        slice_filename = f"{oas_number}_{day}_slice_{i:03d}_cut_{plane}.jpg"
        cv2.imwrite(os.path.join(output_dir, oas_number, day, data_type, plane, slice_filename), slice_image)


def main(input_dir: str, output_dir: str) -> None:

    file_pairs = []

    for root, _, files in os.walk(input_dir):
        for subfolder in [folder for folder in os.listdir(root) if os.path.isdir(os.path.join(root, folder))]:
            subfolder_path = os.path.join(root, subfolder)

            for dirpath, dirnames, filenames in os.walk(subfolder_path):
                for filename in filenames:
                    if filename.endswith('.nii.gz'):
                        file_path = os.path.join(dirpath, filename)
                        mask_filename = "ocular_mask_" + filename
                        mask_path = os.path.join(dirpath, "masks", mask_filename)
                        if os.path.exists(mask_path):
                            file_pairs.append((file_path, mask_path))

    for image_path, mask_path in file_pairs:
        # Process the image
        img = nib.load(image_path)
        data = img.get_fdata()
        oas_number = re.search(r'sub-([A-Za-z0-9]+)', image_path).group(1)
        day_match = re.search(r'_ses(s{0,2})-([A-Za-z0-9]+)_', image_path)
        day = day_match.group(2) if day_match else "unknown"
        data_type = "images"
        save_slices(data, output_dir, oas_number, day, data_type, "sagittal")
        save_slices(data, output_dir, oas_number, day, data_type, "coronal")
        save_slices(data, output_dir, oas_number, day, data_type, "axial")

        mask_img = nib.load(mask_path)
        mask_data = mask_img.get_fdata()
        oas_number = re.search(r'sub-([A-Za-z0-9]+)', mask_path).group(1)
        day_match = re.search(r'_ses(s{0,2})-([A-Za-z0-9]+)_', mask_path)
        day = day_match.group(2) if day_match else "unknown"
        data_type = "masks"
        save_slices(mask_data, output_dir, oas_number, day, data_type, "sagittal")
        save_slices(mask_data, output_dir, oas_number, day, data_type, "coronal")
        save_slices(mask_data, output_dir, oas_number, day, data_type, "axial")


if __name__ == "__main__":
    input_dir = "/home/andre/gitworkspace/ENACOM/FINEP/OUTPUTS/conformed_256"
    output_dir = "/home/andre/gitworkspace/ENACOM/FINEP/OUTPUTS/spitted_conformed_256"

    main(input_dir=input_dir, output_dir=output_dir)
