import os
import random
from typing import Literal

import nibabel as nib
import numpy as np
import tensorflow as tf
from scipy.ndimage import zoom
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# import tensorflow as tf 
# import matplotlib.pyplot as plt
# from skimage.io import imread, imshow
# from skimage.transform import resize


seed = 42
np.random.seed = seed


def join_files(root_dir: str) -> list[str]:
    file_pairs = []
    # Walk through the directory tree
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith('.nii.gz'):
                file_path = os.path.join(dirpath, filename)
                mask_filename = "ocular_mask_" + filename
                mask_path = os.path.join(dirpath, "masks", mask_filename)
                if os.path.exists(mask_path):
                    file_pairs.append((file_path, mask_path))

    return file_pairs


def convert_array_to_0_to_255(src: np.ndarray):
    min_intensity = src.min()
    max_intensity = src.max()

    normalized_src = ((src - min_intensity) / (max_intensity - min_intensity)) * 255
    normalized_src = normalized_src.astype(np.uint8)
    return normalized_src


def resize_img(src: np.ndarray, shape: tuple = (128, 128, 128)):
    resized_data = zoom(src, shape / np.array(src.shape), order=1)
    return resized_data


def load_dataset(file_pairs: list, shape: tuple = (128, 128, 128)):

    X = np.zeros((len(file_pairs), *shape), dtype=np.uint8)
    y = np.zeros((len(file_pairs), *shape), dtype=np.bool_)

    for n, files in tqdm(enumerate(file_pairs), total=len(file_pairs)):
        img_path = files[0]
        mask_path = files[1]

        img_data = resize_img(
            convert_array_to_0_to_255(nib.load(img_path).get_fdata()),
            shape=shape,
        )
        mask_data = resize_img(nib.load(mask_path).get_fdata(), shape=shape)
        

        X[n] = img_data
        y[n] = mask_data

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.3, random_state=seed)
    
    # print(X[0].max(), y[0].max())
    print('Done!')

    return X_train, X_test, y_train, y_test


def join_jpg_files(root_dir: str, cut=Literal["axial", "coronal", "sagittal"]) -> list[str]:
    file_pairs = []
    # Walk through the directory tree
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith('.jpg') and cut in filename:
                file_path = os.path.join(dirpath, filename)
                mask_path = file_path.replace("images", "masks")
                if os.path.exists(mask_path):
                    file_pairs.append((file_path, mask_path))

    return file_pairs


root_dir = "path_to_root_directory"  # Replace with the actual path
images_dir = "images/axial"
masks_dir = "masks/axial"


def build_dataset(file_pairs: list[str]):
    images = []
    masks = []

    for image_path, mask_path in file_pairs:
        # Load and preprocess image and mask
        image = tf.keras.utils.load_img(image_path, grayscale=True, target_size=(256, 256))
        mask = tf.keras.utils.load_img(mask_path, grayscale=True, target_size=(256, 256))

        image_array = tf.keras.utils.img_to_array(image) / 255.0  # Normalize image
        mask_array = tf.keras.utils.img_to_array(mask) / 255.0    # Normalize mask

        images.append(image_array)
        masks.append(mask_array)

    X = np.array(images)
    y = np.array(masks)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.3, random_state=seed)

    return X_train, X_test, y_train, y_test

    print("Shape of images array:", images.shape)
    print("Shape of masks array:", masks.shape)



if __name__ == "__main__":
    dataset_root = '/home/andre/gitworkspace/ENACOM/FINEP/OUTPUTS/spitted_conformed_256'

    joint_paths = join_jpg_files(root_dir=dataset_root, cut="axial")
    print(joint_paths)
