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


def build_dataset(file_pairs: list[str]):
    images = []
    masks = []

    for image_path, mask_path in file_pairs:
        # Load and preprocess image and mask
        image = tf.keras.utils.load_img(image_path, grayscale=True, target_size=(128, 128))
        mask = tf.keras.utils.load_img(mask_path, grayscale=True, target_size=(128, 128))

        image_array = tf.keras.utils.img_to_array(image) / 255.0  # Normalize image
        mask_array = tf.keras.utils.img_to_array(mask) / 255.0    # Normalize mask

        images.append(image_array)
        masks.append(mask_array)

    X = np.array(images)
    y = np.array(masks)

    # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.0, random_state=seed,)
    X_train, X_test, y_train, y_test = X, y, [], []

    return X_train, X_test, y_train, y_test



if __name__ == "__main__":
    dataset_root = (
        "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/"
        "Splitted_classifier_completo"
    )

    joint_paths = join_jpg_files(root_dir=dataset_root, cut="axial")
    print(len(joint_paths))
