import os
from pprint import pprint
from typing import Literal

import numpy as np
from sklearn.model_selection import train_test_split

seed = 42
np.random.seed(seed)


# def join_jpg_files(
#     root_dir: str,
#     cut=Literal["axial", "coronal", "sagittal"],
# ) -> list[str]:
#     file_pairs = []
#     # Walk through the directory tree
#     for dirpath, dirnames, filenames in os.walk(root_dir):
#         for filename in filenames:
#             if filename.endswith("_mask.png"):
#                 mask_path = os.path.join(dirpath, filename)
#                 file_path = mask_path.replace("masks", "images")
#                 file_path = file_path.replace("_mask", "")
#                 if os.path.exists(file_path):
#                     file_pairs.append((file_path, mask_path))

#     return file_pairs


def join_jpg_files(
    root_dir: str,
    cut=Literal["axial", "coronal", "sagittal"],
) -> list[str]:
    file_pairs = []
    # Walk through the directory tree
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith(".jpg") and cut in filename:
                if "/images/" in dirpath:
                    file_path = os.path.join(dirpath, filename)
                    mask_path = file_path.replace("images", "masks")
                    if os.path.exists(mask_path):
                        file_pairs.append((file_path, mask_path))

    return file_pairs


def build_dataset(file_pairs: list[str], test_split: float = 0.3):
    images = []
    masks = []

    for image_path, mask_path in file_pairs:
        # Load and preprocess image and mask

        images.append(image_path)
        masks.append(mask_path)

    X = np.array(images)
    y = np.array(masks)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_split,
        random_state=seed,
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    dataset_root = "/home/andre/Downloads/stage1_train"

    joint_paths = join_jpg_files(root_dir=dataset_root, cut="axial")
    pprint(len(joint_paths))
