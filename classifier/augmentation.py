import os

import albumentations as A
import cv2
import tensorflow as tf

from classifier.dataset_setup import join_jpg_files


def augment_dataset(file_pairs: list[str], img_output: str, mask_output: str):
    transform = A.Compose(
        [
            A.RandomCrop(width=128, height=128),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
        ]
    )

    for image_path, mask_path in file_pairs:
        # Load and preprocess image and mask
        file_name = os.path.basename(image_path)
        mask_name = os.path.basename(mask_path)

        image = tf.keras.utils.load_img(
            image_path, grayscale=True, target_size=(128, 128)
        )
        mask = tf.keras.utils.load_img(
            mask_path, grayscale=True, target_size=(128, 128)
        )

        image_array = tf.keras.utils.img_to_array(image)
        mask_array = tf.keras.utils.img_to_array(mask)

        transformed = transform(image=image_array, mask=mask_array)
        transformed_image = transformed["image"]
        transformed_mask = transformed["mask"]

        cv2.imwrite(
            filename=os.path.join(img_output, f"aug_{file_name}"),
            img=transformed_image,
        )

        cv2.imwrite(
            filename=os.path.join(mask_output, f"aug_{mask_name}"),
            img=transformed_mask,
        )


if __name__ == "__main__":
    file_pairs = join_jpg_files(
        root_dir=("/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/aug_test"),
        cut="axial",
    )

    augment_dataset(
        file_pairs=file_pairs,
        img_output=(
            "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS"
            "/aug_test/outputs/img"
        ),
        mask_output=(
            "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS"
            "/aug_test/outputs/mask"
        ),
    )
