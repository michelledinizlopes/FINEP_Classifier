import os

import numpy as np
import tensorflow as tf


def read_images(path: str) -> list:
    images = []
    for basedir, folders, files in os.walk(path):
        for img in files:
            if ".jpg" in img:
                images.append(os.path.join(basedir, img))
    return images


def predict(
    model,
    filepath: str,
    outputpath: str,
    save_name: str = "pred.jpg",
) -> None:
    image = tf.keras.utils.load_img(
        filepath, color_mode="grayscale", target_size=(128, 128)
    )
    X = tf.keras.utils.img_to_array(image) / 255.0
    X_reshaped = np.array([X])

    try:
        y_pred = model.predict(X_reshaped, verbose=1)
    except Exception as e:
        print(e)
    else:
        if outputpath:
            tf.keras.utils.save_img(
                path=os.path.join(outputpath, save_name),
                x=y_pred[0],
                scale=True,
            )
        else:
            tf.keras.utils.save_img(path=save_name, x=y_pred[0], scale=True)


if __name__ == "__main__":
    image_path = (
        "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/OAS30318_axial"
    )

    images = read_images(path=image_path)
    model = tf.keras.models.load_model('model_axial.h5')

    for i, img in enumerate(images):
        predict(
            model=model,
            filepath=img,
            outputpath=os.path.join(image_path, "outputs"),
            save_name=f"slice_{i}.jpg"
        )
