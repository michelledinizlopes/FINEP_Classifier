import cv2
import numpy as np
import tensorflow as tf

image_path = (
    "/home/andre/gitworkspace/ENACOM/FINEP/OUTPUTS/OAS30194"
    "/d9874/images/axial/OAS30194_d9874_slice_105_cut_axial.jpg"
)

image = tf.keras.utils.load_img(
    image_path, grayscale=True, target_size=(256, 256)
)

X = tf.keras.utils.img_to_array(image) / 255.0
# X_reshaped = np.expand_dims(X, axis=0)
X_reshaped = np.array([X])
print(X_reshaped.shape)

model = tf.keras.models.load_model('model.h5')

try:
    y_pred = model.predict(X_reshaped, verbose=2)
    # y_pred = y_pred.squeeze()
except Exception as e:
    print(e)
else:
    # y_pred[y_pred != 0] = 1
    tf.keras.utils.save_img(path="pred.jpg", x=y_pred[0], scale=True)
    # cv2.imwrite(filename="pred.jpg", img=image)
    # print(y_pred.shape)
