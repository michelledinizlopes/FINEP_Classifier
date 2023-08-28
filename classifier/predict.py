import nibabel as nib
import numpy as np
import tensorflow as tf

from classifier.dataset_setup import convert_array_to_0_to_255, resize_img

shape = (64, 64, 64)
raw = nib.load(filename="/home/andre/gitworkspace/ENACOM/FINEP/OUTPUTS/Conformed/sub-OAS30745/sub-OAS30745_ses-d2651_run-01_T1w.nii.gz")
affine, header, img = raw.affine, raw.header, raw.get_fdata()

X = np.zeros((1, *shape), dtype=np.uint8)

img_data = resize_img(convert_array_to_0_to_255(img), shape=shape)

X[0] = img_data

model = tf.keras.models.load_model('model.h5')

try:
    y_pred = model.predict(X, verbose=2)
    y_pred = y_pred.squeeze()
except Exception as e:
    print(e)
else:
    final = resize_img(src=y_pred, shape=(256, 256, 256))
    y_pred[y_pred != 0] = 1
    identity_affine = np.eye(4)
    pred = nib.Nifti1Image(dataobj=y_pred, affine=identity_affine, header=header)
    nib.save(img=pred, filename="predict.nii.gz")
    print("Done!!!")
