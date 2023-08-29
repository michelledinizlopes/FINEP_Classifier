import random

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import tensorflow as tf
from skimage.io import imread, imshow
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm import tqdm

from classifier.dataset_setup import (
    build_dataset,
    join_files,
    join_jpg_files,
    load_dataset,
)
from classifier.model import unet_model

# from skimage.transform import resize


seed = 42
np.random.seed = seed

BASE = 3

IMG_WIDTH = 2**(BASE + 5)
IMG_HEIGHT = 2**(BASE + 5)
IMG_DEPTH = 2**(BASE + 5)

# Build the model
inputs = tf.keras.layers.Input((IMG_DEPTH, IMG_HEIGHT, 1))  # Adding 1 channel for grayscale
s = tf.keras.layers.Lambda(lambda x: x / 255)(inputs)

outputs = unet_model(s, base=BASE)
model = tf.keras.Model(inputs=[inputs], outputs=[outputs])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

################################
# Modelcheckpoint
checkpointer = tf.keras.callbacks.ModelCheckpoint('model_for_nuclei.h5', verbose=1, save_best_only=True)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=2, monitor='val_loss'),
    tf.keras.callbacks.CSVLogger("logs.csv", append=True, separator=";"),
    # tf.keras.callbacks.TensorBoard(log_dir='logs')
]


dataset_root = '/home/andre/gitworkspace/ENACOM/FINEP/OUTPUTS/spitted_conformed_256'
file_pairs = join_jpg_files(root_dir=dataset_root, cut="axial")
X_train, X_test, y_train, y_test = build_dataset(file_pairs=file_pairs)

results = model.fit(X_train, y_train, validation_split=0.1, batch_size=16, epochs=25, callbacks=callbacks)

####################################

# idx = random.randint(0, len(X_train))


# preds_train = model.predict(X_train[:int(X_train.shape[0]*0.9)], verbose=1)
# preds_val = model.predict(X_train[int(X_train.shape[0]*0.9):], verbose=1)
# preds_test = model.predict(X_test, verbose=1)

 
# preds_train_t = (preds_train > 0.5).astype(np.uint8)
# preds_val_t = (preds_val > 0.5).astype(np.uint8)
# preds_test_t = (preds_test > 0.5).astype(np.uint8)

# def desempenho(model, X_test):
# fazer previsão em cima de novos dados
# Evaluate the model
loss, acc = model.evaluate(X_test, y_test, verbose=2)
print("Trained model, accuracy: {:5.2f}%".format(100 * acc))

model.save('model.h5')

# Perform a sanity check on some random training samples
# ix = random.randint(0, len(preds_train_t))
# imshow(X_train[ix])
# plt.show()
# imshow(np.squeeze(y_train[ix]))
# plt.show()
# imshow(np.squeeze(preds_train_t[ix]))
# plt.show()

# Perform a sanity check on some random validation samples
# ix = random.randint(0, len(preds_val_t))
# imshow(X_train[int(X_train.shape[0]*0.9):][ix])
# plt.show()
# imshow(np.squeeze(Y_train[int(Y_train.shape[0]*0.9):][ix]))
# plt.show()
# imshow(np.squeeze(preds_val_t[ix]))
# plt.show()