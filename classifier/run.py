import numpy as np
import tensorflow as tf

from classifier.dataset_setup import build_dataset, join_jpg_files
from classifier.model import unet_model

seed = 42
np.random.seed = seed

BASE = 2

IMG_WIDTH = 2**(BASE + 5)
IMG_HEIGHT = 2**(BASE + 5)
IMG_DEPTH = 2**(BASE + 5)

# Build the model
# Adding 1 channel for grayscale
inputs = tf.keras.layers.Input((IMG_WIDTH, IMG_HEIGHT, 1))
s = tf.keras.layers.Lambda(lambda x: x / 255)(inputs)

outputs = unet_model(s, base=BASE)
model = tf.keras.Model(inputs=[inputs], outputs=[outputs])
model.compile(
    optimizer='adam', loss='binary_crossentropy', metrics=['accuracy']
)
model.summary()

################################
# Modelcheckpoint
checkpointer = tf.keras.callbacks.ModelCheckpoint(
    'model_for_nuclei.h5', verbose=1, save_best_only=True
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=2, monitor='val_loss'),
    tf.keras.callbacks.CSVLogger("logs.csv", append=True, separator=";"),
    # tf.keras.callbacks.TensorBoard(log_dir='logs')
]


dataset_root = (
    "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/"
    "Splitted_classifier_completo"
)

for cut in ["axial", "sagittal", "coronal"]:
    file_pairs = join_jpg_files(root_dir=dataset_root, cut=cut)
    X_train, X_test, y_train, y_test = build_dataset(file_pairs=file_pairs)

    results = model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        batch_size=20,
        epochs=25,
        callbacks=callbacks
    )

    # loss, acc = model.evaluate(X_test, y_test, verbose=2)
    # print("Trained model, accuracy: {:5.2f}%".format(100 * acc))

    model.save(f'model_{cut}.h5')
